"""Judge pipeline unit tests that need no GPU and no model weights:
- score parsing from Arabic-script judge output strings,
- the probability distribution over the score tokens 1-5,
- prompt template selection (language x reference),
- the (judge_name, prompt_hash) disk cache,
- pairwise scoring in both display orders,
- the timed --dry-run smoke path with a mocked model call.
"""
import numpy as np
import pytest
from src.judge import prompts, scoring
from src.judge.cache import JsonlCache, prompt_key
from src.judge.run_judges import dry_run, mock_probs, run_pairwise_both_orders
# ---- score parsing on Arabic outputs ----
@pytest.mark.parametrize(
    "text,score",
    [
        ("الدرجة: 4", 4),                                   # labelled, ASCII digit
        ("الدرجة: ٤", 4),                                   # labelled, Arabic-Indic digit
        ("التقييم النهائي: ٣ من ٥", 3),                     # embedded, "x من 5": 5 is the scale
        ("أعتقد أن الإجابة جيدة ومفيدة، وأعطيها درجة 5", 5),  # score embedded in an Arabic sentence
        ("ده رد مقبول إلى حد ما، الدرجة: ٢", 2),             # Arabic-Indic digit after Arabic prose
        ("Score: 3", 3),                                     # English judge output
        ("النتيجة: خمسة", 5),                                # Arabic number word
        ("التقييم: أربعة", 4),                              # labelled Arabic number word
        ("التقييم: أربعة من 5", 4),                         # labelled word in a scale phrase
        ("الإجابة تستحق خمسة من ٥", 5),                     # word in an "x من 5" scale phrase
        ("3/5", 3),                                         # slash scale notation
        ("5 من 5", 5),                                      # perfect score in an "x من 5" phrase
        ("٥ من ٥", 5),                                      # Arabic-Indic perfect score
        ("استحق 5 من 5", 5),                                # perfect score after Arabic prose
        ("3 out of 5", 3),                                  # English "x out of 5" phrase
        ("2 out of 5", 2),
        ("I rate this 4 out of 5", 4),                      # English phrase embedded in a sentence
    ],
)
def test_extract_score_arabic_outputs(text, score):
    assert scoring.extract_score(text) == score
def test_extract_score_rejects_unscored_output():
    with pytest.raises(ValueError):
        scoring.extract_score("الإجابة مفيدة وصحيحة.")  # no score anywhere
def test_extract_score_ignores_prose_number_words():
    # A number word in ordinary prose is not a score: an explicit digit score elsewhere wins,
    # and prose with no score at all raises instead of inventing one.
    assert scoring.extract_score("الإجابة تغطي خمس نقاط وتستحق 3") == 3
    assert scoring.extract_score("الإجابة تغطي خمس دقايق وتستحق درجة 2") == 2
    with pytest.raises(ValueError):
        scoring.extract_score("كل واحد له رأي مختلف")
    with pytest.raises(ValueError):
        scoring.extract_score("المتحدثين ثلاثة والكلام طويل")
# ---- probability distribution over the score tokens ----
def test_distribution_softmax_over_score_tokens():
    lp = {"1": -1.0, "2": -0.2, "3": -2.0, "4": -3.0, "5": -4.0}
    p = scoring.extract_score_distribution(lp)
    assert len(p) == 5 and abs(sum(p) - 1.0) < 1e-9
    assert np.argmax(p) == 1  # "2" had the highest logprob
def test_distribution_accepts_int_and_missing_keys():
    p = scoring.extract_score_distribution({2: -0.5, "4": -0.1, 5: -3.0})
    assert len(p) == 5 and abs(sum(p) - 1.0) < 1e-9
    assert p[0] == 0.0 and p[2] == 0.0 and p[3] > p[1] > p[4] > 0.0
def test_distribution_passes_through_probabilities():
    probs = {"1": 0.7, "2": 0.1, "3": 0.1, "4": 0.05, "5": 0.05}
    p = scoring.extract_score_distribution(probs)
    assert np.allclose(p, [0.7, 0.1, 0.1, 0.05, 0.05], atol=1e-6)
def test_distribution_rejects_empty_logprobs():
    with pytest.raises(ValueError):
        scoring.extract_score_distribution({"7": -1.0})
# ---- prompt template selection ----
@pytest.mark.parametrize("lang,ref,variant", [("ar", False, "ar"), ("ar", True, "ar_ref"),
                                             ("en", False, "en"), ("en", True, "en_ref")])
def test_select_template_by_language_and_reference(lang, ref, variant):
    selected = prompts.select_template(lang, ref)
    assert selected == prompts.load_template("pointwise", variant)
    assert "{question}" in selected and "{answer}" in selected
    assert ("{reference}" in selected) == ref
def test_all_four_pointwise_templates_exist_and_use_the_same_placeholders():
    for variant in ["ar", "en", "ar_ref", "en_ref"]:
        t = prompts.load_template("pointwise", variant)
        assert "{question}" in t and "{answer}" in t and "{dialect_name}" in t
def test_select_template_rejects_unknown_language():
    with pytest.raises(ValueError):
        prompts.select_template("fr", False)
# ---- disk cache keyed by (judge_name, prompt_hash) ----
def test_prompt_key_is_stable_and_separates_judges_and_prompts():
    arabic = "قيّم هذه الإجابة: الجواب هنا"
    k1 = prompt_key("qwen7b", arabic)
    assert k1 == prompt_key("qwen7b", arabic)
    assert k1 != prompt_key("qwen7b", arabic + " تغيير")
    assert k1 != prompt_key("otherjudge", arabic)
    assert prompt_key("qwen7b", arabic, "item1") != prompt_key("qwen7b", arabic, "item2")
def test_jsonl_cache_roundtrip_and_resume(tmp_path):
    path = tmp_path / "judge__ar.jsonl.cache"
    c1 = JsonlCache(path)
    assert "k" not in c1 and len(c1) == 0
    c1.put({"key": "k", "item_id": "i1", "expected": 3.5})
    assert "k" in c1 and c1.get("k")["item_id"] == "i1"
    assert c1.rows_for_item("i1") and not c1.rows_for_item("i2")
    c2 = JsonlCache(path)  # reopened: an interrupted run resumes from disk
    assert "k" in c2 and c2.get("k")["expected"] == 3.5
# ---- pairwise in both orders ----
def test_run_pairwise_both_orders_combines_across_positions():
    calls = []
    def judge_fn(first, second):
        calls.append((first, second))
        return 0.9 if first == "good" else 0.2  # prefers "good" whenever it is shown first
    item = {"response_a": "good", "response_b": "bad"}
    res = run_pairwise_both_orders(item, judge_fn)
    assert res["score_ab"] == 0.9 and res["score_ba"] == 0.2
    assert res["combined"] == pytest.approx(0.85)  # A wins in both orders
    assert set(calls) == {("good", "bad"), ("bad", "good")}
def test_run_pairwise_both_orders_detects_position_bias():
    def judge_fn(first, second):  # always picks whatever is shown first: pure position bias
        return 0.8
    res = run_pairwise_both_orders({"response_a": "x", "response_b": "y"}, judge_fn)
    assert res["combined"] == pytest.approx(0.5)  # the two orders cancel out
# ---- mocked judge probabilities ----
def test_mock_probs_deterministic_and_normalised():
    a = mock_probs(["نص عربي"], ids=[0, 1, 2, 3, 4])
    b = mock_probs(["نص عربي"], ids=[0, 1, 2, 3, 4])
    assert np.allclose(a, b) and abs(a.sum() - 1.0) < 1e-9
# ---- timed dry run of the judge pipeline (mocked model, no GPU) ----
def test_dry_run_times_ten_items_and_writes_outputs(tmp_path, capsys):
    elapsed = dry_run(n=10, out_dir=str(tmp_path))
    assert elapsed >= 0.0
    out = capsys.readouterr().out
    assert "dry-run" in out and "mocked model call" in out
    files = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert any("qwen7b__ar" in f for f in files) and any("qwen7b__en" in f for f in files)
