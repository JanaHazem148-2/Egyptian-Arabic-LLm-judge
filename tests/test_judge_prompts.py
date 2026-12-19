"""Judge prompts and score-token parsing, including Arabic text. No GPU or model weights needed.

The real-tokenizer tests download only tokenizer files and are skipped when transformers or the
network is unavailable.
"""
import numpy as np
import pytest

from src.judge import prompts, scoring

AR_PROMPT = "إزاي أعمل كشري في البيت؟"
AR_RESPONSE = "هات رز وعدس ومكرونة، واعمل الصلصة بالخل والتوم."
AR_REFERENCE = "اسلق العدس والرز، وحمّر البصل، واعمل صلصة طماطم بالخل والتوم."


class FakeTok:
    """Minimal tokenizer: optional SentencePiece-style word-start piece before each word."""

    def __init__(self, sentencepiece=False, multi_digit=False):
        self.sp, self.multi = sentencepiece, multi_digit
        self.vocab = {"▁": 0}

    def _id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab))

    def encode(self, text, add_special_tokens=False):
        pieces = (["▁"] if self.sp else []) + (list(text) if self.multi else [text])
        return [self._id(p) for p in pieces]

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids).replace("▁", " ")


# ---- prompt building ----

@pytest.mark.parametrize("variant", ["ar", "en", "ar_ref", "en_ref"])
@pytest.mark.parametrize("dialect", ["msa", "egy"])
def test_pointwise_templates_fill(variant, dialect):
    t = prompts.load_template("pointwise", variant)
    text = prompts.build_pointwise(t, variant, dialect, AR_PROMPT, AR_RESPONSE, AR_REFERENCE)
    assert AR_PROMPT in text and AR_RESPONSE in text
    assert "{" not in text  # no unfilled placeholders
    assert prompts.DIALECT_NAMES[variant[:2]][dialect] in text
    assert (AR_REFERENCE in text) == variant.endswith("_ref")
    # the prompt ends right before the answer digit
    assert text.rstrip().endswith(("Score:", "الدرجة:"))


def test_reference_variant_requires_reference():
    t = prompts.load_template("pointwise", "en_ref")
    for missing in (None, "", "   ", float("nan")):
        with pytest.raises(ValueError):
            prompts.build_pointwise(t, "en_ref", "egy", AR_PROMPT, AR_RESPONSE, missing)


def test_braces_in_arabic_text_are_safe():
    t = prompts.load_template("pointwise", "ar")
    text = prompts.build_pointwise(t, "ar", "egy", "اكتب {كود}", "print({})")
    assert "print({})" in text


def test_pairwise_template_fills():
    t = prompts.load_template("pairwise", "en")
    text = prompts.build_pairwise(t, "en", "egy", AR_PROMPT, "أ", "ب")
    assert "{" not in text and AR_PROMPT in text


def test_check_references():
    import pandas as pd
    from src.judge.run_judges import check_references

    df = pd.DataFrame({"item_id": ["a", "b"], "reference": ["ref", None]})
    check_references(df, ["ar", "en"])  # no _ref variant: nothing to check
    with pytest.raises(ValueError, match="1 items"):
        check_references(df, ["ar_ref"])
    with pytest.raises(ValueError, match="no 'reference'"):
        check_references(df.drop(columns="reference"), ["en_ref"])


# ---- score tokens ----

@pytest.mark.parametrize("sp", [False, True])
def test_token_ids_single_and_distinct(sp):
    tok = FakeTok(sentencepiece=sp)
    ids = scoring.token_ids(tok, scoring.SCORE_TOKENS)
    assert len(set(ids)) == 5
    assert [tok.decode([i]).strip() for i in ids] == list(scoring.SCORE_TOKENS)


def test_token_ids_rejects_multi_token_answers():
    with pytest.raises(ValueError, match="single token"):
        scoring.token_ids(FakeTok(multi_digit=True), ("10", "20"))


def test_expected_score():
    assert scoring.expected_score([0, 0, 1, 0, 0]) == 3.0
    assert scoring.expected_score([1, 1, 1, 1, 1]) == 3.0
    assert scoring.expected_score([2, 0, 0, 0, 2]) == 3.0  # renormalised
    assert scoring.expected_score(np.array([0, 0, 0, 0, 7.0])) == 5.0


# ---- real tokenizers (Qwen: the default judge) ----

def _real_tokenizer(model_id):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # offline or gated
        pytest.skip(f"tokenizer {model_id} not available: {e}")


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-7B-Instruct"])
def test_real_tokenizer_score_tokens_with_arabic_prompt(model_id):
    tok = _real_tokenizer(model_id)
    ids = scoring.token_ids(tok, scoring.SCORE_TOKENS)
    ab = scoring.token_ids(tok, scoring.AB_TOKENS)
    assert len(set(ids + ab)) == 7

    t = prompts.load_template("pointwise", "ar_ref")
    text = scoring.wrap_chat(tok, prompts.build_pointwise(t, "ar_ref", "egy", AR_PROMPT, AR_RESPONSE, AR_REFERENCE))
    # Arabic survives the chat template and tokenisation round trip
    assert AR_RESPONSE in tok.decode(tok.encode(text, add_special_tokens=False))
    # The answer digit right after the prompt is the same token we read probabilities from:
    # appending "3" to the prompt adds exactly the id for "3".
    base = tok.encode(text, add_special_tokens=False)
    with_answer = tok.encode(text + "3", add_special_tokens=False)
    assert with_answer[: len(base)] == base and with_answer[len(base):] == [ids[2]]
