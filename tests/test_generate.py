from src.generate.generate_responses import generate_rows, summarise_generation


def test_summarise_generation():
    assert summarise_generation([5, 6, 99, 0, 0], [99], 10) == {"n_new_tokens": 3, "truncated": False}
    assert summarise_generation([5, 6, 7, 8], [99], 4) == {"n_new_tokens": 4, "truncated": True}
    assert summarise_generation([5, 6], [99], 4) == {"n_new_tokens": 2, "truncated": False}


def _fake_gen(texts, max_new, temp):
    return [{"text": f"ans:{t[:6]}", "n_new_tokens": 5, "truncated": i == 0} for i, t in enumerate(texts)]


PROMPTS = [{"prompt_id": f"P{i:03d}", "prompt_msa": f"msa{i}", "prompt_egy": f"egy{i}"} for i in range(5)]


def test_generate_rows_pairs_flags_and_checkpoints():
    saves = []
    rows = generate_rows(PROMPTS, "g", _fake_gen, [], lambda r: saves.append(len(r)), batch_size=2)
    assert len(rows) == 10 and saves == [4, 8, 10]            # saved after every batch
    assert {r["dialect"] for r in rows} == {"msa", "egy"}
    assert all("truncated" in r and "n_new_tokens" in r for r in rows)
    assert len({r["item_id"] for r in rows}) == 10


def test_resume_skips_finished_prompts_and_keeps_other_generators():
    first = generate_rows(PROMPTS[:3], "g", _fake_gen, [], lambda r: None, batch_size=2)
    other = generate_rows(PROMPTS[:1], "h", _fake_gen, first, lambda r: None)
    rows = generate_rows(PROMPTS, "g", _fake_gen, other, lambda r: None)
    g = [r for r in rows if r["generator"] == "g"]
    assert len(g) == 10 and len({r["item_id"] for r in rows}) == len(rows)
    assert len([r for r in rows if r["generator"] == "h"]) == 2
