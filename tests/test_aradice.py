"""AraDiCE loader tests with a fake load_dataset (no network). Real subset/column names are NOT verified here."""
import json

import pytest

datasets = pytest.importorskip("datasets")
from datasets import Dataset, DatasetDict

from src.data import aradice as ar
from src.utils.io import read_jsonl


def _subset(texts, with_id=True, split="test"):
    cols = {"question": texts, "answer": [chr(65 + i % 4) for i in range(len(texts))]}
    if with_id:
        cols["id"] = list(range(len(texts)))
    return DatasetDict({split: Dataset.from_dict(cols)})


MSA = [f"ما هي عاصمة الدولة رقم {i}؟" for i in range(10)]
EGY = [f"إيه عاصمة البلد رقم {i}؟" for i in range(10)]


def fake_loader(calls=None):
    subsets = {"x-msa": _subset(MSA), "x-egy": _subset(EGY)}

    def load(repo, config=None, **kw):
        if calls is not None:
            calls.append((repo, config))
        if config is None:
            raise ValueError("Config name is missing. Please pick one among the available configs: ['x-msa', 'x-egy']")
        return subsets[config]

    return load


def test_default_call_matches_the_dataset_card_and_missing_config_is_explained():
    calls = []
    with pytest.raises(ValueError, match="several subsets"):
        ar.load_aradice(loader=fake_loader(calls))
    assert calls == [("QCRI/AraDiCE", None)]  # first the plain load_dataset("QCRI/AraDiCE")
    assert ar.load_aradice("x-msa", loader=fake_loader())["test"].num_rows == 10


def test_describe_reports_rows_columns_and_example():
    d = ar.describe(_subset(MSA))
    assert d["test"]["rows"] == 10 and d["test"]["columns"] == ["question", "answer", "id"]
    assert d["test"]["example"]["id"] == "0"


def test_pairing_by_id_survives_shuffled_rows():
    msa = [{"id": i, "q": MSA[i]} for i in range(10)]
    egy = [{"id": i, "q": EGY[i]} for i in reversed(range(10))]
    pairs, rep = ar.build_pairs(msa, egy, "q", "q", "id", "id")
    assert rep["paired_by"] == "id" and len(pairs) == 10
    assert all(p["prompt_msa"][-3:-1] == p["prompt_egy"][-3:-1] for p in pairs)  # same number on both sides


def test_pairing_by_position_needs_equal_length():
    msa, egy = [{"q": t} for t in MSA], [{"q": t} for t in EGY[:-1]]
    with pytest.raises(ValueError, match="different lengths"):
        ar.build_pairs(msa, egy, "q", "q")
    pairs, rep = ar.build_pairs(msa, [{"q": t} for t in EGY], "q", "q")
    assert rep["paired_by"] == "row_position" and len(pairs) == 10


def test_empty_dropped_and_identical_counted():
    msa = [{"q": "سؤال واحد"}, {"q": ""}, {"q": "نفس النص"}]
    egy = [{"q": "سؤال واحد"}, {"q": "حاجة"}, {"q": "نفس النص"}]
    pairs, rep = ar.build_pairs(msa, egy, "q", "q")
    assert rep["dropped_empty"] == 1 and rep["identical_text"] == 2 and len(pairs) == 2


def test_ids_come_from_source_row_and_sampling_is_reproducible():
    pairs = [{"source_row": i, "prompt_msa": f"م{i}", "prompt_egy": f"ع{i}"} for i in range(50)]
    a, b = ar.to_records(pairs, n=10, seed=1), ar.to_records(pairs, n=10, seed=1)
    assert a == b and len(a) == 10 and all(r["prompt_id"].startswith("A") for r in a)
    full = {r["source_row"]: r["prompt_id"] for r in ar.to_records(pairs)}
    assert all(full[r["source_row"]] == r["prompt_id"] for r in a)  # id does not depend on the sample
    assert ar.to_records(pairs, max_chars=1) == []


def test_main_writes_prompts_the_generator_can_read(tmp_path):
    out = tmp_path / "p.jsonl"
    ar.main(["--msa-config", "x-msa", "--egy-config", "x-egy", "--id-col", "id", "--n", "6", "--with-reference",
             "--out", str(out)], loader=fake_loader())
    rows = read_jsonl(out)
    assert len(rows) == 6
    for r in rows:  # what src.generate.generate_responses reads, plus optional references
        assert {"prompt_id", "prompt_msa", "prompt_egy", "reference_msa", "reference_egy"} <= set(r)
    assert not any(r["prompt_id"].startswith("P") for r in rows)  # cannot collide with team prompt ids


def test_single_subset_with_two_columns_and_unknown_columns_fail_loudly(tmp_path):
    two = DatasetDict({"test": Dataset.from_dict({"msa": MSA, "egy": EGY})})
    out = tmp_path / "q.jsonl"
    ar.main(["--config", "both", "--msa-col", "msa", "--egy-col", "egy", "--out", str(out)], loader=lambda *a, **k: two)
    assert len(read_jsonl(out)) == 10
    with pytest.raises(KeyError, match="pass it explicitly|not in columns"):
        ar.main(["--config", "both", "--out", str(out)], loader=lambda *a, **k: two)
    with pytest.raises(SystemExit):
        ar.main(["--msa-config", "x-msa", "--out", str(out)], loader=fake_loader())


def test_inspect_lists_subsets_when_a_subset_is_required(capsys, monkeypatch):
    monkeypatch.setattr(ar, "list_configs", lambda: ["x-msa", "x-egy"])
    ar.main(["--inspect"], loader=fake_loader())
    assert "x-msa" in capsys.readouterr().out
