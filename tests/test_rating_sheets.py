import pandas as pd
import pytest
from scripts import collect_rating_sheets, make_rating_sheets, merge_annotations
from src.utils.io import write_jsonl


@pytest.fixture
def items(tmp_path):
    rows = [{"item_id": f"P{i:03d}_g_{d}", "prompt": f"س{i}", "response": f"ج{i}{d}", "dialect": d, "generator": "g"}
            for i in range(1, 9) for d in ("msa", "egy")]
    p = tmp_path / "items.jsonl"
    write_jsonl(p, rows)
    return p


def test_sheets_are_blind_shuffled_and_anonymous(items, tmp_path):
    out = tmp_path / "sheets"
    make_rating_sheets.main(["--items", str(items), "--out-dir", str(out), "--annotators", "ann1", "ann2"])
    a = pd.read_csv(out / "rating_sheet_ann1.csv", encoding="utf-8-sig")
    b = pd.read_csv(out / "rating_sheet_ann2.csv", encoding="utf-8-sig")
    assert list(a.columns) == ["item_id", "prompt", "response", "score", "flag_for_review", "comment"]
    assert set(a["item_id"]) == set(b["item_id"]) and list(a["item_id"]) != list(b["item_id"])
    with pytest.raises(SystemExit):
        make_rating_sheets.main(["--items", str(items), "--out-dir", str(out), "--annotators", "Jana"])


def test_collect_then_merge(items, tmp_path):
    out = tmp_path / "sheets"
    make_rating_sheets.main(["--items", str(items), "--out-dir", str(out), "--annotators", "ann1", "ann2"])
    for k, a in enumerate(("ann1", "ann2")):
        f = out / f"rating_sheet_{a}.csv"
        df = pd.read_csv(f, encoding="utf-8-sig")
        df["score"] = [1 + (i + k) % 5 for i in range(len(df))]
        if a == "ann2":
            df.loc[0, "score"] = None            # an unrated row is skipped, not an error
        df.to_csv(f, index=False, encoding="utf-8-sig")
    raw = tmp_path / "raw_ratings.csv"
    collect_rating_sheets.main(["--sheets", str(out / "rating_sheet_ann1.csv"), str(out / "rating_sheet_ann2.csv"),
                                "--items", str(items), "--out", str(raw)])
    assert len(pd.read_csv(raw)) == 31
    merge_annotations.main(["--ratings", str(raw), "--out", str(tmp_path / "labels.jsonl")])
    assert (tmp_path / "labels.jsonl").exists()


def test_collect_rejects_bad_scores(items, tmp_path):
    out = tmp_path / "sheets"
    make_rating_sheets.main(["--items", str(items), "--out-dir", str(out), "--annotators", "ann1"])
    f = out / "rating_sheet_ann1.csv"
    df = pd.read_csv(f, encoding="utf-8-sig"); df["score"] = 6
    df.to_csv(f, index=False, encoding="utf-8-sig")
    with pytest.raises(SystemExit):
        collect_rating_sheets.main(["--sheets", str(f), "--items", str(items), "--out", str(tmp_path / "r.csv")])


def test_pilot_and_per_item_assignment(tmp_path):
    rows = [{"item_id": f"P{i:03d}_{g}_{d}", "prompt": "س", "response": "ج", "dialect": d, "generator": g}
            for i in range(1, 31) for g in ("a", "b") for d in ("msa", "egy")]
    p = tmp_path / "items.jsonl"; write_jsonl(p, rows)
    out = tmp_path / "s"
    make_rating_sheets.main(["--items", str(p), "--out-dir", str(out), "--pilot-n", "8", "--per-item", "2"])
    ann = ["ann1", "ann2", "ann3"]
    pilot = [set(pd.read_csv(out / f"pilot_sheet_{a}.csv", encoding="utf-8-sig")["item_id"]) for a in ann]
    assert len(pilot[0]) == 8 and pilot[0] == pilot[1] == pilot[2]
    main = [pd.read_csv(out / f"rating_sheet_{a}.csv", encoding="utf-8-sig")["item_id"] for a in ann]
    counts = pd.concat(main).value_counts()
    assert (counts == 2).all() and len(counts) == 120 - 8          # every non-pilot item rated exactly twice
    assert not (set(counts.index) & pilot[0])                         # pilot items are not repeated
    assert max(map(len, main)) - min(map(len, main)) <= 1             # balanced loads


def test_collect_accepts_reason_column(items, tmp_path):
    f = tmp_path / "pilot_sheet_ann1.csv"
    pd.DataFrame({"item_id": ["P001_g_msa"], "score": [3], "reason": ["ok"]}).to_csv(f, index=False)
    raw = tmp_path / "r.csv"
    collect_rating_sheets.main(["--sheets", str(f), "--items", str(items), "--out", str(raw)])
    assert pd.read_csv(raw)["comment"].tolist() == ["ok"]


def test_existing_ratings_are_reused_not_repeated(tmp_path):
    rows = [{"item_id": f"P{i:03d}_g_{d}", "prompt": "س", "response": "ج", "dialect": d, "generator": "g"}
            for i in range(1, 41) for d in ("msa", "egy")]
    p = tmp_path / "items.jsonl"; write_jsonl(p, rows)
    ex = pd.DataFrame({"item_id": [r["item_id"] for r in rows[:12]],
                       "annotator_id": ["ann1"] * 6 + ["ann2"] * 3 + ["ann3"] * 3, "score": 3})
    ex.to_csv(tmp_path / "ex.csv", index=False)
    out = tmp_path / "s"
    make_rating_sheets.main(["--items", str(p), "--out-dir", str(out), "--per-item", "2", "--existing", str(tmp_path / "ex.csv")])
    idmap = dict(pd.read_csv(out / "id_map.csv").values)
    new = {a: pd.read_csv(out / f"rating_sheet_{a}.csv", encoding="utf-8-sig")["item_id"].map(idmap)
           for a in ("ann1", "ann2", "ann3")}
    allnew = pd.concat(new.values()).value_counts()
    done = ex.groupby("item_id").size()
    for item in (r["item_id"] for r in rows):
        assert allnew.get(item, 0) + done.get(item, 0) == 2           # every item ends with exactly 2 ratings
    for _, r in ex.iterrows():
        assert r["item_id"] not in set(new[r["annotator_id"]])        # nobody re-rates their own item
    totals = [len(new[a]) + int((ex["annotator_id"] == a).sum()) for a in new]
    assert max(totals) - min(totals) <= 2                             # loads stay balanced


def test_sheets_hide_generator_and_dialect_and_map_back(items, tmp_path):
    out = tmp_path / "sheets"
    make_rating_sheets.main(["--items", str(items), "--out-dir", str(out), "--annotators", "ann1", "ann2"])
    a = pd.read_csv(out / "rating_sheet_ann1.csv", encoding="utf-8-sig")
    assert a["item_id"].str.fullmatch(r"R[0-9a-f]{8}").all()          # no "g", "msa" or "egy" in the id
    assert not a.astype(str).apply(lambda c: c.str.contains("_msa|_egy")).any().any()
    f = out / "rating_sheet_ann1.csv"
    a["score"] = 3; a.to_csv(f, index=False, encoding="utf-8-sig")
    raw = tmp_path / "raw.csv"
    collect_rating_sheets.main(["--sheets", str(f), "--items", str(items), "--out", str(raw)])
    assert set(pd.read_csv(raw)["item_id"]) == set(pd.read_json(items, lines=True)["item_id"])   # real ids restored
