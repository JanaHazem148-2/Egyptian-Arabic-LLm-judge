"""Stack the filled rating sheets into data/labels/raw_ratings.csv (the input of merge_annotations.py).

Usage: python scripts/collect_rating_sheets.py --sheets data/labels/rating_sheets/rating_sheet_ann*.csv

The annotator id comes from the file name (rating_sheet_ann1.csv or pilot_sheet_ann1.csv -> ann1). Rows with an empty score are
skipped and counted; a score outside 1-5, a non-numeric score, an unknown item or a duplicate rating stops the script.
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import argparse
import re
from pathlib import Path

import pandas as pd

from src.utils.io import read_jsonl

COLUMNS = ["item_id", "annotator_id", "score", "flag_for_review", "comment"]


def collect(paths, item_ids):
    frames, skipped = [], {}
    for p in map(Path, paths):
        m = re.search(r"(ann\d+)", p.stem)
        if not m:
            raise SystemExit(f"cannot read an anonymous annotator id (annN) from the file name {p.name}")
        df = pd.read_csv(p, encoding="utf-8-sig")
        df = df.rename(columns={"reason": "comment"})          # some sheets call the comment column "reason"
        df["annotator_id"] = m.group(1)
        blank = df["score"].isna() | (df["score"].astype(str).str.strip() == "")
        skipped[m.group(1)] = int(blank.sum())
        frames.append(df[~blank])
    r = pd.concat(frames, ignore_index=True)
    r["score"] = pd.to_numeric(r["score"], errors="coerce")
    if r["score"].isna().any() or not r["score"].between(1, 5).all():
        bad = r.loc[r["score"].isna() | ~r["score"].between(1, 5), ["item_id", "annotator_id"]].head(5)
        raise SystemExit(f"scores must be numbers from 1 to 5; first bad rows:\n{bad.to_string(index=False)}")
    if item_ids is not None and not set(r["item_id"]) <= set(item_ids):
        raise SystemExit("ratings contain item_ids that are not in the items file")
    if r.duplicated(["item_id", "annotator_id"]).any():
        raise SystemExit("an annotator rated the same item twice")
    for c in ("flag_for_review", "comment"):
        if c not in r:
            r[c] = ""
    return r[COLUMNS], skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--items", default="data/processed/items.jsonl")
    ap.add_argument("--out", default="data/labels/raw_ratings.csv")
    args = ap.parse_args(argv)
    ids = [r["item_id"] for r in read_jsonl(args.items)] if Path(args.items).exists() else None
    r, skipped = collect(args.sheets, ids)
    r.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"wrote {len(r)} ratings to {args.out}; unrated rows skipped per annotator: {skipped}")


if __name__ == "__main__":
    main()
