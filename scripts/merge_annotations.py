"""Turn raw annotator ratings into labels.jsonl and report inter-annotator agreement.

Input CSV (one row per annotator rating): item_id, annotator_id, score   (score 1-5; use anonymous annotator ids)
Usage: python scripts/merge_annotations.py --ratings data/labels/raw_ratings.csv --out data/labels/labels.jsonl
Label = mean of the annotators' scores. Agreement = mean pairwise quadratic weighted kappa and Spearman
over the items that two annotators both rated. Report these numbers in the paper.
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # so "src" is importable when run directly

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from src.eval.metrics import qwk, spearman


def agreement(ratings):
    wide = ratings.pivot_table(index="item_id", columns="annotator_id", values="score")
    out = []
    for a, b in itertools.combinations(wide.columns, 2):
        both = wide[[a, b]].dropna()
        if len(both) >= 5:
            out.append({"pair": f"{a}-{b}", "n": len(both), "qwk": qwk(both[a], both[b]), "spearman": spearman(both[a], both[b])})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--out", default="data/labels/labels.jsonl")
    args = ap.parse_args(argv)

    r = pd.read_csv(args.ratings)
    if not r["score"].between(1, 5).all():
        raise ValueError("scores must be between 1 and 5")
    labels = r.groupby("item_id")["score"].agg(human_score="mean", n_annotators="count").reset_index()
    labels["human_score"] = labels["human_score"].round(3)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in labels.itertuples():
            f.write(json.dumps({"item_id": row.item_id, "human_score": row.human_score, "n_annotators": int(row.n_annotators)}) + "\n")
    ag = agreement(r)
    print(f"wrote {len(labels)} labels to {args.out}")
    if len(ag):
        print(ag.to_string(index=False))
        print("mean qwk %.3f, mean spearman %.3f" % (np.nanmean(ag["qwk"]), np.nanmean(ag["spearman"])))
    else:
        print("not enough doubly-rated items to compute agreement")


if __name__ == "__main__":
    main()
