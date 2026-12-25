"""Failure cases for RQ3. Usage: python -m src.eval.error_analysis --config configs/eval.yaml [--system judge_ar] [--split test] [--k 10]
Output: results/tables/failure_cases.csv (open in Excel; the 'category' column is for YOU to fill in by hand).

The judge and humans use different scales, so disagreement is measured on percentile ranks within each dialect:
rank_gap = percentile(system) - percentile(human). Large positive = the system is far too generous for that item,
large negative = far too harsh. The top-k of each sign per dialect are exported with automatic tags
(CJK characters, 'بالعامية المصرية' preamble, truncated, length) and the reviewers' comments.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.eval.stats_utils import CJK, load_wide
from src.utils.io import load_config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--system", default=None, help="score column (default: first judge column)")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ratings", default="data/labels/raw_ratings.csv")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    df, jc, pc, _ = load_wide(cfg, args.split)
    sysc = args.system or jc[0]
    df["has_cjk"] = df["response"].str.contains(CJK, regex=True)
    df["egy_preamble"] = df["response"].str.contains("بالعامية المصرية", regex=False)
    df["pct_system"] = df.groupby("dialect")[sysc].rank(pct=True)
    df["pct_human"] = df.groupby("dialect")["human_score"].rank(pct=True)
    df["rank_gap"] = df["pct_system"] - df["pct_human"]
    other = df.set_index(["pair_id", "dialect"])
    df["partner_human"] = [other["human_score"].get((p, "egy" if d == "msa" else "msa")) for p, d in zip(df.pair_id, df.dialect)]
    df["partner_system"] = [other[sysc].get((p, "egy" if d == "msa" else "msa")) for p, d in zip(df.pair_id, df.dialect)]
    if Path(args.ratings).exists():
        r = pd.read_csv(args.ratings)
        r["comment"] = r["annotator_id"].str[-2:] + ": " + r["score"].astype(str) + " " + r["comment"].fillna("")
        agg = r.groupby("item_id").agg(n_flags=("flag_for_review", lambda s: int((s == "yes").sum())),
                                       reviewer_comments=("comment", " | ".join)).reset_index()
        df = df.merge(agg, on="item_id", how="left")
    picks = []
    for dl in ["msa", "egy"]:
        g = df[df["dialect"] == dl]
        picks.append(g.nlargest(args.k, "rank_gap").assign(direction="system too generous"))
        picks.append(g.nsmallest(args.k, "rank_gap").assign(direction="system too harsh"))
    out = pd.concat(picks)
    out["response_start"] = out["response"].str.slice(0, 400)
    cols = ["item_id", "dialect", "direction", "generator", "human_score", sysc, "rank_gap", "partner_human", "partner_system",
            "has_cjk", "egy_preamble", "resp_len", "n_flags", "reviewer_comments", "prompt", "response_start"]
    out = out[[c for c in cols if c in out.columns]].assign(category="")
    path = Path(cfg["paths"]["tables"]) / "failure_cases.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"system={sysc} split={args.split}: wrote {len(out)} cases to {path}")
    print("\nauto-tag rate among exported cases vs. all items:")
    for c in ["has_cjk", "egy_preamble"]:
        print(f"  {c}: cases {out[c].mean():.2f} | all {df[c].mean():.2f}")
    print(f"  mean length: cases {out['resp_len'].mean():.0f} | all {df['resp_len'].mean():.0f}")
    print("\nby direction/dialect:\n", out.groupby(["dialect", "direction"])[["human_score", sysc, "rank_gap"]].mean().round(2))


if __name__ == "__main__":
    main()
