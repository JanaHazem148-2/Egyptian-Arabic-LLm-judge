"""Paired significance tests with Holm correction.

Usage: python -m src.eval.paired_tests --config configs/eval.yaml [--split test] [--n 10000] [--baseline judge_ar]
Output: results/tables/paired_tests.csv

Three families of tests. Every test resamples PROMPTS (so the MSA/EGY versions and both generators of a prompt
stay together) and compares two quantities computed on the SAME items, so prompt difficulty cancels out.
  dialect_gap    : metric(MSA) - metric(EGY) for each system.
  prompt_language: Arabic-instruction judge minus English-instruction judge (per dialect).
  vs_baseline    : each prediction system (calibrated / neural) minus the baseline judge (per dialect). Positive spearman = better than baseline;
                   positive mae = WORSE than baseline.
Metrics: spearman (bootstrap only), bias (mean signed error), mae (mean absolute error).
Bias and mae also get a Wilcoxon signed-rank test on the per-prompt paired differences.
p_holm adjusts p within each family and test type. Prediction files *_seedN are averaged into one system.
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.bootstrap import summarize
from src.eval.stats_utils import holm, load_wide, metric_value, per_prompt_error, wilcoxon_p
from src.utils.io import load_config

METRICS = ["spearman", "bias", "mae"]
KIND = {"bias": "signed", "mae": "abs"}


def _gap(d, col, metric):
    return metric_value(d[d["dialect"] == "msa"], col, metric) - metric_value(d[d["dialect"] == "egy"], col, metric)


def _cmp(d, a, b, dialect, metric):
    g = d[d["dialect"] == dialect]
    return metric_value(g, a, metric) - metric_value(g, b, metric)


def run(df, judge_cols, pred_cols, n, seed, baseline=None):
    cols = judge_cols + pred_cols
    rows = []

    def add(family, comparison, dialect, metric, fn, d, wil=None):
        r = summarize(d, fn, n=n, seed=seed)
        rows.append({"family": family, "comparison": comparison, "dialect": dialect, "metric": metric,
                     "estimate": r["estimate"], "ci_lo": r["lo"], "ci_hi": r["hi"], "p_boot": r["p"],
                     "p_wilcoxon": wilcoxon_p(*wil) if wil is not None else np.nan})

    for col in cols:
        d = df[["prompt_id", "dialect", "human_score", col]]
        for m in METRICS:
            wil = None
            if m in KIND:
                wil = (per_prompt_error(d, col, "msa", KIND[m]), per_prompt_error(d, col, "egy", KIND[m]))
            add("dialect_gap", col, "msa-egy", m, partial(_gap, col=col, metric=m), d, wil)

    for col in judge_cols:
        if col.endswith("_ar") and col[:-3] + "_en" in judge_cols:
            a, b = col, col[:-3] + "_en"
            d = df[["prompt_id", "dialect", "human_score", a, b]]
            for dl in ["msa", "egy"]:
                for m in METRICS:
                    wil = None
                    if m in KIND:
                        wil = (per_prompt_error(d, a, dl, KIND[m]), per_prompt_error(d, b, dl, KIND[m]))
                    add("prompt_language", f"{a} - {b}", dl, m, partial(_cmp, a=a, b=b, dialect=dl, metric=m), d, wil)

    base = baseline or (judge_cols[0] if judge_cols else None)
    for col in pred_cols:  # judge prompt variants are already compared in the prompt_language family
        if col == base:
            continue
        d = df[["prompt_id", "dialect", "human_score", col, base]]
        for dl in ["msa", "egy"]:
            for m in ["spearman", "mae"]:
                wil = (per_prompt_error(d, col, dl, "abs"), per_prompt_error(d, base, dl, "abs")) if m == "mae" else None
                add("vs_baseline", f"{col} - {base}", dl, m, partial(_cmp, a=col, b=base, dialect=dl, metric=m), d, wil)

    out = pd.DataFrame(rows)
    out["p_holm_boot"] = np.nan
    out["p_holm_wilcoxon"] = np.nan
    for fam, g in out.groupby("family"):
        out.loc[g.index, "p_holm_boot"] = holm(g["p_boot"].values)
        out.loc[g.index, "p_holm_wilcoxon"] = holm(g["p_wilcoxon"].values)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    ap.add_argument("--n", type=int, default=None, help="bootstrap resamples (default: bootstrap.n of the config)")
    ap.add_argument("--baseline", default=None, help="baseline system column (default: first judge column)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    n = args.n or cfg["bootstrap"]["n"]
    df, jc, pc, dupes = load_wide(cfg, args.split)
    if dupes:
        print("dropped duplicate systems:", dupes)
    print(f"split={args.split}  prompts={df['prompt_id'].nunique()}  items={len(df)}  systems={jc + pc}  n_boot={n}")
    out = run(df, jc, pc, n, cfg["bootstrap"]["seed"], args.baseline)
    path = Path(cfg["paths"]["tables"]) / "paired_tests.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 500,
                           "display.float_format", "{:.3f}".format):
        print(out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
