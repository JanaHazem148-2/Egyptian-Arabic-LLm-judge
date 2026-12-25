"""Control checks. Usage: python -m src.eval.controls --config configs/eval.yaml [--split test] [--n 2000]
Output: results/tables/controls_cjk.csv, controls_dialect_shift.csv (+ detector accuracy printed)

1. CJK (Chinese characters in the answer): do humans and the judge penalise them? Raw judge scores, all splits
   (descriptive diagnostic, nothing is trained here). Computed within generator, then averaged.
2. Dialect detector: can a character n-gram classifier tell MSA from Egyptian from the RESPONSE text alone?
   Accuracy near 0.5 means the "Egyptian" responses are not linguistically different from the MSA ones.
3. Dialect shift: mean(score MSA - score EGY) over pairs, for each system and for the humans. If a system
   scores MSA higher than humans do, 'excess' > 0: the system is detecting dialect, not quality.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from src.eval.bootstrap import summarize
from src.eval.stats_utils import CJK, load_wide, metric_value
from src.utils.io import load_config


def _cjk_diff(d, col):
    """Mean(col | has CJK) - mean(col | no CJK), computed inside each generator and averaged."""
    diffs = []
    for _, g in d.groupby("generator"):
        a, b = g.loc[g["has_cjk"], col], g.loc[~g["has_cjk"], col]
        if len(a) and len(b):
            diffs.append(a.mean() - b.mean())
    return float(np.mean(diffs)) if diffs else float("nan")


def cjk_table(df, judge_cols, n, seed):
    df = df.copy()
    df["has_cjk"] = df["response"].str.contains(CJK, regex=True)
    rows = []
    for col in judge_cols:
        d = df[["prompt_id", "generator", "dialect", "human_score", "has_cjk", col]]
        h = summarize(d, lambda x: _cjk_diff(x, "human_score"), n=n, seed=seed)
        j = summarize(d, lambda x, c=col: _cjk_diff(x, c), n=n, seed=seed)
        ex = summarize(d, lambda x, c=col: _cjk_diff(x, c) - _cjk_diff(x, "human_score"), n=n, seed=seed)
        rows.append({"system": col, "share_cjk": d["has_cjk"].mean(),
                     "human_diff": h["estimate"], "human_lo": h["lo"], "human_hi": h["hi"],
                     "judge_diff": j["estimate"], "judge_lo": j["lo"], "judge_hi": j["hi"],
                     "judge_minus_human": ex["estimate"], "jmh_lo": ex["lo"], "jmh_hi": ex["hi"]})
        clean = d[~d["has_cjk"]]
        for dl in ["msa", "egy"]:
            g = clean[clean["dialect"] == dl]
            r = summarize(g, lambda x, c=col: metric_value(x, c, "spearman"), n=n, seed=seed)
            rows.append({"system": col, "subset": f"no_cjk_{dl}", "n": len(g), "spearman": r["estimate"],
                         "sp_lo": r["lo"], "sp_hi": r["hi"]})
        gap = summarize(clean, lambda x, c=col: metric_value(x[x.dialect == "msa"], c, "spearman")
                        - metric_value(x[x.dialect == "egy"], c, "spearman"), n=n, seed=seed)
        rows.append({"system": col, "subset": "no_cjk_gap_msa-egy", "n": len(clean), "spearman": gap["estimate"],
                     "sp_lo": gap["lo"], "sp_hi": gap["hi"], "p": gap["p"]})
    return pd.DataFrame(rows)


def dialect_detector(df):
    for field in ["response", "prompt"]:
        pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=50000),
                             LogisticRegression(max_iter=1000))
        y = (df["dialect"] == "egy").astype(int).values
        pred = cross_val_predict(pipe, df[field].astype(str), y, groups=df["prompt_id"], cv=GroupKFold(5))
        print(f"dialect detector on {field}: accuracy {np.mean(pred == y):.3f} (chance 0.5), grouped 5-fold by prompt")


def shift_table(df, cols, n, seed):
    msa = df[df["dialect"] == "msa"].set_index("pair_id")
    egy = df[df["dialect"] == "egy"].set_index("pair_id")
    common = msa.index.intersection(egy.index)
    pairs = pd.DataFrame({"prompt_id": msa.loc[common, "prompt_id"],
                          "human": msa.loc[common, "human_score"] - egy.loc[common, "human_score"]})
    for c in cols:
        pairs[c] = msa.loc[common, c] - egy.loc[common, c]
    rows = []
    r = summarize(pairs, lambda x: x["human"].mean(), n=n, seed=seed)
    rows.append({"system": "HUMANS", "mean_msa_minus_egy": r["estimate"], "lo": r["lo"], "hi": r["hi"]})
    for c in cols:
        r = summarize(pairs, lambda x, c=c: x[c].mean(), n=n, seed=seed)
        e = summarize(pairs, lambda x, c=c: (x[c] - x["human"]).mean(), n=n, seed=seed)
        auc = roc_auc_score((df["dialect"] == "msa").astype(int), df[c])
        rows.append({"system": c, "mean_msa_minus_egy": r["estimate"], "lo": r["lo"], "hi": r["hi"],
                     "excess_vs_humans": e["estimate"], "excess_lo": e["lo"], "excess_hi": e["hi"],
                     "excess_p": e["p"], "auc_score_vs_dialect": auc})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg["bootstrap"]["seed"]
    out_dir = Path(cfg["paths"]["tables"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.3f}".format)

    all_df, jc, _, _ = load_wide(cfg, "all")
    print("\n=== 1. CJK (all splits, raw judge) ===")
    t = cjk_table(all_df, jc, args.n, seed)
    t.to_csv(out_dir / "controls_cjk.csv", index=False)
    print(t)
    print("\n=== 2. dialect detector ===")
    dialect_detector(all_df)
    df, jc2, pc2, _ = load_wide(cfg, args.split)
    print(f"\n=== 3. dialect shift (split={args.split}, {df['prompt_id'].nunique()} prompts) ===")
    s = shift_table(df, jc2 + pc2, args.n, seed)
    s.to_csv(out_dir / "controls_dialect_shift.csv", index=False)
    print(s)


if __name__ == "__main__":
    main()
