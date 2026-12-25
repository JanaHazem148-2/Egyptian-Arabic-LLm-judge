"""Shared helpers for paired_tests, controls, error_analysis and position_bias.

load_wide(cfg, split)  one wide table: items + human_score + one column per system (judge variants, predictions)
metric_value           spearman / bias / mae of one system column
per_prompt_error       per-prompt mean error of one system in one dialect (input of the Wilcoxon test)
wilcoxon_p             paired Wilcoxon signed-rank p-value
holm                   Holm-Bonferroni adjusted p-values (NaN stays NaN)
CJK                    regex that matches Chinese characters
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.eval.metrics import mean_bias, spearman
from src.utils.io import load_items, load_judge_scores

CJK = r"[\u3400-\u4dbf\u4e00-\u9fff]"


def holm(p):
    """Holm step-down adjustment. NaNs are ignored and stay NaN; results are capped at 1."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    vals = p[ok]
    m = len(vals)
    order = np.argsort(vals)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * vals[order]))
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def wilcoxon_p(x, y):
    """Two-sided paired Wilcoxon signed-rank p-value. x and y are matched by index (prompt_id).
    Returns 1.0 when there is nothing to test (no pairs, or all differences are zero)."""
    x, y = pd.Series(x).align(pd.Series(y), join="inner")
    d = (x - y).dropna().values
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def per_prompt_error(d, col, dialect, kind="signed"):
    """Mean error (system - human) per prompt for one dialect. kind: 'signed' or 'abs'."""
    g = d[d["dialect"] == dialect]
    err = g[col] - g["human_score"]
    if kind == "abs":
        err = err.abs()
    return err.groupby(g["prompt_id"]).mean().sort_index()


def metric_value(d, col, metric):
    """metric: 'spearman', 'bias' (mean signed error) or 'mae' (mean absolute error)."""
    if len(d) == 0:
        return float("nan")
    if metric == "spearman":
        return spearman(d["human_score"], d[col])
    if metric == "bias":
        return mean_bias(d["human_score"], d[col])
    if metric == "mae":
        return float((d[col] - d["human_score"]).abs().mean())
    raise ValueError(f"unknown metric: {metric}")


def load_wide(cfg, split="test"):
    """Returns (df, judge_cols, pred_cols, dupes).

    Judge columns are named judge_<variant> (one judge) or judge_<judge>_<variant> (several).
    Prediction files results/predictions/*.csv give one column each; *_seedN files are averaged
    into one column. A prediction identical to a judge column (e.g. 'raw') is dropped and listed in dupes.
    Rows without a human score or without a score from every judge (and, unless split='all', every
    prediction system) are dropped, so every system is compared on the same items.
    """
    df = load_items(cfg)
    if split != "all":
        df = df[df["split"] == split]
    df = df.reset_index(drop=True)

    judge_cols = []
    multi = len(cfg["judges"]) > 1
    for judge in cfg["judges"]:
        for variant in cfg["prompt_variants"]:
            name = f"judge_{judge}_{variant}" if multi else f"judge_{variant}"
            s = load_judge_scores(cfg, judge, variant)[["item_id", "expected"]].rename(columns={"expected": name})
            df = df.merge(s, on="item_id", how="left", validate="one_to_one")
            judge_cols.append(name)

    pred_dir = Path(cfg["paths"]["predictions"])
    groups = {}
    for f in sorted(pred_dir.glob("*.csv")) if pred_dir.exists() else []:
        groups.setdefault(re.sub(r"_seed\d+$", "", f.stem), []).append(f)
    pred_cols, dupes = [], []
    for name, files in groups.items():
        p = pd.concat([pd.read_csv(f)[["item_id", "pred"]] for f in files])
        p = p.groupby("item_id", as_index=False)["pred"].mean().rename(columns={"pred": name})
        df = df.merge(p, on="item_id", how="left", validate="one_to_one")
        if df[name].isna().all():
            df = df.drop(columns=name)
            continue
        same = next((j for j in judge_cols if _same(df[name], df[j])), None)
        if same:
            df = df.drop(columns=name)
            dupes.append(f"{name} (= {same})")
        else:
            pred_cols.append(name)

    need = ["human_score"] + judge_cols + ([] if split == "all" else pred_cols)
    df = df.dropna(subset=need).reset_index(drop=True)
    return df, judge_cols, pred_cols, dupes


def _same(a, b):
    both = a.notna() & b.notna()
    return bool(both.any()) and bool(np.allclose(a[both], b[both]))