"""Main results table: reliability per system and dialect, with bootstrap confidence intervals.

Usage: python -m src.eval.main_table --config configs/eval.yaml [--split test]
Systems: every judge/prompt-variant in the config (raw judge score), plus every CSV in
results/predictions/ (calibration baselines, neural model). Files named *_seed<N>.csv are also
aggregated into one 'mean +- std over seeds' row.
Output: results/tables/table1.csv
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.bootstrap import summarize
from src.eval.metrics import all_metrics, mean_bias, spearman
from src.utils.io import ensure_dataset, load_config, load_items, load_judge_scores
from src.utils.seed import set_seed


def _systems(cfg, df):
    """Yield (system_name, dataframe with a 'score' column)."""
    for judge in cfg["judges"]:
        for variant in cfg["prompt_variants"]:
            s = load_judge_scores(cfg, judge, variant)[["item_id", "expected"]]
            yield f"judge:{judge}/{variant}", df.merge(s, on="item_id").rename(columns={"expected": "score"})
    pred_dir = Path(cfg["paths"]["predictions"])
    for f in sorted(pred_dir.glob("*.csv")) if pred_dir.exists() else []:
        p = pd.read_csv(f).rename(columns={"pred": "score"})
        yield f.stem, df.merge(p, on="item_id")


def build_table(cfg, split="test"):
    df = load_items(cfg)
    if split != "all":
        df = df[df["split"] == split]
    n_boot = cfg["bootstrap"]["n"]
    seed = cfg["bootstrap"]["seed"]
    rows = []
    for name, d in _systems(cfg, df):
        d = d.dropna(subset=["score"])
        for dialect in ["msa", "egy"]:
            g = d[d["dialect"] == dialect]
            m = all_metrics(g, "score")
            ci = summarize(g, lambda x: spearman(x["human_score"], x["score"]), n=n_boot, seed=seed)
            rows.append(
                {"system": name, "dialect": dialect, **m, "spearman_lo": ci["lo"], "spearman_hi": ci["hi"]}
            )
        # dialect gaps (MSA minus Egyptian), bootstrapped over prompts so the pairs stay together
        def gap_sp(x):
            a, b = x[x["dialect"] == "msa"], x[x["dialect"] == "egy"]
            return spearman(a["human_score"], a["score"]) - spearman(b["human_score"], b["score"])

        def gap_bias(x):
            a, b = x[x["dialect"] == "msa"], x[x["dialect"] == "egy"]
            return mean_bias(a["human_score"], a["score"]) - mean_bias(b["human_score"], b["score"])

        for label, fn in [("gap_spearman", gap_sp), ("gap_bias", gap_bias)]:
            r = summarize(d, fn, n=n_boot, seed=seed)
            rows.append(
                {"system": name, "dialect": label, "n": len(d), "spearman": r["estimate"] if label == "gap_spearman" else np.nan,
                 "bias": r["estimate"] if label == "gap_bias" else np.nan,
                 "gap_lo": r["lo"], "gap_hi": r["hi"], "gap_p": r["p"]}
            )
    table = pd.DataFrame(rows)

    # aggregate seed files: mean and std of the point estimates over seeds
    base = table["system"].str.replace(r"_seed\d+$", "", regex=True)
    seeded = table[base != table["system"]].copy()
    if len(seeded):
        seeded["system"] = base[seeded.index]
        agg = (
            seeded.groupby(["system", "dialect"])[["spearman", "kendall", "qwk", "bias"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        agg["system"] = agg["system"] + " (mean/std over seeds)"
        table = pd.concat([table, agg], ignore_index=True)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    cfg = ensure_dataset(load_config(args.config))
    set_seed(args.seed)
    table = build_table(cfg, args.split)
    out = Path(cfg["paths"]["tables"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table1.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(table)
    print(f"wrote {out / 'table1.csv'}")


if __name__ == "__main__":
    main()
