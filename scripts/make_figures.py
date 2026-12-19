"""Make the paper figures from the results tables.
Usage: python scripts/make_figures.py --table results/tables/table1.csv --out results/figures
Output: results/figures/fig1_dialect_gap.png (Spearman per dialect per judge, and the MSA-minus-
Egyptian gap with its bootstrap confidence interval). Runs on any results table written by
src.eval.main_table, including the synthetic one.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/tables/table1.csv")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args(argv)
    table = pd.read_csv(args.table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_dialect = table[table["dialect"].isin(["msa", "egy"])]
    gaps = table[table["dialect"] == "gap_spearman"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    if len(per_dialect):
        pivot = per_dialect.pivot_table(index="system", columns="dialect", values="spearman")
        pivot.plot.bar(ax=ax1, legend=True)
        ax1.set_title("Spearman with human ratings")
        ax1.set_ylabel("Spearman rho")
        ax1.tick_params(axis="x", rotation=30)
    if len(gaps):
        ax2.errorbar(
            range(len(gaps)), gaps["spearman"],
            yerr=[gaps["spearman"] - gaps["gap_lo"], gaps["gap_hi"] - gaps["spearman"]],
            fmt="o", capsize=4,
        )
        ax2.axhline(0.0, color="grey", lw=0.8)
        ax2.set_xticks(range(len(gaps)))
        ax2.set_xticklabels(gaps["system"], rotation=30, ha="right")
        ax2.set_title("MSA minus Egyptian Spearman gap (95% bootstrap CI)")
    fig.tight_layout()
    fig_path = out / "fig1_dialect_gap.png"
    fig.savefig(fig_path, dpi=200)
    print(f"wrote {fig_path}")
if __name__ == "__main__":
    main()
