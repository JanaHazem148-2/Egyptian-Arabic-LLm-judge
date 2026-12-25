"""Human-human agreement: the ceiling for any judge. Usage: python -m src.eval.human_agreement"""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

df = pd.read_csv("data/labels/raw_ratings.csv")
df["dialect"] = df["item_id"].str.extract(r"_(msa|egy)$")[0]
wide = df.pivot_table(index="item_id", columns="annotator_id", values="score", aggfunc="first")
print("items:", len(wide), "| annotators:", list(wide.columns))
print("items with all 3 ratings:", int(wide.notna().all(axis=1).sum()))

def pair_stats(w):
    rows = []
    for a, b in itertools.combinations(w.columns, 2):
        x = w[[a, b]].dropna()
        if len(x) < 5:
            continue
        rows.append({
            "pair": f"{a[-2:]}-{b[-2:]}", "n": len(x),
            "spearman": spearmanr(x[a], x[b]).statistic,
            "qwk": cohen_kappa_score(x[a].astype(int), x[b].astype(int), weights="quadratic"),
            "exact_agree": float((x[a] == x[b]).mean()),
        })
    return pd.DataFrame(rows)

def leave_one_out(w):
    """Each annotator vs the mean of the other two: comparable to judge-vs-mean-human."""
    out = []
    for a in w.columns:
        others = w.drop(columns=a).mean(axis=1)
        x = pd.concat([w[a], others], axis=1).dropna()
        out.append(spearmanr(x.iloc[:, 0], x.iloc[:, 1]).statistic)
    return float(np.mean(out))

for name, sub in [("ALL", wide)] + [
    (d.upper(), wide.loc[wide.index.str.endswith("_" + d)]) for d in ["msa", "egy"]
]:
    print(f"\n=== {name} (n={len(sub)}) ===")
    print(pair_stats(sub).round(3).to_string(index=False))
    print("leave-one-out Spearman (annotator vs mean of others):", round(leave_one_out(sub), 3))

print("\nflag_for_review rate by dialect:")
print(df.assign(flag=df["flag_for_review"].eq("yes")).groupby("dialect")["flag"].mean().round(3))
print("\nmean score by dialect:")
print(df.groupby("dialect")["score"].mean().round(3))
