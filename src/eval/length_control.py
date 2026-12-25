"""Length control: how much does response length explain? Usage: python -m src.eval.length_control"""
import numpy as np
from scipy.stats import spearmanr
from src.utils.io import load_config, load_items, load_judge_scores

cfg = load_config("configs/eval.yaml")
df = load_items(cfg)
df["len"] = df["response"].str.len()
df["has_cjk"] = df["response"].str.contains(r"[\u4e00-\u9fff]", regex=True)
df["says_egy"] = df["response"].str.contains("بالعامية المصرية", regex=False)

print("share of responses with Chinese characters:", round(df["has_cjk"].mean(), 3))
print("share saying 'بالعامية المصرية' (egy only):", round(df[df.dialect == "egy"]["says_egy"].mean(), 3))
print("generator counts:", df["generator"].value_counts().to_dict())

for variant in ["ar", "en"]:
    s = load_judge_scores(cfg, "qwen7b", variant)[["item_id", "expected"]]
    d = df.merge(s, on="item_id")
    print(f"\n--- prompt variant: {variant} ---")
    for dial in ["msa", "egy"]:
        g = d[d.dialect == dial]
        print(dial,
              "| len vs human:", round(spearmanr(g["len"], g["human_score"]).statistic, 3),
              "| len vs judge:", round(spearmanr(g["len"], g["expected"]).statistic, 3),
              "| judge vs human:", round(spearmanr(g["expected"], g["human_score"]).statistic, 3))
    print("CJK present -> mean human:", round(d[d.has_cjk].human_score.mean(), 3),
          "| absent:", round(d[~d.has_cjk].human_score.mean(), 3))
    print("CJK present -> mean judge:", round(d[d.has_cjk].expected.mean(), 3),
          "| absent:", round(d[~d.has_cjk].expected.mean(), 3))
    print("by generator, judge vs human:")
    for gen, gg in d.groupby("generator"):
        print("  ", gen, "n=", len(gg), "spearman=", round(spearmanr(gg["expected"], gg["human_score"]).statistic, 3),
              "mean judge=", round(gg["expected"].mean(), 3), "mean human=", round(gg["human_score"].mean(), 3))
