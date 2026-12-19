"""Join judge outputs into one feature file for the neural model.

Usage: python -m src.judge.features --config configs/eval.yaml
Output: results/features.csv with item_id, resp_len and, per judge/variant, p1..p5 and expected.
"""
import argparse
from pathlib import Path

from src.utils.io import load_config, load_items, load_judge_scores


def build_features(cfg):
    df = load_items(cfg)[["item_id", "resp_len"]].copy()
    for judge in cfg["judges"]:
        for variant in cfg["prompt_variants"]:
            s = load_judge_scores(cfg, judge, variant)
            s = s.rename(columns={c: f"{judge}_{variant}_{c}" for c in s.columns if c != "item_id"})
            df = df.merge(s, on="item_id", how="left", validate="one_to_one")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    feats = build_features(cfg)
    Path(cfg["paths"]["features"]).parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(cfg["paths"]["features"], index=False)
    print(f"wrote {cfg['paths']['features']} with {len(feats)} rows, {feats.shape[1]} columns")


if __name__ == "__main__":
    main()
