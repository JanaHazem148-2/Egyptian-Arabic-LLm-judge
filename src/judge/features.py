"""Join judge outputs into one feature file for the neural model.
Usage: python -m src.judge.features --config configs/eval.yaml
Output: results/features.csv with, per item:
  - item_id, resp_len (legacy name) and response_length (same value),
  - per judge and prompt variant: {judge}_{variant}_p1..p5 and {judge}_{variant}_expected,
  - per judge, averaged over its prompt variants: {judge}_p1..p5 (the D-5 probabilities).
If the configured dataset files are missing (fresh clone), a synthetic dataset and matching judge
outputs are generated under results/synthetic/ so the target still produces a features file; those
numbers are fake and must never be reported.
"""
import argparse
from pathlib import Path
import pandas as pd
from src.utils.io import ensure_dataset, load_config, load_items, load_judge_scores, read_jsonl
def build_feature_matrix(cache_dir, judges, items) -> pd.DataFrame:
    """Features for the fusion model straight from the cached judge outputs.

    Columns: item_id, response_length and, per judge, {judge}_p1..{judge}_p5 (probabilities over the
    scores 1-5, averaged over that judge's prompt variants). `items` may be a DataFrame or a list of
    item dicts; only item_id and the response text are used.
    """
    cache_dir = Path(cache_dir)
    df = items if isinstance(items, pd.DataFrame) else pd.DataFrame(items)
    out = pd.DataFrame({"item_id": df["item_id"].astype(str)})
    out["response_length"] = df["response"].astype(str).str.len().to_numpy()
    for judge in judges:
        frames = []
        for path in sorted(cache_dir.glob(f"{judge}__*.jsonl")):
            if "__pairwise" in path.name:
                continue
            s = pd.DataFrame(read_jsonl(path))
            cols = ["item_id"] + [f"p{k}" for k in range(1, 6)]
            if {"item_id", "p1", "p5"} <= set(s.columns):
                frames.append(s[cols])
        if not frames:
            continue
        m = pd.concat(frames, ignore_index=True).groupby("item_id", as_index=False).mean()
        m.columns = ["item_id"] + [f"{judge}_p{k}" for k in range(1, 6)]
        out = out.merge(m, on="item_id", how="left")
    return out
def build_features_for_items(items, cfg, judge_outputs=None):
    """Feature table for any items frame (labeled set or unlabeled pool) from cached judge outputs."""
    out_dir = Path(judge_outputs or cfg["paths"]["judge_outputs"])
    df = items[["item_id", "resp_len"]].copy()
    for judge in cfg["judges"]:
        for variant in cfg["prompt_variants"]:
            s = pd.DataFrame(read_jsonl(out_dir / f"{judge}__{variant}.jsonl"))
            s = s.rename(columns={c: f"{judge}_{variant}_{c}" for c in s.columns if c != "item_id"})
            df = df.merge(s, on="item_id", how="left", validate="one_to_one")
    matrix = build_feature_matrix(out_dir, cfg["judges"], items)
    df = df.merge(matrix.drop(columns=["response_length"]), on="item_id", how="left", validate="one_to_one")
    df["response_length"] = df["resp_len"]
    return df


def build_features(cfg):
    return build_features_for_items(load_items(cfg), cfg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--items", default=None, help="items file without labels (unlabeled pool)")
    ap.add_argument("--judge-outputs", default=None, help="judge output dir (needed with --items)")
    ap.add_argument("--out", default=None, help="features file to write (needed with --items)")
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args(argv)
    from src.utils.seed import set_seed
    set_seed(args.seed)
    cfg = load_config(args.config)
    if args.items:
        if not (args.judge_outputs and args.out):
            raise SystemExit("--items needs --judge-outputs and --out")
        from src.utils.io import load_items_only
        feats = build_features_for_items(load_items_only(args.items), cfg, args.judge_outputs)
        out = args.out
    else:
        # `make features` and `make all` are meant to run on a fresh clone, so synthetic data stays the default here
        cfg = ensure_dataset(cfg, allow_synthetic=True)
        feats = build_features(cfg)
        out = cfg["paths"]["features"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(out, index=False)
    print(f"wrote {out} with {len(feats)} rows, {feats.shape[1]} columns")


if __name__ == "__main__":
    main()
