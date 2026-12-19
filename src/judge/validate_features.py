"""Check a features file against the contract that Role D (fusion model), the calibration baselines
and the main table rely on, before anyone trains on it.

Usage: python -m src.judge.validate_features --config configs/eval.yaml [--features PATH] [--items PATH]

Contract, per judge J in `judges` and variant V in `prompt_variants` of the eval config:
  item_id, resp_len, response_length,
  J_V_p1..J_V_p5, J_V_expected        (per prompt variant)
  J_p1..J_p5                           (averaged over variants)
Rules: one row per item_id, no NaN, probabilities in [0, 1] summing to 1, expected = sum(k * p_k),
resp_len == response_length. Exits non-zero on any violation, and when the file looks synthetic.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import SYNTHETIC_MARKER, load_config, read_jsonl


def expected_columns(judges, variants):
    cols = ["item_id", "resp_len", "response_length"]
    for j in judges:
        for v in variants:
            cols += [f"{j}_{v}_p{k}" for k in range(1, 6)] + [f"{j}_{v}_expected"]
        cols += [f"{j}_p{k}" for k in range(1, 6)]
    return cols


def validate(df, judges, variants, item_ids=None, tol=1e-3):
    """Return a list of problems (empty list = file is valid)."""
    errs = []
    missing = [c for c in expected_columns(judges, variants) if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df["item_id"].duplicated().any():
        errs.append("duplicate item_id rows")
    num = df.drop(columns=["item_id"])
    if num.isna().any().any():
        errs.append(f"NaN values in: {sorted(num.columns[num.isna().any()])}")
        return errs
    if not np.array_equal(df["resp_len"].to_numpy(), df["response_length"].to_numpy()):
        errs.append("resp_len and response_length differ")
    groups = [(f"{j}_{v}_", f"{j}_{v}_expected") for j in judges for v in variants] + [(f"{j}_", None) for j in judges]
    for prefix, exp_col in groups:
        p = df[[f"{prefix}p{k}" for k in range(1, 6)]].to_numpy(float)
        if (p < -tol).any() or (p > 1 + tol).any():
            errs.append(f"{prefix}p1..p5 outside [0, 1]")
        if not np.allclose(p.sum(axis=1), 1.0, atol=tol):
            errs.append(f"{prefix}p1..p5 do not sum to 1")
        if exp_col and not np.allclose(p @ np.arange(1, 6), df[exp_col].to_numpy(float), atol=tol):
            errs.append(f"{exp_col} is not the expectation of {prefix}p1..p5")
    if item_ids is not None:
        ids, have = set(map(str, item_ids)), set(df["item_id"].astype(str))
        if ids - have:
            errs.append(f"{len(ids - have)} items have no features, e.g. {sorted(ids - have)[:3]}")
        if have - ids:
            errs.append(f"{len(have - ids)} feature rows match no item, e.g. {sorted(have - ids)[:3]}")
    return errs


def looks_synthetic(df, features_path):
    """Toy/synthetic features must never feed a reported result."""
    ids = df["item_id"].astype(str)
    return bool(ids.str.contains("toy", case=False).any() or SYNTHETIC_MARKER.exists()
                or (Path(features_path).parent / "synthetic").exists())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--features", default=None)
    ap.add_argument("--items", default=None, help="items file whose item_ids must all be covered")
    ap.add_argument("--judge-outputs", default=None, help="judge output dir to check for the FAKE marker "
                                                          "(default: paths.judge_outputs of the config)")
    ap.add_argument("--allow-synthetic", action="store_true", help="accept toy/synthetic features (code tests)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    path = args.features or cfg["paths"]["features"]
    df = pd.read_csv(path)
    if args.items and not Path(args.items).exists():
        sys.exit(f"INVALID: items file {args.items} not found (role A has not delivered the real items yet)")
    ids = [r["item_id"] for r in read_jsonl(args.items)] if args.items else None
    errs = validate(df, cfg["judges"], cfg["prompt_variants"], ids)
    if looks_synthetic(df, path) and not args.allow_synthetic:
        errs.append("features look SYNTHETIC/TOY (item ids or results/synthetic marker); never train or report on them")
    jdir = Path(args.judge_outputs or cfg["paths"]["judge_outputs"])
    if (jdir / "FAKE_MOCK_OUTPUTS.txt").exists() and not args.allow_synthetic:
        errs.append(f"{jdir} holds FAKE_MOCK_OUTPUTS.txt: the judge outputs came from a mocked model")
    if errs:
        print(f"INVALID {path}:\n  - " + "\n  - ".join(errs))
        sys.exit(1)
    print(f"OK {path}: {len(df)} rows, {df.shape[1]} columns, judges={cfg['judges']}, variants={cfg['prompt_variants']}")


if __name__ == "__main__":
    main()
