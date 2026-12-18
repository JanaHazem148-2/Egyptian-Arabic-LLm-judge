"""Fit the calibration baselines on the dev split and write predictions for every item.
Usage: python -m src.calibrate.run_calibration --config configs/eval.yaml
Reads configs/calibration/calibration.yaml. Output: results/predictions/{method}.csv (item_id, pred).
"""
import argparse
from pathlib import Path
from src.calibrate.baselines import fit_calibrators, predict
from src.utils.io import ensure_dataset, load_config, load_items, load_judge_scores
from src.utils.seed import set_seed
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--cal-config", default="configs/calibration/calibration.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    set_seed(args.seed)
    cfg = ensure_dataset(load_config(args.config))
    ccfg = load_config(args.cal_config)
    df = load_items(cfg)
    s = load_judge_scores(cfg, ccfg["judge"], ccfg["prompt_variant"])[["item_id", "expected"]]
    df = df.merge(s, on="item_id", how="inner", validate="one_to_one")
    dev = df[df["split"] == "dev"]
    fitted = fit_calibrators(dev, "expected")
    out_dir = Path(cfg["paths"]["predictions"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in ccfg["methods"]:
        pred = predict(method, df, fitted, "expected")
        out = df[["item_id"]].copy()
        out["pred"] = pred
        out.to_csv(out_dir / f"{method}.csv", index=False)
        print(f"wrote {out_dir / (method + '.csv')}")
if __name__ == "__main__":
    main()
