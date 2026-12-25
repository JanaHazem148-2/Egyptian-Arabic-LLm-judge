"""Position bias of the pairwise judge, with CIs that resample prompts.

Usage: python -m src.eval.position_bias --config configs/eval.yaml [--judge qwen7b] [--split all] [--n 2000]
Reads results/judge_outputs/{judge}__pairwise_{ar,en}.jsonl. Output: results/tables/position_bias.csv

Per pair (both display orders):
  flip        : the winner changes when the two answers swap places (pairs with an exact 0.5 tie are excluded).
  first_pick  : share of the two verdicts that pick the answer shown FIRST (0.5 = no position preference).
  agree       : the order-averaged verdict (combined > 0.5) picks the answer humans scored higher
                (pairs where humans gave equal scores or the verdict is a tie are excluded).
  agree_consistent : the same, using only pairs where the verdict did not flip.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.bootstrap import summarize
from src.utils.io import load_config, load_items, read_jsonl

TOL = 1e-9


def prep_pairs(pairs, human):
    """pairs: rows with pair_key, prompt_id, dialect, order, first_item, second_item, p_first.
    human: dict item_id -> human_score. Returns one row per pair."""
    out = []
    for key, g in pairs.groupby("pair_key"):
        if len(g) != 2:
            continue
        g = g.sort_values("order")
        r0, r1 = g.iloc[0], g.iloc[1]

        def winner(r):
            return None if abs(r.p_first - 0.5) <= TOL else (r.first_item if r.p_first > 0.5 else r.second_item)

        w0, w1 = winner(r0), winner(r1)
        picks = [0.5 if w is None else float(w == r.first_item) for w, r in ((w0, r0), (w1, r1))]
        a, b = r0.first_item, r0.second_item
        comb = (r0.p_first + (1.0 - r1.p_first)) / 2.0  # probability that item a wins
        flip = np.nan if (w0 is None or w1 is None) else float(w0 != w1)
        ha, hb = human.get(a, np.nan), human.get(b, np.nan)
        agree = np.nan
        if abs(comb - 0.5) > TOL and not np.isnan(ha) and not np.isnan(hb) and ha != hb:
            agree = float((comb > 0.5) == (ha > hb))
        out.append({"pair_key": key, "prompt_id": r0.prompt_id, "dialect": r0.dialect, "flip": flip,
                    "first_pick": float(np.mean(picks)), "tie": float(w0 is None or w1 is None),
                    "agree": agree, "agree_consistent": agree if flip == 0.0 else np.nan})
    return pd.DataFrame(out)


def summarize_table(p, variant, n, seed):
    rows = []
    for dl in ["all", "msa", "egy"]:
        d = p if dl == "all" else p[p["dialect"] == dl]
        row = {"variant": variant, "dialect": dl, "n_pairs": len(d), "tie_share": d["tie"].mean()}
        for col in ["flip", "first_pick", "agree", "agree_consistent"]:
            r = summarize(d, lambda x, c=col: x[c].mean(), n=n, seed=seed)
            row.update({col: r["estimate"], f"{col}_lo": r["lo"], f"{col}_hi": r["hi"]})
        rows.append(row)
    for col in ["flip", "first_pick", "agree"]:
        r = summarize(p, lambda x, c=col: x[x.dialect == "msa"][c].mean() - x[x.dialect == "egy"][c].mean(), n=n, seed=seed)
        rows.append({"variant": variant, "dialect": f"gap_{col}(msa-egy)", col: r["estimate"],
                     f"{col}_lo": r["lo"], f"{col}_hi": r["hi"], "p_boot": r["p"]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--split", default="all", choices=["train", "dev", "test", "all"])
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    judge = args.judge or cfg["judges"][0]
    items = load_items(cfg)
    human = dict(zip(items["item_id"], items["human_score"]))
    prompt_split = dict(zip(items["prompt_id"], items["split"]))
    rows = []
    for variant in ["ar", "en"]:
        f = Path(cfg["paths"]["judge_outputs"]) / f"{judge}__pairwise_{variant}.jsonl"
        if not f.exists():
            print(f"missing {f}, skipped")
            continue
        pairs = pd.DataFrame(read_jsonl(f))
        if args.split != "all":
            pairs = pairs[pairs["prompt_id"].map(prompt_split) == args.split]
        p = prep_pairs(pairs, human)
        rows += summarize_table(p, variant, args.n, cfg["bootstrap"]["seed"])
    out = pd.DataFrame(rows)
    path = Path(cfg["paths"]["tables"]) / "position_bias.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
