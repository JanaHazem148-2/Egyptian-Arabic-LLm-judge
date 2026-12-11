"""Make FAKE data so the whole pipeline can be tested without GPUs or annotators.

Usage: python scripts/make_toy_data.py --out toy --seed 0
Writes toy/ items, labels, split, judge outputs and toy/eval_toy.yaml. Never use this for results.
In the toy data the judge is built to be more generous and noisier on Egyptian Arabic, so the
pipeline has a gap to find. That is an assumption of the generator, not a finding.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def probs_around(mu, sd=0.8):
    k = np.arange(1, 6)
    p = np.exp(-((k - mu) ** 2) / (2 * sd**2))
    return p / p.sum()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-prompts", type=int, default=60)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "judge_outputs").mkdir(parents=True, exist_ok=True)

    generators = ["toy-a", "toy-b"]
    items, labels = [], []
    judge = {"ar": [], "en": []}
    for p in range(args.n_prompts):
        pid = f"p{p:03d}"
        for g in generators:
            quality = float(np.clip(rng.normal(3.2, 1.0), 1, 5))
            for dialect in ["msa", "egy"]:
                iid = f"{pid}_{g}_{dialect}"
                length = int(rng.integers(40, 400))
                items.append(
                    {
                        "item_id": iid,
                        "pair_id": f"{pid}_{g}",
                        "prompt_id": pid,
                        "dialect": dialect,
                        "prompt": f"toy prompt {p}",
                        "response": "x" * length,
                        "generator": g,
                    }
                )
                human = float(np.clip(quality + rng.normal(0, 0.4), 1, 5))
                labels.append({"item_id": iid, "human_score": round(human, 2), "n_annotators": 3})
                noise = 0.4 if dialect == "msa" else 0.9
                bias = 0.1 if dialect == "msa" else 0.5
                for variant in ["ar", "en"]:
                    mu = float(np.clip(quality + bias + rng.normal(0, noise), 1, 5))
                    pr = probs_around(mu)
                    row = {"item_id": iid, **{f"p{k+1}": float(pr[k]) for k in range(5)}}
                    row["expected"] = float((pr * np.arange(1, 6)).sum())
                    judge[variant].append(row)

    prompts = [f"p{p:03d}" for p in range(args.n_prompts)]
    rng.shuffle(prompts)
    n = len(prompts)
    split = {
        "train": sorted(prompts[: int(0.6 * n)]),
        "dev": sorted(prompts[int(0.6 * n) : int(0.8 * n)]),
        "test": sorted(prompts[int(0.8 * n) :]),
    }

    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(out / "items.jsonl", items)
    dump(out / "labels.jsonl", labels)
    (out / "split_v1.json").write_text(json.dumps(split), encoding="utf-8")
    for variant, rows in judge.items():
        dump(out / "judge_outputs" / f"toyjudge__{variant}.jsonl", rows)

    cfg = {
        "seed": args.seed,
        "paths": {
            "items": str(out / "items.jsonl"),
            "labels": str(out / "labels.jsonl"),
            "split": str(out / "split_v1.json"),
            "judge_outputs": str(out / "judge_outputs"),
            "features": str(out / "features.csv"),
            "predictions": str(out / "predictions"),
            "tables": str(out / "tables"),
        },
        "judges": ["toyjudge"],
        "prompt_variants": ["ar", "en"],
        "bootstrap": {"n": 200, "seed": 0},
    }
    (out / "eval_toy.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cal = {"methods": ["raw", "global_isotonic", "per_dialect_isotonic", "length_only"],
           "judge": "toyjudge", "prompt_variant": "ar"}
    (out / "calibration_toy.yaml").write_text(yaml.safe_dump(cal), encoding="utf-8")
    print(f"wrote toy data to {out}/ ({len(items)} items). FAKE DATA: for testing the pipeline only.")


if __name__ == "__main__":
    main()
