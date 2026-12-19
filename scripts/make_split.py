"""Split by PROMPT (not by item), so the MSA and Egyptian versions of a prompt never end up in different splits.

Usage: python scripts/make_split.py --items data/processed/items.jsonl --out data/splits/split_v1.json --seed 0
Freeze this file (Day 15) before anyone looks at test results, and never regenerate it afterwards.
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # so "src" is importable when run directly

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.io import read_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/processed/items.jsonl")
    ap.add_argument("--prompts", default=None,
                    help="split straight from the prompt file (data/raw/prompts.jsonl). The split only depends on "
                         "prompt_id, so it can be frozen BEFORE responses or ratings exist")
    ap.add_argument("--out", default="data/splits/split_v1.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.6, 0.2, 0.2], help="train dev test")
    args = ap.parse_args(argv)

    prompts = sorted({r["prompt_id"] for r in read_jsonl(args.prompts or args.items)})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(prompts)
    n = len(prompts)
    a = int(round(args.fractions[0] * n))
    b = a + int(round(args.fractions[1] * n))
    split = {"train": sorted(prompts[:a]), "dev": sorted(prompts[a:b]), "test": sorted(prompts[b:])}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in split.items()}, "prompts ->", args.out)


if __name__ == "__main__":
    main()
