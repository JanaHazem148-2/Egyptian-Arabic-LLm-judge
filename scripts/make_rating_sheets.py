"""Build one blank rating sheet per annotator from the generated items.

Usage: python scripts/make_rating_sheets.py --items data/processed/items.jsonl --annotators ann1 ann2 ann3

Writes data/labels/rating_sheets/rating_sheet_<annotator>.csv with columns
item_id, prompt, response, score, flag_for_review, comment. Each annotator gets the rows in a different
random order. The generator name, dialect and any judge score are NOT shown, so ratings stay blind.
Plan from docs/annotation_guidelines.md: `--pilot-n 20` makes pilot_sheet_<ann>.csv, the same 20 items for EVERYONE
(stratified by generator and dialect), and `--per-item 2` gives every other item to exactly 2 annotators
(balanced loads) instead of to everyone. Without these two flags every annotator gets every item.
The item_id in a sheet is an OPAQUE id (R + 8 hex characters): the real ids (P029_qwen3b_msa) would reveal the
generator and the dialect. `id_map.csv` in the same folder maps them back; collect_rating_sheets.py reads it.
KEEP id_map.csv PRIVATE: never send it to annotators.
Annotators fill `score` (1-5, see docs/annotation_guidelines.md); `flag_for_review` and `comment` are optional.
Use anonymous ids (ann1, ann2, ...) only.
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from src.utils.io import read_jsonl


def opaque_id(item_id, seed):
    """Stable id that hides generator and dialect (real ids look like P029_qwen3b_msa)."""
    return "R" + hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:8]


def assign_with_existing(item_ids, annotators, per_item, existing):
    """Give every item enough NEW ratings to reach `per_item`, never to someone who already rated it, keeping
    each annotator's total load (existing + new) as equal as possible. Returns {annotator: [item_id]}."""
    have = {}
    for r in existing.itertuples():
        have.setdefault(r.item_id, set()).add(r.annotator_id)
    unknown = set(existing["annotator_id"]) - set(annotators)
    if unknown:
        raise SystemExit(f"existing ratings by unknown annotators: {sorted(unknown)}")
    load = {a: int((existing["annotator_id"] == a).sum()) for a in annotators}
    out = {a: [] for a in annotators}
    for item in item_ids:
        done = have.get(item, set())
        need = per_item - len(done)
        cands = sorted((a for a in annotators if a not in done), key=lambda a: (load[a], annotators.index(a)))
        for a in cands[: max(0, need)]:
            out[a].append(item)
            load[a] += 1
    return out


def write_id_map(out, item_ids, seed):
    rows = sorted((opaque_id(i, seed), i) for i in item_ids)
    if len({o for o, _ in rows}) != len(rows):
        raise SystemExit("opaque id collision; change --seed")
    pd.DataFrame(rows, columns=["sheet_id", "item_id"]).to_csv(Path(out) / "id_map.csv", index=False)
    print(f"wrote {Path(out) / 'id_map.csv'} (PRIVATE: do not send to annotators)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/processed/items.jsonl")
    ap.add_argument("--out-dir", default="data/labels/rating_sheets")
    ap.add_argument("--annotators", nargs="+", default=["ann1", "ann2", "ann3"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pilot-n", type=int, default=0, help="items every annotator rates first (guideline pilot)")
    ap.add_argument("--per-item", type=int, default=None, help="each non-pilot item goes to this many annotators")
    ap.add_argument("--existing", default=None,
                    help="ratings already collected (CSV with item_id, annotator_id). Those items need only "
                         "(per-item minus existing) more ratings, never from the same annotator. Needs --per-item")
    args = ap.parse_args(argv)
    for a in args.annotators:
        if not re.fullmatch(r"ann\d+", a):
            raise SystemExit(f"annotator id '{a}' is not anonymous; use ann1, ann2, ...")
    items = pd.DataFrame(read_jsonl(args.items))
    need = {"item_id", "prompt", "response"}
    if not need <= set(items.columns):
        raise SystemExit(f"{args.items} lacks columns {sorted(need - set(items.columns))}")
    n = len(args.annotators)
    if args.per_item is not None and not 1 <= args.per_item <= n:
        raise SystemExit(f"--per-item must be between 1 and the number of annotators ({n})")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["item_id", "prompt", "response"]
    shown = set()

    def write(frame, a, k, name):
        sheet = frame[cols].sample(frac=1.0, random_state=args.seed + k)       # own random order per annotator
        shown.update(sheet["item_id"])
        sheet = sheet.assign(item_id=sheet["item_id"].map(lambda i: opaque_id(i, args.seed)))
        sheet.assign(score="", flag_for_review="", comment="").to_csv(
            out / f"{name}_{a}.csv", index=False, encoding="utf-8-sig")

    main_items = items
    if args.pilot_n:
        strata = [g for _, g in items.groupby(["generator", "dialect"])] if {"generator", "dialect"} <= set(items.columns) else [items]
        per = max(1, args.pilot_n // len(strata))
        pilot = pd.concat([g.sample(min(per, len(g)), random_state=args.seed) for g in strata]).head(args.pilot_n)
        for k, a in enumerate(args.annotators):
            write(pilot, a, k, "pilot_sheet")
        main_items = items[~items["item_id"].isin(pilot["item_id"])]
        print(f"pilot: {len(pilot)} items, the same for all {n} annotators")
    shuffled = main_items.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.existing:
        if args.per_item is None:
            raise SystemExit("--existing needs --per-item")
        mine_by = assign_with_existing(shuffled["item_id"].tolist(), args.annotators, args.per_item,
                                       pd.read_csv(args.existing, encoding="utf-8-sig"))
        for k, a in enumerate(args.annotators):
            mine = shuffled[shuffled["item_id"].isin(mine_by[a])]
            write(mine, a, k, "rating_sheet")
            print(f"{a}: {len(mine)} items to rate")
        write_id_map(out, shown, args.seed)
        return
    for k, a in enumerate(args.annotators):
        if args.per_item is None:
            mine = shuffled
        else:   # item i goes to annotators i, i+1, ..., i+per_item-1 (mod n): equal loads
            keep = [(k - i) % n < args.per_item for i in range(len(shuffled))]
            mine = shuffled[keep]
        write(mine, a, k, "rating_sheet")
        print(f"{a}: {len(mine)} items")
    write_id_map(out, shown, args.seed)


if __name__ == "__main__":
    main()
