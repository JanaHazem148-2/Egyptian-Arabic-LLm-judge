"""Load AraDiCE (QCRI/AraDiCE) from Hugging Face and turn it into MSA/Egyptian prompt pairs.

AraDiCE has MSA and Egyptian (EGY) versions of QA benchmarks plus a cultural set (Mousi et al., 2024). It has NO
quality ratings, so it is a source of real prompts (and gold answers), not of labels. Uses here:
  * extra prompts to generate responses for, or
  * the prompt source of the unlabeled pool for pseudo-label pretraining (role D).
Its prompt ids start with "A", so they can never collide with the team's own "P001"-style ids.

NOT RUN AGAINST THE REAL DATASET (the build sandbox cannot reach huggingface.co). The subset names and column names
of QCRI/AraDiCE were not verified, so nothing is guessed: run --inspect first, then pass the subset and column names.

  python -m src.data.aradice --inspect                      # list subsets, splits, columns, one example row
  python -m src.data.aradice --inspect --config <subset>
  python -m src.data.aradice --msa-config <msa subset> --egy-config <egy subset> --split test --n 300
  python -m src.data.aradice --config <one subset> --msa-col <col> --egy-col <col> --n 300   # both in one subset
Then: python -m src.generate.generate_responses --prompts data/raw/prompts_aradice.jsonl --out data/processed/unlabeled_items.jsonl ...
Check the dataset card's licence before use or redistribution and record it in data/provenance_and_consent_checklist.csv.
"""
import argparse
from pathlib import Path

import numpy as np

from src.utils.io import write_jsonl

DATASET_ID = "QCRI/AraDiCE"
QUESTION_COLS = ["question", "Question", "prompt", "query", "instruction", "input", "text", "sentence", "goal"]
ANSWER_COLS = ["answer", "Answer", "output", "response", "target", "label"]
ID_COLS = ["id", "ID", "idx", "index", "qid", "question_id"]


def load_aradice(config=None, loader=None, **kwargs):
    """``load_dataset("QCRI/AraDiCE")`` as in the dataset card; pass ``config`` for one subset.

    ``loader`` is a stand-in for ``datasets.load_dataset`` (used by the tests).
    """
    if loader is None:
        from datasets import load_dataset as loader
    try:
        return loader(DATASET_ID, config, **kwargs) if config else loader(DATASET_ID, **kwargs)
    except ValueError as e:  # datasets raises ValueError when a repo has several subsets and none is named
        if config is None and "config" in str(e).lower():
            raise ValueError(f"{DATASET_ID} has several subsets; pass one. Run with --inspect to list them. ({e})") from e
        raise


def list_configs():
    from datasets import get_dataset_config_names

    return get_dataset_config_names(DATASET_ID)


def describe(ds, max_chars=160):
    """{split: {'rows': n, 'columns': [...], 'example': {...}}} for a DatasetDict (or a dict of datasets)."""
    out = {}
    for split, d in ds.items():
        ex = d[0] if len(d) else {}
        out[split] = {"rows": len(d), "columns": list(d.column_names),
                      "example": {k: str(v)[:max_chars] for k, v in ex.items()}}
    return out


def pick_column(columns, candidates, override=None, what="column"):
    if override:
        if override not in columns:
            raise KeyError(f"{what} {override!r} not in columns {list(columns)}")
        return override
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(f"cannot guess the {what} from columns {list(columns)}; pass it explicitly")


def _clean(x):
    return " ".join(str(x).split()) if x is not None else ""


def build_pairs(msa_rows, egy_rows, msa_q, egy_q, msa_id=None, egy_id=None, msa_a=None, egy_a=None):
    """Pair MSA and Egyptian rows. Returns (pairs, report).

    Pairing is by id when both sides have an id column whose values match; otherwise by row position, which is
    only allowed when both sides have the same length. Pairs with an empty side are dropped and counted. Pairs where
    the two texts are identical are KEPT but counted, because a prompt that is the same in both varieties adds no
    dialect contrast and a high count suggests the subsets are not what you think they are.
    """
    report = {"msa_rows": len(msa_rows), "egy_rows": len(egy_rows), "paired_by": None, "dropped_empty": 0,
              "identical_text": 0, "dropped_unmatched": 0}
    if msa_id and egy_id:
        egy_by_id = {str(r[egy_id]): (i, r) for i, r in enumerate(egy_rows)}
        matches = [(i, r, egy_by_id[str(r[msa_id])]) for i, r in enumerate(msa_rows) if str(r[msa_id]) in egy_by_id]
        report["paired_by"] = "id"
        report["dropped_unmatched"] = len(msa_rows) - len(matches)
        if not matches:
            raise ValueError("the id columns share no values; the subsets cannot be paired by id")
        triples = [(i, m, e) for i, m, (_, e) in matches]
    else:
        if len(msa_rows) != len(egy_rows):
            raise ValueError(f"no shared id and different lengths ({len(msa_rows)} vs {len(egy_rows)}): cannot pair by position")
        report["paired_by"] = "row_position"
        triples = [(i, m, e) for i, (m, e) in enumerate(zip(msa_rows, egy_rows))]
    pairs = []
    for i, m, e in triples:
        pm, pe = _clean(m[msa_q]), _clean(e[egy_q])
        if not pm or not pe:
            report["dropped_empty"] += 1
            continue
        report["identical_text"] += int(pm == pe)
        pair = {"source_row": i, "prompt_msa": pm, "prompt_egy": pe}
        if msa_a and egy_a:
            pair["reference_msa"], pair["reference_egy"] = _clean(m[msa_a]), _clean(e[egy_a])
        pairs.append(pair)
    report["pairs"] = len(pairs)
    return pairs, report


def to_records(pairs, n=None, seed=0, max_chars=600, prefix="A", source="AraDiCE", subset=""):
    """Sample ``n`` pairs reproducibly. Ids come from the source row (A00042), so they do not depend on the sample."""
    pool = [p for p in pairs if max(len(p["prompt_msa"]), len(p["prompt_egy"])) <= max_chars]
    if n is not None and n < len(pool):
        idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
        pool = [pool[i] for i in sorted(idx)]
    return [{"prompt_id": f"{prefix}{p['source_row']:05d}", **{k: v for k, v in p.items() if k != "source_row"},
             "source": source, "source_subset": subset, "source_row": p["source_row"]} for p in pool]


def rows_of(ds, split):
    if split not in ds:
        raise KeyError(f"split {split!r} not in {list(ds)}")
    return [dict(r) for r in ds[split]]


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inspect", action="store_true", help="print subsets, splits, columns and an example, then stop")
    ap.add_argument("--config", help="one subset holding both varieties as two columns (use with --msa-col/--egy-col)")
    ap.add_argument("--msa-config")
    ap.add_argument("--egy-config")
    ap.add_argument("--split", default="test")
    ap.add_argument("--msa-col", help="question column of the MSA side (guessed from common names if omitted)")
    ap.add_argument("--egy-col")
    ap.add_argument("--id-col", help="id column present in both subsets, to pair by id instead of row position")
    ap.add_argument("--with-reference", action="store_true", help="copy the answer column as reference_msa/reference_egy")
    ap.add_argument("--answer-col")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max-chars", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/raw/prompts_aradice.jsonl")
    args = ap.parse_args(argv)

    if args.inspect:
        if args.config or args.msa_config:
            for c in filter(None, [args.config, args.msa_config, args.egy_config]):
                print(c, describe(load_aradice(c, loader)))
        else:
            try:
                print(describe(load_aradice(None, loader)))
            except ValueError as e:
                print(e)
                print("subsets:", list_configs())
        return

    if args.config:
        ds = load_aradice(args.config, loader)
        rows = rows_of(ds, args.split)
        cols = list(rows[0])
        mq, eq = pick_column(cols, [], args.msa_col, "MSA column"), pick_column(cols, [], args.egy_col, "Egyptian column")
        pairs, report = build_pairs(rows, rows, mq, eq, msa_a=None, egy_a=None)
        subset = args.config
    else:
        if not (args.msa_config and args.egy_config):
            raise SystemExit("give --msa-config and --egy-config (or --config with --msa-col/--egy-col); run --inspect first")
        msa, egy = rows_of(load_aradice(args.msa_config, loader), args.split), rows_of(load_aradice(args.egy_config, loader), args.split)
        mq = pick_column(list(msa[0]), QUESTION_COLS, args.msa_col, "MSA question column")
        eq = pick_column(list(egy[0]), QUESTION_COLS, args.egy_col, "Egyptian question column")
        ma = ea = None
        if args.with_reference:
            ma = pick_column(list(msa[0]), ANSWER_COLS, args.answer_col, "answer column")
            ea = pick_column(list(egy[0]), ANSWER_COLS, args.answer_col, "answer column")
        idc = args.id_col if args.id_col and args.id_col in msa[0] and args.id_col in egy[0] else None
        if args.id_col and not idc:
            raise SystemExit(f"--id-col {args.id_col!r} is not in both subsets")
        pairs, report = build_pairs(msa, egy, mq, eq, idc, idc, ma, ea)
        subset = f"{args.msa_config}|{args.egy_config}"
    print("report:", report)
    if report["pairs"] and report["identical_text"] / report["pairs"] > 0.2:
        print("WARNING: more than 20% of pairs have identical MSA and Egyptian text; check the subsets.")
    records = to_records(pairs, args.n, args.seed, args.max_chars, subset=subset)
    write_jsonl(args.out, records)
    print(f"wrote {len(records)} prompt pairs to {Path(args.out)}")


if __name__ == "__main__":
    main()
