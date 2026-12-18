"""Run LLM judges over all items and cache the results.

Usage: python -m src.judge.run_judges --config configs/eval.yaml [--pairwise]
Outputs: results/judge_outputs/{judge}__{variant}.jsonl (pointwise: item_id, p1..p5, expected)
         results/judge_outputs/{judge}__pairwise_{variant}.jsonl (pairwise, both orders)
First test on 10 items (--limit 10) and time it before running everything.
"""
import argparse
import itertools
from pathlib import Path

from tqdm import tqdm

from src.judge import prompts, scoring
from src.judge.cache import JsonlCache
from src.utils.io import load_config, load_items, write_jsonl
from src.utils.seed import set_seed


def run_pointwise(model, tok, jcfg, variant, df, out_path):
    template = prompts.load_template("pointwise", variant)
    ids = scoring.token_ids(tok, scoring.SCORE_TOKENS)
    cache = JsonlCache(str(out_path) + ".cache")
    todo = [r for r in df.itertuples() if r.item_id not in cache]
    bs = jcfg.get("batch_size", 4)
    for i in tqdm(range(0, len(todo), bs), desc=f"{jcfg['name']}/{variant}"):
        batch = todo[i : i + bs]
        texts = [
            prompts.build_pointwise(template, variant, r.dialect, r.prompt, r.response,
                                    getattr(r, "reference", None))
            for r in batch
        ]
        probs = scoring.next_token_probs(model, tok, texts, ids, jcfg.get("max_length", 2048))
        for r, p in zip(batch, probs):
            row = {"key": r.item_id, "item_id": r.item_id}
            row.update({f"p{k+1}": float(p[k]) for k in range(5)})
            row["expected"] = scoring.expected_score(p)
            cache.put(row)
    rows = [{k: v for k, v in cache.get(i).items() if k != "key"} for i in df["item_id"]]
    write_jsonl(out_path, rows)


def run_pairwise(model, tok, jcfg, variant, df, out_path):
    """For each pair of responses to the same prompt and dialect, ask in both orders."""
    template = prompts.load_template("pairwise", "en")  # pairwise template is English-only here
    ids = scoring.token_ids(tok, scoring.AB_TOKENS)
    rows = []
    for (pid, dialect), g in df.groupby(["prompt_id", "dialect"]):
        for a, b in itertools.combinations(g.itertuples(), 2):
            for order, (first, second) in enumerate([(a, b), (b, a)]):
                text = prompts.build_pairwise(
                    template, "en", dialect, first.prompt, first.response, second.response
                )
                p = scoring.next_token_probs(model, tok, [text], ids, jcfg.get("max_length", 2048))[0]
                rows.append(
                    {
                        "pair_key": f"{pid}|{dialect}|{a.item_id}|{b.item_id}",
                        "prompt_id": pid,
                        "dialect": dialect,
                        "order": order,
                        "first_item": first.item_id,
                        "second_item": second.item_id,
                        "p_first": float(p[0]),
                    }
                )
    write_jsonl(out_path, rows)


def check_references(df, variants):
    """Fail before loading any model if a reference variant is asked for but items lack references."""
    if not any(prompts.uses_reference(v) for v in variants):
        return
    if "reference" not in df.columns:
        raise ValueError("A '_ref' prompt variant is configured, but items.jsonl has no 'reference' field")
    missing = df.loc[~df["reference"].fillna("").astype(str).str.strip().astype(bool), "item_id"]
    if len(missing):
        raise ValueError(f"{len(missing)} items have no reference answer, e.g. {list(missing[:5])}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N items (for testing)")
    ap.add_argument("--pairwise", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 0))
    df = load_items(cfg)
    if args.limit:
        df = df.head(args.limit)
    check_references(df, cfg["prompt_variants"])
    out_dir = Path(cfg["paths"]["judge_outputs"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for judge in cfg["judges"]:
        jcfg = load_config(f"configs/judges/{judge}.yaml")
        model, tok = scoring.load_judge(jcfg)
        for variant in cfg["prompt_variants"]:
            run_pointwise(model, tok, jcfg, variant, df, out_dir / f"{judge}__{variant}.jsonl")
            if args.pairwise:
                run_pairwise(model, tok, jcfg, variant, df, out_dir / f"{judge}__pairwise_{variant}.jsonl")
        del model


if __name__ == "__main__":
    main()
