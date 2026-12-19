"""Run LLM judges over all items and cache the results.
Usage: python -m src.judge.run_judges --config configs/eval.yaml [--pairwise] [--limit N]
       python -m src.judge.run_judges --dry-run 10        # timed smoke test, mocked model, no GPU
Outputs: results/judge_outputs/{judge}__{variant}.jsonl (pointwise: item_id, p1..p5, expected)
         results/judge_outputs/{judge}__pairwise_{variant}.jsonl (pairwise, both orders)
Every output is cached under results/judge_cache/ keyed by (judge name, prompt hash), so re-running
skips items that were already scored with the same prompt. First test on 10 items (--dry-run 10 or
--limit 10 on the GPU) and time it before running everything.
"""
import argparse
import itertools
import time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.judge import prompts, scoring
from src.judge.cache import JsonlCache, prompt_key
from src.utils.io import (
    discover_judges, ensure_dataset, load_config, load_items, read_jsonl, write_jsonl,
)
from src.utils.seed import set_seed
JUDGE_DIR = Path("configs/judges")
def run_pairwise_both_orders(item, judge_fn):
    """Score one pair in both display orders, for the position-bias analysis.

    `item` maps "response_a"/"response_b" to the two answers (or the two rendered prompts).
    `judge_fn(first, second)` returns the probability that the judge picks the response shown FIRST.
    Returns the two order-specific probabilities and the averaged probability that A wins.
    """
    a, b = item["response_a"], item["response_b"]
    p_ab = float(judge_fn(a, b))  # A shown first
    p_ba = float(judge_fn(b, a))  # B shown first; (1 - p_ba) is again "A wins"
    return {"score_ab": p_ab, "score_ba": p_ba, "combined": (p_ab + (1.0 - p_ba)) / 2.0}
def _prob_fn(model, tok, jcfg, probs_fn=None):
    """How probabilities are obtained: from the loaded model, or from a mock for the dry run."""
    if probs_fn is not None:
        return probs_fn
    return lambda texts, ids: scoring.next_token_probs(model, tok, texts, ids, jcfg.get("max_length", 2048))
def run_pointwise(jcfg, variant, df, out_path, model=None, tok=None, probs_fn=None):
    template = prompts.load_template("pointwise", variant)
    ids = scoring.token_ids(tok, scoring.SCORE_TOKENS) if tok is not None else list(range(len(scoring.SCORE_TOKENS)))
    get_probs = _prob_fn(model, tok, jcfg, probs_fn)
    cache = JsonlCache(str(out_path) + ".cache")
    judge = jcfg["name"]
    prepared = []
    for r in df.itertuples():
        text = prompts.build_pointwise(
            template, variant, r.dialect, r.prompt, r.response, getattr(r, "reference", None)
        )
        prepared.append((r, text, prompt_key(judge, text, str(r.item_id))))
    todo = [(r, text) for r, text, key in prepared if key not in cache]
    bs = jcfg.get("batch_size", 4)
    for i in tqdm(range(0, len(todo), bs), desc=f"{judge}/{variant}"):
        batch = todo[i : i + bs]
        probs = get_probs([text for _, text in batch], ids)
        for (r, text), p in zip(batch, probs):
            row = {"key": prompt_key(judge, text, str(r.item_id)), "item_id": r.item_id}
            row.update({f"p{k+1}": float(p[k]) for k in range(5)})
            row["expected"] = scoring.expected_score(p)
            cache.put(row)
    by_item = {}
    for r in cache.rows.values():  # later entries win if the prompt changed between runs
        by_item[r["item_id"]] = r
    missing = [i for i in df["item_id"] if i not in by_item]
    if missing:
        raise ValueError(f"{len(missing)} items were not scored, e.g. {missing[:5]}")
    rows = [{k: v for k, v in by_item[i].items() if k != "key"} for i in df["item_id"]]
    write_jsonl(out_path, rows)
def run_pairwise(jcfg, variant, df, out_path, model=None, tok=None, probs_fn=None):
    """For each pair of responses to the same prompt and dialect, ask in both orders."""
    template = prompts.load_template("pairwise", "en")  # pairwise template is English-only here
    ids = scoring.token_ids(tok, scoring.AB_TOKENS) if tok is not None else [0, 1]
    get_probs = _prob_fn(model, tok, jcfg, probs_fn)
    cache = JsonlCache(str(out_path) + ".cache")
    judge = jcfg["name"]
    rows = []
    for (pid, dialect), g in df.groupby(["prompt_id", "dialect"]):
        for a, b in itertools.combinations(g.itertuples(), 2):
            def render(first, second):
                return prompts.build_pairwise(
                    template, "en", dialect, first.prompt, first.response, second.response
                )
            def judge_fn(text_first, _text_second):
                return float(get_probs([text_first], ids)[0][0])  # probability of the token "A"
            texts = {"response_a": render(a, b), "response_b": render(b, a)}
            key = prompt_key(judge, texts["response_a"] + texts["response_b"],
                             f"{pid}|{a.item_id}|{b.item_id}")
            if key in cache:
                res = cache.get(key)
            else:
                res = run_pairwise_both_orders(texts, judge_fn)
                res["key"] = key
                cache.put(res)
            for order, p_first in [(0, res["score_ab"]), (1, res["score_ba"])]:
                rows.append(
                    {
                        "pair_key": f"{pid}|{dialect}|{a.item_id}|{b.item_id}",
                        "prompt_id": pid,
                        "dialect": dialect,
                        "order": order,
                        "first_item": a.item_id if order == 0 else b.item_id,
                        "second_item": b.item_id if order == 0 else a.item_id,
                        "p_first": p_first,
                        "combined": res["combined"],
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
def mock_probs(texts, ids=None):
    """Deterministic stand-in for the model call, so the dry run needs no GPU or weights."""
    import hashlib
    width = len(ids) if ids else 5
    out = []
    for t in texts:
        digest = hashlib.sha256(str(t).encode("utf-8")).digest()
        vals = np.array([digest[i % len(digest)] for i in range(width)], dtype=float)
        p = np.exp(vals - vals.max())
        out.append(p / p.sum())
    return np.array(out)
def dry_run(n=10, config="configs/eval.yaml", out_dir="results/judge_dryrun", seed=42):
    """Timed smoke test of the judge pipeline: N toy items, mocked model call, no GPU."""
    toy = Path("data/raw/toy.jsonl")
    if toy.exists():
        items = read_jsonl(toy)
    else:  # keep the smoke test usable on a checkout without the toy file
        from scripts.make_toy_data import make_items
        items = make_items(seed=seed, n_prompts=max(2, n // 4))[0]
    df = pd.DataFrame(items).head(n)
    if "reference" not in df.columns:
        df["reference"] = ""
    cfg = load_config(config) if Path(config).exists() else {"prompt_variants": ["ar", "en"]}
    variants = [v for v in cfg.get("prompt_variants", ["ar", "en"]) if not prompts.uses_reference(v)]
    variants = variants or ["ar", "en"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    judges = discover_judges()
    start = time.perf_counter()
    for judge in judges:
        jcfg = load_config(JUDGE_DIR / f"{judge}.yaml")
        for variant in variants:
            run_pointwise(jcfg, variant, df, out / f"{judge}__{variant}.jsonl", probs_fn=mock_probs)
    elapsed = time.perf_counter() - start
    print(
        f"dry-run: {len(df)} items x {len(judges)} judge(s) x {len(variants)} prompt variant(s) "
        f"in {elapsed:.2f}s (mocked model call; no GPU or weights needed). Outputs: {out}"
    )
    return elapsed
def resolve_judges(cfg, only=None):
    """Judges to run: --judges override, else `judges` in the eval config (the same list features,
    calibration and the main table read, so every stage stays consistent). Each needs a config file."""
    names = list(only) if only else list(cfg.get("judges") or discover_judges())
    absent = [n for n in names if not (JUDGE_DIR / f"{n}.yaml").exists()]
    if absent:
        raise FileNotFoundError(f"No judge config in {JUDGE_DIR} for: {absent}")
    return names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="only the first N items (for testing)")
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--judges", nargs="+", default=None, help="run only these judge configs")
    ap.add_argument("--items", default=None,
                    help="score this items file WITHOUT labels (e.g. the unlabeled pool); needs --out-dir")
    ap.add_argument("--out-dir", default=None, help="judge output directory (default: paths.judge_outputs)")
    ap.add_argument("--allow-mock", action="store_true",
                    help="if a judge cannot be loaded, use the mocked model call. Outputs are FAKE "
                         "and a FAKE marker file is written next to them. Never use for results.")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="if the real dataset files are missing, generate a synthetic dataset (FAKE)")
    ap.add_argument("--dry-run", type=int, default=None, metavar="N",
                    help="run the judge pipeline on N toy items with a mocked model call, print the "
                         "elapsed time and exit (no GPU needed)")
    ap.add_argument("--dry-out", default="results/judge_dryrun", help="output dir for --dry-run")
    args = ap.parse_args(argv)
    set_seed(args.seed)
    if args.dry_run is not None:
        dry_run(n=args.dry_run, config=args.config, out_dir=args.dry_out, seed=args.seed)
        return
    cfg = load_config(args.config)
    if args.items:
        if not args.out_dir:
            raise SystemExit("--items needs --out-dir, so pool outputs never mix with the labeled ones")
        from src.utils.io import load_items_only
        df = load_items_only(args.items)
    else:
        cfg = ensure_dataset(cfg, allow_synthetic=args.allow_synthetic)
        df = load_items(cfg)
    if args.limit:
        df = df.head(args.limit)
    check_references(df, cfg["prompt_variants"])
    out_dir = Path(args.out_dir or cfg["paths"]["judge_outputs"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for judge in resolve_judges(cfg, args.judges):
        jcfg = load_config(JUDGE_DIR / f"{judge}.yaml")
        try:
            model, tok = scoring.load_judge(jcfg)
        except Exception as e:  # no GPU / no transformers / no bitsandbytes on this machine
            if not args.allow_mock:
                raise SystemExit(f"Judge '{judge}' could not be loaded: {e}\n"
                                 "Refusing to write fake outputs. Fix the environment (GPU, bitsandbytes, "
                                 "HF_TOKEN for gated models) or pass --allow-mock for a smoke test.")
            print(f"WARNING: judge '{judge}' not loaded ({e}); using the MOCKED model call. FAKE outputs.")
            (out_dir / "FAKE_MOCK_OUTPUTS.txt").write_text(
                "Written with --allow-mock: these judge outputs are fake. Never report them.\n", encoding="utf-8")
            model, tok = None, None
        probs_fn = None if model is not None else mock_probs
        for variant in cfg["prompt_variants"]:
            run_pointwise(jcfg, variant, df, out_dir / f"{judge}__{variant}.jsonl", model, tok, probs_fn)
        if args.pairwise:
            # The pairwise template is English-only and ignores the pointwise prompt variant, so running it
            # once per variant gave two identical files and doubled the GPU time. Run it once.
            run_pairwise(jcfg, "en", df, out_dir / f"{judge}__pairwise_en.jsonl", model, tok, probs_fn)
        del model


if __name__ == "__main__":
    main()
