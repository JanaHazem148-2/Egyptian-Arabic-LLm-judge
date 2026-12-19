"""Generate candidate responses with open instruct models (role A). The bookkeeping is unit-tested; the model call itself needs a GPU smoke test (--limit 5).

Input:  data/raw/prompts.jsonl, one row per prompt WRITTEN BY HUMANS in both varieties:
        {"prompt_id": "p001", "prompt_msa": "...", "prompt_egy": "..."}
        Optional "reference_msa" and "reference_egy" (human reference answers) are copied to each item
        as "reference", for the '_ref' judge prompt variants.
Output: data/processed/items.jsonl with two items per (prompt, generator): one MSA, one Egyptian.
Plan: the model answers the MSA prompt; then it is asked to rewrite its own answer in natural Egyptian
Arabic, so both versions have the same content. A NATIVE EGYPTIAN SPEAKER MUST REVIEW the Egyptian text
(machine rewriting is often unnatural; that would be a confound). Use several generators and sampling
temperatures so response quality varies. Check each model's licence before use.
Usage: python -m src.generate.generate_responses --model Qwen/Qwen2.5-7B-Instruct --name qwen7b --load-in-4bit --limit 5
Run once per generator with --append so the file collects all of them.
"""
import argparse
from pathlib import Path

from tqdm import tqdm

from src.utils.io import read_jsonl, write_jsonl

REWRITE = (
    "أعد كتابة النص التالي بالعامية المصرية الطبيعية مع الحفاظ على المعنى نفسه بالضبط، "
    "ولا تضف أي معلومات جديدة ولا تشرح:\n\n{text}"
)


def summarise_generation(new_ids, eos_ids, max_new_tokens):
    """Per sequence: how many tokens were generated and whether the cap cut the answer off.
    `new_ids` is the list of generated token ids (may contain padding after the first end token)."""
    eos = set(eos_ids)
    for k, t in enumerate(new_ids):
        if t in eos:
            return {"n_new_tokens": k + 1, "truncated": False}
    return {"n_new_tokens": min(len(new_ids), max_new_tokens), "truncated": len(new_ids) >= max_new_tokens}


def chat_batch(model, tok, user_texts, max_new_tokens, temperature):
    """Answer several prompts at once (left-padded). Returns [{'text', 'n_new_tokens', 'truncated'}]."""
    import torch

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
             for u in user_texts]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [tok.eos_token_id])
    res = []
    for seq in out:
        new = seq[enc["input_ids"].shape[1]:].tolist()
        info = summarise_generation(new, eos, max_new_tokens)
        res.append({"text": tok.decode(new, skip_special_tokens=True).strip(), **info})
    return res


def generate_rows(prompts, name, gen_fn, rows, save, batch_size=4, max_new_tokens=768, temperature=0.8):
    """Add two items (MSA, Egyptian rewrite) per prompt. Prompts already present for this generator in
    `rows` are skipped, so an interrupted run resumes. `save(rows)` is called after every batch."""
    done = {r["prompt_id"] for r in rows if r.get("generator") == name}
    todo = [p for p in prompts if p["prompt_id"] not in done]
    for i in tqdm(range(0, len(todo), batch_size)):
        batch = todo[i : i + batch_size]
        msa = gen_fn([p["prompt_msa"] for p in batch], max_new_tokens, temperature)
        egy = gen_fn([REWRITE.format(text=m["text"]) for m in msa], max_new_tokens, 0.3)
        for p, m, e in zip(batch, msa, egy):
            pair_id = f"{p['prompt_id']}_{name}"
            for d, g in (("msa", m), ("egy", e)):
                row = {"item_id": f"{pair_id}_{d}", "pair_id": pair_id, "prompt_id": p["prompt_id"], "dialect": d,
                       "prompt": p[f"prompt_{d}"], "response": g["text"], "generator": name,
                       "n_new_tokens": g["n_new_tokens"], "truncated": g["truncated"]}
                if p.get(f"reference_{d}"):
                    row["reference"] = p[f"reference_{d}"]
                rows.append(row)
        save(rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="short generator name stored in the items file")
    ap.add_argument("--prompts", default="data/raw/prompts.jsonl")
    ap.add_argument("--out", default="data/processed/items.jsonl")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=768,
                    help="the same value for EVERY generator; 300 cut off 49%% of answers (70%% of MSA vs 29%% of EGY)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--load-in-4bit", action="store_true", help="fits a 7B model on a 15 GB T4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--append", action="store_true",
                    help="keep the existing file; prompts already done for this generator are skipped (resume)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.utils.seed import set_seed

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {"device_map": "auto"}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    prompts = read_jsonl(args.prompts)[: args.limit]
    rows = read_jsonl(args.out) if args.append and Path(args.out).exists() else []
    gen_fn = lambda texts, n, t: chat_batch(model, tok, texts, n, t)
    rows = generate_rows(prompts, args.name, gen_fn, rows, lambda r: write_jsonl(args.out, r),
                         args.batch_size, args.max_new_tokens, args.temperature)
    mine = [r for r in rows if r["generator"] == args.name]
    cut = sum(r["truncated"] for r in mine) / max(1, len(mine))
    print(f"wrote {len(rows)} items to {args.out}; {args.name}: {cut:.1%} of answers hit the token cap")


if __name__ == "__main__":
    main()
