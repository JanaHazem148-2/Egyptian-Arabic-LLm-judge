"""Generate candidate responses with open instruct models (role A). UNTESTED on real models.

Input:  data/raw/prompts.jsonl, one row per prompt WRITTEN BY HUMANS in both varieties:
        {"prompt_id": "p001", "prompt_msa": "...", "prompt_egy": "..."}
        Optional "reference_msa" and "reference_egy" (human reference answers) are copied to each item
        as "reference", for the '_ref' judge prompt variants.
Output: data/processed/items.jsonl with two items per (prompt, generator): one MSA, one Egyptian.
Plan: the model answers the MSA prompt; then it is asked to rewrite its own answer in natural Egyptian
Arabic, so both versions have the same content. A NATIVE EGYPTIAN SPEAKER MUST REVIEW the Egyptian text
(machine rewriting is often unnatural; that would be a confound). Use several generators and sampling
temperatures so response quality varies. Check each model's licence before use.
Usage: python -m src.generate.generate_responses --model Qwen/Qwen2.5-7B-Instruct --name qwen7b --limit 5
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


def chat(model, tok, user_text, max_new_tokens, temperature):
    import torch

    text = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="short generator name stored in the items file")
    ap.add_argument("--prompts", default="data/raw/prompts.jsonl")
    ap.add_argument("--out", default="data/processed/items.jsonl")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.utils.seed import set_seed

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
    prompts = read_jsonl(args.prompts)[: args.limit]

    rows = read_jsonl(args.out) if args.append and Path(args.out).exists() else []
    for p in tqdm(prompts):
        msa = chat(model, tok, p["prompt_msa"], args.max_new_tokens, args.temperature)
        egy = chat(model, tok, REWRITE.format(text=msa), args.max_new_tokens, 0.3)
        pair_id = f"{p['prompt_id']}_{args.name}"
        rows.append({"item_id": f"{pair_id}_msa", "pair_id": pair_id, "prompt_id": p["prompt_id"], "dialect": "msa",
                     "prompt": p["prompt_msa"], "response": msa, "generator": args.name})
        rows.append({"item_id": f"{pair_id}_egy", "pair_id": pair_id, "prompt_id": p["prompt_id"], "dialect": "egy",
                     "prompt": p["prompt_egy"], "response": egy, "generator": args.name})
        for row, d in zip(rows[-2:], ("msa", "egy")):
            if p.get(f"reference_{d}"):
                row["reference"] = p[f"reference_{d}"]
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} items to {args.out}")


if __name__ == "__main__":
    main()
