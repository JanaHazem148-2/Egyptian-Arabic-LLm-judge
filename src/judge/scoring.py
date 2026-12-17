"""Judge scoring from next-token probabilities.

The judge is never asked to generate text. We build a prompt that ends right before the answer
and read the probability the model gives to each score token (1-5) or each letter (A/B).
This is deterministic, so there is no seed variation to average over.
"""
import numpy as np

SCORE_TOKENS = ("1", "2", "3", "4", "5")
AB_TOKENS = ("A", "B")


def expected_score(probs) -> float:
    """Expected value of the 1-5 distribution (probs are renormalised over the 5 tokens)."""
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    return float((p * np.arange(1, 6)).sum())


def load_judge(cfg):
    """Load a causal LM and tokenizer from a judge config (needs transformers, a GPU for 7B)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto"}
    if cfg.get("load_in_4bit", False):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
        )
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **kwargs)
    model.eval()
    return model, tok


def token_ids(tok, tokens):
    """Token id of each answer string ('1'..'5' or 'A'/'B').

    Some tokenizers (SentencePiece: Llama, Gemma, Mistral) encode "1" as a bare word-start piece
    followed by the digit; that leading piece decodes to whitespace and is dropped. Every answer must
    then be exactly one token, and the ids must be distinct, or the probabilities would be wrong.
    """
    ids = []
    for t in tokens:
        enc = [i for i in tok.encode(t, add_special_tokens=False) if tok.decode([i]).strip()]
        if len(enc) != 1:
            raise ValueError(f"Answer '{t}' is not a single token for this tokenizer: {enc}")
        if tok.decode(enc).strip() != t:
            raise ValueError(f"Answer '{t}' decodes to '{tok.decode(enc)}' for this tokenizer")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"Answer tokens {tokens} are not distinct for this tokenizer: {ids}")
    return ids


def wrap_chat(tok, text):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
    return text


def next_token_probs(model, tok, texts, ids, max_length=2048, use_chat=True):
    """Probabilities over `ids` at the position right after each text. Returns array (n, len(ids))."""
    import torch

    if use_chat:
        texts = [wrap_chat(tok, t) for t in texts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits[:, -1, :]
    sel = logits[:, ids].float()
    return torch.softmax(sel, dim=-1).cpu().numpy()
