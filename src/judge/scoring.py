"""Judge scoring: next-token probabilities over the score tokens, plus parsing of generated text.
In the main path the judge is never asked to generate text: we build a prompt that ends right
before the answer and read the probability the model gives to each score token (1-5) or each letter
(A/B). That is deterministic, so there is no seed variation to average over. `extract_score`
additionally parses judge output strings (Arabic or English), which is what a free-text judge or an
annotator log hands us.
"""
import re
import numpy as np
SCORE_TOKENS = ("1", "2", "3", "4", "5")
AB_TOKENS = ("A", "B")
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
# Arabic number words for 1-5, with common spelling variants (with/without final ta marbuta).
ARABIC_NUMBER_WORDS = {
    "واحد": 1, "واحدة": 1,
    "اثنان": 2, "اثنين": 2, "اتنين": 2,
    "ثلاث": 3, "ثلاثة": 3,
    "أربع": 4, "اربع": 4, "أربعة": 4, "اربعة": 4,
    "خمس": 5, "خمسة": 5,
}
# Longest spelling variant first, so "خمسة" wins over the "خمس" inside it.
_WORD_ALT = "|".join(sorted(ARABIC_NUMBER_WORDS, key=len, reverse=True))
# A number word counts as a score only in a scored context: right after a score label, or in an
# "x من 5" scale phrase. Elsewhere ("خمس نقاط" in ordinary prose) it falls through to the digits.
_WORD_IN_CONTEXT = rf"(?<![\u0600-\u06FF])({_WORD_ALT})(?![\u0600-\u06FF])"
_LABELLED_WORD = rf"(?:درجة|تقييم|نتيجة|score|rating|grade)\s*(?:النهائي|النهائية)?\s*[:\-–]?\s*{_WORD_IN_CONTEXT}"
_WORD_SCALE = rf"{_WORD_IN_CONTEXT}\s*(?:من|out of|/)\s*5"
def expected_score(probs) -> float:
    """Expected value of the 1-5 distribution (probs are renormalised over the 5 tokens)."""
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    return float((p * np.arange(1, 6)).sum())
def extract_score(text: str) -> int:
    """Parse an integer score 1-5 out of a judge output string, in Arabic or English script.

    Handles: labelled scores ("الدرجة: ٤", "Score: 3"), Arabic-Indic digits, scores embedded in a
    sentence, labelled Arabic number words ("الدرجة: خمسة") and "x من 5" / "x/5" phrasings, where the
    5 is the scale and must not be read as the score. A number word that appears only in ordinary
    prose ("خمس دقايق") is not a score: the parser falls through to the digit candidates and raises
    ValueError when nothing scored remains.
    """
    s = str(text).translate(ARABIC_INDIC_DIGITS)
    labelled = re.findall(
        r"(?:درجة|تقييم|نتيجة|score|rating|grade)\s*(?:النهائي|النهائية)?\s*[:\-–]?\s*([1-5])",
        s,
        flags=re.IGNORECASE,
    )
    if labelled:
        return int(labelled[-1])
    m = re.search(_LABELLED_WORD, s, flags=re.IGNORECASE) or re.search(_WORD_SCALE, s)
    if m:
        return ARABIC_NUMBER_WORDS[m.group(1)]
    scale = re.search(
        r"(?<![0-9])([1-5])(?![0-9])\s*(?:من|out of|/)\s*5", s, flags=re.IGNORECASE
    )
    if scale:
        return int(scale.group(1))  # numerator of "x من 5" / "x out of 5" / "x/5"
    candidates = []
    for m in re.finditer(r"(?<![0-9])([1-5])(?![0-9])", s):
        before = s[max(0, m.start() - 6) : m.start()].strip().lower()
        after = s[m.end() : m.end() + 6].strip().lower()
        if re.search(r"(من|out of|/)\s*$", before):  # the scale, not the score ("من 5", "/5")
            continue
        if re.match(r"^(من|out of)\b", after) and m.group(1) == "5":  # "5 من 5" scale mention
            continue
        candidates.append(int(m.group(1)))
    if candidates:
        return candidates[-1]
    raise ValueError(f"No score in 1-5 found in judge output: {text!r}")
def extract_score_distribution(logprobs: dict) -> list[float]:
    """Probability distribution over the scores 1-5 from a token->logprob (or token->prob) dict.

    Keys may be the ints 1..5, their strings, or the score tokens themselves; missing scores get
    probability 0. Values are treated as log-probabilities and softmaxed, unless they already look
    like probabilities (non-negative and summing to about 1), in which case they are only
    renormalised.
    """
    vals = []
    for k in range(1, 6):
        v = None
        for key in (k, str(k), f" {k}"):
            if key in logprobs:
                v = logprobs[key]
                break
        if isinstance(v, dict):
            v = v.get("logprob", v.get("prob", v.get("probability")))
        vals.append(float(v) if v is not None else float("-inf"))
    arr = np.asarray(vals, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError(f"No score-token logprobs found in: {logprobs!r}")
    if arr[finite].min() >= 0 and abs(arr[finite].sum() - 1.0) < 1e-3:
        probs = np.where(finite, arr, 0.0)
    else:
        shifted = np.where(finite, arr - arr[finite].max(), -np.inf)  # softmax over the present tokens
        probs = np.exp(shifted)
    probs = probs / probs.sum()
    return [float(p) for p in probs]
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
