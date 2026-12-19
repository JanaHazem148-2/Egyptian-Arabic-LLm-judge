"""Judge prompt templates.
A prompt variant names a template file in configs/prompts/: `ar` and `en` give the language of the
instructions, and a `_ref` suffix (`ar_ref`, `en_ref`) adds a human reference answer to the prompt.
Reference variants need a non-empty `reference` field on every item.

The four pointwise templates use {question} for the user's prompt, {answer} for the response being
judged, {reference} for the human reference answer (reference variants only) and {dialect_name}
for the variety of Arabic the text is written in.
"""
from pathlib import Path
PROMPT_DIR = Path(__file__).resolve().parents[2] / "configs" / "prompts"
DIALECT_NAMES = {
    "en": {"msa": "Modern Standard Arabic", "egy": "Egyptian Arabic"},
    "ar": {"msa": "العربية الفصحى", "egy": "اللهجة المصرية"},
}
def language(variant: str) -> str:
    """Instruction language of a variant: 'ar_ref' -> 'ar'."""
    return variant.split("_")[0]
def uses_reference(variant: str) -> bool:
    return variant.endswith("_ref")
def template_path(kind: str, variant: str) -> Path:
    return PROMPT_DIR / f"{kind}_{variant}.txt"
def load_template(kind: str, variant: str) -> str:
    """kind: 'pointwise' or 'pairwise'; variant: 'ar', 'en', 'ar_ref' or 'en_ref'."""
    path = template_path(kind, variant)
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt template: {path}")
    return path.read_text(encoding="utf-8")
def select_template(lang: str, reference: bool = False) -> str:
    """Load one of the four pointwise templates from the instruction language ('ar'/'en') and
    whether the item carries a reference answer."""
    if lang not in DIALECT_NAMES:
        raise ValueError(f"Unknown prompt language '{lang}' (expected 'ar' or 'en')")
    variant = f"{lang}_ref" if reference else lang
    return load_template("pointwise", variant)
def build_pointwise(template: str, variant: str, dialect: str, prompt: str, response: str,
                    reference: str | None = None) -> str:
    fields = {"dialect_name": DIALECT_NAMES[language(variant)][dialect], "question": prompt, "answer": response}
    if uses_reference(variant):
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"Prompt variant '{variant}' needs a reference answer, but the item has none")
        fields["reference"] = reference
    return template.format(**fields)
def build_pairwise(template: str, variant: str, dialect: str, prompt: str, a: str, b: str) -> str:
    return template.format(
        dialect_name=DIALECT_NAMES[language(variant)][dialect], question=prompt, answer_a=a, answer_b=b
    )
