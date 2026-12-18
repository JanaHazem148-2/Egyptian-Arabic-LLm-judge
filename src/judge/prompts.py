from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[2] / "configs" / "prompts"

DIALECT_NAMES = {
    "en": {"msa": "Modern Standard Arabic", "egy": "Egyptian Arabic"},
    "ar": {"msa": "العربية الفصحى", "egy": "اللهجة المصرية"},
}


def load_template(kind: str, variant: str) -> str:
    """kind: 'pointwise' or 'pairwise'; variant: 'ar' or 'en' (language of the instructions)."""
    path = PROMPT_DIR / f"{kind}_{variant}.txt"
    return path.read_text(encoding="utf-8")


def build_pointwise(template: str, variant: str, dialect: str, prompt: str, response: str) -> str:
    return template.format(
        dialect_name=DIALECT_NAMES[variant][dialect], prompt=prompt, response=response
    )


def build_pairwise(template: str, variant: str, dialect: str, prompt: str, a: str, b: str) -> str:
    return template.format(
        dialect_name=DIALECT_NAMES[variant][dialect], prompt=prompt, response_a=a, response_b=b
    )
