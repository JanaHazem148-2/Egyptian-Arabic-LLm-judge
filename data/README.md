# Data

Everything here is produced by role A. Do not commit anything that identifies an annotator.

## Files

| File | Written by | Content |
|---|---|---|
| `data/raw/prompts.jsonl` | humans (team) | `prompt_id`, `prompt_msa`, `prompt_egy`: each prompt written in both varieties |
| `data/processed/items.jsonl` | `src/generate/generate_responses.py` | one row per (prompt, generator, variety) |
| `data/labels/raw_ratings.csv` | annotators | `item_id`, `annotator_id`, `score` (1-5), anonymous annotator ids |
| `data/labels/labels.jsonl` | `scripts/merge_annotations.py` | `item_id`, `human_score` (mean), `n_annotators` |
| `data/splits/split_v1.json` | `scripts/make_split.py` | `{"train": [prompt_id...], "dev": [...], "test": [...]}` |

## Item schema (`items.jsonl`)

```json
{"item_id": "p001_qwen7b_egy", "pair_id": "p001_qwen7b", "prompt_id": "p001",
 "dialect": "egy", "prompt": "...", "response": "...", "generator": "qwen7b"}
```

- `dialect` is `msa` or `egy`.
- `reference` (optional) is a human-written reference answer in the item's variety. It is copied from
  `reference_msa` / `reference_egy` in `prompts.jsonl` and is required by the `ar_ref` and `en_ref` judge prompts.
- `pair_id` links the MSA and Egyptian versions of the same content (same prompt, same generator).
- Splits are by `prompt_id`, so both versions of a prompt are always in the same split.

## Rules

- Freeze the schema on Day 10 and the split on Day 15, before anyone looks at test results.
- The Egyptian text must be reviewed by a native Egyptian speaker. Record who reviewed what (anonymously) in `docs/annotation_guidelines.md`.
- No API keys, no personal data. Annotators get anonymous ids (`ann1`, `ann2`, ...).

## Sources and licences (fill in; checklist items 8-9)

| Resource | Used for | Licence | Redistribution allowed? |
|---|---|---|---|
| TODO generator model 1 | response generation | TODO | TODO |
| TODO generator model 2 | response generation | TODO | TODO |
| TODO judge model(s) | judging | TODO | n/a |
| TODO encoder (e.g. MARBERT) | neural model | TODO | n/a |
| Our prompts and ratings | all | TODO (choose one) | TODO |

## Consent and pay

TODO: how annotators were recruited, what they were told, how they were paid or credited.
