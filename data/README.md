# Data documentation — Egyptian Arabic LLM Judge (Role A)

## Data schema
- `data/raw/prompts.jsonl`: one record per parallel prompt with `prompt_id`, `prompt_msa`, `prompt_egy`.
- `data/processed/prompt_tasks.jsonl`: one record per prompt variety with `prompt_id`, `pair_id`, `dialect`, `prompt`.
- `data/processed/items.jsonl`: generated model response items; required fields: `item_id`, `pair_id`, `prompt_id`, `dialect`, `prompt`, `response`, `generator`.
- `data/labels/raw_ratings.csv`: independent human ratings (`item_id`, anonymous `annotator_id`, `score`).
- `data/labels/labels.jsonl`: aggregated human scores created only after real ratings.
- `data/splits/split_v1.json`: prompt IDs assigned to train/dev/test (60/20/20), keeping all paired varieties and model outputs together.

## Annotation
Use the 1–5 rubric in `docs/annotation_guidelines.md`. Run a ~20-item pilot with 2–3 annotators, then full annotation with at least two independent ratings per item (three preferred). Obtain a third rating when two ratings differ by 2 or more points. Report mean pairwise quadratic weighted kappa and Spearman correlation only after independent ratings exist.

## Generation and licences
Run the repository response-generation script on a GPU for each approved Arabic-capable open instruct model. Record exact model IDs, versions, model-card URLs, and licences before use or redistribution. Do not assume an example model is approved.

## Consent and privacy
Explain research purpose, task, expected time, voluntary participation, data retention, and compensation/credit before annotation. Store only anonymous annotator IDs in project data. Keep consent records securely outside the public repository according to institutional rules.

## Limitations
1. Prompt coverage and domain balance depend on the supplied prompt source; counts alone do not establish representativeness.
2. Machine-generated EGY rewrites require native-speaker review for naturalness and meaning preservation.
3. Model responses, human ratings, consent, compensation, and model licences remain pending until completed and documented.
4. Human scores are subjective; report annotator count, agreement, adjudication, and rubric version.
5. A 60/20/20 prompt-level split reduces paired-prompt leakage but does not guarantee topic or source independence.
6. Unlabeled-pool size and quality must be measured from actual generated data; do not duplicate examples to reach a target count.
