# Review — Role B judge pipeline (branch role-b-pipeline)

Scope reviewed: `git diff origin/main...HEAD` (merge base 283a665 = origin/main, so the diff is exactly this branch's work including the merge resolution b2aba0d), the commit messages as recorded verification evidence, and unchanged callers/guards that the diff touches (`src/model/train.py`, `src/calibrate/baselines.py`, `src/eval/main_table.py`, `tests/test_judge_prompts.py`, `tests/test_pipeline_toy.py`, `src/judge/cache.py` full file, `src/utils/seed.py`). No production code was modified.

## Requirement checks

- requirements.txt fully pinned: every entry uses `==` (`numpy==2.4.4` … `peft==0.22.0`; `bitsandbytes==0.51.0; platform_system != "Windows"` keeps the pin with a platform marker). No ranges.
- run_judges.py: `--dry-run N` (metavar N, timed smoke path `dry_run()`), iteration over every judge config via `discover_judges()` globbing `configs/judges/*.yaml` (union with `cfg["judges"]`), tqdm batch progress in `run_pointwise`, append-only `JsonlCache` on disk next to each output file, and `run_pairwise_both_orders(item, judge_fn)` returning `score_ab`, `score_ba` and the position-bias-canceling `combined = (p_ab + (1 - p_ba)) / 2` (src/judge/run_judges.py). The pairwise semantics were traced end to end: the template's "A" slot is always the first-shown response, so `p_first` per order row and `combined` are both correct.
- scoring.py: `extract_score_distribution(logprobs: dict) -> list[float]` builds the 1–5 vector (int/str/`" k"` keys, missing scores → probability 0), softmaxes log-probabilities and passes probability dicts through after renormalisation; `extract_score` handles labelled Arabic/English scores, Arabic-Indic digits via `ARABIC_INDIC_DIGITS`, labelled Arabic number words, word scale phrases, and digit scale phrases (`x من 5`, `x out of 5`, `x/5`) with look-back/look-ahead guards that drop the scale 5 and multi-digit numbers; it raises `ValueError` on unscored prose.
- prompts.py: `select_template(lang, reference)` loads `pointwise_{ar,en,ar_ref,en_ref}.txt`; `load_template` now raises `FileNotFoundError` for missing templates; all four templates and `pairwise_en.txt` were renamed to the `{question}`/`{answer}`/`{answer_a}`/`{answer_b}` placeholders in the same diff, and `build_pointwise`/`build_pairwise` pass the matching kwargs, so no stale-placeholder caller remains (checked the unchanged prompt tests and the judge run path).
- src/judge/cache.py: `prompt_key(judge_name, prompt_text)` is a SHA-256 over judge name, a NUL separator and the rendered prompt, so entries are keyed by `(judge_name, prompt_hash)`; `JsonlCache.put` appends to disk and reload dedupes by key, enabling resume.
- src/judge/features.py: `build_feature_matrix(cache_dir, judges, items) -> pd.DataFrame` emits `item_id`, `response_length` and `{judge}_p1..p5` averaged over that judge's prompt variants (pairwise files excluded by name), and `build_features` writes `results/features.csv` while keeping the per-variant `{judge}_{variant}_p1..p5/_expected` and `resp_len` columns that `src/model/train.py` and `src/calibrate/baselines.py` still read (verified those unchanged consumers' column names).
- src/utils/seed.py: `set_seed(seed: int)` seeds Python, numpy, PYTHONHASHSEED and torch when present. `--seed` default 42 added to run_judges, features, run_calibration, main_table; train falls back to config seed 42; generate_responses, make_split and make_toy_data default to 42; `configs/eval.yaml` pins `seed: 42` (and bootstrap seed 42).
- Makefile: targets `judges`, `features`, `eval`, `figures`, `all`, `clean`, `test` all present with their shell command and an `@echo` description line each (plus install/toy/toy_all/calibrate/train and the judge/table_main aliases). `all: features eval figures` matches the README claim.
- README.md: "Quick start" block with the three copy-paste commands (`pip install -r requirements.txt`, `make test`, `make all`) and an "Implementation details" section stating the GPU (T4 16 GB, 4-bit 7B judge; A100 alternative), hours per run and a total compute estimate (~4–6 T4 GPU-hours with the breakdown), plus how a judge score is computed.
- tests: `tests/test_score_parsing.py` parametrises 17 score-parsing cases, the large majority Arabic-script (labelled Arabic-Indic digits, Arabic sentence embeddings, Arabic number words, `x من 5` phrases), plus distribution, template selection, cache resume, both-orders pairwise and the timed dry-run test — well over the required 3 Arabic-script cases.
- data/raw/toy.jsonl: 10 synthetic Arabic-script QA items with Egyptian/MSA dialect pairs, references and human scores, deliberately un-ignored in `.gitignore` so it is committed.

## Verification evidence read (not re-run)

Commit messages record: 33 passed after the merge resolution, 58 passed after the feature commit, 62 passed after the Arabic-number-word guard fix, and 68 passed on the final scale-phrase fix, plus the dry-run output line, and the features/table/figures commands having been run with their artifacts (present untracked under `results/`) rather than via `make` (make unavailable on the Windows machine, each recipe run directly). The two prior review blockers — prose number words beating digit scores, and English/Arabic `x out of 5` scale phrases being read as 5 — were re-traced in the final `extract_score` source and both guards are in place.

Narrow spot-check run for this pass only (parsing is the core deliverable and carried two prior fix rounds): 17 inputs including all prior blocker inputs plus `٤٥` (multi-digit) and unscored prose returned the expected scores/raises, and `extract_score_distribution` on the recorded logprob dict returned a normalised 5-vector peaked at score 2.

## Hygiene checks

- No `.env` in the tree or history (`git log --all -- .env *.pt *.safetensors *.bin` is empty); `.env.example` is tracked with an empty `HF_TOKEN=` placeholder only.
- No model weights or checkpoints tracked (`*.pt`, `*.pth`, `*.safetensors`, `*.bin` absent from `git ls-files`).
- `.gitignore` contents contain no secrets; it only adds un-ignores/ignores for toy and generated-output paths. Generated artifacts (`results/features.csv`, `results/tables/`, `results/figures/`) are untracked, not committed.

## Blockers

None. All approved requirements are present, prior findings stay fixed under the final code, and no added behavior contradicts the task or breaks the unchanged consumers of `features.csv`, judge outputs or prompt templates.
