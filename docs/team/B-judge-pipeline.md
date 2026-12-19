# Role B: Judge pipeline and repository lead

**Owns:** `src/judge/`, `configs/judges/`, `configs/prompts/`, `Makefile`, `requirements.txt`, `README.md`
**Paper sections:** Implementation details, Compute (`paper/implementation_compute_B.tex`)
**Hands off to:** C, D, E (cached judge outputs and features)

`[x]` = done and tested. `[~]` = code written and tested on toy data or a mocked model; it still has to run on real data or a GPU. `[ ]` = not done.

## Days 1-7
- [x] Create the repo structure, protect `main`, add all members
- [x] Write `requirements.txt` with pinned versions (`datasets` added for role A's loader)
- [~] Run one open-weight judge on 10 items and time it (`--dry-run 10` timed a mocked call only; time the real judge with `--limit 10` on the GPU and write it into the README)
- [x] Test score-token parsing on Arabic outputs

## Days 8-14
- [x] Prompt templates: Arabic and English, with and without a reference answer
- [x] Pointwise scoring: read the probability distribution over scores 1-5
- [x] Pairwise scoring in both orders (for position bias); rows feed `position_flip_rate` (tested)
- [x] Disk cache for every judge output
- [~] Run all judges on all items (`make judges`; needs items, labels, split from role A and a GPU; extra judge configs qwen3b, qwen14b, llama8b are written but unverified)
- [~] Export the features file for D (`make features`, then `make check_features`)

## Days 15-19
- [ ] Final cached features for the full dataset (blocked on role A, then a GPU run)
- [x] Fixed seeds and one config per experiment
- [x] `Makefile` targets for every table and figure

## Days 20-25
- [ ] Clean-machine test: a fresh Colab runs the README from scratch
- [~] One command per table and figure (verified on synthetic data only)
- [~] Write Implementation details and Compute (GPU hours are estimates; fill in the measured ones)

## Added after the cross-role review
- [x] `make judges` no longer falls back to a mocked model silently: it stops unless `--allow-mock`, and then writes `FAKE_MOCK_OUTPUTS.txt`
- [x] `make judges` no longer generates synthetic data on its own; only `make features/eval/all` do, and they write `results/synthetic/SYNTHETIC_DO_NOT_REPORT.txt`
- [x] `make check_features`: fails on a missing column, NaN, probabilities that do not sum to 1, missing items, or synthetic features
- [x] `make pool_features`: judge scores for role A's unlabeled pool (role D's pseudo-label pretraining)
- [x] `make pairwise`, `make train_seeds` (neural seeds 0-4)
- [x] `results/` is git-ignored except `results/README.md`; toy outputs removed

## Features contract (what D, C and E read)
`results/features.csv`, one row per `item_id`, for each judge `J` and prompt variant `V` in `configs/eval.yaml`:
`resp_len` (= `response_length`), `J_V_p1..p5`, `J_V_expected`, and `J_p1..p5` (average over variants).
Do not rename these columns. Change the contract only together with role D and `src/judge/validate_features.py`.

Seeds: data, judges and bootstrap use 42. Neural training uses seeds 0-4 (`make train_seeds`).

## Done when
- [ ] README reproduces every table and figure from real data (today: synthetic data only)
- [x] No keys, weights or personal data in the history

## Be ready to answer
- How exactly is a judge score computed, and why from probabilities?
- How do you detect position bias, and what does caching change?
