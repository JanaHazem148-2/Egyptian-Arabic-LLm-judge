# Egyptian Arabic LLM Judge

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)
![Status: in progress](https://img.shields.io/badge/status-in%20progress-orange)

**Are LLM judges as reliable on Egyptian Arabic as on Modern Standard Arabic (MSA)?**

This repository contains the code for a human-validated study of that question. It scores parallel MSA and Egyptian
items with open-weight LLM judges, compares the scores with human ratings, and tests whether a dialect-aware correction
narrows any gap.

> **Status:** the evaluation code runs end to end on synthetic data. There are no results on real data yet; see
> [Project status](#project-status).

## Contents

- [Research questions](#research-questions)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Running the full study](#running-the-full-study)
- [Configuration](#configuration)
- [Repository structure](#repository-structure)
- [Project status](#project-status)
- [Documentation](#documentation)
- [Licence](#licence)

## Research questions

1. **Reliability:** does agreement with humans, or score bias, differ between MSA and Egyptian Arabic on parallel content?
2. **Causes:** which factors explain a difference: judge size or family, instruction language, a reference answer, or the rubric?
3. **Correction:** does per-dialect calibration or a neural fusion scorer reduce the gap, and where does it still fail?

The working hypothesis is that judges agree less with humans, and score more generously, on Egyptian Arabic. The data may
refute it, and negative results will be reported.

## How it works

```mermaid
flowchart LR
    A[Prompts in MSA<br/>and Egyptian] --> B[Responses]
    B --> C[Human ratings]
    B --> D[LLM judges]
    C --> E[Prompt-level split]
    D --> F[Calibration baselines]
    D --> G[Fusion scorer]
    E --> F
    E --> G
    D --> H[Results table]
    F --> H
    G --> H
```

- **Judge scores** are the expected value of the judge's next-token probabilities over `1` to `5`. No text is sampled, so
  scoring has no seed variation.
- **Calibration baselines** are the raw score, global isotonic, per-dialect isotonic, and a length-only control, fitted on
  the dev split.
- **The fusion scorer** combines an Arabic text encoder (MARBERT by default), the judge's score distribution, response
  length, and a dialect embedding.
- **Evaluation** reports Spearman, Kendall, quadratic weighted kappa, and mean bias for each variety. The Spearman and bias
  gaps between MSA and Egyptian have bootstrap confidence intervals.
- **Splits and bootstrap samples are grouped by prompt**, so the MSA and Egyptian versions of a prompt always stay together.

Full definitions are in the [evaluation protocol](docs/protocol.md).

## Installation

CI runs on Python 3.12. The code targets Python 3.10 or newer. Running the judges, response generation, and fusion training on real data calls for a GPU; a free
Colab or Kaggle instance is the intended target.

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
source .venv/bin/activate          # Linux, macOS, Colab
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/Scripts/activate` (Git Bash).

To run only the evaluation code and tests, without PyTorch or a GPU:

```bash
pip install numpy==2.4.4 pandas==3.0.2 scipy==1.17.1 scikit-learn==1.8.0 pyyaml==6.0.3 tqdm==4.67.3 pytest==9.0.3
```

Notes:

- `bitsandbytes` is not installed on Windows, so the default 4-bit judge configuration needs Linux, Colab, or Kaggle.
- Gated Hugging Face models need an access token, available to the process as the `HF_TOKEN` environment variable. The
  code does not load `.env` files itself.

Check the installation:

```bash
python -m pytest -q    # the fusion model test is skipped if PyTorch is missing
```

## Quick start
On a clean machine (Colab or laptop), copy-paste these three commands in order from the repository root:
```bash
pip install -r requirements.txt
make test
make all
```
`make all` runs `make features`, `make eval` and `make figures`. Until the real dataset files
(`data/processed/items.jsonl`, `data/labels/labels.jsonl`, `data/splits/split_v1.json`) are present, those
targets generate a synthetic dataset under `results/synthetic/` so every command still runs end to end and
produces `results/features.csv`, `results/tables/table1.csv` and `results/figures/fig1_dialect_gap.png`.
The synthetic numbers are placeholders for the pipeline only, never for the paper.

To time the judge pipeline on 10 toy items without a GPU (the model call is mocked), run:
```bash
python -m src.judge.run_judges --dry-run 10
```
It loads the 10 synthetic Egyptian-Arabic QA items in `data/raw/toy.jsonl`, scores them with every judge
config in `configs/judges/` in both prompt languages, prints the elapsed time and exits.

The same evaluation path on the generated toy dataset, also without a GPU:
```bash
make toy_all
```
Without `make` (for example, on Windows):
```bash
python scripts/make_toy_data.py --out toy --seed 42
python -m src.judge.features --config toy/eval_toy.yaml
python -m src.calibrate.run_calibration --config toy/eval_toy.yaml --cal-config toy/calibration_toy.yaml
python -m src.eval.main_table --config toy/eval_toy.yaml
```

## Running the full study

Run the steps in order from the repository root. They start from human-written prompts in `data/raw/prompts.jsonl`; the
file formats are described in [`data/README.md`](data/README.md).

| # | Step | Command | Output |
|---|---|---|---|
| 1 | Generate responses (GPU) | `python -m src.generate.generate_responses --model <model-id> --name <name> --append` | `data/processed/items.jsonl` |
| 2 | Merge human ratings | `python scripts/merge_annotations.py --ratings data/labels/raw_ratings.csv` | `data/labels/labels.jsonl` |
| 3 | Create the split | `python scripts/make_split.py` | `data/splits/split_v1.json` |
| 4 | Run the judges (GPU) | `make judges` | `results/judge_outputs/` |
| 5 | Build features | `make features` | `results/features.csv` |
| 6 | Fit the baselines | `make calibrate` | `results/predictions/*.csv` |
| 7 | Train the fusion scorer (GPU) | `make train SEED=42`, repeated for the seeds of the study | `results/predictions/fusion_seed*.csv` |
| 8 | Build the main table | `make eval` | `results/tables/table1.csv` |
| 9 | Build the figures | `make figures` | `results/figures/fig1_dialect_gap.png` |

Everything a GPU-less machine can run is also available as `make all`, and `make clean` removes all
generated outputs. Judge outputs are cached under the judge output paths keyed by
(judge name, prompt hash), so an interrupted judge run resumes where it stopped.
`results/features.csv` holds, per item: the response length (`response_length`, also as the legacy
`resp_len`), and per judge both the per-variant columns `{judge}_{variant}_p1..p5` with
`{judge}_{variant}_expected` and the variant-averaged `{judge}_p1..p5` used by the fusion model.

Extra targets: `make check_features` (run it before training: it rejects a features file with missing columns, NaN,
bad probabilities, missing items or synthetic data), `make pairwise` (both-order pairwise judging), `make pool_features`
(judge scores for the unlabeled pool, `data/processed/unlabeled_pool_clean.jsonl`, for pseudo-label pretraining) and
`make train_seeds` (neural seeds 0-4).

`make judges` stops if a judge cannot be loaded or the real dataset files are missing. `--allow-mock` and
`--allow-synthetic` exist for code smoke tests only and mark their outputs as fake; see [`results/README.md`](results/README.md).

Without `make`, run the matching `python -m ...` command from the [`Makefile`](Makefile).

Before you run them:

- **Step 1:** run once per generator model. A native Egyptian speaker must review the Egyptian text before annotation.
- **Step 3:** freeze the split before anyone looks at test results, and do not regenerate it.
- **Step 4:** needs the labels and split from steps 2 and 3. Pointwise scores are cached, so an interrupted run can resume.
- **Step 8:** scores the test split by default. During development, use
  `python -m src.eval.main_table --config configs/eval.yaml --split dev`.

Smoke-test the GPU steps on a few items first:

```bash
python -m src.generate.generate_responses --model <model-id> --name <name> --limit 5 --out smoke_items.jsonl
python -m src.judge.run_judges --config configs/eval.yaml --limit 10
```

To collect pairwise comparisons in both orders for the position-bias analysis:

```bash
python -m src.judge.run_judges --config configs/eval.yaml --pairwise
```

The flip-rate metric is implemented in [`src/eval/metrics.py`](src/eval/metrics.py), but is not yet part of the results table.

## Configuration

| File | Controls |
|---|---|
| [`configs/eval.yaml`](configs/eval.yaml) | Paths, active judges, instruction languages, bootstrap settings |
| [`configs/judges/`](configs/judges/) | One file per judge: model, quantisation, batch size |
| [`configs/prompts/`](configs/prompts/) | Judge prompts: pointwise in Arabic and English, pairwise in English |
| [`configs/calibration/calibration.yaml`](configs/calibration/calibration.yaml) | Baseline methods and the judge they calibrate |
| [`configs/model/fusion.yaml`](configs/model/fusion.yaml) | Encoder, training hyperparameters, ablation switches |

To add a judge, copy [`configs/judges/qwen7b.yaml`](configs/judges/qwen7b.yaml), edit it, run it, and then add its name to
`judges` in `configs/eval.yaml`. `make judges` runs exactly the judges listed there, and features, calibration and the
main table read the same list. `qwen3b`, `qwen14b` and `llama8b` are written for the judge-size and cross-family
ablations but their model ids and licences are unverified.

## Repository structure

```text
configs/     Experiment, judge, prompt, calibration, and model settings
data/        Data files and schema
docs/        Protocol, annotation guidelines, proposal, and team roles
paper/       Notes for the paper
results/     Judge outputs, features, predictions, and tables
scripts/     Dataset split, annotation merging, and toy data
src/
  generate/  Response generation
  judge/     Judge scoring, caching, and feature export
  calibrate/ Calibration baselines
  model/     Neural fusion scorer
  eval/      Metrics, bootstrap, and results table
  utils/     Input/output and seeding
tests/       Unit tests and an end-to-end toy test
```

## Implementation details
- **Assumed GPU:** a free Colab/Kaggle T4 (16 GB) with 4-bit quantisation for the 7B judge
  (`load_in_4bit: true` in `configs/judges/qwen7b.yaml`). An A100 (40 GB) runs the same config with
  `load_in_4bit: false` and a larger batch size. Tests, the dry run and the synthetic fallback run
  on CPU only.
- **How a judge score is computed:** no text is sampled. The prompt ends right before the answer, and
  the judge's next-token probabilities over the score tokens `1`..`5` are read; the reported score is
  the expected value of that distribution. Free-text judge output is parsed by
  `src/judge/scoring.py:extract_score` (Arabic and English scripts), and token-level logprob dicts are
  turned into the 1-5 distribution by `extract_score_distribution`.
- **Position bias:** pairwise judging asks every pair in both orders (`run_pairwise_both_orders`) and
  reports the flip rate and the first-position preference.
- **Caching:** every judge output is written to an append-only JSON-lines cache keyed by a SHA-256 of
  (judge name, rendered prompt), so re-runs skip already-scored items and an interrupted run resumes.
- **Seeds:** data, judges and the bootstrap use seed 42 (`--seed`, `configs/eval.yaml`). Judge scores are
  deterministic (no sampling). The neural model uses seeds 0-4 (`make train_seeds`).
- **Compute (ESTIMATES, not measurements):** the CPU dry run (mocked model) scores 10 items in well under a second.
  The GPU figures below were never measured; replace them with the real run times before submission
  (see `paper/implementation_compute_B.tex`). Assumed T4 with the 4-bit 7B judge: roughly 6-10 items/s in
  batches of 4 for pointwise scoring; generation about 1.5-2 s per item. For the planned 2,400 items, one 7B judge and
  two prompt variants, plus 5 fusion seeds, the budget is about 4-6 T4 GPU-hours. Pairwise both-orders judging
  roughly doubles the cost on the pair subset.

## Project status

| Component | State |
|---|---|
| Metrics, bootstrap, calibration baselines | Implemented, with unit tests |
| Evaluation pipeline | Implemented, with an end-to-end test on toy data |
| Response generation | Implemented, not yet run on real models |
| Judge scoring | Implemented and tested with a mocked model; not yet run on a real judge |
| Features contract and validator | Implemented (`make check_features`), tested |
| Fusion scorer | Implemented, not yet trained with a real encoder |
| Dataset and human ratings | Not yet in the repository |

## Documentation

- [Evaluation protocol](docs/protocol.md): research questions, metrics, and rules
- [Annotation guidelines](docs/annotation_guidelines.md): rating scale and process (draft)
- [Data guide](data/README.md): schema, sources, and data rules
- [Project proposal](docs/proposal.md): motivation and scope
- Team roles:
  [data](docs/team/A-data.md),
  [judge pipeline](docs/team/B-judge-pipeline.md),
  [evaluation](docs/team/C-evaluation.md),
  [model](docs/team/D-model.md),
  [baselines and writing](docs/team/E-baselines-writing.md)

## Licence

The code is released under the [MIT Licence](LICENSE). Data and third-party models have their own terms, to be recorded in
[`data/README.md`](data/README.md#sources-and-licences-fill-in-checklist-items-8-9).
