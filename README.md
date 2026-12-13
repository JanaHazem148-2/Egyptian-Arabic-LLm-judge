# egyptian-arabic-llm-judge

Reliability of LLM judges on Egyptian Arabic versus Modern Standard Arabic (MSA): a human-validated evaluation on
parallel items, bias and position-bias analysis, and a dialect-aware fusion scorer.

**Team: find your part in [`docs/TEAM.md`](docs/TEAM.md).** Evaluation rules are in [`docs/protocol.md`](docs/protocol.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
python -m pytest -q                                   # the neural-model test is skipped if torch is missing
```

On Colab or Kaggle, clone the repo, run `pip install -r requirements.txt`, and use a GPU runtime for the judges.

## Try the whole evaluation path on fake data (no GPU)

```bash
make toy_all        # or run the three commands in the Makefile by hand
```

This writes fake data to `toy/` (ignored by Git) and prints a results table. The toy data is generated, so its numbers
mean nothing; it only shows that the pipeline runs.

## Reproducing the paper (one command per step)

| Step | Command | Output |
|---|---|---|
| Responses | `python -m src.generate.generate_responses --model <id> --name <name> --append` | `data/processed/items.jsonl` |
| Labels | `python scripts/merge_annotations.py --ratings data/labels/raw_ratings.csv` | `data/labels/labels.jsonl` |
| Split (freeze on Day 15) | `python scripts/make_split.py` | `data/splits/split_v1.json` |
| Judges | `make judge` (add `--pairwise` in the module call for position bias) | `results/judge_outputs/` |
| Features | `make features` | `results/features.csv` |
| Baselines | `make calibrate` | `results/predictions/*.csv` |
| Neural model | `make train SEED=0` ... `SEED=4` | `results/predictions/fusion_seed*.csv` |
| Main table | `make table_main` | `results/tables/table1.csv` |

Seeds are fixed in the configs. Every experiment has a config in `configs/`.

## Layout

```
configs/    judges, prompts, calibration, model, evaluation
data/       schema and licences in data/README.md; splits are by prompt
src/        generate/ judge/ calibrate/ model/ eval/ utils/
scripts/    make_split.py, merge_annotations.py, make_toy_data.py
tests/      unit tests and an end-to-end test on toy data
docs/       protocol, annotation guidelines, proposal draft
paper/      LaTeX notes
```

## Status

Tested: metrics, bootstrap, calibration baselines, and the evaluation pipeline on toy data.
**Not yet run on real models:** judge scoring (`src/judge/`), response generation (`src/generate/`), and the neural model
(`src/model/`). First thing to do on a GPU: `python -m src.judge.run_judges --config configs/eval.yaml --limit 10`.

## Licence

Code: MIT (see `LICENSE`). Data and model licences: see `data/README.md`.
