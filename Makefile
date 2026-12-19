# One command per step. Run from the repo root. Example: make toy && make table_main
PY ?= python
SEED ?= 0
CONFIG ?= configs/eval.yaml

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

# Fake data so the whole pipeline can be tested without GPUs or annotators
toy:
	$(PY) scripts/make_toy_data.py --out toy --seed 0

# Run the whole evaluation path on the toy data (no GPU needed). Results go to toy/tables/
toy_all: toy
	$(PY) -m src.judge.features --config toy/eval_toy.yaml
	$(PY) -m src.calibrate.run_calibration --config toy/eval_toy.yaml --cal-config toy/calibration_toy.yaml
	$(PY) -m src.eval.main_table --config toy/eval_toy.yaml

# Run every judge listed in configs/eval.yaml (needs a GPU). Outputs go to results/judge_outputs/
judge:
	$(PY) -m src.judge.run_judges --config $(CONFIG)

# Turn judge outputs into one feature file for the neural model
features:
	$(PY) -m src.judge.features --config $(CONFIG)

# Classical baselines: raw, global, per-dialect calibration, length-only
calibrate:
	$(PY) -m src.calibrate.run_calibration --config $(CONFIG)

# Neural fusion model (one seed). Run with SEED=0..4 for the 5-seed results
train:
	$(PY) -m src.model.train --config configs/model/fusion.yaml --seed $(SEED)

# Paper tables and figures
table_main:
	$(PY) -m src.eval.main_table --config $(CONFIG)

.PHONY: install test toy toy_all judge features calibrate train table_main
