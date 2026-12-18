# One command per step. Run from the repo root. Example: make test && make all
PY ?= python
SEED ?= 42
CONFIG ?= configs/eval.yaml
install:
	@echo "Install the pinned dependencies"
	$(PY) -m pip install -r requirements.txt
test:
	@echo "Run the unit tests (no GPU, no model weights)"
	$(PY) -m pytest -q
# Fake data so the whole pipeline can be tested without GPUs or annotators
toy:
	@echo "Generate FAKE toy data under toy/"
	$(PY) scripts/make_toy_data.py --out toy --seed $(SEED)
# Run the whole evaluation path on the toy data (no GPU needed). Results go to toy/tables/
toy_all: toy
	@echo "Run features, calibration and the main table on the toy data"
	$(PY) -m src.judge.features --config toy/eval_toy.yaml --seed $(SEED)
	$(PY) -m src.calibrate.run_calibration --config toy/eval_toy.yaml --cal-config toy/calibration_toy.yaml --seed $(SEED)
	$(PY) -m src.eval.main_table --config toy/eval_toy.yaml --seed $(SEED)
# Run every judge config in configs/judges/ over all items (needs a GPU). Outputs: results/judge_outputs/
judges:
	@echo "Run every judge in configs/judges/ over all items (GPU)"
	$(PY) -m src.judge.run_judges --config $(CONFIG) --seed $(SEED)
judge: judges
	@echo "Alias of 'make judges'"
# Turn cached judge outputs into one feature file for the neural model
features:
	@echo "Build results/features.csv from the cached judge outputs"
	$(PY) -m src.judge.features --config $(CONFIG) --seed $(SEED)
# Classical baselines: raw, global, per-dialect calibration, length-only
calibrate:
	@echo "Fit the calibration baselines on the dev split"
	$(PY) -m src.calibrate.run_calibration --config $(CONFIG) --seed $(SEED)
# Neural fusion model (one seed). Run with SEED=0..4 for the 5-seed results
train: features
	@echo "Train the fusion scorer for one seed (GPU)"
	$(PY) -m src.model.train --config configs/model/fusion.yaml --seed $(SEED)
# Paper tables
eval:
	@echo "Build the main results table"
	$(PY) -m src.eval.main_table --config $(CONFIG) --seed $(SEED)
table_main: eval
	@echo "Alias of 'make eval'"
# Paper figures
figures: eval
	@echo "Build the figures from the results tables"
	$(PY) scripts/make_figures.py --table results/tables/table1.csv --out results/figures
# Everything a fresh machine can run without a GPU: features, main table, figures.
# Without the real dataset a synthetic one is generated (results/synthetic) so the commands still run.
all: features eval figures
	@echo "make all complete: results/features.csv, results/tables/table1.csv, results/figures/"
clean:
	@echo "Remove generated outputs (toy data, synthetic data, judge outputs, features, tables, figures)"
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in map(pathlib.Path, ['toy', 'results/synthetic', 'results/judge_outputs', 'results/judge_dryrun', 'results/tables', 'results/figures', 'results/predictions'])]; [p.unlink(missing_ok=True) for p in map(pathlib.Path, ['results/features.csv'])]"
.PHONY: install test toy toy_all judges judge features calibrate train eval table_main figures all clean
