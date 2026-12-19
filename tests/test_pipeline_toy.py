"""End-to-end test of the evaluation path on fake data (no GPU)."""
import pandas as pd

from scripts import make_toy_data
from src.calibrate import run_calibration
from src.eval import main_table
from src.judge import features


def test_toy_pipeline(tmp_path):
    out = tmp_path / "toy"
    make_toy_data.main(["--out", str(out), "--seed", "0", "--n-prompts", "30"])
    cfg = str(out / "eval_toy.yaml")
    features.main(["--config", cfg])
    run_calibration.main(["--config", cfg, "--cal-config", str(out / "calibration_toy.yaml")])
    main_table.main(["--config", cfg])
    table = pd.read_csv(out / "tables" / "table1.csv")
    assert {"raw", "per_dialect_isotonic", "global_isotonic", "length_only"} <= set(table["system"])
    assert {"msa", "egy", "gap_spearman", "gap_bias"} <= set(table["dialect"])
    # prompt-level split: no prompt appears in two splits
    import json
    split = json.loads((out / "split_v1.json").read_text())
    sets = [set(v) for v in split.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
