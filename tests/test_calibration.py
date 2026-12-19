import numpy as np
import pandas as pd

from src.calibrate.baselines import fit_calibrators, predict


def _dev():
    rng = np.random.default_rng(0)
    rows = []
    for d, shift in [("msa", 0.0), ("egy", 1.0)]:
        for _ in range(80):
            q = rng.uniform(1, 4)
            rows.append({"dialect": d, "human_score": q, "expected": min(5, q + shift), "resp_len": int(rng.integers(20, 300))})
    return pd.DataFrame(rows)


def test_per_dialect_removes_dialect_specific_offset():
    dev = _dev()
    fitted = fit_calibrators(dev, "expected")
    for method in ["raw", "global_isotonic", "per_dialect_isotonic", "length_only"]:
        pred = predict(method, dev, fitted, "expected")
        assert pred.shape == (len(dev),)
        assert np.all(np.isfinite(pred))
    err = lambda m: abs(np.mean(predict(m, dev[dev.dialect == "egy"], fitted, "expected") - dev[dev.dialect == "egy"].human_score))
    assert err("per_dialect_isotonic") < err("raw")
