import numpy as np
import pandas as pd

from src.eval.bootstrap import grouped_bootstrap, summarize


def _df():
    rows = []
    for g in range(20):
        for k in range(4):
            rows.append({"prompt_id": f"p{g}", "x": float(g)})
    return pd.DataFrame(rows)


def test_resamples_whole_groups():
    df = _df()
    # each group has 4 rows, so a resample always has a multiple of 4 rows
    sizes = grouped_bootstrap(df, lambda d: len(d) % 4, n=50, seed=1)
    assert (sizes == 0).all()


def test_reproducible_with_seed():
    df = _df()
    a = grouped_bootstrap(df, lambda d: d["x"].mean(), n=30, seed=3)
    b = grouped_bootstrap(df, lambda d: d["x"].mean(), n=30, seed=3)
    assert np.allclose(a, b)


def test_ci_contains_estimate_and_p_for_zero_effect():
    df = _df()
    r = summarize(df, lambda d: d["x"].mean(), n=200, seed=0)
    assert r["lo"] <= r["estimate"] <= r["hi"]
    z = summarize(df.assign(x=0.0), lambda d: d["x"].mean() - 0.0, n=50, seed=0)
    assert z["p"] == 1.0
