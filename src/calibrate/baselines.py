"""Classical calibration baselines (fit on dev only)."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression


def _iso():
    return IsotonicRegression(y_min=1.0, y_max=5.0, out_of_bounds="clip")


def fit_calibrators(dev, score_col, label_col="human_score"):
    fitted = {"global": _iso().fit(dev[score_col], dev[label_col]), "per_dialect": {}}
    for d, g in dev.groupby("dialect"):
        fitted["per_dialect"][d] = _iso().fit(g[score_col], g[label_col])
    fitted["length"] = LinearRegression().fit(np.log1p(dev[["resp_len"]].values), dev[label_col].values)
    return fitted


def predict(method, df, fitted, score_col):
    if method == "raw":
        return df[score_col].values.astype(float)
    if method == "global_isotonic":
        return fitted["global"].predict(df[score_col])
    if method == "per_dialect_isotonic":
        out = np.full(len(df), np.nan)
        for d, model in fitted["per_dialect"].items():
            m = (df["dialect"] == d).values
            if m.any():
                out[m] = model.predict(df.loc[m, score_col])
        return out
    if method == "length_only":
        return np.clip(fitted["length"].predict(np.log1p(df[["resp_len"]].values)), 1, 5)
    raise ValueError(f"unknown method {method}")
