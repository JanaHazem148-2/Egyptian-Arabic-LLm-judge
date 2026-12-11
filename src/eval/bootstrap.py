"""Bootstrap over prompts, so the MSA and Egyptian versions of one prompt stay together."""
import numpy as np


def grouped_bootstrap(df, stat_fn, group_col="prompt_id", n=1000, seed=0):
    """Resample groups with replacement; return an array of n statistics."""
    rng = np.random.default_rng(seed)
    groups = {k: idx.values for k, idx in df.reset_index(drop=True).groupby(group_col).groups.items()}
    keys = list(groups)
    d = df.reset_index(drop=True)
    out = []
    for _ in range(n):
        chosen = rng.integers(0, len(keys), size=len(keys))
        idx = np.concatenate([groups[keys[i]] for i in chosen])
        out.append(stat_fn(d.iloc[idx]))
    return np.array(out, dtype=float)


def summarize(df, stat_fn, group_col="prompt_id", n=1000, seed=0, alpha=0.05):
    """Point estimate, percentile CI, and a two-sided bootstrap p-value for 'statistic = 0'."""
    est = float(stat_fn(df))
    boots = grouped_bootstrap(df, stat_fn, group_col, n, seed)
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return {"estimate": est, "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "p": float(min(p, 1.0))}
