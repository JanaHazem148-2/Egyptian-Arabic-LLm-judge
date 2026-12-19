import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score


def _clean(h, s):
    h = np.asarray(h, dtype=float)
    s = np.asarray(s, dtype=float)
    ok = ~(np.isnan(h) | np.isnan(s))
    return h[ok], s[ok]


def spearman(h, s):
    h, s = _clean(h, s)
    if len(h) < 3 or np.ptp(h) == 0 or np.ptp(s) == 0:
        return float("nan")
    return float(spearmanr(h, s).statistic)


def kendall(h, s):
    h, s = _clean(h, s)
    if len(h) < 3 or np.ptp(h) == 0 or np.ptp(s) == 0:
        return float("nan")
    return float(kendalltau(h, s).statistic)


def qwk(h, s):
    """Quadratic weighted kappa after rounding both to the 1-5 scale."""
    h, s = _clean(h, s)
    if len(h) < 3:
        return float("nan")
    hi = np.clip(np.rint(h), 1, 5).astype(int)
    si = np.clip(np.rint(s), 1, 5).astype(int)
    if len(set(hi)) < 2 and len(set(si)) < 2:
        return float("nan")
    return float(cohen_kappa_score(hi, si, weights="quadratic", labels=[1, 2, 3, 4, 5]))


def mean_bias(h, s):
    """Mean of (judge score - human score). Positive = the judge is more generous than humans."""
    h, s = _clean(h, s)
    return float(np.mean(s - h)) if len(h) else float("nan")


def all_metrics(df, score_col, label_col="human_score"):
    h, s = df[label_col].values, df[score_col].values
    return {
        "n": int(len(df)),
        "spearman": spearman(h, s),
        "kendall": kendall(h, s),
        "qwk": qwk(h, s),
        "bias": mean_bias(h, s),
    }


def position_flip_rate(pairs):
    """Share of unordered pairs whose winner changes when the two responses swap positions.

    `pairs` has columns pair_key, order (0/1), first_item, second_item, p_first (prob. the judge
    picks the response shown first). 0 = no position bias effect, higher = more position bias.
    """
    flips, total = 0, 0
    for _, g in pairs.groupby("pair_key"):
        if len(g) != 2:
            continue
        winners = []
        for r in g.itertuples():
            winners.append(r.first_item if r.p_first >= 0.5 else r.second_item)
        flips += int(winners[0] != winners[1])
        total += 1
    return flips / total if total else float("nan")


def first_position_preference(pairs):
    """Mean probability of choosing the response shown first. 0.5 = no preference."""
    return float(pairs["p_first"].mean())
