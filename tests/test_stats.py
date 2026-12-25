import numpy as np
import pandas as pd
from src.eval.position_bias import prep_pairs
from src.eval.stats_utils import holm, wilcoxon_p


def test_holm_known_values():
    adj = holm([0.048, 0.066, 0.076, 0.128])
    assert np.allclose(adj, [0.192, 0.198, 0.198, 0.198])


def test_holm_nan_and_cap():
    adj = holm([0.5, np.nan, 0.4])
    assert np.isnan(adj[1]) and abs(adj[0] - 0.8) < 1e-12 and abs(adj[2] - 0.8) < 1e-12


def test_wilcoxon_all_zero_and_signal():
    x = pd.Series(np.arange(10.0))
    assert wilcoxon_p(x, x) == 1.0
    assert wilcoxon_p(x + 1 + np.arange(10) * 0.01, x) < 0.01


def test_prep_pairs_flip_tie_and_agreement():
    rows = []
    def add(key, a, b, p0, p1, pid="P1"):
        rows.append(dict(pair_key=key, prompt_id=pid, dialect="msa", order=0, first_item=a, second_item=b, p_first=p0))
        rows.append(dict(pair_key=key, prompt_id=pid, dialect="msa", order=1, first_item=b, second_item=a, p_first=p1))
    add("k1", "a", "b", 0.9, 0.9)   # always picks first -> flip
    add("k2", "c", "d", 0.9, 0.1)   # c wins both orders -> no flip
    add("k3", "e", "f", 0.5, 0.9)   # tie in one order -> excluded from flip
    human = {"a": 3, "b": 4, "c": 5, "d": 2, "e": 1, "f": 1}
    p = prep_pairs(pd.DataFrame(rows), human).set_index("pair_key")
    assert p.loc["k1", "flip"] == 1.0 and p.loc["k2", "flip"] == 0.0 and np.isnan(p.loc["k3", "flip"])
    assert p.loc["k1", "first_pick"] == 1.0 and p.loc["k2", "first_pick"] == 0.5
    assert p.loc["k2", "agree"] == 1.0 and p.loc["k2", "agree_consistent"] == 1.0
    assert np.isnan(p.loc["k1", "agree"])  # combined is exactly 0.5 -> no verdict
    assert np.isnan(p.loc["k3", "agree"])  # humans tie
