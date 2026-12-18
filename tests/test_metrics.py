import numpy as np
import pandas as pd
from src.eval.metrics import all_metrics, kendall, mean_bias, position_flip_rate, qwk, spearman
from src.eval.metrics import all_metrics, mean_bias, position_flip_rate, qwk, spearman
from src.judge.scoring import expected_score


def test_spearman_perfect_and_constant():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert np.isnan(spearman([1, 2, 3, 4], [5, 5, 5, 5]))


def test_qwk_perfect():
    assert qwk([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0


def test_bias_sign():
    assert mean_bias([2, 3], [3, 4]) == 1.0  # judge more generous than humans


def test_all_metrics_keys():
    df = pd.DataFrame({"human_score": [1, 2, 3, 4, 5], "s": [1.2, 2.1, 2.9, 4.2, 4.8]})
    m = all_metrics(df, "s")
    assert set(m) == {"n", "spearman", "kendall", "qwk", "bias"}
    assert abs(m["spearman"] - 1.0) < 1e-9


def test_expected_score():
    assert abs(expected_score([0, 0, 1, 0, 0]) - 3.0) < 1e-9
    assert abs(expected_score([1, 1, 1, 1, 1]) - 3.0) < 1e-9  # renormalised


def test_position_flip_rate():
    # pair 1: same winner in both orders (item x). pair 2: the judge always picks the first position.
    rows = [
        {"pair_key": "a", "order": 0, "first_item": "x", "second_item": "y", "p_first": 0.9},
        {"pair_key": "a", "order": 1, "first_item": "y", "second_item": "x", "p_first": 0.1},
        {"pair_key": "b", "order": 0, "first_item": "x", "second_item": "y", "p_first": 0.9},
        {"pair_key": "b", "order": 1, "first_item": "y", "second_item": "x", "p_first": 0.9},
    ]
    assert position_flip_rate(pd.DataFrame(rows)) == 0.5
def test_kendall():
    # same order as humans
    assert abs(kendall([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    # exactly the opposite order
    assert abs(kendall([1, 2, 3, 4], [40, 30, 20, 10]) - (-1.0)) < 1e-9
