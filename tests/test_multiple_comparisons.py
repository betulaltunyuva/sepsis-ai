"""Holm's correction and the p-values it is given."""

import numpy as np
import pytest

from sepsisai.stats import holm, interval_p


def test_holm_matches_a_worked_example_and_keeps_order():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_is_capped_never_below_the_raw_value_and_leaves_one_test_alone():
    p = np.array([0.2, 0.9, 0.0001, 0.6])
    assert np.all(holm(p) >= p) and holm(p).max() <= 1
    assert holm([0.03]) == pytest.approx([0.03])


def test_holm_limits_false_positives_when_nothing_is_different():
    p = np.random.default_rng(0).uniform(size=(4000, 20))
    assert (p.min(axis=1) < 0.05).mean() > 0.6                     # uncorrected: 64% expected
    assert np.mean([holm(row).min() < 0.05 for row in p]) < 0.06   # corrected: at most 5%, plus noise


def test_interval_p_agrees_with_the_interval():
    # an interval that just touches zero is p = 0.05, in either direction
    assert interval_p([1.0, -1.0], [0.0, -2.0], [2.0, 0.0]) == pytest.approx([0.05, 0.05])
    assert interval_p(1.0, 0.5, 1.5) < 0.001 and interval_p(0.0, -1.0, 1.0) == pytest.approx(1.0)
