import numpy as np
import pytest

from sepsisai.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    bootstrap_calibration,
    calibration_stats,
    logistic_fit,
    logit,
    reliability_curve,
    sigmoid,
)


@pytest.fixture(scope="module")
def calibrated():
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 12, 200_000)  # low rates, like sepsis hours
    y = (rng.random(p.size) < p).astype(float)
    return p, y


def test_calibrated_predictions(calibrated):
    p, y = calibrated
    s = calibration_stats(y, p)
    assert s["e_o"] == pytest.approx(1, abs=0.03)
    assert s["citl"] == pytest.approx(0, abs=0.03)
    assert s["slope"] == pytest.approx(1, abs=0.05)
    assert s["ece"] < 0.005


def test_overconfident_and_shifted_predictions(calibrated):
    p, y = calibrated
    extreme = sigmoid(2 * logit(p))          # too extreme: slope ~0.5
    assert calibration_stats(y, extreme)["slope"] == pytest.approx(0.5, abs=0.04)
    high = sigmoid(logit(p) + 1)             # overestimates the risk
    s = calibration_stats(y, high)
    assert s["e_o"] > 1.5
    assert s["citl"] == pytest.approx(-1, abs=0.05)


def test_weights_equal_repeated_rows():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=500), rng.integers(0, 2, 500).astype(float)
    w = rng.integers(0, 4, 500)
    rep = np.repeat(np.arange(500), w)
    assert logistic_fit(x, y, w) == pytest.approx(logistic_fit(x[rep], y[rep]), abs=1e-8)


@pytest.mark.parametrize("cls", [PlattCalibrator, IsotonicCalibrator])
def test_recalibration_fixes_shift_and_keeps_order(calibrated, cls):
    p, y = calibrated
    shifted = sigmoid(1.8 * logit(p) + 1.5)
    fixed = cls().fit(shifted, y).transform(shifted)
    s = calibration_stats(y, fixed)
    assert s["e_o"] == pytest.approx(1, abs=0.03)
    assert s["ece"] < 0.005
    assert np.all(np.diff(fixed[np.argsort(shifted)]) >= -1e-12)  # order is kept


def test_reliability_curve_bins(calibrated):
    p, y = calibrated
    c = reliability_curve(y, p, n_bins=10)
    assert len(c) == 10
    assert c["weight"].sum() == len(p)
    assert c["mean_pred"].is_monotonic_increasing
    assert np.allclose(c["mean_pred"], c["observed"], atol=0.01)


def test_bootstrap_calibration_shapes(calibrated):
    p, y = calibrated
    codes = np.arange(p.size) // 40  # 40-hour "patients"
    b = bootstrap_calibration(y[:20_000], p[:20_000], codes[:20_000], n_boot=20)
    assert list(b.columns) == ["e_o", "citl", "slope"]
    assert len(b) == 20
    assert b["e_o"].between(0.7, 1.3).all()
