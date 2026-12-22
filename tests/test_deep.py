"""Checks that the sequence models and their inputs cannot see the future."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from test_features import synthetic_patient  # noqa: E402

from sepsisai.deep import MODELS  # noqa: E402
from sepsisai.sequences import build_inputs, collate, patient_slices  # noqa: E402


@pytest.mark.parametrize("name", list(MODELS))
def test_model_is_causal(name):
    torch.manual_seed(0)
    model = MODELS[name](d_in=8).eval()
    x = torch.randn(2, 30, 8)
    x_future_changed = x.clone()
    x_future_changed[:, 15:] = torch.randn(2, 15, 8) * 10
    with torch.no_grad():
        a, b = model(x), model(x_future_changed)
    torch.testing.assert_close(a[:, :15], b[:, :15])
    assert not torch.allclose(a[:, 15:], b[:, 15:])


@pytest.mark.parametrize("name", list(MODELS))
def test_right_padding_does_not_change_outputs(name):
    torch.manual_seed(0)
    model = MODELS[name](d_in=8).eval()
    x = torch.randn(1, 12, 8)
    padded = torch.cat([x, torch.zeros(1, 20, 8)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(padded)[:, :12])


def test_inputs_are_causal():
    rng = np.random.default_rng(0)
    p = synthetic_patient(rng, "p0", 30)
    full = build_inputs(p)
    for t in [0, 5, 29]:
        pd.testing.assert_series_equal(full.iloc[t], build_inputs(p.iloc[: t + 1]).iloc[t], check_names=False)


def test_patient_slices_and_collate():
    ids = np.array(["a", "a", "b", "c", "c", "c"])
    slices = patient_slices(ids)
    assert [(s.start, s.stop) for s in slices] == [(0, 2), (2, 3), (3, 6)]
    X = np.arange(12, dtype=np.float32).reshape(6, 2)
    xb, _, mb = collate(X, None, slices)
    assert xb.shape == (3, 3, 2) and mb.sum() == 6
    assert xb[1, 0, 0] == 4 and not mb[1, 1]


def _toy_data(seed: int, n_patients: int = 60, d_in: int = 4):
    """Patients of varied length; the label is 1 where the first input is high, so a model can learn it."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(5, 25, n_patients)
    X = rng.normal(size=(lengths.sum(), d_in)).astype(np.float32)
    y = (X[:, 0] > 1.0).astype(np.float32)
    ids = np.repeat(np.arange(n_patients), lengths)
    return X, y, patient_slices(ids)


@pytest.mark.parametrize("name", list(MODELS))
def test_training_learns_and_predicts_in_row_order(name, monkeypatch):
    from sklearn.metrics import average_precision_score

    from sepsisai import deep_training

    monkeypatch.setattr(deep_training, "MAX_EPOCHS", 4)
    monkeypatch.setattr(deep_training, "BATCH_SIZE", 16)
    X_tr, y_tr, sl_tr = _toy_data(0)
    X_va, y_va, sl_va = _toy_data(1)
    model, epochs = deep_training.train(name, X_tr, y_tr, sl_tr, X_va, y_va, sl_va, seed=0)
    p = deep_training.predict(model, X_va, sl_va)

    assert 1 <= epochs <= 4
    assert p.shape == (len(X_va),) and np.all((p >= 0) & (p <= 1))
    assert average_precision_score(y_va, p) > 2 * y_va.mean()  # learned the signal, well above chance
    # Row order: predicting one patient alone gives the same values as within the batch.
    s = sl_va[7]
    alone = deep_training.predict(model, X_va[s], [slice(0, s.stop - s.start)])
    np.testing.assert_allclose(alone, p[s], rtol=1e-5, atol=1e-6)
    # Same seed, same model.
    again, _ = deep_training.train(name, X_tr, y_tr, sl_tr, X_va, y_va, sl_va, seed=0)
    np.testing.assert_allclose(deep_training.predict(again, X_va, sl_va), p, rtol=1e-5, atol=1e-6)
