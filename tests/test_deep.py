"""Checks that the sequence models and their inputs cannot see the future."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sepsisai.deep import MODELS  # noqa: E402
from sepsisai.sequences import build_inputs, collate, patient_slices  # noqa: E402
from test_features import synthetic_patient  # noqa: E402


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
