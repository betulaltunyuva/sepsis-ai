"""Training from rows on disk must give the same LightGBM model as training from a table in memory."""

import numpy as np
import pandas as pd

from sepsisai.modeling import LGBM_PARAMS, fit_lgbm, fit_lgbm_rows


def test_training_from_disk_matches_training_in_memory(tmp_path, monkeypatch):
    # bins built from a sample of the rows, as with the real data: only then does the choice of rows (the seed) matter
    monkeypatch.setitem(LGBM_PARAMS, "bin_construct_sample_cnt", 1000)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6000, 5)).astype(np.float32)
    X[rng.random(X.shape) < 0.2] = np.nan
    y = (np.nan_to_num(X[:, 0]) + rng.normal(size=6000) > 1).astype(int)
    path = tmp_path / "x.npy"
    np.save(path, X)
    disk = np.load(path, mmap_mode="r")
    names = list("abcde")
    rows = rng.permutation(6000)
    tr, va = np.sort(rows[:4500]), np.sort(rows[4500:])
    table = pd.DataFrame(X, columns=names)
    for seed in (42, 7):
        a = fit_lgbm(table.iloc[tr], y[tr], table.iloc[va], y[va], seed=seed, log_every=0)
        b = fit_lgbm_rows(disk, y, names, tr, va, seed=seed)
        assert a.best_iteration == b.best_iteration
        assert np.array_equal(a.predict(X[va]), b.predict(X[va]))
    del disk
