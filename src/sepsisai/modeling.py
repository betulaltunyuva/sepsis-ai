"""LightGBM training, loading saved models, and explanation helpers."""

import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from sepsisai.config import MODELS_DIR, SEED

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}


def fit_lgbm(X_tr, y_tr, X_val, y_val, seed: int = SEED, log_every: int = 250) -> lgb.Booster:
    """Stops when validation AUPRC has not improved for 100 rounds; the best round is in best_iteration."""
    train_set = lgb.Dataset(X_tr, y_tr)
    val_set = lgb.Dataset(X_val, y_val, reference=train_set)
    return lgb.train(
        {**LGBM_PARAMS, "seed": seed}, train_set, num_boost_round=3000, valid_sets=[val_set],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(log_every)],
    )


def reopen(matrix: np.memmap) -> np.memmap:
    """The same file mapped anew: the pages read so far stop counting as memory of this process."""
    return np.memmap(matrix.filename, dtype=matrix.dtype, mode="r", offset=matrix.offset, shape=matrix.shape)


class MatrixRows(lgb.Sequence):
    """Selected rows of a matrix on disk (np.memmap), handed to LightGBM in batches instead of as one copy in memory."""

    batch_size = 50_000

    def __init__(self, matrix: np.memmap, rows: np.ndarray):
        self.matrix, self.rows, self.reads = matrix, rows, 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx):
        if isinstance(idx, slice) or self.reads % 20_000 == 0:
            self.matrix = reopen(self.matrix)
        self.reads += 1
        return np.asarray(self.matrix[self.rows[idx]], dtype=np.float64)  # the type LightGBM requires here


def binning_seed(seed: int) -> int:
    """The data_random_seed that LightGBM derives from seed: it picks the rows the histogram bins are built from."""
    tiny = lgb.train({"seed": seed, "verbose": -1}, lgb.Dataset(np.arange(40.0)[:, None], np.arange(40.0)), 1)
    return int(re.search(r"\[data_random_seed: (\d+)\]", tiny.model_to_string()).group(1))


def fit_lgbm_rows(matrix: np.ndarray, y: np.ndarray, names: list[str], tr: np.ndarray, va: np.ndarray,
                  seed: int = SEED, data_params: dict | None = None) -> lgb.Booster:
    """The same training as fit_lgbm, reading rows tr and va of a matrix on disk. Gives the same model.

    The data are binned again for every seed, as fit_lgbm does. For data read in batches LightGBM ignores "seed" while
    binning (no warning), so the seed it derives has to be passed by name. data_params overrides the binning only.
    """
    params = {**LGBM_PARAMS, "seed": seed}
    binning = {**params, "data_random_seed": binning_seed(seed), **(data_params or {})}
    train_set = lgb.Dataset(MatrixRows(matrix, tr), y[tr], feature_name=names, params=binning).construct()
    val_set = lgb.Dataset(MatrixRows(matrix, va), y[va], reference=train_set, params=binning).construct()
    if data_params:
        params |= {k: v for k, v in data_params.items() if k == "feature_pre_filter"}
    return lgb.train(params, train_set, num_boost_round=3000, valid_sets=[val_set],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def load_lgbm(name: str) -> lgb.Booster:
    """name: file name under models/, e.g. 'lgbm_internal' or 'lgbm_no_time_external'."""
    # LightGBM cannot read directly from paths with non-ASCII characters; pass the model as text
    text = (MODELS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return lgb.Booster(model_str=text)


def shap_values(booster: lgb.Booster, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Exact TreeSHAP values (on the log-odds scale) and the base value.

    In every row: base + sum of SHAP = the model's log-odds output for that hour.
    Positive SHAP = the feature raises the risk, negative = it lowers it.
    """
    contrib = booster.predict(X[booster.feature_name()], pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=booster.feature_name(), index=X.index), contrib[:, -1]
