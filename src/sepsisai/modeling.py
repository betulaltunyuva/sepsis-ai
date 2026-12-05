"""LightGBM training, loading saved models, and explanation helpers."""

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
