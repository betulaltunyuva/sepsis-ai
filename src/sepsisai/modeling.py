"""LightGBM eğitimi, kaydedilmiş modelleri yükleme ve açıklama yardımcıları."""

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
    """Val setinde AUPRC 100 tur iyileşmezse durur; en iyi tur best_iteration'da."""
    train_set = lgb.Dataset(X_tr, y_tr)
    val_set = lgb.Dataset(X_val, y_val, reference=train_set)
    return lgb.train(
        {**LGBM_PARAMS, "seed": seed}, train_set, num_boost_round=3000, valid_sets=[val_set],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(log_every)],
    )


def load_lgbm(name: str) -> lgb.Booster:
    """name: models/ altındaki dosya adı, ör. 'lgbm_internal' veya 'lgbm_no_time_external'."""
    # LightGBM, Türkçe karakterli yollardan ("Masaüstü") doğrudan okuyamıyor; metin olarak veriyoruz
    text = (MODELS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return lgb.Booster(model_str=text)


def shap_values(booster: lgb.Booster, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Kesin TreeSHAP değerleri (log-odds ölçeğinde) ve taban değer.

    Her satırda: taban + SHAP toplamı = modelin o saatteki log-odds çıktısı.
    Pozitif SHAP = o özellik riski artırıyor, negatif = azaltıyor.
    """
    contrib = booster.predict(X[booster.feature_name()], pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=booster.feature_name(), index=X.index), contrib[:, -1]
