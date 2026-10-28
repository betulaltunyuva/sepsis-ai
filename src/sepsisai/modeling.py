"""Kaydedilmiş modelleri yükleme ve açıklama yardımcıları."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from sepsisai.config import MODELS_DIR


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
