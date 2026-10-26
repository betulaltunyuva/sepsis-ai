"""Değerlendirme metrikleri: PhysioNet 2019 resmi utility skoru + AUROC/AUPRC.

Utility skoru neden önemli?
  Düz doğrulukta "hiç alarm verme" stratejisi %98 alır. Utility skoru ise
  zamanlamayı ödüllendirir: sepsisten 12-6 saat önce verilen alarm tam puan,
  geç kalan alarm daha az puan, kaçırılan sepsis ceza, gereksiz alarm küçük ceza.
  Normalize edilmiş skor: 1 = mükemmel, 0 = hiç alarm vermemek, negatif = ondan da kötü.

Resmi tanım: https://physionet.org/content/challenge-2019/1.0.0/ (evaluate_sepsis_score.py)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Resmi parametreler (saat cinsinden, t_sepsis'e göre)
DT_EARLY = -12     # bundan önceki alarm "çok erken" -> yanlış alarm gibi
DT_OPTIMAL = -6    # en değerli alarm anı
DT_LATE = 3        # bundan sonrası artık sayılmaz
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0


def patient_utility(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Tek hastanın utility toplamı (resmi compute_prediction_utility'nin vektörel hali)."""
    labels = np.asarray(labels, dtype=bool)
    predictions = np.asarray(predictions, dtype=bool)
    t = np.arange(len(labels))

    if not labels.any():
        return float(np.sum(np.where(predictions, U_FP, U_TN)))

    t_sepsis = np.argmax(labels) - DT_OPTIMAL
    dt = t - t_sepsis

    # Doğru alarm (TP): erken penceresinde artan, optimalden sonra azalan doğru
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    tp = np.where(dt <= DT_OPTIMAL, np.maximum(m1 * (dt - DT_EARLY), U_FP), m2 * (dt - DT_LATE))

    # Kaçırılan sepsis (FN): optimal andan sonra giderek artan ceza
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    fn = np.where(dt <= DT_OPTIMAL, 0.0, m3 * (dt - DT_OPTIMAL))

    u = np.where(predictions, tp, fn)
    u[dt > DT_LATE] = 0.0  # t_sepsis + 3 saatten sonrası sayılmaz
    return float(u.sum())


def _best_predictions(labels: np.ndarray) -> np.ndarray:
    best = np.zeros(len(labels), dtype=bool)
    if labels.any():
        t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL
        best[max(0, t_sepsis + DT_EARLY): min(t_sepsis + DT_LATE + 1, len(labels))] = True
    return best


def normalized_utility(df: pd.DataFrame, pred_col: str, label_col: str = "SepsisLabel",
                       patient_col: str = "patient_id") -> float:
    """Tüm hastalar üzerinde normalize utility. df satırları hasta içinde saat sırasında olmalı."""
    observed = best = inaction = 0.0
    for _, g in df.groupby(patient_col, sort=False):
        labels = g[label_col].to_numpy(dtype=bool)
        observed += patient_utility(labels, g[pred_col].to_numpy())
        best += patient_utility(labels, _best_predictions(labels))
        inaction += patient_utility(labels, np.zeros(len(labels), dtype=bool))
    return (observed - inaction) / (best - inaction)


def best_threshold(df: pd.DataFrame, score_col: str, thresholds=None, **kwargs) -> tuple[float, float]:
    """Utility'yi en yüksek yapan eşiği bulur. Sadece doğrulama setinde kullanılmalı!"""
    if thresholds is None:
        thresholds = np.quantile(df[score_col], np.linspace(0.80, 0.995, 40))
    results = []
    for th in np.unique(thresholds):
        tmp = df.assign(_pred=df[score_col] >= th)
        results.append((float(th), normalized_utility(tmp, "_pred", **kwargs)))
    return max(results, key=lambda r: r[1])


def evaluate(df: pd.DataFrame, score_col: str, threshold: float, label_col: str = "SepsisLabel") -> dict:
    """Bir skor sütunu için tüm metrikleri döndürür."""
    y = df[label_col].to_numpy()
    s = df[score_col].to_numpy(dtype=float)
    pred = s >= threshold
    alarms_per_day = pred.sum() / (len(df) / 24)
    return {
        "utility": normalized_utility(df.assign(_pred=pred), "_pred", label_col=label_col),
        "auroc": roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5,
        "auprc": average_precision_score(y, s),
        "alarm_orani_%": 100 * pred.mean(),
        "hasta_gunu_basina_alarm_saati": alarms_per_day,
    }
