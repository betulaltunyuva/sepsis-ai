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


class UtilityScorer:
    """Bir veri seti için normalize utility'yi hızlı hesaplar (tüm satırlar tek seferde).

    Hasta bilgileri (sepsis mi, t_sepsis'e uzaklık) bir kez hesaplanır; sonra her tahmin
    vektörü için skor tek bir numpy işlemiyle bulunur. Eşik ararken yüzlerce kez çağrılabilir.
    df satırları hasta içinde saat sırasında olmalı.
    """

    def __init__(self, df: pd.DataFrame, label_col: str = "SepsisLabel", patient_col: str = "patient_id"):
        pid = df[patient_col].to_numpy()
        labels = df[label_col].to_numpy(dtype=bool)
        t = df.groupby(patient_col, sort=False).cumcount().to_numpy()
        first_pos = pd.Series(np.where(labels, t, np.inf)).groupby(pid, sort=False).transform("min").to_numpy()
        self.septic = np.isfinite(first_pos)
        self.dt = np.where(self.septic, t - (first_pos - DT_OPTIMAL), 0.0)

        m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
        m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
        m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
        dt, counted = self.dt, self.dt <= DT_LATE
        tp = np.where(dt <= DT_OPTIMAL, np.maximum(m1 * (dt - DT_EARLY), U_FP), m2 * (dt - DT_LATE))
        fn = np.where(dt <= DT_OPTIMAL, 0.0, m3 * (dt - DT_OPTIMAL))
        # Satır başına "alarm verilirse" ve "verilmezse" kazanılacak utility
        self.u_alarm = np.where(self.septic, np.where(counted, tp, 0.0), U_FP)
        self.u_silent = np.where(self.septic, np.where(counted, fn, 0.0), U_TN)

        self.inaction = self.u_silent.sum()
        best = self.septic & (dt >= DT_EARLY) & (dt <= DT_LATE)
        self.best = self.score_raw(best)

        # Hasta bazlı parçalar (bootstrap güven aralıkları için)
        self.codes, self.patient_ids = pd.factorize(pid)
        self.inaction_pp = self.patient_raw(np.zeros(len(pid), dtype=bool))
        self.best_pp = self.patient_raw(best)

    def score_raw(self, predictions) -> float:
        predictions = np.asarray(predictions, dtype=bool)
        return float(np.where(predictions, self.u_alarm, self.u_silent).sum())

    def patient_raw(self, predictions) -> np.ndarray:
        """Her hastanın ham utility toplamı (sıra: self.patient_ids)."""
        u = np.where(np.asarray(predictions, dtype=bool), self.u_alarm, self.u_silent)
        return np.bincount(self.codes, weights=u, minlength=len(self.patient_ids))

    def __call__(self, predictions) -> float:
        return (self.score_raw(predictions) - self.inaction) / (self.best - self.inaction)


def normalized_utility(df: pd.DataFrame, pred_col: str, label_col: str = "SepsisLabel",
                       patient_col: str = "patient_id") -> float:
    """Tüm hastalar üzerinde normalize utility. df satırları hasta içinde saat sırasında olmalı."""
    return UtilityScorer(df, label_col, patient_col)(df[pred_col].to_numpy())


def best_threshold(df: pd.DataFrame, score_col: str, thresholds=None, **kwargs) -> tuple[float, float]:
    """Utility'yi en yüksek yapan eşiği bulur. Sadece doğrulama setinde kullanılmalı!"""
    if thresholds is None:
        thresholds = np.quantile(df[score_col], np.linspace(0.50, 0.999, 200))
    scorer = UtilityScorer(df, **kwargs)
    scores = df[score_col].to_numpy()
    results = [(float(th), scorer(scores >= th)) for th in np.unique(thresholds)]
    return max(results, key=lambda r: r[1])


def alarm_summary(df: pd.DataFrame, pred_col: str, label_col: str = "SepsisLabel",
                  patient_col: str = "patient_id") -> dict:
    """Klinik açıdan alarm yükü: utility'nin saat saat hesabının göstermediği hasta bazlı tablo.

    zamaninda_yakalanan_%   sepsis hastalarından, ideal pencerede (t_sepsis -12 .. +3 sa) en az bir alarm alanlar
    cok_erken_ilk_alarm_%   sepsis hastalarından, ilk alarmı t_sepsis'ten 12 saatten fazla önce gelenler
    yanlis_alarm_hasta_%    sepsis olmayan hastalardan en az bir alarm alanlar
    yeni_alarm_gunluk       hasta-günü başına yeni başlayan alarm sayısı (0 -> 1 geçişi; hemşirenin duyduğu alarm)
    """
    pid = df[patient_col].to_numpy()
    pred = df[pred_col].to_numpy(dtype=bool)
    labels = df[label_col].to_numpy(dtype=bool)
    t = df.groupby(patient_col, sort=False).cumcount().to_numpy()
    first_pos = pd.Series(np.where(labels, t, np.inf)).groupby(pid, sort=False).transform("min").to_numpy()
    septic = np.isfinite(first_pos)
    dt = np.where(septic, t - (first_pos - DT_OPTIMAL), np.nan)

    new_patient = np.r_[True, pid[1:] != pid[:-1]]
    prev = np.r_[False, pred[:-1]] & ~new_patient
    onsets = pred & ~prev

    per = pd.DataFrame({
        "pid": pid, "septic": septic, "alarm": pred,
        "in_window": pred & septic & (dt >= DT_EARLY) & (dt <= DT_LATE),
        "alarm_dt": np.where(pred, dt, np.nan),
    }).groupby("pid", sort=False).agg(septic=("septic", "first"), any_alarm=("alarm", "any"),
                                     in_window=("in_window", "any"), first_dt=("alarm_dt", "min"))
    s, n = per[per["septic"]], per[~per["septic"]]
    patient_days = len(df) / 24
    return {
        "zamaninda_yakalanan_%": 100 * s["in_window"].mean(),
        "cok_erken_ilk_alarm_%": 100 * (s["first_dt"] < DT_EARLY).mean(),
        "yanlis_alarm_hasta_%": 100 * n["any_alarm"].mean(),
        "alarm_saati_gunluk": pred.sum() / patient_days,
        "yeni_alarm_gunluk": onsets.sum() / patient_days,
    }


def alarm_rates(scorer: UtilityScorer, predictions) -> dict:
    """alarm_summary'nin iki hasta oranı, hazır bir UtilityScorer ile (eşik ararken yüzlerce kez çağrılabilir).

    timely_%        sepsis hastalarından, ideal pencerede (t_sepsis -12 .. +3 sa) en az bir alarm alanlar
    false_alarm_%   sepsis olmayan hastalardan en az bir alarm alanlar
    """
    pred = np.asarray(predictions, dtype=bool)
    n = len(scorer.patient_ids)
    septic = np.bincount(scorer.codes, weights=scorer.septic, minlength=n) > 0
    any_alarm = np.bincount(scorer.codes, weights=pred, minlength=n) > 0
    window = pred & scorer.septic & (scorer.dt >= DT_EARLY) & (scorer.dt <= DT_LATE)
    timely = np.bincount(scorer.codes, weights=window, minlength=n) > 0
    return {"timely_%": 100 * timely[septic].mean() if septic.any() else float("nan"),
            "false_alarm_%": 100 * any_alarm[~septic].mean() if (~septic).any() else float("nan")}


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
