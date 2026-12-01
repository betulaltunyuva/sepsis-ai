"""Panelin ve demo paketinin ortak hesapları: alarm kuralını uygulamak, hasta özetleri ve genel metrikler.

Panel (app/panel.py) tam veriyle de, küçük demo paketiyle de (demo/) aynı fonksiyonları kullanır; böylece
demodaki sayılar ile raporlardaki sayılar aynı tanıma dayanır.
"""

import numpy as np
import pandas as pd

from sepsisai.config import LABEL, ROOT

DEMO_DIR = ROOT / "demo"

CATEGORIES = [  # sepsis hastaları ilk alarmın zamanına göre sınıflanır
    "İlk alarm zamanında (sepsisten 0-12 sa önce)",
    "İlk alarm çok erken (sepsisten 12+ sa önce)",
    "İlk alarm geç (sepsisten sonra)",
    "Kaçırıldı (hiç alarm yok)",
    "Yanlış alarm (sepsis değil)",
    "Doğru sessiz (sepsis değil, alarm yok)",
]


def apply_policy(pred: pd.DataFrame, model: str, policy: str, threshold: float) -> pd.DataFrame:
    """Saatlik tahminlere alarm kuralını uygular: ham skor ya da hastanın son 3 saatlik ortalaması."""
    df = pred[["patient_id", "hour", LABEL]].assign(raw=pred[f"score_{model}"].to_numpy())
    if policy == "ort3":
        roll = df.groupby("patient_id", sort=False)["raw"].rolling(3, min_periods=1).mean()
        df["score"] = roll.reset_index(level=0, drop=True).sort_index()
    else:
        df["score"] = df["raw"]
    df["threshold"] = threshold
    df["alarm"] = df["score"] >= threshold
    return df


def threshold_for(policies: pd.DataFrame, setup: str, model: str, policy: str) -> float:
    row = policies[(policies["setup"] == setup) & (policies["model"] == model) & (policies["policy"] == policy)
                   & (policies["rule"] == "utility_en_iyi")]
    return float(row["threshold"].iloc[0])


def patient_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Hasta başına özet: yatış süresi, sepsis anı, ilk alarm, alarm sayıları ve sonuç kategorisi."""
    g = df.groupby("patient_id", sort=False)
    s = pd.DataFrame({"saat": g.size(), "sepsis": g[LABEL].max().astype(bool), "en_yuksek_risk": g["score"].max()})
    s["t_sepsis"] = df[df[LABEL] == 1].groupby("patient_id")["hour"].min() + 6
    s["ilk_alarm"] = df[df["alarm"]].groupby("patient_id")["hour"].min()
    # Raporlardaki tanımla aynı: ideal pencerede (sepsisten 12 sa önce → 3 sa sonra) en az bir alarm
    dt = df["hour"] - df["patient_id"].map(s["t_sepsis"])
    s["pencerede_alarm"] = (df["alarm"] & dt.between(-12, 3)).groupby(df["patient_id"], sort=False).any()
    s["alarm_saati"] = g["alarm"].sum()
    onsets = df["alarm"] & ~g["alarm"].shift(fill_value=False)
    s["yeni_alarm"] = onsets.groupby(df["patient_id"], sort=False).sum()
    lead = s["t_sepsis"] - s["ilk_alarm"]
    s["erken_uyari_saat"] = lead
    s["kategori"] = np.select(
        [
            s["sepsis"] & (lead >= 0) & (lead <= 12),
            s["sepsis"] & (lead > 12),
            s["sepsis"] & (lead < 0),
            s["sepsis"] & lead.isna(),
            ~s["sepsis"] & (s["alarm_saati"] > 0),
        ],
        CATEGORIES[:5],
        default=CATEGORIES[5],
    )
    return s


def overview_metrics(summary: pd.DataFrame) -> dict:
    """Panelin üstündeki beş metrik (hasta sayısı, zamanında yakalanan, çok erken, yanlış alarm, günlük alarm)."""
    septic, non = summary[summary["sepsis"]], summary[~summary["sepsis"]]
    return {
        "hasta": int(len(summary)),
        "sepsis": int(len(septic)),
        "zamaninda": float(septic["pencerede_alarm"].mean()),
        "cok_erken": float(septic["kategori"].eq(CATEGORIES[1]).mean()),
        "yanlis_alarm": float((non["alarm_saati"] > 0).mean()),
        "gunluk_alarm": float(summary["yeni_alarm"].sum() / (summary["saat"].sum() / 24)),
    }
