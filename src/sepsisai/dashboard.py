"""Panelin ve demo paketinin ortak hesapları: alarm kuralını uygulamak, ünite eşikleri, hasta özetleri ve metrikler.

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


UNITS = {"micu": "Dahili YBÜ", "sicu": "Cerrahi YBÜ", "unknown": "Ünite kayıtlı değil"}


def apply_policy(pred: pd.DataFrame, model: str, policy: str, threshold) -> pd.DataFrame:
    """Saatlik tahminlere alarm kuralını uygular: ham skor ya da hastanın son 3 saatlik ortalaması.

    threshold tek bir sayı ya da satır başına eşik dizisi olabilir (ünite bazında eşik için).
    """
    df = pred[["patient_id", "hour", LABEL]].assign(raw=pred[f"score_{model}"].to_numpy())
    if policy == "ort3":
        roll = df.groupby("patient_id", sort=False)["raw"].rolling(3, min_periods=1).mean()
        df["score"] = roll.reset_index(level=0, drop=True).sort_index()
    else:
        df["score"] = df["raw"]
    df["threshold"] = threshold
    df["alarm"] = df["score"] >= df["threshold"]
    return df


def patient_units(raw: pd.DataFrame) -> pd.Series:
    """Hasta → yoğun bakım ünitesi (micu: Unit1 = 1, sicu: Unit2 = 1, yoksa unknown); hastanın ilk dolu değeri."""
    first = raw.groupby("patient_id", sort=False)[["Unit1", "Unit2"]].first()
    return pd.Series(np.select([first["Unit1"] == 1, first["Unit2"] == 1], ["micu", "sicu"], "unknown"),
                     index=first.index, name="unit")


def unit_thresholds_for(table: pd.DataFrame, setup: str, model: str, policy: str) -> dict[str, float]:
    """Ünite bazında eşikler (scripts/32): {"micu": ..., "sicu": ..., "unknown": ...}."""
    rows = table[(table["setup"] == setup) & (table["model"] == model) & (table["policy"] == policy)]
    return dict(zip(rows["unit"], rows["threshold"].astype(float)))


def row_thresholds(pred: pd.DataFrame, units: pd.Series, thresholds: dict[str, float]) -> np.ndarray:
    """Her satıra hastasının ünitesinin eşiği."""
    unit = pred["patient_id"].map(units).fillna("unknown")
    return unit.map(thresholds).to_numpy(dtype=float)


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


def overview_metrics(summary: pd.DataFrame, units: pd.Series | None = None) -> dict:
    """Panelin üstündeki beş metrik (hasta sayısı, zamanında yakalanan, çok erken, yanlış alarm, günlük alarm).

    units verilirse ünitelere göre yanlış alarm alan hasta oranı da eklenir ("yanlis_alarm_unite").
    """
    septic, non = summary[summary["sepsis"]], summary[~summary["sepsis"]]
    extra = {}
    if units is not None:
        u = non.index.map(units).fillna("unknown")
        alarmed = (non["alarm_saati"] > 0).groupby(u).mean()
        extra["yanlis_alarm_unite"] = {k: float(alarmed[k]) for k in UNITS if k in alarmed.index}
    return {
        "hasta": int(len(summary)),
        "sepsis": int(len(septic)),
        "zamaninda": float(septic["pencerede_alarm"].mean()),
        "cok_erken": float(septic["kategori"].eq(CATEGORIES[1]).mean()),
        "yanlis_alarm": float((non["alarm_saati"] > 0).mean()),
        "gunluk_alarm": float(summary["yeni_alarm"].sum() / (summary["saat"].sum() / 24)),
        **extra,
    }
