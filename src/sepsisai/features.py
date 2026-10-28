"""Saatlik özellik mühendisliği.

Temel kural: t saatindeki her özellik SADECE 0..t saatlerindeki veriden hesaplanır.
Gerçek bir yoğun bakımda model geleceği göremez; burada da göremez.
(tests/test_features.py bunu doğrular.)

Özellik grupları:
  değer      son ölçülen değer (ileri taşınmış)                    HR, Lactate, ...
  ölçüm      son ölçümden bu yana geçen saat, ölçüm sayısı/sıklığı Lactate_hs, Lactate_n, Lactate_rate
  trend      vitallerde son 6 saatin ort/std/min/maks, 6 saatlik fark, kişisel ortalamadan sapma
  lab farkı  kritik tahlillerde son iki ölçüm arasındaki değişim
  klinik     şok indeksi, nabız basıncı, BUN/kreatinin, SIRS, qSOFA, SOFA-lite ve 24 saatlik SOFA artışı
  yatış      yaş, cinsiyet, ünite, hastaneye yatıştan geçen süre, yoğun bakım saati
"""

import numpy as np
import pandas as pd

from sepsisai.config import DEMOGRAPHICS, LABS, VITALS

WINDOW = 6
SOFA_WINDOW = 24
LAB_DELTAS = ["Lactate", "Creatinine", "Platelets", "WBC", "Bilirubin_total"]
CLINICAL = ["shock_index", "pulse_pressure", "bun_creatinine", "sirs", "qsofa", "sofa_lite", "sofa_rise24"]

# Raporlar ve panel için okunur Türkçe adlar
VAR_LABELS = {
    "HR": "Nabız", "O2Sat": "O₂ satürasyonu", "Temp": "Ateş", "SBP": "Sistolik tansiyon",
    "MAP": "Ortalama tansiyon", "DBP": "Diyastolik tansiyon", "Resp": "Solunum sayısı", "EtCO2": "EtCO2",
    "BaseExcess": "Baz açığı", "HCO3": "Bikarbonat", "FiO2": "FiO2 (verilen oksijen)", "pH": "pH",
    "PaCO2": "PaCO2", "SaO2": "SaO2", "AST": "AST", "BUN": "BUN (üre)", "Alkalinephos": "ALP",
    "Calcium": "Kalsiyum", "Chloride": "Klor", "Creatinine": "Kreatinin", "Bilirubin_direct": "Direkt bilirubin",
    "Glucose": "Glukoz", "Lactate": "Laktat", "Magnesium": "Magnezyum", "Phosphate": "Fosfat",
    "Potassium": "Potasyum", "Bilirubin_total": "Total bilirubin", "TroponinI": "Troponin I",
    "Hct": "Hematokrit", "Hgb": "Hemoglobin", "PTT": "PTT", "WBC": "Lökosit (WBC)", "Fibrinogen": "Fibrinojen",
    "Platelets": "Trombosit", "Age": "Yaş", "Gender": "Cinsiyet", "Unit1": "Dahili YB ünitesi (MICU)",
    "Unit2": "Cerrahi YB ünitesi (SICU)", "HospAdmTime": "Hastane yatışından YB'ye geçen süre",
    "ICULOS": "Yoğun bakımdaki saat",
    "shock_index": "Şok indeksi (nabız/tansiyon)", "pulse_pressure": "Nabız basıncı",
    "bun_creatinine": "BUN/kreatinin oranı", "sirs": "SIRS puanı", "qsofa": "qSOFA puanı",
    "sofa_lite": "SOFA-lite puanı", "sofa_rise24": "SOFA artışı (son 24 sa)",
}
SUFFIX_LABELS = {
    "_hs": "son ölçümden beri geçen saat", "_n": "ölçüm sayısı", "_rate": "ölçüm sıklığı",
    "_mean6": "son 6 sa ortalaması", "_std6": "son 6 sa dalgalanması", "_min6": "son 6 sa en düşük",
    "_max6": "son 6 sa en yüksek", "_diff6": "6 saatlik değişim", "_dev": "kişisel ortalamadan sapma",
    "_delta": "son iki ölçüm farkı",
}


def feature_label(name: str) -> str:
    """'Temp_max6' -> 'Ateş · son 6 sa en yüksek'"""
    if name in VAR_LABELS:
        return VAR_LABELS[name]
    for suffix, text in SUFFIX_LABELS.items():
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            return f"{VAR_LABELS.get(base, base)} · {text}"
    return name


def feature_group(name: str) -> str:
    if name in VITALS or name in LABS:
        return "Değer"
    if name.endswith(("_hs", "_n", "_rate")):
        return "Ölçüm geçmişi"
    if name.endswith("_delta"):
        return "Lab farkı"
    if name in CLINICAL:
        return "Klinik skor"
    if name in DEMOGRAPHICS:
        return "Yatış"
    return "Vital trendi"


def _points(x: pd.Series, bins: list[float], increasing: bool = True) -> pd.Series:
    """SOFA puanı: değerin hangi aralığa düştüğüne göre 0-4. Ölçülmemişse 0 (normal kabul)."""
    if increasing:
        pts = sum((x >= b).astype(int) for b in bins)
    else:
        pts = sum((x < b).astype(int) for b in bins)
    return pts.where(x.notna(), 0)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """data: patient_id, hour ve ham değişkenler; hasta içinde saat sırasına dizili olmalı."""
    pid = data["patient_id"]
    hour = data["hour"].astype("float32")
    raw = data[VITALS + LABS].astype("float32")
    measured = raw.notna()
    by_patient = lambda df: df.groupby(pid, sort=False)  # noqa: E731

    filled = by_patient(raw).ffill()
    parts = [filled]

    # --- Ölçüm geçmişi: ne zaman ve ne sıklıkla ölçülmüş? ---
    last_hour = by_patient(measured.mul(hour, axis=0).where(measured)).ffill()
    parts.append(last_hour.rsub(hour, axis=0).add_suffix("_hs"))
    counts = by_patient(measured).cumsum().astype("float32")
    parts.append(counts.add_suffix("_n"))
    # Sayı yatış süresiyle birlikte büyür; sıklık "bu hastaya ne kadar yoğun bakılıyor"u ayırır
    parts.append(counts[LABS].div(hour + 1, axis=0).add_suffix("_rate"))

    # --- Vital trendleri ---
    vit = raw[VITALS]
    rolling = by_patient(vit).rolling(WINDOW, min_periods=1)
    for stat in ["mean", "std", "min", "max"]:
        r = getattr(rolling, stat)().reset_index(level=0, drop=True).reindex(data.index)
        parts.append(r.add_suffix(f"_{stat}{WINDOW}"))
    parts.append((filled[VITALS] - by_patient(filled[VITALS]).shift(WINDOW)).add_suffix(f"_diff{WINDOW}"))

    # Kişisel ortalamadan sapma: bu hasta için "normal" olan neyse ondan ne kadar uzak?
    baseline = by_patient(vit.fillna(0)).cumsum() / by_patient(measured[VITALS]).cumsum()
    parts.append((filled[VITALS] - baseline).add_suffix("_dev"))

    # --- Kritik tahlillerde son iki ölçüm arası değişim ---
    deltas = {}
    for c in LAB_DELTAS:
        m = measured[c]
        d = raw.loc[m, c].groupby(pid[m], sort=False).diff().reindex(data.index)
        deltas[f"{c}_delta"] = by_patient(d).ffill()
    parts.append(pd.DataFrame(deltas))

    # --- Klinik skorlar ---
    f = filled
    sirs = (
        (f["HR"] > 90).astype(int)
        + ((f["Temp"] > 38) | (f["Temp"] < 36)).astype(int)
        + ((f["Resp"] > 20) | (f["PaCO2"] < 32)).astype(int)
        + ((f["WBC"] > 12) | (f["WBC"] < 4)).astype(int)
    )
    qsofa = (f["Resp"] >= 22).astype(int) + (f["SBP"] <= 100).astype(int)
    # SOFA-lite: PaO2 olmadığı için solunum ve bilinç bileşenleri yok
    sofa = (
        _points(f["Platelets"], [150, 100, 50, 20], increasing=False)
        + _points(f["Bilirubin_total"], [1.2, 2.0, 6.0, 12.0])
        + _points(f["Creatinine"], [1.2, 2.0, 3.5, 5.0])
        + (f["MAP"] < 70).astype(int)
    )
    # Sepsis-3 tanımı: SOFA'da >= 2 puan artış. Son 24 saatin en düşüğüne göre artış:
    sofa_min24 = by_patient(sofa.to_frame("s")).rolling(SOFA_WINDOW, min_periods=1).min()
    sofa_min24 = sofa_min24["s"].reset_index(level=0, drop=True).reindex(data.index)
    parts.append(pd.DataFrame({
        "shock_index": f["HR"] / f["SBP"],
        "pulse_pressure": f["SBP"] - f["DBP"],
        "bun_creatinine": f["BUN"] / f["Creatinine"],
        "sirs": sirs,
        "qsofa": qsofa,
        "sofa_lite": sofa,
        "sofa_rise24": sofa - sofa_min24,
    }))

    # --- Yatış bilgileri ---
    parts.append(data[DEMOGRAPHICS])

    out = pd.concat(parts, axis=1).astype("float32")
    return out.replace([np.inf, -np.inf], np.nan)
