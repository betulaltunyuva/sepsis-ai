"""Makine öğrenmesi olmadan, klinik kurallarla referans skorlar.

Her modelin geçmesi gereken alt çıtayı belirler:
  - Hiç alarm vermemek      (utility tanım gereği 0)
  - Her saat alarm vermek
  - SIRS kriterleri         (klasik sepsis tarama kuralı, 0-4 puan)
  - qSOFA benzeri skor      (solunum >= 22, sistolik tansiyon <= 100; bilinç verisi yok)
  - Şok indeksi             (nabız / sistolik tansiyon)

Kurallar sadece o saate kadar ölçülmüş değerleri kullanır (son değer ileri taşınır),
yani gelecekten bilgi sızmaz. Eşik doğrulama setinde seçilir, test setinde raporlanır.

Çıktı: reports/02_degerlendirme.md
Çalıştırma:  python scripts/05_baselines.py
"""

import numpy as np
import pandas as pd

from sepsisai.config import DATASET_PARQUET, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.metrics import best_threshold, evaluate

RULE_COLS = ["HR", "Temp", "Resp", "PaCO2", "WBC", "SBP"]


def add_rule_scores(data: pd.DataFrame) -> pd.DataFrame:
    # Son ölçülen değeri ileri taşı (sadece aynı hasta içinde, geçmişten bugüne)
    v = data.groupby("patient_id", sort=False)[RULE_COLS].ffill()

    sirs = (
        (v["HR"] > 90).astype(int)
        + ((v["Temp"] > 38) | (v["Temp"] < 36)).astype(int)
        + ((v["Resp"] > 20) | (v["PaCO2"] < 32)).astype(int)
        + ((v["WBC"] > 12) | (v["WBC"] < 4)).astype(int)
    )
    qsofa = (v["Resp"] >= 22).astype(int) + (v["SBP"] <= 100).astype(int)
    shock = (v["HR"] / v["SBP"]).fillna(0)

    return data.assign(
        hic_alarm=0.0, her_saat_alarm=1.0,
        sirs=sirs.astype(float), qsofa=qsofa.astype(float), sok_indeksi=shock,
    )


BASELINES = {
    "Hiç alarm": ("hic_alarm", [0.5]),
    "Her saat alarm": ("her_saat_alarm", [0.5]),
    "SIRS": ("sirs", [1, 2, 3, 4]),
    "qSOFA (2 bileşen)": ("qsofa", [1, 2]),
    "Şok indeksi": ("sok_indeksi", None),
}


def run(tune: pd.DataFrame, report: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (col, thresholds) in BASELINES.items():
        th, tune_u = best_threshold(tune, col, thresholds=thresholds)
        m = evaluate(report, col, th)
        rows.append({"yöntem": name, "eşik": round(th, 3), "ayar_utility": round(tune_u, 3),
                     **{k: round(v, 3) for k, v in m.items()}})
    return pd.DataFrame(rows).set_index("yöntem")


def main() -> None:
    data = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hospital", "hour", LABEL] + RULE_COLS)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    data["split"] = data["patient_id"].map(splits["split"])
    data["external"] = data["patient_id"].map(splits["external"])
    data = add_rule_scores(data)

    print("İç değerlendirme (val'de ayar, test'te rapor)...")
    internal = run(data[data["split"] == "val"], data[data["split"] == "test"])
    print(internal.to_string())

    print("\nDış değerlendirme (A'da ayar, B'de rapor)...")
    external = run(data[data["external"] == "train"], data[data["external"] == "external_test"])
    print(external.to_string())

    lines = [
        "# 2. Değerlendirme Kurgusu ve Referans Skorlar",
        "",
        "## Kurgu",
        "",
        "- **Hasta bazlı bölme:** Bir hastanın tüm saatleri tek bir bölmede "
        "(`splits/patient_splits.csv`). Train %70, val %15, test %15; sepsis oranı ve hastane dengesi korunuyor.",
        "- **Dış doğrulama:** A hastanesinde ayarla, hiç görülmemiş B hastanesinde ölç.",
        "- **Ana metrik:** PhysioNet 2019 resmi *normalize utility* skoru. "
        "1 = kusursuz zamanlama, 0 = hiç alarm vermemek, negatif = alarm vermemekten kötü. "
        "Uygulama `src/sepsisai/metrics.py`, resmi kodla birebir aynı sonucu verdiği `tests/test_metrics.py` ile doğrulandı.",
        "- **Yardımcı metrikler:** AUROC, AUPRC (sınıf dengesizliğinde daha dürüst), alarm oranı.",
        "- **Eşik seçimi:** Sadece ayar setinde yapılır; test setine bakılarak seçilmez.",
        "",
        "## İç test seti sonuçları",
        "",
        internal.to_markdown(),
        "",
        "## Dış doğrulama: B hastanesi sonuçları",
        "",
        external.to_markdown(),
        "",
        "## Yorum",
        "",
        "1. **Klinik kurallar zayıf.** En iyi kural SIRS; iç testte utility ~0,08, AUROC ~0,64. "
        "Yarışmada en iyi ekiplerin gizli test skoru yaklaşık 0,36 idi. Modellerimiz için çıta: "
        "önce SIRS'i, sonra 0,3 bandını geçmek.",
        "2. **Eşikler hastaneden hastaneye taşınmıyor.** A'da seçilen SIRS ≥ 2 eşiği B'de saatlerin "
        "~%26'sında alarm çaldırıyor ve utility negatife düşüyor. Aynı risk ML modelleri için de geçerli: "
        "dış doğrulama ve eşik/kalibrasyon ayarı projenin önemli bir parçası olacak.",
        "3. **AUPRC'nin taban değeri pozitif saat oranıdır** (iç test ~0,018, B ~0,014). "
        "AUPRC'yi bu tabana göre okumak gerekir; AUROC tek başına yanıltıcı derecede iyi görünebilir.",
        "4. **Normalize utility hastanenin sepsis oranına bağlı.** \"Her saat alarm\" A'da ~-0,31, B'de ~-1,06. "
        "Farklı hastanelerin skorlarını doğrudan kıyaslarken bu akılda tutulmalı.",
        "",
    ]
    out = REPORTS_DIR / "02_degerlendirme.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapor: {out}")


if __name__ == "__main__":
    main()
