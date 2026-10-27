"""08_train_models.py çıktılarından 4. hafta raporunu üretir (eğitim tekrarlanmadan).

Çıktı: reports/04_modeller.md + reports/figures/ozellik_onemi.png
Çalıştırma:  python scripts/09_report_models.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {
    "sirs": "SIRS (klinik kural)",
    "logreg": "Lojistik regresyon",
    "lgbm": "LightGBM",
    "lgbm_no_time": "LightGBM (zaman bilgisi yok)",
}
COLS = ["utility", "auroc", "auprc", "alarm_orani_%", "hasta_gunu_basina_alarm_saati", "threshold"]


def table(results: pd.DataFrame, setup: str) -> str:
    t = results[results["setup"] == setup].set_index("model").loc[list(NAMES), COLS]
    t.index = [NAMES[m] for m in t.index]
    return t.round(3).to_markdown()


def main() -> None:
    results = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))
    imp = pd.read_csv(RESULTS_DIR / "04_importance.csv", index_col=0)

    gain = imp["lgbm_internal"].sort_values(ascending=False)
    share = (gain / gain.sum() * 100).round(1)
    top = share.head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index[::-1], top.values[::-1], color="#2980b9")
    ax.set(xlabel="Toplam kazanç içindeki pay (%)", title="LightGBM: en önemli 20 özellik (iç düzen)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ozellik_onemi.png", dpi=120)
    plt.close(fig)

    time_share = share[[c for c in share.index if c == "ICULOS" or c.endswith("_n")]].sum()
    r = results.set_index(["setup", "model"])
    u = lambda s, m: r.loc[(s, m), "utility"]  # noqa: E731
    alarm = r.loc[("internal", "lgbm"), "alarm_orani_%"]
    alarm_day = r.loc[("internal", "lgbm"), "hasta_gunu_basina_alarm_saati"]
    hospital_drop = u("same_hospital", "lgbm") - u("external", "lgbm")
    data_drop = u("internal", "lgbm") - u("same_hospital", "lgbm")

    lines = [
        "# 4. İlk Modeller: Lojistik Regresyon ve LightGBM",
        "",
        "Eşikler doğrulama setinde utility'yi en yüksek yapacak şekilde seçildi; "
        "tablolar hiç dokunulmamış test setlerindeki sonuçlar.",
        "",
        "## İç test seti (iki hastane karışık)",
        "",
        table(results, "internal"),
        "",
        "## Aynı hastane: A'da eğit, A'nın test hastalarında test et",
        "",
        table(results, "same_hospital"),
        "",
        "## Dış doğrulama: A'da eğit, B hastanesinde test et",
        "",
        "Bu düzen bir öncekiyle **aynı modelleri** kullanır; tek fark test edilen hastane.",
        "",
        table(results, "external"),
        "",
        "## Özellik önemi (LightGBM, iç düzen)",
        "",
        "![](figures/ozellik_onemi.png)",
        "",
        f"Yatış süresini kodlayan özelliklerin (ICULOS ve `_n` ölçüm sayıları) toplam kazançtaki payı: "
        f"**%{time_share:.1f}**.",
        "",
        top.rename("pay_%").to_markdown(),
        "",
        "## Yorum",
        "",
        f"1. **LightGBM klinik kuralı açık ara geçiyor.** İç testte utility {u('internal', 'sirs'):.3f} → "
        f"{u('internal', 'lgbm'):.3f}. Lojistik regresyon {u('internal', 'logreg'):.3f}; aradaki fark "
        "doğrusal olmayan ilişkilerin ve eksik veri örüntülerinin önemli olduğunu gösteriyor.",
        f"2. **Skor yüksek ama dürüst okunmalı.** Yarışmanın kazanan skoru (~0,36), eğitimde hiç bulunmayan "
        "üçüncü bir hastaneyi de içeren gizli bir test setinden geliyordu. Bizim iç testimiz eğitimde görülen "
        "hastanelerden; bu yüzden daha yüksek çıkması beklenir. Asıl ölçü dış doğrulama.",
        f"3. **Düşüşün asıl sebebi hastane farkı.** Aynı A modeli A'nın test hastalarında "
        f"{u('same_hospital', 'lgbm'):.3f}, B'de {u('external', 'lgbm'):.3f} alıyor: hastane değişince "
        f"**{hospital_drop:.2f}** puan kayıp. Yarı veriyle eğitmenin etkisi ise küçük görünüyor "
        f"({u('internal', 'lgbm'):.3f} → {u('same_hospital', 'lgbm'):.3f}, {data_drop:.2f} puan; "
        "test setleri farklı olduğu için kaba bir tahmin). "
        "Hastaneler arasında ölçüm alışkanlıkları farklı (ör. EtCO2 A'da hiç ölçülmemiş, sadece B'de var).",
        f"4. **Yatış süresi en önemli tek özellik ama model ona bağımlı değil.** ICULOS toplam kazancın "
        f"%{share['ICULOS']:.1f} kadarını alıyor; zaman özellikleri çıkarılınca utility sadece "
        f"{u('internal', 'lgbm'):.3f} → {u('internal', 'lgbm_no_time'):.3f} düşüyor. Model aynı bilgiyi "
        "başka özelliklerden de büyük ölçüde çıkarabiliyor.",
        f"5. **Alarm yükü yüksek.** Seçilen eşikte LightGBM saatlerin %{alarm:.0f}'ünde alarm veriyor "
        f"(hasta-günü başına ~{alarm_day:.1f} alarm saati). Utility skoru yanlış alarmı az cezalandırıyor; "
        "gerçek bir yoğun bakımda bu alarm yorgunluğu yaratır. 6. haftada eşik/alarm dengesine bakılacak.",
        "",
    ]
    out = REPORTS_DIR / "04_modeller.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
