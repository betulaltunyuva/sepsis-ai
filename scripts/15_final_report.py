"""Final raporu: tüm haftaların sonuçlarını güven aralıklarıyla bir araya getirir.

Çıktı: reports/08_sonuclar.md
Çalıştırma:  python scripts/15_final_report.py   (önce 14_robustness.py)
"""

import json

import pandas as pd

from sepsisai.config import REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (zaman bilgisi yok)", "gru": "GRU",
         "transformer": "Nedensel Transformer", "sirs": "SIRS (klinik kural)", "logreg": "Lojistik regresyon"}
TESTS = {"internal": "İç test", "same_hospital": "A → A", "external": "A → B"}


def ci(row) -> str:
    return f"{row['utility']:.3f} [{row['alt_%95']:.3f}, {row['üst_%95']:.3f}]"


def verdict(c: dict) -> str:
    if c["alt_%95"] > 0:
        return "anlamlı şekilde daha iyi"
    if c["üst_%95"] < 0:
        return "anlamlı şekilde daha kötü"
    return "ayırt edilemiyor (aralık 0'ı içeriyor)"


def main() -> None:
    rob = json.loads((RESULTS_DIR / "08_robustness.json").read_text(encoding="utf-8"))
    iv = pd.DataFrame(rob["intervals"])
    cmp_ = pd.DataFrame(rob["comparisons"])
    seeds = pd.DataFrame(rob["seeds"])
    drops = pd.DataFrame(rob["hospital_drop"]).set_index("model")
    drop_cmp = pd.DataFrame(rob["hospital_drop_compare"])
    base = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))

    # Ana tablo: utility [%95 GA]
    main_tbl = iv.assign(değer=iv.apply(ci, axis=1)).pivot(index="model", columns="test", values="değer")
    main_tbl = main_tbl.reindex(index=["lgbm", "lgbm_no_time", "transformer", "gru"], columns=list(TESTS))
    ref = base[base["model"].isin(["sirs", "logreg"])].pivot(index="model", columns="setup", values="utility")
    ref = ref.reindex(columns=list(TESTS)).map(lambda v: f"{v:.3f}")
    main_tbl = pd.concat([main_tbl, ref.reindex(["logreg", "sirs"])])
    main_tbl.index = [NAMES[m] for m in main_tbl.index]
    main_tbl.columns = [TESTS[c] for c in main_tbl.columns]

    # Karşılaştırmalar
    c = cmp_.copy()
    c["karşılaştırma"] = c["a"].map(NAMES) + " − " + c["b"].map(NAMES)
    c["test"] = c["test"].map(TESTS)
    c["sonuç"] = c.apply(lambda r: verdict(r), axis=1)
    keep = [("lgbm", "lgbm_no_time"), ("transformer", "lgbm"), ("transformer", "gru")]
    c = c[[(a, b) in keep for a, b in zip(cmp_["a"], cmp_["b"])]]
    cmp_tbl = c[["test", "karşılaştırma", "fark", "alt_%95", "üst_%95", "P(fark<=0)", "sonuç"]]

    # Tohum değişkenliği
    sd = seeds[seeds["test"].isin(["same_hospital", "external"])]
    seed_tbl = sd.groupby(["test", "model"])["utility"].agg(["count", "mean", "std", "min", "max"])
    seed_tbl = seed_tbl.rename(columns={"count": "tohum", "mean": "ortalama", "std": "std", "min": "en_düşük",
                                        "max": "en_yüksek"}).reset_index()
    seed_tbl["test"] = seed_tbl["test"].map(TESTS)
    seed_tbl["model"] = seed_tbl["model"].map(NAMES)
    seed_tbl = seed_tbl.sort_values(["test", "ortalama"], ascending=[True, False]).round(3)

    drop_tbl = drops.rename(index=NAMES).round(3)
    dc = drop_cmp.assign(karşılaştırma=drop_cmp["a"].map(NAMES) + " − " + drop_cmp["b"].map(NAMES))
    dc["sonuç"] = dc.apply(lambda r: "fark anlamlı" if r["alt_%95"] > 0 or r["üst_%95"] < 0 else "ayırt edilemiyor",
                           axis=1)
    dc_tbl = dc.set_index("karşılaştırma")[["fark", "alt_%95", "üst_%95", "P(fark<=0)", "sonuç"]].round(3)

    get = lambda t, a, b: cmp_.query("test == @t and a == @a and b == @b").iloc[0]  # noqa: E731
    seed_stats = seeds.query("test == 'external'").groupby("model")["utility"].agg(["mean", "std"])
    tl_b, tl_a = get("external", "transformer", "lgbm"), get("same_hospital", "transformer", "lgbm")
    nt_int = get("internal", "lgbm", "lgbm_no_time")
    u = lambda t, m: iv.query("test == @t and model == @m")["utility"].iloc[0]  # noqa: E731
    sb = lambda m: seeds.query("test == 'external' and model == @m")["utility"]  # noqa: E731
    dlt = dc.query("a == 'lgbm' and b == 'transformer'").iloc[0]
    sirs_int = base.query("setup == 'internal' and model == 'sirs'")["utility"].iloc[0]

    lines = [
        "# 8. Sonuçlar",
        "",
        "## Özet",
        "",
        "PhysioNet 2019 verisindeki ~40.000 yoğun bakım hastasında sepsisi klinik tanıdan saatler önce tahmin eden "
        "modeller geliştirildi ve yarışmanın resmi *utility* skoruyla, hasta bazlı bölmeler üzerinde değerlendirildi. "
        f"Aynı hastanelerden gelen test hastalarında en iyi model LightGBM (utility {u('internal', 'lgbm'):.3f}); "
        f"klinik kural SIRS ise {sirs_int:.3f}. "
        f"Model yalnızca A hastanesinde eğitilip B hastanesinde test edildiğinde skor belirgin şekilde düşüyor "
        f"(LightGBM {u('same_hospital', 'lgbm'):.3f} → {u('external', 'lgbm'):.3f}).",
        "",
        "## Ana sonuçlar: utility [%95 güven aralığı]",
        "",
        f"Güven aralıkları {rob['n_boot']} hasta bazlı bootstrap çekilişiyle hesaplandı (tohum 42 modelleri). "
        "Lojistik regresyon ve SIRS için sadece nokta tahmini verildi.",
        "",
        main_tbl.fillna("–").to_markdown(),
        "",
        "## Model karşılaştırmaları (eşleştirilmiş bootstrap)",
        "",
        "Fark > 0: ilk model daha iyi. `P(fark<=0)`: çekilişlerin kaçında ilk model daha iyi değil.",
        "",
        cmp_tbl.round(3).to_markdown(index=False),
        "",
        "## Hastane değişince kayıp (A → A eksi A → B)",
        "",
        drop_tbl.to_markdown(),
        "",
        "Kayıplar arasındaki fark:",
        "",
        dc_tbl.to_markdown(),
        "",
        "## Tohum değişkenliği",
        "",
        "A'da eğitilen modeller farklı rastgele tohumlarla yeniden eğitildi (GRU sadece tohum 42):",
        "",
        seed_tbl.to_markdown(index=False),
        "",
        "## Ana bulgular",
        "",
        f"1. **LightGBM aynı hastanede en iyisi.** İç testte {u('internal', 'lgbm'):.3f}; derin modellerden "
        f"(Transformer {u('internal', 'transformer'):.3f}, GRU {u('internal', 'gru'):.3f}) ve klinik kurallardan "
        "belirgin şekilde iyi. Elle hazırlanmış özellikler bu veri boyutunda hâlâ çok değerli.",
        f"2. **Transformer B hastanesinde LightGBM'den iyi mi?** Fark {tl_b['fark']:+.3f} "
        f"[{tl_b['alt_%95']:+.3f}, {tl_b['üst_%95']:+.3f}]: **{verdict(tl_b)}**. Tohumlar arasında B'de "
        f"Transformer {sb('transformer').min():.3f}–{sb('transformer').max():.3f}, LightGBM "
        f"{sb('lgbm').min():.3f}–{sb('lgbm').max():.3f}; tohum ortalamaları Transformer "
        f"{seed_stats.loc['transformer', 'mean']:.3f}, LightGBM {seed_stats.loc['lgbm', 'mean']:.3f}. "
        f"5. haftadaki \"Transformer B'de önde\" izlenimi (0,272 ve 0,262) tek tohumun gürültüsüydü. "
        f"A test setinde ise fark {tl_a['fark']:+.3f} ({verdict(tl_a)}).",
        f"3. **Transformer hastane değişimine daha dayanıklı ve daha kararlı.** Hastane değişince kayıp: "
        f"LightGBM {drops.loc['lgbm', 'düşüş']:.3f}, Transformer {drops.loc['transformer', 'düşüş']:.3f}; "
        f"kayıpların farkı {dlt['fark']:+.3f} [{dlt['alt_%95']:+.3f}, {dlt['üst_%95']:+.3f}] ({dlt['sonuç']}). "
        f"Ama bu daha küçük kayıp, Transformer'ın A'da zaten daha düşük başlamasından kaynaklanıyor: B'de ikisi "
        f"eşit. Yani Transformer başka hastaneye daha iyi taşınıyor, ama sonunda LightGBM'i geçmiyor. "
        f"Transformer tohumlar arasında da daha kararlı (B'de std {seed_stats.loc['transformer', 'std']:.3f}; "
        f"LightGBM {seed_stats.loc['lgbm', 'std']:.3f}).",
        f"4. **Zaman bilgisinin katkısı:** iç testte LightGBM − zaman bilgisiz LightGBM = {nt_int['fark']:+.3f} "
        f"[{nt_int['alt_%95']:+.3f}, {nt_int['üst_%95']:+.3f}] ({verdict(nt_int)}). Ama bu katkının bir kısmı "
        "veri setinin yapısından geliyor: sepsis hastalarının kaydı sepsis anından ~3 saat sonra kesiliyor ve "
        "yoğun bakımın ileri saatlerinde kalan hastaların çoğu sepsis hastası (bkz. 06_aciklanabilirlik.md).",
        "5. **Alarm dengesi:** utility'ye göre seçilen eşikte sepsis olmayan hastaların ~%30'u en az bir yanlış "
        "alarm alıyor ve sepsis hastalarının yarısından fazlasında ilk alarm 12 saatten daha erken geliyor. "
        "\"3 saatlik ortalama\" kuralı yeni alarmları ~%30 azaltırken skoru korunuyor (bkz. 06_alarm_dengesi.md).",
        "",
        "## Sınırlılıklar",
        "",
        "- **İki hastane.** Dış doğrulama tek bir hastaneye (B) yapıldı; yarışmanın gizli üçüncü hastanesi "
        "(C) kamuya açık değil.",
        "- **Veri setinin yapısı.** Sepsis hastalarının kayıtlarının kesilmesi, yoğun bakımdaki saat gibi "
        "özellikleri gerçekte olduğundan daha bilgilendirici gösteriyor; skorlar iyimser olabilir.",
        "- **Etiket tanımı.** SepsisLabel, Sepsis-3 kriterlerinin geriye dönük uygulanmasıyla üretildi; "
        "gerçek klinik tanı zamanı farklı olabilir.",
        "- **Sınırlı hiperparametre araması.** Modeller makul varsayılanlarla eğitildi; sistematik bir arama "
        "(ör. Optuna) skorları bir miktar artırabilir.",
        "- **Prospektif değil.** Model gerçek zamanlı bir yoğun bakımda, klinisyenlerle birlikte test edilmedi.",
        "",
        "## Gelecek çalışmalar",
        "",
        "- Hastaneye özgü eşik ayarı / kalibrasyon ve alan uyarlaması (domain adaptation)",
        "- Kayıt kesilmesinden etkilenmeyen bir değerlendirme (ör. sabit gözlem penceresi)",
        "- Alarm zamanlamasını doğrudan hedefleyen bir kayıp fonksiyonu (çok erken alarmları azaltmak için)",
        "- MIMIC-IV / eICU gibi başka veri setlerinde dış doğrulama",
        "",
        "## Rapor dizini",
        "",
        "| Hafta | Rapor |",
        "|---|---|",
        "| 1 | [Keşif analizi](01_kesif_analizi.md) |",
        "| 2 | [Değerlendirme kurgusu ve klinik kurallar](02_degerlendirme.md) |",
        "| 3 | [Özellik mühendisliği](03_ozellikler.md) |",
        "| 4 | [LightGBM ve lojistik regresyon](04_modeller.md) |",
        "| 5 | [GRU ve Transformer](05_derin_ogrenme.md) |",
        "| 6 | [Açıklanabilirlik (SHAP)](06_aciklanabilirlik.md) · [Alarm dengesi](06_alarm_dengesi.md) |",
        "| 8 | Sonuçlar (bu rapor) |",
        "",
        "⚠️ Bu proje eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.",
        "",
    ]
    out = REPORTS_DIR / "08_sonuclar.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
