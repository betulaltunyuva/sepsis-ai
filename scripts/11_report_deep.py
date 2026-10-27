"""10_train_deep.py çıktılarından 5. hafta raporunu üretir.

Çıktı: reports/05_derin_ogrenme.md
Çalıştırma:  python scripts/11_report_deep.py
"""

import json

import pandas as pd

from sepsisai.config import REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {
    "lgbm": "LightGBM (4. hafta, 194 elle hazırlanmış özellik)",
    "gru": "GRU (ham dizi)",
    "transformer": "Nedensel Transformer (ham dizi)",
    "lgbm+gru": "LightGBM + GRU ortalaması",
}
SETUPS = {"internal": "İç test", "same_hospital": "A → A", "external": "A → B (dış doğrulama)"}


def main() -> None:
    res = pd.DataFrame(json.loads((RESULTS_DIR / "05_metrics.json").read_text(encoding="utf-8")))
    r = res.set_index(["setup", "model"])
    u = lambda s, m: r.loc[(s, m), "utility"]  # noqa: E731

    summary = res.pivot(index="model", columns="setup", values="utility").loc[list(NAMES), list(SETUPS)]
    summary.index = [NAMES[m] for m in summary.index]
    summary.columns = [SETUPS[s] for s in summary.columns]

    def detail(setup: str) -> str:
        t = res[res["setup"] == setup].set_index("model").loc[
            list(NAMES), ["utility", "auroc", "auprc", "alarm_orani_%", "threshold"]]
        t.index = [NAMES[m] for m in t.index]
        return t.round(3).to_markdown()

    drop = {m: u("same_hospital", m) - u("external", m) for m in NAMES}
    drops = pd.Series(drop).rename(index=NAMES).rename("A→A ile A→B farkı").round(3)
    ens_gain_int = u("internal", "lgbm+gru") - u("internal", "lgbm")
    ens_gain_ext = u("external", "lgbm+gru") - u("external", "lgbm")

    lines = [
        "# 5. Derin Öğrenme: GRU ve Nedensel Transformer",
        "",
        "## Yaklaşım",
        "",
        "LightGBM'e elle hazırlanmış 194 özellik (trendler, klinik skorlar...) veriliyordu. Dizi modellerine ise "
        "her saat için sadece **ham** bilgi verildi ve trendleri kendilerinin öğrenmesi beklendi:",
        "",
        "- son ölçülen değer (34), bu saatte ölçüldü mü (34), son ölçümden geçen süre (34), yaş/cinsiyet/ünite/süre (7)",
        "- **GRU:** hastanın geçmişini bir hafıza vektöründe özetleyerek saat saat ilerler",
        "- **Nedensel Transformer:** her saat, kendisi ve önceki tüm saatlere dikkat (attention) ile bakar; "
        "gelecek saatler maskelenir",
        "- **LightGBM + GRU:** iki modelin logit ortalaması (farklı türde hatalar yapan modelleri birleştirmek)",
        "",
        "İki model de geleceği göremez; `tests/test_deep.py` bunu doğrular. Eğitim: saatlik ağırlıklı çapraz entropi, "
        "AdamW, val AUPRC ile erken durdurma. Eşik val setinde utility'ye göre seçildi.",
        "",
        "## Özet (test setleri, normalize utility)",
        "",
        summary.round(3).to_markdown(),
        "",
        "## Ayrıntı: iç test",
        "",
        detail("internal"),
        "",
        "## Ayrıntı: A → B dış doğrulama",
        "",
        detail("external"),
        "",
        "## Hastane değişince ne kadar kayıp var?",
        "",
        "Aynı A modeli, A'nın test hastalarında ve B hastanesinde:",
        "",
        drops.to_frame().to_markdown(),
        "",
        "## Yorum",
        "",
        f"1. **Aynı hastanede LightGBM açık ara önde.** İç testte LightGBM {u('internal', 'lgbm'):.3f}, "
        f"GRU {u('internal', 'gru'):.3f}, Transformer {u('internal', 'transformer'):.3f}. Bu, tablo verisinde "
        "sık görülen bir sonuç: elle hazırlanmış özellikler (trendler, klinik skorlar, ölçüm sıklığı) bu veri "
        "boyutunda derin modelin kendi başına öğrenebildiğinden daha güçlü.",
        f"2. **Ama başka hastaneye en iyi Transformer taşınıyor.** B hastanesinde Transformer "
        f"{u('external', 'transformer'):.3f}, LightGBM {u('external', 'lgbm'):.3f}, GRU {u('external', 'gru'):.3f}. "
        f"Hastane değişince Transformer {drop['transformer']:.2f} puan kaybediyor; LightGBM {drop['lgbm']:.2f}, "
        f"GRU {drop['gru']:.2f}. Olası açıklama: LightGBM'in özellikleri ve ağaç bölmeleri A hastanesinin ölçüm "
        "alışkanlıklarına (ne sıklıkla tahlil istendiği gibi) daha sıkı uyum sağlıyor.",
        f"3. **GRU ile Transformer'ın farkı dikkat çekici.** Aynı girdilerle GRU B'de Transformer'dan çok daha "
        f"fazla düşüyor ({drop['gru']:.2f} ve {drop['transformer']:.2f}). "
        "Transformer her saatte tüm geçmişe doğrudan bakabiliyor; GRU ise geçmişi tek bir hafıza vektörüne "
        "sıkıştırıyor ve bu sıkıştırma A'ya özgü kalıpları ezberlemeye daha açık olabilir.",
        f"4. **Birleştirme kazandırmadı.** LightGBM + GRU ortalaması iç testte {ens_gain_int:+.3f}, "
        f"B'de {ens_gain_ext:+.3f} puan fark yaratıyor. AUPRC biraz artsa da alarm zamanlaması bozuluyor.",
        "5. **Sınırlılık:** Her model tek bir rastgele tohumla bir kez eğitildi ve güven aralığı hesaplanmadı. "
        "0,01-0,02'lik farklar gürültü olabilir; Transformer'ın B'deki üstünlüğü (0,272 ve 0,262) kesin bir "
        "sonuç değil, umut verici bir işaret. Farklı tohumlarla tekrar ve hasta bazlı bootstrap güven aralığı "
        "ileride eklenmeli.",
        "",
    ]
    out = REPORTS_DIR / "05_derin_ogrenme.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
