"""17_truncation_robust.py çıktılarından "kısayolun etkisi" raporunu üretir.

Çıktı: reports/09_kisayol_etkisi.md
Çalıştırma:  python scripts/18_report_truncation.py
"""

import json

import pandas as pd

from sepsisai.config import REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"sirs": "SIRS (klinik kural)", "lgbm": "LightGBM", "lgbm_no_time": "LightGBM (zaman bilgisi yok)",
         "gru": "GRU", "transformer": "Nedensel Transformer", "hour_only": "Sadece saat (referans)"}
MODELS = ["lgbm", "lgbm_no_time", "transformer", "gru", "sirs"]
SETUPS = {"internal": "İç test", "external": "A → B"}
HORIZONS = ["ilk 24 sa", "ilk 36 sa", "ilk 48 sa", "ilk 60 sa", "tam kayıt"]


def f(v, d=3) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def verdict(c) -> str:
    if c["alt_%95"] > 0:
        return "anlamlı şekilde daha iyi"
    if c["üst_%95"] < 0:
        return "anlamlı şekilde daha kötü"
    return "ayırt edilemiyor"


def ci_text(c) -> str:
    return f"{f(c['fark'], 3)} [{f(c['alt_%95'])}, {f(c['üst_%95'])}]"


def main() -> None:
    r = json.loads((RESULTS_DIR / "09_truncation.json").read_text(encoding="utf-8"))
    hz = pd.DataFrame(r["horizons"])
    win = pd.DataFrame(r["windows"])
    st = pd.DataFrame(r["stratified_auroc"])
    iv = pd.DataFrame(r["intervals_h48"])
    cmp_ = pd.DataFrame(r["comparisons_h48"])

    def table(metric: str, setup: str) -> str:
        t = hz[hz["setup"] == setup].pivot(index="model", columns="horizon", values=metric)
        t = t.reindex(index=MODELS, columns=HORIZONS).map(f)
        t.index = [NAMES[m] for m in t.index]
        return t.to_markdown()

    def window_table(setup: str) -> str:
        w = win[win["setup"] == setup].set_index("horizon").reindex(HORIZONS)
        w = w.assign(**{"sepsis_hasta_%": w["sepsis_hasta_%"].map(lambda v: f(v, 1)),
                        "pozitif_saat_%": w["pozitif_saat_%"].map(lambda v: f(v, 2))})
        return w[["hasta", "sepsis_hasta_%", "pozitif_saat_%"]].rename(columns={
            "hasta": "hasta", "sepsis_hasta_%": "pencerede sepsis gelişen hasta %",
            "pozitif_saat_%": "pozitif saat %"}).to_markdown()

    def strat_table(setup: str) -> str:
        t = st[st["setup"] == setup].set_index("saat_aralığı")
        cols = ["hour_only"] + MODELS
        out = t[cols].map(lambda v: f(v)).rename(columns=NAMES)
        out.insert(0, "pozitif saat %", t["pozitif_saat_%"].map(lambda v: f(v, 1)))
        return out.to_markdown()

    def ci_table(setup: str) -> str:
        t = iv[iv["setup"] == setup].set_index("model").reindex(MODELS)
        t = pd.DataFrame({"utility (ilk 48 sa)": [f"{f(u)} [{f(lo)}, {f(hi)}]" for u, lo, hi in
                                                  zip(t["utility"], t["alt_%95"], t["üst_%95"])]},
                         index=[NAMES[m] for m in t.index])
        return t.to_markdown()

    def cmp_table(setup: str) -> str:
        c = cmp_[cmp_["setup"] == setup]
        rows = [{"karşılaştırma": f"{NAMES[a]} − {NAMES[b]}", "fark [%95 GA]": ci_text(row),
                 "sonuç": verdict(row)} for (a, b), row in zip(zip(c["a"], c["b"]), c.to_dict("records"))]
        return pd.DataFrame(rows).to_markdown(index=False)

    u = lambda s, h, m: hz.query("setup == @s and horizon == @h and model == @m")["utility"].iloc[0]  # noqa: E731
    a = lambda s, h, m: hz.query("setup == @s and horizon == @h and model == @m")["auroc"].iloc[0]  # noqa: E731
    c = lambda s, x, y: cmp_.query("setup == @s and a == @x and b == @y").iloc[0]  # noqa: E731
    early = st[st["saat_aralığı"].isin(["0–12", "12–24", "24–36", "36–48"])]
    int_lgbm = early[early["setup"] == "internal"]["lgbm"]
    int_hour = early[early["setup"] == "internal"]["hour_only"]
    ext_early = early[early["setup"] == "external"]

    full, h48 = u("internal", "tam kayıt", "lgbm"), u("internal", "ilk 48 sa", "lgbm")
    nt_int, nt_ext = c("internal", "lgbm", "lgbm_no_time"), c("external", "lgbm", "lgbm_no_time")
    ls_ext, tl_ext = c("external", "lgbm", "sirs"), c("external", "lgbm", "transformer")

    lines = [
        "# 9. Kısayolun Etkisi: Kayıt Kesilmesinden Etkilenmeyen Değerlendirme",
        "",
        "## Neden?",
        "",
        "6. haftada bir kısayol bulundu: sepsis olmayan hastaların kayıtlarının %99,4'ü 60 saatten kısa, sepsis "
        "hastalarının kayıtları ise sepsis anından ~3 saat sonrasına kadar sürüyor. Bu yüzden ileri saatlerde "
        "\"hâlâ kayıtta olmak\" sepsisi ele veriyor. Bu bölüm, önceki skorların ne kadarının bu durumdan "
        "kaynaklandığını ölçüyor.",
        "",
        "## Yöntem",
        "",
        "1. **Zaman ufku:** Her hastanın sadece ilk *H* saati değerlendirildi (24, 36, 48, 60 saat ve tam kayıt). "
        "48 saatin altında sepsis olmayan hastaların çoğu hâlâ kayıtta olduğu için kısayol çalışamaz. "
        "Eşik her ufukta, doğrulama setinin aynı ufkunda yeniden seçildi. Modeller yeniden eğitilmedi.",
        "2. **Saat katmanlı AUROC:** Ayırt etme gücü aynı saat aralığındaki saatler arasında ölçüldü; böylece "
        "\"hasta kaç saattir yatıyor\" bilgisi nötrleşir. Referans olarak sadece saate bakan bir skor kullanıldı.",
        "3. **Güven aralıkları:** 48 saatlik ufukta 1.000 çekilişlik hasta bazlı eşleştirilmiş bootstrap.",
        "",
        "Kısa bir ufuk sınavı da değiştirir: penceresinin dışında sepsis gelişen hastalar o pencerede sepsis "
        "hastası sayılmaz ve geriye çoğunlukla erken sepsis gelişen, geçmişi kısa hastalar kalır:",
        "",
        "**İç test**",
        "",
        window_table("internal"),
        "",
        "**A → B**",
        "",
        window_table("external"),
        "",
        "## Sonuçlar",
        "",
        "![](figures/kisayol_ufuk.png)",
        "",
        "### Utility",
        "",
        "**İç test**",
        "",
        table("utility", "internal"),
        "",
        "**A → B**",
        "",
        table("utility", "external"),
        "",
        "### AUROC",
        "",
        "**İç test**",
        "",
        table("auroc", "internal"),
        "",
        "**A → B**",
        "",
        table("auroc", "external"),
        "",
        "### Saat sabitken ayırt etme gücü",
        "",
        "![](figures/kisayol_katmanli_auroc.png)",
        "",
        "**İç test**",
        "",
        strat_table("internal"),
        "",
        "**A → B**",
        "",
        strat_table("external"),
        "",
        "### İlk 48 saat: güven aralıkları ve karşılaştırmalar",
        "",
        "**İç test**",
        "",
        ci_table("internal"),
        "",
        cmp_table("internal"),
        "",
        "**A → B**",
        "",
        ci_table("external"),
        "",
        cmp_table("external"),
        "",
        "## Bulgular",
        "",
        f"1. **Gerçekçi değerlendirmede skor yaklaşık yarıya iniyor.** İç testte LightGBM tam kayıtta "
        f"{f(full)}, ilk 48 saatte {f(h48)}. Bu düşüşün iki kaynağı var: modelin yatış süresi kısayolu ve "
        f"sınavın kendisi. Zamanı hiç bilmeyen SIRS kuralı bile 48 saatte {f(u('internal', 'ilk 48 sa', 'sirs'))}, "
        f"tam kayıtta {f(u('internal', 'tam kayıt', 'sirs'))} alıyor: 60. saatten sonra kayıtta neredeyse sadece "
        "sepsis hastaları kaldığı için o saatlerde verilen hemen her alarm doğru sayılıyor.",
        f"2. **Ayırt etme gücü gerçek.** Saat sabit tutulduğunda (ilk 48 saatin 12'şer saatlik dilimleri) iç testte "
        f"LightGBM'in AUROC'u {f(int_lgbm.min())}–{f(int_lgbm.max())}; sadece saate bakan referans "
        f"{f(int_hour.min())}–{f(int_hour.max())}. Model sepsis riskini gerçekten fizyolojiden okuyabiliyor; "
        "zorlanılan şey utility'nin ödüllendirdiği zamanlama.",
        f"3. **Zaman bilgisinin avantajı kısayol dışında kayboluyor, başka hastanede tersine dönüyor.** İlk 48 saatte "
        f"LightGBM − zaman bilgisiz LightGBM: iç testte {ci_text(nt_int)} ({verdict(nt_int)}), B'de "
        f"{ci_text(nt_ext)} ({verdict(nt_ext)}). Yani yatış süresine dayanan model, kısayolun işlemediği "
        "gerçekçi koşullarda başka hastaneye daha kötü taşınıyor.",
        f"4. **B hastanesinin ilk 48 saatinde modeller klinik kural seviyesinde.** LightGBM "
        f"{f(u('external', 'ilk 48 sa', 'lgbm'))}, zaman bilgisiz LightGBM {f(u('external', 'ilk 48 sa', 'lgbm_no_time'))}, "
        f"Transformer {f(u('external', 'ilk 48 sa', 'transformer'))}, SIRS {f(u('external', 'ilk 48 sa', 'sirs'))}. "
        f"LightGBM − SIRS: {ci_text(ls_ext)} ({verdict(ls_ext)}). AUROC'ta LightGBM ve Transformer hâlâ önde "
        f"(LightGBM {f(a('external', 'ilk 48 sa', 'lgbm'))}, Transformer {f(a('external', 'ilk 48 sa', 'transformer'))}; "
        f"SIRS {f(a('external', 'ilk 48 sa', 'sirs'))}, GRU {f(a('external', 'ilk 48 sa', 'gru'))}), ama bu avantaj "
        "zamanında alarma dönüşmüyor.",
        f"5. **B'deki skorun neredeyse tamamı 60. saatten sonrasından geliyor.** LightGBM B'de ilk 60 saatte "
        f"{f(u('external', 'ilk 60 sa', 'lgbm'))}, tam kayıtta {f(u('external', 'tam kayıt', 'lgbm'))}.",
        f"6. **İlk saatler en zor kısım.** B'de 0–12. saat diliminde LightGBM'in AUROC'u "
        f"{f(ext_early[ext_early['saat_aralığı'] == '0–12']['lgbm'].iloc[0])}, SIRS "
        f"{f(ext_early[ext_early['saat_aralığı'] == '0–12']['sirs'].iloc[0])}: yoğun bakıma yeni gelen hastada "
        "model, başka bir hastanede basit klinik kuralın gerisinde kalıyor.",
        f"7. **Transformer kısayol dışında da LightGBM'den ayırt edilemiyor.** B'de ilk 48 saatte "
        f"LightGBM − Transformer: {ci_text(tl_ext)} ({verdict(tl_ext)}); zaman bilgisiz LightGBM ise "
        f"Transformer'dan anlamlı şekilde iyi ({ci_text(c('external', 'transformer', 'lgbm_no_time'))}, "
        "Transformer − zaman bilgisiz LightGBM).",
        "",
        "## Ne anlama geliyor?",
        "",
        f"Önceki raporlardaki skorlar (iç test {f(full)}, B {f(u('external', 'tam kayıt', 'lgbm'))}), bu veri setinin "
        "yapısından dolayı iyimser. Kısayolun işlemediği ilk 48 saatte model aynı hastanelerde hâlâ klinik kuralın "
        f"çok üstünde ({f(h48)} ve {f(u('internal', 'ilk 48 sa', 'sirs'))}), ama hiç görmediği bir hastanede klinik "
        "kural seviyesine iniyor. Bu, PhysioNet 2019 verisiyle yapılan değerlendirmelerin kayıt uzunluğunu "
        "hesaba katması gerektiğini gösteriyor.",
        "",
        "**Sonraki adım:** Kısayola dayanmayan bir eğitim. Zaman bilgisi olmayan modelin kısayol dışında başka "
        "hastaneye daha iyi taşınması (bulgu 3), bunun doğru yön olduğunu düşündürüyor.",
        "",
    ]
    out = REPORTS_DIR / "09_kisayol_etkisi.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-22:]))


if __name__ == "__main__":
    main()
