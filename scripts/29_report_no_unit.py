"""28_no_unit_features.py çıktılarından "ünite bilgisi olmadan eğitim" raporunu ve grafiğini üretir.

Grafik iki dilde (README için) üretilir; Türkçe sürümü rapor da kullanır:
  no_unit.png   B hastanesinde ünite gruplarına göre utility ve yanlış alarm, iki model, 3 tohum

Çıktı: reports/13_unite_bilgisi.md, reports/figures/readme/{,tr/}no_unit.png
Çalıştırma:  python scripts/29_report_no_unit.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
OUT_DIRS = {"en": FIGURES_DIR / "readme", "tr": FIGURES_DIR / "readme" / "tr"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLORS = {"lgbm": "#2a78d6", "lgbm_no_unit": "#eb6834"}
VARIANTS = ["lgbm", "lgbm_no_unit"]
UNITS = ["micu", "sicu", "unknown"]
TESTS = ["internal", "same_hospital", "external"]


def tr_num(v, d=3) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def en_num(v, d=3) -> str:
    return f"{v:.{d}f}".replace("-", "−")


TEXT = {
    "en": {
        "num": en_num, "pct": lambda v: f"{v:.0f}%",
        "variants": {"lgbm": "With ICU unit fields (194 features)", "lgbm_no_unit": "Without ICU unit fields (192)"},
        "units": {"micu": "Medical ICU", "sicu": "Surgical ICU", "unknown": "Unit not recorded"},
        "title": "Hospital B: removing the ICU unit fields from the hospital-A model",
        "u": "Utility (complete records)", "fa": "Non-septic patients with ≥ 1 alarm",
        "note": "Large marker: mean of 3 seeds · small dots: individual seeds · thresholds from hospital A's validation set",
    },
    "tr": {
        "num": tr_num, "pct": lambda v: f"%{v:.0f}",
        "variants": {"lgbm": "Ünite bilgisiyle (194 özellik)", "lgbm_no_unit": "Ünite bilgisi olmadan (192)"},
        "units": {"micu": "Dahili YBÜ", "sicu": "Cerrahi YBÜ", "unknown": "Ünite kayıtlı değil"},
        "title": "B hastanesi: A modelinden yoğun bakım ünitesi bilgisini çıkarmak",
        "u": "Utility (tam kayıt)", "fa": "En az bir alarm alan sepsis olmayan hasta",
        "note": "Büyük işaret: 3 tohumun ortalaması · küçük noktalar: tek tek tohumlar · eşikler A'nın doğrulama setinden",
    },
}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figure(lang: str, units: pd.DataFrame) -> None:
    """Büyük nokta / çubuk: 3 tohumun ortalaması; küçük noktalar: tek tek tohumlar."""
    t = TEXT[lang]
    e = units[units["test"] == "external"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), facecolor=SURFACE, sharey=True)
    y = np.arange(len(UNITS))
    off = {"lgbm": -0.16, "lgbm_no_unit": 0.16}
    for ax, metric, xlabel in [(axes[0], "utility", t["u"]), (axes[1], "false_alarm_%", t["fa"])]:
        style(ax)
        for v in VARIANTS:
            d = e[e["variant"] == v]
            mean = d.groupby("unit")[metric].mean().reindex(UNITS)
            if metric == "utility":
                ax.plot(mean, y + off[v], "o", color=COLORS[v], ms=8, mec=SURFACE, mew=1, label=t["variants"][v],
                        zorder=3)
            else:
                ax.barh(y + off[v], mean, height=0.3, color=COLORS[v], alpha=0.85)
                for yy, val in zip(y + off[v], mean):
                    ax.text(1.2, yy, t["pct"](val), va="center", fontsize=8.5, color="white", fontweight="bold")
            for _, row in d.iterrows():
                ax.plot(row[metric], UNITS.index(row["unit"]) + off[v], "o", ms=3.5, color=INK if metric != "utility"
                        else COLORS[v], alpha=0.55 if metric == "utility" else 0.45, mew=0, zorder=4)
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK_2)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["pct"](v)))
    axes[0].set_yticks(y, [t["units"][u] for u in UNITS])
    axes[0].set_ylim(len(UNITS) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(t["title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.99, 0.955, t["note"], fontsize=7.8, color=MUTED, ha="right")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    OUT_DIRS[lang].mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[lang] / "no_unit.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def f(v, d=3) -> str:
    return tr_num(v, d)


def ci_txt(v, lo, hi, d=3) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def diff_txt(c) -> str:
    return f"{'+' if c['fark'] > 0 else ''}{f(c['fark'])} [{f(c['alt_%95'])}, {f(c['üst_%95'])}]"


def verdict(lo, hi) -> str:
    return "anlamlı şekilde daha iyi" if lo > 0 else "anlamlı şekilde daha kötü" if hi < 0 else "ayırt edilemiyor"


def main() -> None:
    r = json.loads((RESULTS_DIR / "13_no_unit.json").read_text(encoding="utf-8"))
    rows, units = pd.DataFrame(r["rows"]), pd.DataFrame(r["units"])
    iv, cmp_ = pd.DataFrame(r["intervals"]), pd.DataFrame(r["comparisons"])
    uci, gaps = pd.DataFrame(r["unit_intervals"]), pd.DataFrame(r["unit_gaps"])
    for lang in ["en", "tr"]:
        figure(lang, units)
    T = TEXT["tr"]

    agg = rows.groupby(["test", "variant"])[["utility_full", "utility_48", "auroc_full", "auroc_48"]].agg(["mean", "std"])
    uagg = units.groupby(["test", "variant", "unit"])[["utility", "false_alarm_%", "timely_%", "e_o48", "auroc48"]].mean()
    test_names = {"internal": "İç test", "same_hospital": "A → A", "external": "A → B"}

    def overall_table() -> str:
        out = []
        for test in TESTS:
            for v in VARIANTS:
                a = agg.loc[(test, v)]
                pm = lambda k: f"{f(a[(k, 'mean')])} ± {f(a[(k, 'std')])}"  # noqa: E731
                out.append({"test": test_names[test], "model": T["variants"][v], "utility (tam kayıt)": pm("utility_full"),
                            "utility (ilk 48 sa)": pm("utility_48"), "AUROC (tam kayıt)": pm("auroc_full"),
                            "AUROC (ilk 48 sa)": pm("auroc_48")})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def ci_table() -> str:
        out = []
        for test in TESTS:
            i = iv[iv["test"] == test].set_index("variant")
            c = cmp_[cmp_["test"] == test].iloc[0]
            out.append({"test": test_names[test],
                        "ünite bilgisiyle": ci_txt(i.loc["lgbm", "utility"], i.loc["lgbm", "alt_%95"], i.loc["lgbm", "üst_%95"]),
                        "ünite bilgisi olmadan": ci_txt(i.loc["lgbm_no_unit", "utility"], i.loc["lgbm_no_unit", "alt_%95"],
                                                        i.loc["lgbm_no_unit", "üst_%95"]),
                        "fark (olmadan − ile)": diff_txt(c), "sonuç": verdict(c["alt_%95"], c["üst_%95"])})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def unit_table(test: str) -> str:
        out = []
        for g in UNITS:
            for v in VARIANTS:
                a = uagg.loc[(test, v, g)]
                out.append({"ünite": T["units"][g], "model": T["variants"][v], "utility": f(a["utility"]),
                            "yanlış alarm alan hasta": f"%{f(a['false_alarm_%'], 0)}",
                            "zamanında yakalanan": f"%{f(a['timely_%'], 0)}", "AUROC (ilk 48 sa)": f(a["auroc48"]),
                            "E/O (ilk 48 sa)": f(a["e_o48"], 2)})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def unit_ci_table(test: str) -> str:
        out = []
        u = uci[uci["test"] == test]
        for g in UNITS:
            x = u[u["unit"] == g].set_index("variant")
            d = x.loc["diff"]
            out.append({"ünite": T["units"][g],
                        "ünite bilgisiyle": ci_txt(x.loc["lgbm", "utility"], x.loc["lgbm", "alt_%95"], x.loc["lgbm", "üst_%95"]),
                        "ünite bilgisi olmadan": ci_txt(x.loc["lgbm_no_unit", "utility"], x.loc["lgbm_no_unit", "alt_%95"],
                                                        x.loc["lgbm_no_unit", "üst_%95"]),
                        "fark (olmadan − ile)": diff_txt(d), "sonuç": verdict(d["alt_%95"], d["üst_%95"])})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def gap_table() -> str:
        out = []
        for g in gaps.to_dict("records"):
            out.append({"test": test_names[g["test"]], "model": T["variants"][g["variant"]],
                        "en iyi − en kötü ünite": f"{T['units'][g['best']]} − {T['units'][g['worst']]}",
                        "fark [%95 GA]": ci_txt(g["diff"], g["lo"], g["hi"]),
                        "sonuç": "anlamlı" if g["lo"] > 0 else "ayırt edilemiyor"})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    lines = [
        "# 13. Ünite Bilgisi Olmadan Eğitim",
        "",
        "## Soru",
        "",
        "12. aşamada, A'da eğitilen model B hastanesinde dahili yoğun bakım (Unit1) hastalarında belirgin şekilde "
        "daha kötüydü: AUROC aynıyken çok daha fazla yanlış alarm veriyordu. Ünite alanları modelin girdisi ve A "
        "hastanesindeki hastaların ~%47'sinde hiç kayıtlı değil; model \"ünite kayıtlı değil\" bilgisini düşük risk "
        "gibi öğrenmiş görünüyordu. Bu aşamanın sorusu: **Ünite bilgisi modelden çıkarılırsa ünite grupları arasındaki "
        "fark kapanır mı, ve bunun genel başarıya bedeli ne?**",
        "",
        "## Yöntem",
        "",
        f"- İki LightGBM: mevcut model ({r['n_features']['lgbm']} özellik) ve aynı ayarlarla, Unit1 ve Unit2 "
        f"olmadan eğitilen model ({r['n_features']['lgbm_no_unit']} özellik).",
        f"- Her biri {len(r['seeds'])} tohumla ({', '.join(map(str, r['seeds']))}), iki düzende: iç test ve A'da eğit "
        "→ A test ve B. Eşikler doğrulama setinde (tam kayıt ve ilk 48 saat için ayrı ayrı) seçildi.",
        f"- Tohum 42 modelleri hasta bazlı eşleştirilmiş bootstrap ({r['n_boot']} çekiliş) ile karşılaştırıldı; "
        "ünite grupları arasındaki farkın güven aralığı bağımsız bootstrap'lerin farkıyla hesaplandı.",
        "",
        "## Sonuçlar",
        "",
        "![](figures/readme/tr/no_unit.png)",
        "",
        "### Genel başarı (3 tohumun ortalaması ± std)",
        "",
        overall_table(),
        "",
        "### Tohum 42: güven aralıkları ve eşleştirilmiş fark (tam kayıt)",
        "",
        ci_table(),
        "",
        "### Ünite gruplarında (3 tohumun ortalaması, tam kayıt)",
        "",
        "**A → B**",
        "",
        unit_table("external"),
        "",
        "**İç test**",
        "",
        unit_table("internal"),
        "",
        "### Ünite gruplarında güven aralıkları (tohum 42, tam kayıt)",
        "",
        "**A → B**",
        "",
        unit_ci_table("external"),
        "",
        "**İç test**",
        "",
        unit_ci_table("internal"),
        "",
        "### En iyi ve en kötü ünite arasındaki fark (tohum 42)",
        "",
        gap_table(),
        "",
    ]
    text = "\n".join(lines) + findings(r, agg, uagg, uci, cmp_, gaps)
    (REPORTS_DIR / "13_unite_bilgisi.md").write_text(text, encoding="utf-8")
    print(f"Rapor: {REPORTS_DIR / '13_unite_bilgisi.md'}")


def findings(r, agg, uagg, uci, cmp_, gaps) -> str:
    """Bulgular ve yorum: sayılar sonuç dosyasından okunur."""
    units = pd.DataFrame(r["units"])
    e = units[units["test"] == "external"]
    per_seed = e.pivot_table(index=["seed", "variant"], columns="unit", values="utility")
    per_seed["gap"] = per_seed["unknown"] - per_seed["micu"]
    gap_mean = per_seed.groupby("variant")["gap"].agg(["mean", "std"])
    micu = e[e["unit"] == "micu"].pivot_table(index="seed", columns="variant", values="utility")
    improved = int((micu["lgbm_no_unit"] > micu["lgbm"]).sum())

    m = lambda test, v, k="utility_full": agg.loc[(test, v), (k, "mean")]  # noqa: E731
    sd = lambda test, v, k="utility_full": agg.loc[(test, v), (k, "std")]  # noqa: E731
    ua = lambda v, g, k: uagg.loc[("external", v, g), k]  # noqa: E731
    c = lambda test: cmp_[cmp_["test"] == test].iloc[0]  # noqa: E731
    d = lambda g: uci.query("test == 'external' and unit == @g and variant == 'diff'").iloc[0]  # noqa: E731
    gp = lambda v: gaps.query("test == 'external' and variant == @v").iloc[0]  # noqa: E731
    seeds = ", ".join(f"{f(a)} → {f(b)}" for a, b in zip(micu["lgbm"], micu["lgbm_no_unit"]))
    lines = [
        "## Bulgular",
        "",
        f"1. **Ünite bilgisinin genel başarıya katkısı çok küçük.** 3 tohumun ortalamasında iç testte "
        f"{f(m('internal', 'lgbm'))} → {f(m('internal', 'lgbm_no_unit'))}, A → B'de "
        f"{f(m('external', 'lgbm'))} ± {f(sd('external', 'lgbm'))} → {f(m('external', 'lgbm_no_unit'))} ± "
        f"{f(sd('external', 'lgbm_no_unit'))}; farklar tohumlar arası oynamanın içinde. Tohum 42'de eşleştirilmiş "
        f"fark iç testte {diff_txt(c('internal'))} (sınırda), B'de {diff_txt(c('external'))} "
        f"({verdict(c('external')['alt_%95'], c('external')['üst_%95'])}).",
        f"2. **Tohum 42'de dahili YBÜ belirgin şekilde iyileşiyor, ama bu tutarlı değil.** Tohum 42'de B'nin dahili "
        f"YBÜ hastalarında utility {diff_txt(d('micu'))} artıyor (anlamlı). Üç tohumda ise sonuç {seeds}; sadece "
        f"{improved} tohumda iyileşme var. Tek tohumlu bir bootstrap'in yanıltabileceği, 10. aşamadaki dersin aynısı.",
        f"3. **Alarmlar üniteler arasında yer değiştiriyor.** Ünite bilgisi olmadan, B'de dahili YBÜ'de yanlış alarm "
        f"alan hasta oranı %{f(ua('lgbm', 'micu', 'false_alarm_%'), 0)} → %{f(ua('lgbm_no_unit', 'micu', 'false_alarm_%'), 0)} "
        f"düşüyor, cerrahi YBÜ'de ise %{f(ua('lgbm', 'sicu', 'false_alarm_%'), 0)} → "
        f"%{f(ua('lgbm_no_unit', 'sicu', 'false_alarm_%'), 0)} artıyor (3 tohum ortalaması). Tohum 42'de cerrahi YBÜ'nün "
        f"utility'si {diff_txt(d('sicu'))} düşüyor. Model hastaları ünite içinde aynı iyilikte sıralıyor (dahili YBÜ'de "
        f"AUROC {f(ua('lgbm', 'micu', 'auroc48'))} ve {f(ua('lgbm_no_unit', 'micu', 'auroc48'))}); değişen, tek bir "
        "eşiğin hangi ünitede ne kadar alarm ürettiği.",
        f"4. **Ünite farkı biraz daralıyor ama kapanmıyor.** B'de ünitesi kayıtlı olmayanlar ile dahili YBÜ arasındaki "
        f"utility farkı 3 tohumda ortalama {f(gap_mean.loc['lgbm', 'mean'])} ± {f(gap_mean.loc['lgbm', 'std'])} → "
        f"{f(gap_mean.loc['lgbm_no_unit', 'mean'])} ± {f(gap_mean.loc['lgbm_no_unit', 'std'])}. Tohum 42'de fark "
        f"{ci_txt(gp('lgbm')['diff'], gp('lgbm')['lo'], gp('lgbm')['hi'])} → "
        f"{ci_txt(gp('lgbm_no_unit')['diff'], gp('lgbm_no_unit')['lo'], gp('lgbm_no_unit')['hi'])}; hâlâ anlamlı.",
        "",
        "## Ne anlama geliyor?",
        "",
        "- **12. aşamadaki tahmin kısmen doğru, ama asıl sebep değil.** Ünite bilgisi alarmların hangi üniteye "
        "düştüğünü etkiliyor, fakat dahili YBÜ'nün B'deki düşük skoru onsuz da büyük ölçüde sürüyor. Fark muhtemelen "
        "ünitelerin hasta karışımından ve tüm hastalara tek bir eşik uygulanmasından geliyor.",
        "- **Özelliği çıkarmak ucuz ama çözüm değil.** Genel başarıya bedeli neredeyse yok; kayıt alışkanlığına "
        "dayanan bir sinyali kaldırdığı için modeli daha savunulabilir kılıyor. Ama ünite farkını kapatmıyor, alarm "
        "yükünü cerrahi YBÜ'ye kaydırıyor.",
        "- **Daha umut verici yol: ünite bazında eşik ya da kalibrasyon.** Aynı AUROC'la farklı alarm yükü, her ünite "
        "için ayrı eşik (ya da 12. aşamadaki gibi ünite bazında yeniden kalibrasyon) seçilerek dengelenebilir. Bu, "
        "yeni hastanede ünite başına yerel veri gerektirir.",
        "- **Yöntem dersi tekrarlandı:** Tohum 42'deki \"anlamlı\" iyileşme üç tohumda tutarlı çıkmadı. Alt grup "
        "sonuçları da tek tohumla değil, birden çok tohumla raporlanmalı.",
        "",
        "**Sınırlılıklar:** Sadece LightGBM ve sadece ünite alanları denendi; ölçüm sayıları gibi diğer kayıt "
        "alışkanlığı sinyalleri (10. aşamadaki \"zaman bilgisi yok\" modeli bunların bir kısmını çıkarıyordu) ayrıca "
        "incelenmedi. Ünite bilgisi B'de hastaların ~%30'unda kayıtlı değil; bu hastaların gerçekte hangi ünitede "
        "yattığı bilinmiyor.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
