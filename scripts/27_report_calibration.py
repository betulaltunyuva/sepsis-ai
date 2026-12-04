"""26_calibration_subgroups.py çıktılarından "kalibrasyon ve alt gruplar" raporunu ve grafiklerini üretir.

Grafikler iki dilde (README için) üretilir; Türkçe sürümler rapor tarafından da kullanılır:
  calibration.png     güvenilirlik eğrileri: iç test, A → A, A → B (ilk 48 sa)
  recalibration.png   B'de yeniden kalibrasyon: önce/sonra eğrisi ve B'den kullanılan hasta sayısına göre utility
  subgroups.png       alt gruplarda utility ve AUROC, %95 güven aralığıyla

Çıktı: reports/12_kalibrasyon_alt_gruplar.md, reports/figures/readme/{,tr/}{calibration,recalibration,subgroups}.png
Çalıştırma:  python scripts/27_report_calibration.py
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
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
MODEL_COLORS = {"lgbm": BLUE, "lgbm_h48": GREEN}
METHOD_COLORS = {"none": MUTED, "threshold": ORANGE, "platt": BLUE, "isotonic": GREEN}
TEST_COLORS = {"internal": BLUE, "external": ORANGE}
TESTS = ["internal", "same_hospital", "external"]
ATTRS = ["age_group", "sex", "unit", "hospital"]
GROUP_ORDER = {"age_group": ["<45", "45-64", "65-79", "80+"], "sex": ["female", "male"],
               "unit": ["micu", "sicu", "unknown"], "hospital": ["A", "B"]}


def tr_num(v, d=2) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def en_num(v, d=2) -> str:
    return f"{v:.{d}f}".replace("-", "−")


TEXT = {
    "en": {
        "num": en_num,
        "pct": lambda v: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%",
        "int": lambda n: f"{n:,}",
        "models": {"lgbm": "LightGBM (full records)", "lgbm_h48": "LightGBM (first 48 h only)"},
        "tests": {"internal": "Internal test", "same_hospital": "A → A (same hospital)",
                  "external": "A → B (unseen hospital)"},
        "cal_title": "Calibration: does a predicted risk of X% mean X%? (first 48 h of each stay)",
        "cal_x": "Predicted risk (hourly)", "cal_y": "Observed sepsis-label rate",
        "perfect": "Perfect calibration",
        "cal_box": "E/O {eo} · slope {sl}",
        "cal_note": "Each dot: 1/20 of the hours, sorted by predicted risk · log scale · "
                    "E/O > 1: the model overestimates risk · slope < 1: predictions too extreme",
        "recal_title": "Hospital B: recalibrating the hospital-A model with local patients",
        "recal_left": "B test set, before and after ({n} local patients)",
        "recal_right": "Alarm performance: recalibration does not help",
        "recal_x": "Local patients from hospital B (log scale)",
        "recal_u": "Normalized utility (B test, first 48 h)",
        "methods": {"none": "No adaptation", "threshold": "Re-pick threshold on B sample",
                    "platt": "Platt recalibration", "isotonic": "Isotonic recalibration"},
        "recal_note": "Line: mean of 5 repeats with different patients · band: ±1 SD · "
                      "recalibrated models keep hospital A's probability threshold · ranking (AUROC) unchanged",
        "sub_title": "Subgroups: main LightGBM model, 95% patient-level bootstrap CIs",
        "sub_u": "Utility (full records)", "sub_a": "AUROC (first 48 h)",
        "attrs": {"age_group": "Age", "sex": "Sex", "unit": "ICU type", "hospital": "Hospital"},
        "groups": {"<45": "< 45", "45-64": "45–64", "65-79": "65–79", "80+": "80 +", "female": "Female",
                   "male": "Male", "micu": "Medical ICU", "sicu": "Surgical ICU", "unknown": "Not recorded",
                   "A": "A", "B": "B"},
        "sub_tests": {"internal": "Internal test", "external": "A → B"},
    },
    "tr": {
        "num": tr_num,
        "pct": lambda v: f"%{v:.0f}" if v >= 1 else f"%{v:.1f}".replace(".", ","),
        "int": lambda n: f"{n:,}".replace(",", "."),
        "models": {"lgbm": "LightGBM (tam kayıt)", "lgbm_h48": "LightGBM (ilk 48 sa ile eğitim)"},
        "tests": {"internal": "İç test", "same_hospital": "A → A (aynı hastane)",
                  "external": "A → B (görülmemiş hastane)"},
        "cal_title": "Kalibrasyon: model %X risk dediğinde gerçekten %X mi? (her hastanın ilk 48 saati)",
        "cal_x": "Tahmin edilen risk (saatlik)", "cal_y": "Gözlenen sepsis etiketi oranı",
        "perfect": "Mükemmel kalibrasyon",
        "cal_box": "E/O {eo} · eğim {sl}",
        "cal_note": "Her nokta: tahmine göre sıralanmış saatlerin 1/20'si · log ölçek · "
                    "E/O > 1: model riski abartıyor · eğim < 1: tahminler fazla uç",
        "recal_title": "B hastanesi: A modelini yerel hastalarla yeniden kalibre etmek",
        "recal_left": "B test seti, önce ve sonra ({n} yerel hasta)",
        "recal_right": "Alarm başarısı: yeniden kalibrasyon yardımcı olmuyor",
        "recal_x": "B hastanesinden kullanılan hasta (log ölçek)",
        "recal_u": "Normalize utility (B test, ilk 48 sa)",
        "methods": {"none": "Uyarlama yok", "threshold": "Eşiği B örneğinde yeniden seç",
                    "platt": "Platt ile yeniden kalibrasyon", "isotonic": "İzotonik yeniden kalibrasyon"},
        "recal_note": "Çizgi: farklı hastalarla 5 tekrarın ortalaması · bant: ±1 std · "
                      "kalibre edilen modellerde A'nın olasılık eşiği korunur · sıralama (AUROC) değişmez",
        "sub_title": "Alt gruplar: ana LightGBM modeli, hasta bazlı bootstrap %95 güven aralıkları",
        "sub_u": "Utility (tam kayıt)", "sub_a": "AUROC (ilk 48 sa)",
        "attrs": {"age_group": "Yaş", "sex": "Cinsiyet", "unit": "Yoğun bakım tipi", "hospital": "Hastane"},
        "groups": {"<45": "< 45", "45-64": "45–64", "65-79": "65–79", "80+": "80 +", "female": "Kadın",
                   "male": "Erkek", "micu": "Dahili YBÜ", "sicu": "Cerrahi YBÜ", "unknown": "Kayıtlı değil",
                   "A": "A", "B": "B"},
        "sub_tests": {"internal": "İç test", "external": "A → B"},
    },
}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, lang: str, name: str) -> None:
    OUT_DIRS[lang].mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[lang] / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pct_formatter(t):
    def fmt(v, _):
        v = 100 * v
        if v >= 1:
            return t["pct"](v)
        return (f"{v:.1f}%" if t is TEXT["en"] else f"%{v:.1f}".replace(".", ",")) if v >= 0.1 else \
            (f"{v:.2f}%" if t is TEXT["en"] else f"%{v:.2f}".replace(".", ","))
    return plt.FuncFormatter(fmt)


# ---------------------------------------------------------------- grafikler

def calibration_figure(lang, cal: pd.DataFrame, curves: pd.DataFrame) -> None:
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=SURFACE, sharey=True)
    lo, hi = 1e-3, 0.5
    for ax, test in zip(axes, TESTS):
        style(ax)
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.2, ls="--", label=t["perfect"])
        for i, model in enumerate(["lgbm", "lgbm_h48"]):
            c = curves.query("test == @test and model == @model and window == '48'")
            ax.plot(c["mean_pred"], c["observed"].clip(lower=lo * 0.6), "o-", color=MODEL_COLORS[model], ms=4,
                    lw=1.6, mec=SURFACE, mew=0.8, label=t["models"][model])
            s = cal.query("test == @test and model == @model and window == '48'").iloc[0]
            ax.text(0.03, 0.97 - 0.075 * i, t["cal_box"].format(eo=t["num"](s["e_o"]), sl=t["num"](s["slope"])),
                    transform=ax.transAxes, fontsize=8.5, color=MODEL_COLORS[model], va="top", fontweight="bold")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo * 0.5, hi)
        ax.xaxis.set_major_formatter(pct_formatter(t))
        ax.yaxis.set_major_formatter(pct_formatter(t))
        ax.minorticks_off()
        ax.set_title(t["tests"][test], fontsize=10, color=INK, loc="left")
        ax.set_xlabel(t["cal_x"], fontsize=9, color=INK_2)
    axes[0].set_ylabel(t["cal_y"], fontsize=9, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(t["cal_title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.5, 0.01, t["cal_note"], fontsize=7.8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, lang, "calibration.png")


def recalibration_figure(lang, recal: dict) -> None:
    t = TEXT[lang]
    rows, curves = pd.DataFrame(recal["rows"]), pd.DataFrame(recal["curves"])
    sizes = recal["sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)

    ax = axes[0]
    style(ax)
    lo, hi = 1e-3, 0.5
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.2, ls="--", label=t["perfect"])
    for method in ["none", "platt", "isotonic"]:
        c = curves[curves["method"] == method]
        ax.plot(c["mean_pred"], c["observed"].clip(lower=lo * 0.6), "o-", color=METHOD_COLORS[method], ms=4,
                lw=1.6, mec=SURFACE, mew=0.8, label=t["methods"][method])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo * 0.5, hi)
    ax.xaxis.set_major_formatter(pct_formatter(t))
    ax.yaxis.set_major_formatter(pct_formatter(t))
    ax.minorticks_off()
    ax.set_title(t["recal_left"].format(n=t["int"](recal["curve_n"])), fontsize=10, color=INK, loc="left")
    ax.set_xlabel(t["cal_x"], fontsize=9, color=INK_2)
    ax.set_ylabel(t["cal_y"], fontsize=9, color=INK_2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    style(ax)
    none_u = rows.loc[rows["method"] == "none", "utility"].iloc[0]
    ax.axhline(none_u, color=METHOD_COLORS["none"], ls="--", lw=1.6, label=t["methods"]["none"])
    agg = rows[rows["method"] != "none"].groupby(["method", "n"])["utility"].agg(["mean", "std"])
    for method in ["threshold", "platt", "isotonic"]:
        d = agg.loc[method].reindex(sizes)
        ax.plot(sizes, d["mean"], "o-", color=METHOD_COLORS[method], ms=5, lw=2, mec=SURFACE, mew=1.2,
                label=t["methods"][method])
        ax.fill_between(sizes, d["mean"] - d["std"], d["mean"] + d["std"], color=METHOD_COLORS[method],
                        alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [t["int"](n) for n in sizes])
    ax.minorticks_off()
    ax.set_title(t["recal_right"], fontsize=10, color=INK, loc="left")
    ax.set_xlabel(t["recal_x"], fontsize=9, color=INK_2)
    ax.set_ylabel(t["recal_u"], fontsize=9, color=INK_2)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(t["recal_title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.5, 0.01, t["recal_note"], fontsize=7.8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, lang, "recalibration.png")


def subgroup_figure(lang, sub: pd.DataFrame) -> None:
    t = TEXT[lang]
    # Satırlar: özellik başlığı + gruplar; iç test ve A → B aynı satırda, hafifçe kaydırılmış
    layout, y = [], 0
    for attr in ATTRS:
        layout.append(("header", attr, None, y))
        y += 1
        for g in GROUP_ORDER[attr]:
            if ((sub["attribute"] == attr) & (sub["group"] == g)).any():
                layout.append(("group", attr, g, y))
                y += 1
        y += 0.4
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.32 * y + 1.6), facecolor=SURFACE, sharey=True)
    for ax, metric, xlabel in [(axes[0], "utility", t["sub_u"]), (axes[1], "auroc48", t["sub_a"])]:
        style(ax)
        ax.grid(axis="y", visible=False)
        for kind, attr, g, yy in layout:
            if kind == "header":
                continue
            for off, test in [(-0.14, "internal"), (0.14, "external")]:
                r = sub.query("test == @test and attribute == @attr and group == @g")
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r[f"{metric}_lo"], r[f"{metric}_hi"]], [yy + off] * 2, color=TEST_COLORS[test], lw=2,
                        alpha=0.45, solid_capstyle="round")
                ax.plot(r[metric], yy + off, "o", color=TEST_COLORS[test], ms=6, mec=SURFACE, mew=1,
                        label=t["sub_tests"][test] if (attr, g) == ("age_group", "<45") else None)
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK_2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    ticks = [yy for _, _, _, yy in layout]
    labels = [t["attrs"][a] if k == "header" else t["groups"][g] for k, a, g, _ in layout]
    axes[0].set_yticks(ticks, labels)
    for lbl, (kind, *_rest) in zip(axes[0].get_yticklabels(), layout):
        if kind == "header":
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    axes[0].set_ylim(y - 0.2, -0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(t["sub_title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, lang, "subgroups.png")


# ---------------------------------------------------------------- rapor

def f(v, d=2) -> str:
    return tr_num(v, d)


def n_tr(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def ci_txt(v, lo, hi, d=2) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def report(r: dict) -> str:
    cal, sub, gaps = pd.DataFrame(r["calibration"]), pd.DataFrame(r["subgroups"]), pd.DataFrame(r["subgroup_gaps"])
    rc = r["recalibration"]
    rows = pd.DataFrame(rc["rows"])
    T = TEXT["tr"]

    def cal_table(window: str) -> str:
        out = []
        for test in TESTS:
            for model in ["lgbm", "lgbm_h48"]:
                s = cal.query("test == @test and model == @model and window == @window").iloc[0]
                out.append({"test": T["tests"][test], "model": T["models"][model],
                            "gözlenen oran": f"%{f(100 * s['observed'], 2)}",
                            "ortalama tahmin": f"%{f(100 * s['expected'], 2)}",
                            "E/O [%95 GA]": ci_txt(s["e_o"], s["e_o_lo"], s["e_o_hi"]),
                            "CITL [%95 GA]": ci_txt(s["citl"], s["citl_lo"], s["citl_hi"]),
                            "eğim [%95 GA]": ci_txt(s["slope"], s["slope_lo"], s["slope_hi"]),
                            "Brier": f(s["brier"], 4), "ECE": f(s["ece"], 4), "AUROC": f(s["auroc"], 3)})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def recal_table() -> str:
        none = rows[rows["method"] == "none"].iloc[0]
        agg = rows[rows["method"] != "none"].groupby(["method", "n"]).agg(["mean", "std"])
        out = [{"strateji": T["methods"]["none"], "B'den hasta": "0",
                "E/O": f(none["e_o"]), "eğim": f(none["slope"]), "ECE": f(none["ece"], 4),
                "utility": f(none["utility"], 3), "zamanında yakalanan": f"%{f(none['timely_%'], 0)}",
                "yanlış alarm alan hasta": f"%{f(none['false_alarm_%'], 0)}"}]
        for method in ["threshold", "platt", "isotonic"]:
            for n in rc["sizes"]:
                a = agg.loc[(method, n)]
                pm = lambda k, d=2: f"{f(a[(k, 'mean')], d)} ± {f(a[(k, 'std')], d)}"  # noqa: E731
                out.append({"strateji": T["methods"][method], "B'den hasta": n_tr(n),
                            "E/O": pm("e_o"), "eğim": pm("slope"), "ECE": pm("ece", 4), "utility": pm("utility", 3),
                            "zamanında yakalanan": f"%{f(a[('timely_%', 'mean')], 0)}",
                            "yanlış alarm alan hasta": f"%{f(a[('false_alarm_%', 'mean')], 0)}"})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def sub_table(test: str) -> str:
        out = []
        s = sub[sub["test"] == test]
        for attr in ATTRS:
            for g in GROUP_ORDER[attr]:
                x = s[(s["attribute"] == attr) & (s["group"] == g)]
                if x.empty:
                    continue
                x = x.iloc[0]
                out.append({"özellik": T["attrs"][attr], "grup": T["groups"][g], "hasta": n_tr(x["patients"]),
                            "sepsis": f"%{f(x['sepsis_%'], 1)}", "medyan kalış (sa)": f(x["median_stay"], 0),
                            "utility [%95 GA]": ci_txt(x["utility"], x["utility_lo"], x["utility_hi"], 3),
                            "AUROC ilk 48 sa [%95 GA]": ci_txt(x["auroc48"], x["auroc48_lo"], x["auroc48_hi"], 3),
                            "zamanında yakalanan": f"%{f(x['timely_%'], 0)}",
                            "yanlış alarm alan hasta": f"%{f(x['false_alarm_%'], 0)}",
                            "E/O (ilk 48 sa)": f(x["e_o48"])})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def gap_table() -> str:
        out = []
        for g in gaps.to_dict("records"):
            sig = "anlamlı" if g["lo"] > 0 else "ayırt edilemiyor"
            out.append({"test": T["sub_tests"][g["test"]], "özellik": T["attrs"][g["attribute"]],
                        "ölçü": "utility" if g["metric"] == "utility" else "AUROC (ilk 48 sa)",
                        "en iyi − en kötü": f"{T['groups'][g['best']]} − {T['groups'][g['worst']]}",
                        "fark [%95 GA]": ci_txt(g["diff"], g["lo"], g["hi"], 3), "sonuç": sig})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    lines = [
        "# 12. Kalibrasyon ve Alt Gruplar",
        "",
        "## Soru",
        "",
        "Önceki aşamalar modelin hastaları ne kadar iyi **sıraladığını** (AUROC) ve alarmların zamanlamasını "
        "(utility) ölçtü. Bu aşama iki soruyu soruyor:",
        "",
        "1. **Kalibrasyon:** Model \"%10 risk\" dediğinde gerçekten %10 mu? Bir klinisyen sayıyı okuyacaksa ve "
        "alarm eşiği başka bir hastaneye taşınacaksa bu önemli. 2. aşamada eşiklerin hastaneden hastaneye "
        "taşınmadığı, 11. aşamada da B'de eşiği yeniden seçmenin işe yaramadığı görülmüştü; acaba sebep kalibrasyon mu?",
        "2. **Alt gruplar:** Model yaşlılarda, kadınlarda ya da cerrahi yoğun bakımda daha mı kötü çalışıyor?",
        "",
        "## Yöntem",
        "",
        "**Kalibrasyon.** Ana model (LightGBM, tam kayıtla eğitim) ve kısayola dayanamayan model (10. aşamanın "
        "\"ilk 48 sa ile eğitim\" LightGBM'i); iç test, A → A ve A → B. Ölçüler saat bazında:",
        "",
        "| Ölçü | Anlamı | İdeal |",
        "|---|---|---|",
        "| E/O | Ortalama tahmin ÷ gözlenen oran | 1 (>1: riski abartıyor) |",
        "| CITL | Eğim 1'e sabitken log-odds kayması (calibration-in-the-large) | 0 (<0: abartıyor) |",
        "| Eğim | y ~ a + b·logit(p) uydurmasında b | 1 (<1: tahminler fazla uç) |",
        "| Brier | Ortalama (tahmin − gerçek)² | düşük |",
        f"| ECE | Tahmine göre sıralı {r['n_bins']} eşit dilimde \\|ortalama tahmin − gözlenen oran\\| ortalaması | 0 |",
        "",
        f"E/O, CITL ve eğim için hasta bazlı bootstrap ({r['n_boot']['calibration']} çekiliş) %95 güven aralığı "
        "verildi. Kısayol nedeniyle ana sonuçlar her hastanın **ilk 48 saatinde**; tam kayıt ek olarak raporlandı.",
        "",
        "**B'de yeniden kalibrasyon.** 11. aşamanın başlangıç modeli (A'da \"ilk 48 sa\" ile eğitilen LightGBM), "
        f"B'nin uyarlama havuzundan {', '.join(n_tr(n) for n in rc['sizes'])} hastayla (11. aşamayla aynı örnekler, "
        f"{rc['repeats']} tekrar) yeniden kalibre edildi. Alarm eşiği **A'da seçilen olasılık eşiği** "
        f"({f(rc['threshold_A'], 4)}) olarak aynen kullanıldı; fikir şu: tahminler B'de de doğru olasılık hâline "
        "gelirse aynı olasılık eşiği B'ye taşınabilmeli. Değerlendirme, hiçbir adımda kullanılmayan B test setinde "
        f"({n_tr(rc['test_patients'])} hasta), ilk 48 saatte.",
        "",
        "| Strateji | Ne yapılıyor |",
        "|---|---|",
        "| Uyarlama yok | A modeli ve A eşiği (bugünkü durum) |",
        "| Eşiği B örneğinde yeniden seç | 11. aşamanın \"sadece eşik\" stratejisi |",
        "| Platt | logit(p) üzerinde iki parametreli lojistik eşleme; A eşiği korunur |",
        "| İzotonik | Monoton, basamaklı eşleme; A eşiği korunur |",
        "",
        "İki yöntem de skorların sırasını değiştirmez; yani AUROC aynı kalır, değişen sadece sayının anlamı ve "
        "eşiğin nereye düştüğüdür.",
        "",
        "**Alt gruplar.** Ana model, doğrulama setinde seçilen eşiğiyle, iç testte ve B'de. Gruplar: yaş (<45, "
        "45–64, 65–79, 80+), cinsiyet, yoğun bakım tipi (veri setindeki Unit1 = dahili, Unit2 = cerrahi; "
        "hastaların bir kısmında kayıtlı değil) ve iç testte hastane. Her grupta utility (tam kayıt, "
        f"{r['n_boot']['utility']} çekiliş) ve AUROC (ilk 48 sa, kısayoldan etkilenmez; "
        f"{r['n_boot']['auroc']} çekiliş) hasta bazlı %95 güven aralığıyla. Her özellik için en iyi ve en kötü grup "
        "arasındaki farkın güven aralığı, iki grubun bağımsız bootstrap çekilişlerinin farkından hesaplandı. "
        "Medyan kalış süresi de verildi: kısayol yüzünden uzun kalan gruplarda tam kayıt utility'si şişebilir.",
        "",
        "## Sonuçlar",
        "",
        "### Kalibrasyon",
        "",
        "![](figures/readme/tr/calibration.png)",
        "",
        "**İlk 48 saat**",
        "",
        cal_table("48"),
        "",
        "**Tam kayıt**",
        "",
        cal_table("full"),
        "",
        "### B'de yeniden kalibrasyon",
        "",
        "![](figures/readme/tr/recalibration.png)",
        "",
        "Değerler 5 tekrarın ortalaması ± std (B test seti, ilk 48 saat):",
        "",
        recal_table(),
        "",
        "### Alt gruplar",
        "",
        "![](figures/readme/tr/subgroups.png)",
        "",
        "**İç test**",
        "",
        sub_table("internal"),
        "",
        "**A → B**",
        "",
        sub_table("external"),
        "",
        "**En iyi ve en kötü grup arasındaki fark**",
        "",
        gap_table(),
        "",
    ]
    return "\n".join(lines)


def findings(r: dict) -> str:
    """Bulgular ve yorum: sayılar sonuç dosyasından okunur."""
    cal = pd.DataFrame(r["calibration"]).set_index(["test", "model", "window"])
    sub = pd.DataFrame(r["subgroups"]).set_index(["test", "attribute", "group"])
    gaps = pd.DataFrame(r["subgroup_gaps"]).set_index(["test", "attribute", "metric"])
    rc = r["recalibration"]
    rows = pd.DataFrame(rc["rows"])
    agg = rows[rows["method"] != "none"].groupby(["method", "n"]).agg(["mean", "std"])
    none = rows[rows["method"] == "none"].iloc[0]
    small, big = rc["sizes"][0], rc["sizes"][-1]

    c = lambda test, model="lgbm", w="48": cal.loc[(test, model, w)]  # noqa: E731
    eo = lambda s: ci_txt(s["e_o"], s["e_o_lo"], s["e_o_hi"])  # noqa: E731
    sl = lambda s: ci_txt(s["slope"], s["slope_lo"], s["slope_hi"])  # noqa: E731
    m = lambda method, n, k="utility", d=3: f(agg.loc[(method, n), (k, "mean")], d)  # noqa: E731
    sd = lambda method, n, k="utility", d=3: f(agg.loc[(method, n), (k, "std")], d)  # noqa: E731
    s = lambda test, attr, g: sub.loc[(test, attr, g)]  # noqa: E731
    gap = lambda test, attr, metric: gaps.loc[(test, attr, metric)]  # noqa: E731
    g_txt = lambda g: ci_txt(g["diff"], g["lo"], g["hi"], 3)  # noqa: E731
    G = TEXT["tr"]["groups"]
    n_tests = len(gaps)

    ia, ib, eb = c("internal"), c("same_hospital"), c("external")
    eb_full, h48 = c("external", "lgbm", "full"), [c(t, "lgbm_h48", "full")["e_o"] for t in TESTS]
    age_u, age_a = gap("internal", "age_group", "utility"), gap("external", "age_group", "auroc48")
    unit_u, hosp_a = gap("external", "unit", "utility"), gap("internal", "hospital", "auroc48")
    micu, unknown = s("external", "unit", "micu"), s("external", "unit", "unknown")
    lines = [
        "## Bulgular",
        "",
        f"1. **Kendi hasta karışımında model iyi kalibre.** İç testte, ilk 48 saatte E/O {eo(ia)}, eğim {sl(ia)}. "
        "Model \"%5 risk\" dediğinde o saatlerin gerçekten yaklaşık %5'inde sepsis etiketi var.",
        f"2. **Başka hastanede kalibrasyon bozuluyor.** A'da eğitilen model B'nin ilk 48 saatinde riski "
        f"küçümsüyor (E/O {eo(eb)}; ortalama tahmin, gerçek oranın ~%{100 * (1 - eb['e_o']):.0f} altında) ve "
        f"tahminleri fazla uç (eğim {sl(eb)}). Aynı model A'nın kendi test hastalarında da hafifçe kayık "
        f"(E/O {f(ib['e_o'])}, eğim {f(ib['slope'])}); B'de bu kayma büyüyor.",
        f"3. **Kısayol kalibrasyonu da çarpıtıyor.** Ana modelin B'deki E/O'su tam kayıtta {f(eb_full['e_o'])} "
        f"(riski abartıyor), ilk 48 saatte {f(eb['e_o'])} (küçümsüyor): hangi saatlere bakıldığına göre hatanın "
        "yönü değişiyor. İleri saatlerde \"hâlâ kayıtta olmak\" sepsis oranını yükselttiği için, ilk 48 saatle "
        "eğitilen model (o saatleri hiç görmedi) tam kayıtta riski belirgin şekilde küçümsüyor "
        f"(E/O {f(min(h48))}–{f(max(h48))}). Tam kayıt üzerinden yapılan bir kalibrasyon değerlendirmesi bu yüzden "
        "yanıltıcı olurdu.",
        f"4. **Yerel veriyle kalibrasyon düzelir, alarmlar düzelmez.** Platt yöntemi B'den {n_tr(big)} hastayla "
        f"kalibrasyonu neredeyse mükemmel hâle getiriyor (E/O {m('platt', big, 'e_o', 2)} ± "
        f"{sd('platt', big, 'e_o', 2)}, eğim {m('platt', big, 'slope', 2)}). {n_tr(small)} hastayla ise sonuç şansa "
        f"bağlı (E/O'nun tekrarlar arası std'si {sd('platt', small, 'e_o', 2)}). Ama A'nın olasılık eşiği "
        f"kalibre edilmiş tahminlere uygulandığında utility değişmiyor: uyarlama olmadan {f(none['utility'], 3)}, "
        f"Platt ile {m('platt', big)} ± {sd('platt', big)}, eşiği yeniden seçince {m('threshold', big)} ± "
        f"{sd('threshold', big)}, izotonik ile {m('isotonic', big)} ± {sd('isotonic', big)}. "
        "Yani **eşiğin hastaneler arasında taşınmamasının sebebi kalibrasyon değil**: model B'de hastaları "
        f"yeterince iyi sıralayamıyor (AUROC {f(c('external', 'lgbm_h48')['auroc'], 3)}). Bu, 11. aşamanın "
        "\"sadece eşiği değiştirmek yetmez, ince ayar gerekir\" bulgusunu başka bir yoldan doğruluyor.",
        f"5. **İç testte alt gruplar arasında anlamlı utility farkı yok.** En düşük grup 80 yaş üstü "
        f"({f(s('internal', 'age_group', '80+')['utility'], 3)}; en iyi grupla fark {g_txt(age_u)}, sınırda). "
        f"Tek anlamlı fark hastanede: AUROC B'nin hastalarında daha yüksek ({g_txt(hosp_a)}). Bu demografik değil, "
        "hastane farkı (bkz. 2. ve 9. aşamalar).",
        f"6. **B'de dahili yoğun bakım hastaları daha kötü durumda, ama sebebi sıralama değil, alarm yükü.** "
        f"Dahili YBÜ'de utility {f(micu['utility'], 3)}, ünitesi kayıtlı olmayan hastalarda "
        f"{f(unknown['utility'], 3)} (fark {g_txt(unit_u)}, anlamlı). AUROC'lar ise neredeyse aynı "
        f"({f(micu['auroc48'], 3)} ve {f(unknown['auroc48'], 3)}). Fark yanlış alarmlardan geliyor: dahili YBÜ'de "
        f"sepsis olmayan hastaların %{f(micu['false_alarm_%'], 0)}'sı en az bir alarm alıyor, ünitesi kayıtlı "
        f"olmayanlarda %{f(unknown['false_alarm_%'], 0)}. Ünite bilgisi (Unit1/Unit2) modelin bir girdisi ve A'da "
        "hastaların neredeyse yarısında kayıtlı değil; model \"ünite bilinmiyor\" durumunu düşük riskle "
        f"ilişkilendirmiş görünüyor (bu grupta E/O {f(unknown['e_o48'])}).",
        f"7. **B'de genç hastalarda ayırt etme gücü daha düşük.** 45 yaş altında AUROC "
        f"{f(s('external', 'age_group', '<45')['auroc48'], 3)}, 80 üstünde "
        f"{f(s('external', 'age_group', '80+')['auroc48'], 3)} (fark {g_txt(age_a)}). Aralık sıfıra yakın ve "
        f"toplam {n_tests} fark test edildi; %5 düzeyinde ~{f(0.05 * n_tests, 1)} tanesinin tesadüfen \"anlamlı\" "
        "çıkması beklenir. Bu yüzden bu bulgu zayıf; hastane ve ünite farkları ise sıfırdan belirgin uzak.",
        "",
        "## Ne anlama geliyor?",
        "",
        "- **Risk yüzdesi kendi hastanesinde güvenilir, yeni hastanede değil.** Panelde gösterilen risk sayısı "
        "yeni bir hastanede kullanılacaksa, en az ~1.000 (tercihen ~5.000) yerel hastayla yeniden kalibre "
        "edilmeli. Bu ucuz bir adım: model yeniden eğitilmiyor, sadece iki sayı uyduruluyor.",
        "- **Kalibrasyon alarm sorununu çözmüyor.** Yeni hastanede iyi alarm için 11. aşamadaki gibi ince ayar "
        "gerekiyor. Kalibrasyon ve ince ayar farklı soruları cevaplıyor: biri \"sayı doğru mu?\", diğeri "
        "\"doğru hastaları mı yakalıyoruz?\".",
        "- **Cinsiyet ve yaş açısından belirgin bir haksızlık görülmedi**; ama alarm yükü yoğun bakım tipine "
        "göre ciddi şekilde değişiyor. Gerçek kullanımda eşik ünite bazında izlenmeli, ve eksik ünite bilgisi "
        "gibi \"kayıt alışkanlığı\" sinyallerinin modelden çıkarılması düşünülmeli.",
        "",
        "**Sınırlılıklar:**",
        "",
        "- Veri setinde etnik köken, sigorta ya da sosyoekonomik bilgi yok; adalet analizi yaş, cinsiyet ve "
        "yoğun bakım tipiyle sınırlı. Cinsiyet veri setinde ikili kodlanmış.",
        "- Kalibrasyon saatlik sepsis etiketine göre ölçüldü; etiket, yarışma tanımı gereği sepsisten 6 saat önce "
        "başlıyor. Yani \"%5 risk\", \"önümüzdeki ~6 saat içinde sepsis başlama olasılığı\"na yakın bir anlam taşıyor.",
        "- Alt gruplarda E/O için güven aralığı hesaplanmadı (nokta tahmini); küçük gruplarda (ör. iç testte 80 "
        "yaş üstü, 58 sepsis hastası) oynak olabilir.",
        "- Çoklu karşılaştırma için düzeltme yapılmadı; sınırda bulgular (madde 5 ve 7) dikkatle okunmalı.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    r = json.loads((RESULTS_DIR / "12_calibration_subgroups.json").read_text(encoding="utf-8"))
    cal, curves = pd.DataFrame(r["calibration"]), pd.DataFrame(r["reliability"])
    sub = pd.DataFrame(r["subgroups"])
    for lang in ["en", "tr"]:
        calibration_figure(lang, cal, curves)
        recalibration_figure(lang, r["recalibration"])
        subgroup_figure(lang, sub)
    text = report(r) + findings(r)
    (REPORTS_DIR / "12_kalibrasyon_alt_gruplar.md").write_text(text, encoding="utf-8")
    print(f"Rapor: {REPORTS_DIR / '12_kalibrasyon_alt_gruplar.md'} (grafikler: {OUT_DIRS['en']} ve {OUT_DIRS['tr']})")


if __name__ == "__main__":
    main()
