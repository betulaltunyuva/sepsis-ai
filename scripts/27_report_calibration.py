"""Builds the "calibration and subgroups" report and figures from the outputs of 26_calibration_subgroups.py.

The figures are made in two languages (English for the report and README.md, Turkish for the Turkish paper):
  calibration.png     reliability curves: internal test, A → A, A → B (first 48 h)
  recalibration.png   recalibration on B: before/after curve, and utility by the number of patients used from B
  subgroups.png       utility and AUROC in subgroups, with 95% confidence intervals

Output: reports/12_calibration_subgroups.md, reports/figures/readme/{,tr/}{calibration,recalibration,subgroups}.png
Run:  python scripts/27_report_calibration.py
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


# ---------------------------------------------------------------- figures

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
    # Rows: attribute header + groups; internal test and A → B on the same row, slightly offset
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


# ---------------------------------------------------------------- report

def f(v, d=2) -> str:
    return en_num(v, d)


def n_en(n: int) -> str:
    return f"{int(n):,}"


def ci_txt(v, lo, hi, d=2) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def report(r: dict) -> str:
    cal, sub, gaps = pd.DataFrame(r["calibration"]), pd.DataFrame(r["subgroups"]), pd.DataFrame(r["subgroup_gaps"])
    rc = r["recalibration"]
    rows = pd.DataFrame(rc["rows"])
    T = TEXT["en"]

    def cal_table(window: str) -> str:
        out = []
        for test in TESTS:
            for model in ["lgbm", "lgbm_h48"]:
                s = cal.query("test == @test and model == @model and window == @window").iloc[0]
                out.append({"test": T["tests"][test], "model": T["models"][model],
                            "observed rate": f"{f(100 * s['observed'], 2)}%",
                            "mean prediction": f"{f(100 * s['expected'], 2)}%",
                            "E/O [95% CI]": ci_txt(s["e_o"], s["e_o_lo"], s["e_o_hi"]),
                            "CITL [95% CI]": ci_txt(s["citl"], s["citl_lo"], s["citl_hi"]),
                            "slope [95% CI]": ci_txt(s["slope"], s["slope_lo"], s["slope_hi"]),
                            "Brier": f(s["brier"], 4), "ECE": f(s["ece"], 4), "AUROC": f(s["auroc"], 3)})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def recal_table() -> str:
        none = rows[rows["method"] == "none"].iloc[0]
        agg = rows[rows["method"] != "none"].groupby(["method", "n"]).agg(["mean", "std"])
        out = [{"strategy": T["methods"]["none"], "patients from B": "0",
                "E/O": f(none["e_o"]), "slope": f(none["slope"]), "ECE": f(none["ece"], 4),
                "utility": f(none["utility"], 3), "caught on time": f"{f(none['timely_%'], 0)}%",
                "patients with a false alarm": f"{f(none['false_alarm_%'], 0)}%"}]
        for method in ["threshold", "platt", "isotonic"]:
            for n in rc["sizes"]:
                a = agg.loc[(method, n)]
                pm = lambda k, d=2: f"{f(a[(k, 'mean')], d)} ± {f(a[(k, 'std')], d)}"  # noqa: E731
                out.append({"strategy": T["methods"][method], "patients from B": n_en(n),
                            "E/O": pm("e_o"), "slope": pm("slope"), "ECE": pm("ece", 4), "utility": pm("utility", 3),
                            "caught on time": f"{f(a[('timely_%', 'mean')], 0)}%",
                            "patients with a false alarm": f"{f(a[('false_alarm_%', 'mean')], 0)}%"})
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
                out.append({"attribute": T["attrs"][attr], "group": T["groups"][g], "patients": n_en(x["patients"]),
                            "sepsis": f"{f(x['sepsis_%'], 1)}%", "median stay (h)": f(x["median_stay"], 0),
                            "utility [95% CI]": ci_txt(x["utility"], x["utility_lo"], x["utility_hi"], 3),
                            "AUROC first 48 h [95% CI]": ci_txt(x["auroc48"], x["auroc48_lo"], x["auroc48_hi"], 3),
                            "caught on time": f"{f(x['timely_%'], 0)}%",
                            "patients with a false alarm": f"{f(x['false_alarm_%'], 0)}%",
                            "E/O (first 48 h)": f(x["e_o48"])})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def gap_table() -> str:
        out = []
        for g in gaps.to_dict("records"):
            sig = "significant" if g["lo"] > 0 else "not distinguishable"
            out.append({"test": T["sub_tests"][g["test"]], "attribute": T["attrs"][g["attribute"]],
                        "metric": "utility" if g["metric"] == "utility" else "AUROC (first 48 h)",
                        "best − worst": f"{T['groups'][g['best']]} − {T['groups'][g['worst']]}",
                        "difference [95% CI]": ci_txt(g["diff"], g["lo"], g["hi"], 3), "result": sig})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    lines = [
        "# 12. Calibration and Subgroups",
        "",
        "## Question",
        "",
        "The earlier stages measured how well the model **ranks** patients (AUROC) and the timing of its alarms "
        "(utility). This stage asks two questions:",
        "",
        "1. **Calibration:** when the model says \"10% risk\", is it really 10%? This matters if a clinician is going "
        "to read the number, and if the alarm threshold is to be moved to another hospital. Stage 2 showed that "
        "thresholds do not transfer between hospitals, and stage 11 that re-choosing the threshold on B does not "
        "help; is calibration the reason?",
        "2. **Subgroups:** does the model work worse for older patients, for women, or in the surgical ICU?",
        "",
        "## Method",
        "",
        "**Calibration.** The main model (LightGBM, trained on full records) and the model that cannot rely on the "
        "shortcut (stage 10's \"trained on first 48 h\" LightGBM); internal test, A → A and A → B. Hourly measures:",
        "",
        "| Measure | Meaning | Ideal |",
        "|---|---|---|",
        "| E/O | Mean prediction ÷ observed rate | 1 (>1: overestimates the risk) |",
        "| CITL | Log-odds shift with the slope fixed at 1 (calibration-in-the-large) | 0 (<0: overestimates) |",
        "| Slope | b in the fit y ~ a + b·logit(p) | 1 (<1: predictions too extreme) |",
        "| Brier | Mean (prediction − truth)² | low |",
        f"| ECE | Mean \\|mean prediction − observed rate\\| over {r['n_bins']} equal bins sorted by prediction | 0 |",
        "",
        f"For E/O, CITL and the slope, 95% confidence intervals come from a patient-level bootstrap "
        f"({r['n_boot']['calibration']} draws). Because of the shortcut, the main results use the **first 48 hours** "
        "of each patient; the full record is reported as well.",
        "",
        "**Recalibration on B.** Stage 11's starting model (the LightGBM trained on A with the first 48 hours) was "
        f"recalibrated with {', '.join(n_en(n) for n in rc['sizes'])} patients from B's adaptation pool (the same "
        f"samples as stage 11, {rc['repeats']} repeats). The alarm threshold was kept as **the probability threshold "
        f"chosen on A** ({f(rc['threshold_A'], 4)}); the idea: if the predictions become correct probabilities on B "
        "too, the same probability threshold should transfer to B. The evaluation used the B test set, which no step "
        f"touched ({n_en(rc['test_patients'])} patients), in the first 48 hours.",
        "",
        "| Strategy | What is done |",
        "|---|---|",
        "| No adaptation | The A model and the A threshold (today's situation) |",
        "| Re-pick threshold on B sample | Stage 11's \"threshold only\" strategy |",
        "| Platt | A two-parameter logistic mapping on logit(p); the A threshold is kept |",
        "| Isotonic | A monotone, step-wise mapping; the A threshold is kept |",
        "",
        "Neither method changes the order of the scores, so AUROC stays the same; what changes is only the meaning "
        "of the number and where the threshold falls.",
        "",
        "**Subgroups.** The main model, with the threshold chosen on the validation set, on the internal test and on "
        "B. Groups: age (<45, 45–64, 65–79, 80+), sex, ICU type (Unit1 = medical, Unit2 = surgical in the dataset; "
        "not recorded for some patients) and, on the internal test, hospital. In each group utility (full record, "
        f"{r['n_boot']['utility']} draws) and AUROC (first 48 h, unaffected by the shortcut; {r['n_boot']['auroc']} "
        "draws) with patient-level 95% confidence intervals. For each attribute, the confidence interval of the "
        "difference between the best and the worst group comes from the difference of the two groups' independent "
        "bootstrap draws. The median length of stay is given too: in groups that stay longer, full-record utility "
        "can be inflated by the shortcut.",
        "",
        "## Results",
        "",
        "### Calibration",
        "",
        "![](figures/readme/calibration.png)",
        "",
        "**First 48 hours**",
        "",
        cal_table("48"),
        "",
        "**Full record**",
        "",
        cal_table("full"),
        "",
        "### Recalibration on B",
        "",
        "![](figures/readme/recalibration.png)",
        "",
        "Values are the mean ± std of 5 repeats (B test set, first 48 hours):",
        "",
        recal_table(),
        "",
        "### Subgroups",
        "",
        "![](figures/readme/subgroups.png)",
        "",
        "**Internal test**",
        "",
        sub_table("internal"),
        "",
        "**A → B**",
        "",
        sub_table("external"),
        "",
        "**Difference between the best and the worst group**",
        "",
        gap_table(),
        "",
    ]
    return "\n".join(lines)


def findings(r: dict) -> str:
    """Findings and interpretation: the numbers are read from the result file."""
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
    n_tests = len(gaps)

    ia, ib, eb = c("internal"), c("same_hospital"), c("external")
    eb_full, h48 = c("external", "lgbm", "full"), [c(t, "lgbm_h48", "full")["e_o"] for t in TESTS]
    age_u, age_a = gap("internal", "age_group", "utility"), gap("external", "age_group", "auroc48")
    unit_u, hosp_a = gap("external", "unit", "utility"), gap("internal", "hospital", "auroc48")
    micu, unknown = s("external", "unit", "micu"), s("external", "unit", "unknown")
    lines = [
        "## Findings",
        "",
        f"1. **On its own patient mix the model is well calibrated.** On the internal test, in the first 48 hours, "
        f"E/O {eo(ia)}, slope {sl(ia)}. When the model says \"5% risk\", about 5% of those hours really carry the "
        "sepsis label.",
        f"2. **In another hospital calibration breaks down.** The model trained on A underestimates the risk in the "
        f"first 48 hours of B (E/O {eo(eb)}; the mean prediction is ~{100 * (1 - eb['e_o']):.0f}% below the true "
        f"rate), and its predictions are too extreme (slope {sl(eb)}). The same model is slightly off on A's own "
        f"test patients too (E/O {f(ib['e_o'])}, slope {f(ib['slope'])}); on B the shift grows.",
        f"3. **The shortcut distorts calibration too.** The main model's E/O on B is {f(eb_full['e_o'])} on the full "
        f"record (overestimating the risk) and {f(eb['e_o'])} in the first 48 hours (underestimating): the direction "
        "of the error depends on which hours are looked at. Because \"still being recorded\" raises the sepsis rate "
        "at late hours, the model trained on the first 48 hours (which never saw those hours) clearly underestimates "
        f"the risk on the full record (E/O {f(min(h48))}–{f(max(h48))}). A calibration assessment on the full "
        "record would therefore be misleading.",
        f"4. **Local data fixes calibration, not the alarms.** With {n_en(big)} patients from B, Platt scaling makes "
        f"the calibration almost perfect (E/O {m('platt', big, 'e_o', 2)} ± {sd('platt', big, 'e_o', 2)}, slope "
        f"{m('platt', big, 'slope', 2)}). With {n_en(small)} patients the result depends on luck (std of E/O across "
        f"repeats {sd('platt', small, 'e_o', 2)}). But when A's probability threshold is applied to the calibrated "
        f"predictions, utility does not change: without adaptation {f(none['utility'], 3)}, with Platt "
        f"{m('platt', big)} ± {sd('platt', big)}, with the threshold re-chosen {m('threshold', big)} ± "
        f"{sd('threshold', big)}, with isotonic {m('isotonic', big)} ± {sd('isotonic', big)}. So **calibration is "
        "not the reason the threshold does not transfer between hospitals**: the model cannot rank patients well "
        f"enough on B (AUROC {f(c('external', 'lgbm_h48')['auroc'], 3)}). This confirms, by another route, stage "
        "11's finding that \"changing only the threshold is not enough; fine-tuning is needed\".",
        f"5. **On the internal test there is no significant utility difference between subgroups.** The lowest "
        f"group is age 80+ ({f(s('internal', 'age_group', '80+')['utility'], 3)}; difference from the best group "
        f"{g_txt(age_u)}, borderline). The only significant difference is by hospital: AUROC is higher for B's "
        f"patients ({g_txt(hosp_a)}). This is a hospital difference, not a demographic one (see stages 2 and 9).",
        f"6. **On B, medical-ICU patients fare worse, but the reason is the alarm burden, not the ranking.** Utility "
        f"is {f(micu['utility'], 3)} in the medical ICU and {f(unknown['utility'], 3)} for patients with no unit "
        f"recorded (difference {g_txt(unit_u)}, significant). The AUROCs are almost the same "
        f"({f(micu['auroc48'], 3)} vs. {f(unknown['auroc48'], 3)}). The difference comes from false alarms: in the "
        f"medical ICU {f(micu['false_alarm_%'], 0)}% of non-septic patients get at least one alarm, among patients "
        f"with no unit recorded {f(unknown['false_alarm_%'], 0)}%. The unit fields (Unit1/Unit2) are model inputs "
        "and are missing for almost half of A's patients; the model seems to have linked \"unit unknown\" with low "
        f"risk (E/O {f(unknown['e_o48'])} in this group).",
        f"7. **On B the discrimination is lower in young patients.** AUROC is "
        f"{f(s('external', 'age_group', '<45')['auroc48'], 3)} under 45 and "
        f"{f(s('external', 'age_group', '80+')['auroc48'], 3)} over 80 (difference {g_txt(age_a)}). The interval is "
        f"close to zero and {n_tests} differences were tested in total; at the 5% level about "
        f"{f(0.05 * n_tests, 1)} of them are expected to come out \"significant\" by chance. So this finding is "
        "weak; the hospital and unit differences are clearly away from zero.",
        "",
        "## What does it mean?",
        "",
        "- **The risk percentage is trustworthy in its own hospital, not in a new one.** If the risk number shown "
        "in the dashboard is to be used in a new hospital, it should be recalibrated with at least ~1,000 "
        "(preferably ~5,000) local patients. This is a cheap step: the model is not retrained, only two numbers are "
        "fitted.",
        "- **Calibration does not solve the alarm problem.** Good alarms in a new hospital need fine-tuning as in "
        "stage 11. Calibration and fine-tuning answer different questions: one asks \"is the number right?\", the "
        "other \"are we catching the right patients?\".",
        "- **No clear unfairness by sex or age was seen**, but the alarm burden varies strongly with the ICU type. "
        "In real use the threshold should be monitored per unit, and removing \"record-keeping habit\" signals such "
        "as a missing unit field from the model should be considered (stages 13 and 14 follow this up).",
        "",
        "**Limitations:**",
        "",
        "- The dataset has no ethnicity, insurance or socioeconomic information; the fairness analysis is limited to "
        "age, sex and ICU type. Sex is coded as binary in the dataset.",
        "- Calibration was measured against the hourly sepsis label, which by the challenge definition starts 6 hours "
        "before sepsis. So \"5% risk\" means something close to \"the probability that sepsis starts within the next "
        "~6 hours\".",
        "- No confidence interval was computed for E/O in the subgroups (point estimate); in small groups (e.g. age "
        "80+ on the internal test, 58 septic patients) it may be unstable.",
        "- No correction for multiple comparisons was made; borderline findings (items 5 and 7) should be read with "
        "care.",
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
    (REPORTS_DIR / "12_calibration_subgroups.md").write_text(text, encoding="utf-8")
    print(f"Report: {REPORTS_DIR / '12_calibration_subgroups.md'} (figures: {OUT_DIRS['en']} and {OUT_DIRS['tr']})")


if __name__ == "__main__":
    main()
