"""Builds the "training without the ICU unit fields" report and figure from the outputs of 28_no_unit_features.py.

The figure is made in two languages (English for the report and README.md, Turkish for the Turkish paper):
  no_unit.png   utility and false alarms by unit group on hospital B, two models, 3 seeds

Output: reports/13_icu_unit_fields.md, reports/figures/readme/{,tr/}no_unit.png
Run:  python scripts/29_report_no_unit.py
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
    """Large dot / bar: mean of 3 seeds; small dots: individual seeds."""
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
    return en_num(v, d)


def ci_txt(v, lo, hi, d=3) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def diff_txt(c) -> str:
    return f"{'+' if c['diff'] > 0 else ''}{f(c['diff'])} [{f(c['lower_95'])}, {f(c['upper_95'])}]"


def verdict(lo, hi) -> str:
    return "significantly better" if lo > 0 else "significantly worse" if hi < 0 else "not distinguishable"


def main() -> None:
    r = json.loads((RESULTS_DIR / "13_no_unit.json").read_text(encoding="utf-8"))
    rows, units = pd.DataFrame(r["rows"]), pd.DataFrame(r["units"])
    iv, cmp_ = pd.DataFrame(r["intervals"]), pd.DataFrame(r["comparisons"])
    uci, gaps = pd.DataFrame(r["unit_intervals"]), pd.DataFrame(r["unit_gaps"])
    for lang in ["en", "tr"]:
        figure(lang, units)
    T = TEXT["en"]

    agg = rows.groupby(["test", "variant"])[["utility_full", "utility_48", "auroc_full", "auroc_48"]].agg(["mean", "std"])
    uagg = units.groupby(["test", "variant", "unit"])[["utility", "false_alarm_%", "timely_%", "e_o48", "auroc48"]].mean()
    test_names = {"internal": "Internal test", "same_hospital": "A → A", "external": "A → B"}

    def overall_table() -> str:
        out = []
        for test in TESTS:
            for v in VARIANTS:
                a = agg.loc[(test, v)]
                pm = lambda k, a=a: f"{f(a[(k, 'mean')])} ± {f(a[(k, 'std')])}"  # noqa: E731
                out.append({"test": test_names[test], "model": T["variants"][v],
                            "utility (full record)": pm("utility_full"), "utility (first 48 h)": pm("utility_48"),
                            "AUROC (full record)": pm("auroc_full"), "AUROC (first 48 h)": pm("auroc_48")})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def ci_table() -> str:
        out = []
        for test in TESTS:
            i = iv[iv["test"] == test].set_index("variant")
            c = cmp_[cmp_["test"] == test].iloc[0]
            out.append({"test": test_names[test],
                        "with unit fields": ci_txt(i.loc["lgbm", "utility"], i.loc["lgbm", "lower_95"],
                                                   i.loc["lgbm", "upper_95"]),
                        "without unit fields": ci_txt(i.loc["lgbm_no_unit", "utility"],
                                                      i.loc["lgbm_no_unit", "lower_95"],
                                                      i.loc["lgbm_no_unit", "upper_95"]),
                        "difference (without − with)": diff_txt(c), "result": verdict(c["lower_95"], c["upper_95"])})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def unit_table(test: str) -> str:
        out = []
        for g in UNITS:
            for v in VARIANTS:
                a = uagg.loc[(test, v, g)]
                out.append({"unit": T["units"][g], "model": T["variants"][v], "utility": f(a["utility"]),
                            "patients with a false alarm": f"{f(a['false_alarm_%'], 0)}%",
                            "caught on time": f"{f(a['timely_%'], 0)}%", "AUROC (first 48 h)": f(a["auroc48"]),
                            "E/O (first 48 h)": f(a["e_o48"], 2)})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def unit_ci_table(test: str) -> str:
        out = []
        u = uci[uci["test"] == test]
        for g in UNITS:
            x = u[u["unit"] == g].set_index("variant")
            d = x.loc["diff"]
            out.append({"unit": T["units"][g],
                        "with unit fields": ci_txt(x.loc["lgbm", "utility"], x.loc["lgbm", "lower_95"],
                                                   x.loc["lgbm", "upper_95"]),
                        "without unit fields": ci_txt(x.loc["lgbm_no_unit", "utility"],
                                                      x.loc["lgbm_no_unit", "lower_95"],
                                                      x.loc["lgbm_no_unit", "upper_95"]),
                        "difference (without − with)": diff_txt(d), "result": verdict(d["lower_95"], d["upper_95"])})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def gap_table() -> str:
        out = []
        for g in gaps.to_dict("records"):
            out.append({"test": test_names[g["test"]], "model": T["variants"][g["variant"]],
                        "best − worst unit": f"{T['units'][g['best']]} − {T['units'][g['worst']]}",
                        "difference [95% CI]": ci_txt(g["diff"], g["lo"], g["hi"]),
                        "result": "significant" if g["lo"] > 0 else "not distinguishable"})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    lines = [
        "# 13. Training Without the ICU Unit Fields",
        "",
        "## Question",
        "",
        "In stage 12 the model trained on A was clearly worse for medical-ICU (Unit1) patients on hospital B: with "
        "the same AUROC it gave many more false alarms. The unit fields are model inputs and are not recorded at all "
        "for ~47% of the patients in hospital A; the model seemed to have learned \"unit not recorded\" as a sign of "
        "low risk. The question of this stage: **if the unit fields are removed from the model, does the gap between "
        "the unit groups close, and what does it cost overall?**",
        "",
        "## Method",
        "",
        f"- Two LightGBMs: the current model ({r['n_features']['lgbm']} features) and a model trained with the same "
        f"settings without Unit1 and Unit2 ({r['n_features']['lgbm_no_unit']} features).",
        f"- Each with {len(r['seeds'])} seeds ({', '.join(map(str, r['seeds']))}), in two setups: internal test, and "
        "train on A → test on A and B. Thresholds were chosen on the validation set (separately for the full record "
        "and the first 48 hours).",
        f"- The seed-42 models were compared with a patient-level paired bootstrap ({r['n_boot']} draws); the "
        "confidence interval of the gap between unit groups comes from the difference of independent bootstraps.",
        "",
        "## Results",
        "",
        "![](figures/readme/no_unit.png)",
        "",
        "### Overall performance (mean ± std over 3 seeds)",
        "",
        overall_table(),
        "",
        "### Seed 42: confidence intervals and paired difference (full record)",
        "",
        ci_table(),
        "",
        "### By unit group (mean of 3 seeds, full record)",
        "",
        "**A → B**",
        "",
        unit_table("external"),
        "",
        "**Internal test**",
        "",
        unit_table("internal"),
        "",
        "### Confidence intervals by unit group (seed 42, full record)",
        "",
        "**A → B**",
        "",
        unit_ci_table("external"),
        "",
        "**Internal test**",
        "",
        unit_ci_table("internal"),
        "",
        "### Gap between the best and the worst unit (seed 42)",
        "",
        gap_table(),
        "",
    ]
    text = "\n".join(lines) + findings(r, agg, uagg, uci, cmp_, gaps)
    (REPORTS_DIR / "13_icu_unit_fields.md").write_text(text, encoding="utf-8")
    print(f"Report: {REPORTS_DIR / '13_icu_unit_fields.md'}")


def findings(r, agg, uagg, uci, cmp_, gaps) -> str:
    """Findings and interpretation: the numbers are read from the result file."""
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
        "## Findings",
        "",
        f"1. **The unit fields add very little to overall performance.** Mean over 3 seeds: internal test "
        f"{f(m('internal', 'lgbm'))} → {f(m('internal', 'lgbm_no_unit'))}, A → B "
        f"{f(m('external', 'lgbm'))} ± {f(sd('external', 'lgbm'))} → {f(m('external', 'lgbm_no_unit'))} ± "
        f"{f(sd('external', 'lgbm_no_unit'))}; the differences are within the variation between seeds. The seed-42 "
        f"paired difference is {diff_txt(c('internal'))} on the internal test (borderline) and "
        f"{diff_txt(c('external'))} on B ({verdict(c('external')['lower_95'], c('external')['upper_95'])}).",
        f"2. **With seed 42 the medical ICU improves clearly, but this is not consistent.** With seed 42, utility for "
        f"B's medical-ICU patients rises by {diff_txt(d('micu'))} (significant). Over three seeds the result is "
        f"{seeds}; only {improved} seed(s) improve. A single-seed bootstrap can mislead: the same lesson as stage 10.",
        f"3. **The alarms move between units.** Without the unit fields, the share of patients with a false alarm on "
        f"B falls in the medical ICU from {f(ua('lgbm', 'micu', 'false_alarm_%'), 0)}% to "
        f"{f(ua('lgbm_no_unit', 'micu', 'false_alarm_%'), 0)}% and rises in the surgical ICU from "
        f"{f(ua('lgbm', 'sicu', 'false_alarm_%'), 0)}% to {f(ua('lgbm_no_unit', 'sicu', 'false_alarm_%'), 0)}% "
        f"(mean of 3 seeds). With seed 42 the surgical ICU's utility falls by {diff_txt(d('sicu'))}. The model ranks "
        f"patients within a unit equally well (medical-ICU AUROC {f(ua('lgbm', 'micu', 'auroc48'))} vs. "
        f"{f(ua('lgbm_no_unit', 'micu', 'auroc48'))}); what changes is how many alarms a single threshold produces "
        "in each unit.",
        f"4. **The unit gap narrows a little but does not close.** On B, the utility gap between patients with no "
        f"unit recorded and the medical ICU is, over 3 seeds, {f(gap_mean.loc['lgbm', 'mean'])} ± "
        f"{f(gap_mean.loc['lgbm', 'std'])} → {f(gap_mean.loc['lgbm_no_unit', 'mean'])} ± "
        f"{f(gap_mean.loc['lgbm_no_unit', 'std'])}. With seed 42 the gap goes from "
        f"{ci_txt(gp('lgbm')['diff'], gp('lgbm')['lo'], gp('lgbm')['hi'])} to "
        f"{ci_txt(gp('lgbm_no_unit')['diff'], gp('lgbm_no_unit')['lo'], gp('lgbm_no_unit')['hi'])}; still "
        "significant.",
        "",
        "## What does it mean?",
        "",
        "- **The guess of stage 12 is partly right, but it is not the main cause.** The unit fields affect which unit "
        "the alarms fall in, but the medical ICU's low score on B largely remains without them. The gap most likely "
        "comes from the units' patient mix and from applying a single threshold to all patients.",
        "- **Removing the feature is cheap but not a solution.** It costs almost nothing overall, and because it "
        "removes a signal based on record-keeping habits it makes the model more defensible. But it does not close "
        "the unit gap; it shifts the alarm burden to the surgical ICU.",
        "- **A more promising route: per-unit thresholds or calibration.** The same AUROC with a different alarm "
        "burden can be balanced by choosing a separate threshold for each unit (or by per-unit recalibration as in "
        "stage 12). This needs local data per unit in the new hospital (stage 14 tests this).",
        "- **The method lesson repeated:** the \"significant\" improvement with seed 42 was not consistent over three "
        "seeds. Subgroup results, too, should be reported with several seeds, not one.",
        "",
        "**Limitations:** only LightGBM and only the unit fields were tried; other record-keeping signals such as the "
        "measurement counts (stage 10's \"no time features\" model removed some of them) were not studied separately. "
        "The unit is not recorded for ~30% of the patients in B; which unit these patients were really in is "
        "unknown.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
