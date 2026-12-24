"""Builds the "per-unit alarm thresholds" report and figure from the outputs of 30_unit_thresholds.py.

The figure is made in two languages (English for the report and README.md, Turkish for the Turkish paper):
  unit_thresholds.png   false alarms and utility per unit on B's test half, by threshold rule (3 seeds)

Output: reports/14_unit_thresholds.md, reports/figures/readme/{,tr/}unit_thresholds.png
Run:  python scripts/31_report_unit_thresholds.py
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
UNIT_COLORS = {"micu": "#eb6834", "sicu": "#2a78d6", "unknown": "#3a9e6f"}
UNITS = ["micu", "sicu", "unknown"]
EXT = ["global_A", "unit_A", "equal_A", "global_B", "unit_B", "equal_B"]
INT = ["global", "unit", "equal"]


def tr_num(v, d=3) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def en_num(v, d=3) -> str:
    return f"{v:.{d}f}".replace("-", "−")


TEXT = {
    "en": {
        "num": en_num, "pct": lambda v: f"{v:.0f}%",
        "units": {"micu": "Medical ICU", "sicu": "Surgical ICU", "unknown": "Unit not recorded"},
        "strategies": {"global_A": "One threshold", "unit_A": "Per-unit thresholds", "equal_A": "Equal false alarms",
                       "global_B": "One threshold", "unit_B": "Per-unit thresholds", "equal_B": "Equal false alarms"},
        "groups": {"A": "chosen on hospital A", "B": "chosen on 10,000 hospital-B patients"},
        "title": "Hospital B: one alarm threshold vs. one per ICU unit (same hospital-A model)",
        "fa": "Non-septic patients with ≥ 1 alarm", "u": "Utility (complete records)", "overall": "All patients",
        "note": "Mean of 3 seeds · evaluated on the held-out half of hospital B (10,000 patients)",
    },
    "tr": {
        "num": tr_num, "pct": lambda v: f"%{v:.0f}",
        "units": {"micu": "Dahili YBÜ", "sicu": "Cerrahi YBÜ", "unknown": "Ünite kayıtlı değil"},
        "strategies": {"global_A": "Tek eşik", "unit_A": "Ünite bazında eşik", "equal_A": "Eşit yanlış alarm",
                       "global_B": "Tek eşik", "unit_B": "Ünite bazında eşik", "equal_B": "Eşit yanlış alarm"},
        "groups": {"A": "A hastanesinde seçildi", "B": "B'nin 10.000 hastasında seçildi"},
        "title": "B hastanesi: tek alarm eşiği mi, her üniteye ayrı eşik mi? (aynı A modeli)",
        "fa": "En az bir alarm alan sepsis olmayan hasta", "u": "Utility (tam kayıt)", "overall": "Tüm hastalar",
        "note": "3 tohumun ortalaması · B'nin ayrılmış test yarısında (10.000 hasta)",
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


def main_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Thresholds chosen on A, and thresholds chosen on the whole B pool (N = 10,000)."""
    return rows[(rows["setup"] == "external") & (rows["n"].isna() | (rows["n"] == rows["n"].max()))]


def figure(lang: str, rows: pd.DataFrame) -> None:
    t = TEXT[lang]
    mean = main_rows(rows).groupby("strategy").mean(numeric_only=True).reindex(EXT)
    y = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE, sharey=True)
    for ax, key, xlabel in [(axes[0], "false_alarm", t["fa"]), (axes[1], "utility", t["u"])]:
        style(ax)
        vals = mean[[f"{key}_{u}" for u in UNITS]].to_numpy()
        ax.hlines(y, vals.min(1), vals.max(1), color=AXIS, lw=2.2, zorder=1)
        for i, u in enumerate(UNITS):
            ax.plot(vals[:, i], y, "o", ms=8.5, color=UNIT_COLORS[u], mec=SURFACE, mew=1, zorder=3,
                    label=t["units"][u])
        if key == "utility":
            ax.plot(mean["utility"], y, "D", ms=6.5, color=INK, mec=SURFACE, mew=1, zorder=4, label=t["overall"])
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK_2)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["pct"](v)))
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    axes[0].set_yticks(y, [t["strategies"][s] for s in EXT])
    axes[0].set_ylim(y.max() + 0.6, -0.9)
    for yy, g in [(-0.65, "A"), (2.95, "B")]:
        axes[0].text(0, yy, t["groups"][g], transform=axes[0].get_yaxis_transform(), fontsize=8.5,
                     color=INK_2, style="italic", ha="right")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9)
    fig.suptitle(t["title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.99, 0.955, t["note"], fontsize=7.8, color=MUTED, ha="right")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    OUT_DIRS[lang].mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[lang] / "unit_thresholds.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def f(v, d=3) -> str:
    return en_num(v, d)


def ci_txt(v, lo, hi, d=3) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def diff_txt(c) -> str:
    return f"{'+' if c['diff'] > 0 else ''}{f(c['diff'])} [{f(c['lower_95'])}, {f(c['upper_95'])}]"


def verdict(lo, hi) -> str:
    return "significantly better" if lo > 0 else "significantly worse" if hi < 0 else "not distinguishable"


NAMES = {"global": "One threshold", "unit": "Per-unit thresholds", "equal": "Equal false alarms",
         "global_A": "One threshold (A)", "unit_A": "Per-unit thresholds (A)", "equal_A": "Equal false alarms (A)",
         "global_B": "One threshold (B)", "unit_B": "Per-unit thresholds (B)", "equal_B": "Equal false alarms (B)"}
UNIT_EN = TEXT["en"]["units"]


def main() -> None:
    r = json.loads((RESULTS_DIR / "14_unit_thresholds.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"])
    iv, cmp_ = pd.DataFrame(r["intervals"]), pd.DataFrame(r["comparisons"])
    gaps = pd.DataFrame(r["unit_gaps"])
    for lang in ["en", "tr"]:
        figure(lang, rows)

    def strategy_table(d: pd.DataFrame, order: list[str]) -> str:
        g = d.groupby("strategy")
        mean, std = g.mean(numeric_only=True).reindex(order), g.std(numeric_only=True).reindex(order)
        out = []
        for s in order:
            a = mean.loc[s]
            row = {"threshold rule": NAMES[s], "utility": f"{f(a['utility'])} ± {f(std.loc[s, 'utility'])}",
                   "caught on time": f"{f(a['timely_%'], 0)}%"}
            for u in UNITS:
                row[f"false alarms: {UNIT_EN[u]}"] = f"{f(a[f'false_alarm_{u}'], 0)}%"
            row["false-alarm spread (max − min)"] = f"{f(a['false_alarm_spread'], 0)} pts"
            for u in UNITS:
                row[f"utility: {UNIT_EN[u]}"] = f(a[f"utility_{u}"])
            out.append(row)
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def n_table() -> str:
        d = rows[(rows["setup"] == "external") & rows["n"].notna()]
        g = d.groupby(["n", "strategy"])
        m, s = g.mean(numeric_only=True), g.std(numeric_only=True)
        out = []
        for n in r["sample_sizes"]:
            row = {"B patients (N)": f"{n:,}"}
            for k in ["global_B", "unit_B", "equal_B"]:
                row[f"utility: {NAMES[k]}"] = f"{f(m.loc[(n, k), 'utility'])} ± {f(s.loc[(n, k), 'utility'])}"
            for k in ["global_B", "unit_B", "equal_B"]:
                row[f"FA spread: {NAMES[k]}"] = f"{f(m.loc[(n, k), 'false_alarm_spread'], 0)} pts"
            out.append(row)
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def threshold_table() -> str:
        d = rows[(rows["seed"] == r["seeds"][0]) & (rows["n"].isna() | (rows["n"] == max(r["sample_sizes"])))]
        out = []
        for x in d.to_dict("records"):
            out.append({"setup": "internal test" if x["setup"] == "internal" else "A → B",
                        "threshold rule": NAMES[x["strategy"]],
                        **{UNIT_EN[u]: f(x[f"threshold_{u}"]) for u in UNITS}})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def ci_table(setup: str, order: list[str]) -> str:
        i = iv[iv["setup"] == setup].set_index("strategy").reindex(order)
        out = [{"threshold rule": NAMES[k], "utility [95% CI]": ci_txt(x["utility"], x["lower_95"], x["upper_95"])}
               for k, x in i.iterrows()]
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def cmp_table(setup: str) -> str:
        c = cmp_[cmp_["setup"] == setup]
        out = [{"comparison": f"{NAMES[x['a']]} − {NAMES[x['b']]}", "difference [95% CI]": diff_txt(x),
                "result": verdict(x["lower_95"], x["upper_95"])} for x in c.to_dict("records")]
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def gap_table() -> str:
        out = []
        for g in gaps.to_dict("records"):
            out.append({"setup": "internal test" if g["setup"] == "internal" else "A → B",
                        "threshold rule": NAMES[g["strategy"]],
                        "best − worst unit": f"{UNIT_EN[g['best']]} − {UNIT_EN[g['worst']]}",
                        "difference [95% CI]": ci_txt(g["diff"], g["lo"], g["hi"]),
                        "result": "significant" if g["lo"] > 0 else "not distinguishable"})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    tp, up = r["test_patients"], r["unit_patients"]
    lines = [
        "# 14. Per-Unit Alarm Thresholds",
        "",
        "## Question",
        "",
        "In stage 12 the model trained on A gave medical-ICU patients on hospital B many more false alarms at the same "
        "AUROC. Stage 13 showed that removing the unit fields from the model does not close this gap; it moves the "
        "alarms between units. The remaining explanation is that **a single alarm threshold** is applied to all "
        "units. The question of this stage: **with the model unchanged, does choosing a separate threshold for each "
        "ICU type balance the alarm burden, does it raise utility, and how much local data does it need?**",
        "",
        "## Method",
        "",
        "- The model does not change (the main LightGBM, 194 features); only the alarm threshold does. Three "
        "threshold rules:",
        "  - **One threshold:** today's situation; the single threshold that maximizes utility.",
        "  - **Per-unit thresholds:** separate thresholds that maximize utility for the medical ICU, the surgical ICU "
        "and patients with no unit recorded. Because raw utility is summed over patients, this also maximizes total "
        "utility. A unit with fewer than 10 septic patients in the selection data gets the single threshold.",
        "  - **Equal false alarms:** thresholds that set the false-alarm rate of non-septic patients in every unit to "
        "the overall rate of the single threshold. It targets equal alarm burden, not utility.",
        "- Data the threshold is chosen on:",
        "  - **Internal test:** the internal validation set (both hospitals) → the internal test set.",
        "  - **A → B, (A):** A's validation set; no data from B is used.",
        "  - **A → B, (B):** N patients from B's adaptation pool (stage 11's split and the same samples: 5 repeats "
        "for N = 1,000, 2,500 and 5,000; 10,000 = the whole pool).",
        f"- Evaluation: the internal test ({tp['internal']:,} patients) and the held-out test half of B "
        f"({tp['external']:,} patients; medical ICU {up['external']['micu']:,}, surgical ICU "
        f"{up['external']['sicu']:,}, unit not recorded {up['external']['unknown']:,}). All on full records.",
        f"- Everything was repeated with {len(r['seeds'])} seeds ({', '.join(map(str, r['seeds']))}). With seed 42 "
        f"the strategies were compared with a patient-level paired bootstrap ({r['n_boot']} draws); the confidence "
        "interval of the gap between the best and the worst unit comes from the difference of independent "
        "bootstraps.",
        "",
        "## Results",
        "",
        "![](figures/readme/unit_thresholds.png)",
        "",
        "### A → B (mean ± std over 3 seeds; thresholds chosen on B with N = 10,000)",
        "",
        strategy_table(main_rows(rows), EXT),
        "",
        "### Internal test (mean ± std over 3 seeds)",
        "",
        strategy_table(rows[rows["setup"] == "internal"], INT),
        "",
        "### By local sample size on B (mean ± std over 3 seeds × repeats)",
        "",
        "FA spread: the gap between the units with the most and the fewest false alarms (percentage points).",
        "",
        n_table(),
        "",
        "### Chosen thresholds (seed 42)",
        "",
        threshold_table(),
        "",
        "### Seed 42: confidence intervals and paired differences",
        "",
        "**A → B**",
        "",
        ci_table("external", EXT),
        "",
        cmp_table("external"),
        "",
        "**Internal test**",
        "",
        ci_table("internal", INT),
        "",
        cmp_table("internal"),
        "",
        "### Utility gap between the best and the worst unit (seed 42)",
        "",
        gap_table(),
        "",
    ]
    text = "\n".join(lines) + findings(r, rows, cmp_, gaps)
    (REPORTS_DIR / "14_unit_thresholds.md").write_text(text, encoding="utf-8")
    print(f"Report: {REPORTS_DIR / '14_unit_thresholds.md'}")


def findings(r, rows, cmp_, gaps) -> str:
    """Findings and interpretation: the numbers are read from the result file."""
    ext = main_rows(rows)
    m = ext.groupby("strategy").mean(numeric_only=True)
    mi = rows[rows["setup"] == "internal"].groupby("strategy").mean(numeric_only=True)
    per_seed = ext.pivot_table(index="seed", columns="strategy", values="utility")
    eq_gain = per_seed["equal_B"] - per_seed["global_B"]
    nb = rows[(rows["setup"] == "external") & rows["n"].notna()].groupby(["n", "strategy"]).mean(numeric_only=True)
    n_min = min(r["sample_sizes"])
    n_txt = f"{n_min:,}"
    c = lambda setup, a, b: cmp_.query("setup == @setup and a == @a and b == @b").iloc[0]  # noqa: E731
    gp = lambda setup, s: gaps.query("setup == @setup and strategy == @s").iloc[0]  # noqa: E731
    pct = lambda v: f"{f(v, 0)}%"  # noqa: E731
    fa = lambda s: " / ".join(pct(m.loc[s, f"false_alarm_{u}"]) for u in UNITS)  # noqa: E731
    lines = [
        "## Findings",
        "",
        "False-alarm rates are given in the order medical ICU / surgical ICU / unit not recorded.",
        "",
        f"1. **Per-unit thresholds that maximize utility do not help in any setup.** Internal test "
        f"{diff_txt(c('internal', 'unit', 'global'))}, B with A's thresholds "
        f"{diff_txt(c('external', 'unit_A', 'global_A'))}, B with its own data "
        f"{diff_txt(c('external', 'unit_B', 'global_B'))} (seed 42; none distinguishable). With a small sample they "
        f"hurt: with N = {n_txt} B patients utility is {f(nb.loc[(n_min, 'unit_B'), 'utility'])}, with one threshold "
        f"{f(nb.loc[(n_min, 'global_B'), 'utility'])}. They do not balance the alarm burden either: the false-alarm "
        f"spread between units goes from {f(m.loc['global_B', 'false_alarm_spread'], 0)} to "
        f"{f(m.loc['unit_B', 'false_alarm_spread'], 0)} points. Because the utility score barely penalizes false "
        "alarms, the threshold that maximizes it does not try to equalize the burden; and because it is chosen with "
        "less data per unit, it is noisy.",
        f"2. **The \"equal false alarms\" rule, with local data, balances the burden without lowering utility.** Chosen with "
        f"B's data, false alarms go from {fa('global_B')} to {fa('equal_B')}; the spread falls from "
        f"{f(m.loc['global_B', 'false_alarm_spread'], 0)} to {f(m.loc['equal_B', 'false_alarm_spread'], 0)} points. "
        f"While the overall false-alarm rate ({pct(m.loc['global_B', 'false_alarm_%'])} → "
        f"{pct(m.loc['equal_B', 'false_alarm_%'])}) and on-time detection ({pct(m.loc['global_B', 'timely_%'])} → "
        f"{pct(m.loc['equal_B', 'timely_%'])}) stay almost the same, utility goes from "
        f"{f(m.loc['global_B', 'utility'])} to {f(m.loc['equal_B', 'utility'])} (mean of 3 seeds). With seed 42 the "
        f"difference is {diff_txt(c('external', 'equal_B', 'global_B'))} (significant on its own, not after the correction for multiple "
        f"comparisons in report 20); all three seeds improve "
        f"({', '.join('+' + f(v) for v in eq_gain)}). Even N = {n_txt} B patients is enough: false-alarm spread "
        f"{f(nb.loc[(n_min, 'equal_B'), 'false_alarm_spread'], 0)} points, utility "
        f"{f(nb.loc[(n_min, 'equal_B'), 'utility'])} (one threshold {f(nb.loc[(n_min, 'global_B'), 'utility'])}).",
        f"3. **The same rule backfires when chosen with A's data.** Thresholds equalized on A give false alarms of "
        f"{fa('equal_A')} on B; the alarm burden in the surgical ICU doubles, and utility goes from "
        f"{f(m.loc['global_A', 'utility'])} to {f(m.loc['equal_A', 'utility'])}. The units' score distributions change "
        "from hospital to hospital; equalizing must be done with local data.",
        f"4. **The utility gap between units does not close.** With equal false alarms the medical ICU's utility rises "
        f"from {f(m.loc['global_B', 'utility_micu'])} to {f(m.loc['equal_B', 'utility_micu'])}, but so does that of "
        f"patients with no unit recorded ({f(m.loc['global_B', 'utility_unknown'])} → "
        f"{f(m.loc['equal_B', 'utility_unknown'])}). With seed 42 the gap between the best and the worst unit goes "
        f"from {ci_txt(gp('external', 'global_B')['diff'], gp('external', 'global_B')['lo'], gp('external', 'global_B')['hi'])} "
        f"to {ci_txt(gp('external', 'equal_B')['diff'], gp('external', 'equal_B')['lo'], gp('external', 'equal_B')['hi'])}. "
        "Sepsis is harder to catch in the medical ICU (at the same false-alarm rate, on-time detection is "
        f"{pct(m.loc['equal_B', 'timely_micu'])} there, {pct(m.loc['equal_B', 'timely_sicu'])} and "
        f"{pct(m.loc['equal_B', 'timely_unknown'])} in the others); this gap can only be closed by a better model, "
        "not by the threshold.",
        f"5. **In its own hospital one threshold is enough.** On the internal test the equal-false-alarm rule changes "
        f"utility by {diff_txt(c('internal', 'equal', 'global'))} (significant); the false-alarm spread falls from "
        f"{f(mi.loc['global', 'false_alarm_spread'], 0)} to {f(mi.loc['equal', 'false_alarm_spread'], 0)} points. So "
        "equality comes at a small cost in the training hospital and at no cost in the new one.",
        "",
        "## What does it mean?",
        "",
        "- **Stage 13's guess was confirmed, but not in the expected way.** The uneven spread of the alarm burden "
        "across units really comes from the single threshold and can be fixed with per-unit thresholds. But the "
        "threshold that tries to maximize utility does not do it; what works is the rule that directly targets "
        "\"the same false-alarm rate in every unit\".",
        "- **Best on the selection data is not best on the test.** The per-unit utility-maximizing thresholds are by "
        "definition the best on the sample they were chosen on, but on new patients they are worse than the equal-"
        "false-alarm rule. Utility is a flat and noisy curve over the threshold; a rule tied to the score "
        "distribution of non-septic patients is more stable. It works like a form of regularization.",
        "- **Practical advice:** in a new hospital, thresholds that equalize the false-alarm rate in each ICU type "
        "can be chosen with ~1,000 local patients. This is a cheap step that can be combined with stage 11's "
        "fine-tuning (~5,000 patients) and stage 12's recalibration. A patient with no unit recorded gets the "
        "threshold of the \"unit not recorded\" group. (The dashboard offers this rule as an option.)",
        "- **Limit:** the threshold does not fix the units' different difficulty. Catching sepsis earlier in the "
        "medical ICU needs an improvement on the model side.",
        "",
        "**Limitations:** only LightGBM and only full records were studied; since the model is not better than SIRS "
        "on B in the first 48 hours (stage 9), threshold tuning is not meaningful there. The equalized target is the "
        "overall false-alarm rate of the single threshold; other targets were not tried. The utility differences are "
        "small (~0.01) and several comparisons were made; the result looks reliable because it is consistent across "
        "three seeds and four sample sizes. \"Unit not recorded\" is not an ICU type but a recording state; in real "
        "use the make-up of this group differs between hospitals.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
