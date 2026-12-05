"""Builds the "impact of the shortcut" report and its figures from the outputs of 17_truncation_robust.py.

Output: reports/09_shortcut_impact.md, reports/figures/shortcut_horizon.png,
        reports/figures/shortcut_stratified_auroc.png
Run:  python scripts/18_report_truncation.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"sirs": "SIRS (clinical rule)", "lgbm": "LightGBM", "lgbm_no_time": "LightGBM (no time features)",
         "gru": "GRU", "transformer": "Causal Transformer", "hour_only": "Hour only (reference)"}
MODELS = ["lgbm", "lgbm_no_time", "transformer", "gru", "sirs"]
SETUPS = {"internal": "Internal test", "external": "A → B"}
HORIZONS = ["first 24 h", "first 36 h", "first 48 h", "first 60 h", "full record"]
COLORS = {"lgbm": "#2a78d6", "lgbm_no_time": "#eb6834", "transformer": "#1baf7a", "gru": "#eda100",
          "sirs": "#e87ba4"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def f(v, d=3) -> str:
    return f"{v:.{d}f}".replace("-", "−")


def verdict(c) -> str:
    if c["lower_95"] > 0:
        return "significantly better"
    if c["upper_95"] < 0:
        return "significantly worse"
    return "not distinguishable"


def ci_text(c) -> str:
    return f"{f(c['diff'], 3)} [{f(c['lower_95'])}, {f(c['upper_95'])}]"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def horizon_figure(hz: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=SURFACE)
    xs = list(range(len(HORIZONS)))
    for ax, setup in zip(axes, SETUPS):
        style(ax)
        d = hz[hz["setup"] == setup]
        for model in MODELS[::-1]:
            y = [d[(d["model"] == model) & (d["horizon"] == h)]["utility"].iloc[0] for h in HORIZONS]
            ax.plot(xs, y, "-o", color=COLORS[model], lw=2, ms=6, mec=SURFACE, mew=1.5, label=NAMES[model])
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(xs, HORIZONS)
        ax.set_title(SETUPS[setup], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Evaluated time horizon (first H hours of each patient)", fontsize=9.5, color=INK_2)
    axes[0].set_ylabel("Normalized utility", fontsize=9.5, color=INK_2)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.suptitle("How does the score change as the horizon grows? (threshold re-chosen on validation at each horizon)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shortcut_horizon.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def stratified_figure(st: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=SURFACE)
    for ax, setup in zip(axes, SETUPS):
        style(ax)
        d = st[st["setup"] == setup]
        xs = list(range(len(d)))
        for model in MODELS[::-1]:
            ax.plot(xs, d[model], "-o", color=COLORS[model], lw=2, ms=6, mec=SURFACE, mew=1.5, label=NAMES[model])
        ax.plot(xs, d["hour_only"], "--", color=MUTED, lw=1.5, label=NAMES["hour_only"])
        ax.axhline(0.5, color=AXIS, lw=1)
        ax.set_xticks(xs, d["hour_range"])
        ax.set_ylim(0.4, 0.95)
        ax.set_title(SETUPS[setup], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Hour range in the ICU", fontsize=9.5, color=INK_2)
    axes[0].set_ylabel("AUROC within the same hour range", fontsize=9.5, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("With the hour held fixed, how well do the models tell patients apart?", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES_DIR / "shortcut_stratified_auroc.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    r = json.loads((RESULTS_DIR / "09_truncation.json").read_text(encoding="utf-8"))
    hz = pd.DataFrame(r["horizons"])
    win = pd.DataFrame(r["windows"])
    st = pd.DataFrame(r["stratified_auroc"])
    iv = pd.DataFrame(r["intervals_h48"])
    cmp_ = pd.DataFrame(r["comparisons_h48"])
    horizon_figure(hz)
    stratified_figure(st)

    def table(metric: str, setup: str) -> str:
        t = hz[hz["setup"] == setup].pivot(index="model", columns="horizon", values=metric)
        t = t.reindex(index=MODELS, columns=HORIZONS).map(f)
        t.index = [NAMES[m] for m in t.index]
        return t.to_markdown()

    def window_table(setup: str) -> str:
        w = win[win["setup"] == setup].set_index("horizon").reindex(HORIZONS)
        w = w.assign(**{"septic_patients_%": w["septic_patients_%"].map(lambda v: f(v, 1)),
                        "positive_hours_%": w["positive_hours_%"].map(lambda v: f(v, 2))})
        return w[["patients", "septic_patients_%", "positive_hours_%"]].rename(columns={
            "septic_patients_%": "patients developing sepsis in the window %",
            "positive_hours_%": "positive hours %"}).to_markdown()

    def strat_table(setup: str) -> str:
        t = st[st["setup"] == setup].set_index("hour_range")
        cols = ["hour_only"] + MODELS
        out = t[cols].map(lambda v: f(v)).rename(columns=NAMES)
        out.insert(0, "positive hours %", t["positive_hours_%"].map(lambda v: f(v, 1)))
        return out.to_markdown()

    def ci_table(setup: str) -> str:
        t = iv[iv["setup"] == setup].set_index("model").reindex(MODELS)
        t = pd.DataFrame({"utility (first 48 h)": [f"{f(u)} [{f(lo)}, {f(hi)}]" for u, lo, hi in
                                                   zip(t["utility"], t["lower_95"], t["upper_95"])]},
                         index=[NAMES[m] for m in t.index])
        return t.to_markdown()

    def cmp_table(setup: str) -> str:
        c = cmp_[cmp_["setup"] == setup]
        rows = [{"comparison": f"{NAMES[a]} − {NAMES[b]}", "difference [95% CI]": ci_text(row),
                 "result": verdict(row)} for (a, b), row in zip(zip(c["a"], c["b"]), c.to_dict("records"))]
        return pd.DataFrame(rows).to_markdown(index=False)

    u = lambda s, h, m: hz.query("setup == @s and horizon == @h and model == @m")["utility"].iloc[0]  # noqa: E731
    a = lambda s, h, m: hz.query("setup == @s and horizon == @h and model == @m")["auroc"].iloc[0]  # noqa: E731
    c = lambda s, x, y: cmp_.query("setup == @s and a == @x and b == @y").iloc[0]  # noqa: E731
    early = st[st["hour_range"].isin(["0–12", "12–24", "24–36", "36–48"])]
    int_lgbm = early[early["setup"] == "internal"]["lgbm"]
    int_hour = early[early["setup"] == "internal"]["hour_only"]
    ext_early = early[early["setup"] == "external"]

    full, h48 = u("internal", "full record", "lgbm"), u("internal", "first 48 h", "lgbm")
    nt_int, nt_ext = c("internal", "lgbm", "lgbm_no_time"), c("external", "lgbm", "lgbm_no_time")
    ls_ext, tl_ext = c("external", "lgbm", "sirs"), c("external", "lgbm", "transformer")

    lines = [
        "# 9. Impact of the Shortcut: An Evaluation Unaffected by Record Truncation",
        "",
        "## Why?",
        "",
        "Stage 6 found a shortcut: 99.4% of non-septic patients' records are shorter than 60 hours, while septic "
        "patients' records run until ~3 hours after sepsis onset. So at late hours \"still being recorded\" gives "
        "sepsis away. This stage measures how much of the earlier scores comes from this.",
        "",
        "## Method",
        "",
        "1. **Time horizon:** only the first *H* hours of each patient were evaluated (24, 36, 48, 60 hours and the "
        "full record). Below 48 hours most non-septic patients are still recorded, so the shortcut cannot work. "
        "The threshold was re-chosen at each horizon on the same horizon of the validation set. The models were "
        "not retrained.",
        "2. **Hour-stratified AUROC:** discrimination was measured between hours in the same hour range, which "
        "neutralizes \"how long has the patient been in the ICU\". A score that looks only at the hour was used as "
        "the reference.",
        "3. **Confidence intervals:** at the 48-hour horizon, a patient-level paired bootstrap with 1,000 draws.",
        "",
        "A short horizon also changes the exam: patients who develop sepsis outside the window do not count as "
        "septic in that window, and what remains are mostly patients with early sepsis and a short history:",
        "",
        "**Internal test**",
        "",
        window_table("internal"),
        "",
        "**A → B**",
        "",
        window_table("external"),
        "",
        "## Results",
        "",
        "![](figures/shortcut_horizon.png)",
        "",
        "### Utility",
        "",
        "**Internal test**",
        "",
        table("utility", "internal"),
        "",
        "**A → B**",
        "",
        table("utility", "external"),
        "",
        "### AUROC",
        "",
        "**Internal test**",
        "",
        table("auroc", "internal"),
        "",
        "**A → B**",
        "",
        table("auroc", "external"),
        "",
        "### Discrimination with the hour held fixed",
        "",
        "![](figures/shortcut_stratified_auroc.png)",
        "",
        "**Internal test**",
        "",
        strat_table("internal"),
        "",
        "**A → B**",
        "",
        strat_table("external"),
        "",
        "### First 48 hours: confidence intervals and comparisons",
        "",
        "**Internal test**",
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
        "## Findings",
        "",
        f"1. **In a realistic evaluation the score roughly halves.** On the internal test LightGBM scores {f(full)} "
        f"on the full record and {f(h48)} in the first 48 hours. The drop has two sources: the model's length-of-"
        f"stay shortcut and the exam itself. Even the SIRS rule, which knows nothing about time, scores "
        f"{f(u('internal', 'first 48 h', 'sirs'))} at 48 hours and {f(u('internal', 'full record', 'sirs'))} on the "
        "full record: after hour 60 almost only septic patients remain recorded, so nearly every alarm in those "
        "hours counts as correct.",
        f"2. **The discrimination is real.** With the hour held fixed (12-hour slices of the first 48 hours), "
        f"LightGBM's AUROC on the internal test is {f(int_lgbm.min())}–{f(int_lgbm.max())}; the hour-only reference "
        f"is {f(int_hour.min())}–{f(int_hour.max())}. The model can genuinely read sepsis risk from physiology; "
        "what it struggles with is the timing that utility rewards.",
        f"3. **The advantage of the time features disappears outside the shortcut.** In the first 48 hours, "
        f"LightGBM − LightGBM without time features: {ci_text(nt_int)} on the internal test ({verdict(nt_int)}), "
        f"{ci_text(nt_ext)} on B ({verdict(nt_ext)}). **Note:** this difference belongs to a single training seed "
        "(42); with three seeds in stage 10 it turned out not to be consistent (see 10_shortcut_free_training.md).",
        f"4. **In the first 48 hours of hospital B the models are at the level of the clinical rule.** LightGBM "
        f"{f(u('external', 'first 48 h', 'lgbm'))}, LightGBM without time features "
        f"{f(u('external', 'first 48 h', 'lgbm_no_time'))}, Transformer {f(u('external', 'first 48 h', 'transformer'))}, "
        f"SIRS {f(u('external', 'first 48 h', 'sirs'))}. LightGBM − SIRS: {ci_text(ls_ext)} ({verdict(ls_ext)}). "
        f"On AUROC LightGBM and the Transformer still lead (LightGBM {f(a('external', 'first 48 h', 'lgbm'))}, "
        f"Transformer {f(a('external', 'first 48 h', 'transformer'))}; SIRS {f(a('external', 'first 48 h', 'sirs'))}, "
        f"GRU {f(a('external', 'first 48 h', 'gru'))}), but this advantage does not turn into timely alarms.",
        f"5. **Almost all of the score on B comes from after hour 60.** LightGBM on B: "
        f"{f(u('external', 'first 60 h', 'lgbm'))} in the first 60 hours, {f(u('external', 'full record', 'lgbm'))} "
        "on the full record.",
        f"6. **The first hours are the hardest part.** In the 0–12 hour slice on B, LightGBM's AUROC is "
        f"{f(ext_early[ext_early['hour_range'] == '0–12']['lgbm'].iloc[0])} and SIRS's "
        f"{f(ext_early[ext_early['hour_range'] == '0–12']['sirs'].iloc[0])}: for a patient just admitted to the ICU "
        "of another hospital, the model falls behind the simple clinical rule.",
        f"7. **Outside the shortcut, too, the Transformer is not distinguishable from LightGBM.** In the first 48 "
        f"hours on B, LightGBM − Transformer: {ci_text(tl_ext)} ({verdict(tl_ext)}); LightGBM without time features "
        f"is significantly better than the Transformer ({ci_text(c('external', 'transformer', 'lgbm_no_time'))}, "
        "Transformer − LightGBM without time features).",
        "",
        "## What does it mean?",
        "",
        f"The scores in the earlier reports (internal test {f(full)}, B {f(u('external', 'full record', 'lgbm'))}) "
        "are optimistic because of the structure of this dataset. In the first 48 hours, where the shortcut does "
        f"not work, the model is still far above the clinical rule in the same hospitals ({f(h48)} vs. "
        f"{f(u('internal', 'first 48 h', 'sirs'))}), but in a hospital it has never seen it drops to the level of "
        "the clinical rule. Evaluations on the PhysioNet 2019 data should take record length into account.",
        "",
        "**Next step (stage 10):** whether training that cannot rely on the shortcut fixes the transfer to another "
        "hospital was tested; it does not (see 10_shortcut_free_training.md).",
        "",
    ]
    out = REPORTS_DIR / "09_shortcut_impact.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-22:]))


if __name__ == "__main__":
    main()
