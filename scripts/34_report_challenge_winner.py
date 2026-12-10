"""Builds the "challenge winner" report and figure from the outputs of 33_challenge_winner.py.

Output: reports/15_challenge_winner.md, reports/figures/challenge_winner.png
Run:  python scripts/34_report_challenge_winner.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"winner": "Challenge winner (re-implemented, retrained)", "lgbm": "Our LightGBM", "sirs": "SIRS (clinical rule)"}
MODELS = ["winner", "lgbm", "sirs"]
TESTS = {"internal": "Internal test", "same_hospital": "A → A", "external": "A → B"}
HORIZONS = ["first 24 h", "first 36 h", "first 48 h", "first 60 h", "full record"]
COLORS = {"winner": "#c2366b", "lgbm": "#2a78d6", "sirs": "#898781"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LABELS = {"ICULOS": "Hours in ICU (ICULOS)", "HospAdmTime": "Hospital → ICU time", "Temp": "Temperature",
          "Temp_max5h": "Max temperature, 5 h", "FiO2_count_7h": "FiO2 measurements, 7 h",
          "FiO2_count_moment2": "Variance of FiO2 count, 8 h"}


def f(v, d=3) -> str:
    return f"{v:.{d}f}".replace("-", "−")


def label(x: str) -> str:
    return LABELS.get(x, x)


def verdict(c) -> str:
    if c["lower_95"] > 0:
        return "significantly better"
    if c["upper_95"] < 0:
        return "significantly worse"
    return "not distinguishable"


def ci_text(c) -> str:
    return f"{'+' if c['diff'] > 0 else ''}{f(c['diff'])} [{f(c['lower_95'])}, {f(c['upper_95'])}]"


def figure(agg: pd.DataFrame, seeds: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True, facecolor=SURFACE)
    x = np.arange(len(HORIZONS))
    for ax, test in zip(axes, ["internal", "external"]):
        ax.set_facecolor(SURFACE)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=AXIS, lw=1)
        for model in MODELS:
            y = [agg.loc[(test, model, h), "mean"] for h in HORIZONS]
            ax.plot(x, y, marker="o", color=COLORS[model], lw=2.2 if model == "winner" else 1.6, ms=5,
                    ls="--" if model == "sirs" else "-", label=NAMES[model])
            if model == "winner":
                s = seeds[(seeds["test"] == test)]
                lo = [s[s["horizon"] == h]["utility"].min() for h in HORIZONS]
                hi = [s[s["horizon"] == h]["utility"].max() for h in HORIZONS]
                ax.fill_between(x, lo, hi, color=COLORS[model], alpha=0.15, lw=0)
        ends = {mo: [agg.loc[(test, mo, h), "mean"] for h in HORIZONS] for mo in MODELS}
        for model in MODELS:                      # the higher of winner / LightGBM is labelled above, the other below
            other = "lgbm" if model == "winner" else "winner"
            col = COLORS[model] if model != "sirs" else MUTED
            for i, size in [(len(HORIZONS) - 1, 8.5), (2, 8)]:
                if model == "sirs" and i == 2:
                    continue
                up = model == "sirs" or ends[model][i] >= ends[other][i]
                ax.annotate(f(ends[model][i]), (x[i], ends[model][i]), xytext=(0 if i == 2 else 7, 8 if up else -10),
                            textcoords="offset points", ha="center" if i == 2 else "left", va="center",
                            fontsize=size, color=col)
        ax.set_xticks(x, [h.replace("first ", "") for h in HORIZONS], fontsize=9, color=INK_2)
        ax.set_xlim(-0.3, len(HORIZONS) - 0.4)
        ax.set_title(TESTS[test], fontsize=10.5, color=INK, loc="left")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f(v, 1)))
    axes[0].set_ylabel("Normalized utility", fontsize=9, color=INK_2)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK_2)
    fig.text(0.01, 0.01, "Evaluated hours of each patient (threshold chosen on the same horizon of validation) · "
             "winner: mean of 3 seeds, band = seed range · our LightGBM and SIRS: seed 42",
             fontsize=8, color=MUTED)
    fig.suptitle("The challenge-winning method also loses half its internal score, and three quarters on hospital B, "
                 "when only the first 48 hours are scored",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "challenge_winner.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    r = json.loads((RESULTS_DIR / "15_challenge_winner.json").read_text(encoding="utf-8"))
    off = r["submitted_model"]
    rows = pd.DataFrame(r["rows"])
    iv = pd.DataFrame(r["intervals"])
    cmp_ = pd.DataFrame(r["comparisons"])
    st = pd.DataFrame(r["stratified_auroc"])
    rs = pd.DataFrame(r["alarm_reasons"])
    hidden = r["challenge_hidden_test"]

    agg = rows.groupby(["test", "model", "horizon"])[["utility", "auroc"]].agg(["mean", "std"])
    u = agg["utility"]
    figure(u, rows[rows["model"] == "winner"])
    m = lambda t, mo, h: u.loc[(t, mo, h), "mean"]  # noqa: E731
    sd = lambda t, mo, h: u.loc[(t, mo, h), "std"]  # noqa: E731
    c = lambda t, h, a, b: cmp_.query("test == @t and horizon == @h and a == @a and b == @b").iloc[0]  # noqa: E731
    ivl = lambda t, h, mo: iv.query("test == @t and horizon == @h and model == @mo").iloc[0]  # noqa: E731
    reason = lambda t, h: rs.query("test == @t and horizon == @h").iloc[0]  # noqa: E731

    def horizon_table(test: str) -> str:
        out = {}
        for mo in MODELS:
            out[NAMES[mo]] = [f"{f(m(test, mo, h))} ± {f(sd(test, mo, h))}" if mo == "winner" else f(m(test, mo, h))
                              for h in HORIZONS]
        return pd.DataFrame(out, index=HORIZONS).T.to_markdown()

    def ci_table(h: str) -> str:
        out = {}
        for test in TESTS:
            out[TESTS[test]] = [f"{f(ivl(test, h, mo)['utility'])} [{f(ivl(test, h, mo)['lower_95'])}, "
                                f"{f(ivl(test, h, mo)['upper_95'])}]" for mo in MODELS]
        return pd.DataFrame(out, index=[NAMES[mo] for mo in MODELS]).to_markdown()

    def cmp_table() -> str:
        rows_ = [{"test": TESTS[x["test"]], "horizon": x["horizon"],
                  "comparison": f"winner − {NAMES[x['b']].split(' (')[0]}",
                  "difference [95% CI]": ci_text(x), "result": verdict(x)} for x in cmp_.to_dict("records")]
        return pd.DataFrame(rows_).to_markdown(index=False)

    def strat_table(test: str) -> str:
        t = st[st["test"] == test].set_index("hour_range")[["winner", "lgbm", "hour_only"]].map(lambda v: f(v, 2))
        t.columns = ["Winner", "Our LightGBM", "Hour only"]
        t.index.name = "Hours in ICU"
        return t.T.to_markdown()

    def reasons_table() -> str:
        out = []
        for x in rs.to_dict("records"):
            out.append({"test": TESTS[x["test"]], "alarms evaluated": x["horizon"],
                        "ICULOS is the largest reason": f"{f(x['iculos_top_reason_%'], 0)}%",
                        "ICULOS share of mean abs. SHAP": f"{f(x['iculos_mean_abs_shap_%'], 1)}%",
                        "most common largest reasons": ", ".join(
                            f"{label(y['feature'])} {f(y['alarms_%'], 0)}%" for y in x["top_reasons"][:3])})
        return pd.DataFrame(out).to_markdown(index=False)

    gain_tbl = pd.DataFrame([{"rank": i + 1, "feature": label(g["feature"]), "share of total gain": f"{f(g['gain_%'], 1)}%"}
                             for i, g in enumerate(off["gain_top10"])]).to_markdown(index=False)

    ratio = off["iculos_gain_%"] / off["gain_top10"][1]["gain_%"]
    next9 = sum(g["gain_%"] for g in off["gain_top10"][1:])
    win_int_full, win_int_48 =m("internal", "winner", "full record"), m("internal", "winner", "first 48 h")
    win_ext_full, win_ext_48 = m("external", "winner", "full record"), m("external", "winner", "first 48 h")
    sirs_ext_48 = m("external", "sirs", "first 48 h")
    c_ext48_sirs = c("external", "first 48 h", "winner", "sirs")
    c_ext48_lgbm = c("external", "first 48 h", "winner", "lgbm")
    win_aa_48 = m("same_hospital", "winner", "first 48 h")
    r_ext_full = reason("external", "full record")
    st_e = st[st["test"] == "external"].set_index("hour_range")
    c_int48_lgbm = c("internal", "first 48 h", "winner", "lgbm")
    c_intfull_lgbm = c("internal", "full record", "winner", "lgbm")
    r_int_full = reason("internal", "full record")
    r_int_48 = reason("internal", "first 48 h")
    late_int = 1 - win_int_48 / win_int_full
    late_ext = 1 - win_ext_48 / win_ext_full
    st_int = st[st["test"] == "internal"]
    st_ext = st[st["test"] == "external"]

    lines = [
        "# 15. The Challenge Winner and the Record-Length Shortcut",
        "",
        "## Question",
        "",
        "Stages 6 and 9 showed that our LightGBM uses record length (\"hours in ICU\") as a shortcut and that the "
        "standard full-record evaluation rewards it. A fair objection is that this may be a weakness of our model. "
        "This stage asks: **does the method that won the PhysioNet/CinC 2019 Challenge also rely on the shortcut, "
        "and how much of its score is left in the first 48 hours?**",
        "",
        "## Method",
        "",
        "The winning entry, \"Can I get your signature?\" (Morrill et al.), scored 0.433 and 0.434 utility on the "
        "hidden test sets of hospitals A and B and −0.123 on the unseen hospital C. Its code is public on PhysioNet "
        "(`sources/CanIgetyoursignature.zip`). It needs Python 3.6/3.7 and 2019 library versions, so the pipeline "
        "was re-implemented with numpy in `src/sepsisai/challenge_winner.py`, following the team's code and the "
        "configuration of their submitted model:",
        "",
        "- 276 features: the 40 raw columns carried forward (including ICULOS), 28 measurement counts divided by "
        "ICULOS, derived values (shock index, BUN/creatinine, SaO2/FiO2, SOFA and its 24-hour change), "
        "measurement counts in the last 7 hours, 2nd and 3rd moments of all 73 columns over 8 hours, order-3 "
        "log-signatures of the lead-lag paths of SOFA, BUN/creatinine and SaO2/FiO2, and 5-hour max/min of the vital "
        "signs;",
        "- a LightGBM **regressor** trained on the per-hour utility gain of an alarm, with the parameters of the "
        "submitted model and 1000 trees.",
        "",
        f"**Fidelity check.** The submitted model was read from the archive as LightGBM text (nothing was "
        f"unpickled). With our features it reproduces the team's saved alarms for the example patient p000009 in "
        f"**{f(100 * off['fidelity_agreement'], 1)}%** of {off['fidelity_hours']} hours "
        f"({off['fidelity_alarms_ours']} vs. {off['fidelity_alarms_theirs']} alarms).",
        "",
        "**Retraining.** The submitted model was trained on all public data, including our test patients, so it "
        "cannot be evaluated here. The re-implemented pipeline was therefore retrained on our patient splits "
        "(3 seeds: 42, 7, 123), in the internal setup (train → test) and the external one (train on A → test on A "
        "and on B). Evaluation is the same as for our models in stages 9 and 10: the first *H* hours of each "
        "patient, with the threshold chosen on the same horizon of the validation set. Our LightGBM (seed 42) and "
        "SIRS are evaluated in the same run; at 48 hours and on full records the seed-42 models are compared with a "
        "patient-level paired bootstrap (1,000 draws).",
        "",
        "## Results",
        "",
        "### The submitted model: feature importance",
        "",
        f"In the model the team actually submitted, **ICULOS is the most important feature**: "
        f"{f(off['iculos_gain_%'], 1)}% of the total split gain, {ratio:.0f} times the second feature "
        f"({label(off['gain_top10'][1]['feature']).lower()}, {f(off['gain_top10'][1]['gain_%'], 1)}%)"
        + (f" and more than the next nine together ({f(next9, 1)}%)." if next9 < off["iculos_gain_%"] else "."),
        "",
        gain_tbl,
        "",
        "### Retrained on our splits: utility by evaluated horizon",
        "",
        "![](figures/challenge_winner.png)",
        "",
        "**Internal test** (winner: mean ± standard deviation over 3 seeds; others: seed 42)",
        "",
        horizon_table("internal"),
        "",
        "**A → B**",
        "",
        horizon_table("external"),
        "",
        "**A → A**",
        "",
        horizon_table("same_hospital"),
        "",
        "### Confidence intervals (seed 42)",
        "",
        "**First 48 hours**",
        "",
        ci_table("first 48 h"),
        "",
        "**Full record**",
        "",
        ci_table("full record"),
        "",
        cmp_table(),
        "",
        "### Discrimination within bands of ICU time (AUROC, seed 42)",
        "",
        "**Internal test**",
        "",
        strat_table("internal"),
        "",
        "**A → B**",
        "",
        strat_table("external"),
        "",
        "### Why the retrained winner raises its alarms (SHAP, seed 42)",
        "",
        reasons_table(),
        "",
        "## Findings",
        "",
        f"1. **The winning method leans on the same shortcut, even more than our model.** In the submitted model "
        f"ICULOS carries {f(off['iculos_gain_%'], 1)}% of the split gain and is ranked first. Retrained on our "
        f"splits, ICULOS is the largest single reason for **{f(r_int_full['iculos_top_reason_%'], 0)}%** of its "
        f"alarms on full records of the internal test (our LightGBM: 40%, stage 6) and for "
        f"{f(r_ext_full['iculos_top_reason_%'], 0)}% on hospital B.",
        f"2. **Half or more of its score comes after hour 48.** On the internal test its utility falls from "
        f"{f(win_int_full)} on full records to {f(win_int_48)} in the first 48 hours "
        f"(−{f(100 * late_int, 0)}%); on hospital B from {f(win_ext_full)} to {f(win_ext_48)} "
        f"(−{f(100 * late_ext, 0)}%).",
        f"3. **In the same hospital it equals our LightGBM.** Winner − our LightGBM on the internal test: first 48 "
        f"hours {ci_text(c_int48_lgbm)} ({verdict(c_int48_lgbm)}); full record {ci_text(c_intfull_lgbm)} "
        f"({verdict(c_intfull_lgbm)}). So the shortcut finding is not a weakness of one model: a strong, "
        "independently designed method behaves the same way.",
        f"4. **On the new hospital it keeps more signal than our models, but far from enough.** A → B, first 48 "
        f"hours: winner {f(win_ext_48)} ± {f(sd('external', 'winner', 'first 48 h'))} (3 seeds), SIRS "
        f"{f(sirs_ext_48)}, our LightGBM {f(m('external', 'lgbm', 'first 48 h'))} (seed 42; 0.027 ± 0.024 over 3 "
        f"seeds in stage 10). Winner − SIRS {ci_text(c_ext48_sirs)}, winner − our LightGBM {ci_text(c_ext48_lgbm)}, "
        f"both {verdict(c_ext48_lgbm)}, and the result is stable across seeds. The gain is largest in the first 12 "
        f"hours (AUROC {f(st_e.loc['0–12', 'winner'], 2)} vs. {f(st_e.loc['0–12', 'lgbm'], 2)}). It is still far below "
        f"the same model's score on its own hospital ({f(win_aa_48)} on A → A) and below our LightGBM fine-tuned "
        "with 5,000 local patients (0.134, stage 11).",
        f"5. **The physiological signal is still there.** Within 12-hour bands of ICU time its AUROC is "
        f"{f(st_int['winner'].min(), 2)}–{f(st_int['winner'].max(), 2)} on the internal test and "
        f"{f(st_ext['winner'].min(), 2)}–{f(st_ext['winner'].max(), 2)} on B, while the hour alone gives "
        f"{f(st_int['hour_only'].min(), 2)}–{f(st_int['hour_only'].max(), 2)}.",
        f"6. **In the first 48 hours the clock matters less.** For alarms in the first 48 hours of the internal "
        f"test, ICULOS is the largest reason for {f(r_int_48['iculos_top_reason_%'], 0)}% of alarms.",
        "",
        "## What does it mean?",
        "",
        "The record-length shortcut is a property of the benchmark, not of one model: the method that won the "
        "challenge also ranks \"hours in ICU\" as its most important input, and its score shrinks in the same way "
        "when the evaluation is limited to hours in which septic and non-septic patients are both still recorded. "
        f"Its {hidden['A']:.3f} / {hidden['B']:.3f} on the hidden test sets of hospitals A and B were measured on "
        "full records and therefore include the shortcut.",
        "",
        "The comparison also turned up something useful: on the new hospital the winning method keeps clearly more "
        "of its early-hour signal than our LightGBM, although both are equal at home. Its design differs from ours "
        "in three ways (a regression on the per-hour utility gain instead of a classifier, sampling-rate and "
        "moment features, and path signatures); which of them helps transfer is not tested here and is a natural "
        "next experiment. Even so, without local data the score on B's first 48 hours stays far below the "
        "home-hospital level, and the challenge's negative score on its hidden hospital C "
        f"({f(hidden['C'])}) shows that a new hospital can be harder still.",
        "",
        "## Limits",
        "",
        "- A re-implementation, not the team's own environment: library versions differ (LightGBM 4 vs. 2.2) and "
        "the log-signature basis was matched to esig by reasoning, not by running esig; the fidelity check covers "
        "one example patient whose saved output belongs to the submitted model.",
        "- The threshold is chosen on our validation set at each horizon, as for our models; the team chose theirs "
        "by cross-validation on the full records.",
        "- The archived code differs in details from the team's paper (for example, the paper lists signatures of "
        "MAP and of cumulative sums); the archived code is what the challenge evaluated.",
        "- Only the winning entry was tested; the other top-5 entries also have public code.",
        "",
    ]
    out = REPORTS_DIR / "15_challenge_winner.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[lines.index("## Findings"):]))


if __name__ == "__main__":
    main()
