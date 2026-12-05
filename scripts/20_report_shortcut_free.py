"""Builds the "shortcut-free training" report and figure from the outputs of 19_shortcut_free_training.py.

Output: reports/10_shortcut_free_training.md, reports/figures/shortcut_free_training.png
Run:  python scripts/20_report_shortcut_free.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR
from sepsisai.features import feature_label

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"lgbm": "Full record, all features (current)", "lgbm_no_time": "Full record, no time features",
         "lgbm_h48": "Trained on first 48 h", "lgbm_h48_no_time": "Trained on first 48 h, no time features",
         "sirs": "SIRS (clinical rule)"}
VARIANTS = ["lgbm", "lgbm_no_time", "lgbm_h48", "lgbm_h48_no_time"]
TESTS = {"internal": "Internal test", "same_hospital": "A → A", "external": "A → B"}
HORIZONS = ["first 24 h", "first 36 h", "first 48 h", "first 60 h", "full record"]
COLORS = {"lgbm": "#2a78d6", "lgbm_no_time": "#eb6834", "lgbm_h48": "#1baf7a", "lgbm_h48_no_time": "#6250d6"}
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
    return f"{'+' if c['diff'] > 0 else ''}{f(c['diff'])} [{f(c['lower_95'])}, {f(c['upper_95'])}]"


def figure(rows: pd.DataFrame, sirs: dict) -> None:
    d = rows[rows["horizon"] == "first 48 h"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, facecolor=SURFACE)
    y = np.arange(len(VARIANTS))[::-1]
    for ax, test in zip(axes, TESTS):
        ax.set_facecolor(SURFACE)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for yi, v in zip(y, VARIANTS):
            u = d[(d["test"] == test) & (d["variant"] == v)]["utility"].to_numpy()
            ax.plot(u, [yi] * len(u), "o", ms=6, color=COLORS[v], alpha=0.45, mec="none")
            ax.plot(u.mean(), yi, "D", ms=9, color=COLORS[v], mec=SURFACE, mew=1.5)
            ax.annotate(f(u.mean()), (u.mean(), yi), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK_2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.axvline(sirs[test], color=MUTED, lw=1.2, ls="--")
        ax.annotate("SIRS", (sirs[test], len(VARIANTS) - 0.55), xytext=(3, 0), textcoords="offset points",
                    fontsize=8, color=MUTED, va="center")
        ax.set_title(TESTS[test], fontsize=10.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f(v, 2)))
    axes[0].set_yticks(y, [NAMES[v] for v in VARIANTS], fontsize=9.5, color=INK)
    axes[0].set_ylim(-0.6, len(VARIANTS) - 0.4)
    axes[1].set_xlabel("Normalized utility, first 48 hours of each patient (threshold chosen on the first 48 hours "
                       "of validation)", fontsize=9, color=INK_2, labelpad=8)
    fig.text(0.01, 0.01, "Diamond: mean of 3 seeds · faint dots: individual seeds · dashed line: SIRS · "
             "the panels have different horizontal scales", fontsize=8, color=MUTED)
    fig.suptitle("Shortcut-free training: scores in the first 48 hours, where the shortcut does not work",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "shortcut_free_training.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    r = json.loads((RESULTS_DIR / "10_shortcut_free.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"])
    iv = pd.DataFrame(r["intervals_h48"])
    cmp_ = pd.DataFrame(r["comparisons_h48"])
    shap = pd.DataFrame(r["shap"]).set_index("variant")
    figure(rows, iv[iv["variant"] == "sirs"].set_index("test")["utility"].to_dict())

    agg = rows.groupby(["test", "variant", "horizon"])["utility"].agg(["mean", "std"]).reset_index()
    m = lambda t, v, h="first 48 h": agg.query("test == @t and variant == @v and horizon == @h")["mean"].iloc[0]  # noqa: E731
    c = lambda t, a, b: cmp_.query("test == @t and a == @a and b == @b").iloc[0]  # noqa: E731

    def seed_table(horizon: str) -> str:
        t = agg[agg["horizon"] == horizon].set_index(["variant", "test"])
        out = pd.DataFrame({TESTS[k]: [f"{f(t.loc[(v, k), 'mean'])} ± {f(t.loc[(v, k), 'std'])}" for v in VARIANTS]
                            for k in TESTS}, index=[NAMES[v] for v in VARIANTS])
        return out.to_markdown()

    def horizon_table(test: str) -> str:
        t = agg[agg["test"] == test].pivot(index="variant", columns="horizon", values="mean")
        t = t.reindex(index=VARIANTS, columns=HORIZONS).map(f)
        t.index = [NAMES[v] for v in t.index]
        return t.to_markdown()

    def ci_table() -> str:
        out = {}
        for test in TESTS:
            t = iv[iv["test"] == test].set_index("variant")
            out[TESTS[test]] = [f"{f(t.loc[v, 'utility'])} [{f(t.loc[v, 'lower_95'])}, {f(t.loc[v, 'upper_95'])}]"
                                for v in VARIANTS + ["sirs"]]
        return pd.DataFrame(out, index=[NAMES[v] for v in VARIANTS + ["sirs"]]).to_markdown()

    def cmp_table() -> str:
        rows_ = [{"test": TESTS[x["test"]], "comparison": f"{NAMES[x['a']]} − {NAMES[x['b']]}",
                  "difference [95% CI]": ci_text(x), "result": verdict(x)} for x in cmp_.to_dict("records")]
        return pd.DataFrame(rows_).to_markdown(index=False)

    shap_tbl = pd.DataFrame({
        "share of |SHAP| from time features": [f"{f(shap.loc[v, 'time_share_%'], 1)}%" for v in VARIANTS],
        "top 5 features": [", ".join(feature_label(x) for x in shap.loc[v, "top5"]) for v in VARIANTS],
    }, index=[NAMES[v] for v in VARIANTS]).to_markdown()

    best_ext = max(VARIANTS, key=lambda v: m("external", v))
    ext48 = rows[(rows["test"] == "external") & (rows["horizon"] == "first 48 h")]
    seeds_of = lambda v: " / ".join(f(x) for x in ext48[ext48["variant"] == v].sort_values("seed")["utility"])  # noqa: E731
    sirs_ext = iv.query("test == 'external' and variant == 'sirs'")["utility"].iloc[0]
    ext_std = agg.query("test == 'external' and horizon == 'first 48 h'")["std"]
    nt_vs_full = c("external", "lgbm_no_time", "lgbm")
    h48_ext = c("external", "lgbm_h48", "lgbm")
    h48nt_int = c("internal", "lgbm_h48_no_time", "lgbm")
    h = r["train_horizon"]

    lines = [
        "# 10. Shortcut-Free Training",
        "",
        "## Question",
        "",
        "Stage 9 showed that the record-length shortcut inflates the scores, and that in the first 48 hours, where "
        "the shortcut does not work, the model without time features seemed to transfer better to hospital B. This "
        "stage asks: **is a model trained so that it cannot learn the shortcut better under realistic conditions "
        "and in another hospital?**",
        "",
        "## Method",
        "",
        "Four LightGBM variants, each with 3 seeds (42, 7, 123) and in two setups (internal test; train on A → test "
        "on A and B):",
        "",
        "| Variant | Features | Training data |",
        "|---|---|---|",
        "| Full record, all features (current) | 194 | Full records |",
        "| Full record, no time features | 168 (no ICULOS and no measurement counts) | Full records |",
        f"| Trained on first {h} h | 194 | Only the first {h} hours of each patient |",
        f"| Trained on first {h} h, no time features | 168 | Only the first {h} hours of each patient |",
        "",
        "The models trained on the horizon never see the late hours in which almost only septic patients remain "
        "recorded; early stopping also uses the first 48 hours of the validation set. The evaluation is the same "
        "as in stage 9: the first *H* hours of each patient, with the threshold chosen on the same horizon of the "
        "validation set. At 48 hours the seed-42 models were compared with a patient-level paired bootstrap "
        "(1,000 draws).",
        "",
        "## Results",
        "",
        "![](figures/shortcut_free_training.png)",
        "",
        "### First 48 hours: mean ± standard deviation over 3 seeds",
        "",
        seed_table("first 48 h"),
        "",
        "### Full record (standard evaluation): mean ± standard deviation over 3 seeds",
        "",
        seed_table("full record"),
        "",
        "### By horizon (mean of 3 seeds)",
        "",
        "**A → B**",
        "",
        horizon_table("external"),
        "",
        "**Internal test**",
        "",
        horizon_table("internal"),
        "",
        "### First 48 hours: confidence intervals (seed 42)",
        "",
        ci_table(),
        "",
        cmp_table(),
        "",
        "### How much do the models lean on time? (SHAP, internal test, first 48 hours)",
        "",
        shap_tbl,
        "",
        "## Findings",
        "",
        "The findings rest on **the mean of three seeds**. The bootstrap confidence intervals in the table belong "
        "to a single seed (42); they measure the randomness of the test patients, not the randomness of training "
        "(see finding 6).",
        "",
        f"1. **Shortcut-free training does not fix the transfer to hospital B.** In the first 48 hours of B the seed "
        f"means of the four variants are {f(min(m('external', v) for v in VARIANTS))}–"
        f"{f(max(m('external', v) for v in VARIANTS))}; SIRS {f(sirs_ext)}. The highest mean: {NAMES[best_ext]} "
        f"({f(m('external', best_ext))}), but the differences are the same size as the variation between seeds "
        f"(std {f(ext_std.min())}–{f(ext_std.max())}).",
        f"2. **Single-seed differences on B are not consistent.** With seed 42, trained on first 48 h − current "
        f"model = {ci_text(h48_ext)} ({verdict(h48_ext)}), but over the mean of three seeds the order is reversed "
        f"({f(m('external', 'lgbm_h48'))} vs. {f(m('external', 'lgbm'))}). So no winner can be declared among the "
        "variants on B.",
        f"3. **In the same hospital the cost of training on the horizon is small.** Seed means in the first 48 "
        f"hours: on the internal test the current model {f(m('internal', 'lgbm'))}, trained on first 48 h "
        f"{f(m('internal', 'lgbm_h48'))} (practically no difference); on A → A {f(m('same_hospital', 'lgbm'))} vs. "
        f"{f(m('same_hospital', 'lgbm_h48'))} (~{f(m('same_hospital', 'lgbm') - m('same_hospital', 'lgbm_h48'), 2)} "
        "points lower; on A → A the training data is halved). With the time features removed too: "
        f"{f(m('internal', 'lgbm_h48_no_time'))} on the internal test (seed-42 difference {ci_text(h48nt_int)}).",
        f"4. **The model trained on the horizon leans less on time.** In SHAP the share of the time features goes "
        f"from {f(shap.loc['lgbm', 'time_share_%'], 1)}% to {f(shap.loc['lgbm_h48', 'time_share_%'], 1)}%; \"hours "
        "in the ICU\" drops out of the top five features, replaced by BUN, creatinine and the shock index.",
        f"5. **The cost in the standard evaluation:** on the full record the current model scores "
        f"{f(m('internal', 'lgbm', 'full record'))} on the internal test, the horizon-trained model without time "
        f"features {f(m('internal', 'lgbm_h48_no_time', 'full record'))}. A model that does not use the shortcut "
        "naturally looks worse in the standard evaluation, which rewards the shortcut.",
        f"6. **A finding of stage 9 depended on the seed.** In stage 9 (single seed, 42) the model without time "
        f"features was significantly better than the current model in the first 48 hours of B ({ci_text(nt_vs_full)}). "
        f"Over three seeds this is not consistent: current model {seeds_of('lgbm')}, model without time features "
        f"{seeds_of('lgbm_no_time')} (seeds 7 / 42 / 123). A bootstrap confidence interval measures the randomness "
        "of the test patients, not the randomness of training; both need to be looked at.",
        "",
        "## What does it mean?",
        "",
        f"Shortcut-free training is possible **at a small cost in the same hospital**, but it **does not fix the "
        f"transfer to another hospital**: in the first 48 hours of B the seed means of the four variants are in "
        f"{f(min(m('external', v) for v in VARIANTS))}–{f(max(m('external', v) for v in VARIANTS))}, SIRS "
        f"{f(sirs_ext)}. So the main source of the difficulty on B is probably not the record-length shortcut but "
        "the difference between the two hospitals (patient mix, measurement habits; for example EtCO2 was never "
        "measured in A). This negative result points to the next direction: removing the shortcut is not enough for "
        "transferability; threshold or model tuning with a small amount of data from the new hospital (domain "
        "adaptation) should be tried.",
        "",
        f"Still, **the model trained on the first 48 hours** is a more defensible candidate for real use: on the "
        f"internal test it matches the current model ({f(m('internal', 'lgbm_h48'))} vs. {f(m('internal', 'lgbm'))}), "
        "but since it never sees the late hours in which almost only septic patients remain recorded, it cannot "
        "learn the shortcut and leans less on time (finding 4). Removing the time features entirely costs another "
        f"~{f(m('internal', 'lgbm_h48') - m('internal', 'lgbm_h48_no_time'))} points on the internal test.",
        "",
    ]
    out = REPORTS_DIR / "10_shortcut_free_training.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-9:]))


if __name__ == "__main__":
    main()
