"""Does the shorter-model rule of report 22 also help in the other direction, from hospital B to hospital A?

Report 22 chose shorter hospital-A models by the one-standard-error rule, and they transferred better to hospital B. The
idea had come from hospital B's results, so that was not a clean confirmation. Here everything is turned around: ten
models are trained on hospital B, the same rule (unchanged since commit 52203de) picks their lengths on hospital B's
validation patients, and all of hospital A is the new hospital. No model trained on B had been scored on A before.

Decided before any score on hospital A: the main comparison is the rule minus early stopping, average of the ten seeds,
utility on hospital A's first 48 hours. The result is reported whichever way it goes.

Output: reports/23_reverse_direction.md, reports/figures/reverse_direction.png, reports/results/23_reverse_direction.json
Run:  python scripts/43_reverse_direction.py [--select-only | --report-only]   (after step 42; about 12 minutes)
"""

import argparse
import importlib.util
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.modeling import load_lgbm
from sepsisai.stats import holm, interval_p

RESULTS_JSON = REPORTS_DIR / "results" / "23_reverse_direction.json"

spec = importlib.util.spec_from_file_location("shorter_models", REPORTS_DIR.parent / "scripts/42_shorter_models.py")
s42 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s42)
s41, SEEDS = s42.s41, s42.SEEDS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true", help="train on B, choose the lengths on B, and stop")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report and figure from the saved results")
    args = parser.parse_args()
    if args.report_only:
        return report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    cols = load_lgbm("lgbm_internal").feature_name()
    meta = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL])
    X, y = s41.matrix(cols), meta[LABEL].to_numpy()
    split = meta["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    b = meta["hospital"].astype(str).to_numpy() == "B"
    val = b & (split == "val")
    tr, va = np.flatnonzero(b & (split == "train")), np.flatnonzero(val)
    models = [s41.fit_saved(s41.SEED_DIR / f"reverse_s{seed}.txt", X, y, cols, tr, va, seed=seed) for seed in SEEDS]
    patients = meta["patient_id"].to_numpy()[va]
    choices = {str(seed): s42.choose(m, X, va, y[va], patients) for seed, m in zip(SEEDS, models)}
    print({s: (c["full"], c["chosen"], round(c["best_auprc"], 4), round(c["se"], 4)) for s, c in choices.items()}, flush=True)
    if args.select_only:
        return
    tests = {"home": b & (split == "test"), "new": ~b}
    out = {"choices": choices,
           "tests": {k: s42.compare_lengths(meta, X, cols, "reverse", k, models, choices, val, m) for k, m in tests.items()}}
    RESULTS_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))


def figure(out: dict, forward: dict) -> None:
    surface, ink, muted, orange = "#fcfcfb", "#0b0b0b", "#52514e", "#eb6834"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=surface, sharey=True)
    panels = [("Trained on A: shorter models help on B", forward["tests"], [("same_hospital", "Hospital A\n(home)"), ("external", "Hospital B\n(new)")]),
              ("Trained on B: shorter models hurt on A", out["tests"], [("home", "Hospital B\n(home)"), ("new", "Hospital A\n(new)")])]
    for ax, (title, tests, order) in zip(axes, panels):
        for i, (test, _) in enumerate(order):
            u = tests[test]["first_48h"]["utility"]
            for j, s in enumerate(SEEDS):
                first = i + j == 0
                ax.plot([i - 0.2, i + 0.2], [u[f"full_s{s}"], u[f"short_s{s}"]], color=muted, lw=0.9, alpha=0.45)
                ax.scatter(i - 0.2, u[f"full_s{s}"], s=26, color=ink, lw=0, label="early stopping" if first else None)
                ax.scatter(i + 0.2, u[f"short_s{s}"], s=26, color=orange, lw=0, label="one-standard-error rule" if first else None)
        ax.set_xticks(range(len(order)), [name for _, name in order])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_facecolor(surface)
        ax.axhline(0, color="#c9c9c5", lw=0.8, zorder=0)
        ax.grid(axis="y", color="#e6e6e3")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("utility, first 48 hours", color=muted)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "reverse_direction.png", dpi=150, facecolor=surface)
    plt.close(fig)


def report(out: dict) -> None:
    forward = json.loads(s42.RESULTS_JSON.read_text(encoding="utf-8"))
    tests, choices = out["tests"], out["choices"]
    found = {(t, h, k): d for t in tests for h in tests[t] for k, d in tests[t][h]["comparisons"].items()}
    p = dict(zip(found, holm(interval_p(*[[d[k] for d in found.values()] for k in ("diff", "lower_95", "upper_95")]))))
    label = {"home": "Hospital B (home)", "new": "Hospital A (new)"}
    names = {"complete": "complete", "first_48h": "first 48 h"}

    def values(test, kind, h="first_48h", source=tests):
        return [source[test][h]["utility"][f"{kind}_s{s}"] for s in SEEDS]

    def pm(v):
        return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"

    def ci(test, h, pair, holds=None):
        key = (test, h, pair)
        assert holds is None or (p[key] < 0.05) == holds, key      # the sentence around it must still be true
        d, q = found[key], "<0.001" if p[key] < 0.001 else f"{p[key]:.3f}"
        return f"{d['diff']:+.3f} [{d['lower_95']:+.3f}, {d['upper_95']:+.3f}], adjusted p {q}"

    single, ens, sirs = "short_single_minus_full_single", "short_ensemble_minus_full_ensemble", "short_ensemble_minus_sirs"
    table = ["| Test set | Records | Early stopping, mean ± SD | The rule, mean ± SD | Ensemble, early stopping | Ensemble, the rule | SIRS |",
             "|---|---|:---:|:---:|:---:|:---:|:---:|"]
    diffs = ["| Test set | Records | The rule − early stopping, average model | The rule − early stopping, ensemble | Ensemble with the rule − SIRS |",
             "|---|---|:---:|:---:|:---:|"]
    for t in tests:
        for h in s42.HORIZONS:
            u = tests[t][h]["utility"]
            table.append(f"| {label[t]} | {names[h]} | {pm(values(t, 'full', h))} | {pm(values(t, 'short', h))} | "
                         f"{u['full_ensemble']:.3f} | {u['short_ensemble']:.3f} | {u['sirs']:.3f} |")
            diffs.append(f"| {label[t]} | {names[h]} | {ci(t, h, single)} | {ci(t, h, ens)} | {ci(t, h, sirs)} |")
    full, short = values("new", "full"), values("new", "short")
    ffull, fshort = (values("external", k, source=forward["tests"]) for k in ("full", "short"))
    fhome = values("same_hospital", "full", source=forward["tests"])
    worse = sum(b < a for a, b in zip(full, short))
    stops, lengths = [c["full"] for c in choices.values()], [c["chosen"] for c in choices.values()]
    fstops = [c["full"] for c in forward["choices"]["external"].values()]
    rho = float(pd.Series(stops).corr(pd.Series(full), method="spearman"))
    assert np.mean(short) < np.mean(full) and np.mean(fshort) > np.mean(ffull) and worse == 8 and abs(rho) < 0.5

    lines = [
        "# 23. The Shorter-Model Rule in the Other Direction",
        "",
        "## Question",
        "",
        "Report 22 found that shorter models, chosen on hospital A alone, transfer better to hospital B. The idea had come "
        "from hospital B's results, and only one direction was tested. Does the same rule help from hospital B to hospital A?",
        "",
        "## Method",
        "",
        "- **Models:** ten LightGBM models with the main settings and the seeds of report 21, trained on hospital B's training "
        "patients with early stopping on its validation patients.",
        f"- **Rule:** the one-standard-error rule of report 22, unchanged. It kept {min(lengths)}–{max(lengths)} trees; early "
        f"stopping had kept {min(stops)}–{max(stops)}.",
        "- **New hospital:** all of hospital A. No model trained on hospital B had been scored there before.",
        "- **Decided in advance:** the main comparison is the rule minus early stopping, average of the ten seeds, utility on "
        "hospital A's first 48 hours. This was committed before the models were trained (commit `104c1f7`).",
        f"- **Statistics:** paired patient-level bootstrap (1,000 resamples), Holm's correction over all {len(p)} differences here.",
        "",
        "## Results",
        "",
        "![The rule in both directions, ten seeds each](figures/reverse_direction.png)",
        "",
        *table,
        "",
        "### Differences (95% interval, Holm-adjusted p)",
        "",
        *diffs,
        "",
        "### Both directions, new hospital, first 48 h",
        "",
        "| Direction | Early stopping | The rule | Seeds that improve |",
        "|---|:---:|:---:|:---:|",
        f"| A → B (report 22) | {pm(ffull)} | {pm(fshort)} | {sum(b > a for a, b in zip(ffull, fshort))} of 10 |",
        f"| B → A | {pm(full)} | {pm(short)} | {10 - worse} of 10 |",
        "",
        "## Findings",
        "",
        f"1. **The rule does not hold in the other direction; it hurts.** On hospital A's first 48 hours utility falls from "
        f"{pm(full)} to {pm(short)} ({ci('new', 'first_48h', single, True)}); {worse} of 10 seeds get worse. The ensemble falls "
        f"too ({ci('new', 'first_48h', ens, True)}). The change is as large as the gain from A to B, with the opposite sign.",
        "2. **So shorter training is not a general way to improve transfer.** The recommendation in report 22, to prefer the "
        "shorter model for an unseen hospital, is withdrawn. From one hospital's data alone we cannot tell which way it goes.",
        f"3. **Models trained on B were already short.** Early stopping kept {min(stops)}–{max(stops)} trees there, against "
        f"{min(fstops)}–{max(fstops)} on hospital A, so the rule may cut models that had nothing to spare. The strong link "
        f"between length and transfer seen from A to B (rank correlation −0.94) is absent here ({rho:.2f}). This is a "
        "possible reason, not a tested one.",
        f"4. **Weak transfer itself holds in both directions.** On the first 48 hours, models trained on B score "
        f"{pm(values('home', 'full'))} at home and {pm(full)} on A; models trained on A score {pm(fhome)} at home and "
        f"{pm(ffull)} on B. (Fine-tuning, the remedy, was tested on hospital B only.)",
        f"5. **At home the rule costs performance here too** ({ci('home', 'first_48h', single, True)}).",
        "",
        "## Limits",
        "",
        "- Two hospitals give two directions, and they disagree. A third hospital could show which one is the exception.",
        "- Report 22's intervals and p-values were correct for hospital B's patients. They could not show whether the effect "
        "carries over to another pair of hospitals; only this test could.",
        "",
    ]
    (REPORTS_DIR / "23_reverse_direction.md").write_text(re.sub(r"(?<=[\[( ])-(?=\d)", "−", "\n".join(lines)), encoding="utf-8")
    figure(out, forward)


if __name__ == "__main__":
    main()
