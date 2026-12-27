"""Can hospital A's own data tell us to train shorter, so that the model transfers better?

Report 21 found, after looking at hospital B, that shorter models transfer better. Here the length is chosen without
hospital B, by one rule fixed before its test results were computed: the one-standard-error rule (Breiman et al. 1984).
For each of the ten seeds, take the fewest trees whose validation AUPRC is within one standard error of the best. The
validation data are those of early stopping (same hospitals as training, complete records); the standard error comes
from patient-level bootstrap resamples. No other rule, metric or grid was tried.

No training: the models of step 41 are cut.

Output: reports/22_shorter_models.md, reports/figures/shorter_models.png, reports/results/22_shorter_models.json
Run:  python scripts/42_shorter_models.py [--select-only | --report-only]   (after step 41; about 3 minutes)
"""

import argparse
import importlib.util
import json
import re

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.metrics import UtilityScorer
from sepsisai.modeling import load_lgbm, reopen
from sepsisai.stats import bootstrap_utility, compare, holm, interval_p, patient_auprc_se

RESULTS_JSON = REPORTS_DIR / "results" / "22_shorter_models.json"
STEP = 10           # lengths considered: 10, 20, 30, ... trees
N_BOOT = 200
BATCH = 50_000

spec = importlib.util.spec_from_file_location("seed_ensemble", REPORTS_DIR.parent / "scripts/41_seed_ensemble.py")
s41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s41)
SEEDS, HORIZONS = s41.SEEDS, s41.HORIZONS


def staged_scores(model: lgb.Booster, X: np.memmap, rows: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Log-odds after 10, 20, ... trees and at full length (length, row), in one pass over the trees."""
    n = model.num_trees()
    lengths = [*range(STEP, n, STEP), n]
    out = np.empty((len(lengths), len(rows)))
    for i in range(0, len(rows), BATCH):
        block, total, start = np.asarray(reopen(X)[rows[i:i + BATCH]]), 0.0, 0
        for k, end in enumerate(lengths):
            total = total + model.predict(block, start_iteration=start, num_iteration=end - start, raw_score=True)
            out[k, i:i + BATCH], start = total, end
    return lengths, out


def choose(model: lgb.Booster, X: np.memmap, rows: np.ndarray, y: np.ndarray, patients: np.ndarray) -> dict:
    lengths, scores = staged_scores(model, X, rows)
    auprc = [s41.average_precision_score(y, s) for s in scores]
    best = int(np.argmax(auprc))
    se = patient_auprc_se(y, scores[best], patients, n_boot=N_BOOT)
    chosen = next(n for n, a in zip(lengths, auprc) if a >= auprc[best] - se)
    return {"full": model.num_trees(), "chosen": chosen, "best_auprc": auprc[best], "se": se,
            "curve": dict(zip(map(str, lengths), auprc))}


def compare_lengths(meta: pd.DataFrame, X: np.memmap, cols: list[str], setup: str, test: str, models: list[lgb.Booster],
                    choices: dict, val_mask: np.ndarray, test_mask: np.ndarray) -> dict:
    """Early stopping against the rule on one test set: utilities, AUROC and paired bootstrap differences."""
    va_rows, te_rows = np.flatnonzero(val_mask), np.flatnonzero(test_mask)
    va, te = meta.iloc[va_rows].reset_index(drop=True), meta.iloc[te_rows].reset_index(drop=True)
    lengths = [c["chosen"] for c in choices.values()]
    scores = {"full": [s41.predict_all(setup, part, models, X, r) for part, r in [("val", va_rows), (test, te_rows)]],
              "short": [np.concatenate([np.stack([m.predict(block, num_iteration=n) for m, n in zip(models, lengths)])
                                        for i in range(0, len(r), BATCH)
                                        for block in [np.asarray(reopen(X)[r[i:i + BATCH]])]], axis=1)
                        for r in (va_rows, te_rows)]}
    sirs = [reopen(X)[r, cols.index("sirs")] for r in (va_rows, te_rows)]
    out = {}
    for name, h in HORIZONS.items():
        kv = np.ones(len(va), bool) if h is None else (va["hour"] < h).to_numpy()
        kt = np.ones(len(te), bool) if h is None else (te["hour"] < h).to_numpy()
        v, t = va[kv].reset_index(drop=True), te[kt].reset_index(drop=True)
        scorer, utility, alarms = UtilityScorer(t), {}, {}
        for kind, (pv, pt) in scores.items():
            for i, seed in enumerate(SEEDS):
                key = f"{kind}_s{seed}"
                utility[key], alarms[key] = s41.evaluate(v, t, pv[i][kv], pt[i][kt], scorer)
            key = f"{kind}_ensemble"
            utility[key], alarms[key] = s41.evaluate(v, t, pv.mean(axis=0)[kv], pt.mean(axis=0)[kt], scorer)
        utility["sirs"], alarms["sirs"] = s41.evaluate(v, t, sirs[0][kv], sirs[1][kt], scorer, [1, 2, 3, 4])
        boot = bootstrap_utility(scorer, alarms)
        for kind in scores:
            boot[f"{kind}_single"] = boot[[f"{kind}_s{seed}" for seed in SEEDS]].mean(axis=1)
        pairs = [("short_single", "full_single"), ("short_ensemble", "full_ensemble"), ("short_ensemble", "sirs")]
        out[name] = {
            "utility": utility,
            "auroc": {k: float(s41.roc_auc_score(t[LABEL], pt.mean(axis=0)[kt])) for k, (_, pt) in scores.items()},
            "comparisons": {f"{x}_minus_{z}": compare(boot, x, z) for x, z in pairs},
        }
        means = {k: np.mean([utility[f"{k}_s{seed}"] for seed in SEEDS]) for k in scores}
        print(f"{test:13s} {name:9s} full {means['full']:.3f} short {means['short']:.3f} | ensembles "
              f"{utility['full_ensemble']:.3f} {utility['short_ensemble']:.3f} | sirs {utility['sirs']:.3f}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true", help="choose the lengths (validation data only) and stop")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report and figure from the saved results")
    args = parser.parse_args()
    if args.report_only:
        return report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    cols = load_lgbm("lgbm_internal").feature_name()
    meta = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL])
    X = s41.matrix(cols)
    split = meta["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    hosp = meta["hospital"].astype(str).to_numpy()
    a = hosp == "A"
    val = {"internal": split == "val", "external": a & (split == "val")}
    models = {s: [lgb.Booster(model_str=(s41.SEED_DIR / f"{s}_s{seed}.txt").read_text(encoding="utf-8")) for seed in SEEDS]
              for s in val}

    choices = {}
    for setup, mask in val.items():
        rows = np.flatnonzero(mask)
        y, patients = meta[LABEL].to_numpy()[rows], meta["patient_id"].to_numpy()[rows]
        choices[setup] = {str(seed): choose(m, X, rows, y, patients) for seed, m in zip(SEEDS, models[setup])}
        print(setup, {s: (c["full"], c["chosen"], round(c["best_auprc"], 4), round(c["se"], 4))
                      for s, c in choices[setup].items()}, flush=True)
    if args.select_only:
        return

    tests = {"internal": ("internal", split == "test"), "same_hospital": ("external", a & (split == "test")),
             "external": ("external", hosp == "B")}
    out = {"choices": choices, "tests": {}}
    for test, (setup, mask) in tests.items():
        out["tests"][test] = compare_lengths(meta, X, cols, setup, test, models[setup], choices[setup], val[setup], mask)
    RESULTS_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))


def figure(out: dict) -> None:
    surface, ink, muted, blue, orange = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=surface)
    c = out["choices"]["external"][str(SEEDS[0])]
    x, y = [int(k) for k in c["curve"]], list(c["curve"].values())
    ax.plot(x, y, color=blue, lw=2.2)
    ax.axhspan(c["best_auprc"] - c["se"], c["best_auprc"], color=blue, alpha=0.10, lw=0, label="within one standard error of the best")
    ax.scatter([c["chosen"]], [c["curve"][str(c["chosen"])]], s=70, color=orange, zorder=3, label=f"the rule: {c['chosen']} trees")
    ax.scatter([c["full"]], [c["curve"][str(c["full"])]], s=70, color=ink, zorder=3, label=f"early stopping: {c['full']} trees")
    ax.set_xlabel("trees", color=muted)
    ax.set_ylabel("validation AUPRC, hospital A", color=muted)
    ax.set_title("Choosing the length without hospital B (seed 42)", loc="left", fontsize=11, color=ink)
    for i, test in enumerate(s41.TESTS):
        u = out["tests"][test]["first_48h"]["utility"]
        for j, s in enumerate(SEEDS):
            bx.plot([i - 0.2, i + 0.2], [u[f"full_s{s}"], u[f"short_s{s}"]], color=muted, lw=0.9, alpha=0.45)
            bx.scatter(i - 0.2, u[f"full_s{s}"], s=26, color=ink, lw=0, label="early stopping" if i + j == 0 else None)
            bx.scatter(i + 0.2, u[f"short_s{s}"], s=26, color=orange, lw=0, label="one-standard-error rule" if i + j == 0 else None)
    bx.set_xticks(range(3), s41.TESTS.values())
    bx.set_ylabel("utility, first 48 hours", color=muted)
    bx.set_title("Shorter models: better elsewhere, worse at home", loc="left", fontsize=11, color=ink)
    for a in (ax, bx):
        a.set_facecolor(surface)
        a.grid(axis="y", color="#e6e6e3")
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "shorter_models.png", dpi=150, facecolor=surface)
    plt.close(fig)


def report(out: dict) -> None:
    tests, choices = out["tests"], out["choices"]
    found = {(t, h, k): d for t in tests for h in tests[t] for k, d in tests[t][h]["comparisons"].items()}
    p = dict(zip(found, holm(interval_p(*[[d[k] for d in found.values()] for k in ("diff", "lower_95", "upper_95")]))))
    label = {k: v.replace("\n", " ") for k, v in s41.TESTS.items()}
    names = {"complete": "complete", "first_48h": "first 48 h"}

    def values(test, h, kind):
        return [tests[test][h]["utility"][f"{kind}_s{s}"] for s in SEEDS]

    def pm(v):
        return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"

    def ci(test, h, pair, holds=None):
        key = (test, h, pair)
        assert holds is None or (p[key] < 0.05) == holds, key      # the sentence around it must still be true
        d, q = found[key], "<0.001" if p[key] < 0.001 else f"{p[key]:.3f}"
        return f"{d['diff']:+.3f} [{d['lower_95']:+.3f}, {d['upper_95']:+.3f}], adjusted p {q}"

    single, ens, sirs = "short_single_minus_full_single", "short_ensemble_minus_full_ensemble", "short_ensemble_minus_sirs"
    length_table = ["| Models | " + " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---|" + ":---:|" * len(SEEDS)]
    for setup, name in [("internal", "Both hospitals"), ("external", "Hospital A")]:
        length_table.append(f"| {name} | " + " | ".join(f"{c['full']} → **{c['chosen']}**" for c in choices[setup].values()) + " |")
    table = ["| Test set | Records | Early stopping, mean ± SD | The rule, mean ± SD | Ensemble, early stopping | Ensemble, the rule | SIRS |",
             "|---|---|:---:|:---:|:---:|:---:|:---:|"]
    diffs = ["| Test set | Records | The rule − early stopping, average model | The rule − early stopping, ensemble | Ensemble with the rule − SIRS |",
             "|---|---|:---:|:---:|:---:|"]
    for t in tests:
        for h in HORIZONS:
            u = tests[t][h]["utility"]
            table.append(f"| {label[t]} | {names[h]} | {pm(values(t, h, 'full'))} | {pm(values(t, h, 'short'))} | "
                         f"{u['full_ensemble']:.3f} | {u['short_ensemble']:.3f} | {u['sirs']:.3f} |")
            diffs.append(f"| {label[t]} | {names[h]} | {ci(t, h, single)} | {ci(t, h, ens)} | {ci(t, h, sirs)} |")
    lengths = [c["chosen"] for s in choices.values() for c in s.values()]
    full_b, short_b = values("external", "first_48h", "full"), values("external", "first_48h", "short")
    better = sum(b > a for a, b in zip(full_b, short_b))
    auroc = tests["external"]["first_48h"]["auroc"]
    assert better == 9 and all(b < a for a, b in zip(values("internal", "first_48h", "full"), values("internal", "first_48h", "short")))

    lines = [
        "# 22. Shorter Models, Chosen Without the New Hospital",
        "",
        "> **Later result:** the same rule was then tested from hospital B to hospital A and made transfer worse "
        "([report 23](23_reverse_direction.md)). Read the findings below as true for A → B only.",
        "",
        "## Question",
        "",
        "Report 21 found, after looking at hospital B, that hospital-A models transfer better when they are cut short. That "
        "is only useful if hospital A's own data can tell us to train shorter. Can they?",
        "",
        "## Method",
        "",
        "- **Rule:** the one-standard-error rule [Breiman et al. 1984]: the fewest trees (in steps of "
        f"{STEP}) whose validation AUPRC is within one standard error of the best. The standard error comes from {N_BOOT} "
        "patient-level bootstrap resamples.",
        "- **Data for the choice:** the same validation patients as early stopping. Hospital B is not used.",
        "- **Fixed in advance:** the rule and the range it chose (10 to 30 trees) were committed before the test sets were "
        "scored (commit `52203de`). No other rule, metric or grid was tried.",
        "- **Models:** the ten seeds of report 21, cut at the chosen length; nothing is retrained. Thresholds are chosen again "
        "on validation patients.",
        f"- **Statistics:** paired patient-level bootstrap (1,000 resamples), Holm's correction over all {len(p)} differences here.",
        "",
        "## Results",
        "",
        "![The rule on hospital A's validation data; utility of ten seeds before and after](figures/shorter_models.png)",
        "",
        "Trees kept by early stopping → by the rule:",
        "",
        *length_table,
        "",
        *table,
        "",
        "### Differences (95% interval, Holm-adjusted p)",
        "",
        *diffs,
        "",
        "## Findings",
        "",
        f"1. **From A to B, yes: hospital A's data are enough to choose models that transfer better.** The rule keeps {min(lengths)}–"
        f"{max(lengths)} trees. On hospital B's first 48 hours utility rises from {pm(full_b)} to {pm(short_b)} "
        f"({ci('external', 'first_48h', single, True)}); {better} of 10 seeds improve. The ensemble improves too "
        f"({ci('external', 'first_48h', ens, True)}). Ranking improves with it: the ensemble's AUROC there goes from "
        f"{auroc['full']:.3f} to {auroc['short']:.3f}.",
        f"2. **The result depends much less on the seed.** The spread over seeds on B falls from {np.std(full_b, ddof=1):.3f} to "
        f"{np.std(short_b, ddof=1):.3f}, and every seed scores above SIRS ({min(short_b):.3f}–{max(short_b):.3f} vs. "
        f"{tests['external']['first_48h']['utility']['sirs']:.3f}).",
        "3. **It costs performance at home.** Where the test patients come from the training hospitals, shorter models are "
        f"worse: internal first 48 hours {pm(values('internal', 'first_48h', 'full'))} → "
        f"{pm(values('internal', 'first_48h', 'short'))} ({ci('internal', 'first_48h', single, True)}), all ten seeds. On hospital "
        f"A alone the loss is smaller and not significant ({ci('same_hospital', 'first_48h', single, False)}), which does not "
        "show that there is none.",
        "4. **It does not replace local data.** Fine-tuning with 5,000 hospital-B patients reached 0.134 (report 11, measured on "
        f"half of B), well above {np.mean(short_b):.3f}.",
        "",
        "**In practice:** this report first recommended the shorter model for a hospital it has not seen. That recommendation is "
        "withdrawn, because the rule failed in the other direction (report 23). The project's main model is unchanged.",
        "",
        "## Limits",
        "",
        "- The rule never used hospital B, but the idea did: it came from report 21, which had seen B's results. A confirmation "
        "needs a third hospital.",
        "- One direction only (A → B). The other direction gave the opposite result (report 23).",
        "- One standard error is a convention, and the lengths it gives (10–30 trees) depend on the size of the validation set.",
        "",
    ]
    (REPORTS_DIR / "22_shorter_models.md").write_text(re.sub(r"(?<=[\[( ])-(?=\d)", "−", "\n".join(lines)), encoding="utf-8")
    figure(out)


if __name__ == "__main__":
    main()
