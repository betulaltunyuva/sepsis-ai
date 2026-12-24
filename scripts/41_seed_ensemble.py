"""How much of the main score is luck of the training seed, and does averaging several seeds help?

Ten LightGBM models that differ only in the training seed (settings as in stage 4) are trained on the internal
training set and on hospital A. Their average risk (the ensemble) is compared with the average single model, with the
main model (seed 42) and with SIRS, on complete records and on each patient's first 48 hours. The number of models and
the seeds were fixed before looking at any result.

The script also explains a difference left open in report 19: the main settings retrained there stopped at 48 trees
instead of 120. The two things that differed are switched one at a time. And it cuts the hospital-A models at fixed
numbers of trees, to see whether training length explains the spread on hospital B.

Memory: rows are read from a matrix on disk (about 1.2 GB in the cache folder), so about 1 GB of memory is enough.
Resumable: finished models are kept in models/seeds/ and skipped.

Output: reports/21_seed_ensemble.md, reports/figures/seed_ensemble.png, reports/results/21_seed_ensemble.json
Run:  python scripts/41_seed_ensemble.py [--train-only | --report-only]   (after step 08; about 30 minutes)
"""

import argparse
import gc
import json
import re
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from sepsisai.config import CACHE_DIR, FEATURES_PARQUET, FIGURES_DIR, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import fit_lgbm_rows, load_lgbm, reopen
from sepsisai.stats import bootstrap_utility, compare, holm, interval_p

RESULTS_DIR = REPORTS_DIR / "results"
RESULTS_JSON = RESULTS_DIR / "21_seed_ensemble.json"
SEED_DIR = MODELS_DIR / "seeds"
MATRIX = CACHE_DIR / "features_matrix.npy"
SEEDS = [SEED, 7, 123, 1, 2, 3, 4, 5, 6, 8]     # the first three are the seeds used since stage 8
TESTS = {"internal": "Internal test\n(A + B)", "same_hospital": "Hospital A\n(trained on A)", "external": "Hospital B\n(trained on A)"}
HORIZONS = {"complete": None, "first_48h": 48}
SUBSET_SIZES, N_SUBSETS = [3, 5], 10
TREE_CUTS = [50, 100, 150, 200]
# What report 19 did differently from the main model, one at a time (internal set, seed 42)
UNSEEDED = {"seed": None, "data_random_seed": 1}
CAUSES = {
    "main": {},
    "bins_not_seeded": UNSEEDED,
    "no_prefilter": {"feature_pre_filter": False},
    "both": {**UNSEEDED, "feature_pre_filter": False},
}


def matrix(cols: list[str]) -> np.ndarray:
    """The feature table as one row-major file, written once in batches."""
    n = pq.ParquetFile(FEATURES_PARQUET).metadata.num_rows
    if not MATRIX.exists() or MATRIX.stat().st_mtime < FEATURES_PARQUET.stat().st_mtime:
        MATRIX.parent.mkdir(parents=True, exist_ok=True)
        part = MATRIX.with_suffix(".part")
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32, shape=(n, len(cols)))
        row = 0
        for batch in pq.ParquetFile(FEATURES_PARQUET).iter_batches(batch_size=50_000, columns=cols):
            block = np.column_stack([batch.column(c).to_numpy(zero_copy_only=False) for c in cols])
            out[row:row + len(block)] = block
            row += len(block)
        out.flush()
        del out
        part.replace(MATRIX)
    X = np.load(MATRIX, mmap_mode="r")
    assert X.shape == (n, len(cols))
    return X


def predict_all(setup: str, part: str, models: list[lgb.Booster], X: np.memmap, rows: np.ndarray,
                batch: int = 50_000) -> np.ndarray:
    """Predictions of every seed (model, row), kept in the cache folder until the models change."""
    path = CACHE_DIR / "seed_predictions" / f"{setup}_{part}.npy"
    newest = max((SEED_DIR / f"{setup}_s{seed}.txt").stat().st_mtime for seed in SEEDS)
    if not path.exists() or path.stat().st_mtime < newest:
        path.parent.mkdir(parents=True, exist_ok=True)
        blocks = []
        for i in range(0, len(rows), batch):
            block = np.asarray(reopen(X)[rows[i:i + batch]])
            blocks.append(np.stack([m.predict(block) for m in models]))
        np.save(path, np.concatenate(blocks, axis=1))
    return np.load(path)


def fit_saved(path, X, y, cols, tr, va, **kwargs) -> lgb.Booster:
    if not path.exists():
        start = time.time()
        m = fit_lgbm_rows(X, y, cols, tr, va, **kwargs)
        path.write_text(m.model_to_string(num_iteration=m.best_iteration), encoding="utf-8")
        print(f"trained {path.stem}: {m.best_iteration} trees, {time.time() - start:.0f} s", flush=True)
        del m
        gc.collect()
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def evaluate(va: pd.DataFrame, te: pd.DataFrame, s_va: np.ndarray, s_te: np.ndarray, scorer, thresholds=None):
    th, _ = best_threshold(va.assign(s=s_va), "s", thresholds=thresholds)
    alarms = s_te >= th
    return scorer(alarms), alarms


def tree_count_check(meta, X, rows, models: list[lgb.Booster]) -> dict:
    """Is it the number of trees that moves the score on hospital B? The same hospital-A models cut at fixed lengths.

    First 48 hours only; thresholds from hospital A's validation patients. A model shorter than the cut is left out.
    """
    _, va_rows, tests = rows
    parts = {"val": va_rows, **tests}
    kept = {k: r[(meta["hour"].to_numpy()[r] < 48)] for k, r in parts.items()}
    scores = {}
    for part, r in kept.items():
        path = CACHE_DIR / "seed_predictions" / f"external_{part}_cuts.npy"
        newest = max((SEED_DIR / f"external_s{seed}.txt").stat().st_mtime for seed in SEEDS)
        if not path.exists() or path.stat().st_mtime < newest:
            out = np.full((len(TREE_CUTS), len(models), len(r)), np.nan)
            for i in range(0, len(r), 50_000):
                block = np.asarray(reopen(X)[r[i:i + 50_000]])
                for c, cut in enumerate(TREE_CUTS):
                    for j, m in enumerate(models):
                        if m.num_trees() >= cut:
                            out[c, j, i:i + 50_000] = m.predict(block, num_iteration=cut)
            np.save(path, out)
        scores[part] = np.load(path)
    frames = {k: meta.iloc[r].reset_index(drop=True) for k, r in kept.items()}
    res = {}
    for test in tests:
        scorer = UtilityScorer(frames[test])
        res[test] = {str(cut): {str(SEEDS[j]): evaluate(frames["val"], frames[test], scores["val"][c, j],
                                                        scores[test][c, j], scorer)[0]
                                for j, m in enumerate(models) if m.num_trees() >= cut}
                     for c, cut in enumerate(TREE_CUTS)}
    return res


def corrected(out: dict) -> dict:
    """Holm-adjusted p-values over every ensemble comparison of this report, keyed by (test, horizon, comparison)."""
    c = {(t, h, k): d for t, r in out["tests"].items() for h in HORIZONS for k, d in r[h]["comparisons"].items()}
    p = holm(interval_p(*[[d[k] for d in c.values()] for k in ("diff", "lower_95", "upper_95")]))
    return dict(zip(c, p))


def spread(values) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1))


def figure(out: dict) -> None:
    surface, ink, muted, blue, orange = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=surface)
    for i, test in enumerate(TESTS):
        u = out["tests"][test]["first_48h"]["utility"]
        single = [u[f"s{s}"] for s in SEEDS]
        x = i + np.linspace(-0.16, 0.16, len(SEEDS))
        ax.scatter(x, single, s=26, color=blue, alpha=0.55, lw=0, label="one seed" if i == 0 else None)
        ax.scatter(x[0], single[0], s=60, facecolor="none", edgecolor=ink, lw=1.3, label="main model (seed 42)" if i == 0 else None)
        ax.plot([i - 0.28, i + 0.28], [u["ensemble"]] * 2, color=blue, lw=2.4, label="ensemble of 10" if i == 0 else None)
        ax.plot([i - 0.28, i + 0.28], [u["sirs"]] * 2, color=orange, lw=2, label="SIRS" if i == 0 else None)
    ax.set_xticks(range(len(TESTS)), TESTS.values())
    ax.set_title("Ten training seeds, first 48 hours", loc="left", fontsize=11, color=ink)
    for test, color in [("same_hospital", muted), ("external", blue)]:
        cuts = out["tree_cuts"][test]
        for c in TREE_CUTS:
            bx.scatter([c] * len(cuts[str(c)]), cuts[str(c)].values(), s=22, color=color, alpha=0.45, lw=0)
        bx.plot(TREE_CUTS, [np.mean(list(cuts[str(c)].values())) for c in TREE_CUTS], color=color, lw=2.2, label=TESTS[test].replace("\n", " "))
    bx.axhline(out["tests"]["external"]["first_48h"]["utility"]["sirs"], color=orange, lw=1.6, label="SIRS on hospital B")
    bx.set_xticks(TREE_CUTS)
    bx.set_xlabel("trees kept from the same models", color=muted)
    bx.set_title("Longer training mainly hurts the other hospital", loc="left", fontsize=11, color=ink)
    for a in (ax, bx):
        a.set_facecolor(surface)
        a.set_ylabel("utility, first 48 hours", color=muted)
        a.axhline(0, color="#c9c9c5", lw=0.8, zorder=0)
        a.grid(axis="y", color="#e6e6e3")
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=9)
    bx.set_ylim(-0.01, 0.25)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "seed_ensemble.png", dpi=150, facecolor=surface)
    plt.close(fig)


def report(out: dict) -> None:
    p, tests, cuts = corrected(out), out["tests"], out["tree_cuts"]
    label = {k: v.replace("\n", " ") for k, v in TESTS.items()}

    def utility(test, h, key):
        return tests[test][h]["utility"][key]

    def singles(test, h):
        return [utility(test, h, f"s{s}") for s in SEEDS]

    def pm(values):
        return "{:.3f} ± {:.3f}".format(*spread(values))

    def rank(test, h):
        return 1 + sum(u > utility(test, h, f"s{SEED}") for u in singles(test, h))

    def p_text(x):
        return "p <0.001" if x < 0.001 else f"p {x:.3f}"

    def ci(test, h, other, holds=None):
        key = (test, h, f"ensemble_minus_{other}")
        d = tests[test][h]["comparisons"][key[2]]
        if holds is not None:   # the sentence around it must still be true
            assert (p[key] < 0.05) == holds, key
        return f"{d['diff']:+.3f} [{d['lower_95']:+.3f}, {d['upper_95']:+.3f}], adjusted {p_text(p[key])}"

    names = {"complete": "complete", "first_48h": "first 48 h"}
    main_table = ["| Test set | Records | One seed, mean ± SD | Lowest–highest | Main model (seed 42) | Ensemble [95% CI] | SIRS |",
                  "|---|---|:---:|:---:|:---:|:---:|:---:|"]
    diff_table = ["| Test set | Records | Ensemble − average single model | Ensemble − main model | Ensemble − SIRS |",
                  "|---|---|:---:|:---:|:---:|"]
    size_table = ["| Test set (first 48 h) | 1 model | 3 models | 5 models | 10 models |", "|---|:---:|:---:|:---:|:---:|"]
    cut_table = ["| Trees kept | Models | Hospital A → A | Hospital A → B | Lowest–highest on B |", "|:---:|:---:|:---:|:---:|:---:|"]
    for t in TESTS:
        for h in HORIZONS:
            u, (lo, hi) = singles(t, h), tests[t][h]["ensemble_interval"]
            main_table.append(f"| {label[t]} | {names[h]} | {pm(u)} | {min(u):.3f} to {max(u):.3f} | "
                              f"{utility(t, h, f's{SEED}'):.3f} | **{utility(t, h, 'ensemble'):.3f}** [{lo:.3f}, {hi:.3f}] | "
                              f"{utility(t, h, 'sirs'):.3f} |")
            diff_table.append(f"| {label[t]} | {names[h]} | " + " | ".join(ci(t, h, o) for o in ("single", f"s{SEED}", "sirs")) + " |")
        s = tests[t]["first_48h"]["subsets"]
        size_table.append(f"| {label[t]} | {pm(singles(t, 'first_48h'))} | {pm(s['3'])} | {pm(s['5'])} | "
                          f"{utility(t, 'first_48h', 'ensemble'):.3f} |")
    for c in map(str, TREE_CUTS):
        a, b = list(cuts["same_hospital"][c].values()), list(cuts["external"][c].values())
        cut_table.append(f"| {c} | {len(b)} | {pm(a)} | {pm(b)} | {min(b):.3f} to {max(b):.3f} |")
    trees, b48 = tests["external"]["trees"], singles("external", "first_48h")
    rho = float(pd.Series(trees).corr(pd.Series(b48), method="spearman"))
    short, sirs_b = list(cuts["external"]["50"].values()), utility("external", "first_48h", "sirs")
    assert out["causes"]["bins_not_seeded"] == out["causes"]["both"] == 48 and out["causes"]["no_prefilter"] == 120
    assert all(r["seed_42_reproduces_main"] for r in tests.values())
    five = list(cuts["external"]["200"])
    assert all(cuts["external"]["200"][s] < cuts["external"]["50"][s] for s in five) and len(five) == 5
    assert rank("internal", "complete") == rank("internal", "first_48h") == 1 and min(short) > sirs_b

    lines = [
        "# 21. Training Seeds: How Much Is Luck, and Does an Ensemble Help?",
        "",
        "## Question",
        "",
        "Reports 10 and 19 showed that retraining the same model can move utility by a few hundredths. How large is that "
        "luck over ten seeds, where does it come from, and does averaging ten models remove it?",
        "",
        "## Method",
        "",
        f"- **Models:** ten LightGBM models with the main settings that differ only in the training seed "
        f"({', '.join(map(str, SEEDS))}), for the internal split and for hospital A. Seeds and their number were fixed "
        "before looking at any result.",
        "- **Ensemble:** the mean of the ten predicted probabilities.",
        "- **Evaluation:** as before: thresholds chosen on validation patients at the same horizon, paired patient-level "
        "bootstrap intervals (1,000 resamples). \"Average single model\" is the mean utility of the ten models in each resample.",
        f"- **Correction:** Holm's method over all {len(p)} ensemble comparisons in this report.",
        "- **Check:** the model with seed 42 reproduces the saved predictions of the main model on all three test sets.",
        "",
        "## Results",
        "",
        "![Utility of ten seeds and their ensemble; utility against the number of trees](figures/seed_ensemble.png)",
        "",
        *main_table,
        "",
        "### Differences (95% interval, Holm-adjusted p)",
        "",
        *diff_table,
        "",
        "### How many models are needed?",
        "",
        f"Mean ± SD over {N_SUBSETS} random subsets of the ten models (the subsets overlap, so their SD is too small).",
        "",
        *size_table,
        "",
        "### The same hospital-A models, cut at a fixed number of trees (first 48 h)",
        "",
        "Early stopping on hospital A's validation patients kept between "
        f"{min(trees)} and {max(trees)} trees. Models shorter than a cut are left out of its row.",
        "",
        *cut_table,
        "",
        "## Findings",
        "",
        f"1. **The main model's internal score is the highest of ten seeds.** Seed 42 was fixed in advance, but it gave the highest "
        f"internal utility: {utility('internal', 'complete', 's42'):.3f} on complete records against a typical "
        f"{pm(singles('internal', 'complete'))}, and {utility('internal', 'first_48h', 's42'):.3f} on the first 48 hours "
        f"against {pm(singles('internal', 'first_48h'))}. On hospital B it was one of the weaker ones "
        f"(rank {rank('external', 'first_48h')} of 10 on the first 48 hours: {utility('external', 'first_48h', 's42'):.3f} "
        f"against {pm(b48)}). The averages over seeds are the better summary of the method.",
        "2. **The ensemble beats the average single model, by about 0.02 on the first 48 hours.** Internal: "
        f"{ci('internal', 'first_48h', 'single', True)}. Hospital B: {ci('external', 'first_48h', 'single', True)}. On hospital "
        f"A's own test patients the gain is not measurable ({ci('same_hospital', 'first_48h', 'single', False)}). Internally it "
        f"only matches the lucky seed 42 ({ci('internal', 'first_48h', 's42', False)}). What it buys is a score that does not "
        "depend on one draw.",
        f"3. **On hospital B, seed luck is mostly training length.** Over the ten models, more trees went with a lower score on "
        f"B's first 48 hours (rank correlation {rho:.2f}). Cutting the same models shows that length itself is the reason: "
        f"at 50 trees all ten score {min(short):.3f}–{max(short):.3f} on B, above SIRS ({sirs_b:.3f}), and the spread between "
        f"seeds nearly disappears ({pm(short)}); all five models that reach 200 trees fall, to "
        f"{pm(list(cuts['external']['200'].values()))}. On "
        f"hospital A the same cuts change little ({pm(list(cuts['same_hospital']['50'].values()))} at 50 trees, "
        f"{pm(list(cuts['same_hospital']['200'].values()))} at 200). The likely reading: later trees fit details of hospital A "
        "that do not carry over, and data from hospital A alone barely show it.",
        "4. **The main conclusions hold, one of them in a softer form.** The internal score still halves on the first 48 hours "
        f"(ensemble {utility('internal', 'complete', 'ensemble'):.3f} → {utility('internal', 'first_48h', 'ensemble'):.3f}). "
        f"Transfer to B stays weak ({utility('external', 'first_48h', 'ensemble'):.3f} for the ensemble against "
        f"{utility('same_hospital', 'first_48h', 'ensemble'):.3f} on hospital A, and 0.134 after fine-tuning with 5,000 local "
        "patients in report 11, measured on half of B). But \"no better than SIRS on B\" described the main model, not the "
        f"method: the ensemble is slightly better than SIRS there ({ci('external', 'first_48h', 'sirs', True)}). This is the "
        "weakest of the differences that hold, and it would not survive a correction over all tests of the project.",
        "5. **The open question of report 19 is answered.** There the main settings, retrained, stopped at 48 trees instead of "
        "120. The cause is the seed for LightGBM's histogram bins: the search built its bins without the training seed, so "
        "they came from a different random sample of rows. Changing only that gives "
        f"{out['causes']['bins_not_seeded']} trees; changing only the other setting that differed (`feature_pre_filter`) "
        f"leaves {out['causes']['no_prefilter']}. The earlier explanation, 32-bit input, was wrong: the features are stored "
        "in 32 bits and were for the main model too. The scores in report 19 are not affected.",
        "",
        "The main model is kept: it was fixed in advance, and every other report builds on it.",
        "",
        "## Limits",
        "",
        "- Finding 3 was made after seeing hospital B's results, so \"50 trees\" is an explanation, not a tuned setting. A fair "
        "test would choose shorter models by a rule that uses hospital A only, and check it on another hospital.",
        "- Ten seeds describe the spread for this data split and these settings; a different patient split adds its own variation.",
        "- The bootstrap intervals cover which patients were drawn; the spread over seeds covers training. Neither covers both.",
        "",
    ]
    (REPORTS_DIR / "21_seed_ensemble.md").write_text(re.sub(r"(?<=[\[( ])-(?=\d)", "−", "\n".join(lines)), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-only", action="store_true", help="train the models and stop")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report and figure from the saved results")
    args = parser.parse_args()
    if args.report_only:
        out = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        figure(out)
        return report(out)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    cols = load_lgbm("lgbm_internal").feature_name()
    meta = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL])
    y = meta[LABEL].to_numpy()
    split = meta["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    hosp = meta["hospital"].astype(str).to_numpy()
    X = matrix(cols)
    a = hosp == "A"
    setups = {"internal": (split == "train", split == "val", {"internal": split == "test"}),
              "external": (a & (split == "train"), a & (split == "val"),
                           {"same_hospital": a & (split == "test"), "external": hosp == "B"})}
    rows = {s: (np.flatnonzero(tr), np.flatnonzero(va), {k: np.flatnonzero(m) for k, m in te.items()})
            for s, (tr, va, te) in setups.items()}

    tr, va, _ = rows["internal"]
    causes = {}
    for name, change in CAUSES.items():
        change = {k: v for k, v in change.items() if v is not None}
        path = SEED_DIR / (f"internal_s{SEED}.txt" if name == "main" else f"cause_{name}.txt")
        causes[name] = fit_saved(path, X, y, cols, tr, va, seed=SEED, data_params=change or None).num_trees()
    print("trees:", causes, "| saved main model:", load_lgbm("lgbm_internal").num_trees(), flush=True)
    models = {s: [fit_saved(SEED_DIR / f"{s}_s{seed}.txt", X, y, cols, *rows[s][:2], seed=seed) for seed in SEEDS]
              for s in rows}
    if args.train_only:
        return
    evaluate_all(meta, X, cols, rows, models, causes)


def evaluate_all(meta, X, cols, rows, models, causes) -> None:
    sirs, rng = cols.index("sirs"), np.random.default_rng(SEED)
    subsets = {k: [sorted(rng.choice(len(SEEDS), k, replace=False).tolist()) for _ in range(N_SUBSETS)]
               for k in SUBSET_SIZES}
    out = {"seeds": SEEDS, "causes": causes, "tests": {}}
    for setup, (_, va_rows, tests) in rows.items():
        s_va = predict_all(setup, "val", models[setup], X, va_rows)
        va = meta.iloc[va_rows].reset_index(drop=True)
        for test, te_rows in tests.items():
            s_te = predict_all(setup, test, models[setup], X, te_rows)
            te = meta.iloc[te_rows].reset_index(drop=True)
            main_scores = pd.read_parquet(RESULTS_DIR / f"04_predictions_{test}.parquet")["score"].to_numpy()
            res = {"trees": [m.num_trees() for m in models[setup]],
                   "seed_42_reproduces_main": bool(np.allclose(main_scores, s_te[0], atol=1e-9))}
            for name, h in HORIZONS.items():
                kv = np.ones(len(va), bool) if h is None else (va["hour"] < h).to_numpy()
                kt = np.ones(len(te), bool) if h is None else (te["hour"] < h).to_numpy()
                v, t = va[kv].reset_index(drop=True), te[kt].reset_index(drop=True)
                scorer, pv, pt = UtilityScorer(t), s_va[:, kv], s_te[:, kt]
                utility, alarms = {}, {}
                for i, seed in enumerate(SEEDS):
                    utility[f"s{seed}"], alarms[f"s{seed}"] = evaluate(v, t, pv[i], pt[i], scorer)
                utility["ensemble"], alarms["ensemble"] = evaluate(v, t, pv.mean(axis=0), pt.mean(axis=0), scorer)
                utility["sirs"], alarms["sirs"] = evaluate(v, t, reopen(X)[va_rows, sirs][kv],
                                                           reopen(X)[te_rows, sirs][kt], scorer, [1, 2, 3, 4])
                boot = bootstrap_utility(scorer, alarms)
                single = [f"s{seed}" for seed in SEEDS]
                boot["single"] = boot[single].mean(axis=1)
                yt = t[LABEL].to_numpy()
                res[name] = {
                    "utility": utility,
                    "ensemble_interval": [float(boot["ensemble"].quantile(q)) for q in (0.025, 0.975)],
                    "auroc": {"single": [float(roc_auc_score(yt, p)) for p in pt],
                              "ensemble": float(roc_auc_score(yt, pt.mean(axis=0)))},
                    "auprc": {"single": [float(average_precision_score(yt, p)) for p in pt],
                              "ensemble": float(average_precision_score(yt, pt.mean(axis=0)))},
                    "subsets": {k: [evaluate(v, t, pv[s].mean(axis=0), pt[s].mean(axis=0), scorer)[0] for s in ss]
                                for k, ss in subsets.items()},
                    "comparisons": {f"ensemble_minus_{b}": compare(boot, "ensemble", b)
                                    for b in ("single", f"s{SEED}", "sirs")},
                }
                u = np.array([utility[c] for c in single])
                print(f"{test:13s} {name:9s} single {u.mean():.3f} ± {u.std(ddof=1):.3f} "
                      f"[{u.min():.3f}, {u.max():.3f}] ensemble {utility['ensemble']:.3f} main {utility['s42']:.3f} "
                      f"sirs {utility['sirs']:.3f}", flush=True)
            out["tests"][test] = res
    out["tree_cuts"] = tree_count_check(meta, X, rows["external"], models["external"])
    print(json.dumps(out["tree_cuts"]), flush=True)
    RESULTS_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    out = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    figure(out)
    report(out)


if __name__ == "__main__":
    main()
