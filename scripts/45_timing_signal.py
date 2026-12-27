"""Do the records say how close sepsis is? A small trial before training any time-to-onset model.

Report 24 showed that the alarms mark sicker patients, not approaching sepsis. A model that predicts the time to onset
could fix that only if the vital signs and lab values change as onset approaches. This trial asks for that signal
directly: a small LightGBM model sees ONLY patients who will develop sepsis and learns to tell the hours within 12 hours
of onset ("near") from the earlier ones ("far"). Being sicker in general does not help it, because everyone here
becomes septic.

Models: 5 seeds, averaged; no hours in ICU and no measurement counts; first 48 ICU hours, before onset; patients whose
label is already on in their first hour are left out, because their onset time is not known. Smaller trees than the main
model, because there are few patients. Early stopping on validation patients.

Measure: AUROC of near against far AT THE SAME ICU HOUR (pairs are formed within an hour, then pooled), so counting
hours cannot help. 0.5 = no information about timing.

Control: the same model with only what is fixed at admission (STATIC). Patients who become septic early may simply be a
different kind of patient; if the control scores as high as the timing model, the signal is not about time.

Decided before looking at the test patients:
  main comparison 1   internal test: AUROC of the timing model, and its difference from the current risk score
  main comparison 2   internal test: too-early first alarms when an alarm also needs a high timing score, minus a higher
                      threshold; both may lose 5 points of "caught on time" on validation, exactly as in report 24
  a full time-to-onset model is worth training only if the AUROC in comparison 1 is at least 0.60 and its interval lies
  above the current risk score's value and above the control's
A -> B (trained on hospital A, tested on B) is secondary.

Output: reports/25_timing_signal.md, reports/figures/timing_signal.png, reports/results/25_timing_signal.json
Run:  python scripts/45_timing_signal.py [--select-only | --report-only]   (~3 min; after step 44)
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

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.modeling import LGBM_PARAMS, load_lgbm
from sepsisai.stats import holm, interval_p

RESULTS_JSON = REPORTS_DIR / "results" / "25_timing_signal.json"


def load_step(name: str):
    spec = importlib.util.spec_from_file_location(name, REPORTS_DIR.parent / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s41, s44 = load_step("41_seed_ensemble"), load_step("44_early_alarms")
SETUPS = s44.SETUPS
SEEDS = [42, 7, 123, 1, 2]
PARAMS = {**LGBM_PARAMS, "metric": "auc", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 100}
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
NEAR = 12                                        # hours before onset
BANDS = {"0–6 h before": (-6, 0), "6–12 h before": (-12, -6)}
MAX_HOUR = 48
TIMING_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
N_BOOT = 1000


def add_onset(meta: pd.DataFrame) -> pd.DataFrame:
    """Adds icu_hour (0, 1, ...), dt (hours to onset, negative before it, NaN if never septic) and known_onset."""
    icu_hour = meta.groupby("patient_id", sort=False, observed=True).cumcount()
    first = icu_hour.where(meta[LABEL] == 1).groupby(meta["patient_id"], sort=False, observed=True).transform("min")
    return meta.assign(icu_hour=icu_hour.to_numpy(), dt=(icu_hour - (first + 6)).to_numpy(), known_onset=(first > 0).to_numpy())


def trial_rows(meta: pd.DataFrame) -> np.ndarray:
    """Hours of future sepsis patients that the trial uses: before onset, first 48 ICU hours, onset time known."""
    return (meta["known_onset"] & (meta["dt"] < 0) & (meta["icu_hour"] < MAX_HOUR)).to_numpy()


def same_hour_auroc(score: np.ndarray, near: np.ndarray, hour: np.ndarray, patients: np.ndarray,
                    n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, np.ndarray]:
    """AUROC over near-far pairs from the same ICU hour, and its patient-level bootstrap draws."""
    codes, ids = pd.factorize(patients)
    rng = np.random.default_rng(seed)
    n = len(ids)
    weights = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)])
    wins, pairs = np.zeros(n_boot + 1), np.zeros(n_boot + 1)
    for h in np.unique(hour):
        a, b = np.flatnonzero((hour == h) & near), np.flatnonzero((hour == h) & ~near)
        if len(a) and len(b):
            d = score[a][:, None] - score[b][None, :]
            wa, wb = weights[:, codes[a]], weights[:, codes[b]]
            wins += ((wa @ ((d > 0) + 0.5 * (d == 0))) * wb).sum(1)
            pairs += wa.sum(1) * wb.sum(1)
    return float(wins[0] / pairs[0]), wins[1:] / pairs[1:]


def interval(point: float, draws: np.ndarray) -> dict:
    return {"value": point, "lower_95": float(np.quantile(draws, 0.025)), "upper_95": float(np.quantile(draws, 0.975))}


def timing_results(rows: pd.DataFrame) -> dict:
    """rows: hours of the trial with the columns timing (seed average), timing_s*, static, risk."""
    near, hour, pid = (rows["dt"] >= -NEAR).to_numpy(), rows["icu_hour"].to_numpy(), rows["patient_id"].to_numpy()
    timing, t_draws = same_hour_auroc(rows["timing"].to_numpy(), near, hour, pid)
    risk, r_draws = same_hour_auroc(rows["risk"].to_numpy(), near, hour, pid)
    static, s_draws = same_hour_auroc(rows["static"].to_numpy(), near, hour, pid)
    out = {"patients": int(rows["patient_id"].nunique()), "near_hours": int(near.sum()), "far_hours": int((~near).sum()),
           "timing": interval(timing, t_draws), "risk": interval(risk, r_draws),
           "timing_minus_risk": interval(timing - risk, t_draws - r_draws),
           "static": interval(static, s_draws), "timing_minus_static": interval(timing - static, t_draws - s_draws),
           "seeds": [same_hour_auroc(rows[f"timing_s{s}"].to_numpy(), near, hour, pid, 0)[0] for s in SEEDS], "bands": {}}
    for name, (lo, hi) in BANDS.items():
        keep = (~near) | ((rows["dt"] >= lo) & (rows["dt"] < hi)).to_numpy()
        out["bands"][name] = {k: interval(*same_hour_auroc(rows[k].to_numpy()[keep], near[keep], hour[keep], pid[keep]))
                              for k in ("timing", "risk")}
    return out


def timed_scores(risk: np.ndarray, timing: np.ndarray, cuts: list[float]) -> dict[str, np.ndarray]:
    """The alarm needs risk >= threshold and timing >= cut."""
    return {f"timed_{i}": np.where(timing >= c, risk, 0.0) for i, c in enumerate(cuts)}


def choose_timed(val: pd.DataFrame, cuts: list[float], target: float) -> dict:
    cohort, options = s44.Cohort(val), []
    for name, score in timed_scores(val["risk"].to_numpy(), val["timing"].to_numpy(), cuts).items():
        for th in np.unique(np.quantile(val["risk"], np.linspace(0.5, 0.999, 200))):
            r = cohort.rates(score >= th)
            if r["timely_%"] >= target:
                options.append((r["too_early_%"], r["false_alarm_%"], name, float(th), r))
    _, _, name, th, r = min(options, key=lambda o: o[:2])
    return {"cut": cuts[int(name.split("_")[1])], "threshold": th, "validation": r}


def alarm_results(test: pd.DataFrame, timed: dict, threshold: float) -> dict:
    cohort = s44.Cohort(test)
    risk = test["risk"].to_numpy()
    alarms = {"threshold": risk >= threshold, "timed": (risk >= timed["threshold"]) & (test["timing"].to_numpy() >= timed["cut"])}
    out = {name: cohort.rates(a) | {"utility": cohort.scorer(a)} for name, a in alarms.items()}
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(0, cohort.n, cohort.n), minlength=cohort.n) for _ in range(N_BOOT)])
    base, new = cohort.flags(alarms["threshold"]), cohort.flags(alarms["timed"])
    out["timed_minus_threshold"] = {}
    for key in base:
        who = ~cohort.septic if key == "false_alarm" else cohort.septic
        d = 100 * (new[key][who].astype(float) - base[key][who])
        out["timed_minus_threshold"][f"{key}_%"] = interval(float(d.mean()), weights[:, who] @ d / weights[:, who].sum(1))
    return out


SCORES = {"timing": "Timing model", "static": "Control: admission data only", "risk": "Current risk score"}


def figure(out: dict) -> None:
    surface, ink, muted, orange = "#fcfcfb", "#0b0b0b", "#52514e", "#eb6834"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3), facecolor=surface, sharex=True, sharey=True)
    for ax, (setup, title) in zip(axes, {"internal": "Hospitals it learned from", "external": "New hospital (A → B)"}.items()):
        for y, key in enumerate(list(SCORES)[::-1]):
            v, color = out[setup]["test"][key], orange if key == "timing" else ink
            ax.plot([v["lower_95"], v["upper_95"]], [y, y], color=color, lw=2.2)
            ax.scatter(v["value"], y, color=color, s=50, zorder=3)
            ax.annotate(f"{v['value']:.2f}", (v["value"], y), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=10, color=ink)
        ax.axvline(0.5, color=muted, lw=1)
        ax.set_yticks(range(3), list(SCORES.values())[::-1])
        ax.set_ylim(-0.5, 2.6)
        ax.set_xlim(0.48, 0.72)
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("near or far from onset, same ICU hour: AUROC (0.5 = chance)", color=muted)
        ax.set_facecolor(surface)
        ax.grid(axis="x", color="#e6e6e3")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIGURES_DIR / "timing_signal.png", dpi=150, facecolor=surface)
    plt.close(fig)


def report(out: dict) -> None:
    rows = {}
    for setup, r in out.items():
        for key, null in (("timing", 0.5), ("timing_minus_risk", 0), ("timing_minus_static", 0)):
            rows[setup, key] = [r["test"][key][k] - null for k in ("value", "lower_95", "upper_95")]
        for key, d in r["alarms"]["timed_minus_threshold"].items():
            rows[setup, key] = [d[k] for k in ("value", "lower_95", "upper_95")]
    p = dict(zip(rows, holm(interval_p(*zip(*rows.values())))))

    def ci(v, digits=2, sign=""):
        return f"{v['value']:{sign}.{digits}f} [{v['lower_95']:{sign}.{digits}f}, {v['upper_95']:{sign}.{digits}f}]"

    def show_p(setup, key):
        return "adjusted p " + ("<0.001" if p[setup, key] < 0.001 else f"{p[setup, key]:.2f}")

    auroc = ["| Test set | Patients | " + " | ".join(SCORES.values()) + " | Timing − control | Timing − current risk |",
             "|---|:---:|" + ":---:|" * 5]
    bands = ["| Test set | Hours compared with \"more than 12 h before\" | Timing model | Current risk score |", "|---|---|:---:|:---:|"]
    alarms = ["| Test set | Alarm | Caught on time | First alarm too early | False alarm | Utility |", "|---|---|:---:|:---:|:---:|:---:|"]
    for setup, name in SETUPS.items():
        t, a = out[setup]["test"], out[setup]["alarms"]
        auroc.append(f"| {name} | {t['patients']} | " + " | ".join(ci(t[k]) for k in SCORES)
                     + f" | {ci(t['timing_minus_static'], 3, '+')} | {ci(t['timing_minus_risk'], 3, '+')} |")
        bands += [f"| {name} | {band} | {ci(v['timing'])} | {ci(v['risk'])} |" for band, v in t["bands"].items()]
        for key, label in (("threshold", "Higher threshold"), ("timed", "Risk and timing score")):
            r = a[key]
            alarms.append(f"| {name} | {label} | {r['timely_%']:.1f}% | {r['too_early_%']:.1f}% | {r['false_alarm_%']:.1f}% | {r['utility']:.3f} |")
        d = a["timed_minus_threshold"]
        alarms.append(f"| {name} | Difference (points) | " + " | ".join(ci(d[k], 1, "+") for k in ("timely_%", "too_early_%", "false_alarm_%")) + " | |")
    home, new = out["internal"]["test"], out["external"]["test"]
    val = out["internal"]["validation"]["timing"]["value"]
    met = home["timing"]["value"] >= 0.60 and home["timing"]["lower_95"] > max(home["risk"]["value"], home["static"]["value"])
    # The sentences below must still be true if the numbers change
    assert met and home["timing"]["value"] < 0.605 and p["internal", "timing"] < 0.001 and p["external", "timing"] < 0.001
    assert all(p[s, k] > 0.05 for s in out for k in ("timing_minus_static", "timing_minus_risk"))
    assert all(r["alarms"]["timed_minus_threshold"]["too_early_%"]["value"] > 0 for r in out.values())

    lines = [
        "# 25. Do the Records Say How Close Sepsis Is?",
        "",
        "## Question",
        "",
        "Report 24 showed that the alarms mark sicker patients, not approaching sepsis. Would a model that predicts the time "
        "to onset do better? Before training one, a small trial: is there any timing signal in the records?",
        "",
        "## Method",
        "",
        "- **Only patients who will develop sepsis.** A small LightGBM model learned to tell the hours within 12 hours of onset "
        "from earlier ones. Being sicker in general does not help it, because everyone here becomes septic. It does not see "
        "the hours in the ICU or the measurement counts.",
        "- **Same-hour AUROC:** a near and a far hour are only compared if they are the same hour of the ICU stay, so counting "
        "hours cannot help. 0.5 is chance.",
        "- **Control:** the same model with only age, sex, type of ICU and time in hospital before the ICU. These do not change, "
        "so whatever it finds is about the kind of patient, not about time.",
        "- **Range:** first 48 ICU hours, before onset. Patients whose label is on from the first hour are left out. "
        f"{out['internal']['train_patients']:,} training patients (hospital A only: {out['external']['train_patients']:,}), "
        f"{len(SEEDS)} seeds averaged.",
        "- **Decided in advance** (commit `611e7b5`): the two main comparisons, and that a full time-to-onset model is worth "
        "training only if the AUROC on the internal test set is at least 0.60 and its interval lies above the values of the "
        "current risk score and the control.",
        f"- **Statistics:** patient-level bootstrap; Holm's correction over all {len(p)} comparisons here.",
        "",
        "![Same-hour AUROC of the timing model, the control and the current risk score](figures/timing_signal.png)",
        "",
        "## Results",
        "",
        *auroc,
        "",
        "### By distance to onset",
        "",
        *bands,
        "",
        "### An alarm that also needs a high timing score",
        "",
        "Both alarms were allowed to lose the same 5 points of \"caught on time\" on the validation patients, as in report 24.",
        "",
        *alarms,
        "",
        "## Findings",
        "",
        f"1. **There is a timing signal, but it is weak.** At the same ICU hour the timing model tells near from far with an "
        f"AUROC of {ci(home['timing'])} ({show_p('internal', 'timing')}). In a new hospital it is {ci(new['timing'])}.",
        f"2. **Part of it is not about time.** The control, which sees nothing that changes, reaches {ci(home['static'])}. The "
        f"timing model's lead over it is {ci(home['timing_minus_static'], 3, '+')} ({show_p('internal', 'timing_minus_static')}), "
        "so it may be chance.",
        f"3. **It does not improve the alarms.** Requiring a high timing score gave slightly more too-early first alarms than "
        f"simply raising the threshold ({ci(out['internal']['alarms']['timed_minus_threshold']['too_early_%'], 1, '+')} points, "
        f"{show_p('internal', 'too_early_%')}), not fewer. The new hospital shows the same.",
        f"4. **The criterion for a full model was met, but only just:** {home['timing']['value']:.3f} against the required 0.60, "
        f"and a lower limit of {home['timing']['lower_95']:.3f} against {home['static']['value']:.3f} for the control. We still "
        "do not recommend training it. The criterion turned out to be too lenient: it did not ask for a clear lead over the "
        "control, for the same level in a new hospital, or for better alarms, and none of these is the case.",
        f"5. **Validation looked better than the test** ({val:.2f} against {home['timing']['value']:.2f}). The training was "
        "stopped at the best validation score, which flatters it.",
        "",
        "**In practice:** with hourly vital signs and lab values from these two hospitals, \"this patient is at higher risk\" can "
        "be said much better than \"sepsis starts within 12 hours\". Better timing probably needs other information, such as "
        "treatments, cultures or nursing notes, rather than another model on the same columns.",
        "",
        "## Limits",
        "",
        "- One kind of model with one setting, on few patients. A sequence model or more patients might find more; the trial "
        "gives a lower limit of the signal, not its ceiling.",
        "- Onset times come from Sepsis-3 criteria applied afterwards. They depend on when a culture or antibiotic was ordered, "
        "so part of what looks like unpredictable timing may be noise in the label.",
        "- Only the first 48 ICU hours were judged. The alarm comparison uses complete records, where the timing score is applied "
        "outside the hours it was trained on.",
        "- The test patients have been used in earlier reports, though never for this question.",
        "",
    ]
    (REPORTS_DIR / "25_timing_signal.md").write_text(re.sub(r"(?<=[\[( ])-(?=\d)", "−", "\n".join(lines)), encoding="utf-8")
    figure(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true", help="train, look at validation patients, and stop")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the saved results")
    args = parser.parse_args()
    if args.report_only:
        return report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    cols = load_lgbm("lgbm_internal").feature_name()
    X = s41.matrix(cols)
    names = [c for c in cols if c != "ICULOS" and not c.endswith("_n")]
    meta = add_onset(pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL]))
    split = meta["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    in_a = meta["hospital"].astype(str).to_numpy() == "A"
    use, near = trial_rows(meta), (meta["dt"] >= -NEAR).to_numpy()
    sets = {"internal": (split == "train", split == "val", split == "test"),
            "external": (in_a & (split == "train"), in_a & (split == "val"), ~in_a)}
    chosen24 = json.loads(s44.RESULTS_JSON.read_text(encoding="utf-8"))
    out = {}

    def train(rows_tr, rows_va, features) -> list[lgb.Booster]:
        use_cols = [cols.index(c) for c in features]
        X_tr, X_va = (pd.DataFrame(np.asarray(X[r])[:, use_cols], columns=features) for r in (rows_tr, rows_va))
        models = []
        for seed in SEEDS:
            data = lgb.Dataset(X_tr, near[rows_tr])
            check = lgb.Dataset(X_va, near[rows_va], reference=data)
            models.append(lgb.train({**PARAMS, "seed": seed}, data, 1000, valid_sets=[check],
                                    callbacks=[lgb.early_stopping(100, verbose=False)]))
        return models

    def frame(rows, risk, timing_models, static_models) -> pd.DataFrame:
        """Scores for the given rows, computed in batches so that memory stays small."""
        parts = []
        for r in np.array_split(rows, max(1, len(rows) // 50_000)):
            block = np.asarray(X[r])
            parts.append(np.column_stack([m.predict(block[:, [cols.index(c) for c in m.feature_name()]])
                                          for m in timing_models + static_models]))
        p, k = np.vstack(parts), len(timing_models)
        return meta.iloc[rows].reset_index(drop=True).assign(
            risk=risk, timing=p[:, :k].mean(1), static=p[:, k:].mean(1),
            **{f"timing_s{s}": p[:, i] for i, s in enumerate(SEEDS)})

    for setup, (tr, va, te) in sets.items():
        a, b = np.flatnonzero(tr & use), np.flatnonzero(va & use)
        models, static = train(a, b, names), train(a, b, STATIC)
        gain = pd.Series(np.mean([m.feature_importance("gain") for m in models], axis=0), index=names)
        out[setup] = {"train_patients": int(meta["patient_id"][a].nunique()), "trees": [m.best_iteration for m in models],
                      "top_features": (gain / gain.sum()).nlargest(8).round(4).to_dict()}

        booster, rows = load_lgbm(f"lgbm_{setup}"), np.flatnonzero(va)
        val = frame(rows, np.concatenate([booster.predict(np.asarray(X[r])) for r in np.array_split(rows, 5)]), models, static)
        cuts = [float(c) for c in np.quantile(val.loc[trial_rows(val), "timing"], TIMING_QUANTILES)]
        chosen = chosen24[setup]["lgbm"]["chosen"]
        out[setup]["timed"] = choose_timed(val, cuts, chosen["target_timely_%"])
        out[setup]["validation"] = timing_results(val[trial_rows(val)])
        print(setup, out[setup]["train_patients"], "patients, trees", out[setup]["trees"])
        print("  validation", {k: v for k, v in out[setup]["validation"].items()})
        print("  timed", out[setup]["timed"], "| higher threshold", chosen["rules"]["threshold"]["validation"])
        if args.select_only:
            continue
        saved = pd.read_parquet(REPORTS_DIR / "results" / f"06_predictions_{setup}.parquet")
        test = frame(np.flatnonzero(te), saved["score_lgbm"].to_numpy(), models, static)
        assert (test["patient_id"].astype(str).to_numpy() == saved["patient_id"].astype(str).to_numpy()).all()
        out[setup]["test"] = timing_results(test[trial_rows(test)])
        out[setup]["alarms"] = alarm_results(test, out[setup]["timed"], chosen["rules"]["threshold"]["threshold"])
    if not args.select_only:
        RESULTS_JSON.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        report(out)


if __name__ == "__main__":
    main()
