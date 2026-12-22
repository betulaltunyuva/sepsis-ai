"""Decision-curve analysis: is acting on the model's risk more useful than acting on everyone, on no one, or on SIRS?

Net benefit at a risk threshold p_t counts true positives and charges each false positive p_t / (1 - p_t) of a true
one: the exchange rate a clinician accepts by choosing that threshold (Vickers & Elkin 2006). Here every patient-hour
is a decision, as in the challenge: "Is this hour within the label window (6 hours before sepsis onset onward)?".
Only each patient's first 48 hours are used, so the record-length shortcut cannot act (stage 9).

Strategies: LightGBM's predicted probability (main model), alarm on every hour, on no hour, and SIRS >= 2 (a fixed
rule, so its net benefit only changes through the exchange rate). Internal test set and the unseen hospital B (model
trained on A). 95% intervals for the model's advantage come from patient-level bootstrap resamples.

Output: reports/18_decision_curve.md, reports/figures/decision_curve.png, reports/results/18_decision_curve.json
Run:  python scripts/38_decision_curve.py   (after step 08; about 1 minute)
"""

import importlib.util
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import DATASET_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SEED

RESULTS_DIR = REPORTS_DIR / "results"
HORIZON = 48
THRESHOLDS = np.round(np.arange(0.005, 0.2001, 0.0025), 4)
KEY_THRESHOLDS = [0.01, 0.02, 0.05, 0.10]
BOOTSTRAP = 200
SETUPS = {"internal": "Internal test", "external": "Hospital B (trained on A)"}


def sirs_scores() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("baselines", REPORTS_DIR.parent / "scripts/05_baselines.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    d = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hour"] + b.RULE_COLS)
    return b.add_rule_scores(d)[["patient_id", "hour", "sirs"]]


def load(setup: str, sirs: pd.DataFrame) -> pd.DataFrame:
    d = pd.read_parquet(RESULTS_DIR / f"04_predictions_{setup}.parquet")
    d = d.sort_values(["patient_id", "hour"], kind="stable")
    d = d[d.groupby("patient_id", sort=False).cumcount() < HORIZON]
    return d.merge(sirs, on=["patient_id", "hour"], how="left")


def per_patient_counts(d: pd.DataFrame) -> dict:
    """True and false positives per patient for every threshold (model) and for SIRS >= 2, plus hours and positives."""
    codes, _ = pd.factorize(d["patient_id"], sort=False)
    y = d[LABEL].to_numpy().astype(bool)
    s = d["score"].to_numpy()
    n_pat = codes.max() + 1
    tp = np.empty((n_pat, len(THRESHOLDS)))
    fp = np.empty_like(tp)
    for j, t in enumerate(THRESHOLDS):
        a = s >= t
        tp[:, j] = np.bincount(codes, weights=a & y, minlength=n_pat)
        fp[:, j] = np.bincount(codes, weights=a & ~y, minlength=n_pat)
    rule = d["sirs"].fillna(0).to_numpy() >= 2
    return {"tp": tp, "fp": fp, "hours": np.bincount(codes, minlength=n_pat).astype(float),
            "pos": np.bincount(codes, weights=y, minlength=n_pat),
            "rule_tp": np.bincount(codes, weights=rule & y, minlength=n_pat),
            "rule_fp": np.bincount(codes, weights=rule & ~y, minlength=n_pat)}


def curves(c: dict, w: np.ndarray | None = None) -> dict:
    """Net benefit per threshold; `w` = how often each patient was drawn (bootstrap)."""
    w = np.ones(len(c["hours"])) if w is None else w
    n = w @ c["hours"]
    odds = THRESHOLDS / (1 - THRESHOLDS)
    prev = (w @ c["pos"]) / n
    return {"model": (w @ c["tp"]) / n - (w @ c["fp"]) / n * odds,
            "all": prev - (1 - prev) * odds,
            "none": np.zeros(len(THRESHOLDS)),
            "sirs": (w @ c["rule_tp"]) / n - (w @ c["rule_fp"]) / n * odds,
            "prevalence": prev}


def main() -> None:
    sirs = sirs_scores()
    rng = np.random.default_rng(SEED)
    out, nb = {}, {}
    for setup in SETUPS:
        c = per_patient_counts(load(setup, sirs))
        nb[setup] = curves(c)
        best_default = np.maximum(nb[setup]["all"], 0)
        boot = []
        for _ in range(BOOTSTRAP):
            w = np.bincount(rng.integers(0, len(c["hours"]), len(c["hours"])), minlength=len(c["hours"]))
            b = curves(c, w)
            boot.append(np.vstack([b["model"] - np.maximum(b["all"], 0), b["model"] - b["sirs"]]))
        boot = np.array(boot)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        useful = THRESHOLDS[lo[0] > 0]
        out[setup] = {
            "patients": int(len(c["hours"])), "hours": int(c["hours"].sum()),
            "prevalence_%": round(100 * nb[setup]["prevalence"], 2),
            "model_beats_defaults_ci_above_zero": [float(useful.min()), float(useful.max())] if len(useful) else None,
            "sirs_positive_up_to": float(THRESHOLDS[nb[setup]["sirs"] > 0].max()) if (nb[setup]["sirs"] > 0).any() else None,
            "at": {f"{t:.2f}": {
                "model": round(float(nb[setup]["model"][i]), 5),
                "treat_all": round(float(nb[setup]["all"][i]), 5),
                "sirs": round(float(nb[setup]["sirs"][i]), 5),
                "model_minus_best_default": [round(float(x), 5) for x in
                                             (nb[setup]["model"][i] - best_default[i], lo[0, i], hi[0, i])],
                "model_minus_sirs": [round(float(x), 5) for x in
                                     (nb[setup]["model"][i] - nb[setup]["sirs"][i], lo[1, i], hi[1, i])],
                "net_true_positives_per_1000_hours": round(1000 * float(nb[setup]["model"][i]), 2),
            } for t in KEY_THRESHOLDS for i in [int(np.argmin(np.abs(THRESHOLDS - t)))]},
        }
        print(setup, json.dumps(out[setup]["at"], indent=None)[:400], out[setup]["model_beats_defaults_ci_above_zero"])
    (RESULTS_DIR / "18_decision_curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figure(nb)
    report(out)


def figure(nb: dict) -> None:
    surface, ink, muted = "#fcfcfb", "#2b2b2b", "#8a8a85"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=surface)
    for ax, (setup, title) in zip(axes, SETUPS.items()):
        x = 100 * THRESHOLDS
        r = nb[setup]
        ax.set_facecolor(surface)
        ax.plot(x, 1000 * r["model"], color="#2a78d6", lw=2.4, label="LightGBM")
        ax.plot(x, 1000 * r["sirs"], color="#eb6834", lw=1.8, label="SIRS ≥ 2")
        ax.plot(x, 1000 * r["all"], color=muted, lw=1.2, ls="--", label="Alarm every hour")
        ax.axhline(0, color=ink, lw=0.9, label="No alarms")
        top = 1000 * r["model"].max() * 1.1
        ax.set_ylim(-0.35 * top, top)
        ax.set_xlim(x.min(), 10)
        ax.set_title(f"{title}: first {HORIZON} hours", loc="left", fontsize=11, color=ink)
        ax.set_xlabel("risk threshold (%)   ·   5% = one true alarm is worth 19 false ones", color=muted)
        ax.set_ylabel("net benefit (true alarm-hours per 1,000 hours)", color=muted)
        ax.grid(axis="y", color="#e6e6e3")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "decision_curve.png", dpi=150, facecolor=surface)
    plt.close(fig)


def report(out: dict) -> None:
    def row(setup, t):
        a = out[setup]["at"][f"{t:.2f}"]
        m, lo, hi = a["model_minus_best_default"]
        s, slo, shi = a["model_minus_sirs"]
        return (f"| {SETUPS[setup]} | {100 * t:g}% | {1000 * a['model']:.2f} | {1000 * a['treat_all']:.2f} | "
                f"{1000 * a['sirs']:.2f} | {1000 * m:+.2f} ({1000 * lo:+.2f} to {1000 * hi:+.2f}) | "
                f"{1000 * s:+.2f} ({1000 * slo:+.2f} to {1000 * shi:+.2f}) |")

    i, e = out["internal"], out["external"]
    ri, re_ = i["model_beats_defaults_ci_above_zero"], e["model_beats_defaults_ci_above_zero"]
    def rng_text(r):
        return "no threshold" if r is None else f"{100 * r[0]:g}–{100 * r[1]:g}%"

    lines = [
        "# 18. Decision-Curve Analysis",
        "",
        "## Question",
        "",
        "Discrimination and utility say how well the model ranks and times alarms. A clinician asks something else: "
        "*at the level of false alarms I am willing to accept, is acting on this model better than checking every "
        "patient, checking none, or using SIRS?* Decision curves answer this [Vickers & Elkin 2006].",
        "",
        "## Method",
        "",
        "- **Net benefit** at risk threshold *p*<sub>t</sub> = true positives / N − false positives / N × "
        "*p*<sub>t</sub> / (1 − *p*<sub>t</sub>). Choosing *p*<sub>t</sub> = 5% means one true alarm is worth 19 "
        "false ones. Shown per 1,000 patient-hours: the number of correctly flagged hours, net of the false alarms "
        "weighted by that exchange rate.",
        "- **Decisions are hourly**, as in the challenge: is this hour in the label window (from 6 hours before "
        "sepsis onset)? Only each patient's **first 48 hours** are used, so the record-length shortcut cannot "
        "inflate the result.",
        f"- **Strategies:** LightGBM's predicted probability, alarm on every hour, no alarms, and SIRS ≥ 2. "
        f"{BOOTSTRAP} patient-level bootstrap resamples give 95% intervals for the model's advantage.",
        f"- **Data:** internal test set ({i['patients']:,} patients, {i['hours']:,} hours, {i['prevalence_%']}% "
        f"positive) and hospital B with the hospital-A model ({e['patients']:,} patients, {e['hours']:,} hours, "
        f"{e['prevalence_%']}% positive).",
        "",
        "## Results",
        "",
        "![](figures/decision_curve.png)",
        "",
        "Net benefit per 1,000 patient-hours (95% CI of the differences):",
        "",
        "| Test set | Threshold | LightGBM | Alarm every hour | SIRS ≥ 2 | LightGBM − best of all/none | LightGBM − SIRS |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|",
        *[row(s, t) for s in SETUPS for t in KEY_THRESHOLDS],
        "",
        "## Findings",
        "",
        f"1. **On the same hospitals the model is useful across the relevant range.** Its net benefit is above both "
        f"default strategies (alarm on every hour, no alarms), with the 95% interval above zero, for thresholds "
        f"{rng_text(ri)}.",
        f"2. **On the unseen hospital the advantage shrinks** (interval above zero for {rng_text(re_)}), in line "
        "with the weak transfer found in stages 4 and 9 and the underestimated risk found in stage 12: when the "
        "model's probabilities are too low, a given threshold raises fewer alarms than intended.",
        f"3. **SIRS ≥ 2 is useful only if false alarms are almost free.** Its net benefit is positive only up to a "
        f"threshold of {100 * i['sirs_positive_up_to']:g}% internally and {100 * e['sirs_positive_up_to']:g}% on "
        "hospital B, and falls steeply below zero beyond that: it flags many hours for the benefit it brings. The "
        "model beats SIRS at every threshold from 2% on in both test sets; at 1% on hospital B the two are not "
        "distinguishable.",
        f"4. **Net benefit per hour is small in absolute terms** because positive hours are rare ({i['prevalence_%']}% "
        f"and {e['prevalence_%']}% of the first 48 hours); the comparison between strategies, not the absolute value, "
        "is what matters.",
        "",
        "## Limits",
        "",
        "- Hourly decisions treat each hour of one patient as a separate decision; the bootstrap resamples patients, "
        "which accounts for that dependence in the intervals.",
        "- Net benefit assumes the predicted probabilities are calibrated. They are internally, but not on "
        "hospital B (stage 12), where local recalibration would shift the curve.",
        "- Thresholds above about 20% are not shown: the model rarely predicts such risks in the first 48 hours.",
        "",
        "## Reference",
        "",
        "- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. "
        "*Medical Decision Making*. 2006;26(6):565–574.",
        "",
    ]
    (REPORTS_DIR / "18_decision_curve.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
