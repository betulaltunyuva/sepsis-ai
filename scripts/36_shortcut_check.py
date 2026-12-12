"""Runs the record-length shortcut check (sepsisai.shortcut_check) on PhysioNet/CinC 2019 and writes its report.

The check is meant for any hourly clinical dataset; here it is run on the data where the shortcut was found, to show
what it reports: both hospitals together and apart, and the same records cut to each patient's first 48 hours
(the evaluation horizon used from stage 9 on).

Output: reports/16_shortcut_check.md, reports/figures/shortcut_check.png, reports/results/16_shortcut_check.json
Run:  python scripts/36_shortcut_check.py   (after step 02; about 15 seconds)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sepsisai.config import DATASET_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR
from sepsisai.shortcut_check import (ENRICHMENT_FLAG, SAFE_ENRICHMENT, TAIL_FLAG, TIME_AUROC_FLAG, check,
                                     figure)

RESULTS_DIR = REPORTS_DIR / "results"
HORIZON = 48


def main() -> None:
    d = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hospital", "hour", LABEL])
    views = {
        "Both hospitals": d,
        "Hospital A": d[d["hospital"] == "A"],
        "Hospital B": d[d["hospital"] == "B"],
        f"Both hospitals, first {HORIZON} h only": d[d["hour"] < HORIZON],
    }
    results = {name: check(x, id_col="patient_id", label_col=LABEL, time_col="hour", name=name)
               for name, x in views.items()}
    (RESULTS_DIR / "16_shortcut_check.json").write_text(
        json.dumps([r.summary() for r in results.values()], indent=1), encoding="utf-8")

    surface = "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor=surface)
    for ax, name in zip(axes, ["Both hospitals", f"Both hospitals, first {HORIZON} h only"]):
        figure(results[name], None, ax=ax)
    fig.tight_layout(w_pad=4)
    fig.savefig(FIGURES_DIR / "shortcut_check.png", dpi=150, facecolor=surface)
    plt.close(fig)

    def cell(r, k):
        return {"verdict": f"**{r.verdict}** ({len(r.flags)}/3)",
                "auroc": f"{r.time_auroc:.2f}",
                "enrich": f"{r.max_enrichment:.1f}× (step {r.max_enrichment_step})",
                "tail": f"{r.tail_median:.0f} / {r.tail_p90:.0f}",
                "stay": f"{r.stay_positive:.0f} / {r.stay_negative:.0f}",
                "horizon": "none needed" if r.suggested_horizon is None else f"first {r.suggested_horizon} h"}[k]

    rows = {"Verdict (flags)": "verdict", "Time-only AUROC": "auroc",
            "Largest enrichment among those still recorded": "enrich",
            "Hours recorded after the first positive label (median / 90th pct.)": "tail",
            "Median hours recorded (septic / non-septic)": "stay", "Suggested evaluation horizon": "horizon"}
    table = pd.DataFrame({name: [cell(r, k) for k in rows.values()] for name, r in results.items()},
                         index=list(rows)).to_markdown()
    a, h = results["Both hospitals"], results[f"Both hospitals, first {HORIZON} h only"]
    curve = a.curve.set_index("step")

    lines = [
        "# 16. A Reusable Check for the Record-Length Shortcut",
        "",
        "## Question",
        "",
        "Stages 9–15 found that on PhysioNet/CinC 2019 much of the full-record score comes from how long a patient "
        "has been recorded: septic patients' records end shortly after onset, so still being in the data reveals "
        "the outcome. The challenge winner relies on it too. **Can this shortcut be found automatically, in any hourly "
        "dataset, before a model is trained?**",
        "",
        "## The check",
        "",
        "`sepsisai.shortcut_check` takes one row per patient per time step with a 0/1 label and needs no model. It "
        "measures:",
        "",
        "| Measure | Meaning | Flag when |",
        "|---|---|---|",
        "| Time-only AUROC | How well the time step alone separates positive from negative rows (each row scored "
        "with its time step's label rate) | ≥ " + f"{TIME_AUROC_FLAG} |",
        "| Enrichment | Share of positives among patients still recorded at step t, divided by the overall share | "
        f"≥ {ENRICHMENT_FLAG:g}× at any step |",
        "| Tail | Steps recorded after a positive patient's first positive label | 90th percentile ≤ "
        f"{TAIL_FLAG} |",
        "",
        "Two or more flags give the verdict **likely**, one **possible**, none **not detected**. The suggested "
        "evaluation horizon is the first step at which positives among those still recorded exceed "
        f"{SAFE_ENRICHMENT:g}× the overall share. The tests check that a synthetic dataset with the pattern is flagged on all "
        "three measures and a synthetic clean one on none (`tests/test_shortcut_check.py`).",
        "",
        "Usage on any dataset (CSV or Parquet):",
        "",
        "```bash",
        "python -m sepsisai.shortcut_check records.parquet --id patient_id --time hour --label SepsisLabel --out out/",
        "```",
        "",
        "## Results on PhysioNet/CinC 2019",
        "",
        "![](figures/shortcut_check.png)",
        "",
        table,
        "",
        "## Findings",
        "",
        f"1. **The check finds the shortcut on both hospitals, on all three measures.** Time alone separates the labels "
        f"with AUROC {a.time_auroc:.2f}; among patients still recorded at hour 60, "
        f"{curve.loc[60, 'positive_%']:.0f}% are septic against {a.positive_rate:.1f}% overall; 90% of septic records "
        f"stop within {a.tail_p90:.0f} hours of the first positive label (the label starts 6 hours before onset, so "
        "this is about 3 hours after onset). Hospital A and B look the same.",
        f"2. **The usual sanity check would miss it.** Median stay is almost the same for septic and non-septic "
        f"patients ({a.stay_positive:.0f} and {a.stay_negative:.0f} hours). The shortcut is not in the average length but "
        "in when records stop relative to the event, which is what the tail and enrichment measure.",
        f"3. **The suggested horizon matches the one chosen by hand.** The check suggests evaluating the first "
        f"{a.suggested_horizon} hours; stage 9 chose 48 hours by looking at the data.",
        f"4. **Cutting the records to the first 48 hours removes most of the shortcut but not all.** Time-only AUROC "
        f"falls from {a.time_auroc:.2f} to {h.time_auroc:.2f} and enrichment from {a.max_enrichment:.1f}× to "
        f"{h.max_enrichment:.1f}×; the tail flag stays, because septic records still stop soon after onset. The "
        f"verdict drops from {a.verdict} to {h.verdict}.",
        "",
        "## Limits",
        "",
        "- The thresholds are rules of thumb set on one dataset and synthetic data; they mark what to look at, not a "
        "proof that a model uses the shortcut (stages 9–10 test that directly).",
        "- Time is counted from each patient's first row; a dataset whose records start at different points of the "
        "stay needs a common time origin first.",
        "- The time-only AUROC is computed in-sample, so it is an upper bound for a model that sees only time.",
        "",
    ]
    (REPORTS_DIR / "16_shortcut_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[lines.index("## Findings"):]))


if __name__ == "__main__":
    main()
