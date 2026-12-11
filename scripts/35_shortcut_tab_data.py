"""Data for the dashboard's "Record-length shortcut" tab (a few kilobytes, used in both dashboard modes).

  curve     for every ICU hour h: how many patients are still recorded after h hours, and the share of them who
            are septic (all 40,336 patients)
  horizons  normalized utility of each model when only each patient's first H hours are evaluated
            (from scripts/17 and, for the challenge winner, scripts/33: mean of 3 seeds)

Output: demo/shortcut.json
Run:  python scripts/35_shortcut_tab_data.py   (after steps 17 and 33)
"""

import json

import pandas as pd

from sepsisai.config import DATASET_PARQUET, LABEL, REPORTS_DIR
from sepsisai.dashboard import DEMO_DIR

RESULTS_DIR = REPORTS_DIR / "results"
MAX_HOUR = 150
MIN_PATIENTS = 100       # later hours have too few patients for a stable share


def main() -> None:
    raw = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hour", LABEL])
    g = raw.groupby("patient_id")
    stays = pd.DataFrame({"hours": g.size(), "septic": g[LABEL].max() == 1})
    curve = []
    for h in range(MAX_HOUR + 1):
        still = stays[stays["hours"] > h]
        if len(still) < MIN_PATIENTS:
            break
        curve.append({"hour": h, "patients": int(len(still)), "septic_%": round(100 * still["septic"].mean(), 2)})

    r09 = json.loads((RESULTS_DIR / "09_truncation.json").read_text(encoding="utf-8"))
    horizons = [{k: x[k] for k in ["setup", "model", "horizon"]} | {"utility": round(x["utility"], 4)}
                for x in r09["horizons"]]
    r15 = pd.DataFrame(json.loads((RESULTS_DIR / "15_challenge_winner.json").read_text(encoding="utf-8"))["rows"])
    winner = (r15[(r15["model"] == "winner") & r15["test"].isin(["internal", "external"])]
              .groupby(["test", "horizon"])["utility"].mean().round(4).reset_index())
    horizons += [{"setup": x["test"], "model": "winner", "horizon": x["horizon"], "utility": x["utility"]}
                 for x in winner.to_dict("records")]

    out = {"overall_septic_%": round(100 * stays["septic"].mean(), 2), "patients": int(len(stays)),
           "curve": curve, "horizons": horizons}
    path = DEMO_DIR / "shortcut.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{path}: {len(curve)} hours, {len(horizons)} model scores, {path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
