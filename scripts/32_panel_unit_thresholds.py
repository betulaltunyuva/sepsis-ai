"""Per-ICU-unit alarm thresholds for the dashboard: thresholds that give every unit the same false-alarm rate.

The rule that worked best in stage 14 is computed for the dashboard's two models (lgbm, lgbm_no_time) and two alarm
rules (raw score, 3-hour average):
  1. On the selection data, find the single threshold that maximizes utility; the false-alarm rate of non-septic
     patients at that threshold becomes the target.
  2. In each unit (medical ICU, surgical ICU, unit not recorded), choose the threshold whose false-alarm rate is
     closest to the target (sepsisai.subgroups.equal_alarm_thresholds).

Selection data:
  internal   internal validation set (separate from the internal test set shown in the dashboard)
  external   hospital B's adaptation pool (10,000 patients; split of stage 11). The rule only works with local data
             (stage 14); the dashboard shows all 20,000 B patients, so these patients are in the list too.

The false-alarm rates of both threshold rules by unit, on the test set shown in the dashboard, are written as well.

Output: reports/results/14_panel_unit_thresholds.json
Run:  python scripts/32_panel_unit_thresholds.py   (~1 min; after steps 13 and 21)
"""

import json
import time

import numpy as np
import pandas as pd

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL, REPORTS_DIR, ROOT, SPLITS_CSV
from sepsisai.dashboard import (UNITS, apply_policy, overview_metrics, patient_summary, patient_units,
                                row_thresholds, threshold_for)
from sepsisai.metrics import UtilityScorer, alarm_rates, best_threshold
from sepsisai.modeling import load_lgbm
from sepsisai.subgroups import equal_alarm_thresholds

RESULTS_DIR = REPORTS_DIR / "results"
B_SPLIT_CSV = ROOT / "splits" / "hospital_b_adaptation.csv"
MODELS = ["lgbm", "lgbm_no_time"]
POLICIES = ["raw", "avg3"]


def main() -> None:
    start = time.time()
    data = pd.read_parquet(FEATURES_PARQUET)
    split = data["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"])
    role = data["patient_id"].map(pd.read_csv(B_SPLIT_CSV, index_col="patient_id")["role"])
    units = patient_units(pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "Unit1", "Unit2"]))
    policies = pd.DataFrame(json.loads((RESULTS_DIR / "06_alarm_policies.json").read_text(encoding="utf-8")))
    selection = {"internal": (split == "val").to_numpy(), "external": (role == "pool").to_numpy()}

    rows, check = [], []
    for setup, mask in selection.items():
        sel = data.loc[mask, ["patient_id", "hour", LABEL]].reset_index(drop=True)
        groups = sel["patient_id"].map(units).to_numpy()
        test = pd.read_parquet(RESULTS_DIR / f"06_predictions_{setup}.parquet")
        for model in MODELS:
            booster = load_lgbm(f"{model}_{setup}")
            sel[f"score_{model}"] = booster.predict(data.loc[mask, booster.feature_name()])
            for policy in POLICIES:
                score = apply_policy(sel, model, policy, 0.0)["score"].to_numpy()
                grid = np.unique(np.quantile(score, np.linspace(0.50, 0.999, 200)))
                th, _ = best_threshold(sel.assign(s=score), "s", thresholds=grid)
                target = alarm_rates(UtilityScorer(sel), score >= th)["false_alarm_%"]
                ths = equal_alarm_thresholds(sel, score, groups, grid, target=target)
                rows += [{"setup": setup, "model": model, "policy": policy, "unit": u, "threshold": ths[u],
                          "target_false_alarm_%": target, "selection_patients": int(sel["patient_id"].nunique())}
                         for u in UNITS]

                # Both rules on the dashboard's test set
                for rule, t in {"single": threshold_for(policies, setup, model, policy),
                                "unit": row_thresholds(test, units, ths)}.items():
                    m = overview_metrics(patient_summary(apply_policy(test, model, policy, t)), units)
                    check.append({"setup": setup, "model": model, "policy": policy, "rule": rule,
                                  **{k: v for k, v in m.items() if k != "false_alarm_by_unit"},
                                  **{f"false_alarm_{u}": v for u, v in m["false_alarm_by_unit"].items()}})
                c = check[-2:]
                print(f"{setup:8s} {model:12s} {policy}: false alarms % (medical/surgical/not recorded) "
                      + "  ->  ".join("/".join(f"{100 * r[f'false_alarm_{u}']:.0f}" for u in UNITS) for r in c),
                      flush=True)

    out = {"thresholds": rows, "test_check": check}
    path = RESULTS_DIR / "14_panel_unit_thresholds.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Done ({(time.time() - start) / 60:.1f} min): {path}")


if __name__ == "__main__":
    main()
