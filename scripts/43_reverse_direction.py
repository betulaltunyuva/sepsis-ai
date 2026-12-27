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

import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.modeling import load_lgbm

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


def report(out: dict) -> None:
    """Written after the results."""


if __name__ == "__main__":
    main()
