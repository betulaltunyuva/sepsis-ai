"""First machine learning models: logistic regression and LightGBM.

Evaluation setups (splits/patient_splits.csv):
  internal       -> train on train, early stopping + threshold on val, report on test
  same_hospital  -> train on A/train, tune on A/val, report on A/test
  external       -> train on A/train, tune on A/val, report on all of hospital B

Models:
  sirs           reference clinical rule (no training)
  logreg         logistic regression (missing values filled with the median, standardized)
  lgbm           LightGBM, all features
  lgbm_no_time   LightGBM without the features that encode length of stay (ICULOS, *_n)
                 -> how much does the model lean on the "long stay = risky" shortcut?

Outputs:
  models/*.txt, models/*.joblib        trained models
  reports/results/04_metrics.json      all metrics
  reports/results/04_importance.csv    LightGBM feature importances (gain)

Run:  python scripts/08_train_models.py   (~15-25 min)
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sepsisai.config import FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import best_threshold, evaluate
from sepsisai.modeling import fit_lgbm

ID_COLS = ["patient_id", "hospital", "hour", LABEL]
RESULTS_DIR = REPORTS_DIR / "results"


def setups(data: pd.DataFrame, splits: pd.DataFrame) -> dict:
    split = data["patient_id"].map(splits["split"])
    hosp = data["hospital"]
    a_train, a_val = (hosp == "A") & (split == "train"), (hosp == "A") & (split == "val")
    return {
        "internal": (split == "train", split == "val", split == "test"),
        # same_hospital and external use the same A model; only the test hospital differs.
        # This separates the "other hospital" effect from the "less training data" effect.
        "same_hospital": (a_train, a_val, (hosp == "A") & (split == "test")),
        "external": (a_train, a_val, hosp == "B"),
    }


def fit_logreg(X_tr, y_tr):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=500),
    )
    return model.fit(X_tr, y_tr)


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_parquet(FEATURES_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    features = [c for c in data.columns if c not in ID_COLS]
    no_time = [c for c in features if c != "ICULOS" and not c.endswith("_n")]
    feature_sets = {"lgbm": features, "lgbm_no_time": no_time, "logreg": features}

    results, importances = [], []
    for setup, (tr, va, te) in setups(data, splits).items():
        y_tr, y_va = data.loc[tr, LABEL], data.loc[va, LABEL]
        val_df = data.loc[va, ["patient_id", LABEL]].copy()
        test_df = data.loc[te, ["patient_id", LABEL]].copy()
        print(f"\n=== {setup}: train {tr.sum():,} / val {va.sum():,} / test {te.sum():,} hours ===")

        # Reference: the SIRS rule
        val_df["score"], test_df["score"] = data.loc[va, "sirs"], data.loc[te, "sirs"]
        th, _ = best_threshold(val_df, "score", thresholds=[1, 2, 3, 4])
        results.append({"setup": setup, "model": "sirs", "threshold": th, **evaluate(test_df, "score", th)})

        for name, cols in feature_sets.items():
            start = time.time()
            if name == "logreg":
                model = fit_logreg(data.loc[tr, cols], y_tr)
                predict = lambda X, m=model: m.predict_proba(X)[:, 1]  # noqa: E731
                joblib.dump(model, MODELS_DIR / f"{name}_{setup}.joblib")
                n_trees = None
            else:
                model = fit_lgbm(data.loc[tr, cols], y_tr, data.loc[va, cols], y_va)
                predict = lambda X, m=model: m.predict(X, num_iteration=m.best_iteration)  # noqa: E731
                # LightGBM's C++ side cannot write to paths with non-ASCII characters;
                # the model is turned into text and written from Python. To read: lgb.Booster(model_str=...)
                text = model.model_to_string(num_iteration=model.best_iteration)
                (MODELS_DIR / f"{name}_{setup}.txt").write_text(text, encoding="utf-8")
                n_trees = model.best_iteration
                imp = pd.Series(model.feature_importance("gain", iteration=model.best_iteration), index=cols)
                importances.append(imp.rename(f"{name}_{setup}"))

            val_df["score"] = predict(data.loc[va, cols])
            test_df["score"] = predict(data.loc[te, cols])
            th, val_u = best_threshold(val_df, "score")
            metrics = evaluate(test_df, "score", th)
            minutes = (time.time() - start) / 60
            results.append({"setup": setup, "model": name, "threshold": th, "val_utility": val_u,
                            "n_trees": n_trees, "train_minutes": minutes, **metrics})
            print(f"{name:14s} utility={metrics['utility']:.3f} auroc={metrics['auroc']:.3f} "
                  f"auprc={metrics['auprc']:.3f} ({minutes:.1f} min)")

            # Keep the test predictions for the dashboard and SHAP
            if name == "lgbm":
                out = data.loc[te, ["patient_id", "hour", LABEL]].assign(score=test_df["score"], threshold=th)
                out.to_parquet(RESULTS_DIR / f"04_predictions_{setup}.parquet", index=False)

    (RESULTS_DIR / "04_metrics.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    pd.concat(importances, axis=1).to_csv(RESULTS_DIR / "04_importance.csv")
    print(f"\nResults: {RESULTS_DIR}")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
