"""İlk makine öğrenmesi modelleri: lojistik regresyon ve LightGBM.

İki değerlendirme düzeni (splits/patient_splits.csv):
  internal       -> train'de eğit, val'de erken durdurma + eşik seçimi, test'te raporla
  same_hospital  -> A/train'de eğit, A/val'de ayarla, A/test'te raporla
  external       -> A/train'de eğit, A/val'de ayarla, B hastanesinin tamamında raporla

Modeller:
  sirs           referans klinik kural (eğitim yok)
  logreg         lojistik regresyon (eksikler medyanla doldurulur, standartlaştırılır)
  lgbm           LightGBM, tüm özellikler
  lgbm_no_time   LightGBM, yatış süresini kodlayan özellikler olmadan (ICULOS, *_n)
                 -> model "uzun yatan hasta riskli" kısayoluna ne kadar yaslanıyor?

Çıktılar:
  models/*.txt, models/*.joblib        eğitilmiş modeller
  reports/results/04_metrics.json      tüm metrikler
  reports/results/04_importance.csv    LightGBM özellik önemleri (gain)

Çalıştırma:  python scripts/08_train_models.py   (~15-25 dk)
"""

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sepsisai.config import FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import best_threshold, evaluate

ID_COLS = ["patient_id", "hospital", "hour", LABEL]
RESULTS_DIR = REPORTS_DIR / "results"

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": SEED,
    "verbose": -1,
}


def setups(data: pd.DataFrame, splits: pd.DataFrame) -> dict:
    split = data["patient_id"].map(splits["split"])
    hosp = data["hospital"]
    a_train, a_val = (hosp == "A") & (split == "train"), (hosp == "A") & (split == "val")
    return {
        "internal": (split == "train", split == "val", split == "test"),
        # same_hospital ve external aynı A modelini kullanır; tek fark test edilen hastane.
        # Böylece "başka hastane" etkisi "daha az eğitim verisi" etkisinden ayrılır.
        "same_hospital": (a_train, a_val, (hosp == "A") & (split == "test")),
        "external": (a_train, a_val, hosp == "B"),
    }


def fit_lgbm(X_tr, y_tr, X_val, y_val) -> lgb.Booster:
    train_set = lgb.Dataset(X_tr, y_tr)
    val_set = lgb.Dataset(X_val, y_val, reference=train_set)
    return lgb.train(
        LGBM_PARAMS, train_set, num_boost_round=3000, valid_sets=[val_set],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(250)],
    )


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
        print(f"\n=== {setup}: train {tr.sum():,} / val {va.sum():,} / test {te.sum():,} saat ===")

        # Referans: SIRS kuralı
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
                # LightGBM'in C++ tarafı Türkçe karakterli yollara ("Masaüstü") yazamıyor;
                # modeli metne çevirip Python ile yazıyoruz. Okurken: lgb.Booster(model_str=...)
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
                  f"auprc={metrics['auprc']:.3f} ({minutes:.1f} dk)")

            # Panel ve SHAP için test tahminlerini sakla
            if name == "lgbm":
                out = data.loc[te, ["patient_id", "hour", LABEL]].assign(score=test_df["score"], threshold=th)
                out.to_parquet(RESULTS_DIR / f"04_predictions_{setup}.parquet", index=False)

    (RESULTS_DIR / "04_metrics.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    pd.concat(importances, axis=1).to_csv(RESULTS_DIR / "04_importance.csv")
    print(f"\nSonuçlar: {RESULTS_DIR}")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
