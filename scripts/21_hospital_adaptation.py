"""Hastaneye uyarlama: A'da eğitilen model, B'nin az miktarda verisiyle ne kadar iyileşir?

B hastanesinin 20.000 hastası ikiye ayrılır (sepsis oranı korunarak):
  uyarlama havuzu (10.000)   uyarlama örnekleri buradan çekilir
  B test seti      (10.000)  hiçbir uyarlama adımında kullanılmaz
Bölme splits/hospital_b_adaptation.csv dosyasına yazılır.

Havuzdan N hasta çekilir (N = 250, 500, 1.000, 2.500, 5.000, 10.000; küçük N'ler şansa bağlı olduğu için
her N 5 kez farklı hastalarla tekrarlanır). Stratejiler:
  no_adapt    A modeli, A'nın doğrulama setinde seçilen eşik (bugünkü durum)
  threshold   A modeli; eşik B örneğinin tamamında yeniden seçilir (model değişmez)
  finetune    A modeline B örneğinin %70'iyle 100 yeni ağaç eklenir (öğrenme oranı 0,02); eşik kalan %30'da
  b_only      sadece B örneğinin %70'iyle sıfırdan model; eşik kalan %30'da
  sirs        SIRS kuralı; eşik B örneğinin tamamında seçilir

Başlangıç modeli: 10. aşamanın "ilk 48 sa ile eğitim" LightGBM'i (models/lgbm_h48_external.txt).
Tüm eğitim, eşik seçimi ve değerlendirme her hastanın ilk 48 saatinde yapılır (kısayol çalışamaz).
N = 1.000 ve 10.000'de (ilk tekrar) stratejiler hasta bazlı eşleştirilmiş bootstrap ile karşılaştırılır.

Çıktı: reports/results/11_adaptation.json, splits/hospital_b_adaptation.csv
Çalıştırma:  python scripts/21_hospital_adaptation.py   (~10 dk)
"""

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, ROOT, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import LGBM_PARAMS, load_lgbm
from sepsisai.stats import bootstrap_utility, compare, summarize

RESULTS_DIR = REPORTS_DIR / "results"
B_SPLIT_CSV = ROOT / "splits" / "hospital_b_adaptation.csv"
HORIZON = 48
SAMPLE_SIZES = [250, 500, 1000, 2500, 5000, 10000]
REPEATS = 5
TUNE_SHARE = 0.3
FINETUNE_ROUNDS, FINETUNE_LR = 100, 0.02
B_ONLY_ROUNDS = 200
BOOTSTRAP_AT = [1000, 10000]
STRATEGIES = ["no_adapt", "threshold", "finetune", "b_only", "sirs"]
PAIRS = [("threshold", "no_adapt"), ("finetune", "no_adapt"), ("b_only", "no_adapt"),
         ("finetune", "threshold"), ("b_only", "finetune"), ("finetune", "sirs"), ("threshold", "sirs")]


def split_b(patients: pd.DataFrame) -> pd.DataFrame:
    """B hastalarını uyarlama havuzu ve test seti olarak ikiye böler (bir kez; sonuç Git'te saklanır)."""
    if B_SPLIT_CSV.exists():
        return pd.read_csv(B_SPLIT_CSV, index_col="patient_id")
    pool, _ = train_test_split(patients.index, test_size=0.5, stratify=patients["sepsis"], random_state=SEED)
    out = pd.DataFrame({"role": "test"}, index=patients.index)
    out.loc[pool, "role"] = "pool"
    out.index.name = "patient_id"
    out.to_csv(B_SPLIT_CSV)
    return out


def frame(data: pd.DataFrame, ids) -> pd.DataFrame:
    return data[data["patient_id"].isin(ids)].reset_index(drop=True)


def tuned_threshold(df: pd.DataFrame, score: np.ndarray, thresholds=None) -> float:
    if df[LABEL].sum() == 0:  # örnekte hiç sepsis saati yoksa eşik seçilemez
        return float(np.quantile(score, 0.95))
    th, _ = best_threshold(df[["patient_id", LABEL]].assign(s=score), "s", thresholds=thresholds)
    return th


def main() -> None:
    start = time.time()
    base = load_lgbm("lgbm_h48_external")
    cols = base.feature_name()
    data = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL] + cols)
    data = data[data["hour"] < HORIZON].reset_index(drop=True)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]

    b = data[data["hospital"].astype(str) == "B"]
    # Bölme, hastanın tüm kaydındaki sepsis durumuna göre tabakalanır
    full_b = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", LABEL]).query("hospital == 'B'")
    roles = split_b(full_b.groupby("patient_id")[LABEL].max().rename("sepsis").to_frame())
    pool_ids = roles.index[roles["role"] == "pool"].to_numpy()
    test = frame(b, roles.index[roles["role"] == "test"])
    scorer = UtilityScorer(test)
    X_test, y_test = test[cols], test[LABEL].to_numpy()
    print(f"B: {len(roles):,} hasta; havuz {len(pool_ids):,}, test {test['patient_id'].nunique():,} "
          f"(ilk {HORIZON} sa: {len(test):,} saat)", flush=True)

    # Uyarlama yok: A'nın doğrulama setinde seçilen eşik
    a_val = data[(data["hospital"].astype(str) == "A") & (data["patient_id"].map(splits) == "val")]
    a_val = a_val.reset_index(drop=True)
    th_a = tuned_threshold(a_val, base.predict(a_val[cols]))
    base_test = base.predict(X_test)
    sirs_test = test["sirs"].to_numpy()

    rows, intervals, comparisons = [], [], []
    for n in SAMPLE_SIZES:
        for rep in range(REPEATS):
            rng = np.random.default_rng(SEED + 1000 * rep + n)
            ids = rng.choice(pool_ids, size=min(n, len(pool_ids)), replace=False)
            sample = frame(b, ids)
            tune_ids = rng.choice(ids, size=max(1, int(TUNE_SHARE * len(ids))), replace=False)
            tr, tu = sample[~sample["patient_id"].isin(tune_ids)], sample[sample["patient_id"].isin(tune_ids)]
            tr, tu = tr.reset_index(drop=True), tu.reset_index(drop=True)

            scores, preds = {}, {}
            scores["no_adapt"] = base_test
            preds["no_adapt"] = base_test >= th_a
            scores["threshold"] = base_test
            preds["threshold"] = base_test >= tuned_threshold(sample, base.predict(sample[cols]))

            ft = lgb.train({**LGBM_PARAMS, "learning_rate": FINETUNE_LR, "seed": SEED},
                           lgb.Dataset(tr[cols], tr[LABEL]), num_boost_round=FINETUNE_ROUNDS, init_model=base)
            scores["finetune"] = ft.predict(X_test)
            preds["finetune"] = scores["finetune"] >= tuned_threshold(tu, ft.predict(tu[cols]))

            bo = lgb.train({**LGBM_PARAMS, "seed": SEED}, lgb.Dataset(tr[cols], tr[LABEL]),
                           num_boost_round=B_ONLY_ROUNDS)
            scores["b_only"] = bo.predict(X_test)
            preds["b_only"] = scores["b_only"] >= tuned_threshold(tu, bo.predict(tu[cols]))

            scores["sirs"] = sirs_test
            preds["sirs"] = sirs_test >= tuned_threshold(sample, sample["sirs"].to_numpy(), thresholds=[1, 2, 3, 4])

            for s in STRATEGIES:
                rows.append({"n": n, "repeat": rep, "strategy": s, "utility": scorer(preds[s]),
                             "auroc": roc_auc_score(y_test, scores[s]),
                             "septic_in_sample": int(sample.groupby("patient_id")[LABEL].max().sum())})
            if rep == 0 and n in BOOTSTRAP_AT:
                boot = bootstrap_utility(scorer, preds)
                summ = summarize(boot, {s: scorer(p) for s, p in preds.items()})
                intervals += [{"n": n, "strategy": s, **r} for s, r in summ.to_dict("index").items()]
                comparisons += [{"n": n, "a": a, "b": b_, **compare(boot, a, b_)} for a, b_ in PAIRS]
            last = rows[-len(STRATEGIES):]
            print(f"N={n:5d} tekrar {rep}: " + "  ".join(f"{r['strategy']}={r['utility']:.3f}" for r in last)
                  + f"  (örnekte {last[0]['septic_in_sample']} sepsis hastası)", flush=True)

    out = {"rows": rows, "intervals": intervals, "comparisons": comparisons, "sample_sizes": SAMPLE_SIZES,
           "repeats": REPEATS, "horizon": HORIZON, "threshold_A": th_a,
           "test_patients": int(test["patient_id"].nunique()),
           "test_septic_patients": int(test.groupby("patient_id")[LABEL].max().sum())}
    (RESULTS_DIR / "11_adaptation.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {RESULTS_DIR / '11_adaptation.json'}")


if __name__ == "__main__":
    main()
