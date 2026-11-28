"""Kısayola dayanamayan eğitim: kayıt uzunluğu kısayolunu öğrenemeyen modeller başka hastaneye daha iyi taşınır mı?

Dört LightGBM sürümü (hepsi 3 tohumla, iki düzende):
  lgbm               194 özellik, tam kayıtlarla eğitim (mevcut model)
  lgbm_no_time       zaman özellikleri yok (ICULOS, *_n), tam kayıtlarla eğitim (mevcut model)
  lgbm_h48           194 özellik, sadece her hastanın ilk 48 saatiyle eğitim
  lgbm_h48_no_time   zaman özellikleri yok, sadece ilk 48 saatle eğitim

Ufukla eğitilen modeller, kayıtta neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmez.
Erken durdurma da doğrulama setinin ilk 48 saatinde yapılır.

Değerlendirme (bkz. 17_truncation_robust.py): her hastanın ilk H saati (24/36/48/60 sa ve tam kayıt), eşik
doğrulama setinin aynı ufkunda seçilir. 48 saatte tohum 42 modelleri hasta bazlı eşleştirilmiş bootstrap ile
karşılaştırılır. SHAP ile modellerin zaman özelliklerine ne kadar yaslandığı ölçülür.

Düzenler: internal (train → test), external (A/train → A/test ve B)
Çıktı: reports/results/10_shortcut_free.json, models/lgbm_h48*_{internal,external}.txt (tohum 42)
Çalıştırma:  python scripts/19_shortcut_free_training.py   (~15 dk)
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import fit_lgbm, load_lgbm, shap_values
from sepsisai.stats import bootstrap_utility, compare, summarize

RESULTS_DIR = REPORTS_DIR / "results"
SEEDS = [SEED, 7, 123]
TRAIN_HORIZON = 48
EVAL_HORIZONS = [24, 36, 48, 60, None]
MAIN_HORIZON = 48
ID_COLS = ["patient_id", "hospital", "hour", LABEL]
VARIANTS = {  # ad: (zaman özellikleri var mı, eğitim ufku)
    "lgbm": (True, None),
    "lgbm_no_time": (False, None),
    "lgbm_h48": (True, TRAIN_HORIZON),
    "lgbm_h48_no_time": (False, TRAIN_HORIZON),
}
PAIRS = [("lgbm_h48", "lgbm"), ("lgbm_h48_no_time", "lgbm"), ("lgbm_no_time", "lgbm"),
         ("lgbm_h48_no_time", "lgbm_no_time"), ("lgbm_h48_no_time", "lgbm_h48"), ("lgbm_h48_no_time", "sirs")]


def is_time_feature(c: str) -> bool:
    return c == "ICULOS" or c.endswith("_n")


def horizon_label(h) -> str:
    return "tam kayıt" if h is None else f"ilk {h} sa"


def within(df: pd.DataFrame, h) -> np.ndarray:
    return np.ones(len(df), bool) if h is None else (df["hour"] < h).to_numpy()


def main() -> None:
    start = time.time()
    data = pd.read_parquet(FEATURES_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    split = data["patient_id"].map(splits["split"]).to_numpy()
    hosp = data["hospital"].astype(str).to_numpy()
    all_cols = [c for c in data.columns if c not in ID_COLS]
    cols = {True: all_cols, False: [c for c in all_cols if not is_time_feature(c)]}

    a_tr, a_va = (hosp == "A") & (split == "train"), (hosp == "A") & (split == "val")
    setups = {
        "internal": (split == "train", split == "val", {"internal": split == "test"}),
        "external": (a_tr, a_va, {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"}),
    }

    rows, intervals, comparisons, shap_rows = [], [], [], []
    for setup, (tr, va, tests) in setups.items():
        frames = {k: data.loc[m, ["patient_id", "hour", LABEL]].reset_index(drop=True)
                  for k, m in {"va": va, **tests}.items()}
        sirs = {k: data.loc[m, "sirs"].to_numpy() for k, m in {"va": va, **tests}.items()}
        preds42 = {test: {} for test in tests}

        for variant, (with_time, train_h) in VARIANTS.items():
            c = cols[with_time]
            tr_m = tr & (data["hour"].to_numpy() < train_h) if train_h else tr
            va_m = va & (data["hour"].to_numpy() < train_h) if train_h else va
            for seed in SEEDS:
                t0 = time.time()
                if seed == SEED and train_h is None:  # 4. haftanın modelleri
                    booster = load_lgbm(f"{variant}_{setup}")
                else:
                    booster = fit_lgbm(data.loc[tr_m, c], data.loc[tr_m, LABEL], data.loc[va_m, c],
                                       data.loc[va_m, LABEL], seed=seed, log_every=0)
                    if seed == SEED:
                        text = booster.model_to_string(num_iteration=booster.best_iteration)
                        (MODELS_DIR / f"{variant}_{setup}.txt").write_text(text, encoding="utf-8")
                it = booster.best_iteration if booster.best_iteration > 0 else None
                s = {k: booster.predict(data.loc[m, c], num_iteration=it) for k, m in {"va": va, **tests}.items()}

                for h in EVAL_HORIZONS:
                    mv = within(frames["va"], h)
                    th, _ = best_threshold(frames["va"][mv].reset_index(drop=True).assign(s=s["va"][mv]), "s")
                    for test in tests:
                        mt = within(frames[test], h)
                        t = frames[test][mt].reset_index(drop=True)
                        pred = s[test][mt] >= th
                        rows.append({"setup": setup, "test": test, "variant": variant, "seed": seed,
                                     "horizon": horizon_label(h), "utility": UtilityScorer(t)(pred),
                                     "auroc": roc_auc_score(t[LABEL], s[test][mt])})
                        if seed == SEED and h == MAIN_HORIZON:
                            preds42[test][variant] = pred

                if seed == SEED and setup == "internal":  # zamana ne kadar yaslanıyor?
                    m48 = within(frames["internal"], MAIN_HORIZON)
                    X = data.loc[tests["internal"], c].reset_index(drop=True)[m48]
                    sv, _ = shap_values(booster, X.sample(30_000, random_state=SEED))
                    share = sv.abs().mean() / sv.abs().mean().sum()
                    shap_rows.append({"variant": variant,
                                      "time_share_%": 100 * share[[x for x in share.index if is_time_feature(x)]].sum(),
                                      "top5": share.sort_values(ascending=False).head(5).index.tolist()})
                last = [r for r in rows if r["setup"] == setup and r["variant"] == variant and r["seed"] == seed
                        and r["horizon"] == "ilk 48 sa"]
                print(f"{setup:9s} {variant:17s} tohum {seed:3d}: "
                      + "  ".join(f"{r['test']}@48={r['utility']:.3f}" for r in last)
                      + f"  ({time.time() - t0:.0f} sn)", flush=True)

        # 48 saatte SIRS referansı ve eşleştirilmiş bootstrap (tohum 42)
        mv = within(frames["va"], MAIN_HORIZON)
        th, _ = best_threshold(frames["va"][mv].reset_index(drop=True).assign(s=sirs["va"][mv]), "s",
                               thresholds=[1, 2, 3, 4])
        for test in tests:
            mt = within(frames[test], MAIN_HORIZON)
            t = frames[test][mt].reset_index(drop=True)
            preds42[test]["sirs"] = sirs[test][mt] >= th
            scorer = UtilityScorer(t)
            boot = bootstrap_utility(scorer, preds42[test])
            summ = summarize(boot, {k: scorer(p) for k, p in preds42[test].items()})
            intervals += [{"test": test, "variant": k, **r} for k, r in summ.to_dict("index").items()]
            comparisons += [{"test": test, "a": a, "b": b, **compare(boot, a, b)} for a, b in PAIRS]
            print(f"bootstrap {test} tamam", flush=True)

    out = {"rows": rows, "intervals_h48": intervals, "comparisons_h48": comparisons, "shap": shap_rows,
           "seeds": SEEDS, "train_horizon": TRAIN_HORIZON}
    (RESULTS_DIR / "10_shortcut_free.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {RESULTS_DIR / '10_shortcut_free.json'}")


if __name__ == "__main__":
    main()
