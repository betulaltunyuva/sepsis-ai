"""Ünite bilgisi olmadan eğitim: "ünite kayıtlı değil" bir kayıt alışkanlığı sinyali mi?

12. aşama, B hastanesinde dahili yoğun bakım (MICU) hastalarının utility'sinin ünitesi kayıtlı olmayan hastalardan
belirgin şekilde düşük olduğunu, AUROC aynıyken farkın yanlış alarmlardan geldiğini gösterdi. Ünite alanları
(Unit1 = dahili, Unit2 = cerrahi) modelin girdisi ve A hastanesindeki hastaların ~%47'sinde hiç kayıtlı değil.
Bu aşama iki LightGBM'i karşılaştırır:
  lgbm           194 özellik (mevcut model)
  lgbm_no_unit   aynı model, Unit1 ve Unit2 olmadan (192 özellik)

Her ikisi 3 tohumla (42, 7, 123), iki düzende (iç test; A'da eğit → A test ve B). Ölçümler: tam kayıt ve ilk
48 saatte utility ve AUROC; ünite gruplarında utility, yanlış alarm, zamanında yakalama ve E/O. Tohum 42 modelleri
hasta bazlı eşleştirilmiş bootstrap ile karşılaştırılır; ünite grupları arasındaki fark her model için bağımsız
bootstrap'lerin farkıyla test edilir.

Çıktı: reports/results/13_no_unit.json, models/lgbm_no_unit_{internal,external}.txt (tohum 42)
       (rapor: scripts/29_report_no_unit.py)
Çalıştırma:  python scripts/28_no_unit_features.py   (~10 dk)
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import fit_lgbm, load_lgbm
from sepsisai.stats import bootstrap_utility, compare, summarize
from sepsisai.subgroups import UNIT_COLS, patient_table

RESULTS_DIR = REPORTS_DIR / "results"
SEEDS = [SEED, 7, 123]
HORIZON = 48
VARIANTS = ["lgbm", "lgbm_no_unit"]
UNITS = ["micu", "sicu", "unknown"]
N_BOOT = 1000


def within(df: pd.DataFrame, h) -> np.ndarray:
    return np.ones(len(df), bool) if h is None else (df["hour"] < h).to_numpy()


def unit_rows(frame: pd.DataFrame, score: np.ndarray, alarm: np.ndarray, unit: pd.Series) -> list[dict]:
    """Ünite gruplarında tam kayıt utility'si, alarm yükü ve ilk 48 saatte E/O."""
    out = []
    u = frame["patient_id"].map(unit).to_numpy()
    for g in UNITS:
        m = u == g
        f = frame[m].reset_index(drop=True)
        a, s = alarm[m], score[m]
        al = alarm_summary(f.assign(_a=a), "_a")
        m48 = within(f, HORIZON)
        out.append({"unit": g, "utility": UtilityScorer(f)(a), "false_alarm_%": al["yanlis_alarm_hasta_%"],
                    "timely_%": al["zamaninda_yakalanan_%"], "e_o48": float(s[m48].mean() / f.loc[m48, LABEL].mean()),
                    "auroc48": float(roc_auc_score(f.loc[m48, LABEL], s[m48]))})
    return out


def main() -> None:
    start = time.time()
    data = pd.read_parquet(FEATURES_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    split = data["patient_id"].map(splits).to_numpy()
    hosp = data["hospital"].astype(str).to_numpy()
    unit = patient_table(data)["unit"]
    all_cols = load_lgbm("lgbm_internal").feature_name()
    cols = {"lgbm": all_cols, "lgbm_no_unit": [c for c in all_cols if c not in UNIT_COLS]}

    setups = {
        "internal": (split == "train", split == "val", {"internal": split == "test"}),
        "external": ((hosp == "A") & (split == "train"), (hosp == "A") & (split == "val"),
                     {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"}),
    }
    rows, unit_results, intervals, comparisons, unit_ci, unit_gaps = [], [], [], [], [], []
    for setup, (tr, va, tests) in setups.items():
        frames = {k: data.loc[m, ["patient_id", "hour", LABEL]].reset_index(drop=True)
                  for k, m in {"va": va, **tests}.items()}
        preds42 = {test: {} for test in tests}
        for variant in VARIANTS:
            c = cols[variant]
            for seed in SEEDS:
                t0 = time.time()
                if variant == "lgbm" and seed == SEED:  # 4. aşamanın modeli
                    booster = load_lgbm(f"lgbm_{setup}")
                else:
                    booster = fit_lgbm(data.loc[tr, c], data.loc[tr, LABEL], data.loc[va, c], data.loc[va, LABEL],
                                       seed=seed, log_every=0)
                    if seed == SEED:
                        text = booster.model_to_string(num_iteration=booster.best_iteration)
                        (MODELS_DIR / f"{variant}_{setup}.txt").write_text(text, encoding="utf-8")
                it = booster.best_iteration if booster.best_iteration > 0 else None
                s = {k: booster.predict(data.loc[m, c], num_iteration=it) for k, m in {"va": va, **tests}.items()}

                th_full, _ = best_threshold(frames["va"].assign(s=s["va"]), "s")
                mv = within(frames["va"], HORIZON)
                th48, _ = best_threshold(frames["va"][mv].reset_index(drop=True).assign(s=s["va"][mv]), "s")
                for test in tests:
                    f, sc = frames[test], s[test]
                    mt = within(f, HORIZON)
                    f48 = f[mt].reset_index(drop=True)
                    alarm = sc >= th_full
                    rows.append({"setup": setup, "test": test, "variant": variant, "seed": seed,
                                 "utility_full": UtilityScorer(f)(alarm), "utility_48": UtilityScorer(f48)(sc[mt] >= th48),
                                 "auroc_full": float(roc_auc_score(f[LABEL], sc)),
                                 "auroc_48": float(roc_auc_score(f48[LABEL], sc[mt]))})
                    unit_results += [{"test": test, "variant": variant, "seed": seed, **r}
                                     for r in unit_rows(f, sc, alarm, unit)]
                    if seed == SEED:
                        preds42[test][variant] = alarm
                last = [r for r in rows if r["setup"] == setup and r["variant"] == variant and r["seed"] == seed]
                print(f"{setup:9s} {variant:13s} tohum {seed:3d}: "
                      + "  ".join(f"{r['test']}: tam={r['utility_full']:.3f} 48sa={r['utility_48']:.3f}" for r in last)
                      + f"  ({time.time() - t0:.0f} sn)", flush=True)

        # Tohum 42: genel utility için eşleştirilmiş bootstrap; ünite gruplarında her modelin güven aralığı
        for test in tests:
            f = frames[test]
            scorer = UtilityScorer(f)
            boot = bootstrap_utility(scorer, preds42[test], n_boot=N_BOOT)
            summ = summarize(boot, {k: scorer(p) for k, p in preds42[test].items()})
            intervals += [{"test": test, "variant": k, **r} for k, r in summ.to_dict("index").items()]
            comparisons.append({"test": test, "a": "lgbm_no_unit", "b": "lgbm", **compare(boot, "lgbm_no_unit", "lgbm")})

            u = f["patient_id"].map(unit).to_numpy()
            group_boot = {}
            for gi, g in enumerate(UNITS):
                m = u == g
                gs = UtilityScorer(f[m].reset_index(drop=True))
                gp = {k: p[m] for k, p in preds42[test].items()}
                gb = bootstrap_utility(gs, gp, n_boot=N_BOOT, seed=SEED + 17 * gi)
                group_boot[g] = gb
                gsum = summarize(gb, {k: gs(p) for k, p in gp.items()})
                unit_ci += [{"test": test, "unit": g, "variant": k, **r} for k, r in gsum.to_dict("index").items()]
                unit_ci.append({"test": test, "unit": g, "variant": "diff",
                                **compare(gb, "lgbm_no_unit", "lgbm")})
            for variant in VARIANTS:  # en kötü ve en iyi ünite arasındaki fark (bağımsız gruplar)
                point = {g: UtilityScorer(f[u == g].reset_index(drop=True))(preds42[test][variant][u == g])
                         for g in UNITS}
                best, worst = max(point, key=point.get), min(point, key=point.get)
                d = group_boot[best][variant] - group_boot[worst][variant]
                unit_gaps.append({"test": test, "variant": variant, "best": best, "worst": worst,
                                  "diff": point[best] - point[worst], "lo": float(d.quantile(0.025)),
                                  "hi": float(d.quantile(0.975))})
            print(f"bootstrap {test} tamam", flush=True)

    out = {"rows": rows, "units": unit_results, "intervals": intervals, "comparisons": comparisons,
           "unit_intervals": unit_ci, "unit_gaps": unit_gaps, "seeds": SEEDS, "horizon": HORIZON, "n_boot": N_BOOT,
           "n_features": {k: len(v) for k, v in cols.items()}}
    path = RESULTS_DIR / "13_no_unit.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {path}")


if __name__ == "__main__":
    main()
