"""Kalibrasyon ve alt grup analizi: modelin verdiği risk doğru mu, ve model herkes için aynı iyi mi?

1) Kalibrasyon (saat bazında; her hastanın ilk 48 saati ve tam kayıt):
   iki LightGBM (tam kayıtla eğitilen ana model ve kısayola dayanamayan "ilk 48 sa ile eğitim" modeli),
   üç test seti (iç test; A'da eğit → A test ve B). Ölçüler: E/O, calibration-in-the-large, eğim, Brier, ECE
   ve güvenilirlik eğrisi (bkz. src/sepsisai/calibration.py). E/O, CITL ve eğim için hasta bazlı bootstrap
   %95 güven aralığı.

2) B'de yeniden kalibrasyon (11. aşamanın devamı): A'nın "ilk 48 sa" modeli, B'den N hastayla (11. aşamayla
   aynı örnekler) Platt ya da izotonik yöntemle yeniden kalibre edilir; alarm eşiği A'da seçilen olasılık
   eşiği olarak AYNEN taşınır. Soru: eşik B'ye taşınmıyordu; sebep kalibrasyon mu, ve düzeltince eşik
   taşınabilir mi? Karşılaştırma: uyarlama yok, eşiği B örneğinde yeniden seçmek (11. aşamanın "sadece eşik"i).
   Değerlendirme B test setinde (splits/hospital_b_adaptation.csv), ilk 48 saatte.

3) Alt gruplar: ana model (LightGBM, tam kayıt, doğrulama setinde seçilen eşik) iç testte ve B'de;
   yaş grubu, cinsiyet, yoğun bakım tipi (dahili/cerrahi/bilinmiyor) ve iç testte hastane. Her grupta:
   utility (tam kayıt) ve AUROC (ilk 48 sa; kısayoldan etkilenmez) %95 güven aralığıyla, zamanında yakalama,
   yanlış alarm, E/O ve medyan kalış süresi (kısayol yüzünden uzun kalış utility'yi şişirebilir).
   Her özellik için en iyi ve en kötü grup arasındaki fark, bağımsız bootstrap'lerin farkıyla test edilir.

Çıktı: reports/results/12_calibration_subgroups.json (rapor ve grafikler: scripts/27_report_calibration.py)
Çalıştırma:  python scripts/26_calibration_subgroups.py   (~10 dk)
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.calibration import CALIBRATORS, bootstrap_calibration, calibration_stats, reliability_curve
from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, ROOT, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import load_lgbm
from sepsisai.stats import bootstrap_utility

RESULTS_DIR = REPORTS_DIR / "results"
B_SPLIT_CSV = ROOT / "splits" / "hospital_b_adaptation.csv"
HORIZON = 48
WINDOWS = {"48": HORIZON, "full": None}
MODELS = ["lgbm", "lgbm_h48"]
N_BOOT_CAL = 200          # kalibrasyon ölçüleri (her çekilişte iki lojistik uydurma)
N_BOOT_UTIL = 1000        # utility (hızlı)
N_BOOT_AUROC = 200
N_BINS = 20
RECAL_SIZES = [250, 1000, 5000]
RECAL_REPEATS = 5         # 21. aşamayla aynı tohumlar -> aynı B örnekleri
RECAL_CURVE_N = 1000      # grafikteki "önce/sonra" eğrisi için örnek büyüklüğü
AGE_BINS, AGE_LABELS = [0, 45, 65, 80, 200], ["<45", "45-64", "65-79", "80+"]


def within(df: pd.DataFrame, h) -> np.ndarray:
    return np.ones(len(df), bool) if h is None else (df["hour"] < h).to_numpy()


def patient_table(data: pd.DataFrame) -> pd.DataFrame:
    """Hasta başına demografi ve gruplar (ilk dolu değer)."""
    p = data.groupby("patient_id", sort=False).agg(
        hospital=("hospital", "first"), age=("Age", "first"), gender=("Gender", "first"),
        unit1=("Unit1", "first"), unit2=("Unit2", "first"), sepsis=(LABEL, "max"), stay=("hour", "size"))
    p["hospital"] = p["hospital"].astype(str)
    p["age_group"] = pd.cut(p["age"], AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    p["sex"] = np.where(p["gender"] == 1, "male", "female")      # PhysioNet: 0 = kadın, 1 = erkek
    p["unit"] = np.select([p["unit1"] == 1, p["unit2"] == 1], ["micu", "sicu"], "unknown")
    return p


def ci(values: pd.Series) -> tuple[float, float]:
    return float(values.quantile(0.025)), float(values.quantile(0.975))


def bootstrap_auroc(y, s, codes, n_boot=N_BOOT_AUROC, seed=SEED) -> np.ndarray:
    """Hasta bazlı bootstrap AUROC: çekilme sayıları saat ağırlığı olarak verilir."""
    n = codes.max() + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        out.append(roc_auc_score(y, s, sample_weight=w))
    return np.array(out)


# ---------------------------------------------------------------- 1) kalibrasyon

def calibration_part(data, scores, tests) -> tuple[list, list]:
    stats_rows, curve_rows = [], []
    for test, mask in tests.items():
        frame = data.loc[mask, ["patient_id", "hour", LABEL]].reset_index(drop=True)
        for model in MODELS:
            p_all = scores[(test, model)]
            for wname, h in WINDOWS.items():
                m = within(frame, h)
                y, p = frame.loc[m, LABEL].to_numpy(float), p_all[m]
                codes = pd.factorize(frame.loc[m, "patient_id"])[0]
                s = calibration_stats(y, p, n_bins=N_BINS)
                boot = bootstrap_calibration(y, p, codes, n_boot=N_BOOT_CAL)
                row = {"test": test, "model": model, "window": wname, "hours": int(m.sum()),
                       "patients": int(codes.max() + 1), **s,
                       "auroc": float(roc_auc_score(y, p))}
                for k in ["e_o", "citl", "slope"]:
                    row[f"{k}_lo"], row[f"{k}_hi"] = ci(boot[k])
                stats_rows.append(row)
                curve = reliability_curve(y, p, n_bins=N_BINS)
                curve_rows += [{"test": test, "model": model, "window": wname, **r} for r in curve.to_dict("records")]
                print(f"kalibrasyon {test:13s} {model:9s} {wname:4s}: E/O={s['e_o']:.2f} "
                      f"CITL={s['citl']:+.2f} eğim={s['slope']:.2f} ECE={s['ece']:.4f}", flush=True)
    return stats_rows, curve_rows


# ---------------------------------------------------------------- 2) B'de yeniden kalibrasyon

def recalibration_part(data, splits) -> dict:
    base = load_lgbm("lgbm_h48_external")
    cols = base.feature_name()
    d48 = data[data["hour"] < HORIZON]
    hosp = d48["hospital"].astype(str)
    roles = pd.read_csv(B_SPLIT_CSV, index_col="patient_id")["role"]
    pool_ids = roles.index[roles == "pool"].to_numpy()

    b = d48[hosp == "B"]
    b_scores = pd.Series(base.predict(b[cols]), index=b.index)
    test = b[b["patient_id"].map(roles) == "test"].reset_index(drop=True)
    p_test = b_scores[b["patient_id"].map(roles) == "test"].to_numpy()
    y_test = test[LABEL].to_numpy(float)
    scorer = UtilityScorer(test)

    a_val = d48[(hosp == "A") & (d48["patient_id"].map(splits) == "val")].reset_index(drop=True)
    p_a_val = base.predict(a_val[cols])
    th_a, _ = best_threshold(a_val[["patient_id", LABEL]].assign(s=p_a_val), "s")
    a_val_cal = calibration_stats(a_val[LABEL].to_numpy(float), p_a_val, n_bins=N_BINS)

    def evaluate(prob, alarms) -> dict:
        s = calibration_stats(y_test, prob, n_bins=N_BINS)
        al = alarm_summary(test.assign(_a=alarms), "_a")
        return {**{k: s[k] for k in ["e_o", "citl", "slope", "brier", "ece"]}, "utility": scorer(alarms),
                "timely_%": al["zamaninda_yakalanan_%"], "false_alarm_%": al["yanlis_alarm_hasta_%"],
                "alarm_hours_per_day": al["alarm_saati_gunluk"]}

    rows = [{"n": 0, "repeat": 0, "method": "none", **evaluate(p_test, p_test >= th_a)}]
    curves = [{"method": "none", **r} for r in reliability_curve(y_test, p_test, n_bins=N_BINS).to_dict("records")]
    for n in RECAL_SIZES:
        for rep in range(RECAL_REPEATS):
            rng = np.random.default_rng(SEED + 1000 * rep + n)  # 21. aşamadaki örneklerin aynısı
            ids = rng.choice(pool_ids, size=min(n, len(pool_ids)), replace=False)
            in_sample = b["patient_id"].isin(ids).to_numpy()
            sample = b[in_sample].reset_index(drop=True)
            p_sample, y_sample = b_scores[in_sample].to_numpy(), sample[LABEL].to_numpy(float)

            if y_sample.sum() == 0:  # örnekte hiç sepsis saati yoksa
                th_b = float(np.quantile(p_sample, 0.95))
            else:
                th_b, _ = best_threshold(sample[["patient_id", LABEL]].assign(s=p_sample), "s")
            rows.append({"n": n, "repeat": rep, "method": "threshold", **evaluate(p_test, p_test >= th_b)})
            for method, cls in CALIBRATORS.items():
                cal = cls().fit(p_sample, y_sample)
                prob = cal.transform(p_test)
                rows.append({"n": n, "repeat": rep, "method": method, **evaluate(prob, prob >= th_a)})
                if n == RECAL_CURVE_N and rep == 0:
                    curves += [{"method": method, **r}
                               for r in reliability_curve(y_test, prob, n_bins=N_BINS).to_dict("records")]
            last = rows[-3:]
            print(f"yeniden kalibrasyon N={n:5d} tekrar {rep}: "
                  + "  ".join(f"{r['method']}: u={r['utility']:.3f} E/O={r['e_o']:.2f}" for r in last), flush=True)
    return {"rows": rows, "curves": curves, "threshold_A": float(th_a), "a_val_calibration": a_val_cal,
            "sizes": RECAL_SIZES, "repeats": RECAL_REPEATS, "curve_n": RECAL_CURVE_N,
            "test_patients": int(test["patient_id"].nunique())}


# ---------------------------------------------------------------- 3) alt gruplar

def subgroup_part(data, scores, thresholds, tests, patients) -> tuple[list, list]:
    attributes = {"internal": ["age_group", "sex", "unit", "hospital"], "external": ["age_group", "sex", "unit"]}
    rows, gaps = [], []
    for test, attrs in attributes.items():
        frame = data.loc[tests[test], ["patient_id", "hour", LABEL]].reset_index(drop=True)
        frame["score"] = scores[(test, "lgbm")]
        frame["alarm"] = frame["score"] >= thresholds[test]
        info = patients.loc[frame["patient_id"].unique()]
        for attr in attrs:
            boots_u, boots_a = {}, {}
            for gi, (group, pids) in enumerate(info.groupby(attr).groups.items()):
                g = frame[frame["patient_id"].isin(pids)].reset_index(drop=True)
                scorer = UtilityScorer(g)
                seed = SEED + 17 * gi
                bu = bootstrap_utility(scorer, {"u": g["alarm"].to_numpy()}, n_boot=N_BOOT_UTIL, seed=seed)["u"]
                g48 = g[g["hour"] < HORIZON].reset_index(drop=True)
                y48, s48 = g48[LABEL].to_numpy(), g48["score"].to_numpy()
                ba = bootstrap_auroc(y48, s48, pd.factorize(g48["patient_id"])[0], seed=seed)
                boots_u[group], boots_a[group] = bu.to_numpy(), ba
                al = alarm_summary(g, "alarm")
                gp = info.loc[pids]
                row = {"test": test, "attribute": attr, "group": str(group), "patients": len(gp),
                       "septic": int(gp["sepsis"].sum()), "sepsis_%": 100 * gp["sepsis"].mean(),
                       "median_stay": float(gp["stay"].median()),
                       "utility": scorer(g["alarm"].to_numpy()), "utility_lo": ci(bu)[0], "utility_hi": ci(bu)[1],
                       "auroc48": float(roc_auc_score(y48, s48)),
                       "auroc48_lo": float(np.quantile(ba, 0.025)), "auroc48_hi": float(np.quantile(ba, 0.975)),
                       "timely_%": al["zamaninda_yakalanan_%"], "false_alarm_%": al["yanlis_alarm_hasta_%"],
                       "e_o48": float(s48.mean() / y48.mean())}
                rows.append(row)
                print(f"alt grup {test:8s} {attr:9s} {str(group):8s}: n={row['patients']:5d} "
                      f"u={row['utility']:.3f} [{row['utility_lo']:.3f}, {row['utility_hi']:.3f}] "
                      f"AUROC48={row['auroc48']:.3f} E/O48={row['e_o48']:.2f}", flush=True)
            for metric, boots in [("utility", boots_u), ("auroc48", boots_a)]:
                point = {r["group"]: r[metric] for r in rows if r["test"] == test and r["attribute"] == attr}
                best, worst = max(point, key=point.get), min(point, key=point.get)
                diff = boots[best] - boots[worst]  # gruplar ayrı hastalar: bağımsız çekilişlerin farkı
                gaps.append({"test": test, "attribute": attr, "metric": metric, "best": best, "worst": worst,
                             "diff": point[best] - point[worst], "lo": float(np.quantile(diff, 0.025)),
                             "hi": float(np.quantile(diff, 0.975))})
    return rows, gaps


def main() -> None:
    start = time.time()
    data = pd.read_parquet(FEATURES_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    split = data["patient_id"].map(splits).to_numpy()
    hosp = data["hospital"].astype(str).to_numpy()
    patients = patient_table(data)

    setups = {  # düzen: (doğrulama maskesi, {test: maske})
        "internal": (split == "val", {"internal": split == "test"}),
        "external": ((hosp == "A") & (split == "val"),
                     {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"}),
    }
    scores, thresholds, tests = {}, {}, {}
    for setup, (va, tmasks) in setups.items():
        tests.update(tmasks)
        for model in MODELS:
            booster = load_lgbm(f"{model}_{setup}")
            cols = booster.feature_name()
            for test, m in tmasks.items():
                scores[(test, model)] = booster.predict(data.loc[m, cols])
            if model == "lgbm":  # ana modelin çalışma eşiği: doğrulama setinin tam kaydında (4. aşama)
                va_frame = data.loc[va, ["patient_id", LABEL]].reset_index(drop=True)
                th, _ = best_threshold(va_frame.assign(s=booster.predict(data.loc[va, cols])), "s")
                for test in tmasks:
                    thresholds[test] = float(th)
        print(f"{setup}: skorlar hazır ({time.time() - start:.0f} sn)", flush=True)

    calibration, curves = calibration_part(data, scores, tests)
    recal = recalibration_part(data, splits)
    subgroups, gaps = subgroup_part(data, scores, thresholds, tests, patients)

    out = {"calibration": calibration, "reliability": curves, "recalibration": recal,
           "subgroups": subgroups, "subgroup_gaps": gaps, "thresholds": thresholds, "horizon": HORIZON,
           "n_boot": {"calibration": N_BOOT_CAL, "utility": N_BOOT_UTIL, "auroc": N_BOOT_AUROC}, "n_bins": N_BINS}
    path = RESULTS_DIR / "12_calibration_subgroups.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {path}")


if __name__ == "__main__":
    main()
