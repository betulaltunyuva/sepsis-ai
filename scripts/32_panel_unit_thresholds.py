"""Panel için ünite bazında alarm eşikleri: her yoğun bakım tipine aynı yanlış alarm oranını veren eşikler.

14. aşamada en iyi sonucu veren kural, panelin iki modeli (lgbm, lgbm_no_time) ve iki alarm kuralı (ham skor,
3 saatlik ortalama) için hesaplanır:
  1. Seçim verisinde utility'yi en yüksek yapan tek eşik bulunur; bu eşikte sepsis olmayan hastaların yanlış
     alarm oranı hedef olur.
  2. Her ünitede (dahili YBÜ, cerrahi YBÜ, ünite kayıtlı değil) yanlış alarm oranını hedefe en çok yaklaştıran
     eşik seçilir (sepsisai.subgroups.equal_alarm_thresholds).

Seçim verisi:
  internal   iç doğrulama seti (panelin gösterdiği iç test setinden ayrı)
  external   B hastanesinin uyarlama havuzu (10.000 hasta; 11. aşamanın bölmesi). Kural ancak yerel veriyle
             işe yarıyor (14. aşama); panel B'nin 20.000 hastasının hepsini gösterdiği için bu hastalar da listede.

Panelin gösterdiği test setinde iki eşik kuralının ünitelere göre yanlış alarm oranları da yazılır.

Çıktı: reports/results/14_panel_unit_thresholds.json
Çalıştırma:  python scripts/32_panel_unit_thresholds.py   (~3 dk; önce 13. ve 21. adımlar)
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
POLICIES = ["ham", "ort3"]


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

                # Panelin test setinde iki kural
                for rule, t in {"tek": threshold_for(policies, setup, model, policy),
                                "unite": row_thresholds(test, units, ths)}.items():
                    m = overview_metrics(patient_summary(apply_policy(test, model, policy, t)), units)
                    check.append({"setup": setup, "model": model, "policy": policy, "rule": rule,
                                  **{k: v for k, v in m.items() if k != "yanlis_alarm_unite"},
                                  **{f"yanlis_alarm_{u}": v for u, v in m["yanlis_alarm_unite"].items()}})
                c = check[-2:]
                print(f"{setup:8s} {model:12s} {policy}: yanlış alarm (dahili/cerrahi/kayıtsız) "
                      + "  ->  ".join("/".join(f"{100 * r[f'yanlis_alarm_{u}']:.0f}" for u in UNITS) for r in c),
                      flush=True)

    out = {"thresholds": rows, "test_check": check}
    path = RESULTS_DIR / "14_panel_unit_thresholds.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {path}")


if __name__ == "__main__":
    main()
