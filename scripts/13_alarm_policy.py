"""Alarm dengesi: aynı risk skoruyla daha az ve daha anlamlı alarm verilebilir mi?

Alarm kuralları (hepsi sadece geçmiş saatleri kullanır):
  ham          risk >= eşik
  ort3         son 3 saatin ortalama riski >= eşik        (tek saatlik sıçramaları yumuşatır)
  ust_uste2    risk 2 saat üst üste >= eşik
  ust_uste3    risk 3 saat üst üste >= eşik

Her kural için eşik val setinde utility'ye göre seçilir. Ayrıca "yanlış alarm alan hasta oranı en fazla
%X olsun" diye val setinde seçilen çalışma noktaları raporlanır.

Modeller: lgbm (tüm özellikler) ve lgbm_no_time (ICULOS ve ölçüm sayıları yok; bkz. 06_aciklanabilirlik.md)

Çıktı: reports/06_alarm_dengesi.md, reports/figures/alarm_dengesi.png, reports/results/06_alarm_policies.json,
       reports/results/06_predictions_{internal,external}.parquet (panel için iki modelin test tahminleri)
Çalıştırma:  python scripts/13_alarm_policy.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import load_lgbm

RESULTS_DIR = REPORTS_DIR / "results"
MODELS = {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (zaman bilgisi yok)"}
POLICIES = {"ham": "Ham skor", "ort3": "3 sa ortalama", "ust_uste2": "2 sa üst üste", "ust_uste3": "3 sa üst üste"}
SETUPS = {"internal": "İç test", "external": "A → B"}
FALSE_ALARM_TARGETS = [10, 20]


def policy_scores(score: pd.Series, pid: pd.Series) -> dict[str, np.ndarray]:
    g = score.groupby(pid.to_numpy(), sort=False)
    roll = lambda k, how, mp: getattr(g.rolling(k, min_periods=mp), how)().reset_index(level=0, drop=True)  # noqa: E731
    return {
        "ham": score.to_numpy(),
        "ort3": roll(3, "mean", 1).sort_index().to_numpy(),
        "ust_uste2": roll(2, "min", 2).sort_index().fillna(0).to_numpy(),
        "ust_uste3": roll(3, "min", 3).sort_index().fillna(0).to_numpy(),
    }


def threshold_for_false_alarms(df: pd.DataFrame, score: np.ndarray, target: float) -> float:
    """Val setinde, yanlış alarm alan hasta oranını hedefin altında tutan en düşük eşik."""
    for th in np.quantile(score, np.linspace(0.80, 0.9995, 120)):
        m = alarm_summary(df.assign(p=score >= th), "p")
        if m["yanlis_alarm_hasta_%"] <= target:
            return float(th)
    return float(score.max())


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    data = pd.read_parquet(FEATURES_PARQUET)
    split = data["patient_id"].map(splits["split"])
    hosp = data["hospital"]
    rows = {
        "internal": (split == "val", split == "test"),
        "external": ((hosp == "A") & (split == "val"), hosp == "B"),
    }

    results, curves = [], {}
    for setup, (va, te) in rows.items():
        val = data.loc[va, ["patient_id", LABEL]].reset_index(drop=True)
        test = data.loc[te, ["patient_id", LABEL]].reset_index(drop=True)
        test_scorer = UtilityScorer(test)
        saved = data.loc[te, ["patient_id", "hour", LABEL]].reset_index(drop=True)
        for model in MODELS:
            booster = load_lgbm(f"{model}_{setup}")
            cols = booster.feature_name()
            s_val = policy_scores(pd.Series(booster.predict(data.loc[va, cols])), val["patient_id"])
            s_test = policy_scores(pd.Series(booster.predict(data.loc[te, cols])), test["patient_id"])

            def record(policy, rule, th):
                pred = s_test[policy] >= th
                results.append({"setup": setup, "model": model, "policy": policy, "rule": rule, "threshold": th,
                                "utility": test_scorer(pred), **alarm_summary(test.assign(p=pred), "p")})

            for policy in POLICIES:
                th, _ = best_threshold(val.assign(s=s_val[policy]), "s")
                record(policy, "utility_en_iyi", th)
                if policy == "ham":  # panel için
                    saved[f"score_{model}"], saved[f"threshold_{model}"] = s_test["ham"], th
            for target in FALSE_ALARM_TARGETS:
                record("ham", f"yanlis_alarm<={target}%", threshold_for_false_alarms(val, s_val["ham"], target))

            if setup == "internal":  # betimsel eğri: test setinde eşik taraması
                pts = []
                for th in np.quantile(s_test["ham"], np.linspace(0.5, 0.999, 40)):
                    pred = s_test["ham"] >= th
                    m = alarm_summary(test.assign(p=pred), "p")
                    pts.append((m["yanlis_alarm_hasta_%"], m["zamaninda_yakalanan_%"], test_scorer(pred)))
                curves[model] = np.array(pts)
            print(f"{setup} {model} tamam", flush=True)
        saved.to_parquet(RESULTS_DIR / f"06_predictions_{setup}.parquet", index=False)

    res = pd.DataFrame(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "06_alarm_policies.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    # Eğri: yanlış alarm alan hasta % → zamanında yakalanan sepsis hastası %
    fig, ax = plt.subplots(figsize=(7, 5))
    for (model, pts), color in zip(curves.items(), ["#2980b9", "#c0392b"]):
        ax.plot(pts[:, 0], pts[:, 1], color=color, label=MODELS[model])
        best = res.query("setup == 'internal' and model == @model and policy == 'ham' and rule == 'utility_en_iyi'")
        ax.scatter(best["yanlis_alarm_hasta_%"], best["zamaninda_yakalanan_%"], color=color, s=60, zorder=3,
                   edgecolor="black", label=f"{MODELS[model]}: utility'ye göre seçilen eşik")
    ax.set(xlabel="Yanlış alarm alan hasta (sepsis olmayanlardan, %)",
           ylabel="Zamanında yakalanan sepsis hastası (%)",
           title="Alarm dengesi (iç test): her nokta farklı bir eşik")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "alarm_dengesi.png", dpi=130)
    plt.close(fig)

    cols = ["utility", "zamaninda_yakalanan_%", "cok_erken_ilk_alarm_%", "yanlis_alarm_hasta_%",
            "yeni_alarm_gunluk", "alarm_saati_gunluk"]

    def policy_table(setup: str) -> str:
        t = res.query("setup == @setup and rule == 'utility_en_iyi'").copy()
        t["kural"] = t["model"].map(MODELS) + " · " + t["policy"].map(POLICIES)
        return t.set_index("kural")[cols].round(3).to_markdown()

    def op_table(setup: str) -> str:
        t = res.query("setup == @setup and policy == 'ham'").copy()
        t["çalışma noktası"] = t["model"].map(MODELS) + " · " + t["rule"].map(
            lambda r: "utility'ye göre" if r == "utility_en_iyi" else r.replace("yanlis_alarm<=", "yanlış alarm ≤ "))
        return t.set_index("çalışma noktası")[cols].round(3).to_markdown()

    q = lambda setup, model, policy, rule="utility_en_iyi": res.query(  # noqa: E731
        "setup == @setup and model == @model and policy == @policy and rule == @rule").iloc[0]
    base, p3, avg3 = q("internal", "lgbm", "ham"), q("internal", "lgbm", "ust_uste3"), q("internal", "lgbm", "ort3")
    ext, ext_nt = q("external", "lgbm", "ham"), q("external", "lgbm_no_time", "ham")
    ext_fa10 = q("external", "lgbm", "ham", "yanlis_alarm<=10%")
    fa10 = q("internal", "lgbm", "ham", "yanlis_alarm<=10%")
    nt = q("internal", "lgbm_no_time", "ham")

    lines = [
        "# 6b. Alarm Dengesi",
        "",
        "Utility skoru her saati ayrı sayar ve yanlış alarmı az cezalandırır. Klinikte ise önemli olan "
        "**kaç hastanın zamanında yakalandığı** ve **kaç kez boşuna alarm çaldığı**dır. Metrikler:",
        "",
        "- `zamaninda_yakalanan_%`: sepsis hastalarından, ideal pencerede (sepsisten 12 sa önce → 3 sa sonra) "
        "en az bir alarm alanlar",
        "- `cok_erken_ilk_alarm_%`: sepsis hastalarından, ilk alarmı 12 saatten daha erken gelenler",
        "- `yanlis_alarm_hasta_%`: sepsis olmayan hastalardan en az bir alarm alanlar",
        "- `yeni_alarm_gunluk`: hasta-günü başına yeni başlayan alarm (hemşirenin duyduğu alarm sayısı)",
        "- `alarm_saati_gunluk`: hasta-günü başına alarm durumunda geçen saat",
        "",
        "## Alarm kuralları (eşik: val setinde utility'ye göre)",
        "",
        "### İç test",
        "",
        policy_table("internal"),
        "",
        "### A → B",
        "",
        policy_table("external"),
        "",
        "## Çalışma noktaları: yanlış alarmı sınırlamak",
        "",
        "Eşik val setinde \"yanlış alarm alan hasta oranı en fazla %10 / %20 olsun\" diye seçildi.",
        "",
        "### İç test",
        "",
        op_table("internal"),
        "",
        "### A → B",
        "",
        op_table("external"),
        "",
        "![](figures/alarm_dengesi.png)",
        "",
        "## Yorum",
        "",
        f"1. **Utility'ye göre seçilen eşik çok alarm veriyor.** Tam modelde sepsis olmayan hastaların "
        f"%{base['yanlis_alarm_hasta_%']:.0f} kadarı en az bir yanlış alarm alıyor; hasta-günü başına "
        f"{base['yeni_alarm_gunluk']:.1f} yeni alarm çalıyor.",
        f"2. **En iyi denge \"3 sa ortalama\" kuralında.** Yeni alarm sayısı (hasta-günü başına) "
        f"{base['yeni_alarm_gunluk']:.2f} → {avg3['yeni_alarm_gunluk']:.2f} "
        f"(%{100 * (1 - avg3['yeni_alarm_gunluk'] / base['yeni_alarm_gunluk']):.0f} azalma), utility neredeyse "
        f"aynı ({base['utility']:.3f} → {avg3['utility']:.3f}). \"3 sa üst üste\" alarmları biraz daha azaltıyor "
        f"({p3['yeni_alarm_gunluk']:.2f}) ama utility'den daha çok kaybettiriyor ({p3['utility']:.3f}). "
        "Tek saatlik sıçramaları yumuşatmak, kesik kesik çalan alarmları birleştiriyor.",
        f"3. **Sepsis hastalarının yarısından fazlasında ilk alarm çok erken** "
        f"(%{base['cok_erken_ilk_alarm_%']:.0f}: sepsisten 12 saatten daha önce). Bu hastaların bir kısmı "
        "zaten ağır durumda yatıyor olabilir; ama klinikte \"12 saatten önce gelen alarm\" pek eyleme "
        "dönüşmez. Hiçbir basit kural bunu çözmüyor; daha iyi zamanlama modelin kendisinde iyileştirme gerektirir.",
        f"4. **B hastanesinde eşikler yine kayıyor.** A'da \"yanlış alarm ≤ %10\" diye seçilen eşik B'de "
        f"%{ext_fa10['yanlis_alarm_hasta_%']:.1f} yanlış alarm veriyor, ama zamanında yakalama "
        f"%{ext_fa10['zamaninda_yakalanan_%']:.0f} seviyesine düşüyor. Zaman bilgisi olmayan model B'de daha az yanlış "
        f"alarm veriyor (%{ext_nt['yanlis_alarm_hasta_%']:.0f}; tam modelde %{ext['yanlis_alarm_hasta_%']:.0f}). "
        "Gerçek kullanımda eşiğin her hastanede yeniden ayarlanması gerekir.",
        f"5. **Yanlış alarmı %10 ile sınırlamak:** zamanında yakalanan sepsis hastası "
        f"%{base['zamaninda_yakalanan_%']:.0f} → %{fa10['zamaninda_yakalanan_%']:.0f}, utility "
        f"{fa10['utility']:.3f}. Hangi noktanın seçileceği klinik bir karar: kaçırılan sepsisin bedeli ile "
        "alarm yorgunluğunun bedeli arasındaki denge.",
        f"6. **Zaman bilgisi olmayan model** utility'ye göre seçilen eşikte %{nt['zamaninda_yakalanan_%']:.0f} "
        f"zamanında yakalıyor, %{nt['yanlis_alarm_hasta_%']:.0f} yanlış alarm veriyor. Alarm gerekçeleri klinik "
        "olarak daha anlamlı olduğu için (bkz. 06_aciklanabilirlik.md) panelde iki model de gösteriliyor.",
        "",
    ]
    (REPORTS_DIR / "06_alarm_dengesi.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
