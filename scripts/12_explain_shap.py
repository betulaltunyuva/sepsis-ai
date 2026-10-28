"""LightGBM'i SHAP ile açıklar: model genel olarak neye bakıyor, alarm verirken neye dayanıyor?

SHAP değeri, bir özelliğin o saatteki tahmini ne kadar yukarı (riski artırma) ya da aşağı
(azaltma) ittiğini gösterir. LightGBM'in kendi TreeSHAP hesabı kullanılır (kesin değerler).

Çıktılar:
  reports/06_aciklanabilirlik.md
  reports/figures/shap_*.png
Çalıştırma:  python scripts/12_explain_shap.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.features import feature_group, feature_label
from sepsisai.modeling import load_lgbm, shap_values

RESULTS_DIR = REPORTS_DIR / "results"
SAMPLE = 60_000
GROUP_COLORS = {"Değer": "#2980b9", "Ölçüm geçmişi": "#e67e22", "Vital trendi": "#27ae60",
                "Lab farkı": "#8e44ad", "Klinik skor": "#c0392b", "Yatış": "#7f8c8d"}


def beeswarm(shap: pd.DataFrame, X: pd.DataFrame, features: list[str], path) -> None:
    """Her nokta bir saat: yatay konum = SHAP, renk = özelliğin o saatteki değeri (düşük mavi → yüksek kırmızı)."""
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(features) + 1.5))
    for i, f in enumerate(features[::-1]):
        s, v = shap[f].to_numpy(), X[f]
        color = v.rank(pct=True).to_numpy()
        y = i + rng.uniform(-0.3, 0.3, len(s))
        missing = np.isnan(color)
        ax.scatter(s[missing], y[missing], s=2, color="#bbbbbb", alpha=0.4, rasterized=True)
        ax.scatter(s[~missing], y[~missing], s=2, c=color[~missing], cmap="coolwarm", alpha=0.5,
                   vmin=0, vmax=1, rasterized=True)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(range(len(features)), [feature_label(f) for f in features[::-1]], fontsize=8)
    ax.set_xlabel("SHAP değeri (← riski azaltır | riski artırır →)")
    ax.set_title("Özellik değerleri tahmini nasıl etkiliyor? (renk: düşük mavi → yüksek kırmızı, gri: ölçülmemiş)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def dependence(shap: pd.DataFrame, X: pd.DataFrame, features: list[str], path) -> None:
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 3.4))
    for ax, f in zip(axes, features):
        v = X[f]
        ok = v.notna()
        lo, hi = v[ok].quantile([0.01, 0.99])
        keep = ok & v.between(lo, hi)
        ax.scatter(v[keep], shap.loc[keep, f], s=2, alpha=0.25, color="#2980b9", rasterized=True)
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set(xlabel=feature_label(f), ylabel="SHAP")
    fig.suptitle("Bir özelliğin değeri değiştikçe risk katkısı nasıl değişiyor?")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def alarm_reasons(booster, rows: pd.DataFrame, threshold: float) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Alarm saatlerinde riski en çok artıran özellik: (özellik payları, grup payları, alarm SHAP'ları)."""
    score = booster.predict(rows[booster.feature_name()])
    alarm_rows = rows[score >= threshold]
    shap, _ = shap_values(booster, alarm_rows)
    top1 = shap.idxmax(axis=1)
    return (100 * top1.value_counts(normalize=True),
            (100 * top1.map(feature_group).value_counts(normalize=True)).round(1), shap.assign(
                patient_id=alarm_rows["patient_id"].to_numpy()))


def stay_artifact(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Veri setinin yapısı: sepsis hastalarının kaydı t_sepsis'ten kısa süre sonra bitiyor mu?"""
    g = data.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "sepsis": g[LABEL].max().astype(bool)})
    p["t_sepsis"] = data[data[LABEL] == 1].groupby("patient_id")["hour"].min() + 6
    after = (p.loc[p["sepsis"], "n"] - 1 - p.loc[p["sepsis"], "t_sepsis"]).value_counts(normalize=True)
    rows = []
    for h in [0, 24, 48, 72, 96, 144]:
        still = p[p["n"] > h]
        rows.append({"saat": h, "hâlâ_kayıtta_hasta": len(still), "bunların_sepsis_oranı_%": 100 * still["sepsis"].mean()})
    return pd.DataFrame(rows), (100 * after).round(1)


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    booster = load_lgbm("lgbm_internal")
    cols = ["patient_id", "hour", LABEL] + booster.feature_name()
    data = pd.read_parquet(FEATURES_PARQUET, columns=cols)
    test = data[data["patient_id"].map(splits) == "test"]
    preds = pd.read_parquet(RESULTS_DIR / "04_predictions_internal.parquet")
    threshold = float(preds["threshold"].iloc[0])

    # Genel tablo için rastgele saatler; alarm gerekçeleri için tüm alarm saatleri
    sample = test.sample(min(SAMPLE, len(test)), random_state=SEED)
    shap, _ = shap_values(booster, sample)
    mean_abs = shap.abs().mean().sort_values(ascending=False)
    share = 100 * mean_abs / mean_abs.sum()

    groups = share.groupby(share.index.map(feature_group)).sum().sort_values(ascending=False)
    time_feats = [c for c in share.index if c == "ICULOS" or c.endswith("_n")]

    top = mean_abs.head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([feature_label(f) for f in top.index[::-1]], share[top.index][::-1],
            color=[GROUP_COLORS[feature_group(f)] for f in top.index[::-1]])
    ax.set(xlabel="Ortalama |SHAP| içindeki pay (%)", title="Model en çok neye bakıyor? (SHAP, iç test)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    ax.legend(handles, GROUP_COLORS.keys(), fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_onem.png", dpi=130)
    plt.close(fig)

    beeswarm(shap, sample, mean_abs.head(15).index.tolist(), FIGURES_DIR / "shap_beeswarm.png")
    dep_feats = [f for f in ["ICULOS", "Temp_max6", "FiO2_hs", "HR_mean6"] if f in shap]
    dependence(shap, sample, dep_feats, FIGURES_DIR / "shap_bagimlilik.png")

    # Alarm gerekçeleri: alarm saatlerinde riski en çok artıran özellik
    reasons, reason_groups, alarm_shap = alarm_reasons(booster, test, threshold)
    reasons = reasons.head(15)
    reasons_tbl = pd.DataFrame({"özellik": [feature_label(f) for f in reasons.index],
                                "grup": [feature_group(f) for f in reasons.index],
                                "alarmların_%": reasons.round(1).values})

    # Gerçek sepsis alarmları ile yanlış alarmlar farklı gerekçelere mi dayanıyor?
    septic_patient = alarm_shap.pop("patient_id").map(test.groupby("patient_id")[LABEL].max()).astype(bool)
    true_mean = alarm_shap[septic_patient.to_numpy()].mean()
    false_mean = alarm_shap[~septic_patient.to_numpy()].mean()

    # Veri setinin yapısı ve zaman bilgisi olmayan modelin alarm gerekçeleri
    stay_tbl, after = stay_artifact(data)
    metrics = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))
    nt_threshold = metrics.query("setup == 'internal' and model == 'lgbm_no_time'")["threshold"].iloc[0]
    nt_booster = load_lgbm("lgbm_no_time_internal")
    nt_rows = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id"] + nt_booster.feature_name())
    nt_rows = nt_rows[nt_rows["patient_id"].map(splits) == "test"]
    nt_reasons, nt_groups, _ = alarm_reasons(nt_booster, nt_rows, nt_threshold)
    nt_tbl = pd.DataFrame({"özellik": [feature_label(f) for f in nt_reasons.head(10).index],
                           "grup": [feature_group(f) for f in nt_reasons.head(10).index],
                           "alarmların_%": nt_reasons.head(10).round(1).values})
    diff = (true_mean - false_mean).sort_values()
    contrast = pd.DataFrame({
        "özellik": [feature_label(f) for f in diff.index],
        "sepsis_hastası_alarmı": true_mean[diff.index].round(3).values,
        "yanlış_alarm": false_mean[diff.index].round(3).values,
    })
    contrast = pd.concat([contrast.head(6), contrast.tail(6)])

    fmt = lambda df: df.to_markdown(index=False)  # noqa: E731
    lines = [
        "# 6a. Açıklanabilirlik: Model Neye Bakıyor?",
        "",
        f"İç test setinden rastgele {len(sample):,} saat ve tüm {len(alarm_shap):,} alarm saati üzerinde "
        "LightGBM'in kesin TreeSHAP değerleri.",
        "",
        "## Model genel olarak neye bakıyor?",
        "",
        "![](figures/shap_onem.png)",
        "",
        "Özellik gruplarının toplam etkideki payı:",
        "",
        groups.round(1).rename("pay_%").to_markdown(),
        "",
        f"Yatış süresini kodlayan özelliklerin (ICULOS ve ölçüm sayıları) payı: **%{share[time_feats].sum():.1f}** "
        f"(tek başına ICULOS: %{share.get('ICULOS', 0):.1f}).",
        "",
        "## Değerler tahmini nasıl etkiliyor?",
        "",
        "![](figures/shap_beeswarm.png)",
        "",
        "![](figures/shap_bagimlilik.png)",
        "",
        "## Alarm verirken en çok neye dayanıyor?",
        "",
        "Her alarm saatinde riski **en çok artıran** özellik sayıldı:",
        "",
        fmt(reasons_tbl),
        "",
        "Grup bazında:",
        "",
        reason_groups.rename("alarmların_%").to_markdown(),
        "",
        "## Gerçek sepsis alarmları ile yanlış alarmlar arasındaki fark",
        "",
        "Ortalama SHAP değerleri. Üstte: yanlış alarmları daha çok tetikleyen özellikler; "
        "altta: gerçek sepsis hastalarının alarmlarında daha belirgin olanlar.",
        "",
        fmt(contrast),
        "",
        "## ⚠️ Veri setinin yapısından gelen bir kısayol",
        "",
        "Alarmların büyük kısmında en güçlü gerekçe \"yoğun bakımdaki saat\". Bunun sebebi veri setinin nasıl "
        "oluşturulduğu:",
        "",
        f"- Sepsis hastalarının kaydı klinik sepsis anından en fazla birkaç saat sonra **kesiliyor** "
        f"(tam 3 saat sonra: hastaların %{after.get(3.0, 0):.0f}; 2 saat sonra: %{after.get(2.0, 0):.0f}). "
        "Bu, yarışmanın skor penceresinin (t_sepsis + 3 sa) bittiği yer.",
        "- Sepsis olmayan hastaların kayıtları ise çoğunlukla 2 günden kısa. Böylece yoğun bakımın ileri "
        "saatlerinde kayıtta kalan hastaların büyük kısmı sepsis hastası oluyor:",
        "",
        stay_tbl.round(1).to_markdown(index=False),
        "",
        "Model gelecekteki kayıt bitişini göremez, yani bu bir **sızıntı değil**. Ama \"uzun süredir kayıtta = "
        "sepsis\" ilişkisi gerçek bir yoğun bakımdaki fizyolojiden çok bu veri setinin yapısına özgü; başka bir "
        "hastanede ya da gerçek kullanımda aynı şekilde çalışmaz.",
        "",
        "### Zaman bilgisi çıkarılmış modelin alarm gerekçeleri",
        "",
        "4. haftadaki `lgbm_no_time` modeli (ICULOS ve ölçüm sayıları yok) alarm verirken neye dayanıyor?",
        "",
        fmt(nt_tbl),
        "",
        "Grup bazında:",
        "",
        nt_groups.rename("alarmların_%").to_markdown(),
        "",
        "## Yorum",
        "",
        f"1. **Tam modelin alarmlarının %{reason_groups.get('Yatış', 0):.0f}'i yatış bilgisine dayanıyor** "
        "(en çok ICULOS). Genel skorda zaman bilgisinin katkısı küçük görünse de (4. hafta: 0,451 → 0,419), "
        "tek tek alarmlara bakınca model bu kısayola belirgin şekilde yaslanıyor.",
        "2. **Bu kısayol kısmen veri setinin yapısından geliyor** (yukarıdaki tablo). Bu yüzden klinik olarak "
        "savunulabilir alarmlar için zaman bilgisi olmayan model daha güvenilir bir aday; skor kaybı ~0,03.",
        "3. **FiO2 ve laktatın ne zaman ölçüldüğü** iki model için de en güçlü sinyallerden: yakın zamanda "
        "ölçülmesi (mavi noktalar) riski artırıyor. Yani \"hastaya oksijen veriliyor / laktat bakılıyor\" "
        "bilgisi, yani klinisyenin şüphesi, modelin önemli bir girdisi.",
        "4. **Yanlış alarmlar klinik olarak anlaşılır:** ateş, şok indeksi, FiO2 ve laktat bakılması yanlış "
        "alarmlarda da yüksek. Yani yanlış alarm alan hastalar çoğunlukla gerçekten hasta görünen hastalar.",
        "",
    ]
    (REPORTS_DIR / "06_aciklanabilirlik.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
