"""Her özelliğin tek başına ne kadar sinyal taşıdığını ölçer (sadece train setinde).

Ölçü: AUROC (yönden bağımsız: max(auc, 1-auc)). 0.5 = hiç bilgi yok.
Özellik boş olan saatler o özelliğin hesabından çıkarılır; kapsama oranı ayrıca raporlanır.

Çıktı: reports/03_ozellikler.md
Çalıştırma:  python scripts/07_feature_signal.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import DEMOGRAPHICS, FEATURES_PARQUET, FIGURES_DIR, LABEL, LABS, REPORTS_DIR, SPLITS_CSV, VITALS

CLINICAL = ["shock_index", "pulse_pressure", "bun_creatinine", "sirs", "qsofa", "sofa_lite", "sofa_rise24"]


def feature_group(name: str) -> str:
    if name in VITALS or name in LABS:
        return "Değer"
    if name.endswith(("_hs", "_n", "_rate")):
        return "Ölçüm geçmişi"
    if name.endswith("_delta"):
        return "Lab farkı"
    if name in CLINICAL:
        return "Klinik skor"
    if name in DEMOGRAPHICS:
        return "Yatış"
    return "Vital trendi"


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    data = pd.read_parquet(FEATURES_PARQUET)
    train = data[data["patient_id"].map(splits) == "train"]
    y = train[LABEL]
    features = [c for c in data.columns if c not in ("patient_id", "hospital", "hour", LABEL)]

    rows = []
    for c in features:
        x = train[c]
        ok = x.notna()
        auc = roc_auc_score(y[ok], x[ok]) if ok.any() and y[ok].nunique() == 2 and x[ok].nunique() > 1 else 0.5
        rows.append({"özellik": c, "grup": feature_group(c), "auroc": max(auc, 1 - auc),
                     "yön": "↑ risk" if auc >= 0.5 else "↓ risk", "kapsama_%": 100 * ok.mean()})
    res = pd.DataFrame(rows).sort_values("auroc", ascending=False).set_index("özellik")

    groups = res.groupby("grup").agg(özellik_sayısı=("auroc", "size"), en_iyi_auroc=("auroc", "max"),
                                    ortalama_auroc=("auroc", "mean")).sort_values("en_iyi_auroc", ascending=False)

    # Aynı tahlilin "değeri" mi, "ne sıklıkla ölçüldüğü" mü daha bilgilendirici?
    # Ölçüm sayısı yatış süresiyle büyüdüğü için asıl karşılaştırma sıklık (_rate) ile yapılır.
    hour_auc = max(roc_auc_score(y, train["hour"]), 1 - roc_auc_score(y, train["hour"]))
    compare = pd.DataFrame({
        "değer_auroc": [res.loc[c, "auroc"] for c in LABS],
        "ölçüm_sayısı_auroc": [res.loc[f"{c}_n", "auroc"] for c in LABS],
        "ölçüm_sıklığı_auroc": [res.loc[f"{c}_rate", "auroc"] for c in LABS],
    }, index=LABS)
    rate_wins = (compare["ölçüm_sıklığı_auroc"] > compare["değer_auroc"]).sum()
    strong_rate = compare.index[compare["ölçüm_sıklığı_auroc"] >= 0.6].tolist()

    top = res.head(25)
    fig, ax = plt.subplots(figsize=(8, 8))
    palette = {"Değer": "#2980b9", "Ölçüm geçmişi": "#e67e22", "Vital trendi": "#27ae60",
               "Lab farkı": "#8e44ad", "Klinik skor": "#c0392b", "Yatış": "#7f8c8d"}
    ax.barh(top.index[::-1], top["auroc"][::-1], color=[palette[g] for g in top["grup"][::-1]])
    ax.set_xlim(0.5, top["auroc"].max() + 0.02)
    ax.set(xlabel="Tek başına AUROC", title="En bilgilendirici 25 özellik (renk = grup)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in palette.values()]
    ax.legend(handles, palette.keys(), loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ozellik_sinyali.png", dpi=120)
    plt.close(fig)

    fmt = lambda df: df.round(3).to_markdown()  # noqa: E731
    lines = [
        "# 3. Özellik Mühendisliği",
        "",
        f"Toplam **{len(features)} özellik**, her biri sadece o saate kadarki veriden hesaplanır "
        "(`tests/test_features.py` gelecekten ve başka hastalardan sızıntı olmadığını doğrular).",
        "",
        "## Gruplar",
        "",
        fmt(groups),
        "",
        "## En bilgilendirici 25 özellik (train seti, tek başına)",
        "",
        "![](figures/ozellik_sinyali.png)",
        "",
        fmt(top),
        "",
        "## Tahlilin değeri mi, ne sıklıkla istendiği mi?",
        "",
        "İlk bakışta en güçlü özellikler ölçüm sayıları (`_n`). Ama dikkat: sayı, yatış süresiyle birlikte "
        f"büyür ve **sadece saat bilgisi tek başına {hour_auc:.3f} AUROC** veriyor. Yani `_n` sinyalinin "
        "büyük kısmı \"bu hasta uzun süredir yatıyor\" demek.",
        "",
        "Bunu ayırmak için ölçüm **sıklığı** (`_rate` = ölçüm sayısı / geçen saat) eklendi. Sıklığa bakınca "
        f"26 tahlilin {rate_wins}'inde sıklık hâlâ değerden daha bilgilendirici; ama gerçekten güçlü kalanlar "
        f"(AUROC ≥ 0,60): **{', '.join(strong_rate) or 'yok'}**. "
        "Bunlar gerçek bir \"doktor şüphelendi / hasta ağırlaştı\" sinyali: pH ve PaCO2 kan gazı tahlilleri, "
        "FiO2 solunum desteği, laktat ise sepsis şüphesinde istenen tahlil. Sık kan gazı bakılması, "
        "hastanın solunumunun kötüleştiğini düşündürür.",
        "",
        "**Model için sonuç:** Saat ve ölçüm sayıları güçlü ama kısmen yatış süresini kodluyor. "
        "Model bunlara aşırı yaslanırsa \"uzun yatan hasta = riskli\" gibi kaba bir kural öğrenebilir; "
        "4. haftada SHAP ile bunu kontrol edeceğiz.",
        "",
        fmt(compare.sort_values("ölçüm_sıklığı_auroc", ascending=False)),
        "",
        "## Tüm özellikler",
        "",
        fmt(res),
        "",
    ]
    out = REPORTS_DIR / "03_ozellikler.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(fmt(groups))
    print()
    print(fmt(top))
    print(f"\nSaat AUROC: {hour_auc:.3f}; sıklık değerden iyi: {rate_wins}/26; güçlü sıklık: {strong_rate}")
    print(f"Rapor: {out}")


if __name__ == "__main__":
    main()
