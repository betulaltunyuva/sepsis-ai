"""İlk keşif analizi: veri ne kadar büyük, ne kadar eksik, sepsis ne kadar yaygın?

Çıktılar:
  reports/01_kesif_analizi.md   -> özet tablolar
  reports/figures/*.png         -> grafikler

Çalıştırma:  python scripts/03_eda.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sepsisai.config import (
    DATASET_PARQUET, DEMOGRAPHICS, FIGURES_DIR, LABEL, LABS, REPORTS_DIR, VITALS,
)

sns.set_theme(style="whitegrid")


def save(fig: plt.Figure, name: str) -> str:
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=120)
    plt.close(fig)
    return f"figures/{name}"


def patient_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Hasta başına tek satır: hastane, yaş, yatış süresi, sepsis olup olmadığı ve başlangıç saati."""
    g = data.groupby("patient_id", sort=False)
    patients = pd.DataFrame({
        "hospital": g["hospital"].first(),
        "age": g["Age"].first(),
        "gender": g["Gender"].first(),
        "hours": g.size(),
        "sepsis": g[LABEL].max().astype(bool),
    })
    # SepsisLabel, klinik sepsis anından (t_sepsis) 6 saat önce 1 olur.
    # Etiketin ilk 1 olduğu saat + 6 = t_sepsis
    first_pos = data[data[LABEL] == 1].groupby("patient_id")["hour"].min()
    patients["t_sepsis"] = first_pos + 6
    return patients


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATASET_PARQUET)
    patients = patient_summary(data)
    septic = patients[patients["sepsis"]]
    lines = ["# 1. Keşif Analizi", ""]

    # --- Genel boyut ---
    by_hosp = patients.groupby("hospital", observed=True).agg(
        hasta=("hours", "size"),
        saat=("hours", "sum"),
        sepsis_hasta=("sepsis", "sum"),
        sepsis_orani=("sepsis", "mean"),
        medyan_yatis_saat=("hours", "median"),
        medyan_yas=("age", "median"),
    )
    total = pd.DataFrame({
        "hasta": [len(patients)],
        "saat": [len(data)],
        "sepsis_hasta": [patients["sepsis"].sum()],
        "sepsis_orani": [patients["sepsis"].mean()],
        "medyan_yatis_saat": [patients["hours"].median()],
        "medyan_yas": [patients["age"].median()],
    }, index=["Toplam"])
    overview = pd.concat([by_hosp, total])
    overview["sepsis_orani"] = (overview["sepsis_orani"] * 100).round(1).astype(str) + "%"
    lines += ["## Veri boyutu", "", overview.to_markdown(), ""]

    pos_hours = data[LABEL].mean() * 100
    lines += [
        f"- Pozitif etiketli saatlerin oranı: **%{pos_hours:.2f}** "
        "(model eğitirken ciddi sınıf dengesizliği demek).",
        "",
    ]

    # --- Sepsis başlangıç zamanı ---
    early = (septic["t_sepsis"] <= 6).mean() * 100
    lines += [
        "## Sepsis ne zaman başlıyor?",
        "",
        f"- Sepsis hastalarında t_sepsis medyanı: **{septic['t_sepsis'].median():.0f}. saat**",
        f"- Sepsis hastalarının **%{early:.1f}**'inde sepsis ilk 6 saat içinde başlıyor "
        "(bunlarda erken uyarı için çok az geçmiş veri var).",
        "",
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(septic["t_sepsis"].clip(upper=200), bins=50, color="#c0392b")
    ax.set(xlabel="Yoğun bakıma girişten sepsise kadar geçen saat", ylabel="Hasta sayısı",
           title="Sepsis başlangıç saati dağılımı")
    lines += [f"![]({save(fig, 'sepsis_baslangic.png')})", ""]

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=patients, x=patients["hours"].clip(upper=200), hue="sepsis",
                 bins=50, stat="density", common_norm=False, ax=ax)
    ax.set(xlabel="Yoğun bakımda kalış (saat, 200'de kesildi)", title="Yatış süresi: sepsis vs değil")
    lines += [f"![]({save(fig, 'yatis_suresi.png')})", ""]

    # --- Eksik veri ---
    features = VITALS + LABS + DEMOGRAPHICS
    missing = (data[features].isna().mean() * 100).sort_values()
    groups = {**{c: "Vital" for c in VITALS}, **{c: "Lab" for c in LABS}, **{c: "Demografi" for c in DEMOGRAPHICS}}
    miss_table = pd.DataFrame({"grup": missing.index.map(groups), "eksik_%": missing.round(1)})
    lines += [
        "## Eksik veri",
        "",
        "Her değişkenin, tüm saatler içinde **boş** olduğu oran:",
        "",
        miss_table.to_markdown(),
        "",
    ]
    fig, ax = plt.subplots(figsize=(8, 10))
    palette = {"Vital": "#2980b9", "Lab": "#e67e22", "Demografi": "#7f8c8d"}
    colors = [palette[groups[c]] for c in missing.index]
    ax.barh(missing.index, missing.values, color=colors)
    ax.set(xlabel="Eksik saat oranı (%)", title="Değişken bazında eksik veri (mavi=vital, turuncu=lab)")
    lines += [f"![]({save(fig, 'eksik_veri.png')})", ""]

    # --- Sepsis öncesi vs diğer saatler ---
    compare_cols = ["HR", "Temp", "Resp", "MAP", "SBP", "O2Sat", "Lactate", "WBC", "Creatinine", "Platelets"]
    comp = data.groupby(LABEL)[compare_cols].median().T
    comp.columns = ["Etiket=0 (medyan)", "Etiket=1 (medyan)"]
    lines += [
        "## Pozitif ve negatif saatlerde değerler",
        "",
        comp.round(2).to_markdown(),
        "",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    sample = data.sample(300_000, random_state=0)
    for ax, col in zip(axes.flat, ["HR", "Temp", "Resp", "MAP", "Lactate", "WBC"]):
        sns.kdeplot(data=sample, x=col, hue=LABEL,
                    common_norm=False, fill=True, ax=ax, warn_singular=False)
        ax.set_xlim(sample[col].quantile([0.01, 0.99]).to_list())  # aykırı değerler ekseni ezmesin
        ax.set_title(col)
    fig.suptitle("Sepsis öncesi (1) ve diğer (0) saatlerde değer dağılımları")
    lines += [f"![]({save(fig, 'deger_dagilimlari.png')})", ""]

    report = REPORTS_DIR / "01_kesif_analizi.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nRapor: {report}")


if __name__ == "__main__":
    main()
