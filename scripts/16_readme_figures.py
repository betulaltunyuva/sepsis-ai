"""README için özet grafikler.

  reports/figures/sonuc_ozet.png   modellerin üç düzendeki utility'si ve %95 güven aralığı
  reports/figures/kisayol.png      yoğun bakımda kalan hastalar arasında sepsis oranı (veri setindeki kısayol)

Çalıştırma:  python scripts/16_readme_figures.py   (önce 14_robustness.py)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import DATASET_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"

# Grafik kimliği (reports/figures ile tutarlı, açık zemin)
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, BLUE_LIGHT = "#2a78d6", "#86b6ef"

MODELS = [  # (anahtar, görünen ad, güven aralığı var mı)
    ("lgbm", "LightGBM", True),
    ("lgbm_no_time", "LightGBM (zaman bilgisi yok)", True),
    ("transformer", "Nedensel Transformer", True),
    ("gru", "GRU", True),
    ("logreg", "Lojistik regresyon", False),
    ("sirs", "SIRS (klinik kural)", False),
]
SETUPS = [("internal", "İç test\n(iki hastane karışık)"), ("same_hospital", "A → A\n(aynı hastane)"),
          ("external", "A → B\n(hiç görülmemiş hastane)")]


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def results_figure() -> None:
    rob = json.loads((RESULTS_DIR / "08_robustness.json").read_text(encoding="utf-8"))
    iv = pd.DataFrame(rob["intervals"]).set_index(["test", "model"])
    base = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))
    base = base.set_index(["setup", "model"])["utility"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor=SURFACE)
    y = np.arange(len(MODELS))[::-1]
    for ax, (setup, title) in zip(axes, SETUPS):
        style(ax)
        for yi, (key, _, has_ci) in zip(y, MODELS):
            if has_ci:
                row = iv.loc[(setup, key)]
                ax.hlines(yi, row["alt_%95"], row["üst_%95"], color=BLUE_LIGHT, lw=4, capstyle="round")
                u = row["utility"]
                ax.plot(u, yi, "o", ms=9, color=BLUE, mec=SURFACE, mew=2)
            else:
                u = base.loc[(setup, key)]
                ax.plot(u, yi, "o", ms=8, mfc=SURFACE, mec=MUTED, mew=1.8)
            ax.annotate(f"{u:.2f}".replace(".", ","), (u, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK_2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xlim(-0.08, 0.55)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    axes[0].set_yticks(y, [name for _, name, _ in MODELS], fontsize=10, color=INK)
    axes[0].set_ylim(-0.7, len(MODELS) - 0.3)
    axes[1].set_xlabel("Normalize utility (1 = kusursuz zamanlama, 0 = hiç alarm vermemek)", fontsize=9.5,
                       color=INK_2, labelpad=8)
    fig.text(0.01, 0.01, "Dolu nokta: tohum 42 modeli · açık mavi çubuk: %95 hasta bazlı bootstrap güven aralığı · "
             "boş nokta: referans (güven aralığı hesaplanmadı)", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "sonuc_ozet.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def shortcut_figure() -> None:
    d = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", LABEL])
    g = d.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "sepsis": g[LABEL].max().astype(bool)})
    hours = np.arange(0, 241)
    still = np.array([(p["n"] > h).sum() for h in hours])
    septic = np.array([(p["sepsis"] & (p["n"] > h)).sum() for h in hours])
    share = 100 * septic / still

    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.plot(hours, share, color=BLUE, lw=2)
    overall = 100 * p["sepsis"].mean()
    ax.axhline(overall, color=MUTED, lw=1, ls="--")
    ax.annotate(f"Tüm hastalarda sepsis oranı: %{overall:.1f}".replace(".", ","), (240, overall),
                xytext=(0, -14), textcoords="offset points", ha="right", fontsize=9, color=INK_2)
    for h in [48, 72]:
        ax.plot(h, share[h], "o", ms=8, color=BLUE, mec=SURFACE, mew=2)
        ax.annotate(f"{h}. saat: %{share[h]:.0f}\n({still[h]:,} hasta kayıtta)".replace(",", "."),
                    (h, share[h]), xytext=(10, -4 if h == 72 else 6), textcoords="offset points",
                    fontsize=9, color=INK, va="top" if h == 72 else "bottom")
    ax.set(xlim=(0, 240), ylim=(0, 100))
    ax.set_xticks(range(0, 241, 24))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"%{v:.0f}"))
    ax.set_xlabel("Yoğun bakımdaki saat", fontsize=9.5, color=INK_2)
    ax.set_title("Hâlâ kayıtta olan hastalar arasında sepsis hastalarının oranı", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "kisayol.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    results_figure()
    shortcut_figure()
    print(f"Kaydedildi: {FIGURES_DIR / 'sonuc_ozet.png'}, {FIGURES_DIR / 'kisayol.png'}")
