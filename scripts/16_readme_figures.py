"""README grafikleri: İngilizce (README.md) ve Türkçe (README.tr.md) sürümler.

Her iki dil için aynı altı grafik üretilir:
  results.png         modellerin üç düzendeki utility'si ve %95 güven aralığı
  hospital_shift.png  aynı A modeli: A'nın test hastaları ve B hastanesi
  shortcut.png        kayıtta kalan hastalar arasında sepsis oranı (veri setindeki kısayol)
  missingness.png     değişken bazında eksik veri
  shap.png            LightGBM'in en önemli 15 özelliği (SHAP)
  alarms.png          yanlış alarm ile zamanında yakalama dengesi

Çıktı: reports/figures/readme/*.png (İngilizce), reports/figures/readme/tr/*.png (Türkçe)
Çalıştırma:  python scripts/16_readme_figures.py   (önce 13 ve 14. adımlar)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import (DATASET_PARQUET, FEATURES_PARQUET, FIGURES_DIR, LABEL, LABS, REPORTS_DIR, SEED,
                             SPLITS_CSV, VITALS)
from sepsisai.features import GROUP_LABELS_EN, feature_group, feature_label
from sepsisai.metrics import alarm_summary
from sepsisai.modeling import load_lgbm, shap_values

RESULTS_DIR = REPORTS_DIR / "results"
OUT_DIRS = {"en": FIGURES_DIR / "readme", "tr": FIGURES_DIR / "readme" / "tr"}

# Grafik kimliği: açık zemin, doğrulanmış kategorik palet
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, BLUE_LIGHT, ORANGE = "#2a78d6", "#86b6ef", "#eb6834"
GROUP_COLORS = {"Değer": "#2a78d6", "Ölçüm geçmişi": "#eb6834", "Vital trendi": "#1baf7a",
                "Lab farkı": "#6250d6", "Klinik skor": "#e34948", "Yatış": "#898781"}

TEXT = {
    "en": {
        "models": {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (no time features)",
                   "transformer": "Causal Transformer", "gru": "GRU", "logreg": "Logistic regression",
                   "sirs": "SIRS (clinical rule)"},
        "setups": {"internal": "Internal test\n(both hospitals)", "same_hospital": "A → A\n(same hospital)",
                   "external": "A → B\n(unseen hospital)"},
        "utility": "Normalized utility (1 = perfect timing, 0 = never alarm)",
        "results_note": "Filled dot: seed-42 model · light bar: 95% patient-level bootstrap CI · "
                        "hollow dot: reference (no CI)",
        "shift_title": "Trained on hospital A only: tested on A's held-out patients vs. unseen hospital B",
        "shift_a": "A → A (same hospital)", "shift_b": "A → B (unseen hospital)",
        "shortcut_title": "Share of septic patients among those still recorded",
        "shortcut_x": "Hour in ICU",
        "shortcut_overall": "Septic share across all patients: {}",
        "shortcut_point": "Hour {h}: {s}\n({n} patients still recorded)",
        "miss_title": "Most lab values are missing in most hours",
        "miss_x": "Share of ICU hours with no measurement",
        "miss_vital": "Vital sign (8)", "miss_lab": "Laboratory test (26)",
        "shap_title": "What LightGBM relies on: top 15 of 194 features",
        "shap_x": "Share of mean |SHAP| (internal test set)",
        "alarm_title": "Alarm trade-off (internal test): each point is a different threshold",
        "alarm_x": "Non-septic patients with at least one false alarm",
        "alarm_y": "Septic patients alarmed in the ideal window",
        "alarm_point": "chosen threshold\n{c} caught, {f} false-alarmed",
        "alarm_models": {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (no time features)"},
        "pct": lambda v, d=0: f"{v:.{d}f}%",
        "num": lambda v, d=2: f"{v:.{d}f}",
        "int": lambda v: f"{v:,}",
    },
    "tr": {
        "models": {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (zaman bilgisi yok)",
                   "transformer": "Nedensel Transformer", "gru": "GRU", "logreg": "Lojistik regresyon",
                   "sirs": "SIRS (klinik kural)"},
        "setups": {"internal": "İç test\n(iki hastane karışık)", "same_hospital": "A → A\n(aynı hastane)",
                   "external": "A → B\n(hiç görülmemiş hastane)"},
        "utility": "Normalize utility (1 = kusursuz zamanlama, 0 = hiç alarm vermemek)",
        "results_note": "Dolu nokta: tohum 42 modeli · açık mavi çubuk: %95 hasta bazlı bootstrap güven aralığı · "
                        "boş nokta: referans (güven aralığı hesaplanmadı)",
        "shift_title": "Sadece A hastanesinde eğitilen model: A'nın test hastaları ve hiç görülmemiş B hastanesi",
        "shift_a": "A → A (aynı hastane)", "shift_b": "A → B (hiç görülmemiş hastane)",
        "shortcut_title": "Hâlâ kayıtta olan hastalar arasında sepsis hastalarının oranı",
        "shortcut_x": "Yoğun bakımdaki saat",
        "shortcut_overall": "Tüm hastalarda sepsis oranı: {}",
        "shortcut_point": "{h}. saat: {s}\n({n} hasta kayıtta)",
        "miss_title": "Laboratuvar değerlerinin çoğu, saatlerin çoğunda ölçülmemiş",
        "miss_x": "Ölçüm yapılmayan yoğun bakım saatlerinin oranı",
        "miss_vital": "Vital bulgu (8)", "miss_lab": "Laboratuvar tahlili (26)",
        "shap_title": "LightGBM neye dayanıyor? 194 özellikten en önemli 15'i",
        "shap_x": "Ortalama |SHAP| içindeki pay (iç test seti)",
        "alarm_title": "Alarm dengesi (iç test): her nokta farklı bir eşik",
        "alarm_x": "En az bir yanlış alarm alan sepsis dışı hasta",
        "alarm_y": "İdeal pencerede alarm alan sepsis hastası",
        "alarm_point": "seçilen eşik\n{c} zamanında yakalandı,\n{f} yanlış alarm",
        "alarm_models": {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (zaman bilgisi yok)"},
        "pct": lambda v, d=0: f"%{v:.{d}f}".replace(".", ","),
        "num": lambda v, d=2: f"{v:.{d}f}".replace(".", ","),
        "int": lambda v: f"{v:,}".replace(",", "."),
    },
}
MODEL_ORDER = [("lgbm", True), ("lgbm_no_time", True), ("transformer", True), ("gru", True),
               ("logreg", False), ("sirs", False)]


def style(ax, grid_axis="x") -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, lang: str, name: str) -> None:
    OUT_DIRS[lang].mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[lang] / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pct_axis(axis, t) -> None:
    axis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["pct"](v)))


# ---------------------------------------------------------------- veri (bir kez hesaplanır)

def load_results():
    rob = json.loads((RESULTS_DIR / "08_robustness.json").read_text(encoding="utf-8"))
    iv = pd.DataFrame(rob["intervals"]).set_index(["test", "model"])
    base = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))
    return iv, base.set_index(["setup", "model"])["utility"], pd.DataFrame(rob["hospital_drop"]).set_index("model")


def stay_curve():
    d = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", LABEL])
    g = d.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "sepsis": g[LABEL].max().astype(bool)})
    hours = np.arange(0, 241)
    still = np.array([(p["n"] > h).sum() for h in hours])
    septic = np.array([(p["sepsis"] & (p["n"] > h)).sum() for h in hours])
    return hours, still, 100 * septic / still, 100 * p["sepsis"].mean()


def missing_share() -> pd.Series:
    d = pd.read_parquet(DATASET_PARQUET, columns=VITALS + LABS)
    return (100 * d.isna().mean()).sort_values()


def shap_share() -> pd.Series:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    booster = load_lgbm("lgbm_internal")
    data = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id"] + booster.feature_name())
    test = data[data["patient_id"].map(splits) == "test"]
    shap, _ = shap_values(booster, test.sample(60_000, random_state=SEED))
    mean_abs = shap.abs().mean()
    return (100 * mean_abs / mean_abs.sum()).sort_values(ascending=False).head(15)[::-1]


def alarm_curves() -> dict:
    pred = pd.read_parquet(RESULTS_DIR / "06_predictions_internal.parquet")
    out = {}
    for model in ["lgbm", "lgbm_no_time"]:
        s = pred[f"score_{model}"].to_numpy()
        pts = []
        for th in np.quantile(s, np.linspace(0.5, 0.999, 40)):
            m = alarm_summary(pred.assign(p=s >= th), "p")
            pts.append((m["yanlis_alarm_hasta_%"], m["zamaninda_yakalanan_%"]))
        m = alarm_summary(pred.assign(p=s >= pred[f"threshold_{model}"].iloc[0]), "p")
        out[model] = (np.array(pts), (m["yanlis_alarm_hasta_%"], m["zamaninda_yakalanan_%"]))
    return out


# ---------------------------------------------------------------- grafikler

def results_figure(lang, iv, base) -> None:
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor=SURFACE)
    y = np.arange(len(MODEL_ORDER))[::-1]
    for ax, setup in zip(axes, t["setups"]):
        style(ax)
        for yi, (key, has_ci) in zip(y, MODEL_ORDER):
            if has_ci:
                row = iv.loc[(setup, key)]
                ax.hlines(yi, row["alt_%95"], row["üst_%95"], color=BLUE_LIGHT, lw=4, capstyle="round")
                u = row["utility"]
                ax.plot(u, yi, "o", ms=9, color=BLUE, mec=SURFACE, mew=2)
            else:
                u = base.loc[(setup, key)]
                ax.plot(u, yi, "o", ms=8, mfc=SURFACE, mec=MUTED, mew=1.8)
            ax.annotate(t["num"](u), (u, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK_2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xlim(-0.08, 0.55)
        ax.set_title(t["setups"][setup], fontsize=10.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 1)))
    axes[0].set_yticks(y, [t["models"][k] for k, _ in MODEL_ORDER], fontsize=10, color=INK)
    axes[0].set_ylim(-0.7, len(MODEL_ORDER) - 0.3)
    axes[1].set_xlabel(t["utility"], fontsize=9.5, color=INK_2, labelpad=8)
    fig.text(0.01, 0.01, t["results_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, lang, "results.png")


def hospital_shift_figure(lang, iv, base, drops) -> None:
    t = TEXT[lang]
    keys = [k for k, _ in MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(9.5, 3.9), facecolor=SURFACE)
    style(ax)
    y = np.arange(len(keys))[::-1]
    for yi, key in zip(y, keys):
        if key in drops.index:
            a, b = iv.loc[("same_hospital", key), "utility"], iv.loc[("external", key), "utility"]
        else:
            a, b = base.loc[("same_hospital", key)], base.loc[("external", key)]
        ax.plot([b, a], [yi, yi], color=AXIS, lw=2.5, solid_capstyle="round", zorder=1)
        ax.plot(a, yi, "o", ms=10, color=BLUE, mec=SURFACE, mew=2, zorder=2)
        ax.plot(b, yi, "o", ms=10, color=ORANGE, mec=SURFACE, mew=2, zorder=2)
        ax.annotate(f"−{t['num'](a - b)}", (max(a, b), yi), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, [t["models"][k] for k in keys], fontsize=10, color=INK)
    ax.set_xlim(-0.05, 0.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 1)))
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel(t["utility"], fontsize=9.5, color=INK_2)
    ax.set_title(t["shift_title"], fontsize=11, color=INK, loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=BLUE, mec=SURFACE, label=t["shift_a"]),
               plt.Line2D([], [], marker="o", ls="", ms=9, color=ORANGE, mec=SURFACE, label=t["shift_b"])]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, lang, "hospital_shift.png")


def shortcut_figure(lang, hours, still, share, overall) -> None:
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.plot(hours, share, color=BLUE, lw=2)
    ax.axhline(overall, color=MUTED, lw=1, ls="--")
    ax.annotate(t["shortcut_overall"].format(t["pct"](overall, 1)), (240, overall),
                xytext=(0, -14), textcoords="offset points", ha="right", fontsize=9, color=INK_2)
    for h in [48, 72]:
        ax.plot(h, share[h], "o", ms=8, color=BLUE, mec=SURFACE, mew=2)
        ax.annotate(t["shortcut_point"].format(h=h, s=t["pct"](share[h]), n=t["int"](still[h])), (h, share[h]),
                    xytext=(10, -4 if h == 72 else 6), textcoords="offset points",
                    fontsize=9, color=INK, va="top" if h == 72 else "bottom")
    ax.set(xlim=(0, 240), ylim=(0, 100))
    ax.set_xticks(range(0, 241, 24))
    pct_axis(ax.yaxis, t)
    ax.set_xlabel(t["shortcut_x"], fontsize=9.5, color=INK_2)
    ax.set_title(t["shortcut_title"], fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    save(fig, lang, "shortcut.png")


def missingness_figure(lang, miss) -> None:
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(9, 7.2), facecolor=SURFACE)
    style(ax)
    colors = [BLUE if c in VITALS else ORANGE for c in miss.index]
    ax.barh([feature_label(c, lang) for c in miss.index], miss.values, color=colors, height=0.72)
    for i, v in enumerate(miss.values):
        ax.annotate(t["pct"](v), (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK_2)
    ax.set_xlim(0, 108)
    ax.tick_params(axis="y", labelsize=8.5, labelcolor=INK)
    pct_axis(ax.xaxis, t)
    ax.set_xlabel(t["miss_x"], fontsize=9.5, color=INK_2)
    ax.set_title(t["miss_title"], fontsize=11, color=INK, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, label=t["miss_vital"]),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE, label=t["miss_lab"])]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, lang, "missingness.png")


def shap_figure(lang, share) -> None:
    t = TEXT[lang]
    groups = [feature_group(f) for f in share.index]  # renkler Türkçe grup adına göre
    fig, ax = plt.subplots(figsize=(9, 5.6), facecolor=SURFACE)
    style(ax)
    ax.barh([feature_label(f, lang) for f in share.index], share.values,
            color=[GROUP_COLORS[g] for g in groups], height=0.7)
    for i, v in enumerate(share.values):
        ax.annotate(t["pct"](v, 1), (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK_2)
    ax.tick_params(axis="y", labelsize=9, labelcolor=INK)
    pct_axis(ax.xaxis, t)
    ax.set_xlabel(t["shap_x"], fontsize=9.5, color=INK_2)
    ax.set_title(t["shap_title"], fontsize=11, color=INK, loc="left")
    used = [g for g in GROUP_COLORS if g in groups]
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g],
                             label=GROUP_LABELS_EN[g] if lang == "en" else g) for g in used]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, lang, "shap.png")


def alarms_figure(lang, curves) -> None:
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    style(ax, grid_axis="both")
    for model, color in [("lgbm", BLUE), ("lgbm_no_time", ORANGE)]:
        pts, (fa, caught) = curves[model]
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2, label=t["alarm_models"][model])
        ax.plot(fa, caught, "o", ms=10, color=color, mec=SURFACE, mew=2)
        ax.annotate(t["alarm_point"].format(c=t["pct"](caught), f=t["pct"](fa)), (fa, caught),
                    xytext=(14, -52) if model == "lgbm" else (-160, 10), textcoords="offset points",
                    fontsize=8.5, color=INK_2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set(xlim=(0, 90), ylim=(0, 100))
    pct_axis(ax.xaxis, t)
    pct_axis(ax.yaxis, t)
    ax.set_xlabel(t["alarm_x"], fontsize=9.5, color=INK_2)
    ax.set_ylabel(t["alarm_y"], fontsize=9.5, color=INK_2)
    ax.set_title(t["alarm_title"], fontsize=11, color=INK, loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, lang, "alarms.png")


if __name__ == "__main__":
    iv, base, drops = load_results()
    curve = stay_curve()
    miss = missing_share()
    shap = shap_share()
    alarms = alarm_curves()
    for lang in ["en", "tr"]:
        results_figure(lang, iv, base)
        hospital_shift_figure(lang, iv, base, drops)
        shortcut_figure(lang, *curve)
        missingness_figure(lang, miss)
        shap_figure(lang, shap)
        alarms_figure(lang, alarms)
    print(f"Kaydedildi: {OUT_DIRS['en']} ve {OUT_DIRS['tr']} (her birinde 6 grafik)")
