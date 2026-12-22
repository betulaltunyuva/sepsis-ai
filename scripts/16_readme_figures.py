"""README figures in English, plus Turkish versions for the Turkish paper (paper/SepsisAI_paper.tr.md).

The same ten figures are made in both languages:
  results.png                 utility of the models in the three setups, with 95% confidence intervals
  hospital_shift.png          the same A model: A's test patients and hospital B
  shortcut.png                sepsis rate among the patients still recorded (the dataset shortcut)
  missingness.png             missing data by variable
  shap.png                    LightGBM's 15 most important features (SHAP)
  alarms.png                  trade-off between false alarms and on-time detection
  truncation_horizon.png      utility by horizon (impact of the shortcut)
  truncation_stratified.png   hour-stratified AUROC (impact of the shortcut)
  shortcut_free.png           shortcut-free training: four LightGBM variants, first 48 hours
  adaptation.png              hospital adaptation: utility and AUROC by the number of patients used from B

Output: reports/figures/readme/*.png (English), reports/figures/readme/tr/*.png (Turkish)
Run:  python scripts/16_readme_figures.py   (after steps 13, 14, 17, 19 and 21)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import (
    DATASET_PARQUET,
    FEATURES_PARQUET,
    FIGURES_DIR,
    LABEL,
    LABS,
    REPORTS_DIR,
    SEED,
    SPLITS_CSV,
    VITALS,
)
from sepsisai.features import GROUP_LABELS_TR, feature_group, feature_label
from sepsisai.metrics import alarm_summary
from sepsisai.modeling import load_lgbm, shap_values

RESULTS_DIR = REPORTS_DIR / "results"
OUT_DIRS = {"en": FIGURES_DIR / "readme", "tr": FIGURES_DIR / "readme" / "tr"}

# Chart style: light background, a checked categorical palette
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, BLUE_LIGHT, ORANGE = "#2a78d6", "#86b6ef", "#eb6834"
GROUP_COLORS = {"Value": "#2a78d6", "Measurement history": "#eb6834", "Vital trend": "#1baf7a",
                "Lab change": "#6250d6", "Clinical score": "#e34948", "Admission": "#898781"}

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
        "trunc_setups": {"internal": "Internal test", "external": "A → B (unseen hospital)"},
        "trunc_horizons": ["first 24 h", "first 36 h", "first 48 h", "first 60 h", "full record"],
        "trunc_title": "Utility when only each patient's first H hours are evaluated "
                       "(threshold re-tuned per horizon)",
        "trunc_x": "Evaluated horizon",
        "strat_title": "Discrimination with time held constant: AUROC within each ICU-hour band",
        "strat_x": "Hours in ICU", "strat_y": "AUROC within band", "hour_only": "Hour only (reference)",
        "sf_variants": {"lgbm": "Full records, all features (current)", "lgbm_no_time": "Full records, no time features",
                        "lgbm_h48": "Trained on first 48 h", "lgbm_h48_no_time": "Trained on first 48 h, no time features"},
        "sf_tests": {"internal": "Internal test", "same_hospital": "A → A", "external": "A → B"},
        "sf_title": "Shortcut-free training: utility on each patient's first 48 hours",
        "sf_x": "Normalized utility, first 48 h (threshold tuned on the validation set's first 48 h)",
        "sf_note": "Diamond: mean of 3 seeds · faint dots: individual seeds · dashed line: SIRS · "
                   "panels use different x-scales",
        "ad_strategies": {"no_adapt": "No adaptation (A threshold)", "threshold": "Threshold only (tuned on B)",
                          "finetune": "Fine-tuning (A model + B data)", "b_only": "B-only model",
                          "sirs": "SIRS (threshold tuned on B)"},
        "ad_title": "Hospital adaptation: how much data from hospital B is needed? (line: mean of 5 repeats, "
                    "band: ±1 std)",
        "ad_x": "Hospital-B patients used (log scale)", "ad_u": "Normalized utility (B test, first 48 h)",
        "ad_a": "AUROC (B test, first 48 h)",
        "ad_note": "In AUROC, \"no adaptation\" and \"threshold only\" coincide (the model does not change)",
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
        "trunc_setups": {"internal": "İç test", "external": "A → B (hiç görülmemiş hastane)"},
        "trunc_horizons": ["ilk 24 sa", "ilk 36 sa", "ilk 48 sa", "ilk 60 sa", "tam kayıt"],
        "trunc_title": "Her hastanın sadece ilk H saati değerlendirilince utility (eşik her ufukta yeniden seçildi)",
        "trunc_x": "Değerlendirilen zaman ufku",
        "strat_title": "Saat sabitken ayırt etme gücü: her yoğun bakım saati diliminde AUROC",
        "strat_x": "Yoğun bakımdaki saat", "strat_y": "Dilim içinde AUROC", "hour_only": "Sadece saat (referans)",
        "sf_variants": {"lgbm": "Tam kayıt, tüm özellikler (mevcut)", "lgbm_no_time": "Tam kayıt, zaman bilgisi yok",
                        "lgbm_h48": "İlk 48 sa ile eğitim", "lgbm_h48_no_time": "İlk 48 sa ile eğitim, zaman bilgisi yok"},
        "sf_tests": {"internal": "İç test", "same_hospital": "A → A", "external": "A → B"},
        "sf_title": "Kısayola dayanamayan eğitim: her hastanın ilk 48 saatinde utility",
        "sf_x": "Normalize utility, ilk 48 sa (eşik doğrulama setinin ilk 48 saatinde seçildi)",
        "sf_note": "Elmas: 3 tohumun ortalaması · soluk noktalar: tek tek tohumlar · kesikli çizgi: SIRS · "
                   "panellerin yatay ölçekleri farklı",
        "ad_strategies": {"no_adapt": "Uyarlama yok (A eşiği)", "threshold": "Sadece eşik (B'de seçildi)",
                          "finetune": "İnce ayar (A modeli + B verisi)", "b_only": "Sadece B modeli",
                          "sirs": "SIRS (eşik B'de seçildi)"},
        "ad_title": "Hastaneye uyarlama: B'den ne kadar veri gerekiyor? (çizgi: 5 tekrarın ortalaması, bant: ±1 std)",
        "ad_x": "B hastanesinden kullanılan hasta sayısı (log ölçek)",
        "ad_u": "Normalize utility (B test, ilk 48 sa)", "ad_a": "AUROC (B test, ilk 48 sa)",
        "ad_note": "AUROC'ta \"uyarlama yok\" ve \"sadece eşik\" aynı (model değişmiyor)",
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


# ---------------------------------------------------------------- data (computed once)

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
            pts.append((m["false_alarm_%"], m["timely_%"]))
        m = alarm_summary(pred.assign(p=s >= pred[f"threshold_{model}"].iloc[0]), "p")
        out[model] = (np.array(pts), (m["false_alarm_%"], m["timely_%"]))
    return out


# ---------------------------------------------------------------- figures

def results_figure(lang, iv, base) -> None:
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor=SURFACE)
    y = np.arange(len(MODEL_ORDER))[::-1]
    for ax, setup in zip(axes, t["setups"]):
        style(ax)
        for yi, (key, has_ci) in zip(y, MODEL_ORDER):
            if has_ci:
                row = iv.loc[(setup, key)]
                ax.hlines(yi, row["lower_95"], row["upper_95"], color=BLUE_LIGHT, lw=4, capstyle="round")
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
    groups = [feature_group(f) for f in share.index]  # colors keyed by the (English) group name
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
                             label=g if lang == "en" else GROUP_LABELS_TR[g]) for g in used]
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


TRUNC_MODELS = {"lgbm": BLUE, "lgbm_no_time": ORANGE, "transformer": "#1baf7a", "gru": "#eda100",
                "sirs": "#e87ba4"}
TRUNC_HORIZON_KEYS = ["first 24 h", "first 36 h", "first 48 h", "first 60 h", "full record"]


def truncation_figures(lang) -> None:
    """From 09_truncation.json: utility by horizon and hour-stratified AUROC (scripts/17)."""
    t = TEXT[lang]
    r = json.loads((RESULTS_DIR / "09_truncation.json").read_text(encoding="utf-8"))
    hz, st = pd.DataFrame(r["horizons"]), pd.DataFrame(r["stratified_auroc"])
    names = {**t["models"], "hour_only": t["hour_only"]}

    for kind in ["horizon", "stratified"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=SURFACE)
        for ax, setup in zip(axes, t["trunc_setups"]):
            style(ax, grid_axis="both")
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_color(AXIS)
            if kind == "horizon":
                d = hz[hz["setup"] == setup]
                xs, ticks = range(len(TRUNC_HORIZON_KEYS)), t["trunc_horizons"]
                for m, color in TRUNC_MODELS.items():
                    y = [d[(d["model"] == m) & (d["horizon"] == h)]["utility"].iloc[0] for h in TRUNC_HORIZON_KEYS]
                    ax.plot(xs, y, "-o", color=color, lw=2, ms=6, mec=SURFACE, mew=1.5, label=names[m])
                ax.axhline(0, color=AXIS, lw=1)
                ax.axvspan(-0.3, 2.3, color=GRID, alpha=0.35, lw=0)
                ax.set_xlabel(t["trunc_x"], fontsize=9.5, color=INK_2)
            else:
                d = st[st["setup"] == setup]
                xs, ticks = range(len(d)), list(d["hour_range"])
                for m, color in TRUNC_MODELS.items():
                    ax.plot(xs, d[m], "-o", color=color, lw=2, ms=6, mec=SURFACE, mew=1.5, label=names[m])
                ax.plot(xs, d["hour_only"], "--", color=MUTED, lw=1.5, label=names["hour_only"])
                ax.axhline(0.5, color=AXIS, lw=1)
                ax.set_ylim(0.4, 0.9)
                ax.set_xlabel(t["strat_x"], fontsize=9.5, color=INK_2)
            ax.set_xticks(list(xs), ticks)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 1)))
            ax.set_title(t["trunc_setups"][setup], fontsize=10.5, color=INK, loc="left")
        axes[0].set_ylabel("Normalized utility" if kind == "horizon" and lang == "en" else
                           "Normalize utility" if kind == "horizon" else t["strat_y"], fontsize=9.5, color=INK_2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
        fig.suptitle(t["trunc_title"] if kind == "horizon" else t["strat_title"], fontsize=11, color=INK,
                     x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        save(fig, lang, f"truncation_{kind}.png")


SF_COLORS = {"lgbm": BLUE, "lgbm_no_time": ORANGE, "lgbm_h48": "#1baf7a", "lgbm_h48_no_time": "#6250d6"}


def shortcut_free_figure(lang) -> None:
    """From 10_shortcut_free.json: utility of the four LightGBM variants in the first 48 hours (scripts/19)."""
    t = TEXT[lang]
    r = json.loads((RESULTS_DIR / "10_shortcut_free.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"])
    rows = rows[rows["horizon"] == "first 48 h"]
    sirs = pd.DataFrame(r["intervals_h48"]).query("variant == 'sirs'").set_index("test")["utility"]
    variants = list(t["sf_variants"])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True, facecolor=SURFACE)
    y = np.arange(len(variants))[::-1]
    for ax, test in zip(axes, t["sf_tests"]):
        style(ax)
        for yi, v in zip(y, variants):
            u = rows[(rows["test"] == test) & (rows["variant"] == v)]["utility"].to_numpy()
            ax.plot(u, [yi] * len(u), "o", ms=6, color=SF_COLORS[v], alpha=0.45, mec="none")
            ax.plot(u.mean(), yi, "D", ms=9, color=SF_COLORS[v], mec=SURFACE, mew=1.5)
            ax.annotate(t["num"](u.mean(), 3), (u.mean(), yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK_2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.axvline(sirs[test], color=MUTED, lw=1.2, ls="--")
        ax.annotate("SIRS", (sirs[test], len(variants) - 0.55), xytext=(3, 0), textcoords="offset points",
                    fontsize=8, color=MUTED, va="center")
        ax.set_title(t["sf_tests"][test], fontsize=10.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    axes[0].set_yticks(y, [t["sf_variants"][v] for v in variants], fontsize=9.5, color=INK)
    axes[0].set_ylim(-0.6, len(variants) - 0.4)
    axes[1].set_xlabel(t["sf_x"], fontsize=9, color=INK_2, labelpad=8)
    fig.text(0.01, 0.01, t["sf_note"], fontsize=8, color=MUTED)
    fig.suptitle(t["sf_title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, lang, "shortcut_free.png")


AD_COLORS = {"no_adapt": MUTED, "threshold": ORANGE, "finetune": BLUE, "b_only": "#1baf7a", "sirs": "#e87ba4"}


def adaptation_figure(lang) -> None:
    """From 11_adaptation.json: utility and AUROC by the number of patients used from B (scripts/21)."""
    t = TEXT[lang]
    r = json.loads((RESULTS_DIR / "11_adaptation.json").read_text(encoding="utf-8"))
    rows, sizes = pd.DataFrame(r["rows"]), r["sample_sizes"]
    agg = rows.groupby(["strategy", "n"])[["utility", "auroc"]].agg(["mean", "std"])
    n_fmt = (lambda n: f"{n:,}") if lang == "en" else (lambda n: f"{n:,}".replace(",", "."))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    for ax, metric, ylabel in [(axes[0], "utility", t["ad_u"]), (axes[1], "auroc", t["ad_a"])]:
        style(ax, grid_axis="both")
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(AXIS)
        for s, color in AD_COLORS.items():
            d = agg.loc[s].reindex(sizes)
            mean, std = d[(metric, "mean")], d[(metric, "std")].fillna(0)
            ls = "--" if s in ("no_adapt", "sirs") else "-"
            ax.plot(sizes, mean, ls, marker="o", ms=5, color=color, lw=2, mec=SURFACE, mew=1.2,
                    label=t["ad_strategies"][s])
            ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [n_fmt(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel(t["ad_x"], fontsize=9.5, color=INK_2)
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK_2)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle(t["ad_title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.5, 0.005, t["ad_note"], fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, lang, "adaptation.png")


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
        truncation_figures(lang)
        shortcut_free_figure(lang)
        adaptation_figure(lang)
    print(f"Kaydedildi: {OUT_DIRS['en']} ve {OUT_DIRS['tr']} (her birinde 10 grafik)")
