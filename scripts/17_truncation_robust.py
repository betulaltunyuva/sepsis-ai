"""Kısayolun etkisini ölçmek: kayıt kesilmesinden etkilenmeyen değerlendirme.

Sorun (bkz. reports/06_aciklanabilirlik.md): sepsis olmayan hastaların kayıtlarının %99,4'ü 60 saatten kısa,
sepsis hastalarınınki ise sepsis anından ~3 saat sonrasına kadar sürüyor. İleri saatlerde "hâlâ kayıtta olmak"
sepsisi ele veriyor; model bunu gerçek bir yoğun bakımda kullanamaz.

İki ölçüm:
  1) Zaman ufku: her hastanın sadece ilk H saati değerlendirilir (H = 24, 36, 48, 60, tam kayıt).
     Eşik her ufukta doğrulama setinin aynı ufkunda yeniden seçilir. Kısa ufuklarda sepsis olmayan hastalar da
     kayıtta olduğu için kısayol çalışamaz.
  2) Saat katmanlı AUROC: ayırt etme gücü aynı saat aralığındaki saatler arasında ölçülür; "kaç saattir yatıyor"
     bilgisi nötrleşir. Referans: sadece saate bakan "model" (her katmanda ~0,5 beklenir).

48 saatlik ufukta modeller hasta bazlı eşleştirilmiş bootstrap ile karşılaştırılır.

Çıktı: reports/results/09_truncation.json, reports/figures/kisayol_ufuk.png, reports/figures/kisayol_katmanli_auroc.png
       (rapor: scripts/18_report_truncation.py)
Çalıştırma:  python scripts/17_truncation_robust.py   (~10 dk; derin modellerin tahmini dahil)
"""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from sepsisai.config import (DATASET_PARQUET, FEATURES_PARQUET, FIGURES_DIR, LABEL, MODELS_DIR, REPORTS_DIR,
                             SPLITS_CSV)
from sepsisai.deep import MODELS as DEEP_MODELS
from sepsisai.deep_training import predict
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import load_lgbm
from sepsisai.sequences import Normalizer, build_inputs, patient_slices
from sepsisai.stats import bootstrap_utility, compare, summarize

RESULTS_DIR = REPORTS_DIR / "results"
HORIZONS = [24, 36, 48, 60, None]          # None = tam kayıt
MAIN_HORIZON = 48
HOUR_BINS = [0, 12, 24, 36, 48, 60, 10_000]
MODELS = ["sirs", "lgbm", "lgbm_no_time", "gru", "transformer"]
NAMES = {"sirs": "SIRS (klinik kural)", "lgbm": "LightGBM", "lgbm_no_time": "LightGBM (zaman bilgisi yok)",
         "gru": "GRU", "transformer": "Nedensel Transformer", "hour_only": "Sadece saat (referans)"}
SETUP_NAMES = {"internal": "İç test", "external": "A → B"}
COLORS = {"lgbm": "#2a78d6", "lgbm_no_time": "#eb6834", "transformer": "#1baf7a", "gru": "#eda100",
          "sirs": "#e87ba4"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def horizon_label(h) -> str:
    return "tam kayıt" if h is None else f"ilk {h} sa"


def collect_scores(raw, features, inputs, masks_tr, masks) -> dict:
    """Bir düzen için tüm modellerin val ve test skorları: {model: {'va': array, 'te': array}}."""
    out = {"sirs": {k: features.loc[m, "sirs"].to_numpy() for k, m in masks.items()}}
    for model in ["lgbm", "lgbm_no_time"]:
        booster = load_lgbm(f"{model}_{masks_tr[0]}")
        cols = booster.feature_name()
        out[model] = {k: booster.predict(features.loc[m, cols]) for k, m in masks.items()}
    norm = Normalizer().fit(inputs[masks_tr[1]])
    pids = raw["patient_id"].to_numpy()
    X = {k: norm.transform(inputs[m]) for k, m in masks.items()}
    slices = {k: patient_slices(pids[m]) for k, m in masks.items()}
    for model in ["gru", "transformer"]:
        net = DEEP_MODELS[model](d_in=X["va"].shape[1])
        net.load_state_dict(torch.load(MODELS_DIR / f"{model}_{masks_tr[0]}.pt"))
        out[model] = {k: predict(net, X[k], slices[k]) for k in masks}
    return out


def evaluate_horizon(va, te, s_va, s_te, horizon, model):
    """Ufka göre kes, eşiği val'de seç, test'te ölç. Döndürür: utility, AUROC, alarm vektörü, scorer."""
    mva = np.ones(len(va), bool) if horizon is None else (va["hour"] < horizon).to_numpy()
    mte = np.ones(len(te), bool) if horizon is None else (te["hour"] < horizon).to_numpy()
    v, t = va[mva].reset_index(drop=True), te[mte].reset_index(drop=True)
    thresholds = [1, 2, 3, 4] if model == "sirs" else None
    th, _ = best_threshold(v.assign(s=s_va[mva]), "s", thresholds=thresholds)
    scorer = UtilityScorer(t)
    pred = s_te[mte] >= th
    return scorer(pred), roc_auc_score(t[LABEL], s_te[mte]), pred, scorer


def stratified_auroc(te, scores_te) -> pd.DataFrame:
    rows = []
    bins = pd.cut(te["hour"], HOUR_BINS, right=False)
    for b in bins.cat.categories:
        m = (bins == b).to_numpy()
        y = te.loc[m, LABEL]
        if y.nunique() < 2:
            continue
        row = {"saat_aralığı": f"{int(b.left)}–{int(b.right)}" if b.right < 10_000 else f"{int(b.left)}+",
               "pozitif_saat_%": 100 * y.mean(), "hour_only": roc_auc_score(y, te.loc[m, "hour"])}
        for model, s in scores_te.items():
            row[model] = roc_auc_score(y, s[m])
        rows.append(row)
    return pd.DataFrame(rows)


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def horizon_figure(hz: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=SURFACE)
    xs = list(range(len(HORIZONS)))
    for ax, setup in zip(axes, SETUP_NAMES):
        style(ax)
        d = hz[hz["setup"] == setup]
        for model in MODELS:
            y = [d[(d["model"] == model) & (d["horizon"] == horizon_label(h))]["utility"].iloc[0] for h in HORIZONS]
            ax.plot(xs, y, "-o", color=COLORS[model], lw=2, ms=6, mec=SURFACE, mew=1.5, label=NAMES[model])
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(xs, [horizon_label(h) for h in HORIZONS])
        ax.set_title(SETUP_NAMES[setup], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Değerlendirilen zaman ufku (her hastanın ilk H saati)", fontsize=9.5, color=INK_2)
    axes[0].set_ylabel("Normalize utility", fontsize=9.5, color=INK_2)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.suptitle("Ufuk uzadıkça skor nasıl değişiyor? (eşik her ufukta doğrulama setinde yeniden seçildi)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "kisayol_ufuk.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def stratified_figure(st: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=SURFACE)
    for ax, setup in zip(axes, SETUP_NAMES):
        style(ax)
        d = st[st["setup"] == setup]
        xs = list(range(len(d)))
        for model in MODELS:
            ax.plot(xs, d[model], "-o", color=COLORS[model], lw=2, ms=6, mec=SURFACE, mew=1.5, label=NAMES[model])
        ax.plot(xs, d["hour_only"], "--", color=MUTED, lw=1.5, label=NAMES["hour_only"])
        ax.axhline(0.5, color=AXIS, lw=1)
        ax.set_xticks(xs, d["saat_aralığı"])
        ax.set_ylim(0.4, 0.95)
        ax.set_title(SETUP_NAMES[setup], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Yoğun bakımdaki saat aralığı", fontsize=9.5, color=INK_2)
    axes[0].set_ylabel("Aynı saat aralığında AUROC", fontsize=9.5, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("Saat sabit tutulunca modeller hastaları ne kadar ayırt ediyor?", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES_DIR / "kisayol_katmanli_auroc.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    start = time.time()
    raw = pd.read_parquet(DATASET_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    split = raw["patient_id"].map(splits["split"]).to_numpy()
    hosp = raw["hospital"].astype(str).to_numpy()
    lgbm_cols = load_lgbm("lgbm_internal").feature_name()
    features = pd.read_parquet(FEATURES_PARQUET, columns=list(dict.fromkeys(["sirs"] + lgbm_cols)))
    inputs = build_inputs(raw)

    setups = {
        # (model adı eki, normalizasyonun öğrenildiği train satırları), {val, test}
        "internal": (("internal", split == "train"), {"va": split == "val", "te": split == "test"}),
        "external": (("external", (hosp == "A") & (split == "train")),
                     {"va": (hosp == "A") & (split == "val"), "te": hosp == "B"}),
    }

    hz_rows, st_frames, intervals, comparisons, windows = [], [], [], [], []
    for setup, (tr, masks) in setups.items():
        scores = collect_scores(raw, features, inputs, tr, masks)
        va = raw.loc[masks["va"], ["patient_id", "hour", LABEL]].reset_index(drop=True)
        te = raw.loc[masks["te"], ["patient_id", "hour", LABEL]].reset_index(drop=True)
        print(f"{setup}: skorlar hazır ({(time.time() - start) / 60:.1f} dk)", flush=True)

        for h in HORIZONS:
            preds, scorer = {}, None
            for model in MODELS:
                u, auc, pred, scorer = evaluate_horizon(va, te, scores[model]["va"], scores[model]["te"], h, model)
                hz_rows.append({"setup": setup, "horizon": horizon_label(h), "model": model,
                                "utility": u, "auroc": auc})
                preds[model] = pred
            t = te if h is None else te[te["hour"] < h]
            per = t.groupby("patient_id")[LABEL].max()
            windows.append({"setup": setup, "horizon": horizon_label(h), "hasta": len(per),
                            "sepsis_hasta_%": 100 * per.mean(), "pozitif_saat_%": 100 * t[LABEL].mean()})
            if h == MAIN_HORIZON:
                boot = bootstrap_utility(scorer, preds)
                summ = summarize(boot, {m: scorer(p) for m, p in preds.items()})
                intervals += [{"setup": setup, "model": m, **r} for m, r in summ.to_dict("index").items()]
                comparisons += [{"setup": setup, "a": a, "b": b, **compare(boot, a, b)}
                                for a, b in [("lgbm", "lgbm_no_time"), ("lgbm", "transformer"),
                                             ("transformer", "lgbm_no_time"), ("lgbm", "sirs")]]
            print(f"  {horizon_label(h):10s} "
                  + "  ".join(f"{r['model']}={r['utility']:.3f}" for r in hz_rows[-len(MODELS):]), flush=True)

        st = stratified_auroc(te, {m: scores[m]["te"] for m in MODELS})
        st_frames.append(st.assign(setup=setup))

    hz = pd.DataFrame(hz_rows)
    st = pd.concat(st_frames, ignore_index=True)
    out = {"horizons": hz_rows, "windows": windows, "stratified_auroc": st.to_dict("records"),
           "intervals_h48": intervals, "comparisons_h48": comparisons}
    (RESULTS_DIR / "09_truncation.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    horizon_figure(hz)
    stratified_figure(st)
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {RESULTS_DIR / '09_truncation.json'}")


if __name__ == "__main__":
    main()
