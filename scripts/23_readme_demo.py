"""README demo animation: an hour-by-hour replay of one septic patient from the test set.

A small animated summary of the dashboard's "Patient timeline" tab. The model (internal test, all features, raw
score) gives a new risk every hour; when the threshold is crossed the alarm goes off. The card on the right shows that
hour's risk and the three reasons that raise it most according to SHAP.

The patient is chosen by rule (not by hand): a septic patient from the internal test set with a 36–72 hour stay,
whose first alarm comes 5–9 hours before clinical sepsis onset, with no alarm before the ideal window, and with the
most complete vital-sign measurements.

Output: assets/demo.gif (English), assets/demo_tr.gif (Turkish)
Run:  python scripts/23_readme_demo.py   (after steps 06, 08 and 13)
"""

import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL, REPORTS_DIR, ROOT
from sepsisai.features import feature_label
from sepsisai.modeling import load_lgbm, shap_values

RESULTS_DIR = REPORTS_DIR / "results"
OUT = {"en": ROOT / "assets" / "demo.gif", "tr": ROOT / "assets" / "demo_tr.gif"}
MODEL, SETUP = "lgbm", "internal"

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, RED, GREEN = "#2a78d6", "#eb6834", "#d64545", "#1baf7a"

TEXT = {
    "en": {
        "risk": "Sepsis risk (LightGBM)", "threshold": "alarm threshold", "onset": "clinical sepsis",
        "window": "ideal alarm window", "hr": "Heart rate (bpm)", "temp": "Temperature (°C)",
        "hour": "Hour in ICU", "patient": "Held-out test patient", "now": "Hour", "score": "risk",
        "alarm": "ALARM", "quiet": "monitoring", "reasons": "Top reasons right now (SHAP)",
        "lead": "{h} h before clinical sepsis", "not_measured": "not measured",
        "age": "{age} y, {sex}", "sex": {0: "female", 1: "male"},
    },
    "tr": {
        "risk": "Sepsis riski (LightGBM)", "threshold": "alarm eşiği", "onset": "klinik sepsis",
        "window": "ideal alarm penceresi", "hr": "Nabız (atım/dk)", "temp": "Ateş (°C)",
        "hour": "Yoğun bakımdaki saat", "patient": "Test setinden bir hasta", "now": "Saat", "score": "risk",
        "alarm": "ALARM", "quiet": "izleniyor", "reasons": "Şu anki en güçlü nedenler (SHAP)",
        "lead": "klinik sepsisten {h} sa önce", "not_measured": "ölçülmedi",
        "age": "{age} yaş, {sex}", "sex": {0: "kadın", 1: "erkek"},
    },
}


def pick_patient(pred: pd.DataFrame, threshold: float, raw: pd.DataFrame) -> str:
    pred = pred.assign(alarm=pred[f"score_{MODEL}"] >= threshold)
    g = pred.groupby("patient_id", sort=False)
    s = pd.DataFrame({"n": g.size(), "septic": g[LABEL].max().astype(bool)})
    s["t_sepsis"] = pred[pred[LABEL] == 1].groupby("patient_id")["hour"].min() + 6
    s["first_alarm"] = pred[pred["alarm"]].groupby("patient_id")["hour"].min()
    s["lead"] = s["t_sepsis"] - s["first_alarm"]
    cand = s[s["septic"] & s["n"].between(36, 72) & s["lead"].between(5, 9)].copy()
    complete = raw[raw["patient_id"].isin(cand.index)].groupby("patient_id")[["HR", "Resp", "Temp"]].count()
    cand["completeness"] = complete["HR"] / cand["n"] + complete["Resp"] / cand["n"] + 3 * complete["Temp"] / cand["n"]
    return cand.sort_values(["completeness", "n"], ascending=False).index[0]


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def fmt_value(v, t) -> str:
    return t["not_measured"] if pd.isna(v) else f"{v:.3g}"


def render(lang: str, upto: int, d: dict) -> Image.Image:
    t = TEXT[lang]
    n, ts, th = d["n"], d["t_sepsis"], d["threshold"]
    pred, raw = d["pred"], d["raw"]
    p, r = pred[pred["hour"] <= upto], raw[raw["hour"] <= upto]

    fig = plt.figure(figsize=(10, 4.6), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, width_ratios=[2.6, 1], height_ratios=[1.5, 1, 1], hspace=0.28, wspace=0.06,
                          left=0.06, right=0.985, top=0.9, bottom=0.11)
    ax_risk, ax_v1, ax_v2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[2, 0])
    card = fig.add_subplot(gs[:, 1])

    for ax in (ax_risk, ax_v1, ax_v2):
        style(ax)
        ax.set_xlim(-0.5, n - 0.5)
        ax.axvspan(ts - 12, ts + 3, color=GREEN, alpha=0.10, lw=0)
        ax.axvline(ts, color=RED, lw=1.6)
        ax.axvline(upto, color=INK_2, lw=0.8, ls=":")
    for ax in (ax_risk, ax_v1):
        ax.tick_params(labelbottom=False)

    ymax = max(pred["score"].max() * 1.15, th * 2)
    ax_risk.set_ylim(0, ymax)
    ax_risk.axhline(th, color=MUTED, ls="--", lw=1)
    ax_risk.text(0.5, th + ymax * 0.03, t["threshold"], color=MUTED, fontsize=8, va="bottom")
    ax_risk.text(ts - 0.4, ymax * 0.97, t["onset"], color=RED, fontsize=8, ha="right", va="top", fontweight="bold")
    ax_risk.text(ts - 12 + 0.4, ymax * 0.55, t["window"], color="#13865d", fontsize=8, ha="left", va="center")
    ax_risk.fill_between(p["hour"], 0, p["score"], color=RED, alpha=0.12, lw=0)
    ax_risk.plot(p["hour"], p["score"], color=RED, lw=2.2)
    al = p[p["alarm"]]
    ax_risk.plot(al["hour"], al["score"], "^", ms=7, color="#7b241c", mec="white", mew=0.8)
    ax_risk.set_title(t["risk"], loc="left", fontsize=10, color=INK, fontweight="bold", pad=4)

    v = r[["hour", "HR"]].dropna()
    ax_v1.plot(v["hour"], v["HR"], "-o", color=BLUE, lw=1.5, ms=2.6)
    ax_v1.set_ylim(raw["HR"].min() - 8, raw["HR"].max() + 12)
    ax_v1.text(0.005, 0.95, t["hr"], transform=ax_v1.transAxes, fontsize=7.5, color=INK_2, va="top")
    v = r[["hour", "Temp"]].dropna()
    ax_v2.plot(v["hour"], v["Temp"], "-o", color=ORANGE, lw=1.5, ms=2.6)
    tmin, tmax = raw["Temp"].min(), raw["Temp"].max()
    ax_v2.set_ylim(tmin - 0.4, tmax + 0.4)
    ax_v2.text(0.005, 0.95, t["temp"], transform=ax_v2.transAxes, fontsize=7.5, color=INK_2, va="top")
    ax_v2.set_xlabel(t["hour"], fontsize=8.5, color=INK_2)

    # status card
    card.set_axis_off()
    card.set_xlim(0, 1)
    card.set_ylim(0, 1)
    now = pred[pred["hour"] == upto].iloc[0]
    alarm = bool(now["alarm"])
    card.add_patch(plt.Rectangle((0.03, 0.005), 0.93, 0.99, transform=card.transAxes, facecolor="white",
                                 edgecolor=GRID, lw=1.2, clip_on=False))
    card.text(0.09, 0.93, t["patient"], fontsize=8.5, color=MUTED)
    card.text(0.09, 0.86, d["who"], fontsize=9.5, color=INK, fontweight="bold")
    card.text(0.09, 0.74, f"{t['now']} {upto}", fontsize=17, color=INK, fontweight="bold")
    card.text(0.09, 0.66, f"{t['score']} {now['score']:.3f}", fontsize=10, color=INK_2)
    badge_color = RED if alarm else "#e9f6f0"
    card.add_patch(plt.Rectangle((0.52, 0.645), 0.41, 0.115, facecolor=badge_color, edgecolor="none"))
    card.text(0.725, 0.70, t["alarm"] if alarm else t["quiet"], fontsize=11 if alarm else 9.5,
              color="white" if alarm else "#13865d", fontweight="bold", ha="center", va="center")
    if d["first_alarm"] is not None and upto >= d["first_alarm"]:
        card.text(0.09, 0.575, "▲ " + t["lead"].format(h=int(ts - d["first_alarm"])), fontsize=8.5,
                  color="#7b241c", fontweight="bold")
    card.text(0.09, 0.47, t["reasons"], fontsize=8.5, color=MUTED)
    shap_row, x_row = d["shap"].loc[upto], d["X"].loc[upto]
    top = shap_row.sort_values(ascending=False).head(3)
    y = 0.40
    for feat, val in top.items():
        lines = textwrap.wrap(feature_label(feat, lang), 27)[:2]
        card.text(0.09, y, f"{val:+.2f}", fontsize=8.5, color=RED if val > 0 else BLUE, fontweight="bold")
        for line in lines:
            card.text(0.27, y, line, fontsize=8, color=INK)
            y -= 0.045
        card.text(0.27, y, f"= {fmt_value(x_row[feat], t)}", fontsize=7.6, color=MUTED)
        y -= 0.075

    buf = io.BytesIO()
    fig.savefig(buf, dpi=80, facecolor=SURFACE)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    policies = pd.read_json(RESULTS_DIR / "06_alarm_policies.json")
    threshold = float(policies.query(
        "setup == @SETUP and model == @MODEL and policy == 'raw' and rule == 'best_utility'")["threshold"].iloc[0])
    pred_all = pd.read_parquet(RESULTS_DIR / f"06_predictions_{SETUP}.parquet")
    raw_all = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hour", "HR", "Resp", "Temp"],
                              filters=[("patient_id", "in", pred_all["patient_id"].unique().tolist())])
    pid = pick_patient(pred_all, threshold, raw_all)

    pred = pred_all[pred_all["patient_id"] == pid].sort_values("hour")
    pred = pred.assign(score=pred[f"score_{MODEL}"], alarm=pred[f"score_{MODEL}"] >= threshold)
    raw = pd.read_parquet(DATASET_PARQUET, filters=[("patient_id", "==", pid)]).sort_values("hour")
    booster = load_lgbm(f"{MODEL}_{SETUP}")
    X = pd.read_parquet(FEATURES_PARQUET, columns=["hour"] + booster.feature_name(),
                        filters=[("patient_id", "==", pid)]).sort_values("hour").set_index("hour")
    shap, _ = shap_values(booster, X)

    t_sepsis = int(pred.loc[pred[LABEL] == 1, "hour"].min() + 6)
    first = pred.loc[pred["alarm"], "hour"]
    data = {"n": len(pred), "t_sepsis": t_sepsis, "threshold": threshold, "pred": pred, "raw": raw,
            "first_alarm": int(first.min()) if len(first) else None, "shap": shap, "X": X}
    first_row = raw.iloc[0]
    print(f"Patient {pid}: {len(pred)} hours, sepsis at hour {t_sepsis}, first alarm at hour {data['first_alarm']}")

    for lang, path in OUT.items():
        t = TEXT[lang]
        data["who"] = f"{pid} · " + t["age"].format(age=int(first_row["Age"]),
                                                    sex=t["sex"].get(int(first_row["Gender"]), "?"))
        frames = [render(lang, h, data) for h in range(len(pred))]
        palette = frames[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        durations = [220] * (len(frames) - 1) + [3500]
        path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
        print(f"{path.relative_to(ROOT)}: {len(frames)} kare, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
