"""SepsisAI ICU dashboard, written for readers without a medical or machine-learning background.

Tabs:
  Follow a patient     replays a held-out patient's ICU stay hour by hour: vital signs, risk, alarms, true sepsis
                       onset and the model's reasons at the selected hour (SHAP), in plain words (sepsisai/plain.py)
  Compare methods      scores of all models and alarm rules
  The hidden shortcut  why full-record scores are optimistic on this dataset: the share of septic patients
                       among those still recorded, and each model's score on the first H hours only
  About                questions and answers, limitations, glossary

Run:  streamlit run app/panel.py

Two modes:
  Full mode  with the data and models (after scripts/02, 06, 08 and 13): every held-out patient
  Demo mode  otherwise, from the small bundle in demo/ (scripts/25): a few dozen patients with precomputed
             predictions and SHAP reasons. The live demo on Streamlit Community Cloud runs in this mode.
             The environment variable SEPSISAI_DEMO=1 forces demo mode.

⚠️ For research and teaching only; not for clinical decisions.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# If the package is not installed (e.g. on Streamlit Community Cloud), load it from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, FIGURES_DIR, MODELS_DIR, REPORTS_DIR  # noqa: E402
from sepsisai.dashboard import (  # noqa: E402
    CATEGORIES,
    DEMO_DIR,
    UNITS,
    apply_policy,
    overview_metrics,
    patient_units,
    row_thresholds,
    threshold_for,
    unit_thresholds_for,
)
from sepsisai.dashboard import patient_summary as summarize
from sepsisai.plain import CATEGORY_LABELS, NAMES, counts_time, patient_story, plain_reason  # noqa: E402

RESULTS_DIR = REPORTS_DIR / "results"
SETUPS = {
    "The two hospitals it learned from": "internal",
    "A hospital it has never seen": "external",
}
MODELS = {
    "Main model": "lgbm",
    "Without time clues": "lgbm_no_time",
}
POLICIES = {
    "As soon as the risk crosses the line": "raw",
    "When the 3-hour average crosses it": "avg3",
}
RULES = {
    "The same for everyone": "single",
    "One for each type of ICU": "unit",
}
MODEL_NAMES = {
    "sirs": "Doctors' checklist (SIRS)", "logreg": "Simple statistics (logistic regression)",
    "lgbm": "Main model (LightGBM)", "lgbm_no_time": "Main model without time clues",
    "gru": "Neural network (GRU)", "transformer": "Neural network (Transformer)",
    "winner": "2019 competition winner (retrained)",
}
UNIT_THRESHOLDS = "14_panel_unit_thresholds.json"
REPO = "https://github.com/betulaltunyuva/sepsis-ai"
N_REASONS = 6
VITAL_ROWS = [
    ("Heart rate (beats per minute)", ["HR"]),
    ("Blood pressure (upper, average, lower)", ["SBP", "MAP", "DBP"]),
    ("Temperature (°C)", ["Temp"]),
    ("Breathing rate (per minute)", ["Resp"]),
    ("Oxygen level (%)", ["O2Sat"]),
]
LABS_SHOWN = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total"]
REQUIRED = {
    DATASET_PARQUET: "scripts/02_build_parquet.py",
    FEATURES_PARQUET: "scripts/06_build_features.py",
    MODELS_DIR / "lgbm_internal.txt": "scripts/08_train_models.py",
    RESULTS_DIR / "04_metrics.json": "scripts/08_train_models.py",
    RESULTS_DIR / "06_predictions_internal.parquet": "scripts/13_alarm_policy.py",
    RESULTS_DIR / "06_alarm_policies.json": "scripts/13_alarm_policy.py",
}
FULL_READY = all(path.exists() for path in REQUIRED)
DEMO = os.environ.get("SEPSISAI_DEMO") == "1" or (not FULL_READY and (DEMO_DIR / "overview.json").exists())

st.set_page_config(page_title="SepsisAI: early sepsis warning", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------- data

@st.cache_data
def load_json(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else pd.DataFrame()


@st.cache_data
def unit_threshold_table() -> pd.DataFrame:
    """Per-unit thresholds (scripts/32); if missing, the dashboard only offers one threshold."""
    path = DEMO_DIR / UNIT_THRESHOLDS if DEMO else RESULTS_DIR / UNIT_THRESHOLDS
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["thresholds"])


@st.cache_data
def load_units() -> pd.Series:
    """Patient -> ICU unit (micu, sicu, unknown)."""
    source = DEMO_DIR / "patients.parquet" if DEMO else DATASET_PARQUET
    return patient_units(pd.read_parquet(source, columns=["patient_id", "Unit1", "Unit2"]))


def thresholds(setup: str, model: str, policy: str, rule: str) -> dict[str, float]:
    """The threshold of each unit under the chosen rule (all three are equal with one threshold)."""
    if rule == "unit":
        return unit_thresholds_for(unit_threshold_table(), setup, model, policy)
    th = threshold_for(load_json("06_alarm_policies.json"), setup, model, policy)
    return {u: th for u in UNITS}


@st.cache_data
def load_predictions(setup: str, model: str, policy: str, rule: str) -> pd.DataFrame:
    source = DEMO_DIR / f"predictions_{setup}.parquet" if DEMO else RESULTS_DIR / f"06_predictions_{setup}.parquet"
    pred = pd.read_parquet(source)
    return apply_policy(pred, model, policy, row_thresholds(pred, load_units(), thresholds(setup, model, policy, rule)))


@st.cache_data
def patient_summary(setup: str, model: str, policy: str, rule: str) -> pd.DataFrame:
    return summarize(load_predictions(setup, model, policy, rule))


@st.cache_data
def cohort_metrics(setup: str, model: str, policy: str, rule: str) -> dict:
    """Headline metrics: computed on the whole test set, also in demo mode (demo/overview.json)."""
    if DEMO:
        key = f"{setup}|{model}|{policy}" + ("|unit" if rule == "unit" else "")
        return json.loads((DEMO_DIR / "overview.json").read_text(encoding="utf-8"))[key]
    return overview_metrics(patient_summary(setup, model, policy, rule), load_units())


@st.cache_data
def load_patient(pid: str) -> pd.DataFrame:
    source = DEMO_DIR / "patients.parquet" if DEMO else DATASET_PARQUET
    return pd.read_parquet(source, filters=[("patient_id", "==", pid)]).sort_values("hour")


@st.cache_resource
def get_model(name: str):
    from sepsisai.modeling import load_lgbm  # only needed in full mode (the demo runs without LightGBM)
    return load_lgbm(name)


@st.cache_data
def patient_reasons(model: str, setup: str, pid: str) -> pd.DataFrame:
    """The most influential features (SHAP) for every hour of a patient: hour, feature, contribution, value."""
    if DEMO:
        r = pd.read_parquet(DEMO_DIR / "reasons.parquet",
                            filters=[("setup", "==", setup), ("model", "==", model), ("patient_id", "==", pid)])
        return r[["hour", "feature", "shap", "value"]]
    from sepsisai.modeling import shap_values
    booster = get_model(f"{model}_{setup}")
    X = pd.read_parquet(FEATURES_PARQUET, columns=["hour"] + booster.feature_name(),
                        filters=[("patient_id", "==", pid)]).sort_values("hour").set_index("hour")
    shap, _ = shap_values(booster, X)
    long = shap.stack().rename("shap").rename_axis(["hour", "feature"]).reset_index()
    long["value"] = X.to_numpy().ravel()  # same order as shap.stack(): hour by hour, features in column order
    long["rank"] = long.groupby("hour")["shap"].transform(lambda v: v.abs().rank(ascending=False, method="first"))
    return long[long["rank"] <= N_REASONS][["hour", "feature", "shap", "value"]]


# ---------------------------------------------------------------- charts

def patient_figure(raw: pd.DataFrame, pred: pd.DataFrame, info: pd.Series, upto: int, smoothed: bool) -> go.Figure:
    raw, pred = raw[raw["hour"] <= upto], pred[pred["hour"] <= upto]
    n_hours = int(info["hours"])
    fig = make_subplots(
        rows=1 + len(VITAL_ROWS), cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.28] + [0.72 / len(VITAL_ROWS)] * len(VITAL_ROWS),
        subplot_titles=["Risk of sepsis, as the model sees it (1 = alarm line)"] + [t for t, _ in VITAL_ROWS],
    )
    fig.update_annotations(x=0, xanchor="left", font_size=14)
    # The raw score (about 0.03 at the alarm line) means little to a reader; its ratio to the line does
    pred = pred.assign(raw=pred["raw"] / pred["threshold"], score=pred["score"] / pred["threshold"])
    if smoothed:
        fig.add_trace(go.Scatter(x=pred["hour"], y=pred["raw"], mode="lines", name="This hour",
                                 line=dict(color="#e6b0aa", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=pred["hour"], y=pred["score"], mode="lines",
                             name="3-hour average" if smoothed else "Risk",
                             line=dict(color="#c0392b", width=2.5)), row=1, col=1)
    alarms = pred[pred["alarm"]]
    fig.add_trace(go.Scatter(x=alarms["hour"], y=alarms["score"], mode="markers", name="Alarm",
                             marker=dict(color="#7b241c", size=9, symbol="triangle-up",
                                         line=dict(color="white", width=1))), row=1, col=1)
    fig.add_hline(y=1, line=dict(color="#7f8c8d", dash="dash"), annotation_text="alarm line",
                  annotation_position="top left", row=1, col=1)
    fig.update_yaxes(range=[0, 1.25 * max(1.2, pred["raw"].max())], row=1, col=1)  # room for the label on top

    colors = ["#2980b9", "#16a085", "#8e44ad"]
    for i, (_, cols) in enumerate(VITAL_ROWS, start=2):
        for col, color in zip(cols, colors):
            v = raw[["hour", col]].dropna()
            fig.add_trace(go.Scatter(x=v["hour"], y=v[col], mode="lines+markers", name=NAMES[col],
                                     line=dict(color=color, width=1.5), marker=dict(size=3)), row=i, col=1)

    if info["sepsis"]:
        t = float(info["t_sepsis"])
        fig.add_vrect(x0=t - 12, x1=t + 3, fillcolor="#27ae60", opacity=0.10, line_width=0, row="all", col=1)
        fig.add_vline(x=t, line=dict(color="#c0392b", width=2), row="all", col=1)
        fig.add_annotation(x=t, y=1, yref="y domain", text="sepsis began ", showarrow=False,
                           xanchor="right", yanchor="top", font=dict(color="#c0392b"), row=1, col=1)

    fig.update_xaxes(range=[-0.5, n_hours - 0.5])
    fig.update_xaxes(title_text="Hours in intensive care", row=1 + len(VITAL_ROWS), col=1)
    fig.update_layout(height=820, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def reasons_figure(reasons: pd.DataFrame) -> go.Figure:
    """Features that raised and lowered the risk most at the selected hour (columns: feature, shap, value)."""
    top = reasons.reindex(reasons["shap"].abs().sort_values(ascending=False).index[:N_REASONS])[::-1]
    labels = [plain_reason(f, v) for f, v in zip(top["feature"], top["value"])]
    fig = go.Figure(go.Bar(
        x=top["shap"], y=labels, orientation="h",
        marker_color=["#c0392b" if v > 0 else "#2980b9" for v in top["shap"]],
        hovertemplate="%{y}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color="#555555", width=1))
    fig.update_layout(height=60 + 38 * len(top), margin=dict(l=10, r=10, t=10, b=30),
                      xaxis=dict(title="← lowers the risk · raises the risk →", showticklabels=False))
    return fig


# ---------------------------------------------------------------- tabs

def overview(m: dict) -> None:
    st.subheader("How often is it right?")
    st.caption(f"Measured on {m['patients']:,} patients the model had never seen; {m['septic']:,} of them developed sepsis."
               + (" This demo lets you follow a few dozen of them." if DEMO else ""))
    c = st.columns(4)
    c[0].metric("Sepsis caught in time", f"{100 * m['on_time']:.0f} of 100",
                help="Patients with sepsis who had an alarm at a useful time: between 12 hours before sepsis began "
                     "and 3 hours after.")
    c[1].metric("First alarm too early", f"{100 * m['too_early']:.0f} of 100",
                help="Patients with sepsis whose first alarm came more than 12 hours before. Many of them had another "
                     "alarm at a useful time, so they are also counted as caught in time.")
    c[2].metric("False alarms", f"{100 * m['false_alarm']:.0f} of 100",
                help="Patients without sepsis who had at least one alarm.")
    c[3].metric("New alarm per patient", f"every {1 / m['alarms_per_day']:.1f} days",
                help="How often staff would hear a new alarm for one patient, on average.")
    if "false_alarm_by_unit" in m:
        st.caption("False alarms by type of ICU: "
                   + " · ".join(f"{UNITS[u]} {100 * v:.0f} of 100" for u, v in m["false_alarm_by_unit"].items()))


def patient_tab(setup: str, model: str, policy: str, rule: str, picker) -> None:
    summary = patient_summary(setup, model, policy, rule)
    with picker:
        counts = summary["category"].value_counts()
        options = [c for c in CATEGORIES if c in counts]
        category = st.selectbox("What did the model do?", options,
                                format_func=lambda c: f"{CATEGORY_LABELS[c]} ({counts[c]})")
        pool = summary[summary["category"] == category]
        if st.button("🎲 Show me another patient", width="stretch"):
            st.session_state["pid"] = pool.sample(1).index[0]
        ids = pool.sort_values("hours", ascending=False).index.tolist()
        if st.session_state.get("pid") not in ids:
            st.session_state["pid"] = ids[0]
        pid = st.selectbox("Patient", ids, key="pid", format_func=lambda p: f"{p} · {int(pool.loc[p, 'hours'])} hours")

    info = summary.loc[pid]
    raw = load_patient(pid)
    pred = load_predictions(setup, model, policy, rule)
    pred = pred[pred["patient_id"] == pid]
    n = int(info["hours"])
    person = raw.iloc[0]

    st.subheader("One patient, hour by hour")
    st.markdown(patient_story(person["Age"], person["Gender"], info))
    left, right = st.columns([3, 1])
    with right:
        upto = st.slider("Go back in time: show up to hour", 0, n - 1, n - 1,
                         help="Drag to the left to see only what was known at that hour.")
        now = pred[pred["hour"] == upto].iloc[0]
        st.metric("Risk (1 = alarm line)", f"{now['score'] / now['threshold']:.1f}",
                  "ALARM" if now["alarm"] else "no alarm", delta_color="inverse" if now["alarm"] else "off",
                  delta_arrow="off")
        st.markdown(f"**Patient {pid}**")
        st.write(f"Hospital {person['hospital']} · type of ICU: {UNITS[load_units().get(pid, 'unknown')].lower()}")
        st.write(f"{n} hours in intensive care, {int(info['alarm_hours'])} of them with an alarm")

        st.markdown("**Latest blood tests**")
        labs = raw[raw["hour"] <= upto][LABS_SHOWN].ffill().iloc[-1].round(2)
        labs = labs.map(lambda v: "not measured" if pd.isna(v) else f"{v:g}").rename(index=NAMES)
        st.dataframe(labs.rename("value").to_frame(), width="stretch")

    with left:
        st.caption("▲ alarm" + (" · 🟥 red line: sepsis began · 🟩 green area: the best time for an alarm "
                                "(12 hours before to 3 hours after)" if info["sepsis"] else " · this patient had no sepsis"))
        st.plotly_chart(patient_figure(raw, pred, info, upto, smoothed=policy == "avg3"), width="stretch")
        st.subheader(f"Why did the model give this risk at hour {upto}?")
        st.caption("The longer the bar, the more that fact mattered. Red pushed the risk up, blue pushed it down. "
                   "Some reasons are about the hospital's routine rather than the patient's body, such as how long ago "
                   "something was measured."
                   + (" The bars explain this single hour, not the 3-hour average." if policy == "avg3" else ""))
        reasons = patient_reasons(model, setup, pid)
        reasons = reasons[reasons["hour"] == upto]
        st.plotly_chart(reasons_figure(reasons), width="stretch")
        top = reasons.loc[reasons["shap"].abs().idxmax()]
        if top["shap"] > 0 and counts_time(top["feature"]):
            st.info("**Look closely:** the strongest reason here is how long the patient has been in intensive care, "
                    "not how the patient is doing. This is the hidden shortcut; the third tab explains it.", icon="🔍")

    st.divider()
    overview(cohort_metrics(setup, model, policy, rule))


def comparison_tab(setup: str) -> None:
    setup_name = {"internal": "Both hospitals", "same_hospital": "Same hospital", "external": "New hospital"}
    res = pd.concat([load_json("04_metrics.json"), load_json("05_metrics.json")])
    res = res[res["model"].isin(MODEL_NAMES)].drop_duplicates(["setup", "model"])
    table = res.pivot(index="model", columns="setup", values="utility")
    table = table.reindex(index=[m for m in MODEL_NAMES if m in table.index],
                          columns=[s for s in setup_name if s in table.columns])

    st.subheader("Which method warns best?")
    st.markdown(
        "Every method gets a score. **1 is perfect:** every sepsis caught at the right time, no false alarms. "
        "**0 is no better than never giving an alarm.** Below 0, silence would have been better.")
    home, new = table.loc["lgbm", "same_hospital"], table.loc["lgbm", "external"]
    table.index, table.columns = [MODEL_NAMES[m] for m in table.index], [setup_name[s] for s in table.columns]
    st.dataframe(table.style.format("{:.2f}", na_rep="–").highlight_max(axis=0, color="#d5f5e3"), width="stretch")
    st.caption("Both hospitals: learned from hospitals A and B, tested on other patients there. Same hospital: learned "
               "from A, tested in A. New hospital: learned from A, tested in B. Green: the best in each column.")
    st.markdown(f"**What this shows:** the main model beats the checklist everywhere, but a model that learned in one "
                f"hospital does much worse in another. The main model falls from {home:.2f} to {new:.2f}. Part of each "
                "score also comes from a shortcut in the data; see the next tab.")

    with st.expander("More detail: can we have fewer false alarms?"):
        st.markdown("Yes, but fewer false alarms usually means missing more sepsis. Waiting "
                    "for the 3-hour average is the best deal: clearly fewer new alarms at almost the same score.")
        pol = load_json("06_alarm_policies.json").query("setup == @setup")
        pol = pol.assign(
            rule_name=pol["model"].map({v: k for k, v in MODELS.items()}) + " · " + pol["policy"].map(
                {"raw": "at once", "avg3": "3-hour average", "consec2": "2 hours in a row", "consec3": "3 hours in a row"})
            + pol["rule"].map(lambda r: "" if r == "best_utility" else
                              f" · set for at most {r.replace('false_alarm<=', '')} false alarms")
        ).set_index("rule_name")
        pol.index.name = "When to alarm"
        cols = {"utility": "Score", "timely_%": "Caught in time (%)",
                "false_alarm_%": "False alarms (%)", "new_alarms_per_day": "New alarms per day"}
        st.dataframe(pol[list(cols)].rename(columns=cols).style.format(
            {"Score": "{:.2f}", cols["timely_%"]: "{:.0f}", cols["false_alarm_%"]: "{:.0f}",
             cols["new_alarms_per_day"]: "{:.2f}"}), width="stretch")

    with st.expander("For technical readers: charts from the reports"):
        c1, c2 = st.columns(2)
        for col, (img, caption) in zip([c1, c2], [
            ("alarm_tradeoff.png", "False alarms vs. timely detection (internal test set)"),
            ("shap_importance.png", "What the model looks at most (SHAP, internal test set)"),
        ]):
            if (FIGURES_DIR / img).exists():
                col.image(str(FIGURES_DIR / img), caption=caption)


HORIZONS = {"first 24 hours": "first 24 h", "first 36 hours": "first 36 h", "first 48 hours": "first 48 h",
            "first 60 hours": "first 60 h", "whole stay": "full record"}


@st.cache_data
def load_shortcut() -> dict | None:
    path = DEMO_DIR / "shortcut.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def shortcut_curve_figure(curve: pd.DataFrame, hour: int, overall: float) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=curve["hour"], y=curve["patients"], name="Patients still in the data",
                             fill="tozeroy", mode="lines", line=dict(color="#aed6f1", width=1),
                             hovertemplate="hour %{x}: %{y:,} patients<extra></extra>"), secondary_y=True)
    fig.add_trace(go.Scatter(x=curve["hour"], y=curve["septic_%"], name="Share with sepsis",
                             mode="lines", line=dict(color="#c0392b", width=3),
                             hovertemplate="hour %{x}: %{y:.0f}% have sepsis<extra></extra>"), secondary_y=False)
    fig.add_hline(y=overall, line=dict(color="#7f8c8d", dash="dash"),
                  annotation_text=f"all patients: {overall:.1f}%", annotation_position="bottom right")
    fig.add_vline(x=hour, line=dict(color="#34495e", width=1.5))
    fig.update_yaxes(title_text="Share with sepsis (%)", range=[0, 100], secondary_y=False)
    fig.update_yaxes(title_text="Patients still in the data", showgrid=False, secondary_y=True)
    fig.update_xaxes(title_text="Hours in intensive care")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def horizon_figure(h: pd.DataFrame, label: str) -> go.Figure:
    horizon = HORIZONS[label]
    order = [m for m in MODEL_NAMES if m in set(h["model"])]
    full = h[h["horizon"] == "full record"].set_index("model").reindex(order)["utility"]
    sel = h[h["horizon"] == horizon].set_index("model").reindex(order)["utility"]
    names = [MODEL_NAMES[m] for m in order]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=full, orientation="h", name="Whole stay (the usual way)",
                         marker_color="#d5d8dc", hovertemplate="%{y}: %{x:.3f}<extra>whole stay</extra>"))
    if horizon != "full record":
        fig.add_trace(go.Bar(y=names, x=sel, orientation="h", name=f"Only the {label}",
                             marker_color=["#c2366b" if m == "winner" else "#2a78d6" for m in order],
                             text=[f"{v:.2f}" for v in sel], textposition="outside",
                             hovertemplate="%{y}: %{x:.3f}<extra>" + label + "</extra>"))
    fig.add_vline(x=0, line=dict(color="#555555", width=1))
    fig.update_layout(barmode="group", height=90 + 62 * len(order), margin=dict(l=10, r=40, t=10, b=10),
                      xaxis_title="Score (1 = perfect, 0 = never giving an alarm)",
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.12, x=0))
    return fig


def shortcut_tab(setup: str) -> None:
    data = load_shortcut()
    if data is None:
        st.info("Run `python scripts/35_shortcut_tab_data.py` to build this tab's data (demo/shortcut.json).")
        return
    curve = pd.DataFrame(data["curve"])
    st.subheader("The model found a clue it should not have")
    st.markdown(
        "It is like guessing who is ill in a waiting room by who is still there at midnight. In this data, almost all "
        "patients without sepsis leave intensive care within 60 hours, and the records of patients with sepsis stop "
        "about 3 hours after it begins. So a patient who is **still in the data after three days very likely has "
        "sepsis**, and a model can score well just by counting hours. In a real hospital nobody cuts the records, so "
        "this trick would not work there. Move the slider to see it.")
    hour = st.slider("Hours in intensive care", 0, int(curve["hour"].max()), 72, key="shortcut_hour")
    row = curve.set_index("hour").loc[hour]
    c = st.columns(3)
    c[0].metric("Patients still in the data", f"{int(row['patients']):,}")
    c[0].caption(f"{100 * row['patients'] / data['patients']:.0f}% of all {data['patients']:,} patients")
    c[1].metric("How many of them have sepsis", f"{row['septic_%']:.0f}%")
    c[1].caption(f"{row['septic_%'] / data['overall_septic_%']:.1f} times the usual share")
    c[2].metric("The usual share (all patients)", f"{data['overall_septic_%']:.1f}%")
    st.plotly_chart(shortcut_curve_figure(curve, hour, data["overall_septic_%"]), width="stretch")

    st.subheader("How much of the score is the trick?")
    st.markdown(
        "To find out, we score every method again on each patient's **first hours** only. There, counting hours "
        "hardly helps, so what is left is closer to real skill.")
    label = st.select_slider("Count only the", options=list(HORIZONS), value="first 48 hours", key="shortcut_horizon")
    horizon = HORIZONS[label]
    h = pd.DataFrame(data["horizons"]).query("setup == @setup")
    st.plotly_chart(horizon_figure(h, label), width="stretch")
    u = h.pivot(index="model", columns="horizon", values="utility")
    if horizon != "full record" and {"lgbm", "sirs"} <= set(u.index):
        st.caption(f"In the {label}, the main model's score falls from {u.loc['lgbm', 'full record']:.2f} to "
                   f"**{u.loc['lgbm', horizon]:.2f}**. The doctors' checklist, which knows nothing about time, scores "
                   f"{u.loc['sirs', horizon]:.2f}. The choice of hospital on the left also changes this chart.")
    st.markdown(
        "**It is not just our model.** We rebuilt the method that won the 2019 competition on this data from its public "
        "code. It relies on the hours in intensive care most of all, and in the hospitals it learned from it also loses "
        "about half its score in the first 48 hours. Full reports: "
        f"[the shortcut]({REPO}/blob/main/reports/09_shortcut_impact.md) · "
        f"[the competition winner]({REPO}/blob/main/reports/15_challenge_winner.md).")


def about_tab() -> None:
    st.markdown(f"""
### What is sepsis?
Sepsis is when the body's reaction to an infection starts to damage its own organs. It can kill within days, and
early treatment saves lives. The early signs are easy to miss.

### What does this project do?
A computer model looks at intensive care patients once an hour: heart rate, blood pressure, temperature, blood tests.
It then estimates whether sepsis is coming in the next hours. If the risk crosses a line, it gives an alarm.

### Can it be used for a real patient?
**No.** It is a research and teaching project. It has never been tested in a working hospital.

### Where does the data come from?
From a [public research dataset](https://physionet.org/content/challenge-2019/1.0.0/) of about 40,000 real intensive
care patients in two US hospitals, with names and other identifying details removed. About 7 in 100 developed sepsis.

### What did we learn?
1. **Good scores can be misleading.** About half of the main model's score disappears once it can no longer count the
   hours in intensive care (see "The hidden shortcut").
2. **A model does not travel well.** In a hospital it has never seen, it does about as well as a simple checklist
   during the first two days.
3. **Local data helps.** Training further on 5,000 patients of the new hospital raised its score there for the first
   two days from 0.02 to 0.13. Only moving the alarm line did not help.
4. **There is still a real signal.** Even when time cannot help, the model tells patients with and without sepsis apart
   much better than chance.

### What should you keep in mind?
- There are only two hospitals in the data.
- Whether and when sepsis began was worked out afterwards from the records, not noted by a doctor at the bedside.
- The scores on complete records are too optimistic, for the reason above.

### Words used here
| Word | Meaning |
|---|---|
| ICU | Intensive care unit |
| Alarm line | The risk level above which the model gives an alarm |
| False alarm | An alarm for a patient who did not develop sepsis |
| SIRS | An older checklist of four warning signs: temperature, heart rate, breathing and white blood cells |
| Time clues | Facts such as hours in intensive care, or how often something was measured |

All numbers, methods and code: [github.com/betulaltunyuva/sepsis-ai]({REPO})
""")


def main() -> None:
    st.title("🩺 SepsisAI")
    st.markdown("**Can a computer warn of sepsis hours before it begins?** Sepsis is a life-threatening reaction to an "
                "infection. Here you can follow real, anonymous intensive care patients hour by hour, and see when the "
                "model gave an alarm, why, and how often it was wrong.")
    st.caption("⚠️ For research and teaching only; not for decisions about real patients.")

    if not DEMO:
        missing = {path: script for path, script in REQUIRED.items() if not path.exists()}
        if missing:
            st.error("Files required by the dashboard are missing. Run these scripts in order first:\n\n"
                     + "\n".join(f"- `python {s}` → `{p.name}`" for p, s in missing.items()))
            st.stop()

    with st.sidebar:
        st.header("Choose a patient")
        picker = st.container()      # filled by patient_tab, which needs the settings below first
        st.divider()
        with st.expander("Change how the model works"):
            setup = SETUPS[st.radio(
                "Which hospital?", list(SETUPS), key="setup",
                help="In the first option the model learned from other patients of the same two hospitals. In the "
                     "second it learned only from hospital A and is tested in hospital B.")]
            model = MODELS[st.radio(
                "Which model?", list(MODELS), key="model",
                help="The second model cannot see how long the patient has been in intensive care or how often things "
                     "were measured, so it can use less of the hidden shortcut (see that tab).")]
            policy = POLICIES[st.radio(
                "When does it give an alarm?", list(POLICIES), key="policy",
                help="Waiting for the 3-hour average ignores short spikes: clearly fewer new alarms at almost the "
                     "same score.")]
            rules = RULES if not unit_threshold_table().empty else {k: v for k, v in RULES.items() if v == "single"}
            rule = rules[st.radio(
                "Alarm line", list(rules), key="rule",
                help="With one line for everyone, some types of ICU get far more false alarms than others. Separate "
                     "lines even this out. For hospital B they were set with 10,000 of its own patients, some of whom "
                     "are shown here, so its numbers are slightly too good with this option.")]
            if rule == "unit":
                th = thresholds(setup, model, policy, rule)
                st.caption("Alarm lines (model score): " + " · ".join(f"{UNITS[u]} {th[u]:.3f}" for u in UNITS))

    tab_patient, tab_compare, tab_shortcut, tab_about = st.tabs(
        ["🩺 Follow a patient", "📊 Compare methods", "📉 The hidden shortcut", "ℹ️ About"])
    with tab_patient:
        patient_tab(setup, model, policy, rule, picker)
    with tab_compare:
        comparison_tab(setup)
    with tab_shortcut:
        shortcut_tab(setup)
    with tab_about:
        about_tab()


main()
