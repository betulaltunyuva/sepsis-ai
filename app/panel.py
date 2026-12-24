"""SepsisAI ICU dashboard.

Tabs:
  Patient tracking   replays a held-out patient's ICU stay hour by hour: vital signs, risk score, alarms, true
                     sepsis onset and the model's reasons at the selected hour (SHAP)
  Model comparison   scores of all models and alarm rules
  Record-length shortcut  why full-record scores are optimistic on this dataset: the share of septic patients
                     among those still recorded, and each model's score on the first H hours only
  About              data, methods and limitations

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
from sepsisai.features import feature_label  # noqa: E402

RESULTS_DIR = REPORTS_DIR / "results"
SETUPS = {
    "Internal test set (both hospitals)": "internal",
    "Hospital B (model trained on A only)": "external",
}
MODELS = {
    "LightGBM (all features)": "lgbm",
    "LightGBM (no time features)": "lgbm_no_time",
}
POLICIES = {
    "Raw score": "raw",
    "3-hour average": "avg3",
}
RULES = {
    "One threshold (all patients)": "single",
    "Per ICU unit (equal false alarms)": "unit",
}
UNIT_THRESHOLDS = "14_panel_unit_thresholds.json"
REPO = "https://github.com/betulaltunyuva/sepsis-ai"
N_REASONS = 6
VITAL_ROWS = [
    ("Heart rate", ["HR"]),
    ("Blood pressure", ["SBP", "MAP", "DBP"]),
    ("Temperature (°C)", ["Temp"]),
    ("Resp. rate /min", ["Resp"]),
    ("O₂ sat. (%)", ["O2Sat"]),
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

st.set_page_config(page_title="SepsisAI Dashboard", page_icon="🩺", layout="wide")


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
        subplot_titles=["Model's sepsis risk score"] + [t for t, _ in VITAL_ROWS],
    )
    th = float(pred["threshold"].iloc[0]) if len(pred) else 0
    if smoothed:
        fig.add_trace(go.Scatter(x=pred["hour"], y=pred["raw"], mode="lines", name="Raw risk",
                                 line=dict(color="#e6b0aa", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=pred["hour"], y=pred["score"], mode="lines",
                             name="3-hour average risk" if smoothed else "Risk",
                             line=dict(color="#c0392b", width=2.5)), row=1, col=1)
    alarms = pred[pred["alarm"]]
    fig.add_trace(go.Scatter(x=alarms["hour"], y=alarms["score"], mode="markers", name="Alarm",
                             marker=dict(color="#7b241c", size=9, symbol="triangle-up",
                                         line=dict(color="white", width=1))), row=1, col=1)
    fig.add_hline(y=th, line=dict(color="#7f8c8d", dash="dash"), annotation_text="alarm threshold",
                  annotation_position="top left", row=1, col=1)

    colors = ["#2980b9", "#16a085", "#8e44ad"]
    for i, (_, cols) in enumerate(VITAL_ROWS, start=2):
        for col, color in zip(cols, colors):
            v = raw[["hour", col]].dropna()
            fig.add_trace(go.Scatter(x=v["hour"], y=v[col], mode="lines+markers", name=col,
                                     line=dict(color=color, width=1.5), marker=dict(size=3)), row=i, col=1)

    if info["sepsis"]:
        t = float(info["t_sepsis"])
        fig.add_vrect(x0=t - 12, x1=t + 3, fillcolor="#27ae60", opacity=0.10, line_width=0, row="all", col=1)
        fig.add_vline(x=t, line=dict(color="#c0392b", width=2), row="all", col=1)
        fig.add_annotation(x=t, y=1, yref="y domain", text="Clinical sepsis onset", showarrow=False,
                           xanchor="right", yanchor="top", font=dict(color="#c0392b"), row=1, col=1)

    fig.update_xaxes(range=[-0.5, n_hours - 0.5])
    fig.update_xaxes(title_text="Hour in ICU", row=1 + len(VITAL_ROWS), col=1)
    fig.update_layout(height=820, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def reasons_figure(reasons: pd.DataFrame) -> go.Figure:
    """Features that raised and lowered the risk most at the selected hour (columns: feature, shap, value)."""
    top = reasons.reindex(reasons["shap"].abs().sort_values(ascending=False).index[:N_REASONS])[::-1]
    fmt = lambda v: "not measured" if pd.isna(v) else f"{v:.3g}"  # noqa: E731
    labels = [f"{feature_label(f)} = {fmt(v)}" for f, v in zip(top["feature"], top["value"])]
    fig = go.Figure(go.Bar(
        x=top["shap"], y=labels, orientation="h",
        marker_color=["#c0392b" if v > 0 else "#2980b9" for v in top["shap"]],
        hovertemplate="%{y}<br>contribution: %{x:+.2f}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color="#555555", width=1))
    fig.update_layout(height=60 + 38 * len(top), margin=dict(l=10, r=10, t=10, b=30),
                      xaxis_title="← lowers risk · raises risk →")
    return fig


# ---------------------------------------------------------------- tabs

def overview(m: dict) -> None:
    c = st.columns(5)
    c[0].metric("Patients", f"{m['patients']:,}", f"{m['septic']} septic", delta_color="off")
    c[1].metric("Caught on time", f"{100 * m['on_time']:.0f}%",
                help="Septic patients with at least one alarm in the ideal window (12 h before to 3 h after onset)")
    c[2].metric("First alarm too early", f"{100 * m['too_early']:.0f}%",
                help="Septic patients whose first alarm came more than 12 hours before onset")
    c[3].metric("Patients with a false alarm", f"{100 * m['false_alarm']:.0f}%",
                help="Non-septic patients with at least one alarm")
    c[4].metric("New alarms per day", f"{m['alarms_per_day']:.2f}",
                help="New alarms per patient-day (the alarms a nurse actually hears)")
    if "false_alarm_by_unit" in m:
        st.caption("**Patients with a false alarm, by ICU type:** "
                   + " · ".join(f"{UNITS[u]} {100 * v:.0f}%" for u, v in m["false_alarm_by_unit"].items()))


def patient_tab(setup: str, model: str, policy: str, rule: str) -> None:
    summary = patient_summary(setup, model, policy, rule)
    with st.sidebar:
        counts = summary["category"].value_counts()
        options = [c for c in CATEGORIES if c in counts]
        category = st.selectbox("Outcome", options, format_func=lambda c: f"{c} ({counts[c]})")
        pool = summary[summary["category"] == category]
        if st.button("🎲 Random patient", width="stretch"):
            st.session_state["pid"] = pool.sample(1).index[0]
        ids = pool.sort_values("hours", ascending=False).index.tolist()
        if st.session_state.get("pid") not in ids:
            st.session_state["pid"] = ids[0]
        pid = st.selectbox("Patient", ids, key="pid", format_func=lambda p: f"{p} · {int(pool.loc[p, 'hours'])} hours")
        st.divider()
        st.markdown(
            "**How to read the chart**\n\n"
            "- 🔴 Red vertical line: clinical sepsis onset\n"
            "- 🟩 Green band: ideal alarm window (12 h before → 3 h after)\n"
            "- ▲ Dark red triangle: hours with an alarm"
        )

    overview(cohort_metrics(setup, model, policy, rule))
    if DEMO:
        st.caption(f"Metrics are computed on the whole test set. The demo includes {len(summary)} patients from it; "
                   "the list on the left has examples of every outcome.")
    st.divider()

    info = summary.loc[pid]
    raw = load_patient(pid)
    pred = load_predictions(setup, model, policy, rule)
    pred = pred[pred["patient_id"] == pid]
    n = int(info["hours"])

    left, right = st.columns([3, 1])
    with right:
        st.subheader(pid)
        first = raw.iloc[0]
        sex = {0: "female", 1: "male"}.get(int(first["Gender"]), "?")
        st.write(f"**{int(first['Age'])} years, {sex}** · hospital {first['hospital']}")
        unit = load_units().get(pid, "unknown")
        st.write(f"ICU: **{UNITS[unit]}** · alarm threshold **{float(pred['threshold'].iloc[0]):.3f}**")
        st.write(f"In the ICU for **{n} hours**")
        st.write(f"Outcome: **{info['category']}**")
        if info["sepsis"]:
            st.write(f"Clinical sepsis onset: **hour {int(info['t_sepsis'])}**")
        if pd.notna(info["first_alarm"]):
            st.write(f"First alarm: **hour {int(info['first_alarm'])}**")
            if info["sepsis"]:
                lead = info["lead_hours"]
                st.write(f"Early warning: **{lead:+.0f} hours**" + ("" if lead >= 0 else " (late)"))
        st.write(f"Hours with an alarm: **{int(info['alarm_hours'])}** / {n} · new alarms: **{int(info['new_alarms'])}**")

        upto = st.slider("Replay hours ▶", 0, n - 1, n - 1, help="Shows the patient up to this hour")
        now = pred[pred["hour"] == upto].iloc[0]
        st.metric("Risk at this hour", f"{now['score']:.3f}",
                  "ALARM" if now["alarm"] else "silent", delta_color="inverse" if now["alarm"] else "off")

        st.markdown("**Latest lab values**")
        labs = raw[raw["hour"] <= upto][LABS_SHOWN].ffill().iloc[-1].round(2)
        labs = labs.map(lambda v: "not measured" if pd.isna(v) else f"{v:g}")
        st.dataframe(labs.rename("value").to_frame(), width="stretch")

    with left:
        st.plotly_chart(patient_figure(raw, pred, info, upto, smoothed=policy == "avg3"), width="stretch")
        st.subheader(f"Why did the model give this risk at hour {upto}?")
        st.caption("SHAP: each bar shows how much a feature pushed this hour's prediction up (red) or down "
                   "(blue). The most influential features are shown"
                   + (" (the raw score of that hour is explained, not the 3-hour average)." if policy == "avg3" else "."))
        reasons = patient_reasons(model, setup, pid)
        st.plotly_chart(reasons_figure(reasons[reasons["hour"] == upto]), width="stretch")


def comparison_tab(setup: str) -> None:
    setup_name = {"internal": "Internal", "same_hospital": "A → A", "external": "A → B"}
    names = {"sirs": "SIRS (clinical rule)", "logreg": "Logistic regression", "lgbm": "LightGBM",
             "lgbm_no_time": "LightGBM (no time features)", "gru": "GRU", "transformer": "Causal Transformer"}
    res = pd.concat([load_json("04_metrics.json"), load_json("05_metrics.json")])
    res = res[res["model"].isin(names)].drop_duplicates(["setup", "model"])
    table = res.pivot(index="model", columns="setup", values="utility")
    table = table.reindex(index=[m for m in names if m in table.index],
                          columns=[s for s in setup_name if s in table.columns])
    table.index, table.columns = [names[m] for m in table.index], [setup_name[s] for s in table.columns]

    st.subheader("Model scores")
    st.caption("PhysioNet 2019 normalized utility: 1 = perfect timing, 0 = never alarm. "
               "A → B: trained on hospital A only, tested on the unseen hospital B.")
    st.dataframe(table.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, color="#d5f5e3"), width="stretch")

    st.subheader("Alarm rules")
    st.caption("Can the same risk score give fewer, more meaningful alarms? Thresholds were chosen on validation data.")
    pol = load_json("06_alarm_policies.json").query("setup == @setup")
    pol = pol.assign(
        rule_name=pol["model"].map({v: k for k, v in MODELS.items()}) + " · " + pol["policy"].map(
            {"raw": "raw score", "avg3": "3-hour average", "consec2": "2 h in a row", "consec3": "3 h in a row"})
        + pol["rule"].map(lambda r: "" if r == "best_utility" else f" · {r.replace('false_alarm<=', 'false alarms ≤ ')}")
    ).set_index("rule_name")
    pol.index.name = "rule"
    cols = {"utility": "utility", "timely_%": "caught on time %",
            "false_alarm_%": "patients with a false alarm %", "new_alarms_per_day": "new alarms per day"}
    st.dataframe(pol[list(cols)].rename(columns=cols).style.format("{:.2f}"), width="stretch")

    c1, c2 = st.columns(2)
    for col, (img, caption) in zip([c1, c2], [
        ("alarm_tradeoff.png", "False alarms vs. timely detection (internal test)"),
        ("shap_importance.png", "What does the model look at most? (SHAP, internal test)"),
    ]):
        if (FIGURES_DIR / img).exists():
            col.image(str(FIGURES_DIR / img), caption=caption)


SHORTCUT_MODELS = {
    "sirs": "SIRS (clinical rule)", "lgbm": "LightGBM", "lgbm_no_time": "LightGBM (no time features)",
    "gru": "GRU", "transformer": "Causal Transformer", "winner": "Challenge winner (retrained)",
}
HORIZONS = {"first 24 h": "first 24 h", "first 36 h": "first 36 h", "first 48 h": "first 48 h",
            "first 60 h": "first 60 h", "full record": "full record"}


@st.cache_data
def load_shortcut() -> dict | None:
    path = DEMO_DIR / "shortcut.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def shortcut_curve_figure(curve: pd.DataFrame, hour: int, overall: float) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=curve["hour"], y=curve["patients"], name="Patients still recorded",
                             fill="tozeroy", mode="lines", line=dict(color="#aed6f1", width=1),
                             hovertemplate="hour %{x}: %{y:,} patients<extra></extra>"), secondary_y=True)
    fig.add_trace(go.Scatter(x=curve["hour"], y=curve["septic_%"], name="Septic among them",
                             mode="lines", line=dict(color="#c0392b", width=3),
                             hovertemplate="hour %{x}: %{y:.0f}% septic<extra></extra>"), secondary_y=False)
    fig.add_hline(y=overall, line=dict(color="#7f8c8d", dash="dash"),
                  annotation_text=f"all patients: {overall:.1f}%", annotation_position="bottom right")
    fig.add_vline(x=hour, line=dict(color="#34495e", width=1.5))
    fig.update_yaxes(title_text="Septic among those still recorded (%)", range=[0, 100], secondary_y=False)
    fig.update_yaxes(title_text="Patients still recorded", showgrid=False, secondary_y=True)
    fig.update_xaxes(title_text="Hours in ICU")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def horizon_figure(h: pd.DataFrame, horizon: str) -> go.Figure:
    order = [m for m in SHORTCUT_MODELS if m in set(h["model"])]
    full = h[h["horizon"] == "full record"].set_index("model").reindex(order)["utility"]
    sel = h[h["horizon"] == horizon].set_index("model").reindex(order)["utility"]
    names = [SHORTCUT_MODELS[m] for m in order]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=full, orientation="h", name="Full record (standard evaluation)",
                         marker_color="#d5d8dc", hovertemplate="%{y}: %{x:.3f}<extra>full record</extra>"))
    if horizon != "full record":
        fig.add_trace(go.Bar(y=names, x=sel, orientation="h", name=f"Only each patient's {horizon}",
                             marker_color=["#c2366b" if m == "winner" else "#2a78d6" for m in order],
                             text=[f"{v:.3f}" for v in sel], textposition="outside",
                             hovertemplate="%{y}: %{x:.3f}<extra>" + horizon + "</extra>"))
    fig.add_vline(x=0, line=dict(color="#555555", width=1))
    fig.update_layout(barmode="group", height=90 + 62 * len(order), margin=dict(l=10, r=40, t=10, b=10),
                      xaxis_title="Normalized utility (1 = perfect, 0 = never alarm)",
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.12, x=0))
    return fig


def shortcut_tab(setup: str) -> None:
    data = load_shortcut()
    if data is None:
        st.info("Run `python scripts/35_shortcut_tab_data.py` to build this tab's data (demo/shortcut.json).")
        return
    curve = pd.DataFrame(data["curve"])
    st.subheader("In this dataset, still being in the ICU gives sepsis away")
    st.markdown(
        "Septic patients' records end at most about **3 hours after sepsis onset**, while almost all non-septic "
        "patients leave the ICU within 60 hours. So the longer a patient is still in the data, the more likely "
        "they are septic, and a model can score well just by learning *how long the patient has been there*. "
        "A real ICU does not work like this. Move the slider to see it.")
    hour = st.slider("Hours in ICU", 0, int(curve["hour"].max()), 72, key="shortcut_hour")
    row = curve.set_index("hour").loc[hour]
    c = st.columns(3)
    c[0].metric("Patients still recorded", f"{int(row['patients']):,}",
                f"{100 * row['patients'] / data['patients']:.0f}% of all patients", delta_color="off")
    c[1].metric("Septic among them", f"{row['septic_%']:.0f}%",
                f"{row['septic_%'] / data['overall_septic_%']:.1f}× the overall rate", delta_color="off")
    c[2].metric("Septic among all patients", f"{data['overall_septic_%']:.1f}%")
    st.plotly_chart(shortcut_curve_figure(curve, hour, data["overall_septic_%"]), width="stretch")

    st.subheader("How much of the score is the shortcut?")
    st.markdown(
        "Score the same models again, but only on each patient's **first hours**, when non-septic patients are "
        "still in the data and the shortcut cannot work. The threshold is re-chosen on validation data at each "
        "horizon. The data set on the left decides which test set is shown.")
    horizon = st.select_slider("Evaluate", options=list(HORIZONS), value="first 48 h", key="shortcut_horizon")
    h = pd.DataFrame(data["horizons"]).query("setup == @setup")
    st.plotly_chart(horizon_figure(h, horizon), width="stretch")
    u = h.pivot(index="model", columns="horizon", values="utility")
    if horizon != "full record" and {"lgbm", "sirs"} <= set(u.index):
        keep = 100 * u.loc["lgbm", horizon] / u.loc["lgbm", "full record"]
        st.caption(f"On the {horizon}, LightGBM keeps **{keep:.0f}%** of its full-record score; SIRS, which "
                   f"knows nothing about time, scores {u.loc['sirs', horizon]:.3f} (full record "
                   f"{u.loc['sirs', 'full record']:.3f}).")
    st.markdown(
        "**It is not just this project's model.** The method that won the 2019 challenge, re-implemented from its "
        "public code and retrained on the same patients, ranks hours in ICU as its most important input and loses "
        "about half its score in the first 48 hours as well. On hospital B it keeps more early signal than the "
        "other models, but far less than at home. Details: "
        f"[shortcut impact]({REPO}/blob/main/reports/09_shortcut_impact.md) · "
        f"[challenge winner]({REPO}/blob/main/reports/15_challenge_winner.md).")


def about_tab() -> None:
    st.markdown("""
### What is SepsisAI?
A machine-learning project that tries to predict sepsis **hours before the clinical diagnosis** from the hourly
vital signs and lab values of ICU patients.

### Data
[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/):
about 40,000 ICU patients from two hospitals (A and B), 40 hourly variables. 7.3% of patients develop sepsis.

### Methods
- **Evaluation:** patient-level splits, the challenge's official *utility* score, and external validation
  (train on A, test on B)
- **Models:** clinical rules (SIRS, qSOFA), logistic regression, LightGBM (194 hand-crafted features),
  GRU and a causal Transformer (raw hourly sequences)
- **Explainability:** SHAP values for every prediction
- **Alarm burden:** the trade-off between false alarms and timely detection, alarm rules, per-unit thresholds

### Key findings
1. LightGBM is the best model in the same hospitals (utility 0.45) but **drops sharply in a new hospital** (0.26).
2. Septic patients' records end about 3 hours after onset, so the model uses **"hours in ICU" as a dataset-specific
   shortcut**. The model without time features scores lower but alarms for clinically more meaningful reasons.
3. The "3-hour average" alarm rule cuts new alarms by ~30% at almost the same score.
4. In the **first 48 hours**, where the shortcut cannot act, scores halve (0.451 → 0.234), and in the unseen
   hospital the models fall close to the level of a clinical rule. With time held constant the signal is still real
   (AUROC 0.79–0.84), so the dashboard's scores are optimistic under this dataset's standard (full-record) evaluation.
5. Training so that the shortcut cannot be learned (first 48 h only) is almost free in the same hospitals, but it
   does not fix the transfer to a new hospital.
6. **Hospital adaptation works:** fine-tuning the hospital-A model with hospital-B data raises B's first-48-h score
   from 0.023 to 0.134 (5,000 patients) and 0.173 (10,000 patients). Re-tuning only the threshold does not.
7. **One threshold does not treat ICU types equally:** on hospital B, non-septic medical-ICU patients get far more
   false alarms. Per-unit thresholds that give every type the same false-alarm rate, chosen on ~1,000 local
   patients, close this gap and raise the score slightly (the "Alarm threshold" option on the left).
8. **The challenge winner uses the same shortcut:** the method that won PhysioNet 2019, re-implemented and retrained,
   ranks "hours in ICU" first and also halves in the first 48 hours (see the "Record-length shortcut" tab).

### Limitations
- Only two hospitals; never tested in a real hospital.
- The dataset's structure (records cut shortly after onset) makes full-record scores optimistic
  (see reports/09_shortcut_impact.md).
- On hospital B the per-unit thresholds were chosen on 10,000 B patients who are also shown in the dashboard,
  so B's numbers are slightly optimistic with that option.

⚠️ **For research and teaching only; not for clinical decisions.**
""")


def main() -> None:
    st.title("🩺 SepsisAI: ICU Dashboard")
    st.caption("Hour-by-hour LightGBM predictions for real (de-identified) ICU patients from the held-out test set. "
               "⚠️ For research and teaching only; not for clinical decisions.")

    if DEMO:
        st.info("**Demo mode:** this version runs on a few dozen patients sampled from the test set instead of the "
                "full dataset. Predictions and SHAP reasons were precomputed with the project's models. "
                "Source code: [github.com/betulaltunyuva/sepsis-ai](https://github.com/betulaltunyuva/sepsis-ai)",
                icon="🧪")
    else:
        missing = {path: script for path, script in REQUIRED.items() if not path.exists()}
        if missing:
            st.error("Files required by the dashboard are missing. Run these scripts in order first:\n\n"
                     + "\n".join(f"- `python {s}` → `{p.name}`" for p, s in missing.items()))
            st.stop()

    with st.sidebar:
        st.header("Settings")
        setup = SETUPS[st.radio("Data set", list(SETUPS))]
        model = MODELS[st.radio(
            "Model", list(MODELS),
            help="The model without time features does not see the time spent in the ICU or measurement counts. "
                 "The full model bases most of its alarms on this shortcut (see reports/06_explainability.md).")]
        policy = POLICIES[st.radio(
            "Alarm rule", list(POLICIES),
            help="The 3-hour average smooths out one-hour spikes: ~30% fewer new alarms at almost the same "
                 "score (see reports/07_alarm_burden.md).")]
        rules = RULES if not unit_threshold_table().empty else {k: v for k, v in RULES.items() if v == "single"}
        rule = rules[st.radio(
            "Alarm threshold", list(rules),
            help="With one threshold some ICU types get far more false alarms. Per-unit thresholds equalize the "
                 "false-alarm rate of non-septic patients across types (medical, surgical, unit not recorded). "
                 "On hospital B they were chosen on 10,000 B patients; local data is required "
                 "(see reports/14_unit_thresholds.md).")]
        if rule == "unit":
            th = thresholds(setup, model, policy, rule)
            st.caption("Thresholds: " + " · ".join(f"{UNITS[u]} {th[u]:.3f}" for u in UNITS))
        st.divider()
        st.header("Patient")

    tab_patient, tab_compare, tab_shortcut, tab_about = st.tabs(
        ["🩺 Patient tracking", "📊 Model comparison", "📉 Record-length shortcut", "ℹ️ About"])
    with tab_patient:
        patient_tab(setup, model, policy, rule)
    with tab_compare:
        comparison_tab(setup)
    with tab_shortcut:
        shortcut_tab(setup)
    with tab_about:
        about_tab()


main()
