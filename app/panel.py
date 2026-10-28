"""SepsisAI yoğun bakım paneli.

Test setindeki bir hastayı seçip yoğun bakım sürecini saat saat oynatır:
vital bulgular, modelin risk skoru, alarm anı, gerçek sepsis anı ve
seçilen saatte modelin neden o riski verdiği (SHAP).

Çalıştırma:  streamlit run app/panel.py
Gereken: scripts/13_alarm_policy.py çalıştırılmış olmalı (iki modelin test tahminleri).

⚠️ Eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL, REPORTS_DIR
from sepsisai.features import feature_label
from sepsisai.modeling import load_lgbm, shap_values

RESULTS_DIR = REPORTS_DIR / "results"
SETUPS = {
    "İç test seti (iki hastane karışık)": "internal",
    "B hastanesi (model sadece A'da eğitildi)": "external",
}
MODELS = {
    "LightGBM (tüm özellikler)": "lgbm",
    "LightGBM (zaman bilgisi yok)": "lgbm_no_time",
}
N_REASONS = 6
VITAL_ROWS = [
    ("Nabız", ["HR"]),
    ("Tansiyon", ["SBP", "MAP", "DBP"]),
    ("Ateş (°C)", ["Temp"]),
    ("Solunum/dk", ["Resp"]),
    ("O₂ sat. (%)", ["O2Sat"]),
]
LABS_SHOWN = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total"]
CATEGORIES = [
    "Zamanında yakalandı (sepsisten 0-12 sa önce)",
    "Çok erken alarm (sepsisten 12+ sa önce)",
    "Geç yakalandı (sepsisten sonra)",
    "Kaçırıldı (hiç alarm yok)",
    "Yanlış alarm (sepsis değil)",
    "Doğru sessiz (sepsis değil, alarm yok)",
]

st.set_page_config(page_title="SepsisAI Paneli", page_icon="🩺", layout="wide")


@st.cache_data
def load_predictions(setup: str, model: str) -> pd.DataFrame:
    df = pd.read_parquet(RESULTS_DIR / f"06_predictions_{setup}.parquet")
    df = df[["patient_id", "hour", LABEL]].assign(score=df[f"score_{model}"], threshold=df[f"threshold_{model}"])
    df["alarm"] = df["score"] >= df["threshold"]
    return df


@st.cache_data
def patient_summary(setup: str, model: str) -> pd.DataFrame:
    df = load_predictions(setup, model)
    g = df.groupby("patient_id", sort=False)
    s = pd.DataFrame({"saat": g.size(), "sepsis": g[LABEL].max().astype(bool), "en_yuksek_risk": g["score"].max()})
    s["t_sepsis"] = df[df[LABEL] == 1].groupby("patient_id")["hour"].min() + 6
    s["ilk_alarm"] = df[df["alarm"]].groupby("patient_id")["hour"].min()
    s["alarm_saati"] = g["alarm"].sum()
    lead = s["t_sepsis"] - s["ilk_alarm"]
    s["erken_uyari_saat"] = lead
    s["kategori"] = np.select(
        [
            s["sepsis"] & (lead >= 0) & (lead <= 12),
            s["sepsis"] & (lead > 12),
            s["sepsis"] & (lead < 0),
            s["sepsis"] & lead.isna(),
            ~s["sepsis"] & (s["alarm_saati"] > 0),
        ],
        CATEGORIES[:5],
        default=CATEGORIES[5],
    )
    return s


@st.cache_data
def load_patient(pid: str) -> pd.DataFrame:
    return pd.read_parquet(DATASET_PARQUET, filters=[("patient_id", "==", pid)]).sort_values("hour")


@st.cache_resource
def get_model(name: str):
    return load_lgbm(name)


@st.cache_data
def patient_shap(model_name: str, pid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hastanın her saati için SHAP değerleri ve özellik değerleri."""
    booster = get_model(model_name)
    X = pd.read_parquet(FEATURES_PARQUET, columns=["hour"] + booster.feature_name(),
                        filters=[("patient_id", "==", pid)]).sort_values("hour").set_index("hour")
    shap, _ = shap_values(booster, X)
    return shap, X


def reasons_figure(shap_row: pd.Series, x_row: pd.Series) -> go.Figure:
    """Seçilen saatte riski en çok artıran ve azaltan özellikler."""
    top = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index[:N_REASONS])[::-1]
    fmt = lambda v: "ölçülmedi" if pd.isna(v) else f"{v:.3g}"  # noqa: E731
    labels = [f"{feature_label(f)} = {fmt(x_row[f])}" for f in top.index]
    fig = go.Figure(go.Bar(
        x=top.values, y=labels, orientation="h",
        marker_color=["#c0392b" if v > 0 else "#2980b9" for v in top.values],
        hovertemplate="%{y}<br>katkı: %{x:+.2f}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color="#555555", width=1))
    fig.update_layout(height=60 + 38 * len(top), margin=dict(l=10, r=10, t=10, b=30),
                      xaxis_title="← riski azaltır · riski artırır →")
    return fig


def overview(summary: pd.DataFrame) -> None:
    septic, non = summary[summary["sepsis"]], summary[~summary["sepsis"]]
    before = (septic["erken_uyari_saat"] >= 0).mean()
    on_time = septic["kategori"].eq(CATEGORIES[0]).mean()
    med_lead = septic.loc[septic["erken_uyari_saat"] >= 0, "erken_uyari_saat"].median()
    false_alarm = (non["alarm_saati"] > 0).mean()
    c = st.columns(5)
    c[0].metric("Hasta", f"{len(summary):,}".replace(",", "."), f"{len(septic)} sepsis", delta_color="off")
    c[1].metric("Sepsisten önce alarm", f"%{100 * before:.0f}", help="İlk alarmın klinik sepsis anından önce geldiği sepsis hastaları")
    c[2].metric("Zamanında (0-12 sa önce)", f"%{100 * on_time:.0f}", help="İlk alarm sepsisten 0-12 saat önce")
    c[3].metric("Medyan erken uyarı", f"{med_lead:.0f} saat", help="Sepsisten önce alarm alanlarda, ilk alarm ile sepsis arası")
    c[4].metric("Yanlış alarm alan hasta", f"%{100 * false_alarm:.0f}", help="Sepsis olmayan hastalardan en az bir alarm alanlar")


def patient_figure(raw: pd.DataFrame, pred: pd.DataFrame, info: pd.Series, upto: int) -> go.Figure:
    raw, pred = raw[raw["hour"] <= upto], pred[pred["hour"] <= upto]
    n_hours = int(info["saat"])
    fig = make_subplots(
        rows=1 + len(VITAL_ROWS), cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.28] + [0.72 / len(VITAL_ROWS)] * len(VITAL_ROWS),
        subplot_titles=["Modelin sepsis risk skoru"] + [t for t, _ in VITAL_ROWS],
    )
    th = float(pred["threshold"].iloc[0]) if len(pred) else 0
    fig.add_trace(go.Scatter(x=pred["hour"], y=pred["score"], mode="lines", name="Risk",
                             line=dict(color="#c0392b", width=2.5)), row=1, col=1)
    alarms = pred[pred["alarm"]]
    fig.add_trace(go.Scatter(x=alarms["hour"], y=alarms["score"], mode="markers", name="Alarm",
                             marker=dict(color="#7b241c", size=9, symbol="triangle-up",
                                         line=dict(color="white", width=1))), row=1, col=1)
    fig.add_hline(y=th, line=dict(color="#7f8c8d", dash="dash"), annotation_text="alarm eşiği",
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
        fig.add_annotation(x=t, y=1, yref="y domain", text="Klinik sepsis anı", showarrow=False,
                           xanchor="right", yanchor="top", font=dict(color="#c0392b"), row=1, col=1)

    fig.update_xaxes(range=[-0.5, n_hours - 0.5])
    fig.update_xaxes(title_text="Yoğun bakımdaki saat", row=1 + len(VITAL_ROWS), col=1)
    fig.update_layout(height=820, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def main() -> None:
    st.title("🩺 SepsisAI: Yoğun Bakım Paneli")
    st.caption("Test setindeki gerçek (anonim) yoğun bakım hastaları üzerinde LightGBM modelinin saat saat tahminleri. "
               "⚠️ Eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.")

    with st.sidebar:
        st.header("Hasta seçimi")
        setup = SETUPS[st.radio("Veri seti", list(SETUPS))]
        model = MODELS[st.radio(
            "Model", list(MODELS),
            help="Zaman bilgisi olmayan model, yoğun bakımda geçen süreyi ve ölçüm sayılarını görmez. "
                 "Tam model alarmlarının çoğunu bu kısayola dayandırıyor (bkz. reports/06_aciklanabilirlik.md).")]
        summary = patient_summary(setup, model)
        counts = summary["kategori"].value_counts()
        options = [c for c in CATEGORIES if c in counts]
        category = st.selectbox("Durum", options, format_func=lambda c: f"{c} ({counts[c]})")
        pool = summary[summary["kategori"] == category]
        if st.button("🎲 Rastgele hasta", width="stretch"):
            st.session_state["pid"] = pool.sample(1).index[0]
        ids = pool.sort_values("saat", ascending=False).index.tolist()
        if st.session_state.get("pid") not in ids:
            st.session_state["pid"] = ids[0]
        pid = st.selectbox("Hasta", ids, key="pid", format_func=lambda p: f"{p} · {int(pool.loc[p, 'saat'])} saat")
        st.divider()
        st.markdown(
            "**Grafik nasıl okunur?**\n\n"
            "- 🔴 Kırmızı dikey çizgi: klinik sepsis anı\n"
            "- 🟩 Yeşil bant: ideal alarm penceresi (12 sa önce → 3 sa sonra)\n"
            "- ▲ Kırmızı üçgen: modelin alarm verdiği saatler"
        )

    overview(summary)
    st.divider()

    info = summary.loc[pid]
    raw = load_patient(pid)
    pred = load_predictions(setup, model)
    pred = pred[pred["patient_id"] == pid]
    n = int(info["saat"])

    left, right = st.columns([3, 1])
    with right:
        st.subheader(pid)
        first = raw.iloc[0]
        gender = {0: "Kadın", 1: "Erkek"}.get(int(first["Gender"]), "?")
        st.write(f"**{int(first['Age'])} yaş, {gender}** · hastane {first['hospital']}")
        st.write(f"Yoğun bakımda **{n} saat**")
        st.write(f"Durum: **{info['kategori']}**")
        if info["sepsis"]:
            st.write(f"Klinik sepsis anı: **{int(info['t_sepsis'])}. saat**")
        if pd.notna(info["ilk_alarm"]):
            st.write(f"İlk alarm: **{int(info['ilk_alarm'])}. saat**")
            if info["sepsis"]:
                lead = info["erken_uyari_saat"]
                st.write(f"Erken uyarı: **{lead:+.0f} saat**" + ("" if lead >= 0 else " (geç)"))
        st.write(f"Alarmlı saat: **{int(info['alarm_saati'])}** / {n}")

        upto = st.slider("Saati oynat ▶", 0, n - 1, n - 1, help="Hastanın o saate kadarki halini gösterir")
        now = pred[pred["hour"] == upto].iloc[0]
        st.metric("Bu saatteki risk", f"{now['score']:.3f}",
                  "ALARM" if now["alarm"] else "sessiz", delta_color="inverse" if now["alarm"] else "off")

        st.markdown("**Son tahlil değerleri**")
        labs = raw[raw["hour"] <= upto][LABS_SHOWN].ffill().iloc[-1].round(2)
        labs = labs.map(lambda v: "ölçülmedi" if pd.isna(v) else f"{v:g}")
        st.dataframe(labs.rename("değer").to_frame(), width="stretch")

    with left:
        st.plotly_chart(patient_figure(raw, pred, info, upto), width="stretch")
        st.subheader(f"{upto}. saatte model neden bu riski verdi?")
        st.caption("SHAP: her çubuk, o özelliğin bu saatteki tahmini ne kadar yukarı (kırmızı) ya da aşağı "
                   "(mavi) ittiğini gösterir. En etkili özellikler gösteriliyor.")
        shap, X = patient_shap(f"{model}_{setup}", pid)
        st.plotly_chart(reasons_figure(shap.loc[upto], X.loc[upto]), width="stretch")


main()
