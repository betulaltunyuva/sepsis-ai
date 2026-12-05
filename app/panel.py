"""SepsisAI yoğun bakım paneli.

Sekmeler:
  Hasta takibi           test setindeki bir hastanın yoğun bakım sürecini saat saat oynatır: vital bulgular,
                         risk skoru, alarm anı, gerçek sepsis anı ve seçilen saatte modelin gerekçesi (SHAP)
  Model karşılaştırması  tüm modellerin skorları ve alarm kuralları
  Proje hakkında         veri, yöntem ve sınırlılıklar

Çalıştırma:  streamlit run app/panel.py

İki modda çalışır:
  Tam mod   veri ve modeller varsa (scripts/02, 06, 08 ve 13 çalıştırılmışsa) tüm test hastaları
  Demo modu bunlar yoksa demo/ klasöründeki küçük paketle (scripts/25): birkaç düzine hasta, önceden hesaplanmış
            tahminler ve SHAP gerekçeleri. Streamlit Community Cloud'daki canlı demo bu moddadır.
            SEPSISAI_DEMO=1 ortam değişkeni demo modunu zorlar.

⚠️ Eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Paket kurulu değilse (ör. Streamlit Community Cloud) src/ klasöründen yüklenir
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, FIGURES_DIR, MODELS_DIR, REPORTS_DIR  # noqa: E402
from sepsisai.dashboard import (CATEGORIES, DEMO_DIR, UNITS, apply_policy, overview_metrics,  # noqa: E402
                                patient_summary as summarize, patient_units, row_thresholds, threshold_for,
                                unit_thresholds_for)
from sepsisai.features import feature_label  # noqa: E402

RESULTS_DIR = REPORTS_DIR / "results"
SETUPS = {
    "İç test seti (iki hastane karışık)": "internal",
    "B hastanesi (model sadece A'da eğitildi)": "external",
}
MODELS = {
    "LightGBM (tüm özellikler)": "lgbm",
    "LightGBM (zaman bilgisi yok)": "lgbm_no_time",
}
POLICIES = {
    "Ham skor": "ham",
    "3 saatlik ortalama": "ort3",
}
RULES = {
    "Tek eşik (tüm hastalar)": "tek",
    "Ünite bazında (eşit yanlış alarm)": "unite",
}
UNIT_THRESHOLDS = "14_panel_unit_thresholds.json"
N_REASONS = 6
VITAL_ROWS = [
    ("Nabız", ["HR"]),
    ("Tansiyon", ["SBP", "MAP", "DBP"]),
    ("Ateş (°C)", ["Temp"]),
    ("Solunum/dk", ["Resp"]),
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

st.set_page_config(page_title="SepsisAI Paneli", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------- veri

@st.cache_data
def load_json(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else pd.DataFrame()


@st.cache_data
def unit_threshold_table() -> pd.DataFrame:
    """Ünite bazında eşikler (scripts/32); yoksa boş tablo ve panel sadece tek eşik sunar."""
    path = DEMO_DIR / UNIT_THRESHOLDS if DEMO else RESULTS_DIR / UNIT_THRESHOLDS
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["thresholds"])


@st.cache_data
def load_units() -> pd.Series:
    """Hasta → yoğun bakım ünitesi (micu, sicu, unknown)."""
    source = DEMO_DIR / "patients.parquet" if DEMO else DATASET_PARQUET
    return patient_units(pd.read_parquet(source, columns=["patient_id", "Unit1", "Unit2"]))


def thresholds(setup: str, model: str, policy: str, rule: str) -> dict[str, float]:
    """Seçilen kuralda her ünitenin eşiği (tek eşikte üçü de aynı)."""
    if rule == "unite":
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
    """Üstteki metrikler: demo modunda da tüm test setinden (demo/overview.json)."""
    if DEMO:
        key = f"{setup}|{model}|{policy}" + ("|unite" if rule == "unite" else "")
        return json.loads((DEMO_DIR / "overview.json").read_text(encoding="utf-8"))[key]
    return overview_metrics(patient_summary(setup, model, policy, rule), load_units())


@st.cache_data
def load_patient(pid: str) -> pd.DataFrame:
    source = DEMO_DIR / "patients.parquet" if DEMO else DATASET_PARQUET
    return pd.read_parquet(source, filters=[("patient_id", "==", pid)]).sort_values("hour")


@st.cache_resource
def get_model(name: str):
    from sepsisai.modeling import load_lgbm  # sadece tam modda gerekir (demo LightGBM'siz çalışır)
    return load_lgbm(name)


@st.cache_data
def patient_reasons(model: str, setup: str, pid: str) -> pd.DataFrame:
    """Hastanın her saati için SHAP'a göre en etkili özellikler: saat, özellik, katkı ve özelliğin değeri."""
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
    long["value"] = X.to_numpy().ravel()  # shap.stack() ile aynı sıra: saat saat, özellik sütun sırasıyla
    long["rank"] = long.groupby("hour")["shap"].transform(lambda v: v.abs().rank(ascending=False, method="first"))
    return long[long["rank"] <= N_REASONS][["hour", "feature", "shap", "value"]]


# ---------------------------------------------------------------- grafikler

def patient_figure(raw: pd.DataFrame, pred: pd.DataFrame, info: pd.Series, upto: int, smoothed: bool) -> go.Figure:
    raw, pred = raw[raw["hour"] <= upto], pred[pred["hour"] <= upto]
    n_hours = int(info["saat"])
    fig = make_subplots(
        rows=1 + len(VITAL_ROWS), cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.28] + [0.72 / len(VITAL_ROWS)] * len(VITAL_ROWS),
        subplot_titles=["Modelin sepsis risk skoru"] + [t for t, _ in VITAL_ROWS],
    )
    th = float(pred["threshold"].iloc[0]) if len(pred) else 0
    if smoothed:
        fig.add_trace(go.Scatter(x=pred["hour"], y=pred["raw"], mode="lines", name="Ham risk",
                                 line=dict(color="#e6b0aa", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=pred["hour"], y=pred["score"], mode="lines",
                             name="3 sa ortalama risk" if smoothed else "Risk",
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


def reasons_figure(reasons: pd.DataFrame) -> go.Figure:
    """Seçilen saatte riski en çok artıran ve azaltan özellikler (sütunlar: feature, shap, value)."""
    top = reasons.reindex(reasons["shap"].abs().sort_values(ascending=False).index[:N_REASONS])[::-1]
    fmt = lambda v: "ölçülmedi" if pd.isna(v) else f"{v:.3g}"  # noqa: E731
    labels = [f"{feature_label(f)} = {fmt(v)}" for f, v in zip(top["feature"], top["value"])]
    fig = go.Figure(go.Bar(
        x=top["shap"], y=labels, orientation="h",
        marker_color=["#c0392b" if v > 0 else "#2980b9" for v in top["shap"]],
        hovertemplate="%{y}<br>katkı: %{x:+.2f}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color="#555555", width=1))
    fig.update_layout(height=60 + 38 * len(top), margin=dict(l=10, r=10, t=10, b=30),
                      xaxis_title="← riski azaltır · riski artırır →")
    return fig


# ---------------------------------------------------------------- sekmeler

def overview(m: dict) -> None:
    c = st.columns(5)
    c[0].metric("Hasta", f"{m['hasta']:,}".replace(",", "."), f"{m['sepsis']} sepsis", delta_color="off")
    c[1].metric("Zamanında yakalanan", f"%{100 * m['zamaninda']:.0f}",
                help="Sepsis hastalarından, ideal pencerede (sepsisten 12 sa önce → 3 sa sonra) en az bir alarm alanlar")
    c[2].metric("İlk alarmı çok erken", f"%{100 * m['cok_erken']:.0f}",
                help="Sepsis hastalarından, ilk alarmı sepsisten 12 saatten daha önce gelenler")
    c[3].metric("Yanlış alarm alan hasta", f"%{100 * m['yanlis_alarm']:.0f}",
                help="Sepsis olmayan hastalardan en az bir alarm alanlar")
    c[4].metric("Günlük yeni alarm", f"{m['gunluk_alarm']:.2f}",
                help="Hasta-günü başına yeni başlayan alarm sayısı (hemşirenin duyduğu alarm)")
    if "yanlis_alarm_unite" in m:
        st.caption("**Yoğun bakım tipine göre yanlış alarm alan hasta:** "
                   + " · ".join(f"{UNITS[u]} %{100 * v:.0f}" for u, v in m["yanlis_alarm_unite"].items()))


def patient_tab(setup: str, model: str, policy: str, rule: str) -> None:
    summary = patient_summary(setup, model, policy, rule)
    with st.sidebar:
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
            "- ▲ Koyu kırmızı üçgen: modelin alarm verdiği saatler"
        )

    overview(cohort_metrics(setup, model, policy, rule))
    if DEMO:
        st.caption(f"Metrikler tüm test setinden hesaplandı. Demoda bu setten seçilmiş {len(summary)} hasta "
                   "incelenebilir; soldaki listede her sonuç türünden örnekler var.")
    st.divider()

    info = summary.loc[pid]
    raw = load_patient(pid)
    pred = load_predictions(setup, model, policy, rule)
    pred = pred[pred["patient_id"] == pid]
    n = int(info["saat"])

    left, right = st.columns([3, 1])
    with right:
        st.subheader(pid)
        first = raw.iloc[0]
        gender = {0: "Kadın", 1: "Erkek"}.get(int(first["Gender"]), "?")
        st.write(f"**{int(first['Age'])} yaş, {gender}** · hastane {first['hospital']}")
        unit = load_units().get(pid, "unknown")
        st.write(f"Yoğun bakım: **{UNITS[unit]}** · alarm eşiği **{float(pred['threshold'].iloc[0]):.3f}**")
        st.write(f"Yoğun bakımda **{n} saat**")
        st.write(f"Durum: **{info['kategori']}**")
        if info["sepsis"]:
            st.write(f"Klinik sepsis anı: **{int(info['t_sepsis'])}. saat**")
        if pd.notna(info["ilk_alarm"]):
            st.write(f"İlk alarm: **{int(info['ilk_alarm'])}. saat**")
            if info["sepsis"]:
                lead = info["erken_uyari_saat"]
                st.write(f"Erken uyarı: **{lead:+.0f} saat**" + ("" if lead >= 0 else " (geç)"))
        st.write(f"Alarmlı saat: **{int(info['alarm_saati'])}** / {n} · yeni alarm: **{int(info['yeni_alarm'])}**")

        upto = st.slider("Saati oynat ▶", 0, n - 1, n - 1, help="Hastanın o saate kadarki halini gösterir")
        now = pred[pred["hour"] == upto].iloc[0]
        st.metric("Bu saatteki risk", f"{now['score']:.3f}",
                  "ALARM" if now["alarm"] else "sessiz", delta_color="inverse" if now["alarm"] else "off")

        st.markdown("**Son tahlil değerleri**")
        labs = raw[raw["hour"] <= upto][LABS_SHOWN].ffill().iloc[-1].round(2)
        labs = labs.map(lambda v: "ölçülmedi" if pd.isna(v) else f"{v:g}")
        st.dataframe(labs.rename("değer").to_frame(), width="stretch")

    with left:
        st.plotly_chart(patient_figure(raw, pred, info, upto, smoothed=policy == "ort3"), width="stretch")
        st.subheader(f"{upto}. saatte model neden bu riski verdi?")
        st.caption("SHAP: her çubuk, o özelliğin bu saatteki tahmini ne kadar yukarı (kırmızı) ya da aşağı "
                   "(mavi) ittiğini gösterir. En etkili özellikler gösteriliyor"
                   + (" (3 saatlik ortalama değil, o saatin ham skoru açıklanıyor)." if policy == "ort3" else "."))
        reasons = patient_reasons(model, setup, pid)
        st.plotly_chart(reasons_figure(reasons[reasons["hour"] == upto]), width="stretch")


def comparison_tab(setup: str) -> None:
    setup_name = {"internal": "İç test", "same_hospital": "A → A", "external": "A → B"}
    names = {"sirs": "SIRS (klinik kural)", "logreg": "Lojistik regresyon", "lgbm": "LightGBM",
             "lgbm_no_time": "LightGBM (zaman bilgisi yok)", "gru": "GRU", "transformer": "Nedensel Transformer"}
    res = pd.concat([load_json("04_metrics.json"), load_json("05_metrics.json")])
    res = res[res["model"].isin(names)].drop_duplicates(["setup", "model"])
    table = res.pivot(index="model", columns="setup", values="utility")
    table = table.reindex(index=[m for m in names if m in table.index],
                          columns=[s for s in setup_name if s in table.columns])
    table.index, table.columns = [names[m] for m in table.index], [setup_name[s] for s in table.columns]

    st.subheader("Modellerin skorları")
    st.caption("PhysioNet 2019 normalize utility: 1 = kusursuz zamanlama, 0 = hiç alarm vermemek. "
               "A → B: model sadece A hastanesinde eğitildi, hiç görmediği B hastanesinde test edildi.")
    st.dataframe(table.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, color="#d5f5e3"), width="stretch")

    st.subheader("Alarm kuralları")
    st.caption("Aynı risk skoruyla daha az ve daha anlamlı alarm verilebilir mi? Eşikler doğrulama setinde seçildi.")
    pol = load_json("06_alarm_policies.json").query("setup == @setup")
    pol = pol.assign(
        kural=pol["model"].map({v: k for k, v in MODELS.items()}) + " · " + pol["policy"].map(
            {"ham": "ham skor", "ort3": "3 sa ortalama", "ust_uste2": "2 sa üst üste", "ust_uste3": "3 sa üst üste"})
        + pol["rule"].map(lambda r: "" if r == "utility_en_iyi" else f" · {r.replace('yanlis_alarm<=', 'yanlış alarm ≤ ')}")
    ).set_index("kural")
    cols = {"utility": "utility", "zamaninda_yakalanan_%": "zamanında yakalanan %",
            "yanlis_alarm_hasta_%": "yanlış alarm alan hasta %", "yeni_alarm_gunluk": "günlük yeni alarm"}
    st.dataframe(pol[list(cols)].rename(columns=cols).style.format("{:.2f}"), width="stretch")

    c1, c2 = st.columns(2)
    for col, (img, caption) in zip([c1, c2], [
        ("alarm_dengesi.png", "Yanlış alarm ile zamanında yakalama arasındaki denge (iç test)"),
        ("shap_onem.png", "Model en çok neye bakıyor? (SHAP, iç test)"),
    ]):
        if (FIGURES_DIR / img).exists():
            col.image(str(FIGURES_DIR / img), caption=caption)


def about_tab() -> None:
    st.markdown("""
### SepsisAI nedir?
Yoğun bakım hastalarının saatlik vital bulgu ve laboratuvar verilerinden **sepsisi klinik tanıdan saatler önce**
tahmin etmeye çalışan bir makine öğrenmesi projesi.

### Veri
[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/):
iki hastaneden (A ve B) ~40.000 yoğun bakım hastası, saatlik 40 değişken. Hastaların %7,3'ünde sepsis gelişiyor.

### Yöntem
- **Değerlendirme:** hasta bazlı bölme; yarışmanın resmi *utility* skoru; A'da eğitip B'de test eden dış doğrulama
- **Modeller:** klinik kurallar (SIRS, qSOFA), lojistik regresyon, LightGBM (194 elle hazırlanmış özellik),
  GRU ve nedensel Transformer (ham saatlik diziler)
- **Açıklanabilirlik:** her tahmin için SHAP değerleri
- **Alarm dengesi:** yanlış alarm ile zamanında yakalama arasındaki denge, alarm kuralları

### Önemli bulgular
1. LightGBM aynı hastanede en iyi model (utility 0,45), ama **başka hastaneye taşınınca belirgin şekilde düşüyor** (0,26).
2. Sepsis hastalarının kaydı sepsis anından ~3 saat sonra kesiliyor; bu yüzden model **"yoğun bakımdaki saat"
   özelliğini veri setine özgü bir kısayol** olarak kullanıyor. Zaman bilgisi olmayan model daha az skorla
   ama klinik olarak daha anlamlı gerekçelerle alarm veriyor.
3. "3 saatlik ortalama" alarm kuralı, skoru neredeyse değiştirmeden yeni alarm sayısını ~%30 azaltıyor.
4. Kısayolun işlemediği **ilk 48 saatte** skorlar yarıya iniyor (0,451 → 0,234) ve hiç görülmemiş hastanede modeller
   klinik kural seviyesine düşüyor. Yine de saat sabit tutulduğunda ayırt etme gücü gerçek (AUROC 0,79–0,84).
   Bu yüzden paneldeki skorlar, bu veri setinin standart (tam kayıt) değerlendirmesine göre iyimser.
5. Kısayolu öğrenemeyecek şekilde eğitmek (sadece ilk 48 saatle) aynı hastanede neredeyse bedelsiz, ama başka
   hastaneye taşınmayı düzeltmiyor.
6. **Hastaneye uyarlama işe yarıyor:** A modeline B'nin verisiyle ince ayar yapılınca B'nin ilk 48 saatinde skor
   0,023'ten 0,134'e (5.000 hasta) ve 0,173'e (10.000 hasta) çıkıyor. Sadece alarm eşiğini ayarlamak yetmiyor.
7. **Tek eşik, yoğun bakım tiplerine eşit davranmıyor:** B hastanesinde dahili YBÜ'deki sepsis olmayan hastalar
   çok daha fazla yanlış alarm alıyor. Her tipe aynı yanlış alarm oranını veren, ~1.000 yerel hastayla seçilen
   ünite eşikleri bu farkı kapatıyor ve skoru biraz artırıyor (soldaki "Alarm eşiği" seçeneği).

### Sınırlılıklar
- Sadece iki hastane; gerçek bir hastanede test edilmedi.
- Her model tek bir kez eğitildi; küçük farklar gürültü olabilir.
- Veri setinin yapısı (kayıtların kesilmesi) tam kayıt skorlarını iyimser gösteriyor (bkz. reports/09_kisayol_etkisi.md).
- B hastanesinde ünite eşikleri, panelde de gösterilen 10.000 B hastasıyla seçildi; bu seçenekte B'deki sayılar
  biraz iyimser.

⚠️ **Eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.**
""")


def main() -> None:
    st.title("🩺 SepsisAI: Yoğun Bakım Paneli")
    st.caption("Test setindeki gerçek (anonim) yoğun bakım hastaları üzerinde LightGBM modelinin saat saat tahminleri. "
               "⚠️ Eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.")

    if DEMO:
        st.info("**Demo modu:** Bu sürüm, tam veri seti yerine test setinden seçilmiş birkaç düzine hastayla çalışıyor. "
                "Tahminler ve SHAP gerekçeleri projenin modellerinden önceden hesaplandı. "
                "Kaynak kod: [github.com/betulaltunyuva/sepsis-ai](https://github.com/betulaltunyuva/sepsis-ai)", icon="🧪")
    else:
        missing = {path: script for path, script in REQUIRED.items() if not path.exists()}
        if missing:
            st.error("Panel için gereken dosyalar eksik. Önce şu script'leri sırayla çalıştırın:\n\n"
                     + "\n".join(f"- `python {s}` → `{p.name}`" for p, s in missing.items()))
            st.stop()

    with st.sidebar:
        st.header("Ayarlar")
        setup = SETUPS[st.radio("Veri seti", list(SETUPS))]
        model = MODELS[st.radio(
            "Model", list(MODELS),
            help="Zaman bilgisi olmayan model, yoğun bakımda geçen süreyi ve ölçüm sayılarını görmez. "
                 "Tam model alarmlarının çoğunu bu kısayola dayandırıyor (bkz. reports/06_aciklanabilirlik.md).")]
        policy = POLICIES[st.radio(
            "Alarm kuralı", list(POLICIES),
            help="3 saatlik ortalama, tek saatlik sıçramaları yumuşatır: yeni alarm sayısı ~%30 azalır, "
                 "skor neredeyse aynı kalır (bkz. reports/06_alarm_dengesi.md).")]
        rules = RULES if not unit_threshold_table().empty else {k: v for k, v in RULES.items() if v == "tek"}
        rule = rules[st.radio(
            "Alarm eşiği", list(rules),
            help="Tek eşikte bazı yoğun bakım tipleri çok daha fazla yanlış alarm alıyor. Ünite bazında eşik, her "
                 "tipte (dahili, cerrahi, ünite kayıtlı değil) sepsis olmayan hastaların yanlış alarm oranını "
                 "eşitler. B hastanesinde eşikler B'nin 10.000 hastasıyla seçildi; yerel veri gerekiyor "
                 "(bkz. reports/14_unite_esikleri.md).")]
        if rule == "unite":
            th = thresholds(setup, model, policy, rule)
            st.caption("Eşikler: " + " · ".join(f"{UNITS[u]} {th[u]:.3f}" for u in UNITS))
        st.divider()
        st.header("Hasta seçimi")

    tab_patient, tab_compare, tab_about = st.tabs(["🩺 Hasta takibi", "📊 Model karşılaştırması", "ℹ️ Proje hakkında"])
    with tab_patient:
        patient_tab(setup, model, policy, rule)
    with tab_compare:
        comparison_tab(setup)
    with tab_about:
        about_tab()


main()
