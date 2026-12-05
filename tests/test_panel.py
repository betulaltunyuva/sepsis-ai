"""Panelin hatasız açıldığını doğrulayan duman testi (veri ve modeller yoksa atlanır)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from sepsisai.config import REPORTS_DIR  # noqa: E402

PANEL = Path(__file__).resolve().parents[1] / "app" / "panel.py"
needs_results = pytest.mark.skipif(
    not (REPORTS_DIR / "results" / "06_predictions_internal.parquet").exists(),
    reason="Önce scripts/13_alarm_policy.py çalıştırılmalı",
)


@needs_results
@pytest.mark.parametrize("policy", ["Ham skor", "3 saatlik ortalama"])
@pytest.mark.parametrize("model", ["LightGBM (tüm özellikler)", "LightGBM (zaman bilgisi yok)"])
def test_panel_runs_without_errors(model, policy):
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[1].set_value(model)
    at.sidebar.radio[2].set_value(policy)
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 3
    assert any("neden bu riski verdi" in s.value for s in at.subheader)


@pytest.mark.parametrize("rule", ["Tek eşik (tüm hastalar)", "Ünite bazında (eşit yanlış alarm)"])
@pytest.mark.parametrize("setup", ["İç test seti (iki hastane karışık)", "B hastanesi (model sadece A'da eğitildi)"])
def test_panel_demo_mode(monkeypatch, setup, rule):
    """Canlı demo: tam veri ve modeller olmadan, sadece demo/ paketiyle çalışmalı (CI'da da çalışır)."""
    monkeypatch.setenv("SEPSISAI_DEMO", "1")
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value(setup).run()
    at.sidebar.radio[1].set_value("LightGBM (zaman bilgisi yok)").run()
    at.sidebar.radio[2].set_value("3 saatlik ortalama").run()
    at.sidebar.radio[3].set_value(rule).run()
    at.slider[0].set_value(5).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Demo modu" in i.value for i in at.info)
    assert any(s.value.startswith("5. saatte") for s in at.subheader)


@needs_results
def test_panel_external_setup_and_slider():
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value("B hastanesi (model sadece A'da eğitildi)").run()
    at.slider[0].set_value(0).run()
    assert not at.exception, at.exception
    assert any(s.value.startswith("0. saatte") for s in at.subheader)


@needs_results
def test_panel_unit_thresholds():
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value("B hastanesi (model sadece A'da eğitildi)").run()
    at.sidebar.radio[3].set_value("Ünite bazında (eşit yanlış alarm)").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Yoğun bakım tipine göre" in c.value for c in at.caption)
    assert any(c.value.startswith("Eşikler:") for c in at.sidebar.caption)
