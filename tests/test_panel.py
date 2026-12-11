"""Smoke tests: the dashboard opens without errors (full-data tests are skipped without data and models)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from sepsisai.config import REPORTS_DIR  # noqa: E402

PANEL = Path(__file__).resolve().parents[1] / "app" / "panel.py"
needs_results = pytest.mark.skipif(
    not (REPORTS_DIR / "results" / "06_predictions_internal.parquet").exists(),
    reason="Run scripts/13_alarm_policy.py first",
)


@needs_results
@pytest.mark.parametrize("policy", ["Raw score", "3-hour average"])
@pytest.mark.parametrize("model", ["LightGBM (all features)", "LightGBM (no time features)"])
def test_panel_runs_without_errors(model, policy):
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[1].set_value(model)
    at.sidebar.radio[2].set_value(policy)
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 4
    assert any("Why did the model give this risk" in s.value for s in at.subheader)


@pytest.mark.parametrize("rule", ["One threshold (all patients)", "Per ICU unit (equal false alarms)"])
@pytest.mark.parametrize("setup", ["Internal test set (both hospitals)", "Hospital B (model trained on A only)"])
def test_panel_demo_mode(monkeypatch, setup, rule):
    """Live demo: must run from the demo/ bundle alone, without the full data and models (also runs in CI)."""
    monkeypatch.setenv("SEPSISAI_DEMO", "1")
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value(setup).run()
    at.sidebar.radio[1].set_value("LightGBM (no time features)").run()
    at.sidebar.radio[2].set_value("3-hour average").run()
    at.sidebar.radio[3].set_value(rule).run()
    at.slider[0].set_value(5).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Demo mode" in i.value for i in at.info)
    assert any(s.value.endswith("at hour 5?") for s in at.subheader)


@pytest.mark.parametrize("setup", ["Internal test set (both hospitals)", "Hospital B (model trained on A only)"])
def test_panel_shortcut_tab(monkeypatch, setup):
    """The shortcut tab runs from demo/shortcut.json alone; moving its controls updates the numbers."""
    monkeypatch.setenv("SEPSISAI_DEMO", "1")
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value(setup).run()
    at.slider(key="shortcut_hour").set_value(48).run()
    at.select_slider(key="shortcut_horizon").set_value("first 24 h").run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    assert any(m.label == "Septic among them" and m.value == "14%" for m in at.metric)
    assert any("LightGBM keeps" in c.value and "first 24 h" in c.value for c in at.caption)


@needs_results
def test_panel_external_setup_and_slider():
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value("Hospital B (model trained on A only)").run()
    at.slider[0].set_value(0).run()
    assert not at.exception, at.exception
    assert any(s.value.endswith("at hour 0?") for s in at.subheader)


@needs_results
def test_panel_unit_thresholds():
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio[0].set_value("Hospital B (model trained on A only)").run()
    at.sidebar.radio[3].set_value("Per ICU unit (equal false alarms)").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("by ICU type" in c.value for c in at.caption)
    assert any(c.value.startswith("Thresholds:") for c in at.sidebar.caption)
