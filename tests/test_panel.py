"""Smoke tests: the dashboard opens without errors (full-data tests are skipped without data and models)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from sepsisai.config import REPORTS_DIR  # noqa: E402

PANEL = Path(__file__).resolve().parents[1] / "app" / "panel.py"
HOME, NEW = "The two hospitals it learned from", "A hospital it has never seen"
AT_ONCE, AVERAGE = "As soon as the risk crosses the line", "When the 3-hour average crosses it"
NO_TIME, PER_UNIT = "Without time clues", "One for each type of ICU"
needs_results = pytest.mark.skipif(
    not (REPORTS_DIR / "results" / "06_predictions_internal.parquet").exists(),
    reason="Run scripts/13_alarm_policy.py first",
)


@needs_results
@pytest.mark.parametrize("policy", [AT_ONCE, AVERAGE])
@pytest.mark.parametrize("model", ["Main model", NO_TIME])
def test_panel_runs_without_errors(model, policy):
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio(key="model").set_value(model)
    at.sidebar.radio(key="policy").set_value(policy)
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 4
    assert any("Why did the model give this risk" in s.value for s in at.subheader)


@pytest.mark.parametrize("rule", ["The same for everyone", PER_UNIT])
@pytest.mark.parametrize("setup", [HOME, NEW])
def test_panel_demo_mode(monkeypatch, setup, rule):
    """Live demo: must run from the demo/ bundle alone, without the full data and models (also runs in CI)."""
    monkeypatch.setenv("SEPSISAI_DEMO", "1")
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio(key="setup").set_value(setup).run()
    at.sidebar.radio(key="model").set_value(NO_TIME).run()
    at.sidebar.radio(key="policy").set_value(AVERAGE).run()
    at.sidebar.radio(key="rule").set_value(rule).run()
    at.slider[0].set_value(5).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("This demo lets you follow a few dozen" in c.value for c in at.caption)
    assert any(m.value.startswith("This ") and "-year-old" in m.value for m in at.markdown)
    assert any(s.value.endswith("at hour 5?") for s in at.subheader)


@pytest.mark.parametrize("setup", [HOME, NEW])
def test_panel_shortcut_tab(monkeypatch, setup):
    """The shortcut tab runs from demo/shortcut.json alone; moving its controls updates the numbers."""
    monkeypatch.setenv("SEPSISAI_DEMO", "1")
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio(key="setup").set_value(setup).run()
    at.slider(key="shortcut_hour").set_value(48).run()
    at.select_slider(key="shortcut_horizon").set_value("first 24 hours").run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    assert any(m.label == "How many of them have sepsis" and m.value == "14%" for m in at.metric)
    assert any("main model's score falls" in c.value and "first 24 hours" in c.value for c in at.caption)


@needs_results
def test_panel_external_setup_and_slider():
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio(key="setup").set_value(NEW).run()
    at.slider[0].set_value(0).run()
    assert not at.exception, at.exception
    assert any(s.value.endswith("at hour 0?") for s in at.subheader)


@needs_results
def test_panel_unit_thresholds():
    at = AppTest.from_file(str(PANEL), default_timeout=180).run()
    at.sidebar.radio(key="setup").set_value(NEW).run()
    at.sidebar.radio(key="rule").set_value(PER_UNIT).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("by type of ICU" in c.value for c in at.caption)
    assert any(c.value.startswith("Alarm lines") for c in at.sidebar.caption)
