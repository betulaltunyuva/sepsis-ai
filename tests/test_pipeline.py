"""The pipeline runner knows every step once, in an order that respects the known dependencies."""

import pytest

from sepsisai.pipeline import ORDER, SCRIPTS, main, select


def position(n: int) -> int:
    return [s.number for s in ORDER].index(n)


def test_every_script_appears_once():
    numbers = sorted(int(p.name[:2]) for p in SCRIPTS.glob("[0-9][0-9]_*.py"))
    assert sorted(s.number for s in ORDER) == numbers
    for s in ORDER:
        assert s.script.exists()


@pytest.mark.parametrize("step, needs", [
    (16, [13, 14, 17, 19, 21]), (23, [13, 14, 17, 19, 21]), (24, [13, 14, 17, 19, 21]),
    (25, [6, 8, 13, 32, 35]), (9, [8]), (11, [10]), (34, [33]), (38, [8, 5]), (39, [8]),
    (40, [14, 17, 19, 21, 26, 28, 30, 33, 39]), (41, [8]), (42, [41]), (43, [42]), (44, [6, 8, 13]), (45, [13, 41, 44]),
])
def test_dependencies_run_first(step, needs):
    for n in needs:
        assert position(n) < position(step), f"step {n} must run before step {step}"


def test_reports_run_after_the_step_that_produces_their_results():
    for s in ORDER:
        if s.report_only and s.number > 1:
            assert position(s.number) > position(s.number - 1) or s.number in (16, 23, 24, 25, 38)


def test_select_filters_keep_run_order():
    assert [s.number for s in select(first=22, last=25)] == [22, 23, 24, 25]
    assert [s.number for s in select(only=[25, 16, 38])] == [16, 38, 25]
    assert all(s.report_only for s in select(reports_only=True))
    with pytest.raises(ValueError):
        select(only=[99])


def test_dry_run_prints_without_running(capsys):
    main(["--only", "36", "37", "--dry-run"])
    out = capsys.readouterr().out
    assert "scripts/36_shortcut_check.py" in out and "scripts/37_shortcut_check_external.py" in out
