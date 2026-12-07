"""I use these tests to make sure clearing removes the chart before a fresh result is serialised."""

import math
from pathlib import Path

import pytest

import app
from src.core.preprocessing import INPUT_COLUMNS
from src.model.assess_final import FINAL_EXAMPLES


@pytest.mark.parametrize("clear_route", ["empty", "edit", "invalid"])
def test_clearing_removes_plot_before_valid_numeric_result_recovers(clear_route):
    """I check clearing removes the native EBM chart, and a valid result then draws the same 20 bars again."""
    assert Path(app.__file__).resolve() == Path(__file__).resolve().parents[1] / "app.py"
    record = dict(FINAL_EXAMPLES["Declined example"])
    values = [record[name] for name in INPUT_COLUMNS]
    before = app.check(*values)[4].axes[0]
    if clear_route == "empty":
        cleared = app.empty_outputs("No result yet")[4]
    elif clear_route == "edit":
        cleared = app.clear_result()[4]
    else:
        invalid = dict(record, annual_income_gbp=0)
        failed = app.check(*[invalid[name] for name in INPUT_COLUMNS])
        assert failed[0] == "" and failed[1].startswith("Please check")
        cleared = failed[4]
    assert cleared is None
    assert app.chart.postprocess(cleared) is None
    figure = app.check(*values)[4]
    assert app.chart.postprocess(figure) is not None
    after = figure.axes[0]
    labels = [label.get_text() for label in after.get_yticklabels()]
    assert labels == [label.get_text() for label in before.get_yticklabels()] and len(labels) == 20
    widths = [bar.get_width() for bar in after.patches]
    assert widths == [bar.get_width() for bar in before.patches]
    assert all(math.isfinite(width) for width in widths)
    assert [abs(width) for width in widths] == sorted((abs(width) for width in widths), reverse=True)
