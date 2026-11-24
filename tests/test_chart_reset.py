"""I use these tests to make sure clearing removes the chart before a fresh result is serialised."""

import math
from pathlib import Path

import pytest

import app
from src.core.preprocessing import INPUT_COLUMNS
from src.model.assess_final import FINAL_EXAMPLES


@pytest.mark.parametrize("clear_route", ["empty", "edit", "invalid"])
def test_clearing_removes_plot_before_valid_numeric_result_recovers(clear_route):
    """I check clearing removes stale axis and colour scales, and a valid result then recovers."""
    assert Path(app.__file__).resolve() == Path(__file__).resolve().parents[1] / "app.py"
    record = dict(FINAL_EXAMPLES["Declined example"])
    values = [record[name] for name in INPUT_COLUMNS]
    before = app.chart.postprocess(app.check(*values)[4]).model_dump()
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
    after = app.chart.postprocess(app.check(*values)[4]).model_dump()
    assert before["columns"] == after["columns"]
    assert before["datatypes"] == after["datatypes"]
    assert after["datatypes"][app.chart.x] == "quantitative"
    assert after["datatypes"][app.chart.y] == "nominal"
    assert before["data"] == after["data"] and len(after["data"]) == 10
    numeric_index = after["columns"].index(app.chart.x)
    assert all(math.isfinite(row[numeric_index]) for row in after["data"])
