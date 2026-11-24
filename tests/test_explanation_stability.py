"""My tests for the seed-stability review of the notice reasons."""

import json

import pandas as pd
import pytest

from src.studies import review_explanation_stability as stability


def test_comparison_counts_agreement_with_every_refit():
    """I check reason agreement is counted correctly against every seed refit."""
    reference = [("a", "b", "c"), ("a", "b"), ()]
    others = [[("a", "b", "c"), ("b", "a"), ()], [("a", "c", "b"), ("a", "d"), ()]]
    table = stability.compare(reference, others)
    assert table.first_reason_stable.tolist() == [True, False, True]
    assert table.reason_set_stable.tolist() == [True, False, True]
    assert table.reasons_always_in_top_three.tolist() == [3, 1, 0]


def test_saved_report_matches_its_reason_table():
    """I check the saved stability summary agrees with its table of reasons."""
    folder = stability.REPORT_DIR
    summary = json.loads((folder / "stability_metadata.json").read_text())
    table = pd.read_csv(folder / "reason_stability.csv")
    assert summary["declined_applicants"] == len(table)
    assert summary["first_reason_stable"] == pytest.approx(table.first_reason_stable.mean())
    assert summary["reason_set_stable"] == pytest.approx(table.reason_set_stable.mean())
    assert summary["reasons_always_in_top_three"] == pytest.approx(
        table.reasons_always_in_top_three.sum() / table.reason_count.sum())
    assert summary["final_test_used"] is False and summary["seeds"] == [42, 43, 44, 45, 46]


def test_review_refuses_the_reserved_test_split_before_reading(tmp_path, monkeypatch):
    """I check the stability review refuses the test file before reading any data."""
    def refuse(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("A CSV was read before the reserved path was refused.")
    monkeypatch.setattr(stability.pd, "read_csv", refuse)
    with pytest.raises(ValueError, match="(?i)reserved.*test"):
        stability.run(tmp_path / "test.csv", tmp_path / "out")
    assert not (tmp_path / "out").exists()
