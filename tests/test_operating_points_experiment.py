"""Checks for the operating-points study, using small invented scores (no real data, no model)."""
import numpy as np
import pytest

from experiments.operating_points import run as operating_points
from experiments.operating_points.run import (caught_within, cutoff_for_cap, false_flag_cap, false_flags_to_reach, frontier)

SCORES = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
LABELS = np.array([1, 0, 1, 0, 0])  # 1 is a default, so the non-defaults are the 0.8, 0.6 and 0.5 scores


def test_false_flag_cap_rounds_down():
    assert false_flag_cap(1.0, 3574) == 35
    assert false_flag_cap(5.0, 3574) == 178
    assert false_flag_cap(5.0, 100) == 5  # exactly 5 must not be lost to floating-point rounding


def test_cutoff_is_the_lowest_one_inside_the_cap():
    # With one false flag allowed, 0.7 still fits (only the 0.8 non-default is flagged) and 0.6 does not.
    assert cutoff_for_cap(SCORES, LABELS == 0, cap=1) == 0.7


def test_extra_rule_uses_up_the_budget():
    extra = np.array([False, False, False, True, False])  # the rule flags the 0.6 non-default
    assert cutoff_for_cap(SCORES, LABELS == 0, cap=1, extra=extra) == 0.9
    both = np.array([False, False, False, True, True])
    assert cutoff_for_cap(SCORES, LABELS == 0, cap=1, extra=both) is None


def test_equal_scores_are_never_split():
    steps = frontier(np.array([0.8, 0.8, 0.5]), np.array([1, 0, 0]))
    assert caught_within(steps, cap=0) == (0, 0)  # the first score already carries a false flag
    assert caught_within(steps, cap=1) == (1, 1)


def test_false_flags_to_reach_a_target():
    steps = frontier(SCORES, LABELS)
    assert false_flags_to_reach(steps, 2) == 1
    assert false_flags_to_reach(steps, 3) is None


def test_existing_results_are_not_overwritten(tmp_path):
    (tmp_path / "report.md").write_text("earlier")
    with pytest.raises(FileExistsError):
        operating_points.main(tmp_path)
    assert (tmp_path / "report.md").read_text() == "earlier"
