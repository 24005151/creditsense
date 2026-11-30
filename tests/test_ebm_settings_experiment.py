"""I check the EBM-settings experiment's declarations and decision rule without fitting any model."""

import pandas as pd
import pytest

from experiments.ebm_settings.analysis import CONTROL, VARIANTS, check_variants, decide, summarise
from experiments.neural_followup.run import EBM_PARAMETERS


def _folds(name, average_precision, brier):
    """I build five fold results for one variant."""
    return pd.DataFrame({"variant": name, "fold": range(1, 6), "average_precision": average_precision,
                         "roc_auc": 0.84, "brier_score": brier, "log_loss": 0.40})


def _verdicts(control_ap, candidate_ap, candidate_brier):
    """I apply the declared rule to a control and one candidate and return each verdict."""
    frames = [_folds(CONTROL, control_ap, [0.130] * 5), _folds("candidate", candidate_ap, candidate_brier)]
    summary = summarise(pd.concat(frames, ignore_index=True))
    summary["decision"] = summary.apply(decide, axis=1)
    return dict(zip(summary["variant"], summary["decision"]))


def test_the_control_changes_nothing_and_every_variant_changes_exactly_one_setting():
    assert check_variants(VARIANTS, EBM_PARAMETERS)
    assert VARIANTS[CONTROL] == {}
    assert all(len(changes) == 1 for name, changes in VARIANTS.items() if name != CONTROL)


def test_a_variant_that_repeats_a_control_setting_or_changes_two_is_refused():
    with pytest.raises(ValueError):
        check_variants({CONTROL: {}, "same": {"outer_bags": EBM_PARAMETERS["outer_bags"]}}, EBM_PARAMETERS)
    with pytest.raises(ValueError):
        check_variants({CONTROL: {}, "two": {"max_bins": 64, "learning_rate": 0.01}}, EBM_PARAMETERS)
    with pytest.raises(ValueError):
        check_variants({CONTROL: {"outer_bags": 8}}, EBM_PARAMETERS)


def test_a_clear_gain_in_most_folds_with_no_worse_calibration_is_an_improvement():
    assert _verdicts([0.68] * 5, [0.69] * 5, [0.129] * 5) == {CONTROL: "control", "candidate": "improvement"}


def test_a_gain_below_the_declared_size_is_not_an_improvement():
    assert _verdicts([0.68] * 5, [0.683] * 5, [0.129] * 5)["candidate"] == "no improvement"


def test_a_large_average_gain_driven_by_one_fold_is_not_an_improvement():
    # The mean gain is +0.0058, but only one fold is better.
    assert _verdicts([0.68] * 5, [0.713, 0.679, 0.679, 0.679, 0.679], [0.129] * 5)["candidate"] == "no improvement"


def test_a_gain_that_worsens_calibration_is_not_an_improvement():
    assert _verdicts([0.68] * 5, [0.69] * 5, [0.131] * 5)["candidate"] == "no improvement"


def test_mismatched_folds_are_refused():
    broken = _folds("candidate", [0.69] * 5, [0.129] * 5).iloc[:4]
    with pytest.raises(ValueError):
        summarise(pd.concat([_folds(CONTROL, [0.68] * 5, [0.13] * 5), broken], ignore_index=True))


def test_the_experiment_refuses_the_reserved_split_before_reading_anything():
    from experiments.ebm_settings.run import run_experiment
    from src.core.config import PROCESSED_DIR
    with pytest.raises(ValueError, match="reserved test split"):
        run_experiment(PROCESSED_DIR / "test.csv")
