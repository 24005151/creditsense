"""I check the extra audit's denominators, uncertainty labels and saved development counts."""

import json

import numpy as np
import pandas as pd
import pytest

from src.core.config import PROCESSED_DIR, PROTECTED, TARGET
from src.studies import review_fairness_extensions as study


def applications():
    return pd.DataFrame({
        TARGET: [0, 0, 1, 1, 0, 1], "probability": [.2, .56, .8, .57, .9, .4],
        "sex": ["Female", "Female", "Female", "Male", "Male", "Male"],
        "housing_status": ["Renting", "Mortgage", "Renting", "Renting", "Mortgage", "Mortgage"],
        "age_years": [30, 30, 30, 40, 40, 40], "marital_status": ["Single"]*6,
        "residency_status": ["UK Citizen"]*6,
        "employment_status": ["Permanent", "Permanent", "Permanent", "Zero-hours", "Unemployed", "Permanent"],
    })


def test_intersections_and_each_audit_attribute_reconcile_with_the_whole_sample():
    overall, intersection, groups, _ = study.calculate_tables(applications(), .55)
    assert overall["false_flags"] == 2 and overall["detected_defaults"] == 2 and overall["missed_defaults"] == 1
    assert overall["reviewed"] == 3 and overall["false_flags_reviewed"] == 2 and overall["defaults_reviewed"] == 1
    assert intersection.applicants.sum() == 6 and intersection.false_flags.sum() == 2
    assert intersection.defaults.sum() == intersection.non_defaults.sum() == 3
    assert intersection.small_group.all()
    for attribute in PROTECTED:
        rows = groups.loc[groups.attribute.eq(attribute)]
        assert rows.applicants.sum() == 6 and rows.reviewed.sum() == 3 and rows.false_flags_reviewed.sum() == 2


def test_fixed_bands_cover_each_record_once_and_close_band_is_separate():
    data = applications()
    _, _, _, bands = study.calculate_tables(data, .55)
    for attribute in PROTECTED:
        regular = bands.loc[bands.attribute.eq(attribute) & ~bands.band.eq("cutoff to 10 points above")]
        assert regular.applicants.sum() == len(data)
        close = bands.loc[bands.attribute.eq(attribute) & bands.band.eq("cutoff to 10 points above")]
        assert close.applicants.sum() == 2
    empty = bands.loc[bands.applicants.eq(0)]
    assert empty.mean_predicted.isna().all() and empty.observed_default_rate.isna().all()
    assert all(row["observed_default_rate"] is None for row in study.clean_records(empty))


def test_calibration_gap_conditions_on_the_mean_prediction_and_uses_the_outcome_denominator():
    data = pd.DataFrame({TARGET: [1, 1, 0]})
    row = study.calibration_row(data, np.ones(3, dtype=bool), np.array([.2, .3, .4]), "sex", "Female", "example", 0, 1)
    assert row["applicants"] == 3 and row["defaults"] == 2 and row["non_defaults"] == 1
    assert row["mean_predicted"] == pytest.approx(.3)
    assert row["observed_minus_predicted"] == pytest.approx(2/3-.3)
    assert row["observed_lower"] == pytest.approx(.207659600802, abs=1e-10)
    assert row["observed_upper"] == pytest.approx(.93850805528, abs=1e-10)
    assert row["gap_lower"] == pytest.approx(row["observed_lower"]-.3)
    assert row["small_group"] is True


def test_reserved_test_is_refused_before_any_csv_is_read(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("No CSV should be read before the path guard.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    with pytest.raises(ValueError, match="reserved test split"):
        study.run(train_file=PROCESSED_DIR / "test.csv")


def test_saved_extension_uses_existing_predictions_and_does_not_claim_corrected_errors():
    summary = json.loads(study.SUMMARY_PATH.read_text())
    assert summary["overview"]["applicants"] == 4800
    assert summary["overview"]["false_flags"] == 178 and summary["overview"]["detected_defaults"] == 511
    assert summary["overview"]["reviewed"] == 351
    assert summary["overview"]["false_flags_reviewed"] == 119 and summary["overview"]["defaults_reviewed"] == 232
    assert len(summary["intersections"]) == 8
    assert {row["attribute"] for row in summary["calibration"]} == set(PROTECTED)
    assert summary["review_policy"]["final_staff_outcomes_evaluated"] is False
    metadata = json.loads((study.REPORT_DIR / "metadata.json").read_text())
    assert metadata["model_refit"] is False and metadata["test_set_used"] is False
