"""My tests for the group and segment error review using small fictional prediction files."""

import json

import numpy as np
import pandas as pd
import pytest

from src.core.config import ID_COL, PROTECTED, TARGET
from src.studies import review_group_errors as review
from src.studies.review_validation import newcombe_gap, wilson_interval


@pytest.fixture
def files(tmp_path):
    """This gives me made-up saved predictions and development records for these tests."""
    rng = np.random.default_rng(7)
    rows = 120
    training = pd.DataFrame({
        ID_COL: [f"GROUP-{index:03d}" for index in range(rows)],
        TARGET: (np.arange(rows) % 3 == 0).astype(int),
        "age_years": np.where(np.arange(rows) == 5, np.nan, 20 + np.arange(rows) % 50),
        "sex": np.where(np.arange(rows) % 2, "Female", "Male"),
        "marital_status": np.where(np.arange(rows) % 4, "Single", "Married"),
        "residency_status": "UK Citizen",
        "housing_status": np.where(np.arange(rows) % 5 < 3, "Renting", "Mortgage"),
        "employment_status": np.where(np.arange(rows) % 6 == 0, "Unemployed", "Permanent"),
        "credit_history": np.where(np.arange(rows) % 7 == 0, "Past delays", "All paid on time"),
        "checking_account_status": "Overdrawn", "loan_purpose": "Car", "application_channel": "Online",
    })
    frames = []
    for offset, model in enumerate(review.MODELS):
        frame = training[[ID_COL, *PROTECTED, TARGET]].copy()
        frame["fold"] = 1 + np.arange(rows) % 5
        frame["model"] = model
        frame["probability"] = np.clip(0.2 + 0.5 * frame[TARGET] + rng.normal(0, 0.2, rows) + 0.01 * offset, 0.001, 0.999)
        frame["cutoff_5pct"] = 0.55 + 0.01 * frame["fold"]
        frame["cutoff_2_5pct"] = 0.65 + 0.01 * frame["fold"]
        for label in ("5pct", "2_5pct"):
            frame[f"prediction_{label}"] = frame["probability"].ge(frame[f"cutoff_{label}"]).astype(int)
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    train_file, predictions_file = tmp_path / "train.csv", tmp_path / "predictions.csv"
    training.to_csv(train_file, index=False)
    predictions.to_csv(predictions_file, index=False)
    return dict(train=train_file, predictions=predictions_file, training=training, frame=predictions)


def test_group_counts_rates_and_intervals_match_a_direct_calculation(files):
    """I check group counts, rates and ranges match a direct calculation, including missing values."""
    data = review.load_predictions(files["predictions"], files["train"])
    groups = review.group_table(data)
    assert set(groups.audit_attribute) == set(PROTECTED)
    assert "Missing" in set(groups.loc[groups.audit_attribute.eq("age_years"), "group"])
    for row in groups.itertuples(index=False):
        if row.audit_attribute == "age_years":
            continue
        members = data.loc[data.model.eq(row.model) & data[row.audit_attribute].astype(str).eq(row.group)]
        labels, flags = members[TARGET], members[f"prediction_{row.cap_label}"]
        fp = int(((labels == 0) & (flags == 1)).sum())
        fn = int(((labels == 1) & (flags == 0)).sum())
        assert (row.applicants, row.fp, row.fn) == (len(members), fp, fn)
        assert row.false_positive_rate == pytest.approx(fp / labels.eq(0).sum())
        assert (row.fpr_lower, row.fpr_upper) == pytest.approx(wilson_interval(fp, int(labels.eq(0).sum())))
        assert row.mean_predicted_risk == pytest.approx(members.probability.mean())


def test_gaps_use_the_largest_group_as_reference_with_newcombe_intervals(files):
    """I check gaps are measured against the largest group, with Newcombe ranges."""
    data = review.load_predictions(files["predictions"], files["train"])
    groups = review.group_table(data)
    gaps = review.gap_table(groups)
    housing = gaps.loc[gaps.audit_attribute.eq("housing_status")]
    assert set(housing.reference_group) == {"Renting"} and set(housing.group) == {"Mortgage"}
    for row in housing.itertuples(index=False):
        block = groups.loc[groups.model.eq(row.model) & groups.cap_label.eq(row.cap_label)
                           & groups.audit_attribute.eq("housing_status")].set_index("group")
        first, second = block.loc["Mortgage"], block.loc["Renting"]
        expected = newcombe_gap(first.fp, first.non_defaults, second.fp, second.non_defaults)
        assert (row.fpr_gap, row.fpr_gap_lower, row.fpr_gap_upper) == pytest.approx(expected)


def test_bands_measure_distance_from_each_applicants_own_fold_cutoff(files):
    """I check closeness to the cutoff uses each applicant's own fold cutoff."""
    data = review.load_predictions(files["predictions"], files["train"])
    bands = review.band_table(data)
    for (model, cap_label), block in bands.groupby(["model", "cap_label"]):
        subset = data.loc[data.model.eq(model)]
        distance = subset.probability - subset[f"cutoff_{cap_label}"]
        assert block.applicants.sum() == len(subset)
        within_above = block.set_index("band").loc["Up to 10 points above"]
        members = subset.loc[(distance >= 0) & (distance < 0.10)]
        assert within_above.applicants == len(members)
        assert within_above.flagged == within_above.applicants
        assert block.set_index("band").loc["Up to 10 points below", "flagged"] == 0


def test_mismatched_labels_or_inconsistent_flags_are_refused(files, tmp_path):
    """I check predictions whose labels or flags disagree with the records are refused."""
    changed = files["frame"].copy()
    changed.loc[0, TARGET] = 1 - changed.loc[0, TARGET]
    changed.to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(ValueError, match="labels"):
        review.load_predictions(tmp_path / "labels.csv", files["train"])
    changed = files["frame"].copy()
    changed.loc[0, "prediction_5pct"] = 1 - changed.loc[0, "prediction_5pct"]
    changed.to_csv(tmp_path / "flags.csv", index=False)
    with pytest.raises(ValueError, match="flag"):
        review.load_predictions(tmp_path / "flags.csv", files["train"])
    changed = files["frame"].loc[files["frame"].model.ne("ebm_additive")]
    changed.to_csv(tmp_path / "models.csv", index=False)
    with pytest.raises(ValueError, match="three"):
        review.load_predictions(tmp_path / "models.csv", files["train"])


def test_reserved_test_split_is_refused_before_any_file_is_read(files, tmp_path, monkeypatch):
    """I check the test file is refused before any data is read."""
    def refuse(*args, **kwargs):
        """I make the test fail if any file is read."""
        pytest.fail("A file was read before the reserved path was refused.")
    monkeypatch.setattr(review.pd, "read_csv", refuse)
    with pytest.raises(ValueError, match="(?i)reserved.*test"):
        review.run_review(files["predictions"], tmp_path / "test.csv", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_review_outputs_are_reproducible_and_record_that_nothing_was_fitted(files, tmp_path):
    """I check two runs give identical outputs and record that no model was fitted."""
    first = review.run_review(files["predictions"], files["train"], tmp_path / "first")
    review.run_review(files["predictions"], files["train"], tmp_path / "second")
    names = {path.name for path in (tmp_path / "first").iterdir()}
    assert names == {"group_errors.csv", "group_gaps.csv", "segment_errors.csv", "cutoff_bands.csv",
                     "group_errors.md", "group_errors_metadata.json"}
    for name in names:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes(), name
    metadata = json.loads((tmp_path / "first" / "group_errors_metadata.json").read_text())
    assert metadata["models_fitted"] == 0 and metadata["final_test_used"] is False
    assert metadata == first["metadata"]
    report = (tmp_path / "first" / "group_errors.md").read_text()
    assert "## What this shows" in report and "Chouldechova" in report
