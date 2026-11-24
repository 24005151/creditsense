"""My independent feature and nested-fold tests using only small fictional records."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.studies import compare_savings_features as comparison
from src.core.config import ID_COL, PROTECTED, RANDOM_STATE, TARGET
from src.core.preprocessing import INPUT_COLUMNS


VARIANTS = ("baseline", "log_savings", "missing_flags", "log_savings_and_missing_flags")
CAP_LABELS = {"5pct": 0.05, "2_5pct": 0.025}


@pytest.fixture
def applicants():
    """This gives me a small set of made-up applications for fast test runs."""
    rows = []
    for index in range(40):
        no_account = index % 7 == 0
        rows.append({
            ID_COL: f"SAVINGS-{index:03d}", TARGET: index % 2,
            "age_years": np.nan if index == 23 else 20 + index, "sex": "Female" if index % 3 else "Male",
            "marital_status": "Single" if index % 3 else "Married",
            "residency_status": "UK Citizen" if index % 4 else "Permanent Resident",
            "housing_status": None if index == 5 else "Renting" if index % 4 else "Mortgage",
            "num_dependents": index % 3, "months_in_current_job": 12 + index,
            "annual_income_gbp": 24000 + index * 1000,
            "monthly_expenses_gbp": 800 + index * 25,
            "years_at_current_address": np.nan if index in {2, 13, 27} else 1 + index / 2,
            "existing_debt_gbp": index * 200,
            "num_existing_credit_lines": 1 + index % 3, "num_late_payments_24m": index % 3,
            "savings_balance_gbp": 0 if no_account else np.nan if index in {3, 17, 29} else 100 + index ** 2 * 20,
            "loan_amount_gbp": 5000, "loan_term_months": 24,
            "has_savings_account": "No" if no_account else "Yes",
            "has_guarantor": "No", "previous_application_declined": "No",
            "region": "London", "employment_status": "Permanent",
            "credit_history": "All paid on time", "checking_account_status": "No account",
            "loan_purpose": "Car", "application_channel": "Online",
        })
    return pd.DataFrame(rows)


def counts(labels, scores, flags):
    """This gives me confusion-matrix counts worked out directly, to check the study's own figures."""
    labels, scores, flags = map(np.asarray, (labels, scores, flags))
    tp = int(((labels == 1) & (flags == 1)).sum())
    fp = int(((labels == 0) & (flags == 1)).sum())
    fn = int(((labels == 1) & (flags == 0)).sum())
    tn = int(((labels == 0) & (flags == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else None,
                false_positive_rate=fp / (fp + tn) if fp + tn else None,
                brier_score=brier_score_loss(labels, scores),
                roc_auc=roc_auc_score(labels, scores) if len(set(labels)) == 2 else None,
                average_precision=average_precision_score(labels, scores) if tp + fn else None)


def assert_metrics(record, expected):
    """I check each expected figure, allowing for values that should be missing."""
    for name, value in expected.items():
        if value is None:
            assert pd.isna(record[name])
        else:
            assert record[name] == pytest.approx(value, abs=1e-10)


def test_variants_replace_only_savings_and_keep_other_transformed_inputs(applicants):
    """I check each variant changes only the savings features."""
    assert tuple(comparison.VARIANTS) == VARIANTS
    fitted = {name: comparison.make_variant(name).fit(applicants, applicants[TARGET]) for name in VARIANTS}
    baseline = fitted["baseline"].named_steps["preprocessing"]
    baseline_names = baseline.get_feature_names_out().tolist()
    baseline_values = baseline.transform(applicants)
    assert len(baseline_names) == 47
    for name, pipeline in fitted.items():
        model = pipeline.named_steps["model"]
        assert model.C == 1 and model.class_weight is None
        preprocessor = pipeline.named_steps["preprocessing"]
        names = preprocessor.get_feature_names_out().tolist()
        values = preprocessor.transform(applicants)
        expected_count = 49 if "missing_flags" in name else 47
        assert len(names) == expected_count
        if name.startswith("log_savings"):
            assert "numeric__savings_balance_gbp" not in names
            assert "numeric__log1p_savings_balance_gbp" in names
        else:
            assert "numeric__savings_balance_gbp" in names
            assert "numeric__log1p_savings_balance_gbp" not in names
        common = [feature for feature in baseline_names if feature in names]
        assert set(baseline_names) - set(common) <= {"numeric__savings_balance_gbp"}
        np.testing.assert_allclose(
            baseline_values[:, [baseline_names.index(feature) for feature in common]],
            values[:, [names.index(feature) for feature in common]], atol=1e-12, rtol=1e-12,
        )
        assert not any(feature.split("__", 1)[-1] in {ID_COL, TARGET, *PROTECTED} for feature in names)
        changed = applicants.copy()
        for excluded in [ID_COL, TARGET, *PROTECTED]:
            changed[excluded] = "changed audit, identity or outcome"
        np.testing.assert_array_equal(pipeline.predict_proba(applicants), pipeline.predict_proba(changed))
    with pytest.raises(ValueError):
        comparison.make_variant("unplanned_savings_variant")


def test_raw_missing_flags_are_captured_before_imputation_and_keep_structural_zeros(applicants):
    """I check the missing-value flags are taken before blanks are filled, and zeros are not flagged."""
    frame = applicants.iloc[:4].copy()
    frame["has_savings_account"] = ["Yes", "Yes", "No", "Yes"]
    frame["savings_balance_gbp"] = [100.0, np.nan, 0.0, 10000.0]
    frame["years_at_current_address"] = [1.0, np.nan, 3.0, 5.0]
    features = comparison.SavingsFeatures(log_savings=True, missing_flags=True).fit(frame)
    transformed = features.transform(frame)
    assert features.savings_median_ == 5050.0
    np.testing.assert_array_equal(transformed.savings_balance_missing, [0, 1, 0, 0])
    np.testing.assert_array_equal(transformed.address_tenure_missing, [0, 1, 0, 0])
    np.testing.assert_allclose(transformed.log1p_savings_balance_gbp, np.log1p([100, 5050, 0, 10000]))
    assert transformed.iloc[2].log1p_savings_balance_gbp == 0
    invalid = frame.copy()
    invalid.loc[invalid.has_savings_account.eq("No"), "savings_balance_gbp"] = np.nan
    with pytest.raises(ValueError):
        features.transform(invalid)


@pytest.mark.parametrize("variant", ["log_savings", "log_savings_and_missing_flags"])
def test_gbp_median_and_scaling_are_learned_only_from_fit_rows(applicants, variant):
    """I check the fill value and scaling come from fitting rows only."""
    fit = applicants.iloc[:4].copy()
    fit["has_savings_account"] = ["Yes", "Yes", "No", "Yes"]
    fit["savings_balance_gbp"] = [100.0, np.nan, 0.0, 10000.0]
    fit["years_at_current_address"] = [1.0, np.nan, 3.0, 5.0]
    pipeline = comparison.make_variant(variant).fit(fit, fit[TARGET])
    preprocessor = pipeline.named_steps["preprocessing"]
    features = preprocessor.named_steps["features"]
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    imputer, scaler = numeric.named_steps["imputer"], numeric.named_steps["scaler"]
    names = imputer.feature_names_in_.tolist()
    savings_position = names.index("log1p_savings_balance_gbp")
    address_position = names.index("years_at_current_address")
    assert features.savings_median_ == 5050.0
    assert imputer.statistics_[address_position] == 3.0
    assert scaler.mean_[savings_position] == pytest.approx(np.log1p([100, 5050, 0, 10000]).mean())
    expected_mean, expected_scale = scaler.mean_.copy(), scaler.scale_.copy()
    validation = applicants.iloc[4:8].copy()
    validation["has_savings_account"] = "Yes"
    validation["savings_balance_gbp"] = [np.nan, 1e9, 1e8, 1e7]
    validation["years_at_current_address"] = [np.nan, 100, 200, 300]
    transformed = preprocessor.transform(validation)
    feature_names = preprocessor.get_feature_names_out().tolist()
    assert transformed[0, feature_names.index("numeric__log1p_savings_balance_gbp")] == pytest.approx(
        (np.log1p(5050) - expected_mean[savings_position]) / expected_scale[savings_position],
    )
    assert transformed[0, feature_names.index("numeric__years_at_current_address")] == pytest.approx(
        (3 - expected_mean[address_position]) / expected_scale[address_position],
    )
    pipeline.predict_proba(validation)
    assert features.savings_median_ == 5050.0
    np.testing.assert_array_equal(scaler.mean_, expected_mean)
    np.testing.assert_array_equal(scaler.scale_, expected_scale)


def test_inner_cutoffs_keep_tied_scores_together_for_both_caps(applicants):
    """I check tied scores are flagged together at both allowances."""
    identical = pd.concat([applicants.iloc[[1]][INPUT_COLUMNS]] * 40, ignore_index=True)
    labels = pd.Series([0, 1] * 20)
    selected = comparison.choose_inner_cutoffs(identical, labels, outer_fold=1, inner_splits=2)
    assert set(selected["cutoffs"]) == set(VARIANTS)
    assert len(selected["results"]) == len(VARIANTS) * len(CAP_LABELS)
    for variant in VARIANTS:
        assert set(selected["cutoffs"][variant]) == {0.05, 0.025}
    # Identical inputs have one score in each equally balanced fit. A partial
    # selection of tied negatives would falsely appear to meet the small cap.
    for row in selected["results"]:
        assert row["fp"] == row["tp"] == 0
        assert row["cutoff"] > 0.5


@pytest.mark.parametrize("kind", ["name", "mixed_case", "symlink", "configured_alias"])
def test_reserved_test_path_is_refused_before_any_csv_read(tmp_path, monkeypatch, kind):
    """I check the test file is refused, under any spelling or link, before reading."""
    if kind in {"name", "mixed_case"}:
        supplied = tmp_path / ("test.csv" if kind == "name" else "TeSt.CsV")
    elif kind == "symlink":
        target = tmp_path / "holdout" / "test.csv"
        target.parent.mkdir()
        target.write_text("Do not read reserved labels.")
        supplied = tmp_path / "apparently_training.csv"
        supplied.symlink_to(target)
    else:
        processed = tmp_path / "processed"
        processed.mkdir()
        supplied = tmp_path / "reserved-records.csv"
        supplied.write_text("Do not read reserved labels.")
        (processed / "test.csv").symlink_to(supplied)
        monkeypatch.setitem(comparison.validate_training_path.__globals__, "PROCESSED_DIR", processed)
    def refuse_read(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("The reserved path reached the CSV reader.")
    monkeypatch.setattr(comparison.pd, "read_csv", refuse_read)
    with pytest.raises(ValueError, match="(?i)(reserved|final).*test"):
        comparison.run_comparison(supplied, tmp_path / "reports", outer_splits=2, inner_splits=2)
    assert not (tmp_path / "reports").exists()


def test_reproducible_nested_exports_exclude_outer_and_inner_validation_rows(tmp_path, monkeypatch, applicants):
    """I check two runs match exactly and no fit uses its outer or inner validation rows."""
    training = tmp_path / "train.csv"
    applicants.to_csv(training, index=False)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    original_fit, original_read = comparison._fit, pd.read_csv
    fit_calls, dataset_reads = [], []
    def record_fit(pipeline, records, labels):
        """I check the plan was saved before this fit, record its rows, then fit as normal."""
        metadata_path = first_dir / "savings_metadata.json"
        pending = json.loads(metadata_path.read_text())
        assert pending["status"] == "protocol saved before fitting"
        assert pending["protocol"]["final_model_refit"] is False
        assert pending["protocol"]["live_app_changed"] is False
        fitted = original_fit(pipeline, records, labels)
        fit_calls.append((records.copy(), fitted))
        return fitted
    def training_only(path, *args, **kwargs):
        """I make the test fail if any file other than the training file is opened."""
        assert Path(path).resolve() == training.resolve()
        dataset_reads.append(Path(path).resolve())
        return original_read(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(comparison, "_fit", record_fit)
        patch.setattr(comparison.pd, "read_csv", training_only)
        first = comparison.run_comparison(training, first_dir, outer_splits=2, inner_splits=2)
    second = comparison.run_comparison(training, second_dir, outer_splits=2, inner_splits=2)
    assert dataset_reads == [training.resolve()]
    assert len(fit_calls) == len(VARIANTS) * (2 + 1) * 2 == 24
    for key in ["predictions", "folds", "inner_results", "groups", "calibration", "summary"]:
        pd.testing.assert_frame_equal(first[key], second[key])
    first_files = {path.name: path for path in first_dir.iterdir() if path.is_file()}
    second_files = {path.name: path for path in second_dir.iterdir() if path.is_file()}
    assert set(first_files) == set(second_files)
    for name in first_files:
        assert first_files[name].read_bytes() == second_files[name].read_bytes(), name
    predictions, folds, inner = first["predictions"], first["folds"], first["inner_results"]
    assert len(predictions) == len(applicants) and predictions[ID_COL].is_unique
    pd.testing.assert_frame_equal(predictions[[ID_COL, *PROTECTED, TARGET]], applicants[[ID_COL, *PROTECTED, TARGET]])
    expected_memberships = Counter()
    splits = list(StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE).split(applicants, applicants[TARGET]))
    for fold, (outer_train, outer_validation) in enumerate(splits, 1):
        expected_memberships[frozenset(outer_train)] += len(VARIANTS)
        assert predictions.index[predictions.fold.eq(fold)].tolist() == outer_validation.tolist()
        inner_splits = StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE + fold).split(
            applicants.iloc[outer_train], applicants[TARGET].iloc[outer_train],
        )
        for inner_train, _ in inner_splits:
            expected_memberships[frozenset(outer_train[inner_train])] += len(VARIANTS)
    assert Counter(frozenset(records.index) for records, _ in fit_calls) == expected_memberships
    for records, pipeline in fit_calls:
        assert records.columns.tolist() == INPUT_COLUMNS
        features = pipeline.named_steps["preprocessing"].named_steps["features"]
        observed = records.loc[records.has_savings_account.eq("Yes"), "savings_balance_gbp"].dropna()
        assert features.savings_median_ == observed.median()
    for variant in VARIANTS:
        scores = predictions[f"{variant}_probability"]
        assert scores.between(0, 1).all()
        for cap_label, cap in CAP_LABELS.items():
            flags = predictions[f"{variant}_{cap_label}_prediction"]
            cutoffs = predictions[f"{variant}_{cap_label}_cutoff"]
            np.testing.assert_array_equal(flags, scores.ge(cutoffs).astype(int))
            for fold in [1, 2]:
                held_out = predictions.fold.eq(fold)
                matching = folds.loc[folds.variant.eq(variant) & folds.cap_label.eq(cap_label) & folds.fold.eq(fold)]
                assert len(matching) == 1
                row = matching.iloc[0]
                assert_metrics(row, counts(predictions.loc[held_out, TARGET], scores[held_out], flags[held_out]))
                chosen = inner.loc[inner.variant.eq(variant) & inner.cap_label.eq(cap_label) & inner.outer_fold.eq(fold)].iloc[0]
                assert row.cutoff == chosen.cutoff
                assert cutoffs[held_out].eq(chosen.cutoff).all()
                assert chosen.fp <= chosen.inner_false_flag_cap
                assert chosen.inner_false_flag_cap == int((applicants[TARGET].iloc[splits[fold - 1][0]] == 0).sum() * cap)
    groups = first["groups"]
    assert set(groups.audit_attribute) == set(PROTECTED)
    assert "Missing" in set(groups.group)
    age = predictions.age_years
    age_memberships = {
        "Under 25": age.lt(25), "25–34": age.ge(25) & age.lt(35),
        "35–44": age.ge(35) & age.lt(45), "45–54": age.ge(45) & age.lt(55),
        "55–64": age.ge(55) & age.lt(65), "65 and over": age.ge(65), "Missing": age.isna(),
    }
    for row in groups.itertuples(index=False):
        if row.audit_attribute == "age_years":
            members = age_memberships[row.group]
        else:
            members = predictions[row.audit_attribute].fillna("Missing").astype(str).eq(str(row.group))
        assert row.applicants == int(members.sum())
        assert_metrics(row._asdict(), counts(predictions.loc[members, TARGET],
                       predictions.loc[members, f"{row.variant}_probability"],
                       predictions.loc[members, f"{row.variant}_{row.cap_label}_prediction"]))
    for row in first["summary"].itertuples(index=False):
        assert_metrics(row._asdict(), counts(predictions[TARGET],
                       predictions[f"{row.variant}_probability"],
                       predictions[f"{row.variant}_{row.cap_label}_prediction"]))
    for variant in VARIANTS:
        assert first["calibration"].loc[first["calibration"].model.eq(variant), "count"].sum() == len(applicants)
    metadata = first["metadata"]
    assert metadata["status"] == "complete"
    assert metadata["final_test_used"] is False and metadata["live_app_changed"] is False
    for filename, digest in metadata["source_sha256"].items():
        assert hashlib.sha256((Path(comparison.__file__).parents[1] / filename).read_bytes()).hexdigest() == digest
