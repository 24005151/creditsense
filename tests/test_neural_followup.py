"""I check the follow-up studies using small fictional applicant records."""

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.neural_followup import run as study
from src.core.config import ID_COL, PROTECTED, TARGET
from src.core.preprocessing import ApplicationFeatures, INPUT_COLUMNS


@pytest.fixture
def applicants():
    """This gives me a small set of made-up applications covering every category, for fast test runs."""
    records = []
    for position in range(48):
        no_account = position % 7 == 0
        records.append({
            ID_COL: f"FOLLOWUP-{position:03d}", TARGET: position % 2,
            "age_years": np.nan if position == 23 else 20 + position,
            "sex": "Female" if position % 3 else "Male",
            "marital_status": "Single" if position % 3 else "Married",
            "residency_status": "UK Citizen" if position % 4 else "Permanent Resident",
            "housing_status": None if position == 5 else "Renting" if position % 4 else "Mortgage",
            "num_dependents": position % 3,
            "months_in_current_job": 12 + position,
            "annual_income_gbp": 24000 + position * 1000,
            "monthly_expenses_gbp": 800 + position * 25,
            "years_at_current_address": np.nan if position in {2, 13, 27} else 1 + position / 2,
            "existing_debt_gbp": position * 200,
            "num_existing_credit_lines": 1 + position % 3,
            "num_late_payments_24m": position % 3,
            "savings_balance_gbp": 0 if no_account else np.nan if position in {3, 17, 29} else 100 + position ** 2 * 20,
            "loan_amount_gbp": 5000, "loan_term_months": 24,
            "has_savings_account": "No" if no_account else "Yes",
            "has_guarantor": "No", "previous_application_declined": "No",
            "region": "London", "employment_status": "Permanent",
            "credit_history": "All paid on time", "checking_account_status": "No account",
            "loan_purpose": "Car", "application_channel": "Online",
        })
    return pd.DataFrame(records)


def strict_json(path):
    """I read a JSON file, failing if it contains non-standard values such as NaN."""
    def reject_constant(value):
        """I make the test fail on a non-standard JSON value."""
        raise AssertionError(f"Nonstandard JSON constant {value} in {path}")
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def independent_metrics(labels, probabilities, flags):
    """This gives me error counts and rates worked out directly, to check the study's own figures."""
    labels, probabilities, flags = map(np.asarray, (labels, probabilities, flags))
    tp = int(((labels == 1) & (flags == 1)).sum())
    fp = int(((labels == 0) & (flags == 1)).sum())
    fn = int(((labels == 1) & (flags == 0)).sum())
    tn = int(((labels == 0) & (flags == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn), false_positive_rate=fp / (fp + tn),
                average_precision=average_precision_score(labels, probabilities),
                brier_score=brier_score_loss(labels, probabilities),
                roc_auc=roc_auc_score(labels, probabilities))


def assert_metrics(actual, expected):
    """I check each expected figure matches to ten decimal places."""
    for name, value in expected.items():
        assert actual[name] == pytest.approx(value, abs=1e-10), name


@pytest.mark.parametrize("config,width,alpha", [
    ("h4_a1", 4, 1), ("h4_a10", 4, 10),
    ("h8_a1", 8, 1), ("h8_a10", 8, 10),
])
def test_declared_mlp_settings_remain_small_and_seeded(config, width, alpha):
    """I check each network setting is the small, seeded one declared in the plan."""
    pipeline = study.make_mlp(config, 43)
    parameters = pipeline.named_steps["model"].get_params()
    assert parameters["hidden_layer_sizes"] == (width,)
    assert parameters["alpha"] == alpha
    assert parameters["activation"] == "tanh"
    assert parameters["solver"] == "lbfgs"
    assert parameters["random_state"] == 43
    assert parameters["early_stopping"] is False


def test_calibration_wraps_whole_pipeline_and_keeps_single_refitted_estimator():
    """I check calibration wraps the whole pipeline and keeps one refitted network."""
    calibrated = study.make_calibrated(44, 102)
    assert isinstance(calibrated, CalibratedClassifierCV)
    assert calibrated.method == "sigmoid" and calibrated.ensemble is False
    assert isinstance(calibrated.cv, StratifiedKFold)
    assert calibrated.cv.n_splits == 3 and calibrated.cv.shuffle
    assert calibrated.cv.random_state == 102
    base = calibrated.estimator
    assert set(base.named_steps) == {"preprocessing", "model"}
    assert base.named_steps["model"].hidden_layer_sizes == (8,)
    assert base.named_steps["model"].alpha == 1
    assert base.named_steps["model"].random_state == 44


def test_ebm_is_additive_and_uses_unscaled_numeric_features():
    """I check the EBM has no interaction terms and skips scaling."""
    pytest.importorskip("interpret")
    pipeline = study.make_ebm()
    estimator = pipeline.named_steps["model"]
    assert estimator.get_params()["interactions"] == 0
    assert estimator.get_params()["n_jobs"] == 1
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    numeric = {name: transformer for name, transformer, _ in columns.transformers}["numeric"]
    assert numeric.named_steps["scaler"] == "passthrough"


def selection_rows():
    """This gives me made-up inner results where every setting ties, for the selection tests."""
    return [dict(model=f"mlp_grid_seed_{seed}", config=config, seed=seed,
                 cap=cap, tp=10, fp=2, average_precision=0.6)
            for config in study.CONFIGS for seed in (42, 43, 44)
            for cap in (0.05, 0.025)]


def test_selection_uses_all_seeds_and_primary_allowance():
    """I check the network setting is chosen from all seeds at the main 5% allowance."""
    records = selection_rows()
    for row in records:
        if row["config"] == "h4_a1":
            row["tp"] = 11
        if row["config"] == "h8_a1":
            row["tp"] = 31 if row["seed"] == 42 else 0
        if row["cap"] == 0.025 and row["config"] == "h8_a10":
            row["tp"] = 1000
    assert study.select_configuration(records) == "h4_a1"
    assert study.select_configuration(list(reversed(records))) == "h4_a1"


@pytest.mark.parametrize("metric,winner,value", [
    ("fp", "h8_a1", 1), ("average_precision", "h8_a1", 0.7),
])
def test_selection_uses_declared_metric_tiebreaks(metric, winner, value):
    """I check ties are broken by the measures declared in the plan, in order."""
    records = selection_rows()
    for row in records:
        if row["config"] == winner:
            row[metric] = value
    assert study.select_configuration(records) == winner


def test_selection_prefers_smaller_then_more_regularised_network_on_complete_ties():
    """I check a complete tie goes to the smaller, more regularised network."""
    assert study.select_configuration(selection_rows()) == "h4_a10"


def test_selection_refuses_missing_seed_instead_of_choosing_best_available():
    """I check selection stops if a seed is missing, rather than choosing from incomplete results."""
    rows = [row for row in selection_rows()
            if not (row["config"] == "h4_a10" and row["seed"] == 43)]
    with pytest.raises(ValueError, match="three.*seeds"):
        study.select_configuration(rows)


@pytest.mark.parametrize("kind", ["name", "mixed_case", "symlink", "configured_alias"])
def test_reserved_test_input_is_refused_before_csv_read(tmp_path, monkeypatch, kind):
    """I check the test file is refused, under any spelling or link, before reading."""
    if kind in {"name", "mixed_case"}:
        supplied = tmp_path / ("test.csv" if kind == "name" else "TeSt.CsV")
    elif kind == "symlink":
        target = tmp_path / "reserved" / "test.csv"
        target.parent.mkdir()
        target.write_text("Do not read these reserved records.")
        supplied = tmp_path / "apparently_training.csv"
        supplied.symlink_to(target)
    else:
        processed = tmp_path / "processed"
        processed.mkdir()
        supplied = tmp_path / "reserved-records.csv"
        supplied.write_text("Do not read these reserved records.")
        (processed / "test.csv").symlink_to(supplied)
        monkeypatch.setitem(study.validate_training_path.__globals__, "PROCESSED_DIR", processed)
    def refuse_read(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("A reserved test path reached the CSV reader.")
    monkeypatch.setattr(study.pd, "read_csv", refuse_read)
    with pytest.raises(ValueError, match="(?i)(reserved|final).*test"):
        study.run_study(supplied, tmp_path / "results", outer_splits=2,
                        inner_splits=2, include_learning=False)
    assert not (tmp_path / "results").exists()


def test_calibration_preprocessing_is_refitted_within_each_calibration_split(applicants, monkeypatch):
    """I check calibration refits the preparation inside each of its own splits."""
    observed, events = [], []
    original = ApplicationFeatures.fit
    def capture_fit(self, records, labels=None):
        """I record the rows each preparation fit used, then fit as normal."""
        observed.append(records.index.to_numpy().copy())
        return original(self, records, labels)
    monkeypatch.setattr(ApplicationFeatures, "fit", capture_fit)
    X, y = applicants[INPUT_COLUMNS], applicants[TARGET]
    fitted = study.fit_model(study.make_calibrated(42, 102), X, y,
                            dict(stage="calibration_check"), events)
    expected = [train for train, _ in StratifiedKFold(3, shuffle=True, random_state=102).split(X, y)]
    expected.append(np.arange(len(applicants)))
    assert [tuple(rows) for rows in observed] == [tuple(rows) for rows in expected]
    assert sum(event["event"] == "model" for event in events) == 4
    assert sum(event["event"] == "preprocessing" for event in events) == 4
    preprocessing = [event for event in events if event["event"] == "preprocessing"]
    for event, indices in zip(preprocessing, expected):
        digest = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
        assert event["row_index_sha256"] == digest
        assert event["fit_rows"] == len(indices)
    assert len(fitted.calibrated_classifiers_) == 1
    probability = fitted.predict_proba(X)[:, 1]
    assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()


def test_nested_study_keeps_fit_rows_private_and_recounts_outer_results(tmp_path, monkeypatch, applicants):
    """I check no fit sees its validation rows and the saved outer results recount exactly."""
    pytest.importorskip("interpret")
    training, output = tmp_path / "train.csv", tmp_path / "results"
    applicants.to_csv(training, index=False)
    observed, reads = [], []
    original_fit, original_read = ApplicationFeatures.fit, pd.read_csv
    def capture_fit(self, records, labels=None):
        """I check the plan was saved before this fit and record its rows, then fit as normal."""
        active = study._ACTIVE_FIT.get()
        assert active is not None
        pending = strict_json(output / "metadata.json")
        assert pending["status"] == "protocol saved before fitting"
        assert pending["final_test_used"] is False
        context = dict(active[0])
        assert records.columns.tolist() == INPUT_COLUMNS
        np.testing.assert_array_equal(np.asarray(labels), applicants.loc[records.index, TARGET].to_numpy())
        observed.append((context, records.index.to_numpy().copy()))
        fitted = original_fit(self, records, labels)
        holders = records.loc[records.has_savings_account.eq("Yes"), "savings_balance_gbp"].dropna()
        assert self.savings_median_ == pytest.approx(holders.median())
        return fitted
    def read_training_only(path, *args, **kwargs):
        """I make the test fail if any file other than the training file is opened."""
        assert Path(path).resolve() == training.resolve()
        reads.append(Path(path).resolve())
        return original_read(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(ApplicationFeatures, "fit", capture_fit)
        patch.setattr(study.pd, "read_csv", read_training_only)
        result = study.run_study(training, output, outer_splits=2, inner_splits=2,
                                 include_learning=False)
    assert reads == [training.resolve()]
    splits = list(StratifiedKFold(2, shuffle=True, random_state=42).split(applicants, applicants[TARGET]))
    preprocessing = result["events"].loc[result["events"].event.eq("preprocessing")]
    model_events = result["events"].loc[result["events"].event.eq("model")]
    assert len(observed) == len(preprocessing) == len(model_events)
    for (context, actual), (_, event) in zip(observed, preprocessing.iterrows()):
        outer_fold = context["outer_fold"]
        outer_train, outer_validation = splits[outer_fold - 1]
        stage = context["stage"]
        assert not np.intersect1d(actual, outer_validation).size
        base_rows = outer_train
        if stage.endswith("_inner"):
            inner = list(StratifiedKFold(2, shuffle=True, random_state=42 + outer_fold).split(
                applicants.iloc[outer_train], applicants[TARGET].iloc[outer_train]))
            inner_fit, inner_validation = inner[context["inner_fold"] - 1]
            base_rows = outer_train[inner_fit]
            assert not np.intersect1d(actual, outer_train[inner_validation]).size
        expected = [tuple(base_rows)]
        if stage.startswith("calibration_"):
            cv_seed = (2000 + 100 * outer_fold + context["inner_fold"]
                       if stage == "calibration_inner" else 3000 + outer_fold)
            calibration = StratifiedKFold(3, shuffle=True, random_state=cv_seed).split(
                applicants.iloc[base_rows], applicants[TARGET].iloc[base_rows])
            expected.extend(tuple(base_rows[fit_rows]) for fit_rows, _ in calibration)
        assert tuple(actual) in expected
        assert event.row_index_sha256 == hashlib.sha256(np.asarray(actual, dtype="<i8").tobytes()).hexdigest()
    predictions, folds, inner = result["predictions"], result["folds"], result["inner"]
    expected_models = {"logistic_regression", "hist_gradient_boosting", "ebm_additive"}
    expected_models |= {f"mlp_{family}_seed_{seed}" for family in ("fixed", "tuned", "calibrated")
                        for seed in (42, 43, 44)}
    assert set(predictions.model) == expected_models
    assert len(predictions) == len(applicants) * len(expected_models)
    assert predictions.groupby(["model", ID_COL]).size().eq(1).all()
    assert predictions.probability.between(0, 1).all()
    for model, records in predictions.groupby("model"):
        aligned = records.set_index(ID_COL).loc[applicants[ID_COL]]
        for column in [*PROTECTED, TARGET]:
            pd.testing.assert_series_equal(aligned[column].reset_index(drop=True),
                                           applicants[column].reset_index(drop=True), check_names=False)
        for fold, (_, validation) in enumerate(splits, 1):
            scored = records.loc[records.fold.eq(fold)]
            assert set(scored[ID_COL]) == set(applicants[ID_COL].iloc[validation])
            for cap_label, cap in [("5pct", 0.05), ("2_5pct", 0.025)]:
                actual_flags = scored[f"prediction_{cap_label}"]
                np.testing.assert_array_equal(actual_flags,
                    scored.probability.ge(scored[f"cutoff_{cap_label}"]).astype(int))
                row = folds.loc[folds.model.eq(model) & folds.fold.eq(fold) & folds.cap.eq(cap)].iloc[0]
                assert_metrics(row, independent_metrics(scored[TARGET], scored.probability, actual_flags))
                assert scored[f"cutoff_{cap_label}"].eq(row.cutoff).all()
                if model.startswith("mlp_") and "calibrated" not in model:
                    chosen = inner.loc[inner.outer_fold.eq(fold) & inner.cap.eq(cap)
                                       & inner.seed.eq(int(model.rsplit("_", 1)[1]))
                                       & inner.config.eq(row.config)
                                       & inner.model.str.startswith("mlp_grid_")]
                else:
                    chosen = inner.loc[inner.outer_fold.eq(fold) & inner.cap.eq(cap) & inner.model.eq(model)]
                assert len(chosen) == 1
                assert row.cutoff == chosen.iloc[0].cutoff
                assert chosen.iloc[0].fp <= chosen.iloc[0].inner_false_flag_cap
    for fold in (1, 2):
        expected = study.select_configuration(inner.loc[inner.outer_fold.eq(fold)].to_dict(orient="records"))
        selected = result["selection"].loc[result["selection"].outer_fold.eq(fold)
                                            & result["selection"].selected]
        assert len(selected) == 1 and selected.iloc[0].config == expected
        assert predictions.loc[predictions.fold.eq(fold) & predictions.model.str.startswith("mlp_tuned_"), "config"].eq(expected).all()
    saved_summary = pd.read_csv(output / "summary.csv")
    for row in saved_summary.itertuples(index=False):
        records = predictions.loc[predictions.model.eq(row.model)]
        assert row.applicants == len(applicants)
        assert_metrics(row._asdict(), independent_metrics(records[TARGET], records.probability,
                       records[f"prediction_{row.cap_label}"]))
    saved_groups = pd.read_csv(output / "group_errors.csv")
    assert set(saved_groups.audit_attribute) == set(PROTECTED)
    for row in saved_groups.itertuples(index=False):
        records = predictions.loc[predictions.model.eq(row.model)]
        if row.audit_attribute == "age_years":
            age = records.age_years
            membership = {"Under 25": age.lt(25), "25–34": age.ge(25) & age.lt(35),
                          "35–44": age.ge(35) & age.lt(45), "45–54": age.ge(45) & age.lt(55),
                          "55–64": age.ge(55) & age.lt(65), "65 and over": age.ge(65),
                          "Missing": age.isna()}[row.group]
        else:
            membership = records[row.audit_attribute].fillna("Missing").astype(str).eq(str(row.group))
        part = records.loc[membership]
        assert row.applicants == len(part)
        flags, labels = part[f"prediction_{row.cap_label}"], part[TARGET]
        assert row.tp == int((flags.eq(1) & labels.eq(1)).sum())
        assert row.fp == int((flags.eq(1) & labels.eq(0)).sum())
        assert row.fn == int((flags.eq(0) & labels.eq(1)).sum())
        assert row.tn == int((flags.eq(0) & labels.eq(0)).sum())
    bins = pd.read_csv(output / "calibration.csv")
    for name, calibration in bins.groupby("model"):
        records = predictions.loc[predictions.model.eq(name)]
        assert len(calibration) == 10 and calibration["count"].sum() == len(applicants)
        assert (calibration["count"] * calibration.mean_probability.fillna(0)).sum() / len(applicants) == pytest.approx(records.probability.mean())
        assert (calibration["count"] * calibration.observed_default_rate.fillna(0)).sum() == pytest.approx(records[TARGET].sum())
    metadata = strict_json(output / "metadata.json")
    assert metadata["status"] == "complete"
    assert metadata["actual_base_model_fits"] == len(model_events)
    assert metadata["actual_preprocessing_fits"] == len(preprocessing)
    assert metadata["final_test_used"] is False and metadata["live_app_changed"] is False
    assert metadata["model_saved"] is False and metadata["selected_seed"] is None
    assert metadata["ensemble_created"] is False and result["learning"].empty
    for filename, digest in metadata["source_sha256"].items():
        assert hashlib.sha256((study.ROOT / filename).read_bytes()).hexdigest() == digest
    for filename, digest in metadata["output_sha256"].items():
        assert hashlib.sha256((output / filename).read_bytes()).hexdigest() == digest


def test_previous_evidence_directory_is_preserved_before_any_fit(tmp_path, monkeypatch, applicants):
    """I check an existing results folder is never overwritten."""
    training, output = tmp_path / "train.csv", tmp_path / "results"
    applicants.to_csv(training, index=False)
    output.mkdir()
    sentinel = output / "earlier-results.txt"
    sentinel.write_text("Earlier evidence remains available.\n")
    def refuse_fit(*args, **kwargs):
        """I make the test fail if a fit starts."""
        pytest.fail("A fit started before refusing an existing evidence directory.")
    monkeypatch.setattr(study, "fit_model", refuse_fit)
    with pytest.raises(FileExistsError, match="preserve previous evidence"):
        study.run_study(training, output, outer_splits=2, inner_splits=2, include_learning=False)
    assert list(output.iterdir()) == [sentinel]
    assert sentinel.read_text() == "Earlier evidence remains available.\n"


def test_convergence_failure_is_recorded_without_reporting_partial_success(tmp_path, monkeypatch, applicants):
    """I check a failed fit is recorded and stops the run, with no partial results reported."""
    pytest.importorskip("interpret")
    training, output = tmp_path / "train.csv", tmp_path / "failed"
    applicants.to_csv(training, index=False)
    def warn_instead_of_fit(self, X, y, sample_weight=None):
        """This pretends the network failed to converge."""
        warnings.warn("Forced follow-up convergence failure", ConvergenceWarning)
        return self
    monkeypatch.setattr(study.AuditedMLP, "fit", warn_instead_of_fit)
    with pytest.raises(ConvergenceWarning, match="Forced follow-up"):
        study.run_study(training, output, outer_splits=2, inner_splits=2, include_learning=False)
    metadata = strict_json(output / "metadata.json")
    assert metadata["status"] == "incomplete"
    assert metadata["completed_outer_folds"] == 0
    assert metadata["error"]["type"] == "ConvergenceWarning"
    assert metadata["output_sha256"] == {}
    events = pd.read_csv(output / "incomplete_fit_events.csv")
    assert events.event.tolist() == ["preprocessing"]
    assert events.iloc[0].stage == "grid_inner" and events.iloc[0].outer_fold == 1
    assert not (output / "summary.csv").exists()
