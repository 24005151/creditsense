"""My independent tests of the separate neural benchmark on fictional records."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from experiments.neural_network import run as experiment
from src.core.config import ID_COL, PROTECTED, RANDOM_STATE, TARGET
from src.core.preprocessing import INPUT_COLUMNS


MODELS = ("logistic_regression", "hist_gradient_boosting", "mlp_seed_42", "mlp_seed_43", "mlp_seed_44")
CAP_LABELS = {"5pct": 0.05, "2_5pct": 0.025}


@pytest.fixture
def applicants():
    """This gives me a small set of made-up applications covering every category, for fast test runs."""
    rows = []
    for index in range(40):
        no_account = index % 7 == 0
        rows.append({
            ID_COL: f"NEURAL-{index:03d}", TARGET: index % 2,
            "age_years": np.nan if index == 23 else 20 + index,
            "sex": "Female" if index % 3 else "Male",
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


def strict_json(path):
    """I read a JSON file, failing if it contains non-standard values such as NaN."""
    def reject_constant(value):
        """I make the test fail on a non-standard JSON value."""
        raise AssertionError(f"Nonstandard JSON value {value} in {path}.")
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def recount(labels, scores, flags):
    """This gives me error counts and rates worked out directly, to check the experiment's own figures."""
    labels, scores, flags = map(np.asarray, (labels, scores, flags))
    tp = int(((labels == 1) & (flags == 1)).sum())
    fp = int(((labels == 0) & (flags == 1)).sum())
    fn = int(((labels == 1) & (flags == 0)).sum())
    tn = int(((labels == 0) & (flags == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else None,
                false_positive_rate=fp / (fp + tn) if fp + tn else None,
                false_negative_rate=fn / (tp + fn) if tp + fn else None,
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


def test_fixed_neural_architecture_and_shared_preprocessing_exclude_audits(applicants):
    """I check the network matches the plan and every model shares the same preparation, without the audit
    attributes."""
    assert tuple(experiment.MODEL_NAMES) == MODELS
    fitted = {name: experiment.make_model(name).fit(applicants, applicants[TARGET]) for name in MODELS}
    logistic = fitted["logistic_regression"].named_steps["preprocessing"]
    expected = logistic.transform(applicants)
    assert isinstance(fitted["logistic_regression"].named_steps["model"], LogisticRegression)
    assert isinstance(fitted["hist_gradient_boosting"].named_steps["model"], HistGradientBoostingClassifier)
    assert fitted["logistic_regression"].named_steps["model"].C == 1.0
    for name, pipeline in fitted.items():
        preprocessor = pipeline.named_steps["preprocessing"]
        features = preprocessor.get_feature_names_out().tolist()
        numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
        assert len(features) == 47
        assert not any(feature.split("__", 1)[-1] in {ID_COL, TARGET, *PROTECTED} for feature in features)
        if name == "hist_gradient_boosting":
            assert numeric.named_steps["scaler"] == "passthrough"
        else:
            assert isinstance(numeric.named_steps["scaler"], StandardScaler)
            np.testing.assert_allclose(preprocessor.transform(applicants), expected, rtol=0, atol=1e-12)
        if name.startswith("mlp_seed_"):
            model = pipeline.named_steps["model"]
            assert isinstance(model, MLPClassifier)
            params = model.get_params()
            expected_params = dict(hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs", alpha=1.0,
                                   max_iter=3000, max_fun=50000, tol=1e-5, early_stopping=False,
                                   random_state=int(name.rsplit("_", 1)[1]))
            assert {key: params[key] for key in expected_params} == expected_params
            assert model.coefs_[0].shape == (47, 8) and model.coefs_[1].shape == (8, 1)
            assert sum(array.size for array in [*model.coefs_, *model.intercepts_]) == 393
        altered = applicants.copy()
        for attribute in [ID_COL, TARGET, *PROTECTED]:
            altered[attribute] = "identity, audit or label changed"
        np.testing.assert_array_equal(pipeline.predict_proba(applicants), pipeline.predict_proba(altered))
    with pytest.raises(ValueError):
        experiment.make_model("best_seed_ensemble")


@pytest.mark.parametrize("kind", ["name", "mixed_case", "symlink", "configured_alias"])
def test_reserved_test_file_is_refused_before_reading(tmp_path, monkeypatch, kind):
    """I check the test file is refused, under any spelling or link, before reading."""
    if kind in {"name", "mixed_case"}:
        supplied = tmp_path / ("test.csv" if kind == "name" else "TeSt.CsV")
    elif kind == "symlink":
        target = tmp_path / "held_out" / "test.csv"
        target.parent.mkdir()
        target.write_text("Reserved labels must not be read.")
        supplied = tmp_path / "apparently_training.csv"
        supplied.symlink_to(target)
    else:
        processed = tmp_path / "processed"
        processed.mkdir()
        supplied = tmp_path / "reserved-records.csv"
        supplied.write_text("Reserved labels must not be read.")
        (processed / "test.csv").symlink_to(supplied)
        monkeypatch.setitem(experiment.validate_training_path.__globals__, "PROCESSED_DIR", processed)
    def refuse_read(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("The reserved test path reached a CSV reader.")
    monkeypatch.setattr(experiment.pd, "read_csv", refuse_read)
    with pytest.raises(ValueError, match="(?i)(reserved|final).*test"):
        experiment.run_experiment(supplied, tmp_path / "results", outer_splits=2, inner_splits=2)
    assert not (tmp_path / "results").exists()


def test_each_model_keeps_probability_ties_together_for_both_inner_caps(applicants):
    """I check tied scores are flagged together at both allowances for every model."""
    identical = pd.concat([applicants.iloc[[1]][INPUT_COLUMNS]] * 40, ignore_index=True)
    labels = pd.Series([0, 1] * 20)
    selected = experiment.choose_inner_cutoffs(identical, labels, outer_fold=1, inner_splits=2)
    assert set(selected["cutoffs"]) == set(MODELS)
    assert len(selected["results"]) == len(MODELS) * len(CAP_LABELS)
    for model in MODELS:
        assert set(selected["cutoffs"][model]) == {0.05, 0.025}
    for row in selected["results"]:
        assert row["fp"] == row["tp"] == 0
        assert row["fp"] <= row["inner_false_flag_cap"]


def test_nested_outputs_use_only_fit_rows_and_keep_seeds_as_repeated_benchmarks(tmp_path, monkeypatch, applicants):
    """I check no fit sees its validation rows and the three seeds are reported as repeats, not choices."""
    training = tmp_path / "train.csv"
    applicants.to_csv(training, index=False)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    original_fit, original_read = experiment._fit, pd.read_csv
    fit_calls, dataset_reads = [], []
    def record_fit(pipeline, records, labels):
        """I check the plan was saved before this fit, record its rows, then fit as normal."""
        pending = strict_json(first_dir / "metadata.json")
        assert pending["status"] == "protocol saved before fitting"
        assert pending["protocol"]["saved_replacement_model"] is False
        assert pending["protocol"]["models"] == list(MODELS)
        fitted = original_fit(pipeline, records, labels)
        fit_calls.append((records.copy(), fitted))
        return fitted
    def training_only(path, *args, **kwargs):
        """I make the test fail if any file other than the training file is opened."""
        assert Path(path).resolve() == training.resolve()
        dataset_reads.append(Path(path).resolve())
        return original_read(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(experiment, "_fit", record_fit)
        patch.setattr(experiment.pd, "read_csv", training_only)
        first = experiment.run_experiment(training, first_dir, outer_splits=2, inner_splits=2)
    second = experiment.run_experiment(training, second_dir, outer_splits=2, inner_splits=2)
    assert dataset_reads == [training.resolve()]
    assert len(fit_calls) == len(MODELS) * (2 + 1) * 2 == 30
    for key in ["predictions", "folds", "inner_results", "summary", "groups", "calibration", "seed_summary"]:
        pd.testing.assert_frame_equal(first[key], second[key])
    predictions, folds, inner = first["predictions"], first["folds"], first["inner_results"]
    assert len(predictions) == len(applicants) and predictions[ID_COL].is_unique
    pd.testing.assert_frame_equal(predictions[[ID_COL, *PROTECTED, TARGET]], applicants[[ID_COL, *PROTECTED, TARGET]])
    assert set(first["summary"].model) == set(MODELS)
    assert len(first["summary"]) == len(MODELS) * len(CAP_LABELS)
    expected_memberships = Counter()
    splits = list(StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE).split(applicants, applicants[TARGET]))
    for fold, (outer_train, outer_validation) in enumerate(splits, 1):
        expected_memberships[frozenset(outer_train)] += len(MODELS)
        assert predictions.index[predictions.fold.eq(fold)].tolist() == outer_validation.tolist()
        inner_splits = StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE + fold).split(
            applicants.iloc[outer_train], applicants[TARGET].iloc[outer_train],
        )
        for inner_train, _ in inner_splits:
            expected_memberships[frozenset(outer_train[inner_train])] += len(MODELS)
    assert Counter(frozenset(records.index) for records, _ in fit_calls) == expected_memberships
    for records, pipeline in fit_calls:
        assert records.columns.tolist() == INPUT_COLUMNS
        preprocessor = pipeline.named_steps["preprocessing"]
        features = preprocessor.named_steps["features"]
        holders = records.loc[records.has_savings_account.eq("Yes"), "savings_balance_gbp"].dropna()
        assert features.savings_median_ == holders.median()
        numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
        names = numeric.named_steps["imputer"].feature_names_in_.tolist()
        assert numeric.named_steps["imputer"].statistics_[names.index("years_at_current_address")] == records.years_at_current_address.median()
    for model in MODELS:
        scores = predictions[f"{model}_probability"]
        assert scores.between(0, 1).all()
        for cap_label, cap in CAP_LABELS.items():
            flags = predictions[f"{model}_{cap_label}_prediction"]
            cutoffs = predictions[f"{model}_{cap_label}_cutoff"]
            np.testing.assert_array_equal(flags, scores.ge(cutoffs).astype(int))
            for fold in [1, 2]:
                held_out = predictions.fold.eq(fold)
                row = folds.loc[folds.model.eq(model) & folds.cap_label.eq(cap_label) & folds.fold.eq(fold)].iloc[0]
                assert_metrics(row, recount(predictions.loc[held_out, TARGET], scores[held_out], flags[held_out]))
                chosen = inner.loc[inner.model.eq(model) & inner.cap_label.eq(cap_label) & inner.outer_fold.eq(fold)].iloc[0]
                assert row.cutoff == chosen.cutoff and cutoffs[held_out].eq(chosen.cutoff).all()
                assert chosen.fp <= chosen.inner_false_flag_cap
                expected_budget = int((applicants[TARGET].iloc[splits[fold - 1][0]] == 0).sum())
                expected_budget = expected_budget * (5 if cap == 0.05 else 25) // (100 if cap == 0.05 else 1000)
                assert chosen.inner_false_flag_cap == expected_budget
    age = predictions.age_years
    age_memberships = {
        "Under 25": age.lt(25), "25–34": age.ge(25) & age.lt(35), "35–44": age.ge(35) & age.lt(45),
        "45–54": age.ge(45) & age.lt(55), "55–64": age.ge(55) & age.lt(65),
        "65 and over": age.ge(65), "Missing": age.isna(),
    }
    groups = first["groups"]
    assert set(groups.audit_attribute) == set(PROTECTED) and "Missing" in set(groups.group)
    for row in groups.itertuples(index=False):
        members = age_memberships[row.group] if row.audit_attribute == "age_years" else predictions[row.audit_attribute].fillna("Missing").astype(str).eq(str(row.group))
        assert row.applicants == int(members.sum())
        assert_metrics(row._asdict(), recount(predictions.loc[members, TARGET],
                       predictions.loc[members, f"{row.model}_probability"],
                       predictions.loc[members, f"{row.model}_{row.cap_label}_prediction"]))
    for row in first["summary"].itertuples(index=False):
        assert row.applicants == len(applicants)
        assert_metrics(row._asdict(), recount(predictions[TARGET], predictions[f"{row.model}_probability"],
                       predictions[f"{row.model}_{row.cap_label}_prediction"]))
    for model in MODELS:
        assert first["calibration"].loc[first["calibration"].model.eq(model), "count"].sum() == len(applicants)
    for row in first["seed_summary"].itertuples(index=False):
        repeated = first["summary"].loc[first["summary"].model.str.startswith("mlp_seed_") & first["summary"].cap_label.eq(row.cap_label), row.metric]
        assert len(repeated) == row.seeds == 3
        assert row.applicants_per_seed == len(applicants)
        assert row.mean == pytest.approx(repeated.mean())
        assert row.sample_std == pytest.approx(repeated.std(ddof=1))
        assert row.minimum == pytest.approx(repeated.min()) and row.maximum == pytest.approx(repeated.max())
    metadata = strict_json(first_dir / "metadata.json")
    assert metadata["status"] == "complete" and metadata["final_test_used"] is False
    assert metadata["live_app_changed"] is False and metadata["model_saved"] is False
    assert metadata["selected_seed"] is None and metadata["selected_model"] is None
    assert metadata["ensemble_created"] is False
    for filename, digest in metadata["source_sha256"].items():
        source = Path(experiment.ROOT) / filename
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    for filename, digest in metadata["output_sha256"].items():
        assert hashlib.sha256((first_dir / filename).read_bytes()).hexdigest() == digest


def test_convergence_warning_records_incomplete_context_and_stops(tmp_path, monkeypatch, applicants):
    """I check a convergence failure stops the run and records where it happened."""
    training, output = tmp_path / "train.csv", tmp_path / "failed"
    applicants.to_csv(training, index=False)
    def warn_instead_of_fit(self, X, y):
        """This pretends the network failed to converge."""
        warnings.warn("Forced convergence failure for this check", ConvergenceWarning)
        return self
    monkeypatch.setattr(MLPClassifier, "fit", warn_instead_of_fit)
    with pytest.raises(RuntimeError, match="(?i)(converg|fit)"):
        experiment.run_experiment(training, output, outer_splits=2, inner_splits=2)
    metadata = strict_json(output / "metadata.json")
    assert metadata["status"] == "incomplete"
    context = metadata["failed_fit_context"]
    assert context["level"] == "inner" and context["outer_fold"] == 1
    assert context["inner_fold"] == 1 and context["model"] == "mlp_seed_42"
    assert context["fit_rows"] == 10
    assert metadata["failure"]["type"] == "ConvergenceWarning"
    assert "Forced convergence failure" in metadata["failure"]["message"]
    assert metadata["completed_fit_count"] == 4
    assert len(metadata["completed_fit_diagnostics"]) == 4
    assert not (output / "summary.csv").exists()
