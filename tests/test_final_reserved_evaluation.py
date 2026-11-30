"""I check the frozen evaluation with invented records and predictors, never the reserved split."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.core.config import ID_COL, TARGET
from src.core.preprocessing import CATEGORIES
from src.studies import evaluate_final_test as evaluation


CALLS = []


class InventedPredictor:
    """This fixture has predetermined probabilities and cannot fit on any record."""

    def __init__(self, name, probabilities):
        self.name, self.probabilities = name, probabilities
        self.classes_ = np.array([0, 1])
        self.named_steps = {"preprocessing": "invented fitted preprocessing fixture"}

    def predict_proba(self, frame):
        """I record a call and return the declared fixture values in class order."""
        CALLS.append(self.name)
        p = np.asarray(self.probabilities, dtype=float)
        assert len(frame) == len(p)
        assert ID_COL not in frame and TARGET not in frame
        return np.column_stack([1-p, p])

    def fit(self, *args, **kwargs):
        """Any refitting in this evaluation is a test failure."""
        pytest.fail("The evaluation must never fit a predictor.")


def invented_records(prefix, labels):
    """I construct complete valid records independently of the project's applicant data."""
    record = dict(num_dependents=0, months_in_current_job=12, annual_income_gbp=36000,
                  monthly_expenses_gbp=1000, years_at_current_address=2, existing_debt_gbp=1000,
                  num_existing_credit_lines=1, num_late_payments_24m=0, savings_balance_gbp=100,
                  loan_amount_gbp=5000, loan_term_months=24, has_savings_account="Yes",
                  has_guarantor="No", previous_application_declined="No",
                  **{name: values[0] for name, values in CATEGORIES.items()})
    rows = []
    for index, label in enumerate(labels):
        row = {**record, ID_COL: f"{prefix}-{index}", TARGET: label, "age_years": 30+index,
               "sex": "Female" if index % 2 else "Male", "marital_status": "Single",
               "residency_status": "UK Citizen", "housing_status": "Renting" if index % 2 else "Mortgage"}
        if index == 1:
            row.update(employment_status="Unemployed", months_in_current_job=0)
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def fixture_project(tmp_path, monkeypatch):
    """I build a separate invented project; no real applicant CSV is opened."""
    CALLS.clear()
    root = tmp_path / "invented-project"
    train, test = root / "data/processed/train.csv", root / "data/processed/test.csv"
    train.parent.mkdir(parents=True)
    invented_records("development", [0, 0, 0, 0, 1, 1]).to_csv(train, index=False)
    invented_records("reserved", [0, 0, 1, 1]).to_csv(test, index=False)
    for relative in evaluation.SOURCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# Invented decision-source fixture {relative}\n")
    for name, probabilities in [("selected_ebm", [.2, .6, .9, .4]), ("logistic_comparator", [.1, .2, .5, .8])]:
        path = root / evaluation.MODEL_FILES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(InventedPredictor(name, probabilities), path)
    for relative in evaluation.SUPPORT_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"invented support artifact")
    for name, relative in evaluation.POLICY_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        policy = {"model_sha256": evaluation.file_hash(root/evaluation.MODEL_FILES[name]),
                  "cutoff": .55 if name == "selected_ebm" else .6,
                  "test_set_used": False,
                  "seed_models_sha256": evaluation.file_hash(root/evaluation.SUPPORT_FILES[0])}
        path.write_text(json.dumps(policy))
    # Constraint checking is covered by the model tests. This invented predictor is not an EBM.
    monkeypatch.setattr(evaluation, "check_constraint", lambda model: {"passed": True, "fixture_only": True})
    return root, train, test, root/"reports/19_final_test"


def freeze_fixture(project):
    """I freeze only the invented four-row evaluation setup."""
    root, train, test, report = project
    return evaluation.freeze(root, train, test, report, expected_test_rows=4)


def test_freeze_never_parses_reserved_csv_or_predicts(fixture_project, monkeypatch):
    """Opaque hashing is allowed, but the reserved records stay unopened during the freeze."""
    _, train, test, report = fixture_project
    read_csv = pd.read_csv
    opened = []
    def guarded_read(path, *args, **kwargs):
        opened.append(Path(path))
        assert Path(path) != test
        return read_csv(path, *args, **kwargs)
    monkeypatch.setattr(evaluation.pd, "read_csv", guarded_read)
    protocol = freeze_fixture(fixture_project)
    assert opened == [train] and CALLS == []
    assert protocol["reserved_csv_parsed_at_freeze"] is False
    assert protocol["development_default_prior"] == pytest.approx(1/3)
    assert protocol["models"]["selected_ebm"]["cutoff"] == .55
    assert protocol["models"]["logistic_comparator"]["cutoff"] == .6
    assert (report/"freeze_receipt.json").is_file()


def test_known_confusion_ties_probability_scores_and_intervals():
    """An exact cut-off tie is flagged, and known counts use the correct denominators."""
    row = evaluation.probability_metrics([0, 0, 1, 1], [.1, .55, .55, .9], .55)
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (2, 1, 0, 1)
    assert row["precision"] == pytest.approx(2/3)
    assert row["specificity"] == row["false_positive_rate"] == .5
    assert row["recall"] == 1 and row["roc_auc"] == pytest.approx(.875)
    assert row["brier_score"] == pytest.approx(.13125)
    assert row["rate_intervals"]["false_positive_rate"]["denominator"] == 2
    assert row["rate_intervals"]["recall"]["denominator"] == 2
    assert 0 < row["rate_intervals"]["false_positive_rate"]["lower"] < .5
    assert .5 < row["rate_intervals"]["false_positive_rate"]["upper"] < 1


def test_once_only_scoring_persists_results_without_refitting_or_changing_artifacts(fixture_project, monkeypatch):
    """Each saved comparator scores once; a second attempt is refused before CSV access."""
    root, train, test, report = fixture_project
    protocol = freeze_fixture(fixture_project)
    before = {name: evaluation.file_hash(root/name) for name in protocol["artifact_sha256"]}
    result = evaluation.evaluate(report, root)
    assert sorted(CALLS) == ["logistic_comparator", "selected_ebm"]
    row = result["models"]["selected_ebm"]
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 1, 1, 1)
    assert result["models"]["majority_reference"]["fp"] == 0
    assert result["models"]["majority_reference"]["fn"] == 2
    assert result["models"]["majority_reference"]["precision"] is None
    assert result["review_coverage"]["reviewed"] == result["review_coverage"]["false_flags_reviewed"] == 1
    assert result["review_coverage"]["staff_outcomes_measured"] is False
    assert before == {name: evaluation.file_hash(root/name) for name in before}
    assert (report/"evaluation_completed.json").is_file() and (report/"final_evaluation.md").is_file()
    groups = pd.read_csv(report/"group_metrics.csv")
    for _, rows in groups.groupby(["model", "audit_attribute"]):
        assert rows.applicants.sum() == 4
        assert rows.defaults.sum() == rows.non_defaults.sum() == 2
    monkeypatch.setattr(evaluation.pd, "read_csv", lambda *a, **k: pytest.fail("No second CSV access"))
    with pytest.raises(FileExistsError, match="already started"):
        evaluation.evaluate(report, root)
    assert len(CALLS) == 2


def test_changed_decision_file_refused_before_reserved_access(fixture_project, monkeypatch):
    """A source change invalidates the freeze before evaluation is marked started."""
    root, _, _, report = fixture_project
    freeze_fixture(fixture_project)
    (root/evaluation.SOURCE_FILES[0]).write_text("changed after the freeze")
    monkeypatch.setattr(evaluation.pd, "read_csv", lambda *a, **k: pytest.fail("No CSV parsing"))
    with pytest.raises(ValueError, match="decision file changed"):
        evaluation.evaluate(report, root)
    assert not (report/"evaluation_started.json").exists()


def test_changed_model_policy_or_dataset_refused_before_reserved_access(fixture_project, monkeypatch):
    """A model or policy cannot silently be replaced after choices are frozen."""
    root, _, _, report = fixture_project
    freeze_fixture(fixture_project)
    (root/evaluation.POLICY_FILES["selected_ebm"]).write_text("changed policy")
    monkeypatch.setattr(evaluation.pd, "read_csv", lambda *a, **k: pytest.fail("No CSV parsing"))
    with pytest.raises(ValueError, match="decision file changed"):
        evaluation.evaluate(report, root)
    assert CALLS == []


@pytest.mark.parametrize("problem", ["overlap", "label", "duplicate", "schema", "row_count"])
def test_invalid_reserved_cohort_fails_before_prediction_and_keeps_failure_evidence(fixture_project, problem):
    """Invalid identity, outcomes and schemas cannot produce a misleading final evaluation."""
    root, train, test, report = fixture_project
    data = pd.read_csv(test)
    if problem == "overlap":
        data.loc[0, ID_COL] = "development-0"
    elif problem == "label":
        data[TARGET] = data[TARGET].astype(float); data.loc[0, TARGET] = .5
    elif problem == "duplicate":
        data.loc[1, ID_COL] = data.loc[0, ID_COL]
    elif problem == "schema":
        data = data.drop(columns=["sex"])
    else:
        data = data.iloc[:-1]
    data.to_csv(test, index=False)
    freeze_fixture(fixture_project)
    with pytest.raises(ValueError):
        evaluation.evaluate(report, root)
    assert CALLS == [] and (report/"evaluation_started.json").exists()
    failure = json.loads((report/"evaluation_failure.json").read_text())
    assert failure["scoring_restart_permitted"] is False
    with pytest.raises(FileExistsError):
        evaluation.evaluate(report, root)


def test_render_uses_saved_outputs_without_model_load_or_applicant_csv_reads(fixture_project, monkeypatch):
    """Report regeneration is safe after the one prediction pass."""
    root, train, test, report = fixture_project
    freeze_fixture(fixture_project); evaluation.evaluate(report, root)
    read_csv = pd.read_csv
    def only_outputs(path, *args, **kwargs):
        assert Path(path).parent == report
        return read_csv(path, *args, **kwargs)
    monkeypatch.setattr(evaluation.pd, "read_csv", only_outputs)
    monkeypatch.setattr(evaluation.joblib, "load", lambda *a, **k: pytest.fail("Report rendering must not load predictors"))
    text_before = (report/"final_evaluation.md").read_text()
    assert evaluation.render_report(report).read_text() == text_before
    assert len(CALLS) == 2


def test_render_refuses_tampered_saved_results(fixture_project):
    """A completed prediction ledger is immutable evidence, rather than editable report input."""
    root, _, _, report = fixture_project
    freeze_fixture(fixture_project); evaluation.evaluate(report, root)
    with (report/"final_test_predictions.csv").open("a") as handle:
        handle.write("tampered\n")
    with pytest.raises(ValueError, match="output changed"):
        evaluation.render_report(report)


def test_failure_after_one_model_preserves_partial_predictions_and_prevents_rescore(fixture_project, monkeypatch):
    """A later comparator failure retains earlier predictions instead of silently trying again."""
    root, _, _, report = fixture_project
    freeze_fixture(fixture_project)
    original = InventedPredictor.predict_proba
    def fails_on_selected(self, frame):
        if self.name == "selected_ebm":
            raise RuntimeError("Invented predictor failure")
        return original(self, frame)
    monkeypatch.setattr(InventedPredictor, "predict_proba", fails_on_selected)
    with pytest.raises(RuntimeError, match="Invented predictor"):
        evaluation.evaluate(report, root)
    ledger = pd.read_csv(report/"final_test_predictions.csv")
    assert "logistic_comparator_probability" in ledger and "selected_ebm_probability" not in ledger
    assert (report/"evaluation_failure.json").is_file()
    with pytest.raises(FileExistsError):
        evaluation.evaluate(report, root)
