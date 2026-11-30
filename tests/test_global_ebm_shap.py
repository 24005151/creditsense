"""I check the global graph sums within each record before averaging absolute effects."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.explain import explain_ebm_shap as local
from src.explain import global_ebm_shap as module
from src.model.assess_final import reason_group
from src.model.final_model import input_names, load_final_model
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _prepare_record


@pytest.fixture(scope="module")
def global_setup(tmp_path_factory):
    path = tmp_path_factory.mktemp("global_shap")
    pipeline = load_final_model()
    record = FICTIONAL_APPLICANTS["Flagged example"]
    frame = pd.concat([_prepare_record(record), _prepare_record({**record, "existing_debt_gbp": 0}),
                       _prepare_record({**record, "credit_history": "All paid on time", "num_late_payments_24m": 0,
                                        "annual_income_gbp": 60000})], ignore_index=True)
    model_path = path / "model.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    reference_path = path / "background.npz"
    local.write_reference(pipeline, frame, reference_path, model_path=model_path)
    background, _ = local.load_reference(pipeline, reference_path, model_path)
    return pipeline, frame, background, reference_path, model_path, path


def test_grouped_global_values_equal_real_local_shap_aggregation(global_setup):
    pipeline, frame, background, reference_path, model_path, _ = global_setup
    actual = module.global_group_importance(pipeline, background).set_index("reason")
    values = np.vstack([local.explain_ebm(frame.iloc[[index]], pipeline, reference_path, model_path)["values"]
                        for index in range(len(frame))])
    local_table = pd.DataFrame(values, columns=input_names(pipeline))
    grouped = local_table.T.groupby(local_table.columns.map(reason_group), sort=False).sum().T
    expected = grouped.abs().mean()
    for reason, amount in expected.items():
        assert actual.at[reason, "mean_absolute_shap"] == pytest.approx(amount, abs=1e-10)
    # Summing absolute transformed terms would discard cancellation within a reason.
    wrong = local_table.abs().T.groupby(local_table.columns.map(reason_group), sort=False).sum().T.mean()
    assert (wrong >= expected - 1e-12).all()


def test_opposing_history_effects_are_cancelled_before_global_averaging():
    pipeline = load_final_model()
    background, _ = local.load_reference(pipeline)
    native = pipeline.named_steps["model"].eval_terms(background)
    values = pd.DataFrame(native - native.mean(axis=0), columns=input_names(pipeline))
    history = values.loc[:, [reason_group(name) == "Repayment history" for name in values.columns]]
    expected = history.sum(axis=1).abs().mean()
    incorrect = history.abs().sum(axis=1).mean()
    # These actual development rows contain opposing history terms: the ordering matters.
    assert incorrect - expected > .01
    global_values = module.global_group_importance(pipeline, background).set_index("reason")
    assert global_values.at["Repayment history", "mean_absolute_shap"] == pytest.approx(expected, abs=1e-12)


def test_artifacts_load_without_applicant_csv_or_model_fit(global_setup, monkeypatch, tmp_path):
    from interpret.glassbox import ExplainableBoostingClassifier
    pipeline, _, _, reference_path, model_path, _ = global_setup
    def refuse(*args, **kwargs):
        raise AssertionError("Global explanation must not read applicant CSVs or fit a model.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(ExplainableBoostingClassifier, "fit", refuse)
    paths = {"json_path": tmp_path / "global.json", "csv_path": tmp_path / "global.csv", "figure_path": tmp_path / "global.png"}
    metadata = module.write_global_evidence(pipeline, reference_path, model_path, **paths)
    assert metadata["background_rows"] == 3 and metadata["test_set_used"] is False
    loaded = module.load_global_evidence(pipeline, model_path=model_path, reference_path=reference_path, **paths)
    assert metadata == loaded


@pytest.mark.parametrize("changed", ["csv_path", "figure_path", "json_path"])
def test_changed_evidence_cannot_be_displayed_as_current(global_setup, tmp_path, changed):
    pipeline, _, _, reference_path, model_path, _ = global_setup
    paths = {"json_path": tmp_path / "global.json", "csv_path": tmp_path / "global.csv", "figure_path": tmp_path / "global.png"}
    module.write_global_evidence(pipeline, reference_path, model_path, **paths)
    if changed == "json_path":
        metadata = json.loads(paths[changed].read_text())
        metadata["model_sha256"] = "0" * 64
        paths[changed].write_text(json.dumps(metadata))
    else:
        with paths[changed].open("ab") as target:
            target.write(b"\nchanged")
    with pytest.raises(ValueError, match="global SHAP evidence"):
        module.load_global_evidence(pipeline, model_path=model_path, reference_path=reference_path, **paths)


def test_saved_development_chart_has_correct_scope_and_order():
    metadata = module.load_global_evidence()
    assert metadata["background_rows"] == 4800 and metadata["transformed_inputs"] == 48
    assert metadata["output_units"] == "mean_absolute_log_odds"
    magnitudes = [row["mean_absolute_shap"] for row in metadata["ranking"]]
    assert magnitudes == sorted(magnitudes, reverse=True)
