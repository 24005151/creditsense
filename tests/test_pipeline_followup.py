"""Fitting population, weighting, feature and isolation checks for the pipeline study."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from experiments.pipeline_followup.models import CANDIDATES, OMITTED_RAW, make_candidate, training_plan
from src.core.preprocessing import INPUT_COLUMNS
from src.model.assess_final import FINAL_EXAMPLES


def sample():
    base = dict(FINAL_EXAMPLES['Approved example'], annual_income_gbp=12000, monthly_expenses_gbp=100,
                loan_amount_gbp=1200, loan_term_months=12, has_savings_account='Yes', savings_balance_gbp=100)
    X = pd.DataFrame([base, {**base, 'savings_balance_gbp': 300},
                      {**base, 'monthly_expenses_gbp': 1200, 'savings_balance_gbp': 9000},
                      {**base, 'monthly_expenses_gbp': 1200, 'savings_balance_gbp': 10000}])
    return X, pd.Series([0, 1, 0, 1])


def test_weights_have_fixed_total_and_depend_only_on_fitting_inputs():
    X, y = sample()
    fitted_X, _, weights = training_plan('ebm_weight4', X, y)
    assert fitted_X.index.tolist() == [0, 1, 2, 3]
    assert np.array_equal(weights, [1.6, 1.6, .4, .4])
    assert weights.sum() == len(X)
    _, _, altered = training_plan('ebm_weight4', X, 1-y)
    np.testing.assert_array_equal(weights, altered)


@pytest.mark.parametrize('name', ['ebm_passers_only', 'logistic_passers_only'])
def test_conditional_preparation_learns_only_from_training_passers(name):
    X, y = sample()
    selected, labels, weights = training_plan(name, X, y)
    assert selected.index.tolist() == [0, 1] and labels.tolist() == [0, 1]
    assert weights is None
    prep = make_candidate(name).named_steps['preprocessing'].fit(selected)
    assert prep.named_steps['features'].savings_median_ == 200
    prep.transform(X.iloc[2:])
    assert prep.named_steps['features'].savings_median_ == 200


@pytest.mark.parametrize('name', CANDIDATES)
def test_all_candidates_clone_keep_raw_input_allowlist_and_expected_terms(name):
    X, _ = sample()
    pipeline = clone(make_candidate(name))
    prep = pipeline.named_steps['preprocessing'].fit(X)
    assert prep.named_steps['features'].feature_names_in_.tolist() == INPUT_COLUMNS
    names = [name.split('__', 1)[1] for name in prep.get_feature_names_out()]
    assert len(names) == (45 if name == 'ebm_ratios_instead_of_raw' else 48)
    assert not set(names) & {'application_id', 'default_within_24m', 'sex', 'age_years', 'housing_status', 'residency_status', 'marital_status'}
    if name == 'ebm_ratios_instead_of_raw':
        assert not set(names) & set(OMITTED_RAW)
        assert {'debt_to_annual_income', 'expenses_to_monthly_income', 'repayment_to_monthly_income'}.issubset(names)


def test_regularisation_changes_only_the_declared_ebm_parameter():
    current = make_candidate('ebm_all').named_steps['model'].get_params()
    changed = make_candidate('ebm_lambda5').named_steps['model'].get_params()
    assert {name for name in current if current[name] != changed[name]} == {'reg_lambda'}
    assert changed['reg_lambda'] == 5


def test_conditional_training_requires_both_classes_in_fitting_domain():
    X, y = sample()
    y.iloc[1] = 0
    with pytest.raises(ValueError, match='both target classes'):
        training_plan('ebm_passers_only', X, y)


def test_risk_metrics_exclude_gate_failures_instead_of_inventing_probabilities():
    from experiments.pipeline_followup.run import metric_row
    result = metric_row(np.array([0, 1, 0, 1]), np.array([.1, .8, np.nan, np.nan]),
                        np.array([0, 1, 1, 1]), np.array([0, 0, 1, 1]))
    assert (result['tp'], result['fp'], result['fn'], result['tn']) == (2, 1, 0, 1)
    assert result['risk_applicants'] == 2 and result['risk_average_precision'] == 1
    assert result['risk_brier_score'] == pytest.approx(.025)
    assert 'average_precision' not in result


def test_reserved_input_refused_before_any_read_or_fitting(monkeypatch, tmp_path):
    from experiments.pipeline_followup.run import main
    def refuse(*args, **kwargs):
        raise AssertionError('Reserved input was not rejected before CSV reading.')
    monkeypatch.setattr(pd, 'read_csv', refuse)
    with pytest.raises(ValueError):
        main(tmp_path/'test.csv')
