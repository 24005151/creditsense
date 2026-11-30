"""The later policy audit must retain model-only comparators and refuse reserved inputs."""
import pandas as pd
import pytest

from src.core.config import TARGET
from src.model.assess_final import FINAL_EXAMPLES
from src.studies.review_application_policy import calculate, main


def test_known_four_records_measure_the_extra_declines_without_refitting():
    base = dict(FINAL_EXAMPLES['Approved example'], annual_income_gbp=12000,
                monthly_expenses_gbp=100, loan_amount_gbp=1200, loan_term_months=12,
                age_years=40, sex='Female', marital_status='Single',
                residency_status='UK Citizen', housing_status='Renting')
    rows = [dict(base, probability=.8, **{TARGET: 1}),
            dict(base, probability=.1, **{TARGET: 0}),
            dict(base, probability=.1, loan_amount_gbp=45000, **{TARGET: 0}),
            dict(base, probability=.1, loan_amount_gbp=45000, **{TARGET: 1})]
    overall, groups, intersections = calculate(pd.DataFrame(rows), .55)
    assert (overall['model_only']['tp'], overall['model_only']['fp']) == (1, 0)
    assert (overall['combined_application']['tp'], overall['combined_application']['fp']) == (2, 1)
    assert overall['cashflow_only_additional_declines'] == 2
    assert overall['combined_application']['recall'] == 1
    assert overall['combined_application']['false_positive_rate'] == .5
    assert set(groups.policy) == {'model_only', 'combined_application'}
    assert groups.small_group.all() and intersections.small_group.all()


def test_reserved_path_is_rejected_before_any_csv_is_read(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError('A reserved input must be refused before opening data.')
    monkeypatch.setattr(pd, 'read_csv', refuse)
    with pytest.raises(ValueError):
        main(tmp_path/'test.csv')
