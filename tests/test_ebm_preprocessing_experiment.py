"""Representation and isolation checks for the offline EBM preprocessing study."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from experiments.ebm_preprocessing.models import FLAGS, VARIANTS, make_variant
from src.core.preprocessing import INPUT_COLUMNS
from src.model.assess_final import FINAL_EXAMPLES


def applications():
    base = dict(FINAL_EXAMPLES['Approved example'], has_savings_account='Yes',
                savings_balance_gbp=100, years_at_current_address=1)
    return pd.DataFrame([base, {**base, 'savings_balance_gbp': 300, 'years_at_current_address': 3},
                         {**base, 'savings_balance_gbp': np.nan, 'years_at_current_address': np.nan},
                         {**base, 'has_savings_account': 'No', 'savings_balance_gbp': 0,
                          'employment_status': 'Unemployed', 'months_in_current_job': 0}])


@pytest.mark.parametrize('variant,features', list(zip(VARIANTS, [48, 50, 48, 23, 25, 45])))
def test_representations_clone_keep_raw_allowlist_and_expected_feature_counts(variant, features):
    pipeline = clone(make_variant(variant))
    prep = pipeline.named_steps['preprocessing'].fit(applications())
    result = prep.transform(applications())
    assert result.shape == (4, features)
    assert prep.named_steps['features'].feature_names_in_.tolist() == INPUT_COLUMNS
    names = prep.get_feature_names_out()
    assert len(names) == features
    assert not any(name.endswith(('__sex', '__age_years', '__application_id', '__default_within_24m')) for name in names)


def test_flags_capture_real_missingness_before_imputation_and_leave_zero_distinct():
    raw = applications()
    f = make_variant('missing_flags').named_steps['preprocessing'].named_steps['features'].fit(raw)
    transformed = f.transform(raw)
    assert f.savings_median_ == 200
    assert transformed.savings_balance_gbp.tolist() == [100, 300, 200, 0]
    assert transformed[FLAGS[0]].tolist() == [0, 0, 1, 0]
    assert transformed[FLAGS[1]].tolist() == [0, 0, 1, 0]
    assert transformed.months_in_current_job.iloc[3] == 0
    assert raw.savings_balance_gbp.isna().sum() == 1


def test_native_missing_retains_only_real_blanks_and_preserves_structural_zero():
    prep = make_variant('native_missing').named_steps['preprocessing'].fit(applications())
    transformed = prep.transform(applications())
    names = list(prep.get_feature_names_out())
    savings = names.index('numeric__savings_balance_gbp')
    address = names.index('numeric__years_at_current_address')
    assert np.isnan(transformed[2, savings]) and np.isnan(transformed[2, address])
    assert transformed[3, savings] == 0
    assert np.isnan(transformed).sum() == 2


def test_native_categories_keep_outside_scale_strings_separate_and_unordered():
    raw = applications()
    raw['checking_account_status'] = ['No account', 'Overdrawn', '0 to 500 GBP', '500 GBP or more']
    raw['credit_history'] = ['No credits taken', 'All paid on time', 'Critical account', 'Past delays']
    pipeline = make_variant('native_categories')
    prep = pipeline.named_steps['preprocessing'].fit(raw)
    transformed = prep.transform(raw)
    names = list(prep.get_feature_names_out())
    assert transformed[:, names.index('categorical__checking_account_status')].tolist() == raw.checking_account_status.tolist()
    assert transformed[:, names.index('categorical__credit_history')].tolist() == raw.credit_history.tolist()
    assert pipeline.named_steps['model'].feature_types[-6:] == ['nominal'] * 6


def test_ordinal_off_scale_flags_preserve_distinctions_without_ranking_them():
    raw = applications()
    raw['checking_account_status'] = ['No account', 'Overdrawn', '0 to 500 GBP', '500 GBP or more']
    raw['credit_history'] = ['No credits taken', 'All paid on time', 'Existing credits paid', 'Critical account']
    f = make_variant('ordinal_both').named_steps['preprocessing'].named_steps['features'].fit(raw)
    transformed = f.transform(raw)
    assert transformed.no_current_account.tolist() == [1, 0, 0, 0]
    assert transformed.checking_balance_score.tolist() == [0, 0, 1, 2]
    assert transformed.no_credits_taken.tolist() == [1, 0, 0, 0]
    assert transformed.credit_history_score.tolist() == [0, 0, 1, 3]


def test_observations_at_scoring_do_not_change_training_medians():
    prep = make_variant('missing_flags').named_steps['preprocessing'].fit(applications().iloc[:2])
    checking = applications().iloc[[2]].copy()
    checking['savings_balance_gbp'] = 1000000
    checking['years_at_current_address'] = 1000
    prep.transform(checking)
    assert prep.named_steps['features'].savings_median_ == 200
    assert prep.named_steps['columns'].named_transformers_['numeric'].named_steps['imputer'].statistics_[4] == 2


def test_reserved_path_is_refused_before_reading_any_csv(monkeypatch, tmp_path):
    from experiments.ebm_preprocessing.run import main
    def refuse(*args, **kwargs):
        raise AssertionError('Reserved input must be refused before any CSV read.')
    monkeypatch.setattr(pd, 'read_csv', refuse)
    with pytest.raises(ValueError):
        main(tmp_path/'test.csv')
