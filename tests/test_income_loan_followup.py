"""Small arithmetic, isolation and cutoff tests before expensive development fitting."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from experiments.income_loan_followup.models import CashflowFeatures,BASE_SERIES,make_pipeline,feature_names
from experiments.income_loan_followup.run import gate_flags,choose_cutoffs,metrics,main
from experiments.income_loan_followup.history import align_predictions
from src.model.assess_final import FINAL_EXAMPLES
from src.core.preprocessing import INPUT_COLUMNS


def frame():
    a=dict(FINAL_EXAMPLES['Approved example'],annual_income_gbp=12000,monthly_expenses_gbp=500,
           loan_amount_gbp=6000,loan_term_months=12,savings_balance_gbp=100)
    return pd.DataFrame([a,{**a,'savings_balance_gbp':300}])

def test_cashflow_math_and_training_only_savings_imputation():
    training=frame();feature=CashflowFeatures().fit(training)
    checking=training.iloc[[0]].copy();checking['savings_balance_gbp']=np.nan
    calculated=feature.transform(checking)
    assert calculated.combined_outgoings_to_income.iloc[0]==1
    assert calculated.remaining_monthly_income.iloc[0]==0
    assert calculated.savings_balance_gbp.iloc[0]==200
    assert feature.savings_median_==200
    checking['savings_balance_gbp']=100000
    feature.transform(checking)
    assert feature.savings_median_==200
    assert gate_flags(calculated.assign(has_savings_account='Yes',has_guarantor='No',previous_application_declined='No'))[0]

@pytest.mark.parametrize('name',BASE_SERIES)
def test_candidates_clone_and_use_only_declared_raw_application_inputs(name):
    candidate=clone(make_pipeline(name))
    p=candidate.named_steps['preprocessing'].fit(frame())
    cash=not name.endswith('_current')
    assert len(p.get_feature_names_out())==(50 if cash else 48)
    assert p.named_steps['features'].feature_names_in_.tolist()==INPUT_COLUMNS
    assert [column.split('__',1)[1] for column in p.get_feature_names_out()]==feature_names(cash)
    assert not any(column in p.get_feature_names_out() for column in ['sex','application_id','default_within_24m'])

def test_conditional_cutoff_ignores_gate_failures_but_respects_ties_among_passers():
    y=np.array([0,0,1,0,0,1]);p=np.array([.99,.98,.97,.8,.8,.9]);gate=np.array([1,1,1,0,0,0],dtype=bool)
    choices=choose_cutoffs(p,y,gate)
    assert choices['passer_1pct']['budget']==0
    assert choices['passer_1pct']['inner_fp']==0
    assert choices['passer_1pct']['inner_tp']==1
    altered=p.copy();altered[gate]=.01
    assert choose_cutoffs(altered,y,gate)['passer_1pct']['cutoff']==choices['passer_1pct']['cutoff']


def test_historical_alignment_uses_ids_and_rejects_wrong_labels_folds_or_missing_rows():
    data=pd.DataFrame({'application_id':['a','b'],'default_within_24m':[0,1]})
    saved=pd.DataFrame({'application_id':['b','a'],'default_within_24m':[1,0],'fold':[2,1]})
    assert align_predictions(data,saved,np.array([1,2])).index.tolist()==['a','b']
    with pytest.raises(ValueError):align_predictions(data,saved.iloc[:1],np.array([1,2]))
    with pytest.raises(ValueError):align_predictions(data,saved.assign(default_within_24m=[0,0]),np.array([1,2]))
    with pytest.raises(ValueError):align_predictions(data,saved,np.array([2,1]))


def test_reserved_input_is_refused_before_any_read_or_fit(monkeypatch,tmp_path):
    def refuse(*args,**kwargs):raise AssertionError('Reserved data may not be read.')
    monkeypatch.setattr(pd,'read_csv',refuse)
    with pytest.raises(ValueError):main(tmp_path/'test.csv',tmp_path/'results')


def test_matched_counts_keep_the_hard_gate_false_positive_floor():
    y=np.array([0,0,1,1]);gate=np.array([1,0,1,0],dtype=bool);p=np.array([.1,.2,.3,.4])
    for cutoff in [.1,.25,2]:
        combined=gate|(p>=cutoff)
        assert metrics(y,p,combined)['fp']>=1
