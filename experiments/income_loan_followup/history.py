"""Re-audit saved development predictions without fitting or retuning a model."""
import numpy as np
import pandas as pd
from src.core.config import ROOT,ID_COL,TARGET
from src.model.final_model import load_final_policy
from src.model.application_policy import cash_flow_lower_bound
# The app replaced this broad 27 November rule on 6 December (Entry 57); I keep using it here so these results reproduce.


def align_predictions(data,saved,expected_folds):
    if saved[ID_COL].duplicated().any() or data[ID_COL].duplicated().any():
        raise ValueError('Development prediction IDs must be unique for each model.')
    if set(saved[ID_COL])!=set(data[ID_COL]):raise ValueError('Development prediction IDs do not match the training cohort.')
    aligned=saved.set_index(ID_COL).loc[data[ID_COL]]
    if not np.array_equal(aligned[TARGET].to_numpy(),data[TARGET].to_numpy()):raise ValueError('Saved development labels do not match.')
    if not np.array_equal(aligned.fold.to_numpy(),expected_folds):raise ValueError('Saved outer folds do not match.')
    return aligned


def review_history(data,metric_function=None):
    if metric_function is None:
        from experiments.income_loan_followup.run import metrics as metric_function
    gate=np.array([not cash_flow_lower_bound(row)['passes_lower_bound']
                   for row in data.to_dict('records')],dtype=bool)
    reference=pd.read_csv(ROOT/'reports/14_final_model/final_model_oof_predictions.csv')
    ref=reference.set_index(ID_COL).loc[data[ID_COL]];folds=ref.fold.to_numpy();y=data[TARGET].to_numpy()
    rows=[]
    def add(name,source,scope,saved,pcolumn,flagcolumn=None,cutoff=None):
        aligned=align_predictions(data,saved,folds)
        p=aligned[pcolumn].to_numpy(dtype=float)
        if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Saved probabilities must be finite in [0,1].')
        model=(aligned[flagcolumn].to_numpy(dtype=bool) if flagcolumn else p>=cutoff)
        for policy,flags in [('model_only',model),('combined_application',model|gate)]:
            passer=metric_function(y[~gate],p[~gate],model[~gate])
            rows.append(dict(candidate=name,source=source,threshold_scope=scope,policy=policy,
                             **metric_function(y,p,flags),passer_tp=passer['tp'],passer_fp=passer['fp']))
    add('current_live_ebm','reports/14_final_model','single pooled-development cutoff',reference,'probability',cutoff=load_final_policy()['cutoff'])
    initial=pd.read_csv(ROOT/'reports/02_model_comparison/comparison_oof_predictions.csv')
    for name in ['dummy','logistic_regression','decision_tree','random_forest','hist_gradient_boosting']:
        add(name,'reports/02_model_comparison','fixed 0.5',initial,f'{name}_probability',f'{name}_prediction')
    affordability=pd.read_csv(ROOT/'experiments/affordability_monotone/results/oof_predictions.csv')
    names=[name.removesuffix('_probability') for name in affordability.columns if name.endswith('_probability')]
    for name in names:
        for cap in ['5pct','2_5pct']:
            add(name,'experiments/affordability_monotone',f'nested inner {cap} model-only allowance',affordability,
                f'{name}_probability',f'{name}_{cap}_prediction')
    neural=pd.read_csv(ROOT/'experiments/neural_followup/results/oof_predictions.csv')
    for name,block in neural.groupby('model',sort=False):
        for cap in ['5pct','2_5pct']:
            add(name,'experiments/neural_followup',f'nested inner {cap} model-only allowance',block,
                'probability',f'prediction_{cap}')
    return pd.DataFrame(rows)
