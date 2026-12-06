"""Separate development comparison; the live predictor and reserved evaluation are immutable."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from experiments.income_loan_followup.models import BASE_SERIES, describe_series, fit_candidate
from src.core.config import ROOT, PROCESSED_DIR, ID_COL, TARGET, PROTECTED
from src.core.preprocessing import INPUT_COLUMNS, select_model_inputs
from src.model.application_policy import cash_flow_lower_bound
# The app replaced this broad 27 November rule on 6 December (Entry 57); I keep using it here so these results reproduce.
from src.model.assess_final import FINAL_EXAMPLES
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget, wilson_interval
from src.studies.tune_logistic_policy import validate_training_path

DIRECTORY=ROOT/'experiments/income_loan_followup'
REGIMES={'model_5pct':(False,.05),'passer_1pct':(True,.01),'passer_0_5pct':(True,.005)}
EBMS=('ebm_current','ebm_cashflow','ebm_regularised_cashflow')
MLPS=tuple(f'mlp_cashflow_{seed}' for seed in [42,43,44])
SERIES=(*BASE_SERIES,'mlp_seed_ensemble','ebm_inner_selected','majority_approve_all')

def hash_file(path):return sha256(Path(path).read_bytes()).hexdigest()
def hash_rows(frame):return sha256(np.asarray(frame.index,dtype='<i8').tobytes()).hexdigest()
def gate_flags(data):
    return np.array([not cash_flow_lower_bound(row)['passes_lower_bound']
                     for row in data.to_dict('records')],dtype=bool)

def metrics(y,p,flags):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);flags=np.asarray(flags,dtype=bool)
    tp=int((flags&(y==1)).sum());fp=int((flags&(y==0)).sum())
    defaults=int((y==1).sum());nondefaults=int((y==0).sum());n=len(y)
    lo,hi=wilson_interval(fp,nondefaults) if nondefaults else (None,None)
    return dict(applicants=n,defaults=defaults,non_defaults=nondefaults,tp=tp,fp=fp,fn=defaults-tp,tn=nondefaults-fp,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/defaults if defaults else None,
                false_positive_rate=fp/nondefaults if nondefaults else None,
                accuracy=(tp+nondefaults-fp)/n if n else None,
                default_rate=defaults/n if n else None,decline_rate=(tp+fp)/n if n else None,
                false_negative_rate=(defaults-tp)/defaults if defaults else None,
                average_precision=float(average_precision_score(y,p)) if defaults else None,
                roc_auc=float(roc_auc_score(y,p)) if defaults and nondefaults else None,
                brier_score=float(brier_score_loss(y,p)) if n else None,
                fpr_lower=lo,fpr_upper=hi,small_class=defaults<50 or nondefaults<50)

def choose_cutoffs(probabilities,labels,gate):
    labels=np.asarray(labels,dtype=int);gate=np.asarray(gate,dtype=bool)
    chosen={}
    for regime,(conditional,rate) in REGIMES.items():
        keep=~gate if conditional else np.ones(len(labels),dtype=bool)
        negatives=int((labels[keep]==0).sum())
        if not negatives:raise ValueError('Threshold selection needs non-default records in its fitting population.')
        budget=int(np.floor(rate*negatives))
        cutoff=cutoff_for_budget(np.asarray(probabilities)[keep],labels[keep],budget)
        flags=np.asarray(probabilities)>=cutoff
        actual=int((flags&keep&(labels==0)).sum())
        assert actual<=budget
        chosen[regime]=dict(cutoff=float(cutoff),budget=budget,selection_non_defaults=negatives,
                            selection_population='repayment_rule_passers' if conditional else 'all_development',
                            **{f'inner_{key}':value for key,value in metrics(labels[keep],np.asarray(probabilities)[keep],flags[keep]).items()})
    return chosen

def ebm_selection(inner,labels,gate):
    scored=[]
    for name in EBMS:
        choice=choose_cutoffs(inner[name],labels,gate)['passer_1pct']
        scored.append((-choice['inner_tp'],choice['inner_fp'],-choice['inner_average_precision'],EBMS.index(name),name))
    return min(scored)[-1]

def stress_records():
    base=dict(FINAL_EXAMPLES['Approved example'],num_dependents=0,months_in_current_job=120,
              annual_income_gbp=13000,monthly_expenses_gbp=500,existing_debt_gbp=0,num_existing_credit_lines=1,
              num_late_payments_24m=0,savings_balance_gbp=1000,loan_amount_gbp=1000000,
              previous_application_declined='No',employment_status='Permanent',credit_history='All paid on time',
              checking_account_status='500 GBP or more')
    records=[]
    for term in [12,24,36,48,60,72]:
        records.append(dict(case=f'13k_million_{term}m',kind='million_regression',**{**base,'loan_term_months':term}))
    records.extend([dict(case='exact_equality',kind='boundary',**{**base,'annual_income_gbp':6502,'monthly_expenses_gbp':200,'loan_amount_gbp':4102,'loan_term_months':12}),
                    dict(case='one_pound_more_income',kind='boundary',**{**base,'annual_income_gbp':6503,'monthly_expenses_gbp':200,'loan_amount_gbp':4102,'loan_term_months':12}),
                    dict(case='expenses_exhaust_income',kind='boundary',**{**base,'monthly_expenses_gbp':1200,'loan_amount_gbp':800,'loan_term_months':72})])
    for income in [13000,52000]:
        for amount in [800,3000,10000,45000,100000,1000000]:
            records.append(dict(case=f'loan_sweep_income{income}_amount{amount}',kind=f'loan_sweep_{income}',
                                **{**base,'annual_income_gbp':income,'loan_amount_gbp':amount,'loan_term_months':12}))
    return pd.DataFrame(records)

def fit_checked(name,X,y,context,events):
    start=time.monotonic()
    assert list(X.columns)==INPUT_COLUMNS and not set(PROTECTED+[ID_COL,TARGET])&set(X.columns)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fitted=fit_candidate(name,X,y)
    feature=fitted.named_steps['preprocessing'].named_steps['features']
    balances=pd.to_numeric(X.loc[X.has_savings_account.eq('Yes'),'savings_balance_gbp']).dropna()
    assert np.isclose(feature.savings_median_,float(balances.median()))
    assert fitted.named_steps['model'].classes_.tolist()==[0,1]
    events.append(dict(**context,candidate=name,fit_rows=len(X),fit_index_sha256=hash_rows(X),
                       features=len(fitted.named_steps['preprocessing'].get_feature_names_out()),
                       seconds=time.monotonic()-start,warnings=' | '.join(str(w.message) for w in caught)))
    return fitted

def assemble_summary(predictions,fold_metrics):
    rows=[];groups=[]
    for name,block in predictions.groupby('candidate',sort=False):
        y=block[TARGET].to_numpy();p=block.probability.to_numpy();gate=block.gate_decline.to_numpy(dtype=bool)
        for regime in REGIMES:
            model=block[f'{regime}_model_flag'].to_numpy(dtype=bool)
            for policy,flags in [('model_only',model),('combined_application',model|gate)]:
                row=dict(candidate=name,regime=regime,policy=policy,**metrics(y,p,flags))
                passer=metrics(y[~gate],p[~gate],model[~gate])
                row.update(passer_tp=passer['tp'],passer_fp=passer['fp'],passer_recall=passer['recall'],
                           passer_fpr=passer['false_positive_rate'],passer_average_precision=passer['average_precision'])
                folds=fold_metrics.loc[fold_metrics.candidate.eq(name)&fold_metrics.regime.eq(regime)&fold_metrics.policy.eq(policy)]
                baseline=fold_metrics.loc[fold_metrics.candidate.eq('ebm_current')&fold_metrics.regime.eq(regime)&fold_metrics.policy.eq(policy)].set_index('fold')
                for key in ['tp','fp','recall','false_positive_rate','average_precision','brier_score']:
                    row[f'{key}_fold_mean']=float(folds[key].mean());row[f'{key}_fold_std']=float(folds[key].std(ddof=1))
                    delta=folds.set_index('fold')[key]-baseline[key]
                    row[f'{key}_paired_delta_mean']=float(delta.mean());row[f'{key}_paired_delta_std']=float(delta.std(ddof=1))
                rows.append(row)
                for attribute in PROTECTED:
                    values=audit_groups(block,attribute).astype(str)
                    for group in sorted(values.unique()):
                        keep=values.eq(group).to_numpy()
                        groups.append(dict(candidate=name,regime=regime,policy=policy,attribute=attribute,group=group,
                                           **metrics(y[keep],p[keep],flags[keep])))
    return pd.DataFrame(rows),pd.DataFrame(groups)

def main(train_path=PROCESSED_DIR/'train.csv',results_dir=DIRECTORY/'results'):
    validate_training_path(train_path)
    train_path=Path(train_path).resolve();results_dir=Path(results_dir)
    if results_dir.exists():raise FileExistsError('Use a new output directory; preserve previous experimental results.')
    results_dir.mkdir(parents=True)
    start=time.monotonic()
    protocol=json.loads((DIRECTORY/'protocol.json').read_text())
    assert tuple(protocol['candidates'])==BASE_SERIES
    preservation={str(p.relative_to(ROOT)):hash_file(p) for folder in ['models','data','reports/14_final_model','reports/22_feedback']
                  for p in (ROOT/folder).rglob('*') if p.is_file()}
    source_hashes={str(p.relative_to(ROOT)):hash_file(p) for p in DIRECTORY.glob('*.py')}
    receipt=dict(started_utc=pd.Timestamp.now(tz='UTC').isoformat(),protocol_sha256=hash_file(DIRECTORY/'protocol.json'),
                 source_hashes=source_hashes,live_files_sha256=preservation,test_set_used=False)
    (results_dir/'run_started.json').write_text(json.dumps(receipt,indent=2)+'\n')
    csv_reads=[];original_read=pd.read_csv
    allowed={train_path,(ROOT/'reports/14_final_model/final_model_oof_predictions.csv').resolve(),
             (ROOT/'reports/02_model_comparison/comparison_oof_predictions.csv').resolve(),
             (ROOT/'experiments/affordability_monotone/results/oof_predictions.csv').resolve(),
             (ROOT/'experiments/neural_followup/results/oof_predictions.csv').resolve()}
    def guarded_read(path,*args,**kwargs):
        real=Path(path).resolve()
        if real not in allowed:raise AssertionError(f'Dataset read outside declared development allowlist: {real.name}')
        csv_reads.append(str(real.relative_to(ROOT)));return original_read(path,*args,**kwargs)
    pd.read_csv=guarded_read
    try:
        data=pd.read_csv(train_path)
        if data[ID_COL].duplicated().any() or set(data[TARGET].unique())!={0,1}:raise ValueError('Development IDs and binary labels must be valid.')
        X=select_model_inputs(data);y=data[TARGET].astype(int);gate=gate_flags(data)
        saved=pd.read_csv(ROOT/'reports/14_final_model/final_model_oof_predictions.csv').set_index(ID_COL)
        assert set(data[ID_COL])==set(saved.index)
        splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
        predictions=[];fold_rows=[];inner_rows=[];events=[];selection=[];stress_rows=[]
        stress=stress_records();stress_X=select_model_inputs(stress);stress_gate=gate_flags(stress)
        for fold,(train,validation) in enumerate(splits,1):
            print(f'Outer fold {fold}/5: {len(train)} fitting rows, {len(validation)} held out',flush=True)
            assert np.intersect1d(train,validation).size==0
            assert (saved.loc[data.iloc[validation][ID_COL],'fold'].to_numpy()==fold).all()
            aX,ay=X.iloc[train],y.iloc[train];ag=gate[train]
            inner={name:np.full(len(train),np.nan) for name in BASE_SERIES}
            for inner_fold,(fitting,checking) in enumerate(StratifiedKFold(3,shuffle=True,random_state=42+fold).split(aX,ay),1):
                assert not np.intersect1d(aX.iloc[fitting].index,X.iloc[validation].index).size
                print(f'  Inner fold {inner_fold}/3: {len(BASE_SERIES)} fixed candidates',flush=True)
                for name in BASE_SERIES:
                    model=fit_checked(name,aX.iloc[fitting],ay.iloc[fitting],dict(stage='inner',fold=fold,inner_fold=inner_fold),events)
                    inner[name][checking]=model.predict_proba(aX.iloc[checking])[:,1]
            assert all(np.isfinite(values).all() for values in inner.values())
            inner['mlp_seed_ensemble']=np.mean([inner[name] for name in MLPS],axis=0)
            picked=ebm_selection(inner,ay,ag);inner['ebm_inner_selected']=inner[picked]
            inner['majority_approve_all']=np.full(len(ay),float(ay.mean()))
            selection.append(dict(fold=fold,selected_ebm=picked,selection_regime='passer_1pct'))
            choices={name:choose_cutoffs(inner[name],ay,ag) for name in SERIES}
            for details in choices['majority_approve_all'].values():details['cutoff']=float('inf')
            for name in SERIES:
                for regime,details in choices[name].items():inner_rows.append(dict(fold=fold,candidate=name,regime=regime,**details))
            outer={};stress_prob={}
            for name in BASE_SERIES:
                model=fit_checked(name,aX,ay,dict(stage='outer',fold=fold,inner_fold=0),events)
                outer[name]=model.predict_proba(X.iloc[validation])[:,1]
                stress_prob[name]=model.predict_proba(stress_X)[:,1]
            outer['mlp_seed_ensemble']=np.mean([outer[name] for name in MLPS],axis=0)
            stress_prob['mlp_seed_ensemble']=np.mean([stress_prob[name] for name in MLPS],axis=0)
            outer['ebm_inner_selected']=outer[picked];stress_prob['ebm_inner_selected']=stress_prob[picked]
            outer['majority_approve_all']=np.full(len(validation),float(ay.mean()))
            stress_prob['majority_approve_all']=np.full(len(stress),float(ay.mean()))
            for name in SERIES:
                block=data.iloc[validation][[ID_COL,*PROTECTED,TARGET]].copy()
                block['fold']=fold;block['candidate']=name;block['probability']=outer[name];block['gate_decline']=gate[validation]
                for regime in REGIMES:
                    threshold=choices[name][regime]['cutoff'];flags=outer[name]>=threshold
                    block[f'{regime}_cutoff']=threshold;block[f'{regime}_model_flag']=flags.astype(int)
                    block[f'{regime}_combined_flag']=(flags|gate[validation]).astype(int)
                    for policy,decisions in [('model_only',flags),('combined_application',flags|gate[validation])]:
                        fold_rows.append(dict(fold=fold,candidate=name,regime=regime,policy=policy,
                                              **metrics(y.iloc[validation],outer[name],decisions)))
                    for idx,row in stress.iterrows():
                        raw_flag=bool(stress_prob[name][idx]>=threshold);combined=raw_flag or bool(stress_gate[idx])
                        assert not (stress_gate[idx] and not combined)
                        stress_rows.append(dict(fold=fold,candidate=name,regime=regime,case=row['case'],kind=row['kind'],
                                                annual_income_gbp=row.annual_income_gbp,loan_amount_gbp=row.loan_amount_gbp,
                                                loan_term_months=row.loan_term_months,probability=stress_prob[name][idx],
                                                cutoff=threshold,model_decline=raw_flag,gate_decline=bool(stress_gate[idx]),
                                                application_decline=combined))
                predictions.append(block)
            pd.DataFrame(events).to_csv(results_dir/'fit_events.csv',index=False)
            pd.concat(predictions,ignore_index=True).to_csv(results_dir/'oof_predictions.csv',index=False,float_format='%.17g')
            print(f'  Fold {fold} complete; inner-selected EBM: {picked}; elapsed {time.monotonic()-start:.1f}s',flush=True)
        predictions=pd.concat(predictions,ignore_index=True);folds=pd.DataFrame(fold_rows)
        summary,groups=assemble_summary(predictions,folds)
        for frame,name in [(summary,'summary.csv'),(groups,'group_metrics.csv'),(folds,'fold_metrics.csv'),
                           (pd.DataFrame(inner_rows),'inner_thresholds.csv'),(pd.DataFrame(selection),'selection.csv'),
                           (pd.DataFrame(stress_rows),'stress_results.csv')]:
            frame.to_csv(results_dir/name,index=False,float_format='%.17g')
        from experiments.income_loan_followup.history import review_history
        historical=review_history(data,metric_function=metrics)
        historical.to_csv(results_dir/'historical_comparison.csv',index=False,float_format='%.17g')
        assert all(hash_file(ROOT/path)==digest for path,digest in preservation.items())
        current=predictions.loc[predictions.candidate.eq('ebm_current')].set_index(ID_COL)
        reproduction=float(np.max(np.abs(current.probability-saved.probability)))
        assert reproduction<1e-10,'Current EBM outer predictions must reproduce the earlier study.'
        assert len(events)==len(BASE_SERIES)*5*4
        metadata=dict(completed_utc=pd.Timestamp.now(tz='UTC').isoformat(),elapsed_seconds=time.monotonic()-start,
                      train_rows=len(data),defaults=int(y.sum()),non_defaults=int((y==0).sum()),
                      gate_only={key:value for key,value in metrics(y,gate.astype(float),gate).items() if key not in ['average_precision','roc_auc','brier_score']},gate_passer_defaults=int((~gate&(y.to_numpy()==1)).sum()),
                      gate_passer_non_defaults=int((~gate&(y.to_numpy()==0)).sum()),
                      csv_reads=csv_reads,base_fits=len(events),base_candidates=len(BASE_SERIES),procedures=len(SERIES),
                      baseline_probability_max_error=reproduction,predictor_files_unchanged=True,
                      reserved_test_used=False,live_app_changed=False,
                      package_versions={name:version(name) for name in ['scikit-learn','interpret-core','numpy','pandas']},
                      benchmark_candidates={name:describe_series(name) for name in BASE_SERIES},
                      sources={'histogram_boosting':'https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html',
                               'ebm':'https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html'})
        (results_dir/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
        print(summary.loc[(summary.policy=='combined_application')&(summary.regime=='passer_1pct'),['candidate','tp','fp','recall','false_positive_rate','average_precision']].to_string(index=False),flush=True)
        print(f'Complete: {len(events)} development fits in {time.monotonic()-start:.1f}s. Live artifacts unchanged.',flush=True)
    finally:pd.read_csv=original_read

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-file',type=Path,default=PROCESSED_DIR/'train.csv')
    parser.add_argument('--results-dir',type=Path,default=DIRECTORY/'results')
    args=parser.parse_args()
    with threadpool_limits(limits=1):main(args.train_file,args.results_dir)
