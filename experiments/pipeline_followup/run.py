"""Develop gate-aware training procedures without changing the live application."""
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

from experiments.pipeline_followup.models import CANDIDATES, fit_candidate
from experiments.income_loan_followup.run import gate_flags, stress_records
from src.core.config import ID_COL, PROTECTED, ROOT, TARGET
from src.core.preprocessing import select_model_inputs
from src.model.final_model import check_constraint, input_names
from src.model.train_final_model import counts
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget, wilson_interval
from src.studies.tune_logistic_policy import validate_training_path

DIRECTORY = ROOT/'experiments/pipeline_followup'
REGIMES = {'passer_1pct': .01, 'passer_0_5pct': .005}
PROCEDURES = (*CANDIDATES, 'rule_alone')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def row_digest(indices):
    return sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def metric_row(y, p, flags, gate):
    y, p, flags, gate = np.asarray(y), np.asarray(p), np.asarray(flags, bool), np.asarray(gate, bool)
    result = counts(y, flags)
    result['accuracy'] = (result['tp']+result['tn'])/len(y)
    result['fpr_lower'], result['fpr_upper'] = wilson_interval(result['fp'], result['non_defaults'])
    result['fnr_lower'], result['fnr_upper'] = wilson_interval(result['fn'], result['defaults'])
    result['small_class'] = result['defaults'] < 50 or result['non_defaults'] < 50
    keep = ~gate
    yr, pr, fr = y[keep], p[keep], flags[keep]
    assert np.isfinite(pr).all() and np.isnan(p[gate]).all()
    risk = counts(yr, fr)
    for name, value in risk.items():
        result[f'risk_{name}'] = value
    result['risk_average_precision'] = float(average_precision_score(yr, pr)) if np.any(yr == 1) else None
    result['risk_roc_auc'] = float(roc_auc_score(yr, pr)) if set(yr) == {0, 1} else None
    result['risk_brier_score'] = float(brier_score_loss(yr, pr)) if len(yr) else None
    return result


def choose_cutoffs(probability, labels):
    assert np.isfinite(probability).all()
    result = {}
    for regime, rate in REGIMES.items():
        n = int(np.sum(np.asarray(labels) == 0))
        budget = int(np.floor(rate*n))
        cutoff = float(cutoff_for_budget(np.asarray(probability), np.asarray(labels), budget))
        fp = int(np.sum((np.asarray(probability) >= cutoff) & (np.asarray(labels) == 0)))
        assert fp <= budget
        result[regime] = dict(cutoff=cutoff, inner_non_defaults=n, inner_fp_budget=budget, inner_fp=fp)
    return result


def fit_checked(name, X, y, context, events):
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pipeline, fitting, weights = fit_candidate(name, X, y)
    features = pipeline.named_steps['preprocessing'].named_steps['features']
    numeric = pipeline.named_steps['preprocessing'].named_steps['columns'].named_transformers_['numeric']
    expected = fitting.loc[fitting.has_savings_account.eq('Yes'), 'savings_balance_gbp'].median()
    assert np.isclose(features.savings_median_, expected)
    numeric_columns = next(selected for group, _, selected in prep_columns(pipeline) if group == 'numeric')
    address_median = float(numeric.named_steps['imputer'].statistics_[list(numeric_columns).index('years_at_current_address')])
    assert np.isclose(address_median, fitting.years_at_current_address.median())
    constraint = check_constraint(pipeline) if name.startswith('ebm') else None
    if constraint is not None:
        assert constraint['passed']
    events.append(dict(candidate=name, **context, parent_rows=len(X), fit_rows=len(fitting),
                       parent_index_sha256=row_digest(X.index), fit_index_sha256=row_digest(fitting.index),
                       savings_median=features.savings_median_, address_median=address_median,
                       input_count=len(input_names(pipeline)), weighted=weights is not None,
                       weight_sum=float(weights.sum()) if weights is not None else len(fitting),
                       weight_min=float(weights.min()) if weights is not None else 1.,
                       weight_max=float(weights.max()) if weights is not None else 1.,
                       ebm_constraint_passed=constraint['passed'] if constraint else None,
                       constrained_terms=len(constraint['monotone_terms']) if constraint else None,
                       seconds=time.monotonic()-start, warnings=' | '.join(str(w.message) for w in caught)))
    return pipeline


def prep_columns(pipeline):
    return pipeline.named_steps['preprocessing'].named_steps['columns'].transformers_


def main(train_path=ROOT/'data/processed/train.csv'):
    train_path = validate_training_path(train_path)
    output = DIRECTORY/'results'
    if output.exists():
        raise FileExistsError('Preserve existing experimental results; refit only in a separate project copy.')
    output.mkdir()
    assert tuple(json.loads((DIRECTORY/'protocol.json').read_text())['candidates']) == CANDIDATES
    source = [*DIRECTORY.glob('*.py'), ROOT/'src/core/preprocessing.py', ROOT/'src/model/final_model.py',
              ROOT/'src/model/application_policy.py', ROOT/'src/model/train_final_model.py',
              ROOT/'src/studies/review_validation.py', ROOT/'experiments/income_loan_followup/models.py']
    protected = [*(ROOT/'models').rglob('*'), *(ROOT/'reports/14_final_model').rglob('*'),
                 Path(train_path), ROOT/'data/raw/creditsense_data_dictionary.csv']
    receipt = dict(started_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                   protocol_sha256=digest(DIRECTORY/'protocol.json'),
                   source_sha256={str(p.relative_to(ROOT)): digest(p) for p in source},
                   protected_sha256={str(p.relative_to(ROOT)): digest(p) for p in protected if p.is_file()},
                   reserved_test_used=False)
    (output/'run_started.json').write_text(json.dumps(receipt, indent=2)+'\n')
    start = time.monotonic()
    allowed = {Path(train_path).resolve(), (ROOT/'experiments/income_loan_followup/results/oof_predictions.csv').resolve()}
    original_read, reads = pd.read_csv, []
    def guarded_read(path, *args, **kwargs):
        real = Path(path).resolve()
        if real not in allowed:
            raise AssertionError('CSV outside the declared development-only allowlist.')
        reads.append(str(real.relative_to(ROOT)))
        return original_read(path, *args, **kwargs)
    pd.read_csv = guarded_read
    try:
        data = pd.read_csv(train_path)
        assert len(data) == 4800 and data[ID_COL].is_unique and set(data[TARGET]) == {0, 1}
        X, y, gate = select_model_inputs(data), data[TARGET].astype(int), gate_flags(data)
        reference = pd.read_csv(ROOT/'experiments/income_loan_followup/results/oof_predictions.csv', float_precision='round_trip')
        events, outer_blocks, inner_blocks, threshold_rows, folds, stress_rows = [], [], [], [], [], []
        stress = stress_records(); stress_X = select_model_inputs(stress); stress_gate = gate_flags(stress)
        for fold, (training, checking) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
            print(f'Outer fold {fold}/5: {len(training)} parent fitting rows; {len(checking)} held out', flush=True)
            aX, ay, ag = X.iloc[training], y.iloc[training], gate[training]
            inner_scores = {name: np.full(len(training), np.nan) for name in PROCEDURES}
            inner_fold_ids = np.zeros(len(training), dtype=int)
            for inner_fold, (fitting, validating) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42+fold).split(aX, ay), 1):
                assert not set(aX.iloc[fitting].index) & set(X.iloc[checking].index)
                inner_fold_ids[validating] = inner_fold
                scoring = validating[~ag[validating]]
                for name in CANDIDATES:
                    pipeline = fit_checked(name, aX.iloc[fitting], ay.iloc[fitting],
                                           dict(stage='inner', fold=fold, inner_fold=inner_fold), events)
                    inner_scores[name][scoring] = pipeline.predict_proba(aX.iloc[scoring])[:, 1]
                fitting_passers = ~ag[fitting]
                inner_scores['rule_alone'][scoring] = float(ay.iloc[fitting].to_numpy()[fitting_passers].mean())
            inner = data.iloc[training][[ID_COL, TARGET]].copy()
            inner['outer_fold'], inner['inner_fold'], inner['gate_decline'] = fold, inner_fold_ids, ag
            inner['riskstage_scored'] = ~ag
            for name in PROCEDURES:
                assert np.isfinite(inner_scores[name][~ag]).all() and np.isnan(inner_scores[name][ag]).all()
                inner[f'{name}_probability'] = inner_scores[name]
            inner_blocks.append(inner)
            scoring = checking[~gate[checking]]
            stress_scoring = np.flatnonzero(~stress_gate)
            for name in PROCEDURES:
                choice = choose_cutoffs(inner_scores[name][~ag], ay.to_numpy()[~ag])
                if name == 'rule_alone':
                    for value in choice.values(): value.update(cutoff=float('inf'), inner_fp=0)
                    probability = np.full(len(checking), np.nan)
                    probability[~gate[checking]] = float(ay.to_numpy()[~ag].mean())
                    stress_probability = np.full(len(stress), np.nan)
                    stress_probability[~stress_gate] = float(ay.to_numpy()[~ag].mean())
                else:
                    pipeline = fit_checked(name, aX, ay, dict(stage='outer', fold=fold, inner_fold=0), events)
                    probability = np.full(len(checking), np.nan)
                    probability[~gate[checking]] = pipeline.predict_proba(X.iloc[scoring])[:, 1]
                    stress_probability = np.full(len(stress), np.nan)
                    stress_probability[~stress_gate] = pipeline.predict_proba(stress_X.iloc[stress_scoring])[:, 1]
                block = data.iloc[checking][[ID_COL, TARGET, *PROTECTED]].copy()
                block['candidate'], block['fold'] = name, fold
                block['gate_decline'], block['riskstage_scored'], block['probability'] = gate[checking], ~gate[checking], probability
                for regime, chosen in choice.items():
                    cutoff = chosen['cutoff']; raw = probability >= cutoff; combined = raw | gate[checking]
                    threshold_rows.append(dict(candidate=name, fold=fold, regime=regime, **chosen))
                    block[f'{regime}_cutoff'], block[f'{regime}_risk_flag'], block[f'{regime}_combined_flag'] = cutoff, raw.astype(int), combined.astype(int)
                    folds.append(dict(candidate=name, fold=fold, regime=regime,
                                      **metric_row(y.iloc[checking], probability, combined, gate[checking])))
                    for i, row in stress.iterrows():
                        raw_flag = bool(stress_probability[i] >= cutoff)
                        combined_flag = raw_flag or bool(stress_gate[i])
                        assert combined_flag or not stress_gate[i]
                        stress_rows.append(dict(candidate=name, fold=fold, regime=regime, case=row['case'],
                                                gate_decline=bool(stress_gate[i]), riskstage_scored=not bool(stress_gate[i]),
                                                probability=stress_probability[i], cutoff=cutoff,
                                                risk_flag=raw_flag, application_decline=combined_flag))
                outer_blocks.append(block)
            print(f'  {len(events)} base fits complete; {time.monotonic()-start:.1f}s elapsed', flush=True)
        predictions = pd.concat(outer_blocks, ignore_index=True); fold_table = pd.DataFrame(folds)
        summary, groups = [], []
        for name, block in predictions.groupby('candidate', sort=False):
            for regime in REGIMES:
                flags = block[f'{regime}_combined_flag'].astype(bool).to_numpy()
                row = dict(candidate=name, regime=regime, **metric_row(block[TARGET], block.probability, flags, block.gate_decline))
                current = fold_table.loc[fold_table.candidate.eq(name) & fold_table.regime.eq(regime)].set_index('fold')
                control = fold_table.loc[fold_table.candidate.eq('ebm_all') & fold_table.regime.eq(regime)].set_index('fold')
                for key in ['tp', 'fp', 'recall', 'false_positive_rate', 'risk_average_precision', 'risk_brier_score']:
                    row[f'{key}_fold_mean'], row[f'{key}_fold_std'] = float(current[key].mean()), float(current[key].std(ddof=1))
                    delta = current[key]-control[key]
                    row[f'{key}_paired_delta_mean'], row[f'{key}_paired_delta_std'] = float(delta.mean()), float(delta.std(ddof=1))
                summary.append(row)
                for attribute in PROTECTED:
                    values = audit_groups(block, attribute).astype(str)
                    for group in sorted(values.unique()):
                        keep = values.eq(group).to_numpy()
                        groups.append(dict(candidate=name, regime=regime, attribute=attribute, group=group,
                                           **metric_row(block.loc[keep, TARGET], block.loc[keep, 'probability'], flags[keep], block.loc[keep, 'gate_decline'])))
        for frame, filename in [(predictions, 'oof_predictions.csv'), (pd.concat(inner_blocks), 'inner_oof_predictions.csv'),
                                (fold_table, 'fold_metrics.csv'), (pd.DataFrame(summary), 'summary.csv'),
                                (pd.DataFrame(groups), 'group_metrics.csv'), (pd.DataFrame(events), 'fit_events.csv'),
                                (pd.DataFrame(threshold_rows), 'inner_thresholds.csv'), (pd.DataFrame(stress_rows), 'stress_results.csv')]:
            frame.to_csv(output/filename, index=False, float_format='%.17g')
        reproduction = {}
        for name, old_name in [('ebm_all', 'ebm_current'), ('logistic_all', 'logistic_current')]:
            block = predictions.loc[predictions.candidate.eq(name)].set_index(ID_COL)
            previous = reference.loc[reference.candidate.eq(old_name)].set_index(ID_COL).loc[block.index]
            keep = block.riskstage_scored.to_numpy()
            reproduction[name] = float(np.max(np.abs(block.probability.to_numpy()[keep]-previous.probability.to_numpy()[keep])))
            assert reproduction[name] < 1e-10
            for regime in REGIMES: assert block[f'{regime}_combined_flag'].eq(previous[f'{regime}_combined_flag']).all()
        assert len(events) == 180
        assert all(digest(ROOT/path) == value for path, value in receipt['protected_sha256'].items())
        metadata = dict(completed_utc=pd.Timestamp.now(tz='UTC').isoformat(), seconds=time.monotonic()-start,
                        base_fits=len(events), procedures=len(PROCEDURES), csv_reads=reads,
                        control_reproduction=reproduction, probabilities_scope='repayment-rule passers only; no all-population probability metrics',
                        live_app_changed=False, reserved_test_used=False,
                        package_versions={name: version(name) for name in ['scikit-learn', 'interpret-core', 'numpy', 'pandas']})
        (output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print(pd.DataFrame(summary).loc[lambda d: d.regime.eq('passer_1pct'),
              ['candidate', 'tp', 'fp', 'risk_tp', 'risk_fp', 'risk_average_precision', 'risk_brier_score']].to_string(index=False), flush=True)
        print('Completed development study; no saved predictor or app was replaced.', flush=True)
    finally:
        pd.read_csv = original_read


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
