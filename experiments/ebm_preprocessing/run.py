"""Compare fixed EBM preprocessing variants using development data only."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from experiments.ebm_preprocessing.models import VARIANTS, fit_variant
from experiments.income_loan_followup.run import REGIMES, choose_cutoffs, gate_flags, metrics, stress_records
from src.core.config import ID_COL, PROTECTED, ROOT, TARGET
from src.core.preprocessing import select_model_inputs
from src.model.final_model import check_constraint, input_names
from src.studies.review_threshold_options import audit_groups
from src.studies.tune_logistic_policy import validate_training_path

DIRECTORY = ROOT / 'experiments/ebm_preprocessing'


def hash_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def hash_rows(indices):
    return sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def fit_checked(variant, X, y, context, events):
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fitted = fit_variant(variant, X, y)
    assert check_constraint(fitted)['passed']
    prep = fitted.named_steps['preprocessing']
    features = prep.named_steps['features']
    assert np.isclose(features.savings_median_, X.loc[X.has_savings_account.eq('Yes'), 'savings_balance_gbp'].median())
    numeric = prep.named_steps['columns'].named_transformers_['numeric']
    names = input_names(fitted)
    if variant == 'native_missing':
        assert numeric.named_steps['imputer'] == 'passthrough'
        address_median = None
    else:
        assert np.isclose(numeric.named_steps['imputer'].statistics_[4], X.years_at_current_address.median())
        address_median = float(numeric.named_steps['imputer'].statistics_[4])
    events.append(dict(**context, variant=variant, fit_rows=len(X), fit_index_sha256=hash_rows(X.index),
                       savings_median=features.savings_median_, address_median=address_median,
                       medians_used=variant != 'native_missing', transformed_inputs=len(names),
                       single_input_terms=True, direction_constraints_passed=True,
                       seconds=time.monotonic()-start, warnings=' | '.join(str(w.message) for w in caught)))
    return fitted


def summarize(predictions, folds):
    rows, groups = [], []
    for name, block in predictions.groupby('candidate', sort=False):
        y = block[TARGET].to_numpy()
        p = block.probability.to_numpy()
        gate = block.gate_decline.to_numpy(dtype=bool)
        for regime in REGIMES:
            raw = block[f'{regime}_model_flag'].to_numpy(dtype=bool)
            for policy, flags in [('model_only', raw), ('combined_application', raw | gate)]:
                result = dict(candidate=name, regime=regime, policy=policy, **metrics(y, p, flags))
                baseline = folds.loc[folds.candidate.eq('baseline') & folds.regime.eq(regime)
                                     & folds.policy.eq(policy)].set_index('fold')
                current = folds.loc[folds.candidate.eq(name) & folds.regime.eq(regime)
                                    & folds.policy.eq(policy)].set_index('fold')
                for key in ['tp', 'fp', 'recall', 'false_positive_rate', 'average_precision', 'brier_score']:
                    result[f'{key}_fold_mean'] = float(current[key].mean())
                    result[f'{key}_fold_std'] = float(current[key].std(ddof=1))
                    delta = current[key] - baseline[key]
                    result[f'{key}_paired_delta_mean'] = float(delta.mean())
                    result[f'{key}_paired_delta_std'] = float(delta.std(ddof=1))
                rows.append(result)
                for attribute in PROTECTED:
                    values = audit_groups(block, attribute).astype(str)
                    for group in sorted(values.unique()):
                        keep = values.eq(group).to_numpy()
                        groups.append(dict(candidate=name, regime=regime, policy=policy,
                                           attribute=attribute, group=group,
                                           **metrics(y[keep], p[keep], flags[keep])))
    return pd.DataFrame(rows), pd.DataFrame(groups)


def main(train_path=ROOT/'data/processed/train.csv'):
    train_path = validate_training_path(train_path)
    results = DIRECTORY / 'results'
    if results.exists():
        raise FileExistsError('Preserve the recorded results; rerun from a separate project copy.')
    results.mkdir()
    protocol_path = DIRECTORY / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    assert tuple(protocol['variants']) == VARIANTS
    start = time.monotonic()
    source_files = [*DIRECTORY.glob('*.py'), ROOT/'src/core/preprocessing.py',
                    ROOT/'src/model/final_model.py', ROOT/'src/model/application_policy.py',
                    ROOT/'src/studies/compare_ordinal_encoding.py', ROOT/'src/studies/review_validation.py',
                    ROOT/'experiments/income_loan_followup/run.py']
    preservation = {str(p.relative_to(ROOT)): hash_file(p) for folder in ['models', 'reports/14_final_model']
                    for p in (ROOT/folder).rglob('*') if p.is_file()}
    for path in [Path(train_path), ROOT/'data/raw/creditsense_data_dictionary.csv']:
        preservation[str(path.relative_to(ROOT))] = hash_file(path)
    receipt = dict(started_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                   protocol_sha256=hash_file(protocol_path),
                   source_sha256={str(p.relative_to(ROOT)): hash_file(p) for p in source_files},
                   protected_sha256=preservation, reserved_test_used=False)
    (results/'run_started.json').write_text(json.dumps(receipt, indent=2)+'\n')
    allowed = {Path(train_path).resolve(),
               (ROOT/'experiments/income_loan_followup/results/oof_predictions.csv').resolve(),
               (ROOT/'reports/14_final_model/final_model_oof_predictions.csv').resolve()}
    reads = []
    original_read = pd.read_csv

    def guarded_read(path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved not in allowed:
            raise AssertionError(f'Input outside the declared development-only allowlist: {resolved.name}')
        reads.append(str(resolved.relative_to(ROOT)))
        return original_read(path, *args, **kwargs)

    pd.read_csv = guarded_read
    try:
        # Match the established comparison's parsing exactly for the control.
        data = pd.read_csv(train_path)
        assert len(data) == 4800 and data[ID_COL].is_unique
        X = select_model_inputs(data)
        y = data[TARGET].astype(int)
        gate = gate_flags(data)
        reference = pd.read_csv(ROOT/'experiments/income_loan_followup/results/oof_predictions.csv',
                                float_precision='round_trip')
        reference = reference.loc[reference.candidate.eq('ebm_current')].set_index(ID_COL)
        stress = stress_records()
        stress_X = select_model_inputs(stress)
        stress_gate = gate_flags(stress)
        events, blocks, fold_rows, inner_rows, threshold_rows, stress_rows = [], [], [], [], [], []
        for fold, (training, checking) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
            print(f'Outer fold {fold}/5: {len(training)} fitting rows; {len(checking)} held out', flush=True)
            aX, ay = X.iloc[training], y.iloc[training]
            ag = gate[training]
            scores = {name: np.full(len(training), np.nan) for name in VARIANTS}
            inner_fold_ids = np.zeros(len(training), dtype=int)
            for inner_fold, (fit_rows, check_rows) in enumerate(
                    StratifiedKFold(3, shuffle=True, random_state=42+fold).split(aX, ay), 1):
                assert not set(aX.iloc[fit_rows].index) & set(X.iloc[checking].index)
                inner_fold_ids[check_rows] = inner_fold
                for name in VARIANTS:
                    fitted = fit_checked(name, aX.iloc[fit_rows], ay.iloc[fit_rows],
                                         dict(stage='inner', fold=fold, inner_fold=inner_fold), events)
                    scores[name][check_rows] = fitted.predict_proba(aX.iloc[check_rows])[:, 1]
            inner_block = data.iloc[training][[ID_COL, TARGET]].copy()
            inner_block['outer_fold'] = fold
            inner_block['inner_fold'] = inner_fold_ids
            inner_block['gate_decline'] = ag
            for name in VARIANTS:
                assert np.isfinite(scores[name]).all()
                inner_block[f'{name}_probability'] = scores[name]
            inner_rows.append(inner_block)
            for name in VARIANTS:
                choices = choose_cutoffs(scores[name], ay, ag)
                for regime, choice in choices.items():
                    threshold_rows.append(dict(fold=fold, candidate=name, regime=regime, **choice))
                fitted = fit_checked(name, aX, ay, dict(stage='outer', fold=fold, inner_fold=0), events)
                probability = fitted.predict_proba(X.iloc[checking])[:, 1]
                assert np.isfinite(probability).all()
                stress_probability = fitted.predict_proba(stress_X)[:, 1]
                block = data.iloc[checking][[ID_COL, TARGET, *PROTECTED]].copy()
                block['fold'] = fold
                block['candidate'] = name
                block['probability'] = probability
                block['gate_decline'] = gate[checking]
                for regime, choice in choices.items():
                    cutoff = choice['cutoff']
                    raw = probability >= cutoff
                    block[f'{regime}_cutoff'] = cutoff
                    block[f'{regime}_model_flag'] = raw.astype(int)
                    block[f'{regime}_combined_flag'] = (raw | gate[checking]).astype(int)
                    for policy, flags in [('model_only', raw), ('combined_application', raw | gate[checking])]:
                        fold_rows.append(dict(candidate=name, regime=regime, policy=policy,
                                              fold=fold, **metrics(y.iloc[checking], probability, flags)))
                    for i, row in stress.iterrows():
                        model_decline = bool(stress_probability[i] >= cutoff)
                        combined = model_decline or bool(stress_gate[i])
                        assert combined or not stress_gate[i]
                        stress_rows.append(dict(candidate=name, regime=regime, fold=fold, case=row['case'],
                                                kind=row.kind, probability=stress_probability[i], cutoff=cutoff,
                                                gate_decline=bool(stress_gate[i]), model_decline=model_decline,
                                                application_decline=combined))
                blocks.append(block)
            print(f'  Completed: {len(events)} fits; {time.monotonic()-start:.1f}s elapsed', flush=True)
        predictions = pd.concat(blocks, ignore_index=True)
        folds = pd.DataFrame(fold_rows)
        summary, groups = summarize(predictions, folds)
        baseline = predictions.loc[predictions.candidate.eq('baseline')].set_index(ID_COL)
        reproduction = float(np.max(np.abs(baseline.probability-reference.probability)))
        assert reproduction < 1e-10
        assert baseline.fold.eq(reference.fold).all()
        for regime in REGIMES:
            assert baseline[f'{regime}_combined_flag'].eq(reference[f'{regime}_combined_flag']).all()
        for frame, filename in [(predictions, 'oof_predictions.csv'), (pd.concat(inner_rows), 'inner_oof_predictions.csv'),
                                (folds, 'fold_metrics.csv'), (summary, 'summary.csv'), (groups, 'group_metrics.csv'),
                                (pd.DataFrame(events), 'fit_events.csv'), (pd.DataFrame(threshold_rows), 'inner_thresholds.csv'),
                                (pd.DataFrame(stress_rows), 'stress_results.csv')]:
            frame.to_csv(results/filename, index=False, float_format='%.17g')
        assert all(hash_file(ROOT/name) == digest for name, digest in preservation.items())
        metadata = dict(completed_utc=pd.Timestamp.now(tz='UTC').isoformat(), elapsed_seconds=time.monotonic()-start,
                        rows=len(data), defaults=int(y.sum()), non_defaults=int(y.eq(0).sum()),
                        fits=len(events), variants=len(VARIANTS), csv_reads=reads,
                        baseline_max_probability_error=reproduction,
                        baseline_decisions_match_previous_study=True, live_app_changed=False,
                        reserved_test_used=False, source_hashes_recorded_before_fit=True,
                        package_versions={name: version(name) for name in ['scikit-learn', 'interpret-core', 'numpy', 'pandas']},
                        sources={'EBM': 'https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html',
                                 'imputation': 'https://scikit-learn.org/1.7/modules/impute.html'})
        (results/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print(summary.loc[summary.regime.eq('passer_1pct') & summary.policy.eq('combined_application'),
                          ['candidate', 'tp', 'fp', 'fn', 'average_precision', 'brier_score']].to_string(index=False), flush=True)
        print(f'Complete: {len(events)} development fits; app, model and cut-off unchanged.', flush=True)
    finally:
        pd.read_csv = original_read


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
