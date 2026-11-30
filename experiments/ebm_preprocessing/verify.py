"""Reconstruct saved preprocessing-study results without model fitting or reserved inputs.

This verifier deliberately does not import the experiment runner or its metric,
cut-off, policy or group helpers. It checks their saved outputs independently.
"""
from fractions import Fraction
from hashlib import sha256
import json
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROTECTED, ROOT, TARGET


DIRECTORY = ROOT / 'experiments/ebm_preprocessing'
VARIANTS = ('baseline', 'missing_flags', 'native_missing', 'native_categories',
            'native_categories_flags', 'ordinal_both')
FEATURE_COUNTS = dict(baseline=48, missing_flags=50, native_missing=48,
                      native_categories=23, native_categories_flags=25, ordinal_both=45)
REGIMES = {'model_5pct': (False, .05), 'passer_1pct': (True, .01),
           'passer_0_5pct': (True, .005)}
POLICIES = ('model_only', 'combined_application')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def row_digest(indices):
    return sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def gate_for_record(income, expenses, amount, term):
    """Exact decimal arithmetic, independent of the application's decision function."""
    return (Fraction(str(income)) / 12 - Fraction(str(expenses))
            - Fraction(str(amount)) / Fraction(str(term))) <= 0


def gate_for_frame(frame):
    return np.asarray([gate_for_record(r.annual_income_gbp, r.monthly_expenses_gbp,
                                     r.loan_amount_gbp, r.loan_term_months)
                       for r in frame.itertuples()], dtype=bool)


def metrics(labels, probabilities, flags):
    """Confusion counts and rates calculated independently of the runner."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    f = np.asarray(flags, dtype=bool)
    assert y.shape == p.shape == f.shape and y.ndim == 1
    positives = y == 1
    negatives = y == 0
    n, defaults, nondefaults = len(y), int(positives.sum()), int(negatives.sum())
    tp, fp = int(np.sum(f & positives)), int(np.sum(f & negatives))
    fn, tn = defaults - tp, nondefaults - fp
    z = NormalDist().inv_cdf(.975)
    if nondefaults:
        rate = fp / nondefaults
        denominator = 1 + z * z / nondefaults
        centre = (rate + z * z / (2 * nondefaults)) / denominator
        radius = z * sqrt(rate * (1 - rate) / nondefaults
                          + z * z / (4 * nondefaults * nondefaults)) / denominator
        lower, upper = max(0., centre - radius), min(1., centre + radius)
    else:
        lower, upper = None, None
    return dict(applicants=n, defaults=defaults, non_defaults=nondefaults,
                tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/defaults if defaults else None,
                false_positive_rate=fp/nondefaults if nondefaults else None,
                accuracy=(tp+tn)/n if n else None,
                default_rate=defaults/n if n else None,
                decline_rate=(tp+fp)/n if n else None,
                false_negative_rate=fn/defaults if defaults else None,
                average_precision=float(average_precision_score(y, p)) if defaults else None,
                roc_auc=float(roc_auc_score(y, p)) if defaults and nondefaults else None,
                brier_score=float(brier_score_loss(y, p)) if n else None,
                fpr_lower=lower, fpr_upper=upper,
                small_class=defaults < 50 or nondefaults < 50)


def check_values(saved, expected, prefix=''):
    for key, value in expected.items():
        actual = saved[prefix + key]
        if value is None:
            assert pd.isna(actual), (prefix+key, actual, value)
        elif isinstance(value, (int, bool)):
            assert actual == value, (prefix+key, actual, value)
        else:
            assert np.isclose(actual, value, rtol=1e-11, atol=1e-12), (prefix+key, actual, value)


def cutoff_from_grouped_scores(probabilities, labels, budget):
    """Count negatives at each distinct score; keep every tie together.

    Unlike the runner's excluded-negative order statistic, this computes the
    false flags at every distinct candidate score using grouped suffix sums.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    nondefaults = int(np.sum(y == 0))
    assert 0 <= budget <= nondefaults
    if budget == nondefaults:
        return 0.
    values, membership = np.unique(p, return_inverse=True)
    negative_counts = np.bincount(membership[y == 0], minlength=len(values))
    false_flags = np.cumsum(negative_counts[::-1])[::-1]
    valid_values = values[false_flags <= budget]
    return float(valid_values[0]) if len(valid_values) else float('inf')


def group_labels(frame, attribute):
    if attribute == 'age_years':
        return pd.cut(frame[attribute], [-np.inf, 25, 35, 45, 55, 65, np.inf], right=False,
                      labels=['Under 25', '25–34', '35–44', '45–54', '55–64', '65 and over']
                      ).astype(object).fillna('Missing').astype(str)
    return frame[attribute].astype(object).fillna('Missing').astype(str)


def stress_gates():
    cases = {}
    for term in (12, 24, 36, 48, 60, 72):
        cases[f'13k_million_{term}m'] = gate_for_record(13000, 500, 1000000, term)
    cases['exact_equality'] = gate_for_record(6502, 200, 4102, 12)
    cases['one_pound_more_income'] = gate_for_record(6503, 200, 4102, 12)
    cases['expenses_exhaust_income'] = gate_for_record(13000, 1200, 800, 72)
    for income in (13000, 52000):
        for amount in (800, 3000, 10000, 45000, 100000, 1000000):
            cases[f'loan_sweep_income{income}_amount{amount}'] = gate_for_record(income, 500, amount, 12)
    return cases


def main():
    results = DIRECTORY / 'results'
    receipt = json.loads((results / 'run_started.json').read_text())
    metadata = json.loads((results / 'metadata.json').read_text())
    protocol = json.loads((DIRECTORY / 'protocol.json').read_text())
    assert tuple(protocol['variants']) == VARIANTS
    assert digest(DIRECTORY / 'protocol.json') == receipt['protocol_sha256']
    assert all(digest(ROOT / path) == value for path, value in receipt['source_sha256'].items())
    assert all(digest(ROOT / path) == value for path, value in receipt['protected_sha256'].items())
    assert receipt['reserved_test_used'] is False and metadata['reserved_test_used'] is False
    assert metadata['live_app_changed'] is False
    assert set(metadata['csv_reads']) == {
        'data/processed/train.csv', 'experiments/income_loan_followup/results/oof_predictions.csv'}
    assert metadata['fits'] == 120 and metadata['variants'] == 6
    assert metadata['baseline_max_probability_error'] < 1e-10
    assert metadata['baseline_decisions_match_previous_study'] is True

    own_csvs = ['oof_predictions.csv', 'inner_oof_predictions.csv', 'fit_events.csv',
                'inner_thresholds.csv', 'summary.csv', 'fold_metrics.csv',
                'group_metrics.csv', 'stress_results.csv']
    allowed = {ROOT / 'data/processed/train.csv', *(results / name for name in own_csvs)}
    reads = []

    def read(path, round_trip=True):
        path = path.resolve()
        assert path in allowed, f'Verifier input outside development/results allowlist: {path}'
        reads.append(str(path.relative_to(ROOT)))
        # The fitting command used default parsing for development medians.
        return pd.read_csv(path, **({'float_precision': 'round_trip'} if round_trip else {}))

    data = read(ROOT / 'data/processed/train.csv', round_trip=False)
    saved = {name: read(results / name) for name in own_csvs}
    outer = saved['oof_predictions.csv']
    inner = saved['inner_oof_predictions.csv']
    events = saved['fit_events.csv']
    thresholds = saved['inner_thresholds.csv']
    summary = saved['summary.csv']
    folds = saved['fold_metrics.csv']
    groups = saved['group_metrics.csv']
    stress = saved['stress_results.csv']
    assert len(data) == 4800 and data[ID_COL].is_unique
    assert set(data[TARGET]) == {0, 1} and int(data[TARGET].sum()) == 1226
    assert len(outer) == 28800 and len(inner) == 19200
    assert len(events) == 120 and len(thresholds) == 90
    assert len(summary) == 36 and len(folds) == 180 and len(stress) == 1890
    assert not outer.duplicated(['candidate', ID_COL]).any()
    assert not inner.duplicated(['outer_fold', ID_COL]).any()
    assert not events.duplicated(['variant', 'stage', 'fold', 'inner_fold']).any()
    assert not thresholds.duplicated(['candidate', 'fold', 'regime']).any()
    assert not summary.duplicated(['candidate', 'regime', 'policy']).any()
    assert not folds.duplicated(['candidate', 'regime', 'policy', 'fold']).any()
    assert not groups.duplicated(['candidate', 'regime', 'policy', 'attribute', 'group']).any()
    assert not stress.duplicated(['candidate', 'regime', 'fold', 'case']).any()
    assert set(outer.candidate) == set(events.variant) == set(VARIANTS)
    assert set(summary.regime) == set(thresholds.regime) == set(REGIMES)
    assert set(summary.policy) == set(POLICIES)
    assert set(groups.attribute) == set(PROTECTED)
    assert outer.probability.between(0, 1).all() and np.isfinite(outer.probability).all()

    gate = gate_for_frame(data)
    assert metrics(data[TARGET], np.zeros(len(data)), gate)['fp'] == 681
    by_id = data.set_index(ID_COL)
    gate_by_id = pd.Series(gate, index=data[ID_COL])
    expected = {}
    fold_by_id = {}
    outer_splits = StratifiedKFold(5, shuffle=True, random_state=42)
    for fold, (training, checking) in enumerate(outer_splits.split(data, data[TARGET]), 1):
        expected[('outer', fold, 0)] = training
        assert not set(training) & set(checking)
        for identifier in data.iloc[checking][ID_COL]:
            fold_by_id[identifier] = fold
        block = inner.loc[inner.outer_fold.eq(fold)]
        assert len(block) == 3840
        assert block[ID_COL].tolist() == data.iloc[training][ID_COL].tolist()
        assert not set(block[ID_COL]) & set(data.iloc[checking][ID_COL])
        labels = data.iloc[training][TARGET].to_numpy()
        assert np.array_equal(block[TARGET].to_numpy(), labels)
        assert np.array_equal(block.gate_decline.to_numpy(dtype=bool), gate[training])
        expected_inner_fold = np.zeros(len(training), dtype=int)
        for number, (fitting_local, checking_local) in enumerate(
                StratifiedKFold(3, shuffle=True, random_state=42 + fold).split(data.iloc[training], labels), 1):
            fitting, checking_inner = training[fitting_local], training[checking_local]
            assert not set(fitting) & set(checking_inner)
            assert not set(fitting) & set(checking)
            expected[('inner', fold, number)] = fitting
            expected_inner_fold[checking_local] = number
        assert np.array_equal(block.inner_fold, expected_inner_fold)
        for candidate in VARIANTS:
            probability = block[f'{candidate}_probability'].to_numpy(dtype=float)
            assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
            for regime, (conditional, rate) in REGIMES.items():
                selected = ~gate[training] if conditional else np.ones(len(training), dtype=bool)
                negative_count = int(np.sum(labels[selected] == 0))
                budget = int(np.floor(rate * negative_count))
                cutoff = cutoff_from_grouped_scores(probability[selected], labels[selected], budget)
                row = thresholds.loc[thresholds.fold.eq(fold) & thresholds.candidate.eq(candidate)
                                     & thresholds.regime.eq(regime)].iloc[0]
                assert row.selection_non_defaults == negative_count and row.budget == budget
                assert row.cutoff == cutoff, (fold, candidate, regime, row.cutoff, cutoff)
                assert row.selection_population == ('repayment_rule_passers' if conditional else 'all_development')
                measure = metrics(labels[selected], probability[selected], probability[selected] >= cutoff)
                assert measure['fp'] <= budget
                check_values(row, measure, 'inner_')
                prediction = outer.loc[outer.fold.eq(fold) & outer.candidate.eq(candidate)]
                assert len(prediction) == 960
                assert prediction[f'{regime}_cutoff'].eq(cutoff).all()

    for event in events.itertuples():
        fitting = expected[(event.stage, event.fold, event.inner_fold)]
        rows = data.iloc[fitting]
        assert event.fit_rows == len(fitting)
        assert event.fit_index_sha256 == row_digest(fitting)
        assert event.transformed_inputs == FEATURE_COUNTS[event.variant]
        assert event.single_input_terms and event.direction_constraints_passed
        savings_median = float(rows.loc[rows.has_savings_account.eq('Yes'), 'savings_balance_gbp'].median())
        assert np.isclose(event.savings_median, savings_median)
        if event.variant == 'native_missing':
            assert not event.medians_used and pd.isna(event.address_median)
        else:
            assert event.medians_used
            assert np.isclose(event.address_median, float(rows.years_at_current_address.median()))
    for variant, block in events.groupby('variant'):
        assert len(block) == 20 and set(block.stage) == {'inner', 'outer'}
        assert int(block.stage.eq('outer').sum()) == 5
    assert outer[TARGET].eq(outer[ID_COL].map(by_id[TARGET])).all()
    assert outer.fold.eq(outer[ID_COL].map(fold_by_id)).all()
    assert outer.gate_decline.eq(outer[ID_COL].map(gate_by_id)).all()
    for attribute in PROTECTED:
        assert outer[attribute].eq(outer[ID_COL].map(by_id[attribute])).all()

    # Independently recompute every pooled, fold and group metric.
    metrics_by_key = {}
    for candidate, block in outer.groupby('candidate'):
        assert len(block) == 4800 and set(block[ID_COL]) == set(data[ID_COL])
        y, p = block[TARGET].to_numpy(), block.probability.to_numpy()
        for regime in REGIMES:
            raw = p >= block[f'{regime}_cutoff'].to_numpy()
            assert np.array_equal(raw, block[f'{regime}_model_flag'].astype(bool))
            combined = raw | block.gate_decline.to_numpy(dtype=bool)
            assert np.array_equal(combined, block[f'{regime}_combined_flag'].astype(bool))
            for policy, flags in [('model_only', raw), ('combined_application', combined)]:
                row = summary.loc[summary.candidate.eq(candidate) & summary.regime.eq(regime)
                                  & summary.policy.eq(policy)].iloc[0]
                measure = metrics(y, p, flags)
                check_values(row, measure)
                if policy == 'combined_application':
                    assert measure['fp'] >= 681
                for fold in range(1, 6):
                    keep = block.fold.eq(fold).to_numpy()
                    measure_fold = metrics(y[keep], p[keep], flags[keep])
                    metrics_by_key[(candidate, regime, policy, fold)] = measure_fold
                    saved_fold = folds.loc[folds.candidate.eq(candidate) & folds.regime.eq(regime)
                                           & folds.policy.eq(policy) & folds.fold.eq(fold)].iloc[0]
                    check_values(saved_fold, measure_fold)
                for attribute in PROTECTED:
                    group_values = group_labels(block, attribute)
                    subgroup_rows = groups.loc[groups.candidate.eq(candidate) & groups.regime.eq(regime)
                                               & groups.policy.eq(policy) & groups.attribute.eq(attribute)]
                    assert set(subgroup_rows.group) == set(group_values.unique())
                    assert subgroup_rows.applicants.sum() == 4800
                    assert subgroup_rows.defaults.sum() == 1226
                    assert subgroup_rows.non_defaults.sum() == 3574
                    for group in group_values.unique():
                        keep = group_values.eq(group).to_numpy()
                        saved_group = subgroup_rows.loc[subgroup_rows.group.eq(group)].iloc[0]
                        check_values(saved_group, metrics(y[keep], p[keep], flags[keep]))
    for row in summary.itertuples():
        for metric in ['tp', 'fp', 'recall', 'false_positive_rate', 'average_precision', 'brier_score']:
            values = np.asarray([metrics_by_key[(row.candidate, row.regime, row.policy, fold)][metric]
                                 for fold in range(1, 6)], dtype=float)
            control = np.asarray([metrics_by_key[('baseline', row.regime, row.policy, fold)][metric]
                                  for fold in range(1, 6)], dtype=float)
            for suffix, expected_value in [('fold_mean', values.mean()), ('fold_std', values.std(ddof=1)),
                                           ('paired_delta_mean', (values-control).mean()),
                                           ('paired_delta_std', (values-control).std(ddof=1))]:
                assert np.isclose(getattr(row, f'{metric}_{suffix}'), expected_value, rtol=1e-11, atol=1e-12)

    expected_gate = stress_gates()
    assert len(expected_gate) == 21 and set(stress['case']) == set(expected_gate)
    assert stress.gate_decline.eq(stress['case'].map(expected_gate)).all()
    assert np.isfinite(stress.probability).all() and stress.probability.between(0, 1).all()
    assert stress.model_decline.eq(stress.probability.ge(stress.cutoff)).all()
    assert stress.application_decline.eq(stress.gate_decline | stress.model_decline).all()
    assert not (stress.gate_decline & ~stress.application_decline).any()
    threshold_lookup = thresholds.set_index(['candidate', 'regime', 'fold']).cutoff
    for key, block in stress.groupby(['candidate', 'regime', 'fold']):
        assert len(block) == 21 and block.cutoff.eq(threshold_lookup.loc[key]).all()
    assert len(stress.loc[stress.kind.eq('million_regression')]) == 540
    assert stress.loc[stress.kind.eq('million_regression'), 'application_decline'].all()
    assert stress.loc[stress['case'].eq('exact_equality'), 'gate_decline'].all()
    assert not stress.loc[stress['case'].eq('one_pound_more_income'), 'gate_decline'].any()

    output = dict(checked_utc=pd.Timestamp.now(tz='UTC').isoformat(), passed=True,
                  fit_events_checked=len(events), inner_prediction_rows_checked=len(inner),
                  inner_probability_values_checked=len(inner)*len(VARIANTS),
                  outer_prediction_rows_checked=len(outer), cutoffs_reconstructed=len(thresholds),
                  summary_rows_checked=len(summary), fold_rows_checked=len(folds),
                  group_rows_checked=len(groups), stress_rows_checked=len(stress),
                  source_hashes_match=True, protocol_hash_matches=True, protected_hashes_match=True,
                  csv_reads=reads, predictor_fitted=False, reserved_input_read=False,
                  live_app_changed=False,
                  fitting_warning_rows=int(events.warnings.fillna('').ne('').sum()),
                  scope='Independent post-run reconstruction of folds, fitting medians, inner cut-offs, saved metrics and stress policy decisions. No model fitting.',
                  limitation='Saved probability values are not recomputed from fitted models; a training rerun is needed to reproduce the fitted estimators themselves.')
    (results / 'verification.json').write_text(json.dumps(output, indent=2) + '\n')
    print(f"Verification passed: {len(events)} fits; {len(inner):,} inner rows; "
          f"{len(outer):,} outer rows; {len(thresholds)} reconstructed cut-offs; "
          f"{len(groups)} group rows; {len(stress):,} stress decisions. No fitting or reserved input.")


if __name__ == '__main__':
    main()
