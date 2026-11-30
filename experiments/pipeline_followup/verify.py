"""Independently reconstruct saved gate-aware training and decision results.

No predictor is fitted, and neither the runner's metric helpers nor its training,
threshold or gate functions are imported. Only declared development inputs and
this study's recorded outputs are read.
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

DIRECTORY = ROOT/'experiments/pipeline_followup'
CANDIDATES = ('ebm_all', 'ebm_lambda5', 'ebm_weight4', 'ebm_lambda5_weight4',
              'ebm_passers_only', 'ebm_ratios_instead_of_raw',
              'logistic_all', 'logistic_weight4', 'logistic_passers_only')
PROCEDURES = (*CANDIDATES, 'rule_alone')
REGIMES = {'passer_1pct': .01, 'passer_0_5pct': .005}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def row_digest(indices):
    return sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def gate_record(income, expenses, amount, term):
    return Fraction(str(income))/12 <= Fraction(str(expenses))+Fraction(str(amount))/Fraction(str(term))


def gate_frame(frame):
    return np.asarray([gate_record(r.annual_income_gbp, r.monthly_expenses_gbp,
                                  r.loan_amount_gbp, r.loan_term_months)
                       for r in frame.itertuples()], dtype=bool)


def counts(y, flags):
    y, flags = np.asarray(y, dtype=int), np.asarray(flags, dtype=bool)
    assert y.shape == flags.shape and y.ndim == 1
    n = len(y)
    defaults, negatives = int(np.sum(y == 1)), int(np.sum(y == 0))
    tp, fp = int(np.sum(flags & (y == 1))), int(np.sum(flags & (y == 0)))
    fn, tn = defaults-tp, negatives-fp
    return dict(applicants=n, defaults=defaults, non_defaults=negatives,
                tp=tp, fp=fp, fn=fn, tn=tn, declined=tp+fp,
                decline_rate=(tp+fp)/n if n else None,
                default_rate=defaults/n if n else None,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/defaults if defaults else None,
                false_positive_rate=fp/negatives if negatives else None,
                false_negative_rate=fn/defaults if defaults else None)


def wilson(events, n):
    if not n:
        return None, None
    z = NormalDist().inv_cdf(.975)
    p = events/n
    denominator = 1+z*z/n
    centre = (p+z*z/(2*n))/denominator
    radius = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return max(0., centre-radius), min(1., centre+radius)


def metrics(y, probabilities, flags, gate):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    flags, gate = np.asarray(flags, dtype=bool), np.asarray(gate, dtype=bool)
    assert y.shape == p.shape == flags.shape == gate.shape
    assert np.isnan(p[gate]).all()
    assert np.isfinite(p[~gate]).all() and ((p[~gate] >= 0) & (p[~gate] <= 1)).all()
    result = counts(y, flags)
    result['accuracy'] = (result['tp']+result['tn'])/len(y)
    result['fpr_lower'], result['fpr_upper'] = wilson(result['fp'], result['non_defaults'])
    result['fnr_lower'], result['fnr_upper'] = wilson(result['fn'], result['defaults'])
    result['small_class'] = result['defaults'] < 50 or result['non_defaults'] < 50
    yp, pp, fp = y[~gate], p[~gate], flags[~gate]
    result.update({f'risk_{key}': value for key, value in counts(yp, fp).items()})
    result['risk_average_precision'] = float(average_precision_score(yp, pp)) if np.any(yp == 1) else None
    result['risk_roc_auc'] = float(roc_auc_score(yp, pp)) if set(yp) == {0, 1} else None
    result['risk_brier_score'] = float(brier_score_loss(yp, pp)) if len(yp) else None
    return result


def compare(saved, expected):
    for name, value in expected.items():
        actual = saved[name]
        if value is None:
            assert pd.isna(actual), (name, actual, value)
        elif isinstance(value, (int, bool)):
            assert actual == value, (name, actual, value)
        else:
            assert np.isclose(actual, value, rtol=1e-11, atol=1e-12), (name, actual, value)


def cutoff_grouped(probabilities, labels, budget):
    """Find the first distinct score whose negative suffix count fits the budget."""
    p, y = np.asarray(probabilities, float), np.asarray(labels, int)
    n = int(np.sum(y == 0))
    assert np.isfinite(p).all() and 0 <= budget <= n
    if budget == n:
        return 0.
    values, memberships = np.unique(p, return_inverse=True)
    negative_count = np.bincount(memberships[y == 0], minlength=len(values))
    suffix = np.cumsum(negative_count[::-1])[::-1]
    valid = values[suffix <= budget]
    return float(valid[0]) if len(valid) else float('inf')


def audit_groups(frame, attribute):
    if attribute == 'age_years':
        return pd.cut(frame[attribute], [-np.inf, 25, 35, 45, 55, 65, np.inf], right=False,
                      labels=['Under 25', '25–34', '35–44', '45–54', '55–64', '65 and over']
                      ).astype(object).fillna('Missing').astype(str)
    return frame[attribute].astype(object).fillna('Missing').astype(str)


def stress_gates():
    result = {}
    for term in (12, 24, 36, 48, 60, 72):
        result[f'13k_million_{term}m'] = gate_record(13000, 500, 1000000, term)
    result['exact_equality'] = gate_record(6502, 200, 4102, 12)
    result['one_pound_more_income'] = gate_record(6503, 200, 4102, 12)
    result['expenses_exhaust_income'] = gate_record(13000, 1200, 800, 72)
    for income in (13000, 52000):
        for amount in (800, 3000, 10000, 45000, 100000, 1000000):
            result[f'loan_sweep_income{income}_amount{amount}'] = gate_record(income, 500, amount, 12)
    return result


def main():
    results = DIRECTORY/'results'
    receipt = json.loads((results/'run_started.json').read_text())
    metadata = json.loads((results/'metadata.json').read_text())
    protocol = json.loads((DIRECTORY/'protocol.json').read_text())
    assert tuple(protocol['candidates']) == CANDIDATES
    assert digest(DIRECTORY/'protocol.json') == receipt['protocol_sha256']
    assert all(digest(ROOT/path) == value for path, value in receipt['source_sha256'].items())
    assert all(digest(ROOT/path) == value for path, value in receipt['protected_sha256'].items())
    assert receipt['reserved_test_used'] is False and metadata['reserved_test_used'] is False
    assert metadata['live_app_changed'] is False and metadata['base_fits'] == 180
    assert metadata['procedures'] == 10
    assert set(metadata['csv_reads']) == {
        'data/processed/train.csv', 'experiments/income_loan_followup/results/oof_predictions.csv'}

    filenames = ['oof_predictions.csv', 'inner_oof_predictions.csv', 'fit_events.csv',
                 'inner_thresholds.csv', 'summary.csv', 'fold_metrics.csv', 'group_metrics.csv',
                 'stress_results.csv']
    reference_path = ROOT/'experiments/income_loan_followup/results/oof_predictions.csv'
    allowed = {ROOT/'data/processed/train.csv', reference_path, *(results/name for name in filenames)}
    reads = []

    def read(path, round_trip=True):
        resolved = path.resolve()
        assert resolved in allowed
        reads.append(str(resolved.relative_to(ROOT)))
        return pd.read_csv(resolved, **({'float_precision': 'round_trip'} if round_trip else {}))

    data = read(ROOT/'data/processed/train.csv', round_trip=False)
    tables = {name: read(results/name) for name in filenames}
    outer = tables['oof_predictions.csv']
    inner = tables['inner_oof_predictions.csv']
    events = tables['fit_events.csv']
    thresholds = tables['inner_thresholds.csv']
    summary = tables['summary.csv']
    folds = tables['fold_metrics.csv']
    groups = tables['group_metrics.csv']
    stress = tables['stress_results.csv']
    assert len(data) == 4800 and data[ID_COL].is_unique and set(data[TARGET]) == {0, 1}
    assert int(data[TARGET].sum()) == 1226
    assert len(outer) == 48000 and len(inner) == 19200 and len(events) == 180
    assert len(thresholds) == 100 and len(summary) == 20 and len(folds) == 100
    assert len(stress) == 2100
    assert set(outer.candidate) == set(PROCEDURES)
    assert set(events.candidate) == set(CANDIDATES)
    assert set(summary.regime) == set(REGIMES) and set(groups.attribute) == set(PROTECTED)
    for frame, fields in [(outer, ['candidate', ID_COL]), (inner, ['outer_fold', ID_COL]),
                          (events, ['candidate', 'stage', 'fold', 'inner_fold']),
                          (thresholds, ['candidate', 'fold', 'regime']),
                          (summary, ['candidate', 'regime']), (folds, ['candidate', 'regime', 'fold']),
                          (groups, ['candidate', 'regime', 'attribute', 'group']),
                          (stress, ['candidate', 'regime', 'fold', 'case'])]:
        assert not frame.duplicated(fields).any()

    gate = gate_frame(data)
    assert counts(data[TARGET], gate)['fp'] == 681
    assert int((~gate & data[TARGET].eq(1).to_numpy()).sum()) == 447
    assert int((~gate & data[TARGET].eq(0).to_numpy()).sum()) == 2893
    by_id = data.set_index(ID_COL)
    gate_by_id = pd.Series(gate, index=data[ID_COL])
    expected_parents, fold_by_id, expected_naive_outer = {}, {}, {}
    for fold, (training, checking) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(data, data[TARGET]), 1):
        expected_parents[('outer', fold, 0)] = training
        assert not set(training) & set(checking)
        for identifier in data.iloc[checking][ID_COL]:
            fold_by_id[identifier] = fold
        block = inner.loc[inner.outer_fold.eq(fold)]
        assert len(block) == 3840 and block[ID_COL].tolist() == data.iloc[training][ID_COL].tolist()
        assert not set(block[ID_COL]) & set(data.iloc[checking][ID_COL])
        labels = data.iloc[training][TARGET].to_numpy()
        inner_gate = gate[training]
        assert np.array_equal(block[TARGET], labels)
        assert np.array_equal(block.gate_decline, inner_gate)
        assert np.array_equal(block.riskstage_scored, ~inner_gate)
        expected_inner_fold = np.zeros(len(training), int)
        naive_inner = np.full(len(training), np.nan)
        for number, (fitting_local, validating_local) in enumerate(
                StratifiedKFold(3, shuffle=True, random_state=42+fold).split(data.iloc[training], labels), 1):
            fitting = training[fitting_local]
            validating = training[validating_local]
            assert not set(fitting) & set(validating) and not set(fitting) & set(checking)
            expected_parents[('inner', fold, number)] = fitting
            expected_inner_fold[validating_local] = number
            naive_inner[validating_local[~inner_gate[validating_local]]] = float(
                data.iloc[fitting].loc[~gate[fitting], TARGET].mean())
        assert np.array_equal(block.inner_fold, expected_inner_fold)
        assert np.allclose(block.rule_alone_probability, naive_inner, equal_nan=True)
        expected_naive_outer[fold] = float(data.iloc[training].loc[~gate[training], TARGET].mean())
        for candidate in PROCEDURES:
            probability = block[f'{candidate}_probability'].to_numpy(dtype=float)
            assert np.isnan(probability[inner_gate]).all()
            assert np.isfinite(probability[~inner_gate]).all()
            assert ((probability[~inner_gate] >= 0) & (probability[~inner_gate] <= 1)).all()
            for regime, rate in REGIMES.items():
                negative_count = int(np.sum(labels[~inner_gate] == 0))
                budget = int(np.floor(rate*negative_count))
                cutoff = (float('inf') if candidate == 'rule_alone'
                          else cutoff_grouped(probability[~inner_gate], labels[~inner_gate], budget))
                threshold = thresholds.loc[thresholds.candidate.eq(candidate) & thresholds.fold.eq(fold)
                                           & thresholds.regime.eq(regime)].iloc[0]
                fp = int(np.sum((probability[~inner_gate] >= cutoff) & (labels[~inner_gate] == 0)))
                assert threshold.inner_non_defaults == negative_count
                assert threshold.inner_fp_budget == budget and threshold.inner_fp == fp <= budget
                assert threshold.cutoff == cutoff, (candidate, fold, regime, threshold.cutoff, cutoff)
                prediction = outer.loc[outer.candidate.eq(candidate) & outer.fold.eq(fold)]
                assert len(prediction) == 960 and prediction[f'{regime}_cutoff'].eq(cutoff).all()

    for event in events.itertuples():
        parent = expected_parents[(event.stage, event.fold, event.inner_fold)]
        fitting = parent[~gate[parent]] if event.candidate.endswith('_passers_only') else parent
        assert event.parent_rows == len(parent) and event.fit_rows == len(fitting)
        assert event.parent_index_sha256 == row_digest(parent)
        assert event.fit_index_sha256 == row_digest(fitting)
        raw = data.iloc[fitting]
        savings = raw.loc[raw.has_savings_account.eq('Yes'), 'savings_balance_gbp'].median()
        assert np.isclose(event.savings_median, savings)
        assert np.isclose(event.address_median, raw.years_at_current_address.median())
        weighted = event.candidate.endswith('_weight4')
        assert event.weighted == weighted
        weights = np.where(gate[parent], 1., 4.) if weighted else np.ones(len(fitting))
        if weighted:
            weights /= weights.mean()
        assert np.isclose(event.weight_sum, weights.sum())
        assert np.isclose(event.weight_min, weights.min()) and np.isclose(event.weight_max, weights.max())
        assert event.input_count == (45 if event.candidate == 'ebm_ratios_instead_of_raw' else 48)
        if event.candidate.startswith('ebm'):
            assert event.ebm_constraint_passed == True
            assert event.constrained_terms == (6 if event.candidate == 'ebm_ratios_instead_of_raw' else 9)
        else:
            assert pd.isna(event.ebm_constraint_passed) and pd.isna(event.constrained_terms)
    for _, block in events.groupby('candidate'):
        assert len(block) == 20 and int(block.stage.eq('outer').sum()) == 5

    assert outer[TARGET].eq(outer[ID_COL].map(by_id[TARGET])).all()
    assert outer.fold.eq(outer[ID_COL].map(fold_by_id)).all()
    assert outer.gate_decline.eq(outer[ID_COL].map(gate_by_id)).all()
    assert outer.riskstage_scored.eq(~outer.gate_decline).all()
    assert outer.loc[outer.gate_decline, 'probability'].isna().all()
    assert np.isfinite(outer.loc[outer.riskstage_scored, 'probability']).all()
    for attribute in PROTECTED:
        assert outer[attribute].eq(outer[ID_COL].map(by_id[attribute])).all()
    naive = outer.loc[outer.candidate.eq('rule_alone') & outer.riskstage_scored]
    assert np.allclose(naive.probability, naive.fold.map(expected_naive_outer))
    metrics_by_key = {}
    for candidate, block in outer.groupby('candidate'):
        assert len(block) == 4800 and set(block[ID_COL]) == set(data[ID_COL])
        y, p, g = block[TARGET].to_numpy(), block.probability.to_numpy(), block.gate_decline.to_numpy(dtype=bool)
        for regime in REGIMES:
            raw = p >= block[f'{regime}_cutoff'].to_numpy()
            combined = raw | g
            assert np.array_equal(raw, block[f'{regime}_risk_flag'].astype(bool))
            assert np.array_equal(combined, block[f'{regime}_combined_flag'].astype(bool))
            if candidate == 'rule_alone':
                assert not raw.any() and np.array_equal(combined, g)
            row = summary.loc[summary.candidate.eq(candidate) & summary.regime.eq(regime)].iloc[0]
            expected_metrics = metrics(y, p, combined, g)
            compare(row, expected_metrics)
            assert expected_metrics['fp'] >= 681
            for fold in range(1, 6):
                keep = block.fold.eq(fold).to_numpy()
                expected_fold = metrics(y[keep], p[keep], combined[keep], g[keep])
                metrics_by_key[(candidate, regime, fold)] = expected_fold
                saved_fold = folds.loc[folds.candidate.eq(candidate) & folds.regime.eq(regime)
                                       & folds.fold.eq(fold)].iloc[0]
                compare(saved_fold, expected_fold)
            for attribute in PROTECTED:
                labels = audit_groups(block, attribute)
                group_rows = groups.loc[groups.candidate.eq(candidate) & groups.regime.eq(regime)
                                        & groups.attribute.eq(attribute)]
                assert set(group_rows.group) == set(labels.unique())
                assert group_rows.applicants.sum() == 4800 and group_rows.defaults.sum() == 1226
                assert group_rows.non_defaults.sum() == 3574
                for group in labels.unique():
                    keep = labels.eq(group).to_numpy()
                    saved_group = group_rows.loc[group_rows.group.eq(group)].iloc[0]
                    compare(saved_group, metrics(y[keep], p[keep], combined[keep], g[keep]))
    assert len(groups) == 380
    for row in summary.itertuples():
        for key in ['tp', 'fp', 'recall', 'false_positive_rate', 'risk_average_precision', 'risk_brier_score']:
            values = np.asarray([metrics_by_key[(row.candidate, row.regime, fold)][key] for fold in range(1, 6)], float)
            baseline = np.asarray([metrics_by_key[('ebm_all', row.regime, fold)][key] for fold in range(1, 6)], float)
            for suffix, value in [('fold_mean', values.mean()), ('fold_std', values.std(ddof=1)),
                                  ('paired_delta_mean', (values-baseline).mean()),
                                  ('paired_delta_std', (values-baseline).std(ddof=1))]:
                assert np.isclose(getattr(row, f'{key}_{suffix}'), value, rtol=1e-11, atol=1e-12)

    reference = read(reference_path)
    reproduction = {}
    for candidate, earlier in [('ebm_all', 'ebm_current'), ('logistic_all', 'logistic_current')]:
        block = outer.loc[outer.candidate.eq(candidate)].set_index(ID_COL)
        prior = reference.loc[reference.candidate.eq(earlier)].set_index(ID_COL).loc[block.index]
        keep = block.riskstage_scored.to_numpy(dtype=bool)
        assert np.array_equal(prior[TARGET], block[TARGET]) and np.array_equal(prior.fold, block.fold)
        difference = float(np.max(np.abs(block.probability.to_numpy()[keep]-prior.probability.to_numpy()[keep])))
        reproduction[candidate] = difference
        assert difference < 1e-10 and np.isclose(metadata['control_reproduction'][candidate], difference)
        for regime in REGIMES:
            assert block[f'{regime}_combined_flag'].eq(prior[f'{regime}_combined_flag']).all()

    expected_gates = stress_gates()
    assert set(stress['case']) == set(expected_gates) and len(expected_gates) == 21
    assert stress.gate_decline.eq(stress['case'].map(expected_gates)).all()
    assert stress.riskstage_scored.eq(~stress.gate_decline).all()
    assert stress.loc[stress.gate_decline, 'probability'].isna().all()
    assert np.isfinite(stress.loc[stress.riskstage_scored, 'probability']).all()
    assert stress.loc[stress.riskstage_scored, 'probability'].between(0, 1).all()
    assert stress.risk_flag.eq(stress.probability.ge(stress.cutoff)).all()
    assert stress.application_decline.eq(stress.risk_flag | stress.gate_decline).all()
    assert not (stress.gate_decline & ~stress.application_decline).any()
    threshold_lookup = thresholds.set_index(['candidate', 'regime', 'fold']).cutoff
    for key, block in stress.groupby(['candidate', 'regime', 'fold']):
        assert len(block) == 21 and block.cutoff.eq(threshold_lookup.loc[key]).all()
        if key[0] == 'rule_alone':
            assert not block.risk_flag.any()
            assert np.allclose(block.loc[block.riskstage_scored, 'probability'], expected_naive_outer[key[2]])
    assert stress.loc[stress['case'].str.startswith('13k_million_'), 'application_decline'].all()
    assert stress.loc[stress['case'].eq('exact_equality'), 'gate_decline'].all()
    assert not stress.loc[stress['case'].eq('one_pound_more_income'), 'gate_decline'].any()
    result = dict(checked_utc=pd.Timestamp.now(tz='UTC').isoformat(), passed=True,
                  fitting_events_checked=len(events), inner_rows_checked=len(inner),
                  inner_finite_probability_values_checked=int((~inner.gate_decline).sum())*len(PROCEDURES),
                  outer_rows_checked=len(outer), cutoffs_reconstructed=len(thresholds),
                  summary_rows_checked=len(summary), fold_rows_checked=len(folds),
                  group_rows_checked=len(groups), stress_rows_checked=len(stress),
                  input_only_weighting_checked=True, conditional_fit_membership_checked=True,
                  source_hashes_match=True, protocol_hash_matches=True, protected_hashes_match=True,
                  control_reproduction=reproduction, fitting_warning_rows=int(events.warnings.fillna('').ne('').sum()),
                  csv_reads=reads, predictor_fitted=False, reserved_input_read=False, live_app_changed=False,
                  scope='Independent post-run reconstruction of fold memberships, conditional fitting, input-only weights, medians, inner cut-offs and saved outcomes.',
                  limitation='Saved probability arithmetic and control reproduction are checked; reproducing every fitted alternative requires rerunning training.')
    (results/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f'Verification passed: {len(events)} fits; {len(inner):,} inner rows; {len(outer):,} outer rows; '
          f'{len(thresholds)} cut-offs; {len(groups)} groups; {len(stress):,} stress decisions. No fitting or reserved input.')


if __name__ == '__main__':
    main()
