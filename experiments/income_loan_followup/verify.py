"""Independently check saved development results without fitting or reading reserved data."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.core.config import ROOT, ID_COL, TARGET

DIRECTORY = ROOT / 'experiments/income_loan_followup'


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def row_hash(indices):
    return sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def counts(labels, flags):
    labels = np.asarray(labels, dtype=int)
    flags = np.asarray(flags, dtype=bool)
    tp = int(np.sum(flags & (labels == 1)))
    fp = int(np.sum(flags & (labels == 0)))
    return dict(tp=tp, fp=fp, fn=int(np.sum(labels == 1)) - tp,
                tn=int(np.sum(labels == 0)) - fp)


def main():
    results = DIRECTORY / 'results'
    data = pd.read_csv(ROOT / 'data/processed/train.csv')
    predictions = pd.read_csv(results / 'oof_predictions.csv', float_precision='round_trip')
    summary = pd.read_csv(results / 'summary.csv', float_precision='round_trip')
    folds = pd.read_csv(results / 'fold_metrics.csv', float_precision='round_trip')
    fits = pd.read_csv(results / 'fit_events.csv')
    thresholds = pd.read_csv(results / 'inner_thresholds.csv', float_precision='round_trip')
    stress = pd.read_csv(results / 'stress_results.csv', float_precision='round_trip')
    groups = pd.read_csv(results / 'group_metrics.csv', float_precision='round_trip')
    receipt = json.loads((results / 'run_started.json').read_text())
    metadata = json.loads((results / 'metadata.json').read_text())
    protocol = json.loads((DIRECTORY / 'protocol.json').read_text())

    assert file_hash(DIRECTORY / 'protocol.json') == receipt['protocol_sha256']
    assert all(file_hash(ROOT / path) == digest for path, digest in receipt['source_hashes'].items())
    assert all(file_hash(ROOT / path) == digest for path, digest in receipt['live_files_sha256'].items())
    assert metadata['reserved_test_used'] is False
    assert set(metadata['csv_reads']) == {
        'data/processed/train.csv',
        'reports/14_final_model/final_model_oof_predictions.csv',
        'reports/02_model_comparison/comparison_oof_predictions.csv',
        'experiments/affordability_monotone/results/oof_predictions.csv',
        'experiments/neural_followup/results/oof_predictions.csv',
    }

    # Reconstruct the indices independently of the fitting helper.
    expected = {}
    fold_for_id = {}
    split = StratifiedKFold(5, shuffle=True, random_state=42)
    for fold, (training, checking) in enumerate(split.split(data, data[TARGET]), 1):
        assert not set(training) & set(checking)
        for identifier in data.iloc[checking][ID_COL]:
            fold_for_id[identifier] = fold
        expected[('outer', fold, 0)] = (training, checking)
        inner = StratifiedKFold(3, shuffle=True, random_state=42 + fold)
        for inner_fold, (fit_local, check_local) in enumerate(
                inner.split(data.iloc[training], data.iloc[training][TARGET]), 1):
            fitting = training[fit_local]
            held_inner = training[check_local]
            assert not set(fitting) & set(held_inner)
            assert not set(fitting) & set(checking)
            expected[('inner', fold, inner_fold)] = (fitting, held_inner)
    assert len(fits) == 260 and fits.warnings.fillna('').eq('').all()
    assert not fits.duplicated(['stage', 'fold', 'inner_fold', 'candidate']).any()
    for row in fits.itertuples():
        fitting, _ = expected[(row.stage, row.fold, row.inner_fold)]
        assert row.fit_index_sha256 == row_hash(fitting)
        assert row.fit_rows == len(fitting)
        assert row.features == (48 if row.candidate.endswith('_current') else 50)
    assert set(fits.candidate) == set(protocol['candidates'])

    # The repayment boundary is checked with integer arithmetic rather than
    # calling the application's policy implementation.
    def independent_gate(frame):
        return np.asarray([
            12 * (int(row.monthly_expenses_gbp) * int(row.loan_term_months)
                  + int(row.loan_amount_gbp))
            >= int(row.annual_income_gbp) * int(row.loan_term_months)
            for row in frame.itertuples()
        ], dtype=bool)

    gate = independent_gate(data)
    assert counts(data[TARGET], gate) == dict(tp=779, fp=681, fn=447, tn=2893)
    lookup = data.set_index(ID_COL)
    candidate_count = predictions.candidate.nunique()
    assert len(predictions) == candidate_count * 4800 == 76800
    assert not predictions.duplicated(['candidate', ID_COL]).any()
    assert predictions.fold.eq(predictions[ID_COL].map(fold_for_id)).all()
    assert predictions[TARGET].eq(predictions[ID_COL].map(lookup[TARGET])).all()
    assert np.isfinite(predictions.probability).all()
    assert predictions.probability.between(0, 1).all()
    gate_by_id = dict(zip(data[ID_COL], gate))
    assert predictions.gate_decline.eq(predictions[ID_COL].map(gate_by_id)).all()

    regimes = {'model_5pct': .05, 'passer_1pct': .01, 'passer_0_5pct': .005}
    assert len(summary) == 96 and len(folds) == 480
    for candidate, block in predictions.groupby('candidate'):
        assert set(block[ID_COL]) == set(data[ID_COL])
        for regime in regimes:
            model = block.probability.ge(block[f'{regime}_cutoff']).to_numpy()
            assert np.array_equal(model, block[f'{regime}_model_flag'].astype(bool))
            combined = model | block.gate_decline.to_numpy(dtype=bool)
            assert np.array_equal(combined, block[f'{regime}_combined_flag'].astype(bool))
            for policy, flags in [('model_only', model), ('combined_application', combined)]:
                target = summary.loc[summary.candidate.eq(candidate) & summary.regime.eq(regime)
                                     & summary.policy.eq(policy)].iloc[0]
                for key, value in counts(block[TARGET], flags).items():
                    assert target[key] == value
                assert np.isclose(target.average_precision,
                                  average_precision_score(block[TARGET], block.probability))
                assert np.isclose(target.brier_score,
                                  brier_score_loss(block[TARGET], block.probability))
                assert np.isclose(target.roc_auc,
                                  roc_auc_score(block[TARGET], block.probability))
                if policy == 'combined_application':
                    assert target.fp >= 681
                for fold in range(1, 6):
                    keep = block.fold.eq(fold).to_numpy()
                    saved = folds.loc[folds.candidate.eq(candidate) & folds.regime.eq(regime)
                                      & folds.policy.eq(policy) & folds.fold.eq(fold)].iloc[0]
                    for key, value in counts(block.loc[keep, TARGET], flags[keep]).items():
                        assert saved[key] == value

    for row in thresholds.itertuples():
        training = expected[('outer', row.fold, 0)][0]
        keep = np.ones(len(training), dtype=bool) if row.regime == 'model_5pct' else ~gate[training]
        negative_count = int((data.iloc[training][TARGET].to_numpy()[keep] == 0).sum())
        assert row.selection_non_defaults == negative_count
        assert row.budget == int(np.floor(regimes[row.regime] * negative_count))
        assert row.inner_fp <= row.budget
    assert len(thresholds) == candidate_count * 5 * 3

    assert len(stress) == candidate_count * 5 * 3 * 21
    assert not (stress.gate_decline & ~stress.application_decline).any()
    assert np.array_equal(stress.application_decline,
                          stress.gate_decline | stress.model_decline)
    assert stress.loc[stress.kind.eq('million_regression'), 'application_decline'].all()
    assert stress.loc[stress['case'].eq('exact_equality'), 'gate_decline'].all()
    assert not stress.loc[stress['case'].eq('one_pound_more_income'), 'gate_decline'].any()
    assert set(groups.attribute) == {'sex', 'age_years', 'marital_status', 'housing_status', 'residency_status'}
    for _, block in groups.groupby(['candidate', 'regime', 'policy', 'attribute']):
        assert block.applicants.sum() == 4800
        assert block.defaults.sum() == 1226
        assert block.non_defaults.sum() == 3574
        total = summary.loc[summary.candidate.eq(block.candidate.iloc[0])
                            & summary.regime.eq(block.regime.iloc[0])
                            & summary.policy.eq(block.policy.iloc[0])].iloc[0]
        for key in ['tp', 'fp', 'fn', 'tn']:
            assert block[key].sum() == total[key]
    assert np.allclose(groups.false_negative_rate, groups.fn / groups.defaults)
    assert np.allclose(groups.false_positive_rate, groups.fp / groups.non_defaults)
    assert np.allclose(groups.decline_rate, (groups.tp + groups.fp) / groups.applicants)
    assert np.allclose(groups.default_rate, groups.defaults / groups.applicants)

    result = dict(checked_utc=pd.Timestamp.now(tz='UTC').isoformat(), passed=True,
                  fitting_events_checked=len(fits), prediction_rows_checked=len(predictions),
                  summary_rows_checked=len(summary), fold_rows_checked=len(folds),
                  group_rows_checked=len(groups), stress_rows_checked=len(stress),
                  original_training_source_hashes_match=True, protected_artifact_hashes_match=True,
                  reserved_input_read=False, live_app_changed=False,
                  scope='Post-run reconstruction of fold indices, saved predictions and metrics; no fitting.',
                  limitation='Inner probabilities are regenerated by rerunning the training command; the saved receipt verifies fit membership and recorded inner budgets, not every inner probability.')
    (results / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
