"""Audit the 27 November binary policy on saved DEVELOPMENT out-of-fold scores only.

The app replaced this broad cash-flow rule with a narrow repayment guard on 6 December (Entry 57);
src/studies/review_repayment_guard.py compares the two. This study stays as the record of the old
rule, so it applies that rule directly rather than the app's current decision.

This is subsequent development after the frozen model's final test. It does not
refit or rescore a predictor and does not open the reserved split. It cannot
supply an independent final-performance estimate for the changed policy.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, ROOT, TARGET
from src.model.application_policy import cash_flow_lower_bound
from src.model.final_model import MODEL_PATH, load_final_policy
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import wilson_interval
from src.studies.tune_logistic_policy import validate_training_path

REPORT_DIR = ROOT / 'reports' / '22_feedback'
OOF_PATH = ROOT / 'reports' / '14_final_model' / 'final_model_oof_predictions.csv'


def policy_flags(data, cutoff):
    """I apply the 27 November decision to every development row: the model's saved score, or the broad rule failing."""
    return np.asarray([row['probability'] >= cutoff or not cash_flow_lower_bound(row)['passes_lower_bound']
                       for row in data.to_dict('records')], dtype=bool)


def counts(data, flags):
    """I count each kind of error with its denominator, the false-flag interval and a small-group warning."""
    labels = data[TARGET].to_numpy()
    defaults, non_defaults = int((labels == 1).sum()), int((labels == 0).sum())
    tp, fp = int((flags & (labels == 1)).sum()), int((flags & (labels == 0)).sum())
    lower, upper = wilson_interval(fp, non_defaults)
    return dict(applicants=len(data), defaults=defaults, non_defaults=non_defaults,
                tp=tp, fp=fp, fn=defaults-tp, tn=non_defaults-fp, declines=int(flags.sum()),
                false_positive_rate=fp/non_defaults if non_defaults else None,
                recall=tp/defaults if defaults else None,
                fpr_lower=lower if non_defaults else None, fpr_upper=upper if non_defaults else None,
                small_group=defaults < 50 or non_defaults < 50)


def calculate(data, cutoff):
    """I compare model-only and combined decisions overall, by audit group and by sex and housing together."""
    model_flags = data.probability.to_numpy() >= cutoff
    combined = policy_flags(data, cutoff)
    assert np.all(combined | ~model_flags), 'The veto must not reverse a model decline.'
    groups = []
    for attribute in PROTECTED:
        values = audit_groups(data, attribute).astype(str)
        for group in sorted(values.unique()):
            mask = values.eq(group).to_numpy()
            for name, flags in [('model_only', model_flags), ('combined_application', combined)]:
                groups.append(dict(attribute=attribute, group=group, policy=name, **counts(data.loc[mask], flags[mask])))
    intersections = []
    for sex, housing in sorted(set(zip(data.sex, data.housing_status))):
        mask = (data.sex.eq(sex) & data.housing_status.eq(housing)).to_numpy()
        intersections.append(dict(sex=sex, housing_status=housing, **counts(data.loc[mask], combined[mask])))
    return dict(model_only=counts(data, model_flags), combined_application=counts(data, combined),
                cashflow_only_additional_declines=int((combined & ~model_flags).sum())), pd.DataFrame(groups), pd.DataFrame(intersections)


def main(train_path=PROCESSED_DIR / 'train.csv'):
    """I audit the policy on saved development scores and save the results, without fitting or reading the reserved split."""
    validate_training_path(train_path)
    train = pd.read_csv(train_path)
    saved = pd.read_csv(OOF_PATH)
    if train[ID_COL].duplicated().any() or saved[ID_COL].duplicated().any() or set(train[ID_COL]) != set(saved[ID_COL]):
        raise ValueError('Saved development predictions must match the training IDs one-to-one.')
    data = train.merge(saved[[ID_COL, 'probability', TARGET]].rename(columns={TARGET: 'saved_label'}),
                       on=ID_COL, validate='one_to_one')
    if not data[TARGET].equals(data.saved_label) or not np.isfinite(data.probability).all() or not data.probability.between(0, 1).all():
        raise ValueError('Saved development labels or probabilities do not match.')
    cutoff = float(load_final_policy()['cutoff'])
    summary, groups, intersections = calculate(data, cutoff)
    summary.update(date='2026-11-27', scope='subsequent_development_saved_oof_scores_not_independent_validation',
                   test_set_used=False, predictor_refitted=False, predictions_recomputed=False, cutoff=cutoff,
                   model_sha256=sha256(MODEL_PATH.read_bytes()).hexdigest(),
                   development_sha256=sha256(Path(train_path).read_bytes()).hexdigest(),
                   oof_sha256=sha256(OOF_PATH.read_bytes()).hexdigest(),
                   application_policy_sha256=sha256((ROOT/'src/model/application_policy.py').read_bytes()).hexdigest(),
                   groups=json.loads(groups.to_json(orient='records')), intersections=json.loads(intersections.to_json(orient='records')))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR/'application_policy_development.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    groups.to_csv(REPORT_DIR/'application_policy_groups.csv', index=False)
    intersections.to_csv(REPORT_DIR/'application_policy_intersections.csv', index=False)
    original, changed = summary['model_only'], summary['combined_application']
    lines = ['# New application policy: development audit', '',
             '27 November 2026. Saved out-of-fold probabilities were joined to the 4,800 development inputs by ID. '
             'The predictor was not fitted or rescored. The reserved split was not opened. This policy was introduced '
             'after the frozen-model final evaluation and has no independent final-test estimate.', '',
             '| Policy | Detected defaults | False flags | Missed defaults | Correct non-default decisions | FPR | Recall |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, row in [('Frozen model only', original), ('Model plus principal-only cashflow veto', changed)]:
        lines.append(f"| {name} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | {row['false_positive_rate']:.2%} | {row['recall']:.2%} |")
    lines += ['', f"The additional rule produces {summary['cashflow_only_additional_declines']} extra declines: "
              f"{changed['fp']-original['fp']} recorded non-defaults and {changed['tp']-original['tp']} recorded defaults. "
              'It does not inherit the model-only 5% development false-flag allowance. Passing the arithmetic check does not establish affordability.', '',
              'The group CSV covers all five audit attributes, with denominators, FPR Wilson intervals and a small-class warning below 50 per class. '
              'The intersection CSV combines sex and housing. These intervals hold saved scores and policy fixed; they omit fitting, policy-selection '
              'and data-generation uncertainty. Multiple comparisons are exploratory. Synthetic default-within-24-month labels do not establish '
              'full repayment or real affordability. The audit is a transparent consequence check, not a basis for tuning the rule to this sample.', '',
              'Yesterday’s 130 detected defaults and 49 false flags remain the reserved results for the unchanged model-only policy. '
              'They must not be presented as results for this later combined policy.']
    (REPORT_DIR/'application_policy_development.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({key: summary[key] for key in ['model_only','combined_application','cashflow_only_additional_declines']}, indent=2))


if __name__ == '__main__':
    main()
