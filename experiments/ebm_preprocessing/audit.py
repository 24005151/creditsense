"""Describe current preprocessing and validation boundaries without refitting the predictor."""
import json
import pandas as pd

from experiments.income_loan_followup.run import gate_flags
from src.core.config import ID_COL, ROOT, TARGET
from src.core.preprocessing import _validate_inputs
from src.model.assess_final import FINAL_EXAMPLES, assess
from src.model.final_model import load_final_policy

DIRECTORY = ROOT / 'experiments/ebm_preprocessing/results'


def main():
    data = pd.read_csv(ROOT/'data/processed/train.csv')
    saved = pd.read_csv(ROOT/'reports/14_final_model/final_model_oof_predictions.csv', float_precision='round_trip')
    saved = saved.set_index(ID_COL).loc[data[ID_COL]]
    gate = gate_flags(data)
    negative = data[TARGET].eq(0).to_numpy()
    model_flag = saved.probability.ge(load_final_policy()['cutoff']).to_numpy()
    rows = []
    for name, keep in [('all_non_defaults', negative), ('model_false_flags', negative & model_flag),
                       ('model_added_false_flags', negative & model_flag & ~gate),
                       ('repayment_rule_false_flags', negative & gate)]:
        frame = data.loc[keep]
        missing = frame[['savings_balance_gbp', 'years_at_current_address']].isna()
        rows.append(dict(population=name, records=len(frame), missing_savings=int(missing.iloc[:, 0].sum()),
                         missing_address=int(missing.iloc[:, 1].sum()), either_missing=int(missing.any(axis=1).sum())))
    pd.DataFrame(rows).to_csv(DIRECTORY/'current_missingness_audit.csv', index=False)

    # The raw pipeline validator and public application boundary have different
    # responsibilities. Check the actual application before labelling a UI bug.
    checks = []
    for name, value in [('num_dependents', .5), ('months_in_current_job', 12.5),
                        ('num_late_payments_24m', .25), ('num_existing_credit_lines', True)]:
        record = {**FINAL_EXAMPLES['Approved example'], name: value}
        pipeline_accepts = True
        try:
            _validate_inputs(pd.DataFrame([record]))
        except ValueError:
            pipeline_accepts = False
        try:
            assess(record)
        except ValueError as error:
            app_accepts = False
            message = str(error)
        else:
            app_accepts = True
            message = ''
        assert not app_accepts
        checks.append(dict(field=name, value=value, raw_pipeline_accepts=pipeline_accepts,
                           application_accepts=app_accepts, application_error=message))
    (DIRECTORY/'validation_boundaries.json').write_text(json.dumps(dict(
        checks=checks, predictor_refitted=False, live_app_changed=False, reserved_test_used=False,
        interpretation='Whole-number and boolean checks exist at the application boundary. Direct pipeline callers must respect its schema; this is not an observed customer-interface failure.'), indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))
    print('All four invalid-count/boolean records were rejected by the current application boundary.')


if __name__ == '__main__':
    main()
