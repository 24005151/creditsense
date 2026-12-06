"""Experiment 4: every helpful change combined, run through each model type.

Combined features: the selected model's inputs, plus income / regional median and (expenses + new repayment) /
monthly income, minus num_existing_credit_lines and years_at_current_address. Every change was chosen after looking
at results on these same development rows, so the combined results are optimistic; only new data could confirm them.
Run from the project folder: python experiments/post_freeze_checks/exp4_combined_models.py [--quick]
"""
from common import Spec, TARGET, compare, fit, load_development, passes_constraint, standard_args, write_report

COMBINED = dict(region_income="add", extras=("outgoings_to_income",),
                drop=("num_existing_credit_lines", "years_at_current_address"))

SPECS = [
    Spec("baseline", note="The selected EBM (old), current features."),
    Spec("EBM, combined features", **COMBINED, note="New EBM; keeps the one-input-per-term constraint."),
    Spec("EBM + 10 pairs, current features", interactions=10, note="Breaks the constraint."),
    Spec("EBM + 10 pairs, combined features", interactions=10, **COMBINED, note="Breaks the constraint."),
    Spec("logistic, current features", model="logistic", note="The project's original logistic settings."),
    Spec("logistic, combined features", model="logistic", **COMBINED),
    Spec("boosting, current features", model="boosting", note="scikit-learn defaults, not the project's tuned version."),
    Spec("boosting, combined features", model="boosting", **COMBINED),
]


def main(seeds, jobs):
    print("Experiment 4: combined changes, each model type")
    train = load_development()
    detail, summary = compare(train, SPECS, seeds, jobs)
    check = passes_constraint(fit(SPECS[1], train, train[TARGET]))
    extra = (f"## Interpretability test for the new EBM (fitted on all 4,800 development rows)\n\n"
             f"- Terms: {check['terms']}; single-input terms only: {check['single_input_terms']}; "
             f"direction rules followed: {check['directions_followed']}; passed: {check['passed']}.")
    write_report("exp4_combined_models", "Experiment 4: combined changes, each model type",
                 "Every model is compared with the selected EBM on the same fold splits.", summary, detail, extra)


if __name__ == "__main__":
    args, seeds = standard_args(__doc__)
    main(seeds, args.jobs)
