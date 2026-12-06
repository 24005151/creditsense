"""Experiment 3: can new features built from existing columns improve the selected model?

An EBM bins each input, so rescaling or log-transforming one column cannot change what it learns; only features that
combine two or more columns can add information. Six candidates were fixed before fitting. A seventh,
outgoings_to_income, was added afterwards because the strongest automatic pair was expenses ratio x repayment ratio,
so its result is flattered by that choice. The 10-pair model is a reference for how much combined signal exists.
Run from the project folder: python experiments/post_freeze_checks/exp3_new_features.py [--quick]
"""
from common import Spec, compare, fit, load_development, input_names, standard_args, write_report, TARGET

PLANNED = ("residual_monthly_income", "total_debt_to_income", "loan_to_income", "savings_months_cover",
           "savings_to_loan", "late_per_credit_line")
DESCRIPTIONS = {
    "residual_monthly_income": "Monthly income minus expenses minus the new repayment (GBP left over).",
    "total_debt_to_income": "(Existing debt + new loan) / annual income.",
    "loan_to_income": "New loan / annual income.",
    "savings_months_cover": "Savings / monthly expenses (months of outgoings covered).",
    "savings_to_loan": "Savings / new loan.",
    "late_per_credit_line": "Late payments / open credit lines (at least 1).",
}

SPECS = ([Spec("baseline", note="The selected model, unchanged.")]
         + [Spec(f"add {name}", extras=(name,), note=DESCRIPTIONS[name]) for name in PLANNED]
         + [Spec("add all six", extras=PLANNED, note="All six planned features together."),
            Spec("add outgoings_to_income", extras=("outgoings_to_income",),
                 note="(Expenses + new repayment) / monthly income. Added AFTER seeing the pair results."),
            Spec("10 automatic pairs (reference)", interactions=10,
                 note="Reference only: breaks the one-input-per-term constraint.")])


def main(seeds, jobs):
    print("Experiment 3: new features")
    train = load_development()
    detail, summary = compare(train, SPECS, seeds, jobs)
    pairs_model = fit(SPECS[-1], train, train[TARGET])
    model = pairs_model.named_steps["model"]
    names = input_names(pairs_model)
    importance = model.term_importances()
    pairs = sorted(((importance[i], " x ".join(names[j] for j in f)) for i, f in enumerate(model.term_features_)
                    if len(f) == 2), reverse=True)
    extra = ("## Pairs chosen by the reference model (fitted on all 4,800 development rows)\n\n"
             + "\n".join(f"- {name} (importance {value:.3f})" for value, name in pairs))
    write_report("exp3_new_features", "Experiment 3: new features from existing columns",
                 "Each feature is added to the selected model and fitted with the same settings and direction rules.",
                 summary, detail, extra)


if __name__ == "__main__":
    args, seeds = standard_args(__doc__)
    main(seeds, args.jobs)
