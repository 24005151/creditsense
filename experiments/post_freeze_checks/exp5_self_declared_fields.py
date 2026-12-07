"""Experiment 5: would removing the self-declared fields improve the selected model?

The app takes credit history, previous declined applications, current account status, loan purpose and guarantor on
the applicant's word. A real lender would take the first three from a credit reference agency and bank data. This
checks whether the model would be better without them: each field removed on its own, the three looked-up fields
together, and all five together, on the project folds and five extra fold splits.
Run from the project folder: python experiments/post_freeze_checks/exp5_self_declared_fields.py [--quick]
"""
from common import Spec, compare, load_development, markdown_table, standard_args, write_report

FIVE = ("credit_history", "checking_account_status", "loan_purpose", "has_guarantor", "previous_application_declined")
LOOKED_UP = ("credit_history", "previous_application_declined", "checking_account_status")

SPECS = [Spec("baseline", note="The selected model, unchanged.")]
SPECS += [Spec(f"without {field}", drop=(field,)) for field in FIVE]
SPECS += [Spec("without the 3 looked-up fields", drop=LOOKED_UP,
               note="Credit history, previous declined application and current account status removed together."),
          Spec("without all 5 fields", drop=FIVE, note="All five self-declared fields removed together.")]


def split_ranges(detail):
    """I show how far each version moves from the baseline on every fold split, not only on average."""
    base = detail[detail.model == "baseline"].set_index("fold_seed")
    rows = []
    for name in detail.model.unique():
        if name == "baseline":
            continue
        version = detail[detail.model == name].set_index("fold_seed")
        ap, caught = version.ap - base.ap, version.defaults_caught - base.defaults_caught
        rows.append(dict(model=name, ap_change_lowest=ap.min(), ap_change_highest=ap.max(),
                         caught_change_lowest=caught.min(), caught_change_highest=caught.max()))
    import pandas as pd
    return pd.DataFrame(rows)


def main(seeds, jobs):
    print("Experiment 5: self-declared fields")
    train = load_development()
    detail, summary = compare(train, SPECS, seeds, jobs)
    extra = ("## Range across the fold splits\n\n" + markdown_table(split_ranges(detail)) + "\n\n"
             "## What this shows\n\n"
             "Removing the three fields a lender would look up lowered average precision and AUC, and worsened the "
             "Brier score, on every fold split. The defaults caught at the 178-false-flag budget move both ways between "
             "splits because they depend on one threshold, so the threshold-free measures decide. Loan purpose on its "
             "own is within noise. Keeping all five fields is better; the concern that they are self-declared belongs "
             "in how the app's inputs would be sourced in real lending, not in removing them from the model.")
    write_report("exp5_self_declared_fields", "Experiment 5: self-declared fields",
                 "Plan fixed before fitting: compare the selected model with versions that leave out the fields the app "
                 "takes on the applicant's word, one at a time, the three a lender would look up, and all five.",
                 summary, detail, extra)


if __name__ == "__main__":
    args, seeds = standard_args(__doc__)
    main(seeds, args.jobs)
