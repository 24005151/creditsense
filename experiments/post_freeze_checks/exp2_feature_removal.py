"""Experiment 2: would removing low-value inputs improve the selected model?

Part A (descriptive): remove each of the 23 inputs on its own (20 columns, a categorical column as a whole, plus the
three ratios) on the project folds. Choosing removals from these same results would flatter them.
Part B (the fair test): inside each fold, rank inputs by the model's term importance using the training part only,
drop the weakest 3, 5 or 8, refit and score the held-out part. Repeated on the extra fold splits.
Part C: remove years_at_current_address and num_dependents (weak inputs that partly reveal housing and marital
status), singly and together, and compare the false-flag gaps by sex and housing status.
Run from the project folder: python experiments/post_freeze_checks/exp2_feature_removal.py [--quick]
"""
from collections import Counter

import numpy as np
import pandas as pd

from common import (AFFORDABILITY, BINARY_COLUMNS, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, RANDOM_STATE, RATIO_COLUMNS,
                    TARGET, Spec, compare, evaluate, fit, folds, held_out_scores, input_names, load_development,
                    markdown_table, standard_args, summarise, write_report)

UNITS = NUMERIC_COLUMNS + RATIO_COLUMNS + [AFFORDABILITY] + BINARY_COLUMNS + CATEGORICAL_COLUMNS
DROP_COUNTS = (3, 5, 8)


def unit_of(name):
    if name in UNITS:
        return name
    return next(c for c in CATEGORICAL_COLUMNS if name.startswith(c + "_"))


def _nested_fold(X, y, fit_rows, check_rows):
    base = fit(Spec("baseline"), X.iloc[fit_rows], y.iloc[fit_rows])
    importance = {}
    for name, value in zip(input_names(base), base.named_steps["model"].term_importances()):
        importance[unit_of(name)] = importance.get(unit_of(name), 0.0) + float(value)
    weakest = [unit for unit, _ in sorted(importance.items(), key=lambda kv: kv[1])]
    out = {}
    for k in DROP_COUNTS:
        model = fit(Spec(f"drop_weakest_{k}", drop=tuple(weakest[:k])), X.iloc[fit_rows], y.iloc[fit_rows])
        out[k] = (weakest[:k], model.predict_proba(X.iloc[check_rows])[:, 1])
    return check_rows, out


def main(seeds, jobs):
    from joblib import Parallel, delayed

    print("Experiment 2: feature removal")
    train = load_development()
    y = train[TARGET]

    # Part A: one input removed at a time, project folds only.
    specs = [Spec("baseline", note="The selected model, unchanged.")] + [
        Spec(f"without {unit}", drop=(unit,)) for unit in UNITS]
    detail_a, summary_a = compare(train, specs, (RANDOM_STATE,), jobs)
    summary_a = summary_a.sort_values("auc_change", ascending=False)
    table_a = summary_a[["model", "auc", "ap", "brier", "auc_change", "ap_change", "brier_change", "caught_change"]]

    # Part B: weakest inputs chosen inside each fold.
    rows, dropped = [], {k: Counter() for k in DROP_COUNTS}
    for seed in seeds:
        rows.append(dict(model="baseline", fold_seed=seed,
                         **evaluate(train, held_out_scores(Spec("baseline"), train, seed, jobs))))
        splits, _ = folds(train, seed)
        scores = {k: np.full(len(train), np.nan) for k in DROP_COUNTS}
        for check_rows, out in Parallel(n_jobs=jobs)(delayed(_nested_fold)(train, y, f, c) for f, c in splits):
            for k, (units, fold_scores) in out.items():
                scores[k][check_rows] = fold_scores
                dropped[k].update(units)
        for k in DROP_COUNTS:
            rows.append(dict(model=f"drop_weakest_{k}", fold_seed=seed, **evaluate(train, scores[k])))
        print(f"  nested removal (folds {seed}) done", flush=True)
    detail_b = pd.DataFrame(rows)
    notes = {"baseline": "The selected model, unchanged."}
    notes.update({f"drop_weakest_{k}": "Most often dropped: " + ", ".join(f"{u} ({n})" for u, n in dropped[k].most_common(6))
                  for k in DROP_COUNTS})
    summary_b = summarise(detail_b, notes)

    # Part C: the two weak inputs that partly reveal audit attributes, removed singly and together.
    proxy_specs = [Spec("baseline", note="The selected model, unchanged."),
                   Spec("without years_at_current_address", drop=("years_at_current_address",),
                        note="Second-strongest single proxy for housing status in the project's proxy check."),
                   Spec("without num_dependents", drop=("num_dependents",),
                        note="Strongest single proxy for marital status in the project's proxy check."),
                   Spec("without both", drop=("years_at_current_address", "num_dependents"),
                        note="Chosen after Part A, so its scores are flattered by that choice.")]
    detail_c, summary_c = compare(train, proxy_specs, seeds, jobs)
    table_c = summary_c[["model", "auc", "ap", "brier", "defaults_caught", "auc_change", "ap_change",
                         "gap_female_minus_male_project_folds", "gap_renting_minus_mortgage_project_folds"]]

    extra = ("## Part A: one input removed at a time (project folds only, descriptive)\n\n"
             + markdown_table(table_a) + "\n\nThe defaults-caught count moves a lot with small score changes, so "
             "judge by AUC, average precision and Brier score.\n\n"
             "## Part C: removing weak proxy inputs, and what it does to the audited gaps\n\n"
             "Both inputs add little to accuracy and partly reveal an audit attribute, so removing them might be "
             "expected to narrow the gaps. The main housing proxy is the expenses-to-income ratio, which is the "
             "model's most valuable input.\n\n" + markdown_table(table_c))
    write_report("exp2_feature_removal", "Experiment 2: feature removal",
                 "Part B, the fair test, is in the main table: the weakest inputs were chosen inside each fold from "
                 "its training part, so the held-out rows never influenced which inputs were dropped. Counts in the "
                 "notes are out of all fold fits.", summary_b, pd.concat([detail_a, detail_b, detail_c]), extra)


if __name__ == "__main__":
    args, seeds = standard_args(__doc__)
    main(seeds, args.jobs)
