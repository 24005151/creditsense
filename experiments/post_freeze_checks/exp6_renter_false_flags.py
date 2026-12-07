"""Experiment 6: the cut-off trade-off, and whether renters who would repay can be declined less often.

My frozen 55% cut-off catches 42% of defaults. A 30% cut-off is where a lender for whom a default costs two to three
times the profit on a repaid loan would sit (it is also where Youden's index and F1 peak). On development data it
catches about 71% of defaults, but it declines about 31% of renters who repaid against 9% of mortgage holders.

I compare three ways of scoring, each trained on the same folds with the same EBM settings and monotone directions:
- baseline: the selected model, unchanged;
- reweighed: training rows weighted so that housing and default are independent in the weighted data
  (Kamiran and Calders, 2012); housing is used only to set the weights;
- housing controlled: housing is a training input, so the other inputs no longer stand in for it, and its term is
  removed when scoring, which gives everyone the average housing effect (Pope and Sydnor, 2011);
- both together;
and, as a reference only, the baseline with a separate cut-off for renters, which uses housing in the decision.

Each is judged at the fixed 30% cut-off, at the cut-off that gives the same number of false flags as the baseline
at 30%, and at my project budget of 178 false flags (5% of non-defaults), so that a method cannot look fairer simply
by declining fewer people. On the project folds I also tabulate the current model at other cut-offs, the cut-offs
standard rules would choose, and the housing-controlled model at fixed cut-offs.
Run from the project folder: python experiments/post_freeze_checks/exp6_renter_false_flags.py [--quick]
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (EBM_PARAMETERS, LOWERS_RISK, RAISES_RISK, RANDOM_STATE, TARGET, Spec, build,
                    cutoff_for_budget, folds, held_out_scores, load_development, markdown_table, monotonize,
                    output_dir, standard_args)

CUTOFF = 0.30
HOUSING = ("Mortgage", "Owner", "Renting")  # Living with family is the reference level


def housing_columns(frame):
    return np.column_stack([frame["housing_status"].eq(level).to_numpy(dtype=float) for level in HOUSING])


def reweighing(groups, labels):
    """Weights that make housing and default independent in the weighted fitting rows (Kamiran and Calders, 2012)."""
    weights = np.empty(len(labels))
    for group in np.unique(groups):
        for label in (0, 1):
            rows = (groups == group) & (labels == label)
            if rows.any():
                weights[rows] = (groups == group).mean() * (labels == label).mean() / rows.mean()
    return weights


def fit_reweighed(fit_rows):
    weights = reweighing(fit_rows["housing_status"].to_numpy(), fit_rows[TARGET].to_numpy())
    return monotonize(build(Spec("baseline")).fit(fit_rows, fit_rows[TARGET], model__sample_weight=weights))


def fit_housing_controlled(fit_rows, weights=None):
    """The selected model's preparation and settings, with three housing columns added as training inputs."""
    from interpret.glassbox import ExplainableBoostingClassifier

    preparation = build(Spec("baseline")).named_steps["preprocessing"]
    prepared = preparation.fit_transform(fit_rows)
    names = [name.split("__", 1)[1] for name in preparation.get_feature_names_out()]
    model = ExplainableBoostingClassifier(**EBM_PARAMETERS).fit(np.hstack([prepared, housing_columns(fit_rows)]),
                                                                 fit_rows[TARGET], sample_weight=weights)
    for index, name in enumerate(names):
        if tuple(model.term_features_[index]) != (index,):
            raise ValueError("Each single-input term must use exactly one input, in input order.")
        if name in RAISES_RISK or name in LOWERS_RISK:
            model.monotonize(index, increasing=name in RAISES_RISK, passthrough=0.0)
    return preparation, model, len(names)


def score_housing_controlled(fitted, rows):
    """Score without the housing terms: they are centred, so leaving them out gives everyone the average effect."""
    preparation, model, kept = fitted
    terms = model.eval_terms(np.hstack([preparation.transform(rows), housing_columns(rows)]))
    log_odds = float(np.ravel(model.intercept_)[0]) + terms[:, :kept].sum(axis=1)
    return 1 / (1 + np.exp(-log_odds))


def _fold(method, train, fit_index, check_index):
    fit_rows, check_rows = train.iloc[fit_index], train.iloc[check_index]
    if method == "reweighed":
        return check_index, fit_reweighed(fit_rows).predict_proba(check_rows)[:, 1]
    weights = None
    if method == "reweighed and housing controlled":
        weights = reweighing(fit_rows["housing_status"].to_numpy(), fit_rows[TARGET].to_numpy())
    return check_index, score_housing_controlled(fit_housing_controlled(fit_rows, weights), check_rows)


def out_of_fold(method, train, seed, jobs):
    splits, _ = folds(train, seed)
    scores = np.full(len(train), np.nan)
    for check_index, fold_scores in Parallel(n_jobs=jobs)(delayed(_fold)(method, train, f, c) for f, c in splits):
        scores[check_index] = fold_scores
    if not np.isfinite(scores).all():
        raise RuntimeError("Every development row needs one held-out score.")
    return scores


def errors(train, declined):
    y = train[TARGET].to_numpy()
    repaid = y == 0

    def declined_share(column, value):
        rows = train[column].eq(value).to_numpy() & repaid
        return declined[rows].mean() * 100

    approved = ~declined
    return dict(declined=declined.mean() * 100, defaults_caught=int((declined & (y == 1)).sum()),
                recall=(declined & (y == 1)).sum() / (y == 1).sum() * 100,
                false_flags=int((declined & repaid).sum()), false_flag_rate=declined[repaid].mean() * 100,
                renters_repaid_declined=int((declined & repaid & train["housing_status"].eq("Renting").to_numpy()).sum()),
                renters_rate=declined_share("housing_status", "Renting"),
                mortgage_rate=declined_share("housing_status", "Mortgage"),
                gap_renting_minus_mortgage=declined_share("housing_status", "Renting") - declined_share("housing_status", "Mortgage"),
                gap_female_minus_male=declined_share("sex", "Female") - declined_share("sex", "Male"),
                bad_rate_in_approved=(approved & (y == 1)).sum() / approved.sum() * 100)


def matched_cutoff(scores, labels, false_flags):
    """The cut-off giving the same number of false flags as the baseline at 30%."""
    return float(np.sort(scores[labels == 0])[::-1][false_flags - 1])


def evaluate(train, seed, scores):
    y = train[TARGET].to_numpy()
    rows = []
    base = scores["baseline"]
    target_false_flags = int(((base >= CUTOFF) & (y == 0)).sum())
    budget = int((y == 0).sum()) * 5 // 100  # the project's 178 false flags
    for method, s in scores.items():
        common = dict(fold_seed=seed, method=method, ap=average_precision_score(y, s), auc=roc_auc_score(y, s))
        rows.append(dict(common, rule="fixed 30% cut-off", cutoff=CUTOFF, **errors(train, s >= CUTOFF)))
        cut = matched_cutoff(s, y, target_false_flags)
        rows.append(dict(common, rule="same false flags as baseline at 30%", cutoff=cut, **errors(train, s >= cut)))
        cut = cutoff_for_budget(s, y, budget)
        rows.append(dict(common, rule="project budget: 178 false flags", cutoff=cut, **errors(train, s >= cut)))
    # Reference only: a separate renter cut-off on the baseline scores, set so that renters who repaid are declined
    # at the baseline's overall false-flag rate, with everyone else at 30%. It uses housing in the decision itself.
    renters = train["housing_status"].eq("Renting").to_numpy()
    overall = ((base >= CUTOFF) & (y == 0)).sum() / (y == 0).sum()
    renter_cut = float(np.quantile(base[renters & (y == 0)], 1 - overall))
    declined = np.where(renters, base >= renter_cut, base >= CUTOFF)
    rows.append(dict(fold_seed=seed, method="separate renter cut-off (reference)", ap=np.nan, auc=np.nan,
                     rule="renters at their own cut-off (shown), others 30%", cutoff=renter_cut,
                     **errors(train, declined)))
    return rows


def operating_points(train, scores):
    """On the project folds: the current model at other cut-offs and where standard rules would put the cut-off, and
    the housing-controlled model at fixed cut-offs. Cost rules pick the cut-off with the lowest cost when a default
    costs r times the profit lost by declining someone who would repay."""
    y = train[TARGET].to_numpy()
    base, controlled = scores["baseline"], scores["housing controlled"]
    candidates = np.unique(np.round(base, 4))

    def cost(t, r):
        declined = base >= t
        return r * (~declined & (y == 1)).sum() + (declined & (y == 0)).sum()

    def youden(t):
        declined = base >= t
        return (declined & (y == 1)).sum() / (y == 1).sum() - (declined & (y == 0)).sum() / (y == 0).sum()

    def f1(t):
        declined = base >= t
        tp = (declined & (y == 1)).sum()
        return 2 * tp / (2 * tp + (declined & (y == 0)).sum() + (~declined & (y == 1)).sum())

    rules = [("current model", "frozen cut-off (5% budget)", 0.5499752098111433)]
    for share in (0.025, 0.10, 0.20, 0.30):
        rules.append(("current model", f"{share:.1%} false-flag budget",
                      cutoff_for_budget(base, y, int(round((y == 0).sum() * share)))))
    rules.append(("current model", "Youden's index", float(max(candidates, key=youden))))
    rules.append(("current model", "best F1", float(max(candidates, key=f1))))
    for r in (1, 2, 3, 5):
        rules.append(("current model", f"lowest cost if a default costs {r}x", float(min(candidates, key=lambda t: cost(t, r)))))
    for t in (0.55, 0.45, 0.40, 0.35, 0.30):
        rules.append(("current model", f"fixed {t:.0%} cut-off", t))
    for t in (0.55, 0.45, 0.40, 0.35, 0.30):
        rules.append(("housing controlled", f"fixed {t:.0%} cut-off", t))
    table = []
    for method, rule, cut in rules:
        s = base if method == "current model" else controlled
        table.append(dict(method=method, rule=rule, cutoff=cut, **errors(train, s >= cut)))
    return pd.DataFrame(table)[["method", "rule", "cutoff", "declined", "defaults_caught", "recall", "false_flags",
                                "false_flag_rate", "renters_repaid_declined", "renters_rate", "mortgage_rate",
                                "gap_renting_minus_mortgage", "bad_rate_in_approved"]]


def main(seeds, jobs):
    print("Experiment 6: the cut-off trade-off and renters wrongly declined")
    train = load_development()
    detail, points = [], None
    for seed in seeds:
        scores = {"baseline": held_out_scores(Spec("baseline"), train, seed, jobs)}
        for method in ("reweighed", "housing controlled", "reweighed and housing controlled"):
            scores[method] = out_of_fold(method, train, seed, jobs)
            print(f"  {method} (folds {seed}) done", flush=True)
        detail += evaluate(train, seed, scores)
        if seed == RANDOM_STATE:
            points = operating_points(train, scores)
    detail = pd.DataFrame(detail)
    columns = ["method", "rule", "cutoff", "ap", "auc", "declined", "defaults_caught", "recall", "false_flags",
               "false_flag_rate", "renters_repaid_declined", "renters_rate", "mortgage_rate",
               "gap_renting_minus_mortgage", "gap_female_minus_male", "bad_rate_in_approved"]
    summary = detail.groupby(["method", "rule"], sort=False)[columns[2:]].mean().reset_index()[columns]
    project = detail[detail.fold_seed == RANDOM_STATE][columns]
    folder = output_dir("exp6_renter_false_flags")
    detail.to_csv(folder / "per_split.csv", index=False)
    summary.to_csv(folder / "summary.csv", index=False)
    points.to_csv(folder / "operating_points.csv", index=False)
    text = ("# Experiment 6: the cut-off trade-off and renters wrongly declined\n\n" + __doc__.split("Run from")[0].strip()
            + "\n\nRates are percentages of the people in each group who repaid (declined is a percentage of all "
            "applicants); gaps are in percentage points.\n\n"
            f"## Operating points on the project folds (seed {RANDOM_STATE})\n\n{markdown_table(points, 3)}\n\n"
            f"## Project folds (seed {RANDOM_STATE})\n\n{markdown_table(project, 3)}\n\n"
            f"## Average over {len(seeds)} fold split{'s' if len(seeds) > 1 else ''}\n\n{markdown_table(summary, 3)}\n\n"
            "## What this shows\n\n"
            "Lowering the cut-off catches more defaults only by declining more people who would repay, and renters bear "
            "most of the extra declines, so no cut-off meets both halves of the lender's aim. At my 178-false-flag budget, "
            "controlling for housing in training caught about the same defaults as the current model while declining "
            "fewer renters who repaid on every fold split, at about 0.004 lower average precision; reweighing narrowed the "
            "gap further but caught fewer defaults on every split. None removes the gap: within these data renters default "
            "more, and the inputs cannot pick out those who would repay. Both methods use housing in training, which this "
            "assessment treats as protected, so adopting either would need legal review and validation on new applicants.\n\n"
            "_Development data only. The reserved test set was not used. The frozen model, its 55% cut-off and the app "
            "are unchanged; nothing here is adopted._\n")
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(f"Wrote {folder / 'report.md'}")


if __name__ == "__main__":
    args, seeds = standard_args(__doc__)
    main(seeds, args.jobs)
