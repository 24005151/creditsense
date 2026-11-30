"""Pure helpers for the learning-curve study: slices, metrics, the fitting loop, summaries and the report.

Nothing here imports scikit-learn or InterpretML, so the arithmetic can be tested anywhere; run.py supplies the models.
"""
import math
import time
import warnings

import numpy as np
import pandas as pd

from experiments.operating_points.run import caught_within, frontier

SEED_BASE = 20261127  # slice seeds are SEED_BASE + 100 x fold + draw


def subsample_seed(fold, draw):
    """One recorded seed for each fold and draw."""
    return SEED_BASE + 100 * int(fold) + int(draw)


def nested_subsets(labels, train_positions, fractions, seed):
    """Class-stratified slices of one training fold.

    Defaults and non-defaults are each shuffled once, and every fraction keeps the first ceil(fraction x class size) rows of
    each class, so a smaller slice always sits inside a larger one. Positions come back sorted, the same order as the fold.
    """
    train_positions = np.asarray(train_positions, dtype=int)
    if len(np.unique(train_positions)) != len(train_positions):
        raise ValueError("Training positions must be unique.")
    local = np.asarray(labels)[train_positions]
    if set(np.unique(local).tolist()) != {0, 1}:
        raise ValueError("A training fold needs both classes.")
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(train_positions[local == value]) for value in (0, 1)]
    slices = {}
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Fractions must be above 0 and at most 1.")
        kept = [rows[: int(math.ceil(fraction * len(rows)))] for rows in shuffled]
        slices[fraction] = np.sort(np.concatenate(kept))
    return slices


def average_precision(label, score):
    """Average precision as scikit-learn defines it: precision at each distinct score, weighted by the rise in recall.
    Tied scores count as one threshold, which matters for the depth-3 tree."""
    label = np.asarray(label, dtype=float)
    score = np.asarray(score, dtype=float)
    positives = label.sum()
    if positives == 0:
        raise ValueError("Average precision needs at least one default.")
    order = np.argsort(-score, kind="mergesort")
    ordered_score, ordered_label = score[order], label[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_score)), len(ordered_score) - 1]  # last row of each run of equal scores
    hits = np.cumsum(ordered_label)[ends]
    precision, recall = hits / (ends + 1), hits / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(label, score):
    """ROC AUC from average ranks, so a tie counts as half."""
    label = np.asarray(label)
    ranks = pd.Series(np.asarray(score, dtype=float)).rank(method="average").to_numpy()
    positives, negatives = int((label == 1).sum()), int((label == 0).sum())
    return float((ranks[label == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def score_metrics(label, score):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=float)
    if not np.isfinite(score).all() or (score < 0).any() or (score > 1).any():
        raise ValueError("Probabilities must be finite and between 0 and 1.")
    clipped = np.clip(score, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return {"average_precision": average_precision(label, score), "roc_auc": roc_auc(label, score),
            "brier": float(np.mean((score - label) ** 2)),
            "log_loss": float(-np.mean(label * np.log(clipped) + (1 - label) * np.log(1 - clipped)))}


def compare_with_saved(probability, saved, tolerance, name):
    """Largest difference from the saved out-of-fold scores; stop if it is above the tolerance (None only records it)."""
    saved = np.asarray(saved, dtype=float)
    if np.isnan(saved).any():
        raise ValueError(f"Saved scores for {name} are missing for some held-out rows.")
    difference = float(np.max(np.abs(np.asarray(probability, dtype=float) - saved)))
    if tolerance is not None and difference > tolerance:
        raise ValueError(f"{name} does not reproduce its saved out-of-fold scores (largest difference {difference:.3e}). "
                         "Check that the package versions match requirements.txt before trusting any result.")
    return difference


def run_curves(X, labels, folds, candidates, fractions, draws, fit, on_full_fold=None, log=None):
    """Fit every candidate on every slice of every training fold and score the held-out fold.

    candidates maps a name to the list of model series it averages (one for most models, three seeds for the network).
    fit(series, X, y) returns a fitted model with predict_proba. on_full_fold(fold, validation_positions, scores) runs after
    the full-fold fits, so the caller can check them before the slower slices. Returns one row per candidate, fold,
    fraction, draw and partition, and the held-out scores pooled over the folds for each candidate, fraction and draw.
    """
    log = log or (lambda message: print(message, flush=True))
    labels = np.asarray(labels, dtype=int)
    folds = np.asarray(folds)
    if not len(X) == len(labels) == len(folds):
        raise ValueError("Inputs, labels and folds must have one entry per row.")
    y = pd.Series(labels, index=X.index)
    fractions = sorted({float(fraction) for fraction in fractions})
    if fractions[-1] != 1.0:
        raise ValueError("The full training fold (fraction 1.0) must be included.")
    smaller = [fraction for fraction in fractions if fraction < 1.0]
    rows, pooled, started = [], {}, time.monotonic()
    for fold in sorted(np.unique(folds).tolist()):
        train, validation = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        plan = [(1.0, 0, train)]
        for draw in range(draws):
            plan += [(fraction, draw, positions)
                     for fraction, positions in nested_subsets(labels, train, smaller, subsample_seed(fold, draw)).items()]
        for fraction, draw, positions in plan:
            held_out = {}
            for name, members in candidates.items():
                fitting_X, fitting_y = X.iloc[positions], y.iloc[positions]
                validation_scores, training_scores, seconds, messages = [], [], 0.0, []
                for series in members:
                    began = time.monotonic()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model = fit(series, fitting_X, fitting_y)
                    seconds += time.monotonic() - began
                    messages += [str(warning.message) for warning in caught]
                    if list(getattr(model, "classes_", [0, 1])) != [0, 1]:
                        raise ValueError(f"{series} must predict the classes 0 and 1 in that order.")
                    validation_scores.append(model.predict_proba(X.iloc[validation])[:, 1])
                    training_scores.append(model.predict_proba(fitting_X)[:, 1])
                probability = np.mean(validation_scores, axis=0)
                held_out[name] = probability
                pooled.setdefault((name, fraction, draw), np.full(len(labels), np.nan))[validation] = probability
                for partition, scored, score in (("training", positions, np.mean(training_scores, axis=0)),
                                                 ("validation", validation, probability)):
                    rows.append({"candidate": name, "fold": int(fold), "fraction": fraction, "draw": draw,
                                 "partition": partition, "fitting_rows": len(positions),
                                 "fitting_defaults": int(labels[positions].sum()), "scored_rows": len(scored),
                                 **score_metrics(labels[scored], score), "fit_seconds": seconds,
                                 "warnings": len(messages), "warning_messages": " | ".join(sorted(set(messages)))})
            if fraction == 1.0 and on_full_fold is not None:
                on_full_fold(int(fold), validation, held_out)
        log(f"Fold {fold}: {len(plan)} slices fitted; {time.monotonic() - started:.0f}s so far")
    incomplete = [key for key, values in pooled.items() if np.isnan(values).any()]
    if incomplete:
        raise ValueError(f"Some held-out scores are missing, for example {incomplete[0]}.")
    return pd.DataFrame(rows), pooled


def pooled_metrics(pooled, labels, fit_rows, caps):
    """Metrics over all held-out scores for each candidate, fraction and draw, and the defaults caught within each cap."""
    labels = np.asarray(labels, dtype=int)
    validation = fit_rows[fit_rows.partition.eq("validation")]
    sizes = validation.groupby(["candidate", "fraction", "draw"]).fitting_rows.mean()
    rows = []
    for (name, fraction, draw), probability in pooled.items():
        steps = frontier(probability, labels)
        row = {"candidate": name, "fraction": fraction, "draw": draw, "rows": float(sizes.loc[(name, fraction, draw)]),
               **score_metrics(labels, probability)}
        row.update({f"caught_at_{key}": caught_within(steps, cap)[0] for key, cap in caps.items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["candidate", "fraction", "draw"]).reset_index(drop=True)


def curve_summary(pooled_table, fit_rows):
    """One row per candidate and fraction: pooled results averaged over the draws, and the fold-level training gap."""
    fold_ap = (fit_rows.groupby(["candidate", "fraction", "partition"]).average_precision.mean()
               .unstack("partition").rename(columns={"training": "training_fold_ap", "validation": "validation_fold_ap"}))
    summary = pooled_table.groupby(["candidate", "fraction"]).agg(
        rows=("rows", "mean"), draws=("draw", "nunique"), pooled_ap=("average_precision", "mean"),
        pooled_ap_sd=("average_precision", "std"), roc_auc=("roc_auc", "mean"), brier=("brier", "mean"),
        log_loss=("log_loss", "mean"), caught_at_5pct=("caught_at_5pct", "mean"), caught_at_1pct=("caught_at_1pct", "mean"))
    summary = summary.join(fold_ap)
    summary["training_gap"] = summary.training_fold_ap - summary.validation_fold_ap
    return summary.reset_index()


def doubling_steps(fractions):
    fractions = sorted(fractions)
    return [(low, high) for low in fractions for high in fractions if math.isclose(high, 2 * low)]


def fold_level(fit_rows, metric="average_precision"):
    """Held-out metric for each candidate, fraction and fold, averaged over the draws."""
    return fit_rows[fit_rows.partition.eq("validation")].groupby(["candidate", "fraction", "fold"])[metric].mean()


def doubling_gains(summary, fit_rows, fractions):
    """What each doubling of training rows changed, pooled and fold by fold."""
    per_fold = fold_level(fit_rows)
    rows = []
    for name in summary.candidate.unique():
        curve = summary[summary.candidate.eq(name)].set_index("fraction")
        for low, high in doubling_steps(fractions):
            changes = (per_fold.loc[(name, high)] - per_fold.loc[(name, low)]).to_numpy()
            rows.append({"candidate": name, "from_fraction": low, "to_fraction": high,
                         "from_rows": curve.loc[low, "rows"], "to_rows": curve.loc[high, "rows"],
                         "pooled_ap_change": curve.loc[high, "pooled_ap"] - curve.loc[low, "pooled_ap"],
                         "caught_at_5pct_change": curve.loc[high, "caught_at_5pct"] - curve.loc[low, "caught_at_5pct"],
                         "caught_at_1pct_change": curve.loc[high, "caught_at_1pct"] - curve.loc[low, "caught_at_1pct"],
                         "fold_change_mean": float(changes.mean()), "fold_change_sd": float(changes.std(ddof=1)),
                         "folds_higher": int((changes > 0).sum()), "folds": len(changes),
                         "fold_changes": " ".join(f"{change:+.4f}" for change in changes)})
    return pd.DataFrame(rows)


def model_differences(pooled_table, fit_rows, reference):
    """Each candidate minus the reference at every size, paired by draw (pooled) and by fold."""
    if reference not in set(pooled_table.candidate):
        return pd.DataFrame()
    ap = pooled_table.pivot_table(index=["fraction", "draw"], columns="candidate", values="average_precision")
    caught = pooled_table.pivot_table(index=["fraction", "draw"], columns="candidate", values="caught_at_5pct")
    per_fold = fold_level(fit_rows).unstack("candidate")
    rows = []
    for name in [column for column in ap.columns if column != reference]:
        for fraction in sorted(ap.index.get_level_values("fraction").unique()):
            changes = (per_fold.loc[fraction, name] - per_fold.loc[fraction, reference]).to_numpy()
            rows.append({"candidate": name, "fraction": fraction,
                         "pooled_ap_difference": float((ap.loc[fraction, name] - ap.loc[fraction, reference]).mean()),
                         "caught_at_5pct_difference": float((caught.loc[fraction, name] - caught.loc[fraction, reference]).mean()),
                         "fold_difference_mean": float(changes.mean()), "fold_difference_sd": float(changes.std(ddof=1)),
                         "folds_ahead": int((changes > 0).sum()), "folds": len(changes)})
    return pd.DataFrame(rows)


def fit_power_law(sizes, scores, exponents=None):
    """Least-squares fit of score = a - b x rows^(-c) with b above 0.

    c is searched on a grid and a and b are solved exactly for each c. Returns None when only a falling curve fits.
    """
    sizes, scores = np.asarray(sizes, dtype=float), np.asarray(scores, dtype=float)
    if len(sizes) < 3:
        return None
    exponents = np.round(np.arange(0.05, 2.0001, 0.01), 2) if exponents is None else np.asarray(exponents, dtype=float)
    best = None
    for exponent in exponents:
        design = np.column_stack([np.ones_like(sizes), -sizes ** (-exponent)])
        (a, b), *_ = np.linalg.lstsq(design, scores, rcond=None)
        if b <= 0:
            continue
        error = float(np.sum((design @ np.array([a, b]) - scores) ** 2))
        if best is None or error < best["sse"]:
            best = {"a": float(a), "b": float(b), "c": float(exponent), "sse": error}
    if best is not None:
        best["c_at_search_edge"] = bool(math.isclose(best["c"], exponents[0]) or math.isclose(best["c"], exponents[-1]))
    return best


def power_law_value(fit, rows):
    return fit["a"] - fit["b"] * float(rows) ** (-fit["c"])


def extrapolation(summary, gains, targets):
    """Two estimates beyond the largest slice: the fitted power law, and the last doubling's gain repeated per doubling."""
    rows = []
    for name in summary.candidate.unique():
        curve = summary[summary.candidate.eq(name)].sort_values("rows")
        largest = curve.iloc[-1]
        last = gains[gains.candidate.eq(name) & np.isclose(gains.to_fraction, largest.fraction)]
        for metric in ("pooled_ap", "caught_at_5pct"):
            fit = fit_power_law(curve.rows, curve[metric])
            change = float(last[f"{metric}_change"].iloc[0]) if len(last) else np.nan
            row = {"candidate": name, "metric": metric, "largest_rows": largest.rows, "value_at_largest": largest[metric],
                   "last_doubling_change": change, "fit_a": np.nan, "fit_b": np.nan, "fit_c": np.nan, "fit_sse": np.nan,
                   "c_at_search_edge": np.nan}
            if fit is not None:
                row.update({"fit_a": fit["a"], "fit_b": fit["b"], "fit_c": fit["c"], "fit_sse": fit["sse"],
                            "c_at_search_edge": fit["c_at_search_edge"]})
            for target in targets:
                row[f"power_law_at_{target}"] = power_law_value(fit, target) if fit is not None else np.nan
                row[f"same_gain_per_doubling_at_{target}"] = largest[metric] + change * math.log2(target / largest.rows)
            rows.append(row)
    return pd.DataFrame(rows)


def _rows(value):
    return f"{value:,.0f}"


def write_report(summary, gains, differences, beyond, labels, reference, caps, targets, metadata):
    """A factual report: tables and the numbers behind them, without a verdict (the decision log gives that)."""
    names = [name for name in labels if name in set(summary.candidate)]
    fractions = sorted(summary.fraction.unique())
    size = summary.groupby("fraction").rows.mean()
    full = fractions[-1]

    def value(name, fraction, column):
        return summary[summary.candidate.eq(name) & np.isclose(summary.fraction, fraction)][column].iloc[0]

    def size_table(column, digits, note):
        header = ["| Training rows | " + " | ".join(labels[name] for name in names) + " |",
                  "| ---: | " + " | ".join("---:" for _ in names) + " |"]
        body = [f"| {_rows(size[fraction])} | " + " | ".join(f"{value(name, fraction, column):.{digits}f}" for name in names) + " |"
                for fraction in fractions]
        return ([note, ""] if note else []) + header + body

    reproduction = metadata["reproduction"]
    lines = ["# Would more training rows improve the models?", "", f"Run date: {metadata['run_date']}", "",
             "Development split only. Each model was refitted on nested, class-stratified slices of every training fold and scored "
             "on the held-out fold, with its data preparation fitted on the slice alone. The reserved split was not read, the saved "
             "model, cut-off and app were not changed, and nothing here is adopted.", "",
             "## What I ran", "",
             f"The same five folds as every earlier study. Slices of {', '.join(_rows(size[f]) for f in fractions)} training rows "
             f"(fractions {', '.join(f'{f:g}' for f in fractions)} of each training fold), with {metadata['draws']} random draws of every "
             f"slice below the full fold. {metadata['fits']} model fits took {metadata['elapsed_seconds'] / 60:.1f} minutes. For each "
             "draw the five fold models together score every development row once, so pooled results use all 4,800 held-out scores.", ""]
    if reproduction["mode"] == "off":
        lines += ["The full-fold fits were not compared with the saved scores (a dry run, not evidence).", ""]
    elif reproduction["mode"] == "record":
        largest = max(reproduction["max_differences"].values())
        lines += [f"The full-fold fits differed from the saved out-of-fold scores by up to {largest:.1e}, because the package "
                  "versions differ from the 27 November run. This is a dry run of the code, not evidence.", ""]
    else:
        largest = max(reproduction["max_differences"].values())
        lines += [f"Before fitting any slice, each fold's full-fold fits were checked against the saved out-of-fold scores from the "
                  f"27 November comparison. The largest difference was {largest:.1e}, so these are the same models with the same "
                  "settings and folds.", ""]
    lines += ["| Model | Settings |", "| --- | --- |"] + [f"| {labels[name]} | {metadata['descriptions'][name]} |" for name in names]

    lines += ["", "## Held-out average precision by training rows", ""]
    lines += size_table("pooled_ap", 4, "Pooled average precision, averaged over the draws. Always approving everyone scores the "
                                        "default rate, about 0.255, at every size.")
    spread = summary.pooled_ap_sd.max()
    if pd.notna(spread):
        lines += ["", f"The largest standard deviation between draws at any one size was {spread:.4f}."]

    steps = sorted({(row.from_fraction, row.to_fraction) for row in gains.itertuples()})
    lines += ["", "## What each doubling of rows adds", "",
              "Change in pooled average precision across each doubling of the training rows. The last column counts the folds whose "
              "own held-out average precision rose across the last doubling.", "",
              "| Model | " + " | ".join(f"{_rows(size[low])} to {_rows(size[high])}" for low, high in steps) + " | Folds higher, last doubling |",
              "| --- | " + " | ".join("---:" for _ in steps) + " | ---: |"]
    for name in names:
        own = gains[gains.candidate.eq(name)].set_index(["from_fraction", "to_fraction"])
        last = own.loc[steps[-1]]
        lines.append(f"| {labels[name]} | " + " | ".join(f"{own.loc[step, 'pooled_ap_change']:+.4f}" for step in steps)
                     + f" | {last.folds_higher} of {last.folds} |")
    if reference in names:
        last = gains[gains.candidate.eq(reference)].set_index(["from_fraction", "to_fraction"]).loc[steps[-1]]
        lines += ["", f"For the {labels[reference]}, the last doubling ({_rows(last.from_rows)} to {_rows(last.to_rows)} rows) changed pooled "
                  f"average precision by {last.pooled_ap_change:+.4f} and the defaults caught within {caps['5pct']} false flags by "
                  f"{last.caught_at_5pct_change:+.1f}. Fold by fold the change in average precision was {last.fold_changes}."]

    lines += ["", f"## Defaults caught within {caps['5pct']} false flags (5%)", ""]
    lines += size_table("caught_at_5pct", 1, f"Pooled held-out scores, averaged over the draws; {caps['5pct']} is 5% of the 3,574 "
                                               "development non-defaults. The frozen EBM catches 511 at its full size.")
    lines += ["", f"## Defaults caught within {caps['1pct']} false flags (1%)", ""]
    lines += size_table("caught_at_1pct", 1, "")

    lines += ["", "## Training against held-out average precision", ""]
    lines += size_table("training_gap", 4, "Average precision on the rows each model was fitted on minus its held-out average precision, "
                                           "fold by fold and averaged. A gap that shrinks as rows are added means the model was fitting "
                                           "noise in the smaller slices.")

    if len(differences):
        others = [name for name in names if name != reference]
        lines += ["", f"## Difference from the {labels[reference]} at each size", "",
                  f"Pooled average precision of each model minus the {labels[reference]}, paired by draw; above zero means ahead of it. "
                  "The last row counts the folds where the model is ahead at the full size.", "",
                  "| Training rows | " + " | ".join(labels[name] for name in others) + " |",
                  "| ---: | " + " | ".join("---:" for _ in others) + " |"]
        for fraction in fractions:
            cells = [differences[differences.candidate.eq(name) & np.isclose(differences.fraction, fraction)].pooled_ap_difference.iloc[0]
                     for name in others]
            lines.append(f"| {_rows(size[fraction])} | " + " | ".join(f"{cell:+.4f}" for cell in cells) + " |")
        ahead = [differences[differences.candidate.eq(name) & np.isclose(differences.fraction, full)].iloc[0] for name in others]
        lines.append("| Folds ahead at full size | " + " | ".join(f"{row.folds_ahead} of {row.folds}" for row in ahead) + " |")

    lines += ["", "## Estimates beyond the largest slice", "",
              f"{_rows(targets[0])} rows is what the saved model was trained on; {_rows(targets[1])} would add the 1,200 reserved rows; "
              f"{_rows(targets[-1])} is twice the training fold. The power law (score = a - b x rows^-c, fitted to the {len(fractions)} sizes) "
              "lets each doubling add less than the one before; the other estimate repeats the last doubling's gain. Both are "
              "extrapolations: they assume the curve keeps its shape beyond the data.", ""]
    for metric, title, digits in (("pooled_ap", "Average precision", 4), ("caught_at_5pct", f"Defaults caught within {caps['5pct']} false flags", 1)):
        table = beyond[beyond.metric.eq(metric)].set_index("candidate")
        lines += [f"{title}:", "",
                  f"| Model | At {_rows(size[full])} | " + " | ".join(f"Power law at {_rows(t)}" for t in targets)
                  + f" | Same gain per doubling at {_rows(targets[1])} | Exponent c |",
                  "| --- | ---: | " + " | ".join("---:" for _ in targets) + " | ---: | ---: |"]
        for name in names:
            row = table.loc[name]
            fitted = [f"{row[f'power_law_at_{t}']:.{digits}f}" if pd.notna(row[f"power_law_at_{t}"]) else "no rising fit" for t in targets]
            exponent = "n/a" if pd.isna(row.fit_c) else f"{row.fit_c:.2f}" + (" (edge of search)" if row.c_at_search_edge else "")
            lines.append(f"| {labels[name]} | {row.value_at_largest:.{digits}f} | " + " | ".join(fitted)
                         + f" | {row[f'same_gain_per_doubling_at_{targets[1]}']:.{digits}f} | {exponent} |")
        lines.append("")

    lines += ["## What the brief allows", "",
              "The brief supplies one dataset of 6,000 synthetic applications and asks for the test set to be held back until the final "
              "evaluation, which I ran once on 26 November; the guidance adds that resampling happens only inside training folds. This "
              "study stays inside the development training folds. Training on the 1,200 reserved rows would leave the deployed model "
              f"with no untouched test result, so the {_rows(targets[1])}-row figures are estimates of what that would add, not a plan to do it.",
              "", "## Limits", "",
              "- The development data have been used by many earlier studies, so these are further development evidence.",
              "- Draws of one size share many rows and the folds share training rows, so the spreads describe variation and are not "
              "confidence intervals.",
              "- More rows from the same synthetic generator are not the same as more varied real applicants; a real lender's extra data "
              "would also bring new kinds of applicant and drift.",
              "- The estimates beyond the largest slice are extrapolations from five sizes.", "",
              "## Files", "",
              "`fit_metrics.csv` (every fit, both partitions) · `pooled_metrics.csv` · `curve_summary.csv` · `doubling_gains.csv` · "
              "`model_differences.csv` · `extrapolation.csv` · `figures/learning_curves.png` · `protocol.json` · `metadata.json`"]
    return "\n".join(lines) + "\n"
