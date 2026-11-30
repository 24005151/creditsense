"""Learning curves: would more training rows improve the models I tested?

Run from the project root, in the project's environment (the EBM needs interpret-core):

    python -m experiments.learning_curves.run

Each model family is refitted on nested, class-stratified slices of every development training fold, with its data
preparation fitted on the slice, and scored on the held-out fold. The reserved split is not read, nothing is selected or
adopted, and the saved model, cut-off and app are unchanged.
"""
import argparse
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision_rules.run import FINAL_OOF, FOLLOWUP_OOF, ROOT, TRAIN, sha
from experiments.learning_curves.curves import (SEED_BASE, compare_with_saved, curve_summary, doubling_gains, extrapolation,
                                                model_differences, pooled_metrics, run_curves, write_report)
from experiments.operating_points.run import false_flag_cap
from src.core.config import ID_COL, PROTECTED, TARGET

RESULTS = Path(__file__).parent / "results"
FRACTIONS = (0.125, 0.25, 0.5, 0.75, 1.0)  # of each 3,840-row training fold
DRAWS = 5  # random draws of every slice below the full fold
REFERENCE = "ebm_current"
TARGET_ROWS = (4800, 6000, 7680)  # the saved model's rows, all 6,000 rows, twice a training fold
TOLERANCE = 1e-10  # the full-fold fits must reproduce the saved out-of-fold scores this closely
# One version of each model family I tested, with the settings saved in experiments/income_loan_followup/models.py.
CANDIDATES = {
    "ebm_current": ("EBM (selected)", ["ebm_current"]),
    "logistic_current": ("Logistic regression", ["logistic_current"]),
    "hist_cashflow": ("Gradient boosting", ["hist_cashflow"]),
    "forest_cashflow": ("Random forest", ["forest_cashflow"]),
    "mlp_seed_ensemble": ("Neural network (3 seeds)", ["mlp_cashflow_42", "mlp_cashflow_43", "mlp_cashflow_44"]),
    "tree_cashflow": ("Decision tree (depth 3)", ["tree_cashflow"]),
}
DESCRIPTIONS = {
    "ebm_current": "The frozen final model's settings: additive, 48 single-input terms, nine monotone directions",
    "logistic_current": "L2 logistic regression, C = 1, scaled inputs, the EBM's inputs",
    "hist_cashflow": "Histogram gradient boosting, 100 rounds, 15 leaves, with the two cash-flow features",
    "forest_cashflow": "Random forest, 300 trees, depth 8, with the two cash-flow features",
    "mlp_seed_ensemble": "Four tanh units, alpha 10, seeds 42 to 44 averaged, with the two cash-flow features",
    "tree_cashflow": "Depth 3, at least 50 rows per leaf, with the two cash-flow features",
}
# Categorical slots 1 to 6 of the validated chart palette, in its fixed order.
COLOURS = {"ebm_current": "#257de0", "logistic_current": "#f47230", "hist_cashflow": "#00b894",
           "forest_cashflow": "#f2a600", "mlp_seed_ensemble": "#ee7fac", "tree_cashflow": "#008a17"}


def planned_fits(candidates, fractions, draws, folds=5):
    slices = 1 + draws * len([fraction for fraction in fractions if fraction < 1.0])
    return folds * slices * sum(len(members) for members in candidates.values())


def package_versions():
    found = {}
    for name in ("scikit-learn", "interpret-core", "numpy", "pandas", "matplotlib"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def plot_curves(summary, labels, reference, path, caps):
    """Held-out average precision and defaults caught at the 5% cap against training rows, one line per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ink, secondary, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200)
    sizes = sorted(summary.groupby("fraction").rows.mean())
    panels = (("pooled_ap", "Held-out average precision", "{:.3f}"),
              ("caught_at_5pct", f"Defaults caught within {caps['5pct']} false flags (5%)", "{:.0f}"))
    for ax, (column, title, number) in zip(axes, panels):
        for name, label in labels.items():
            curve = summary[summary.candidate.eq(name)].sort_values("rows")
            ax.plot(curve.rows, curve[column], color=COLOURS[name], linewidth=1.5, marker="o", markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1.2, solid_capstyle="round", solid_joinstyle="round",
                    label=label, zorder=4 if name == reference else 3, clip_on=False)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda rows, _: f"{rows:,.0f}"))
        ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.35)
        ax.set_xlabel("Training rows in each fold (log scale)", color=secondary)
        ax.set_title(title, loc="left", color=ink, fontsize=10, pad=8)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=secondary, length=0, pad=4)
        if reference in labels:
            end = summary[summary.candidate.eq(reference)].sort_values("rows").iloc[-1]
            ax.annotate(number.format(end[column]), (end.rows, end[column]), xytext=(8, 0), textcoords="offset points",
                        va="center", ha="left", color=ink, fontsize=8.5)
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=COLOURS[name], linewidth=1.5, marker="o", markersize=5, markeredgewidth=0)
            for name in labels]
    figure.legend(keys, list(labels.values()), loc="upper center", ncol=3, frameon=False, labelcolor=secondary, fontsize=8.5,
                  handlelength=2.2, bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout(rect=(0, 0, 1, 0.87))
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def main(results_dir=RESULTS, train_path=TRAIN, reproduction="enforce", candidates=None, fractions=FRACTIONS, draws=DRAWS,
         reference=REFERENCE):
    """reproduction: 'enforce' stops unless the full-fold fits match the saved scores; 'record' only records the difference
    (a dry run on other package versions); 'off' skips the comparison."""
    results_dir, train_path = Path(results_dir), Path(train_path)
    if train_path.name != "train.csv" or train_path.resolve().name.lower() == "test.csv":
        raise ValueError("Only the development split (train.csv) may be read; the reserved split is not used.")
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"{results_dir} already holds results; I do not overwrite them. Use --results-dir for a new folder.")
    if reproduction not in ("enforce", "record", "off"):
        raise ValueError("reproduction must be 'enforce', 'record' or 'off'.")
    names = list(CANDIDATES) if candidates is None else list(candidates)
    unknown = sorted(set(names) - set(CANDIDATES))
    if unknown:
        raise ValueError(f"Unknown candidates: {unknown}")
    chosen = {name: CANDIDATES[name][1] for name in names}
    labels = {name: CANDIDATES[name][0] for name in names}
    fits = planned_fits(chosen, fractions, draws)

    results_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    sources = [Path(__file__), Path(__file__).with_name("curves.py"), ROOT / "experiments/income_loan_followup/models.py",
               ROOT / "src/core/preprocessing.py", ROOT / "src/model/final_model.py"]
    (results_dir / "protocol.json").write_text(json.dumps({
        "question": "Would more training rows improve the models I tested, and would it change which model is best?",
        "data": "development split only (data/processed/train.csv, 4,800 rows); the reserved split is not read",
        "folds": "the saved fold of every development row, the same five stratified folds (seed 42) as every earlier study",
        "fractions_of_each_training_fold": list(fractions), "draws_below_full_fold": draws,
        "slices": f"class-stratified and nested: for each fold and draw, defaults and non-defaults are shuffled once with seed "
                  f"{SEED_BASE} + 100 x fold + draw, and each fraction keeps the first ceil(fraction x class size) of each class",
        "candidates": {name: {"label": labels[name], "fitted_series": chosen[name], "settings": DESCRIPTIONS[name]} for name in names},
        "model_settings": "unchanged from experiments/income_loan_followup/models.py; data preparation fitted on each slice only",
        "reference": reference,
        "primary_summary": "change in pooled held-out average precision across the last doubling (fraction 0.5 to the full fold), "
                           "averaged over draws, with the fold-by-fold changes",
        "secondary": ["held-out average precision, ROC AUC, Brier score and log loss at every size",
                      "defaults caught within the 5% and 1% false-flag caps of the pooled held-out scores",
                      "training minus held-out average precision",
                      "each model minus the reference at every size",
                      "power law a - b x rows^-c fitted to the sizes, and the last doubling's gain repeated, at 4,800, 6,000 and 7,680 rows"],
        "reproduction_check": f"each fold's full-fold fits must match the saved scores in "
                              f"experiments/income_loan_followup/results/oof_predictions.csv to {TOLERANCE}; mode '{reproduction}'",
        "planned_fits": fits, "reserved_split_read": False, "predictor_refitted": False,
        "adopted": "nothing; evidence for the report and for the presentation's 'more data' question"}, indent=2))

    # The heavy imports wait until the guards above have passed.
    from threadpoolctl import threadpool_limits
    from experiments.income_loan_followup.models import fit_candidate
    from src.core.preprocessing import INPUT_COLUMNS, select_model_inputs

    data = pd.read_csv(train_path)
    if data[ID_COL].duplicated().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Development IDs must be unique and labels binary.")
    X = select_model_inputs(data)
    if list(X.columns) != INPUT_COLUMNS or set(PROTECTED + [ID_COL, TARGET]) & set(X.columns):
        raise ValueError("Model inputs must be the 20 allowed columns, with no ID, label or audit attribute.")
    y = data[TARGET].astype(int).to_numpy()
    saved_fold = pd.read_csv(FINAL_OOF, usecols=[ID_COL, "fold"]).set_index(ID_COL).fold.reindex(data[ID_COL])
    if saved_fold.isna().any():
        raise ValueError("Every development row needs its saved fold.")
    folds = saved_fold.to_numpy().astype(int)
    (results_dir / "run_started.json").write_text(json.dumps({
        "started_utc": pd.Timestamp.now(tz="UTC").isoformat(), "packages": package_versions(),
        "sources_sha256": {str(path.relative_to(ROOT)): sha(path) for path in sources},
        "inputs_sha256": {"train": sha(train_path), "final_oof": sha(FINAL_OOF),
                          **({"followup_oof": sha(FOLLOWUP_OOF)} if reproduction != "off" else {})}}, indent=2))

    differences, check = {}, None
    if reproduction != "off":
        followup = pd.read_csv(FOLLOWUP_OOF, usecols=[ID_COL, "candidate", "probability"])
        saved = {name: followup[followup.candidate.eq(name)].set_index(ID_COL).probability for name in chosen}
        missing = [name for name, scores in saved.items() if scores.empty]
        if missing:
            raise ValueError(f"No saved scores for {missing}.")
        ids = data[ID_COL].to_numpy()
        tolerance = TOLERANCE if reproduction == "enforce" else None

        def check(fold, validation, held_out):
            for name, probability in held_out.items():
                found = compare_with_saved(probability, saved[name].reindex(ids[validation]).to_numpy(), tolerance, name)
                differences[name] = max(differences.get(name, 0.0), found)
            verdict = "match the saved scores" if tolerance is not None else "compared with the saved scores"
            print(f"Fold {fold}: full-fold fits {verdict} (largest difference {max(differences.values()):.1e}); "
                  "fitting the slices", flush=True)

    print(f"Fitting {fits} models; the first fold's full-fold fits are checked before any slice", flush=True)
    with threadpool_limits(limits=1):
        fit_rows, pooled = run_curves(X, y, folds, chosen, fractions, draws, fit_candidate, on_full_fold=check)
    caps = {"5pct": false_flag_cap(5.0, int((y == 0).sum())), "1pct": false_flag_cap(1.0, int((y == 0).sum()))}
    pooled_table = pooled_metrics(pooled, y, fit_rows, caps)
    summary = curve_summary(pooled_table, fit_rows)
    gains = doubling_gains(summary, fit_rows, fractions)
    against = model_differences(pooled_table, fit_rows, reference)
    beyond = extrapolation(summary, gains, TARGET_ROWS)
    if reproduction == "enforce" and REFERENCE in chosen:
        final = summary[summary.candidate.eq(REFERENCE) & np.isclose(summary.fraction, 1.0)].iloc[0]
        if round(float(final.pooled_ap), 4) != 0.6788 or int(final.caught_at_5pct) != 511:
            raise ValueError("The full-fold EBM does not give the saved pooled average precision 0.6788 and 511 caught.")

    for name, table in {"fit_metrics": fit_rows, "pooled_metrics": pooled_table, "curve_summary": summary,
                        "doubling_gains": gains, "model_differences": against, "extrapolation": beyond}.items():
        table.to_csv(results_dir / f"{name}.csv", index=False, float_format="%.10g")
    (results_dir / "figures").mkdir(exist_ok=True)
    plot_curves(summary, labels, reference, results_dir / "figures" / "learning_curves.png", caps)
    metadata = {"run_date": str(pd.Timestamp.now(tz="Europe/London").date()), "completed_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "elapsed_seconds": time.monotonic() - started, "fits": fits, "draws": draws, "fractions": list(fractions),
                "caps": caps, "packages": package_versions(), "descriptions": {name: DESCRIPTIONS[name] for name in names},
                "reproduction": {"mode": reproduction, "tolerance": TOLERANCE if reproduction == "enforce" else None,
                                 "max_differences": differences},
                "warnings": int(fit_rows[fit_rows.partition.eq("validation")].warnings.sum()),
                "reserved_split_read": False, "predictor_refitted": False}
    (results_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    report = write_report(summary, gains, against, beyond, labels, reference, caps, TARGET_ROWS, metadata)
    (results_dir / "report.md").write_text(report)
    print(report, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    main(parser.parse_args().results_dir)
