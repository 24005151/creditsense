"""I recount and present the separate development experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.core.config import ID_COL, PROTECTED, TARGET
from src.studies.review_threshold_options import audit_groups
from src.model.train_baseline import calibration_table


CAPS = ((0.05, "5pct"), (0.025, "2_5pct"))
SEEDS = (42, 43, 44)
FAMILY_ORDER = ("logistic_regression", "hist_gradient_boosting", "ebm_additive",
                "mlp_fixed", "mlp_tuned", "mlp_calibrated")
LABELS = {"logistic_regression": "Logistic", "hist_gradient_boosting": "Gradient boosting",
          "ebm_additive": "Additive EBM", "mlp_fixed": "Fixed MLP",
          "mlp_tuned": "Tuned MLP", "mlp_calibrated": "Calibrated fixed MLP"}
COLOURS = dict(zip(FAMILY_ORDER, ("#176491", "#b04c31", "#aa7b1a", "#8257a6", "#28774c", "#bb477b")))
METRICS = ("tp", "fp", "fn", "tn", "precision", "recall", "false_positive_rate",
           "false_negative_rate", "average_precision", "roc_auc", "brier_score", "log_loss")


def family(name):
    """This gives me a model's family name, without its seed."""
    return name.rsplit("_seed_", 1)[0] if "_seed_" in name else name


def model_order(name):
    """This is the sort key that keeps each family together in a fixed order."""
    return FAMILY_ORDER.index(family(name)), name


def label(name):
    """This gives me a readable model name, with its seed if it has one."""
    base = LABELS[family(name)]
    return f"{base}, seed {name.rsplit('_', 1)[1]}" if "_seed_" in name else base


def recount(labels, probabilities, predictions):
    """I calculate saved-score metrics independently of the experiment runner."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = np.asarray(predictions, dtype=int)
    if not (len(labels) == len(probabilities) == len(predictions)):
        raise ValueError("Each row needs a label, probability and prediction.")
    if (not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
            or not set(np.unique(labels)).issubset({0, 1})
            or not set(np.unique(predictions)).issubset({0, 1})):
        raise ValueError("Metrics need binary labels and flags and finite probabilities in [0, 1].")
    tp = int(((labels == 1) & (predictions == 1)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    return dict(applicants=len(labels), defaults=tp + fn, non_defaults=fp + tn,
                tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else None,
                false_positive_rate=fp / (fp + tn) if fp + tn else None,
                false_negative_rate=fn / (tp + fn) if tp + fn else None,
                average_precision=float(average_precision_score(labels, probabilities)) if tp + fn else None,
                roc_auc=float(roc_auc_score(labels, probabilities)) if tp + fn and fp + tn else None,
                brier_score=float(brier_score_loss(labels, probabilities)),
                log_loss=float(log_loss(labels, probabilities, labels=[0, 1])))


def summarise(predictions, folds):
    """I validate row coverage and recount outcomes, groups and calibration bins."""
    required = {ID_COL, TARGET, *PROTECTED, "model", "fold", "probability"}
    if not required.issubset(predictions):
        raise ValueError("Prediction evidence is missing required identity, audit or score columns.")
    models = sorted(predictions.model.unique(), key=model_order)
    reference = predictions.loc[predictions.model.eq("logistic_regression")].set_index(ID_COL)
    if reference.empty or not reference.index.is_unique or reference.index.hasnans:
        raise ValueError("A unique logistic comparison row is required for every applicant.")
    summaries, group_rows, calibration_rows, paired_rows = [], [], [], []
    for name in models:
        records = predictions.loc[predictions.model.eq(name)].copy()
        indexed = records.set_index(ID_COL)
        if not indexed.index.is_unique or set(indexed.index) != set(reference.index):
            raise ValueError("Every model series must score the same applicants exactly once.")
        compare = indexed.reindex(reference.index)
        for column in [TARGET, *PROTECTED, "fold"]:
            if not compare[column].equals(reference[column]):
                raise ValueError(f"Identity-aligned {column} differs between model series.")
        calibration_rows.extend(calibration_table(records[TARGET], records.probability, name))
        for cap, cap_label in CAPS:
            flags = records[f"prediction_{cap_label}"]
            expected = records.probability.ge(records[f"cutoff_{cap_label}"]).astype(int)
            if not np.array_equal(flags, expected):
                raise ValueError("Saved flags differ from the saved probability and cutoff.")
            pooled = recount(records[TARGET], records.probability, flags)
            model_folds = folds.loc[folds.model.eq(name) & folds.cap.eq(cap)].set_index("fold")
            base_folds = folds.loc[folds.model.eq("logistic_regression") & folds.cap.eq(cap)].set_index("fold")
            if not model_folds.index.is_unique or set(model_folds.index) != set(records.fold):
                raise ValueError("Exactly one fold-metric row per model and allowance is required.")
            for fold_id, part in records.groupby("fold", sort=True):
                independent = recount(part[TARGET], part.probability, part[f"prediction_{cap_label}"])
                reported = model_folds.loc[fold_id]
                for metric, value in independent.items():
                    if metric in reported and value is not None and not np.isclose(value, reported[metric], rtol=1e-9, atol=1e-11):
                        raise ValueError(f"Fold recount differs for {name}, fold {fold_id}, {metric}.")
                difference = dict(model=name, family=family(name), cap=cap, cap_label=cap_label, fold=fold_id)
                for metric in METRICS:
                    if metric in model_folds and metric in base_folds:
                        difference[metric] = float(reported[metric] - base_folds.loc[fold_id, metric])
                paired_rows.append(difference)
            row = dict(model=name, family=family(name), cap=cap, cap_label=cap_label, **pooled)
            for metric in METRICS:
                if metric in model_folds:
                    row[f"{metric}_fold_mean"] = float(model_folds[metric].mean())
                    row[f"{metric}_fold_std"] = float(model_folds[metric].std(ddof=1))
                    changes = model_folds[metric] - base_folds[metric]
                    row[f"{metric}_paired_mean_difference"] = float(changes.mean())
                    row[f"{metric}_paired_std_difference"] = float(changes.std(ddof=1))
            summaries.append(row)
            for attribute in PROTECTED:
                memberships = audit_groups(records, attribute)
                for group_name in sorted(memberships.unique(), key=str):
                    part = records.loc[memberships.eq(group_name)]
                    group_rows.append(dict(model=name, family=family(name), cap=cap, cap_label=cap_label,
                                           audit_attribute=attribute, group=str(group_name),
                                           **recount(part[TARGET], part.probability, part[f"prediction_{cap_label}"])))
    summary = pd.DataFrame(summaries)
    seeds = []
    for cap, cap_label in CAPS:
        for name in ("mlp_fixed", "mlp_tuned", "mlp_calibrated"):
            subset = summary.loc[summary.family.eq(name) & summary.cap.eq(cap)]
            expected = {f"{name}_seed_{seed}" for seed in SEEDS}
            if set(subset.model) != expected:
                raise ValueError("Every neural method needs all three declared seeds.")
            for metric in METRICS:
                values = subset[metric]
                seeds.append(dict(family=name, cap=cap, cap_label=cap_label, metric=metric,
                                  seeds=len(SEEDS), applicants_per_seed=len(reference),
                                  mean=float(values.mean()), sample_std=float(values.std(ddof=1)),
                                  minimum=float(values.min()), maximum=float(values.max())))
    return summary, pd.DataFrame(seeds), pd.DataFrame(group_rows), pd.DataFrame(calibration_rows), pd.DataFrame(paired_rows)


def plot_tradeoff(path, summary):
    """I plot false flags against caught defaults for every model at both allowances."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    markers = {42: "o", 43: "^", 44: "s"}
    for axis, (cap, _) in zip(axes, CAPS):
        selected = summary.loc[summary.cap.eq(cap)]
        for row in selected.itertuples(index=False):
            name = family(row.model)
            if "_seed_" in row.model:
                seed = int(row.model.rsplit("_", 1)[1])
                axis.scatter(row.fp, row.tp, c=COLOURS[name], marker=markers[seed], s=55,
                             edgecolor="white", linewidth=0.5, zorder=4)
            else:
                axis.scatter(row.fp, row.tp, c=COLOURS[name], marker="D", s=65,
                             edgecolor="white", linewidth=0.5, zorder=4)
                label_positions = {
                    "logistic_regression": (0.62, 0.37),
                    "hist_gradient_boosting": (0.39, 0.88) if cap == 0.05 else (0.23, 0.57),
                    "ebm_additive": (0.76, 0.96),
                }
                axis.annotate(f"{LABELS[name]}\nFP {row.fp}; TP {row.tp}", (row.fp, row.tp),
                              xytext=label_positions[name], textcoords="axes fraction", fontsize=8.4,
                              color=COLOURS[name], va="top",
                              bbox=dict(facecolor="white", edgecolor="none", alpha=0.95, pad=2),
                              arrowprops=dict(arrowstyle="-", color=COLOURS[name], linewidth=0.8))
        axis.set_title(f"{'Primary' if cap == 0.05 else 'Secondary'}: {cap:.1%} inner allowance")
        axis.set_xlabel("False flags among observed non-defaults")
        axis.set_ylabel("Detected observed defaults")
        axis.margins(x=0.20, y=0.18)
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    handles = [Line2D([], [], color=COLOURS[name], marker="o", linestyle="none", label=LABELS[name]) for name in FAMILY_ORDER]
    handles.extend(Line2D([], [], color="#555555", marker=markers[seed], linestyle="none", label=f"Seed {seed}") for seed in SEEDS)
    figure.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.065), fontsize=9)
    figure.suptitle("Development outcomes: false flags and detected defaults", fontsize=14)
    figure.text(0.5, 0.02, "Each neural point is one seed on the same applicants. Inner cutoffs transfer unchanged; error rates are not guaranteed.", ha="center", fontsize=8.5)
    figure.tight_layout(rect=(0, 0.23, 1, 0.94))
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def plot_learning(path, learning):
    """I plot training and validation scores against training size for logistic regression and the fixed network."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    work = learning.copy()
    work["series"] = np.where(work.model.eq("logistic_regression"), "Logistic", "Fixed MLP")
    colours = {"Logistic": COLOURS["logistic_regression"], "Fixed MLP": COLOURS["mlp_fixed"]}
    for axis, metric, title in zip(axes, ("average_precision", "brier_score"), ("Average precision — higher is better", "Brier score — lower is better")):
        for series in ("Logistic", "Fixed MLP"):
            for partition in ("training", "validation"):
                values = work.loc[work.series.eq(series) & work.partition.eq(partition)]
                grouped = values.groupby("fraction", sort=True)[metric].agg(["mean", "min", "max"])
                x = grouped.index.to_numpy(dtype=float) * 100
                axis.plot(x, grouped["mean"].to_numpy(), marker="o", color=colours[series],
                          linestyle="--" if partition == "training" else "-", label=f"{series}: {partition}")
                axis.fill_between(x, grouped["min"].to_numpy(), grouped["max"].to_numpy(), color=colours[series], alpha=0.08)
        axis.set_title(title)
        axis.set_xlabel("Percentage of each outer training fold used")
        axis.set_xticks(sorted(work.fraction.unique() * 100))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle("Fixed-model learning curves on development folds", fontsize=14)
    figure.text(0.5, 0.035, "Lines are fold/seed means; shading is the full descriptive range, not a confidence interval.\nThe MLP uses eight units and alpha=1 throughout; outer validation rows are unchanged.", ha="center", fontsize=8.5)
    figure.tight_layout(rect=(0, 0.11, 1, 0.93))
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def plot_calibration(path, calibration):
    """I plot predicted against observed default rates for each model."""
    figure, axis = plt.subplots(figsize=(8, 6.5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Perfect agreement")
    for name in sorted(calibration.model.unique(), key=model_order):
        rows = calibration.loc[calibration.model.eq(name) & calibration["count"].gt(0)]
        neural = "_seed_" in name
        first = not neural or name.endswith("_42")
        axis.plot(rows.mean_probability, rows.observed_default_rate, marker=".",
                  color=COLOURS[family(name)], linewidth=1 if neural else 1.8,
                  alpha=0.60 if neural else 1.0, label=LABELS[family(name)] if first else None)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted default probability in bin",
             ylabel="Observed default proportion in bin", title="Outer development probability calibration")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left", fontsize=8.5)
    figure.text(0.5, 0.025, "Ten fixed-width bins; empty bins omitted. Each neural seed is drawn separately.\nBin counts are saved in calibration.csv; sparse bins have greater uncertainty.", ha="center", fontsize=8.5)
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def _seed_cell(values, digits=1):
    """This gives me a table cell giving the mean across seeds with its range."""
    return f"{values.mean():.{digits}f} [{values.min():.{digits}f}–{values.max():.{digits}f}]"


def write_report(path, metadata, summary, selection, learning, events):
    """I write the neural follow-up report."""
    when = metadata.get("date", metadata.get("review_date", "2026-11-21"))
    primary = summary.loc[summary.cap.eq(0.05)]
    fixed = primary.loc[primary.family.eq("mlp_fixed")]
    tuned = primary.loc[primary.family.eq("mlp_tuned")]
    calibrated = primary.loc[primary.family.eq("mlp_calibrated")]
    ebm = primary.loc[primary.model.eq("ebm_additive")].iloc[0]
    counts = events.loc[events.event.eq("model")].groupby("stage").size()
    lines = ["# Neural tuning, calibration and additive boosting", "", f"Study date: {when}", "",
             "I followed up the fixed neural-network benchmark with a limited architecture and regularisation search, a separate probability-calibration comparison, an additive Explainable Boosting Machine and fixed-model learning curves. These choices followed the earlier development results. I kept the live logistic app, provisional app cutoff and SHAP explanation route unchanged.", "",
             "## Method and boundaries", "",
             f"I used the same {metadata['training_rows']:,} development applicants and {metadata['outer_splits']} shuffled stratified outer folds with seed 42. I used {metadata['inner_splits']} inner folds within each outer training fold. The reserved test split was not used for performance evaluation. Previous work used this development sample, so these results are further development evidence rather than an untouched final evaluation.", "",
             "I compared four neural settings: one hidden layer with 4 or 8 tanh units, each with alpha=1 or alpha=10. I retained L-BFGS, scaling, tol=0.00001 and no early stopping. Before fitting this follow-up, I set max_iter=5000 and max_fun=100000 for all neural configurations, compared with the earlier benchmark's limits of 3000 and 50000. These numerical stopping limits were not selected using outer results. Within each outer training fold, I chose one common configuration across seeds 42, 43 and 44 using mean detected defaults at the primary 5% inner false-positive allowance. Ties were broken by fewer mean false flags, higher mean average precision, fewer hidden units and then stronger regularisation. I retained this primary-selected configuration for the secondary 2.5% assessment and reported every seed.", "",
             "For calibration, I kept the original eight-unit, alpha=1 network fixed. A sigmoid CalibratedClassifierCV with ensemble=False and three stratified calibration folds wrapped the entire preprocessing and model pipeline. I fitted this procedure inside each inner fitting partition to obtain held-out calibrated scores for cutoff selection. I refitted the same procedure only on outer training rows before scoring outer validation. Each wrapper fit includes three calibration-validation base fits and a full-fitting-subset base refit; these are counted as actual model fits.", "",
             "For every series, I selected separate tie-preserving cutoffs from inner held-out scores for the 5% and 2.5% allowances, then applied them unchanged after outer refitting. Budgets were rounded down. These inner allowances are discussion targets and do not guarantee outer or future false-positive rates. Pooled counts combine fold-specific cutoffs; they are not results at one final app cutoff.", "",
             "The EBM used interactions=0 and fixed bounded training settings recorded in the protocol. It received the same imputed, encoded inputs and two income ratios, without numeric scaling. Its additivity applies to the transformed inputs; the ratios combine original variables. ID, target and the five audit attributes were excluded from prediction inputs. Learned preprocessing remained within each fitting partition.", "",
             "The fixed-model learning curves used nested stratified 25%, 50% and 100% subsets of each outer training fold, with the same outer validation rows at every size. I compared logistic regression and the original eight-unit network across all three seeds. The training and validation losses exclude the model's regularisation penalty. These curves were diagnostics, not a further architecture-selection step.", "",
             "## Outer development results", "",
             "For neural methods, cells show the mean across three seeds followed by the minimum–maximum range. These are repeated training runs on the same applicants, not extra independent applicants, a prediction ensemble or confidence intervals. The individual seed counts are saved in summary.csv.", ""]
    for cap, _ in CAPS:
        lines += [f"### {cap:.1%} inner allowance", "",
                  "| Method | False flags | Detected defaults | Missed defaults | Average precision | Brier score |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in FAMILY_ORDER:
            values = summary.loc[summary.family.eq(name) & summary.cap.eq(cap)]
            if name.startswith("mlp_"):
                cells = [_seed_cell(values[m], 1 if m in {"fp", "tp", "fn"} else 4) for m in ("fp", "tp", "fn", "average_precision", "brier_score")]
            else:
                row = values.iloc[0]
                cells = [str(int(row[m])) if m in {"fp", "tp", "fn"} else f"{row[m]:.4f}" for m in ("fp", "tp", "fn", "average_precision", "brier_score")]
            lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["![False flags and detected defaults](tradeoff.png)", "", "## What changed", "",
              f"At the primary allowance, tuning changed the mean neural false-flag count from {fixed.fp.mean():.1f} to {tuned.fp.mean():.1f}, and the mean number of detected defaults from {fixed.tp.mean():.1f} to {tuned.tp.mean():.1f}. I consider both changes together. Fewer false flags alone would not establish an improvement if more defaults were missed.", "",
              f"Calibration changed the fixed network's mean Brier score from {fixed.brier_score.mean():.4f} to {calibrated.brier_score.mean():.4f}; lower is better. Its mean detected-default count was {calibrated.tp.mean():.1f}, with {calibrated.fp.mean():.1f} false flags. Better probability calibration does not by itself establish better ranking or a better error trade-off. The comparison is fixed-network calibration, not calibration of the tuned architecture.", "",
              f"The additive EBM produced {int(ebm.fp)} false flags and detected {int(ebm.tp)} defaults, with average precision {ebm.average_precision:.4f} and Brier score {ebm.brier_score:.4f}. These results do not automatically justify replacing the live model or claiming regulatory compliance.", "",
              "## Settings selected within outer training folds", "",
              "The selection used inner outcomes only. The candidate table retains all settings, including those not selected.", "",
              "| Outer fold | Common selected setting | Mean inner detected defaults | Mean inner false flags | Mean inner average precision |",
              "| --- | --- | ---: | ---: | ---: |"]
    chosen = selection.loc[selection.selected.astype(bool)].sort_values("outer_fold")
    for row in chosen.itertuples(index=False):
        lines.append(f"| {row.outer_fold} | {row.config} | {row.mean_tp:.2f} | {row.mean_fp:.2f} | {row.mean_ap:.4f} |")
    lines += ["", "## Learning and probability checks", "", "![Fixed-model learning curves](learning_curves.png)", "",
              "The shaded ranges describe differences across folds and seeds. They are not confidence intervals. Training–validation gaps describe performance on these partitions; I have not inferred overfitting or underfitting from the estimator's penalised loss alone.", "",
              "![Outer probability calibration](calibration.png)", "",
              "Calibration plots use ten fixed probability bins and show each neural seed separately. Empty bins are omitted from the plot; all bin counts remain in calibration.csv. Sparse high-risk bins need cautious interpretation.", "",
              "## Fit audit and limits", "",
              f"I recorded {len(events.loc[events.event.eq('model')]):,} actual base-model fits and {len(events.loc[events.event.eq('preprocessing')]):,} preprocessing fits. Model-fit counts by stage were " + ", ".join(f"{name}: {int(count)}" for name, count in counts.items()) + ". Calibration's internal fits are included. Fit diagnostics record convergence and fitting context; preprocessing events record fitting-row fingerprints.", "",
              "I retained group outcomes for all five audit attributes, using fixed age bands and a separate missing group. Small groups and descriptive error-rate differences do not establish causal fairness. Paired fold differences are descriptive; I have not treated them as significance tests or independent repeated samples.", "",
              "The four-configuration search is deliberately limited. It does not establish the best possible neural architecture, and the three seeds do not prove stability. I did not select the best seed, form a neural ensemble or repeatedly expand the search after inspecting outer scores. I still need to justify the final model and error allowance before freezing the app and evaluating the reserved test split.", "",
              "The live SHAP helper is specific to logistic regression. Deploying another model would require a justified design change, compatible explanations, new references, applicant reasons and app tests. This study saves result evidence rather than a replacement fitted credit model.", "",
              "## Evidence files", "",
              "[Protocol](../protocol.json) · [Run metadata](metadata.json) · [Outer prediction records](oof_predictions.csv) · [Pooled results](summary.csv) · [Fold results](cv_folds.csv) · [Paired fold differences](paired_fold_differences.csv) · [Inner results](inner_results.csv) · [Configuration selection](selection.csv) · [Seed summaries](seed_summary.csv) · [Group errors](group_errors.csv) · [Calibration bins](calibration.csv) · [Learning curves](learning_curves.csv) · [Fit events](fit_events.csv) · [EBM term contributions](ebm_terms.csv)", ""]
    if learning.empty:
        lines = [line for line in lines if line != "![Fixed-model learning curves](learning_curves.png)"]
        for index, line in enumerate(lines):
            if line.startswith("The fixed-model learning curves used"):
                lines[index] = "The optional learning-curve diagnostic was not run in this invocation. No training–validation curve conclusions are reported for it."
            elif line.startswith("The shaded ranges describe"):
                lines[index] = "The optional learning-curve diagnostic was not run in this invocation."
    else:
        full = learning.loc[learning.fraction.eq(1.0)]
        neural = full.loc[full.model.str.startswith("mlp_")]
        logistic = full.loc[full.model.eq("logistic_regression")]
        def curve_mean(frame, partition, metric):
            """This gives me the mean of one metric for one partition of the learning curves."""
            return float(frame.loc[frame.partition.eq(partition), metric].mean())
        interpretation = (
            f"At the full outer-training size, the fixed network's mean training average precision was {curve_mean(neural, 'training', 'average_precision'):.4f}, compared with {curve_mean(neural, 'validation', 'average_precision'):.4f} on validation. Its Brier scores were {curve_mean(neural, 'training', 'brier_score'):.4f} and {curve_mean(neural, 'validation', 'brier_score'):.4f}. This substantial training–validation gap is evidence of overfitting for the fixed eight-unit, alpha=1 configuration on these partitions. Logistic regression's corresponding AP values were {curve_mean(logistic, 'training', 'average_precision'):.4f} and {curve_mean(logistic, 'validation', 'average_precision'):.4f}. The curves diagnose the fixed network; they do not measure a training–validation gap for the tuned version."
        )
        position = lines.index("![Fixed-model learning curves](learning_curves.png)")
        lines[position:position] = [interpretation, ""]
    Path(path).write_text("\n".join(lines))


def write_outputs(output_dir, metadata, predictions, folds, inner, selection, learning, events, ebm_terms):
    """I save independently checked tables and readable experiment evidence."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, seeds, groups, calibration, paired = summarise(predictions, folds)
    frames = {"oof_predictions.csv": predictions, "cv_folds.csv": folds,
              "inner_results.csv": inner, "selection.csv": selection,
              "learning_curves.csv": learning, "fit_events.csv": events,
              "ebm_terms.csv": ebm_terms, "summary.csv": summary,
              "seed_summary.csv": seeds, "group_errors.csv": groups,
              "calibration.csv": calibration, "paired_fold_differences.csv": paired}
    for name, frame in frames.items():
        frame.to_csv(output_dir / name, index=False, float_format="%.17g")
    plot_tradeoff(output_dir / "tradeoff.png", summary)
    if not learning.empty:
        plot_learning(output_dir / "learning_curves.png", learning)
    plot_calibration(output_dir / "calibration.png", calibration)
    write_report(output_dir / "report.md", metadata, summary, selection, learning, events)
    plots = ["tradeoff.png", "calibration.png"]
    if not learning.empty:
        plots.append("learning_curves.png")
    return [*frames, *plots, "report.md"]
