"""I run the declared neural tuning, sigmoid calibration and additive EBM study."""

import argparse
from contextvars import ContextVar
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

from experiments.neural_network.run import _budget, _metrics, CAP_LABELS, CAPS
from src.studies.compare_models import make_candidates
from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import ApplicationFeatures, INPUT_COLUMNS, build_model_pipeline, select_model_inputs
from src.studies.review_validation import cutoff_for_budget
from src.studies.tune_logistic_policy import validate_training_path


DIRECTORY = ROOT / "experiments" / "neural_followup"
PROTOCOL_FILE = DIRECTORY / "protocol.json"
CONFIGS = {"h4_a1": (4, 1.0), "h4_a10": (4, 10.0), "h8_a1": (8, 1.0), "h8_a10": (8, 10.0)}
SEEDS = (42, 43, 44)
MLP_PARAMETERS = dict(activation="tanh", solver="lbfgs", max_iter=5000,
                      max_fun=100000, tol=1e-5, early_stopping=False)
EBM_PARAMETERS = dict(interactions=0, outer_bags=8, inner_bags=0, learning_rate=0.02,
                      max_rounds=5000, early_stopping_rounds=50, n_jobs=1, random_state=42)
_ACTIVE_FIT = ContextVar("neural_followup_fit", default=None)


def _hash_indices(index):
    """This gives me a fingerprint of the row numbers a step was fitted on, so the audit can prove which rows it saw."""
    return hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()


class AuditedFeatures(ApplicationFeatures):
    """I record the raw fitting rows before any learned transformation."""

    def fit(self, X, y=None):
        """I fit the shared preparation, then record which rows it was fitted on."""
        fitted = super().fit(X, y)
        active = _ACTIVE_FIT.get()
        if active is not None:
            context, events = active
            events.append(dict(**context, event="preprocessing", fit_rows=len(X),
                               row_index_sha256=_hash_indices(X.index)))
        return fitted


class AuditedMLP(MLPClassifier):
    """I count each fitted network, including calibration's internal clones."""

    def fit(self, X, y, sample_weight=None):
        """I fit the network, then record which rows it was fitted on and how long it took."""
        started = time.monotonic()
        fitted = super().fit(X, y, sample_weight=sample_weight)
        active = _ACTIVE_FIT.get()
        if active is not None:
            context, events = active
            events.append(dict(**context, event="model", fit_rows=len(X),
                               iterations=int(self.n_iter_), transformed_inputs=int(self.n_features_in_),
                               parameter_count=sum(a.size for a in [*self.coefs_, *self.intercepts_]),
                               regularised_loss=float(self.loss_), fit_seconds=time.monotonic() - started))
        return fitted


def _audit_pipeline(pipeline):
    """I swap in the preparation step that records every fit, for the leakage audit."""
    pipeline.set_params(preprocessing__features=AuditedFeatures())
    return pipeline


def make_mlp(config, seed):
    """This gives me a neural-network pipeline for one declared width and penalty setting, with the given seed."""
    width, alpha = CONFIGS[config]
    return _audit_pipeline(build_model_pipeline(AuditedMLP(
        hidden_layer_sizes=(width,), alpha=alpha, random_state=seed, **MLP_PARAMETERS)))


def make_logistic():
    """This gives me the original logistic regression pipeline, with fit recording switched on."""
    return _audit_pipeline(make_candidates()["logistic_regression"])


def make_ebm():
    # The experiment's dependency is optional for the live Gradio application.
    """This gives me the additive EBM pipeline, without scaling, with fit recording switched on."""
    from interpret.glassbox import ExplainableBoostingClassifier
    pipeline = build_model_pipeline(ExplainableBoostingClassifier(**EBM_PARAMETERS))
    pipeline.set_params(preprocessing__columns__numeric__scaler="passthrough")
    return _audit_pipeline(pipeline)


def make_calibrated(seed, cv_seed):
    # I wrap the full pipeline so each calibration split learns its own preprocessing.
    """This gives me the fixed network with sigmoid calibration learned on three inner folds."""
    return CalibratedClassifierCV(
        estimator=make_mlp("h8_a1", seed), method="sigmoid", ensemble=False, n_jobs=1,
        cv=StratifiedKFold(3, shuffle=True, random_state=cv_seed))


def fit_model(estimator, X, y, context, diagnostics):
    """I fit one estimator, stopping on non-convergence and recording what was fitted and how long it took."""
    token = _ACTIVE_FIT.set((dict(context), diagnostics))
    started = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            fitted = estimator.fit(X, y)
        if hasattr(fitted, "named_steps") and not isinstance(fitted.named_steps["model"], AuditedMLP):
            model = fitted.named_steps["model"]
            iterations = getattr(model, "n_iter_", getattr(model, "best_iteration_", None))
            diagnostics.append(dict(**context, event="model", fit_rows=len(X),
                                    iterations=int(np.asarray(iterations).max()) if iterations is not None else None,
                                    transformed_inputs=int(model.n_features_in_),
                                    fit_seconds=time.monotonic() - started))
        return fitted
    finally:
        _ACTIVE_FIT.reset(token)


def _cutoffs(y, scores, **context):
    """This gives me the cutoff for each allowance from one set of held-out scores, with its errors."""
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Each validation row needs a finite probability between zero and one.")
    rows = []
    for cap in CAPS:
        budget = _budget(int(y.eq(0).sum()), cap)
        cutoff = float(cutoff_for_budget(scores, y.to_numpy(), budget))
        metrics = _metrics(y, scores, scores >= cutoff)
        if metrics["fp"] > budget:
            raise RuntimeError("The inner cutoff exceeded its false-flag budget.")
        rows.append(dict(**context, cap=cap, cap_label=CAP_LABELS[cap], cutoff=cutoff,
                         inner_false_flag_cap=budget, **metrics))
    return rows


def configuration_scores(inner_rows):
    """This gives me average inner-fold results for each network setting, best first."""
    frame = pd.DataFrame(inner_rows)
    primary = frame.loc[frame.cap.eq(CAPS[0]) & frame.model.str.startswith("mlp_grid_")]
    rows = []
    for config, (width, alpha) in CONFIGS.items():
        selected = primary.loc[primary.config.eq(config)]
        if len(selected) != len(SEEDS) or set(selected.seed) != set(SEEDS):
            raise ValueError("Configuration selection requires all three declared training seeds.")
        rows.append(dict(config=config, mean_tp=float(selected.tp.mean()), mean_fp=float(selected.fp.mean()),
                         mean_ap=float(selected.average_precision.mean()), width=width, alpha=alpha))
    return pd.DataFrame(rows).sort_values(
        ["mean_tp", "mean_fp", "mean_ap", "width", "alpha"],
        ascending=[False, True, False, True, False], kind="stable").reset_index(drop=True)


def select_configuration(inner_rows):
    """This gives me the network setting with the best inner-fold result."""
    return str(configuration_scores(inner_rows).iloc[0].config)


def _inner_scores(factory, X, y, splits, context, diagnostics):
    """This gives me held-out scores for every inner fold, each from a model fitted on the other inner folds."""
    scores = np.full(len(X), np.nan)
    for inner_fold, (training, validation) in enumerate(splits, 1):
        estimator = factory(inner_fold)
        fit_context = dict(**context, inner_fold=inner_fold)
        fitted = fit_model(estimator, X.iloc[training], y.iloc[training], fit_context, diagnostics)
        scores[validation] = fitted.predict_proba(X.iloc[validation])[:, 1]
    return scores


def _write_json(path, value):
    """I save a value as strict JSON."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _read_protocol(outer_splits, inner_splits, review_date):
    """I load the saved plan and stop if the code no longer matches it."""
    declared = json.loads(PROTOCOL_FILE.read_text())
    if (declared["configs"] != {k: list(v) for k, v in CONFIGS.items()}
            or declared["seeds"] != list(SEEDS) or declared["mlp_parameters"] != MLP_PARAMETERS
            or declared["ebm_parameters"] != EBM_PARAMETERS
            or declared["calibration"]["ensemble"] is not False
            or declared["calibration"]["model"] != "h8_a1"):
        raise ValueError("The implementation differs from the declared follow-up protocol.")
    declared.update(review_date=review_date, outer_splits=outer_splits, inner_splits=inner_splits)
    return declared


def run_study(train_file, output_dir, outer_splits=5, inner_splits=3,
              review_date="2026-11-21", include_learning=True):
    """I run the nested neural follow-up, calibration, EBM comparison and learning curves, then save everything."""
    from experiments.neural_followup.learning import run_learning_curves
    from experiments.neural_followup.reporting import write_outputs

    train_file = validate_training_path(train_file)
    protocol = _read_protocol(outer_splits, inner_splits, review_date)
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("Both validation levels require at least two folds.")
    data = pd.read_csv(train_file).reset_index(drop=True)
    if not set([ID_COL, TARGET, *PROTECTED, *INPUT_COLUMNS]).issubset(data.columns):
        raise ValueError("The development table is missing required columns.")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Development identities must be unique and non-missing.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Development labels must contain both zero and one.")
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    splits = list(StratifiedKFold(outer_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new results directory to preserve previous evidence.")
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = ["experiments/neural_followup/run.py", "experiments/neural_followup/learning.py",
               "experiments/neural_followup/reporting.py", "experiments/neural_network/run.py",
               "src/core/preprocessing.py", "src/core/config.py", "src/studies/compare_models.py",
               "src/model/train_baseline.py", "src/studies/review_validation.py", "src/studies/tune_logistic_policy.py"]
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    outer_splits=outer_splits, inner_splits=inner_splits, training_rows=len(data),
                    default_count=int(y.sum()), training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    training_file="data/processed/train.csv" if train_file.name == "train.csv" else str(train_file),
                    protocol_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn", "interpret-core", "matplotlib"]},
                    final_test_used=False, live_app_changed=False, model_saved=False,
                    completed_outer_folds=0, include_learning=include_learning,
                    selected_seed=None, ensemble_created=False)
    _write_json(output_dir / "metadata.json", metadata)
    events, inner_rows, selection_rows, prediction_rows, fold_rows, ebm_rows = [], [], [], [], [], []
    started = time.monotonic()
    learning = pd.DataFrame()

    def add_outer(name, seed, config, fitted, validation, fold, selected_cutoffs):
        """I score one outer validation fold with a fitted model and record its decisions at the inner cutoffs."""
        scores = fitted.predict_proba(X.iloc[validation])[:, 1]
        table = data.iloc[validation][[ID_COL, *PROTECTED, TARGET]].copy()
        table["fold"], table["model"], table["seed"], table["config"] = fold, name, seed, config
        table["probability"] = scores
        for cap in CAPS:
            chosen = next(r for r in selected_cutoffs if r["cap"] == cap)
            cutoff = chosen["cutoff"]
            flags = (scores >= cutoff).astype(int)
            table[f"cutoff_{CAP_LABELS[cap]}"] = cutoff
            table[f"prediction_{CAP_LABELS[cap]}"] = flags
            fold_rows.append(dict(model=name, seed=seed, config=config, fold=fold, cap=cap,
                                  cap_label=CAP_LABELS[cap], cutoff=cutoff,
                                  **_metrics(y.iloc[validation], scores, flags)))
        prediction_rows.append(table)

    try:
        for fold, (training, validation) in enumerate(splits, 1):
            print(f"Follow-up outer fold {fold}/{outer_splits}: four configurations across three seeds", flush=True)
            inner_X, inner_y = X.iloc[training], y.iloc[training]
            inner_splits_list = list(StratifiedKFold(inner_splits, shuffle=True,
                random_state=RANDOM_STATE + fold).split(inner_X, inner_y))
            grid = []
            for config in CONFIGS:
                for seed in SEEDS:
                    context = dict(stage="grid_inner", outer_fold=fold, model=f"mlp_grid_seed_{seed}", seed=seed, config=config)
                    scores = _inner_scores(lambda i, c=config, s=seed: make_mlp(c, s),
                                           inner_X, inner_y, inner_splits_list, context, events)
                    grid.extend(_cutoffs(inner_y, scores, **context))
            selected = select_configuration(grid)
            ranking = configuration_scores(grid)
            ranking["outer_fold"], ranking["selected"] = fold, ranking.config.eq(selected)
            selection_rows.extend(ranking.to_dict(orient="records"))
            for row in grid:
                row["selected"] = row["config"] == selected
            inner_rows.extend(grid)
            print(f"Outer fold {fold}: inner-selected common configuration {selected}; fitting fixed and tuned networks", flush=True)
            for seed in SEEDS:
                fitted_configs = {}
                for family, config in [("fixed", "h8_a1"), ("tuned", selected)]:
                    name = f"mlp_{family}_seed_{seed}"
                    if config not in fitted_configs:
                        context = dict(stage="mlp_outer", outer_fold=fold, model=name, seed=seed, config=config)
                        fitted_configs[config] = fit_model(make_mlp(config, seed), inner_X, inner_y, context, events)
                    chosen = [r for r in grid if r["seed"] == seed and r["config"] == config]
                    add_outer(name, seed, config, fitted_configs[config], validation, fold, chosen)
            print(f"Outer fold {fold}: nested sigmoid calibration of the fixed network", flush=True)
            for seed in SEEDS:
                name = f"mlp_calibrated_seed_{seed}"
                context = dict(stage="calibration_inner", outer_fold=fold, model=name, seed=seed, config="h8_a1")
                scores = _inner_scores(lambda i, s=seed: make_calibrated(s, 2000 + 100 * fold + i),
                                       inner_X, inner_y, inner_splits_list, context, events)
                chosen = _cutoffs(inner_y, scores, **context)
                inner_rows.extend(chosen)
                context["stage"] = "calibration_outer"
                fitted = fit_model(make_calibrated(seed, 3000 + fold), inner_X, inner_y, context, events)
                add_outer(name, seed, "h8_a1", fitted, validation, fold, chosen)
            print(f"Outer fold {fold}: logistic, boosting and additive EBM comparators", flush=True)
            factories = {"logistic_regression": make_logistic,
                         "hist_gradient_boosting": lambda: _audit_pipeline(make_candidates()["hist_gradient_boosting"]),
                         "ebm_additive": make_ebm}
            for name, factory in factories.items():
                context = dict(stage="comparator_inner", outer_fold=fold, model=name, seed=42, config="fixed")
                scores = _inner_scores(lambda i, f=factory: f(), inner_X, inner_y,
                                       inner_splits_list, context, events)
                chosen = _cutoffs(inner_y, scores, **context)
                inner_rows.extend(chosen)
                context["stage"] = "comparator_outer"
                fitted = fit_model(factory(), inner_X, inner_y, context, events)
                add_outer(name, 42, "fixed", fitted, validation, fold, chosen)
                if name == "ebm_additive":
                    model = fitted.named_steps["model"]
                    if any(len(term) != 1 for term in model.term_features_):
                        raise RuntimeError("The additive EBM unexpectedly includes interaction terms.")
                    transformed = fitted.named_steps["preprocessing"].transform(X.iloc[validation])
                    contributions = model.eval_terms(transformed)
                    names = fitted.named_steps["preprocessing"].get_feature_names_out()
                    for term, values in zip(model.term_features_, contributions.T):
                        ebm_rows.append(dict(fold=fold, feature=str(names[term[0]]),
                                             mean_abs_contribution=float(np.abs(values).mean())))
            metadata["completed_outer_folds"] = fold
            _write_json(output_dir / "metadata.json", metadata)
            print(f"Outer fold {fold} complete; no outer labels used for settings or cutoffs", flush=True)
        if include_learning:
            print("Computing fixed-model learning curves at 25%, 50% and 100% of outer training rows", flush=True)
            learning, learning_events = run_learning_curves(X, y, splits, fit_model, make_mlp, make_logistic)
            events.extend(learning_events)
        predictions = pd.concat(prediction_rows, ignore_index=True)
        if predictions.groupby("model")[ID_COL].nunique().ne(len(data)).any():
            raise RuntimeError("Each model series must score each development applicant exactly once.")
        metadata.update(status="writing results", elapsed_seconds=time.monotonic() - started,
                        actual_base_model_fits=sum(r["event"] == "model" for r in events),
                        actual_preprocessing_fits=sum(r["event"] == "preprocessing" for r in events))
        outputs = write_outputs(output_dir, metadata, predictions, pd.DataFrame(fold_rows),
                    pd.DataFrame(inner_rows), pd.DataFrame(selection_rows), learning,
                    pd.DataFrame(events), pd.DataFrame(ebm_rows))
        metadata.update(status="complete", output_sha256={name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in outputs})
        _write_json(output_dir / "metadata.json", metadata)
        return dict(metadata=metadata, predictions=predictions, folds=pd.DataFrame(fold_rows),
                    inner=pd.DataFrame(inner_rows), selection=pd.DataFrame(selection_rows),
                    learning=learning, events=pd.DataFrame(events))
    except Exception as exc:
        pd.DataFrame(events).to_csv(output_dir / "incomplete_fit_events.csv", index=False)
        metadata.update(status="incomplete", error=dict(type=type(exc).__name__, message=str(exc)),
                        elapsed_seconds=time.monotonic() - started, output_sha256={})
        _write_json(output_dir / "metadata.json", metadata)
        raise


def main():
    """When I run this file from the terminal, I run the study and print the pooled results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=DIRECTORY / "results")
    parser.add_argument("--review-date", default="2026-11-21")
    args = parser.parse_args()
    result = run_study(args.train_file, args.output_dir, review_date=args.review_date)
    print(json.dumps({key: result["metadata"][key] for key in ["status", "training_rows", "actual_base_model_fits", "elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
