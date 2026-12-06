"""Shared code for the post-freeze side experiments.

Safety rules this code follows:
- It reads only data/processed/train.csv (the 4,800 development rows). It never opens data/processed/test.csv.
- It imports the project's own preparation and model code (src/core/preprocessing.py, src/model/final_model.py)
  and does not change any project file.
- Everything it writes goes inside experiments/post_freeze_checks/results/.
- Nothing here changes the saved model, its cutoff, the reports or the app.
"""

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = RESULTS / "cache"


def find_root():
    """Find the CreditSense project folder: CREDITSENSE_ROOT if set, otherwise the nearest parent with src/core."""
    env = os.environ.get("CREDITSENSE_ROOT")
    candidates = [Path(env).expanduser()] if env else list(HERE.parents)
    for candidate in candidates:
        if (candidate / "src" / "core" / "config.py").is_file():
            return candidate.resolve()
    raise SystemExit("Could not find the CreditSense project. Put this folder in experiments/ or set CREDITSENSE_ROOT.")


ROOT = find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402

from src.core.config import PROCESSED_DIR, RANDOM_STATE, TARGET  # noqa: E402
from src.core.preprocessing import (  # noqa: E402
    BINARY_COLUMNS, CATEGORICAL_COLUMNS, CATEGORIES, NUMERIC_COLUMNS, RATIO_COLUMNS, _validate_inputs,
)
from src.model.final_model import (  # noqa: E402
    AFFORDABILITY, DECREASING, EBM_PARAMETERS, INCREASING, AffordabilityFeatures,
)

# Fingerprint of the application IDs in data/processed/train.csv, in file order (checked on 30 November 2026).
TRAIN_FINGERPRINT = "742fb68d9552b724c1e9c25b140a8cf6c46632ec343a4d834459aea03920e32d"
FALSE_FLAG_SHARE = 0.05  # the project's rule: flag no more than 5% of development non-defaulters
EXTRA_FOLD_SEEDS = (1, 2, 3, 4, 5)  # extra fold splits used to check that a difference is not a one-off

RELATIVE = "income_to_region_median"
# Features built by combining existing columns. Each takes the prepared frame (savings filled, ratios added).
NEW_FEATURES = {
    "residual_monthly_income": lambda f: f["annual_income_gbp"] / 12 - f["monthly_expenses_gbp"]
    - f["loan_amount_gbp"] / f["loan_term_months"],
    "total_debt_to_income": lambda f: (f["existing_debt_gbp"] + f["loan_amount_gbp"]) / f["annual_income_gbp"],
    "loan_to_income": lambda f: f["loan_amount_gbp"] / f["annual_income_gbp"],
    "savings_months_cover": lambda f: f["savings_balance_gbp"] / f["monthly_expenses_gbp"],
    "savings_to_loan": lambda f: f["savings_balance_gbp"] / f["loan_amount_gbp"],
    "late_per_credit_line": lambda f: f["num_late_payments_24m"] / np.maximum(1, f["num_existing_credit_lines"]),
    "outgoings_to_income": lambda f: (f["monthly_expenses_gbp"] + f["loan_amount_gbp"] / f["loan_term_months"])
    / (f["annual_income_gbp"] / 12),
}
# Direction rules for the new features, using the same reasoning as the project's own rules.
RAISES_RISK = set(INCREASING) | {"total_debt_to_income", "loan_to_income", "late_per_credit_line", "outgoings_to_income"}
LOWERS_RISK = set(DECREASING) | {RELATIVE, "residual_monthly_income", "savings_months_cover", "savings_to_loan"}


class ExperimentFeatures(AffordabilityFeatures):
    """The project's preparation and repayment ratio, plus optional experiment features.

    region_income: None, "add" (append income / regional median) or "replace" (the income input becomes that ratio;
    the three project ratios still use the applicant's own income). Regional medians are learned in fit(), so only
    the rows a model is trained on are used. extras: names from NEW_FEATURES to append.
    """

    def __init__(self, region_income=None, extras=()):
        self.region_income = region_income
        self.extras = extras

    def fit(self, X, y=None):
        super().fit(X, y)
        if self.region_income:
            frame = _validate_inputs(X)
            medians = frame.groupby("region")["annual_income_gbp"].median()
            self.region_median_ = {r: float(m) for r, m in medians.items()}
            self.overall_income_median_ = float(frame["annual_income_gbp"].median())
        return self

    def transform(self, X):
        frame = super().transform(X)
        for name in self.extras:
            frame[name] = NEW_FEATURES[name](frame)
            if not np.isfinite(frame[name]).all():
                raise ValueError(f"{name} must be finite.")
        if self.region_income:
            check_is_fitted(self, "region_median_")
            medians = frame["region"].map(self.region_median_).fillna(self.overall_income_median_).astype(float)
            relative = frame["annual_income_gbp"] / medians
            if self.region_income == "add":
                frame[RELATIVE] = relative
            else:
                frame["annual_income_gbp"] = relative
        return frame

    def get_feature_names_out(self, input_features=None):
        names = [*super().get_feature_names_out(input_features), *self.extras]
        return np.asarray(names + ([RELATIVE] if self.region_income == "add" else []), dtype=object)


@dataclass(frozen=True)
class Spec:
    """One model to test. The default Spec is the selected model exactly as the project builds it."""

    label: str
    model: str = "ebm"  # ebm | logistic | boosting
    drop: tuple = ()  # inputs left out (a categorical column is removed as a whole)
    extras: tuple = ()  # names from NEW_FEATURES
    region_income: str = None
    interactions: object = 0  # number of automatic pairs, or a tuple of (input, input) name pairs
    note: str = field(default="", compare=False)

    def key(self):
        """Cache key from everything except the label, so identical models share saved scores."""
        text = repr((self.model, self.drop, self.extras, self.region_income, self.interactions))
        return hashlib.sha1(text.encode()).hexdigest()[:12]


def numeric_inputs(spec):
    base = NUMERIC_COLUMNS + RATIO_COLUMNS + [AFFORDABILITY]
    kept = [c for c in base if c not in spec.drop]
    return kept + ([RELATIVE] if spec.region_income == "add" else []) + list(spec.extras)


def model_input_names(spec):
    """The model's input names in order (numbers, Yes/No fields, then one column per category except the first)."""
    binary = [c for c in BINARY_COLUMNS if c not in spec.drop]
    categorical = [c for c in CATEGORICAL_COLUMNS if c not in spec.drop]
    return numeric_inputs(spec) + binary + [f"{c}_{v}" for c in categorical for v in CATEGORIES[c][1:]]


def build(spec):
    """An unfitted pipeline for a Spec. With the default Spec this matches src/model/final_model.py exactly."""
    from interpret.glassbox import ExplainableBoostingClassifier

    binary = [c for c in BINARY_COLUMNS if c not in spec.drop]
    categorical = [c for c in CATEGORICAL_COLUMNS if c not in spec.drop]
    scaler = StandardScaler() if spec.model == "logistic" else "passthrough"
    transformers = [("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]),
                     numeric_inputs(spec))]
    if binary:
        transformers.append(("binary", "passthrough", binary))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(categories=[CATEGORIES[c] for c in categorical], drop="first",
                                                          handle_unknown="error", sparse_output=False), categorical))
    columns = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    features = ExperimentFeatures(spec.region_income, tuple(spec.extras))
    if spec.model == "ebm":
        interactions = spec.interactions
        if isinstance(interactions, tuple):
            names = model_input_names(spec)
            interactions = [(names.index(a), names.index(b)) for a, b in interactions]
        estimator = ExplainableBoostingClassifier(**dict(EBM_PARAMETERS, interactions=interactions))
    elif spec.model == "logistic":
        # The project's original logistic regression settings.
        estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-6, class_weight=None,
                                       random_state=RANDOM_STATE)
    else:
        # scikit-learn defaults, not the project's tuned boosting settings.
        estimator = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    return Pipeline([("preprocessing", Pipeline([("features", features), ("columns", columns)])), ("model", estimator)])


def input_names(pipeline):
    return [name.split("__", 1)[1] for name in pipeline.named_steps["preprocessing"].get_feature_names_out()]


def monotonize(pipeline):
    """Apply the direction rules after fitting, as src/model/final_model.py does (pairs are left free)."""
    model = pipeline.named_steps["model"]
    for index, name in enumerate(input_names(pipeline)):
        if tuple(model.term_features_[index]) != (index,):
            raise ValueError("Each single-input term must use exactly one input, in input order.")
        if name in RAISES_RISK or name in LOWERS_RISK:
            model.monotonize(index, increasing=name in RAISES_RISK, passthrough=0.0)
    return pipeline


def fit(spec, X, y):
    pipeline = build(spec).fit(X, y)
    return monotonize(pipeline) if spec.model == "ebm" else pipeline


def passes_constraint(pipeline):
    """The project's interpretability test: single-input terms only, and each ruled input moves one way only."""
    model = pipeline.named_steps["model"]
    names = input_names(pipeline)
    single = all(tuple(features) == (index,) for index, features in enumerate(model.term_features_))
    directions = True
    for index, name in enumerate(names):
        if name in RAISES_RISK or name in LOWERS_RISK:
            steps = np.diff(np.asarray(model.term_scores_[index][1:-1], dtype=float))
            directions &= bool((steps >= -1e-12).all()) if name in RAISES_RISK else bool((steps <= 1e-12).all())
    return dict(single_input_terms=single, directions_followed=directions, passed=single and directions,
                terms=len(model.term_features_))


def load_development():
    """Load the 4,800 development rows and check they are the expected file."""
    path = PROCESSED_DIR / "train.csv"
    train = pd.read_csv(path)
    fingerprint = hashlib.sha256(",".join(train["application_id"]).encode()).hexdigest()
    if fingerprint != TRAIN_FINGERPRINT:
        raise SystemExit(f"{path} is not the expected development file; stopping.")
    return train


def folds(train, seed=RANDOM_STATE):
    """The project's usual folds when seed is 42; other seeds give the extra splits."""
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, train[TARGET]))
    fold_ids = np.zeros(len(train), dtype=int)
    for number, (_, check_rows) in enumerate(splits, 1):
        fold_ids[check_rows] = number
    return splits, fold_ids


def _score_fold(spec, X, y, fit_rows, check_rows):
    model = fit(spec, X.iloc[fit_rows], y.iloc[fit_rows])
    return check_rows, model.predict_proba(X.iloc[check_rows])[:, 1]


def held_out_scores(spec, X, seed, jobs):
    """Out-of-fold default probabilities for every development row, cached in results/cache/."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{spec.key()}_s{seed}.npy"
    if path.is_file():
        return np.load(path)
    from joblib import Parallel, delayed

    y = X[TARGET]
    splits, _ = folds(X, seed)
    scores = np.full(len(X), np.nan)
    for check_rows, fold_scores in Parallel(n_jobs=jobs)(delayed(_score_fold)(spec, X, y, f, c) for f, c in splits):
        scores[check_rows] = fold_scores
    if not np.isfinite(scores).all():
        raise RuntimeError("Every development row needs one held-out score.")
    np.save(path, scores)
    return scores


def cutoff_for_budget(scores, labels, max_false_flags):
    """Copy of the project's rule (src/studies/review_validation.py): the lowest cutoff within the false-flag budget."""
    negative_scores = np.sort(scores[labels == 0])[::-1]
    if max_false_flags == len(negative_scores):
        return 0.0
    excluded_score = negative_scores[max_false_flags]
    eligible_scores = scores[scores > excluded_score]
    return float(eligible_scores.min()) if eligible_scores.size else float("inf")


def evaluate(train, scores):
    """Pooled metrics, and errors at the project's false-flag budget, including the two audited gaps."""
    y = train[TARGET].to_numpy()
    budget = int((y == 0).sum()) * int(FALSE_FLAG_SHARE * 100) // 100
    flags = scores >= cutoff_for_budget(scores, y, budget)
    tp, fp = int((flags & (y == 1)).sum()), int((flags & (y == 0)).sum())

    def false_flag_rate(column, value):
        rows = train[column].eq(value).to_numpy() & (y == 0)
        return flags[rows].mean() * 100

    return dict(auc=roc_auc_score(y, scores), ap=average_precision_score(y, scores), brier=brier_score_loss(y, scores),
                false_flags=fp, defaults_caught=tp, recall=tp / (y == 1).sum(), precision=tp / (tp + fp),
                gap_female_minus_male=false_flag_rate("sex", "Female") - false_flag_rate("sex", "Male"),
                gap_renting_minus_mortgage=false_flag_rate("housing_status", "Renting")
                - false_flag_rate("housing_status", "Mortgage"))


def compare(train, specs, seeds, jobs, reference="baseline"):
    """Evaluate every Spec on every fold split; return per-split rows and a summary against the reference."""
    rows = []
    for spec in specs:
        for seed in seeds:
            result = evaluate(train, held_out_scores(spec, train, seed, jobs))
            rows.append(dict(model=spec.label, fold_seed=seed, **result))
            print(f"  {spec.label} (folds {seed}): AUC {result['auc']:.4f}", flush=True)
    detail = pd.DataFrame(rows)
    return detail, summarise(detail, {spec.label: spec.note for spec in specs}, reference)


def summarise(detail, notes, reference="baseline"):
    """Average each model over its fold splits and count the splits where it beat the reference."""
    ref = detail[detail["model"] == reference].set_index("fold_seed")
    summary = []
    for label, note in notes.items():
        own = detail[detail["model"] == label].set_index("fold_seed")
        diff = own[["auc", "ap", "brier", "defaults_caught"]] - ref[["auc", "ap", "brier", "defaults_caught"]]
        project = own.loc[RANDOM_STATE] if RANDOM_STATE in own.index else own.iloc[0]
        summary.append(dict(
            model=label, auc=own["auc"].mean(), ap=own["ap"].mean(), brier=own["brier"].mean(),
            defaults_caught=own["defaults_caught"].mean(),
            auc_change=diff["auc"].mean(), ap_change=diff["ap"].mean(), brier_change=diff["brier"].mean(),
            caught_change=diff["defaults_caught"].mean(),
            splits=len(own), auc_better=int((diff["auc"] > 0).sum()), ap_better=int((diff["ap"] > 0).sum()),
            brier_better=int((diff["brier"] < 0).sum()),
            gap_female_minus_male_project_folds=project["gap_female_minus_male"],
            gap_renting_minus_mortgage_project_folds=project["gap_renting_minus_mortgage"], note=note))
    return pd.DataFrame(summary)


def markdown_table(frame, digits=4):
    """A simple Markdown table without extra packages (counts to 1 decimal place, gaps to 2)."""
    def places(column):
        if "caught" in column:
            return 1
        if "gap" in column:
            return 2
        return digits

    def cell(value, column):
        if isinstance(value, (float, np.floating)):
            return f"{value:.{places(column)}f}"
        return str(value)

    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(v, c) for v, c in zip(row, columns)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def output_dir(name):
    path = (RESULTS / name).resolve()
    if RESULTS.resolve() not in path.parents:
        raise ValueError("Outputs must stay inside results/.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_report(name, title, intro, summary, detail, extra=""):
    folder = output_dir(name)
    summary.to_csv(folder / "summary.csv", index=False)
    detail.to_csv(folder / "per_split.csv", index=False)
    shown = summary.drop(columns=["note"]).rename(columns=lambda c: c.replace("_", " "))
    notes = [f"- **{m}**: {n}" for m, n in zip(summary["model"], summary["note"]) if n]
    text = (f"# {title}\n\n{intro}\n\n"
            "Averages over the fold splits listed; changes are against the baseline on the same splits. "
            "'better' counts the splits where the model beat the baseline (lower is better for Brier). "
            "Defaults caught are at the project's 5% false-flag budget (178 of 3,574 non-defaulters). "
            "The two gaps are false-flag rate differences in percentage points on the project folds.\n\n"
            f"{markdown_table(shown)}\n\n" + ("\n".join(notes) + "\n\n" if notes else "") + extra +
            "\n\n_Development data only. The reserved test set was not used._\n")
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(f"Wrote {folder / 'report.md'}")


def standard_args(description):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true", help="use only the project's folds (faster, less evidence)")
    parser.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1), help="folds fitted at the same time")
    args = parser.parse_args()
    seeds = (RANDOM_STATE,) if args.quick else (RANDOM_STATE, *EXTRA_FOLD_SEEDS)
    return args, seeds
