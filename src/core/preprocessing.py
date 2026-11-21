"""Preprocessing for the first interpretable credit-risk baseline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.core.config import RANDOM_STATE


NUMERIC_COLUMNS = [
    "num_dependents", "months_in_current_job", "annual_income_gbp",
    "monthly_expenses_gbp", "years_at_current_address", "existing_debt_gbp",
    "num_existing_credit_lines", "num_late_payments_24m", "savings_balance_gbp",
    "loan_amount_gbp", "loan_term_months",
]
BINARY_COLUMNS = [
    "has_savings_account", "has_guarantor", "previous_application_declined",
]
# These are allowed application categories, not an ordering of default risk.
# The first category is the reference level in the one-hot encoding.
CATEGORIES = {
    "region": [
        "London", "Midlands", "North East", "North West", "Northern Ireland",
        "Scotland", "South East", "South West", "Wales", "Yorkshire",
    ],
    "employment_status": [
        "Permanent", "Fixed-term", "Self-employed", "Zero-hours", "Unemployed", "Retired",
    ],
    "credit_history": [
        "All paid on time", "Existing credits paid", "No credits taken",
        "Past delays", "Critical account",
    ],
    "checking_account_status": [
        "No account", "Overdrawn", "0 to 500 GBP", "500 GBP or more",
    ],
    "loan_purpose": [
        "Car", "Business", "Debt consolidation", "Education", "Holiday",
        "Home improvement", "Medical", "Other",
    ],
    "application_channel": ["Online", "Branch", "Broker", "Phone"],
}
CATEGORICAL_COLUMNS = list(CATEGORIES)
RATIO_COLUMNS = ["debt_to_annual_income", "expenses_to_monthly_income"]
INPUT_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS
LOAN_TERMS = (12, 24, 36, 48, 60, 72)


def select_model_inputs(records):
    """Select the allowed inputs, leaving IDs, labels and audit data outside."""
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Applicant records must be a pandas DataFrame.")
    if not records.columns.is_unique:
        raise ValueError("Applicant records must have unique column names.")
    missing = sorted(set(INPUT_COLUMNS) - set(records.columns))
    if missing:
        raise ValueError(f"Missing input columns: {', '.join(missing)}")
    # Keep the same input order and copy before filling or deriving values.
    return records.loc[:, INPUT_COLUMNS].copy()


def _validate_inputs(records):
    frame = select_model_inputs(records)
    for column in NUMERIC_COLUMNS:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{column} must contain numeric values.") from exc
        observed = frame[column].dropna()
        if not np.isfinite(observed).all() or (observed < 0).any():
            raise ValueError(f"{column} must contain finite, non-negative values.")
        # These two fields are the ones with a fitted rule for missing values.
        if column not in {"savings_balance_gbp", "years_at_current_address"}:
            if frame[column].isna().any():
                raise ValueError(f"{column} cannot be missing.")
    # Both ratios divide by income. The requested amount and term must also be positive.
    for column in ["annual_income_gbp", "loan_amount_gbp", "loan_term_months"]:
        if (frame[column] <= 0).any():
            raise ValueError(f"{column} must be greater than zero.")
    if not frame["loan_term_months"].isin(LOAN_TERMS).all():
        raise ValueError("loan_term_months must be one of 12, 24, 36, 48, 60 or 72 months.")
    for column in BINARY_COLUMNS:
        if not frame[column].isin(["Yes", "No"]).all():
            raise ValueError(f"{column} must be Yes or No.")
    for column, allowed in CATEGORIES.items():
        if not frame[column].isin(allowed).all():
            raise ValueError(f"{column} contains a missing or unsupported category.")
    # Preserve the recorded zeros that represent no account or no current job.
    no_savings = frame["has_savings_account"].eq("No")
    if not frame.loc[no_savings, "savings_balance_gbp"].eq(0).all():
        raise ValueError("Applicants without a savings account must have a recorded zero balance.")
    unemployed = frame["employment_status"].eq("Unemployed")
    if not frame.loc[unemployed, "months_in_current_job"].eq(0).all():
        raise ValueError("Unemployed applicants must have zero current-job tenure.")
    return frame


class ApplicationFeatures(TransformerMixin, BaseEstimator):
    """Fit account-holder savings imputation and construct two income ratios."""

    def fit(self, X, y=None):
        frame = _validate_inputs(X)
        # Learn from observed balances in this fit, leaving out people with no account.
        account_balances = frame.loc[
            frame["has_savings_account"].eq("Yes"), "savings_balance_gbp"
        ].dropna()
        if account_balances.empty:
            raise ValueError("Training needs an observed savings balance for at least one account holder.")
        # The numeric imputer needs an observed address tenure to learn its median.
        if frame["years_at_current_address"].isna().all():
            raise ValueError("Training needs at least one observed address-history value.")
        self.savings_median_ = float(account_balances.median())
        self.feature_names_in_ = np.asarray(INPUT_COLUMNS, dtype=object)
        self.n_features_in_ = len(INPUT_COLUMNS)
        return self

    def transform(self, X):
        check_is_fitted(self, "savings_median_")
        frame = _validate_inputs(X)
        # Fill missing savings with the fitted median and leave recorded zeros in place.
        frame["savings_balance_gbp"] = frame["savings_balance_gbp"].fillna(self.savings_median_)
        frame["debt_to_annual_income"] = frame["existing_debt_gbp"] / frame["annual_income_gbp"]
        # Match monthly expenses to monthly income before forming the second ratio.
        frame["expenses_to_monthly_income"] = (
            frame["monthly_expenses_gbp"] / (frame["annual_income_gbp"] / 12)
        )
        if not np.isfinite(frame[RATIO_COLUMNS].to_numpy()).all():
            raise ValueError("Income ratios must be finite.")
        for column in BINARY_COLUMNS:
            frame[column] = frame[column].map({"No": 0, "Yes": 1}).astype(int)
        return frame

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "savings_median_")
        return np.asarray(INPUT_COLUMNS + RATIO_COLUMNS, dtype=object)


# The saved models record this class under its original path, src.preprocessing, which
# src/preprocessing.py still provides. Keeping that recorded name leaves the models'
# fingerprints unchanged, so the SHAP and LIME references and app policy stay valid.
ApplicationFeatures.__module__ = "src.preprocessing"


def build_preprocessor():
    """Return fresh preprocessing steps, fitted only when their pipeline fits."""
    # Savings has its own fill rule. This imputer handles missing address tenure.
    # Scaling brings numeric inputs and ratios onto a comparable scale.
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS + RATIO_COLUMNS),
        ("binary", "passthrough", BINARY_COLUMNS),
        # Fixed categories keep the encoded columns consistent across folds.
        ("categorical", OneHotEncoder(
            categories=[CATEGORIES[column] for column in CATEGORICAL_COLUMNS],
            drop="first", handle_unknown="error", sparse_output=False,
        ), CATEGORICAL_COLUMNS),
    ], remainder="drop", verbose_feature_names_out=True)
    # Derive ratios before the column transformer selects and scales them.
    return Pipeline([("features", ApplicationFeatures()), ("columns", columns)])


def build_model_pipeline(estimator=None):
    """Bundle the fitted transformations and estimator in one saved object."""
    if estimator is None:
        estimator = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, tol=1e-6,
            class_weight=None, random_state=RANDOM_STATE,
        )
    # Each fit learns the preprocessing and estimator from the same rows.
    return Pipeline([("preprocessing", build_preprocessor()), ("model", estimator)])
