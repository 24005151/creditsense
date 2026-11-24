"""I turn an application into the numbers a model needs, inside one pipeline that is refitted on every training set.

I check each record against the data dictionary, fill the two fields that may be blank, add the income ratios and
encode the categories. Every rule that learns from data (the fill values, the scaling) is fitted only on the rows a
model is trained on, so records used for checking cannot leak into training. The selected EBM uses these same steps
with scaling switched off (see src/model/final_model.py).
"""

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


# The 20 inputs the model may use. The ID, the label and the five audit attributes are deliberately absent.
NUMERIC_COLUMNS = [
    "num_dependents", "months_in_current_job", "annual_income_gbp",
    "monthly_expenses_gbp", "years_at_current_address", "existing_debt_gbp",
    "num_existing_credit_lines", "num_late_payments_24m", "savings_balance_gbp",
    "loan_amount_gbp", "loan_term_months",
]
# Yes/No fields, which I map to 1 and 0.
BINARY_COLUMNS = [
    "has_savings_account", "has_guarantor", "previous_application_declined",
]
# The allowed values for each category, taken from the data dictionary. The order is not a risk ranking; the first
# value is the reference level that one-hot encoding leaves out. I tested ordered scores for credit history and
# current-account status (Entry 36) and kept one-hot encoding.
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
# Two ratios put debt and outgoings in the context of income. The final model adds a third (repayment to income).
RATIO_COLUMNS = ["debt_to_annual_income", "expenses_to_monthly_income"]
INPUT_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS
LOAN_TERMS = (12, 24, 36, 48, 60, 72)  # the only terms the dictionary allows


def select_model_inputs(records):
    """I select the allowed inputs, leaving IDs, labels and audit data outside."""
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Applicant records must be a pandas DataFrame.")
    if not records.columns.is_unique:
        raise ValueError("Applicant records must have unique column names.")
    missing = sorted(set(INPUT_COLUMNS) - set(records.columns))
    if missing:
        raise ValueError(f"Missing input columns: {', '.join(missing)}")
    # I keep the same input order and copy before filling or deriving values.
    return records.loc[:, INPUT_COLUMNS].copy()


def _validate_inputs(records):
    """I check a record against the data dictionary and fail with a clear message rather than score bad data."""
    frame = select_model_inputs(records)
    for column in NUMERIC_COLUMNS:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{column} must contain numeric values.") from exc
        observed = frame[column].dropna()
        if not np.isfinite(observed).all() or (observed < 0).any():
            raise ValueError(f"{column} must contain finite, non-negative values.")
        # Only savings and address tenure have a rule for blanks; any other blank is refused.
        if column not in {"savings_balance_gbp", "years_at_current_address"}:
            if frame[column].isna().any():
                raise ValueError(f"{column} cannot be missing.")
    # The ratios divide by income and term, so zero would break them; a zero loan makes no sense either.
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
    # Structural zeros: no savings account means a balance of exactly zero, and an unemployed applicant has zero months
    # in a current job. A blank in either case would contradict the record, so I refuse it.
    no_savings = frame["has_savings_account"].eq("No")
    if not frame.loc[no_savings, "savings_balance_gbp"].eq(0).all():
        raise ValueError("Applicants without a savings account must have a recorded zero balance.")
    unemployed = frame["employment_status"].eq("Unemployed")
    if not frame.loc[unemployed, "months_in_current_job"].eq(0).all():
        raise ValueError("Unemployed applicants must have zero current-job tenure.")
    return frame


class ApplicationFeatures(TransformerMixin, BaseEstimator):
    """I fill missing savings from account holders only, add the two income ratios and map Yes/No to 1/0.

    This is the first step of the pipeline. fit() learns the savings fill value from the training rows only;
    transform() applies that stored value to any record, so scoring a new applicant never changes it.
    """

    def fit(self, X, y=None):
        """I learn the savings fill value from the training rows, after checking training is possible."""
        frame = _validate_inputs(X)
        # People with no account have a true zero, so the typical balance comes from account holders only.
        account_balances = frame.loc[
            frame["has_savings_account"].eq("Yes"), "savings_balance_gbp"
        ].dropna()
        if account_balances.empty:
            raise ValueError("Training needs an observed savings balance for at least one account holder.")
        # The median imputer later in the pipeline needs at least one observed address tenure to learn from.
        if frame["years_at_current_address"].isna().all():
            raise ValueError("Training needs at least one observed address-history value.")
        self.savings_median_ = float(account_balances.median())
        self.feature_names_in_ = np.asarray(INPUT_COLUMNS, dtype=object)
        self.n_features_in_ = len(INPUT_COLUMNS)
        return self

    def transform(self, X):
        """I apply the stored fill value, add the two ratios and map Yes/No to 1/0."""
        check_is_fitted(self, "savings_median_")
        frame = _validate_inputs(X)
        # I fill blank balances with the stored median; recorded zeros stay as zeros.
        frame["savings_balance_gbp"] = frame["savings_balance_gbp"].fillna(self.savings_median_)
        frame["debt_to_annual_income"] = frame["existing_debt_gbp"] / frame["annual_income_gbp"]
        # Expenses are monthly and income is yearly, so I divide income by 12 to compare like with like.
        frame["expenses_to_monthly_income"] = (
            frame["monthly_expenses_gbp"] / (frame["annual_income_gbp"] / 12)
        )
        if not np.isfinite(frame[RATIO_COLUMNS].to_numpy()).all():
            raise ValueError("Income ratios must be finite.")
        for column in BINARY_COLUMNS:
            frame[column] = frame[column].map({"No": 0, "Yes": 1}).astype(int)
        return frame

    def get_feature_names_out(self, input_features=None):
        """This gives me names of the columns this step passes on: the 20 inputs, then the two ratios."""
        check_is_fitted(self, "savings_median_")
        return np.asarray(INPUT_COLUMNS + RATIO_COLUMNS, dtype=object)


# Saved models record this class under its old path, src.preprocessing (still provided by src/preprocessing.py).
# Keeping that name lets the earlier saved models load unchanged after I reorganised the folders.
ApplicationFeatures.__module__ = "src.preprocessing"


def build_preprocessor():
    """This gives me fresh, unfitted preparation steps; they learn their values only when their pipeline is fitted."""
    # Savings is already filled by ApplicationFeatures, so this median imputer only ever fills address tenure.
    # Scaling puts amounts, counts and ratios on a comparable scale for logistic regression's penalty.
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS + RATIO_COLUMNS),
        ("binary", "passthrough", BINARY_COLUMNS),
        # Listing the categories up front gives every fold the same columns, even if a fold lacks a rare value.
        ("categorical", OneHotEncoder(
            categories=[CATEGORIES[column] for column in CATEGORICAL_COLUMNS],
            drop="first", handle_unknown="error", sparse_output=False,
        ), CATEGORICAL_COLUMNS),
    ], remainder="drop", verbose_feature_names_out=True)
    # The ratios are added first so the column step can impute and scale them like the other numbers.
    return Pipeline([("features", ApplicationFeatures()), ("columns", columns)])


def build_model_pipeline(estimator=None):
    """I join the preparation and a model in one pipeline, so they are fitted, saved and loaded together."""
    # The default is my original logistic regression: no class weighting and the standard penalty strength.
    if estimator is None:
        estimator = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, tol=1e-6,
            class_weight=None, random_state=RANDOM_STATE,
        )
    # Fitting the pipeline fits the preparation and the model on the same rows, which is what keeps folds clean.
    return Pipeline([("preprocessing", build_preprocessor()), ("model", estimator)])
