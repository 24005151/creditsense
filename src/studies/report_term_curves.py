"""I draw the frozen EBM's learned terms for the report: the model's own logic, read without SHAP or LIME.

Figure 1 shows six terms; Figure A11 shows all 48 on one page. Nothing is refitted. Each curve comes straight from
the saved model's bins and scores, so it is exactly what the model adds to an applicant's log-odds for that input.
Each x-axis covers the middle 98% of the 4,800 development applications, so a few extreme values do not squash the
plot. A yes/no or category term has only two scores, so I draw it as one bar: the score when the answer applies
minus the score when it does not. For a category this is the exact change from its first level (for example
London), because an applicant has only one level and every other level's term then adds its "absent" score.
Run from the project folder:
python -m src.studies.report_term_curves
"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src.core.config import PROCESSED_DIR, ROOT
from src.core.preprocessing import BINARY_COLUMNS, CATEGORIES, INPUT_COLUMNS
from src.model.final_model import DECREASING, INCREASING, input_names, load_final_model

OUT = ROOT / "reports" / "technical-report-assets" / "04-ebm-term-curves.png"
ALL_OUT = ROOT / "reports" / "technical-report-assets" / "05-ebm-all-terms.png"
TERMS = [
    ("expenses_to_monthly_income", "Expenses compared with income", "Monthly expenses ÷ monthly income"),
    ("debt_to_annual_income", "Debt compared with income", "Existing debt ÷ yearly income"),
    ("repayment_to_monthly_income", "Loan repayment compared with income", "Monthly principal ÷ monthly income"),
    ("num_late_payments_24m", "Late payments in the last 24 months", "Number of late payments"),
    ("annual_income_gbp", "Income", "Yearly income"),
    ("savings_balance_gbp", "Savings", "Savings balance"),
]
# Short titles for the 14 numeric terms in Figure A11, in the model's order.
NUMERIC_TITLES = {
    "num_dependents": "Dependants",
    "months_in_current_job": "Months in current job",
    "annual_income_gbp": "Income",
    "monthly_expenses_gbp": "Monthly expenses",
    "years_at_current_address": "Years at current address",
    "existing_debt_gbp": "Existing debt",
    "num_existing_credit_lines": "Existing credit lines",
    "num_late_payments_24m": "Late payments in 24 months",
    "savings_balance_gbp": "Savings",
    "loan_amount_gbp": "Loan amount",
    "loan_term_months": "Loan term (months)",
    "debt_to_annual_income": "Debt ÷ yearly income",
    "expenses_to_monthly_income": "Expenses ÷ monthly income",
    "repayment_to_monthly_income": "Repayment ÷ monthly income",
}
BINARY_TITLES = {
    "has_savings_account": "Has a savings account",
    "has_guarantor": "Has a guarantor",
    "previous_application_declined": "Previous application declined",
}
CATEGORY_TITLES = {
    "region": "Region", "employment_status": "Employment", "credit_history": "Credit history",
    "checking_account_status": "Current account", "loan_purpose": "Purpose", "application_channel": "Channel",
}


def term_curve(model, index):
    """The term's bin edges and scores; the first and last scores are for missing and unseen values, so I drop them."""
    cuts = np.asarray(model.bins_[index][0], dtype=float)
    scores = np.asarray(model.term_scores_[index], dtype=float)[1:-1]
    if len(scores) != len(cuts) + 1:
        raise ValueError("Each continuous term needs one score per bin.")
    return cuts, scores


def switch_effect(model, index):
    """For a yes/no or one-hot term, the score when the answer applies minus the score when it does not."""
    _, scores = term_curve(model, index)
    if len(scores) != 2:
        raise ValueError("A yes/no term needs exactly two scores.")
    return float(scores[1] - scores[0])


def switch_label(name):
    """A plain label: the question, or the category and its level."""
    if name in BINARY_TITLES:
        return BINARY_TITLES[name]
    for column, title in CATEGORY_TITLES.items():
        if name.startswith(column + "_"):
            return f"{title}: {name[len(column) + 1:]}"
    raise KeyError(f"No label for {name}.")


def all_terms_figure(model, names, prepared):
    """Figure A11: every one of the 48 terms, on one shared log-odds scale. I return the names I drew."""
    numeric = [name for name in names if name in NUMERIC_TITLES]
    switches = [name for name in names if name not in NUMERIC_TITLES]
    if len(numeric) + len(switches) != len(names) or not set(BINARY_COLUMNS) <= set(switches):
        raise ValueError("Every term must be drawn once, as a curve or a bar.")
    fig = Figure(figsize=(7.4, 9.4), layout="constrained")
    grid = fig.add_gridspec(7, 3, width_ratios=[1, 1, 1.25])
    curve_axes = [fig.add_subplot(grid[row, col]) for row in range(7) for col in range(2)]
    bar_ax = fig.add_subplot(grid[:, 2])
    pounds = FuncFormatter(lambda value, _: f"£{value / 1000:.0f}k")
    drawn = []
    limits = []
    for ax, name in zip(curve_axes, numeric):
        index = names.index(name)
        cuts, scores = term_curve(model, index)
        values = prepared[:, index].astype(float)
        edges = np.concatenate([[min(np.nanmin(values), cuts[0]) - 1], cuts,
                                [max(np.nanmax(values), cuts[-1]) + 1]])
        ax.stairs(scores, edges, color="#1D5C8A", linewidth=1.4, baseline=None)
        ax.axhline(0, color="#9aa3ad", linewidth=0.7)
        if len(np.unique(values)) <= 10:
            ax.set_xlim(np.nanmin(values) - 0.5, np.nanmax(values) + 0.5)
        else:
            ax.set_xlim(*np.nanpercentile(values, [1, 99]))
        if name.endswith("_gbp"):
            ax.xaxis.set_major_formatter(pounds)
        direction = "only raises risk" if name in INCREASING else "only lowers risk" if name in DECREASING else "not constrained"
        ax.set_title(f"{NUMERIC_TITLES[name]}\n({direction})", fontsize=7)
        shown = scores[(edges[1:] > ax.get_xlim()[0]) & (edges[:-1] < ax.get_xlim()[1])]
        limits.extend([shown.min(), shown.max()])
        drawn.append(name)
    low, high = min(limits + [-0.5]), max(limits + [0.5])
    for ax in curve_axes:
        ax.set_ylim(low - 0.1, high + 0.1)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="y", color="#e5e8eb", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in curve_axes[::2]:
        ax.set_ylabel("Log-odds", fontsize=7)
    effects = [switch_effect(model, names.index(name)) for name in switches]
    rows = np.arange(len(switches))[::-1]
    bar_ax.barh(rows, effects, color="#1D5C8A", height=0.7)
    bar_ax.axvline(0, color="#9aa3ad", linewidth=0.7)
    bar_ax.set_yticks(rows, [switch_label(name) for name in switches], fontsize=6.5)
    bar_ax.set_xlim(low - 0.1, high + 0.1)
    bar_ax.set_ylim(-0.6, len(switches) - 0.4)
    bar_ax.tick_params(axis="x", labelsize=6.5)
    bar_ax.set_xlabel("Change in log-odds when it applies", fontsize=7)
    # Each category's first level has no term of its own, so every bar in that category is compared with it.
    first_levels = [CATEGORIES[column][0] for column in CATEGORY_TITLES]
    bar_ax.set_title(f"Yes/no and category terms\n(categories against {', '.join(first_levels[:2])},\n"
                     f"{', '.join(first_levels[2:])})", fontsize=7)
    bar_ax.grid(axis="x", color="#e5e8eb", linewidth=0.5)
    bar_ax.set_axisbelow(True)
    bar_ax.spines[["top", "right"]].set_visible(False)
    drawn.extend(switches)
    fig.suptitle("All 48 terms the saved EBM adds up, on one log-odds scale (development range shown)", fontsize=10)
    return fig, drawn


def main():
    pipeline = load_final_model()
    model, names = pipeline.named_steps["model"], input_names(pipeline)
    development = pd.read_csv(PROCESSED_DIR / "train.csv")
    prepared = pipeline.named_steps["preprocessing"].transform(development[INPUT_COLUMNS])

    fig = Figure(figsize=(10, 5.8), layout="constrained")
    axes = fig.subplots(2, 3, sharey=True)
    pounds = FuncFormatter(lambda value, _: f"£{value / 1000:.0f}k")
    for ax, (name, title, label) in zip(axes.flat, TERMS):
        index = names.index(name)
        cuts, scores = term_curve(model, index)
        values = prepared[:, index].astype(float)
        low, high = np.nanpercentile(values, [1, 99])
        edges = np.concatenate([[min(np.nanmin(values), cuts[0]) - 1], cuts, [max(np.nanmax(values), cuts[-1]) + 1]])
        direction = "only raises risk" if name in INCREASING else "only lowers risk" if name in DECREASING else ""
        ax.stairs(scores, edges, color="#1D5C8A", linewidth=1.8, baseline=None)
        ax.axhline(0, color="#9aa3ad", linewidth=0.8)
        if name == "num_late_payments_24m":
            ax.set_xlim(-0.5, high + 0.5)
        else:
            ax.set_xlim(low, high)
        if "gbp" in name:
            ax.xaxis.set_major_formatter(pounds)
        ax.set_title(f"{title}\n({direction})", fontsize=10)
        ax.set_xlabel(label, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e5e8eb", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Added to default log-odds", fontsize=9)
    fig.suptitle("Six of the 48 terms the saved EBM adds up (development range shown)", fontsize=12)
    fig.savefig(OUT, dpi=160)
    print(f"Wrote {OUT}")

    fig, _ = all_terms_figure(model, names, prepared)
    fig.savefig(ALL_OUT, dpi=200)
    print(f"Wrote {ALL_OUT}")


if __name__ == "__main__":
    main()
