"""I draw six of the frozen EBM's learned terms for the report: the model's own logic, read without SHAP or LIME.

Nothing is refitted. Each curve comes straight from the saved model's bins and scores, so it is exactly what the
model adds to an applicant's log-odds for that input. Each x-axis covers the middle 98% of the 4,800 development
applications, so a few extreme values do not squash the plot. Run from the project folder:
python -m src.studies.report_term_curves
"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src.core.config import PROCESSED_DIR, ROOT
from src.core.preprocessing import INPUT_COLUMNS
from src.model.final_model import DECREASING, INCREASING, input_names, load_final_model

OUT = ROOT / "reports" / "technical-report-assets" / "04-ebm-term-curves.png"
TERMS = [
    ("expenses_to_monthly_income", "Expenses compared with income", "Monthly expenses ÷ monthly income"),
    ("debt_to_annual_income", "Debt compared with income", "Existing debt ÷ yearly income"),
    ("repayment_to_monthly_income", "Loan repayment compared with income", "Monthly principal ÷ monthly income"),
    ("num_late_payments_24m", "Late payments in the last 24 months", "Number of late payments"),
    ("annual_income_gbp", "Income", "Yearly income"),
    ("savings_balance_gbp", "Savings", "Savings balance"),
]


def term_curve(model, index):
    """The term's bin edges and scores; the first and last scores are for missing and unseen values, so I drop them."""
    cuts = np.asarray(model.bins_[index][0], dtype=float)
    scores = np.asarray(model.term_scores_[index], dtype=float)[1:-1]
    if len(scores) != len(cuts) + 1:
        raise ValueError("Each continuous term needs one score per bin.")
    return cuts, scores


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


if __name__ == "__main__":
    main()
