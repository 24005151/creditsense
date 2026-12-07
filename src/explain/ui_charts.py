"""I show every local SHAP and LIME reason, so these charts list the same 20 reasons as the global SHAP chart."""

from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch


def shap_bars(result):
    """Check the full SHAP calculation, then plot every reason group, largest first."""
    values = result["shap_reasons"][["reason", "contribution"]]
    effects = values["contribution"].to_numpy(dtype=float)
    if not np.isfinite(effects).all():
        raise ValueError("The SHAP contributions must be finite.")
    if not np.isclose(float(result["shap"]["baseline"]) + effects.sum(), result["log_odds"], atol=1e-9, rtol=0):
        raise ValueError("The grouped SHAP contributions do not reproduce the score.")
    return _reason_bars(values, "SHAP contributions for this application: every reason, largest first",
                        "Contribution to default log-odds")


def native_bars(bars):
    """I plot the native EBM reason groups the same way as the SHAP chart: every reason, largest first."""
    return _reason_bars(bars[["reason", "contribution"]],
                        "Native EBM contributions for this application: every reason, largest first",
                        "Native contribution to default log-odds")


def _reason_bars(values, title, xlabel):
    """I draw signed log-odds contributions for every reason group, largest first, with each value labelled."""
    shown = values.sort_values("contribution", key=lambda effects: effects.abs(),
                               ascending=False, kind="stable")
    contributions = shown["contribution"]
    labels = [fill(str(reason), 29) for reason in shown["reason"]]
    colours = ["#b74535" if effect > 0 else "#247e79" for effect in contributions]

    fig = Figure(figsize=(10, 3 + .32 * len(shown)), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh(labels, contributions, color=colours, height=.62)
    ax.bar_label(bars, fmt="%+.2f", padding=4, fontsize=9)
    limit = max(.25, max(contributions.abs(), default=0) * 1.2)
    ax.set_xlim(-limit, limit)
    ax.axvline(0, color="#b8bec5", linewidth=.7)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    fig.suptitle(title, fontsize=13)
    handles = [Patch(color="#b74535", label="Raises risk"), Patch(color="#247e79", label="Lowers risk")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e8eb", linewidth=.6)
    ax.set_axisbelow(True)
    return fig


def seed_sensitivity_plot(result, frame, pipeline, seed_models, count=6):
    """I show how the risk and the main reasons move across the saved model and its four seed refits."""
    from matplotlib.ticker import PercentFormatter
    from src.model.assess_final import grouped_contributions

    versions = {"Saved model (seed 42)": pipeline, **{f"Refit, seed {seed}": model for seed, model in seed_models.items()}}
    risks = [float(model.predict_proba(frame)[0, 1]) for model in versions.values()]
    # I check the chart against the scored versions and the SHAP chart, so it can never show different numbers.
    if not np.allclose(risks, result["seed_sensitivity"]["probabilities"], atol=1e-12, rtol=0):
        raise ValueError("The sensitivity chart does not match the scored model versions.")
    groups = pd.DataFrame({name: grouped_contributions(model, frame).iloc[0] for name, model in versions.items()})
    saved = result["shap_reasons"].set_index("reason")["contribution"]
    if not np.allclose(groups.iloc[:, 0].reindex(saved.index).to_numpy(), saved.to_numpy(), atol=1e-9, rtol=0):
        raise ValueError("The sensitivity chart does not match the SHAP explanation.")
    shown = saved.abs().sort_values(ascending=False, kind="stable").head(count).index

    fig = Figure(figsize=(10, 5.6), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1, 1.6])
    positions = list(range(len(versions)))
    left.scatter(risks, positions, s=36, zorder=3,
                 color=["#b74535" if risk >= result["cutoff"] else "#247e79" for risk in risks])
    left.axvline(result["cutoff"], color="#6b4c9a", linestyle="--", linewidth=1.2)
    low, high = min(*risks, result["cutoff"]), max(*risks, result["cutoff"])
    margin = max(.03, (high - low) * .3)
    left.set_xlim(max(0.0, low - margin), min(1.0, high + margin))
    left.set_yticks(positions, list(versions), fontsize=9)
    left.invert_yaxis()
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.set_xlabel("Estimated default risk")
    left.set_title(f"Risk in each saved version\n(dashed line: {result['cutoff']:.0%} cut-off)", fontsize=10)

    for row, reason in enumerate(shown):
        values = groups.loc[reason].to_numpy(dtype=float)
        right.plot([values.min(), values.max()], [row, row], color="#c9ced3", linewidth=6, solid_capstyle="round", zorder=1)
        right.scatter(values, [row] * len(values), s=22, zorder=3, color="#b74535" if saved[reason] > 0 else "#247e79")
    right.axvline(0, color="#b8bec5", linewidth=.7)
    right.set_yticks(range(len(shown)), [fill(str(reason), 26) for reason in shown], fontsize=9)
    right.invert_yaxis()
    right.set_xlabel("Contribution to default log-odds")
    right.set_title(f"{len(shown)} largest reasons in each version", fontsize=10)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#e5e8eb", linewidth=.6)
        axis.set_axisbelow(True)
    fig.suptitle("Sensitivity to the training seed", fontsize=13)
    return fig


# LIME changes the 20 original inputs, while SHAP explains the model's 48 transformed inputs grouped into 20
# reasons. "Loan repayment compared with income" is a ratio of the amount, the loan length and income, which LIME
# changes directly, so LIME has no separate value for it. I keep that row, labelled, so every chart lists the
# same 20 reasons.
LIME_RATIO_ONLY = "Loan repayment compared with income"


def lime_reason(name):
    """I give the SHAP reason an original input belongs to; credit record joins late payments in repayment history."""
    from src.model.assess_final import reason_group
    return "Repayment history" if name == "credit_history" else reason_group(name)


def lime_reasons(values):
    """I add LIME's input contributions into the SHAP reasons. Adding keeps LIME's total, so its local estimate is unchanged."""
    grouped = (values.assign(reason=values["input"].map(lime_reason))
               .groupby("reason", sort=False)["contribution"].sum())
    if LIME_RATIO_ONLY not in grouped.index:
        grouped[LIME_RATIO_ONLY] = np.nan
    return grouped


def lime_bars(explanation):
    """Show every LIME reason as a signed local-surrogate contribution; do not present them as exact SHAP."""
    shown = lime_reasons(explanation["values"]).sort_values(
        key=lambda effects: effects.abs(), ascending=False, na_position="last", kind="stable")
    widths = shown.fillna(0)
    fig = Figure(figsize=(10, 3 + .32 * len(shown)), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh([fill(str(reason), 29) for reason in shown.index], widths, height=.62,
                   color=["#9aa3ad" if np.isnan(value) else "#b74535" if value >= 0 else "#247e79" for value in shown])
    ax.bar_label(bars, labels=["no separate LIME value" if np.isnan(value) else f"{value:+.3f}" for value in shown],
                 padding=4, fontsize=9)
    limit = max(.02, float(widths.abs().max()) * 1.3)
    ax.set_xlim(-limit, limit)
    ax.axvline(0, color="#b8bec5", linewidth=.7)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to local approximate default probability (not log-odds)")
    fig.suptitle("LIME local approximation: every reason, largest first", fontsize=13)
    handles = [Patch(color="#b74535", label="Raises risk"), Patch(color="#247e79", label="Lowers risk")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e8eb", linewidth=.6)
    ax.set_axisbelow(True)
    return fig
