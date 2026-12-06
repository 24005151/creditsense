"""I show the largest local SHAP and LIME contributions to the model output."""

from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch


def shap_bars(result):
    """Check the full SHAP calculation, then plot the eight largest reason groups."""
    values = result["shap_reasons"][["reason", "contribution"]]
    effects = values["contribution"].to_numpy(dtype=float)
    if not np.isfinite(effects).all():
        raise ValueError("The SHAP contributions must be finite.")
    if not np.isclose(float(result["shap"]["baseline"]) + effects.sum(), result["log_odds"], atol=1e-9, rtol=0):
        raise ValueError("The grouped SHAP contributions do not reproduce the score.")
    shown = values.sort_values("contribution", key=lambda effects: effects.abs(),
                               ascending=False, kind="stable").head(8)
    contributions = shown["contribution"]
    labels = [fill(str(reason), 29) for reason in shown["reason"]]
    colours = ["#b74535" if effect > 0 else "#247e79" for effect in contributions]

    fig = Figure(figsize=(10, 5.4), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh(labels, contributions, color=colours, height=.62)
    ax.bar_label(bars, fmt="%+.2f", padding=4, fontsize=9)
    limit = max(.25, max(contributions.abs(), default=0) * 1.2)
    ax.set_xlim(-limit, limit)
    ax.axvline(0, color="#b8bec5", linewidth=.7)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to default log-odds")
    fig.suptitle("Largest SHAP contributions for this application", fontsize=13)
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


# Credit record and late payments both belong to SHAP's "Repayment history" reason, so on the LIME chart
# I name which part of that reason each bar is, rather than showing two bars with the same name.
SHARED_REASON_LABELS = {"credit_history": "Repayment history (credit record)",
                        "num_late_payments_24m": "Repayment history (late payments)"}


def lime_label(name):
    """I name a LIME input after the SHAP reason it belongs to, so the two charts use the same words."""
    from src.model.assess_final import GROUPS
    from src.model.predict_applicant import FIELD_LABELS
    return SHARED_REASON_LABELS.get(name) or GROUPS.get(name) or FIELD_LABELS.get(name, name)


def lime_bars(explanation, maximum=10):
    """Show signed local-surrogate contributions; do not present them as exact SHAP."""
    values = explanation["values"].copy()
    order = values["contribution"].abs().sort_values(ascending=False, kind="stable").index
    shown = values.loc[order].head(maximum).sort_values("contribution")
    fig = Figure(figsize=(10, 5.8), layout="constrained")
    ax = fig.subplots()
    ax.barh([fill(lime_label(name), 30) for name in shown["input"]],
            shown["contribution"], color=["#b74535" if value >= 0 else "#247e79" for value in shown["contribution"]])
    ax.axvline(0, color="#596574", linewidth=.8)
    ax.set_xlabel("Contribution to local approximate default probability (not log-odds)")
    ax.set_title("LIME local approximation: ten largest effects")
    ax.spines[["top", "right"]].set_visible(False)
    return fig
