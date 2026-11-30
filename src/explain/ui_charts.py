"""I present the live SHAP calculation without dropping the smaller contributions."""

from math import log
from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch


def waterfall_steps(baseline, grouped, final_score, maximum=8):
    """I retain the largest groups and sum the rest so the displayed steps still reach the score."""
    values = grouped[["reason", "contribution"]].copy()
    if not np.isfinite(values["contribution"].to_numpy(dtype=float)).all():
        raise ValueError("The SHAP contributions must be finite.")
    if not np.isclose(float(baseline) + values["contribution"].sum(), final_score, atol=1e-9, rtol=0):
        raise ValueError("The displayed SHAP contributions do not reproduce the score.")
    ordered = values.loc[values["contribution"].abs().sort_values(ascending=False, kind="stable").index]
    selected = ordered.head(maximum).copy()
    if len(ordered) > maximum:
        selected = pd.concat([selected, pd.DataFrame([{
            "reason": f"Other contributions ({len(ordered) - maximum} groups)",
            "contribution": float(ordered.iloc[maximum:]["contribution"].sum()),
        }])], ignore_index=True)
    starts = float(baseline) + selected["contribution"].cumsum().shift(1, fill_value=0)
    return selected.assign(start=starts.to_numpy(), end=starts.to_numpy() + selected["contribution"].to_numpy())


def shap_waterfall(result):
    """I show the actual SHAP baseline, every grouped effect, and the final log-odds on one scale."""
    baseline = float(result["shap"]["baseline"])
    final_score = float(result["log_odds"])
    steps = waterfall_steps(baseline, result["shap_reasons"], final_score)
    threshold = log(result["cutoff"] / (1 - result["cutoff"]))
    labels = ["SHAP baseline", *steps["reason"], "Final model score"]
    fig = Figure(figsize=(10, 6.8), layout="constrained")
    ax = fig.subplots()
    extent = [0.0, baseline, final_score, threshold, *steps["start"], *steps["end"]]
    span = max(extent) - min(extent)
    padding = max(.25, span * .15)
    ax.set_xlim(min(extent) - padding, max(extent) + padding)

    def value_label(position, left, right, value):
        # I put each value just outside its bar, so no label sits on top of a bar. Two places are enough on a chart;
        # the technical explanation beside it gives the exact figures.
        if value >= 0:
            ax.text(right, position, f" {value:+.2f}", va="center", ha="left", fontsize=9)
        else:
            ax.text(left, position, f"{value:+.2f} ", va="center", ha="right", fontsize=9)

    ax.barh(0, abs(baseline), left=min(0, baseline), height=.62, color="#596574")
    value_label(0, min(0, baseline), max(0, baseline), baseline)
    for position, row in enumerate(steps.itertuples(index=False), 1):
        colour = "#b74535" if row.contribution >= 0 else "#247e79"
        ax.barh(position, abs(row.contribution), left=min(row.start, row.end), height=.62, color=colour)
        ax.plot([row.start, row.start], [position - .68, position - .32], color="#9aa1a8", linewidth=.8)
        value_label(position, min(row.start, row.end), max(row.start, row.end), row.contribution)
    final_position = len(labels) - 1
    ax.barh(final_position, abs(final_score), left=min(0, final_score), height=.62, color="#344051")
    value_label(final_position, min(0, final_score), max(0, final_score), final_score)
    ax.axvline(threshold, color="#6b4c9a", linestyle="--", linewidth=1.3,
               label=f"Cut-off {result['cutoff']:.0%} ({threshold:+.2f} log-odds)")
    ax.axvline(0, color="#b8bec5", linewidth=.7)
    ax.set_yticks(range(len(labels)), [fill(str(label), 29) for label in labels], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Log-odds of default within two years")
    # The figure title has its own layout row, above the axes legend, so neither can overlap the other.
    fig.suptitle("SHAP explanation of this application", x=.5, ha="center", fontsize=13)
    # I add a key for the bar colours next to the cut-off line, so the chart can be read on its own.
    handles = [Patch(color="#b74535", label="Raises risk"), Patch(color="#247e79", label="Lowers risk"),
               *ax.get_legend_handles_labels()[0]]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=8, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e8eb", linewidth=.6)
    ax.set_axisbelow(True)
    return fig


def lime_bars(explanation, maximum=10):
    """Show signed local-surrogate contributions; do not present them as exact SHAP."""
    from src.model.predict_applicant import FIELD_LABELS
    values = explanation["values"].copy()
    order = values["contribution"].abs().sort_values(ascending=False, kind="stable").index
    shown = values.loc[order].head(maximum).sort_values("contribution")
    fig = Figure(figsize=(10, 5.8), layout="constrained")
    ax = fig.subplots()
    ax.barh([fill(FIELD_LABELS.get(name, name), 30) for name in shown["input"]],
            shown["contribution"], color=["#b74535" if value >= 0 else "#247e79" for value in shown["contribution"]])
    ax.axvline(0, color="#596574", linewidth=.8)
    ax.set_xlabel("Contribution to local approximate default probability (not log-odds)")
    ax.set_title("LIME local approximation: ten largest effects")
    ax.spines[["top", "right"]].set_visible(False)
    return fig
