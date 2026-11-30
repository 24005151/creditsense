"""I show the largest local SHAP and LIME contributions to the model output."""

from textwrap import fill

import numpy as np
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
