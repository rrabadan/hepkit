"""Comparison of data with a stack of samples."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from hist import Hist

from ..plotting import get_color_palette
from .panels import (
    POINT_STYLE,
    Panel,
    check_panel,
    check_same_binning,
    draw_band,
    draw_panel,
    values_and_variances,
)


def plot_stack_comparison(
    data: Hist,
    stack: Hist | dict[str, Hist],
    panel: Panel | None = "ratio",
    normalize: bool = False,
    data_label: str = "Data",
    uncertainty_label: str = "Stat. unc.",
    colors: Sequence[str] | None = None,
    logy: bool = False,
    xlabel: str | None = None,
    ylabel: str = "Entries",
    panel_ylim: tuple[float, float] | None = None,
    panel_ylabel: str | None = None,
    figsize: tuple[float, float] = (6, 5),
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Compare data points with a stack of samples, with a ratio or pull panel below.

    This is the usual data/MC plot, but the samples can come from anywhere, such as sidebands. To
    overlay histograms instead of stacking them, use plot_hist1d_comparison.

    Uncertainties are the square root of the histogram variances, so weighted data (e.g.
    sWeights) are supported. The hatched band is the statistical uncertainty of the stack.

    Args:
        data: 1D histogram shown as points
        stack: Histogram, or dictionary of label -> histogram, stacked in order from bottom to top
        panel: "ratio" for data/total, "pull" for (data - total) / uncertainty, or None
        normalize: Scale the whole stack to the data in the plotted range, keeping the
            proportions between samples
        data_label: Legend label of the data
        uncertainty_label: Legend label of the uncertainty band
        colors: One color per stacked sample (default: automatic color palette)
        logy: Use logarithmic y-scale
        xlabel: X-axis label (default: axis label of the data)
        ylabel: Y-axis label
        panel_ylim: Y-axis limits of the panel (default: (0.5, 1.5) for the ratio, and symmetric
            limits containing all points for the pull)
        panel_ylabel: Y-axis label of the panel (default: "Data / Total", using data_label, or "Pull")
        figsize: Figure size

    Returns:
        Tuple of (figure, list of axes): the main axes and, if requested, the panel
    """
    check_panel(panel)

    samples = stack if isinstance(stack, dict) else {stack.name or "Total": stack}
    if not samples:
        raise ValueError("The stack needs at least one sample")
    colors = get_color_palette(n_colors=len(samples)) if colors is None else colors
    if len(colors) != len(samples):
        raise ValueError(f"Got {len(colors)} colors for {len(samples)} samples")
    for h in samples.values():
        check_same_binning(data, h)

    if normalize:
        stack_yield = sum(h.values().sum() for h in samples.values())
        if stack_yield <= 0:
            raise ValueError("Cannot normalize a stack without entries in range")
        scale = data.values().sum() / stack_yield
        samples = {label: h * scale for label, h in samples.items()}

    hists = list(samples.values())
    total = hists[0].copy()
    for h in hists[1:]:
        total = total + h

    edges, centers = data.axes[0].edges, data.axes[0].centers
    values, variances = values_and_variances(data)
    errors = np.sqrt(variances)
    total_values, total_variances = values_and_variances(total)
    total_errors = np.sqrt(total_variances)

    if panel is None:
        fig, ax = plt.subplots(figsize=figsize)
        axes = [ax]
    else:
        fig, (ax, panel_ax) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, height_ratios=[3, 1], gridspec_kw={"hspace": 0.08}
        )
        axes = [ax, panel_ax]

    baseline = np.zeros(len(centers))
    for (label, h), color in zip(samples.items(), colors, strict=True):
        top = baseline + h.values()
        ax.stairs(top, edges, baseline=baseline, fill=True, color=color, label=label)
        baseline = top
    draw_band(ax, edges, total_values, total_errors, label=uncertainty_label)
    ax.errorbar(
        centers,
        values,
        yerr=errors,
        xerr=np.diff(edges) / 2,
        color="black",
        label=data_label,
        **POINT_STYLE,
    )

    highest = max((values + errors).max(), (total_values + total_errors).max())
    if logy:
        ax.set_yscale("log")
        heights = np.concatenate([values, total_values])
        if (heights > 0).any():
            ax.set_ylim(0.5 * heights[heights > 0].min(), 5 * highest)
    elif highest > 0:
        ax.set_ylim(min(0, (values - errors).min()), 1.25 * highest)

    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylabel(ylabel)
    ax.legend(fontsize="small", frameon=False)

    if panel is not None:
        if panel_ylabel is None and panel == "ratio":
            panel_ylabel = f"{data_label} / Total"
        color = "black" if panel == "ratio" else "gray"
        draw_panel(panel_ax, panel, [data], total, [color], panel_ylim, panel_ylabel)

    axes[-1].set_xlabel(data.axes[0].label if xlabel is None else xlabel)
    fig.align_ylabels(axes)

    return fig, axes
