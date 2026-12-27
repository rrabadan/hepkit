"""Comparison of data with stacked simulated samples."""

from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from hist import Hist

from ..plotting import get_color_palette


def _values_and_variances(h: Hist) -> tuple[np.ndarray, np.ndarray]:
    variances = h.variances()
    if variances is None:
        raise ValueError(f"Histogram '{h.name}' has no variances: use hist.storage.Weight()")
    return h.values(), variances


def _check_same_binning(first: Hist, second: Hist) -> None:
    if len(first.axes) != 1 or len(second.axes) != 1:
        raise ValueError("Only 1D histograms can be compared")
    edges, other_edges = first.axes[0].edges, second.axes[0].edges
    if len(edges) != len(other_edges) or not np.allclose(edges, other_edges):
        raise ValueError(f"Histograms '{first.name}' and '{second.name}' have different binnings")


def calculate_ratio(numerator: Hist, denominator: Hist) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the ratio of two independent 1D histograms in each bin.

    Returns:
        The ratio and its uncertainty, propagated from both histograms. They are NaN in bins
        where the denominator is zero.
    """
    _check_same_binning(numerator, denominator)
    num, num_var = _values_and_variances(numerator)
    den, den_var = _values_and_variances(denominator)

    den = np.where(den == 0, np.nan, den)
    ratio = num / den
    return ratio, np.sqrt(num_var + ratio**2 * den_var) / np.abs(den)


def calculate_pull(observed: Hist, expected: Hist) -> np.ndarray:
    """
    Calculate (observed - expected) / uncertainty of two independent 1D histograms in each bin.

    The uncertainty combines those of both histograms. The pull is NaN in bins where it is zero.
    """
    _check_same_binning(observed, expected)
    obs, obs_var = _values_and_variances(observed)
    exp, exp_var = _values_and_variances(expected)

    variance = obs_var + exp_var
    return (obs - exp) / np.sqrt(np.where(variance > 0, variance, np.nan))


def plot_data_mc(
    data: Hist,
    mc: Hist | dict[str, Hist],
    panel: Literal["ratio", "pull"] | None = "ratio",
    normalize: bool = False,
    data_label: str = "Data",
    colors: Sequence[str] | None = None,
    logy: bool = False,
    xlabel: str | None = None,
    ylabel: str = "Entries",
    panel_ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (6, 5),
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Compare data points with stacked simulated samples, with a ratio or pull panel below.

    Uncertainties are the square root of the histogram variances, so weighted data (e.g.
    sWeights) are supported. The hatched band is the statistical uncertainty of the simulation.

    Args:
        data: 1D histogram of the data
        mc: Histogram of the simulation, or dictionary of label -> histogram, stacked in order
            from bottom to top
        panel: "ratio" for data/MC, "pull" for (data - MC) / uncertainty, or None
        normalize: Scale the total simulation to the data in the plotted range
        data_label: Legend label of the data
        colors: One color per simulated sample (default: automatic color palette)
        logy: Use logarithmic y-scale
        xlabel: X-axis label (default: axis label of the data)
        ylabel: Y-axis label
        panel_ylim: Y-axis limits of the panel (default: (0.5, 1.5) for the ratio, and symmetric
            limits containing all points for the pull)
        figsize: Figure size

    Returns:
        Tuple of (figure, list of axes): the main axes and, if requested, the panel
    """
    if panel not in ("ratio", "pull", None):
        raise ValueError(f"Unknown panel: {panel}. Choose from: ratio, pull, None")

    samples = mc if isinstance(mc, dict) else {mc.name or "MC": mc}
    if not samples:
        raise ValueError("At least one simulated sample is needed")
    colors = get_color_palette(n_colors=len(samples)) if colors is None else colors
    if len(colors) != len(samples):
        raise ValueError(f"Got {len(colors)} colors for {len(samples)} samples")
    for h in samples.values():
        _check_same_binning(data, h)

    if normalize:
        mc_yield = sum(h.values().sum() for h in samples.values())
        if mc_yield <= 0:
            raise ValueError("Cannot normalize a simulation without entries in range")
        scale = data.values().sum() / mc_yield
        samples = {label: h * scale for label, h in samples.items()}

    hists = list(samples.values())
    total = hists[0].copy()
    for h in hists[1:]:
        total = total + h

    edges, centers = data.axes[0].edges, data.axes[0].centers
    half_widths = np.diff(edges) / 2
    values, variances = _values_and_variances(data)
    errors = np.sqrt(variances)
    total_values, total_variances = _values_and_variances(total)
    total_errors = np.sqrt(total_variances)

    if panel is None:
        fig, ax = plt.subplots(figsize=figsize)
        axes = [ax]
    else:
        fig, (ax, panel_ax) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, height_ratios=[3, 1], gridspec_kw={"hspace": 0.08}
        )
        axes = [ax, panel_ax]

    points: dict[str, Any] = {"fmt": "o", "color": "black", "markersize": 4, "linewidth": 1}
    band: dict[str, Any] = {
        "facecolor": "none",
        "edgecolor": "gray",
        "hatch": "////",
        "linewidth": 0,
    }

    baseline = np.zeros(len(centers))
    for (label, h), color in zip(samples.items(), colors, strict=True):
        top = baseline + h.values()
        ax.stairs(top, edges, baseline=baseline, fill=True, color=color, label=label)
        baseline = top
    _band(ax, edges, total_values, total_errors, label="MC stat. unc.", **band)
    ax.errorbar(centers, values, yerr=errors, xerr=half_widths, label=data_label, **points)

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

    if panel == "ratio":
        # Data and simulation uncertainties are shown separately
        expected = np.where(total_values == 0, np.nan, total_values)
        panel_ax.errorbar(
            centers, values / expected, yerr=errors / np.abs(expected), xerr=half_widths, **points
        )
        _band(panel_ax, edges, np.ones(len(centers)), total_errors / np.abs(expected), **band)
        panel_ax.axhline(1, color="gray", linewidth=1)
        panel_ax.set_ylim(panel_ylim or (0.5, 1.5))
        panel_ax.set_ylabel("Data / MC")
    elif panel == "pull":
        pull = calculate_pull(data, total)
        panel_ax.bar(centers, np.nan_to_num(pull), width=2 * half_widths, color="gray")
        for level in (-3, 0, 3):
            style = "-" if level == 0 else "--"
            panel_ax.axhline(level, color="black", linewidth=0.8, linestyle=style)
        limit = max(5, 1.1 * np.abs(np.nan_to_num(pull)).max())
        panel_ax.set_ylim(panel_ylim or (-limit, limit))
        panel_ax.set_ylabel("Pull")

    axes[-1].set_xlabel(data.axes[0].label if xlabel is None else xlabel)
    fig.align_ylabels(axes)

    return fig, axes


def _band(ax: plt.Axes, edges: np.ndarray, center: np.ndarray, error: np.ndarray, **style) -> None:
    """Draw an uncertainty band following the bins."""
    low, high = center - error, center + error
    ax.fill_between(edges, np.append(low, low[-1]), np.append(high, high[-1]), step="post", **style)
