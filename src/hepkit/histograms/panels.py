"""Ratio and pull panels shown below histogram comparisons."""

from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from hist import Hist

Panel = Literal["ratio", "pull"]

POINT_STYLE: dict[str, Any] = {"fmt": "o", "markersize": 4, "linewidth": 1}
BAND_STYLE: dict[str, Any] = {
    "facecolor": "none",
    "edgecolor": "gray",
    "hatch": "////",
    "linewidth": 0,
}


def check_panel(panel: str | None) -> None:
    if panel not in ("ratio", "pull", None):
        raise ValueError(f"Unknown panel: {panel}. Choose from: ratio, pull, None")


def values_and_variances(h: Hist) -> tuple[np.ndarray, np.ndarray]:
    variances = h.variances()
    if variances is None:
        raise ValueError(f"Histogram '{h.name}' has no variances: use hist.storage.Weight()")
    return h.values(), variances


def check_same_binning(first: Hist, second: Hist) -> None:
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
    check_same_binning(numerator, denominator)
    num, num_var = values_and_variances(numerator)
    den, den_var = values_and_variances(denominator)

    den = np.where(den == 0, np.nan, den)
    ratio = num / den
    return ratio, np.sqrt(num_var + ratio**2 * den_var) / np.abs(den)


def calculate_pull(observed: Hist, expected: Hist) -> np.ndarray:
    """
    Calculate (observed - expected) / uncertainty of two independent 1D histograms in each bin.

    The uncertainty combines those of both histograms. The pull is NaN in bins where it is zero.
    """
    check_same_binning(observed, expected)
    obs, obs_var = values_and_variances(observed)
    exp, exp_var = values_and_variances(expected)

    variance = obs_var + exp_var
    return (obs - exp) / np.sqrt(np.where(variance > 0, variance, np.nan))


def draw_band(
    ax: plt.Axes, edges: np.ndarray, center: np.ndarray, error: np.ndarray, **style
) -> None:
    """Draw an uncertainty band following the bins."""
    low, high = center - error, center + error
    ax.fill_between(
        edges,
        np.append(low, low[-1]),
        np.append(high, high[-1]),
        step="post",
        **BAND_STYLE | style,
    )


def draw_panel(
    ax: plt.Axes,
    panel: Panel,
    hists: Sequence[Hist],
    reference: Hist,
    colors: Sequence[str],
    ylim: tuple[float, float] | None = None,
    ylabel: str | None = None,
) -> None:
    """
    Draw the ratio or pull of histograms with respect to a reference.

    In the ratio, the error bars are the uncertainties of the histograms, and the band around one
    is that of the reference. The pull combines both.
    """
    for h in hists:
        check_same_binning(h, reference)
    edges, centers = reference.axes[0].edges, reference.axes[0].centers

    if panel == "ratio":
        values, variances = values_and_variances(reference)
        values = np.where(values == 0, np.nan, values)
        draw_band(ax, edges, np.ones(len(centers)), np.sqrt(variances) / np.abs(values))
        ax.axhline(1, color="gray", linewidth=1)
        for h, color in zip(hists, colors, strict=True):
            h_values, h_variances = values_and_variances(h)
            ax.errorbar(
                centers,
                h_values / values,
                yerr=np.sqrt(h_variances) / np.abs(values),
                xerr=np.diff(edges) / 2,
                color=color,
                **POINT_STYLE,
            )
        ylim = ylim or (0.5, 1.5)
    else:
        limit = 5.0
        for h, color in zip(hists, colors, strict=True):
            pull = np.nan_to_num(calculate_pull(h, reference))
            alpha = 1 if len(hists) == 1 else 0.5
            ax.stairs(pull, edges, fill=True, color=color, alpha=alpha)
            limit = max(limit, 1.1 * np.abs(pull).max())
        for level in (-3, 0, 3):
            style = "-" if level == 0 else "--"
            ax.axhline(level, color="black", linewidth=0.8, linestyle=style)
        ylim = ylim or (-limit, limit)

    ax.set_ylim(ylim)
    ax.set_ylabel(panel.capitalize() if ylabel is None else ylabel)
