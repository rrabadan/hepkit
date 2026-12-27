import warnings

import matplotlib.pyplot as plt
import mplhep
import numpy as np
from hist import Hist


def plot_hist1d(
    ax: plt.Axes,
    h: Hist,
    logy: bool = False,
    show_stats: bool = False,
    show_overflow: bool = False,
    show_underflow: bool = False,
    *,
    histtype: str = "step",
    color: str = "black",
    label: str | None = None,
    show_label_in_legend: bool = True,
    density: bool = False,
    flow: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim_bottom: float = 0,
    ylim_top: float | None = None,
    grid: bool = False,
    grid_alpha: float = 0.3,
    **kwargs,
) -> None:
    """
    Plot a histogram on the given axes with extensive customization options.

    Args:
        ax: Matplotlib axes to plot on
        h: Histogram object to plot
        logy: Use logarithmic y-scale
        show_stats: Display statistics box (sum of weights, mean, std) of the visible range
        show_overflow, show_underflow: Hint at entries outside the range, or show them as extra
            bins if both are set. Ignored if flow is given.
        histtype: Histogram type, e.g. "step", "fill" or "errorbar"
        color: Plot color
        label: Legend label (default: histogram name)
        show_label_in_legend: Include label in legend
        density: Normalize to density
        flow: Flow handling of mplhep: "hint", "show", "sum" or "none"
        xlabel: X-axis label (default: axis label)
        ylabel: Y-axis label (default: "Entries" or "Density")
        xlim: X-axis limits
        ylim_bottom: Y-axis bottom limit. On a log scale it is only used if positive.
        ylim_top: Y-axis top limit (default: auto)
        grid: Show grid
        grid_alpha: Grid transparency
        **kwargs: Additional arguments passed to mplhep.histplot (alpha, linewidth, yerr, ...)
    """
    if not np.any(h.values()):
        warnings.warn(f"Histogram '{h.name}' is empty", stacklevel=2)

    if flow is None:
        if show_overflow and show_underflow:
            flow = "show"
        else:
            flow = "hint" if show_overflow or show_underflow else "none"

    if "lw" not in kwargs:
        kwargs.setdefault("linewidth", 1.5)
    if label is None:
        label = h.name

    mplhep.histplot(
        h,
        ax=ax,
        histtype=histtype,
        color=color,
        flow=flow,
        label=label if show_label_in_legend else None,
        density=density,
        **kwargs,
    )

    ax.set_xlabel(h.axes[0].label if xlabel is None else xlabel)
    ax.set_ylabel(("Density" if density else "Entries") if ylabel is None else ylabel)

    if logy:
        ax.set_yscale("log")
    if not logy or ylim_bottom > 0:
        ax.set_ylim(bottom=ylim_bottom)
    if ylim_top is not None:
        ax.set_ylim(top=ylim_top)
    if xlim is not None:
        ax.set_xlim(xlim)
    if grid:
        ax.grid(True, alpha=grid_alpha)
    if show_stats:
        _add_stats_box(ax, h)


def _add_stats_box(ax: plt.Axes, h: Hist) -> None:
    """Add a text box with the sum of weights, mean and standard deviation from binned data."""
    values, centers = h.values(), h.axes[0].centers
    total = values.sum()

    if total > 0:
        mean = np.average(centers, weights=values)
        std = np.sqrt(np.average((centers - mean) ** 2, weights=values))
        moments = f"Mean: {mean:.3f}\nStd: {std:.3f}"
    else:
        moments = "Mean: N/A\nStd: N/A"

    ax.text(
        0.02,
        0.98,
        f"Entries: {total:.10g}\n{moments}",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )


# Convenience functions for common plot styles
def plot_hist1d_filled(ax: plt.Axes, h: Hist, **kwargs) -> None:
    """Plot histogram with filled style."""
    kwargs.setdefault("histtype", "fill")
    kwargs.setdefault("alpha", 0.7)
    plot_hist1d(ax, h, **kwargs)


def plot_hist1d_outline(ax: plt.Axes, h: Hist, **kwargs) -> None:
    """Plot histogram with outline style."""
    kwargs.setdefault("histtype", "step")
    kwargs.setdefault("linewidth", 2)
    plot_hist1d(ax, h, **kwargs)


def plot_hist1d_with_errors(ax: plt.Axes, h: Hist, **kwargs) -> None:
    """Plot histogram with error bars."""
    kwargs.setdefault("yerr", True)
    plot_hist1d(ax, h, **kwargs)
