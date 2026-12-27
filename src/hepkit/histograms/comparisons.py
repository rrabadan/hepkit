from collections.abc import Sequence

import matplotlib.pyplot as plt
from hist import Hist

from ..plotting import create_multiplot_layout, get_color_palette
from .plotting import plot_hist1d


def _default_styles(
    hists: Sequence,
    legends: Sequence[str],
    histtypes: Sequence[str] | None,
    colors: Sequence[str] | None,
) -> tuple[Sequence[str], Sequence[str]]:
    """Fill in default histogram types and colors, and check there is one of each per input."""
    if not hists:
        raise ValueError("hists cannot be empty")

    histtypes = ["step"] * len(hists) if histtypes is None else histtypes
    colors = get_color_palette(n_colors=len(hists)) if colors is None else colors

    lengths = {
        "hists": len(hists),
        "legends": len(legends),
        "histtypes": len(histtypes),
        "colors": len(colors),
    }
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Inputs must have the same length. Got: {lengths}")

    return histtypes, colors


def plot_hist1d_comparison(
    hists: Sequence[Hist],
    legends: Sequence[str],
    ax: plt.Axes,
    histtypes: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    normalize: bool = True,
    auto_ylim: bool = True,
    ylim_margin: float = 0.05,
    **kwargs,
) -> None:
    """
    Plot multiple histograms on the same axes for comparison.

    Args:
        hists: Histograms to plot
        legends: Legend label for each histogram
        ax: Matplotlib axes to plot on
        histtypes: Histogram type for each histogram (default: "step" for all)
        colors: Color for each histogram (default: automatic color palette)
        normalize: Whether to normalize histograms to density (default: True)
        auto_ylim: Automatically set the y-axis top limit (default: True)
        ylim_margin: Margin factor for y-axis top limit (default: 0.05)
        **kwargs: Additional arguments passed to plot_hist1d

    Raises:
        ValueError: If input lists have different lengths or are empty
    """
    histtypes, colors = _default_styles(hists, legends, histtypes, colors)

    for h, legend, histtype, color in zip(hists, legends, histtypes, colors, strict=True):
        plot_hist1d(
            ax, h, label=legend, histtype=histtype, color=color, density=normalize, **kwargs
        )

    if auto_ylim and "ylim_top" not in kwargs:
        # Empty histograms have no density
        top = max(
            (h.density() if normalize else h.values()).max() if h.values().any() else 0
            for h in hists
        )
        if top > 0:
            ax.set_ylim(top=top * (1 + ylim_margin))

    if any(legends):
        ax.legend(loc="best", fontsize="small", frameon=False)


def multi_hist1d_comparison(
    hists: Sequence[dict[str, Hist]],
    legends: Sequence[str],
    histtypes: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    figsize_per_plot: tuple[float, float] = (3, 2.5),
    max_cols: int = 3,
    normalize: bool = True,
    shared_legend: bool = True,
    legend_location: str = "upper right",
    tight_layout: bool = True,
    subplot_titles: bool = True,
    **kwargs,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Create multiple subplot comparisons of 1D histograms.

    Args:
        hists: Dictionaries of histograms to compare, all with the same keys
        legends: Legend label for each histogram set
        histtypes: Histogram type for each set (default: "step" for all)
        colors: Color for each histogram set (default: automatic color palette)
        figsize_per_plot: Size of each subplot (width, height)
        max_cols: Maximum columns before wrapping to new row
        normalize: Whether to normalize histograms to density (default: True)
        shared_legend: Use single legend for entire figure (default: True)
        legend_location: Matplotlib location of the shared legend (default: "upper right")
        tight_layout: Apply tight layout (default: True)
        subplot_titles: Show titles on subplots (default: True)
        **kwargs: Additional arguments passed to plot_hist1d_comparison

    Returns:
        Tuple of (figure, list of axes)

    Raises:
        ValueError: If input lists have different lengths or are empty
        KeyError: If histogram dictionaries have inconsistent keys
    """
    histtypes, colors = _default_styles(hists, legends, histtypes, colors)

    keys = list(hists[0])
    if not keys:
        raise ValueError("No histograms found in dictionary")
    for i, hist_dict in enumerate(hists[1:], 1):
        if set(hist_dict) != set(keys):
            raise KeyError(f"Histogram dictionary {i} has different keys than the first one")

    fig, axes = create_multiplot_layout(len(keys), figsize_per_plot, max_cols)

    for key, ax in zip(keys, axes, strict=True):
        key_hists = [hist_dict[key] for hist_dict in hists]
        plot_hist1d_comparison(
            key_hists, legends, ax, histtypes, colors, normalize=normalize, **kwargs
        )
        if subplot_titles:
            ax.set_title(key.replace("_", " ").title(), fontsize=10, pad=10)
        if shared_legend and (legend := ax.get_legend()):
            legend.remove()

    if tight_layout:
        fig.tight_layout()

    if shared_legend:
        handles, labels = axes[0].get_legend_handles_labels()
        fig_legend = fig.legend(handles, labels, loc=legend_location, fontsize="small")
        if tight_layout:
            # Make room for the legend next to the plots
            width = fig_legend.get_window_extent().width / fig.bbox.width + 0.02
            if "right" in legend_location:
                fig.tight_layout(rect=(0, 0, 1 - width, 1))
            elif "left" in legend_location:
                fig.tight_layout(rect=(width, 0, 1, 1))

    return fig, axes
