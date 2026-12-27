"""
General plotting utilities, styles, and figure management.
"""

import logging
import math
from collections.abc import Generator
from contextlib import contextmanager
from itertools import cycle, islice
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

logger = logging.getLogger(__name__)

# FIGURE MANAGEMENT UTILITIES


@contextmanager
def figure_context(
    name: str,
    prefix: str = "",
    figsize: tuple[float, float] = (3.5, 2.7),
    save: bool = True,
    format: str = "png",
    dpi: int = 300,
    folder: str | Path = ".",
    close: bool | None = None,
) -> Generator[tuple[plt.Figure, plt.Axes], None, None]:
    """
    Context manager for creating and saving figures.

    Nothing is saved if the code inside the context raises an exception.

    Args:
        name: Figure name (used for filename)
        prefix: Prefix for filename
        figsize: Figure size tuple
        save: Whether to save the figure
        format: File format for saving
        dpi: Resolution for raster formats
        folder: Output folder, created if needed
        close: Whether to close the figure on exit. By default it is closed if it was saved.
    """
    if close is None:
        close = save

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(bottom=0.15, left=0.18, right=0.95, top=0.95)

    try:
        yield fig, ax
        if save:
            save_figure(fig, name, folder=folder, prefix=prefix, format=format, dpi=dpi)
    finally:
        if close:
            plt.close(fig)


def save_figure(
    fig: plt.Figure,
    name: str,
    folder: str | Path = ".",
    prefix: str = "",
    format: str = "pdf",
    dpi: int = 300,
    tight_layout: bool = True,
    bbox_inches: str = "tight",
) -> str:
    """
    Save figure with proper formatting, creating the output folder if needed.

    Returns:
        Path to saved file
    """
    if tight_layout:
        fig.tight_layout()

    path = Path(folder) / f"{prefix}{name}.{format}"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=format, dpi=dpi, bbox_inches=bbox_inches)
    logger.info("Saved figure: %s", path)

    return str(path)


# LAYOUT AND SUBPLOT UTILITIES


def create_multiplot_layout(
    n_plots: int, figsize_per_plot: tuple[float, float] = (4, 3), max_cols: int = 3
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Create optimal subplot layout for comparisons.

    Args:
        n_plots: Number of subplots needed
        figsize_per_plot: Size of each subplot
        max_cols: Maximum columns before wrapping

    Returns:
        Figure and list of axes
    """
    if n_plots <= max_cols:
        nrows, ncols = 1, n_plots
    else:
        ncols = min(max_cols, math.ceil(math.sqrt(n_plots)))
        nrows = math.ceil(n_plots / ncols)

    figsize = (ncols * figsize_per_plot[0], nrows * figsize_per_plot[1])
    fig, grid = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = list(grid.flat)

    # Hide unused axes
    for ax in axes[n_plots:]:
        ax.set_visible(False)

    return fig, axes[:n_plots]


def get_color_palette(name: str = "default", n_colors: int = 6) -> list[str]:
    """
    Get predefined color palettes.

    Args:
        name: Palette name ("default", "physics" or "colorblind")
        n_colors: Number of colors needed. Longer palettes are completed with the "tab10" colors,
            and repeat after that.

    Returns:
        List of color strings
    """
    palettes = {
        "default": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
        "physics": ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33"],
        "colorblind": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00"],
    }

    if name not in palettes:
        raise ValueError(f"Unknown palette: {name}. Choose from: {', '.join(palettes)}")

    palette = palettes[name]
    extra = [to_hex(c) for c in plt.get_cmap("tab10")(range(10))]
    palette += [color for color in extra if color not in palette]

    return list(islice(cycle(palette), n_colors))


# STYLE AND LABEL UTILITIES


def add_experiment_label(
    ax: plt.Axes,
    experiment: str = "LHCb",
    energy: str = "13 TeV",
    luminosity: str | None = None,
    location: str = "upper left",
) -> None:
    """Add experiment label to plot."""
    label_parts = [experiment]

    if energy:
        label_parts.append(f"$\\sqrt{{s}} = {energy}$")

    if luminosity:
        label_parts.append(f"$\\mathcal{{L}} = {luminosity}$")

    label = "\n".join(label_parts)

    # Position mapping
    positions = {
        "upper left": (0.05, 0.95),
        "upper right": (0.95, 0.95),
        "lower left": (0.05, 0.05),
        "lower right": (0.95, 0.05),
    }

    x, y = positions.get(location, (0.05, 0.95))
    ha = "left" if "left" in location else "right"
    va = "top" if "upper" in location else "bottom"

    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=12,
        ha=ha,
        va=va,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )


_COMMON_STYLE = {
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.bottom": True,
    "xtick.top": True,
    "ytick.left": True,
    "ytick.right": True,
}


def set_lhcb_style(grid: bool = True, size: float = 16, usetex: bool = False) -> None:
    """
    Set matplotlib plotting style close to "official" LHCb style
    (serif fonts, tick sizes and location, etc.)
    """
    plt.rcParams.update(
        _COMMON_STYLE
        | {
            "font.family": "serif",
            "font.size": size,
            "text.usetex": usetex,
            "axes.linewidth": 1.3,
            "axes.grid": grid,
            "axes.axisbelow": False,
            "grid.alpha": 0.3,
            "xtick.minor.width": 1,
            "ytick.minor.width": 1,
        }
    )


def set_cms_style(grid: bool = False, size: float = 14, usetex: bool = False) -> None:
    """Set CMS-like plotting style."""
    plt.rcParams.update(
        _COMMON_STYLE
        | {
            "font.family": "sans-serif",
            "font.size": size,
            "text.usetex": usetex,
            "axes.linewidth": 1.2,
            "axes.grid": grid,
            "axes.axisbelow": True,
            "axes.labelsize": size,
            "axes.titlesize": size + 2,
            "grid.alpha": 0.2,
            "xtick.minor.width": 0.8,
            "ytick.minor.width": 0.8,
            "legend.frameon": False,
            "legend.fontsize": size - 2,
        }
    )
