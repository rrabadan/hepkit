"""Optimisation of the cut on a classifier score."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES_OF_MERIT = {
    "s_over_sqrt_b": r"$S/\sqrt{B}$",
    "s_over_sqrt_sb": r"$S/\sqrt{S+B}$",
    "punzi": r"Punzi $\varepsilon_S/(n_\sigma/2+\sqrt{B})$",
}


def calculate_efficiency(passed, weights=None) -> tuple[float, float, float]:
    """
    Calculate an efficiency with its 68.3% Wilson confidence interval.

    Unlike the binomial standard deviation, the interval is meaningful for efficiencies close to
    0 or 1. For weighted events it uses the effective number of events, which is approximate.

    Args:
        passed: Boolean per event
        weights: Optional event weights

    Returns:
        (efficiency, lower limit, upper limit)
    """
    passed = np.asarray(passed, dtype=bool)
    weights = np.ones(len(passed)) if weights is None else np.asarray(weights, dtype=float)
    total = weights.sum()
    if total <= 0:
        raise ValueError("The sum of weights must be positive")

    efficiency = weights[passed].sum() / total
    n = total**2 / (weights**2).sum()
    p = np.clip(efficiency, 0, 1)  # Negative weights can give efficiencies outside [0, 1]
    center = (p + 0.5 / n) / (1 + 1 / n)
    half_width = np.sqrt(p * (1 - p) / n + 0.25 / n**2) / (1 + 1 / n)
    return (
        float(efficiency),
        float(min(efficiency, center - half_width)),
        float(max(efficiency, center + half_width)),
    )


def scan_threshold(
    y_true,
    y_score,
    n_signal: float,
    n_background: float,
    weights=None,
    thresholds: Sequence[float] | np.ndarray | None = None,
    n_sigma: float = 3,
) -> pd.DataFrame:
    """
    Calculate efficiencies and figures of merit as a function of the cut on a score.

    Use an independent test sample: on the training sample the efficiencies are biased.

    Args:
        y_true: True labels (1 for signal, 0 for background)
        y_score: Classifier scores, higher for signal
        n_signal: Expected signal yield in the analysis before the cut
        n_background: Expected background yield in the analysis before the cut, in the signal
            region
        weights: Optional event weights. Only their relative size within each class matters.
        thresholds: Cuts to test, keeping score >= threshold (default: 100 steps between the
            lowest and highest score)
        n_sigma: Target significance of the Punzi figure of merit

    Returns:
        DataFrame with one row per threshold and columns:
            - threshold
            - signal_efficiency, background_efficiency, each also with _low and _high limits
            - S, B: Expected yields after the cut
            - background_entries: Background events of the sample left to estimate B
            - s_over_sqrt_b, s_over_sqrt_sb: NaN if the denominator is zero
            - punzi: Signal efficiency / (n_sigma / 2 + sqrt(B)). It does not depend on n_signal.
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    weights = np.ones(len(y_true)) if weights is None else np.asarray(weights)
    if not len(y_true) == len(y_score) == len(weights):
        raise ValueError("y_true, y_score and weights must have the same length")
    if thresholds is None:
        thresholds = np.linspace(y_score.min(), y_score.max(), 101)

    classes = {"signal": y_true == 1, "background": y_true == 0}
    rows = []
    for threshold in thresholds:
        row = {"threshold": threshold}
        for name, selected in classes.items():
            passed = y_score[selected] >= threshold
            efficiency, low, high = calculate_efficiency(passed, weights[selected])
            row[f"{name}_efficiency"] = efficiency
            row[f"{name}_efficiency_low"], row[f"{name}_efficiency_high"] = low, high
        row["background_entries"] = passed.sum()
        rows.append(row)

    scan = pd.DataFrame(rows)
    s = scan["S"] = n_signal * scan["signal_efficiency"]
    b = scan["B"] = n_background * scan["background_efficiency"]
    scan["s_over_sqrt_b"] = s / np.sqrt(b.where(b > 0))
    scan["s_over_sqrt_sb"] = s / np.sqrt((s + b).where(s + b > 0))
    scan["punzi"] = scan["signal_efficiency"] / (n_sigma / 2 + np.sqrt(b.clip(lower=0)))
    return scan


def best_threshold(
    scan: pd.DataFrame, figure_of_merit: str = "punzi", min_background_entries: int = 10
) -> pd.Series:
    """
    Find the row of a scan with the highest figure of merit.

    Args:
        scan: Result of scan_threshold
        figure_of_merit: "s_over_sqrt_b", "s_over_sqrt_sb" or "punzi"
        min_background_entries: Ignore cuts leaving fewer background events in the sample. With
            only a few left, B is dominated by fluctuations and so is the position of the maximum.
    """
    _check_figure_of_merit(figure_of_merit)
    reliable = scan[scan["background_entries"] >= min_background_entries]
    values = reliable[figure_of_merit].dropna()
    if values.empty:
        raise ValueError(f"No threshold keeps {min_background_entries} background events")
    return scan.loc[values.idxmax()]


def plot_threshold_scan(
    scan: pd.DataFrame,
    figure_of_merit: str = "punzi",
    min_background_entries: int = 10,
    xlabel: str = "Cut on classifier score",
    fig_size: tuple[float, float] = (8, 6),
) -> plt.Figure:
    """
    Plot the efficiencies and a figure of merit, marking the best threshold.

    Args:
        scan: Result of scan_threshold
        figure_of_merit: "s_over_sqrt_b", "s_over_sqrt_sb" or "punzi"
        min_background_entries: See best_threshold. The figure of merit is dotted below it.
        xlabel: Label for the x-axis
        fig_size: Figure size as (width, height) tuple
    """
    best = best_threshold(scan, figure_of_merit, min_background_entries)
    x = scan["threshold"]

    fig, ax = plt.subplots(figsize=fig_size)
    for name, color in (("signal", "tab:blue"), ("background", "tab:red")):
        column = f"{name}_efficiency"
        ax.plot(x, scan[column], color=color, label=f"{name.capitalize()} efficiency")
        ax.fill_between(x, scan[f"{column}_low"], scan[f"{column}_high"], color=color, alpha=0.3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Efficiency")
    ax.set_ylim(0, 1.05)

    label = FIGURES_OF_MERIT[figure_of_merit]
    merit = scan[figure_of_merit]
    reliable = scan["background_entries"] >= min_background_entries
    merit_ax = ax.twinx()
    merit_ax.plot(x, merit.where(reliable), color="black", label=label)
    merit_ax.plot(x, merit.where(~reliable), color="black", linestyle=":")
    merit_ax.axvline(
        best["threshold"], color="gray", linestyle="--", label=f"Best cut: {best['threshold']:.3g}"
    )
    merit_ax.set_ylabel(label)
    merit_ax.set_ylim(0, 1.25 * merit[reliable].max())

    handles, labels = ax.get_legend_handles_labels()
    merit_handles, merit_labels = merit_ax.get_legend_handles_labels()
    merit_ax.legend(
        handles + merit_handles, labels + merit_labels, loc="center left", fontsize="small"
    )
    fig.tight_layout()

    return fig


def _check_figure_of_merit(name: str) -> None:
    if name not in FIGURES_OF_MERIT:
        raise ValueError(f"Unknown figure of merit: {name}. Choose from: {[*FIGURES_OF_MERIT]}")
