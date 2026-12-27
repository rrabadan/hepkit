from collections.abc import Sequence
from typing import Any

import hist
import numpy as np
from hist import Hist

from ..variables import Var, arrays_from_vars


def axis_from_var(
    var: Var, underflow: bool = True, overflow: bool = True
) -> hist.axis.Regular | hist.axis.Variable | hist.axis.Integer:
    """
    Create a histogram axis from a Var object.

    Args:
        var: Variable defining the binning, name and label of the axis. Discrete variables get
            one bin per integer from x_min up to, but not including, x_max.
        underflow: Count entries below the range in an underflow bin instead of dropping them
        overflow: Count entries above the range (and NaN) in an overflow bin instead of
            dropping them

    Returns:
        Hist axis object configured with the variable's properties

    Raises:
        ValueError: If the variable range is invalid
    """
    if var.x_min >= var.x_max:
        raise ValueError(f"Invalid variable range: x_min={var.x_min}, x_max={var.x_max}")

    options = {
        "name": var.name,
        "label": var.label,
        "underflow": underflow,
        "overflow": overflow,
    }
    if var.x_discrete:
        return hist.axis.Integer(int(var.x_min), int(var.x_max), **options)
    if var.even_binning:
        return hist.axis.Regular(var.n_bins, var.x_min, var.x_max, **options)
    return hist.axis.Variable(var.bin_edges, **options)


def histogram_from_axes(
    axes: Sequence[hist.axis.AxisProtocol],
    name: str,
    storage: hist.storage.Storage | None = None,
) -> Hist:
    """
    Create an empty histogram from a list of axes.

    Args:
        axes: Axes of the histogram
        name: Name identifier for the histogram
        storage: Optional storage type for the histogram (default: hist.storage.Weight())
    """
    return Hist(*axes, storage=storage or hist.storage.Weight(), name=name)


def hist1d_from_var(
    var: Var,
    data: Any,
    weight: str | np.ndarray | None = None,
    **kwargs,
) -> Hist:
    """
    Create and fill a 1D histogram from a Var object.

    Args:
        var: Variable to histogram
        data: Dictionary-like object containing branch data
        weight: Optional weights (branch name or array)
        **kwargs: Additional configuration passed to axis_from_var

    Returns:
        Filled 1D histogram
    """
    return hist_nd_from_vars([var], data, var.name, weight, **kwargs)


def hist_nd_from_vars(
    variables: Sequence[Var],
    data: Any,
    name: str,
    weight: str | np.ndarray | None = None,
    **kwargs,
) -> Hist:
    """
    Create and fill an N-dimensional histogram from multiple Var objects.

    Args:
        variables: Var objects (one per dimension)
        data: Dictionary-like object containing branch data
        name: Name for the histogram
        weight: Optional weights (branch name or array)
        **kwargs: Additional configuration passed to axis_from_var

    Returns:
        Filled N-dimensional histogram
    """
    if not variables:
        raise ValueError("At least one variable must be provided")

    histogram = histogram_from_axes([axis_from_var(var, **kwargs) for var in variables], name)
    histogram.fill(*arrays_from_vars(list(variables), data), weight=_process_weight(weight, data))
    return histogram


def _process_weight(weight: str | np.ndarray | None, data: Any) -> np.ndarray | None:
    """Get the weight array from a branch name or array."""
    if isinstance(weight, str):
        if weight not in data:
            raise ValueError(f"Weight branch '{weight}' not found in data")
        weight = data[weight]
    return None if weight is None else np.asarray(weight)


def quick_hist1d(
    array: np.ndarray,
    name: str,
    label: str,
    bins: int = 50,
    range_: tuple[float, float] | None = None,
    weight: np.ndarray | None = None,
    underflow: bool = True,
    overflow: bool = True,
) -> Hist:
    """
    Quick histogram creation with automatic range detection.

    Args:
        array: Data to histogram
        name: Name of the histogram and its axis
        label: Axis label
        bins: Number of bins (default: 50)
        range_: Optional range tuple. By default it covers all the finite data.
        weight: Optional weights
        underflow, overflow: Count out-of-range entries instead of dropping them
    """
    array = np.asarray(array)
    if range_ is None:
        finite = array[np.isfinite(array)]
        if len(finite) == 0:
            raise ValueError("Cannot auto-detect range for empty data")
        low, high = float(finite.min()), float(finite.max())
        padding = (high - low) * 0.05 or 0.5  # Identical values still need a finite range
        range_ = (low - padding, high + padding)

    axis = hist.axis.Regular(
        bins, *range_, name=name, label=label, underflow=underflow, overflow=overflow
    )
    histogram = histogram_from_axes([axis], name)
    histogram.fill(array, weight=_process_weight(weight, None))
    return histogram
