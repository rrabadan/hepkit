"""Correction of simulated samples by reweighting them to a target sample, usually data."""

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from .histograms import hist_nd_from_vars
from .variables import Var, arrays_from_vars


class HistReweighter:
    """
    Correct a sample with the ratio of the normalized histograms of a target and the sample.

    With several variables the ratio is calculated in N-dimensional bins, which takes their
    correlations into account but needs enough entries in every bin. The binning is that of the
    variables, and the underflow and overflow are additional bins.

    The correction can be derived in one sample, such as a control channel, and applied to
    another.

    Args:
        variables: Variables to correct
        max_ratio: Optional upper limit of the correction, to avoid a few events with very large
            weights. Limited bins no longer reproduce the target.
        min_entries: Warn if a sizeable part of the sample is in bins with fewer effective entries
            than this, in either the sample or the target

    Attributes:
        ratio_: Correction in each bin, including underflow and overflow. NaN in bins where the
            sample has no entries.
        ratio_error_: Statistical uncertainty of the correction from both samples

    Example:
        >>> reweighter = HistReweighter([pt, n_tracks]).fit(mc, data, target_weight="sw")
        >>> mc["weight"] = reweighter.predict_weights(mc)
    """

    def __init__(
        self, variables: Var | Sequence[Var], max_ratio: float | None = None, min_entries: int = 10
    ):
        self.variables = [variables] if isinstance(variables, Var) else list(variables)
        self.max_ratio = max_ratio
        self.min_entries = min_entries

    def fit(
        self,
        sample: Any,
        target: Any,
        sample_weight: str | np.ndarray | None = None,
        target_weight: str | np.ndarray | None = None,
    ) -> "HistReweighter":
        """
        Derive the correction.

        Args:
            sample: Data to correct, as a DataFrame or dictionary-like object
            target: Data to reproduce
            sample_weight: Optional weights of the sample (branch name or array)
            target_weight: Optional weights of the target, such as sWeights
        """
        sample_hist = hist_nd_from_vars(self.variables, sample, "sample", sample_weight)
        target_hist = hist_nd_from_vars(self.variables, target, "target", target_weight)
        self._axes = sample_hist.axes

        values, variances = _normalized(sample_hist, "sample")
        target_values, target_variances = _normalized(target_hist, "target")

        populated = values > 0
        safe_values = np.where(populated, values, np.nan)
        # Background-subtracted targets can fluctuate below zero
        ratio = np.clip(target_values, 0, None) / safe_values
        self.ratio_error_ = np.sqrt(target_variances + ratio**2 * variances) / safe_values
        self.ratio_ = ratio if self.max_ratio is None else np.minimum(ratio, self.max_ratio)

        self._check_coverage(populated, values, variances, target_values, target_variances)
        return self

    def predict_weights(
        self, sample: Any, sample_weight: str | np.ndarray | None = None
    ) -> np.ndarray:
        """
        Get the corrected weight of each event.

        Args:
            sample: Data to correct, not necessarily that used in the fit
            sample_weight: Original weights, multiplied by the correction. Give the same kind of
                weights as in the fit.

        Returns:
            Array with one weight per event. The correction is 1 for events in bins without
            entries in the fit.
        """
        if not hasattr(self, "ratio_"):
            raise RuntimeError("Call fit before predict_weights")

        arrays = arrays_from_vars(self.variables, sample)
        # Bin -1 is the underflow, which comes first in the ratio
        bins = tuple(
            np.asarray(axis.index(array)) + 1
            for axis, array in zip(self._axes, arrays, strict=True)
        )
        correction = self.ratio_[bins]

        unknown = np.isnan(correction)
        if unknown.any():
            warnings.warn(
                f"{unknown.sum()} events are in bins without entries in the fit, and are not "
                "corrected",
                stacklevel=2,
            )
            correction = np.where(unknown, 1.0, correction)

        if sample_weight is None:
            return correction
        original = sample[sample_weight] if isinstance(sample_weight, str) else sample_weight
        return correction * np.asarray(original)

    def _check_coverage(self, populated, values, variances, target_values, target_variances):
        lost = target_values[~populated].sum()
        if lost > 0.01:
            warnings.warn(
                f"{lost:.1%} of the target is in bins where the sample is empty, and cannot be "
                "reproduced",
                stacklevel=3,
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            entries = np.minimum(values**2 / variances, target_values**2 / target_variances)
        few = populated & ~(entries >= self.min_entries)
        affected = values[few].sum()
        if affected > 0.05:
            warnings.warn(
                f"{affected:.1%} of the sample is in bins with fewer than {self.min_entries} "
                "effective entries. Consider wider bins or fewer variables",
                stacklevel=3,
            )


def effective_sample_size(weights) -> float:
    """
    Number of unweighted events with the same statistical power as a weighted sample.

    Comparing it with the number of events shows how much precision a reweighting costs.
    """
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / (weights**2).sum())


def _normalized(h, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Get values and variances, including flow bins, scaled to a total of one."""
    values, variances = h.values(flow=True), h.variances(flow=True)
    total = values.sum()
    if not total > 0:
        raise ValueError(f"The sum of weights of the {name} must be positive")
    return values / total, variances / total**2
