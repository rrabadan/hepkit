import warnings

import numpy as np
import pandas as pd
import pytest

from hepkit import Var
from hepkit.histograms import hist_nd_from_vars
from hepkit.reweighting import HistReweighter, effective_sample_size

X = Var("x", input_branches="x", binning=(12, -3, 3))
Y = Var("y", input_branches="y", binning=[-3, -1, 0, 1, 3])


def normal(n, mean, correlation=0.0, seed=0):
    rng = np.random.default_rng(seed)
    cov = [[1, correlation], [correlation, 1]]
    return pd.DataFrame(rng.multivariate_normal([mean, mean], cov, n), columns=["x", "y"])


def fractions(variables, data, weight=None):
    values = hist_nd_from_vars(variables, data, "h", weight).values(flow=True)
    return values / values.sum()


@pytest.mark.parametrize("variables", [X, [X, Y]])
def test_reproduces_target(variables):
    sample, target = normal(50_000, 0), normal(50_000, 0.4, correlation=0.6, seed=1)
    weights = HistReweighter(variables).fit(sample, target).predict_weights(sample)

    variables = [variables] if isinstance(variables, Var) else variables
    np.testing.assert_allclose(
        fractions(variables, sample, weights), fractions(variables, target), atol=1e-3
    )
    # The correction changes the shape, not the yield
    assert weights.sum() == pytest.approx(len(sample), rel=1e-3)


def test_correction_applies_to_independent_sample():
    reweighter = HistReweighter([X, Y]).fit(normal(50_000, 0), normal(50_000, 0.4, seed=1))
    other = normal(50_000, 0, seed=2)
    weights = reweighter.predict_weights(other)
    assert np.average(other["x"]) == pytest.approx(0, abs=0.02)
    assert np.average(other["x"], weights=weights) == pytest.approx(0.4, abs=0.03)


def test_sample_weights():
    sample, target = normal(50_000, 0), normal(50_000, 0.4, seed=1)
    sample["w"] = np.random.default_rng(3).uniform(0.5, 1.5, len(sample)) * 10
    reweighter = HistReweighter(X).fit(sample, target, sample_weight="w")
    weights = reweighter.predict_weights(sample, sample_weight="w")
    np.testing.assert_allclose(fractions([X], sample, weights), fractions([X], target), atol=1e-3)
    assert weights.sum() == pytest.approx(sample["w"].sum(), rel=1e-3)


def test_background_subtracted_target():
    """The background cancels on average with negative weights, as with sWeights."""
    signal, background = normal(50_000, 0.4, seed=1), normal(40_000, -1, seed=2)
    target = pd.concat([signal, background[:20_000], background[20_000:]])
    target["sw"] = np.repeat([1.0, 1.0, -1.0], [50_000, 20_000, 20_000])
    sample = normal(50_000, 0)
    weights = HistReweighter(X).fit(sample, target, target_weight="sw").predict_weights(sample)
    assert (weights >= 0).all()
    assert np.average(sample["x"], weights=weights) == pytest.approx(0.4, abs=0.04)


def test_ratio_and_uncertainty():
    var = Var("x", input_branches="x", binning=(2, 0, 2))
    sample = {"x": np.repeat([0.5, 1.5], [100, 100])}
    target = {"x": np.repeat([0.5, 1.5], [100, 300])}
    reweighter = HistReweighter(var).fit(sample, target)
    np.testing.assert_allclose(reweighter.ratio_, [np.nan, 0.5, 1.5, np.nan])
    expected = [0.5 * np.sqrt(1 / 100 + 1 / 100), 1.5 * np.sqrt(1 / 100 + 1 / 300)]
    np.testing.assert_allclose(reweighter.ratio_error_[1:3], expected)


def test_max_ratio():
    sample, target = normal(20_000, 0), normal(20_000, 1, seed=1)
    weights = HistReweighter(X, max_ratio=2).fit(sample, target).predict_weights(sample)
    assert weights.max() == 2


def test_warnings():
    var = Var("x", input_branches="x", binning=(2, 0, 2))
    sample, target = {"x": np.full(100, 0.5)}, {"x": np.repeat([0.5, 1.5], [90, 10])}
    with pytest.warns(UserWarning, match="10.0% of the target"):
        reweighter = HistReweighter(var).fit(sample, target)
    with pytest.warns(UserWarning, match="2 events are in bins without entries"):
        weights = reweighter.predict_weights({"x": np.array([0.5, 1.5, 1.5])})
    np.testing.assert_allclose(weights, [0.9, 1, 1])
    with pytest.warns(UserWarning, match="100.0% of the sample is in bins with fewer than 10"):
        HistReweighter(var).fit({"x": np.full(5, 0.5)}, {"x": np.full(100, 0.5)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HistReweighter(X).fit(normal(50_000, 0), normal(50_000, 0.1, seed=1))


def test_errors():
    with pytest.raises(RuntimeError, match="Call fit"):
        HistReweighter(X).predict_weights(normal(10, 0))
    with pytest.raises(ValueError, match="sample must be positive"):
        HistReweighter(X).fit(normal(0, 0), normal(10, 0))


def test_effective_sample_size():
    assert effective_sample_size(np.full(10, 3.0)) == pytest.approx(10)
    assert effective_sample_size([1, 1, 0, 0]) == pytest.approx(2)
