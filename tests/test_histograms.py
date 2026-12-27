import hist
import matplotlib.pyplot as plt
import numpy as np
import pytest

from hepkit.histograms import (
    axis_from_var,
    hist1d_from_var,
    hist_nd_from_vars,
    histogram_from_axes,
    multi_hist1d_comparison,
    plot_hist1d,
    plot_hist1d_comparison,
    plot_hist1d_filled,
    quick_hist1d,
)
from hepkit.histograms.building import _process_weight
from hepkit.variables import Var


def mockvar():
    """Mock Var-like object for testing axis creation."""
    var = Var(
        name="pT",
        description="Leading photon transverse momentum",
        label="pT",
        x_title="pT",
        binning=(50, 0, 500),
        unit="GeV/c",
        input_branches=["lp_pt"],
    )
    return var


def test_axis_from_var_regular():
    """Test creating a regular axis from a variable."""
    var = mockvar()
    axis = axis_from_var(var)
    assert isinstance(axis, hist.axis.Regular)
    assert axis.size == 50
    assert axis.edges[0] == 0
    assert axis.edges[-1] == 500
    assert axis.label == "pT"


def test_histogram_from_axes():
    """Test basic histogram shell creation."""
    axis = hist.axis.Regular(10, 0, 10, name="x")
    h = histogram_from_axes([axis], "test_hist")
    assert isinstance(h, hist.Hist)
    assert h.name == "test_hist"
    assert len(h.axes) == 1


def test_process_weight_string():
    """Test weight processing from a branch name."""
    data = {"weights": np.array([0.5, 1.5])}
    w = _process_weight("weights", data)
    np.testing.assert_array_equal(w, np.array([0.5, 1.5]))


def test_process_weight_array():
    """Test weight processing from an existing array."""
    weights = np.array([1.0, 2.0])
    w = _process_weight(weights, {})
    np.testing.assert_array_equal(w, weights)


def test_quick_hist1d():
    """Test the quick plot utility."""
    data = np.array([1, 2, 2, 3, 3, 3])
    h = quick_hist1d(data, name="h", label="L", bins=3, range_=(0, 4))
    axes = h.axes
    assert h.sum().value == 6
    assert h.name == "h"
    assert len(axes) == 1
    assert isinstance(axes[0], hist.axis.Regular)
    assert axes[0].size == 3
    assert axes[0].edges[0] == 0
    assert axes[0].edges[-1] == 4
    assert axes[0].label == "L"
    assert axes[0].name == "h"


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close("all")


def test_axis_from_var_three_edges():
    """Three explicit edges are not (n_bins, min, max)."""
    axis = axis_from_var(Var(name="x", input_branches="x", binning=[0, 1, 5]))
    np.testing.assert_array_equal(axis.edges, [0, 1, 5])


@pytest.mark.parametrize("discrete", [True, False])
def test_out_of_range_entries_are_kept(discrete):
    var = Var(name="x", input_branches="x", binning=(3, 0, 3), x_discrete=discrete)
    data = {"x": np.array([-1, 0, 1, 2, 3, 4])}
    h = hist1d_from_var(var, data)
    np.testing.assert_array_equal(h.values(flow=True), [1, 1, 1, 1, 2])
    h = hist1d_from_var(var, data, underflow=False, overflow=False)
    assert h.values(flow=True).size == 3


def test_hist_nd_from_vars_weighted():
    data = {"x": np.array([0.5, 1.5]), "y": np.array([1.5, 0.5]), "w": [2.0, 3.0]}
    variables = [Var(name=n, input_branches=n, binning=(2, 0, 2)) for n in "xy"]
    h = hist_nd_from_vars(variables, data, "xy", weight="w")
    np.testing.assert_array_equal(h.values(), [[0, 2], [3, 0]])
    np.testing.assert_array_equal(h.variances(), [[0, 4], [9, 0]])


def test_quick_hist1d_identical_values():
    assert quick_hist1d(np.ones(5), "x", "x").values().sum() == 5


def test_stats_box(ax):
    h = quick_hist1d(np.array([1, 2, 2, 3]), "x", "x", bins=3, range_=(0.5, 3.5))
    plot_hist1d(ax, h, show_stats=True)
    assert ax.texts[0].get_text() == "Entries: 4\nMean: 2.000\nStd: 0.707"


def test_empty_histogram_warns(ax):
    with pytest.warns(UserWarning, match="empty"):
        plot_hist1d(ax, quick_hist1d(np.array([]), "x", "x", range_=(0, 1)))


def test_log_scale_shows_small_densities(ax):
    """Densities of variables with a wide range are often far below 0.1."""
    h = quick_hist1d(np.random.default_rng(0).exponential(1e4, 1000), "x", "x")
    plot_hist1d_comparison([h, h], ["a", "b"], ax, logy=True)
    bottom, top = ax.get_ylim()
    density = h.density()
    assert 0 < bottom <= density[density > 0].min()
    assert top >= density.max()


def test_plot_hist1d_filled(ax):
    plot_hist1d_filled(ax, quick_hist1d(np.arange(5), "x", "x"))


def test_comparison_errors_are_raised(ax):
    h = quick_hist1d(np.arange(5), "x", "x")
    with pytest.raises(AttributeError):
        plot_hist1d_comparison([h, "not a histogram"], ["a", "b"], ax)
    with pytest.raises(ValueError, match="same length"):
        plot_hist1d_comparison([h], ["a", "b"], ax)


def test_multi_hist1d_comparison_defaults(ax):
    hists = {key: quick_hist1d(np.arange(5), key, key) for key in "abcd"}
    fig, axes = multi_hist1d_comparison([hists, hists], ["Signal", "Background"])
    assert len(axes) == 4
    legend = fig.legends[0].get_window_extent()
    assert all(not axis.get_window_extent().overlaps(legend) for axis in axes)


@pytest.fixture
def pair():
    """Same shape in the first two bins, with four times more entries in the second one."""
    first = quick_hist1d(np.repeat([0.5, 1.5], [100, 300]), "x", "label", 2, (0, 2))
    second = quick_hist1d(np.repeat([0.5, 1.5], [800, 800]), "x", "label", 2, (0, 2))
    return first, second


@pytest.mark.parametrize(
    "normalize, reference, expected",
    [(False, 0, [8, 8 / 3]), (True, 0, [2, 2 / 3]), (True, 1, [0.5, 1.5]), (True, -1, [0.5, 1.5])],
)
def test_comparison_ratio_panel(ax, pair, normalize, reference, expected):
    panel_ax = plot_hist1d_comparison(
        pair, ["a", "b"], ax, normalize=normalize, panel="ratio", reference=reference
    )
    (points,) = panel_ax.containers
    np.testing.assert_allclose(points[0].get_ydata(), expected)
    assert (ax.get_xlabel(), panel_ax.get_xlabel()) == ("", "label")
    assert panel_ax.get_xlim() == ax.get_xlim()


def test_comparison_pull_panel(ax, pair):
    panel_ax = plot_hist1d_comparison(pair, ["a", "b"], ax, normalize=False, panel="pull")
    pull = panel_ax.patches[0].get_data().values
    np.testing.assert_allclose(pull, [700 / np.sqrt(900), 500 / np.sqrt(1100)])


def test_comparison_panel_errors(ax, pair):
    other = quick_hist1d(np.ones(5), "x", "x", 3, (0, 2))
    with pytest.raises(ValueError, match="Unknown panel"):
        plot_hist1d_comparison(pair, ["a", "b"], ax, panel="nope")
    with pytest.raises(ValueError, match="different binnings"):
        plot_hist1d_comparison([pair[0], other], ["a", "b"], ax, panel="ratio")
    assert plot_hist1d_comparison([pair[0], other], ["a", "b"], ax) is None


def test_multi_comparison_with_panels(ax, pair):
    hists = [{"p": h, "q": h, "r": h} for h in pair]
    fig, axes = multi_hist1d_comparison(hists, ["a", "b"], panel="ratio")
    fig.canvas.draw()
    assert len(axes) == 3
    assert sum(axis.get_ylabel() == "Ratio" for axis in fig.axes) == 3
