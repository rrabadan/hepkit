import hist
import matplotlib.pyplot as plt
import numpy as np
import pytest

from hepkit.histograms import calculate_pull, calculate_ratio, plot_stack_comparison, quick_hist1d


def make_hist(values, variances=None, name="h", edges=None):
    edges = np.arange(len(values) + 1.0) if edges is None else edges
    h = hist.Hist(hist.axis.Variable(edges, name="x", label="x"), storage=hist.storage.Weight())
    h.name = name
    h.view().value = values
    h.view().variance = values if variances is None else variances
    return h


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_ratio():
    ratio, error = calculate_ratio(make_hist([100, 50, 5]), make_hist([200, 50, 0]))
    np.testing.assert_allclose(ratio, [0.5, 1, np.nan])
    # Relative uncertainties add in quadrature
    np.testing.assert_allclose(error[0], 0.5 * np.sqrt(1 / 100 + 1 / 200))
    np.testing.assert_allclose(error[1], np.sqrt(2 / 50))
    assert np.isnan(error[2])


def test_ratio_with_empty_numerator():
    ratio, error = calculate_ratio(make_hist([0], [1]), make_hist([10]))
    assert (ratio[0], error[0]) == pytest.approx((0, 0.1))


def test_pull():
    pull = calculate_pull(make_hist([16, 0, 0]), make_hist([7, 4, 0], [9, 4, 0]))
    np.testing.assert_allclose(pull, [9 / 5, -2, np.nan])


def test_pull_of_compatible_samples_is_standard_normal():
    rng = np.random.default_rng(0)
    first, second = (
        quick_hist1d(rng.uniform(size=200_000), "x", "x", bins=500, range_=(0, 1)) for _ in range(2)
    )
    pull = calculate_pull(first, second)
    assert np.mean(pull) == pytest.approx(0, abs=0.15)
    assert np.std(pull) == pytest.approx(1, abs=0.1)


def test_different_binning_raises():
    data, mc = make_hist([1, 2]), make_hist([1, 2], edges=[0, 1, 5])
    for function in (calculate_ratio, calculate_pull, plot_stack_comparison):
        with pytest.raises(ValueError, match="different binnings"):
            function(data, mc)


@pytest.mark.parametrize("logy", [True, False])
@pytest.mark.parametrize("panel, n_axes", [("ratio", 2), ("pull", 2), (None, 1)])
def test_plot_stack_comparison(panel, n_axes, logy):
    data = make_hist([10, 20, 0])
    mc = {"Signal": make_hist([4, 15, 0]), "Background": make_hist([5, 5, 1])}
    fig, axes = plot_stack_comparison(data, mc, panel=panel, logy=logy)
    fig.canvas.draw()
    assert len(axes) == n_axes
    labels = [text.get_text() for text in axes[0].get_legend().get_texts()]
    assert set(labels) == {"Signal", "Background", "Stat. unc.", "Data"}
    assert axes[-1].get_xlabel() == "x"
    if panel:
        assert axes[1].get_ylabel() == {"ratio": "Data / Total", "pull": "Pull"}[panel]


def test_custom_labels():
    h = make_hist([1, 2])
    _, axes = plot_stack_comparison(h, h, uncertainty_label="MC unc.", panel_ylabel="Data / MC")
    assert axes[1].get_ylabel() == "Data / MC"
    assert "MC unc." in [text.get_text() for text in axes[0].get_legend().get_texts()]


def test_panel_ratio_values():
    _, axes = plot_stack_comparison(
        make_hist([10, 30]), {"a": make_hist([5, 10]), "b": make_hist([5, 10])}
    )
    points = axes[1].containers[0][0]
    np.testing.assert_allclose(points.get_ydata(), [1, 1.5])


def test_normalize_scales_the_total():
    data = make_hist([30, 30])
    mc = {"a": make_hist([1, 1]), "b": make_hist([2, 2])}
    _, axes = plot_stack_comparison(data, mc, normalize=True)
    tops = [patch.get_data().values for patch in axes[0].patches]
    np.testing.assert_allclose(tops, [[10, 10], [30, 30]])
    np.testing.assert_array_equal(mc["a"].values(), [1, 1])  # The input is unchanged


def test_invalid_arguments():
    h = make_hist([1, 2])
    with pytest.raises(ValueError, match="Unknown panel"):
        plot_stack_comparison(h, h, panel="nope")
    with pytest.raises(ValueError, match="1 colors for 2 samples"):
        plot_stack_comparison(h, {"a": h, "b": h}, colors=["red"])
    with pytest.raises(ValueError, match="without entries"):
        plot_stack_comparison(h, make_hist([0, 0]), normalize=True)
