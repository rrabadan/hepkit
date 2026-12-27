import matplotlib.pyplot as plt
import numpy as np
import pytest

from hepkit.classification.optimization import (
    FIGURES_OF_MERIT,
    best_threshold,
    calculate_efficiency,
    plot_threshold_scan,
    scan_threshold,
)

Y_TRUE = np.array([1, 1, 1, 1, 0, 0, 0, 0])
Y_SCORE = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.4, 0.3, 0.1])


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.beta(4, 2, 5000), rng.beta(2, 4, 5000)])
    return np.repeat([1, 0], 5000), scores


def test_efficiency():
    # Wilson interval for 8 of 10: (p + z²/2n ± z sqrt(p(1-p)/n + z²/4n²)) / (1 + z²/n), z = 1
    efficiency, low, high = calculate_efficiency([True] * 8 + [False] * 2)
    half_width = np.sqrt(0.016 + 0.0025) / 1.1
    assert (efficiency, low, high) == pytest.approx(
        (0.8, 0.85 / 1.1 - half_width, 0.85 / 1.1 + half_width)
    )


def test_efficiency_limits():
    efficiency, low, high = calculate_efficiency([True] * 10)
    assert efficiency == high == 1 and low == pytest.approx(10 / 11)
    efficiency, low, high = calculate_efficiency([False] * 10)
    assert efficiency == low == 0 and high == pytest.approx(1 / 11)


def test_weighted_efficiency():
    passed = np.array([True, False, True])
    assert calculate_efficiency(passed, [1, 2, 5])[0] == pytest.approx(6 / 8)
    # A common factor is not extra statistics
    assert calculate_efficiency(passed, [7, 7, 7]) == pytest.approx(calculate_efficiency(passed))
    with pytest.raises(ValueError, match="positive"):
        calculate_efficiency(passed, [0, 0, 0])


def test_efficiency_coverage():
    rng = np.random.default_rng(0)
    intervals = [calculate_efficiency(rng.random(200) < 0.9) for _ in range(2000)]
    covered = np.mean([low <= 0.9 <= high for _, low, high in intervals])
    assert covered == pytest.approx(0.683, abs=0.06)


def test_scan():
    scan = scan_threshold(Y_TRUE, Y_SCORE, 100, 400, thresholds=[0.0, 0.5, 0.75], n_sigma=4)
    assert scan["S"].tolist() == [100, 75, 50]
    assert scan["B"].tolist() == [400, 100, 0]
    assert scan["background_entries"].tolist() == [4, 1, 0]
    np.testing.assert_allclose(scan["s_over_sqrt_b"], [5, 7.5, np.nan])
    np.testing.assert_allclose(scan["s_over_sqrt_sb"], [100, 75, 50] / np.sqrt([500, 175, 50]))
    np.testing.assert_allclose(scan["punzi"], [1 / 22, 0.75 / 12, 0.5 / 2])


def test_scan_does_not_depend_on_weight_scale(sample):
    first = scan_threshold(*sample, 100, 1000)
    second = scan_threshold(*sample, 100, 1000, weights=np.full(10_000, 0.1))
    np.testing.assert_allclose(first, second)


def test_best_threshold_ignores_fluctuations():
    scan = scan_threshold(Y_TRUE, Y_SCORE, 100, 400, thresholds=[0.0, 0.5, 0.75])
    assert best_threshold(scan, "punzi", min_background_entries=0)["threshold"] == 0.75
    assert best_threshold(scan, "punzi", min_background_entries=1)["threshold"] == 0.5
    with pytest.raises(ValueError, match="No threshold"):
        best_threshold(scan)
    with pytest.raises(ValueError, match="Unknown figure"):
        best_threshold(scan, "nope")


@pytest.mark.parametrize("figure_of_merit", FIGURES_OF_MERIT)
def test_plot(sample, figure_of_merit):
    scan = scan_threshold(*sample, 100, 1000)
    fig = plot_threshold_scan(scan, figure_of_merit)
    fig.canvas.draw()
    assert len(fig.axes) == 2
    plt.close(fig)
