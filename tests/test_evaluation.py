import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from hepkit.classification.evaluation import (
    calculate_hep_metrics,
    calculate_significance,
    cross_validate_model,
)

Y_TRUE = np.array([1, 1, 1, 0, 0, 0, 0])
Y_PROBA = np.array([0.9, 0.8, 0.2, 0.7, 0.3, 0.2, 0.1])
WEIGHTS = np.array([2.0, 1.0, 1.0, 4.0, 2.0, 1.0, 1.0])


def test_significance():
    assert calculate_significance(Y_TRUE, Y_PROBA) == pytest.approx(2 / np.sqrt(1))
    assert calculate_significance(Y_TRUE, Y_PROBA, WEIGHTS) == pytest.approx(3 / np.sqrt(4))
    assert calculate_significance(Y_TRUE, Y_PROBA, threshold=0.25) == pytest.approx(2 / np.sqrt(2))


def test_significance_without_background():
    assert calculate_significance(Y_TRUE, Y_PROBA, threshold=0.75) == np.inf
    assert np.isnan(calculate_significance(Y_TRUE, Y_PROBA, threshold=0.95))


def test_hep_metrics():
    metrics = calculate_hep_metrics(Y_TRUE, Y_PROBA > 0.5, Y_PROBA)
    assert metrics["signal_efficiency"] == pytest.approx(2 / 3)
    assert metrics["background_rejection"] == pytest.approx(3 / 4)
    assert metrics["significance"] == pytest.approx(2)


def test_hep_metrics_weighted():
    metrics = calculate_hep_metrics(Y_TRUE, Y_PROBA > 0.5, Y_PROBA, WEIGHTS)
    assert metrics["signal_efficiency"] == pytest.approx(3 / 4)
    assert metrics["background_rejection"] == pytest.approx(4 / 8)
    assert metrics["accuracy"] == pytest.approx(7 / 12)
    assert metrics["significance"] == pytest.approx(3 / 2)


def test_cross_validate_model():
    X = np.concatenate([np.full(20, -1.0), np.full(20, 1.0)]).reshape(-1, 1)
    score = cross_validate_model(LogisticRegression(), X, np.repeat([0, 1], 20))
    assert score == 1.0
