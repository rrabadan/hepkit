"""K-fold training, giving every event a score from a model that was not trained on it."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from .data_splitting import uniform_from_ids


def assign_folds(
    data: pd.DataFrame,
    n_folds: int = 5,
    id_columns: Sequence[str] | str = ("runNumber", "eventNumber"),
    seed: int = 0,
) -> np.ndarray:
    """
    Assign each row to a fold, from 0 to n_folds - 1, using its event identifiers.

    The fold depends only on the IDs and the seed, so all the candidates of an event share it,
    and it can be recomputed at any time and for any sample containing the same events.

    Args:
        data: DataFrame containing the ID columns
        n_folds: Number of folds
        id_columns: Column name(s) identifying an event
        seed: Change it to get a different assignment. Use one different from that of
            split_train_test_by_unique_id to fold a sample that was split with it.
    """
    if n_folds < 2:
        raise ValueError("At least 2 folds are needed")
    return (uniform_from_ids(data, id_columns, seed) * n_folds).astype(int)


def train_kfold(model: Any, X, y, folds: np.ndarray, sample_weight=None, **fit_params) -> list[Any]:
    """
    Train one copy of a model per fold, each on all the events outside that fold.

    Args:
        model: Classifier with the sklearn interface. It is not modified.
        X: Features, as a DataFrame or array
        y: Labels
        folds: Fold of each row, from assign_folds
        sample_weight: Optional event weights
        **fit_params: Additional arguments passed to the fit method

    Returns:
        List of trained models. Model i was not trained on fold i.
    """
    y, folds = np.asarray(y), np.asarray(folds)
    if not len(X) == len(y) == len(folds):
        raise ValueError("X, y and folds must have the same length")
    if sample_weight is not None and len(sample_weight) != len(y):
        raise ValueError("sample_weight must have one value per row")

    present = np.unique(folds)
    if len(present) < 2 or not np.array_equal(present, np.arange(len(present))):
        raise ValueError(f"Every fold from 0 to n_folds - 1 needs events. Got folds: {present}")

    models = []
    for fold in present:
        train = folds != fold
        if sample_weight is not None:
            fit_params["sample_weight"] = np.asarray(sample_weight)[train]
        models.append(clone(model).fit(X[train], y[train], **fit_params))
    return models


def predict_kfold(models: Sequence[Any], X, folds: np.ndarray) -> np.ndarray:
    """
    Get the signal probability of each row from the model that was not trained on its fold.

    To apply the models to other samples, such as data, calculate their folds with the same
    assign_folds arguments. Events used in the training then still get an unbiased score.

    Args:
        models: Trained models from train_kfold
        X: Features, as a DataFrame or array
        folds: Fold of each row, from assign_folds
    """
    folds = np.asarray(folds)
    if len(X) != len(folds):
        raise ValueError("X and folds must have the same length")
    if len(folds) and not (0 <= folds.min() and folds.max() < len(models)):
        raise ValueError(f"Folds must be between 0 and {len(models) - 1}")

    scores = np.empty(len(folds))
    for fold, model in enumerate(models):
        selected = folds == fold
        if selected.any():
            scores[selected] = model.predict_proba(X[selected])[:, 1]
    return scores
