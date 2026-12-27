import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score


def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Calculate various evaluation metrics for binary classification.
    Parameters:
    - y_true (array-like): True labels.
    - y_pred (array-like): Predicted labels.
    - y_prob (array-like, optional): Predicted probabilities for positive class.
    Returns:
    - metrics (dict): Dictionary containing the calculated metrics:
        - accuracy (float): Accuracy score.
        - precision (float): Precision score.
        - recall (float): Recall score.
        - f1_score (float): F1 score.
        - roc_auc (float, optional): ROC AUC score (only if y_prob is provided).
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }

    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)

    return metrics


def calculate_hep_metrics(y_true, y_pred, y_proba=None, weights=None, threshold=0.5):
    """
    Calculate HEP-specific metrics, weighted if event weights are given.

    Args:
        y_true: True labels (1 for signal, 0 for background)
        y_pred: Predicted labels
        y_proba: Optional predicted signal probabilities, needed for the AUC and significance
        weights: Optional event weights
        threshold: Cut on y_proba used for the significance

    Returns:
        Dictionary with accuracy, signal_efficiency and background_rejection, plus auc and
        significance if y_proba is given
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    weights = np.ones(len(y_true)) if weights is None else np.asarray(weights)
    signal, background = y_true == 1, y_true == 0

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred, sample_weight=weights),
        "signal_efficiency": np.average(y_pred[signal] == 1, weights=weights[signal]),
        "background_rejection": np.average(y_pred[background] != 1, weights=weights[background]),
    }

    if y_proba is not None:
        metrics["auc"] = roc_auc_score(y_true, y_proba, sample_weight=weights)
        metrics["significance"] = calculate_significance(y_true, y_proba, weights, threshold)

    return metrics


def calculate_significance(y_true, y_proba, weights=None, threshold=0.5):
    """
    Calculate the significance S/sqrt(B) of the events with y_proba >= threshold.

    S and B are the sums of weights of the selected signal and background. Without weights they
    are the event counts of the sample, so the result depends on its size and composition: use
    weights normalized to the expected yields to get a physical significance.

    Returns:
        The significance: infinite if only signal is selected, and NaN if nothing is
    """
    y_true = np.asarray(y_true)
    weights = np.ones(len(y_true)) if weights is None else np.asarray(weights)
    selected = np.asarray(y_proba) >= threshold

    s = weights[selected & (y_true == 1)].sum()
    b = weights[selected & (y_true == 0)].sum()
    if b > 0:
        return float(s / np.sqrt(b))
    return float("inf") if b == 0 and s > 0 else float("nan")


def calculate_roc_curve(y_true, y_scores):
    """Compute ROC curve data without plotting."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    return fpr, tpr, thresholds, auc


def cross_validate_model(model, X, y, cv=5, scoring="accuracy"):
    """
    Cross-validates a machine learning model using the specified number of folds and scoring metric.

    Parameters:
        model (object): The machine learning model to be cross-validated.
        X (array-like): The input features.
        y (array-like): The target variable.
        cv (int or splitter, optional): The number of folds, or an sklearn splitter. Default is 5.
            Folds are stratified by class for classifiers.
        scoring (str, optional): The scoring metric to evaluate the model performance. Default is 'accuracy'.

    Returns:
        float: The mean score of the model across all folds.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return float(np.mean(scores))
