from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hist import Hist

from ..histograms import multi_hist1d_comparison
from ..utils import is_collection
from .evaluation import calculate_roc_curve


def plot_correlations(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    xlabels: Sequence[str] | None = None,
    fig_size: tuple[float, float] = (5, 5),
    **kwargs: Any,
) -> plt.Figure:
    """
    Plot a correlation matrix heatmap for the given DataFrame.
    Parameters:
    - df (pandas.DataFrame): The DataFrame containing the data.
    - columns (list, optional): The columns to include in the correlation matrix. If None, all columns are included. Default is None.
    - transform (callable, optional): A function to transform the data before calculating the correlation matrix. Default is None.
    - xlabels (list, optional): The labels for both axes. If None, the column names are used. Default is None.
    - fig_size (tuple, optional): The size of the figure. Default is (5, 5).
    - **kwargs: Additional keyword arguments to be passed to the correlation calculation.
    Returns:
    - matplotlib.figure.Figure: The figure object containing the plot
    """

    data = df if columns is None else df[list(columns)]
    if transform is not None:
        data = transform(data)

    corrmat = data.corr(**kwargs)
    labels = list(corrmat.columns) if xlabels is None else xlabels
    centers = np.arange(len(labels)) + 0.5

    fig, ax = plt.subplots(figsize=fig_size)
    heatmap = ax.pcolor(corrmat.values, cmap="RdBu", vmin=-1, vmax=1)
    fig.colorbar(heatmap, ax=ax)
    ax.set_title("Correlations")
    ax.set_xticks(centers, labels, rotation=90)
    ax.set_yticks(centers, labels)
    ax.grid(False)

    return fig


def plot_signal_background_comparison(
    signal_hists: dict[str, Hist],
    background_hists: dict[str, Hist],
    signal_label: str = "Signal",
    background_label: str = "Background",
    histtypes: list[str] | None = None,
    colors: list[str] | None = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick comparison between signal and background histograms.

    Args:
        signal_hists: Dictionary of signal histograms
        background_hists: Dictionary of background histograms
        signal_label: Label for signal histograms (default: "Signal")
        background_label: Label for background histograms (default: "Background")
        histtypes: List of histogram types (default: ["step", "stepfilled"])
        colors: List of colors (default: ["red", "blue"])
        **kwargs: Additional arguments passed to multi_hist1d_comparison

    Returns:
        matplotlib.figure.Figure: The figure object containing the plot
    """
    if histtypes is None:
        histtypes = ["step", "step"]
    if colors is None:
        colors = ["red", "blue"]

    fig, _ = multi_hist1d_comparison(
        hists=[signal_hists, background_hists],
        legends=[signal_label, background_label],
        histtypes=histtypes,
        colors=colors,
        **kwargs,
    )
    return fig


def plot_train_test_response(
    clf,
    X_train,
    y_train,
    X_test,
    y_test,
    bins=30,
    log_y=True,
    fig_size=(8, 6),
    xlabel="Classifier Score",
) -> plt.Figure:
    """
    Compare the classifier response on training and testing data.
    Parameters:
    - clf: The classifier object.
    - X_train: The training data features.
    - y_train: The training data labels.
    - X_test: The testing data features.
    - y_test: The testing data labels.
    - bins: The number of bins for the histogram (default: 30).
    - log_y: Whether to use log scale for y-axis (default: True).
    - fig_size: Figure size as (width, height) tuple (default: (8, 6)).
    - xlabel: Label for the x-axis (default: "Classifier Score").
    Returns:
    matplotlib.figure.Figure: The figure object containing the plot
    """
    scores = {
        (sample, name): clf.predict_proba(X[selected])[:, 1]
        for sample, X, y in (("train", X_train, y_train), ("test", X_test, y_test))
        for name, selected in (("Signal", y > 0.5), ("Background", y < 0.5))
    }
    edges = np.histogram_bin_edges(np.concatenate(list(scores.values())), bins=bins)
    widths, centers = np.diff(edges), (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=fig_size)
    for (sample, name), values in scores.items():
        color = "r" if name == "Signal" else "b"
        label = f"{name} ({sample})"
        if sample == "train":
            ax.hist(
                values,
                bins=edges,
                color=color,
                alpha=0.5,
                histtype="stepfilled",
                density=True,
                label=label,
            )
        else:
            counts, _ = np.histogram(values, bins=edges)
            norm = counts.sum() * widths
            ax.errorbar(
                centers, counts / norm, yerr=np.sqrt(counts) / norm, fmt="o", c=color, label=label
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Arbitrary units")
    ax.legend(loc="best")
    ax.grid()
    if log_y:
        ax.set_yscale("log")

    return fig


# Axis labels, title and no-skill line of each ROC style
_ROC_STYLES = {
    "standard": (
        "False Positive Rate",
        "True Positive Rate",
        "Receiver Operating Characteristic",
        ([0, 1], [0, 1]),
    ),
    "efficiency": (
        "Background Efficiency",
        "Signal Efficiency",
        "Signal Efficiency vs Background Efficiency",
        ([0, 1], [0, 1]),
    ),
    "rejection": (
        "Signal Efficiency",
        "Background Rejection",
        "Signal Efficiency vs Background Rejection",
        ([0, 1], [1, 0]),
    ),
}


def plot_roc_auc(y_true, y_scores, labels=None, style="standard", fig_size=(8, 6)) -> plt.Figure:
    """
    Plot ROC curve(s) with AUC.

    Args:
        y_true: True labels, either a single array shared by all curves or a list of arrays
        y_scores: Predicted scores (single array or list of arrays)
        labels: Label(s) for the curve(s) (single string or list of strings)
        style: Plotting style - 'standard' (FPR vs TPR), 'efficiency' (Background Eff vs Signal Eff),
               'rejection' (Signal Eff vs Background Rejection)
        fig_size: Figure size as (width, height) tuple (default: (8, 6))

    Returns:
        matplotlib.figure.Figure: The figure object containing the plot
    """
    if style not in _ROC_STYLES:
        raise ValueError(f"Unknown style: {style}. Choose from: {', '.join(_ROC_STYLES)}")
    xlabel, ylabel, title, no_skill = _ROC_STYLES[style]

    # Lists of arrays give one curve each, anything else is a single curve
    if not is_collection(next(iter(y_scores))):
        y_scores = [y_scores]
    if not is_collection(next(iter(y_true))):
        y_true = [y_true] * len(y_scores)
    if labels is None:
        labels = [f"Model {i + 1}" for i in range(len(y_scores))] if len(y_scores) > 1 else [None]
    elif isinstance(labels, str):
        labels = [labels]
    if not len(y_true) == len(y_scores) == len(labels):
        raise ValueError(
            "y_true, y_scores and labels must have the same length. "
            f"Got: {len(y_true)}, {len(y_scores)}, {len(labels)}"
        )

    fig, ax = plt.subplots(figsize=fig_size)
    for truth, scores, label in zip(y_true, y_scores, labels, strict=True):
        fpr, tpr, _, auc = calculate_roc_curve(truth, scores)
        x, y = (tpr, 1 - fpr) if style == "rejection" else (fpr, tpr)
        auc_text = f"AUC = {auc:.3f}"
        ax.plot(x, y, lw=2, label=f"{label} ({auc_text})" if label else auc_text)

    ax.plot(*no_skill, "k--", lw=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid()

    return fig


def plot_signal_efficiency_vs_background_rejection(y_true, y_scores, labels=None) -> plt.Figure:
    """
    Plot signal efficiency vs background rejection (HEP style ROC).

    Args:
        y_true: True labels (single array or list of arrays for comparison)
        y_scores: Predicted scores (single array or list of arrays)
        labels: Label(s) for the curve(s) (single string or list of strings)

    Returns:
        matplotlib.figure.Figure: The figure object containing the plot
    """
    return plot_roc_auc(y_true, y_scores, labels=labels, style="rejection")


def plot_feature_importance(
    model,
    feature_names: list[str] | None = None,
    importances: np.ndarray | list[float] | None = None,
    top_n: int | None = None,
    fig_size: tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot feature importance for a trained model.

    Args:
        model: Trained model with feature_importances_ attribute (e.g., sklearn models)
        feature_names: List of feature names. If None, uses generic names.
        top_n: Number of top features to display. If None, shows all.
        fig_size: Figure size as (width, height) tuple (default: (8, 6)).

    Returns:
        matplotlib.figure.Figure: The figure object containing the plot
    """
    if importances is not None:
        importances = np.array(importances)
    else:
        # Extract feature importances
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            # For linear models, use absolute coefficients as importance
            importances = np.abs(model.coef_[0] if model.coef_.ndim > 1 else model.coef_)
        else:
            raise ValueError("Model does not have feature_importances_ or coef_ attribute")

    # Create feature names if not provided
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(importances))]

    if len(importances) != len(feature_names):
        raise ValueError("Length of importances must match feature_names.")

    # Create DataFrame for easy sorting
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})

    # Sort by importance
    importance_df = importance_df.sort_values("importance", ascending=True)

    # Select top_n if specified
    if top_n is not None:
        importance_df = importance_df.tail(top_n)

    # Plot
    plt.figure(figsize=fig_size)
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.xlabel("Feature Importance")
    plt.ylabel("Features")
    plt.title("Feature Importance")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    return plt.gcf()


def plot_learning_curve(
    classifier,
    train_metrics: dict[str, list[float]] | None = None,
    val_metrics: dict[str, list[float]] | None = None,
    metric: str = "logloss",
    color: str = "green",
    fig_size: tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot the learning curve of a trained model.

    Args:
        classifier: Trained CatBoost, XGBoost or LightGBM model. Not used if val_metrics is given.
        train_metrics: Training metrics (e.g., {"logloss": [0.5, 0.4, ...]}).
        val_metrics: Validation metrics (same format). If None, both are taken from the model. If
            it was trained with several evaluation sets, the last one is the validation set and,
            unless the model records the training metrics separately, the first one is the
            training set.
        metric: Metric name to plot, ignoring case.
        color: Plot color.
        fig_size: Figure size as (width, height) tuple (default: (8, 6)).

    Returns:
        matplotlib.figure.Figure: The figure object containing the plot
    """
    if val_metrics is None:
        train_metrics, val_metrics = _metrics_from_model(classifier)

    validation = _find_metric(val_metrics, metric)
    training = _find_metric(train_metrics or {}, metric)
    if validation is None:
        raise ValueError(
            f"Metric '{metric}' not found in validation metrics. Available: {list(val_metrics)}"
        )

    fig, ax = plt.subplots(figsize=fig_size)
    ax.plot(validation, label="Validation", c=color)
    if training is not None:
        ax.plot(training, label="Training", c=color, linestyle="--")

    # Best iteration (max for score-like metrics, min for loss-like)
    is_score = any(name in metric.lower() for name in ("auc", "accuracy", "f1"))
    best_iter = int(np.argmax(validation) if is_score else np.argmin(validation))

    ax.scatter(best_iter, validation[best_iter], c=color)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    return fig


def _find_metric(metrics: dict[str, list[float]], name: str) -> list[float] | None:
    """Find a metric by name ignoring case, as each library has its own convention."""
    return next((v for key, v in metrics.items() if key.lower() == name.lower()), None)


def _metrics_from_model(classifier) -> tuple[dict, dict]:
    """Get the (training, validation) metrics recorded during the training of a model."""
    if hasattr(classifier, "get_evals_result"):  # CatBoost
        evals = dict(classifier.get_evals_result())
    elif hasattr(classifier, "evals_result_"):  # LightGBM and XGBoost
        evals = dict(classifier.evals_result_)
    else:
        raise ValueError(
            "Model does not support automatic metric extraction. "
            "Provide train_metrics and val_metrics manually."
        )

    training = evals.pop("learn", None) or evals.pop("training", None)
    if not evals:
        raise ValueError("The model was trained without a validation set")

    sets = list(evals.values())
    if training is None and len(sets) > 1:
        training = sets[0]
    return training or {}, sets[-1]
