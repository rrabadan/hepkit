from .data_splitting import split_train_test_by_unique_id, uniform_from_ids
from .evaluation import (
    calculate_hep_metrics,
    calculate_metrics,
    calculate_roc_curve,
    calculate_significance,
    cross_validate_model,
)
from .kfold import assign_folds, predict_kfold, train_kfold
from .optimization import (
    best_threshold,
    calculate_efficiency,
    plot_threshold_scan,
    scan_threshold,
)
from .preprocessing import ColumnSelector, VarInputTransformer, prepare_training_data
from .visualization import (
    plot_correlations,
    plot_feature_importance,
    plot_learning_curve,
    plot_roc_auc,
    plot_signal_background_comparison,
    plot_signal_efficiency_vs_background_rejection,
    plot_train_test_response,
)

__all__ = [
    "split_train_test_by_unique_id",
    "uniform_from_ids",
    "calculate_metrics",
    "calculate_hep_metrics",
    "calculate_significance",
    "calculate_roc_curve",
    "cross_validate_model",
    "assign_folds",
    "train_kfold",
    "predict_kfold",
    "calculate_efficiency",
    "scan_threshold",
    "best_threshold",
    "plot_threshold_scan",
    "ColumnSelector",
    "VarInputTransformer",
    "prepare_training_data",
    "plot_correlations",
    "plot_feature_importance",
    "plot_learning_curve",
    "plot_roc_auc",
    "plot_signal_background_comparison",
    "plot_signal_efficiency_vs_background_rejection",
    "plot_train_test_response",
]
