import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from hepkit.classification.visualization import (
    plot_correlations,
    plot_feature_importance,
    plot_learning_curve,
    plot_roc_auc,
    plot_train_test_response,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


class TestPlotRocAuc:
    """Test plot_roc_auc function with different styles and inputs."""

    @pytest.fixture
    def sample_data(self):
        """Create sample binary classification data."""
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_scores = np.random.rand(100)
        return y_true, y_scores

    @pytest.fixture
    def sample_multi_data(self):
        """Create sample data for multiple ROC curves."""
        np.random.seed(42)
        y_true_1 = np.random.randint(0, 2, 50)
        y_scores_1 = np.random.rand(50)
        y_true_2 = np.random.randint(0, 2, 50)
        y_scores_2 = np.random.rand(50)
        return [y_true_1, y_true_2], [y_scores_1, y_scores_2]

    def test_standard_style_single_curve(self, sample_data):
        """Test standard ROC style with single curve."""
        y_true, y_scores = sample_data
        fig = plot_roc_auc(y_true, y_scores, style="standard")
        assert fig is not None
        assert hasattr(fig, "axes")

    def test_efficiency_style_single_curve(self, sample_data):
        """Test efficiency style with single curve."""
        y_true, y_scores = sample_data
        fig = plot_roc_auc(y_true, y_scores, style="efficiency")
        assert fig is not None

    def test_rejection_style_single_curve(self, sample_data):
        """Test rejection style with single curve."""
        y_true, y_scores = sample_data
        fig = plot_roc_auc(y_true, y_scores, style="rejection")
        assert fig is not None

    def test_multiple_curves_standard(self, sample_multi_data):
        """Test multiple curves with standard style."""
        y_true_list, y_scores_list = sample_multi_data
        fig = plot_roc_auc(y_true_list, y_scores_list, style="standard")
        assert fig is not None

    def test_custom_labels(self, sample_data):
        """Test with custom labels."""
        y_true, y_scores = sample_data
        fig = plot_roc_auc(y_true, y_scores, labels="Custom Model")
        assert fig is not None

    def test_fig_size_parameter(self, sample_data):
        """Test custom figure size."""
        y_true, y_scores = sample_data
        fig = plot_roc_auc(y_true, y_scores, fig_size=(10, 8))
        assert fig is not None
        # Note: matplotlib figure size testing would require more complex setup

    def test_invalid_style_raises_error(self, sample_data):
        """Test that invalid style raises ValueError."""
        y_true, y_scores = sample_data
        with pytest.raises(ValueError, match="Unknown style"):
            plot_roc_auc(y_true, y_scores, style="invalid")

    def test_plain_lists_are_one_curve(self):
        fig = plot_roc_auc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        assert len(fig.axes[0].lines) == 2  # Curve and no-skill line

    def test_models_sharing_labels(self, sample_data):
        y_true, y_scores = sample_data
        fig = plot_roc_auc(y_true, [y_scores, 1 - y_scores], labels=["a", "b"])
        texts = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
        assert [text[:8] for text in texts] == ["a (AUC =", "b (AUC ="]

    def test_label_mismatch_raises_error(self, sample_data):
        y_true, y_scores = sample_data
        with pytest.raises(ValueError, match="same length"):
            plot_roc_auc(y_true, [y_scores, y_scores], labels=["a"])


class TestPlotFeatureImportance:
    """Test plot_feature_importance function with different model types."""

    @pytest.fixture
    def sample_data(self):
        """Create sample classification data."""
        X, y = make_classification(n_samples=100, n_features=5, random_state=42)
        return X, y

    @pytest.fixture
    def feature_names(self):
        """Sample feature names."""
        return ["feature_1", "feature_2", "feature_3", "feature_4", "feature_5"]

    def test_random_forest_model(self, sample_data, feature_names):
        """Test with RandomForest model."""
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)

        fig = plot_feature_importance(model, feature_names=feature_names)
        assert fig is not None

    def test_linear_model(self, sample_data, feature_names):
        """Test with LogisticRegression model."""
        X, y = sample_data
        model = LogisticRegression(random_state=42)
        model.fit(X, y)

        fig = plot_feature_importance(model, feature_names=feature_names)
        assert fig is not None

    def test_direct_importances(self, feature_names):
        """Test with direct importance array."""
        importances = np.array([0.1, 0.3, 0.2, 0.05, 0.35])
        fig = plot_feature_importance(None, feature_names=feature_names, importances=importances)
        assert fig is not None

    def test_top_n_parameter(self, sample_data, feature_names):
        """Test top_n parameter."""
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)

        fig = plot_feature_importance(model, feature_names=feature_names, top_n=3)
        assert fig is not None

    def test_auto_feature_names(self, sample_data):
        """Test automatic feature name generation."""
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)

        fig = plot_feature_importance(model)  # No feature_names provided
        assert fig is not None

    def test_fig_size_parameter(self, sample_data, feature_names):
        """Test custom figure size."""
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)

        fig = plot_feature_importance(model, feature_names=feature_names, fig_size=(12, 8))
        assert fig is not None

    def test_length_mismatch_raises_error(self):
        """Test that mismatched lengths raise ValueError."""
        feature_names = ["a", "b", "c"]
        importances = np.array([0.1, 0.2])  # Different length

        with pytest.raises(ValueError, match="Length of importances must match feature_names"):
            plot_feature_importance(None, feature_names=feature_names, importances=importances)

    def test_unsupported_model_raises_error(self):
        """Test that unsupported model raises ValueError."""

        class UnsupportedModel:
            pass

        model = UnsupportedModel()
        with pytest.raises(
            ValueError, match="Model does not have feature_importances_ or coef_ attribute"
        ):
            plot_feature_importance(model)


def test_plot_correlations_labels():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 3)), columns=list("abc"))
    ax = plot_correlations(df, columns=["a", "c"]).axes[0]
    for axis in (ax.xaxis, ax.yaxis):
        assert [tick.get_text() for tick in axis.get_ticklabels()] == ["a", "c"]
        np.testing.assert_array_equal(axis.get_ticklocs(), [0.5, 1.5])


def test_train_test_response_uncertainties():
    """Unbalanced samples: each class has errors from its own number of events."""

    class Identity:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    X = np.random.default_rng(0).uniform(size=(1100, 1))
    y = np.repeat([1, 0], [100, 1000])
    ax = plot_train_test_response(Identity(), X, y, X, y, bins=5).axes[0]

    for container, n_events in zip(ax.containers, (100, 1000), strict=True):
        points, _, (bars,) = container
        density = points.get_ydata()
        errors = np.array([(top - bottom) / 2 for (_, bottom), (_, top) in bars.get_segments()])
        width = np.diff(points.get_xdata())[0]
        np.testing.assert_allclose(errors, np.sqrt(density / (n_events * width)))


class TestPlotLearningCurve:
    LOSS = [0.7, 0.4, 0.5]

    @staticmethod
    def curves(fig):
        return {line.get_label(): list(line.get_ydata()) for line in fig.axes[0].lines}

    def test_catboost(self):
        class Model:
            def get_evals_result(self):
                return {"learn": {"Logloss": [3, 2, 1]}, "validation": {"Logloss": [3, 1, 2]}}

        curves = self.curves(plot_learning_curve(Model()))
        assert curves == {"Validation": [3, 1, 2], "Training": [3, 2, 1]}

    @pytest.mark.parametrize(
        "train_key, val_key", [("validation_0", "validation_1"), ("training", "valid_1")]
    )
    def test_xgboost_and_lightgbm(self, train_key, val_key):
        class Model:
            evals_result_ = {train_key: {"logloss": [3, 2, 1]}, val_key: {"logloss": [3, 1, 2]}}

        curves = self.curves(plot_learning_curve(Model()))
        assert curves == {"Validation": [3, 1, 2], "Training": [3, 2, 1]}

    def test_missing_metric(self):
        with pytest.raises(ValueError, match="Available: \\['logloss'\\]"):
            plot_learning_curve(None, val_metrics={"logloss": self.LOSS}, metric="auc")
