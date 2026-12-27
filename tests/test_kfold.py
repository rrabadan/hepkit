import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from hepkit.classification.data_splitting import split_train_test_by_unique_id
from hepkit.classification.kfold import assign_folds, predict_kfold, train_kfold


@pytest.fixture
def data():
    """Features without separation power, with two identical candidates per event."""
    rng = np.random.default_rng(0)
    events = pd.DataFrame({"runNumber": 1, "eventNumber": np.arange(2000)})
    events[["x", "y"]] = rng.normal(size=(2000, 2))
    events["label"] = rng.integers(0, 2, 2000)
    return pd.concat([events, events]).sample(frac=1, random_state=0)


def test_folds_are_balanced_and_keep_events_together(data):
    folds = assign_folds(data, 4)
    counts = np.bincount(folds)
    assert len(counts) == 4 and np.all(np.abs(counts / len(data) - 0.25) < 0.03)
    assert (data.assign(fold=folds).groupby("eventNumber")["fold"].nunique() == 1).all()


def test_folds_are_reproducible(data):
    folds = pd.Series(assign_folds(data, 5), index=np.arange(len(data)))
    subset = np.arange(0, len(data), 3)
    np.testing.assert_array_equal(assign_folds(data.iloc[subset], 5), folds.iloc[subset])


def test_seed_makes_folds_independent_of_the_split(data):
    train, _, ids, _ = split_train_test_by_unique_id(data, 0.5, return_ids=True)
    counts = np.bincount(assign_folds(ids, 5, seed=1), minlength=5)
    assert np.all(np.abs(counts / len(train) - 0.2) < 0.05)


@pytest.mark.parametrize("as_array", [True, False])
def test_scores_are_unbiased(data, as_array):
    """An overtrained model must not separate classes without any difference."""
    X, y = data[["x", "y"]], data["label"]
    X = X.to_numpy() if as_array else X
    folds = assign_folds(data, 5)
    models = train_kfold(DecisionTreeClassifier(random_state=0), X, y, folds)

    assert len(models) == 5
    assert roc_auc_score(y, models[0].predict_proba(X)[:, 1]) > 0.8  # Biased
    assert roc_auc_score(y, predict_kfold(models, X, folds)) == pytest.approx(0.5, abs=0.05)


def test_each_model_skips_its_fold():
    class Recorder(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            self.seen_, self.weights_ = X[:, 0], sample_weight
            return super().fit(X, y)

    X, folds = np.arange(6.0).reshape(-1, 1), np.array([0, 1, 2, 0, 1, 2])
    model = Recorder()
    models = train_kfold(model, X, [0, 0, 0, 1, 1, 1], folds, sample_weight=np.arange(6) * 10)
    assert not hasattr(model, "seen_")
    assert [m.seen_.tolist() for m in models] == [[1, 2, 4, 5], [0, 2, 3, 5], [0, 1, 3, 4]]
    assert [m.weights_.tolist() for m in models] == [
        [10, 20, 40, 50],
        [0, 20, 30, 50],
        [0, 10, 30, 40],
    ]


def test_invalid_arguments(data):
    X, y, model = np.zeros((4, 1)), [0, 1, 0, 1], DecisionTreeClassifier()
    with pytest.raises(ValueError, match="At least 2"):
        assign_folds(data, 1)
    with pytest.raises(ValueError, match="needs events"):
        train_kfold(model, X, y, [0, 0, 2, 2])
    with pytest.raises(ValueError, match="same length"):
        train_kfold(model, X, y, [0, 1])
    models = train_kfold(model, X, y, [0, 0, 1, 1])
    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_kfold(models, X, [0, 1, 2, 0])
