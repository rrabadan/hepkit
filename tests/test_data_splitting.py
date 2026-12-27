import numpy as np
import pandas as pd
import pytest

from hepkit.classification.data_splitting import split_train_test_by_unique_id, uniform_from_ids

EVENT = ["runNumber", "eventNumber"]
REFERENCE = [0.7971885863471394, 0.4227425778258087, 0.5293465309388272]


def make_data(run, event, n_cands=1):
    events = pd.DataFrame({"runNumber": run, "eventNumber": event})
    data = pd.concat([events.assign(candNumber=i) for i in range(n_cands)], ignore_index=True)
    return data.assign(feature=np.arange(len(data), dtype=float))


@pytest.fixture
def data():
    """Collision-like IDs with three candidates per event."""
    rng = np.random.default_rng(42)
    return make_data(rng.integers(2e5, 3e5, 10_000), rng.integers(1, 5e9, 10_000), n_cands=3)


@pytest.mark.parametrize("test_ratio", [0.1, 0.3, 0.5])
@pytest.mark.parametrize(
    "run, event",
    [
        (1, np.arange(20_000)),  # simulation: single run, sequential events
        (np.arange(20_000), 1),
        (np.repeat(np.arange(200), 100), np.tile(np.arange(100), 200)),
        (300_000, np.arange(20_000) * 1024 + 2**40),
    ],
)
def test_fraction_matches_ratio(run, event, test_ratio):
    _, test = split_train_test_by_unique_id(make_data(run, event), test_ratio)
    assert len(test) / 20_000 == pytest.approx(test_ratio, abs=0.02)


def test_extreme_ratios(data):
    train, test = split_train_test_by_unique_id(data, 0.0)
    assert (len(train), len(test)) == (len(data), 0)
    train, test = split_train_test_by_unique_id(data, 1.0)
    assert (len(train), len(test)) == (0, len(data))


def test_uniform_distribution(data):
    values = uniform_from_ids(data.drop_duplicates(EVENT), EVENT)
    counts, _ = np.histogram(values, bins=10, range=(0, 1))
    assert counts.sum() == len(values)
    assert np.all(np.abs(counts - counts.mean()) < 5 * np.sqrt(counts.mean()))


def test_candidates_stay_together(data):
    _, _, train_ids, test_ids = split_train_test_by_unique_id(data, 0.3, return_ids=True)
    assert len(train_ids) + len(test_ids) == len(data)
    assert train_ids[EVENT].merge(test_ids[EVENT]).empty


def test_id_columns_are_not_features(data):
    train, test, train_ids, test_ids = split_train_test_by_unique_id(data, 0.3, return_ids=True)
    assert list(train.columns) == list(test.columns) == ["feature"]
    assert list(train_ids.columns) == list(test_ids.columns) == [*EVENT, "candNumber"]
    # Features and IDs remain aligned
    restored = data.set_index("feature").loc[test["feature"], "eventNumber"]
    np.testing.assert_array_equal(restored, test_ids["eventNumber"])


def test_split_does_not_depend_on_other_rows(data):
    _, test = split_train_test_by_unique_id(data, 0.3)
    subset = data.sample(frac=0.5, random_state=1)
    _, subset_test = split_train_test_by_unique_id(subset, 0.3)
    assert set(subset_test["feature"]) == set(test["feature"]) & set(subset["feature"])


def test_split_does_not_depend_on_dtype(data):
    expected = uniform_from_ids(data, EVENT)
    for dtype in ("uint64", "float64", "Int64"):
        np.testing.assert_array_equal(uniform_from_ids(data.astype(dtype), EVENT), expected)


def test_split_is_stable_between_versions():
    """Changing these numbers changes every existing split: only do it in a breaking release."""
    ids = pd.DataFrame({"runNumber": [1, 1, 300_000], "eventNumber": [1, 2, 4_000_000_000]})
    np.testing.assert_allclose(uniform_from_ids(ids, EVENT), REFERENCE, rtol=1e-12)


def test_seed_changes_split(data):
    first, second = uniform_from_ids(data, EVENT), uniform_from_ids(data, EVENT, seed=1)
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.05


def test_single_and_string_ids():
    data = pd.DataFrame({"id": [f"event_{i}" for i in range(20_000)], "x": 1.0})
    _, test = split_train_test_by_unique_id(data, 0.3, "id")
    assert len(test) / len(data) == pytest.approx(0.3, abs=0.02)


def test_invalid_input(data):
    with pytest.raises(ValueError, match="test_ratio"):
        split_train_test_by_unique_id(data, 1.5)
    with pytest.raises(KeyError, match="nope"):
        split_train_test_by_unique_id(data, 0.3, ["nope"])
    with pytest.raises(ValueError, match="At least one"):
        split_train_test_by_unique_id(data, 0.3, [])
    with pytest.raises(ValueError, match="missing values"):
        split_train_test_by_unique_id(data.assign(runNumber=np.nan), 0.3)
    with pytest.raises(ValueError, match="non-integer"):
        split_train_test_by_unique_id(data.assign(runNumber=0.5), 0.3)
