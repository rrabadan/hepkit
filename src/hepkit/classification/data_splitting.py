"""Deterministic train/test splitting based on event identifiers."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _mix64(values: np.ndarray) -> np.ndarray:
    """Scramble 64-bit integers so every input bit affects every output bit (splitmix64)."""
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _column_to_uint64(column: pd.Series) -> np.ndarray:
    """Represent an ID column as 64-bit integers, independently of how it is stored."""
    if column.isna().any():
        raise ValueError(f"ID column '{column.name}' contains missing values")

    if pd.api.types.is_float_dtype(column):
        # IDs are often stored as floating point: 5.0 must hash like 5
        as_int = column.to_numpy(dtype=np.float64).astype(np.int64)
        if not np.array_equal(as_int, column.to_numpy(dtype=np.float64)):
            raise ValueError(f"ID column '{column.name}' contains non-integer values")
        return as_int.astype(np.uint64)

    if pd.api.types.is_unsigned_integer_dtype(column):
        return column.to_numpy(dtype=np.uint64)
    if pd.api.types.is_integer_dtype(column) or pd.api.types.is_bool_dtype(column):
        return column.to_numpy(dtype=np.int64).astype(np.uint64)

    return pd.util.hash_array(column.astype(str).to_numpy(dtype=object))


def uniform_from_ids(
    data: pd.DataFrame, id_columns: Sequence[str] | str, seed: int = 0
) -> np.ndarray:
    """
    Map each combination of IDs to a reproducible number uniformly distributed in [0, 1).

    Rows with the same IDs always get the same number, whatever else is in the DataFrame.

    Args:
        data: DataFrame containing the ID columns
        id_columns: Column name(s) identifying an event
        seed: Change it to get a different, statistically independent assignment

    Returns:
        Array with one number per row

    Raises:
        KeyError: If ID columns are missing
        ValueError: If no ID columns are given, or they contain missing or fractional values
    """
    id_columns = [id_columns] if isinstance(id_columns, str) else list(id_columns)
    if not id_columns:
        raise ValueError("At least one ID column is required")
    missing = [col for col in id_columns if col not in data.columns]
    if missing:
        raise KeyError(f"Columns not found in DataFrame: {missing}")

    hashes = _mix64(np.full(len(data), seed, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15))
    for col in id_columns:
        hashes = _mix64(hashes * np.uint64(0x9E3779B97F4A7C15) + _column_to_uint64(data[col]))

    # The top 53 bits fit exactly in a float64
    return (hashes >> np.uint64(11)) * 2.0**-53


def split_train_test_by_unique_id(
    data: pd.DataFrame,
    test_ratio: float,
    id_columns: Sequence[str] | str = ("runNumber", "eventNumber"),
    candidate_column: str | None = "candNumber",
    return_ids: bool = False,
    seed: int = 0,
) -> (
    tuple[pd.DataFrame, pd.DataFrame]
    | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
):
    """
    Split a dataset into train and test sets using event identifiers.

    The assignment of a row depends only on its `id_columns` and the seed, so it does not
    change when rows are added, removed or reordered. All candidates of an event end up in
    the same set, unless the candidate column is explicitly listed in `id_columns`.

    Args:
        data: DataFrame containing features and ID columns
        test_ratio: Expected fraction of events in the test set, between 0 and 1
        id_columns: Column name(s) identifying an event
        candidate_column: Column numbering the candidates within an event. If present in the
            data it is treated as an ID, not as a feature, but does not affect the split.
        return_ids: If True, also return the train and test IDs
        seed: Change it to get a different, statistically independent split

    Returns:
        (train, test) or (train, test, train_ids, test_ids). The ID columns are removed from
        train and test.
    """
    if not 0.0 <= test_ratio <= 1.0:
        raise ValueError("test_ratio must be between 0.0 and 1.0")

    test_mask = uniform_from_ids(data, id_columns, seed) < test_ratio

    all_ids = [id_columns] if isinstance(id_columns, str) else list(id_columns)
    if candidate_column is not None and candidate_column not in all_ids:
        if candidate_column in data.columns:
            all_ids.append(candidate_column)

    features, ids = data.drop(columns=all_ids), data[all_ids]
    split = tuple(
        frame[mask].reset_index(drop=True)
        for frame in ((features, ids) if return_ids else (features,))
        for mask in (~test_mask, test_mask)
    )
    return split
