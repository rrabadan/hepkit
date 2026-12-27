import numpy as np
import pandas as pd
import pytest

from hepkit.selection import Cut, apply_cuts, cutflow


@pytest.fixture
def data():
    return pd.DataFrame(
        {"pt": [1.0, 5.0, 10.0, 20.0], "eta": [1.0, -3.0, 3.0, 2.5], "w": [1.0, 2.0, 3.0, 4.0]},
        index=[4, 5, 6, 7],
    )


PT = Cut("pt", "pt > 4")
ETA = Cut("eta", "2 < abs(eta) < 3")


def test_string_cut(data):
    assert ETA.input_branches == ["eta"]
    assert ETA.mask(data).tolist() == [False, False, False, True]
    assert Cut("both", "pt > 4 and eta > 0").input_branches == ["pt", "eta"]
    assert Cut("both", "pt > 4 & eta > 0").mask(data).tolist() == [False, False, True, True]


def test_function_cut(data):
    cut = Cut("ratio", lambda pt, eta: pt / eta > 5, ["pt", "eta"])
    assert cut.mask(data).tolist() == [False, False, False, True]
    with pytest.raises(ValueError, match="input_branches"):
        Cut("ratio", lambda pt: pt > 1)


def test_combined_cuts(data):
    assert (PT & ~ETA).mask(data).tolist() == [False, True, True, False]
    assert (~PT | ETA).mask(data).tolist() == [True, False, False, True]
    assert (PT & ETA & PT).input_branches == ["pt", "eta"]
    assert (PT & ~ETA).name == "(pt & ~eta)"


def test_python_operators_raise(data):
    """`a and b` would silently ignore a cut."""
    with pytest.raises(TypeError, match="Combine cuts with"):
        _ = PT and ETA


def test_non_boolean_cut_raises(data):
    with pytest.raises(TypeError, match="instead of booleans"):
        Cut("pt", "pt * 2").mask(data)


def test_apply_cuts(data):
    assert list(apply_cuts(data, [PT, ETA]).index) == [7]
    assert list(apply_cuts(data, PT).index) == [5, 6, 7]
    assert len(apply_cuts(data, [])) == 4


def test_cutflow(data):
    table = cutflow(data, [PT, ETA])
    assert list(table.index) == ["all", "pt", "eta"]
    assert table["entries"].tolist() == [4, 3, 1]
    np.testing.assert_allclose(table["efficiency"], [1, 3 / 4, 1 / 3])
    np.testing.assert_allclose(table["total_efficiency"], [1, 3 / 4, 1 / 4])


@pytest.mark.parametrize("by_name", [True, False])
def test_weighted_cutflow(data, by_name):
    table = cutflow(data, [PT, ETA], weight="w" if by_name else data["w"].to_numpy())
    assert table["entries"].tolist() == [4, 3, 1]
    assert table["yield"].tolist() == [10, 9, 4]
    np.testing.assert_allclose(table["efficiency"], [1, 9 / 10, 4 / 9])
