import numpy as np
import pandas as pd
import pytest

from hepkit import Var
from hepkit.selection import Cut

uproot = pytest.importorskip("uproot")

from hepkit.io import load_root, save_root  # noqa: E402


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "pt": np.arange(10.0),
            "eta": np.linspace(2, 5, 10),
            "eventNumber": np.arange(10, dtype=np.uint64) + 2**60,
            "unused": 0.0,
        }
    )


@pytest.fixture
def path(data, tmp_path):
    save_root(data, tmp_path / "a.root", "Tuple/DecayTree")
    return tmp_path / "a.root"


def test_round_trip(data, path):
    loaded = load_root(path, "Tuple/DecayTree", branches=list(data.columns))
    pd.testing.assert_frame_equal(loaded, data)


@pytest.mark.parametrize("step_size", ["100 MB", 3])
def test_loads_only_needed_branches(data, path, step_size):
    variables = [Var("pt2", input_branches="pt", expression=lambda pt: pt**2)]
    loaded = load_root(
        path,
        "Tuple/DecayTree",
        variables,
        cuts=[Cut("eta", "eta > 3"), Cut("pt", "pt < 8")],
        branches=["eventNumber"],
        step_size=step_size,
    )
    expected = data.query("eta > 3 and pt < 8")[["eventNumber", "pt", "eta"]]
    pd.testing.assert_frame_equal(loaded, expected.reset_index(drop=True))


def test_several_files(data, path, tmp_path):
    save_root(data, tmp_path / "b.root", "Tuple/DecayTree")
    for files in (tmp_path / "*.root", [path, tmp_path / "b.root"]):
        loaded = load_root(files, "Tuple/DecayTree", branches=["pt"])
        assert loaded["pt"].tolist() == [*range(10), *range(10)]


def test_nothing_selected_keeps_types(data, path):
    loaded = load_root(
        path, "Tuple/DecayTree", cuts=Cut("pt", "pt > 100"), branches=["eventNumber"]
    )
    assert len(loaded) == 0
    assert loaded.dtypes.to_dict() == {"eventNumber": np.uint64, "pt": np.float64}


def test_errors(path, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_root(tmp_path / "nope*.root", "T", branches=["pt"])
    with pytest.raises(KeyError, match="nope"):
        load_root(path, "Tuple/DecayTree", branches=["pt", "nope"])
    with pytest.raises(ValueError, match="No branches"):
        load_root(path, "Tuple/DecayTree")


def test_nested_branches_raise(tmp_path):
    import awkward as ak

    with uproot.recreate(tmp_path / "n.root") as file:
        file.mktree("T", {"jets": "var * float64", "cov": np.dtype((np.float64, (3,)))})
        file["T"].extend({"jets": ak.Array([[1.0, 2.0], []]), "cov": np.ones((2, 3))})
    for branch in ("jets", "cov"):
        with pytest.raises(ValueError, match="several values per entry"):
            load_root(tmp_path / "n.root", "T", branches=[branch])


def test_save_does_not_overwrite(data, path):
    with pytest.raises(FileExistsError):
        save_root(data, path)
    save_root(data.head(2), path, "New", overwrite=True)
    assert len(load_root(path, "New", branches=["pt"])) == 2
