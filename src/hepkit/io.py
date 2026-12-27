"""Reading and writing of ROOT trees. Needs uproot: install hepkit with the "root" extra."""

from collections.abc import Sequence
from glob import glob, has_magic
from pathlib import Path

import numpy as np
import pandas as pd

from .selection import Cut, apply_cuts
from .variables import Var, get_all_var_input_branches

try:
    import uproot  # type: ignore[import-untyped]
except ImportError as e:
    raise ImportError('hepkit.io needs uproot. Install it with: pip install "hepkit[root]"') from e


def load_root(
    files: str | Path | Sequence[str | Path],
    tree: str,
    variables: Sequence[Var] = (),
    cuts: Cut | Sequence[Cut] = (),
    branches: Sequence[str] = (),
    step_size: str | int = "100 MB",
) -> pd.DataFrame:
    """
    Load the branches needed by variables and cuts from ROOT files.

    The files are read in chunks and the cuts applied to each of them, so only the selected rows
    need to fit in memory.

    Args:
        files: File path(s) or URL(s). Local paths may contain wildcards.
        tree: Name of the tree, including its directory (e.g. "DecayTree" or "Tuple/DecayTree")
        variables: Variables whose input branches are loaded. The variables themselves are not
            computed.
        cuts: Cut(s) that all rows must pass. Their input branches are loaded too.
        branches: Additional branches to load, e.g. event identifiers and weights
        step_size: Size of the chunks, as a number of entries or an amount of memory

    Returns:
        DataFrame with one column per branch and one row per selected entry

    Raises:
        FileNotFoundError: If a path matches no files
        KeyError: If a file does not have the tree or some branch
        ValueError: If no branches are requested, or some have several values per entry
    """
    cuts = [cuts] if isinstance(cuts, Cut) else list(cuts)
    names = [*branches, *get_all_var_input_branches(list(variables))]
    names = list(dict.fromkeys([*names, *(b for cut in cuts for b in cut.input_branches)]))
    if not names:
        raise ValueError("No branches requested: provide variables, cuts or branches")

    chunks = []
    for path in _expand_paths(files):
        with uproot.open(path) as file:
            source = file[tree]
            missing = [name for name in names if name not in source.keys()]
            if missing:
                raise KeyError(f"Branches not found in {path}:{tree}: {missing}")

            # An empty tree has no chunks, but still defines the type of the columns
            arrays = source.arrays(filter_name=_exactly(names), entry_stop=0, library="np")
            chunks.append(_to_dataframe(arrays, names))
            for arrays in source.iterate(
                filter_name=_exactly(names), step_size=step_size, library="np"
            ):
                chunks.append(apply_cuts(_to_dataframe(arrays, names), cuts))

    filled = [chunk for chunk in chunks if len(chunk)]
    return pd.concat(filled or chunks[:1], ignore_index=True)


def save_root(
    data: pd.DataFrame, path: str | Path, tree: str = "DecayTree", overwrite: bool = False
) -> None:
    """
    Save a DataFrame of numbers as a tree in a new ROOT file, without its index.

    Args:
        data: Data to save, with one branch per column
        path: Output file. Its folder is created if needed.
        tree: Name of the tree
        overwrite: Replace the file if it exists, including anything else in it

    Raises:
        FileExistsError: If the file exists and overwrite is False
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use overwrite=True to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {str(name): data[name].to_numpy() for name in data.columns}
    with uproot.recreate(path) as file:
        file.mktree(tree, {name: array.dtype for name, array in arrays.items()})
        file[tree].extend(arrays)


def _expand_paths(files: str | Path | Sequence[str | Path]) -> list[str]:
    paths: list[str] = []
    for item in [files] if isinstance(files, str | Path) else files:
        path = str(item)
        if "://" in path:
            paths.append(path)
            continue
        matches = sorted(glob(path)) if has_magic(path) else [path]
        if not matches or not Path(matches[0]).exists():
            raise FileNotFoundError(f"No files found: {path}")
        paths += matches
    if not paths:
        raise ValueError("No files given")
    return paths


def _exactly(names: Sequence[str]):
    """Filter selecting branches by their exact name, without interpreting it as a pattern."""
    return set(names).__contains__


def _to_dataframe(arrays: dict[str, np.ndarray], names: Sequence[str]) -> pd.DataFrame:
    nested = [
        name
        for name in names
        if arrays[name].ndim > 1
        or (arrays[name].dtype == object and any(np.ndim(x) for x in arrays[name][:1]))
    ]
    if nested:
        raise ValueError(f"Branches with several values per entry are not supported: {nested}")
    return pd.DataFrame({name: arrays[name] for name in names})
