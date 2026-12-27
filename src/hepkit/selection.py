"""Named cuts that can be combined, applied and summarised in a cutflow."""

import ast
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .variables import Var


class Cut:
    """
    A named selection requirement.

    Cuts are combined with `&`, `|` and `~`.

    Args:
        name: Name of the cut
        expression: Either a string such as "pt > 500 and abs(eta) < 2.5", or a function taking
            the input branches as arguments, in order. It must give one boolean per row.
        input_branches: Branches needed by the expression. For strings they are found
            automatically.

    Example:
        >>> fiducial = Cut("pt", "pt > 500") & Cut("eta", "2 < eta < 5")
        >>> selected = df[fiducial.mask(df)]
    """

    def __init__(
        self,
        name: str,
        expression: str | Callable[..., Any],
        input_branches: str | Sequence[str] | None = None,
    ):
        if input_branches is None:
            if not isinstance(expression, str):
                raise ValueError(f"Cut '{name}': a function needs its input_branches")
            input_branches = _names_in_expression(expression)
        if not input_branches:
            raise ValueError(f"Cut '{name}' does not use any branch")

        self.name = name
        self._var = Var(name, input_branches=input_branches, expression=expression)
        self._operator: Callable[..., np.ndarray] | None = None
        self._operands: tuple[Cut, ...] = ()

    @classmethod
    def _combine(cls, name: str, operator: Callable[..., np.ndarray], *operands: "Cut") -> "Cut":
        cut = cls.__new__(cls)
        cut.name = name
        cut._operator = operator
        cut._operands = operands
        return cut

    @property
    def input_branches(self) -> list[str]:
        """Branches needed to evaluate the cut."""
        if self._operator is None:
            return list(dict.fromkeys(self._var.input_branches))
        return list(dict.fromkeys(b for cut in self._operands for b in cut.input_branches))

    def mask(self, data: Any) -> np.ndarray:
        """
        Get a boolean array telling which rows of the data pass the cut.

        Args:
            data: Dictionary-like object containing branch data
        """
        if self._operator is not None:
            return self._operator(*(cut.mask(data) for cut in self._operands))

        mask = np.asarray(self._var.evaluate(data))
        if mask.dtype != bool:
            raise TypeError(f"Cut '{self.name}' gives {mask.dtype} values instead of booleans")
        return mask

    def __and__(self, other: "Cut") -> "Cut":
        return self._combine(f"({self.name} & {other.name})", np.logical_and, self, other)

    def __or__(self, other: "Cut") -> "Cut":
        return self._combine(f"({self.name} | {other.name})", np.logical_or, self, other)

    def __invert__(self) -> "Cut":
        return self._combine(f"~{self.name}", np.logical_not, self)

    def __bool__(self) -> bool:
        raise TypeError("Combine cuts with '&', '|' and '~' instead of 'and', 'or' and 'not'")

    def __repr__(self) -> str:
        return f"Cut(name='{self.name}', input_branches={self.input_branches})"


def _names_in_expression(expression: str) -> list[str]:
    """Find the variables used in an expression, in order of appearance."""
    tree = ast.parse(expression.strip(), mode="eval")
    functions = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    names = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in functions]
    names.sort(key=lambda node: (node.lineno, node.col_offset))
    return list(dict.fromkeys(node.id for node in names))


def apply_cuts(data: pd.DataFrame, cuts: Cut | Sequence[Cut]) -> pd.DataFrame:
    """Select the rows passing all the cuts, keeping their index."""
    mask = np.ones(len(data), dtype=bool)
    for cut in [cuts] if isinstance(cuts, Cut) else cuts:
        mask &= cut.mask(data)
    return data[mask]


def cutflow(data: Any, cuts: Sequence[Cut], weight: str | np.ndarray | None = None) -> pd.DataFrame:
    """
    Apply cuts one after the other and count what is left after each of them.

    Args:
        data: Dictionary-like object containing branch data
        cuts: Cuts in the order to apply them
        weight: Optional weights (branch name or array)

    Returns:
        DataFrame indexed by cut name, starting with "all", with columns:
            - entries: Number of rows left
            - yield: Sum of weights left (only if weights are given)
            - efficiency: Fraction left with respect to the previous cut
            - total_efficiency: Fraction left with respect to the start
        The efficiencies are weighted if weights are given.
    """
    if not cuts:
        raise ValueError("At least one cut is needed")

    masks = [cut.mask(data) for cut in cuts]
    passed = np.ones((len(cuts) + 1, len(masks[0])), dtype=bool)
    passed[1:] = np.logical_and.accumulate(masks)

    table = pd.DataFrame(
        {"entries": passed.sum(axis=1)},
        index=pd.Index(["all", *(c.name for c in cuts)], name="cut"),
    )
    left = table["entries"]
    if weight is not None:
        weights = np.asarray(data[weight] if isinstance(weight, str) else weight)
        table["yield"] = left = passed @ weights

    left = pd.Series(left, index=table.index, dtype=float)
    table["efficiency"] = (left / left.shift()).fillna({"all": 1.0})
    table["total_efficiency"] = left / left.iloc[0]
    return table
