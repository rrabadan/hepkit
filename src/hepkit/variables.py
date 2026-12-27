from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import order as od
import pandas as pd


class Var(od.Variable):
    """Extended Variable class with name, description, label and input branches information.

    Args:
        name: Variable name
        description: Optional description of the variable
        label: Optional Human-readable label for plotting
        input_branches: Optional Single branch name or list of input branch names
        expression: Optional transformation of the input data. Either a function taking the input
            branches as arguments, in order, or a string such as "sqrt(px**2 + py**2)" written in
            terms of the input branches.
        **kwargs: Additional arguments passed to od.Variable
    """

    def __init__(
        self,
        name: str,
        description: str | None = None,
        label: str | None = None,
        input_branches: str | Sequence[str] | None = None,
        expression: Callable[..., Any] | str | None = None,
        **kwargs,
    ):
        super().__init__(name, expression=expression, **kwargs)

        self._description = description or name
        self._label = label or name
        self._input_branches: list[str] = []
        if input_branches:
            self.input_branches = input_branches

    @property
    def description(self) -> str:
        """Get the description of the variable."""
        return self._description

    @property
    def label(self) -> str:
        """Get the human-readable label for the variable."""
        return self._label

    @property
    def input_branches(self) -> list[str]:
        """Get list of input branch names needed for this variable."""
        if not self.has_input_branches:
            raise ValueError(f"Variable '{self.name}' has no input branches defined.")
        return self._input_branches.copy()  # Return copy to prevent external modification

    @input_branches.setter
    def input_branches(self, branches: Sequence[str] | str) -> None:
        """Set the input branches for this variable."""
        if not branches:
            raise ValueError("At least one branch name must be provided.")
        if isinstance(branches, str):
            self._input_branches = [branches]
        elif isinstance(branches, list | tuple):
            self._input_branches = list(branches)  # The order matches the expression arguments
        else:
            raise TypeError("input_branches must be string, list or tuple")

    @property
    def has_input_branches(self) -> bool:
        """Check if this variable has any input branches defined."""
        return bool(self._input_branches)

    @property
    def is_computed(self) -> bool:
        """Check if this variable requires computation."""
        return self._expression is not None and self._expression not in self._input_branches

    def validate_branches(self, available_branches: list[str]) -> bool:
        """Check if all required branches are available."""
        return all(branch in available_branches for branch in self.input_branches)

    def get_branches(self) -> list[str]:
        """Alias for get_input_branches() for consistency."""
        return self.input_branches

    def __repr__(self) -> str:
        """String representation of the variable."""
        # branches_str = ", ".join(self.branch)
        return (
            f"Var(name='{self.name}', description='{self.description}'"
            + f", x_min='{self.x_min}', x_max='{self.x_max}', is_computed='{self.is_computed}')"
        )

    @classmethod
    def simple(cls, name: str, description: str | None = None, label: str | None = None) -> "Var":
        """Create a simple variable with minimal configuration."""
        return cls(
            name=name,
            description=description or name,
            label=label or name.replace("_", " ").title(),
        )

    def evaluate(self, data: Any) -> Any:
        """
        Evaluate the variable, keeping the array type of the data (e.g. a pandas Series).

        Args:
            data: Dictionary-like object containing branch data

        Raises:
            ValueError: If required branches are missing or no branches defined
            RuntimeError: If the expression fails
        """
        self.validate_branches_exist(data)

        # Convert plain sequences so that expressions act on their elements
        branches = {
            b: np.asarray(data[b]) if isinstance(data[b], list | tuple) else data[b]
            for b in self.input_branches
        }

        if not self.is_computed:
            return branches[self._expression or self._input_branches[0]]

        try:
            if isinstance(self._expression, str):
                return pd.eval(self._expression, local_dict=branches, global_dict={})
            return self._expression(*(branches[b] for b in self._input_branches))
        except Exception as e:
            raise RuntimeError(f"Error computing variable '{self.name}': {e}") from e

    def compute_array(self, data: Any) -> np.ndarray:
        """
        Compute this variable's data array, with or without transformation.

        Args:
            data: Dictionary-like object containing branch data

        Returns:
            Data array for the variable

        Raises:
            ValueError: If required branches are missing or no branches defined
            RuntimeError: If transformation fails
        """
        array = np.asarray(self.evaluate(data))

        # Convert to int if variable is discrete
        if self.x_discrete:
            array = array.astype(int)

        return array

    def validate_branches_exist(self, data: Any) -> None:
        """
        Validate that all required branches exist in the data.

        Args:
            data: Dictionary-like object containing branch data

        Raises:
            ValueError: If required branches are missing
        """
        if not self.has_input_branches:
            return  # Nothing to validate

        # Handle both dict-like objects and pandas DataFrames
        if hasattr(data, "columns"):
            # For pandas DataFrame, check columns
            missing_branches = [b for b in self.input_branches if b not in data.columns]
        else:
            # For dict-like objects
            missing_branches = [b for b in self.input_branches if b not in data]
        if missing_branches:
            raise ValueError(f"Missing branches for variable '{self.name}': {missing_branches}")


def compute_single_var_array(var: Var, data: Any) -> np.ndarray:
    """
    Compute a single variable's data array (convenience function).

    Args:
        var: Variable object
        data: Dictionary-like object containing branch data

    Returns:
        Data array for the variable
    """
    return var.compute_array(data)


def arrays_from_vars(
    variables: list[Var],
    data: Any,
) -> list[np.ndarray]:
    """Extract and transform data arrays from variables."""
    return [var.compute_array(data) for var in variables]


def get_all_var_input_branches(variables: list[Var]) -> list[str]:
    """Get all unique branch names needed for a list of variables.

    Args:
        variables: List of Var instances

    Returns:
        List of unique branch names, in order of first appearance
    """
    return list(dict.fromkeys(branch for var in variables for branch in var.input_branches))
