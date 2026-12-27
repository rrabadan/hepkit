"""hepkit - High Energy Physics Analysis basic toolkit"""

__version__ = "0.1.1"

from . import histograms, plotting, variables
from .variables import Var, arrays_from_vars, compute_single_var_array

__all__ = [
    "histograms",
    "plotting",
    "variables",
    "Var",
    "compute_single_var_array",
    "arrays_from_vars",
]
