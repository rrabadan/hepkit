import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ..variables import Var


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Select specific columns from a DataFrame."""

    def __init__(self, column_names: list[str]):
        """
        Initialize the ColumnSelector.

        Parameters:
        - column_names: List of column names to select
        """
        self.column_names = column_names

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ColumnSelector":  # noqa: N803
        """Fit the transformer (no-op for column selection)."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Select the specified columns from the DataFrame."""
        missing_cols = [col for col in self.column_names if col not in X.columns]
        if missing_cols:
            raise KeyError(f"Columns not found in DataFrame: {missing_cols}")
        return X[self.column_names].copy()


class VarInputTransformer(BaseEstimator, TransformerMixin):
    """
    A sklearn-compatible transformer for preparing input data using Var definitions.

    This transformer applies data transformations using provided Var definitions
    and handles categorical variables. Rows with NaN in any feature are dropped, and the
    index of the input is kept so that the remaining rows can be identified.

    Parameters
    ----------
    vars : list[Var]
        List of Var-like objects (with name, branch, expression attributes)
    cat_vars : list[str] | None, default None
        Categorical variable names to cast (as int or category)
    cat_as_int : bool, default True
        If True, cast categorical vars as int; else as "category"
    """

    def __init__(
        self,
        vars: list[Var],
        cat_vars: list[str] | None = None,
        cat_as_int: bool = True,
    ):
        self.vars = vars
        self.cat_vars = cat_vars
        self.cat_as_int = cat_as_int

    def fit(self, X, y=None):
        """Fit method (no-op, required by sklearn)."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform input dataframe using the Var definitions.

        Parameters
        ----------
        X : pd.DataFrame
            Input dataframe with raw features

        Returns
        -------
        pd.DataFrame
            Transformed dataframe with features only
        """
        result = pd.DataFrame({var.name: var.evaluate(X) for var in self.vars}, index=X.index)
        result = result.dropna()

        cat_dtype = int if self.cat_as_int else "category"
        cat_columns = [col for col in self.cat_vars or [] if col in result.columns]
        return result.astype(dict.fromkeys(cat_columns, cat_dtype))

    def get_feature_names_out(self, input_features=None):
        """Return the feature names of the transformed output (sklearn convention)."""
        # Return names of vars that were transformed
        return [v.name for v in self.vars]


def prepare_training_data(
    sig_df: pd.DataFrame,
    bkg_df: pd.DataFrame,
    sig_inputvars: list[Var],
    bkg_inputvars: list[Var],
    sig_weights: np.ndarray | None = None,
    bkg_weights: np.ndarray | None = None,
    id_columns: list[str] | None = None,
    cat_vars: list[str] | None = None,
    cat_as_int: bool = True,
) -> pd.DataFrame:
    """
    Prepare the data for training by transforming the input variables and adding necessary columns.

    Args:
        sig_df: DataFrame containing the signal data.
        bkg_df: DataFrame containing the background data.
        sig_inputvars: List of input variables for the signal data.
        bkg_inputvars: List of input variables for the background data.
        sig_weights: Weights for the signal data, one per row of sig_df.
        bkg_weights: Weights for the background data, one per row of bkg_df. Signal and
            background weights must be given together.
        id_columns: List of ID column names. If None, ID columns are not included in the output.
        cat_vars: List of categorical variable names.
        cat_as_int: If True, cast categorical vars as int; else as "category".

    Returns:
        DataFrame with features, labels, weights (if provided), and ID columns (if id_columns is not None).
    """
    if (sig_weights is None) != (bkg_weights is None):
        raise ValueError("Provide weights for both signal and background, or for neither")

    samples = []
    for sample, df, input_vars, weights, label in (
        ("signal", sig_df, sig_inputvars, sig_weights, 1),
        ("background", bkg_df, bkg_inputvars, bkg_weights, 0),
    ):
        missing = [col for col in id_columns or [] if col not in df.columns]
        if missing:
            raise KeyError(f"ID columns missing from {sample} data: {missing}")
        if weights is not None and len(weights) != len(df):
            raise ValueError(f"Got {len(weights)} {sample} weights for {len(df)} rows")

        # With a clean index, the index after dropping rows gives their original position
        df = df.reset_index(drop=True)
        transformer = VarInputTransformer(input_vars, cat_vars=cat_vars, cat_as_int=cat_as_int)
        transformed = transformer.fit_transform(df)
        kept = transformed.index

        for col in id_columns or []:
            transformed[col] = df.loc[kept, col]
        if weights is not None:
            transformed["weights"] = np.asarray(weights)[kept]
        transformed["label"] = label
        samples.append(transformed)

    return pd.concat(samples, ignore_index=True).dropna().reset_index(drop=True)
