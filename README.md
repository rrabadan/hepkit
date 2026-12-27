# hepkit

Basic tools for High Energy Physics (HEP) analysis.

## Installation

Pin a version, since releases may change behaviour:

```bash
pip install "hepkit @ git+https://github.com/rrabadan/hepkit.git@v0.2.0"
```

`v0.2.0` assigns events to train and test sets differently from `v0.1.x`. Stay on `v0.1.1` to
reproduce existing trainings.

## Usage

The examples below run one after the other, using this toy dataset:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)


def toy_data(n, pt_scale):
    return pd.DataFrame(
        {
            "runNumber": 1,
            "eventNumber": np.arange(n),
            "candNumber": 0,
            "lep1_pt": rng.exponential(pt_scale, n),
            "lep2_pt": rng.exponential(pt_scale, n),
            "lep1_eta": rng.normal(3, 0.5, n),
        }
    )


sig_df, bkg_df = toy_data(2000, 60), toy_data(3000, 30)
```

### Variables (`hepkit.variables`)

Define a variable once and compute it from any dictionary-like data (DataFrames, dicts of arrays...).
`Var` extends `order.Variable`.

```python
from hepkit import Var

pt_sum = Var(
    name="lep_pt_sum",
    label=r"$\sum p_{T}$ [GeV]",
    input_branches=["lep1_pt", "lep2_pt"],
    expression=lambda pt1, pt2: pt1 + pt2,  # or the string "lep1_pt + lep2_pt"
    binning=(50, 0, 500),  # or a list of bin edges
)
eta = Var(name="lep1_eta", label=r"$\eta$", input_branches="lep1_eta", binning=(30, 1.5, 4.5))

array = pt_sum.compute_array(sig_df)
```

### Histograms (`hepkit.histograms`)

Create, fill and compare `hist` histograms directly from `Var` objects. Entries outside the range
are kept in the underflow and overflow bins.

```python
from hepkit.histograms import hist1d_from_var, multi_hist1d_comparison

variables = [pt_sum, eta]
sig_hists = {var.name: hist1d_from_var(var, sig_df) for var in variables}
bkg_hists = {var.name: hist1d_from_var(var, bkg_df) for var in variables}

fig, axes = multi_hist1d_comparison([sig_hists, bkg_hists], legends=["Signal", "Background"])
```

### Plotting and styles (`hepkit.plotting`)

Apply experiment-like styles, and create, save and close figures in one go.

```python
from hepkit.histograms import plot_hist1d
from hepkit.plotting import add_experiment_label, figure_context, set_lhcb_style

set_lhcb_style()

with figure_context("lep_pt_sum", folder="plots", prefix="v1_", format="pdf") as (fig, ax):
    plot_hist1d(ax, sig_hists["lep_pt_sum"])
    add_experiment_label(ax, "LHCb", location="upper right")
```

### Classification (`hepkit.classification`)

Prepare the training data and split it by event. The split depends only on the event IDs, so it
is reproducible, and all the candidates of an event end up in the same set.

```python
from hepkit.classification import prepare_training_data, split_train_test_by_unique_id

data = prepare_training_data(
    sig_df, bkg_df, variables, variables, id_columns=["runNumber", "eventNumber", "candNumber"]
)
train, test = split_train_test_by_unique_id(data, test_ratio=0.3)

X_train, y_train = train.drop(columns="label"), train["label"]
X_test, y_test = test.drop(columns="label"), test["label"]
```

Evaluate any classifier with the sklearn interface:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

from hepkit.classification import (
    calculate_hep_metrics,
    plot_correlations,
    plot_roc_auc,
    plot_train_test_response,
)

clf = HistGradientBoostingClassifier(max_iter=20).fit(X_train, y_train)
y_proba = clf.predict_proba(X_test)[:, 1]

# Efficiencies, AUC and S/sqrt(B)
metrics = calculate_hep_metrics(y_test, y_proba > 0.5, y_proba)

plot_roc_auc(y_test, y_proba, style="rejection")
plot_train_test_response(clf, X_train, y_train, X_test, y_test)  # Check for overtraining
plot_correlations(X_train)
```

## Development

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
uv sync --all-extras
uv run pre-commit install

uv run pytest
uv run ruff check .
uv run mypy src
```
