# hepkit

Basic tools for High Energy Physics (HEP) analysis.

## Installation

Pin a version, since releases may change behaviour:

```bash
pip install "hepkit @ git+https://github.com/rrabadan/hepkit.git@v0.3.0"
```

Use `"hepkit[root] @ git+..."` to read and write ROOT files, which needs `uproot`.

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

### Cuts (`hepkit.selection`)

Name the cuts, combine them with `&`, `|` and `~`, and see what each of them removes.

```python
from hepkit import Cut, apply_cuts, cutflow

cuts = [
    Cut("pt", "lep1_pt > 5 and lep2_pt > 5"),
    Cut("eta", "2 < lep1_eta < 4.5") & ~Cut("overlap", "2.9 < lep1_eta < 2.95"),
]

print(cutflow(sig_df, cuts))
sig_df, bkg_df = apply_cuts(sig_df, cuts), apply_cuts(bkg_df, cuts)
```

### ROOT files (`hepkit.io`)

Load only the branches needed by the variables and cuts. The files are read in chunks, so only the
selected entries need to fit in memory.

```python
from hepkit.io import load_root, save_root

save_root(bkg_df, "ntuples/background.root", tree="DecayTree")

loaded = load_root(
    "ntuples/*.root", "DecayTree", variables=[pt_sum, eta], cuts=cuts, branches=["eventNumber"]
)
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

Add a panel with the ratio or pull of each histogram to the first one:

```python
fig, axes = multi_hist1d_comparison(
    [sig_hists, bkg_hists], legends=["Signal", "Background"], panel="ratio"
)
```

Or make a data/MC plot, comparing data with stacked samples:

```python
from hepkit.histograms import plot_stack_comparison

data_hist = hist1d_from_var(eta, pd.concat([sig_df, bkg_df]))
samples = {"Background": bkg_hists["lep1_eta"], "Signal": sig_hists["lep1_eta"]}

fig, axes = plot_stack_comparison(data_hist, samples, panel="ratio", panel_ylabel="Data / MC")
```

### Reweighting (`hepkit.reweighting`)

Correct a simulated sample so that it reproduces the distributions of data. The weights are derived
in N-dimensional bins of the variables, and can be applied to other samples.

```python
from hepkit.reweighting import HistReweighter, effective_sample_size

pt = Var(name="lep1_pt", input_branches="lep1_pt", binning=[5, 20, 40, 70, 120, 200])
control_data = apply_cuts(toy_data(5000, 50), cuts)  # Same selection as the simulation

reweighter = HistReweighter(pt).fit(sig_df, control_data)
weights = reweighter.predict_weights(sig_df)

print(effective_sample_size(weights), "effective events out of", len(sig_df))
```

Use `sample_weight` and `target_weight` for weighted samples, such as data with sWeights.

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

Find the best cut on the score, given the yields expected before the cut:

```python
from hepkit.classification import best_threshold, plot_threshold_scan, scan_threshold

scan = scan_threshold(y_test, y_proba, n_signal=200, n_background=5000)
cut = best_threshold(scan, "punzi")["threshold"]
plot_threshold_scan(scan, "punzi")
```

Or use k-folding to score every event with a model that was not trained on it:

```python
from hepkit.classification import assign_folds, predict_kfold, train_kfold

ids = ["runNumber", "eventNumber", "candNumber"]
X, y = data.drop(columns=[*ids, "label"]), data["label"]

folds = assign_folds(data, n_folds=5)
models = train_kfold(HistGradientBoostingClassifier(max_iter=20), X, y, folds)
scores = predict_kfold(models, X, folds)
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
