# Spectral neuron component

A spectral neuron is a nonlinear model for regression and binary classification
with a scikit-learn interface. It combines learned symmetric matrices using the
input features as weights and returns one eigenvalue.

$$
\boldsymbol A(\boldsymbol x) = \boldsymbol A_0 + \sum_{i=1}^{n} x_i \boldsymbol A_i,
\qquad f(\boldsymbol x) = \lambda_k(\boldsymbol A(\boldsymbol x)).
$$

The matrix dimension controls model capacity. A dimension of one gives an
affine model. Larger matrices allow nonlinear predictions while retaining a
sensitivity bound for each feature.

Uses NumPy, SciPy, and scikit-learn. Requires Python 3.12 or newer.

## Quick start

From a checkout of this repository, install the dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Run this Python example in the project's environment (`uv run python`). It fits
a sine function from sampled input-output pairs:

```python
import numpy as np
from spectral_neuron import SpectralNeuron

rng = np.random.default_rng(7)
X = rng.uniform(-1, 1, size=(256, 1))
y = np.sin(3 * X[:, 0])

neuron = SpectralNeuron(random_state=7).fit(X, y)
print(neuron.predict([[0.2], [0.6]]))
```

![The true sine function and the fitted spectral neuron](docs/images/sine.png)

## Learn with the demos

- [Sine](demos/sine.py): fit a function and compare it with the true curve.
- [Spirals](demos/spirals.py): classify two spirals and plot the decision boundary.
- [California housing](demos/california_housing.py): compare with linear
  regression using test R², RMSE, and residual histograms.
- [Breast cancer](demos/breast_cancer.py): select features with spectral-norm
  regularization, refit without the penalty, and compare held-out classification.
- [Titanic](demos/titanic.py): standardize numerical features, one-hot encode
  categorical features, and select whole columns using matrix norms and diameters.

These scripts use `# %%` cells, so you can run them cell by cell or as ordinary
Python. For example:

```bash
uv run --group demos python demos/sine.py
```

Replace `sine.py` with another demo name to run it. The housing and Titanic demos
download and cache their datasets on the first run.

## API at a glance

Choose the task with `loss`:

| `loss` | Task | `predict(X)` returns |
| --- | --- | --- |
| `"squared_error"` (default) | Least-squares regression | Predicted values |
| `"absolute_error"` | Absolute-error regression | Predicted values |
| `"log_loss"` | Binary classification | Class labels |

For classification, `predict_proba(X)` returns probabilities and
`decision_function(X)` returns logits. `transform(X)` always returns the raw
eigenvalue as a single feature column, including for classification.

After fitting, `neuron.feature_strengths_` gives one sensitivity bound per input
feature for the raw eigenvalue output; see [feature strengths](docs/explanation.md#feature-strengths).

Fitting uses spectral Gauss–Newton with rank-one relaxation (SGN-R1).
The same solver fits an affine baseline and refines random perturbations of
that baseline. It scores trials with the exact loss and regularizer. Inputs
and regression targets are scaled internally. Predictions and feature
strengths use the original units. The dense quadratic solve is best suited
to moderate parameter counts.

`alpha=0` is unregularized. A positive `alpha` penalizes the sum of feature
matrix operator norms in standardized coordinates and can set entire feature
matrices to zero. For example, use `SpectralNeuron(alpha=0.01)`.

Use `onehot_groups` to select categorical columns as whole groups:

```python
neuron = SpectralNeuron(alpha=0.01, onehot_groups=[[1, 2, 3], [5, 6]])
neuron.fit(X, y)  # X has at least six columns.
```

Indices run from 1 through the number of input features; 0 is the bias. Groups
must contain at least two distinct indices and cannot overlap. Each group is
penalized by its diameter: the largest operator norm of a difference between
any two of its matrices. The first listed matrix is fixed to zero, including
when `alpha=0`. A removed group has all its matrices zero; its reference
matrix alone being zero does not indicate removal. Grouped columns are centered
without rescaling, so their diameters use the original indicator units.
Ungrouped columns keep their individual penalties in standardized coordinates.
The fitter does not check whether inputs are actually one-hot encoded.

Defaults are `n_init=3`, `max_iter=150` and `tol=1e-6`. The trial budget is split
over starts and includes rejected steps. The affine solve has a separate budget.
The fitter returns the model with the lowest training objective among all
starts and the affine baseline. With `max_iter=0`, it scores the starts
without refining them. With `dim=1`, it only fits the affine model.

For the best nonlinear run, `loss_curve_` records training losses in original
units after accepted steps. `objective_curve_` records the corresponding
standardized, penalized objectives.
`converged_`, `message_`, `model_decrease_`, and `duality_gap_` describe
termination. A small local model decrease is not a general nonsmooth
stationarity certificate. Budget exhaustion or numerical failure with a
positive iteration budget raises `ConvergenceWarning`.

See [initialization and training](docs/explanation.md#initialization), or
`help(SpectralNeuron)` for the full API.

## Fitting without the estimator

`SpectralGaussNewtonFitter` exposes the same fitting procedure directly.
Its `fit` method returns an inference-only `SpectralModel`.

```python
from spectral_neuron import SpectralGaussNewtonFitter

fitter = SpectralGaussNewtonFitter(dim=5, random_state=7)
model = fitter.fit(X, y)
print(model([[0.2], [0.6]]))
print(fitter.loss_, fitter.message_)
```

For direct `loss="log_loss"` fitting, encode classes as 0 and 1. The model
returns logits. `SpectralNeuron` handles arbitrary binary class labels.

## Understand the model

[How spectral neurons work](docs/explanation.md) explains eigenvalue selection,
initialization, and training. For the theory and experiments, see Alex Shtoff,
[*The Spectral Neuron*](https://arxiv.org/abs/2608.08003) (2026).

To run the tests: `uv run pytest`. Distributed under the [BSD 3-Clause license](LICENSE).
