# Spectral neuron component

A spectral neuron is a nonlinear model for regression and binary classification
with a scikit-learn interface. It combines learned symmetric matrices using the
input features as weights. By default it returns one eigenvalue. A positive `smoothing`
uses its shifted Moreau approximation during fitting and prediction.

$$
\boldsymbol A(\boldsymbol x) = \boldsymbol A_0 + \sum_{i=1}^{n} x_i \boldsymbol A_i,
\qquad f(\boldsymbol x) = \lambda_k(\boldsymbol A(\boldsymbol x)).
$$

The matrix dimension controls model capacity. A dimension of one gives an
affine model. Larger matrices allow nonlinear predictions while retaining a
sensitivity bound for each feature.

Uses NumPy, SciPy, and scikit-learn. Requires Python 3.12 or newer.

## Quick start

Install the dependencies with [uv](https://docs.astral.sh/uv/) from a checkout of this repository.

```bash
uv sync
```

Run this Python example in the project's environment (`uv run python`). It fits
a sine function from sampled input-output pairs.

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

## Smooth the spectral neuron

The width is in standardized target units for regression and in logits for
classification. The shifted envelopes agree exactly with the selected
eigenvalue whenever both adjacent gaps are at least the width. At a
collision, the derivative spreads across the tied eigenspace.

```python
smooth = SpectralNeuron(smoothing=0.1, random_state=7).fit(X, y)
print(smooth.predict([[0.2], [0.6]]))
```

Here `0.1` illustrates a model choice. To match the resolution of the
original training objective at every fixed coefficient vector, use the
[uniform error bound](docs/moreau.md#choosing-a-width).

```python
tol = 1e-6
width = 2 * tol / (np.sqrt(1 + tol) + 1)
neuron = SpectralNeuron(smoothing=width, tol=tol, random_state=7).fit(X, y)
```

This bound compares the two objectives at the same coefficients. Separate
nonconvex fits can reach different solutions. Set `smoothing=0` to keep
the original eigenvalue objective exactly.

## Learn with the demos

- [Sine](demos/sine.py) fits a function and compares it with the true curve.
- [Spirals](demos/spirals.py) classifies two spirals and plots the decision boundary.
- [California housing](demos/california_housing.py) compares with linear
  regression using test R², RMSE, and residual histograms.
- [Breast cancer](demos/breast_cancer.py) selects features with spectral-norm
  regularization, refits without the penalty and compares test scores.
- [Titanic](demos/titanic.py) standardizes numerical features, one-hot encodes
  categorical features and selects whole columns using matrix norms and diameters.

These scripts use `# %%` cells, so you can run them cell by cell or as ordinary
Python. Run the sine example with the following command.

```bash
uv run --group demos python demos/sine.py
```

Replace `sine.py` with another demo name to run it. The housing and Titanic demos
download and cache their datasets on the first run.

## API at a glance

Choose the task with `loss`.

| `loss` | Task | `predict(X)` returns |
| --- | --- | --- |
| `"squared_error"` (default) | Least-squares regression | Predicted values |
| `"absolute_error"` | Absolute-error regression | Predicted values |
| `"log_loss"` | Binary classification | Class labels |

For classification, `predict_proba(X)` returns probabilities and
`decision_function(X)` returns logits. `transform(X)` always returns the raw
prediction as a single feature column, including for classification.

After fitting, `neuron.feature_strengths_` gives one sensitivity bound per input
feature for the raw output. See [feature strengths](docs/explanation.md#feature-strengths).

Fitting uses spectral Gauss–Newton with rank-one relaxation and a
[Moreau descent test](docs/moreau.md).
The same solver fits an affine baseline and refines random perturbations of
that baseline. [One slope interval](docs/explanation.md#loss-information)
per example handles all three losses. Each trial score uses the actual
predictor, loss and regularizer. The solver scales inputs and regression
targets internally. Predictions and feature strengths use original units.
The dense quadratic solve works best for moderate parameter counts.

`alpha=0` is unregularized. A positive `alpha` penalizes the sum of feature
matrix operator norms in standardized coordinates and can set entire feature
matrices to zero. For example, use `SpectralNeuron(alpha=0.01)`.

Use `onehot_groups` to select categorical columns as whole groups.

```python
neuron = SpectralNeuron(alpha=0.01, onehot_groups=[[1, 2, 3], [5, 6]])
neuron.fit(X, y)  # X has at least six columns.
```

Indices run from 1 through the number of input features. Index 0 is the bias. Groups
must contain at least two distinct indices and cannot overlap. Each group is
penalized by its diameter, the largest operator norm of a difference between
any two of its matrices. The first listed matrix is fixed to zero, including
when `alpha=0`. A removed group has all its matrices zero. Its reference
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
termination. The stopping test bounds the available improvement in the
current damped local model. It gives no global optimality guarantee.
Budget exhaustion or numerical failure with a positive iteration budget raises `ConvergenceWarning`.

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

Run the tests with `uv run pytest`. Distributed under the [BSD 3-Clause license](LICENSE).
