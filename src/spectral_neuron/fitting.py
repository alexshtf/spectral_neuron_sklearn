"""Fitting a spectral neuron with one shared solver."""

import warnings
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import assert_all_finite, check_scalar, check_X_y

from ._loss import LOSSES
from ._penalty import SpectralPenalty
from ._solver import minimize
from .model import SpectralModel, _resolve_eig_idx


@dataclass
class SpectralGaussNewtonFitter:
    """Fit a spectral neuron with spectral Gauss–Newton and rank-one relaxation.

    The affine baseline uses dimension one. Nonlinear starts split max_iter
    as evenly as possible. Curves refer to the best nonlinear start. Total
    trials and evaluations sum over all nonlinear starts. Affine iterations
    are reported separately. See SpectralNeuron for parameter definitions.

    Direct log-loss fits require labels 0 and 1 and return a model that
    predicts logits. Losses use original units and objectives include the
    regularizer in standardized coordinates.
    """

    dim: int = 5
    eig_idx: int | None = None
    loss: str = "squared_error"
    alpha: float = 0.0
    n_init: int = 3
    max_iter: int = 150
    tol: float = 1e-6
    random_state: int | None = None
    onehot_groups: list[list[int]] | None = None
    smoothing: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> SpectralModel:
        """Fit dense numeric arrays and return a model in original units."""
        eig_idx = _resolve_eig_idx(self.dim, self.eig_idx)
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}; got {self.loss!r}")
        check_scalar(self.n_init, "n_init", Integral, min_val=1)
        check_scalar(self.max_iter, "max_iter", Integral, min_val=0)
        for name in ("alpha", "tol", "smoothing"):
            check_scalar(getattr(self, name), name, Real, min_val=0)
            assert_all_finite(getattr(self, name))
        if self.random_state is not None:
            check_scalar(self.random_state, "random_state", Integral, min_val=0)
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        if self.loss == "log_loss" and not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("log_loss requires both binary targets 0 and 1")

        n_features = X.shape[1]
        penalty = SpectralPenalty(n_features, self.dim, self.alpha, self.onehot_groups)
        scaler = StandardScaler().fit(X)
        if penalty.groups:
            scaler.scale_[penalty.free[np.concatenate(penalty.groups)] - 1] = 1.0
        X = scaler.transform(X)[:, penalty.free[1:] - 1]
        target_mean, target_scale = 0.0, 1.0
        if self.loss != "log_loss":
            target_mean, target_scale = float(y.mean()), float(y.std()) or 1.0
        y = (y - target_mean) / target_scale
        loss_scale = target_scale**2 if self.loss == "squared_error" else target_scale
        design = np.column_stack((np.ones(len(X)), X))

        # Calibrate the affine candidate in dimension one.
        scalar = SpectralPenalty(n_features, 1, self.alpha, self.onehot_groups)
        linear = np.zeros(design.shape[1])
        affine_budget = 100 + (self.max_iter if self.dim == 1 else 0)
        scalar_tol = 1e-15 if self.dim == 1 else self.tol
        baseline = minimize(design, y, 0, self.loss, scalar, linear, affine_budget, scalar_tol)
        self.affine_iterations_ = baseline.nit
        diagonal = np.equal(*np.tril_indices(self.dim))
        affine = baseline.x[:, None] * diagonal
        # On t I the smooth prediction is t plus this rank-dependent shift.
        # Subtract it once, so even off-center ranks embed the same baseline.
        affine[0, diagonal] -= self.smoothing * (2 * eig_idx + 1 - self.dim) / (2 * self.dim)

        runs = []
        rng = np.random.default_rng(self.random_state)
        budget, extra = divmod(self.max_iter, self.n_init)
        if self.dim > 1:
            args = (design, y, eig_idx, self.loss, penalty)
            for i in range(self.n_init):
                noise = rng.standard_normal(affine.shape) / np.sqrt(X.shape[1] * self.dim)
                start = (affine + noise).ravel()
                run = minimize(*args, start, budget + (i < extra), self.tol, self.smoothing)
                runs.append(run)
        best = min(runs, key=lambda r: r.fun, default=baseline)
        self.used_affine_ = bool(baseline.fun <= best.fun)
        final = baseline if self.used_affine_ else best
        self.initialization_objectives_ = [r.history[0][2] for r in runs] or [baseline.fun]
        history = best.history if runs else best.history[-1:]
        self.initial_loss_ = history[0][1] * loss_scale
        self.initial_objective_ = history[0][2]
        self.loss_curve_ = [f * loss_scale for _, f, _ in history[1:]]
        self.objective_curve_ = [v for _, _, v in history[1:]]
        self.loss_ = final.history[-1][1] * loss_scale
        self.objective_ = final.fun
        self.n_iter_ = sum(r.nit for r in runs)
        self.n_accepted_ = len(self.loss_curve_)
        self.n_evaluations_ = self.n_iter_ + len(runs)
        self.converged_ = best.success
        self.message_ = (
            "Local tolerance reached."
            if best.success
            else "Trial budget or numerical limit reached before tolerance."
        )
        self.model_decrease_ = best.model_decrease_bound
        self.duality_gap_ = best.model_gap

        coefficients = np.zeros((n_features + 1, penalty.shape[1]))
        coefficients[penalty.free] = affine if self.used_affine_ else best.x.reshape(penalty.shape)
        coefficients[1:] /= scaler.scale_[:, None]
        coefficients[0] -= scaler.mean_ @ coefficients[1:]
        coefficients *= target_scale
        coefficients[0, diagonal] += target_mean
        if self.max_iter and not self.converged_:
            warnings.warn(
                f"Spectral fit stopped. {self.message_}", ConvergenceWarning, stacklevel=2
            )
        return SpectralModel(coefficients, self.dim, eig_idx, self.smoothing * target_scale)
