"""Inference for a dense affine symmetric-matrix spectral neuron."""

from dataclasses import dataclass
from functools import cache
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from sklearn.utils.validation import assert_all_finite, check_array, check_scalar

from ._moreau import _moreau


def _resolve_eig_idx(dim: int, eig_idx: int | None) -> int:
    check_scalar(dim, "dim", Integral, min_val=1)
    eig_idx = dim // 2 if eig_idx is None else eig_idx
    check_scalar(eig_idx, "eig_idx", Integral, min_val=0, max_val=dim - 1)
    return int(eig_idx)


@cache
def _layout(dim):
    """Isometric lower triangle and its inverse map to full matrices."""
    i, j = np.tril_indices(dim)
    index = np.empty((dim, dim), dtype=np.intp)
    index[i, j] = index[j, i] = np.arange(len(i))
    scale = np.where(i == j, 1.0, np.sqrt(2.0))
    inverse = 1 / scale
    for array in (i, j, index, scale, inverse):
        array.flags.writeable = False
    return SimpleNamespace(i=i, j=j, index=index, scale=scale, inverse=inverse)


def _symmetric_matrices(packed: np.ndarray, dim: int) -> np.ndarray:
    layout = _layout(dim)
    return (packed * layout.inverse)[..., layout.index]


def _pack_spectrum(vectors, values):
    """Reconstruct packed symmetric matrices in the supplied eigenbases."""
    layout = _layout(vectors.shape[-1])
    matrices = (vectors * values[:, None, :]) @ vectors.swapaxes(1, 2)
    return matrices[:, layout.i, layout.j] * layout.scale


@dataclass(frozen=True, eq=False)
class SpectralModel:
    """A fitted scalar neuron on ``A0 + sum(x_i * A_i)``.

    A positive ``smoothing`` uses the shifted Moreau prediction in output
    units. Zero selects the exact eigenvalue.

    ``coefficients`` contains the packed lower triangles of ``A0, A1, ...``.
    Off-diagonal coordinates are multiplied by ``sqrt(2)`` so their Euclidean
    norm equals the symmetric matrix's Frobenius norm. The model owns a
    read-only float64 copy of these parameters and has no training state.

    Eigenvalues are indexed in ascending order, starting at zero. Inputs use
    feature-last shape ``(..., n_features)``; outputs preserve leading axes.
    """

    coefficients: np.ndarray
    dim: int
    eig_idx: int
    smoothing: float = 0.0

    def __post_init__(self) -> None:
        eig_idx = _resolve_eig_idx(self.dim, self.eig_idx)
        check_scalar(self.smoothing, "smoothing", Real, min_val=0)
        assert_all_finite(self.smoothing)
        coefficients = check_array(
            self.coefficients, dtype=np.float64, copy=True, ensure_min_samples=2
        )
        width = self.dim * (self.dim + 1) // 2
        if coefficients.shape[1] != width:
            raise ValueError(
                f"coefficients must have shape (n_features + 1, {width}) "
                "with at least one feature"
            )
        coefficients.flags.writeable = False
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "eig_idx", eig_idx)

    def __reduce__(self):
        return type(self), (self.coefficients, self.dim, self.eig_idx, self.smoothing)

    @property
    def n_features(self) -> int:
        return self.coefficients.shape[0] - 1

    @property
    def matrices(self) -> np.ndarray:
        """Return the full symmetric matrices ``[A0, A1, ..., An]``."""
        return _symmetric_matrices(self.coefficients, self.dim)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = check_array(
            X, dtype=np.float64, ensure_2d=False, allow_nd=True, ensure_min_samples=0
        )
        if X.shape[-1:] != (self.n_features,):
            raise ValueError(
                f"X must have shape (..., {self.n_features}); got {X.shape}"
            )
        return self._predict(X)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Evaluate inputs already validated by the model or estimator."""
        packed = X @ self.coefficients[1:] + self.coefficients[0]
        values = np.linalg.eigvalsh(_symmetric_matrices(packed, self.dim))
        if not self.smoothing:
            return values[..., self.eig_idx]
        z, _, _ = _moreau(values.reshape(-1, self.dim), self.eig_idx, self.smoothing)
        return z.reshape(values.shape[:-1])[()]
