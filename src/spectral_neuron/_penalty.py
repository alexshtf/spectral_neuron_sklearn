"""Spectral-norm and anchored categorical-diameter penalties."""

from functools import cache
from itertools import combinations, groupby, pairwise
from numbers import Integral

import numpy as np

from .model import _symmetric_matrices


@cache
def _packing(dim):
    i, j = np.tril_indices(dim)
    return i, j, np.where(i == j, 1.0, np.sqrt(2.0))


class SpectralPenalty:
    """Sum of feature norms and group diameters in isometric coordinates.

    Each group's first feature matrix is fixed to zero and omitted from
    ``free``. ``D`` maps the remaining coefficient matrices to pairwise
    differences and ungrouped matrices. Each ``blocks`` slice shares one
    nuclear-norm budget in the penalty's dual representation. Individual
    features are singleton blocks; consecutive equal-width blocks are batched
    while keeping their budgets independent.
    """

    def __init__(self, n_features, dim, alpha=0.0, onehot_groups=None):
        try:
            groups = [tuple(group) for group in (
                () if onehot_groups is None else onehot_groups
            )]
        except TypeError as error:
            raise ValueError(
                "onehot_groups must contain groups of feature indices"
            ) from error
        seen = set()
        for group in groups:
            if len(group) < 2 or any(
                isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral)
                or not 1 <= index <= n_features for index in group
            ):
                raise ValueError(
                    "onehot_groups must contain at least two integer indices "
                    "in 1..n_features"
                )
            if len(set(group)) != len(group) or seen.intersection(group):
                raise ValueError(
                    "onehot_groups must be disjoint and contain distinct indices"
                )
            seen.update(group)

        # One free column per coefficient except the anchor of each group.
        anchors = {g[0] for g in groups}
        self.free = np.array([i for i in range(n_features + 1) if i not in anchors])
        slot = {i: j for j, i in enumerate(self.free)}
        self.groups = [np.array([slot[i] for i in g[1:]]) for g in groups]
        self.ungrouped = np.array([slot[i] for i in self.free[1:] if i not in seen], dtype=int)
        self.shape = (len(slot), dim * (dim + 1) // 2)
        self.dim, self.alpha = dim, alpha

        # Index zero denotes the anchor. An individual feature forms
        # a two-level group with this anchor.
        parts = [*self.groups, *self.ungrouped[:, None]]
        pairs = [list(combinations([0, *cols], 2)) for cols in parts]
        widths = list(map(len, pairs))
        edges = np.cumsum([0, *widths])
        self._block_starts = edges[:-1]
        self.blocks = [slice(a, b) for a, b in pairwise(edges)]

        # A zero row omits the anchor and leaves the bias unpenalized.
        levels = np.eye(len(slot))
        levels[0] = 0
        left, right = np.concatenate(pairs).T
        self.D = levels[left] - levels[right]

        # Dᵀ inverts single pairs. Each group also needs its inverse
        # graph Laplacian (I + 11ᵀ) / (number of levels).
        self._inverse = self.D.T.copy()
        for cols in self.groups:
            rows = self._inverse[cols]
            self._inverse[cols] = (rows + rows.sum(axis=0)) / (len(cols) + 1)

        # Group equal widths so one sort handles several independent budgets.
        self._block_runs = []
        start = 0
        for width, run in groupby(widths):
            stop = start + sum(run)
            self._block_runs.append((slice(start, stop), width))
            start = stop
        self._projection_ranks = np.arange(1, dim * max(widths) + 1, dtype=float)
        self._operator = self.D if alpha else self.D[:0]
        self.gram = self._operator.T @ self._operator
        self.norm_squared = max([1, *(len(g) for g in groups if len(g) > 2)]) if alpha else 0

    def unweighted_value(self, coefficients):
        """Evaluate the mixed penalty before multiplying by alpha."""
        differences = self.D @ np.asarray(coefficients).reshape(self.shape)
        eigenvalues = np.linalg.eigvalsh(_symmetric_matrices(differences, self.dim))
        norms = np.max(np.abs(eigenvalues), axis=-1)
        # Accumulate the block maxima in block order.
        return float(sum(np.maximum.reduceat(norms, self._block_starts)))

    def __call__(self, coefficients):
        return self.alpha * self.unweighted_value(coefficients) if self.alpha else 0.0

    value = __call__

    def apply(self, coefficients):
        return self._operator @ np.asarray(coefficients).reshape(self.shape)

    def adjoint(self, differences):
        return (self._operator.T @ differences).ravel()

    def project(self, dual):
        """Return the projection onto block nuclear-norm balls and its normal.

        Reconstruct the normal by spectral clipping so inactive blocks remain
        exactly zero.
        """
        if not self.alpha:
            return np.zeros_like(dual), dual.copy()
        eigenvalues, vectors = np.linalg.eigh(_symmetric_matrices(dual, self.dim))
        caps = np.empty_like(eigenvalues[:, 0])
        for run, width in self._block_runs:
            # Each row pools the eigenvalues of one block's matrices.
            ordered = np.abs(eigenvalues[run]).reshape(-1, width * self.dim)
            ordered.sort(axis=-1)
            thresholds = (
                ordered[:, ::-1].cumsum(axis=-1) - self.alpha
            ) / self._projection_ranks[:ordered.shape[1]]
            caps[run].reshape(-1, width)[:] = thresholds.max(axis=-1, keepdims=True)
        np.maximum(caps, 0.0, out=caps)
        clipped = np.clip(eigenvalues, -caps[:, None], caps[:, None])
        # Subtract in eigenvalue space to avoid cancellation between
        # large reconstructed matrices when the dual budget is small.
        soft = eigenvalues - clipped
        i, j, factors = _packing(self.dim)

        def pack(values):
            matrices = (vectors * values[..., None, :]) @ vectors.swapaxes(-1, -2)
            return matrices[..., i, j] * factors

        return pack(soft), pack(clipped)

    def recover(self, normal, raw):
        """Recover primal matrices, preserving the unpenalized bias and zeros."""
        if not self.alpha:
            return np.asarray(raw).ravel().copy()
        coefficients = self._inverse @ normal
        coefficients[0] = np.asarray(raw).reshape(self.shape)[0]
        return coefficients.ravel()
