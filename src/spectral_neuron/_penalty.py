"""Feature norms and anchored categorical diameters in isometric coordinates."""

from itertools import combinations, groupby, pairwise
from numbers import Integral

import numpy as np

from .model import _pack_spectrum, _symmetric_matrices


class SpectralPenalty:
    """Each group shares one nuclear-norm budget across its pairwise differences.

    The first matrix in each group is anchored at zero. An individual feature
    is a two-level group with a zero anchor. The bias is always unpenalized.
    """

    def __init__(self, n_features, dim, alpha=0.0, onehot_groups=None):
        try:
            groups = [] if onehot_groups is None else [tuple(g) for g in onehot_groups]
        except TypeError as error:
            raise ValueError("onehot_groups must contain groups of feature indices") from error
        members = [i for g in groups for i in g]
        if any(len(g) < 2 for g in groups) or any(
            isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
            or not 1 <= i <= n_features for i in members
        ):
            raise ValueError("onehot_groups must have at least two indices in 1..n_features")
        seen = set(members)
        if len(seen) != len(members):
            raise ValueError("onehot_groups must be disjoint and contain distinct indices")

        # Work in free-column order, with slot zero reserved for the bias.
        anchors = {g[0] for g in groups}
        self.free = np.array([i for i in range(n_features + 1) if i not in anchors])
        slot = {i: j for j, i in enumerate(self.free)}
        self.groups = [np.array([slot[i] for i in g[1:]]) for g in groups]
        singles = [[slot[i]] for i in self.free[1:] if i not in seen]
        self.dim, self.alpha = dim, alpha
        self.shape = len(slot), dim * (dim + 1) // 2

        # The zero row stands for every anchor, so D ignores the bias.
        pairs = [list(combinations([0, *cols], 2)) for cols in [*self.groups, *singles]]
        levels = np.eye(len(slot))
        levels[0] = 0
        left, right = np.concatenate(pairs).T
        self.D = levels[left] - levels[right]
        self._operator = self.D if alpha else self.D[:0]
        self.gram = self._operator.T @ self._operator
        # An anchored m-level block has squared norm m for m > 2, else 1.
        largest = max((len(g) for g in groups if len(g) > 2), default=1)
        self.norm_squared = largest if alpha else 0

        # Apply the inverse anchored Laplacian (I + 11ᵀ) / number of levels.
        self._inverse = self.D.T.copy()
        for cols in self.groups:
            rows = self._inverse[cols]
            self._inverse[cols] = (rows + rows.sum(axis=0)) / (len(cols) + 1)

        # Consecutive blocks of the same size can share a batched sort.
        widths = list(map(len, pairs))
        bounds = np.cumsum([0, *widths])
        self._starts = bounds[:-1]
        self.blocks = [slice(a, b) for a, b in pairwise(bounds)]
        self._runs = []
        start = 0
        for width, run in groupby(widths):
            stop = start + sum(run)
            self._runs.append((slice(start, stop), np.arange(1, dim * width + 1, dtype=float)))
            start = stop

    def apply(self, x):
        return self._operator @ np.asarray(x).reshape(self.shape)

    def adjoint(self, u):
        return (self._operator.T @ u).ravel()

    def unweighted_value(self, x):
        """Sum the largest spectral norm in each block."""
        edges = self.D @ np.asarray(x).reshape(self.shape)
        values = np.linalg.eigvalsh(_symmetric_matrices(edges, self.dim))
        norms = np.maximum(-values[:, 0], values[:, -1])
        return float(sum(np.maximum.reduceat(norms, self._starts)))

    def __call__(self, x):
        return self.alpha * self.unweighted_value(x) if self.alpha else 0.0

    value = __call__

    def project(self, dual):
        """Project onto the product of nuclear-norm balls and return the normal."""
        if not self.alpha:
            return np.zeros_like(dual), dual.copy()

        # Each row pools all the absolute eigenvalues of one block.
        values, V = np.linalg.eigh(_symmetric_matrices(dual, self.dim))
        caps = np.empty((len(dual), 1))
        for run, ranks in self._runs:
            ordered = abs(values[run]).reshape(-1, len(ranks))
            ordered.sort()
            cuts = (ordered[:, ::-1].cumsum(axis=1) - self.alpha) / ranks
            caps[run].reshape(len(cuts), -1)[:] = cuts.max(axis=1, keepdims=True)

        # Split in the eigenbasis to retain small budgets and exact zero blocks.
        caps = np.maximum(caps, 0)
        normal = np.clip(values, -caps, caps)
        return _pack_spectrum(V, values - normal), _pack_spectrum(V, normal)

    def recover(self, normal, raw):
        """Invert the differences in least squares and keep the raw bias."""
        if not self.alpha:
            return np.asarray(raw).ravel().copy()
        x = self._inverse @ normal
        x[0] = np.asarray(raw).reshape(self.shape)[0]
        return x.ravel()
