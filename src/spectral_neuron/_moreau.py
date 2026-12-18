"""Shifted Moreau envelopes of two consecutive Ky Fan sums."""

import numpy as np


def _moreau(values, k, width):
    """Return predictions, changed projector weights and a valid remainder width.

    Each row of values is in ascending order. The two projections have masses
    d-k and d-k-1. Both are hard cutoffs if the adjacent gaps exceed width.
    """
    z = values[:, k]
    below = z - values[:, k - 1] if k else np.inf
    above = values[:, k + 1] - z if k + 1 < values.shape[1] else np.inf
    gap = np.minimum(below, above)
    margin = max(width, gap.min(initial=np.inf))
    active = np.flatnonzero(gap < width)
    if not active.size:
        return z, (active, None), margin

    # Center at k. Both shifts lie in [0, 1], so distant values saturate.
    v = np.clip((values[active] - z[active, None]) / width, -1, 1)

    # A window has a entries through k on the left and b strictly above it.
    # Store each window's numerator and length, with samples contiguous.
    a = np.arange(1, k + 2)
    b = np.arange(v.shape[1] - k)
    left = -v[:, k::-1].cumsum(axis=1).T.copy()
    right = (b - v[:, k:].cumsum(axis=1)).T.copy()
    total = left[:, None] + right
    length = (a[:, None] + b)[..., None]

    def project(extra):
        # The smallest shift reaching mass d-k-1+extra is min_a max_b.
        shift = ((total + extra) / length).max(axis=1).min(axis=0)
        return np.clip(v + shift[:, None], 0, 1)

    # Combine the envelopes before summing, avoiding cancellation of large sums.
    high, low = project(1), project(0)
    weights = high - low
    prediction = z.copy()
    prediction[active] += width * (weights * (v + (1 - (high + low)) / 2)).sum(axis=1)
    return prediction, (active, weights), margin
