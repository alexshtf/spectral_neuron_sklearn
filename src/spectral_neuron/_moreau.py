"""Shifted Moreau envelopes of two consecutive Ky Fan sums."""

import numpy as np


def _moreau(values, k, width):
    """Return predictions, projector mixtures and a valid remainder width."""
    z = values[:, k]
    below = z - values[:, k - 1] if k else np.inf
    above = values[:, k + 1] - z if k + 1 < values.shape[1] else np.inf
    gap = np.minimum(below, above)
    active = np.flatnonzero(gap < width)
    if not active.size:
        return z, (active, None), gap.min(initial=np.inf)

    # Center at k. Both shifts lie in [0, 1], so distant values saturate.
    v = np.clip(values[active] - z[active, None], -width, width) / width

    # The two ranks share windows with a entries through k and b above k.
    a, b = np.arange(1, k + 2), np.arange(v.shape[1] - k)
    left = -v.T[k::-1].cumsum(0)
    right = b[:, None] - v.T[k:].cumsum(0)
    total = left[:, None] + right
    length = (a[:, None] + b)[..., None]

    def project(extra):
        # The first shift reaching mass d - k - 1 + extra is min_a max_b.
        shift = ((total + extra) / length).max(axis=1).min(axis=0)
        return np.clip(v + shift[:, None], 0, 1)

    # Combine the envelopes before summing, avoiding cancellation of large sums.
    high, low = project(1), project(0)
    weights = high - low
    prediction = z.copy()
    prediction[active] += width * (weights * (v + (1 - (high + low)) / 2)).sum(axis=1)
    return prediction, (active, weights), width
