"""Posterior comparisons of two distinct local fatal-collision rates."""

from __future__ import annotations

import numpy as np
from scipy.special import betainc

from .bayes import Posterior, _validate


def compare(post: Posterior, s, t, pairs):
    """Return P(rate[i] > rate[j] | data) in the given pair order.

    Counts and exposures must correspond to the training panel. Each pair
    indexes two distinct areas. Both conditional distributions use the same
    node of the hyperposterior before averaging over the nodes.
    """
    counts, distance = _validate(s, t, allow_empty=True)
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
        raise ValueError("Use an M by 2 array of integer indices")
    if np.any((pairs < 0) | (pairs >= len(counts))) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("Each pair must index distinct, in-range groups")
    out = np.empty(len(pairs))
    # Every probability is bounded by one. The omitted mass is below exp(-46).
    use = post.logweight > -46 - np.log(len(post.weight))
    a, b, w = post.shape[use], post.rate_parameter[use], post.weight[use]
    block = max(1, 200_000 // len(w))
    for start in range(0, len(pairs), block):
        rows = slice(start, start + block)
        i, j = pairs[rows].T
        ai, aj = a + counts[i, None], a + counts[j, None]
        bi, bj = b + distance[i, None], b + distance[j, None]
        # Scaling a Gamma(shape, rate) variate by its rate gives unit rate.
        # The first share is Beta(ai, aj), and the event is above bi/(bi+bj).
        # Swap the two shares to evaluate the tail without subtracting from one.
        out[rows] = betainc(aj, ai, bj / (bi + bj)) @ w
    return out
