"""Direct convolution of Gamma-Poisson counts with shared or separate shocks.

This check uses only nonnegative probability products and sums. Each output
entry is an absolute probability, without a terminal bucket or rescaling.
"""

from math import comb, exp, fsum, log
from numbers import Real

import numpy as np


def _mass(log_zero, ratios):
    """Build masses from p(0) and p(j+1)/p(j), one distribution per row."""
    p = np.empty((len(log_zero), ratios.shape[1] + 1))
    p[:, 0] = np.exp(log_zero)
    p[:, 1:] = ratios
    np.cumprod(p, axis=1, out=p)
    # A distant mode can have appreciable mass even when p(0) underflows.
    # Reconstruct its log mass and recurse outwards with ratios at most one.
    for i in np.flatnonzero(log_zero < -650):
        row = ratios[i]
        mode = int(np.count_nonzero(row > 1))
        peak = exp(fsum([log_zero[i], *np.log(row[:mode])]))
        p[i, mode] = peak
        p[i, :mode] = peak * np.cumprod(1.0 / row[:mode][::-1])[::-1]
        p[i, mode + 1 :] = peak * np.cumprod(row[mode:])
    return p


def _conditional(shape, means, degrees, tolerance):
    """Return one NB polynomial per shock node, using a common support."""
    # q=m/(a+m). Compute q and a*q without forming an overflowing a+m.
    small = np.minimum(shape, means)
    relative = small / np.maximum(shape, means)
    q = np.where(means <= shape, relative, 1.0) / (1.0 + relative)
    aq = small / (1.0 + relative)
    with np.errstate(over="ignore"):
        odds = means / shape
    log_zero = -shape * np.log1p(odds)
    log_zero[odds == 0] = -means[odds == 0]
    overflow = np.isinf(odds)
    if overflow.any():
        log_zero[overflow] = -shape * (np.log(means[overflow]) - log(shape))

    # The largest mean stochastically dominates the other conditional counts.
    # All successive ratios after j are at most rho[j]. When rho[j] < 1,
    # the mass above j is bounded by p(j)*rho[j]/(1-rho[j]).
    ratios = (aq[-1] + q[-1] * degrees) / (degrees + 1.0)
    largest = _mass(log_zero[-1:], ratios[None, :-1])[0]
    rho = np.maximum(q[-1], ratios)
    safe = np.flatnonzero((rho < 1) & (largest * rho <= tolerance * (1 - rho)))
    end = int(safe[0]) if len(safe) else len(degrees) - 1
    if len(means) == 1:
        return largest[None, : end + 1]
    j = degrees[:end]
    ratios = (aq[:, None] + q[:, None] * j) / (j + 1.0)
    return _mass(log_zero, ratios)


def _padded(p, size):
    out = np.zeros(size)
    out[: len(p)] = p
    return out


def distribution(a, mu, cv, limit):
    """Return (independent, shared) absolute total-count masses at 0..limit.

    Give one positive shape and one nonnegative baseline mean per area.
    The common shock distribution has CV in [0, 0.25]. With independent
    shocks each area redraws its own multiplier from that distribution.
    """
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 0:
        raise ValueError("Expected a nonnegative integer limit")
    if isinstance(cv, bool) or not isinstance(cv, Real) or not 0 <= cv <= 0.25:
        raise ValueError("Expected a shock CV in [0, 0.25]")
    if np.iscomplexobj(a) or np.iscomplexobj(mu):
        raise ValueError("Expected real parameters")
    a, mu = np.asarray(a, dtype=float), np.asarray(mu, dtype=float)
    if a.ndim != 1 or a.shape != mu.shape or not len(a):
        raise ValueError("Expected nonempty vectors with matching lengths")
    if not np.all(np.isfinite(a) & np.isfinite(mu) & (a > 0) & (mu >= 0)):
        raise ValueError("Shapes must be positive and means nonnegative, all finite")

    if cv == 0:
        weights, shocks = np.ones(1), np.ones(1)
    else:
        weights = np.array([comb(16, k) for k in range(17)]) / 65536
        shocks = 1 + float(cv) * (np.arange(17) - 8) / 2
    if np.max(mu) > np.finfo(float).max / shocks[-1]:
        raise ValueError("Conditional mean exceeds float64 range")

    size = int(limit) + 1
    degrees = np.arange(size, dtype=float)
    one = np.ones(1)
    independent = one
    shared = [one] * len(weights)
    # Omitting at most this much per marginal loses at most 1e-16 in
    # absolute mass across all areas in exact arithmetic.
    tolerance = 1e-16 / len(a)
    with np.errstate(under="ignore"):
        for shape, mean in zip(a, mu):
            if not mean:
                continue
            p = _conditional(shape, mean * shocks, degrees, tolerance)
            marginal = weights @ p
            independent = np.convolve(independent, marginal)[:size]
            if len(weights) > 1:
                shared = [np.convolve(old, row)[:size] for old, row in zip(shared, p)]
        independent = _padded(independent, size)
        if len(weights) == 1:
            return independent, independent.copy()
        mixture = np.zeros(size)
        for weight, component in zip(weights, shared):
            mixture[: len(component)] += weight * component
    return independent, mixture
