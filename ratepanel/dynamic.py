"""Poisson filtering of log relative rates in previously observed areas.

All fitted quantities use the supplied history. The only target-year input
is the caller's exposure vector. Predictions are marginal distributions.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.special import gammaln, softmax

# Annual persistence and additional forecast-only log standard deviation.
MODES = {
    "fixed": (1.0, 0.0),
    "slow": (0.98, 0.0),
    "fast": (0.90, 0.0),
    "diffuse": (0.98, 0.20),
}
STATE_VAR = 0.5**2
CENTRE = -STATE_VAR / 2


def _panel(y, e, future):
    raw, exposure, target = map(np.asarray, (y, e, future))
    if (
        raw.ndim != 2
        or 0 in raw.shape
        or exposure.shape != raw.shape
        or target.shape != (raw.shape[1],)
    ):
        raise ValueError("Expected two year-by-area matrices and one target exposure per area")
    if any(a.dtype.kind not in "iuf" for a in (raw, exposure, target)):
        raise ValueError("Inputs must be numeric")
    raw, exposure, target = (a.astype(np.float64, copy=False) for a in (raw, exposure, target))
    if not np.isfinite(raw).all() or (raw < 0).any() or np.any(raw != np.floor(raw)):
        raise ValueError("Historical counts must be finite nonnegative integers")
    if (
        not np.isfinite(exposure).all()
        or (exposure <= 0).any()
        or not np.isfinite(target).all()
        or (target < 0).any()
    ):
        raise ValueError("Historical exposure must be positive and target exposure nonnegative")
    return raw, exposure, target


def _reference(y, e):
    totals = y.sum(axis=1) + 0.5
    volume = e.sum(axis=1)
    if not np.isfinite(totals).all() or not np.isfinite(volume).all():
        raise ValueError("Non-finite annual aggregate")
    # A historical baseline for each area, followed by a one-sided log-rate forecast.
    expected = (e / volume[:, None]) * totals[:, None]
    rates = np.log(totals) - np.log(volume)
    recent = rates[-3:][::-1]
    anchor = np.average(recent, weights=[4.0, 2.0, 1.0][: len(recent)])
    return expected, anchor


def _transition(grid, rho, steps, extra=0.0):
    # Marginalise missing intervening states in one Gaussian transition.
    persistence = rho**steps
    error_var = steps * extra**2
    variance = STATE_VAR * (1 - persistence**2) + error_var
    if variance == 0:
        return np.eye(len(grid))
    location = CENTRE + persistence * (grid - CENTRE) - error_var / 2
    log_density = -0.5 * (grid[None, :] - location[:, None]) ** 2 / variance
    return softmax(log_density, axis=1)


def _filter(y, expected, grid, mode, horizon):
    """Normalised grid weights. The extra forecast spread never enters a history update."""
    rho, extra = MODES[mode]
    log_prior = -0.5 * (grid - CENTRE) ** 2 / STATE_VAR
    relative = np.exp(grid)
    if rho == 1:
        # One constant relative rate makes the two time sums sufficient.
        log_likelihood = y.sum(0)[:, None] * grid - expected.sum(0)[:, None] * relative
        return softmax(log_prior + log_likelihood, axis=1)

    transition = _transition(grid, rho, 1)
    log_weights = log_prior
    for t in range(len(y)):
        likelihood = y[t, :, None] * grid - expected[t, :, None] * relative
        posterior = softmax(log_weights + likelihood, axis=1)
        if posterior[:, [0, -1]].max() >= 1e-10:
            return None
        if t + 1 < len(y):
            with np.errstate(divide="ignore"):
                log_weights = np.log(posterior @ transition)
    forecast = (
        transition if horizon == 1 and not extra else _transition(grid, rho, horizon, extra)
    )
    return posterior @ forecast


def _distribution(weights, grid, anchor, target, kmax):
    positive = target > 0
    mean = np.zeros(len(target))
    variance = np.zeros_like(mean)
    pmf = np.zeros((len(target), kmax + 1))
    pmf[~positive, 0] = 1
    if not positive.any():
        return mean, variance, pmf
    w = weights[positive]
    log_rate = np.log(target[positive, None]) + anchor + grid
    with np.errstate(over="raise", invalid="raise"):
        rate = np.exp(log_rate)
        central = (w * rate).sum(axis=1)
        mean[positive] = central
        variance[positive] = central + (w * (rate - central[:, None]) ** 2).sum(axis=1)
    log_factorial = gammaln(np.arange(kmax + 1) + 1)
    # Direct log masses stay usable even when exp(-rate) would underflow.
    for k in range(kmax + 1):
        prob = np.exp(k * log_rate - rate - log_factorial[k])
        pmf[positive, k] = (w * prob).sum(axis=1)
    return mean, variance, pmf


def predict(y, e, future, mode="slow", horizon=2, kmax=128):
    """Return mean, variance and P(Y=k) for k=0,...,kmax without tail renormalisation.

    y and e have shape (years, areas) in contiguous chronological order.
    future has one exposure per area at the target. No values are required
    for the unobserved intervening year at horizon two.
    """
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Unknown dynamic mode")
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon not in (1, 2):
        raise ValueError("Expected a one- or two-year forecast")
    if isinstance(kmax, bool) or not isinstance(kmax, Integral) or kmax < 0:
        raise ValueError("The largest requested count must be a nonnegative integer")
    y, e, future = _panel(y, e, future)
    expected, anchor = _reference(y, e)
    # A concentrated static posterior needs finer quadrature than a single annual update.
    kmax = int(kmax)
    rho = MODES[mode][0]
    if mode == "fixed":
        precision = y.sum(axis=0).max() + 1 / STATE_VAR + kmax
    else:
        precision = max(y.max(), kmax) + 1 / (STATE_VAR * (1 - rho**2))
    if not np.isfinite(precision) or precision > (256 / 1.25) ** 2:
        raise ValueError("Requested precision outside the rare-event grid's numerical range")
    density = max(25, int(np.ceil(1.25 * np.sqrt(precision))))
    for radius in (5, 8):
        grid = np.linspace(-radius, radius, 2 * radius * density + 1)
        weights = _filter(y, expected, grid, mode, int(horizon))
        if weights is None:
            continue
        if not np.isfinite(weights).all():
            raise ArithmeticError("Non-finite filtering weights")
        if weights[:, [0, -1]].max() < 1e-10:
            return _distribution(weights, grid, anchor, future, kmax)
    raise ArithmeticError("Relative-rate support is too narrow for this panel")
