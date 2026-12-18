"""Two joint laws with identical area forecasts and different uncertainty for their sum."""

from math import comb
import numpy as np

from .context import context
from .data import require
from .distribution import gamma_predict, mix

WIDTH = 8192
GRID = (0.0, 0.04, 0.08, 0.12, 0.16)


def roads(h, future):
    a, b, x, _ = context(h, future, np.ones(len(h.codes), bool))
    return a, a * x / b


def multipliers(cv):
    require(0 <= cv < 0.25, "Invalid annual scale")
    if cv == 0:
        return [(1.0, 1.0)]
    return [(1 + cv * (k - 8) / 2, comb(16, k) / 65536) for k in range(17)]


def marginal(a, mu, cv):
    levels = multipliers(cv)
    fits = [gamma_predict(a, a / mu, np.full(len(a), u)) for u, _ in levels]
    return mix(fits, [p for _, p in levels])


def moments(a, mu, cv):
    # The first component is the expectation of the conditional NB variance.
    # Only the variance of the conditional mean depends on the coupling.
    base = mu.sum() + (1 + cv**2) * (mu**2 / a).sum()
    return mu.sum(), base + cv**2 * (mu @ mu), base + cv**2 * mu.sum() ** 2


def alias_log_bound(a, mu, cv, width):
    """Chernoff bound on wraparound probability for either dependence model."""
    largest = mu * (1 + 4 * cv) / a
    t = min(0.04, 0.5 * np.log1p(1 / largest.max()))
    return -width * t - a @ np.log1p(-largest * np.expm1(t))


def total(a, mu, cv, width=WIDTH):
    # Use a one-sided DFT of the probability generating functions. The inverse
    # transform returns P(sum mod width = j). Bound the discarded tail first.
    a, mu = map(lambda x: np.asarray(x, dtype=float), (a, mu))
    require(
        a.shape == mu.shape and a.ndim == 1 and len(a) > 0 and np.all((a > 0) & (mu > 0)),
        "NB inputs",
    )
    require(isinstance(width, int) and width >= 2 and width % 2 == 0, "Even transform length")
    alias = alias_log_bound(a, mu, cv, width)
    require(alias < np.log(1e-14), "Need a wider transform for these inputs")
    angles = np.arange(width // 2 + 1) * (-2j * np.pi / width)
    gap = -np.expm1(angles)
    # All higher frequencies have no greater modulus. The smallest possible
    # multiplier bounds every component, even with independent shocks.
    low = (1 - 4 * cv) * mu / a
    log_mod = -0.5 * (a @ np.log1p(2 * np.outer(low * (1 + low), gap.real)))
    keep = int(np.sum(log_mod >= -48))
    kernel = np.outer(mu / a, gap[:keep])
    common = np.zeros(keep, complex)
    local = np.zeros_like(kernel)
    for u, w in multipliers(cv):
        log_phi = -a[:, None] * np.log1p(u * kernel)
        common += w * np.exp(log_phi.sum(0))
        local += w * np.exp(log_phi)
    mean, ind_var, com_var = moments(a, mu, cv)

    def recover(transform, variance):
        # Tiny negative values in empty bins reflect roundoff.
        raw = np.fft.irfft(transform, n=width)
        require(raw.min() > -2e-12 and abs(raw.sum() - 1) < 1e-10, "Fourier inversion")
        pmf = np.maximum(0.0, raw)
        require(abs(pmf.sum() - 1) < 1e-9, "Probability loss")
        pmf /= pmf.sum()
        k = np.arange(width) - mean
        require(
            abs(pmf @ k) < 1e-6 and abs(pmf @ (k * k) - variance) < 0.01, "Aggregate moments"
        )
        return pmf

    return recover(local.prod(0), ind_var), recover(common, com_var)


def score(pmf, observation):
    c = np.cumsum(pmf)
    lo, hi = np.searchsorted(c, [0.05, 0.95])
    y = int(observation)
    require(0 <= y < len(c) and hi < len(c), "Invalid aggregate score")
    count = np.arange(len(pmf))
    rps = np.sum((c - (count >= y)) ** 2)
    interval = hi - lo + 20 * max(0, lo - y, y - hi)
    return dict(
        observed=y,
        lo=int(lo),
        hi=int(hi),
        width=int(hi - lo),
        covered=int(lo <= y <= hi),
        cover_mass=pmf[lo : hi + 1].sum(),
        rps=rps,
        interval_score=int(interval),
        left=c[y] - pmf[y],
        right=c[y],
    )
