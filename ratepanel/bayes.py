"""Two-level Gamma-Poisson model, with deterministic posterior integration."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import (
    betaln,
    gammaincc,
    gammaln,
    logsumexp,
    roots_hermitenorm,
    roots_legendre,
)


@dataclass(frozen=True)
class Prior:
    """Independent Gaussian priors on log mean and log coefficient of variation."""

    mean_median: float = 5.0
    mean_log_sd: float = 1.0
    cv_median: float = 0.5
    cv_log_sd: float = 0.8

    def coordinates(self):
        location = np.array([self.mean_median, self.cv_median], float)
        scale = np.array([self.mean_log_sd, self.cv_log_sd], float)
        if (
            not np.all(np.isfinite([location, scale]))
            or np.any(location <= 0)
            or np.any(scale <= 0)
        ):
            raise ValueError("Lognormal medians and log standard deviations must be positive")
        return np.log(location), scale


PRIORS = {
    "wide": Prior(),
    "tight": Prior(cv_median=0.15, cv_log_sd=0.40),
    "loose": Prior(cv_median=1.0, cv_log_sd=0.40),
    "low": Prior(mean_median=2.0, mean_log_sd=0.5),
    "high": Prior(mean_median=12.0, mean_log_sd=0.5),
}


def _validate(s, t, allow_empty=False):
    """Validate positive training exposure or a zero-count new area."""
    s, t = np.asarray(s, dtype=float), np.asarray(t, dtype=float)
    if (
        s.ndim != 1
        or s.shape != t.shape
        or not np.isfinite([s, t]).all()
        or np.any(s < 0)
        or np.any(s != np.floor(s))
        or np.any(t < 0)
    ):
        raise ValueError("Supply matched totals and exposures")
    if allow_empty:
        if np.any((s > 0) & (t == 0)):
            raise ValueError("A positive count needs exposure")
    elif not len(s) or np.any(t <= 0):
        raise ValueError(
            "A fit requires at least one observed group and strictly positive exposures"
        )
    return s.astype(np.int64), t


class _Panel:
    """Unnormalised hyperposterior in log(mean), log(CV) coordinates."""

    def __init__(self, s, t, prior):
        self.s = s
        self.n = int(s.sum())
        self.t = t
        self.loc, self.sd = prior.coordinates()
        # For integer data, factor the gamma ratio into rising factors.
        # Term j is present in as many groups as have at least j+1 events.
        reach = np.bincount(s)[::-1].cumsum()[::-1]
        self.multiplicity = reach[2:]
        self.index = np.arange(1, len(reach) - 1)
        self.offset = float(
            s @ np.log(t) - gammaln(s + 1).sum() - np.log(2 * np.pi * self.sd.prod())
        )

    def local(self, z):
        """Log posterior density, score and Hessian at one proposed expansion point."""
        u, v = z
        a = math.exp(-2 * v)
        r = self.t * math.exp(u + 2 * v)
        p = r / (1 + r)
        logs = np.log1p(r)
        d = self.index / a
        y = d / (1 + d)
        penalty = (z - self.loc) / self.sd
        value = (
            self.n * u
            + self.multiplicity @ np.log1p(d)
            - (a + self.s) @ logs
            - 0.5 * (penalty @ penalty)
            + self.offset
        )
        ap = (a + self.s) * p
        score = (
            np.array([self.n - ap.sum(), 2 * (self.multiplicity @ y + (a * logs - ap).sum())])
            - penalty / self.sd
        )
        r2 = ap * (1 - p)
        cross = 2 * (a * p - r2).sum()
        hess = np.array(
            [
                [-r2.sum(), cross],
                [
                    cross,
                    4 * (self.multiplicity @ (y * (1 - y)) + (a * (2 * p - logs) - r2).sum()),
                ],
            ]
        ) - np.diag(1 / self.sd**2)
        return value, score, hess

    def mode(self):
        """Use two starts and verify local curvature before changing coordinates."""

        def objective(point):
            value, grad, _ = self.local(point)
            return -value, -grad

        low, high = self.loc - 14 * self.sd, self.loc + 14 * self.sd
        u = math.log((self.n + 1) / (self.t.sum() + math.exp(-self.loc[0])))
        starts = [np.array([u, self.loc[1]]), self.loc]
        best = min(
            (
                minimize(
                    objective,
                    start,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=list(zip(low, high)),
                    options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 150},
                )
                for start in starts
            ),
            key=lambda opt: opt.fun,
        )
        point = best.x
        value, grad, h = self.local(point)
        if not (
            np.isfinite(value)
            and np.linalg.eigvalsh(-h).min() > 0
            and np.max(abs(np.linalg.solve(h, grad))) < 1e-4
        ):
            raise ArithmeticError("No stable local expansion for this panel")
        return point, np.linalg.cholesky(np.linalg.inv(-h))

    def logdensity(self, points):
        ans = np.empty(len(points))
        # Composite rules revisit the same values of log-CV on many columns.
        unique, inverse = np.unique(points[:, 1], return_inverse=True)
        shape_terms = np.empty_like(unique)
        step = max(1, 1_000_000 // max(1, len(self.index)))
        for start in range(0, len(unique), step):
            sl = slice(start, start + step)
            shape_terms[sl] = (
                np.log1p(self.index * np.exp(2 * unique[sl, None])) @ self.multiplicity
            )
        for start in range(0, len(points), 2048):
            rows = slice(start, start + 2048)
            u, v = points[rows].T
            a = np.exp(-2 * v)
            logs = np.log1p(np.exp(u + 2 * v)[:, None] * self.t)
            logrise = shape_terms[inverse[rows]]
            penalty = ((points[rows] - self.loc) / self.sd) ** 2
            ans[rows] = (
                self.n * u
                + logrise
                - a * logs.sum(axis=1)
                - logs @ self.s
                - 0.5 * penalty.sum(axis=1)
                + self.offset
            )
        return ans


@lru_cache(maxsize=12)
def _rule(order):
    """Tensor product for a bivariate standard Gaussian, with exponential correction."""
    q, w = roots_hermitenorm(order)
    grid = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    logw = np.add.outer(np.log(w), np.log(w)).ravel() + 0.5 * np.sum(grid**2, axis=1)
    return grid, logw


def _amount(values, n=None):
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 1
        or (n is not None and len(x) != n)
        or not np.isfinite(x).all()
        or np.any(x < 0)
    ):
        raise ValueError("Exposures must be nonnegative finite vectors of matching length")
    return x


@dataclass(frozen=True)
class Posterior:
    """Discrete quadrature over a continuous joint hyperposterior."""

    log_evidence: float
    mean: np.ndarray
    cv: np.ndarray
    shape: np.ndarray
    rate_parameter: np.ndarray
    weight: np.ndarray
    logweight: np.ndarray
    order: int
    rule: str
    change: float

    def summary(self):
        """Hyperparameter moments and the integration resolution."""
        m = float(self.mean @ self.weight)
        c = float(self.cv @ self.weight)
        return dict(
            mean_rate=m,
            sd_rate=math.sqrt((self.mean - m) ** 2 @ self.weight),
            mean_cv=c,
            sd_cv=math.sqrt((self.cv - c) ** 2 @ self.weight),
            log_evidence=self.log_evidence,
            order=self.order,
            rule=self.rule,
            change=self.change,
            nodes=len(self.weight),
        )

    def _batches(self, n):
        size = max(1, 400_000 // len(self.weight))
        for j in range(0, n, size):
            yield slice(j, min(j + size, n))

    def _conditional(self, s, t):
        return (s[:, None] + self.shape, t[:, None] + self.rate_parameter)

    def shrinkage(self, past_exposure):
        """Posterior mean of the population weight b/(b+T)."""
        t = _amount(past_exposure)
        out = np.empty_like(t)
        b = self.rate_parameter
        for idx in self._batches(len(t)):
            out[idx] = (b / (b + t[idx, None])) @ self.weight
        return out

    def rate(self, past, past_exposure):
        """Marginal mean and variance of the local latent rate."""
        s, t = _validate(past, past_exposure, allow_empty=True)
        m, v = np.empty_like(t), np.empty_like(t)
        for idx in self._batches(len(t)):
            shape, rate = self._conditional(s[idx], t[idx])
            level = shape / rate
            m[idx] = level @ self.weight
            v[idx] = (level / rate + (level - m[idx, None]) ** 2) @ self.weight
        return m, v

    def risk(self, past, past_exposure, threshold=None):
        """Posterior probability that the latent rate exceeds a reference.

        With no threshold the reference is the population mean at each
        corresponding posterior node. A fixed scalar or group vector is valid.
        """
        s, t = _validate(past, past_exposure, allow_empty=True)
        if threshold is not None:
            h = np.asarray(threshold, dtype=float)
            if h.ndim == 0:
                h = np.full_like(t, h)
            h = _amount(h, len(t))
        out = np.empty_like(t)
        for idx in self._batches(len(t)):
            shape, rate = self._conditional(s[idx], t[idx])
            cutoff = self.mean if threshold is None else h[idx, None]
            out[idx] = gammaincc(shape, rate * cutoff) @ self.weight
        return out

    def predict(self, past, past_exposure, future, kmax=128):
        """Predict individual counts using the observed, or zero-history, pair.

        Return population-integrated means and variances plus columns 0..kmax.
        No mass is reassigned from the remaining upper tail.
        """
        if isinstance(kmax, bool) or not isinstance(kmax, Integral) or kmax < 0:
            raise ValueError("kmax must be a nonnegative integer")
        s, t = _validate(past, past_exposure, allow_empty=True)
        f = _amount(future, len(s))
        m, v = self.rate(s, t)
        mean = f * m
        variance = mean + f * f * v
        pmf = np.zeros((len(s), int(kmax) + 1))
        pmf[f == 0, 0] = 1
        positive = np.flatnonzero(f > 0)
        # A conditional probability is at most one. The total omitted mass
        # in any PMF column is therefore below exp(-46). Log scores use all nodes.
        use = self.logweight > -46 - math.log(len(self.weight))
        weights = self.weight[use]
        for rows in self._batches(len(positive)):
            idx = positive[rows]
            shape = s[idx, None] + self.shape[use]
            rate = t[idx, None] + self.rate_parameter[use]
            q = f[idx, None] / (rate + f[idx, None])
            initial = -shape * np.log1p(f[idx, None] / rate)
            if np.min(initial) < -650:
                # A PMF starting below machine range can later become large.
                lp = initial + self.logweight[use]
                logq = np.log(q)
                pmf[idx, 0] = np.exp(lp).sum(axis=1)
                for k in range(kmax):
                    lp += np.log(shape + k) + logq - math.log(k + 1)
                    pmf[idx, k + 1] = np.exp(lp).sum(axis=1)
            else:
                p = np.exp(initial)
                pmf[idx, 0] = p @ weights
                multiplier = shape * q
                for k in range(kmax):
                    p *= multiplier
                    p *= 1 / (k + 1)
                    multiplier += q
                    pmf[idx, k + 1] = p @ weights
        return mean, variance, pmf

    def logpmf(self, past, past_exposure, future, observed):
        """Natural log probabilities at nonnegative integer observations."""
        s, t = _validate(past, past_exposure, allow_empty=True)
        f = _amount(future, len(s))
        y = np.asarray(observed, dtype=float)
        if (
            y.shape != s.shape
            or not np.isfinite(y).all()
            or np.any(y < 0)
            or np.any(y != np.floor(y))
        ):
            raise ValueError("Expected one nonnegative integer outcome per group")
        out = np.where(y == 0, 0.0, -np.inf)
        positive = np.flatnonzero(f > 0)
        for rows in self._batches(len(positive)):
            idx = positive[rows]
            shape, rate = self._conditional(s[idx], t[idx])
            score = -shape * np.log1p(f[idx, None] / rate)
            keep = y[idx] > 0
            count = y[idx[keep], None]
            score[keep] -= (
                count * np.log1p(rate[keep] / f[idx[keep], None])
                + np.log(count)
                + betaln(shape[keep], count)
            )
            out[idx] = logsumexp(score + self.logweight, axis=1)
        return out


def _segments(centre, scale, loc, sd, order):
    """Focus panels at the mode while spanning the prior scale."""
    left, right = min(loc - 12 * sd, centre - 12 * scale), max(
        loc + 12 * sd, centre + 12 * scale
    )
    x = [left, right, centre]
    step = 3.5 * scale
    while step <= max(right - centre, centre - left):
        x.extend(y for y in (centre - step, centre + step) if left < y < right)
        step *= 2
    edges = np.sort(np.unique(x))
    q, w = roots_legendre(order)
    h = np.diff(edges) / 2
    return (edges[:-1, None] + h[:, None] * (q + 1)).ravel(), np.log(h[:, None] * w).ravel()


def _quadrature(panel, expansion, order, rule):
    centre, chol = expansion
    if rule == "hermite":
        # A modest inflation covers the posterior shoulders.
        transform = 1.25 * chol
        z, weight = _rule(order)
        points = centre + z @ transform.T
        measure = weight + np.log(np.diag(transform)).sum()
    else:
        sd = np.sqrt(np.diag(chol @ chol.T))
        u, lw = _segments(centre[0], sd[0], panel.loc[0], panel.sd[0], order)
        v, vw = _segments(centre[1], sd[1], panel.loc[1], panel.sd[1], order)
        points = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
        measure = np.add.outer(vw, lw).ravel()
    logmass = panel.logdensity(points) + measure
    peak = float(logmass.max())
    relative = logmass - peak
    lognorm = float(logsumexp(relative))
    evidence = peak + lognorm
    logw = relative - lognorm
    keep = logw > -700
    if not np.isfinite(evidence) or not keep.any():
        raise ArithmeticError("No representable posterior mass")
    return evidence, points[keep], logw[keep]


def _monitor(result):
    evidence, points, logw = result
    u, v = points.T
    moments = (u, v, 2 * u, 2 * v, 2 * u + 2 * v)
    return np.array([evidence, *(logsumexp(q + logw) for q in moments)])


def fit(total, exposure, prior="wide"):
    """Fit group totals. Exclude every history belonging to an unseen group.

    Use one matched total and positive historical exposure per training group.
    The returned distribution can predict observed or wholly unobserved groups.
    """
    if not isinstance(prior, str) or prior not in PRIORS:
        raise ValueError("Unknown prior")
    s, t = _validate(total, exposure)
    panel = _Panel(s, t, PRIORS[prior])
    expansion = panel.mode()
    plans = []
    if len(s) >= 20:
        plans.append(("hermite", (17, 25, 41, 57, 81)))
    plans.append(("legendre", (12, 20, 32, 48)))
    for rule, orders in plans:
        previous = None
        for order in orders:
            result = _quadrature(panel, expansion, order, rule)
            current = _monitor(result)
            if previous is not None:
                change = float(np.max(abs(current - previous)))
                if change < 1e-9:
                    evidence, points, logw = result
                    u, v = points.T
                    return Posterior(
                        evidence,
                        np.exp(u),
                        np.exp(v),
                        np.exp(-2 * v),
                        np.exp(-2 * v - u),
                        np.exp(logw),
                        logw,
                        order,
                        rule,
                        change,
                    )
            previous = current
    raise ArithmeticError("Quadrature did not converge. Check panel scale and prior conflict.")
