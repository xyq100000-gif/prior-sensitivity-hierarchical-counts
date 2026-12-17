"""Numerical integration in sqrt(mu) and log(kappa * mu).

This solver uses negative-binomial probabilities rather than expanding a
polynomial. Equal-exposure panels share a projection matrix in the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincc, gammaln, logsumexp, roots_legendre
from scipy.stats import gamma, nbinom

from .model import KAPPA, PRIORS, validate_panel


@dataclass
class Batch:
    """All arrays are indexed by panel. Each row of bins has six entries."""

    log_z: np.ndarray
    mu: np.ndarray
    kappa: np.ndarray
    bins: np.ndarray


class Grid:
    """A deterministic product rule. Rows index log shape and columns index root mean."""

    def __init__(self, nodes=256, *, upper=8.0, limits=(-24.0, 8.0)):
        x, w = roots_legendre(nodes)
        u = (x + 1) * upper / 2
        step = (limits[1] - limits[0]) / nodes
        v = limits[0] + (np.arange(nodes) + 0.5) * step
        self.mu = u**2
        self.alpha = np.exp(v[:, None])
        self.kappa = self.alpha / self.mu
        # Changing from (u,v) to (mu,kappa) contributes 2*u*kappa.
        base = np.log(w * upper / 2 * step * 2 * u * self.kappa)
        base += gamma.logpdf(self.kappa, KAPPA.shape, scale=1 / KAPPA.rate)
        self.log_prior = {
            name: base + gamma.logpdf(self.mu, h.shape, scale=1 / h.rate)
            for name, h in PRIORS.items()
        }
        all_priors = np.stack(list(self.log_prior.values()))
        self.envelope = logsumexp(all_priors, axis=0)
        relative = np.exp(all_priors - self.envelope)
        k = self.kappa
        marginal = nbinom(self.alpha, k / (k + 1))
        pmf = [marginal.pmf(y) for y in range(5)] + [marginal.sf(4)]
        moments = np.stack(
            [np.ones_like(k), np.broadcast_to(self.mu, k.shape), k, *pmf]
        )
        # One matrix multiplication for all three priors and all functionals.
        projection = relative[:, None] * moments[None]
        self.projection = projection.reshape(len(PRIORS) * len(moments), -1).T.copy()

    def loglik(self, counts, exposure):
        """Log likelihood with each observed total and its own exposure."""
        s, t = validate_panel(counts, exposure)
        out = np.zeros_like(self.kappa)
        for e in np.unique(t):
            values = s[t == e]
            # Gamma ratios depend on the shape only, so use a single column.
            out += np.sum(gammaln(self.alpha + values) - gammaln(self.alpha), axis=1)[
                :, None
            ]
            out -= len(values) * self.alpha * np.log1p(e / self.kappa)
            out -= values.sum() * np.log1p(self.kappa / e)
            out -= gammaln(values + 1).sum()
        return out

    def posterior(self, counts, exposure):
        likelihood = self.loglik(counts, exposure)
        result = {}
        for name, prior in self.log_prior.items():
            log_mass = likelihood + prior
            log_z = float(logsumexp(log_mass))
            result[name] = (log_z, np.exp(log_mass - log_z))
        return result

    def superiority(self, s_a, t_a, s_b, t_b):
        """Conditional probability that rate A exceeds rate B at each node."""
        ratio = (self.kappa + t_a) / (2 * self.kappa + t_a + t_b)
        return betaincc(self.alpha + s_a, self.alpha + s_b, ratio)

    def panels(self, counts, exposure, batch_size=24):
        """Predict for many independent, equal-exposure training panels.

        The prior envelope stabilises shared integration. Absolute log
        probabilities retain all likelihood and prior normalising constants.
        """
        y = np.asarray(counts)
        if y.ndim != 2 or not y.size or y.dtype.kind not in "iu" or (y < 0).any():
            raise ValueError("Expected a nonempty matrix of nonnegative integer totals")
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("A common positive exposure is required")
        k = self.kappa
        alpha = self.alpha
        lookup = gammaln(alpha.T + np.arange(y.max() + 1)[:, None]) - gammaln(alpha.T)
        shape_term = np.array([lookup[row].sum(axis=0) for row in y])
        fixed = self.envelope - y.shape[1] * alpha * np.log1p(exposure / k)
        per_event = -np.log1p(k / exposure)
        total = y.sum(axis=1)
        log_fact = gammaln(y + 1).sum(axis=1)
        output = []
        for left in range(0, len(y), batch_size):
            idx = slice(left, left + batch_size)
            values = fixed + total[idx, None, None] * per_event
            values += shape_term[idx, :, None]
            peak = values.max(axis=(1, 2))
            values -= peak[:, None, None]
            np.exp(values, out=values)
            projected = values.reshape(len(values), -1) @ self.projection
            moments = projected.reshape(len(values), len(PRIORS), -1)
            if not (moments[:, :, 0] > 0).all():
                raise FloatingPointError("A prior has no representable posterior mass")
            moments[:, :, 1:] /= moments[:, :, :1]
            moments[:, :, 0] = (
                np.log(moments[:, :, 0]) + (peak - log_fact[idx])[:, None]
            )
            output.append(moments)
        whole = np.vstack(output)
        if not np.isfinite(whole).all():
            raise FloatingPointError("Non-finite numerical integral")
        return {
            name: Batch(whole[:, j, 0], whole[:, j, 1], whole[:, j, 2], whole[:, j, 3:])
            for j, name in enumerate(PRIORS)
        }
