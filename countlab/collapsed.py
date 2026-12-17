"""Integrate the population mean analytically, then integrate log kappa.

The rising-factorial coefficients are integers. Their logarithms enter the
finite mixture of gamma densities for the posterior of the population mean.
This reference implementation is intended for moderate total counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import log

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammaln, logsumexp, roots_legendre

from .model import (
    KAPPA,
    MIXTURES,
    PRIORS,
    history_weight,
    mixture_evidence,
    validate_panel,
)


def rising_product(counts):
    """Return the first power and exact coefficients of product_i (x)_{s_i}."""
    first = 0
    coef = [1]
    for count in counts:
        if count:
            first += 1
        for j in range(1, int(count)):
            # Multiply by x + j, keeping coefficients in ascending order.
            coef = (
                [j * coef[0]]
                + [left + j * right for left, right in zip(coef, coef[1:])]
                + [coef[-1]]
            )
    return first, coef


@lru_cache(maxsize=4)
def _kappa_rule(nodes, lower, upper):
    """Gauss-Legendre weights on log kappa include the normalised prior."""
    x, w = roots_legendre(nodes)
    radius = (upper - lower) / 2
    log_k = (lower + upper) / 2 + radius * x
    k = np.exp(log_k)
    # The Jacobian contributes one power of kappa.
    log_measure = (
        np.log(w * radius)
        + KAPPA.shape * (np.log(KAPPA.rate) + log_k)
        - KAPPA.rate * k
        - gammaln(KAPPA.shape)
    )
    return k, log_measure


@dataclass
class Component:
    """Conditional mu is gamma in each cell. Shape and rate broadcast."""

    shape: np.ndarray
    rate: np.ndarray
    k: np.ndarray
    weights: np.ndarray
    log_z: float

    @property
    def mu(self):
        return float(np.sum(self.weights * (self.shape / self.rate)))

    @property
    def kappa(self):
        return float(self.weights.sum(axis=0) @ self.k)

    def affine(self, exposure):
        """Posterior group mean equals intercept plus slope times total count."""
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("Exposure must be finite and positive")
        slope = 1 / (self.k + exposure)
        mass = self.weights.sum(axis=0)
        mass_mu = (self.weights * self.shape).sum(axis=0) / self.rate
        return np.array([mass_mu @ (self.k * slope), mass @ slope])

    def mu_cdf(self, value):
        return float(np.sum(self.weights * gammainc(self.shape, self.rate * value)))

    def predict(self):
        """New group with unit exposure, predictive bins 0 through 4 and 5+.

        The exponential tilt from a new group increases the gamma rate.
        Moment j below is the tilted expectation of (kappa * mu) ** j.
        """
        d = self.k * np.log1p(1 / self.k)
        moments = [np.exp(-self.shape * np.log1p(d / self.rate))]
        for j in range(4):
            moments.append(moments[j] * (self.shape + j) * self.k / (self.rate + d))
        probabilities = []
        for y in range(5):
            start, coef = rising_product([y])
            numerator = sum(c * moments[start + j] for j, c in enumerate(coef))
            divisor = np.exp(gammaln(y + 1)) * (1 + self.k) ** y
            probabilities.append(float(np.sum(self.weights * numerator / divisor)))
        return np.array([*probabilities, 1 - sum(probabilities)])


def fit(counts, exposure, *, nodes=256, bounds=(-15.0, 5.0)):
    """Compute all three gamma-prior posteriors and normalised log evidences."""
    s, t = validate_panel(counts, exposure)
    k, log_measure = _kappa_rule(nodes, *bounds)
    offset, coef = rising_product(s)
    degree = np.arange(offset, offset + len(coef))[:, None]
    log_coef = np.array([log(c) for c in coef])[:, None]
    # The complete group-total probability includes t_i**s_i / s_i!.
    rate_increment = k * np.log1p(t[:, None] / k).sum(axis=0)
    const = -s @ np.log1p(k / t[:, None]) - gammaln(s + 1).sum()
    common = log_measure + const + log_coef + degree * np.log(k)
    result = {}
    for name, prior in PRIORS.items():
        rate = prior.rate + rate_increment
        shape = prior.shape + degree
        log_mass = (
            common
            + prior.shape * np.log(prior.rate)
            - gammaln(prior.shape)
            + gammaln(shape)
            - shape * np.log(rate)
        )
        log_z = float(logsumexp(log_mass))
        result[name] = Component(shape, rate, k, np.exp(log_mass - log_z), log_z)
    return result


def components(fit_result, name):
    """Probabilities for averaging conditional posterior functionals."""
    if name in PRIORS:
        return {name: 1.0}
    log_bf = fit_result["historical"].log_z - fit_result["weak"].log_z
    w = history_weight(log_bf, MIXTURES[name])
    return {"weak": 1 - w, "historical": w}


def log_evidence(fit_result, name):
    if name in PRIORS:
        return fit_result[name].log_z
    return float(
        mixture_evidence(
            fit_result["weak"].log_z,
            fit_result["historical"].log_z,
            MIXTURES[name],
        )
    )


def average(fit_result, name, functional):
    """Average a posterior expectation over components using posterior weights."""
    return sum(
        weight * functional(fit_result[key])
        for key, weight in components(fit_result, name).items()
    )


def mu_quantile(fit_result, name, probability):
    """Invert the mixture CDF, keeping thresholds separate from posterior means."""
    if not 0 < probability < 1:
        raise ValueError("Quantile probability must lie in (0, 1)")

    def equation(value):
        return average(fit_result, name, lambda atom: atom.mu_cdf(value)) - probability

    high = 1.0
    while equation(high) < 0:
        high *= 2
    return brentq(equation, 0, high)
