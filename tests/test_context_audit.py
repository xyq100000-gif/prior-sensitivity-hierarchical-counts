"""Independent synthetic checks of cutoffs, cold-start isolation and count laws."""

import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import nbinom

from ratepanel.context import context, estimate, objective
from ratepanel.data import FIRST, K, Panel
from ratepanel.distribution import Prediction, gamma_predict, pit
from ratepanel.models import cold, fold_indices, forecast

EVENTS = ("y", "all", "rural", "fast", "motorway")


def sample():
    rng = np.random.default_rng(1871)
    years = np.arange(FIRST, 2019)
    n = 30
    codes = tuple(("E09" if i % 6 == 0 else "X") + str(i) for i in range(n))
    country = tuple(("England", "Wales", "Scotland")[i % 3] for i in range(n))
    length = rng.integers(100, 2001, (len(years), n))
    e = rng.uniform(0.35, 2.5, (len(years), n))
    y = rng.poisson(5 * e * rng.gamma(6, 1 / 6, size=n))
    events = y + rng.poisson(100 * e)
    composition = [rng.binomial(events, r) for r in (0.4, 0.2, 0.1)]
    return Panel(codes, codes, country, years, y, e, length, events, *composition)


def penalty(theta):
    return (
        0.5 * theta[0] ** 2
        + 2 * np.dot(theta[1:-1], theta[1:-1])
        + (0.5 / 1.5**2) * (theta[-1] - math.log(10)) ** 2
    )


def integrated_objective(theta, counts, offset, design):
    """Numerically integrate the conditional Poisson law against each gamma density."""
    a = math.exp(theta[-1])
    v = penalty(theta)
    for k, t, row in zip(counts, offset, design, strict=True):
        b = a * math.exp(-row @ theta[:-1])
        normal = a * math.log(b) - math.lgamma(a) + k * math.log(t) - math.lgamma(k + 1)

        def integrand(z):
            return math.exp(normal + (a + k - 1) * math.log(z) - (b + t) * z)

        value, _ = quad(integrand, 0, np.inf, epsabs=1e-14, epsrel=1e-12)
        v -= math.log(value)
    return v


class ContextAudit(unittest.TestCase):
    def test_prefix_ends_two_years_before_target(self):
        panel = sample()
        target = int(panel.year[-1])
        h = panel.history(target)
        self.assertEqual(h.year[-1], target - 2)
        self.assertEqual(panel.history(target, 1).year[-1], target - 1)
        replacements = {}
        for key in (*EVENTS, "e", "length"):
            a = getattr(panel, key).copy()
            a[-2:] = a[-2:] * 4 + 7
            replacements[key] = a
            self.assertTrue(getattr(h, key).flags.owndata)
            self.assertFalse(getattr(h, key).flags.writeable)
            np.testing.assert_array_equal(getattr(h, key), getattr(panel, key)[:-2])
        changed = replace(panel, **replacements)
        other = changed.history(target)
        self.assertFalse(
            np.array_equal(changed.history(target, 1).y, panel.history(target, 1).y)
        )
        methods = (
            "pooled",
            "direct",
            "intercept",
            "inventory",
            "roads",
            "recent",
            "history",
            "trend",
        )
        before = forecast(h, h.e[-1], methods)
        after = forecast(other, other.e[-1], methods)
        for key in methods:
            for attr in ("mean", "var", "pmf"):
                np.testing.assert_array_equal(
                    getattr(before[key], attr), getattr(after[key], attr)
                )

    def test_withheld_collision_histories_do_not_affect_their_fold(self):
        h = sample().history(2018)
        groups = fold_indices(h.codes)
        held = groups == 2
        changes = {}
        for key in EVENTS:
            a = getattr(h, key).copy()
            a[:, held] = a[:, held] * 3 + 4
            changes[key] = a
        altered = replace(h, **changes)
        methods = ("pooled", "intercept", "inventory", "roads", "recent")
        before = cold(h, h.e[-1], methods, groups)
        after = cold(altered, h.e[-1], methods, groups)
        for key in methods:
            for attr in ("mean", "var", "pmf"):
                np.testing.assert_array_equal(
                    getattr(before[key], attr)[held], getattr(after[key], attr)[held]
                )
        # The same altered areas do contribute when scoring a different fold.
        self.assertGreater(
            abs(before["pooled"].mean[~held] - after["pooled"].mean[~held]).max(), 0
        )
        with self.assertRaises(ValueError):
            context(h, h.e[-1], ~held, extra=True)

    def test_user_supplied_fold_assignment(self):
        h = sample().history(2018)
        group = fold_indices(h.codes)
        methods = ("pooled",)
        reference = cold(h, h.e[-1], methods)["pooled"]
        via_list = cold(h, h.e[-1], methods, group.tolist())["pooled"]
        np.testing.assert_array_equal(reference.pmf, via_list.pmf)
        missing = group.astype(float)
        missing[0] = np.nan
        for bad in (missing, group[:-1], group[:, None], np.zeros_like(group)):
            with self.assertRaises(ValueError):
                cold(h, h.e[-1], methods, bad)

    def test_report_composition_does_not_overlap_likelihood_years(self):
        h = sample().history(2018)
        changes = {}
        for key in EVENTS[1:]:
            a = getattr(h, key).copy()
            a[-5:] = a[-5:] * 4 + 2
            changes[key] = a
        y = h.y.copy()
        y[:-5] = 0
        changed = replace(h, y=y, **changes)
        before = forecast(h, h.e[-1], ("history",))["history"]
        after = forecast(changed, h.e[-1], ("history",))["history"]
        np.testing.assert_array_equal(before.pmf, after.pmf)

    def test_cold_posterior_and_standardisation(self):
        h = sample().history(2018)
        train = fold_indices(h.codes) != 1
        held = ~train
        a, b, x, fit = context(h, h.e[-1], train)
        rates = (h.y[:, train].sum(1) + 0.5) / h.e[:, train].sum(1)
        level = (rates[-1] ** 4 * rates[-2] ** 2 * rates[-3]) ** (1 / 7)
        np.testing.assert_allclose(x, level * h.e[-1])
        np.testing.assert_allclose(a[held], fit.shape)
        np.testing.assert_allclose(b[held], fit.shape / fit.mean[held])
        np.testing.assert_allclose(a[train], fit.shape + h.y[:, train].sum(0))
        np.testing.assert_allclose(
            b[train], fit.shape / fit.mean[train] + rates @ h.e[:, train]
        )
        # Withheld road features may affect their own prediction but not the fit.
        e, length = h.e.copy(), h.length.copy()
        e[:, held] *= 4
        length[:, held] *= 2
        changed = replace(h, e=e, length=length)
        _, _, _, other = context(changed, h.e[-1], train)
        np.testing.assert_allclose(fit.coefficients, other.coefficients, atol=1e-10)
        self.assertAlmostEqual(fit.shape, other.shape, places=9)

    def test_slope_extrapolation_uses_the_forecast_horizon(self):
        h = sample().history(2018)
        g = (h.y.sum(1) + 0.5) / h.e.sum(1)
        w = np.array([1.0, 2.0, 4.0]) / 7
        centre = np.dot(np.array([-2, -1, 0]), w)
        log_anchor = np.dot(np.log(g[-3:]), w)
        trend = np.clip(np.dot(np.arange(-2, 3), np.log(g[-5:])) / 10, -0.08, 0.08)
        for horizon in (1, 2):
            _, _, x, _ = context(
                h, h.e[-1], np.ones(len(h.codes), bool), level="slope", horizon=horizon
            )
            expected = h.e[-1] * np.exp(log_anchor + trend * (horizon - centre))
            np.testing.assert_allclose(x, expected, rtol=1e-12)

    def test_marginal_likelihood_and_gradient_against_quadrature(self):
        counts = np.array([0, 1, 5, 3, 8, 4, 7, 2])
        t = np.array([0.3, 0.7, 1.5, 2.0, 4.0, 3.0, 5.1, 1.1])
        X = np.column_stack([np.ones(len(t)), np.linspace(-1, 1, len(t))])
        theta = np.array([0.2, -0.15, math.log(4.0)])
        value, derivative = objective(theta, counts, t, X)
        verify = lambda z: integrated_objective(z, counts, t, X)
        self.assertAlmostEqual(value, verify(theta), places=10)
        step = 1e-5
        numerical = [
            (verify(theta + d) - verify(theta - d)) / (2 * step) for d in step * np.eye(3)
        ]
        np.testing.assert_allclose(derivative, numerical, atol=1e-7, rtol=1e-7)

    def test_independent_negative_binomial_fit(self):
        rng = np.random.default_rng(301)
        X = np.column_stack([np.ones(40), rng.uniform(-1, 1, (40, 2))])
        offset = rng.uniform(0.5, 14, 40)
        counts = rng.poisson(
            offset * np.exp(X @ np.array([0.2, -0.4, 0.55])) * rng.gamma(4, 0.25, size=40)
        )
        keep = np.arange(40) % 5 != 0
        fitted = estimate(counts, offset, X, keep)

        def check(theta):
            a = np.exp(theta[-1])
            mu = offset[keep] * np.exp(X[keep] @ theta[:-1])
            return penalty(theta) - nbinom.logpmf(counts[keep], a, a / (a + mu)).sum()

        result = minimize(
            check,
            np.array([0.0, 0.3, -0.2, 1.0]),
            method="BFGS",
            jac="3-point",
            options={"gtol": 1e-6},
        )
        self.assertLess(np.linalg.norm(result.jac, np.inf), 2e-5)
        candidate = np.r_[fitted.coefficients, np.log(fitted.shape)]
        np.testing.assert_allclose(candidate, result.x, atol=2e-5, rtol=0)
        self.assertAlmostEqual(check(candidate), result.fun, places=8)

    def test_discrete_intervals_and_inclusive_tail(self):
        a = np.array([0.5, 2.5, 9.0, 35.0])
        b = np.array([5.0, 4.0, 2.0, 1.0])
        x = np.array([0.1, 1.0, 1.4, 1.1])
        model = gamma_predict(a, b, x)
        q = np.array([3, 3, 7, 46])
        ps = b / (b + x)
        law = nbinom(a, ps)
        lo, hi, mass = model.intervals()
        np.testing.assert_array_equal(lo, law.ppf(0.05))
        np.testing.assert_array_equal(hi, law.ppf(0.95))
        np.testing.assert_allclose(mass, law.cdf(hi) - law.cdf(lo - 1), atol=1e-12)
        self.assertEqual((lo[0], hi[0]), (0, 0))
        self.assertGreater(mass[0], 0.98)
        p, excess = model.tails(q)
        np.testing.assert_allclose(p, law.sf(q - 1), atol=1e-12)
        target = law.mean() * nbinom.sf(q - 2, a + 1, ps) - (q - 1) * law.sf(q - 1)
        np.testing.assert_allclose(excess, target, atol=2e-12)

    def test_tail_bucket_and_randomised_pit(self):
        p = np.zeros((1, K + 1))
        p[0, 0] = 0.96
        high = K + 15
        model = Prediction(np.array([0.04 * high]), np.array([0.04 * 0.96 * high**2]), p)
        values = model.metrics(np.array([0]), np.array([K]))
        self.assertAlmostEqual(values["expected_coverage"][0], 0.96)
        # The recorded RPS scores the single residual bucket above K.
        self.assertAlmostEqual(values["rps"][0], (K + 1) * 0.04**2)
        probability, excess = model.tails(np.array([K]))
        self.assertAlmostEqual(probability[0], 0.04)
        self.assertAlmostEqual(excess[0], 0.04 * (high - K + 1))
        weights = np.array([0.1, 0.3, 0.6])
        p = np.zeros((3, K + 1))
        p[:, :3] = weights
        law = Prediction(np.full(3, 1.5), np.full(3, 0.45), p)
        allocation = pit(law, np.arange(3), bins=10)
        np.testing.assert_allclose(allocation.sum(1), 1.0)
        np.testing.assert_allclose(weights @ allocation, 0.1, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
