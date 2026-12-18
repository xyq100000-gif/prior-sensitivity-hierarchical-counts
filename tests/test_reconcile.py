"""Independent checks of count allocation, its moments and the joint log score."""

from math import comb, exp, fsum, prod
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import betabinom, binom, dirichlet_multinomial, multinomial, nbinom

from ratepanel import direct_sum, reconcile
from ratepanel.data import K


def triples(s):
    for i in range(s + 1):
        for j in range(s - i + 1):
            yield i, j, s - i - j


class AllocationTests(unittest.TestCase):
    def test_all_small_compositions_by_counting(self):
        """Use integer counts of sequences or combinations with repetition."""
        weights = (1, 3, 4)
        p = np.array(weights) / 8
        q = np.array([1, 0, 3, 4, 0, 2, 1, 5]) / 16
        for c in (None, 8):
            marginal = np.zeros((3, K + 1))
            for s, mass in enumerate(q):
                total = 0.0
                for y in triples(s):
                    if c is None:
                        ways = comb(s, y[0]) * comb(s - y[0], y[1])
                        prob = ways * prod(w**k for w, k in zip(weights, y)) / 8**s
                    else:
                        ways = prod(comb(w + k - 1, k) for w, k in zip(weights, y))
                        prob = ways / comb(8 + s - 1, s)
                    self.assertAlmostEqual(
                        exp(reconcile.vector_log(y, p, c)), prob, places=13
                    )
                    total += prob
                    marginal[np.arange(3), y] += mass * prob
                self.assertAlmostEqual(total, 1.0, places=13)
            forecast = reconcile.allocate(q, p, c)
            k = np.arange(K + 1)
            mean = marginal @ k
            assert_allclose(forecast.pmf, marginal, atol=2e-14, rtol=0)
            assert_allclose(forecast.mean, mean, rtol=1e-13)
            assert_allclose(forecast.var, marginal @ k**2 - mean**2, rtol=1e-13)

    def test_sparse_totals_above_the_grid(self):
        """Compare with full-support mixtures including the unreported upper tail."""
        q = np.zeros(901)
        q[[0, 2, 72, 128, 129, 172, 900]] = [0.03, 0.17, 0.15, 0.20, 0.05, 0.25, 0.15]
        p = np.array([1e-8, 0.0001, 0.99989999])
        k = np.arange(len(q))
        u = p[:, None]
        for c in (None, 0.015, 5.75, 1e4):
            reference = np.zeros((len(p), len(k)))
            for s in np.flatnonzero(q):
                if c is None:
                    component = binom.pmf(k, s, u)
                else:
                    component = betabinom.pmf(k, s, c * u, c * (1 - u))
                reference += q[s] * component
            forecast = reconcile.allocate(q, p, c)
            self.assertLess(forecast.pmf[-1].sum(), 0.7)
            self.assertAlmostEqual(forecast.mean.sum(), q @ k, places=10)
            assert_allclose(forecast.pmf, reference[:, : K + 1], atol=2e-10, rtol=0)
            assert_allclose(forecast.mean, reference @ k, rtol=2e-9)
            variance = (reference * (k - forecast.mean[:, None]) ** 2).sum(1)
            assert_allclose(forecast.var, variance, rtol=2e-9)
            chance, excess = forecast.tails(np.full(len(p), K))
            assert_allclose(chance, reference[:, K:].sum(1), atol=2e-10, rtol=0)
            assert_allclose(excess, reference @ np.maximum(k - K + 1, 0), atol=2e-8, rtol=0)

    def test_single_event_does_not_depend_on_concentration(self):
        """Large c used to lose precision when subtracting log-gamma values."""
        p = np.array([0.5, 0.3, 0.2])
        for c in (None, 0.001, 11, 1e13):
            logs = [reconcile.vector_log(y, p, c) for y in np.eye(3, dtype=int)]
            assert_allclose(logs, np.log(p), rtol=1e-13)
            forecast = reconcile.allocate([0.75, 0.25], p, c)
            m = 0.25 * p
            assert_allclose(forecast.pmf[:, :2], np.column_stack([1 - m, m]), rtol=1e-13)
            assert_allclose(forecast.var, m * (1 - m), rtol=1e-13)

    def test_joint_score_with_uneven_shares_and_fractional_shapes(self):
        y = np.array([1, 53, 11, 137])
        p = np.array([1e-7, 0.1, 0.25, 0.6499999])
        s = int(y.sum())
        expected = multinomial.logpmf(y, s, p)
        self.assertAlmostEqual(reconcile.vector_log(y, p), expected, places=10)
        for c in (0.03, 7.25, 5000):
            expected = dirichlet_multinomial.logpmf(y, c * p, s)
            self.assertAlmostEqual(reconcile.vector_log(y, p, c), expected, places=8)

    def test_batched_laws_and_area_order(self):
        p = np.arange(1, 34, dtype=float)
        p /= p.sum()
        laws = np.zeros((2, 173))
        laws[0, [0, 13]] = [0.1, 0.9]
        laws[1, [17, 172]] = [0.75, 0.25]
        for c in (None, 41.5):
            batch = reconcile.alternatives(laws, p, c)
            self.assertEqual(len(batch), 2)
            for q, forecast in zip(laws, batch):
                reverse = reconcile.allocate(q, p[::-1], c)
                assert_allclose(forecast.mean, reverse.mean[::-1], rtol=1e-13)
                assert_allclose(forecast.var, reverse.var[::-1], rtol=1e-13)
                assert_allclose(forecast.pmf, reverse.pmf[::-1], atol=1e-13, rtol=0)

    def test_reject_invalid_inputs(self):
        p = [0.5, 0.5]
        q = [0.75, 0.25]
        for bad in ([1], [1, 0], [0.5, 0.4], [1.1, -0.1], [np.nan, 0.5]):
            with self.assertRaises(ValueError):
                reconcile.allocate(bad, p)
        for bad in ([1], [0, 1], [0.1, 0.8], [np.nan, 0.1]):
            with self.assertRaises(ValueError):
                reconcile.allocate(q, bad)
        for bad in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                reconcile.allocate(q, p, bad)
        for bad in ([1], [-1, 2], [1.5, 0.5]):
            with self.assertRaises(ValueError):
                reconcile.vector_log(bad, p)
        for bad in ([1], [0, 2], [0.01, 0.01]):
            with self.assertRaises(ValueError):
                reconcile.concentration(bad, p)


class ShareAndShockTests(unittest.TestCase):
    def test_trace_match_by_numerical_differentiation(self):
        p = np.array([0.05, 0.2, 0.75])
        a = np.array([3.2, 4.5, 10.0])

        def shares(change):
            means = p * (1 + change)
            return means / means.sum()

        h = 1e-5
        jac = np.column_stack([(shares(d) - shares(-d)) / (2 * h) for d in h * np.eye(3)])
        trace = np.trace(jac @ np.diag(1 / a) @ jac.T)
        unit = np.trace(np.diag(p) - np.outer(p, p))
        assert_allclose(reconcile.concentration(a, p), unit / trace - 1, rtol=1e-9)

    def test_nearly_single_area_uses_both_sources_of_variance(self):
        for tiny in (1e-6, 1e-10, 2.0**-32):
            p = np.array([1 - tiny, tiny])
            exact = 1 / (2 * p.prod()) - 1
            for order in (p, p[::-1]):
                assert_allclose(reconcile.concentration(np.ones(2), order), exact, rtol=2e-14)

    def test_common_gamma_rate_gives_an_exact_factorisation(self):
        """The exact concentration and the first-order trace match differ by one."""
        a = np.array([2.0, 6.0, 10.0])
        p = a / a.sum()
        y = np.array([0, 3, 8])
        joint = reconcile.mixture_log(y, a, 1.75 * a, 0, False)
        total = nbinom.logpmf(y.sum(), a.sum(), 1 / 2.75)
        conditional = reconcile.vector_log(y, p, a.sum())
        self.assertAlmostEqual(joint, total + conditional, places=11)
        self.assertAlmostEqual(reconcile.concentration(a, p), a.sum() - 1, places=11)

    def test_joint_masses_sum_to_each_convolved_total(self):
        a = np.array([1.5, 2.1, 5.7])
        mu = np.array([0.1, 2.0, 3.0])
        totals = direct_sum.distribution(a, mu, 0.08, 5)
        for shared, q in zip((False, True), totals):
            for s, mass in enumerate(q):
                summed = fsum(
                    exp(reconcile.mixture_log(np.array(y), a, mu, 0.08, shared))
                    for y in triples(s)
                )
                self.assertAlmostEqual(summed, mass, places=13)
