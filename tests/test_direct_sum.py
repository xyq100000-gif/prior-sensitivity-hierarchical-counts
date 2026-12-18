"""Analytical checks for direct count convolution with separate and common shocks."""

from fractions import Fraction
from math import comb, fsum
from unittest import TestCase

import numpy as np
from scipy.special import betainc

from ratepanel.direct_sum import distribution


def exact_pair(limit):
    """Two integer shapes, rational CV and exact enumeration of all shock pairs."""
    nodes = [(Fraction(comb(16, k), 2**16), Fraction(k + 8, 16)) for k in range(17)]

    def mass(a, mean, j):
        return comb(a + j - 1, j) * (a / (a + mean)) ** a * (mean / (a + mean)) ** j

    def total(x, y, n):
        return sum(mass(1, 2 * x, j) * mass(3, 5 * y, n - j) for j in range(n + 1))

    independent, shared = [], []
    for n in range(limit + 1):
        independent.append(
            float(sum(p * q * total(x, y, n) for p, x in nodes for q, y in nodes))
        )
        shared.append(float(sum(p * total(x, x, n) for p, x in nodes)))
    return independent, shared


class DirectSumTests(TestCase):
    def test_exact_rational_enumeration_and_no_tail_bucket(self):
        got = distribution([1, 3], [2, 5], 0.125, 5)
        for p, truth in zip(got, exact_pair(5)):
            np.testing.assert_allclose(p, truth, atol=2e-15, rtol=0)
            self.assertLess(p.sum(), 0.6)
        self.assertGreater(got[1][0], got[0][0])

    def test_common_success_probability(self):
        # With CV zero and equal mean/shape ratios, shapes add exactly.
        p, q = distribution([1.5, 2.5, 3], [3, 5, 6], 0, 64)
        truth = [comb(j + 6, 6) * (1 / 3) ** 7 * (2 / 3) ** j for j in range(65)]
        np.testing.assert_allclose(p, truth, rtol=2e-13, atol=5e-16)
        np.testing.assert_array_equal(p, q)
        self.assertFalse(np.shares_memory(p, q))

    def test_heavy_tail_and_limit_zero(self):
        p, _ = distribution([0.35], [11], 0, 17)
        self.assertAlmostEqual(p.sum(), betainc(0.35, 18, 0.35 / 11.35), places=13)
        small = distribution([1, 3], [2, 5], 0.125, 0)
        for got, truth in zip(small, exact_pair(0)):
            self.assertEqual(got.shape, (1,))
            self.assertAlmostEqual(got[0], truth[0], places=14)

    def test_large_mode_survives_underflow_at_zero(self):
        # p(0)=2**(-2000) rounds to zero, while p(2000) is material.
        p, _ = distribution([2000], [2000], 0, 4096)
        self.assertAlmostEqual(p[2000], comb(3999, 2000) / (2**4000), delta=5e-14)
        self.assertAlmostEqual(fsum(p), 1.0, delta=5e-12)

    def test_single_active_area_and_zero_multiplier(self):
        for p in distribution([1, 2], [0, 0], 0.25, 6):
            np.testing.assert_array_equal(p, [1, 0, 0, 0, 0, 0, 0])
        p, q = distribution([0.8, 1, 3], [0, 2, 0], 0.25, 32)
        # The first node has multiplier zero. Its full mass is at j=0.
        truth = fsum(comb(16, k) / (2**16 * (1 + k / 4)) for k in range(17))
        self.assertAlmostEqual(p[0], truth, places=14)
        np.testing.assert_allclose(p, q, atol=1e-15, rtol=0)

    def test_total_moments_and_permutation(self):
        a = np.array([3.1, 1.4, 11.0, 0.7])
        m = np.array([21.0, 6.0, 12.0, 1.0])
        cv = 0.2
        full = distribution(a, m, cv, 2048)
        prefix = distribution(a[::-1], m[::-1], cv, 60)
        j = np.arange(2049)
        common = m.sum() + (1 + cv**2) * np.sum(m**2 / a)
        for p, shorter, extra in zip(full, prefix, (np.sum(m**2), m.sum() ** 2)):
            self.assertTrue(np.all(p >= 0))
            self.assertAlmostEqual(p.sum(), 1, delta=1e-12)
            self.assertAlmostEqual(j @ p, m.sum(), delta=1e-10)
            self.assertAlmostEqual((j - m.sum()) ** 2 @ p, common + cv**2 * extra, delta=1e-9)
            np.testing.assert_allclose(p[:61], shorter, atol=1e-14, rtol=0)

    def test_invalid_inputs(self):
        for a, m in (
            ([], []),
            ([1], [1, 2]),
            ([0], [1]),
            ([1], [-1]),
            ([np.nan], [1]),
            ([1], [np.inf]),
            ([[1]], [[1]]),
        ):
            with self.assertRaises(ValueError):
                distribution(a, m, 0, 10)
        for cv in (-0.1, 0.251, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                distribution([1], [1], cv, 10)
        for limit in (-1, 1.2, True):
            with self.assertRaises(ValueError):
                distribution([1], [1], 0, limit)
