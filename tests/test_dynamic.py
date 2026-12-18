"""Synthetic-only checks against independent latent-state integrations."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_hermitenorm

from ratepanel.dynamic import MODES, predict


def integrate_two_years(y, e, future, mode, h):
    """Integrate latent variables directly without a forward filter or rate grid."""
    rho, extra = {
        "fixed": (1, 0),
        "slow": (0.98, 0),
        "fast": (0.90, 0),
        "diffuse": (0.98, 0.20),
    }[mode]
    g = (y.sum(axis=1) + 0.5) / e.sum(axis=1)
    anchor = (g[0] * g[1] ** 2) ** (1 / 3)
    x, w = roots_hermitenorm(64)
    w /= math.sqrt(2 * math.pi)
    z0 = -0.125 + 0.5 * x[:, None, None]
    z1 = -0.125 + rho * (z0 + 0.125) + 0.5 * math.sqrt(1 - rho * rho) * x[None, :, None]
    v = 0.25 * (1 - rho ** (2 * h)) + h * extra**2
    z2 = -0.125 + rho**h * (z1 + 0.125) - 0.5 * h * extra**2 + math.sqrt(v) * x[None, None, :]
    weight = w[:, None, None] * w[None, :, None] * w[None, None, :]
    for t, z in enumerate((z0, z1)):
        rate = e[t, 0] * g[t] * np.exp(z)
        weight *= np.exp(-rate) * rate ** int(y[t, 0])
    weight /= weight.sum()
    rate = future[0] * anchor * np.exp(z2)
    mean = np.sum(weight * rate)
    var = mean + np.sum(weight * rate**2) - mean**2
    mass = [np.sum(weight * np.exp(-rate) * rate**k) / math.factorial(k) for k in (0, 2, 8)]
    return np.array([mean, var, *mass])


class TestDynamic(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[0, 3, 4], [6, 2, 4]])
        self.e = np.array([[0.45, 0.9, 0.7], [0.55, 1.0, 0.85]])
        self.target = np.array([0.8, 1.0, 0.1])

    def test_independent_three_dimensional_quadrature(self):
        for mode in MODES:
            for h in (1, 2):
                with self.subTest(mode=mode, horizon=h):
                    ref = integrate_two_years(self.y, self.e, self.target, mode, h)
                    m, v, p = predict(self.y, self.e, self.target, mode, h, 8)
                    np.testing.assert_allclose(
                        [m[0], v[0], *p[0, [0, 2, 8]]], ref, rtol=2e-9, atol=2e-11
                    )

    def test_concentrated_posterior_against_adaptive_integral(self):
        y = np.tile([1250, 1000], (4, 1))
        e = np.ones_like(y)
        m, _, _ = predict(y, e, [0.1, 0.1], "fixed", kmax=2)
        baseline = (2250 + 0.5) / 2
        s = 5000
        location = math.log(s / (4 * baseline))

        def integrate(power):
            def function(u):
                z = location + u / math.sqrt(s)
                delta = z - location
                return math.exp(
                    s * (delta - math.expm1(delta)) - 2 * (z + 0.125) ** 2 + power * z
                )

            return quad(function, -32, 32, epsabs=1e-12)[0]

        expected = 0.1 * baseline * integrate(1) / integrate(0)
        self.assertAlmostEqual(m[0], expected, places=9)

    def test_extra_forecast_variance_and_exposure_units(self):
        for h in (1, 2):
            m, v, p = predict(self.y, self.e, self.target, "slow", h, 22)
            a, b, _ = predict(self.y, self.e, self.target, "diffuse", h, 22)
            np.testing.assert_allclose(a, m, rtol=1e-10)
            expected = m + math.exp(0.04 * h) * (v - m + m * m) - m * m
            np.testing.assert_allclose(b, expected, rtol=1e-10)
            self.assertTrue(np.all(b > v))
            scaled = predict(self.y, 1000 * self.e, 1000 * self.target, "slow", h, 22)
            for x, z in zip((m, v, p), scaled, strict=True):
                np.testing.assert_allclose(x, z, rtol=1e-11, atol=1e-12)

    def test_recent_changes_and_mean_reversion(self):
        y = np.array([[0, 9], [1, 8], [1, 8], [8, 1], [8, 1], [9, 0]])
        e = np.ones_like(y)
        fixed = predict(y, e, [1, 1], "fixed", 1)[0]
        self.assertAlmostEqual(*fixed)
        for mode in ("slow", "fast"):
            a = predict(y, e, [1, 1], mode, 1)[0]
            b = predict(y, e, [1, 1], mode, 2)[0]
            self.assertGreater(a[0] / a[1], b[0] / b[1])
            self.assertGreater(b[0], b[1])

    def test_truncation_and_zero_target(self):
        target = np.array([0.1, 0.3, 0])
        for mode in MODES:
            m, v, p = predict(self.y, self.e, target, mode, 2, 128)
            self.assertEqual((m.shape, v.shape, p.shape), ((3,), (3,), (3, 129)))
            self.assertTrue((p >= 0).all())
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-10, rtol=0)
            k = np.arange(129)
            np.testing.assert_allclose(p @ k, m, atol=1e-9)
            np.testing.assert_allclose(p @ (k * k) - m * m, v, atol=1e-8)
            np.testing.assert_array_equal(p[2], (k == 0))
            self.assertEqual((m[2], v[2]), (0, 0))
            _, _, small = predict(self.y, self.e, target, mode, 2, 0)
            np.testing.assert_allclose(small, p[:, :1], atol=1e-12)
            self.assertLess(small[0, 0], 1)

    def test_same_history_with_different_exposure_scenarios(self):
        for mode in MODES:
            m, v, p = predict(self.y, self.e, self.target, mode)
            target = self.target.copy()
            target[1] *= 2
            new, _, table = predict(self.y, self.e, target, mode)
            self.assertAlmostEqual(new[1], 2 * m[1])
            np.testing.assert_array_equal(p[[0, 2]], table[[0, 2]])
            order = [2, 0, 1]
            changed = predict(self.y[:, order], self.e[:, order], self.target[order], mode)
            for a, b in zip((m, v, p), changed, strict=True):
                np.testing.assert_allclose(a[order], b, rtol=1e-10, atol=1e-12)

    def test_short_histories_and_range_guard(self):
        for mode in MODES:
            m, v, p = predict([[0, 0]], [[1.0, 2.0]], [1.0, 1.0], mode)
            self.assertTrue(np.all((v > m) & (m > 0)))
            self.assertTrue(np.isfinite(p).all())
        # The first area's observed rate forces expansion beyond the initial grid.
        m, _, _ = predict([[50, 50]], [[0.001, 1.0]], [0.001, 1.0], "fixed", kmax=1)
        self.assertGreater(m[0], 0.001 * 100 * math.exp(5))
        with self.assertRaises(ArithmeticError):
            predict([[50, 50]], [[1e-12, 1.0]], [1.0, 1.0], "slow", kmax=1)

    def test_invalid_inputs(self):
        for bad in ([-1], [1.1], [np.inf], [np.nan], ["1"], [True]):
            with self.assertRaises(ValueError):
                predict([bad], [[1]], [1])
        for bad in ([0], [-1], [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                predict([[1]], [bad], [1])
        for bad in ([-1], [np.nan], [np.inf], [1, 2], [[1]]):
            with self.assertRaises(ValueError):
                predict([[1]], [[1]], bad)
        for bad in (
            dict(mode="unknown"),
            dict(horizon=0),
            dict(horizon=3),
            dict(horizon=True),
            dict(kmax=False),
            dict(kmax=-1),
            dict(kmax=2.5),
        ):
            with self.assertRaises(ValueError):
                predict([[1]], [[1]], [1], **bad)


if __name__ == "__main__":
    unittest.main()
