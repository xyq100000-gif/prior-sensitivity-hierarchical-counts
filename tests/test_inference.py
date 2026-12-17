"""Analytic identities, direct likelihoods and computational checks."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import gamma, nbinom

from countlab import collapsed
from countlab.grid import Grid
from countlab.model import (
    KAPPA,
    PRIORS,
    REFERENCE_POLICIES,
    history_weight,
    mixture_evidence,
    validate_panel,
)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = Grid()
        cls.s = np.array([0, 1, 1, 4, 7, 13])
        cls.t = np.array([0.5, 2, 3, 3, 5, 4.5])
        cls.fit = collapsed.fit(cls.s, cls.t)

    def test_wrong_inputs(self):
        for s, t in [
            ([], []),
            ([1, 2], [1]),
            ([[1]], [1]),
            ([0.5], [1]),
            ([-1], [1]),
            ([np.nan], [1]),
            ([0], [np.inf]),
            ([1], [0]),
        ]:
            with self.subTest(count=s, exposure=t), self.assertRaises(ValueError):
                validate_panel(s, t)

    def test_rising_factorial_coefficients(self):
        self.assertEqual(collapsed.rising_product([0, 0]), (0, [1]))
        self.assertEqual(collapsed.rising_product([0, 2, 3]), (2, [2, 5, 4, 1]))
        offset, coef = collapsed.rising_product(self.s)
        for x in [1, 3, 11]:
            expected = 1
            for count in self.s:
                for term in range(int(count)):
                    expected *= x + term
            actual = sum(c * x**j for j, c in enumerate(coef, offset))
            self.assertEqual(expected, actual)

    def test_all_zeros_integrate_on_original_kappa_axis(self):
        # If all totals are zero, the likelihood in mu is purely exponential.
        fit = collapsed.fit(np.zeros(len(self.t)), self.t)
        for name, prior in PRIORS.items():

            def density(k):
                rate = prior.rate + k * np.log1p(self.t / k).sum()
                return (
                    gamma.pdf(k, a=KAPPA.shape, scale=1 / KAPPA.rate)
                    * (prior.rate / rate) ** prior.shape
                )

            z, _ = quad(density, 0, np.inf, epsabs=1e-28, epsrel=1e-10)
            self.assertAlmostEqual(np.log(z), fit[name].log_z, places=8)

    def test_likelihood_matches_scipy_for_unequal_exposures(self):
        likelihood = self.grid.loglik(self.s, self.t)
        for i, j in [(146, 30), (206, 70), (229, 155)]:
            alpha, k = self.grid.alpha[i, 0], self.grid.kappa[i, j]
            expected = nbinom.logpmf(self.s, alpha, k / (k + self.t)).sum()
            self.assertAlmostEqual(likelihood[i, j], expected, places=9)

    def test_analytic_and_numerical_posteriors(self):
        joint = self.grid.posterior(self.s, self.t)
        for name, (z, w) in joint.items():
            fitted = self.fit[name]
            self.assertAlmostEqual(z, fitted.log_z, places=9)
            self.assertAlmostEqual((w * self.grid.mu).sum(), fitted.mu, places=9)
            self.assertAlmostEqual((w * self.grid.kappa).sum(), fitted.kappa, places=9)
            self.assertAlmostEqual(fitted.weights.sum(), 1.0, places=12)

    def test_predictive_matches_evidence_ratios(self):
        # A new unit-exposure group with count y changes the normaliser by P(Y=y).
        enlarged = [collapsed.fit(np.r_[self.s, y], np.r_[self.t, 1]) for y in range(5)]
        for name in REFERENCE_POLICIES:
            log_z = collapsed.log_evidence(self.fit, name)
            pmf = collapsed.average(
                self.fit, name, lambda component: component.predict()
            )
            expected = [
                np.exp(collapsed.log_evidence(post, name) - log_z) for post in enlarged
            ]
            np.testing.assert_allclose(pmf[:5], expected, rtol=1e-10)
            self.assertAlmostEqual(pmf.sum(), 1, places=12)
            self.assertTrue((pmf > 0).all())

    def test_permutation_and_integration_bounds(self):
        permuted = collapsed.fit(
            self.s[::-1], self.t[::-1], nodes=384, bounds=(-20.0, 6.0)
        )
        for name, posterior in permuted.items():
            self.assertAlmostEqual(self.fit[name].log_z, posterior.log_z, places=10)
            np.testing.assert_allclose(
                self.fit[name].predict(), posterior.predict(), atol=1e-10, rtol=0
            )

    def test_log_odds_and_marginal_likelihood(self):
        self.assertAlmostEqual(history_weight(0, 0.2), 0.2, places=14)
        np.testing.assert_array_equal(
            history_weight(np.array([-1000, 1000]), 0.5), [0, 1]
        )
        self.assertAlmostEqual(
            np.exp(mixture_evidence(np.log(0.2), np.log(0.8), 0.25)), 0.35, places=14
        )
        with self.assertRaises(ValueError):
            history_weight(0, 1)
        with self.assertRaises(ValueError):
            mixture_evidence(0, 0, -1)
        for log_p in self.grid.log_prior.values():
            self.assertAlmostEqual(logsumexp(log_p), 0.0, places=10)

    def test_mixture_cdf_inversion(self):
        for p in [0.025, 0.5, 0.975]:
            x = collapsed.mu_quantile(self.fit, "mix50", p)
            cdf = collapsed.average(
                self.fit, "mix50", lambda component: component.mu_cdf(x)
            )
            self.assertAlmostEqual(cdf, p, places=10)
        with self.assertRaises(ValueError):
            collapsed.mu_quantile(self.fit, "mix50", 0)
