"""Algebra and numerical tests using small constructed panels."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc, gammaln
from scipy.stats import nbinom, norm

from ratepanel.bayes import PRIORS, _Panel, fit
from ratepanel.comparison import compare
from scripts.verify_bayes import reference, evidence_logpmf


def small_panel():
    return np.array([0, 0, 1, 4, 12, 20]), np.array([0.1, 0.25, 0.5, 0.5, 2.0, 3.0])


def medium_panel():
    counts = np.array([0, 1, 1, 3, 2, 12, 4, 5, 24, 25, 15, 14])
    exposures = np.array([0.1, 0.2, 0.5, 0.5, 1.5, 1.1, 1, 2, 3.1, 2.8, 4.0, 3.0])
    return np.tile(counts, 4), np.tile(exposures, 4)


class IntegrationTests(unittest.TestCase):
    def test_log_joint_matches_normalised_negative_binomials(self):
        total, exposure = small_panel()
        prior = PRIORS["wide"]
        panel = _Panel(total, exposure, prior)
        location, sd = prior.coordinates()
        for point in np.array([[1.0, -3.2], [0.1, 0.5], [2.0, -0.6]]):
            m, c = np.exp(point)
            a, b = 1 / c**2, 1 / (m * c**2)
            expected = (
                nbinom.logpmf(total, a, b / (b + exposure)).sum()
                + norm.logpdf(point, location, sd).sum()
            )
            self.assertAlmostEqual(panel.local(point)[0], expected, places=10)
            self.assertAlmostEqual(panel.logdensity(point[None, :])[0], expected, places=10)

    def test_score_and_hessian_match_finite_differences(self):
        total, exposure = small_panel()
        panel = _Panel(total, exposure, PRIORS["tight"])
        x = np.array([1.6, -0.9])
        _, g, h = panel.local(x)
        for j in range(2):
            d = np.eye(2)[j] * 1e-5
            v1, g1, _ = panel.local(x + d)
            v0, g0, _ = panel.local(x - d)
            self.assertAlmostEqual(g[j], (v1 - v0) / 2e-5, places=7)
            np.testing.assert_allclose(h[:, j], (g1 - g0) / 2e-5, rtol=2e-7, atol=1e-7)

    def test_hyperposterior_against_shape_rate_integral(self):
        for s, t in (small_panel(), medium_panel()):
            for name in PRIORS:
                with self.subTest(groups=len(s), prior=name):
                    post = fit(s, t, name)
                    direct = reference(s, t, name)
                    z = post.summary()
                    self.assertAlmostEqual(direct.evidence, z["log_evidence"], places=7)
                    expected = [z[k] for k in ("mean_rate", "sd_rate", "mean_cv", "sd_cv")]
                    np.testing.assert_allclose(direct.moments(), expected, rtol=2e-7, atol=1e-8)
                    self.assertAlmostEqual(post.weight.sum(), 1.0, places=12)

    def test_small_all_zero_panel(self):
        s = np.zeros(7, dtype=int)
        t = np.linspace(0.1, 3, 7)
        post = fit(s, t)
        self.assertEqual(post.rule, "legendre")
        direct = reference(s, t, degree=192)
        self.assertAlmostEqual(post.log_evidence, direct.evidence, places=7)
        self.assertAlmostEqual(post.summary()["mean_rate"], direct.moments()[0], places=7)

    def test_refit_is_permutation_invariant(self):
        s, t = medium_panel()
        p = np.random.default_rng(207).permutation(len(s))
        first = fit(s, t)
        other = fit(s[p], t[p])
        m1, v1, p1 = first.predict(s[:5], t[:5], np.ones(5), 12)
        m2, v2, p2 = other.predict(s[:5], t[:5], np.ones(5), 12)
        for a, b in [(m1, m2), (v1, v2), (p1, p2)]:
            np.testing.assert_allclose(a, b, rtol=2e-8, atol=2e-10)


class PredictiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.t = medium_panel()
        cls.post = fit(cls.s, cls.t)

    def test_new_group_includes_both_variance_terms(self):
        p = self.post
        m, v = p.rate([0], [0])
        between = np.sum(p.weight * (p.mean - m[0]) ** 2)
        within = np.sum(p.weight * (p.mean * p.cv) ** 2)
        self.assertGreater(between, 0)
        self.assertAlmostEqual(m[0], p.summary()["mean_rate"], places=11)
        self.assertAlmostEqual(v[0], between + within, places=10)
        pred, var, _ = p.predict([0], [0], [1.8], 0)
        self.assertAlmostEqual(pred[0], 1.8 * m[0], places=10)
        self.assertAlmostEqual(var[0], pred[0] + 1.8**2 * (between + within), places=10)

    def test_existing_group_means_via_incremented_evidence(self):
        i = 5
        z = reference(self.s, self.t).evidence
        m, v = self.post.rate(self.s, self.t)
        raw = []
        for delta in (1, 2):
            s2 = self.s.copy()
            s2[i] += delta
            z2 = reference(s2, self.t).evidence
            factor = math.prod(self.s[i] + j for j in range(1, delta + 1)) / self.t[i] ** delta
            raw.append(factor * math.exp(z2 - z))
        np.testing.assert_allclose(raw, [m[i], v[i] + m[i] ** 2], rtol=1e-7)

    def test_predictive_identity_existing_and_unseen(self):
        ref = reference(self.s, self.t)
        for i, exposure, count in ((0, 0.1, 0), (5, 2.5, 14), (None, 1.0, 0), (None, 2.4, 9)):
            s, t = (0, 0) if i is None else (self.s[i], self.t[i])
            expected = evidence_logpmf(self.s, self.t, i, exposure, count, "wide", ref.evidence)
            prob = self.post.predict([s], [t], [exposure], count)[2][0, count]
            logp = self.post.logpmf([s], [t], [exposure], [count])[0]
            self.assertAlmostEqual(math.log(prob), expected, places=7)
            self.assertAlmostEqual(logp, expected, places=7)

    def test_zero_distance_and_unallocated_tail(self):
        m, v, p = self.post.predict([0, 0], [0, 0], [0, 20], 2)
        self.assertEqual((m[0], v[0]), (0.0, 0.0))
        np.testing.assert_array_equal(p[0], [1.0, 0.0, 0.0])
        self.assertLess(p[1].sum(), 0.5)
        np.testing.assert_array_equal(
            self.post.logpmf([0, 0], [0, 0], [0, 0], [0, 1]), [0.0, -np.inf]
        )

    def test_pmf_recovers_moments_and_log_probability(self):
        s, t = self.s[:4], self.t[:4]
        x = np.array([0.1, 0.5, 1.0, 1.3])
        m, v, p = self.post.predict(s, t, x, 400)
        k = np.arange(401)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(p @ k, m, rtol=1e-9)
        np.testing.assert_allclose(p @ (k * k), v + m * m, rtol=1e-9)
        np.testing.assert_allclose(
            np.log(p[:, 4]), self.post.logpmf(s, t, x, np.full(4, 4)), atol=1e-10
        )

    def test_risk_and_shrinkage_integrate_over_common_nodes(self):
        s, t = self.s[:7], self.t[:7]
        r = reference(self.s, self.t)
        direct = np.stack([r.local(a, b, 1.0) for a, b in zip(s, t)])
        risk = self.post.risk(s, t)
        np.testing.assert_allclose(risk, direct[:, 2], atol=1e-8)
        np.testing.assert_allclose(self.post.shrinkage(t), direct[:, 3], atol=1e-8)
        self.assertAlmostEqual(self.post.shrinkage([0])[0], 1.0, places=12)
        self.assertTrue(np.all(np.diff(self.post.shrinkage([0, 0.1, 1, 10])) < 0))
        common = self.post.risk(s, t, threshold=6.0)
        np.testing.assert_allclose(common, self.post.risk(s, t, threshold=np.full(len(s), 6.0)))
        self.assertGreater(np.max(abs(risk - common)), 0.001)
        np.testing.assert_allclose(self.post.risk(s, t, 0), 1.0)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.t = medium_panel()
        cls.post = fit(cls.s, cls.t)

    def test_reversal_symmetry_and_ties(self):
        pairs = np.array([[1, 2], [5, 6], [4, 8], [7, 3], [0, 12]])
        prob = compare(self.post, self.s, self.t, pairs)
        opposite = compare(self.post, self.s, self.t, pairs[:, ::-1])
        np.testing.assert_allclose(prob + opposite, 1.0, atol=1e-12)
        self.assertAlmostEqual(prob[-1], 0.5, places=11)
        self.assertGreater(prob[0], 0.5)
        empty = compare(self.post, self.s, self.t, np.empty((0, 2), int))
        self.assertEqual(empty.shape, (0,))

    def test_beta_tail_against_direct_gamma_integral(self):
        post = self.post
        # Marginalise the product of the conditional density and CDF at each
        # shared node. Multiplying the two marginal mixtures would be incorrect.
        for i, j in ((3, 5), (6, 7)):
            a, b = post.shape + self.s[i], post.rate_parameter + self.t[i]
            c, d = post.shape + self.s[j], post.rate_parameter + self.t[j]
            normaliser = a * np.log(b) - gammaln(a)

            def integrand(z):
                f = np.exp(normaliser + (a - 1) * np.log(z) - b * z)
                return float(post.weight @ (f * gammainc(c, d * z)))

            direct, err = quad(integrand, 0, np.inf, epsrel=5e-11, epsabs=5e-11)
            self.assertLess(err, 1e-8)
            self.assertAlmostEqual(compare(post, self.s, self.t, [(i, j)])[0], direct, places=9)

    def test_bad_pairs(self):
        for pairs in ([[0, 0]], [[2, -1]], [[0, len(self.s)]], [[1.5, 2.0]], [[0]], [0, 1]):
            with self.assertRaises(ValueError):
                compare(self.post, self.s, self.t, pairs)


class ValidationTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for s, t in (
            ([1], []),
            ([], []),
            ([0], [0]),
            ([1.5], [2]),
            ([-2], [1]),
            ([1], [np.inf]),
            ([np.nan], [2]),
        ):
            with self.assertRaises(ValueError):
                fit(s, t)
        with self.assertRaises(ValueError):
            fit([1], [1], "other")
        p = fit(*medium_panel())
        for args in (
            ([1], [0], [1]),
            ([0], [0], [-2]),
            ([1], [1], [1], False),
            ([1], [1], [1], -1),
        ):
            with self.assertRaises(ValueError):
                p.predict(*args)
        with self.assertRaises(ValueError):
            p.logpmf([0], [0], [2], [-1])
        with self.assertRaises(ValueError):
            p.risk([0], [0], threshold=-1)
