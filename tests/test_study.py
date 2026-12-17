"""Observable implications and deliberate counterexamples."""

import json
from pathlib import Path
import unittest

import numpy as np
from scipy.special import gammaln

from countlab import collapsed, reference, simulation
from countlab.grid import Grid
from countlab.model import REFERENCE_POLICIES, history_weight

ROOT = Path(__file__).resolve().parents[1]


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, cls.s, cls.t, cls.old = reference.load_reference(ROOT / "data")
        cls.fit = collapsed.fit(cls.s, cls.t)
        cls.grid = Grid()

    def test_sufficient_statistics(self):
        self.assertEqual(len(self.s), 50)
        self.assertEqual(self.s.sum(), 488)
        self.assertEqual(len(np.unique(self.s)), 22)
        self.assertTrue((self.t == 10).all())

    def test_cutoff_permutation_and_fractional_inclusion(self):
        a = reference.tie_structure(self.ids, self.s, 10)
        b = reference.tie_structure(self.ids[::-1], self.s[::-1], 10)
        self.assertEqual(a, b)
        self.assertEqual(a["tied"], ["G11", "G20", "G23"])
        self.assertEqual(a["remaining_slots"], 1)
        self.assertEqual(a["possible_lists"], 3)
        self.assertEqual((a["minimum_overlap"], a["maximum_overlap"]), (9, 10))
        ranks = reference.rank_table(self.ids, self.s, 10, {})
        self.assertAlmostEqual(
            sum(r["frequency"] * r["top10_share"] for r in ranks), 10
        )
        cut = next(r for r in ranks if r["count"] == 13)
        self.assertEqual(cut["midrank"], 11)
        self.assertEqual(cut["top10_share"], 1 / 3)

    def test_affine_formula_and_marginal_target(self):
        for name in REFERENCE_POLICIES:
            a, b = collapsed.average(self.fit, name, lambda c: c.affine(10))
            self.assertTrue(0 < b < 0.1)
            self.assertTrue(np.all(np.diff(a + b * np.unique(self.s)) > 0))
            target = a / (1 - 10 * b)
            rates = a + self.s * b
            np.testing.assert_allclose(
                rates, (1 - 10 * b) * target + (10 * b) * self.s / 10
            )
            self.assertNotAlmostEqual(
                target, collapsed.average(self.fit, name, lambda c: c.mu), places=4
            )

    def test_discrete_shared_prior_has_same_order_without_an_affine_slope(self):
        # The update from count s to s+1 tilts the posterior by one power of rate.
        lam = np.array([0.2, 2.4])
        step = []
        for s in range(6):
            w = lam**s * np.exp(-lam)
            mean = np.average(lam, weights=w)
            variance = np.average((lam - mean) ** 2, weights=w)
            delta = np.average(lam, weights=lam * w) - mean
            self.assertAlmostEqual(delta, variance / mean, places=13)
            self.assertGreater(delta, 0)
            step.append(delta)
        self.assertGreater(np.ptp(step), 0.1)

    def test_equal_exposure_superiority_and_symmetry(self):
        joint = self.grid.posterior(self.s, self.t)
        pair = self.grid.superiority(14, 10, 13, 10)
        reverse = self.grid.superiority(13, 10, 14, 10)
        for _, w in joint.values():
            self.assertGreater((w * pair).sum(), 0.5)
            self.assertAlmostEqual((w * (pair + reverse)).sum(), 1, places=11)

    def test_unequal_exposure_reverses_mean_but_not_win_probability(self):
        s = np.r_[self.s, 1, 11]
        t = np.r_[self.t, 1, 10]
        joint = self.grid.posterior(s, t)
        ga = self.grid.alpha
        k = self.grid.kappa
        gap = (ga + 1) / (k + 1) - (ga + 11) / (k + 10)
        p = self.grid.superiority(1, 1, 11, 10)
        self.assertGreater((joint["historical"][1] * gap).sum(), 0)
        self.assertLess((joint["weak"][1] * gap).sum(), 0)
        self.assertLess((joint["historical"][1] * p).sum(), 0.5)

    def test_prior_normalisation_counterexample(self):
        bf = self.fit["historical"].log_z - self.fit["weak"].log_z
        missing = 36 * np.log(6) - gammaln(36)
        self.assertLess(history_weight(bf, 0.5), 1e-12)
        self.assertGreater(history_weight(bf - missing, 0.5), 0.19)
        self.assertGreater(reference.local_log_ratio(7), reference.local_log_ratio(6))
        self.assertLess(reference.local_log_ratio(12), 0)

    def test_tails_and_intervals_stable_under_wider_bounds(self):
        wide = collapsed.fit(self.s, self.t, nodes=384, bounds=(-20.0, 6.0))
        for name, component in self.fit.items():
            self.assertAlmostEqual(component.mu, wide[name].mu, places=9)
            self.assertAlmostEqual(component.kappa, wide[name].kappa, places=9)
            for cutoff in [0.8, 1.0, 1.8]:
                self.assertAlmostEqual(
                    component.mu_cdf(cutoff), wide[name].mu_cdf(cutoff), places=9
                )


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads(
            (ROOT / "docs" / "design.json").read_text(encoding="utf8")
        )
        cls.plan["replicates_per_cell"] = 16
        cls.grid = Grid()

    def test_seed_stream_and_structural_zero_law(self):
        a, p = simulation.simulate_cell(self.plan, 8, 3, 25)
        b, _ = simulation.simulate_cell(self.plan, 8, 3, 25)
        c, q = simulation.simulate_cell(self.plan, 8, 4, 0)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        np.testing.assert_allclose(p, 0.75 * q + np.array([0.25, 0, 0, 0, 0, 0]))
        self.assertAlmostEqual(p.sum(), 1)

    def test_oracle_regret_and_action_tie(self):
        truth = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
        proposals = np.stack(
            [
                truth,
                np.array([0.2, 0.1, 0.1, 0.1, 0.1, 0.4]),
                np.array([1 / 3, 1 / 12, 1 / 12, 1 / 12, 1 / 12, 1 / 3]),
            ]
        )
        kl, actions, regret = simulation.evaluate(proposals, truth, 1, 2)
        self.assertAlmostEqual(kl[0], 0.0)
        self.assertTrue((kl[1:] > 0).all())
        np.testing.assert_array_equal(actions, [False, True, False])
        np.testing.assert_allclose(regret, [0, 0.7, 0])

    def test_grid_forecasts_independent_of_coverage_diagnostic(self):
        y, truth = simulation.simulate_cell(self.plan, 8, 4, 0)
        batch = self.grid.panels(y, 2)
        estimates = simulation.candidates(batch, y, 2)
        old = {key: result.bins.copy() for key, result in estimates.items()}
        cdf = simulation.cdf_at_truth(batch, estimates, y, 2, 4)
        for key, result in estimates.items():
            np.testing.assert_array_equal(result.bins, old[key])
            self.assertTrue(((0 <= cdf[key]) & (cdf[key] <= 1)).all())
        stats = list(
            simulation.summarise(y, truth, estimates, cdf, "gamma", 4, self.plan)
        )
        self.assertEqual(len(stats), 7)
        weak = next(r for r in stats if r["prior"] == "weak")
        self.assertEqual(weak["delta_log_mcse"], 0)
        for row in stats:
            self.assertEqual(
                row["truth_below95"] + row["truth_above95"] + row["mu95_coverage"], 1
            )

    def test_batch_and_collapsed_agree_on_zero_and_sparse_panels(self):
        y = np.array([[0] * 8, [0, 0, 0, 0, 0, 0, 0, 1], [4, 0, 7, 13, 11, 2, 1, 8]])
        batch = self.grid.panels(y, 2, batch_size=1)
        for i, panel in enumerate(y):
            reference_fit = collapsed.fit(panel, np.full(8, 2))
            for name, forecast in batch.items():
                np.testing.assert_allclose(
                    forecast.bins[i], reference_fit[name].predict(), rtol=0, atol=1e-9
                )
                self.assertAlmostEqual(
                    forecast.log_z[i], reference_fit[name].log_z, places=8
                )

    def test_invalid_batch(self):
        with self.assertRaises(ValueError):
            self.grid.panels(np.array([[1, -1]]), 2)
        with self.assertRaises(ValueError):
            self.grid.panels(np.array([[1, 1]]), 0)
