"""Re-price the same predictions independently of the primary simulation."""
import unittest

import numpy as np

from countlab.costs import RATIOS, sensitivity
from countlab.simulation import Forecast, evaluate


class CostTest(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([.2, .1, .1, .1, .1, .4])
        self.preds = {}
        for name, p in [("weak", [.3, .5, .8, .2]), ("other", [.5, .6, .9, 1/3])]:
            probs = np.asarray(p)
            bins = np.repeat(((1-probs) / 5)[:, None], 6, axis=1)
            bins[:, -1] = probs
            self.preds[name] = Forecast(np.zeros(4), bins)
        self.rows = list(sensitivity("toy", 8, 4, self.truth, self.preds))

    def test_primary_is_preserved(self):
        for row in self.rows:
            _, action, loss = evaluate(self.preds[row["prior"]].bins, self.truth, 1, row["miss_cost"])
            self.assertAlmostEqual(row["regret"], np.mean(loss))
            self.assertAlmostEqual(row["alert_rate"], np.mean(action))
            self.assertAlmostEqual(row["loss"], row["regret"] + row["optimum_cost"])

    def test_pairing_and_tie(self):
        self.assertEqual(len(self.rows), 2 * len(RATIOS))
        for row in self.rows:
            if row["prior"] == "weak":
                self.assertEqual(row["mcse"], 0)
                self.assertEqual(row["changes"], 0)
            elif row["miss_cost"] == 2:
                self.assertEqual(row["alert_rate"], .75)
                self.assertEqual(row["changes"], 1)
                self.assertAlmostEqual(row["change_vs_weak"], -.05)
                self.assertAlmostEqual(row["mcse"], .05)

    def test_decisions_are_monotone_in_miss_cost(self):
        for name in self.preds:
            freqs = [r["alert_rate"] for r in self.rows if r["prior"] == name]
            self.assertEqual(sorted(freqs), freqs)

