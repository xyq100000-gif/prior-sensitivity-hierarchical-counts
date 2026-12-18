"""Synthetic decision checks. All forecasts, outcomes and outputs stay in memory."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ratepanel import evaluate, review
from ratepanel.data import FIRST, K, N, Panel
from ratepanel.distribution import Prediction


def panel(n):
    years = np.arange(FIRST, 2019 + 1)
    codes = tuple(f"A{i:03d}" for i in range(n))
    country = tuple(("England", "Scotland", "Wales")[i % 3] for i in range(n))
    y = np.full((len(years), n), 2)
    y[-2] = 20
    y[-1] = 9 + np.arange(n) % 2
    e = np.ones_like(y, dtype=float)
    e[-3] = np.linspace(0.8, 1.2, n)
    e[-2:] = np.array([2.0, 3.0])[:, None]
    length = np.full_like(y, 100)
    return Panel(codes, codes, country, years, y, e, length, y + 10, y, y, y)


def law(p):
    k = np.arange(K + 1)
    m = p @ k
    return Prediction(m, p @ (k * k) - m * m, p)


def example():
    # The best one-slot choice differs for chance, expected excess and total count.
    triples = [
        (0, 3, 0.8),
        (0, 10, 0.3),
        (2, 3, 0.1),
        (2, 4, 0.55),
        (0, 3, 0.8),
        (2, 3, 0.93),
        (1, 3, 0.5),
        (1, 5, 0.4),
    ]
    p = np.zeros((len(triples), K + 1))
    for i, (low, high, weight) in enumerate(triples):
        p[i, [low, high]] = [1 - weight, weight]
    return law(p), np.array([3, 10, 2, 4, 0, 3, 1, 5])


class DecisionTests(unittest.TestCase):
    def test_score_by_independent_discrete_expectations(self):
        model, y = example()
        q = np.array([3, 9, 2, 4, 3, 3, 1, 5])
        out = model.metrics(y, q)
        exceed, extra = model.tails(q)
        k = np.arange(K + 1)
        for i, p in enumerate(model.pmf):
            chance = p[k >= q[i]].sum()
            amount = p @ np.maximum(k - q[i] + 1, 0)
            self.assertAlmostEqual(exceed[i], chance)
            self.assertAlmostEqual(extra[i], amount)
            self.assertAlmostEqual(out["nll"][i], -np.log(p[y[i]]))
            self.assertAlmostEqual(out["bias"][i], p @ k - y[i])
            self.assertAlmostEqual(out["mae"][i], abs(p @ k - y[i]))
            self.assertAlmostEqual(out["brier"][i], (chance - int(y[i] >= q[i])) ** 2)
            self.assertAlmostEqual(out["zero_brier"][i], (p[0] - int(y[i] == 0)) ** 2)
            # E|X-y| minus half E|X-X'| for independent draws from this finite law.
            support = np.flatnonzero(p)
            pair = sum(p[a] * p[b] * abs(a - b) for a in support for b in support)
            self.assertAlmostEqual(out["rps"][i], p @ abs(k - y[i]) - 0.5 * pair)
        self.assertAlmostEqual(extra[0], 0.8)
        self.assertAlmostEqual(extra[1], 0.6)

    def test_all_subsets_against_each_policy(self):
        model, y = example()
        n = len(y)
        h = panel(n).history(2019)
        rows = review.forecasts(h, model, 2019, "toy")
        self.assertTrue(all(r["threshold"] == 3 and r["through"] == 2017 for r in rows))
        chance = model.pmf[:, 3:].sum(1)
        amount = model.pmf @ np.maximum(np.arange(K + 1) - 2, 0)
        event = y >= 3
        extra = np.maximum(y - 2, 0)
        # Include all 255 nonempty subsets of the eight areas.
        with patch.object(review, "SLOTS", tuple(range(1, n + 1))):
            results = list(review.policies(rows, y))
            changed = list(review.policies(rows, np.zeros_like(y)))
        self.assertEqual(len(results), 3 * n)
        for r, other in zip(results, changed, strict=True):
            size = r["slots"]
            choices = np.array(list(combinations(range(n), size)))
            keep = np.array([item[r["policy"] + "_rank"] <= size for item in rows])
            self.assertEqual(keep.sum(), size)
            objective = {"chance": chance, "excess": amount, "count": model.mean}[r["policy"]]
            self.assertAlmostEqual(objective[keep].sum(), objective[choices].sum(1).max())
            self.assertAlmostEqual(r["expected_hits"], chance[keep].sum())
            self.assertAlmostEqual(r["expected_extra"], amount[keep].sum())
            self.assertEqual(r["hits"], event[keep].sum())
            self.assertEqual(r["extra"], extra[keep].sum())
            for key, actual in (("hits", event), ("extra", extra)):
                utility = actual[choices].sum(1)
                self.assertEqual(r["best_" + key], utility.max())
                self.assertAlmostEqual(r["random_" + key], utility.mean())
            for key in ("expected_hits", "expected_extra", "changes"):
                self.assertEqual(r[key], other[key])
        for key, first in (("chance", 5), ("excess", 1), ("count", 3)):
            self.assertEqual(rows[first][key + "_rank"], 1)
            self.assertLess(rows[0][key + "_rank"], rows[4][key + "_rank"])
        with self.assertRaises(ValueError):
            review.forecasts(h, model, 2018, "toy")

    def test_stable_order_including_integer_extremes(self):
        for a in (
            np.array([0, 5, 5, 1], dtype=np.uint8),
            np.array([-(2**63), 2**63 - 1, 2**63 - 1, 2**63 - 2], dtype=np.int64),
            np.array([-0.01, 0.4, 0.4, 0.3]),
        ):
            np.testing.assert_array_equal(review.order(a), [1, 2, 3, 0])
        with self.assertRaises(ValueError):
            review.order([0.1, np.nan])

    def test_mileage_scenarios_have_distinct_information_sets(self):
        t = panel(8)

        def trace(h, future, methods, horizon=2):
            return h.year[-1], horizon, future.copy()

        with patch.object(evaluate, "forecast", side_effect=trace):
            cases = evaluate.extra_scenarios(t, 2019)
        self.assertEqual(cases["mileage"][:2], (2017, 2))
        self.assertEqual(cases["projected"][:2], (2017, 2))
        self.assertEqual(cases["later"][:2], (2018, 1))
        np.testing.assert_array_equal(cases["mileage"][2], t.e[-1])
        np.testing.assert_array_equal(cases["later"][2], t.e[-2])
        ratio = np.clip(t.e[-3] / t.e[-5], np.exp(-0.1), np.exp(0.1))
        np.testing.assert_allclose(cases["projected"][2], t.e[-3] * ratio)

    def test_hidden_areas_use_a_public_threshold(self):
        t = panel(N)
        p = np.zeros((N, K + 1))
        p[:, [0, 9, 10, 12]] = [0.1, 0.4, 0.2, 0.3]
        pred = law(p)
        data = {}

        def collect(path, rows):
            data[path.name] = list(rows)

        def observe(h, future, methods=None, folds=None):
            self.assertEqual(h.year[-1], 2017)
            np.testing.assert_array_equal(h.y, t.y[:-2])
            np.testing.assert_array_equal(future, t.e[-3])
            if folds is not None:
                country = np.asarray(h.country)
                np.testing.assert_array_equal(
                    folds[:, None] == folds, country[:, None] == country
                )
            return {"roads": pred}

        with (
            patch.object(evaluate, "TEST", (2019,)),
            patch.object(evaluate, "DETAIL", ("roads",)),
            patch.object(evaluate, "forecast", side_effect=observe),
            patch.object(evaluate, "cold", side_effect=observe),
            patch.object(evaluate.joint, "roads", return_value=(None, None)) as joint_input,
            patch.object(evaluate.joint, "marginal", return_value=pred),
            patch.object(evaluate, "extra_scenarios", return_value={}),
            patch.object(evaluate, "seed_contrasts", return_value=()),
            patch.object(evaluate, "save", side_effect=collect),
            redirect_stdout(StringIO()),
        ):
            evaluate.evaluate(t, Path("."), 0.0, {})
        np.testing.assert_array_equal(joint_input.call_args.args[1], t.e[-3])
        all_rows = {
            r["case"]: r
            for r in data["annual.csv"]
            if r["group"] == "all" and r["method"] == "roads"
        }
        self.assertEqual(all_rows["known"]["events"], 1.0)
        self.assertAlmostEqual(all_rows["known"]["expected_events"], 0.9)
        for key in ("hidden", "country"):
            self.assertAlmostEqual(all_rows[key]["events"], (N // 2) / N)
            self.assertAlmostEqual(all_rows[key]["expected_events"], 0.5)
            self.assertAlmostEqual(all_rows[key]["brier"], 0.25)
        self.assertEqual(len(data["records.csv"]), N)
        self.assertTrue(all(r["threshold"] == 3 for r in data["records.csv"]))

    def test_summary_weights_by_area_count(self):
        def row(year, n, value):
            return dict(
                year=year,
                n=n,
                case="known",
                method="toy",
                group="all",
                **{k: value for k in evaluate.COLS},
            )

        out = list(evaluate.summarise([row(2017, 3, 0.2), row(2018, 1, 0.8)]))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["n"], 4)
        for key in evaluate.COLS:
            self.assertAlmostEqual(out[0][key], 0.35)

    def test_resampling_keeps_each_area_history_together(self):
        years = tuple(range(2013, 2019))
        ledger = {}
        for j, year in enumerate(years):
            ledger[year, "known", "a"] = np.array([1.0, 2.0, 3.0]) + (1 if j % 2 else -1)
            ledger[year, "known", "b"] = np.array([1.0, 2.0, 3.0])
        # Every area averages to zero difference despite nonzero annual differences.
        with (
            patch.object(evaluate, "TEST", years),
            patch.object(evaluate, "N", 3),
            patch.object(evaluate, "CONTRASTS", (("known", "a", "b"),)),
        ):
            (result,) = evaluate.seed_contrasts(ledger)
        self.assertEqual(result["area_low"], 0)
        self.assertEqual(result["area_high"], 0)
        self.assertEqual(result["winning_years"], 3)
        self.assertAlmostEqual(result["omit_year_low"], -0.2)
        self.assertAlmostEqual(result["omit_year_high"], 0.2)


if __name__ == "__main__":
    unittest.main()
