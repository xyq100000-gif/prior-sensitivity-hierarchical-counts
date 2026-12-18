"""Input, chronology, co-movement and calendar stress tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.stats import nbinom

from ratepanel import direct_sum, joint, nowcast, external, stability
from ratepanel.data import CUT, N, PANEL, ROOT, load, prefix
from ratepanel.protocol import choices, verify


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = load()

    def test_suffix_may_be_unreadable(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "short.csv"
            path.write_bytes(prefix(PANEL, CUT) + b"\xff\x00not a row\n")
            np.testing.assert_array_equal(load(path, CUT).y, self.t.until(CUT).y)
            with self.assertRaises(ValueError):
                load(path)

    def test_training_tamper_and_extra_row(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.csv"
            path.write_bytes(PANEL.read_bytes().replace(b"2004", b"2005", 1))
            with self.assertRaisesRegex(ValueError, "Training prefix"):
                load(path)
            path.write_bytes(PANEL.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "additional"):
                load(path)

    def test_history_is_detached_and_read_only(self):
        h = self.t.history(2022)
        self.assertEqual(h.year[-1], 2020)
        for field in ("y", "e", "length", "all", "rural", "motorway", "fast"):
            a = getattr(h, field)
            self.assertFalse(np.shares_memory(a, getattr(self.t, field)))
            self.assertFalse(a.flags.writeable)
        self.assertEqual([m.sum() for m in h.masks().values()][:4], [N, 50, 99, 50])
        np.testing.assert_array_equal(
            h.threshold(), np.maximum(3, np.ceil(h.y[-5:].sum(0) * 3 / 10))
        )

    def test_development_deletions_do_not_use_later_scores(self):
        study = stability.backlog(ROOT / "results")
        before = list(stability.decisions(study, 2018))
        for rows in study.values():
            for r in rows:
                if int(r["year"]) > 2018:
                    for k in ("nll", "rps", "interval_score"):
                        r[k] = "not available"
        self.assertEqual(before, list(stability.decisions(study, 2018)))

    def test_development_selection_ignores_2019(self):
        from ratepanel.data import read

        dev, agg = read("development"), read("aggregate_dev")
        saved = verify(ROOT / "results")
        for row in dev + agg:
            if int(row["year"]) == 2019:
                for name in ("nll", "rps", "interval_score"):
                    row[name] = "unreadable"
        self.assertEqual(choices(dev, agg), saved["selected"])

    def test_index_read_boundary(self):
        seen = nowcast.through(nowcast.INDEX, 2022, 6)
        self.assertEqual(max(seen).isoformat(), "2022-06-30")
        ratio = nowcast.ratio(seen, 2022, 6)
        self.assertEqual(ratio["reference_filled"], 60)
        self.assertEqual(ratio["current_filled"], 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "daily.csv"
            data = nowcast.INDEX.read_text(encoding="utf8").split("2022-07-01")[0]
            path.write_text(data + "bad,datum\n", encoding="utf8")
            self.assertEqual(seen, nowcast.through(path, 2022, 6))
            with self.assertRaises(ValueError):
                nowcast.through(path, 2022, 9)

    def test_baseline_before_daily_series(self):
        x = nowcast.through(nowcast.INDEX, 2020, 3)
        r = nowcast.ratio(x, 2020, 3)
        self.assertAlmostEqual(r["index_ratio"], (60 + sum(x.values())) / 91)
        self.assertEqual(r["reference_mean"], 1)
        self.assertEqual(r["reference_filled"], 90)


class CoMovement(unittest.TestCase):
    def test_common_excess_variance(self):
        a = np.array([2.0, 8.0, 13.0])
        m = np.array([4.0, 11.0, 6.0])
        for c in [0, 0.08, 0.16]:
            p, q = joint.total(a, m, c, width=2048)
            first, left, right = joint.moments(a, m, c)
            self.assertAlmostEqual(right - left, 2 * c * c * (4 * 11 + 4 * 6 + 11 * 6))
            x = np.arange(len(p))
            for s, variance, ref in zip(
                (p, q), (left, right), direct_sum.distribution(a, m, c, len(x) - 1)
            ):
                self.assertAlmostEqual(s @ x, first, places=8)
                self.assertAlmostEqual(s @ ((x - first) ** 2), variance, places=6)
                self.assertLess(np.abs(s - ref).sum(), 1e-11)
            if c == 0:
                np.testing.assert_allclose(p, q, atol=1e-14)

    def test_marginal_is_unchanged(self):
        a = np.array([6.0, 11.0])
        mu = np.array([7.0, 3.0])
        c = 0.16
        p = joint.marginal(a, mu, c)
        for i in range(2):
            expected = sum(
                w * nbinom.pmf(np.arange(129), a[i], a[i] / (a[i] + u * mu[i]))
                for u, w in joint.multipliers(c)
            )
            np.testing.assert_allclose(expected, p.pmf[i], atol=1e-13)
        self.assertAlmostEqual(p.var.sum(), joint.moments(a, mu, c)[1])

    def test_reject_wraparound(self):
        with self.assertRaisesRegex(ValueError, "wider"):
            joint.total(np.array([8.0]), np.array([300.0]), 0.12, width=128)

    def test_discrete_interval_scoring(self):
        q = np.array([0, 0.15, 0.8, 0.04, 0.01])
        r = joint.score(q, 4)
        self.assertEqual((r["lo"], r["hi"]), (1, 2))
        self.assertEqual(r["interval_score"], 41)
        self.assertAlmostEqual(r["rps"], 0.15**2 + 0.95**2 + 0.99**2)


class Portable(unittest.TestCase):
    def test_conditional_equals_independent(self):
        a = np.array([0.5, 200.0, 530.0, 740.0, 11.0])
        q, r = external.product(a, 455.0)
        y = np.array([0, 72, 136, 221, 2])
        values = external.component(q, a, y)
        np.testing.assert_allclose(values, nbinom.logpmf(y, a, r), atol=1e-9, rtol=0)
        self.assertAlmostEqual(
            sum(values),
            np.log(q[sum(y)]) + external.vector_log(y, a / sum(a), sum(a)),
            places=8,
        )

    def test_paired_total_means(self):
        x = external.data("australia", 2025)
        a, items = external.rules(x[:10])
        np.testing.assert_array_equal(a, x[5:10].sum(0) + 0.5)
        for tag in ("drift", "level"):
            q = items[tag][0]
            m = items[tag + "_matched"][0]
            self.assertAlmostEqual((q - m) @ np.arange(len(q)), 0, places=7)

    def test_lag_from_computed_history(self):
        x = external.data("australia", 2025)[:11].copy()
        first = list(external.forecasts("audit", x))
        x[-2] = x[-2] * 3 + 17
        self.assertEqual(first, list(external.forecasts("audit", x)))
        self.assertEqual({r["through"] for r in first}, {2012})

    def test_revisions_are_separate(self):
        first = external.data("vintage", 2022)
        latest = external.data("australia", 2025)
        self.assertEqual(first.shape, (19, 8))
        self.assertEqual(latest.shape, (22, 8))
        self.assertEqual(int((first != latest[:19]).sum()), 5)
