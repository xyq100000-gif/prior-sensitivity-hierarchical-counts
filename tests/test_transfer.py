"""Information barriers, mixture arithmetic and independent cold-model comparisons."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ratepanel import transfer as tr
from ratepanel.context import context, design
from ratepanel.data import COUNTRIES, load
from ratepanel.models import cold


class TransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # No evaluation-period outcomes are needed to test the first forecast.
        cls.panel = load(last=2019)

    def test_components_agree_with_separate_country_folds(self):
        h = self.panel.history(2020)
        labels = np.unique(h.country, return_inverse=True)[1]
        standard = cold(h, h.e[-1], tr.PURE, labels)
        for held in COUNTRIES:
            indices = np.asarray(h.country) == held
            source = tr.donors(self.panel, held, 2018)
            q = tr.query(self.panel, held, 2018)
            self.assertNotIn(held, source.country)
            self.assertFalse(np.shares_memory(source.y, self.panel.y))
            self.assertFalse(hasattr(q, "y"))
            result = tr.predict(source, q)
            for name in tr.PURE:
                np.testing.assert_allclose(
                    result[name].pmf, standard[name].pmf[indices], atol=1e-10
                )
                np.testing.assert_allclose(
                    result[name].mean, standard[name].mean[indices], rtol=1e-10
                )

    def test_all_held_counts_and_unavailable_history_can_change(self):
        p = self.panel
        held = np.asarray(p.country) == "England"
        y, e, length = p.y.copy(), p.e.copy(), p.length.copy()
        y[:, held] = 777
        y[-1] = 999
        # Forecasting 2020, only 2018 road features are visible for England.
        e[:-2, held] = 1e6
        length[:-2, held] = 1
        e[-1] = 1e6
        length[-1] = 1
        junk = np.full_like(y, 888)
        other = replace(p, y=y, e=e, length=length, all=junk, rural=junk, fast=junk, motorway=junk)
        a, s = tr.fold(p, "England", 2020)
        b, t = tr.fold(other, "England", 2020)
        self.assertEqual(s, t)
        self.assertEqual(len(a), 9)
        for key in a:
            np.testing.assert_array_equal(a[key].pmf, b[key].pmf)

    def test_visible_query_changes_prediction_but_never_votes(self):
        p = self.panel
        e = p.e.copy()
        e[-2, np.asarray(p.country) == "Wales"] *= 1.25
        a, s = tr.fold(p, "Wales", 2020)
        b, t = tr.fold(replace(p, e=e), "Wales", 2020)
        self.assertEqual(s, t)
        np.testing.assert_allclose(b["intercept"].mean, 1.25 * a["intercept"].mean, rtol=1e-12)

    def test_inner_cutoffs_and_source_exclusion(self):
        history = tr.donors(self.panel, "England", 2018)
        calls = []
        original = tr.predict

        def observe(src, q):
            source = set(src.country)
            target = set(q.country)
            self.assertEqual(source | target, {"Wales", "Scotland"})
            self.assertFalse(source & target)
            self.assertEqual(len(source), 1)
            last = int(src.year[-1])
            held = q.country[0]
            i = last - tr.FIRST
            np.testing.assert_array_equal(q.e, history.e[i, np.array(history.country) == held])
            calls.append((held, last))
            return original(src, q)

        with patch.object(tr, "predict", side_effect=observe):
            tr.tune(history)
        self.assertCountEqual(
            calls, [(c, year - 2) for c in ("Scotland", "Wales") for year in range(2012, 2019)]
        )

    def test_mixture_of_probabilities_and_tie_break(self):
        a = SimpleNamespace(pmf=np.array([[0.9, 0.1], [0.1, 0.9]]))
        b = SimpleNamespace(pmf=np.array([[0.1, 0.9], [0.9, 0.1]]))
        score = tr.losses(a, b, np.array([0, 1]))
        self.assertAlmostEqual(score[0], np.log(2))
        self.assertLess(score[0], -0.5 * np.log(0.9 * 0.1))
        tie = np.ones(5)
        right = np.array([1, 1, 1, 1, 0])
        left = np.array([1, 1, 1, 0, 1])
        self.assertEqual(tr.choose(tie, right), (0.5, 1, 0.75, 0.625))
        self.assertEqual(tr.choose(right, left), (1, 0, 0.5, 0.5))
        self.assertEqual(tr.choose(right, right), (1, 1, 1, 0.75))
        self.assertEqual(tr.choose(left, left), (0, 0, 0, 0.25))
        with self.assertRaises(ValueError):
            tr.choose(tie, [np.nan] * 5)

    def test_no_self_transfer_or_non_nested_fit(self):
        p = self.panel
        with self.assertRaises(ValueError):
            tr.predict(tr.donors(p, "Wales", 2018), tr.query(p, "England", 2018))
        with self.assertRaises(ValueError):
            tr.tune(p)
        with self.assertRaises(ValueError):
            tr.fold(p, "England", 2022)

    def test_unseen_indicator_and_aliased_donor_intercept(self):
        h = tr.donors(self.panel, "England", 2018)
        train = np.ones(len(h.codes), bool)
        x = design(h, train)
        np.testing.assert_array_equal(x[:, 0], x[:, 3] + x[:, 4])
        self.assertTrue(np.all(x[:, 5] == 0))
        self.assertEqual(np.linalg.matrix_rank(x), 4)
        *_, reg = context(h, h.e[-1], train)
        b = reg.coefficients
        self.assertTrue(np.all(np.abs(b) < 3))
        self.assertAlmostEqual(b[0], 4 * (b[3] + b[4]), places=8)
        self.assertAlmostEqual(b[5], 0.0, places=8)
