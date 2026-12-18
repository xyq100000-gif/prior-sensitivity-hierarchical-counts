"""Analytic checks of the exploratory two-dimensional support diagnostic."""

import unittest

import numpy as np

from ratepanel.overlap import distance


class TestOverlap(unittest.TestCase):
    def test_inside_edge_vertex_and_duplicate(self):
        square = [[0, 0], [1, 0], [1, 1], [0, 1], [1, 1], [0.5, 0.5]]
        query = [[0.2, 0.7], [1, 0.3], [0, 0], [0.5, 3], [4, 5]]
        np.testing.assert_allclose(distance(square, query), [0, 0, 0, 2, 5], atol=1e-12)

    def test_triangle_not_bounding_box(self):
        triangle = np.array([[0, 0], [2, 0], [0, 2]], dtype=float)
        query = np.array([[1.5, 1.5], [1, 1], [0.5, 1], [3, -1]])
        expected = [1 / np.sqrt(2), 0, 0, np.sqrt(2)]
        for shift in (np.zeros(2), np.array([-2, 5])):
            actual = distance(triangle[::-1] + shift, query + shift)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_collinear_training_rejected(self):
        with self.assertRaises(ValueError):
            distance([[0, 0], [1, 2], [2, 4]], [[1, 1]])
