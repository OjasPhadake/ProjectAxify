"""Tests for the skeleton coder with straight pieces. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dma import compute_dma, integer_transforms
from mat_polylines import decode_polylines, draw, encode_polylines, simplify


def skeletons():
    X, Y = np.mgrid[:80, :110]
    disk = lambda x, y, r: (X - x) ** 2 + (Y - y) ** 2 < r * r
    ring = abs(np.hypot(X - 40, Y - 50) - 26) < 8
    cross = (abs(X - 40) < 6) & (abs(Y - 50) < 40) | (abs(X - 40) < 30) & (abs(Y - 50) < 9)
    noise = np.random.default_rng(0).random((80, 110)) < 0.7
    for mask in (disk(40, 50, 20), ring, cross, ring ^ cross, disk(20, 20, 9) | disk(60, 90, 12), noise, noise & False):
        pixels = (~mask).tolist()
        D2, P = integer_transforms(pixels)
        yield mask, np.array(compute_dma(pixels, 1.41, False, D2, P)), np.sqrt(np.array(D2))


class TestPolylines(unittest.TestCase):
    def test_round_trip(self):
        for mask, skeleton, radii in skeletons():
            for tolerance in (0.5, 1, 3):
                data, branches = encode_polylines(skeleton, radii, tolerance)
                np.testing.assert_array_equal(decode_polylines(data), draw(*mask.shape, branches))

    def test_small_tolerance_is_close_to_the_shape(self):
        for mask, skeleton, radii in list(skeletons())[:5]:
            data, _ = encode_polylines(skeleton, radii, 0.25)
            self.assertLess((decode_polylines(data) ^ mask).sum() / mask.sum(), 0.06)

    def test_corners_stay_within_tolerance(self):
        for tolerance in (0.5, 1, 3):
            t = np.linspace(0, 6, 150)
            points = np.column_stack([20 * t, 15 * np.sin(t), 10 + 4 * np.cos(2 * t)])
            corners = simplify(points, tolerance)
            along = np.append(0, np.hypot(*np.diff(points[:, :2], axis=0).T).cumsum())
            self.assertLess(len(corners), 40)
            for i, j in zip(corners, corners[1:]):
                side, between = points[j] - points[i], points[i:j] - points[i]
                away = abs(between[:, 0] * side[1] - between[:, 1] * side[0]) / np.hypot(*side[:2])
                self.assertLessEqual(away.max(), tolerance + 1e-6)
                radius = side[2] * (along[i:j] - along[i]) / (along[j] - along[i])
                self.assertLessEqual(abs(radius - between[:, 2]).max(), tolerance + 1e-6)

    def test_draw_matches_plain_disks(self):
        X, Y = np.mgrid[:30, :40]
        corners = np.array([[3, 4, 10], [20, 30, 6], [20, 39, 24]])
        expected = np.zeros((30, 40), bool)
        for a, b in zip(corners, corners[1:]):
            steps = 50 * abs(b - a)[:2].max()
            for t in np.arange(steps + 1) / steps:
                x, y, r = a + (b - a) * t
                expected |= (X - x) ** 2 + (Y - y) ** 2 < (r / 2) ** 2 - 1e-9
        result = draw(30, 40, [corners])
        self.assertFalse((expected & ~result).any())
        self.assertLessEqual((result & ~expected).sum(), 1)  # the exact cover can reach a little further

    def test_pixels_at_exactly_the_radius_are_background(self):
        result = draw(21, 21, [np.array([[10, 10, 10]])])  # radius 5 pixels
        X, Y = np.mgrid[:21, :21]
        np.testing.assert_array_equal(result, (X - 10) ** 2 + (Y - 10) ** 2 < 25)

    def test_straight_bar_is_one_piece(self):
        skeleton = np.zeros((40, 100), bool)
        skeleton[20, 10:90] = True
        data, (branch,) = encode_polylines(skeleton, np.full((40, 100), 8.0), 1)
        self.assertEqual(len(branch), 2)
        self.assertLess(len(data), 12)


if __name__ == "__main__":
    unittest.main()
