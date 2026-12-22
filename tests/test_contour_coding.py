"""Tests for the outline coder. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from contour_coding import decode_contour, encode_contour, encode_contour_optimized, fill, fill_curves, refine, simplify, trace


def masks():
    rng = np.random.default_rng(0)
    for n, m in ((1, 1), (1, 9), (12, 7), (30, 40)):
        for density in (0.3, 0.6, 1):
            yield rng.random((n, m)) < density
    X, Y = np.mgrid[:80, :100]
    ring = abs(np.hypot(X - 40, Y - 45) - 25) < 8
    yield ring
    yield ring | (X + Y > 130)
    yield np.zeros((5, 5), bool)


class TestContourCoding(unittest.TestCase):
    def test_full_outline_gives_the_exact_shape(self):
        for mask in masks():
            np.testing.assert_array_equal(fill(*mask.shape, trace(mask)), mask)

    def test_round_trip(self):
        for mask in masks():
            for tolerance in (0.5, 1, 3):
                data, polygons = encode_contour(mask, tolerance)
                np.testing.assert_array_equal(decode_contour(data), fill(*mask.shape, polygons))

    def test_outline_stays_within_tolerance_of_the_lines(self):
        for mask in list(masks())[-3:-1]:
            for loop in trace(mask):
                for tolerance in (0.5, 1, 3):
                    corners = simplify(loop, tolerance)
                    if len(corners) < 3:
                        continue  # shrinks to a line, so encode_contour leaves it out
                    where = {tuple(p): i for i, p in enumerate(loop.tolist())}
                    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
                        i, j = where[tuple(a)], where[tuple(b)]
                        between = loop[np.arange(i, j if j > i else j + len(loop)) % len(loop)] - a
                        side = b - a
                        distance = abs(between[:, 0] * side[1] - between[:, 1] * side[0]) / np.hypot(*side)
                        self.assertLessEqual(distance.max(), 2 * tolerance + 1e-6)

    def test_optimized_streams_decode_and_trade_bits_for_error(self):
        for mask in masks():
            for curved, draw in ((False, fill), (True, fill_curves)):
                results = encode_contour_optimized(mask, (0.5, 10), curved)
                errors = []
                for data, polygons in results:
                    np.testing.assert_array_equal(decode_contour(data), draw(*mask.shape, polygons))
                    errors.append((decode_contour(data) != mask).sum())
                if mask.size > 5000:  # large smooth shapes
                    self.assertEqual(errors, sorted(errors))
                    self.assertGreater(len(results[0][0]), len(results[-1][0]))

    def test_sharp_curves_are_polygons(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = rng.integers(0, 80, (7, 2))
            sharp = np.column_stack([p, np.ones(7, int)])
            np.testing.assert_array_equal(fill_curves(40, 40, [sharp]), fill(40, 40, [p]))

    def test_refine_lowers_the_error(self):
        mask = list(masks())[-2]
        for curved in (False, True):
            polygons = [np.column_stack([p, np.ones(len(p), int)]) for p in (simplify(loop, 3) for loop in trace(mask)) if len(p) >= 3]
            wrong = [(fill_curves(*mask.shape, p) != mask).sum() for p in (polygons, refine(mask, polygons, 0, curved))]
            self.assertLess(wrong[1], wrong[0])

    def test_smooth_corners_help_a_disk(self):
        X, Y = np.mgrid[:120, :120]
        mask = (X - 60) ** 2 + (Y - 60) ** 2 < 50 ** 2
        (straight, _), = encode_contour_optimized(mask, (1,))
        (curved, _), = encode_contour_optimized(mask, (1,), True)
        cost = lambda data: (decode_contour(data) != mask).sum() + 8 * len(data)
        self.assertLess(cost(curved), 0.8 * cost(straight))

    def test_square_needs_few_corners(self):
        mask = np.zeros((60, 60), bool)
        mask[10:50, 10:50] = True
        data, (polygon,) = encode_contour(mask, 1)
        self.assertLessEqual(len(polygon), 5)
        self.assertLess(len(data), 16)

    def test_larger_tolerance_needs_fewer_bits(self):
        mask = list(masks())[-2]
        sizes = [len(encode_contour(mask, t)[0]) for t in (0.5, 1, 2, 4)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))


if __name__ == "__main__":
    unittest.main()
