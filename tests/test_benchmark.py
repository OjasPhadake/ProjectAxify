"""Tests for the benchmark's metrics. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from benchmark import bd_rate, best_curve, bits_at, hausdorff, lossless_bits, rebuild, topology
from utility import fill_disk


class TestMetrics(unittest.TestCase):
    def test_bd_rate(self):
        bits = np.array([100, 200, 400, 800])
        error = np.array([40, 20, 10, 5])
        self.assertAlmostEqual(bd_rate((bits, error), (bits, error)), 0)
        self.assertAlmostEqual(bd_rate((bits, error), (0.9 * bits, error)), -10)
        self.assertAlmostEqual(bd_rate((bits, error), (1.5 * bits[::-1], error[::-1])), 50)
        self.assertTrue(np.isnan(bd_rate((bits, error), (bits, error / 100))))

    def test_best_curve_per_shape_is_never_worse(self):
        rng = np.random.default_rng(0)
        bits = np.sort(rng.random((20, 6)), axis=1)[:, ::-1] * 1000
        error = np.sort(rng.random((20, 6)), axis=1) * 50
        b, e = best_curve(bits, error, True)
        for fixed_b, fixed_e in zip(bits.mean(axis=0), error.mean(axis=0)):
            for lam in (0.001, 0.01, 0.1):
                self.assertLessEqual((e + lam * b).min(), fixed_e + lam * fixed_b + 0.5)

    def test_bits_at(self):
        curve = np.array([100., 400.]), np.array([4., 1.])
        self.assertAlmostEqual(bits_at(curve, 4), 100)
        self.assertAlmostEqual(bits_at(curve, 2), 200)
        self.assertTrue(np.isnan(bits_at(curve, 0.5)))

    def test_rebuild_matches_the_decoder(self):
        rng = np.random.default_rng(1)
        for count in (0, 1, 5, 60):
            x, y = rng.integers(0, 40, count).tolist(), rng.integers(0, 25, count).tolist()
            D2 = rng.integers(1, 300, count).tolist()
            pixels = [[False] * 25 for _ in range(40)]
            for point in zip(x, y, D2):
                fill_disk(pixels, *point, True)
            np.testing.assert_array_equal(rebuild(40, 25, x, y, D2), np.array(pixels))

    def test_topology(self):
        mask = np.zeros((20, 20), bool)
        mask[2:9, 2:9] = True
        self.assertEqual(topology(mask), (1, 1))
        mask[5, 5] = False
        self.assertEqual(topology(mask), (1, 2))
        mask[12:15, 12:15] = True
        self.assertEqual(topology(mask), (2, 2))

    def test_hausdorff(self):
        a = np.zeros((20, 20), bool)
        b = a.copy()
        a[5, 5] = b[5, 5] = b[5, 9] = True
        self.assertEqual(hausdorff(a, b), 4)
        self.assertEqual(hausdorff(a, a), 0)
        self.assertEqual(hausdorff(a, np.zeros_like(a)), float('inf'))

    def test_lossless_reference_grows_with_detail(self):
        plain = np.zeros((64, 64), bool)
        plain[10:50, 10:50] = True
        self.assertLess(lossless_bits(plain), lossless_bits(np.random.default_rng(0).random((64, 64)) < 0.5))


if __name__ == "__main__":
    unittest.main()
