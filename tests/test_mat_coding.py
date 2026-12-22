"""Tests for the lossless medial axis coder. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dma import integer_transforms, compute_dma, format_dma
from mat_coding import Encoder, Decoder, encode_mat, encode_mat_options, decode_mat, mat_bits


class TestArithmeticCoder(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(1)
        for skew in (0.5, 0.01, 0.999):
            bits = (rng.random(5000) < skew).tolist()
            numbers = rng.integers(0, 1000, 500).tolist()
            enc = Encoder()
            for i, b in enumerate(bits):
                enc.bit(i % 3, b)
            for v in numbers:
                enc.uniform(1000, v)
            dec = Decoder(enc.finish())
            self.assertEqual([dec.bit(i % 3) for i in range(5000)], bits)
            self.assertEqual([dec.uniform(1000) for _ in numbers], numbers)

    def test_size_is_close_to_entropy(self):
        bits = np.random.default_rng(2).random(20000) < 0.05
        enc = Encoder()
        for b in bits:
            enc.bit(0, bool(b))
        p = bits.mean()
        entropy = -20000 * (p * np.log2(p) + (1 - p) * np.log2(1 - p))
        self.assertLess(8 * len(enc.finish()), 1.05 * entropy)


class TestMatCoding(unittest.TestCase):
    def check(self, n, m, x, y, D2):
        data = encode_mat(n, m, x, y, D2)
        n2, m2, *points = decode_mat(data)
        self.assertEqual((n2, m2), (n, m))
        self.assertEqual(list(zip(*points)), sorted(zip(x, y, D2)))
        self.check_approximate(n, m, x, y, D2)
        return data

    def check_approximate(self, n, m, x, y, D2):
        settings = [(mode, e) for mode in ('round', 'lines') for e in (0.25, 0.5, 1, 3)]
        for (mode, e), (data, new_D2) in zip(settings, encode_mat_options(n, m, x, y, D2, settings), strict=True):
            n2, m2, *points = decode_mat(data)
            self.assertEqual((n2, m2), (n, m))
            self.assertEqual(list(zip(*points)), sorted(zip(x, y, new_D2)))
            for old, new in zip(D2, new_D2):
                # Radii below 1 become 1. Rounding D2 to an integer moves the radius a little more
                slack = abs(max(new - 0.5, 0) ** 0.5 - (new + 0.5) ** 0.5)
                self.assertLessEqual(abs(max(old, 1) ** 0.5 - new ** 0.5), e + slack + 1e-9)

    def test_edge_cases(self):
        self.check(5, 7, [], [], [])
        self.check(1, 1, [0], [0], [1])
        self.check(300, 200, [299], [199], [100 ** 2 + 7 ** 2])
        self.check(1, 50, [0] * 50, list(range(50)), [1] * 50)
        self.check(50, 1, list(range(50)), [0] * 50, [4] * 50)

    def test_random_sets(self):
        rng = np.random.default_rng(3)
        for density in (0.02, 0.2, 0.5, 0.9, 1):
            for n, m in ((8, 8), (13, 40), (40, 13)):
                x, y = (v.tolist() for v in np.nonzero(rng.random((n, m)) < density))
                a, b = rng.integers(0, 6, (2, len(x)))
                self.check(n, m, x, y, (a * a + b * b).tolist())

    def test_real_skeletons_and_smaller_than_fixed_length(self):
        X, Y = np.mgrid[:90, :120]
        ellipses = ((X - 40) / 25) ** 2 + ((Y - 50) / 45) ** 2 < 1
        ellipses |= ((X - 60) / 28) ** 2 + ((Y - 80) / 12) ** 2 < 1
        ring = abs(np.hypot(X - 45, Y - 60) - 30) < 7
        for fg in (ellipses, ring, ellipses ^ ring):
            pixels = [[not bool(v) for v in row] for row in fg]
            D2, P = integer_transforms(pixels)
            for delta in (1, 2, 4):
                for skip in (1, 3):
                    points = format_dma(compute_dma(pixels, delta, True, D2, P), D2, skip)
                    data = self.check(90, 120, *points)
                    if skip == 1:
                        self.assertLess(len(data), 4 * len(points[0]) / 2)

    def test_straight_wedge_needs_few_bits_as_lines(self):
        """The radius of a wedge changes linearly, so its whole axis is a single piece."""
        y = list(range(10, 190))
        radius = [5 + v // 5 for v in range(180)]
        exact, lines = (mat_bits(101, 200, [50] * 180, y, [r * r for r in radius], *s) for s in ((), ('lines', 1)))
        self.assertLess(lines, 150)
        self.assertLess(lines, exact / 3)

    def test_input_order_does_not_matter(self):
        x, y, D2 = [3, 1, 2], [3, 1, 2], [4, 1, 2]
        self.assertEqual(encode_mat(9, 9, x, y, D2), encode_mat(9, 9, x[::-1], y[::-1], D2[::-1]))
        self.assertEqual(mat_bits(9, 9, x, y, D2), 8 * len(encode_mat(9, 9, x, y, D2)))

    def test_bad_input_is_rejected(self):
        for bad in (([-1], [0], [1]), ([0], [9], [1]), ([0], [0], [3]), ([0], [0], [-1]),
                    ([0], [0], [1 << 62]), ([0, 0], [0, 0], [1, 2]), ([0, 1], [0], [1])):
            with self.assertRaises(ValueError):
                encode_mat(9, 9, *bad)
        for setting in (('lines', 0), ('round', -1), ('exact', 1), ('lines', 0.3), ('curves', 1)):
            with self.assertRaises(ValueError):
                encode_mat(9, 9, [0], [0], [1], *setting)
        with self.assertRaises(ValueError):
            decode_mat(b"\xff")


if __name__ == "__main__":
    unittest.main()
