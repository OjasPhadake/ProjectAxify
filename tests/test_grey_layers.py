"""Tests for threshold set layers. Run: python -m unittest discover tests"""
import sys
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from skimage.metrics import structural_similarity

from grey_layers import choose_levels, code_as_outline, code_as_skeleton, rebuild_image, ssim


class TestGreyLayers(unittest.TestCase):
    def test_levels_are_the_best_ones(self):
        image = np.random.default_rng(0).choice([3, 40, 90, 100, 180, 250], (30, 30), p=[.3, .1, .2, .1, .2, .1]).astype(np.uint8)

        def error(levels):
            parts = np.digitize(image, levels)
            return sum(((image[parts == k] - image[parts == k].mean()) ** 2).sum() for k in np.unique(parts))
        best = min(error(levels) for levels in combinations([40, 90, 100, 180, 250], 2))
        self.assertAlmostEqual(error(choose_levels(image, 2)[0]), best)

    def test_all_levels_rebuild_exactly(self):
        image = np.random.default_rng(1).choice([10, 80, 200], (20, 25)).astype(np.uint8)
        levels, means = choose_levels(image, 2)
        np.testing.assert_allclose(rebuild_image([image >= v for v in levels], means, False), image)

    def test_smoothing_hides_steps_of_a_ramp(self):
        image = np.tile(np.arange(200), (40, 1)).astype(np.uint8)
        levels, means = choose_levels(image, 4)
        masks = [image >= v for v in levels]
        errors = [np.abs(rebuild_image(masks, means, smooth)[:, 40:160] - image[:, 40:160]).mean() for smooth in (False, True)]
        self.assertLess(errors[1], 0.2 * errors[0])

    def test_ssim_matches_scikit_image(self):
        a = np.random.default_rng(2).integers(0, 256, (300, 60)).astype(np.uint8)
        b = (a * 0.7 + 20).astype(np.uint8)
        self.assertAlmostEqual(ssim(a, b, 64), structural_similarity(a, b), places=9)

    def test_layer_coders_are_close_and_handle_empty_layers(self):
        X, Y = np.mgrid[:80, :90]
        mask = np.hypot(X - 40, Y - 40) < 25
        for coder in (code_as_skeleton, code_as_outline):
            for target in (mask, ~mask):
                bits, result = coder(target, 0.5)
                self.assertLess((result != target).sum(), 0.05 * mask.sum())
                self.assertLess(bits, 600)
            for target in (np.zeros((9, 9), bool), np.ones((9, 9), bool)):
                self.assertFalse((coder(target, 0.01)[1] != target).any())


if __name__ == "__main__":
    unittest.main()
