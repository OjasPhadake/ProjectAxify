"""Correctness tests for the binary medial axis core. Run: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dma import integer_transforms, compute_dma, compute_dma_levels, format_dma, real_transform, test_segment as segment_passes
from reconstruct_blackwhite import reconstruct_blackwhite
from reconstruct_greyscale import reconstruct_greyscale
from reconstruct_colour import reconstruct_colour


def shapes():
    """Foreground masks (True = shape), including non-square ones and ones touching the image border."""
    rng = np.random.default_rng(0)
    for n, m in ((1, 9), (9, 1), (2, 2), (17, 30), (30, 17), (32, 32)):
        for density in (0.5, 0.9, 0.99):
            fg = rng.random((n, m)) < density
            fg[rng.integers(n), rng.integers(m)] = False  # at least one background pixel
            yield fg
    X, Y = np.mgrid[:40, :50]
    yield (X - 20) ** 2 + (Y - 25) ** 2 < 15 ** 2
    yield (abs(X - 20) < 12) & (abs(Y - 25) < 18)
    yield X < 30  # half plane, touches three borders
    yield X >= 1  # background only in the first row
    yield X < 39  # background only in the last row


def to_pixels(fg):
    return [[not bool(v) for v in row] for row in fg]  # BLACK (False) is the shape


def brute_force_d2(fg):
    X, Y = np.indices(fg.shape)
    bx, by = np.nonzero(~fg)
    return ((X[..., None] - bx) ** 2 + (Y[..., None] - by) ** 2).min(axis=-1)


class TestDistanceTransform(unittest.TestCase):
    def test_matches_brute_force(self):
        for fg in shapes():
            D2, _ = integer_transforms(to_pixels(fg))
            np.testing.assert_array_equal(np.array(D2), brute_force_d2(fg))

    def test_projection_is_a_nearest_background_pixel(self):
        for fg in shapes():
            D2, P = integer_transforms(to_pixels(fg))
            for x, y in np.ndindex(fg.shape):
                px, py = P[x][y]
                self.assertFalse(fg[px, py])
                self.assertEqual((x - px) ** 2 + (y - py) ** 2, D2[x][y])


    def test_projection_is_first_in_lexical_order(self):
        """The paper keeps a single projection: the first one in lexical order."""
        for fg in shapes():
            D2, P = integer_transforms(to_pixels(fg))
            background = np.argwhere(~fg)  # already in lexical order
            for x, y in np.ndindex(fg.shape):
                nearest = background[((background - (x, y)) ** 2).sum(axis=1).argmin()]
                self.assertEqual(tuple(P[x][y]), tuple(nearest))


class TestReconstruction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "out.png"
        self.blur = Path(tmp.name) / "blur.png"

    def unpruned(self, fg):
        D2, _ = integer_transforms(to_pixels(fg))
        x, y = (v.tolist() for v in np.nonzero(fg))
        return x, y, [D2[i][j] for i, j in zip(x, y)]

    def test_blackwhite_exact_without_pruning(self):
        for fg in shapes():
            reconstruct_blackwhite(*fg.shape, *self.unpruned(fg), self.path)
            out = np.array(Image.open(self.path).convert("L")) == 0
            np.testing.assert_array_equal(out, fg)

    def test_greyscale_exact_without_pruning(self):
        for fg in shapes():
            pts = self.unpruned(fg)
            reconstruct_greyscale(*fg.shape, *pts, [200] * len(pts[0]), 1, self.path, self.blur)
            np.testing.assert_array_equal(np.array(Image.open(self.path)), fg * 200)

    def test_colour_exact_without_pruning(self):
        for fg in shapes():
            pts = self.unpruned(fg)
            axes = [(*fg.shape, *pts, [c] * len(pts[0])) for c in (50, 100, 200)]
            reconstruct_colour(axes, 1, self.path, self.blur)
            np.testing.assert_array_equal(np.array(Image.open(self.path)), fg[..., None] * [50, 100, 200])

    def test_pruned_reconstruction_stays_inside_shape(self):
        for fg in shapes():
            pixels = to_pixels(fg)
            D2, P = integer_transforms(pixels)
            for delta in (1, 2, 4):
                pts = format_dma(compute_dma(pixels, delta, True, D2, P), D2, 1)
                reconstruct_blackwhite(*fg.shape, *pts, self.path)
                out = np.array(Image.open(self.path).convert("L")) == 0
                self.assertFalse((out & ~fg).any())


class TestFormatDma(unittest.TestCase):
    def test_points_stay_in_image(self):
        """Skeletons touching the border must not wrap around to negative coordinates."""
        n, m = 6, 8
        D2 = [[1] * m for _ in range(n)]
        x, y, _ = format_dma([[True] * m for _ in range(n)], D2, 1)
        self.assertEqual(sorted(zip(x, y)), [(i, j) for i in range(n) for j in range(m)])


class TestDelta(unittest.TestCase):
    def test_distance_is_exact_and_not_squared(self):
        rng = np.random.default_rng(4)
        for fg in shapes():
            D2, P = integer_transforms(to_pixels(fg))
            background = np.argwhere(~fg)
            for z in rng.random((30, 2)) * (np.array(fg.shape) - 1):
                # Conjecture 1 of the paper, only claimed for points on segments between projections
                self.assertGreaterEqual(real_transform(z, D2, P) + 1e-9,
                                        np.hypot(*(background - z).T).min())
            for x, y in np.argwhere(fg)[:30]:
                self.assertAlmostEqual(real_transform((x, y), D2, P), D2[x][y] ** 0.5)
                self.assertAlmostEqual(real_transform((x, y), D2, P, fast=True), D2[x][y] ** 0.5)

    def test_segments_match_definition(self):
        """Compare with a dense search for the largest disk centred on the segment (Eq. 3 and 9)."""
        X, Y = np.mgrid[:32, :32]
        blobs = np.sin(X / 3.1) + np.cos(Y / 4.3) + np.sin((X + Y) / 5.7) > -0.3  # touches the borders
        D2, P = integer_transforms(to_pixels(blobs))
        background = np.argwhere(~blobs)
        w = np.linspace(0, 1, 401)[:, None]
        checked = 0
        for x, y in np.argwhere(blobs):
            for v in ((x - 1, y), (x, y - 1)):
                if min(v) < 0 or not blobs[v] or P[x][y] == P[v[0]][v[1]]:
                    continue
                p, q = P[x][y], P[v[0]][v[1]]
                z = w * p + (1 - w) * q
                exact = np.sqrt(((z[:, None] - background) ** 2).sum(axis=2).min(axis=1)).max()
                a, b = np.floor(z + 0.5).astype(int).T
                rounded = np.sqrt(np.array(D2)[a, b].max())
                spacing = np.hypot(p[0] - q[0], p[1] - q[1]) / 400
                for delta in (1, 1.41, 2, 3):
                    checked += 1
                    if segment_passes(p, q, delta, D2, P):
                        self.assertGreaterEqual(exact + spacing, delta)
                    else:
                        self.assertLess(exact, delta + 0.002)
                    if segment_passes(p, q, delta, D2, P, fast=True):
                        self.assertGreaterEqual(rounded, delta)
        self.assertGreater(checked, 1000)

    def test_border_is_not_special(self):
        """A shape cut by the border has the same skeleton there as when transposed or flipped to another border."""
        fg = np.zeros((20, 30), bool)
        fg[0:9, 6:24] = True
        first_rows = np.array(compute_dma(to_pixels(fg), 2))
        last_rows = np.array(compute_dma(to_pixels(fg[::-1]), 2))[::-1]
        first_columns = np.array(compute_dma(to_pixels(fg.T), 2)).T
        self.assertTrue(first_rows[0].any())
        np.testing.assert_array_equal(first_rows[0], last_rows[0])
        np.testing.assert_array_equal(first_rows[0], first_columns[0])

    def test_levels_match_separate_deltas(self):
        deltas = (1, 1.41, 2, 3, 5)
        for fg in shapes():
            pixels = to_pixels(fg)
            for fast in (False, True):
                levels = np.array(compute_dma_levels(pixels, deltas, fast))
                for i, delta in enumerate(deltas):
                    np.testing.assert_array_equal(levels > i, np.array(compute_dma(pixels, delta, fast)))

    def test_position_does_not_matter(self):
        X, Y = np.mgrid[:40, :40]
        fg = ((X - 15) / 9) ** 2 + ((Y - 16) / 12) ** 2 < 1
        for fast in (False, True):
            a = np.array(compute_dma(to_pixels(fg), 2, fast))
            b = np.array(compute_dma(to_pixels(np.roll(fg, (1, 1), (0, 1))), 2, fast))
            np.testing.assert_array_equal(np.roll(a, (1, 1), (0, 1)), b)

    def test_distance_just_under_delta_finishes(self):
        D2 = [[5] * 20 for _ in range(20)]
        self.assertFalse(segment_passes((0, 0), (0, 19), 5 ** 0.5 + 1e-12, D2, None, fast=True))

    def test_delta_is_a_length_in_pixels(self):
        """A bar of half-width w keeps its centre line for delta < w and loses it for delta > w."""
        w = 6
        fg = np.zeros((60, 2 * w + 11), bool)
        fg[5:55, 5:5 + 2 * w - 1] = True  # nearest background is w pixels from the centre line
        pixels = to_pixels(fg)
        self.assertTrue(np.array(compute_dma(pixels, w - 1))[30].any())
        self.assertFalse(np.array(compute_dma(pixels, w + 1)).any())


if __name__ == "__main__":
    unittest.main()
