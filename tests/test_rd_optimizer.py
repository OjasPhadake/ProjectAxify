"""Tests for the per-branch optimizer. Run: python -m unittest discover tests"""
import sys
import unittest
from itertools import combinations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dma import compute_dma_levels, integer_transforms
from mat_polylines import decode_polylines, draw, longest_branches, split
from rd_optimizer import (SHIFTS, Canvas, Prepared, encode_branches, encode_global, encode_optimized, encode_solved,
                          optimize, refine, solve, step_bits)


def shape():
    """A bar with a real limb and a one-pixel bump."""
    mask = np.zeros((60, 110), bool)
    mask[25:42, 5:105] = True
    mask[5:25, 60:72] = True
    mask[24, 20:23] = True
    pixels = (~mask).tolist()
    D2, P = integer_transforms(pixels)
    levels = np.array(compute_dma_levels(pixels, (1, 4), False, D2, P))
    return mask, [levels > 0, levels > 1], np.sqrt(np.array(D2))


class TestOptimizer(unittest.TestCase):
    def test_canvas_counts_wrong_pixels(self):
        mask, _, _ = shape()
        canvas = Canvas(mask)
        rng = np.random.default_rng(0)
        wrong, pieces = int(mask.sum()), []
        for _ in range(30):
            a, b = rng.integers((0, 0, 1), (60, 110, 30), (2, 3))
            pieces.append(canvas.render(a, b))
            wrong += canvas.change(pieces[-1:], 1)
            self.assertEqual(wrong, ((canvas.count > 0) != mask).sum())
        for piece in pieces:
            wrong += canvas.change([piece], -1)
            self.assertEqual(wrong, ((canvas.count > 0) != mask).sum())

    def test_refine_never_makes_it_worse(self):
        mask, skeletons, radii = shape()
        branches, cost, _ = optimize(mask, split(skeletons[0], radii, 0), 0)
        before = (draw(*mask.shape, [c for c, _ in branches]) != mask).sum()
        self.assertEqual(cost, before)
        after = (draw(*mask.shape, [c for c, _ in refine(mask, branches, 0)]) != mask).sum()
        self.assertLessEqual(after, before)

    def test_refined_branches_decode_unchanged(self):
        # Moving a branch must move the branches that start on it, exactly like the decoder does
        rng = np.random.default_rng(1)
        mask, _, _ = shape()
        for _ in range(6):
            branches = [(rng.integers((10, 10, 4), (50, 100, 20), (4, 3)), None)]
            for parent in (0, 0, 1, 2):
                branches.append((np.concatenate([branches[parent][0][1:2], rng.integers((5, 5, 2), (55, 105, 16), (3, 3))]), parent))
            result = refine(mask, branches, 0.2, passes=2)
            _, decoded = encode_branches(*mask.shape, result)
            self.assertEqual(sorted(c.tolist() for c in decoded), sorted(c.tolist() for c, _ in result))

    def test_global_streams_decode(self):
        mask, skeletons, radii = shape()
        for data, branches in encode_global(mask, skeletons, radii, (0.1, 10)):
            np.testing.assert_array_equal(decode_polylines(data), draw(*mask.shape, branches))

    def test_stream_decodes_and_higher_lam_needs_fewer_bits(self):
        mask, skeletons, radii = shape()
        results = encode_optimized(mask, skeletons, radii, (0.1, 1, 10, 1000))
        errors = []
        for data, branches in results:
            result = decode_polylines(data)
            np.testing.assert_array_equal(result, draw(*mask.shape, branches))
            errors.append((result != mask).sum())
        sizes = [len(data) for data, _ in results]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertEqual(errors, sorted(errors))
        self.assertLess(errors[0], 0.03 * mask.sum())

    def test_never_worse_than_one_choice_for_all(self):
        mask, skeletons, radii = shape()
        lams = (0.1, 1, 10)
        cost = lambda result, lam: (draw(*mask.shape, result[1]) != mask).sum() + lam * 8 * len(result[0])
        one, local = (f(mask, skeletons, radii, lams) for f in (encode_global, encode_optimized))
        for lam, a, b in zip(lams, one, local):
            self.assertLessEqual(cost(b, lam), cost(a, lam))

    def test_limb_is_kept_and_bump_is_dropped(self):
        mask, skeletons, radii = shape()
        (data, branches), = encode_optimized(mask, skeletons, radii, (1,))
        result = decode_polylines(data)
        self.assertGreater(result[8:25, 60:72].mean(), 0.8)
        self.assertFalse(result[23, 18:25].any())

    def test_longest_branches_cover_every_pixel_once(self):
        cross = {(x, 20) for x in range(41)} | {(20, y) for y in range(41)}
        branches = longest_branches(cross)
        self.assertEqual(sorted(p for b in branches for p in b[1:]), sorted(cross))
        self.assertEqual(len(branches), 3)
        self.assertEqual(max(map(len, branches)), 42)

    def test_shortest_path_matches_brute_force(self):
        mask, skeletons, radii = shape()
        points = split(skeletons[1], radii, 0)[0][0][::9][:7]
        prepared = Prepared(mask, [(points, None)])
        b = prepared.branches[0]
        count, free, lam = len(b['index']), np.ones(mask.shape, dtype=bool), 2
        wrong = np.diff(np.append(0, b['ends'])).reshape(-1, len(SHIFTS), len(SHIFTS))
        pairs = {pair: k for k, pair in enumerate(zip(*(v.tolist() for v in np.triu_indices(count, 1))))}
        lost = np.bincount(b['owner'], minlength=count)
        best = np.inf
        # Every choice of corners and radii that covers the whole branch
        for size in range(count - 1):
            for middle in combinations(range(1, count - 1), size):
                way = (0, *middle, count - 1)
                for shifts in product(range(len(SHIFTS)), repeat=len(way)):
                    parts = [(pairs[a, c], s, t) for a, c, s, t in zip(way, way[1:], shifts, shifts[1:])]
                    corners = np.array([b['nodes'][k, s] for k, s in zip(way, shifts)])
                    if all(b['useful'][part] for part in parts):
                        best = min(best, sum(wrong[part] for part in parts) + lam * step_bits(np.diff(corners, axis=0)))
        self.assertEqual(len(lost), count)
        corners = prepared.shortest_path(0, free, lam, 0, len(points) - 1)
        found = [int(np.flatnonzero((b['nodes'] == c).all(axis=2).any(axis=1))[0]) for c in corners]
        shifts = [int(np.flatnonzero((b['nodes'][k] == c).all(axis=1))[0]) for k, c in zip(found, corners)]
        cost = sum(wrong[pairs[a, c], s, t] for a, c, s, t in zip(found, found[1:], shifts, shifts[1:]))
        self.assertAlmostEqual(cost + lam * step_bits(np.diff(corners, axis=0)), best)

    def test_solver_streams_decode_and_local_is_never_worse(self):
        mask, skeletons, radii = shape()
        lams = (0.3, 5)
        results = encode_solved(mask, skeletons, radii, lams)
        for lam, one, local in zip(lams, results[False], results[True]):
            for data, branches in (one, local):
                np.testing.assert_array_equal(decode_polylines(data), draw(*mask.shape, branches))
            cost = lambda v: (draw(*mask.shape, v[1]) != mask).sum() + lam * 8 * len(v[0])
            self.assertLessEqual(cost(local), cost(one))

    def test_solver_cuts_a_useless_end_only_if_local(self):
        # The tip of the wedge covers few pixels, so its bits are not worth it
        mask = np.zeros((60, 160), bool)
        X, Y = np.mgrid[:60, :160]
        mask[(abs(X - 30) < 18) & (Y > 5) & (Y < 70)] = True
        mask[(abs(X - 30) < 2) & (Y >= 70) & (Y < 150)] = True
        pixels = (~mask).tolist()
        D2, P = integer_transforms(pixels)
        skeleton = np.array(compute_dma_levels(pixels, (1,), False, D2, P)) > 0
        prepared = Prepared(mask, split(skeleton, np.sqrt(np.array(D2)), 0))
        reach = lambda branches: max(c[:, 1].max() for c, _ in branches)
        self.assertGreater(reach(solve(prepared, 20, False)), 140)
        self.assertLess(reach(solve(prepared, 20, True)), 100)


if __name__ == "__main__":
    unittest.main()
