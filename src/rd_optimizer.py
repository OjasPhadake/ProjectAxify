"""Rate-distortion optimization of a skeleton stored as straight pieces (see mat_polylines).

Instead of one delta and one tolerance for the whole shape, every branch gets its own choice: leave it out (what a
high local delta would do), or keep it with one of several tolerances. The choices minimise J = D + lam * R, where D is
the number of wrong pixels and R the estimated bits. Afterwards single corners are moved by one unit or removed where
that lowers J (refine). For comparison, encode_global does the same with one delta and tolerance for the whole shape.
The decoder does not need to know the choices, so they cost no bits.
"""
from functools import lru_cache

import numpy as np

from mat_coding import Encoder, write_varint
from mat_polylines import RADIUS_UNIT, VERSION, closest_place, code_trees, cover, draw, pieces_of, places, simplify, split

TOLERANCES = (0.25, 0.5, 1, 1.5, 2, 3, 5)


# Function to find the integer corners of a branch for a tolerance. The same branch comes back for many settings,
# so results are remembered
def corners_of(points, tolerance):
    return _corners_of(np.asarray(points, dtype=float).tobytes(), tolerance).copy()


@lru_cache(maxsize=5000)
def _corners_of(data, tolerance):
    points = np.frombuffer(data).reshape(-1, 3)
    return np.floor(points[simplify(points, tolerance)] / (1, 1, RADIUS_UNIT) + 0.5).astype(int)


# Function to estimate the bits of the steps between corners (a k x 3 array). Close to what the adaptive coder needs
def step_bits(steps):
    return 1.15 * (4 + 1.5 * np.log2(1 + np.abs(steps)).sum(axis=-1)).sum()


# Coverage of the image by pieces, with the number of wrong pixels
class Canvas:
    def __init__(self, mask):
        self.mask = mask
        self.count = np.zeros(mask.shape, dtype=np.int16)

    # Render one piece. Returns its window in the image and its pixels
    def render(self, a, b):
        return cover(*self.mask.shape, a, b)

    # Add (sign = 1) or remove (sign = -1) pieces. Returns the change in the number of wrong pixels
    def change(self, pieces, sign):
        total = 0
        for window, pixels in pieces:
            count, inside = self.count[window], self.mask[window]
            flipped = pixels & (count == (0 if sign > 0 else 1))
            good = np.count_nonzero(flipped & inside)
            total += sign * (np.count_nonzero(flipped) - 2 * good)
            np.add(count, sign, out=count, where=pixels)
        return total

    # Render all pieces between corners
    def pieces(self, corners):
        return [self.render(a, b) for a, b in pieces_of(corners)]

    # Join pieces into one window
    def join(self, pieces):
        x0, x1 = min(w[0].start for w, _ in pieces), max(w[0].stop for w, _ in pieces)
        y0, y1 = min(w[1].start for w, _ in pieces), max(w[1].stop for w, _ in pieces)
        pixels = np.zeros((x1 - x0, y1 - y0), dtype=bool)
        for (rows, columns), part in pieces:
            pixels[rows.start - x0:rows.stop - x0, columns.start - y0:columns.stop - y0] |= part
        return (slice(x0, x1), slice(y0, y1)), pixels


# Function to list the options of each branch, as (corners, joined piece, bits). They are the same for every lam
# Also returns for each branch which option belongs to each of the tolerances
def list_options(mask, trees):
    canvas = Canvas(mask)
    options, places = [], []
    for points, parent in trees:
        found, place = {}, {}
        for tolerance in TOLERANCES:
            corners = corners_of(points, tolerance)
            for shift in (0, -1):
                moved = np.maximum(corners + (0, 0, shift), (0, 0, 1))
                found.setdefault(moved.tobytes(), moved)
                if not shift:
                    place[tolerance] = list(found).index(moved.tobytes())
        places.append(place)
        # Starting a branch costs its place and its number of corners, or a full position for a new tree
        start = 7 if parent is not None else 2 + np.log2(mask.size) + 6
        options.append([(c, canvas.join(canvas.pieces(c)), start + step_bits(np.diff(c, axis=0))) for c in found.values()])
    return options, places


# Function to optimize the branches of a skeleton for one lam (wrong pixels per bit)
# Returns the branches as (corners, parent) for code_trees, with the parents numbered among the kept ones,
# the cost J, and which of the trees were kept
# Starts with all branches at the given tolerance, or at their cheapest option
def optimize(mask, trees, lam, options=None, tolerance=None, passes=5):
    canvas = Canvas(mask)
    children = [[] for _ in trees]
    for i, (_, parent) in enumerate(trees):
        if parent is not None:
            children[parent].append(i)

    if options is None:
        options = list_options(mask, trees)
    options, places = options

    if tolerance is None:
        chosen = [min(o, key=lambda v: v[2]) for o in options]
    else:
        chosen = [o[place[tolerance]] for o, place in zip(options, places)]
    for option in chosen:
        canvas.change([option[1]], 1)
    kept = [True] * len(trees)

    # Improve one branch at a time, with all others fixed
    for _ in range(passes):
        changed = False
        for i in range(len(trees) - 1, -1, -1):
            if kept[i]:
                canvas.change([chosen[i][1]], -1)
            elif trees[i][1] is not None and not kept[trees[i][1]]:
                continue
            # Leaving a branch out is only possible when nothing starts on it
            best, best_cost = None, 0 if not any(kept[c] for c in children[i]) else np.inf
            for option in options[i]:
                window, pixels = option[1]
                added = pixels & (canvas.count[window] == 0)
                cost = np.count_nonzero(added) - 2 * np.count_nonzero(added & canvas.mask[window]) + lam * option[2]
                if cost < best_cost - 1e-9:
                    best, best_cost = option, cost
            changed |= (best is not None) != kept[i] or (best is not None and best is not chosen[i])
            kept[i] = best is not None
            if best is not None:
                chosen[i] = best
                canvas.change([best[1]], 1)
        if not changed:
            break

    number = {i: k for k, i in enumerate(i for i in range(len(trees)) if kept[i])}
    cost = np.count_nonzero((canvas.count > 0) != mask) + lam * sum(chosen[i][2] for i in number)
    return [(chosen[i][0], None if trees[i][1] is None else number[trees[i][1]]) for i in number], cost, kept


# Function to move single corners by one unit, or remove them, where that lowers J = D + lam * R
# A child starts on its parent, so it follows when the parent changes, exactly as in the decoder
def refine(mask, branches, lam, passes=4):
    n, m = mask.shape
    canvas = Canvas(mask)
    corners = [c for c, _ in branches]
    children = [[] for _ in branches]
    for i, (_, parent) in enumerate(branches):
        if parent is not None:
            children[parent].append(i)
    rendered = {}

    def piece(key):
        if key not in rendered:
            rendered[key] = canvas.render(key[:3], key[3:])
        return rendered[key]

    def keys(c):
        return [(*a, *b) for a, b in pieces_of(c.tolist())]

    # List the branches that change when branch i gets new corners: itself, and the children that start elsewhere
    def follow(i, new, changes):
        changes.append((i, new))
        if children[i]:
            spots = places(new)
            for child in children[i]:
                start = spots[closest_place(spots, corners[child][0])]
                if (start != corners[child][0]).any():
                    follow(child, np.concatenate([start[None], corners[child][1:]]), changes)
        return changes

    # Apply changes to the canvas. Returns the change in J
    def apply(changes):
        cost = 0
        for i, new in changes:
            before, after = keys(corners[i]), keys(new)
            both = set(before) & set(after)
            cost += canvas.change([piece(k) for k in before if k not in both], -1)
            cost += canvas.change([piece(k) for k in after if k not in both], 1)
            cost += lam * (step_bits(np.diff(new, axis=0)) - step_bits(np.diff(corners[i], axis=0)))
        return cost

    def undo(changes):
        for i, new in changes:
            before, after = keys(corners[i]), keys(new)
            both = set(before) & set(after)
            canvas.change([piece(k) for k in after if k not in both], -1)
            canvas.change([piece(k) for k in before if k not in both], 1)

    # Put every child where the decoder will start it
    for i, (_, parent) in enumerate(branches):
        if parent is None:
            for k, new in follow(i, corners[i], []):
                corners[k] = new
    for c in corners:
        canvas.change([piece(k) for k in keys(c)], 1)

    for _ in range(passes):
        improved = False
        for i, (_, parent) in enumerate(branches):
            # The first corner of a child is given by its parent
            k = 0 if parent is None else 1
            while k < len(corners[i]):
                c = corners[i]
                options = []
                for axis, step in ((2, -1), (2, 1), (0, -1), (0, 1), (1, -1), (1, 1)):
                    moved = c.copy()
                    moved[k, axis] += step
                    x, y, radius = moved[k]
                    if 0 <= x < n and 0 <= y < m and radius >= 1:
                        options.append((moved, 1))
                # A tree needs its first corner, and a child one more
                if k > 0 and len(c) > (1 if parent is None else 2):
                    options.append((np.delete(c, k, axis=0), 0))
                best, best_cost = None, -1e-9
                for new, forward in options:
                    changes = follow(i, new, [])
                    cost = apply(changes)
                    undo(changes)
                    if cost < best_cost:
                        best, best_cost = (changes, forward), cost
                if best is None:
                    k += 1
                    continue
                changes, forward = best
                apply(changes)
                for j, new in changes:
                    corners[j] = new
                improved = True
                k += forward
        if not improved:
            break
    return [(c, parent) for c, (_, parent) in zip(corners, branches)]


# Function to code optimized branches. Returns the bytes (for decode_polylines) and the decoded branches
def encode_branches(n, m, branches):
    coder = Encoder()
    decoded = code_trees(coder, n, m, branches)
    return bytes([VERSION]) + write_varint(n) + write_varint(m) + coder.finish(), decoded


# Function to list the solutions with one delta and one tolerance for the whole shape
# Returns (wrong pixels, bits, branches, trees, index of the skeleton, tolerance) for each
def list_global(mask, skeletons, radii):
    found = []
    for index, skeleton in enumerate(skeletons):
        for tolerance in TOLERANCES:
            trees = split(skeleton, radii, tolerance)
            branches = []
            for points, parent in trees:
                branches.append((corners_of(points, tolerance), parent))
            data, decoded = encode_branches(*mask.shape, branches)
            found.append((count_wrong(mask, decoded), 8 * len(data), branches, trees, index, tolerance))
    return found


# Function to count the wrong pixels of decoded branches
def count_wrong(mask, decoded):
    return np.count_nonzero(draw(*mask.shape, decoded) != mask)


# Function to optimize with one delta and one tolerance for the whole shape: the best pair for each lam. If refined, the
# best three pairs are refined and the best result is chosen by its real bits
# Returns for each lam the bytes and the decoded branches
def encode_global(mask, skeletons, radii, lams, refined=True, found=None):
    found = found or list_global(mask, skeletons, radii)
    results = []
    for lam in lams:
        best = sorted(found, key=lambda v: v[0] + lam * v[1])[:3 if refined else 1]
        results.append(cheapest(mask, lam, [refine(mask, v[2], lam) if refined else v[2] for v in best]))
    return results


# Function to code several versions and keep the one with the lowest J, using the real error and bits
def cheapest(mask, lam, versions):
    return min((encode_branches(*mask.shape, v) for v in versions),
               key=lambda v: count_wrong(mask, v[1]) + lam * 8 * len(v[0]))


# Function to optimize with a choice per branch. Starts from the best solution with one delta and one tolerance for each
# skeleton, so the result is never worse than encode_global. After branches are left out, the rest is split again, so that
# limbs that were cut at a spur become whole. The best result is chosen by its real bits
# Returns for each lam the bytes (for decode_polylines) and the decoded branches
def encode_optimized(mask, skeletons, radii, lams, refined=True, found=None):
    n, m = mask.shape
    found = found or list_global(mask, skeletons, radii)
    baseline = encode_global(mask, skeletons, radii, lams, refined, found)
    options = {}
    results = []
    for lam, first in zip(lams, baseline):
        candidates = [first]
        starts = [min((f for f in found if f[4] == i), key=lambda v: v[0] + lam * v[1]) for i in range(len(skeletons))]
        for _, _, _, trees, index, tolerance in sorted(starts, key=lambda v: v[0] + lam * v[1])[:3]:
            key = index, tolerance
            if key not in options:
                options[key] = list_options(mask, trees)
            branches, cost, kept = optimize(mask, trees, lam, options[key], tolerance)
            while not all(kept) and any(kept):
                skeleton = np.zeros((n, m), dtype=bool)
                for (points, _), keep in zip(trees, kept):
                    if keep:
                        skeleton[points[:, 0].astype(int), points[:, 1].astype(int)] = True
                again = split(skeleton, radii, 0)
                result = optimize(mask, again, lam, tolerance=tolerance)
                if result[1] >= cost - 1e-9:
                    break
                (branches, cost, kept), trees = result, again
            candidates.append(encode_branches(n, m, refine(mask, branches, lam) if refined else branches))
        results.append(min(candidates, key=lambda v: count_wrong(mask, v[1]) + lam * 8 * len(v[0])))
    return results


# One skeleton prepared for the shortest path solver: its trees, and for each branch the wrong pixels of every possible
# piece. A piece runs between two of at most POINTS points of the branch, with each radius rounded or one unit smaller.
# To make errors add up along the branch, each pixel counts only for the piece that has the closest point of the branch
POINTS = 24
SHIFTS = (0, -1)


class Prepared:
    def __init__(self, mask, trees):
        self.mask, self.trees = mask, trees
        self.children = [[] for _ in trees]
        self.junction = [0] * len(trees)
        for i, (points, parent) in enumerate(trees):
            if parent is not None:
                self.children[parent].append(i)
                self.junction[i] = int(np.abs(trees[parent][0][:, :2] - points[0, :2]).sum(axis=1).argmin())
        self.branches = [self.prepare(points) for points, _ in trees]

    def prepare(self, points):
        n, m = self.mask.shape
        # Points to choose from: the corners for some tolerances, and evenly spaced ones
        chosen = {0, len(points) - 1}
        for tolerance in (3, 1.5, 0.75):
            new = chosen | set(simplify(points, tolerance))
            if len(new) <= POINTS:
                chosen = new
        for k in np.linspace(0, len(points) - 1, POINTS).astype(int).tolist():
            if len(chosen) < POINTS:
                chosen.add(k)
        index = np.array(sorted(chosen))
        nodes = np.floor(points[index] / (1, 1, RADIUS_UNIT) + 0.5).astype(int)
        nodes = np.maximum(nodes[:, None] + [(0, 0, s) for s in SHIFTS], (0, 0, 1))
        # The closest point of the branch for each pixel around it
        reach = points[:, 2].max() + 3
        low = np.maximum(np.floor(points[:, :2].min(axis=0) - reach), 0).astype(int)
        high = np.minimum(np.ceil(points[:, :2].max(axis=0) + reach) + 1, (n, m)).astype(int)
        window = slice(low[0], high[0]), slice(low[1], high[1])
        X, Y = np.mgrid[window]
        best, owner = np.full(X.shape, np.inf), np.zeros(X.shape, dtype=np.int32)
        for k, (x, y, r) in enumerate(points):
            distance = np.hypot(X - x, Y - y) - r
            closer = distance < best
            best[closer], owner[closer] = distance[closer], k
        inside = self.mask[window]
        count = len(index)
        # Pieces with more wrong pixels than this are never useful, unless there is no other way
        limit = 0.05 * self.mask.sum() + 50
        flat, sizes, useful = [], [], []
        for a in range(count):
            for b in range(a, count):
                if a == b and count > 1:
                    continue
                own = (owner > index[a]) & (owner <= index[b])
                if a == 0 or a == b:
                    own |= owner == index[a]
                box = np.nonzero(own.any(axis=1))[0], np.nonzero(own.any(axis=0))[0]
                if not len(box[0]):
                    sizes += [0] * len(SHIFTS) ** 2
                    useful += [True] * len(SHIFTS) ** 2
                    continue
                part = slice(box[0][0], box[0][-1] + 1), slice(box[1][0], box[1][-1] + 1)
                offset = np.array([low[0] + part[0].start, low[1] + part[1].start, 0])
                own, target = own[part], inside[part]
                for s in range(len(SHIFTS)):
                    for t in range(len(SHIFTS)):
                        covered = np.zeros(own.shape, dtype=bool)
                        place, pixels = cover(*own.shape, nodes[a, s] - offset, nodes[b, t] - offset)
                        covered[place] = pixels
                        x, y = np.nonzero(own & (covered != target))
                        useful.append(len(x) <= limit or b == a + 1)
                        sizes.append(len(x) if useful[-1] else 0)
                        if useful[-1]:
                            flat.append(((x + offset[0]) * m + y + offset[1]).astype(np.int32))
        shape = (count, count, len(SHIFTS), len(SHIFTS))
        steps = nodes[None, :, None, :] - nodes[:, None, :, None]
        bits = 1.15 * (4 + 1.5 * np.log2(1 + np.abs(steps)).sum(axis=-1))
        x, y = np.nonzero(inside)
        return {'index': index, 'nodes': nodes, 'bits': bits,
                'flat': np.concatenate(flat) if flat else np.zeros(0, np.int32), 'ends': np.cumsum(sizes),
                'useful': np.array(useful).reshape(-1, len(SHIFTS), len(SHIFTS)),
                'shape': shape, 'owned': (x + low[0]) * m + y + low[1], 'owner': owner[x, y]}

    # Find the best corners of branch i when only the free pixels count. The branch may start at its points up to first and
    # end at its points from last on. Returns the corners
    def shortest_path(self, i, free, lam, first, last):
        b = self.branches[i]
        index, nodes, count = b['index'], b['nodes'], len(b['index'])
        free = free.ravel()
        if count == 1:
            return nodes[0, :1].copy()
        total = np.append(0, np.cumsum(free[b['flat']], dtype=np.int32))
        ends = total[b['ends']]
        wrong = np.diff(np.append(0, ends)).reshape(-1, len(SHIFTS), len(SHIFTS))
        cost = np.full(b['shape'], np.inf)
        cost[np.triu_indices(count, 1)] = np.where(b['useful'], wrong, np.inf)
        cost += lam * b['bits']
        # Pixels of the shape that are lost before the start and after the end
        lost = np.append(0, np.cumsum(np.bincount(b['owner'], free[b['owned']], minlength=index[-1] + 1)))
        start = lost[index + 1] - lost[1] if first else np.zeros(count)
        best = np.full((count, len(SHIFTS)), np.inf)
        root = self.trees[i][1] is None
        for k in range(count):
            if k == 0 or root and index[k] <= first:
                best[k, :len(SHIFTS) if root else 1] = start[k]
        before = np.full((count, len(SHIFTS)), -1)
        for k in range(1, count):
            options = (best[:k, :, None] + cost[:k, k]).reshape(-1, len(SHIFTS))
            choice = options.argmin(axis=0)
            value = options[choice, np.arange(len(SHIFTS))]
            better = value < best[k]
            best[k, better], before[k, better] = value[better], choice[better]
        final = best + (lost[-1] - lost[index + 1])[:, None]
        final[index < last] = np.inf
        final[0] = np.inf
        k, s = np.unravel_index(final.argmin(), final.shape)
        corners = [nodes[k, s]]
        while before[k, s] >= 0:
            k, s = divmod(int(before[k, s]), len(SHIFTS))
            corners.append(nodes[k, s])
        return np.array(corners[::-1])


# Function to choose the corners of all branches by shortest paths, one branch at a time with the others fixed, for
# J = D + lam * R. If local, branches may also be cut short, and branches or whole subtrees left out
# start can be the corners of an earlier solution for all branches
# Returns the branches as (corners, parent) for refine
def solve(prepared, lam, local, start=None, passes=4):
    mask, trees, children = prepared.mask, prepared.trees, prepared.children
    canvas = Canvas(mask)
    corners = [corners_of(points, 1) for points, _ in trees] if start is None else [c for c, _ in start]
    pieces = [canvas.pieces(c) for c in corners]
    kept = [True] * len(trees)
    for p in pieces:
        canvas.change(p, 1)
    fixed = [7 if parent is not None else 8 + np.log2(mask.size) for _, parent in trees]
    rate = lambda i, c: fixed[i] + step_bits(np.diff(c, axis=0))

    def subtree(i):
        return [i] + [k for c in children[i] if kept[c] for k in subtree(c)]

    for _ in range(passes):
        improved = False
        for i in range(len(trees) - 1, -1, -1):
            points, parent = trees[i]
            if not kept[i] and parent is not None and not kept[parent]:
                continue
            old = canvas.change(pieces[i], -1) - lam * rate(i, corners[i]) if kept[i] else 0
            used = [prepared.junction[c] for c in children[i] if kept[c]]
            size = len(points) - 1
            first = (min(used, default=size) if parent is None else 0) if local else 0
            last = max(used, default=0) if local else size
            new = prepared.shortest_path(i, canvas.count == 0, lam, first, last)
            if parent is not None:
                # Start where the decoder will start this branch
                spots = places(corners[parent])
                new[0] = spots[closest_place(spots, points[0])]
            new_pieces = canvas.pieces(new)
            # Both are changes in J against the shape without this branch
            cost = canvas.change(new_pieces, 1) + lam * rate(i, new)
            before = -old if kept[i] else 0
            if cost < before - 1e-9:
                corners[i], pieces[i], kept[i] = new, new_pieces, True
                improved = True
            else:
                canvas.change(new_pieces, -1)
                if kept[i]:
                    canvas.change(pieces[i], 1)
            if local and kept[i]:
                group = subtree(i)
                saved = sum(canvas.change(pieces[k], -1) - lam * rate(k, corners[k]) for k in group)
                if saved < -1e-9:
                    for k in group:
                        kept[k] = False
                    improved = True
                else:
                    for k in group:
                        canvas.change(pieces[k], 1)
        if not improved:
            break
    number = {i: k for k, i in enumerate(i for i in range(len(trees)) if kept[i])}
    return [(corners[i], None if trees[i][1] is None else number[trees[i][1]]) for i in number]


# Function to optimize with the shortest path solver, for one delta per shape or with local choices
# For each skeleton it starts from the best tolerance, and takes turns with refine. The results of encode_global and
# encode_optimized are kept where they are better. Both cases get the same starts and the same number of turns
# Returns {False: results with one delta, True: results with local choices}, each with the bytes and the decoded
# branches for each lam. A local result is never worse than the one with a single delta
def encode_solved(mask, skeletons, radii, lams, turns=2):
    found = list_global(mask, skeletons, radii)
    old = {False: encode_global(mask, skeletons, radii, lams, True, found),
           True: encode_optimized(mask, skeletons, radii, lams, True, found)}
    prepared = {}
    results = {False: [], True: []}
    for k, lam in enumerate(lams):
        cost = lambda v: count_wrong(mask, v[1]) + lam * 8 * len(v[0])
        rough = lambda v: v[0] + lam * v[1]
        starts = [min((f for f in found if f[4] == i), key=rough) for i in range(len(skeletons))]
        versions = {False: [old[False][k]], True: [old[True][k]]}
        for _, _, branches, trees, index, tolerance in sorted(starts, key=rough)[:3]:
            if not trees:
                continue
            if (index, tolerance) not in prepared:
                # Neighbouring lams share starts. Keep only the last few, as they take much memory
                for key in list(prepared)[:-3]:
                    del prepared[key]
                prepared[index, tolerance] = Prepared(mask, trees)
            p = prepared[index, tolerance]
            one = refine(mask, branches, lam)
            for _ in range(turns):
                one = refine(mask, solve(p, lam, False, one), lam)
            local = refine(mask, solve(p, lam, True, one), lam)
            versions[False].append(encode_branches(*mask.shape, one))
            versions[True].append(encode_branches(*mask.shape, local))
        results[False].append(min(versions[False], key=cost))
        results[True].append(min(versions[True] + results[False][-1:], key=cost))
    return results
