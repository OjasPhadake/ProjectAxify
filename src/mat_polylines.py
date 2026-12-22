"""Lossy medial axis coder that stores each skeleton branch as straight pieces of position and radius together.

A branch is a list of corners (x, y, radius). The decoder draws disks along the pieces between the corners, with
the radius changing evenly. Branches form trees: each one starts at a place along an earlier branch.
Uses the same search for the cheapest pieces and the same arithmetic coder as the outline coder.
"""
from heapq import heappop, heappush
from math import ceil, floor, hypot, inf, sqrt

import numpy as np
from skimage.morphology import skeletonize

from mat_coding import STEPS, Decoder, Encoder, code_signed, code_unsigned, read_varint, write_varint

VERSION = 1
# Radii are stored in half pixels
RADIUS_UNIT = 0.5


# Function to find the shortest paths over the pixels of a skeleton from a start. Returns the pixels in order of distance,
# each with the pixel before it
def shortest_paths(pixels, start):
    distance, before, order = {start: 0.0}, {start: None}, []
    heap, done = [(0.0, start)], set()
    while heap:
        d, p = heappop(heap)
        if p in done:
            continue
        done.add(p)
        order.append(p)
        for dx, dy in STEPS:
            q = (p[0] + dx, p[1] + dy)
            if q in pixels and q not in done:
                e = d + (sqrt(2) if dx and dy else 1.0)
                if e < distance.get(q, inf):
                    distance[q], before[q] = e, p
                    heappush(heap, (e, q))
    return order, before


# Function to split a thin skeleton (set of pixels) into branches, longest first, so that limbs stay whole and
# short spurs become branches of their own. Returns lists of pixels that start with the junction (None for a new tree)
def longest_branches(pixels):
    left = set(pixels)
    branches = []
    while left:
        # Start from an end of a longest path
        order, _ = shortest_paths(left, min(left))
        order, before = shortest_paths(left, order[-1])
        # Continue each path to the neighbour with the longest way on
        height, following = dict.fromkeys(order, 0.0), {}
        for p in reversed(order):
            q = before[p]
            if q is not None:
                h = height[p] + (sqrt(2) if p[0] != q[0] and p[1] != q[1] else 1.0)
                if h > height[q]:
                    height[q], following[q] = h, p
        for p in order:
            q = before[p]
            if q is None or following[q] != p:
                branch = [q, p]
                while branch[-1] in following:
                    branch.append(following[branch[-1]])
                branches.append(branch)
        left.difference_update(order)
    return branches


# Function to split a skeleton (boolean mask) into trees of branches, as arrays of (x, y, radius) with the index of
# the parent branch (or None). Branches start with the junction they leave from.
# Leaves out branches whose disks stay within the tolerance of the disk at their junction
def split(skeleton, radii, tolerance):
    thin = skeletonize(skeleton)
    branches = longest_branches(set(zip(*(v.tolist() for v in np.nonzero(thin)))))
    owner = {}
    for i, branch in enumerate(branches):
        owner.update((p, i) for p in branch[1:])
    parents = [None if b[0] is None else owner[b[0]] for b in branches]
    keep = [False] * len(branches)
    for i in range(len(branches) - 1, -1, -1):
        junction = branches[i][0]
        if junction is not None and not keep[i]:
            p = np.array(branches[i][1:])
            reach = np.hypot(*(p - junction).T) + radii[p[:, 0], p[:, 1]] - radii[junction]
            if reach.max() <= tolerance:
                continue
        keep[i] = True
        if parents[i] is not None:
            keep[parents[i]] = True
    number = {i: k for k, i in enumerate(i for i in range(len(branches)) if keep[i])}
    result = []
    for i in number:
        p = np.array(branches[i] if branches[i][0] is not None else branches[i][1:])
        result.append((np.column_stack([p, radii[p[:, 0], p[:, 1]]]), None if parents[i] is None else number[parents[i]]))
    return result


# Function to choose the corners of a branch with the fewest estimated bits, such that all points are within
# the tolerance of the line through their piece, and their radii within the tolerance too. Returns their indices
def simplify(points, tolerance):
    count = len(points) - 1
    if count < 1:
        return [0]
    along = np.append(0, np.hypot(*np.diff(points[:, :2], axis=0).T).cumsum())
    cost = np.full(count + 1, np.inf)
    cost[0] = 0
    before = np.zeros(count + 1, dtype=int)
    for i in range(count):
        window = 32
        while True:
            steps = points[i + 1:i + 1 + window] - points[i]
            length = np.hypot(steps[:, 0], steps[:, 1])
            angle = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
            spread = np.where(length > tolerance, np.arcsin(np.minimum(1, tolerance / np.maximum(length, 1e-9))), np.inf)
            low = np.maximum.accumulate(angle - spread)
            high = np.minimum.accumulate(angle + spread)
            # The same for the slope of the radius
            distance = along[i + 1:i + 1 + window] - along[i]
            slope = steps[:, 2] / distance
            low_slope = np.maximum.accumulate(slope - tolerance / distance)
            high_slope = np.minimum.accumulate(slope + tolerance / distance)
            alive = (low <= high + 1e-12) & (low_slope <= high_slope + 1e-12)
            if not alive[-1] or i + 1 + window > count:
                break
            window *= 4
        fine = alive & (low <= angle + 1e-9) & (angle <= high + 1e-9) & \
            (low_slope <= slope + 1e-9) & (slope <= high_slope + 1e-9)
        fine[0] = True
        reached = np.flatnonzero(fine)
        sizes = np.abs(steps[reached]) / (1, 1, RADIUS_UNIT)
        total = cost[i] + 4 + 1.5 * np.log2(1 + sizes).sum(axis=1)
        reached += i + 1
        better = total < cost[reached]
        cost[reached[better]] = total[better]
        before[reached[better]] = i
    corners = [count]
    while corners[-1] > 0:
        corners.append(before[corners[-1]])
    return corners[::-1]


# Function to list the places along a decoded branch where others can start: about one per pixel of length
def places(corners):
    result = [corners[:1]]
    for a, b in zip(corners, corners[1:]):
        steps = max(1, int(np.abs(b - a)[:2].max()))
        t = np.arange(1, steps + 1)[:, None] / steps
        result.append(np.floor(a + (b - a) * t + 0.5))
    return np.concatenate(result).astype(int)


# Function to find the place where a child can start that is closest to a point
def closest_place(spots, point):
    return int(((spots[:, :2] - point[:2]) ** 2).sum(axis=1).argmin())


# Function to code trees of branches. branches is a list of (integer corners in pixels and radius units, parent)
# when encoding, where corners[0] of a child is the junction. Returns the decoded corners of all branches
def code_trees(coder, n, m, branches=None):
    encoding = branches is not None
    children = {}
    for i, (_, parent) in enumerate(branches or []):
        children.setdefault(parent, []).append(i)
    decoded = []

    # Code the corners after the given start
    def code_corners(start, corners, minimum):
        size = minimum + code_unsigned(coder, ('corners', minimum), len(corners) - minimum if encoding else None)
        done = [start]
        signs = None
        for k in range(size):
            step = corners[k] - done[-1] if encoding else (None, None, None)
            dx = code_signed(coder, ('dx', signs), step[0])
            dy = code_signed(coder, ('dy', signs), step[1])
            dr = code_signed(coder, 'dr', step[2])
            signs = ((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))
            done.append(done[-1] + (dx, dy, dr))
        return np.array(done)

    roots = children.get(None, [])
    for r in range(code_unsigned(coder, 'trees', len(roots) if encoding else None)):
        first = branches[roots[r]][0][0] if encoding else (None, None, None)
        start = np.array([coder.uniform(n, first[0]), coder.uniform(m, first[1]), code_unsigned(coder, 'first radius', first[2])])
        waiting = [(roots[r] if encoding else None, start, 0)]
        while waiting:
            i, start, minimum = waiting.pop()
            corners = code_corners(start, branches[i][0][1:] if encoding else None, minimum)
            decoded.append(corners)
            # Code where the children start, in order along this branch
            spots = places(corners)
            order = []
            if encoding:
                for child in children.get(i, []):
                    order.append((closest_place(spots, branches[child][0][0]), child))
                order.sort()
            position = 0
            count = code_unsigned(coder, 'children', len(order) if encoding else None)
            for k in range(count):
                position += code_unsigned(coder, 'gap', order[k][0] - position if encoding else None)
                waiting.append((order[k][1] if encoding else None, spots[position], 1))
    return decoded


# Function to find the pixels covered by one piece: all disks between the corners a and b (x, y, radius units), with
# the radius changing evenly. Returns the window of the n x m image around the piece, and which pixels in it are covered
def cover(n, m, a, b):
    (ax, ay, ar), (bx, by, br) = (tuple(float(v) for v in c) for c in (a, b))
    # Every point covers at least its own pixel
    ar, br = max(ar * RADIUS_UNIT, 0.75), max(br * RADIUS_UNIT, 0.75)
    x0, x1 = max(0, floor(min(ax - ar, bx - br))), min(n, ceil(max(ax + ar, bx + br)) + 1)
    y0, y1 = max(0, floor(min(ay - ar, by - br))), min(m, ceil(max(ay + ar, by + br)) + 1)
    if x0 >= x1 or y0 >= y1:
        return (slice(0, 0), slice(0, 0)), np.zeros((0, 0), dtype=bool)
    x, y = np.arange(x0, x1)[:, None] - ax, np.arange(y0, y1)[None] - ay
    length = hypot(bx - ax, by - ay)
    if length <= abs(br - ar):
        # One disk contains all the others
        if br > ar:
            x, y, ar = x - (bx - ax), y - (by - ay), br
        inside = x * x + y * y < ar * ar - 1e-9
    else:
        # Position along the piece of the disk that reaches furthest past each pixel
        ux, uy, slope = (bx - ax) / length, (by - ay) / length, (br - ar) / length
        forward, side = x * ux + y * uy, np.abs(x * uy - y * ux)
        t = np.clip(forward + side * (slope / sqrt(1 - slope * slope)), 0, length)
        inside = (forward - t) ** 2 + side ** 2 < (ar + slope * t) ** 2 - 1e-9
    return (slice(x0, x1), slice(y0, y1)), inside


# Function to list the pieces of a branch as pairs of corners. A single corner is a piece of its own
def pieces_of(corners):
    return list(zip(corners, corners[1:])) or [(corners[0], corners[0])]


# Function to draw all branches
def draw(n, m, branches):
    result = np.zeros((n, m), dtype=bool)
    for corners in branches:
        for a, b in pieces_of(corners):
            window, inside = cover(n, m, a, b)
            result[window] |= inside
    return result


# Function to encode a skeleton (boolean mask) with the radius at each pixel. Returns the bytes and the decoded branches
def encode_polylines(skeleton, radii, tolerance):
    n, m = skeleton.shape
    branches = []
    for points, parent in split(skeleton, radii, tolerance):
        corners = points[simplify(points, tolerance)] / (1, 1, RADIUS_UNIT)
        branches.append((np.floor(corners + 0.5).astype(int), parent))
    coder = Encoder()
    decoded = code_trees(coder, n, m, branches)
    return bytes([VERSION]) + write_varint(n) + write_varint(m) + coder.finish(), decoded


# Function to decode the bytes from encode_polylines into a mask
def decode_polylines(data):
    if not data or data[0] != VERSION:
        raise ValueError("Not a skeleton polyline stream of a known version")
    n, position = read_varint(data, 1)
    m, position = read_varint(data, position)
    return draw(n, m, code_trees(Decoder(data[position:]), n, m))
