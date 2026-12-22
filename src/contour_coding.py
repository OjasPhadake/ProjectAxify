"""Lossy outline coder for binary shapes, as a baseline for the medial axis coder.

The outline is traced through the midpoints of the pixel sides between shape and background, simplified to
polygons whose sides, extended to full lines, pass within a tolerance of those midpoints, and the polygon corners are
coded with the same adaptive arithmetic coder as the medial axis. Optionally corners can be smooth, as a B-spline. Coordinates are doubled, so that midpoints are integers:
pixel (x, y) has its centre at (2x + 1, 2y + 1).
"""
from math import log2

import numpy as np

from mat_coding import Encoder, Decoder, code_signed, code_unsigned, read_varint, write_varint

VERSION = 1
CURVED = 2  # version of streams with smooth corners
FINE = 32  # curve points are in 1/32 of the doubled coordinates, which makes them exact integers


# Function to trace the outlines of a mask as closed loops of side midpoints, in doubled coordinates
def trace(mask):
    padded = np.pad(mask, 1)
    inside = padded[1:-1, 1:-1]
    # Each side goes from one pixel corner to the next, with the shape always on the same hand
    sides = {}
    for (dx, dy), start, end in (((-1, 0), (0, 0), (0, 1)), ((0, 1), (0, 1), (1, 1)),
                                 ((1, 0), (1, 1), (1, 0)), ((0, -1), (1, 0), (0, 0))):
        neighbour = padded[1 + dx:padded.shape[0] - 1 + dx, 1 + dy:padded.shape[1] - 1 + dy]
        for x, y in np.argwhere(inside & ~neighbour).tolist():
            sides.setdefault((x + start[0], y + start[1]), []).append((x + end[0], y + end[1]))
    loops = []
    for first in sorted(sides):
        while sides[first]:
            loop, corner = [], first
            while True:
                following = sides[corner].pop()
                loop.append((corner[0] + following[0], corner[1] + following[1]))
                corner = following
                if corner == first:
                    break
            loops.append(np.array(loop))
    return loops


# Function to simplify a closed loop to the polygon with the fewest estimated bits, such that all points of
# the loop are within the tolerance (in pixels) of the line through their polygon side. Returns the corners
def simplify(loop, tolerance):
    count = len(loop)
    # Start from the point furthest from the centre, which is likely to be a corner
    start = int(((loop - loop.mean(axis=0)) ** 2).sum(axis=1).argmax())
    points = np.roll(loop, -start, axis=0)
    points = np.vstack([points, points[:1]]).astype(float)
    cost = np.full(count + 1, np.inf)
    cost[0] = 0
    before = np.zeros(count + 1, dtype=int)
    for i in range(count):
        # Look ahead in growing windows, until no further point can be reached
        window = 32
        while True:
            steps = points[i + 1:i + 1 + window] - points[i]
            length = np.hypot(steps[:, 0], steps[:, 1])
            angle = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
            # Directions that pass within the tolerance of each point
            spread = np.where(length > 2 * tolerance, np.arcsin(np.minimum(1, 2 * tolerance / np.maximum(length, 1e-9))), np.inf)
            low = np.maximum.accumulate(angle - spread)
            high = np.minimum.accumulate(angle + spread)
            alive = low <= high + 1e-12
            if not alive[-1] or i + 1 + window > count:
                break
            window *= 4
        fine = (low <= angle + 1e-9) & (angle <= high + 1e-9) & alive
        fine[0] = True
        reached = np.flatnonzero(fine)
        # Rough cost in bits of coding the step
        bits = 3 + 1.5 * np.log2(1 + np.abs(steps[reached])).sum(axis=1)
        total = cost[i] + bits
        reached += i + 1
        better = total < cost[reached]
        cost[reached[better]] = total[better]
        before[reached[better]] = i
    corners = []
    i = count
    while i > 0:
        i = before[i]
        corners.append(points[i])
    return np.array(corners[::-1]).astype(int)


# Function to fill polygons, given as arrays of corners in doubled coordinates times scale. Overlaps cancel out
# (even-odd rule)
def fill(n, m, polygons, scale=1):
    crossings = np.zeros(n * (m + 1), dtype=np.int64)
    for polygon in polygons:
        corners = polygon.tolist()
        for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
            if x0 > x1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            # Rows whose centre (2x + 1) * scale is in [x0, x1)
            low, high = max(0, -((scale - x0) // (2 * scale))), min(n, -((scale - x1) // (2 * scale)))
            if low < high:
                rows = np.arange(low, high)
                # First column whose centre is right of the side, in exact integer arithmetic
                top = y0 * (x1 - x0) + ((2 * rows + 1) * scale - x0) * (y1 - y0) - scale * (x1 - x0)
                columns = np.clip(top // (2 * scale * (x1 - x0)) + 1, 0, m)
                crossings[rows * (m + 1) + columns] += 1
    return crossings.reshape(n, m + 1).cumsum(axis=1)[:, :m] % 2 == 1


# Function to draw the outline around some corners as points, in doubled coordinates times FINE. corners is a list of
# (x, y, sharp); the first and last only give directions. Each part goes from the middle of one side to the middle of the
# next: through the corner if it is sharp, else along a quadratic curve (together a quadratic B-spline)
def outline_points(corners):
    points = []
    for (ax, ay, _), (bx, by, sharp), (cx, cy, _) in zip(corners, corners[1:], corners[2:]):
        ax, ay, cx, cy = ax + bx, ay + by, cx + bx, cy + by  # middles, times 2
        points.append((16 * ax, 16 * ay))
        if sharp:
            points.append((32 * bx, 32 * by))
        else:
            for t in (1, 2, 3):
                u, v, w = (4 - t) ** 2, 2 * t * (4 - t), t * t
                points.append((u * ax + 2 * v * bx + w * cx, u * ay + 2 * v * by + w * cy))
        points.append((16 * cx, 16 * cy))
    return points


# Function to fill outlines with sharp and smooth corners, given as arrays of (x, y, sharp)
def fill_curves(n, m, outlines):
    loops = []
    for outline in outlines:
        c = outline.tolist()
        loops.append(np.array(outline_points(c[-1:] + c + c[:1])))
    return fill(n, m, loops, FINE)


# Function to code polygons. Exactly one coordinate of each corner is odd, which saves a bit per corner
# If curved, corners have a third value: whether they are sharp
def code_polygons(coder, n, m, polygons=None, curved=False):
    encoding = polygons is not None
    result = []
    for k in range(code_unsigned(coder, 'polygons', len(polygons) if encoding else None)):
        corners = polygons[k].tolist() if encoding else None
        size = 3 + code_unsigned(coder, 'corners', len(corners) - 3 if encoding else None)
        x = coder.uniform(2 * n + 1, corners[0][0] if encoding else None)
        y = 2 * coder.uniform(m + 1, corners[0][1] // 2 if encoding else None) + (x + 1) % 2
        done = [(x, y)]
        signs = (0, 0)
        for i in range(1, size):
            dx = code_signed(coder, ('dx', signs), corners[i][0] - x if encoding else None)
            odd = dx % 2
            half = code_signed(coder, ('dy', signs), (corners[i][1] - y - odd) // 2 if encoding else None)
            dy = 2 * half + odd
            x, y = x + dx, y + dy
            signs = ((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))
            done.append((x, y))
        if curved:
            done = [(x, y, coder.bit('sharp', corners[i][2] if encoding else None)) for i, (x, y) in enumerate(done)]
        result.append(np.array(done))
    return result


# Function to encode polygons into bytes. Polygons with fewer than 3 corners are left out
def encode_polygons(n, m, polygons, curved=False):
    polygons = [p for p in polygons if len(p) >= 3]
    coder = Encoder()
    code_polygons(coder, n, m, polygons, curved)
    return bytes([CURVED if curved else VERSION]) + write_varint(n) + write_varint(m) + coder.finish(), polygons


# Function to encode the outline of a mask with the given tolerance in pixels. Loops that shrink to a line are left out.
# loops can be given to avoid tracing the mask again. Returns the bytes and the polygons
def encode_contour(mask, tolerance, loops=None):
    return encode_polygons(*mask.shape, [simplify(loop, tolerance) for loop in (trace(mask) if loops is None else loops)])


# Function to estimate the bits of the steps between the corners of a polygon part
def step_bits(steps):
    return (3 + 1.5 * np.log2(1 + np.abs(steps)).sum(axis=-1)).sum()


# Function to find corners whose curve passes through the corners of a polygon. Turns above the angle stay sharp
def through(polygon, angle, n, m):
    count = len(polygon)
    q = polygon.astype(float)
    into, out = q - np.roll(q, 1, axis=0), np.roll(q, -1, axis=0) - q
    turn = np.abs(np.arctan2(into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0], (into * out).sum(axis=1)))
    sharp = turn > np.radians(angle)
    # The curve at a smooth corner p[k] reaches 3/4 p[k] + 1/8 (p[k - 1] + p[k + 1])
    system = np.eye(count)
    for k in np.flatnonzero(~sharp):
        system[k, k] = 0.75
        system[k, k - 1] += 0.125
        system[k, (k + 1) % count] += 0.125
    x, y = np.linalg.solve(system, q).T
    # Round to positions in the image with exactly one odd coordinate
    x = np.clip(np.rint(x), 0, 2 * n)
    y = 2 * np.rint((y - (x + 1) % 2) / 2) + (x + 1) % 2
    y = np.clip(y, (x + 1) % 2, 2 * m - (x + 1) % 2)
    return np.column_stack([x, y, sharp]).astype(int)


# Function to optimize the outline for several values of lam, minimising J = D + lam * R like rd_optimizer does for
# skeletons: every loop gets its own tolerance or is left out, then single corners are moved, removed or (if curved)
# made smooth. The best of several starts is chosen by its real bits
# Returns for each lam the bytes and the outlines, as (x, y) or (x, y, sharp)
def encode_contour_optimized(mask, lams, curved=False):
    n, m = mask.shape
    # The options of each loop, for each tolerance and with or without smooth corners. Wrong pixels of different loops
    # do not influence each other much
    loops = trace(mask)
    alone = [np.count_nonzero(fill(n, m, [loop])) for loop in loops]
    starts = []
    for tolerance in (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 9):
        polygons = [simplify(loop, tolerance) for loop in loops]
        for angle in (-1, 60) if curved else (-1,):
            starts.append([through(p, angle, n, m) if len(p) >= 3 else None for p in polygons])

    # Real cost of coding outlines
    def result(outlines, lam):
        data, outlines = encode_polygons(n, m, outlines if curved else [p[:, :2] for p in outlines], curved)
        drawn = fill_curves(n, m, outlines) if curved else fill(n, m, outlines)
        return np.count_nonzero(drawn != mask) + lam * 8 * len(data), data, outlines

    results = []
    for lam in lams:
        # Improve all starts a little, then the best three fully
        tried = []
        for start in starts:
            # Loops smaller than their bits are left out
            used = [p for p, area in zip(start, alone) if p is not None and
                    area > lam * (7 + np.log2(4 * mask.size) + step_bits(np.diff(p[:, :2], axis=0)))]
            outlines = refine(mask, used, lam, curved, passes=1)
            tried.append((result(outlines, lam)[0], outlines))
        tried.sort(key=lambda v: v[0])
        found = [result(refine(mask, outlines, lam, curved), lam) for _, outlines in tried[:3]]
        results.append(min(found, key=lambda v: v[0])[1:])
    return results


# Function to move or remove single corners, or switch them between sharp and smooth (if curved), where that lowers
# J = D + lam * R. Outlines are arrays of (x, y, sharp)
def refine(mask, outlines, lam, curved=False, passes=4):
    n, m = mask.shape
    wrong = fill_curves(n, m, outlines) != mask
    # Moves that keep exactly one coordinate odd
    moves = ((1, 1), (1, -1), (-1, 1), (-1, -1), (2, 0), (-2, 0), (0, 2), (0, -2))

    # Find the pixels between two versions of a part of an outline
    def flipped(before, after):
        area = np.array(outline_points(before) + outline_points(after)[::-1])
        x0, y0 = np.maximum(area.min(axis=0) // (2 * FINE), 0).tolist()
        x1, y1 = np.minimum(area.max(axis=0) // (2 * FINE) + 1, (n, m)).tolist()
        if x0 >= x1 or y0 >= y1:
            return (slice(0, 0), slice(0, 0)), np.zeros((0, 0), dtype=bool)
        return (slice(x0, x1), slice(y0, y1)), fill(x1 - x0, y1 - y0, [area - (2 * FINE * x0, 2 * FINE * y0)], FINE)

    def bits(*corners):
        return sum(3 + 1.5 * (log2(1 + abs(b[0] - a[0])) + log2(1 + abs(b[1] - a[1]))) for a, b in zip(corners, corners[1:]))

    active = [p.tolist() for p in outlines]
    for _ in range(passes):
        improved = False
        for p in active:
            k = 0
            while k < len(p):
                size = len(p)
                # A corner shapes the outline up to the middle of the sides next to its neighbours
                far, a, old, b, end = (p[(k + d) % size] for d in (-2, -1, 0, 1, 2))
                options = [[old[0] + dx, old[1] + dy, old[2]] for dx, dy in moves
                           if 0 <= old[0] + dx <= 2 * n and 0 <= old[1] + dy <= 2 * m]
                if curved:
                    options.append([old[0], old[1], 1 - old[2]])
                if size > 3:
                    options.append(None)
                best, best_cost = None, -1e-9
                for new in options:
                    middle = [] if new is None else [new]
                    window, pixels = flipped([far, a, old, b, end], [far, a, *middle, b, end])
                    cost = np.count_nonzero(pixels) - 2 * np.count_nonzero(pixels & wrong[window]) \
                        + lam * (bits(a, *middle, b) - bits(a, old, b))
                    if cost < best_cost:
                        best, best_cost = (new, window, pixels), cost
                if best is None:
                    k += 1
                    continue
                new, window, pixels = best
                wrong[window] ^= pixels
                improved = True
                if new is None:
                    del p[k]
                else:
                    p[k] = new
                    k += 1
        if not improved:
            break
    return [np.array(p) for p in active]


# Function to decode the bytes from encode_contour into a mask
def decode_contour(data):
    if not data or data[0] not in (VERSION, CURVED):
        raise ValueError("Not an outline stream of a known version")
    n, position = read_varint(data, 1)
    m, position = read_varint(data, position)
    curved = data[0] == CURVED
    return (fill_curves if curved else fill)(n, m, code_polygons(Decoder(data[position:]), n, m, curved=curved))
