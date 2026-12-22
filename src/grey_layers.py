"""Threshold set layers of a grayscale image: choosing levels, rebuilding the image from layers, and SSIM.

A layer is the set of pixels at least as bright as a level. Between two layers the brightness is interpolated from the
distances to both edges, which hides the steps (as in CDMD and SDMD).
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum_position, uniform_filter

from contour_coding import encode_polygons, fill, fill_curves, simplify, step_bits, through, trace
from contour_coding import refine as refine_outline
from dma import compute_dma_levels, integer_transforms
from mat_polylines import draw, split
from rd_optimizer import encode_branches, optimize
from rd_optimizer import refine as refine_skeleton


# Function to choose levels for which rounding to the nearest value gives the smallest squared error
# Returns the levels (first brightness of each layer) and the brightness of each of the count + 1 steps
def choose_levels(image, count):
    weight = np.bincount(image.ravel(), minlength=256).astype(float)
    value = np.arange(256)
    w, s, q = (np.append(0, np.cumsum(weight * value ** p)) for p in (0, 1, 2))
    a, b = np.arange(257)[:, None], np.arange(257)[None]
    mass = np.where(b > a, w[b] - w[a], 0)
    error = np.where(b > a, q[b] - q[a] - (s[b] - s[a]) ** 2 / np.maximum(mass, 1e-9), np.inf)
    error[(b > a) & (mass == 0)] = 0
    cost, before = error[0].copy(), []
    for _ in range(count):
        options = cost[:, None] + error
        before.append(options.argmin(axis=0))
        cost = options.min(axis=0)
    ends = [256]
    for step in reversed(before):
        ends.append(int(step[ends[-1]]))
    edges = [0] + ends[::-1]
    means = [(s[y] - s[x]) / max(w[y] - w[x], 1e-9) if w[y] > w[x] else (x + y - 1) / 2 for x, y in zip(edges, edges[1:])]
    return edges[1:-1], np.array(means)


# Function to rebuild an image from the masks of its layers, dark to bright, and the brightness of each step
def rebuild_image(masks, means, smooth=True):
    result = np.full(masks[0].shape, means[0], dtype=np.float32)
    inside = [np.ones(masks[0].shape, dtype=bool)]
    for mask in masks:  # each layer lies inside the one below
        inside.append(inside[-1] & mask)
    for k, mask in enumerate(inside[1:], 1):
        result[mask] = means[k]
    if not smooth:
        return result
    for k in range(len(means)):
        # Step k lies between the edge of layer k (below it) and of layer k + 1 (above it)
        above = inside[k + 1] if k + 1 < len(inside) else None
        area = inside[k] if above is None else inside[k] & ~above
        lower = (means[k - 1] + means[k]) / 2 if k else None
        upper = (means[k] + means[k + 1]) / 2 if above is not None and above.any() else None
        if lower is None or upper is None or not area.any():
            continue
        down = distance_transform_edt(inside[k]).astype(np.float32)[area]
        up = distance_transform_edt(~above).astype(np.float32)[area]
        result[area] = lower + (upper - lower) * down / (down + up)
    return result


# Function to compute the mean SSIM of two images of 0 to 255, with a 7 x 7 window like scikit-image. Works in strips to
# save memory
def ssim(a, b, strip=512):
    total, count = 0.0, 0
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    for start in range(3, a.shape[0] - 3, strip):
        stop = min(start + strip, a.shape[0] - 3)
        x, y = (np.asarray(v[start - 3:stop + 3], dtype=np.float64) for v in (a, b))
        mean = lambda v: uniform_filter(v, 7)[3:-3, 3:-3]
        mx, my = mean(x), mean(y)
        scale = 49 / 48
        vx, vy, vxy = scale * (mean(x * x) - mx * mx), scale * (mean(y * y) - my * my), scale * (mean(x * y) - mx * my)
        part = (2 * mx * my + c1) * (2 * vxy + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        total += part.sum()
        count += part.size
    return total / count


# Function to code one layer as a skeleton with a choice per branch, for J = wrong pixels + lam * bits. Uses the layer or
# its background, whichever is cheaper (1 bit). A quick version of rd_optimizer.encode_optimized
# Returns the bits and the decoded mask
def code_as_skeleton(mask, lam, passes=2):
    best = None
    for flip in (False, True):
        target = ~mask if flip else mask
        if not target.any():
            return 9, np.zeros(mask.shape, dtype=bool) ^ flip
        pixels = (~target).tolist()
        D2, P = integer_transforms(pixels)
        radii = np.sqrt(np.array(D2))
        skeleton = np.array(compute_dma_levels(pixels, (2,), False, D2, P)) > 0
        # Round parts can lose their whole skeleton, so each part keeps at least its largest disk
        parts, count = label(target)
        found = np.zeros(count + 1, dtype=bool)
        found[parts[skeleton]] = True
        for x, y in maximum_position(radii, parts, np.flatnonzero(~found[1:]) + 1) if not found[1:].all() else ():
            skeleton[x, y] = True
        branches, cost, _ = optimize(target, split(skeleton, radii, 1), lam, tolerance=1, passes=passes)
        if best is None or cost < best[0]:
            best = cost, flip, target, branches
    _, flip, target, branches = best
    data, decoded = encode_branches(*mask.shape, refine_skeleton(target, branches, lam, passes=passes))
    return 8 * len(data) + 1, draw(*mask.shape, decoded) ^ flip


# Function to code one layer as outlines with sharp or smooth corners, tuned in the same way
def code_as_outline(mask, lam, passes=2):
    start = []
    for loop in trace(mask):
        area = np.count_nonzero(fill(*mask.shape, [loop]))
        polygon = simplify(loop, 1)
        if len(polygon) >= 3:
            polygon = through(polygon, 60, *mask.shape)
            if area > lam * (7 + np.log2(4 * mask.size) + step_bits(np.diff(polygon[:, :2], axis=0))):
                start.append(polygon)
    data, outlines = encode_polygons(*mask.shape, refine_outline(mask, start, lam, True, passes=passes), True)
    return 8 * len(data), fill_curves(*mask.shape, outlines) if outlines else np.zeros(mask.shape, dtype=bool)
