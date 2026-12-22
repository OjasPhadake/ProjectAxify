"""Rate-distortion benchmark for medial axis pruning on the MPEG-7 CE-Shape-1 shapes (milestone M1).

Usage: python src/benchmark.py [--per-class 1] [--workers 8] [--fdma] [--parts radii polylines outline optimized solver]
       [--data mpeg7_data] [--out benchmark_results]

Every delta is measured with exact radii and with approximate ones (see mat_coding). --fdma adds the fast
approximation of the DMA. A lossy outline coder (contour_coding) is measured for comparison,
and skeletons stored as straight pieces (mat_polylines). The optimized part minimises J = D + lambda * R for
outlines, skeletons with one delta per shape, and skeletons with a choice per branch (rd_optimizer).
The solver part does the same for skeletons with the shortest path solver. --parts reruns only some of these and keeps the other
results from the last run, if it had the same shapes. Rate is the real size in bits from mat_coding. Distortion is the number of wrong pixels in the
reconstruction, as a percentage of the shape's area. Writes results.csv, summary.txt and rd_curves.png.
Get the shapes from http://www.imageprocessingplace.com (MPEG7_CE-Shape-1_Part_B.zip) and put the GIFs in mpeg7_data/.
"""
import argparse
import csv
import json
import sys
import io
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from scipy.spatial import cKDTree

from contour_coding import encode_contour, encode_contour_optimized, fill, fill_curves, trace
from dma import integer_transforms, compute_dma_levels
from mat_coding import encode_mat_options
from mat_polylines import draw, encode_polylines
from rd_optimizer import encode_global, encode_optimized, encode_solved, list_global

ROOT = Path(__file__).parent.parent
DELTAS = (1, 1.41, 2, 3, 4, 6, 8, 12, 16, 24)
METHODS = {'DMA': False, 'FDMA': True}  # name: value of compute_dma_levels' fast argument
SETTINGS = (('exact', 0), ('round', 0.25), ('round', 0.5), ('round', 1), ('round', 2),
            ('lines', 0.25), ('lines', 0.5), ('lines', 1), ('lines', 2))  # radius mode and error
TOLERANCES = (0.5, 0.75, 1, 1.5, 2, 3, 4, 6)  # of the outline coder, in pixels
PIECE_DELTAS = (1.41, 2, 4, 8)  # for skeletons stored as straight pieces
PIECE_TOLERANCES = (0.25, 0.4, 0.6, 1, 1.5, 2, 3, 5)  # apply to position and radius separately
# The deltas and errors measured for each radius mode
GRID = {mode: (DELTAS, [e for k, e in SETTINGS if k == mode]) for mode in ('exact', 'round', 'lines')}
GRID['pieces'] = PIECE_DELTAS, PIECE_TOLERANCES
GRID['outline'] = ('',), TOLERANCES
# Values of lambda for the optimized methods, in % of the shape's area per bit. Shapes with the same lambda are
# averaged, which gives the best mean error for the mean bits
LAMBDAS = (0.0007, 0.002, 0.005, 0.012, 0.03)
OPTIMIZED = {'curved outline': 'Outline, with curves, tuned', 'global': 'Skeleton, one δ per shape',
             'tuned global': 'Skeleton, one δ per shape, tuned', 'tuned local': 'Skeleton, choice per branch, tuned'}
SOLVED = {'solved global': 'Skeleton, one δ per shape, solver', 'solved local': 'Skeleton, choice per branch, solver'}
OPTIMIZED.update(SOLVED)
GRID.update({mode: (('',), LAMBDAS) for mode in OPTIMIZED})
PARTS = {'radii': ('exact', 'round', 'lines'), 'polylines': ('pieces',), 'outline': ('outline',),
         'optimized': tuple(mode for mode in OPTIMIZED if mode not in SOLVED), 'solver': tuple(SOLVED)}
FIELDS = ('shape', 'method', 'delta', 'radius_mode', 'radius_error', 'area', 'points', 'bits', 'wrong_pixels', 'error_percent',
          'jaccard', 'hausdorff', 'topology_changed', 'lossless_g4_bits')


# Function to load a shape as a boolean mask (True = shape), with a border of 1 background pixel
def load_shape(path):
    mask = np.array(Image.open(path).convert('L')) > 127
    # One image of the set (rat-09) is inverted: its edge is all white
    if np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).all():
        mask = ~mask
    return np.pad(mask, 1)


# Function to list the first few shapes of each class
def list_shapes(directory, per_class):
    classes = {}
    for path in Path(directory).glob('*-*.gif'):
        name, number = path.stem.rsplit('-', 1)
        classes.setdefault(name, []).append((int(number), path))
    return [path for name in sorted(classes) for _, path in sorted(classes[name])[:per_class]]


# Function to rebuild a mask as the union of disks. Same result as fill_disk for each point, but faster:
# each row of a disk adds +1 where it starts and -1 where it ends, and a running sum gives the covered pixels
def rebuild(n, m, x_list, y_list, D2_list):
    x, y, D2 = (np.array(v, dtype=np.int64) for v in (x_list, y_list, D2_list))
    starts, ends = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    reach = int(np.sqrt(D2.max(initial=0)))
    for dx in range(-reach, reach + 1):
        left = D2 - 1 - dx * dx
        used = (left >= 0) & (x + dx >= 0) & (x + dx < n)
        half = np.sqrt(left[used]).astype(np.int64)
        row = (x[used] + dx) * (m + 1)
        starts.append(row + np.maximum(y[used] - half, 0))
        ends.append(row + np.minimum(y[used] + half + 1, m))
    size = n * (m + 1)
    changes = np.bincount(np.concatenate(starts), minlength=size) - np.bincount(np.concatenate(ends), minlength=size)
    return changes.reshape(n, m + 1).cumsum(axis=1)[:, :m] > 0


# Function to count the pieces and the background regions (holes + 1) of a mask
def topology(mask):
    return label(mask, np.ones((3, 3)))[1], label(~mask)[1]


# Function to get the Hausdorff distance between two masks. distance is the distance of each pixel to mask a
def hausdorff(a, b, distance=None):
    if not a.any() or not b.any():
        return 0.0 if a.any() == b.any() else float('inf')
    if distance is None:
        distance = distance_transform_edt(~a)
    missing = a & ~b
    if not missing.any():
        worst = 0
    elif missing.sum() < 5000:
        # Faster for few pixels. The nearest pixel of b is always on its edge
        worst = cKDTree(np.argwhere(b & ~binary_erosion(b))).query(np.argwhere(missing))[0].max()
    else:
        worst = distance_transform_edt(~b)[missing].max()
    return float(max(worst, distance[b].max()))


# Function to get the size of the shape under lossless CCITT Group 4 coding, for reference
def lossless_bits(mask):
    file = io.BytesIO()
    Image.fromarray(mask).save(file, 'TIFF', compression='group4')
    file.seek(0)
    return 8 * sum(Image.open(file).tag_v2[279])


# Function to measure all methods, deltas and radius settings on one shape
def measure_shape(path, methods=('DMA',), parts=tuple(PARTS)):
    mask = load_shape(path)
    n, m = mask.shape
    pixels = (~mask).tolist()
    D2, P = integer_transforms(pixels)
    area, g4, original = int(mask.sum()), lossless_bits(mask), topology(mask)
    distance = distance_transform_edt(~mask)
    radii = np.array(D2)
    rows = []

    def add(method, delta, mode, error, points, bits, result):
        wrong = int((result ^ mask).sum())
        rows.append(dict(zip(FIELDS, (
            path.stem, method, delta, mode, error, area, points, bits, wrong,
            100 * wrong / area, (result & mask).sum() / (result | mask).sum(),
            hausdorff(mask, result, distance), int(topology(result) != original), g4))))

    loops = trace(mask) if 'outline' in parts else None
    for tolerance in TOLERANCES if 'outline' in parts else ():
        data, polygons = encode_contour(mask, tolerance, loops)
        add('outline', '', 'outline', tolerance, sum(map(len, polygons)), 8 * len(data), fill(n, m, polygons))
    if 'optimized' in parts:
        lams = [lam * area / 100 for lam in LAMBDAS]
        levels = np.array(compute_dma_levels(pixels, PIECE_DELTAS, False, D2, P))
        skeletons = [levels > i for i in range(len(PIECE_DELTAS))]
        # Sharp corners stay possible, so this includes polygons
        for lam, (data, outlines) in zip(LAMBDAS, encode_contour_optimized(mask, lams, curved=True)):
            add('outline', '', 'curved outline', lam, sum(map(len, outlines)), 8 * len(data), fill_curves(n, m, outlines))
        roots = np.sqrt(radii)
        found = list_global(mask, skeletons, roots)
        for mode, encode, refined in (('global', encode_global, False), ('tuned global', encode_global, True),
                                      ('tuned local', encode_optimized, True)):
            for lam, (data, branches) in zip(LAMBDAS, encode(mask, skeletons, roots, lams, refined, found)):
                add('DMA', '', mode, lam, sum(map(len, branches)), 8 * len(data), draw(n, m, branches))
    if 'solver' in parts:
        levels = np.array(compute_dma_levels(pixels, PIECE_DELTAS, False, D2, P))
        skeletons = [levels > i for i in range(len(PIECE_DELTAS))]
        solved = encode_solved(mask, skeletons, np.sqrt(radii), [lam * area / 100 for lam in LAMBDAS])
        for mode, local in (('solved global', False), ('solved local', True)):
            for lam, (data, branches) in zip(LAMBDAS, solved[local]):
                add('DMA', '', mode, lam, sum(map(len, branches)), 8 * len(data), draw(n, m, branches))
    if 'polylines' in parts:
        levels = np.array(compute_dma_levels(pixels, PIECE_DELTAS, False, D2, P))
        for i, delta in enumerate(PIECE_DELTAS):
            for tolerance in PIECE_TOLERANCES:
                data, branches = encode_polylines(levels > i, np.sqrt(radii), tolerance)
                add('DMA', delta, 'pieces', tolerance, sum(map(len, branches)), 8 * len(data), draw(n, m, branches))
    for method in methods if 'radii' in parts else ():
        levels = np.array(compute_dma_levels(pixels, DELTAS, METHODS[method], D2, P))
        for i, delta in enumerate(DELTAS):
            x, y = np.nonzero(levels > i)
            options = encode_mat_options(n, m, x, y, radii[x, y], SETTINGS)
            for (mode, radius_error), (data, new_D2) in zip(SETTINGS, options):
                add(method, delta, mode, radius_error, len(x), 8 * len(data), rebuild(n, m, x, y, new_D2))
    return rows


# Function to get the (shapes x deltas x radius errors) table of one measurement
def table(rows, method, mode, field):
    deltas, errors = GRID[mode]
    shapes = {}
    for row in rows:
        if row['method'] == method and row['radius_mode'] == mode:
            shapes.setdefault(row['shape'], {})[row['delta'], row['radius_error']] = row[field]
    return np.array([[[shapes[s][d, e] for e in errors] for d in deltas] for s in sorted(shapes)], dtype=float)


# Function to get the (bits, error) curve of the best choices, minimising J = D + lambda * R for a range of lambda.
# If per_shape, each shape uses its own best settings, otherwise all use the same.
# The decoder never needs delta, only the points and radii, so these choices cost no extra bits
def best_curve(bits, error, per_shape):
    bits, error = bits.reshape(len(bits), -1), error.reshape(len(error), -1)
    if not per_shape:
        bits, error = bits.mean(axis=0)[None], error.mean(axis=0)[None]
    curve = set()
    for lam in np.logspace(-6, 2, 200):
        best = (error + lam * bits).argmin(axis=1)[:, None]
        curve.add((np.take_along_axis(bits, best, 1).mean(), np.take_along_axis(error, best, 1).mean()))
    return np.array(sorted(curve)).T


# Function to read off a curve the bits needed for a given error (nan if out of range)
def bits_at(curve, error):
    bits, errors = curve
    if not errors.min() <= error <= errors.max():
        return float('nan')
    return float(np.exp(np.interp(-np.log(error), -np.log(np.maximum(errors, 1e-6)), np.log(bits))))


# Function to compute the BD-rate: average % change in bits of a curve against a reference, at equal error
# Curves are (bits, error) arrays. Negative means the curve needs fewer bits
def bd_rate(reference, curve):
    fits, ranges = [], []
    for bits, error in (reference, curve):
        order = np.argsort(bits)
        # Keep only the points that improve on all cheaper ones
        q, r = [], []
        for b, e in zip(np.log(np.asarray(bits)[order]), -np.log(np.maximum(np.asarray(error)[order], 1e-6))):
            if not q or e > q[-1] + 1e-12:
                q.append(e)
                r.append(b)
        if len(q) < 2:
            return float('nan')
        fits.append(PchipInterpolator(q, r))
        ranges.append((q[0], q[-1]))
    low, high = max(a for a, _ in ranges), min(b for _, b in ranges)
    if low >= high:
        return float('nan')
    difference = (fits[1].integrate(low, high) - fits[0].integrate(low, high)) / (high - low)
    return float(100 * (np.exp(difference) - 1))


# Function to get all the best curves, as {(method, radius mode, per shape): curve}
def all_curves(rows):
    methods = [k for k in METHODS if any(row['method'] == k for row in rows)]
    curves = {(method, mode, per_shape): best_curve(table(rows, method, mode, 'bits'),
                                                    table(rows, method, mode, 'error_percent'), per_shape)
              for method in methods for mode in ('exact', 'round', 'lines') for per_shape in (False, True)}
    for per_shape in (False, True):
        # 'any': the choice between exact, rounded and straight-line radii is free too
        bits, error = (np.concatenate([table(rows, 'DMA', mode, f).reshape(-1, len(DELTAS) * len([k for k, _ in SETTINGS if k == mode]))
                                       for mode in ('exact', 'round', 'lines')], axis=1) for f in ('bits', 'error_percent'))
        curves['DMA', 'any', per_shape] = best_curve(bits, error, per_shape)
    for per_shape in (False, True):
        curves['DMA', 'pieces', per_shape] = best_curve(table(rows, 'DMA', 'pieces', 'bits'),
                                                        table(rows, 'DMA', 'pieces', 'error_percent'), per_shape)
        curves['outline', 'outline', per_shape] = best_curve(table(rows, 'outline', 'outline', 'bits'),
                                                             table(rows, 'outline', 'outline', 'error_percent'), per_shape)
    for mode in OPTIMIZED:
        method = 'outline' if 'outline' in mode else 'DMA'
        curves[method, mode, True] = np.array([table(rows, method, mode, f)[:, 0].mean(axis=0)[::-1]
                                               for f in ('bits', 'error_percent')])
    return curves


# Function to write the summary of all the measurements as text
def summarise(rows):
    count = len({row['shape'] for row in rows})
    curves = all_curves(rows)
    lines = [f"{count} shapes. Means over shapes. Error is wrong pixels as % of the shape's area.", ""]
    for method in dict.fromkeys(k[0] for k in curves if k[0] in METHODS):
        for mode, e in (('exact', 0), ('lines', 0.5), ('lines', 1)):
            k = [v for a, v in SETTINGS if a == mode].index(e)
            lines += [f"{method}, {mode} radii" + (f", off by at most {e} pixels" if e else ""),
                      f"{'delta':>6} {'bits':>8} {'points':>7} {'error %':>8} {'Jaccard':>8} {'Hausdorff':>9} {'topology changed':>17}"]
            columns = [table(rows, method, mode, f)[:, :, k] for f in
                       ('bits', 'points', 'error_percent', 'jaccard', 'hausdorff', 'topology_changed')]
            for i, delta in enumerate(DELTAS):
                b, p, error, j, h, t = (c[:, i] for c in columns)
                finite = h[np.isfinite(h)]
                lines.append(f"{delta:>6} {b.mean():>8.0f} {p.mean():>7.0f} {error.mean():>8.2f} {j.mean():>8.4f} "
                             f"{finite.mean() if len(finite) else float('nan'):>9.2f} {100 * t.mean():>16.0f}%")
            empty = int(np.isinf(columns[4]).any(axis=1).sum())
            if empty:
                lines.append(f"({empty} shapes vanish completely at some delta; Hausdorff leaves those cases out)")
            lines.append("")
    lines += ["Outline coder", f"{'limit':>6} {'bits':>8} {'corners':>7} {'error %':>8} {'topology changed':>17}"]
    b, p, error, t = (table(rows, 'outline', 'outline', f)[:, 0].mean(axis=0)
                      for f in ('bits', 'points', 'error_percent', 'topology_changed'))
    lines += [f"{v:>6} {b[i]:>8.0f} {p[i]:>7.0f} {error[i]:>8.2f} {100 * t[i]:>16.0f}%" for i, v in enumerate(TOLERANCES)]
    lines.append("")
    lines += ["Skeleton as straight pieces", f"{'delta':>6} {'limit':>6} {'bits':>8} {'corners':>7} {'error %':>8} {'topology changed':>17}"]
    b, p, error, t = (table(rows, 'DMA', 'pieces', f).mean(axis=0)
                      for f in ('bits', 'points', 'error_percent', 'topology_changed'))
    lines += [f"{d:>6} {v:>6} {b[i, j]:>8.0f} {p[i, j]:>7.0f} {error[i, j]:>8.2f} {100 * t[i, j]:>16.0f}%"
              for i, d in enumerate(PIECE_DELTAS) for j, v in enumerate(PIECE_TOLERANCES)]
    lines.append("")
    lines += ["Optimized for J = D + lambda * R", f"{'method':<36} {'lambda':>7} {'bits':>6} {'corners':>7} {'error %':>8} {'topology changed':>17}"]
    for mode, name in OPTIMIZED.items():
        method = 'outline' if 'outline' in mode else 'DMA'
        b, p, error, t = (table(rows, method, mode, f)[:, 0].mean(axis=0)
                          for f in ('bits', 'points', 'error_percent', 'topology_changed'))
        lines += [f"{name:<36} {v:>7} {b[i]:>6.0f} {p[i]:>7.0f} {error[i]:>8.2f} {100 * t[i]:>16.0f}%" for i, v in enumerate(LAMBDAS)]
    lines.append("")
    targets = (0.5, 1, 1.5, 2, 3, 5, 10)
    lines += ["Bits needed for a given error, with the best delta and radius error",
              f"{'':<42}" + ''.join(f"{f'{t}%':>8}" for t in targets) + f"{'BD-rate':>10}"]
    reference = curves['DMA', 'exact', False]
    for (method, mode, per_shape), curve in curves.items():
        if mode in OPTIMIZED:
            continue
        name = ("Outline, " if method == 'outline' else 'DMA, straight pieces, ' if mode == 'pieces' else f"{method}, {mode} radii, ") + ("best for each shape" if per_shape else "same for all shapes")
        lines.append(f"{name:<42}" + ''.join(f"{bits_at(curve, t):>8.0f}" for t in targets)
                     + f"{bd_rate(reference, curve):>+9.1f}%")
    for mode, name in OPTIMIZED.items():
        curve = curves['outline' if 'outline' in mode else 'DMA', mode, True]
        lines.append(f"{name:<42}" + ''.join(f"{bits_at(curve, t):>8.0f}" for t in targets) + f"{bd_rate(reference, curve):>+9.1f}%")
    curved = curves['outline', 'curved outline', True]
    one, local = curves['DMA', 'solved global', True], curves['DMA', 'solved local', True]
    lines += [f"BD-rate of choice per branch, with the solver: {bd_rate(one, local):+.1f}% against one δ per shape, "
              f"{bd_rate(curved, local):+.1f}% against outlines"]
    lines += ["(BD-rate: change in bits against the first line, where both reach the same error)",
              f"Lossless CCITT Group 4: {np.mean(table(rows, 'DMA', 'exact', 'lossless_g4_bits')):.0f} bits, 0% error"]
    return '\n'.join(lines)


# Function to plot the rate-distortion curves
def plot(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, orange, aqua, violet, ink, muted, grid = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#191919', '#666666', '#e1e0d9'
    curves = all_curves(rows)
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor='white')
    for key, color, name in ((('DMA', 'exact', True), blue, 'Skeleton, exact radii'),
                             (('DMA', 'solved global', True), orange, 'Skeleton as straight pieces, one δ per shape'),
                             (('outline', 'curved outline', True), aqua, 'Outline with curves'),
                             (('DMA', 'solved local', True), violet, 'Skeleton as straight pieces, choice per branch')):
        ax.plot(*curves[key], color=color, lw=2, label=name)
    g4 = np.mean(table(rows, 'DMA', 'exact', 'lossless_g4_bits'))
    ax.axvline(g4, color=muted, lw=1)
    ax.annotate('Lossless G4\n(no wrong pixels)', (g4, 0.02), xycoords=('data', 'axes fraction'), xytext=(5, 0),
                textcoords='offset points', color=muted, fontsize=9, va='bottom')
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}%')
    ax.set_xlim(0, 5000)
    ax.set_xlabel('Mean bits per shape', color=muted)
    count = len({row['shape'] for row in rows})
    ax.set_title(f'Wrong pixels, as % of shape area (log scale), {count} MPEG-7 shapes', loc='left', color=ink, fontsize=11)
    ax.legend(title='Best settings for each shape', alignment='left', frameon=False, labelcolor=ink, fontsize=9)
    ax.grid(axis='y', color=grid, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    ax.minorticks_off()
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor='white')
    plt.close(fig)


# Function to read back the results of the given parts from an earlier run on the same shapes
def read_results(path, shapes, parts):
    modes = [mode for part in parts for mode in PARTS[part]]
    with open(path, newline='') as f:
        rows = [row for row in csv.DictReader(f) if row['radius_mode'] in modes]
    for row in rows:
        for field in FIELDS:
            if field not in ('shape', 'method', 'radius_mode') and row[field] != '':
                row[field] = float(row[field]) if '.' in row[field] or row[field] in ('inf', 'nan') else int(row[field])
    for mode in modes:
        if {row['shape'] for row in rows if row['radius_mode'] == mode} != {path.stem for path in shapes}:
            raise SystemExit(f"{path} has no results for '{mode}' on these shapes. Run without --parts first")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=ROOT / 'mpeg7_data')
    parser.add_argument('--out', type=Path, default=ROOT / 'benchmark_results')
    parser.add_argument('--per-class', type=int, default=1, help='shapes per class, out of 20')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--fdma', action='store_true', help='also measure the fast approximation (twice as slow)')
    parser.add_argument('--parts', nargs='+', choices=PARTS, default=list(PARTS), help='parts to measure again')
    parser.add_argument('--resume', action='store_true', help='continue a run that stopped. Only if the code has not changed since')
    args = parser.parse_args()
    measure = partial(measure_shape, methods=tuple(METHODS) if args.fdma else ('DMA',), parts=tuple(args.parts))
    shapes = list_shapes(args.data, args.per_class)
    if not shapes:
        parser.error(f'no shapes found in {args.data}')
    other = [part for part in PARTS if part not in args.parts]
    rows = read_results(args.out / 'results.csv', shapes, other) if other else []
    args.out.mkdir(parents=True, exist_ok=True)
    # Save each shape when it is done, so that a run that stops can be continued with --resume
    partial_path = args.out / f"partial_{'_'.join(args.parts)}.jsonl"
    done = {}
    if args.resume and partial_path.exists():
        for line in partial_path.read_text(encoding='utf-8').splitlines():
            try:
                result = json.loads(line)
            except json.JSONDecodeError:  # cut off while writing
                continue
            done[result[0]['shape']] = result
    todo = [path for path in shapes if path.stem not in done]
    # A new process for each shape, so that memory does not build up
    with open(partial_path, 'w', encoding='utf-8') as f, Pool(args.workers, maxtasksperchild=1) as pool:
        for result in done.values():
            f.write(json.dumps(result) + '\n')
        f.flush()
        for result in pool.imap_unordered(measure, todo, chunksize=1):
            result = json.loads(json.dumps(result, default=lambda v: v.item()))
            done[result[0]['shape']] = result
            f.write(json.dumps(result) + '\n')
            f.flush()
            print(f"{len(done)}/{len(shapes)} {result[0]['shape']}", file=sys.stderr, flush=True)
    rows += [row for path in shapes for row in done[path.stem]]
    with open(args.out / 'results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial_path.unlink()
    summary = summarise(rows)
    (args.out / 'summary.txt').write_text(summary + '\n', encoding='utf-8')
    plot(rows, args.out / 'rd_curves.png')
    print(summary)


if __name__ == '__main__':
    main()
