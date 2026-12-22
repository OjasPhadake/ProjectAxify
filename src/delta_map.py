"""Heatmap of the implied local delta over black and white shapes.

Usage: python src/delta_map.py [image ...] [--lambdas 0.002 0.012] [--out benchmark_results/delta_map.png]
Images may be names of shapes in mpeg7_data or paths. Other images are turned into black and white first; the shape is
the dark part.

The optimizer (rd_optimizer) never chooses a delta: it keeps, cuts or drops branches. The map shows the delta that plain
pruning would need at each place to remove what was removed there. Pixels belong to the closest disk of the full skeleton.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from benchmark import PIECE_DELTAS, load_shape
from dma import compute_dma_levels, integer_transforms
from mat_coding import STEPS
from mat_polylines import draw, pieces_of, shortest_paths
from rd_optimizer import encode_solved

ROOT = Path(__file__).parent.parent
SCALE = (1.41, 2, 3, 4, 6, 8, 12, 16, 24)


# Function to load a shape as a mask, by name or from any image
def load(name):
    path = ROOT / 'mpeg7_data' / f'{name}.gif'
    if path.exists():
        return load_shape(path)
    image = Image.open(name).convert('L')
    image.thumbnail((400, 400))
    return np.pad(np.array(image) < 128, 2)


# Function to find which skeleton points still lie on the centre lines of the decoded branches
def on_branches(points, radii, branches):
    nearest = np.full(len(points), np.inf)
    for corners in branches:
        for a, b in pieces_of(corners):
            a, step = a[:2], (b - a)[:2]
            t = np.clip((points - a) @ step / max(step @ step, 1), 0, 1)
            nearest = np.minimum(nearest, np.hypot(*(points - a - t[:, None] * step).T))
    # Corners were moved to save bits, so allow some distance, more where the shape is wide
    return nearest <= np.maximum(2.5, 0.2 * radii)


# Function to add back stretches that were only straightened: they lead from one kept part of the skeleton to another,
# so nothing was removed there, although the stored line runs further away. Changes kept
def keep_straightened(points, kept):
    index = {tuple(p): k for k, p in enumerate(points.tolist())}
    around = lambda p: [q for dx, dy in STEPS if (q := (p[0] + dx, p[1] + dy)) in index]
    left = {p for p, k in index.items() if not kept[k]}
    while left:
        # One connected part of what is not kept
        part, _ = shortest_paths(left, min(left))
        left.difference_update(part)
        waiting = [set(part)]
        while waiting:
            part = waiting.pop()
            contacts = [p for p in part if any(kept[index[q]] for q in around(p))]
            if len(contacts) < 2:
                continue
            # The two contacts that are furthest apart
            order, _ = shortest_paths(part, contacts[0])
            start = [p for p in order if p in set(contacts)][-1]
            order, before = shortest_paths(part, start)
            end = [p for p in order if p in set(contacts)][-1]
            path = [end]
            while before[path[-1]] is not None:
                path.append(before[path[-1]])
            if len(path) < 8:  # both sides of the same junction
                continue
            for p in path:
                kept[index[p]] = True
            rest = part - set(path)
            while rest:
                piece, _ = shortest_paths(rest, min(rest))
                rest.difference_update(piece)
                waiting.append(set(piece))


# Function to compute the maps of a shape. Returns the mask, the skeleton points, and for each lam the map of delta, the
# points that were kept, the bits, the error in % and the decoded branches
def measure(job, solved=None):
    name, lams = job
    mask = load(name)
    area = mask.sum()
    pixels = (~mask).tolist()
    D2, P = integer_transforms(pixels)
    radii = np.sqrt(np.array(D2))
    if solved is None:
        levels = np.array(compute_dma_levels(pixels, PIECE_DELTAS, False, D2, P))
        solved = encode_solved(mask, [levels > i for i in range(len(PIECE_DELTAS))], radii, [lam * area / 100 for lam in lams])[True]
    strength = np.array(compute_dma_levels(pixels, SCALE, False, D2, P))
    points = np.argwhere(strength > 0)
    r = radii[strength > 0]
    # The closest disk for each pixel of the shape
    X, Y = np.nonzero(mask)
    best, owner = np.full(len(X), np.inf), np.zeros(len(X), dtype=int)
    for k, ((x, y), radius) in enumerate(zip(points, r)):
        distance = np.hypot(X - x, Y - y) - radius
        closer = distance < best
        best[closer], owner[closer] = distance[closer], k
    maps = []
    for data, branches in solved:
        kept = on_branches(points, r, branches)
        keep_straightened(points, kept)
        # A removed part needs a delta above that of its strongest point
        removed = np.zeros(mask.shape, dtype=bool)
        removed[tuple(points[~kept].T)] = True
        parts, count = label(removed, np.ones((3, 3)))
        needed = np.zeros(count + 1, dtype=int)
        np.maximum.at(needed, parts.ravel(), strength.ravel())
        needed[0] = 0
        level = np.full(mask.shape, -1)
        level[X, Y] = needed[parts[tuple(points[owner].T)]]
        maps.append((level, kept, 8 * len(data), 100 * (draw(*mask.shape, branches) != mask).sum() / area, branches))
    return name, mask, points, maps


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    ink, muted = '#191919', '#666666'
    # One hue from light to dark; level 0 (nothing removed) is a neutral grey
    ramp = plt.get_cmap('Oranges')(np.linspace(0.18, 1, len(SCALE)))
    colors = ListedColormap([(0.90, 0.90, 0.90, 1), *ramp])
    norm = BoundaryNorm(np.arange(-0.5, len(SCALE) + 1.5), len(SCALE) + 1)
    columns = len(results[0][3])
    fig, axes = plt.subplots(len(results), columns, figsize=(5.2 * columns, 4.1 * len(results) + 1.1), squeeze=False)
    for row, (name, mask, points, maps) in zip(axes, results):
        x, y = np.nonzero(mask)
        for ax, (level, kept, bits, error, branches) in zip(row, maps):
            ax.imshow(np.ma.masked_less(level, 0), cmap=colors, norm=norm, interpolation='nearest')
            ax.contour(mask, [0.5], colors=muted, linewidths=0.6)
            for corners in branches:
                ax.plot(corners[:, 1], corners[:, 0], color='#257de0', lw=1.8, marker='o', ms=3)
            ax.set_xlim(y.min() - 4, y.max() + 4)
            ax.set_ylim(x.max() + 4, x.min() - 4)
            ax.set_title(f"{Path(name).stem}: {bits:,} bits, {error:.1f}% wrong pixels", fontsize=11, color=ink)
            ax.axis('off')
    fig.tight_layout(rect=(0, 1.0 / fig.get_figheight(), 1, 1))
    bar = fig.add_axes((0.15, 0.62 / fig.get_figheight(), 0.7, 0.16 / fig.get_figheight()))
    legend = fig.colorbar(plt.cm.ScalarMappable(norm, colors), cax=bar, orientation='horizontal', ticks=range(len(SCALE) + 1))
    legend.ax.set_xticklabels(['nothing\nremoved'] + [f'≥ {d:g}' for d in SCALE], fontsize=9, color=ink)
    legend.outline.set_visible(False)
    legend.ax.tick_params(length=0)
    legend.set_label('Implied local δ in pixels. Blue: the skeleton that is stored', fontsize=10, color=ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('images', nargs='*', default=['elephant-1', 'fly-1', 'horse-1', 'octopus-1'])
    parser.add_argument('--lambdas', type=float, nargs='+', default=[0.002, 0.012], help='larger: fewer bits, more error')
    parser.add_argument('--out', type=Path, default=ROOT / 'benchmark_results' / 'delta_map.png')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = pool.map(measure, [(name, args.lambdas) for name in args.images], chunksize=1)
    plot(results, args.out)
    print(args.out)


if __name__ == '__main__':
    main()
