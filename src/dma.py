from math import *
from pathlib import Path
from PIL import Image
from utility import *

# Smallest step in pixels along a segment, so that distances just under delta do not take forever
MIN_STEP = 0.001
# Furthest a point can move when rounded to a pixel
ROUNDING = sqrt(2) / 2


# Function to compute distance and projection transforms of binary image pixels
def integer_transforms(pixels, visualise_as_image=False):
    # Get shape of image
    n = len(pixels)
    m = len(pixels[0])

    # Initialise 1D distance transform g and 1D projection transform P1d to infinity for all points
    g = [[INF for j in range(m)] for i in range(n)]
    P1d = [[(INF, INF) for j in range(m)] for i in range(n)]

    # For each x coordinate
    for x in range(n):
        # For y = 0, if white point, distance is 0 and projection is the point itself
        if pixels[x][0] == WHITE:
            g[x][0] = 0
            P1d[x][0] = (x, 0)

        # For each y coordinate after y = 0
        for y in range(1, m):
            # If white point, distance is 0 and projection is the point itself
            if pixels[x][y] == WHITE:
                g[x][y] = 0
                P1d[x][y] = (x, y)
            # Else, update the 1D transforms appropriately
            else:
                g[x][y] = g[x][y - 1] + 1
                if g[x][y] > INF:
                    g[x][y] = INF
                P1d[x][y] = P1d[x][y - 1]

        # For each y coordinate in reverse order after y = m - 1
        for y in range(m - 2, -1, -1):
            # Correct the 1D transform. On ties keep the first projection in lexical order, as the paper defines
            if g[x][y + 1] + 1 < g[x][y]:
                g[x][y] = g[x][y + 1] + 1
                if g[x][y] > INF:
                    g[x][y] = INF
                P1d[x][y] = P1d[x][y + 1]

    # Initialise 2D distance square transform D2 and 2D projection transform P
    D2 = [[INF for j in range(m)] for i in range(n)]
    P = [[(INF, INF) for j in range(m)] for i in range(n)]

    # For each y coordinate
    for y in range(m):
        # Apply the Hirata-Hessellink Algorithm to get square distance and projection transforms for each point
        # s holds the rows whose parabolas form the lower envelope, t the row from which each one is lowest
        s = [0 for i in range(n)]
        t = [0 for i in range(n)]
        q = 0
        for x in range(1, n):
            while q >= 0 and (t[q] - s[q]) ** 2 + g[s[q]][y] ** 2 > (t[q] - x) ** 2 + g[x][y] ** 2:
                q -= 1
            if q < 0:
                q = 0
                s[q] = x
            else:
                sep = (x ** 2 - s[q] ** 2 + g[x][y] ** 2 - g[s[q]][y] ** 2) // (2 * (x - s[q]))
                if 1 + sep < n:
                    q += 1
                    s[q] = x
                    t[q] = 1 + sep
        for x in range(n - 1, -1, -1):
            D2[x][y] = (x - s[q]) ** 2 + g[s[q]][y] ** 2
            P[x][y] = P1d[s[q]][y]
            if x == t[q]:
                q -= 1

    if visualise_as_image:
        # Save the visualisation of the distance squared transform
        visualise(D2, Path(__file__).parent.parent / "images/distance_transform.png")

    # Return the 2D transforms
    return D2, P


# Function to save the visualisation of distance transforms as an image
def visualise(transform, path):
    n = len(transform)
    m = len(transform[0])
    im = Image.new(mode="L", size=(m, n))
    data = []
    max_dist = 0
    for i in transform:
        for j in i:
            max_dist = max(max_dist, j)
    # Scale the distance transform values from 0 to 255 (255 is white/far, 0 is black/close)
    normaliser = 255 / max_dist ** 0.5
    for i in range(n):
        for j in range(m):
            data.append(255 - transform[i][j] ** 0.5 * normaliser)
    im.putdata(data)
    im.save(path)


# Function to get the distance (not squared) to the background at a real valued point z
def real_transform(z, D2, P, fast=False):
    # If FDMA used instead of just DMA
    if fast:
        # Approximate the real point to an integer point, always rounding halves up
        # (round() goes to the nearest even number, which would make the result depend on the position)
        return sqrt(D2[floor(z[0] + 0.5)][floor(z[1] + 0.5)])
    # If DMA is used, not FDMA (Algorithm 2 of the paper)
    # Take the minimum distance from z to the projections of its (up to 4) integer neighbour points
    return min(dist(z, P[x][y]) for x in {floor(z[0]), ceil(z[0])} for y in {floor(z[1]), ceil(z[1])})


# Function to return distance between two points
def dist(u, v):
    return sqrt((u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2)


# Function to test if a disk of radius delta, centred on the line segment, fits in the shape
# (Algorithm 3 of the paper, or Algorithm 5 if fast)
def test_segment(p1, p2, delta, D2, P, fast=False):
    # Calculate distance l
    l = dist(p1, p2)
    # If l is less than double the threshold, delta can never be more than threshold
    if l < 2 * delta:
        return False
    # Search from the midpoint towards each endpoint
    for sign in (-1, 1):
        a = 0.5
        # Points closer than delta to an endpoint cannot have a high enough distance to the background
        while min(a, 1 - a) * l >= delta - ROUNDING * fast:
            z = (a * p1[0] + (1 - a) * p2[0], a * p1[1] + (1 - a) * p2[1])
            d = real_transform(z, D2, P, fast)
            # The paper's definition is d >= delta. Its pseudocode has d > delta, which never ends if d = delta
            if d >= delta:
                return True
            # No point closer than delta - d can cross the threshold, so skip those
            a += sign * max(delta - d, MIN_STEP) / l
    # If delta never crossed threshold, it will not
    return False


# Function to compute the Delta Medial Axis of a binary image (Algorithm 4), from
# "The Delta Medial Axis: A fast and robust algorithm for filtered skeleton extraction", Marie et al. 2016
# delta is the radius in pixels of the smallest boundary feature to keep. fast selects the FDMA approximation
def compute_dma(pixels, delta, fast=False, D2=None, P=None):
    # Get the shape of matrix
    n = len(pixels)
    m = len(pixels[0])
    # Compute D2 and P if not provided
    if D2 is None or P is None:
        D2, P = integer_transforms(pixels)
    # Initialise the DMA to be empty
    dma = [[False for j in range(m)] for i in range(n)]
    # For every pixel
    for x in range(n):
        for y in range(m):
            u = (x, y)
            # Ignore if point is white
            if pixels[u[0]][u[1]] == WHITE:
                continue
            # Check the two backward neighbour points to generate the line segments
            # (forward neighbours will be checked by next points)
            for v in ((x - 1, y), (x, y - 1)):
                # Ignore if neighbour is outside the image or white
                if v[0] < 0 or v[1] < 0 or pixels[v[0]][v[1]] == WHITE:
                    continue
                # Fetch the projection transforms of u and v
                p1 = P[u[0]][u[1]]
                p2 = P[v[0]][v[1]]
                # Most neighbours share their projection, so there is no segment to test
                if p1 == p2:
                    continue
                # Test the segment to see if its delta is significant (more than threshold)
                if test_segment(p1, p2, delta, D2, P, fast):
                    mid = ((u[0] + v[0]) / 2, (u[1] + v[1]) / 2)
                    # Additional checks to get a thinner skeleton
                    if dist(mid, p1) >= dist(mid, p2):
                        dma[u[0]][u[1]] = True
                    if dist(mid, p1) <= dist(mid, p2):
                        dma[v[0]][v[1]] = True
    # Return the computed DMA
    return dma


# Function to compute the DMA for many deltas at once. Returns for each pixel how many of the deltas (sorted,
# smallest first) keep it, so the DMA of deltas[i] is where the result is more than i
def compute_dma_levels(pixels, deltas, fast=False, D2=None, P=None):
    n = len(pixels)
    m = len(pixels[0])
    if D2 is None or P is None:
        D2, P = integer_transforms(pixels)
    levels = [[0 for j in range(m)] for i in range(n)]
    for x in range(n):
        for y in range(m):
            if pixels[x][y] == WHITE:
                continue
            for v in ((x - 1, y), (x, y - 1)):
                if v[0] < 0 or v[1] < 0 or pixels[v[0]][v[1]] == WHITE:
                    continue
                p1 = P[x][y]
                p2 = P[v[0]][v[1]]
                if p1 == p2:
                    continue
                # A segment that passes for one delta passes for all smaller ones, so use binary search
                low, high = 0, len(deltas)
                while low < high:
                    middle = (low + high) // 2
                    if test_segment(p1, p2, deltas[middle], D2, P, fast):
                        low = middle + 1
                    else:
                        high = middle
                if low:
                    mid = ((x + v[0]) / 2, (y + v[1]) / 2)
                    if dist(mid, p1) >= dist(mid, p2):
                        levels[x][y] = max(levels[x][y], low)
                    if dist(mid, p1) <= dist(mid, p2):
                        levels[v[0]][v[1]] = max(levels[v[0]][v[1]], low)
    return levels


# Function to format the DMA data
def format_dma(dma, D2, skip=3):
    # Get the shape
    n = len(dma)
    m = len(dma[0])

    # Create three lists (corresponding to tuples (x, y, D2))
    x_list = []
    y_list = []
    D2_list = []
    # Run a DFS on the graph formed by the DMA
    visited = [[False for j in range(m)] for i in range(n)]
    stack = []
    for i in range(n):
        for j in range(m):
            if visited[i][j] or not dma[i][j]:
                continue
            visited[i][j] = True
            stack.append((i, j, 0))
            while stack:
                # cycle_index varies from 0 to skip - 1
                # Point is accepted only if cycle_index is 0
                # Effectively skipping all but 1 out of every skip points
                x, y, cycle_index = stack.pop()
                if cycle_index == 0:
                    x_list.append(x)
                    y_list.append(y)
                    D2_list.append(D2[x][y])
                else:
                    # Also update the skipped point, otherwise points might be reconsidered
                    dma[x][y] = False
                # Check all neighbours
                for xx, yy in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1),
                               (x + 1, y + 1), (x - 1, y - 1), (x - 1, y + 1), (x + 1, y - 1)):
                    # Ignore neighbours outside the image (negative indices would wrap around)
                    if not (0 <= xx < n and 0 <= yy < m):
                        continue
                    if visited[xx][yy] or not dma[xx][yy]:
                        continue
                    visited[xx][yy] = True
                    # Increase cycle_index by 1 for neighbour points
                    stack.append((xx, yy, (cycle_index + 1) % skip))
    return x_list, y_list, D2_list


# Function to compress the DMA data into a binary .axy file
def write_to_file(n, m, x_list, y_list, D2_list, path):
    with open(path, 'ab') as f:
        # Get number of points
        l = len(x_list)
        # Compress x, y, z into a single integer t
        t = [D2_list[i] * n * m + x_list[i] * m + y_list[i] for i in range(l)]
        # Use the limit to make a fixed-length encoding
        limit = n * m * (n * n + m * m) + n * m + m
        bits = (limit.bit_length() + 7) // 8

        # Encode numbers into bytes (little-endian)
        byte_array = bytearray()
        for val in t:
            byte_array.extend(val.to_bytes(bits, 'little'))
        # Write the entire byte array to file
        f.write(byte_array)
