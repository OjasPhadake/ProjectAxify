"""Coder for medial axis points (x, y, D2), where D2 is the squared radius.

Each connected piece of the skeleton is walked depth first, so it is coded as branches: chains of steps
that stop at an end, followed by a jump back to the junction where the next branch starts. What is coded is
  - the first point of each piece,
  - at each point, whether another branch leaves it and in which direction (relative to the last step),
  - the radii, in one of three modes:
      exact  every D2, as the difference to a prediction from the previous points
      round  every radius, rounded so that it is off by at most radius_error pixels
      lines  each branch as straight pieces of radius against length, off by at most radius_error pixels
Everything goes through an adaptive arithmetic coder. Positions are always exact. The order of the points is not kept.
"""
from copy import deepcopy
from bisect import bisect_left
from math import ceil, floor, isqrt, sqrt

VERSION = 2
MODES = ('exact', 'round', 'lines')
# radius_error is stored in units of 1 / ERROR_UNITS pixels
ERROR_UNITS = 64

# The 8 neighbour steps in circular order
STEPS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
# Turns relative to the last step, straightest first
TURNS = (0, 1, 7, 2, 6, 3, 5, 4)

# Arithmetic coder constants (32 bit integer version)
TOP = (1 << 32) - 1
HALF = 1 << 31
QUARTER = 1 << 30
MAX_COUNT = 1024


# Arithmetic encoder. Encoder and Decoder share the same interface: bit() and uniform() take the value to
# encode (ignored by the Decoder) and return the actual value, so one routine can describe both directions
class Encoder:
    def __init__(self):
        self.low, self.high, self.pending = 0, TOP, 0
        self.bits = []
        self.models = {}

    def _emit(self, b):
        self.bits.append(b)
        self.bits.extend([1 - b] * self.pending)
        self.pending = 0

    # Narrow the interval to [start, end) out of total
    def _narrow(self, start, end, total):
        span = self.high - self.low + 1
        self.high = self.low + span * end // total - 1
        self.low = self.low + span * start // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                return
            self.low *= 2
            self.high = 2 * self.high + 1

    # Code one bit with the adaptive model of the given context
    def bit(self, context, value):
        counts = self.models.setdefault(context, [1, 1])
        if value:
            self._narrow(counts[0], counts[0] + counts[1], counts[0] + counts[1])
        else:
            self._narrow(0, counts[0], counts[0] + counts[1])
        update(counts, value)
        return value

    # Code an integer in [0, total) with equal probabilities
    def uniform(self, total, value):
        self._narrow(value, value + 1, total)
        return value

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        # The decoder reads zeros after the end, so trailing zeros can go
        while self.bits and self.bits[-1] == 0:
            self.bits.pop()
        self.bits.extend([0] * (-len(self.bits) % 8))
        return bytes(int(''.join(map(str, self.bits[i:i + 8])), 2) for i in range(0, len(self.bits), 8))


# Arithmetic decoder, mirrors Encoder
class Decoder:
    def __init__(self, data):
        self.data = data
        self.position = 0
        self.low, self.high, self.code = 0, TOP, 0
        self.models = {}
        for i in range(32):
            self.code = 2 * self.code + self._next()

    def _next(self):
        byte, shift = self.position >> 3, 7 - (self.position & 7)
        self.position += 1
        return (self.data[byte] >> shift) & 1 if byte < len(self.data) else 0

    # Position of the code inside the current interval, out of total
    def _target(self, total):
        return ((self.code - self.low + 1) * total - 1) // (self.high - self.low + 1)

    def _narrow(self, start, end, total):
        span = self.high - self.low + 1
        self.high = self.low + span * end // total - 1
        self.low = self.low + span * start // total
        while True:
            if self.high < HALF:
                offset = 0
            elif self.low >= HALF:
                offset = HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                offset = QUARTER
            else:
                return
            self.low = 2 * (self.low - offset)
            self.high = 2 * (self.high - offset) + 1
            self.code = 2 * (self.code - offset) + self._next()

    def bit(self, context, value=None):
        counts = self.models.setdefault(context, [1, 1])
        total = counts[0] + counts[1]
        value = self._target(total) >= counts[0]
        if value:
            self._narrow(counts[0], total, total)
        else:
            self._narrow(0, counts[0], total)
        update(counts, value)
        return value

    def uniform(self, total, value=None):
        value = self._target(total)
        self._narrow(value, value + 1, total)
        return value


# Function to update the counts of an adaptive model, halving them when large to stay adaptive
def update(counts, value):
    counts[1 if value else 0] += 1
    if counts[0] + counts[1] > MAX_COUNT:
        counts[0] = (counts[0] + 1) // 2
        counts[1] = (counts[1] + 1) // 2


# Function to code a non-negative integer (Exp-Golomb code with adaptive bits)
def code_unsigned(coder, name, value=None):
    v = None if value is None else value + 1
    length = 0
    while coder.bit((name, 'length', length), None if v is None else v >> (length + 1) > 0):
        length += 1
    result = 1
    for i in range(length - 1, -1, -1):
        # Only the leading bit after the prefix is worth modelling
        context = (name, 'bits', length, i) if i == length - 1 else (name, 'low bits')
        result = 2 * result + int(coder.bit(context, None if v is None else (v >> i) & 1))
    return result - 1


# Function to code a signed integer
def code_signed(coder, name, value=None):
    if not coder.bit((name, 'nonzero'), None if value is None else value != 0):
        return 0
    negative = coder.bit((name, 'sign'), None if value is None else value < 0)
    size = code_unsigned(coder, name, None if value is None else abs(value) - 1) + 1
    return -size if negative else size


# Function to list all squared distances possible between pixels, up to a limit
def possible_D2(limit):
    found = bytearray(limit + 1)
    for a in range(isqrt(limit) + 1):
        for b in range(a, isqrt(limit - a * a) + 1):
            found[a * a + b * b] = 1
    return [v for v in range(limit + 1) if found[v]]


# Function to walk over the skeleton, coding the positions on the way
# When encoding, points holds the points to encode. When decoding it is None
# visit(point, parent, new_branch) is called for each point as soon as it is known
def code_positions(coder, n, m, points, visit):
    encoding = points is not None
    done = set()     # Points coded so far
    absent = set()   # Pixels known not to be in the skeleton
    remaining = sorted(points) if encoding else None

    def candidates(p, heading):
        found = []
        for turn in TURNS:
            step = (heading + turn) % 8
            q = (p[0] + STEPS[step][0], p[1] + STEPS[step][1])
            if 0 <= q[0] < n and 0 <= q[1] < m and q not in done and q not in absent:
                found.append((turn, step, q))
        return found

    # Encoder's choice of the next branch: the neighbour with fewest ways on, then the straightest.
    # This follows chains without leaving single pixels behind
    def choose(options):
        def ways_on(q):
            return sum((q[0] + a, q[1] + b) in points and (q[0] + a, q[1] + b) not in done for a, b in STEPS)
        present = [(ways_on(q), i) for i, (_, _, q) in enumerate(options) if q in points]
        return min(present)[1] if present else None

    row = 0
    cursor = 0
    while True:
        # Start of the next connected piece: its first point in reading order
        if encoding:
            while cursor < len(remaining) and remaining[cursor] in done:
                cursor += 1
            start = remaining[cursor] if cursor < len(remaining) else None
        if not coder.bit('piece', start is not None if encoding else None):
            return
        row += code_unsigned(coder, 'row', start[0] - row if encoding else None)
        p = (row, coder.uniform(m, start[1] if encoding else None))
        done.add(p)
        visit(p, None, True)

        # Each entry is a point, whether it starts a piece, the heading, the last turn and whether it was visited before
        stack = [[p, True, 0, None, False]]
        while stack:
            p, first, heading, last_turn, visited = stack[-1]
            options = candidates(p, heading)
            chosen = choose(options) if encoding else None
            state = 'back' if visited else 'start' if first else 'on'
            if not options or not coder.bit(('more', state, min(len(options), 4)),
                                            chosen is not None if encoding else None):
                # Nothing else leaves this point, so its other neighbours are not in the skeleton
                absent.update(q for _, _, q in options)
                stack.pop()
                continue
            # Go through the options, straightest first, until the right one. The last one needs no bit
            i = 0
            turn_context = last_turn if last_turn in (0, 1, 7) else 'other'
            while i < len(options) - 1:
                context = ('turn', state, options[i][0], turn_context if state == 'on' else None)
                if coder.bit(context, i == chosen if encoding else None):
                    break
                i += 1
            turn, step, q = options[i]
            stack[-1][4] = True
            done.add(q)
            visit(q, p, visited)
            stack.append([q, False, step, turn, False])


# Function to code the positions and split them into branches: lists of points, starting with the
# junction the branch leaves from (or None for the first branch of a piece)
def code_branches(coder, n, m, points=None):
    branches = []

    def visit(p, parent, new_branch):
        if new_branch:
            branches.append([parent])
        branches[-1].append(p)
    code_positions(coder, n, m, points, visit)
    return branches


# Function to code every D2 exactly. D2s is {point: D2} when encoding. Returns the decoded {point: D2}
def code_exact(coder, branches, D2s=None):
    limit = code_unsigned(coder, 'limit', max(D2s.values(), default=0) if D2s is not None else None)
    levels = possible_D2(limit)
    index = {v: i for i, v in enumerate(levels)}
    done = {}
    for branch in branches:
        before, parent = None, branch[0]
        for p in branch[1:]:
            if parent is None:
                predicted = 0
            elif before is None:
                predicted = done[parent]
            else:
                # Continue the last change
                d = 2 * levels[done[parent]] ** 0.5 - levels[done[before]] ** 0.5
                predicted = min(bisect_left(levels, round(max(d, 0) ** 2)), len(levels) - 1)
            name = 'first radius' if parent is None else 'radius'
            done[p] = predicted + code_signed(coder, name, index[D2s[p]] - predicted if D2s is not None else None)
            before, parent = parent, p
    return {p: levels[i] for p, i in done.items()}


# Function to code every radius rounded to a multiple of 2 * radius_error
def code_round(coder, branches, radius_error, D2s=None):
    step = 2 * radius_error
    done = {}
    for branch in branches:
        parent, change = branch[0], 0
        for p in branch[1:]:
            target = floor(sqrt(D2s[p]) / step + 0.5) if D2s is not None else None
            if parent is None:
                done[p] = code_unsigned(coder, 'first radius', target)
            else:
                name = ('radius', max(-1, min(1, change)))
                change = code_signed(coder, name, target - done[parent] if D2s is not None else None)
                done[p] = done[parent] + change
            parent = p
    return {p: to_D2(k * step) for p, k in done.items()}


# Function to code the radii along each branch as straight pieces. The ends of the pieces are
# multiples of radius_error, and each piece starts where the previous one (or the junction) ends
def code_lines(coder, branches, radius_error, D2s=None):
    done = {}  # Radius of each point
    for branch in branches:
        parent, points = branch[0], branch[1:]
        # Position of each point along the branch
        along = [0.0]
        for a, b in zip(points, points[1:]):
            along.append(along[-1] + (sqrt(2) if a[0] != b[0] and a[1] != b[1] else 1.0))
        true = [sqrt(D2s[p]) for p in points] if D2s is not None else None
        if parent is None:
            value = code_unsigned(coder, 'first radius', floor(true[0] / radius_error + 0.5) if true else None)
            done[points[0]] = value * radius_error
            origin, radius, i = 0.0, value * radius_error, 1
        else:
            step = sqrt(2) if parent[0] != points[0][0] and parent[1] != points[0][1] else 1.0
            origin, radius, i = -step, done[parent], 0
        while i < len(points):
            left = len(points) - i
            count, end = longest_piece(true, along, i, origin, radius, radius_error) if true else (None, None)
            if left > 1 and not coder.bit(('to the end', min(left.bit_length(), 6)), count == left if true else None):
                count = 1 + code_unsigned(coder, 'length', count - 1 if true else None)
            else:
                count = left
            # The start may be in between multiples when it is a junction inside a piece
            start = floor(radius / radius_error + 0.5)
            end = start + code_signed(coder, 'radius', end - start if true else None)
            last = i + count - 1
            slope = (end * radius_error - radius) / (along[last] - origin)
            for k in range(i, last + 1):
                done[points[k]] = radius + slope * (along[k] - origin)
            origin, radius, i = along[last], end * radius_error, last + 1
    return {p: to_D2(v) for p, v in done.items()}


# Function to find the longest piece from (origin, radius) that is within radius_error of the true radii
# from point i on. Returns its number of points and its end, as a multiple of radius_error
def longest_piece(true, along, i, origin, radius, radius_error):
    low, high = float('-inf'), float('inf')  # Slopes that are fine for all points so far
    best = None
    for k in range(i, len(true)):
        length = along[k] - origin
        low = max(low, (true[k] - radius_error - radius) / length)
        high = min(high, (true[k] + radius_error - radius) / length)
        if low > high + 1e-12:
            break
        # Multiple of radius_error closest to the true radius among those reachable
        first = max(0, ceil((radius + low * length) / radius_error - 1e-9))
        last = floor((radius + high * length) / radius_error + 1e-9)
        if first <= last:
            best = k - i + 1, max(first, min(last, floor(true[k] / radius_error + 0.5)))
    return best


# Function to turn a radius into a squared radius. Every point covers at least its own pixel
def to_D2(radius):
    return max(1, floor(radius * radius + 0.5))


# Functions to write and read a non-negative integer with 7 bits per byte
def write_varint(value):
    out = bytearray()
    while value >= 128:
        out.append(value % 128 + 128)
        value //= 128
    out.append(value)
    return bytes(out)


def read_varint(data, position):
    value = shift = 0
    while True:
        byte = data[position]
        position += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, position


# Function to encode the medial axis of an n x m image with several radius settings, given as (mode, radius_error)
# Returns for each setting the bytes and the D2 list the decoder will get, in the order of the input points
def encode_mat_options(n, m, x_list, y_list, D2_list, settings):
    points = {}
    keys = []
    for x, y, D2 in zip(x_list, y_list, D2_list, strict=True):
        x, y, D2 = int(x), int(y), int(D2)
        if not (0 <= x < n and 0 <= y < m):
            raise ValueError(f"Point ({x}, {y}) is outside the {n} x {m} image")
        if points.setdefault((x, y), D2) != D2:
            raise ValueError(f"Point ({x}, {y}) has two different radii")
        keys.append((x, y))
    limit = max(points.values(), default=0)
    if min(points.values(), default=0) < 0 or limit > n * n + m * m:
        raise ValueError("D2 is not a squared distance inside the image")
    if not set(points.values()) <= set(possible_D2(limit)):
        raise ValueError("D2 must be a sum of two squares, as produced by integer_transforms")
    positions = Encoder()
    branches = code_branches(positions, n, m, points)
    results = []
    for mode, radius_error in settings:
        units = round(radius_error * ERROR_UNITS)
        if mode not in MODES or units != radius_error * ERROR_UNITS or (units <= 0) != (mode == 'exact') or units < 0:
            raise ValueError(f"Bad radius setting: {mode}, {radius_error}")
        coder = deepcopy(positions)
        decoded = code_radii(coder, branches, mode, radius_error, points)
        header = bytes([VERSION, MODES.index(mode)]) + write_varint(n) + write_varint(m)
        if mode != 'exact':
            header += write_varint(units)
        results.append((header + coder.finish(), [decoded[p] for p in keys]))
    return results


# Function to code the radii in the given mode. D2s is {point: D2} when encoding, None when decoding
def code_radii(coder, branches, mode, radius_error, D2s=None):
    if mode == 'exact':
        return code_exact(coder, branches, D2s)
    return (code_round if mode == 'round' else code_lines)(coder, branches, radius_error, D2s)


# Function to encode the medial axis of an n x m image into bytes
def encode_mat(n, m, x_list, y_list, D2_list, mode='exact', radius_error=0):
    return encode_mat_options(n, m, x_list, y_list, D2_list, [(mode, radius_error)])[0][0]


# Function to decode the bytes from encode_mat. Points are returned in reading order
def decode_mat(data):
    if len(data) < 2 or data[0] != VERSION or data[1] >= len(MODES):
        raise ValueError("Not a medial axis stream of a known version")
    mode = MODES[data[1]]
    n, position = read_varint(data, 2)
    m, position = read_varint(data, position)
    units = 0
    if mode != 'exact':
        units, position = read_varint(data, position)
    coder = Decoder(data[position:])
    points = sorted(code_radii(coder, code_branches(coder, n, m), mode, units / ERROR_UNITS).items())
    return n, m, [p[0] for p, _ in points], [p[1] for p, _ in points], [D2 for _, D2 in points]


# Function to get the rate R: the number of bits needed for a medial axis
def mat_bits(n, m, x_list, y_list, D2_list, mode='exact', radius_error=0):
    return 8 * len(encode_mat(n, m, x_list, y_list, D2_list, mode, radius_error))
