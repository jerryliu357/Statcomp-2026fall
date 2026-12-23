"""灰度多米诺的量化、精确分配、三种局部移动与排布检查。"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
IMAGES = {'fudan': 'fudan.jpg', 'einstein': 'einstein.jpg', 'Pikachu': 'Pikachu.png'}
H, W = 40, 44
K = 16


def inputs(name):
    target = quantile_quantize(load_image(ROOT / 'figures' / IMAGES[name]))
    return generate_dominoes(K), build_horizontal_slots(H, W), target


def load_image(path):
    img = Image.open(path).convert('L')
    img = img.resize((W, H), Image.LANCZOS)
    return np.array(img, dtype=np.float64)


def quantile_quantize(img_raw):
    """精确分位数匹配: 每个灰度级 0~9 恰好有 176 个像素"""
    jittered = img_raw + np.random.RandomState(0).uniform(0, 1e-3, img_raw.shape)
    pixels = jittered.ravel()
    n = len(pixels)
    sorted_idx = np.argsort(pixels)
    result = np.zeros(n, dtype=int)
    per_level = n // 10
    for level in range(10):
        start = level * per_level
        end = (level + 1) * per_level if level < 9 else n
        result[sorted_idx[start:end]] = level
    return result.reshape(img_raw.shape)


def generate_dominoes(k=16):
    dominoes = []
    for i in range(10):
        for j in range(i, 10):
            dominoes.extend([(i, j)] * k)
    return dominoes


def build_horizontal_slots(H, W):
    slots = []
    for r in range(H):
        for c in range(0, W, 2):
            slots.append((r, c, r, c + 1))
    return slots


def slot_mse(slot, domino, G, orientation):
    r1, c1, r2, c2 = slot
    d0, d1 = domino
    t1, t2 = int(G[r1, c1]), int(G[r2, c2])
    if orientation == 0:
        return (d0 - t1) ** 2 + (d1 - t2) ** 2
    else:
        return (d1 - t1) ** 2 + (d0 - t2) ** 2


def best_orientation(slot, domino, G):
    r1, c1, r2, c2 = slot
    d0, d1 = domino
    t1, t2 = int(G[r1, c1]), int(G[r2, c2])
    cost0 = (d0 - t1) ** 2 + (d1 - t2) ** 2
    cost1 = (d1 - t1) ** 2 + (d0 - t2) ** 2
    return (cost0, 0) if cost0 <= cost1 else (cost1, 1)


def build_cost_matrix(dominoes, slots, G):
    n = len(dominoes)
    cost = np.zeros((n, n))
    for i, d in enumerate(dominoes):
        for j, s in enumerate(slots):
            cost[i, j], _ = best_orientation(s, d, G)
    return cost


def compute_total_mse(assignment, orientation, tiles, dominoes, G):
    total_cells = G.size
    total_err = 0.0
    for si, (r1, c1, r2, c2) in enumerate(tiles):
        di = int(assignment[si])
        d0, d1 = dominoes[di]
        t1, t2 = int(G[r1, c1]), int(G[r2, c2])
        if orientation[si] == 0:
            total_err += (d0 - t1) ** 2 + (d1 - t2) ** 2
        else:
            total_err += (d1 - t1) ** 2 + (d0 - t2) ** 2
    return total_err / total_cells


def render_dominoes(assignment, orientation, tiles, dominoes, G):
    H_g, W_g = G.shape
    rendered = np.zeros((H_g, W_g), dtype=float)
    for si, (r1, c1, r2, c2) in enumerate(tiles):
        di = int(assignment[si])
        d0, d1 = dominoes[di]
        if orientation[si] == 0:
            rendered[r1, c1] = d0
            rendered[r2, c2] = d1
        else:
            rendered[r1, c1] = d1
            rendered[r2, c2] = d0
    return rendered



def hungarian_baseline(dominoes, slots, G):
    cost = build_cost_matrix(dominoes, slots, G)
    row_ind, col_ind = linear_sum_assignment(cost)

    n_slots = len(slots)
    assignment = np.zeros(n_slots, dtype=int)
    orientation = np.zeros(n_slots, dtype=int)

    for di, si in zip(row_ind, col_ind):
        assignment[si] = di
        _, orientation[si] = best_orientation(slots[si], dominoes[di], G)

    total_cost = cost[row_ind, col_ind].sum()
    return assignment, orientation, total_cost


class State:
    def __init__(self, dominoes, slots, target, assignment, orientation):
        self.dominoes = dominoes
        self.target = target
        self.assignment = assignment.copy()
        self.orientation = orientation.copy()
        self.tiles = list(map(tuple, slots))
        self.tile_map = {}
        for i, tile in enumerate(self.tiles):
            self.map_tile(i, tile)
        self.current_mse = compute_total_mse(
            self.assignment, self.orientation, self.tiles, dominoes, target)
        self.best_mse = self.current_mse
        self.best_assignment = self.assignment.copy()
        self.best_orientation = self.orientation.copy()
        self.best_tiles = self.tiles[:]

    def map_tile(self, index, tile):
        r1, c1, r2, c2 = tile
        self.tile_map[r1, c1] = index
        self.tile_map[r2, c2] = index

    def remember_best(self):
        if self.current_mse < self.best_mse:
            self.best_mse = self.current_mse
            self.best_assignment = self.assignment.copy()
            self.best_orientation = self.orientation.copy()
            self.best_tiles = self.tiles[:]
            return True
        return False


@dataclass
class Move:
    kind: str
    affected: tuple
    delta: float
    payload: tuple


def retile_move(state, r, c):
    """Both horizontal->vertical and vertical->horizontal use the actual slots."""
    tm = state.tile_map
    t00, t01 = tm.get((r, c)), tm.get((r, c+1))
    t10, t11 = tm.get((r+1, c)), tm.get((r+1, c+1))
    if None in (t00, t01, t10, t11):
        return None
    if t00 == t01 and t10 == t11 and t00 != t10:
        i, j = t00, t10
        ns1, ns2 = (r, c, r+1, c), (r, c+1, r+1, c+1)
    elif t00 == t10 and t01 == t11 and t00 != t01:
        i, j = t00, t01
        ns1, ns2 = (r, c, r, c+1), (r+1, c, r+1, c+1)
    else:
        return None
    di, dj = int(state.assignment[i]), int(state.assignment[j])
    oi, oj = int(state.orientation[i]), int(state.orientation[j])
    ds, target = state.dominoes, state.target
    old = (slot_mse(state.tiles[i], ds[di], target, oi) +
           slot_mse(state.tiles[j], ds[dj], target, oj))
    best, perm, o1, o2 = float('inf'), (di, dj), oi, oj
    for pair in ((di, dj), (dj, di)):
        for ni in (0, 1):
            for nj in (0, 1):
                cost = slot_mse(ns1, ds[pair[0]], target, ni) + slot_mse(ns2, ds[pair[1]], target, nj)
                if cost < best:
                    best, perm, o1, o2 = cost, pair, ni, nj
    return Move('retile', (i, j), (best-old)/target.size, (ns1, ns2, perm, o1, o2))


def propose_move(state, rng, hybrid=False, op=None, i=None):
    """LS 指定操作种类与翻转位置，其余算法按各自概率抽样。"""
    if op is None and hybrid:
        u = rng.random()
        op = 2 if u < .60 else (1 if u < .85 else 0)
    elif op is None:
        # 0 = Flip, 1 = Swap, 2 = Re-tile
        op = rng.randint(3)
    n = len(state.tiles)
    ds, target = state.dominoes, state.target
    if op == 0:
        i = rng.randint(n) if i is None else i
        di, oi = int(state.assignment[i]), int(state.orientation[i])
        old = slot_mse(state.tiles[i], ds[di], target, oi)
        new = slot_mse(state.tiles[i], ds[di], target, 1-oi)
        return Move('flip', (i,), (new-old)/target.size, (1-oi,))
    if op == 1:
        i, j = rng.choice(n, 2, replace=False)
        di, dj = int(state.assignment[i]), int(state.assignment[j])
        oi, oj = int(state.orientation[i]), int(state.orientation[j])
        old = (slot_mse(state.tiles[i], ds[di], target, oi) +
               slot_mse(state.tiles[j], ds[dj], target, oj))
        best, bi, bj = float('inf'), oi, oj
        for ni in (0, 1):
            for nj in (0, 1):
                cost = (slot_mse(state.tiles[i], ds[dj], target, ni) +
                        slot_mse(state.tiles[j], ds[di], target, nj))
                if cost < best:
                    best, bi, bj = cost, ni, nj
        return Move('swap', (i, j), (best-old)/target.size, (bi, bj))
    r = rng.randint(target.shape[0]-1)
    c = rng.randint(target.shape[1]-1)
    return retile_move(state, r, c)


def apply_move(state, move):
    a, o = state.assignment, state.orientation
    if move.kind == 'flip':
        o[move.affected[0]] = move.payload[0]
    elif move.kind == 'swap':
        i, j = move.affected
        a[i], a[j] = a[j], a[i]
        o[i], o[j] = move.payload
    else:
        i, j = move.affected
        ns1, ns2, perm, ni, nj = move.payload
        state.tiles[i], state.tiles[j] = ns1, ns2
        state.map_tile(i, ns1)
        state.map_tile(j, ns2)
        a[i], a[j] = perm
        o[i], o[j] = ni, nj
    state.current_mse += move.delta


def validate_solution(assignment, orientation, tiles, dominoes, target, expected_mse=None):
    n = len(dominoes)
    if len(tiles) != n or not np.array_equal(np.sort(assignment), np.arange(n)):
        raise AssertionError('Each physical domino must be assigned exactly once.')
    if np.asarray(orientation).shape != (n,) or not np.isin(orientation, (0, 1)).all():
        raise AssertionError('Invalid orientations.')
    coverage = np.zeros(target.shape, dtype=int)
    for r1, c1, r2, c2 in tiles:
        if abs(r1-r2)+abs(c1-c2) != 1:
            raise AssertionError('A domino must cover two adjacent cells.')
        for r, c in ((r1, c1), (r2, c2)):
            if not (0 <= r < target.shape[0] and 0 <= c < target.shape[1]):
                raise AssertionError('Tile outside target.')
            coverage[r, c] += 1
    if not np.all(coverage == 1):
        raise AssertionError('Tiling has an overlap or a hole.')
    mse = compute_total_mse(assignment, orientation, tiles, dominoes, target)
    if expected_mse is not None and not math.isclose(mse, expected_mse, rel_tol=0, abs_tol=1e-8):
        raise AssertionError(f'MSE mismatch: recomputed={mse}, incremental={expected_mse}')
    return mse


def initialize(dominoes, slots, target, seed):
    rng = np.random.RandomState(seed)
    return State(dominoes, slots, target, rng.permutation(len(slots)), rng.randint(2, size=len(slots)))


DOT_POS = {
    0: [],
    1: [(0.5, 0.5)],
    2: [(0.25, 0.25), (0.75, 0.75)],
    3: [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)],
    4: [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)],
    5: [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)],
    6: [(0.25, 0.2), (0.75, 0.2), (0.25, 0.5), (0.75, 0.5), (0.25, 0.8), (0.75, 0.8)],
    7: [(0.25, 0.2), (0.75, 0.2), (0.25, 0.5), (0.75, 0.5),
        (0.25, 0.8), (0.75, 0.8), (0.5, 0.5)],
    8: [(0.25, 0.15), (0.75, 0.15), (0.25, 0.5), (0.75, 0.5),
        (0.25, 0.85), (0.75, 0.85), (0.5, 0.15), (0.5, 0.85)],
    9: [(0.25, 0.15), (0.75, 0.15), (0.25, 0.5), (0.75, 0.5),
        (0.25, 0.85), (0.75, 0.85), (0.5, 0.15), (0.5, 0.85), (0.5, 0.5)],
}


def render_art(assignment, orientation, tiles, dominoes, target, cell=28):
    """用实际点数绘制整张牌、外框和中线。"""
    grid = render_dominoes(assignment, orientation, tiles, dominoes, target)
    image = Image.new('RGB', (grid.shape[1]*cell, grid.shape[0]*cell), (28, 28, 28))
    draw = ImageDraw.Draw(image)
    radius = max(cell//7, 1)
    for (row, col), digit in np.ndenumerate(grid):
        for dx, dy in DOT_POS[int(digit)]:
            x, y = int((col+dx)*cell), int((row+dy)*cell)
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(235, 235, 235))
    for r, c, rr, cc in tiles:
        x, y, u, v = c*cell, r*cell, (cc+1)*cell-1, (rr+1)*cell-1
        draw.rectangle((x, y, u, v), outline=(70, 70, 70), width=2)
        divider = (x+cell, y+3, x+cell, v-3) if r == rr else (x+3, y+cell, u-3, y+cell)
        draw.line(divider, fill=(100, 100, 100))
    return image
