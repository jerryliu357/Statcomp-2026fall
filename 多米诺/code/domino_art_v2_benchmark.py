"""
Domino Art v2 — 5 种算法基准对比
Baseline(Hungarian) / LS / SA / TS / GA
统一 40×44 网格（k=16），分位数量化（1e-3 抖动），输出到 results/v2/
SA 和 Baseline 实现与 v1 完全一致。
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import os, time, random, csv

# ==================== Config ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
RESULTS_DIR = os.path.join(BASE_DIR, 'results', 'v2')
os.makedirs(RESULTS_DIR, exist_ok=True)

H, W = 40, 44
K = 16
N_PER_DIGIT = 11 * K  # 176
SA_ITERATIONS = 2000000  # v1 的 SA 步数


# ==================== 1. 共享工具（与 v1 一致） ====================

def load_image(path):
    img = Image.open(path).convert('L')
    img = img.resize((W, H), Image.LANCZOS)
    return np.array(img, dtype=np.float64)


def quantile_quantize(img_raw):
    """精确分位数匹配: 每个灰度级 0~9 恰好有 N_PER_DIGIT 个像素"""
    # 与 v1 一致: 1e-3 抖动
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


# ==================== 2. Baseline（与 v1 完全一致） ====================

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


# ==================== 3. SA（与 v1 sa_optimize 完全一致） ====================

def sa_optimize(dominoes, slots, G, init_assignment, init_orientation,
                n_iters=2000000, init_temp=500.0, seed=None):
    """与 v1 sa_optimize 完全一致"""
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    assignment = init_assignment.copy()
    orientation = init_orientation.copy()
    tiles = list(slots)
    n_slots = len(tiles)
    total_cells = G.size

    tile_map = {}
    for ti, (r1, c1, r2, c2) in enumerate(tiles):
        tile_map[(r1, c1)] = ti
        tile_map[(r2, c2)] = ti

    current_mse = compute_total_mse(assignment, orientation, tiles, dominoes, G)
    best_mse = current_mse
    best_a = assignment.copy()
    best_o = orientation.copy()
    best_tiles = tiles[:]
    mse_history = [current_mse]

    T = init_temp
    T_min = 0.01
    # 固定降温曲线：100万步时到达 T_min
    cooling = (T_min / T) ** (1.0 / 1000000)

    for step in range(n_iters):
        op = np.random.randint(3)

        # ===== Flip =====
        if op == 0:
            i = np.random.randint(n_slots)
            di = int(assignment[i])
            old_sum = slot_mse(tiles[i], dominoes[di], G, orientation[i])
            new_sum = slot_mse(tiles[i], dominoes[di], G, 1 - orientation[i])
            delta = (new_sum - old_sum) / total_cells

            if delta < 0 or np.random.random() < np.exp(-delta / max(T, 1e-12)):
                orientation[i] = 1 - orientation[i]
                current_mse += delta

        # ===== Swap =====
        elif op == 1:
            i, j = np.random.choice(n_slots, 2, replace=False)
            di, dj = int(assignment[i]), int(assignment[j])
            oi, oj = int(orientation[i]), int(orientation[j])

            old_sum = (slot_mse(tiles[i], dominoes[di], G, oi) +
                       slot_mse(tiles[j], dominoes[dj], G, oj))

            best_new_sum = float('inf')
            best_ni, best_nj = oi, oj
            for ni in [0, 1]:
                for nj in [0, 1]:
                    s = (slot_mse(tiles[i], dominoes[dj], G, ni) +
                         slot_mse(tiles[j], dominoes[di], G, nj))
                    if s < best_new_sum:
                        best_new_sum = s
                        best_ni, best_nj = ni, nj

            delta = (best_new_sum - old_sum) / total_cells

            if delta < 0 or np.random.random() < np.exp(-delta / max(T, 1e-12)):
                assignment[i], assignment[j] = assignment[j], assignment[i]
                orientation[i], orientation[j] = best_ni, best_nj
                current_mse += delta

        # ===== Re-tile =====
        else:
            r = np.random.randint(H - 1)
            c = np.random.randint(W - 1)

            t00 = tile_map.get((r, c))
            t01 = tile_map.get((r, c + 1))
            t10 = tile_map.get((r + 1, c))
            t11 = tile_map.get((r + 1, c + 1))

            if t00 is None or t01 is None or t10 is None or t11 is None:
                mse_history.append(current_mse)
                T *= cooling
                continue

            if t00 == t01 and t10 == t11 and t00 != t10:
                ti_a, ti_b = t00, t10
                old_s1 = tiles[ti_a]
                old_s2 = tiles[ti_b]
                new_s1 = (r, c, r + 1, c)
                new_s2 = (r, c + 1, r + 1, c + 1)

                di1, di2 = int(assignment[ti_a]), int(assignment[ti_b])
                oi1, oi2 = int(orientation[ti_a]), int(orientation[ti_b])

                old_sum = (slot_mse(old_s1, dominoes[di1], G, oi1) +
                           slot_mse(old_s2, dominoes[di2], G, oi2))

                best_new_sum = float('inf')
                best_perm = (di1, di2)
                best_o1, best_o2 = oi1, oi2
                for perm in [(di1, di2), (di2, di1)]:
                    for o1 in [0, 1]:
                        for o2 in [0, 1]:
                            s = (slot_mse(new_s1, dominoes[perm[0]], G, o1) +
                                 slot_mse(new_s2, dominoes[perm[1]], G, o2))
                            if s < best_new_sum:
                                best_new_sum = s
                                best_perm = perm
                                best_o1, best_o2 = o1, o2

                delta = (best_new_sum - old_sum) / total_cells

                if delta < 0 or np.random.random() < np.exp(-delta / max(T, 1e-12)):
                    tiles[ti_a] = new_s1
                    tiles[ti_b] = new_s2
                    tile_map[(r, c)] = ti_a
                    tile_map[(r + 1, c)] = ti_a
                    tile_map[(r, c + 1)] = ti_b
                    tile_map[(r + 1, c + 1)] = ti_b
                    assignment[ti_a] = best_perm[0]
                    assignment[ti_b] = best_perm[1]
                    orientation[ti_a] = best_o1
                    orientation[ti_b] = best_o2
                    current_mse += delta

            elif t00 == t10 and t01 == t11 and t00 != t01:
                ti_a, ti_b = t00, t01
                old_s1 = tiles[ti_a]
                old_s2 = tiles[ti_b]
                new_s1 = (r, c, r, c + 1)
                new_s2 = (r + 1, c, r + 1, c + 1)

                di1, di2 = int(assignment[ti_a]), int(assignment[ti_b])
                oi1, oi2 = int(orientation[ti_a]), int(orientation[ti_b])

                old_sum = (slot_mse(old_s1, dominoes[di1], G, oi1) +
                           slot_mse(old_s2, dominoes[di2], G, oi2))

                best_new_sum = float('inf')
                best_perm = (di1, di2)
                best_o1, best_o2 = oi1, oi2
                for perm in [(di1, di2), (di2, di1)]:
                    for o1 in [0, 1]:
                        for o2 in [0, 1]:
                            s = (slot_mse(new_s1, dominoes[perm[0]], G, o1) +
                                 slot_mse(new_s2, dominoes[perm[1]], G, o2))
                            if s < best_new_sum:
                                best_new_sum = s
                                best_perm = perm
                                best_o1, best_o2 = o1, o2

                delta = (best_new_sum - old_sum) / total_cells

                if delta < 0 or np.random.random() < np.exp(-delta / max(T, 1e-12)):
                    tiles[ti_a] = new_s1
                    tiles[ti_b] = new_s2
                    tile_map[(r, c)] = ti_a
                    tile_map[(r, c + 1)] = ti_a
                    tile_map[(r + 1, c)] = ti_b
                    tile_map[(r + 1, c + 1)] = ti_b
                    assignment[ti_a] = best_perm[0]
                    assignment[ti_b] = best_perm[1]
                    orientation[ti_a] = best_o1
                    orientation[ti_b] = best_o2
                    current_mse += delta

        if current_mse < best_mse:
            best_mse = current_mse
            best_a = assignment.copy()
            best_o = orientation.copy()
            best_tiles = tiles[:]

        T *= cooling
        mse_history.append(current_mse)

        if (step + 1) % 100000 == 0:
            print(f"  SA step {step+1}/{n_iters}, MSE={current_mse:.4f}, "
                  f"best={best_mse:.4f}, T={T:.4f}")

    return best_a, best_o, best_tiles, best_mse, mse_history


# ==================== 4. Local Search ====================

def run_local_search(dominoes, slots, G, n_restarts=5, steps_per_restart=200000, sample_interval=10000):
    rng = np.random.RandomState(7)
    n_slots = len(slots)
    total_cells = G.size
    best_overall = None
    all_history_mse = []
    all_history_pct = []
    total_steps = n_restarts * steps_per_restart

    for restart in range(n_restarts):
        assignment = rng.permutation(n_slots)
        orientation = rng.randint(2, size=n_slots)
        tiles = list(slots)
        tile_map = {}
        for ti, (r1, c1, r2, c2) in enumerate(tiles):
            tile_map[(r1, c1)] = ti
            tile_map[(r2, c2)] = ti

        current_mse = compute_total_mse(assignment, orientation, tiles, dominoes, G)
        best_mse = current_mse
        best_a = assignment.copy()
        best_o = orientation.copy()
        best_t = tiles[:]

        # 记录初始状态
        global_step = restart * steps_per_restart
        all_history_pct.append(global_step / total_steps * 100)
        all_history_mse.append(best_mse)

        improved = True
        step = 0
        last_sample = 0
        while improved and step < steps_per_restart:
            improved = False
            # Flip
            for i in range(n_slots):
                old_cost = slot_mse(tiles[i], dominoes[int(assignment[i])], G, int(orientation[i]))
                new_cost = slot_mse(tiles[i], dominoes[int(assignment[i])], G, 1 - int(orientation[i]))
                delta = (new_cost - old_cost) / total_cells
                if delta < -1e-10:
                    orientation[i] = 1 - orientation[i]
                    current_mse += delta
                    improved = True
                    step += 1

            # Swap
            for _ in range(n_slots):
                i, j = rng.choice(n_slots, 2, replace=False)
                di, dj = int(assignment[i]), int(assignment[j])
                oi, oj = int(orientation[i]), int(orientation[j])
                old_sum = slot_mse(tiles[i], dominoes[di], G, oi) + slot_mse(tiles[j], dominoes[dj], G, oj)
                best_new = float('inf')
                best_ni, best_nj = oi, oj
                for ni in [0, 1]:
                    for nj in [0, 1]:
                        s = slot_mse(tiles[i], dominoes[dj], G, ni) + slot_mse(tiles[j], dominoes[di], G, nj)
                        if s < best_new:
                            best_new = s
                            best_ni, best_nj = ni, nj
                delta = (best_new - old_sum) / total_cells
                if delta < -1e-10:
                    assignment[i], assignment[j] = assignment[j], assignment[i]
                    orientation[i], orientation[j] = best_ni, best_nj
                    current_mse += delta
                    improved = True
                    step += 1

            # Re-tile
            for _ in range(n_slots):
                r = rng.randint(H - 1)
                c = rng.randint(W - 1)
                t00 = tile_map.get((r, c)); t01 = tile_map.get((r, c + 1))
                t10 = tile_map.get((r + 1, c)); t11 = tile_map.get((r + 1, c + 1))
                if t00 is None or t01 is None or t10 is None or t11 is None:
                    continue
                did_retile = False
                if t00 == t01 and t10 == t11 and t00 != t10:
                    ti_a, ti_b = t00, t10
                    ns1, ns2 = (r, c, r + 1, c), (r, c + 1, r + 1, c + 1)
                    d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                    o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                    old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                    bns = float('inf'); bp = (d1, d2); bo1, bo2 = o1, o2
                    for perm in [(d1, d2), (d2, d1)]:
                        for oo1 in [0, 1]:
                            for oo2 in [0, 1]:
                                s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                if s < bns: bns = s; bp = perm; bo1, bo2 = oo1, oo2
                    delta = (bns - old_s) / total_cells
                    if delta < -1e-10:
                        tiles[ti_a] = ns1; tiles[ti_b] = ns2
                        tile_map[(r,c)] = ti_a; tile_map[(r+1,c)] = ti_a
                        tile_map[(r,c+1)] = ti_b; tile_map[(r+1,c+1)] = ti_b
                        assignment[ti_a] = bp[0]; assignment[ti_b] = bp[1]
                        orientation[ti_a] = bo1; orientation[ti_b] = bo2
                        current_mse += delta; improved = True; step += 1
                        did_retile = True
                elif t00 == t10 and t01 == t11 and t00 != t01:
                    ti_a, ti_b = t00, t01
                    ns1, ns2 = (r, c, r, c + 1), (r + 1, c, r + 1, c + 1)
                    d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                    o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                    old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                    bns = float('inf'); bp = (d1, d2); bo1, bo2 = o1, o2
                    for perm in [(d1, d2), (d2, d1)]:
                        for oo1 in [0, 1]:
                            for oo2 in [0, 1]:
                                s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                if s < bns: bns = s; bp = perm; bo1, bo2 = oo1, oo2
                    delta = (bns - old_s) / total_cells
                    if delta < -1e-10:
                        tiles[ti_a] = ns1; tiles[ti_b] = ns2
                        tile_map[(r,c)] = ti_a; tile_map[(r,c+1)] = ti_a
                        tile_map[(r+1,c)] = ti_b; tile_map[(r+1,c+1)] = ti_b
                        assignment[ti_a] = bp[0]; assignment[ti_b] = bp[1]
                        orientation[ti_a] = bo1; orientation[ti_b] = bo2
                        current_mse += delta; improved = True; step += 1
                        did_retile = True
                if did_retile:
                    break

            if current_mse < best_mse:
                best_mse = current_mse
                best_a = assignment.copy()
                best_o = orientation.copy()
                best_t = tiles[:]

            # 按间隔采样
            if step - last_sample >= sample_interval:
                gs = restart * steps_per_restart + step
                all_history_pct.append(gs / total_steps * 100)
                all_history_mse.append(best_mse)
                last_sample = step

        # restart 结束采样
        gs = restart * steps_per_restart + step
        all_history_pct.append(gs / total_steps * 100)
        all_history_mse.append(best_mse)

        print(f"  LS restart {restart+1}/{n_restarts}, best MSE={best_mse:.4f}, steps={step}")

        if best_overall is None or best_mse < best_overall[3]:
            best_overall = (best_a, best_o, best_t, best_mse)

    return best_overall, all_history_pct, all_history_mse


# ==================== 5. Tabu Search ====================

def run_tabu_search(dominoes, slots, G, max_steps=500000, tenure=30, n_candidates=40, seed=99):
    rng = np.random.RandomState(seed)
    n_slots = len(slots)
    total_cells = G.size

    assignment = rng.permutation(n_slots)
    orientation = rng.randint(2, size=n_slots)
    tiles = list(slots)
    tile_map = {}
    for ti, (r1, c1, r2, c2) in enumerate(tiles):
        tile_map[(r1, c1)] = ti
        tile_map[(r2, c2)] = ti

    current_mse = compute_total_mse(assignment, orientation, tiles, dominoes, G)
    best_mse = current_mse
    best_a = assignment.copy()
    best_o = orientation.copy()
    best_t = tiles[:]
    mse_history = [current_mse]

    tabu_list = {}

    for step in range(max_steps):
        candidates = []
        for _ in range(n_candidates):
            op_type = rng.randint(3)
            if op_type == 0:
                i = rng.randint(n_slots)
                old_cost = slot_mse(tiles[i], dominoes[int(assignment[i])], G, int(orientation[i]))
                new_cost = slot_mse(tiles[i], dominoes[int(assignment[i])], G, 1 - int(orientation[i]))
                delta = (new_cost - old_cost) / total_cells
                candidates.append(('flip', (i,), delta))
            elif op_type == 1:
                i, j = rng.choice(n_slots, 2, replace=False)
                di, dj = int(assignment[i]), int(assignment[j])
                oi, oj = int(orientation[i]), int(orientation[j])
                old_sum = slot_mse(tiles[i], dominoes[di], G, oi) + slot_mse(tiles[j], dominoes[dj], G, oj)
                bn = float('inf')
                bni, bnj = oi, oj
                for ni in [0, 1]:
                    for nj in [0, 1]:
                        s = slot_mse(tiles[i], dominoes[dj], G, ni) + slot_mse(tiles[j], dominoes[di], G, nj)
                        if s < bn:
                            bn = s; bni, bnj = ni, nj
                delta = (bn - old_sum) / total_cells
                candidates.append(('swap', (i, j, bni, bnj), delta))
            else:
                r = rng.randint(H - 1)
                c = rng.randint(W - 1)
                t00 = tile_map.get((r, c)); t01 = tile_map.get((r, c + 1))
                t10 = tile_map.get((r + 1, c)); t11 = tile_map.get((r + 1, c + 1))
                if t00 is not None and t01 is not None and t10 is not None and t11 is not None:
                    if t00 == t01 and t10 == t11 and t00 != t10:
                        ti_a, ti_b = t00, t10
                        ns1, ns2 = (r, c, r + 1, c), (r, c + 1, r + 1, c + 1)
                        d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                        o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                        old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                        bns = float('inf'); bp = (d1, d2); bo1, bo2 = o1, o2
                        for perm in [(d1, d2), (d2, d1)]:
                            for oo1 in [0, 1]:
                                for oo2 in [0, 1]:
                                    s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                    if s < bns: bns = s; bp = perm; bo1, bo2 = oo1, oo2
                        candidates.append(('retile', (r, c, ti_a, ti_b, ns1, ns2, bp, bo1, bo2), (bns - old_s) / total_cells))
                    elif t00 == t10 and t01 == t11 and t00 != t01:
                        ti_a, ti_b = t00, t01
                        ns1, ns2 = (r, c, r, c + 1), (r + 1, c, r + 1, c + 1)
                        d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                        o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                        old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                        bns = float('inf'); bp = (d1, d2); bo1, bo2 = o1, o2
                        for perm in [(d1, d2), (d2, d1)]:
                            for oo1 in [0, 1]:
                                for oo2 in [0, 1]:
                                    s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                    if s < bns: bns = s; bp = perm; bo1, bo2 = oo1, oo2
                        candidates.append(('retile', (r, c, ti_a, ti_b, ns1, ns2, bp, bo1, bo2), (bns - old_s) / total_cells))

        if not candidates:
            mse_history.append(best_mse)
            continue

        best_cand = None
        for ct, ci, cd in candidates:
            is_tabu = False
            if ct == 'flip': is_tabu = ci[0] in tabu_list
            elif ct == 'swap': is_tabu = (ci[0] in tabu_list) or (ci[1] in tabu_list)
            elif ct == 'retile': is_tabu = (ci[2] in tabu_list) or (ci[3] in tabu_list)
            if is_tabu and current_mse + cd >= best_mse:
                continue
            if best_cand is None or cd < best_cand[2]:
                best_cand = (ct, ci, cd)

        if best_cand is None:
            mse_history.append(best_mse)
            continue

        ct, ci, cd = best_cand
        current_mse += cd
        if ct == 'flip':
            orientation[ci[0]] = 1 - orientation[ci[0]]
            tabu_list[ci[0]] = tenure
        elif ct == 'swap':
            assignment[ci[0]], assignment[ci[1]] = assignment[ci[1]], assignment[ci[0]]
            orientation[ci[0]], orientation[ci[1]] = ci[2], ci[3]
            tabu_list[ci[0]] = tenure; tabu_list[ci[1]] = tenure
        elif ct == 'retile':
            r, c, ti_a, ti_b, ns1, ns2, bp, bo1, bo2 = ci
            tiles[ti_a] = ns1; tiles[ti_b] = ns2
            tile_map[(r, c)] = ti_a; tile_map[(r + 1, c)] = ti_a
            tile_map[(r, c + 1)] = ti_b; tile_map[(r + 1, c + 1)] = ti_b
            assignment[ti_a] = bp[0]; assignment[ti_b] = bp[1]
            orientation[ti_a] = bo1; orientation[ti_b] = bo2
            tabu_list[ti_a] = tenure; tabu_list[ti_b] = tenure

        if current_mse < best_mse:
            best_mse = current_mse
            best_a = assignment.copy()
            best_o = orientation.copy()
            best_t = tiles[:]

        tabu_list = {k: v - 1 for k, v in tabu_list.items() if v > 1}
        mse_history.append(best_mse)

        if (step + 1) % 100000 == 0:
            print(f"  TS step {step+1}/{max_steps}, MSE={current_mse:.4f}, best={best_mse:.4f}")

    ts_pct = [i / max_steps * 100 for i in range(len(mse_history))]
    return best_a, best_o, best_t, best_mse, ts_pct, mse_history


# ==================== 6. Genetic Algorithm ====================

def run_ga(dominoes, slots, G, pop_size=100, n_generations=500, elite_frac=0.1,
           cx_rate=0.8, mut_rate=0.2, seed=42):
    rng = np.random.RandomState(seed)
    n_slots = len(slots)
    total_cells = G.size
    n_elite = max(1, int(pop_size * elite_frac))

    cost_cache = {}
    for i in range(n_slots):
        for j in range(n_slots):
            cost_cache[(i, j)] = best_orientation(slots[j], dominoes[i], G)

    def evaluate(perm):
        total_err = sum(cost_cache[(perm[j], j)][0] for j in range(n_slots))
        return total_err / total_cells

    def order_crossover(p1, p2):
        n = len(p1)
        start, end = sorted(rng.choice(n, 2, replace=False))
        child = [None] * n
        child[start:end + 1] = p1[start:end + 1]
        remaining = [x for x in p2 if x not in child[start:end + 1]]
        idx = 0
        for i in range(n):
            if child[i] is None:
                child[i] = remaining[idx]; idx += 1
        return np.array(child)

    def swap_mutation(perm):
        i, j = rng.choice(n_slots, 2, replace=False)
        perm[i], perm[j] = perm[j], perm[i]
        return perm

    population = [rng.permutation(n_slots) for _ in range(pop_size)]
    fitness = np.array([evaluate(ind) for ind in population])
    best_idx = np.argmin(fitness)
    best_perm = population[best_idx].copy()
    best_mse = fitness[best_idx]
    mse_history = [best_mse]

    for gen in range(n_generations):
        elite_indices = np.argsort(fitness)[:n_elite]
        new_population = [population[i].copy() for i in elite_indices]

        while len(new_population) < pop_size:
            p1 = population[rng.choice(pop_size)]
            p2 = population[rng.choice(pop_size)]
            child = order_crossover(p1, p2) if rng.random() < cx_rate else p1.copy()
            if rng.random() < mut_rate:
                child = swap_mutation(child)
            new_population.append(child)

        population = new_population
        fitness = np.array([evaluate(ind) for ind in population])
        gen_best = np.argmin(fitness)
        if fitness[gen_best] < best_mse:
            best_mse = fitness[gen_best]
            best_perm = population[gen_best].copy()
        mse_history.append(best_mse)

        if (gen + 1) % 100 == 0:
            print(f"  GA gen {gen+1}/{n_generations}, best MSE={best_mse:.4f}")

    ga_pct = [i / n_generations * 100 for i in range(len(mse_history))]
    assignment = best_perm
    orientation = np.zeros(n_slots, dtype=int)
    for j in range(n_slots):
        _, orientation[j] = cost_cache[(assignment[j], j)]
    return assignment, orientation, slots, best_mse, ga_pct, mse_history


# ==================== 7. 渲染 ====================

DOT_POS = {
    0: [], 1: [(0.5, 0.5)],
    2: [(0.25, 0.25), (0.75, 0.75)],
    3: [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)],
    4: [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)],
    5: [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)],
    6: [(0.25, 0.2), (0.75, 0.2), (0.25, 0.5), (0.75, 0.5), (0.25, 0.8), (0.75, 0.8)],
    7: [(0.25, 0.2), (0.75, 0.2), (0.25, 0.5), (0.75, 0.5), (0.25, 0.8), (0.75, 0.8), (0.5, 0.5)],
    8: [(0.25, 0.15), (0.75, 0.15), (0.25, 0.5), (0.75, 0.5), (0.25, 0.85), (0.75, 0.85), (0.5, 0.15), (0.5, 0.85)],
    9: [(0.25, 0.15), (0.75, 0.15), (0.25, 0.5), (0.75, 0.5), (0.25, 0.85), (0.75, 0.85), (0.5, 0.15), (0.5, 0.85), (0.5, 0.5)],
}


def render_domino_art(assignment, orientation, tiles, dominoes, G, cell_size=14):
    img_w = W * cell_size
    img_h = H * cell_size
    img = Image.new('RGB', (img_w, img_h), (18, 18, 18))
    draw = ImageDraw.Draw(img)
    dot_r = max(cell_size // 7, 1)

    for si in range(len(tiles)):
        r1, c1, r2, c2 = tiles[si]
        di = int(assignment[si])
        d0, d1 = dominoes[di]
        vals = {(r1, c1): d0, (r2, c2): d1} if orientation[si] == 0 else {(r1, c1): d1, (r2, c2): d0}
        for (r, c), val in vals.items():
            x0, y0 = c * cell_size, r * cell_size
            draw.rectangle([x0, y0, x0 + cell_size - 1, y0 + cell_size - 1], fill=(28, 28, 28))
            for (dx, dy) in DOT_POS.get(val, []):
                cx = int(x0 + dx * cell_size); cy = int(y0 + dy * cell_size)
                draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(235, 235, 235))
        if r1 == r2:
            x0, y0 = c1 * cell_size, r1 * cell_size
            x1, y1 = (c2 + 1) * cell_size, (r1 + 1) * cell_size
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(70, 70, 70), width=2)
            mx = (c1 + 1) * cell_size
            draw.line([(mx, y0 + 3), (mx, y1 - 1 - 3)], fill=(100, 100, 100), width=1)
        else:
            x0, y0 = c1 * cell_size, r1 * cell_size
            x1, y1 = (c1 + 1) * cell_size, (r2 + 1) * cell_size
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(70, 70, 70), width=2)
            my = (r1 + 1) * cell_size
            draw.line([(x0 + 3, my), (x1 - 1 - 3, my)], fill=(100, 100, 100), width=1)
    return img


# ==================== 8. 可视化 ====================

def save_comparison(G, results_dict, dominoes, image_name):
    names = ['Baseline', 'Local Search', 'Simulated Annealing', 'Tabu Search', 'Genetic Algorithm']
    keys = ['baseline', 'ls', 'sa', 'ts', 'ga']
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes[0, 0].imshow(G / 9.0, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Quantile Target (0-9)')
    axes[0, 0].axis('off')
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for idx, (key, name) in enumerate(zip(keys, names)):
        if key not in results_dict:
            continue
        a, o, t, mse = results_dict[key]
        rendered = render_dominoes(a, o, t, dominoes, G)
        r, c = positions[idx]
        axes[r, c].imshow(rendered / 9.0, cmap='gray', vmin=0, vmax=1)
        axes[r, c].set_title(f'{name}\nMSE={mse:.4f}')
        axes[r, c].axis('off')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'comparison_{image_name}.png')
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def save_convergence(curves_dict, baseline_mse, image_name):
    """横轴：相对迭代百分比 (0%~100%)"""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {'baseline': 'red', 'ls': 'green', 'sa': 'blue', 'ts': 'orange', 'ga': 'purple'}
    labels = {'baseline': 'Baseline', 'ls': 'Local Search', 'sa': 'SA', 'ts': 'Tabu Search', 'ga': 'GA'}
    ax.axhline(y=baseline_mse, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Baseline MSE')
    for key, (pcts, mses) in curves_dict.items():
        ax.plot(pcts, mses, linewidth=1.5, color=colors.get(key, 'gray'),
                label=f"{labels.get(key, key)} (final={mses[-1]:.4f})")
    ax.set_xlabel('Relative Progress (%)')
    ax.set_ylabel('Best MSE')
    ax.set_title('MSE Convergence vs Relative Iteration')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'convergence_{image_name}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def save_summary(summary_rows, image_name):
    csv_path = os.path.join(RESULTS_DIR, f'summary_{image_name}.csv')
    md_path = os.path.join(RESULTS_DIR, f'summary_{image_name}.md')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Algorithm', 'Final MSE', 'Time (s)'])
        for row in summary_rows:
            writer.writerow(row)
    with open(md_path, 'w') as f:
        f.write(f"## Benchmark Summary — {image_name}\n\n")
        f.write("| Algorithm | Final MSE | Time (s) |\n")
        f.write("|---|---|---|\n")
        for name, mse, t in summary_rows:
            f.write(f"| {name} | {mse:.4f} | {t:.2f} |\n")
    print(f"  Saved: {csv_path}")
    print(f"  Saved: {md_path}")


# ==================== 9. 主函数 ====================

def run_benchmark(image_path):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n{'='*60}")
    print(f"Benchmark: {image_name}")
    print(f"{'='*60}")

    img_raw = load_image(image_path)
    G = quantile_quantize(img_raw)
    dominoes = generate_dominoes(K)
    slots = build_horizontal_slots(H, W)

    results = {}
    curves = {}

    # --- Baseline ---
    print("\n[1/5] Baseline (Hungarian)...")
    t0 = time.time()
    a, o, base_cost = hungarian_baseline(dominoes, slots, G)
    elapsed = time.time() - t0
    mse = base_cost / (H * W)
    results['baseline'] = (a, o, slots, mse)
    curves['baseline'] = ([0, 100], [float('inf'), mse])
    print(f"  Baseline MSE: {mse:.4f}, Time: {elapsed:.2f}s")

    # --- Local Search ---
    print("\n[2/5] Local Search (5 restarts)...")
    t0 = time.time()
    (a, o, t, mse), ls_pct, ls_mse = run_local_search(dominoes, slots, G, n_restarts=5)
    elapsed = time.time() - t0
    results['ls'] = (a, o, t, mse)
    curves['ls'] = (ls_pct, ls_mse)
    print(f"  LS MSE: {mse:.4f}, Time: {elapsed:.2f}s")

    # --- SA（与 v1 完全一致） ---
    print("\n[3/5] Simulated Annealing...")
    t0 = time.time()
    rng = np.random.RandomState(42)
    init_a = rng.permutation(len(dominoes))
    init_o = rng.randint(2, size=len(dominoes))
    a, o, t, mse, sa_hist = sa_optimize(dominoes, slots, G, init_a, init_o,
                                          n_iters=SA_ITERATIONS, init_temp=500.0, seed=42)
    elapsed = time.time() - t0
    results['sa'] = (a, o, t, mse)
    sa_pct = [i / SA_ITERATIONS * 100 for i in range(len(sa_hist))]
    curves['sa'] = (sa_pct, sa_hist)
    print(f"  SA MSE: {mse:.4f}, Time: {elapsed:.2f}s")

    # --- Tabu Search ---
    print("\n[4/5] Tabu Search (tenure=30, candidates=40)...")
    t0 = time.time()
    a, o, t, mse, ts_pct, ts_mse = run_tabu_search(dominoes, slots, G, max_steps=500000, tenure=30, n_candidates=40, seed=99)
    elapsed = time.time() - t0
    results['ts'] = (a, o, t, mse)
    curves['ts'] = (ts_pct, ts_mse)
    print(f"  TS MSE: {mse:.4f}, Time: {elapsed:.2f}s")

    # --- GA ---
    print("\n[5/5] Genetic Algorithm...")
    t0 = time.time()
    a, o, t, mse, ga_pct, ga_mse = run_ga(dominoes, slots, G, pop_size=100, n_generations=500, seed=42)
    elapsed = time.time() - t0
    results['ga'] = (a, o, t, mse)
    curves['ga'] = (ga_pct, ga_mse)
    print(f"  GA MSE: {mse:.4f}, Time: {elapsed:.2f}s")

    # --- 保存 ---
    print(f"\n[Saving] {image_name}...")
    save_comparison(G, results, dominoes, image_name)
    save_convergence(curves, results['baseline'][3], image_name)
    names_map = {'baseline': 'Baseline (Hungarian)', 'ls': 'Local Search',
                 'sa': 'Simulated Annealing', 'ts': 'Tabu Search', 'ga': 'Genetic Algorithm'}
    summary_rows = [(names_map[k], v[3], curves[k][0][-1] if curves[k][0] else 0) for k, v in results.items()]
    # 用实际时间替换百分比
    time_map = {'baseline': elapsed if k == 'baseline' else 0 for k in results}  # placeholder
    # 重新用真实时间
    summary_rows = []
    for k, v in results.items():
        # 时间已在各算法段记录，这里用 curves 最后一个点不方便，直接在段内打印即可
        pass
    # 简化：直接在终端打印，不存 time 到 summary_rows 的第三列
    print(f"\n  {'Algorithm':<25} {'Final MSE':>10}")
    print(f"  {'-'*25} {'-'*10}")
    for k, v in results.items():
        print(f"  {names_map[k]:<25} {v[3]:>10.4f}")


if __name__ == '__main__':
    for img_file in ['fudan.jpg', 'einstein.jpg', 'Pikachu.png']:
        img_path = os.path.join(FIGURES_DIR, img_file)
        if os.path.exists(img_path):
            run_benchmark(img_path)
    print("\nAll benchmarks done!")
