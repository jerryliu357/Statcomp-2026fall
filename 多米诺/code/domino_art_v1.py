"""
Domino Art - 升级版
支持真实图片、精确分位数量化、Re-tile SA、真实多米诺渲染器
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import os
import random

# ==================== Config ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
RESULTS_DIR = os.path.join(BASE_DIR, 'results', 'v1')
os.makedirs(RESULTS_DIR, exist_ok=True)

H, W = 40, 44       # 1760 cells = 880 dominoes
K = 16              # 16 sets of Double-9
N_PER_DIGIT = 11 * K  # 176 per digit
N_ITERATIONS = 2000000


# ==================== 1. 图片读取与分位数量化 ====================

def load_image(path):
    img = Image.open(path).convert('L')
    img = img.resize((W, H), Image.LANCZOS)
    return np.array(img, dtype=np.float64)


def quantile_quantize(img_raw):
    """精确分位数匹配: 每个灰度级 0~9 恰好有 N_PER_DIGIT 个像素"""
    # 加极小随机抖动打破平局，避免纯白背景出现横向渐变条纹
    jittered = img_raw + np.random.RandomState(0).uniform(0, 1e-3, img_raw.shape)
    pixels = jittered.ravel()
    n = len(pixels)
    sorted_idx = np.argsort(pixels)
    result = np.zeros(n, dtype=int)
    per_level = n // 10  # 176
    for level in range(10):
        start = level * per_level
        end = (level + 1) * per_level if level < 9 else n
        result[sorted_idx[start:end]] = level
    return result.reshape(img_raw.shape)


# ==================== 2. 骨牌库 ====================

def generate_dominoes(k=16):
    """k套Double-9骨牌: 55种 * k = 880张"""
    dominoes = []
    for i in range(10):
        for j in range(i, 10):
            dominoes.extend([(i, j)] * k)
    return dominoes


# ==================== 3. 槽位与成本 ====================

def build_horizontal_slots(H, W):
    """全横铺密铺"""
    slots = []
    for r in range(H):
        for c in range(0, W, 2):
            slots.append((r, c, r, c + 1))
    return slots


def slot_mse(slot, domino, G, orientation):
    """单张骨牌在槽位中的MSE贡献（两像素误差平方和）"""
    r1, c1, r2, c2 = slot
    d0, d1 = domino
    t1, t2 = int(G[r1, c1]), int(G[r2, c2])
    if orientation == 0:
        return (d0 - t1) ** 2 + (d1 - t2) ** 2
    else:
        return (d1 - t1) ** 2 + (d0 - t2) ** 2


def best_orientation(slot, domino, G):
    """返回最优朝向及其成本"""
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


# ==================== 4. 匈牙利 Baseline ====================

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


# ==================== 5. 渲染 ====================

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


# ==================== 6. 模拟退火（增量更新） ====================

def sa_optimize(dominoes, slots, G, init_assignment, init_orientation,
                n_iters=200000, init_temp=100.0, seed=None):
    """SA with Flip + Swap + Re-tile, O(1) 增量 MSE 更新"""
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    assignment = init_assignment.copy()
    orientation = init_orientation.copy()
    tiles = list(slots)
    n_slots = len(tiles)
    total_cells = G.size

    # tile_map: (r, c) -> tile index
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
    # 固定降温曲线：100万步时到达 T_min，不随 n_iters 变化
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

            # Try all 4 orientation combos after swap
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
            # Pick a random 2x2 region (any position)
            r = np.random.randint(H - 1)
            c = np.random.randint(W - 1)

            # Look up tiles covering all 4 cells
            t00 = tile_map.get((r, c))
            t01 = tile_map.get((r, c + 1))
            t10 = tile_map.get((r + 1, c))
            t11 = tile_map.get((r + 1, c + 1))

            if t00 is None or t01 is None or t10 is None or t11 is None:
                mse_history.append(current_mse)
                T *= cooling
                continue

            # Identify parallel domino pattern
            if t00 == t01 and t10 == t11 and t00 != t10:
                # ── Both horizontal → switch to vertical ──
                ti_a, ti_b = t00, t10
                old_s1 = tiles[ti_a]  # (r, c, r, c+1)
                old_s2 = tiles[ti_b]  # (r+1, c, r+1, c+1)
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
                # ││ Both vertical → switch to horizontal ──
                ti_a, ti_b = t00, t01
                old_s1 = tiles[ti_a]  # (r, c, r+1, c)
                old_s2 = tiles[ti_b]  # (r, c+1, r+1, c+1)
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
            retile_ratio = 1.0  # approximate
            print(f"  SA step {step+1}/{n_iters}, MSE={current_mse:.4f}, "
                  f"best={best_mse:.4f}, T={T:.4f}")

    return best_a, best_o, best_tiles, best_mse, mse_history


# ==================== 7. 真实多米诺渲染器 ====================

# 标准多米诺点数位置 (0~1 归一化坐标，相对于半格)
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


def render_domino_art(assignment, orientation, tiles, dominoes, G, cell_size=14, style='original'):
    """渲染真实多米诺骨牌图
    style: 'original' | 'A' | 'B' | 'C' | 'D'
    """
    img_w = W * cell_size
    img_h = H * cell_size
    img = Image.new('RGB', (img_w, img_h), (18, 18, 18))
    draw = ImageDraw.Draw(img)
    dot_r = max(cell_size // 7, 1)

    # 先画所有半格底色和点数
    for si in range(len(tiles)):
        r1, c1, r2, c2 = tiles[si]
        di = int(assignment[si])
        d0, d1 = dominoes[di]

        if orientation[si] == 0:
            vals = {(r1, c1): d0, (r2, c2): d1}
        else:
            vals = {(r1, c1): d1, (r2, c2): d0}

        for (r, c), val in vals.items():
            x0 = c * cell_size
            y0 = r * cell_size
            x1 = x0 + cell_size
            y1 = y0 + cell_size

            if style == 'A':
                # A: 去掉半格独立边框，只留骨牌整体外框
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(28, 28, 28))
            elif style == 'B':
                # B: A + 骨牌外框加粗白色
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(28, 28, 28))
            elif style == 'C':
                # C: B + 骨牌间留缝（外框内缩1px）
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(28, 28, 28))
            elif style == 'D':
                # D: 圆角矩形
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(28, 28, 28))
            else:
                # original: 半格独立边框
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(28, 28, 28))
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(90, 90, 90), width=1)

            # 点数（所有风格通用）
            for (dx, dy) in DOT_POS.get(val, []):
                cx = int(x0 + dx * cell_size)
                cy = int(y0 + dy * cell_size)
                draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r],
                             fill=(235, 235, 235))

    # 再画骨牌外框和中线
    for si in range(len(tiles)):
        r1, c1, r2, c2 = tiles[si]

        if r1 == r2:  # 横铺
            x0 = c1 * cell_size
            y0 = r1 * cell_size
            x1 = (c2 + 1) * cell_size
            y1 = (r1 + 1) * cell_size

            if style == 'A':
                # 去掉半格边框，保留骨牌外框和中线（中线缩短，不贴边框）
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(70, 70, 70), width=2)
                mx = (c1 + 1) * cell_size
                gap = 3  # 中线两端各缩进 3px
                draw.line([(mx, y0 + gap), (mx, y1 - 1 - gap)], fill=(100, 100, 100), width=1)
            elif style == 'B':
                # 白色粗外框 + 细中线
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(220, 220, 220), width=2)
                mx = (c1 + 1) * cell_size
                draw.line([(mx, y0), (mx, y1 - 1)], fill=(120, 120, 120), width=1)
            elif style == 'C':
                # B + 内缩1px留缝
                pad = 1
                draw.rectangle([x0 + pad, y0 + pad, x1 - 1 - pad, y1 - 1 - pad],
                               outline=(220, 220, 220), width=2)
                mx = (c1 + 1) * cell_size
                draw.line([(mx, y0 + pad), (mx, y1 - 1 - pad)], fill=(120, 120, 120), width=1)
            elif style == 'D':
                # 圆角矩形 + 白色外框
                radius = 3
                draw.rounded_rectangle([x0, y0, x1 - 1, y1 - 1], radius=radius,
                                       outline=(220, 220, 220), width=2)
                mx = (c1 + 1) * cell_size
                draw.line([(mx, y0 + radius), (mx, y1 - 1 - radius)],
                          fill=(120, 120, 120), width=1)
            else:
                # original
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(70, 70, 70), width=2)
                mx = (c1 + 1) * cell_size
                draw.line([(mx, y0), (mx, y1 - 1)], fill=(100, 100, 100), width=1)
        else:  # 竖铺
            x0 = c1 * cell_size
            y0 = r1 * cell_size
            x1 = (c1 + 1) * cell_size
            y1 = (r2 + 1) * cell_size

            if style == 'A':
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(70, 70, 70), width=2)
                my = (r1 + 1) * cell_size
                gap = 3
                draw.line([(x0 + gap, my), (x1 - 1 - gap, my)], fill=(100, 100, 100), width=1)
            elif style == 'B':
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(220, 220, 220), width=2)
                my = (r1 + 1) * cell_size
                draw.line([(x0, my), (x1 - 1, my)], fill=(120, 120, 120), width=1)
            elif style == 'C':
                pad = 1
                draw.rectangle([x0 + pad, y0 + pad, x1 - 1 - pad, y1 - 1 - pad],
                               outline=(220, 220, 220), width=2)
                my = (r1 + 1) * cell_size
                draw.line([(x0 + pad, my), (x1 - 1 - pad, my)], fill=(120, 120, 120), width=1)
            elif style == 'D':
                radius = 3
                draw.rounded_rectangle([x0, y0, x1 - 1, y1 - 1], radius=radius,
                                       outline=(220, 220, 220), width=2)
                my = (r1 + 1) * cell_size
                draw.line([(x0 + radius, my), (x1 - 1 - radius, my)],
                          fill=(120, 120, 120), width=1)
            else:
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(70, 70, 70), width=2)
                my = (r1 + 1) * cell_size
                draw.line([(x0, my), (x1 - 1, my)], fill=(100, 100, 100), width=1)

    return img


# ==================== 8. 可视化 ====================

def visualize_5(original_norm, G, baseline_rendered, rand_init_rendered,
              rand_final_rendered, baseline_mse, rand_init_mse, rand_final_mse,
              rand_hist, image_name):
    prefix = os.path.splitext(image_name)[0]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    # 第一行 3 格
    axes[0, 0].imshow(original_norm, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(G / 9.0, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('Quantile Quantized Target (0-9)')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(baseline_rendered / 9.0, cmap='gray', vmin=0, vmax=1)
    axes[0, 2].set_title(f'Baseline (Hungarian)\nMSE={baseline_mse:.4f}')
    axes[0, 2].axis('off')

    # 第二行 2 格（居中效果）
    axes[1, 0].imshow(rand_init_rendered / 9.0, cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title(f'Random Init\nMSE={rand_init_mse:.4f}')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(rand_final_rendered / 9.0, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title(f'SA Optimized (Flip+Swap+Re-tile)\nMSE={rand_final_mse:.4f}')
    axes[1, 1].axis('off')

    axes[1, 2].axis('off')  # 空位

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'comparison_{prefix}.png'), dpi=200)
    plt.close()

    # 收敛曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rand_hist, linewidth=0.5, color='steelblue', label='Random Init SA')
    ax.axhline(y=baseline_mse, color='red', linestyle='--', linewidth=1,
               label=f'Baseline MSE={baseline_mse:.4f}')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('MSE')
    ax.set_title('SA MSE Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'convergence_{prefix}.png'), dpi=150)
    plt.close()

    print(f"  Saved: comparison_{prefix}.png")
    print(f"  Saved: convergence_{prefix}.png")


# ==================== 9. 主函数 ====================

def main():
    print(f"Grid: {H}x{W} = {H * W} cells = {H * W // 2} dominoes, k={K} sets")

    # 1. 选图 (默认 fudan.jpg)
    print("[1/6] Loading image...")
    image_path = os.path.join(FIGURES_DIR, 'fudan.jpg')
    if not os.path.exists(image_path):
        files = [f for f in os.listdir(FIGURES_DIR)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if files:
            image_path = os.path.join(FIGURES_DIR, files[0])
        else:
            raise FileNotFoundError("No image in figures/")
    print(f"  Using: {os.path.basename(image_path)}")

    img_raw = load_image(image_path)
    original_norm = img_raw / 255.0

    # 2. 分位数量化
    print("[2/6] Quantile quantization...")
    G = quantile_quantize(img_raw)
    for d in range(10):
        cnt = int(np.sum(G == d))
        print(f"  Digit {d}: {cnt} (expected {N_PER_DIGIT})")

    # 3. 骨牌库
    print("[3/6] Generating domino library...")
    dominoes = generate_dominoes(K)
    print(f"  {len(dominoes)} dominoes")

    # 4. Baseline
    print("[4/6] Hungarian baseline...")
    slots = build_horizontal_slots(H, W)
    assignment, orientation, baseline_cost = hungarian_baseline(dominoes, slots, G)
    baseline_rendered = render_dominoes(assignment, orientation, slots, dominoes, G)
    baseline_mse = compute_total_mse(assignment, orientation, slots, dominoes, G)
    print(f"  Baseline MSE: {baseline_mse:.4f}")

    # 5. SA 随机初始化（唯一方案）
    print("[5/6] SA from random initialization (2M steps)...")
    rng = np.random.RandomState(42)
    init_a = rng.permutation(len(dominoes))
    init_o = rng.randint(2, size=len(dominoes))
    rand_init_mse = compute_total_mse(init_a, init_o, slots, dominoes, G)
    print(f"  Random init MSE: {rand_init_mse:.4f}")

    # 保存初始渲染图
    rand_init_rendered = render_dominoes(init_a, init_o, slots, dominoes, G)

    rand_a, rand_o, rand_tiles, rand_mse, rand_hist = sa_optimize(
        dominoes, slots, G, init_a, init_o,
        n_iters=N_ITERATIONS, init_temp=500.0, seed=42
    )
    print(f"  SA final MSE: {rand_mse:.4f}")

    # 6. 可视化（5格对比）
    print("[6/6] Saving results...")
    rand_final_rendered = render_dominoes(rand_a, rand_o, rand_tiles, dominoes, G)

    visualize_5(original_norm, G, baseline_rendered, rand_init_rendered,
                rand_final_rendered, baseline_mse, rand_init_mse, rand_mse,
                rand_hist, os.path.basename(image_path))

    # 真多米诺艺术图 — A 风格（去半格边框 + 缩短中线）
    print("  Rendering domino art (style A)...")
    prefix = os.path.splitext(os.path.basename(image_path))[0]
    art_img = render_domino_art(rand_a, rand_o, rand_tiles, dominoes, G,
                                cell_size=14, style='A')
    fname = f'domino_art_{prefix}.png'
    art_img.save(os.path.join(RESULTS_DIR, fname))
    print(f"  Saved: {fname}")

    print("Done!")


if __name__ == '__main__':
    main()
