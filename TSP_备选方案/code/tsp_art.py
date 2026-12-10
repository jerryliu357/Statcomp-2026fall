"""
TSP Art - 升级版
支持真实图片、白底去噪与 Gamma 增强、向量化 Weighted Voronoi Stippling、
预计算距离矩阵 + 向量化 2-opt（快速收敛至无交叉）、高清独立成品渲染
依赖: numpy, scipy, matplotlib, pillow
"""
import os
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

# ==================== Config ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_IMAGE = 'fudan.jpg'
MAX_SIZE = 400          # 预处理图像最大边长（保证 Voronoi 精度）
N_POINTS = 3500         # 散点数量（建议 3000~4000）
LLOYD_ROUNDS = 20       # 加权 Lloyd 迭代轮数
WHITE_THRESH = 0.95     # 白底截断阈值（去除 JPG 压缩背景噪点）
GAMMA = 1.5             # 黑度密度 Gamma 增强系数
MAX_2OPT_PASSES = 200   # 2-opt 最大全扫描轮数
SEED = 42


# ==================== 1. 图片读取与密度构造 ====================

def load_image(path, max_size=MAX_SIZE):
    """读取图片并等比缩放，返回归一化灰度图 [0, 1]"""
    img = Image.open(path).convert('L')
    w, h = img.size
    scale = max_size / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    return np.array(img, dtype=np.float64) / 255.0


def build_density(img_norm, white_thresh=WHITE_THRESH, gamma=GAMMA):
    """构造黑度密度矩阵：白底截断 + Gamma 增强"""
    density = np.where(img_norm > white_thresh, 0.0, 1.0 - img_norm)
    density = np.power(density, gamma)
    return density


# ==================== 2. 向量化加权 Voronoi 点画化 ====================

def rejection_sampling(density, n_points, seed=SEED):
    """批量拒绝采样生成初始点"""
    rng = np.random.default_rng(seed)
    H, W = density.shape
    max_d = density.max()
    if max_d < 1e-10:
        raise ValueError("Density map is all zero. Check image or WHITE_THRESH.")

    pts_list = []
    collected = 0
    batch = max(n_points * 4, 10000)

    while collected < n_points:
        ys = rng.integers(0, H, size=batch)
        xs = rng.integers(0, W, size=batch)
        us = rng.random(size=batch)
        accept = us < (density[ys, xs] / max_d)
        if np.any(accept):
            # 加微量抖动避免初始点完全重合
            ax = xs[accept] + rng.random(accept.sum())
            ay = ys[accept] + rng.random(accept.sum())
            pts_list.append(np.column_stack([ax, ay]))
            collected += accept.sum()

    pts = np.vstack(pts_list)[:n_points]
    return pts


def weighted_lloyd(density, pts, n_rounds=LLOYD_ROUNDS):
    """向量化加权 Lloyd 算法（使用 np.bincount 提速）"""
    H, W = density.shape
    n = len(pts)
    yy, xx = np.mgrid[:H, :W]
    px = xx.ravel().astype(np.float64) + 0.5
    py = yy.ravel().astype(np.float64) + 0.5
    pixels = np.column_stack([px, py])
    w = density.ravel()

    # 仅保留非零权重像素参与质心计算，进一步加速
    nonzero = w > 0
    pixels_nz = pixels[nonzero]
    px_nz = px[nonzero]
    py_nz = py[nonzero]
    w_nz = w[nonzero]

    for rnd in range(n_rounds):
        tree = cKDTree(pts)
        _, labels = tree.query(pixels_nz, k=1, workers=-1)

        w_sum = np.bincount(labels, weights=w_nz, minlength=n)
        x_sum = np.bincount(labels, weights=px_nz * w_nz, minlength=n)
        y_sum = np.bincount(labels, weights=py_nz * w_nz, minlength=n)

        valid = w_sum > 1e-10
        new_pts = pts.copy()
        new_pts[valid, 0] = x_sum[valid] / w_sum[valid]
        new_pts[valid, 1] = y_sum[valid] / w_sum[valid]

        new_pts[:, 0] = np.clip(new_pts[:, 0], 0, W)
        new_pts[:, 1] = np.clip(new_pts[:, 1], 0, H)
        pts = new_pts

        if (rnd + 1) % 5 == 0 or rnd == n_rounds - 1:
            print(f"  Lloyd round {rnd + 1}/{n_rounds}")

    return pts


# ==================== 3. TSP 求解（预计算距离矩阵 + 向量化 2-opt） ====================

def nearest_neighbor(dist_mat):
    """向量化贪心最近邻生成初始闭合路径"""
    n = dist_mat.shape[0]
    visited = np.zeros(n, dtype=bool)
    path = np.empty(n, dtype=np.int32)
    cur = 0
    path[0] = cur
    visited[cur] = True

    for step in range(1, n):
        dists = dist_mat[cur].copy()
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        path[step] = nxt
        visited[nxt] = True
        cur = nxt

    return path


def path_length(dist_mat, path):
    """闭合路径总长度"""
    return float(dist_mat[path, np.roll(path, -1)].sum())


def two_opt_fast(dist_mat, init_path, max_passes=MAX_2OPT_PASSES):
    """向量化 2-opt 局部搜索（O(1) 增量更新长度，按完整扫描轮数收敛）"""
    path = init_path.copy()
    n = len(path)
    cur_len = path_length(dist_mat, path)
    length_history = [cur_len]
    total_swaps = 0

    for p in range(max_passes):
        improved = False
        for i in range(n - 2):
            j_end = n - 1 if i == 0 else n
            if i + 2 >= j_end:
                continue

            a = path[i]
            b = path[i + 1]
            c = path[i + 2:j_end]
            next_idx = np.arange(i + 2, j_end) + 1
            next_idx[next_idx == n] = 0
            d = path[next_idx]

            gains = (dist_mat[a, b] + dist_mat[c, d]) - (dist_mat[a, c] + dist_mat[b, d])
            best_k = int(np.argmax(gains))
            best_gain = gains[best_k]

            if best_gain > 1e-9:
                j = i + 2 + best_k
                path[i + 1:j + 1] = path[i + 1:j + 1][::-1]
                cur_len -= float(best_gain)
                total_swaps += 1
                improved = True

        length_history.append(cur_len)
        if (p + 1) % 5 == 0 or not improved:
            print(f"  2-opt pass {p + 1}, swaps={total_swaps}, length={cur_len:.2f}")
        if not improved:
            break

    return path, length_history, total_swaps


# ==================== 4. 可视化 ====================

def visualize(original, points, nn_path, opt_path, nn_len, opt_len,
              length_history, image_name):
    H, W = original.shape
    prefix = os.path.splitext(image_name)[0]

    # 1. 四格对比图
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))

    axes[0, 0].imshow(original, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    axes[0, 1].scatter(points[:, 0], points[:, 1], s=0.8, c='black', linewidths=0)
    axes[0, 1].set_xlim(0, W)
    axes[0, 1].set_ylim(H, 0)
    axes[0, 1].set_aspect('equal')
    axes[0, 1].set_title(f'Stippled Points (N={len(points)})')
    axes[0, 1].axis('off')

    nn_pts = points[nn_path]
    nn_closed = np.vstack([nn_pts, nn_pts[0]])
    axes[1, 0].plot(nn_closed[:, 0], nn_closed[:, 1], 'k-', linewidth=0.35, alpha=0.8)
    axes[1, 0].set_xlim(0, W)
    axes[1, 0].set_ylim(H, 0)
    axes[1, 0].set_aspect('equal')
    axes[1, 0].set_title(f'Nearest Neighbor Baseline\nLength={nn_len:.1f}')
    axes[1, 0].axis('off')

    opt_pts = points[opt_path]
    opt_closed = np.vstack([opt_pts, opt_pts[0]])
    axes[1, 1].plot(opt_closed[:, 0], opt_closed[:, 1], 'k-', linewidth=0.45, alpha=0.95)
    axes[1, 1].set_xlim(0, W)
    axes[1, 1].set_ylim(H, 0)
    axes[1, 1].set_aspect('equal')
    axes[1, 1].set_title(f'2-opt Optimized Path\nLength={opt_len:.1f}')
    axes[1, 1].axis('off')

    plt.tight_layout()
    comp_path = os.path.join(RESULTS_DIR, f'tsp_comparison_{prefix}.png')
    plt.savefig(comp_path, dpi=250)
    plt.close()

    # 2. 独立高清一笔画成品图
    fig, ax = plt.subplots(figsize=(8, 8 * H / W))
    ax.plot(opt_closed[:, 0], opt_closed[:, 1], 'k-', linewidth=0.5, alpha=1.0)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    art_path = os.path.join(RESULTS_DIR, f'tsp_art_{prefix}.png')
    plt.savefig(art_path, dpi=300, facecolor='white')
    plt.close()

    # 3. 收敛曲线（按 Pass）
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(range(len(length_history)), length_history,
            marker='o', markersize=3, linewidth=1.2, color='steelblue', label='2-opt')
    ax.axhline(y=nn_len, color='red', linestyle='--', linewidth=1,
               label=f'NN Baseline={nn_len:.1f}')
    ax.set_xlabel('2-opt Pass')
    ax.set_ylabel('Total Path Length')
    ax.set_title(f'TSP Path Length Convergence ({prefix}, N={len(points)})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    conv_path = os.path.join(RESULTS_DIR, f'path_convergence_{prefix}.png')
    plt.savefig(conv_path, dpi=180)
    plt.close()

    print(f"  Saved: {comp_path}")
    print(f"  Saved: {art_path}")
    print(f"  Saved: {conv_path}")


# ==================== 5. 主函数 ====================

def main():
    t0 = time.time()

    # 1. 读取图片（默认 figures/fudan.jpg）
    print("[1/5] Loading image...")
    image_path = os.path.join(FIGURES_DIR, DEFAULT_IMAGE)
    if not os.path.exists(image_path):
        files = [f for f in os.listdir(FIGURES_DIR)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if files:
            image_path = os.path.join(FIGURES_DIR, files[0])
        else:
            raise FileNotFoundError(f"No image found in {FIGURES_DIR}")
    image_name = os.path.basename(image_path)
    print(f"  Using: {image_name}")

    img_norm = load_image(image_path, max_size=MAX_SIZE)
    density = build_density(img_norm)
    print(f"  Resized shape: {img_norm.shape}, nonzero density ratio: {(density > 0).mean():.2%}")

    # 2. 点画化
    print(f"[2/5] Weighted Voronoi stippling (N={N_POINTS})...")
    pts = rejection_sampling(density, N_POINTS, seed=SEED)
    pts = weighted_lloyd(density, pts, n_rounds=LLOYD_ROUNDS)

    # 3. 预计算距离矩阵 + 最近邻 Baseline
    print("[3/5] Computing distance matrix & Nearest Neighbor baseline...")
    dist_mat = cdist(pts, pts, metric='euclidean').astype(np.float32)
    nn_path = nearest_neighbor(dist_mat)
    nn_len = path_length(dist_mat, nn_path)
    print(f"  NN baseline length: {nn_len:.2f}")

    # 4. 向量化 2-opt
    print("[4/5] Running vectorized 2-opt...")
    opt_path, length_history, swaps = two_opt_fast(dist_mat, nn_path, max_passes=MAX_2OPT_PASSES)
    opt_len = length_history[-1]
    print(f"  2-opt final length: {opt_len:.2f} (reduced by {(1 - opt_len / nn_len):.1%}, {swaps} swaps)")

    # 5. 保存结果
    print("[5/5] Saving results...")
    visualize(img_norm, pts, nn_path, opt_path, nn_len, opt_len, length_history, image_name)
    print(f"Done in {time.time() - t0:.2f}s!")


if __name__ == '__main__':
    main()