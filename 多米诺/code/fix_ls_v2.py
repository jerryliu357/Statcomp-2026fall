"""
仅重跑 Local Search（约 30 秒完成三张图），
并直接在已有 results/v2/convergence_*.png 上无损替换 LS 曲线，无需重跑 SA/TS/GA。
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from domino_art_v2_benchmark import (
    FIGURES_DIR, RESULTS_DIR, H, W, K,
    load_image, quantile_quantize, generate_dominoes,
    build_horizontal_slots, slot_mse, compute_total_mse
)

# 原 convergence_*.png 的 y 轴上下主刻度值
Y_TICKS_INFO = {
    'fudan':    (17.5, 0.0),
    'einstein': (18.0, 2.0),
    'Pikachu':  (18.0, 2.0),
}


def run_ls_detailed(dominoes, slots, G, n_restarts=5, steps_per_restart=200000, sample_interval=100):
    """高频采样，同时返回：(1) 跨重启单调全局最优曲线 (2) 断开的各次重启独立曲线"""
    rng = np.random.RandomState(7)
    n_slots = len(slots)
    total_cells = G.size
    total_budget = n_restarts * steps_per_restart

    global_best_mse = float('inf')
    mono_pcts, mono_mses = [], []
    seg_steps, seg_mses = [], []
    cum_actual_steps = 0

    for restart in range(n_restarts):
        assignment = rng.permutation(n_slots)
        orientation = rng.randint(2, size=n_slots)
        tiles = list(slots)
        tile_map = {}
        for ti, (r1, c1, r2, c2) in enumerate(tiles):
            tile_map[(r1, c1)] = ti
            tile_map[(r2, c2)] = ti

        current_mse = compute_total_mse(assignment, orientation, tiles, dominoes, G)
        local_best = current_mse
        if local_best < global_best_mse:
            global_best_mse = local_best

        base_budget = restart * steps_per_restart
        mono_pcts.append(base_budget / total_budget * 100)
        mono_mses.append(global_best_mse)

        seg_steps.append(cum_actual_steps)
        seg_mses.append(local_best)

        improved = True
        step = 0
        last_sample = 0

        while improved and step < steps_per_restart:
            improved = False
            # Flip
            for i in range(n_slots):
                old_c = slot_mse(tiles[i], dominoes[int(assignment[i])], G, int(orientation[i]))
                new_c = slot_mse(tiles[i], dominoes[int(assignment[i])], G, 1 - int(orientation[i]))
                delta = (new_c - old_c) / total_cells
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
                old_s = slot_mse(tiles[i], dominoes[di], G, oi) + slot_mse(tiles[j], dominoes[dj], G, oj)
                best_new = float('inf')
                bni, bnj = oi, oj
                for ni in (0, 1):
                    for nj in (0, 1):
                        s = slot_mse(tiles[i], dominoes[dj], G, ni) + slot_mse(tiles[j], dominoes[di], G, nj)
                        if s < best_new:
                            best_new, bni, bnj = s, ni, nj
                delta = (best_new - old_s) / total_cells
                if delta < -1e-10:
                    assignment[i], assignment[j] = assignment[j], assignment[i]
                    orientation[i], orientation[j] = bni, bnj
                    current_mse += delta
                    improved = True
                    step += 1

            # Re-tile
            for _ in range(n_slots):
                r = rng.randint(H - 1)
                c = rng.randint(W - 1)
                t00, t01 = tile_map.get((r, c)), tile_map.get((r, c + 1))
                t10, t11 = tile_map.get((r + 1, c)), tile_map.get((r + 1, c + 1))
                if None in (t00, t01, t10, t11):
                    continue
                did_retile = False
                if t00 == t01 and t10 == t11 and t00 != t10:
                    ti_a, ti_b = t00, t10
                    ns1, ns2 = (r, c, r + 1, c), (r, c + 1, r + 1, c + 1)
                    d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                    o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                    old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                    bns, bp, bo1, bo2 = float('inf'), (d1, d2), o1, o2
                    for perm in ((d1, d2), (d2, d1)):
                        for oo1 in (0, 1):
                            for oo2 in (0, 1):
                                s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                if s < bns:
                                    bns, bp, bo1, bo2 = s, perm, oo1, oo2
                    delta = (bns - old_s) / total_cells
                    if delta < -1e-10:
                        tiles[ti_a], tiles[ti_b] = ns1, ns2
                        tile_map[(r, c)] = tile_map[(r + 1, c)] = ti_a
                        tile_map[(r, c + 1)] = tile_map[(r + 1, c + 1)] = ti_b
                        assignment[ti_a], assignment[ti_b] = bp
                        orientation[ti_a], orientation[ti_b] = bo1, bo2
                        current_mse += delta
                        improved = True
                        step += 1
                        did_retile = True
                elif t00 == t10 and t01 == t11 and t00 != t01:
                    ti_a, ti_b = t00, t01
                    ns1, ns2 = (r, c, r, c + 1), (r + 1, c, r + 1, c + 1)
                    d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                    o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                    old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                    bns, bp, bo1, bo2 = float('inf'), (d1, d2), o1, o2
                    for perm in ((d1, d2), (d2, d1)):
                        for oo1 in (0, 1):
                            for oo2 in (0, 1):
                                s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                if s < bns:
                                    bns, bp, bo1, bo2 = s, perm, oo1, oo2
                    delta = (bns - old_s) / total_cells
                    if delta < -1e-10:
                        tiles[ti_a], tiles[ti_b] = ns1, ns2
                        tile_map[(r, c)] = tile_map[(r, c + 1)] = ti_a
                        tile_map[(r + 1, c)] = tile_map[(r + 1, c + 1)] = ti_b
                        assignment[ti_a], assignment[ti_b] = bp
                        orientation[ti_a], orientation[ti_b] = bo1, bo2
                        current_mse += delta
                        improved = True
                        step += 1
                        did_retile = True
                if did_retile:
                    break

            if current_mse < local_best:
                local_best = current_mse
            if local_best < global_best_mse:
                global_best_mse = local_best

            if step - last_sample >= sample_interval:
                mono_pcts.append((base_budget + step) / total_budget * 100)
                mono_mses.append(global_best_mse)
                seg_steps.append(cum_actual_steps + step)
                seg_mses.append(local_best)
                last_sample = step

        cum_actual_steps += step
        mono_pcts.append((base_budget + step) / total_budget * 100)
        mono_mses.append(global_best_mse)

        seg_steps.extend([cum_actual_steps, np.nan])
        seg_mses.extend([local_best, np.nan])
        print(f"  LS restart {restart+1}/{n_restarts}: local_best={local_best:.4f}, global_best={global_best_mse:.4f}, steps={step}")

    mono_pcts.append(100.0)
    mono_mses.append(global_best_mse)
    return global_best_mse, (mono_pcts, mono_mses), (seg_steps, seg_mses)


def patch_existing_convergence(image_name, global_best_mse, mono_pcts, mono_mses):
    """直接读取已有 convergence_{name}.png，擦除绿色锯齿并绘制平滑单调 LS 曲线"""
    src_path = os.path.join(RESULTS_DIR, f'convergence_{image_name}.png')
    if not os.path.exists(src_path):
        print(f"  [Skip] Not found: {src_path}")
        return

    img = Image.open(src_path).convert('RGB')
    arr = np.array(img)
    H_img, W_img, _ = arr.shape

    # 1. 识别坐标轴边框（深中性灰，兼容抗锯齿灰度）
    is_spine = (np.ptp(arr, axis=2) < 15) & (arr[:, :, 0] < 160)
    h_lines = np.where(is_spine.sum(axis=1) > W_img * 0.6)[0]
    v_lines = np.where(is_spine.sum(axis=0) > H_img * 0.5)[0]

    if len(h_lines) >= 2 and len(v_lines) >= 2:
        y_top, y_bot = int(h_lines[0]), int(h_lines[-1])
        x_left, x_right = int(v_lines[0]), int(v_lines[-1])
    else:
        y_top, y_bot = int(H_img * 0.08), int(H_img * 0.89)
        x_left, x_right = int(W_img * 0.08), int(W_img * 0.98)

    # 2. 定位 y 轴主刻度像素行
    tick_band = is_spine[y_top:y_bot + 1, max(0, x_left - 5):max(1, x_left - 1)].any(axis=1)
    tick_ys = []
    in_tick = False
    start = 0
    for idx, val in enumerate(tick_band):
        if val and not in_tick:
            in_tick = True
            start = idx
        elif not val and in_tick:
            in_tick = False
            tick_ys.append(y_top + (start + idx - 1) / 2.0)
    if in_tick:
        tick_ys.append(y_top + (start + len(tick_band) - 1) / 2.0)

    top_val, bot_val = Y_TICKS_INFO[image_name]
    if len(tick_ys) >= 2:
        y_top_tick, y_bot_tick = tick_ys[0], tick_ys[-1]
    else:
        y_top_tick, y_bot_tick = y_top + 20.0, y_bot - 20.0

    # 3. 擦除框内原绿色 LS 曲线（保留其他颜色曲线及浅灰网格线）
    roi = arr[y_top + 2:y_bot - 1, x_left + 2:x_right - 1].copy()
    is_green = (roi[:, :, 1].astype(int) - roi[:, :, 0].astype(int) > 10) & \
               (roi[:, :, 1].astype(int) - roi[:, :, 2].astype(int) > 10)
    gy, gx = np.where(is_green)
    for y, x in zip(gy, gx):
        for dy in (-4, 4, -6, 6):
            ny = y + dy
            if 0 <= ny < roi.shape[0] and not is_green[ny, x]:
                roi[y, x] = roi[ny, x]
                break
        else:
            roi[y, x] = [255, 255, 255]
    arr[y_top + 2:y_bot - 1, x_left + 2:x_right - 1] = roi

    # 4. 将新 LS 曲线映射到精确像素坐标并绘制
    img_patched = Image.fromarray(arr)
    draw = ImageDraw.Draw(img_patched)

    pts_px = []
    for pct, mse in zip(mono_pcts, mono_mses):
        px = x_left + (pct + 5.0) / 110.0 * (x_right - x_left)
        py = y_top_tick + (top_val - mse) / (top_val - bot_val) * (y_bot_tick - y_top_tick)
        pts_px.append((px, py))

    draw.line(pts_px, fill=(0, 128, 0), width=2)

    # 5. 更新图例中的 Local Search 数值标签
    leg_y1 = min(H_img, y_top + 240)
    leg_x0 = max(0, x_right - 450)
    leg_roi = arr[y_top + 5:leg_y1, leg_x0:x_right - 5]
    leg_green = (leg_roi[:, :, 1].astype(int) - leg_roi[:, :, 0].astype(int) > 20)
    if np.any(leg_green):
        ly_indices, lx_indices = np.where(leg_green)
        cy_leg = y_top + 5 + int(np.mean(ly_indices))
        cx_text = leg_x0 + int(np.max(lx_indices)) + 8
        draw.rectangle([cx_text, cy_leg - 12, x_right - 16, cy_leg + 12], fill=(255, 255, 255))
        try:
            font = ImageFont.truetype("arial.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
        draw.text((cx_text, cy_leg - 9), f"Local Search (final={global_best_mse:.4f})",
                  fill=(0, 0, 0), font=font)

    out_path = os.path.join(RESULTS_DIR, f'convergence_{image_name}_fixed.png')
    img_patched.save(out_path)
    print(f"  Saved patched convergence: {out_path}")


def save_ls_restarts_plot(image_name, seg_steps, seg_mses, baseline_mse, global_best_mse):
    """额外保存一张断开连接的 LS 多重启细节图（类似课件风格）"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(seg_steps, seg_mses, linewidth=1.3, color='green',
            label=f'Local Search (5 Restarts, best={global_best_mse:.4f})')
    ax.axhline(y=baseline_mse, color='red', linestyle='--', linewidth=1,
               label=f'Baseline MSE={baseline_mse:.4f}')
    ax.set_xlabel('Cumulative Accepted Steps')
    ax.set_ylabel('Best MSE in Current Restart')
    ax.set_title(f'Local Search Multi-Start Trajectory ({image_name})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f'ls_restarts_{image_name}.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved LS restarts detail:  {out_path}")


if __name__ == '__main__':
    baseline_map = {'fudan': 0.8705, 'einstein': 2.9727, 'Pikachu': 1.5989}
    dominoes = generate_dominoes(K)
    slots = build_horizontal_slots(H, W)

    for img_file in ['fudan.jpg', 'einstein.jpg', 'Pikachu.png']:
        img_path = os.path.join(FIGURES_DIR, img_file)
        if not os.path.exists(img_path):
            continue
        name = os.path.splitext(img_file)[0]
        print(f"\nRunning LS only for {name}...")
        t0 = time.time()
        G = quantile_quantize(load_image(img_path))
        best_mse, (mono_pcts, mono_mses), (seg_steps, seg_mses) = run_ls_detailed(dominoes, slots, G)
        print(f"  Done in {time.time() - t0:.2f}s, Global Best MSE = {best_mse:.4f}")

        patch_existing_convergence(name, best_mse, mono_pcts, mono_mses)
        save_ls_restarts_plot(name, seg_steps, seg_mses, baseline_map[name], best_mse)