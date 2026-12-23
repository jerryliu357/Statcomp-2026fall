"""三个实验共用的表格、收敛曲线和灰度排布图。"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import domino_core as core

INK = '#233645'
COLORS = {'baseline': '#bd4040', 'ls': '#279354', 'sa': '#2560b5', 'ts': '#e58923',
          'ga': '#8855a4', 'pure_sa': '#2560b5', 'pure_ts': '#8855a4',
          'hybrid_sa': '#279354', 'hybrid_ts': '#e58923'}
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'medium',
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#aab8c2',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.color': INK, 'ytick.color': INK, 'legend.frameon': False})


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=.1)
    plt.close(fig)


def comparisons(folder, name, labels, results):
    """每个方法使用同一组解绘制灰度网格与实体骨牌。"""
    folder.mkdir(parents=True, exist_ok=True)
    dominoes, _, target = core.inputs(name)
    panels = [('Quantile target', target, target)]
    if len(labels) == 4:
        with Image.open(core.ROOT/'figures'/core.IMAGES[name]) as im:
            original = np.asarray(im.convert('RGB'))
        panels.insert(0, ('Original', original, original))
    for method, label in labels.items():
        a, o, tiles, mse = results[method][:4]
        args = a, o, tiles, dominoes, target
        mse = core.validate_solution(*args, expected_mse=mse)
        grid = core.render_dominoes(*args)
        board = core.render_art(*args)
        if method == 'sa':
            board.save(folder/f'sa_{name}.png')
        panels.append((f'{label}   |   MSE {mse:.4f}', grid, board))
        np.savez_compressed(folder/f'{name}_{method}.npz', assignment=a, orientation=o,
                            tiles=tiles, mse=mse)
    for index, prefix in [(1, 'comparison'), (2, 'domino')]:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), layout='constrained')
        for ax, panel in zip(axes.flat, panels):
            img = panel[index]
            if np.ndim(img) == 2:
                ax.imshow(img, cmap='gray', vmin=0, vmax=9, interpolation='nearest')
            else:
                ax.imshow(img, interpolation='lanczos')
            ax.set_title(panel[0])
            ax.axis('off')
        save(fig, folder/f'{prefix}_{name}.png')


def convergence(folder, name, labels, results, events=None):
    """灰度实验展示完整轨迹，融合实验另附终值附近的局部放大图。"""
    timed = events is not None
    fig, panels = plt.subplots(1, 2 if timed else 1, sharex=True, squeeze=False,
                              figsize=(12, 4.2) if timed else (9, 4.5))
    axes = panels[0]
    xmax = max(float(r[4][-1]) for r in results.values())
    for ax in axes:
        for method, label in labels.items():
            _, _, _, mse, x, y = results[method]
            if method == 'baseline':
                x, y = [x[0] if timed else 0, xmax], [mse, mse]
            ax.plot(x, y, label=label, color=COLORS[method], lw=1.55,
                    drawstyle='steps-post' if timed else 'default')
            if timed:
                points = events[method]
                ax.scatter([p['end_time'] for p in points], [p['best_after'] for p in points],
                           s=29, edgecolors='white', linewidths=.7, color=COLORS[method], zorder=5)
        ax.set_xlim(0, xmax)
        ax.set_xlabel('Time (s)' if timed else 'Progress (%)')
        ax.set_ylabel('Best MSE' if timed else 'MSE')
        ax.grid(alpha=.22)
    axes[0].set_ylim(bottom=0)
    if timed:
        axes[0].set_title('Full trajectory')
        axes[1].set_title('Detail')
        low = min(r[3] for r in results.values())
        high = max(r[3] for r in results.values())
        axes[1].set_ylim(max(0, low-.18), high+.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=len(labels))
    fig.tight_layout(rect=(0, 0, 1, .9))
    save(fig, folder/f'convergence_{name}.png')
