"""皮卡丘彩色实验。按权重比较五种求解方法，导出重建结果和整套采购清单。"""
import numpy as np
from PIL import Image

import color_core as core
from domino_core import ROOT, H, W
from reporting import COLORS, plt, save, write_csv

WEIGHTS = (0., .001, .002, .003, .01, .03)
SECONDS = 60.
SEED = 42


def build_model():
    raw = Image.open(ROOT/'figures'/'Pikachu.png').convert('RGBA')
    bg = Image.new('RGBA', raw.size, (255, 255, 255, 255))
    bg.alpha_composite(raw)
    target = np.asarray(bg.convert('RGB').resize((W, H), Image.Resampling.LANCZOS), dtype=float)/255.
    return core.Model(target, core.templates())


def tag(weight):
    return 'lambda_' + format(weight, 'g').replace('.', 'p')


def summarize(model, method, weight, result):
    mse, j, counts, sets = core.validate(model, result, weight)
    target = model.target
    mask = target[..., 0] - np.maximum(target[..., 1], target[..., 2]) > .20
    rgb = core.mean_reconstruction(model, result)
    return dict(Lambda=weight, Method=core.NAMES[method], RGB_MSE=mse,
                Total_Sets=int(sets.sum()), J=j, Time_s=result['total_time'],
                **{name+'_Sets': int(k) for name, k in zip(core.COLOR_NAMES, sets)},
                Used=model.n, Purchased=int(sets.sum())*55,
                Red_Tiles=int(counts[1].sum()), Red_Region_MSE=float(((rgb[mask]-target[mask])**2).mean()),
                Iterations=result['steps'], Exact_Solves=sum(e.get('solves', 1) for e in result['events']),
                Seed=result['config']['seed'], Budget_s=result['config']['seconds'])


def inventory_comparison(model, runs, weight=.001):
    """对横铺和 Hybrid-SA 两种密铺分别套用两种库存，并重新精确分配。"""
    rows = []
    for tiling in ('baseline', 'hybrid_sa'):
        slots = runs[tiling, weight]['slots']
        for source in ('hybrid_sa', 'baseline'):
            capacity = runs[source, weight]['sets']
            _, _, mse, used = model.exact(slots, capacity)
            rows.append(dict(Lambda=weight, Tiling=core.NAMES[tiling], Inventory=core.NAMES[source],
                             Available_Sets=int(capacity.sum()), Required_Sets=int(used.sum()),
                             RGB_MSE=mse, J=model.score(mse, int(used.sum()), weight)))
    return rows


def panels(folder, winners, boards):
    for detail in (False, True):
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.4 if detail else 9.1), layout='constrained')
        for ax, r, board in zip(axes.flat, winners, boards):
            if detail:
                s = core.CELL
                ax.imshow(board.crop((3*s, 11*s, 21*s, 23*s)), interpolation='lanczos')
                line = f"Red tiles {r['Red_Tiles']}    Red region MSE {r['Red_Region_MSE']:.4f}"
            else:
                ax.imshow(board, interpolation='lanczos')
                line = f"{r['Total_Sets']} sets    RGB MSE {r['RGB_MSE']:.5f}"
            ax.set_title(f"λ = {r['Lambda']:g}    {r['Method']}\n{line}", fontsize=11)
            ax.axis('off')
        save(fig, folder/('face_comparison.png' if detail else 'comparison_best_by_lambda.png'), dpi=165)


def tradeoff(folder, rows, winners):
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    for method, label in core.NAMES.items():
        subset = [r for r in rows if r['Method'] == label]
        ax.scatter([r['Total_Sets'] for r in subset], [r['RGB_MSE'] for r in subset],
                   label=label, s=49, color=COLORS[method], edgecolor='white', lw=.65, zorder=3)
    for r in winners:
        x, y = r['Total_Sets'], r['RGB_MSE']
        ax.scatter(x, y, s=113, facecolors='none', edgecolors='#253744', lw=1.2, zorder=4)
        ax.annotate(f"λ={r['Lambda']:g}", (x, y), xytext=(10, 6) if x < 150 else (-15, 21),
                    textcoords='offset points', fontsize=9)
    ax.set_xscale('log')
    ax.set_xticks([16, 20, 30, 40, 60, 100, 200, 300, 500],
                  ['16', '20', '30', '40', '60', '100', '200', '300', '500'])
    ax.set(xlabel='Purchased sets (log scale)', ylabel='RGB MSE')
    ax.margins(x=.07, y=.11)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(alpha=.22)
    save(fig, folder/'tradeoff.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
    for ax, group in zip(axes, (winners[:1], winners[1:])):
        x = np.arange(len(group))
        bottom = np.zeros(len(group))
        for color, rgb in zip(core.COLOR_NAMES, core.PALETTE):
            amounts = np.array([r[color+'_Sets'] for r in group])
            ax.bar(x, amounts, bottom=bottom, color=rgb/255, label=color, width=.55)
            bottom += amounts
        for i, count in enumerate(bottom):
            ax.annotate(str(int(count)), (i, count), xytext=(0, 4), textcoords='offset points',
                        ha='center', weight='bold')
        ax.set_xticks(x, [f"{r['Lambda']:g}" for r in group])
        ax.set(xlabel='λ', ylabel='Purchased sets', ylim=(0, max(bottom)*1.14))
    axes[0].set_xlim(-1.1, 1.1)
    axes[0].legend(loc='upper right', fontsize=9)
    save(fig, folder/'procurement.png')


def export(folder, model, runs):
    folder.mkdir(parents=True, exist_ok=True)
    rows, winners, boards = [], [], []
    for weight in WEIGHTS:
        group = []
        sub = folder/tag(weight)
        sub.mkdir(exist_ok=True)
        for method in core.METHODS:
            result = runs[method, weight]
            group.append(summarize(model, method, weight, result))
            np.savez_compressed(sub/f'{method}.npz', **{key: result[key] for key in
                                ('slots', 'assignment', 'orientation', 'sets', 'history')})
        rows.extend(group)
        idx = min(range(len(group)), key=lambda i: group[i]['J'])
        row = group[idx]
        winners.append(row)
        solution = runs[core.METHODS[idx], weight]
        board = core.render_solution(model, solution)
        # 按每格实际渲染像素均值复核 RGB MSE。
        pixels = np.asarray(board).reshape(H, core.CELL, W, core.CELL, 3).mean(axis=(1, 3))/255.
        assert np.isclose(((pixels-model.target)**2).mean(), row['RGB_MSE'], atol=1e-12, rtol=0)
        board.save(sub/'Pikachu.png')
        boards.append(board)
        counts, sets = core.stock(solution['assignment'])
        orders = []
        for i, name in enumerate(core.COLOR_NAMES):
            used, bought = int(counts[i].sum()), int(sets[i])*55
            orders.append(dict(Lambda=weight, Method=row['Method'], Color=name, Sets=int(sets[i]),
                               Purchased=bought, Used=used, Leftover=bought-used))
        write_csv(sub/'procurement.csv', orders)
    write_csv(folder/'summary.csv', rows)
    write_csv(folder/'best_by_lambda.csv', winners)
    write_csv(folder/'inventory_comparison.csv', inventory_comparison(model, runs))
    panels(folder, winners, boards)
    tradeoff(folder, rows, winners)


def main(folder):
    model = build_model()
    runs = {}
    for weight in WEIGHTS:
        for method in core.METHODS:
            runs[method, weight] = core.run(model, method, weight, seconds=SECONDS, seed=SEED)
    export(folder, model, runs)
