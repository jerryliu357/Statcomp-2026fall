"""Einstein edge-aware domino experiment; ordinary references come from v3.

python -X utf8 -u code/domino_art_v4_edge.py
python -X utf8 -u code/domino_art_v4_edge.py --plot-only
python -X utf8 -u code/domino_art_v4_edge.py --strength 2
python -X utf8 -u code/domino_art_v4_edge.py --self-test

Default: lambda=4, E>0.3, three independent workers. --workers 1 runs serially.
--force recomputes weighted searches. --smoke-test uses isolated small budgets.
Old code/results and the color experiment are untouched.
"""
import argparse
import csv
import hashlib
import itertools
import json
import logging
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import sobel

import domino_art_v4_common as core
import matplotlib.pyplot as plt

v3 = core.v3
METHODS = ('pure_sa', 'hybrid_sa', 'hybrid_ts')
ROOT = v3.BASE_DIR / 'results' / 'v4' / 'edge' / 'einstein'
IMAGE_PATH = v3.FIGURES_DIR / 'einstein.jpg'
FACE_ROI = (9, 24, 12, 33)  # rows, columns of the fixed 40x44 target; identical for all methods


def inputs(strength):
    gray = v3.v2.load_image(str(IMAGE_PATH))
    target = v3.v2.quantile_quantize(gray)
    luminance = gray/255.
    magnitude = np.hypot(sobel(luminance, axis=0, mode='reflect'),
                         sobel(luminance, axis=1, mode='reflect'))
    maximum = float(magnitude.max())
    edges = magnitude/maximum if maximum > 0 else np.zeros_like(magnitude)
    weights = 1+strength*edges
    dominoes = v3.v2.generate_dominoes(v3.K)
    slots = v3.v2.build_horizontal_slots(v3.H, v3.W)
    return gray, target, edges, weights, dominoes, slots


def references(target, dominoes):
    results, configs = {}, {}
    for method in METHODS:
        _, path = v3.cache_paths(v3.RESULTS_DIR, 'einstein', method)
        metadata = json.loads(path.read_text(encoding='utf-8'))
        config = v3.Config(**metadata['identity']['config'])
        identity = v3.cache_identity(IMAGE_PATH, target, config)
        result = v3.load_cache(v3.RESULTS_DIR, 'einstein', method, identity, dominoes, target)
        if result is None:
            raise RuntimeError(f'A valid ordinary v3 cache is required: {method}')
        results[method], configs[method] = result, config
    return results, configs


def weighted_config(original, mean_weight, smoke):
    config = original
    if smoke:
        if config.method == 'pure_sa':
            config = replace(config, steps=2_000)
        elif config.method == 'hybrid_sa':
            config = replace(config, steps=3_000, cooling_steps=3_000, rematch_start=1_200, rematch_every=600)
        else:
            config = replace(config, steps=150, rematch_every=30)
    if config.method != 'hybrid_ts':
        config = replace(config, initial_temp=config.initial_temp*mean_weight,
                         final_temp=config.final_temp*mean_weight,
                         rematch_temp=config.rematch_temp*mean_weight)
    return config


def output_folder(args):
    root = ROOT / 'smoke_test' if args.smoke_test else ROOT
    return root / ('lambda_'+format(args.strength, 'g').replace('.', '_'))


def identity(args, config, target, weights):
    result = v3.cache_identity(IMAGE_PATH, target, config)
    result.update(v4_core_version=core.CORE_VERSION,
                  v4_core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  weight_sha256=hashlib.sha256(weights.astype('<f8').tobytes()).hexdigest(),
                  strength=args.strength, gradient='sobel_raw_resized_gray_reflect_maxnorm',
                  optimization_objective='sum(weights * squared_error) / N',
                  execution_mode='serial' if args.workers == 1 else f'parallel_max_{args.workers}')
    return result


def save_result(folder, method, ident, result):
    directory = folder/'cache'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'{method}.npz'
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, assignment=result.assignment, orientation=result.orientation,
                            tiles=result.tiles, steps=result.steps, times=result.times, objectives=result.objectives)
    temporary.replace(path)
    metadata = dict(identity=ident, best_objective=result.best_objective, total_time=result.total_time,
                    events=result.events, measured_at=result.measured_at,
                    array_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    meta_path = path.with_suffix('.json')
    temporary = meta_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    temporary.replace(meta_path)


def load_result(folder, method, ident, model):
    path = folder/'cache'/f'{method}.npz'
    meta_path = path.with_suffix('.json')
    if not path.exists() or not meta_path.exists():
        return None
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    if metadata['identity'] != ident:
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['array_sha256']:
        raise ValueError(f'Cache checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as data:
        result = core.SearchResult(data['assignment'].copy(), data['orientation'].copy(), data['tiles'].copy(),
                                   metadata['best_objective'], metadata['total_time'], data['steps'].copy(),
                                   data['times'].copy(), data['objectives'].copy(), metadata['events'], metadata['measured_at'])
    core.validate(model, result.assignment, result.orientation, result.tiles, result.best_objective)
    if (len(result.times) == 0 or result.times.shape != result.objectives.shape
            or result.steps.shape != result.times.shape or not np.isfinite(result.times).all()
            or not np.isfinite(result.objectives).all() or np.any(np.diff(result.times)<0)
            or np.any(np.diff(result.steps)<0) or np.any(np.diff(result.objectives)>1e-8)
            or not math.isclose(result.objectives[-1], result.best_objective, abs_tol=1e-8)
            or not math.isclose(result.times[-1], result.total_time, abs_tol=1e-8)):
        raise ValueError(f'Invalid floating-point history: {path}')
    return result


def evaluate(result, target, weights, edge_mask, dominoes):
    rendered = v3.v2.render_dominoes(result.assignment, result.orientation, result.tiles, dominoes, target)
    errors = (rendered-target)**2
    return dict(Full_MSE=float(errors.mean()),
                Edge_MSE=float(errors[edge_mask].mean()) if edge_mask.any() else None,
                Nonedge_MSE=float(errors[~edge_mask].mean()) if (~edge_mask).any() else None,
                Weighted_MSE=float(np.sum(weights*errors)/weights.sum()),
                Raw_Weighted_Objective=float(np.mean(weights*errors)))


def worker(args):
    folder = output_folder(args)
    (folder/'logs').mkdir(parents=True, exist_ok=True)
    log_path = folder/'logs'/f'{args.worker}_{datetime.now():%Y%m%d_%H%M%S_%f}.log'
    core.LOG.setLevel(logging.INFO)
    core.LOG.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding='utf-8')):
        handler.setFormatter(logging.Formatter(f'[{args.worker}] %(message)s'))
        core.LOG.addHandler(handler)
    _, target, edges, weights, dominoes, slots = inputs(args.strength)
    _, originals = references(target, dominoes)
    config = weighted_config(originals[args.worker], float(weights.mean()), args.smoke_test)
    model = core.WeightedMSE(target, weights, dominoes)
    ident = identity(args, config, target, weights)
    result = None if args.force else load_result(folder, args.worker, ident, model)
    started = datetime.now().astimezone().isoformat()
    core.LOG.info('START PID=%s; strength=%s; mean weight=%.6f; config=%s',
                  os.getpid(), args.strength, model.mean_weight, json.dumps(asdict(config)))
    cached = result is not None
    if result is None:
        result = core.run_search(model, slots, config)
        save_result(folder, args.worker, ident, result)
    metrics = evaluate(result, target, weights, edges>args.edge_threshold, dominoes)
    context = dict(method=args.worker, pid=os.getpid(), started_at=started,
                   finished_at=datetime.now().astimezone().isoformat(), measured_at=result.measured_at,
                   cache_reused=cached, execution_mode=ident['execution_mode'], metrics=metrics,
                   parameters=asdict(config), total_time=result.total_time,
                   timing_note='Parallel elapsed times include contention; no serial speedup comparison.')
    (folder/'cache'/f'{args.worker}_execution.json').write_text(json.dumps(context, indent=2), encoding='utf-8')
    core.LOG.info('DONE cached=%s; global MSE=%.6f; edge MSE=%s; weighted MSE=%.6f; elapsed=%.2fs',
                  cached, metrics['Full_MSE'], metrics['Edge_MSE'], metrics['Weighted_MSE'], result.total_time)


def save_diagnostics(folder, gray, target, edges, weights, mask, strength):
    np.savez_compressed(folder/'edge_inputs_einstein.npz', gray=gray, target=target, edges=edges, weights=weights, edge_mask=mask)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(gray/255, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Resized Grayscale Target')
    im = axes[1].imshow(edges, cmap='magma', vmin=0, vmax=1)
    axes[1].set_title('Normalized Sobel Magnitude E')
    fig.colorbar(im, ax=axes[1], fraction=.046)
    im = axes[2].imshow(weights, cmap='viridis', vmin=1, vmax=max(1+strength, 1.01))
    axes[2].set_title(f'Weights = 1 + {strength:g} E')
    fig.colorbar(im, ax=axes[2], fraction=.046)
    axes[3].imshow(gray/255, cmap='gray', vmin=0, vmax=1)
    overlay = np.zeros((*mask.shape, 4)); overlay[mask] = [1, 0, 0, .6]
    axes[3].imshow(overlay)
    axes[3].set_title(f'Evaluation Edge Mask ({int(mask.sum())}/{mask.size})')
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(folder/'edge_diagnostics_einstein.png', dpi=180)
    plt.close(fig)


def save_comparisons(folder, all_results, scores, target, dominoes):
    images = {}
    for objective in ('ordinary', 'weighted'):
        for method in METHODS:
            result = all_results[objective][method]
            image = v3.render_style_a(result.assignment, result.orientation, result.tiles, dominoes,
                                     target, cell_size=14, style='A')
            image.save(folder/f'domino_art_{objective}_{method}_einstein.png')
            images[objective, method] = image
    for kind in ('gray', 'domino', 'detail'):
        fig, axes = plt.subplots(2, 3, figsize=(18, 13) if kind != 'detail' else (15, 10),
                                 layout='constrained')
        for row, objective in enumerate(('ordinary', 'weighted')):
            for col, method in enumerate(METHODS):
                result = all_results[objective][method]
                values = scores[objective, method]
                ax = axes[row, col]
                if kind == 'gray':
                    rendered = v3.v2.render_dominoes(result.assignment, result.orientation, result.tiles, dominoes, target)
                    ax.imshow(rendered/9, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
                else:
                    image = images[objective, method]
                    if kind == 'detail':
                        r0, r1, c0, c1 = FACE_ROI
                        image = image.crop((c0*14, r0*14, c1*14, r1*14))
                    ax.imshow(image, interpolation='nearest')
                edge = 'N/A' if values['Edge_MSE'] is None else f"{values['Edge_MSE']:.4f}"
                ax.set_title(f'{v3.NAMES[method]} - {objective.title()}\nMSE={values["Full_MSE"]:.4f} | Edge MSE={edge}')
                ax.axis('off')
        if kind == 'detail':
            fig.suptitle('Same Face Region: Eyes, Nose and Moustache (Edge MSE refers to full edge mask)')
        name = {'gray': 'comparison_edge_einstein.png', 'domino': 'comparison_domino_edge_einstein.png',
                'detail': 'details_domino_edge_einstein.png'}[kind]
        fig.savefig(folder/name, dpi=200)
        plt.close(fig)


def save_metric_plot(folder, scores):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(METHODS))
    for ax, metric, title in zip(axes, ['Full_MSE', 'Edge_MSE', 'Weighted_MSE'],
                                ['Full-image MSE', 'Edge-region MSE', 'Normalized Weighted MSE']):
        for offset, objective, color in [(-.18, 'ordinary', 'blue'), (.18, 'weighted', 'green')]:
            values = [scores[objective, m][metric] for m in METHODS]
            if any(v is None for v in values):
                ax.text(.5, .5, 'No pixels in edge mask', ha='center', transform=ax.transAxes)
                continue
            bars = ax.bar(x+offset, values, width=.36, color=color, alpha=.7, label=objective.title())
            ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
        ax.set_xticks(x, [v3.NAMES[m] for m in METHODS])
        ax.set_ylabel('MSE'); ax.set_title(title)
        ax.grid(True, axis='y', alpha=.3); ax.set_axisbelow(True)
        ax.margins(y=.16)
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder/'metrics_edge_einstein.png', dpi=180)
    plt.close(fig)


def save_convergence(folder, results, scores, mean_weight, execution):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, method in zip(axes, METHODS):
        result = results[method]
        ax.step(result.times, result.objectives/mean_weight, where='post', color=v3.COLORS[method],
                linewidth=1.5, label='Edge-weighted search')
        ax.axhline(scores['ordinary', method]['Weighted_MSE'], color='red', linestyle='--',
                   linewidth=1, alpha=.6, label='Ordinary final solution, re-evaluated')
        for event in result.events:
            ax.plot(event['end_time'], event['best_after']/mean_weight, 'o', color=v3.COLORS[method],
                    markerfacecolor='white', markersize=4)
        ax.set_title(v3.NAMES[method])
        ax.set_xlabel('Time (s; weighted '+execution+')')
        ax.set_ylabel('Best Weighted MSE (normalized)')
        ax.grid(True, alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/'convergence_edge_einstein.png', dpi=150)
    plt.close(fig)


def summarize(args):
    folder = output_folder(args)
    gray, target, edges, weights, dominoes, _ = inputs(args.strength)
    mask = edges>args.edge_threshold
    refs, configs = references(target, dominoes)
    model = core.WeightedMSE(target, weights, dominoes)
    weighted = {}
    for method in METHODS:
        config = weighted_config(configs[method], model.mean_weight, args.smoke_test)
        result = load_result(folder, method, identity(args, config, target, weights), model)
        if result is None:
            raise RuntimeError(f'Missing matching weighted cache: {method}')
        weighted[method] = result
    all_results = dict(ordinary=refs, weighted=weighted)
    scores = {(objective, method): evaluate(results[method], target, weights, mask, dominoes)
              for objective, results in all_results.items() for method in METHODS}
    execution = 'serial' if args.workers == 1 else 'parallel'
    rows = []
    for method in METHODS:
        for objective in ('ordinary', 'weighted'):
            result = all_results[objective][method]
            values, reference = scores[objective, method], scores['ordinary', method]
            improvement = None if not reference['Edge_MSE'] else 100*(reference['Edge_MSE']-values['Edge_MSE'])/reference['Edge_MSE']
            rows.append(dict(Algorithm=v3.NAMES[method], Optimized_Objective=objective,
                             Weight_Strength=args.strength, Edge_Threshold=args.edge_threshold,
                             Edge_Pixels=int(mask.sum()), **values,
                             Edge_Improvement_vs_Ordinary_pct=improvement,
                             Global_MSE_Change_pct=100*(values['Full_MSE']-reference['Full_MSE'])/reference['Full_MSE'],
                             Total_Time_s=result.total_time,
                             Timing_Mode='v3_serial_cached' if objective == 'ordinary' else execution,
                             Measured_At=result.measured_at))
    with (folder/'summary_edge_einstein.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (folder/'summary_edge_einstein.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    text = ['## Einstein: ordinary vs edge-weighted objectives', '',
            '| Algorithm | Optimized objective | Full MSE | Edge MSE | Weighted MSE | Edge improvement (%) | Time (s) |',
            '|---|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return 'N/A' if value is None else f'{value:.4f}'
    for row in rows:
        text.append('| '+' | '.join([row['Algorithm'], row['Optimized_Objective'], fmt(row['Full_MSE']),
                    fmt(row['Edge_MSE']), fmt(row['Weighted_MSE']), fmt(row['Edge_Improvement_vs_Ordinary_pct']),
                    f"{row['Total_Time_s']:.2f}"])+' |')
    text += ['', f'Weights: w = 1 + {args.strength:g} E; mean(w) = {model.mean_weight:.8f}.',
             f'Edge mask: E > {args.edge_threshold:g}, {int(mask.sum())}/{mask.size} pixels; same mask for all solutions.',
             'E is computed with Sobel on resized raw grayscale, before quantile quantization or jitter.',
             'Optimization J = sum(w * error^2) / N. Reported weighted MSE = sum(w * error^2) / sum(w).',
             'All final metrics are re-evaluated on the identical quantile target; solutions are selected by their own optimized objective.',
             'SA temperatures AND the Hybrid-SA temperature gate are multiplied by mean(w); budgets and random seeds match v3.',
             'Ordinary results are cached v3 references. Weighted times may include concurrent CPU contention; no serial speedup is claimed.',
             'One fixed seed per method; these results do not establish statistical significance.',
             f'Face detail crop (r0, r1, c0, c1): {FACE_ROI}.', '']
    if args.smoke_test:
        text.insert(2, '**SMOKE TEST: reduced weighted budgets; not a valid performance comparison.**\n')
    (folder/'summary_edge_einstein.md').write_text('\n'.join(text), encoding='utf-8')
    event_fields = ['Algorithm', 'step', 'start_time', 'end_time', 'duration', 'current_before', 'current_after',
                    'best_before', 'best_after', 'temperature']
    with (folder/'rematching_edge_einstein.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=event_fields); writer.writeheader()
        for method in METHODS:
            for event in weighted[method].events:
                writer.writerow({'Algorithm': v3.NAMES[method], **event})
    save_diagnostics(folder, gray, target, edges, weights, mask, args.strength)
    save_comparisons(folder, all_results, scores, target, dominoes)
    save_metric_plot(folder, scores)
    save_convergence(folder, weighted, scores, model.mean_weight, execution)
    print('\nAlgorithm       Objective     Full MSE    Edge MSE    Weighted MSE    Edge improvement', flush=True)
    for row in rows:
        print(f"{row['Algorithm']:<15} {row['Optimized_Objective']:<12} {row['Full_MSE']:9.5f}  "
              f"{fmt(row['Edge_MSE']):>10}  {row['Weighted_MSE']:12.5f}  {fmt(row['Edge_Improvement_vs_Ordinary_pct'])}%", flush=True)
    print('Saved:', folder, flush=True)


def self_test():
    _, target, edges, weights, dominoes, slots = inputs(4)
    unit = core.WeightedMSE(target, np.ones_like(weights), dominoes)
    tests = [v3.Config('pure_sa', steps=4_000), v3.Config('pure_sa', steps=4_000, initial_temp=.01),
             v3.Config('hybrid_sa', steps=4_000, cooling_steps=4_000, rematch_every=1_000, rematch_start=1_000),
             v3.Config('hybrid_ts', steps=150, search_seed=99, rematch_every=50, record_every=10)]
    for config in tests:
        runner = v3.run_ts if config.method == 'hybrid_ts' else v3.run_sa
        reference = runner(dominoes, slots, target, config)
        tested = core.run_search(unit, slots, config)
        assert np.array_equal(reference.assignment, tested.assignment), config
        assert np.array_equal(reference.orientation, tested.orientation), config
        assert np.array_equal(reference.tiles, tested.tiles), config
        assert abs(reference.best_mse-tested.best_objective)<1e-8
    print('[PASS] Unit weights reproduce v3 Pure SA (hot/cold), Hybrid-SA and Hybrid-TS states.', flush=True)
    model = core.WeightedMSE(target, weights, dominoes)
    state = core.State(model, slots, 42)
    original = state.tiles[:]
    for _ in range(2):
        move = core.retile_move(state, 0, 0); assert move is not None
        v3.apply_move(state, move)
        core.validate(model, state.assignment, state.orientation, state.tiles, state.current_mse)
        for i, (r1, c1, r2, c2) in enumerate(state.tiles):
            assert state.tile_map[r1, c1] == state.tile_map[r2, c2] == i
    assert state.tiles == original
    rng = np.random.RandomState(17)
    for _ in range(100):
        move = core.propose_move(state, rng, True)
        if move is not None:
            v3.apply_move(state, move)
            core.validate(model, state.assignment, state.orientation, state.tiles, state.current_mse)
    tiny = core.WeightedMSE(np.array([[8, 2], [1, 7]]), np.array([[1., 5.], [3., 2.]]), [(0, 9), (3, 6)])
    small_slots = [(0, 0, 0, 1), (1, 0, 1, 1)]
    exhaustive = min(tiny.total(np.array(p), np.array(o), small_slots)
                     for p in itertools.permutations(range(2)) for o in itertools.product((0, 1), repeat=2))
    a, o, score = tiny.exact_match(small_slots)
    assert math.isclose(score, exhaustive, abs_tol=1e-12)
    core.validate(tiny, a, o, small_slots, score)
    assert not math.isclose(state.current_mse*target.size, round(state.current_mse*target.size), abs_tol=1e-8, rel_tol=0)
    cfg = weighted_config(v3.Config('hybrid_sa', steps=1_500_000, cooling_steps=1_500_000,
                          rematch_every=150_000, rematch_start=600_000), model.mean_weight, False)
    scheduled = [s for s in range(150_000, 1_500_001, 150_000)
                 if s>=cfg.rematch_start and cfg.initial_temp*(cfg.final_temp/cfg.initial_temp)**(s/cfg.cooling_steps)<cfg.rematch_temp]
    assert scheduled == [900_000, 1_050_000, 1_200_000, 1_350_000, 1_500_000]
    assert int((edges>.3).sum()) == 215
    print('[PASS] Weighted deltas, both re-tile directions, exhaustive exact matching, floating objectives and scaled schedule.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--strength', type=float, default=4.)
    parser.add_argument('--edge-threshold', type=float, default=.3)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--force', action='store_true')
    mode.add_argument('--plot-only', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--worker', choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.strength) or args.strength<0 or not 0<=args.edge_threshold<1:
        parser.error('Strength must be finite and nonnegative; edge threshold must lie in [0,1).')
    if args.self_test:
        self_test(); return
    if args.worker:
        worker(args); return
    folder = output_folder(args)
    folder.mkdir(parents=True, exist_ok=True)
    gray, target, edges, weights, dominoes, _ = inputs(args.strength)
    _, configs = references(target, dominoes)  # fail before spawning if references are missing
    model = core.WeightedMSE(target, weights, dominoes)
    print(f'Einstein edge experiment: lambda={args.strength:g}, edge pixels={int((edges>args.edge_threshold).sum())}, '
          f'mean weight={model.mean_weight:.6f}, max workers={args.workers}', flush=True)
    if args.smoke_test:
        print('SMOKE TEST: reduced budgets; results isolated from the full experiment.', flush=True)
    pending = []
    for method in METHODS:
        config = weighted_config(configs[method], model.mean_weight, args.smoke_test)
        cached = load_result(folder, method, identity(args, config, target, weights), model)
        if cached is None or args.force:
            pending.append(method)
    if args.plot_only and pending:
        raise RuntimeError(f'Matching weighted caches missing: {pending}')
    processes, running, manifest = [], [], []
    try:
        while pending or running:
            while pending and len(running)<args.workers:
                method = pending.pop(0)
                command = [sys.executable, '-X', 'utf8', '-B', '-u', str(Path(__file__).resolve()),
                           '--worker', method, '--strength', str(args.strength), '--edge-threshold', str(args.edge_threshold),
                           '--workers', str(args.workers)]
                if args.force: command.append('--force')
                if args.smoke_test: command.append('--smoke-test')
                process = subprocess.Popen(command, stdout=sys.stdout, stderr=sys.stderr,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                processes.append(process); running.append((method, process))
                manifest.append(dict(method=method, pid=process.pid, launched_at=datetime.now().astimezone().isoformat()))
                print(f'Started {method}, PID={process.pid}', flush=True)
            for method, process in running[:]:
                code = process.poll()
                if code is not None:
                    running.remove((method, process))
                    if code != 0: raise RuntimeError(f'{method} failed with exit code {code}; completed caches are safe.')
            if running: time.sleep(.2)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate(); process.wait()
    if manifest:
        path = folder/f'launch_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    summarize(args)


if __name__ == '__main__':
    main()
