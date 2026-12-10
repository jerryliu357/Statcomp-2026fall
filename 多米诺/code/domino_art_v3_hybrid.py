"""Domino Art v3: heuristic tiling search + periodic exact Hungarian matching.

Run from any directory:
    python -u domino_art_v3_hybrid.py
    python -u domino_art_v3_hybrid.py --images fudan
    python -u domino_art_v3_hybrid.py --plot-only
    python -u domino_art_v3_hybrid.py --methods hybrid_sa hybrid_ts --force
    python -u domino_art_v3_hybrid.py --self-test
    python -u domino_art_v3_hybrid.py --smoke-test --images fudan

v1/v2 sources and results are read-only inputs. All new outputs live in results/v3.
Completed algorithms are cached independently; unfinished searches restart from
their seed. A cache hit retains its ORIGINAL measured time, not the loading time.
Change CORE_VERSION if search/timing semantics change; plot-only edits need not
invalidate caches. --smoke-test uses a separate subdirectory and reduced budgets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy

# Import shared primitives only; neither old script's main block is executed.
import domino_art_v2_benchmark as v2
from domino_art_v1 import render_domino_art as render_style_a

H, W, K = v2.H, v2.W, v2.K
BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / 'figures'
RESULTS_DIR = BASE_DIR / 'results' / 'v3'
CORE_VERSION = '1.0'
METHODS = ('baseline', 'pure_sa', 'hybrid_sa', 'hybrid_ts')
NAMES = {'baseline': 'Baseline (Hungarian)', 'pure_sa': 'Pure SA',
         'hybrid_sa': 'Hybrid-SA', 'hybrid_ts': 'Hybrid-TS'}
COLORS = {'baseline': 'red', 'pure_sa': 'blue', 'hybrid_sa': 'green', 'hybrid_ts': 'orange'}
IMAGES = {'fudan': 'fudan.jpg', 'einstein': 'einstein.jpg', 'Pikachu': 'Pikachu.png'}
LOG = logging.getLogger('domino_v3')


@dataclass(frozen=True)
class Config:
    method: str
    steps: int = 0
    initial_seed: int = 42
    search_seed: int = 42
    initial_temp: float = 500.0
    final_temp: float = 0.01
    cooling_steps: int = 1_000_000
    rematch_every: int = 0
    rematch_start: int = 0
    rematch_temp: float = 1.0
    candidates: int = 25
    tenure: int = 30
    record_every: int = 10_000
    log_every: int = 100_000


@dataclass
class Result:
    assignment: np.ndarray
    orientation: np.ndarray
    tiles: np.ndarray
    best_mse: float
    total_time: float
    times: np.ndarray
    best_history: np.ndarray
    events: list[dict] = field(default_factory=list)
    cached: bool = False
    measured_at: str = ''


class Trace:
    """Record all best improvements, heartbeat samples, and solver boundaries."""
    def __init__(self, started, total_cells):
        self.started = started
        self.total_cells = total_cells
        self.times = []
        self.values = []

    def record(self, mse, elapsed=None):
        elapsed = time.perf_counter() - self.started if elapsed is None else elapsed
        # All targets/pips are integers. Remove only accumulated floating error.
        exact_mse = round(mse * self.total_cells) / self.total_cells
        self.times.append(float(elapsed))
        self.values.append(float(exact_mse))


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
        self.current_mse = v2.compute_total_mse(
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
    old = (v2.slot_mse(state.tiles[i], ds[di], target, oi) +
           v2.slot_mse(state.tiles[j], ds[dj], target, oj))
    best, perm, o1, o2 = float('inf'), (di, dj), oi, oj
    for pair in ((di, dj), (dj, di)):
        for ni in (0, 1):
            for nj in (0, 1):
                cost = v2.slot_mse(ns1, ds[pair[0]], target, ni) + v2.slot_mse(ns2, ds[pair[1]], target, nj)
                if cost < best:
                    best, perm, o1, o2 = cost, pair, ni, nj
    return Move('retile', (i, j), (best-old)/target.size, (ns1, ns2, perm, o1, o2))


def propose_move(state, rng, hybrid=False):
    if hybrid:
        u = rng.random()
        op = 2 if u < .60 else (1 if u < .85 else 0)
    else:
        # Same calls/order as v2's np.random seeded stream: 0=Flip, 1=Swap, 2=Re-tile.
        op = rng.randint(3)
    n = len(state.tiles)
    ds, target = state.dominoes, state.target
    if op == 0:
        i = rng.randint(n)
        di, oi = int(state.assignment[i]), int(state.orientation[i])
        old = v2.slot_mse(state.tiles[i], ds[di], target, oi)
        new = v2.slot_mse(state.tiles[i], ds[di], target, 1-oi)
        return Move('flip', (i,), (new-old)/target.size, (1-oi,))
    if op == 1:
        i, j = rng.choice(n, 2, replace=False)
        di, dj = int(state.assignment[i]), int(state.assignment[j])
        oi, oj = int(state.orientation[i]), int(state.orientation[j])
        old = (v2.slot_mse(state.tiles[i], ds[di], target, oi) +
               v2.slot_mse(state.tiles[j], ds[dj], target, oj))
        best, bi, bj = float('inf'), oi, oj
        for ni in (0, 1):
            for nj in (0, 1):
                cost = (v2.slot_mse(state.tiles[i], ds[dj], target, ni) +
                        v2.slot_mse(state.tiles[j], ds[di], target, nj))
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
    mse = v2.compute_total_mse(assignment, orientation, tiles, dominoes, target)
    if expected_mse is not None and not math.isclose(mse, expected_mse, rel_tol=0, abs_tol=1e-8):
        raise AssertionError(f'MSE mismatch: recomputed={mse}, incremental={expected_mse}')
    return mse


def initialize(dominoes, slots, target, seed):
    # The same initial state for all search methods, identical to v2 Pure SA.
    rng = np.random.RandomState(seed)
    return State(dominoes, slots, target, rng.permutation(len(slots)), rng.randint(2, size=len(slots)))


def rematch(state, step, trace, method, temperature=None):
    LOG.info('  [%s] Hungarian START step=%s, current=%.6f, best=%.6f',
             NAMES[method], f'{step:,}', state.current_mse, state.best_mse)
    trace.record(state.best_mse)
    start_time = trace.times[-1]
    before, best_before = state.current_mse, state.best_mse
    # Same exact solver (including orientation minimization) as the v2 Baseline.
    assignment, orientation, total_cost = v2.hungarian_baseline(state.dominoes, state.tiles, state.target)
    after = float(total_cost / state.target.size)
    if after > before + 1e-8:
        raise AssertionError('Exact rematching increased current MSE.')
    state.assignment, state.orientation = assignment, orientation
    state.current_mse = after
    state.remember_best()
    trace.record(state.best_mse)
    end_time = trace.times[-1]
    event = dict(step=step, start_time=start_time, end_time=end_time,
                 duration=end_time-start_time, current_before=before, current_after=after,
                 best_before=round(best_before*state.target.size)/state.target.size,
                 best_after=round(state.best_mse*state.target.size)/state.target.size,
                 temperature=temperature)
    LOG.info('  [%s] Hungarian END   current %.6f -> %.6f; best=%.6f; cost=%.3fs; elapsed=%.2fs',
             NAMES[method], before, after, state.best_mse, event['duration'], end_time)
    return event


def finish(state, trace, events):
    mse = validate_solution(state.best_assignment, state.best_orientation, state.best_tiles,
                            state.dominoes, state.target, state.best_mse)
    trace.record(mse)
    result = Result(state.best_assignment, state.best_orientation, np.asarray(state.best_tiles),
                    mse, trace.times[-1], np.asarray(trace.times), np.asarray(trace.values), events,
                    measured_at=datetime.now().astimezone().isoformat())
    if np.any(np.diff(result.best_history) > 1e-12):
        raise AssertionError('Best MSE history is not monotone.')
    return result


def run_baseline(dominoes, slots, target, config):
    started = time.perf_counter()
    a, o, total = v2.hungarian_baseline(dominoes, slots, target)
    mse = validate_solution(a, o, slots, dominoes, target, total/target.size)
    elapsed = time.perf_counter()-started
    # Baseline is only available once its exact solve has finished.
    return Result(a, o, np.asarray(slots), mse, elapsed, np.array([elapsed]), np.array([mse]),
                  measured_at=datetime.now().astimezone().isoformat())


def run_sa(dominoes, slots, target, config):
    started = time.perf_counter()
    state = initialize(dominoes, slots, target, config.initial_seed)
    rng = np.random.RandomState(config.search_seed)
    trace = Trace(started, target.size)
    trace.record(state.best_mse)
    events = []
    temperature = config.initial_temp
    cooling = (config.final_temp/config.initial_temp)**(1.0/config.cooling_steps)
    hybrid = config.method == 'hybrid_sa'
    for step in range(1, config.steps+1):
        move = propose_move(state, rng, hybrid=hybrid)
        if move is not None and (move.delta < 0 or rng.random() < np.exp(-move.delta/max(temperature, 1e-12))):
            apply_move(state, move)
        if state.remember_best():
            trace.record(state.best_mse)
        # Pure SA deliberately keeps v2's continuing cooling after step 1,000,000.
        temperature *= cooling
        if (hybrid and step >= config.rematch_start and temperature < config.rematch_temp
                and step % config.rematch_every == 0):
            events.append(rematch(state, step, trace, config.method, temperature))
        elif step % config.record_every == 0:
            trace.record(state.best_mse)
        if step % config.log_every == 0 or step == config.steps:
            LOG.info('  [%s] step %s/%s (%5.1f%%), current=%.6f, best=%.6f, T=%.6g, time=%.2fs',
                     NAMES[config.method], f'{step:,}', f'{config.steps:,}', 100*step/config.steps,
                     state.current_mse, state.best_mse, temperature, time.perf_counter()-started)
    return finish(state, trace, events)


def run_ts(dominoes, slots, target, config):
    started = time.perf_counter()
    state = initialize(dominoes, slots, target, config.initial_seed)
    rng = np.random.RandomState(config.search_seed)
    trace = Trace(started, target.size)
    trace.record(state.best_mse)
    events, tabu_until = [], {}
    for step in range(1, config.steps+1):
        chosen = None
        # 25 proposal attempts per iteration. Invalid 2x2 re-tiles are skipped,
        # just as in v2; they do not silently turn into additional attempts.
        for _ in range(config.candidates):
            move = propose_move(state, rng, hybrid=True)
            if move is None:
                continue
            is_tabu = any(tabu_until.get(i, 0) > step for i in move.affected)
            if is_tabu and state.current_mse + move.delta >= state.best_mse:
                continue
            if chosen is None or move.delta < chosen.delta:
                chosen = move
        if chosen is not None:
            apply_move(state, chosen)
            for i in chosen.affected:
                tabu_until[i] = step + config.tenure + 1
            if state.remember_best():
                trace.record(state.best_mse)
        tabu_until = {i: expiry for i, expiry in tabu_until.items() if expiry > step+1}
        # Check even when no admissible move exists; do not skip scheduled solves.
        if step % config.rematch_every == 0:
            events.append(rematch(state, step, trace, config.method))
            tabu_until.clear()
            LOG.info('  [Hybrid-TS] Tabu table cleared.')
        elif step % config.record_every == 0:
            trace.record(state.best_mse)
        if step % config.log_every == 0 or step == config.steps:
            LOG.info('  [Hybrid-TS] step %s/%s (%5.1f%%), current=%.6f, best=%.6f, time=%.2fs',
                     f'{step:,}', f'{config.steps:,}', 100*step/config.steps,
                     state.current_mse, state.best_mse, time.perf_counter()-started)
    return finish(state, trace, events)


def cache_identity(image_path, target, config):
    return dict(core_version=CORE_VERSION, config=asdict(config), grid=[H, W], k=K,
                jitter=1e-3, quantization_seed=0,
                image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                target_sha256=hashlib.sha256(target.astype('<i8').tobytes()).hexdigest(),
                v2_sha256=hashlib.sha256(Path(v2.__file__).read_bytes()).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), machine=platform.machine())


def cache_paths(folder, name, method):
    stem = folder / 'cache' / f'{name}_{method}'
    return stem.with_suffix('.npz'), stem.with_suffix('.json')


def save_cache(folder, name, method, identity, result):
    array_path, meta_path = cache_paths(folder, name, method)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    array_tmp = array_path.with_suffix('.npz.tmp')
    with array_tmp.open('wb') as stream:
        np.savez_compressed(stream, assignment=result.assignment, orientation=result.orientation,
                            tiles=result.tiles, times=result.times, best_history=result.best_history)
    array_tmp.replace(array_path)
    metadata = dict(identity=identity, best_mse=result.best_mse, total_time=result.total_time,
                    events=result.events, measured_at=result.measured_at,
                    array_sha256=hashlib.sha256(array_path.read_bytes()).hexdigest())
    meta_tmp = meta_path.with_suffix('.json.tmp')
    meta_tmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    meta_tmp.replace(meta_path)


def load_cache(folder, name, method, identity, dominoes, target):
    array_path, meta_path = cache_paths(folder, name, method)
    if not array_path.exists() or not meta_path.exists():
        return None
    try:
        metadata = json.loads(meta_path.read_text(encoding='utf-8'))
        if metadata['identity'] != identity:
            LOG.info('  [Cache stale] %s / %s: input, parameters, or implementation changed.', name, method)
            return None
        if hashlib.sha256(array_path.read_bytes()).hexdigest() != metadata['array_sha256']:
            raise ValueError('Cache array checksum mismatch.')
        with np.load(array_path, allow_pickle=False) as data:
            result = Result(data['assignment'].copy(), data['orientation'].copy(), data['tiles'].copy(),
                            metadata['best_mse'], metadata['total_time'], data['times'].copy(),
                            data['best_history'].copy(), metadata['events'], True, metadata['measured_at'])
        validate_solution(result.assignment, result.orientation, result.tiles, dominoes, target, result.best_mse)
        if (result.times.ndim != 1 or result.times.shape != result.best_history.shape
                or len(result.times) == 0 or not np.isfinite(result.times).all()
                or not np.isfinite(result.best_history).all() or np.any(np.diff(result.times) < 0)
                or np.any(np.diff(result.best_history) > 1e-12)
                or not math.isclose(result.times[-1], result.total_time, abs_tol=1e-9)
                or not math.isclose(result.best_history[-1], result.best_mse, abs_tol=1e-9)):
            raise ValueError('Invalid cached trace.')
        return result
    except (ValueError, KeyError, OSError, AssertionError) as exc:
        LOG.warning('  [Cache invalid] %s / %s: %s', name, method, exc)
        return None


def first_hit(result, threshold):
    hits = np.flatnonzero(result.best_history <= threshold+1e-9)
    return float(result.times[hits[0]]) if len(hits) else None


def save_convergence(results, name, folder):
    # Same default Matplotlib style, figure size, palette and grid as v2.
    fig, ax = plt.subplots(figsize=(10, 5))
    end = max(result.total_time for result in results.values())
    baseline = results['baseline']
    ax.plot([baseline.total_time, end], [baseline.best_mse]*2, color='red', linestyle='--',
            linewidth=1, alpha=.5, label=f'Baseline (final={baseline.best_mse:.4f})')
    ax.plot(baseline.total_time, baseline.best_mse, 'o', color='red', markersize=3, alpha=.6)
    for method in METHODS[1:]:
        result = results[method]
        ax.step(result.times, result.best_history, where='post', linewidth=1.5, color=COLORS[method],
                label=f'{NAMES[method]} (final={result.best_mse:.4f})')
        for event in result.events:
            ax.plot(event['end_time'], event['best_after'], 'o', color=COLORS[method],
                    markerfacecolor='white', markersize=4, markeredgewidth=1, zorder=5)
    target = results['pure_sa'].best_mse
    reference_time = first_hit(results['pure_sa'], target)
    notes = [f'Target: Pure SA final MSE = {target:.4f}']
    for method in ('hybrid_sa', 'hybrid_ts'):
        hit = first_hit(results[method], target)
        notes.append(f'{NAMES[method]}: ' + ('not reached' if hit is None else
                     f'{hit:.2f}s, speedup {reference_time/hit:.2f}x'))
    notes.append('Open circles: Hungarian completion')
    ax.text(.40, .97, '\n'.join(notes), transform=ax.transAxes, va='top', ha='center', fontsize=8,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Best MSE')
    ax.set_title('MSE Convergence vs Time')
    ax.legend(loc='upper right', framealpha=1)
    ax.grid(True, alpha=.3)
    fig.tight_layout()
    fig.savefig(folder/f'convergence_hybrid_{name}.png', dpi=150)
    plt.close(fig)


def save_comparison(results, dominoes, target, name, folder):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes[0, 0].imshow(target/9., cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Quantile Target (0-9)')
    axes[0, 0].axis('off')
    for method, position in zip(METHODS, [(0, 1), (0, 2), (1, 0), (1, 1)]):
        result = results[method]
        rendered = v2.render_dominoes(result.assignment, result.orientation, result.tiles, dominoes, target)
        ax = axes[position]
        ax.imshow(rendered/9., cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{NAMES[method]}\nMSE={result.best_mse:.4f}')
        ax.axis('off')
    axes[1, 2].axis('off')
    fig.tight_layout()
    fig.savefig(folder/f'comparison_hybrid_{name}.png', dpi=200)
    plt.close(fig)
    for method in ('hybrid_sa', 'hybrid_ts'):
        result = results[method]
        # Exact v1 style A: whole-domino outline, shortened center line, 14px cells.
        art = render_style_a(result.assignment, result.orientation, result.tiles, dominoes,
                             target, cell_size=14, style='A')
        art.save(folder/f'domino_art_{method}_{name}.png')


def save_summary(results, name, folder):
    pure = results['pure_sa']
    reference_hit = first_hit(pure, pure.best_mse)
    rows = []
    for method in METHODS:
        result = results[method]
        hit = first_hit(result, pure.best_mse)
        improvement = 100*(pure.best_mse-result.best_mse)/pure.best_mse if pure.best_mse else None
        rows.append({'Algorithm': NAMES[method], 'Final MSE': result.best_mse,
                     'Total Time (s)': result.total_time, 'Improvement vs Pure SA (%)': improvement,
                     'Time to Pure SA final MSE (s)': hit,
                     'Speedup at Pure SA final MSE': reference_hit/hit if hit is not None else None,
                     'Hungarian Calls': len(result.events) if method != 'baseline' else 1,
                     'Reused Cache': result.cached, 'Measured At': result.measured_at})
    with (folder/f'summary_hybrid_{name}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def number(value, digits=4):
        return 'N/A' if value is None else f'{value:.{digits}f}'
    text = [f'## Hybrid Benchmark - {name}', '',
            '| Algorithm | Final MSE | Total Time (s) | Improvement vs Pure SA (%) | Time to SA target (s) | Speedup |',
            '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        text.append('| ' + ' | '.join([row['Algorithm'], number(row['Final MSE']),
                    number(row['Total Time (s)'], 2), number(row['Improvement vs Pure SA (%)'], 2),
                    number(row['Time to Pure SA final MSE (s)'], 2),
                    number(row['Speedup at Pure SA final MSE'], 2)]) + ' |')
    text += ['', f'Time-to-target threshold: Pure SA final MSE = {pure.best_mse:.10f}.',
             'N/A in time/speedup columns means the target was not reached; values below 1 mean slower.',
             'Improvement = 100 * (Pure SA MSE - method MSE) / Pure SA MSE; negative means worse.',
             'Times include initialization, search and exact matching, but exclude shared image preprocessing, plotting and file I/O.',
             'Cached results retain original measurements. These are single-seed runs, not statistical averages.', '',
             '| Algorithm | Measurement timestamp | Loaded from cache |', '|---|---|---|']
    for row in rows:
        text.append(f"| {row['Algorithm']} | {row['Measured At']} | {row['Reused Cache']} |")
    (folder/f'summary_hybrid_{name}.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    event_fields = ['Algorithm', 'step', 'start_time', 'end_time', 'duration', 'current_before',
                    'current_after', 'best_before', 'best_after', 'temperature']
    with (folder/f'rematching_hybrid_{name}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=event_fields)
        writer.writeheader()
        for method in ('hybrid_sa', 'hybrid_ts'):
            for event in results[method].events:
                writer.writerow({'Algorithm': NAMES[method], **event})
    LOG.info('\n  %-23s %12s %12s %14s', 'Algorithm', 'Final MSE', 'Time (s)', 'Improvement %')
    for row in rows:
        LOG.info('  %-23s %12.6f %12.2f %14s', row['Algorithm'], row['Final MSE'],
                 row['Total Time (s)'], number(row['Improvement vs Pure SA (%)'], 2))


def run_image(name, args, configs, folder):
    image_path = FIGURES_DIR/IMAGES[name]
    if not image_path.is_file():
        raise FileNotFoundError(f'Input image not found: {image_path}')
    LOG.info('\n%s\nImage: %s\n%s', '='*65, name, '='*65)
    target = v2.quantile_quantize(v2.load_image(str(image_path)))
    if not np.array_equal(np.bincount(target.ravel(), minlength=10), np.full(10, 11*K)):
        raise AssertionError('Unexpected quantile histogram.')
    dominoes, slots = v2.generate_dominoes(K), v2.build_horizontal_slots(H, W)
    results, identities = {}, {}
    for method in METHODS:
        identities[method] = cache_identity(image_path, target, configs[method])
        cached = load_cache(folder, name, method, identities[method], dominoes, target)
        if cached is not None:
            results[method] = cached
    missing = [method for method in METHODS if method not in results and
               (args.plot_only or method not in args.methods)]
    if missing:
        raise ValueError(f'Missing matching cache for {name}: {", ".join(missing)}. '
                         'Run these methods first (or run without --methods/--plot-only).')
    for index, method in enumerate(METHODS, 1):
        if method in results and not (args.force and method in args.methods):
            cached = results[method]
            LOG.info('[%d/4] CACHE %s: MSE=%.6f, original time=%.2fs, measured=%s',
                     index, NAMES[method], cached.best_mse, cached.total_time, cached.measured_at)
            continue
        config = configs[method]
        LOG.info('[%d/4] RUN %s: %s', index, NAMES[method], json.dumps(asdict(config)))
        runner = run_baseline if method == 'baseline' else (run_ts if method == 'hybrid_ts' else run_sa)
        result = runner(dominoes, slots, target, config)
        # Persist immediately; Ctrl+C in a later method cannot lose completed runs.
        save_cache(folder, name, method, identities[method], result)
        results[method] = result
        LOG.info('[%d/4] DONE %s: best=%.6f, time=%.2fs; cache saved.',
                 index, NAMES[method], result.best_mse, result.total_time)
    LOG.info('[Saving] Figures, domino art and summary for %s ...', name)
    save_convergence(results, name, folder)
    save_comparison(results, dominoes, target, name, folder)
    save_summary(results, name, folder)
    LOG.info('[Saved] %s', folder)


def build_configs(args):
    shared = dict(initial_seed=args.seed, search_seed=args.seed)
    return {
        'baseline': Config('baseline', **shared),
        'pure_sa': Config('pure_sa', steps=args.sa_steps, **shared),
        'hybrid_sa': Config('hybrid_sa', steps=args.hybrid_sa_steps,
                            cooling_steps=args.hybrid_sa_steps,
                            rematch_every=args.sa_rematch_every, rematch_start=args.sa_rematch_start,
                            rematch_temp=args.sa_rematch_temp, **shared),
        'hybrid_ts': Config('hybrid_ts', steps=args.hybrid_ts_steps, initial_seed=args.seed,
                            search_seed=args.ts_seed, rematch_every=args.ts_rematch_every,
                            candidates=args.ts_candidates, tenure=args.tenure,
                            record_every=1_000, log_every=10_000),
    }


def self_test():
    """Fast correctness tests; no benchmark files/caches are produced."""
    dominoes = v2.generate_dominoes(K)
    slots = v2.build_horizontal_slots(H, W)
    target = v2.quantile_quantize(v2.load_image(str(FIGURES_DIR/'fudan.jpg')))
    for seed, initial_temp in ((42, 500.0), (7, 500.0), (42, .01)):
        initial = np.random.RandomState(seed)
        a, o = initial.permutation(len(slots)), initial.randint(2, size=len(slots))
        reference = v2.sa_optimize(dominoes, slots, target, a, o, n_iters=4_000, init_temp=initial_temp, seed=seed)
        tested = run_sa(dominoes, slots, target, Config('pure_sa', steps=4_000,
                        initial_seed=seed, search_seed=seed, initial_temp=initial_temp))
        assert np.array_equal(reference[0], tested.assignment)
        assert np.array_equal(reference[1], tested.orientation)
        assert np.array_equal(reference[2], tested.tiles)
        assert abs(reference[3]-tested.best_mse) < 1e-8
    LOG.info('[PASS] Pure SA matches v2 best state in three 4,000-step runs (hot and cold).')
    state = initialize(dominoes, slots, target, 42)
    original_tiles = state.tiles[:]
    for _ in range(2):
        move = retile_move(state, 0, 0)
        assert move is not None
        apply_move(state, move)
        validate_solution(state.assignment, state.orientation, state.tiles, dominoes, target, state.current_mse)
        for i, (r1, c1, r2, c2) in enumerate(state.tiles):
            assert state.tile_map[r1, c1] == state.tile_map[r2, c2] == i
    assert state.tiles == original_tiles
    rng = np.random.RandomState(19)
    for _ in range(200):
        move = propose_move(state, rng, hybrid=True)
        if move is not None:
            apply_move(state, move)
            validate_solution(state.assignment, state.orientation, state.tiles, dominoes, target, state.current_mse)
    before = state.current_mse
    a, o, cost = v2.hungarian_baseline(dominoes, state.tiles, target)
    assert cost/target.size <= before+1e-8
    validate_solution(a, o, state.tiles, dominoes, target, cost/target.size)
    LOG.info('[PASS] Both re-tile directions, tile map, incremental MSE and exact rematching.')
    schedule = [step for step in range(150_000, 1_500_001, 150_000)
                if step >= 600_000 and 500*(.01/500)**(step/1_500_000) < 1]
    assert schedule == [900_000, 1_050_000, 1_200_000, 1_350_000, 1_500_000]
    LOG.info('[PASS] Default Hybrid-SA Hungarian schedule: %s', schedule)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images', nargs='+', choices=list(IMAGES), default=list(IMAGES))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS),
                        help='Methods allowed to run; other methods require matching completed caches.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--force', action='store_true', help='Recompute selected methods even if cached.')
    mode.add_argument('--plot-only', action='store_true', help='Require completed matching caches; run no algorithms.')
    parser.add_argument('--self-test', action='store_true', help='Check correctness without writing experiment results.')
    parser.add_argument('--smoke-test', action='store_true', help='Small budgets; outputs isolated in results/v3/smoke_test.')
    parser.add_argument('--seed', type=int, default=42, help='Shared initialization and SA search seed.')
    parser.add_argument('--ts-seed', type=int, default=99)
    parser.add_argument('--sa-steps', type=int, default=2_000_000)
    parser.add_argument('--hybrid-sa-steps', type=int, default=1_500_000)
    parser.add_argument('--hybrid-ts-steps', type=int, default=150_000)
    parser.add_argument('--sa-rematch-every', type=int, default=150_000)
    parser.add_argument('--sa-rematch-start', type=int, default=600_000)
    parser.add_argument('--sa-rematch-temp', type=float, default=1.0)
    parser.add_argument('--ts-rematch-every', type=int, default=30_000)
    parser.add_argument('--ts-candidates', type=int, default=25)
    parser.add_argument('--tenure', type=int, default=30)
    args = parser.parse_args()
    for key in ('sa_steps', 'hybrid_sa_steps', 'hybrid_ts_steps', 'sa_rematch_every',
                'ts_rematch_every', 'ts_candidates', 'tenure'):
        if getattr(args, key) <= 0:
            parser.error(f'--{key.replace("_", "-")} must be positive.')
    if args.sa_rematch_start < 0 or not (0 < args.sa_rematch_temp < float('inf')):
        parser.error('Rematching start must be nonnegative and temperature must be finite and positive.')
    if any(seed < 0 or seed >= 2**32 for seed in (args.seed, args.ts_seed)):
        parser.error('Seeds must lie between 0 and 2**32-1.')
    if args.smoke_test:
        args.sa_steps, args.hybrid_sa_steps, args.hybrid_ts_steps = 2_000, 3_000, 150
        args.sa_rematch_every, args.sa_rematch_start, args.sa_rematch_temp = 600, 1_200, 1.0
        args.ts_rematch_every = 30
    return args


def main():
    args = parse_args()
    folder = RESULTS_DIR / 'smoke_test' if args.smoke_test else RESULTS_DIR
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter('%(message)s'))
    LOG.addHandler(console)
    if args.self_test:
        self_test()
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'logs').mkdir(exist_ok=True)
    log_path = folder/'logs'/f'run_{datetime.now():%Y%m%d_%H%M%S_%f}.log'
    handler = logging.FileHandler(log_path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    LOG.addHandler(handler)
    LOG.info('Domino Art v3 | grid=%sx%s | K=%s | mode=%s', H, W, K,
             'SMOKE TEST (not a full benchmark)' if args.smoke_test else 'FULL BENCHMARK')
    LOG.info('Output: %s\nLive log: %s', folder, log_path)
    LOG.info('Cache enabled; --force reruns selected methods. --plot-only never starts searches.')
    LOG.info('Re-tile / Swap / Flip = 60% / 25% / 15% for hybrids; Pure SA unchanged from v2.')
    configs = build_configs(args)
    try:
        for name in args.images:
            run_image(name, args, configs, folder)
    except KeyboardInterrupt:
        LOG.warning('\nInterrupted. Completed algorithm caches are safe; rerun the same command to continue.')
        return 130
    except Exception:
        LOG.exception('Run failed. See the log above; completed caches are preserved.')
        return 1
    LOG.info('\nAll requested images finished. Results: %s', folder)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
