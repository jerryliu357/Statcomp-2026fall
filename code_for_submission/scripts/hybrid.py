"""固定密铺精确分配、模拟退火与两种定期重匹配算法。"""
import logging
import time
from dataclasses import dataclass, field

import numpy as np

import domino_core as core
from domino_core import IMAGES, apply_move, initialize, propose_move, validate_solution
from reporting import comparisons, convergence, write_csv

NAMES = {'baseline': 'Baseline (Hungarian)', 'pure_sa': 'Pure SA',
         'hybrid_sa': 'Hybrid-SA', 'hybrid_ts': 'Hybrid-TS'}

LOG = logging.getLogger('hybrid')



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


def rematch(state, step, trace, method, temperature=None):
    LOG.info('  [%s] Hungarian START step=%s, current=%.6f, best=%.6f',
             NAMES[method], f'{step:,}', state.current_mse, state.best_mse)
    trace.record(state.best_mse)
    start_time = trace.times[-1]
    before, best_before = state.current_mse, state.best_mse
    assignment, orientation, total_cost = core.hungarian_baseline(state.dominoes, state.tiles, state.target)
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
                    mse, trace.times[-1], np.asarray(trace.times), np.asarray(trace.values), events)
    if np.any(np.diff(result.best_history) > 1e-12):
        raise AssertionError('Best MSE history is not monotone.')
    return result


def run_baseline(dominoes, slots, target, config):
    started = time.perf_counter()
    a, o, total = core.hungarian_baseline(dominoes, slots, target)
    mse = validate_solution(a, o, slots, dominoes, target, total/target.size)
    elapsed = time.perf_counter()-started
    # Baseline is only available once its exact solve has finished.
    return Result(a, o, np.asarray(slots), mse, elapsed, np.array([elapsed]), np.array([mse]))


def run_sa(dominoes, slots, target, config, current=None):
    started = time.perf_counter()
    state = initialize(dominoes, slots, target, config.initial_seed)
    rng = np.random.RandomState(config.search_seed)
    trace = Trace(started, target.size)
    trace.record(state.best_mse)
    events = []
    if current is not None:
        current[0] = state.current_mse
    temperature = config.initial_temp
    cooling = (config.final_temp/config.initial_temp)**(1.0/config.cooling_steps)
    hybrid = config.method == 'hybrid_sa'
    for step in range(1, config.steps+1):
        move = propose_move(state, rng, hybrid=hybrid)
        if move is not None and (move.delta < 0 or rng.random() < np.exp(-move.delta/max(temperature, 1e-12))):
            apply_move(state, move)
        if state.remember_best():
            trace.record(state.best_mse)
        if current is not None:
            current[step] = state.current_mse
        # Pure SA deliberately keeps cooling after step 1,000,000.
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
        # 每步尝试 25 个候选，遇到无法重铺的方格就跳过该次尝试。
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


CONFIGS = {
    'baseline': Config('baseline'),
    'pure_sa': Config('pure_sa', steps=2_000_000),
    'hybrid_sa': Config('hybrid_sa', steps=1_500_000, cooling_steps=1_500_000,
                        rematch_every=150_000, rematch_start=600_000),
    'hybrid_ts': Config('hybrid_ts', steps=150_000, search_seed=99,
                        rematch_every=30_000, record_every=1_000, log_every=10_000),
}


def export(folder, name, runs):
    records, events, results, rematches = [], {}, {}, []
    for method, label in NAMES.items():
        r = runs[method]
        records.append(dict(Image=name, Method=label, MSE=r.best_mse, Time_s=r.total_time,
                            Rematches=len(r.events)))
        results[method] = (r.assignment, r.orientation, r.tiles, r.best_mse, r.times, r.best_history)
        events[method] = r.events
        rematches.extend(dict(Method=label, **event) for event in r.events)
        write_csv(folder/f'trace_{name}_{method}.csv',
                  [dict(Time_s=t, Best_MSE=m) for t, m in zip(r.times, r.best_history)])
    if rematches:
        write_csv(folder/f'rematching_{name}.csv', rematches)
    comparisons(folder, name, NAMES, results)
    convergence(folder, name, NAMES, results, events)
    return records


def main(folder):
    records = []
    for name in IMAGES:
        args = core.inputs(name)
        runs = {}
        for method, config in CONFIGS.items():
            solver = {'baseline': run_baseline, 'hybrid_ts': run_ts}.get(method, run_sa)
            runs[method] = solver(*args, config)
        records.extend(export(folder, name, runs))
    write_csv(folder/'summary.csv', records)
