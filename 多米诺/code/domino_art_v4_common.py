"""Cost-aware v4 search. v1-v3 code is imported, never patched or rewritten.

The search objective is sum(weights * squared_error) / number_of_cells.
Floating-point objectives are never rounded to the integer MSE lattice of v3.
"""
from dataclasses import dataclass
from datetime import datetime
import logging
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import domino_art_v3_hybrid as v3

LOG = logging.getLogger('domino_v4')
CORE_VERSION = '1.0'


class WeightedMSE:
    def __init__(self, target, weights, dominoes):
        self.target = np.asarray(target)
        self.weights = np.asarray(weights, dtype=float)
        self.dominoes = dominoes
        if self.target.shape != self.weights.shape or not np.all(np.isfinite(self.weights)) or np.any(self.weights <= 0):
            raise ValueError('Weights must be positive, finite, and match the target shape.')
        self.mean_weight = float(self.weights.mean())
        self.lut = self.weights[:, :, None] * (np.arange(10)[None, None, :]-self.target[:, :, None])**2

    def slot_cost(self, slot, domino, orientation):
        r1, c1, r2, c2 = slot
        d0, d1 = domino if orientation == 0 else domino[::-1]
        return float(self.lut[r1, c1, d0]+self.lut[r2, c2, d1])

    def total(self, assignment, orientation, tiles):
        rendered = v3.v2.render_dominoes(assignment, orientation, tiles, self.dominoes, self.target)
        return float(np.mean(self.weights*(rendered-self.target)**2))

    def exact_match(self, tiles):
        """Exact assignment including the cheaper orientation for each pair."""
        coords = np.asarray(tiles, dtype=int)
        digits = np.asarray(self.dominoes, dtype=int)
        first = self.lut[coords[:, 0], coords[:, 1]]
        second = self.lut[coords[:, 2], coords[:, 3]]
        direct = first[:, digits[:, 0]].T + second[:, digits[:, 1]].T
        reverse = first[:, digits[:, 1]].T + second[:, digits[:, 0]].T
        cost = np.minimum(direct, reverse)
        rows, cols = linear_sum_assignment(cost)
        assignment = np.zeros(len(tiles), dtype=int)
        orientation = np.zeros(len(tiles), dtype=int)
        assignment[cols] = rows
        orientation[cols] = reverse[rows, cols] < direct[rows, cols]
        return assignment, orientation, float(cost[rows, cols].sum()/self.target.size)


class State(v3.State):
    def __init__(self, model, slots, seed):
        rng = np.random.RandomState(seed)
        super().__init__(model.dominoes, slots, model.target,
                         rng.permutation(len(slots)), rng.randint(2, size=len(slots)))
        self.model = model
        self.current_mse = model.total(self.assignment, self.orientation, self.tiles)
        self.best_mse = self.current_mse


def retile_move(state, r, c):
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
    cost, ds = state.model.slot_cost, state.dominoes
    old = cost(state.tiles[i], ds[di], oi)+cost(state.tiles[j], ds[dj], oj)
    best, perm, bi, bj = float('inf'), (di, dj), oi, oj
    for pair in ((di, dj), (dj, di)):
        for ni in (0, 1):
            for nj in (0, 1):
                value = cost(ns1, ds[pair[0]], ni)+cost(ns2, ds[pair[1]], nj)
                if value < best:
                    best, perm, bi, bj = value, pair, ni, nj
    return v3.Move('retile', (i, j), (best-old)/state.target.size, (ns1, ns2, perm, bi, bj))


def propose_move(state, rng, hybrid):
    if hybrid:
        u = rng.random()
        op = 2 if u < .6 else (1 if u < .85 else 0)
    else:
        op = rng.randint(3)
    n, ds, cost = len(state.tiles), state.dominoes, state.model.slot_cost
    if op == 0:
        i = rng.randint(n)
        di, oi = int(state.assignment[i]), int(state.orientation[i])
        old, new = cost(state.tiles[i], ds[di], oi), cost(state.tiles[i], ds[di], 1-oi)
        return v3.Move('flip', (i,), (new-old)/state.target.size, (1-oi,))
    if op == 1:
        i, j = rng.choice(n, 2, replace=False)
        di, dj = int(state.assignment[i]), int(state.assignment[j])
        oi, oj = int(state.orientation[i]), int(state.orientation[j])
        old = cost(state.tiles[i], ds[di], oi)+cost(state.tiles[j], ds[dj], oj)
        best, bi, bj = float('inf'), oi, oj
        for ni in (0, 1):
            for nj in (0, 1):
                value = cost(state.tiles[i], ds[dj], ni)+cost(state.tiles[j], ds[di], nj)
                if value < best:
                    best, bi, bj = value, ni, nj
        return v3.Move('swap', (i, j), (best-old)/state.target.size, (bi, bj))
    return retile_move(state, rng.randint(state.target.shape[0]-1), rng.randint(state.target.shape[1]-1))


@dataclass
class SearchResult:
    assignment: np.ndarray
    orientation: np.ndarray
    tiles: np.ndarray
    best_objective: float
    total_time: float
    steps: np.ndarray
    times: np.ndarray
    objectives: np.ndarray
    events: list
    measured_at: str


def validate(model, assignment, orientation, tiles, expected=None):
    v3.validate_solution(assignment, orientation, tiles, model.dominoes, model.target)
    exact = model.total(assignment, orientation, tiles)
    if expected is not None and not math.isclose(exact, expected, rel_tol=0, abs_tol=1e-8):
        raise AssertionError(f'Weighted objective mismatch: {exact} vs {expected}')
    return exact


def run_search(model, slots, config):
    started = time.perf_counter()
    state = State(model, slots, config.initial_seed)
    rng = np.random.RandomState(config.search_seed)
    steps, times, objectives, events = [], [], [], []

    def record(step):
        steps.append(step)
        times.append(time.perf_counter()-started)
        objectives.append(float(state.best_mse))

    record(0)
    temperature = config.initial_temp
    cooling = (config.final_temp/config.initial_temp)**(1/config.cooling_steps)
    ts = config.method == 'hybrid_ts'
    hybrid = config.method != 'pure_sa'
    tabu_until = {}
    for step in range(1, config.steps+1):
        if ts:
            chosen = None
            for _ in range(config.candidates):
                move = propose_move(state, rng, True)
                if move is None:
                    continue
                is_tabu = any(tabu_until.get(i, 0)>step for i in move.affected)
                if is_tabu and state.current_mse+move.delta >= state.best_mse:
                    continue
                if chosen is None or move.delta < chosen.delta:
                    chosen = move
            if chosen is not None:
                v3.apply_move(state, chosen)
                for i in chosen.affected:
                    tabu_until[i] = step+config.tenure+1
            tabu_until = {i: end for i, end in tabu_until.items() if end>step+1}
        else:
            move = propose_move(state, rng, hybrid)
            if move is not None and (move.delta<0 or rng.random()<np.exp(-move.delta/max(temperature, 1e-12))):
                v3.apply_move(state, move)
            temperature *= cooling
        if state.remember_best():
            record(step)
        due = hybrid and step % config.rematch_every == 0
        if not ts:
            due = due and step >= config.rematch_start and temperature < config.rematch_temp
        if due:
            record(step)
            t0, before, best_before = times[-1], state.current_mse, state.best_mse
            LOG.info('Hungarian START step=%s; current J=%.6f; best J=%.6f', f'{step:,}', before, best_before)
            a, o, after = model.exact_match(state.tiles)
            if after > before+1e-8:
                raise AssertionError('Exact weighted matching increased the objective.')
            state.assignment, state.orientation, state.current_mse = a, o, after
            state.remember_best()
            record(step)
            events.append(dict(step=step, start_time=t0, end_time=times[-1], duration=times[-1]-t0,
                               current_before=before, current_after=after, best_before=best_before,
                               best_after=state.best_mse, temperature=None if ts else temperature))
            tabu_until.clear()
            LOG.info('Hungarian END   J %.6f -> %.6f; best J=%.6f; elapsed=%.2fs', before, after, state.best_mse, times[-1])
        elif step % config.record_every == 0:
            record(step)
        if step % config.log_every == 0 or step == config.steps:
            LOG.info('step %s/%s (%5.1f%%); current J=%.6f; best J=%.6f; time=%.2fs%s',
                     f'{step:,}', f'{config.steps:,}', 100*step/config.steps, state.current_mse,
                     state.best_mse, time.perf_counter()-started, '' if ts else f'; T={temperature:.6g}')
    exact = validate(model, state.best_assignment, state.best_orientation, state.best_tiles, state.best_mse)
    state.best_mse = exact
    record(config.steps)
    if np.any(np.diff(objectives)>1e-8):
        raise AssertionError('Best objective is not monotone.')
    return SearchResult(state.best_assignment, state.best_orientation, np.asarray(state.best_tiles), exact,
                        times[-1], np.asarray(steps), np.asarray(times), np.asarray(objectives), events,
                        datetime.now().astimezone().isoformat())
