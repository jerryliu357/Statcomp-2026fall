"""彩色多米诺。每种底色按使用量最大的牌型确定整套采购数。"""
from dataclasses import dataclass
import heapq
import logging
import math
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from domino_core import DOT_POS

LOG = logging.getLogger('domino_color')
PALETTE = np.array([(240, 216, 105), (185, 70, 65), (35, 32, 27), (147, 116, 58)], dtype=np.uint8)
COLOR_NAMES = ['Yellow', 'Red', 'Charcoal', 'Brown']
PAIRS = np.array([(i, j) for i in range(10) for j in range(i, 10)], dtype=int)
TYPE_COLORS = np.repeat(np.arange(4), 55)
TYPE_DIGITS = np.tile(PAIRS, (4, 1))
RADIUS = .15
CELL = 40
N_TYPES = 220
METHODS = ('baseline', 'pure_sa', 'pure_ts', 'hybrid_sa', 'hybrid_ts')
NAMES = dict(baseline='Fixed tiling + exact', pure_sa='Pure SA', pure_ts='Pure TS',
             hybrid_sa='Hybrid-SA', hybrid_ts='Hybrid-TS')


def render_tile(rgb, pair, radius, cell=CELL, scale=4):
    s = cell*scale
    im = Image.new('RGB', (2*s, s), tuple(int(x) for x in rgb))
    draw = ImageDraw.Draw(im)
    rr = radius*s
    for half, digit in enumerate(pair):
        for dx, dy in DOT_POS[digit]:
            x, y = (half+dx)*s, dy*s
            box = (x-rr, y-rr, x+rr, y+rr)
            draw.ellipse(box, fill=(255, 255, 255))
    border = max(1, round(.025*s))
    divider = max(1, round(.018*s))
    frame = (0, 0, 2*s-1, s-1)
    middle = (s, .18*s, s, .82*s)
    draw.rectangle(frame, outline=(70, 70, 70), width=border)
    draw.line(middle, fill=(100, 100, 100), width=divider)
    im = im.resize((2*cell, cell), Image.Resampling.LANCZOS)
    return im


def templates():
    colors = np.empty((N_TYPES, 2, 2, 3))
    for t in range(N_TYPES):
        for o in (0, 1):
            pair = TYPE_DIGITS[t] if o == 0 else TYPE_DIGITS[t, ::-1]
            image = render_tile(PALETTE[TYPE_COLORS[t]], pair, RADIUS, cell=CELL)
            a = np.asarray(image, dtype=float)/255.
            colors[t, o] = a.reshape(CELL, 2, CELL, 3).mean(axis=(0, 2))
    return colors


def stock(assignment):
    counts = np.bincount(assignment, minlength=N_TYPES).reshape(4, 55)
    sets = counts.max(axis=1)
    return counts, sets


class Model:
    def __init__(self, target, template_colors):
        self.target = np.asarray(target, dtype=float)
        self.h, self.w, channels = self.target.shape
        assert channels == 3 and self.w % 2 == 0 and np.isfinite(self.target).all()
        assert self.target.min() >= 0 and self.target.max() <= 1
        self.ncells = self.h*self.w
        self.n = self.ncells//2
        self.min_sets = math.ceil(self.n/55)
        self.max_sets = self.n  # mathematical bound, not a restrictive budget
        self.template_colors = np.asarray(template_colors)
        pixels = self.target.reshape(-1, 3)
        self.cost0 = ((pixels[:, None, None, :]-template_colors[None, :, :, 0, :])**2).mean(axis=-1)
        self.cost1 = ((pixels[:, None, None, :]-template_colors[None, :, :, 1, :])**2).mean(axis=-1)
        self.horizontal = np.arange(self.ncells).reshape(-1, 2)

    def cost(self, slot, t, o):
        return float(self.cost0[slot[0], t, o]+self.cost1[slot[1], t, o])

    def all_costs(self, slot):
        return self.cost0[slot[0]]+self.cost1[slot[1]]

    def total(self, slots, assignment, orientation):
        return float((self.cost0[slots[:, 0], assignment, orientation]+
                      self.cost1[slots[:, 1], assignment, orientation]).sum()/self.ncells)

    def score(self, mse, total_sets, weight):
        return float(mse+weight*(total_sets-self.min_sets)/self.min_sets)

    def exact_from_ids(self, slots, physical_types):
        direct = self.cost0[slots[:, 0]]+self.cost1[slots[:, 1]]
        cost = direct.min(axis=2)[:, physical_types]
        rows, cols = linear_sum_assignment(cost)
        if len(rows) != len(slots): raise AssertionError('Insufficient purchased inventory.')
        assignment = np.empty(len(slots), dtype=int)
        orientation = np.empty(len(slots), dtype=int)
        assignment[rows] = physical_types[cols]
        orientation[rows] = direct[rows, assignment[rows]].argmin(axis=1)
        return assignment, orientation, float(cost[rows, cols].sum()/self.ncells)

    def exact(self, slots, sets):
        sets = np.asarray(sets, dtype=int)
        if sets.shape != (4,) or np.any(sets < 0) or sets.sum()*55 < len(slots):
            raise ValueError('Invalid purchased sets.')
        physical_types = np.repeat(np.arange(N_TYPES), np.repeat(sets, 55))
        a, o, mse = self.exact_from_ids(slots, physical_types)
        counts, actual_sets = stock(a)
        if np.any(counts > sets[:, None]): raise AssertionError('Assignment exceeded stock.')
        return a, o, mse, actual_sets

    def unlimited_exact(self, slots):
        """Exact for lambda=0 and fixed tiling: copies have no scarcity cost.

        Each slot independently chooses one of 220 types and two orientations.
        This is the closed-form limit of matching with unlimited copies, and
        avoids materializing tens of thousands of identical stock columns.
        """
        direct = self.cost0[slots[:, 0]]+self.cost1[slots[:, 1]]
        selected = direct.reshape(len(slots), -1).argmin(axis=1)
        a, o = selected//2, selected%2
        return a, o, float(direct[np.arange(len(slots)), a, o].sum()/self.ncells), stock(a)[1]


def initial_sets(model):
    # Deterministic, lambda-independent allocation of exactly the minimum sets.
    errors = ((model.target[..., None, :]-PALETTE[None, None, :, :]/255.)**2).sum(-1)
    proportions = np.bincount(errors.argmin(-1).ravel(), minlength=4)/model.ncells
    desired = proportions*model.min_sets
    k = np.ones(4, dtype=int) if model.min_sets >= 4 else np.zeros(4, dtype=int)
    while k.sum() < model.min_sets:
        k[np.argmax(desired-k)] += 1
    return k


class State:
    def __init__(self, model, weight, seed=42):
        self.model, self.weight = model, weight
        rng = np.random.RandomState(seed)
        capacities = initial_sets(model)
        ids = np.repeat(np.arange(N_TYPES), np.repeat(capacities, 55))
        self.assignment = rng.permutation(ids)[:model.n].copy()
        self.orientation = rng.randint(2, size=model.n)
        self.slots = model.horizontal.copy()
        self.tile_map = np.repeat(np.arange(model.n), 2)
        self.refresh()

    def refresh(self):
        self.counts, self.sets = stock(self.assignment)
        self.total_sets = int(self.sets.sum())
        self.mse = self.model.total(self.slots, self.assignment, self.orientation)
        self.j = self.model.score(self.mse, self.total_sets, self.weight)

    def snapshot(self):
        return dict(assignment=self.assignment.copy(), orientation=self.orientation.copy(),
                    slots=self.slots.copy(), mse=self.mse, sets=self.sets.copy(), j=self.j)


def validate(model, snapshot, weight):
    a, o, slots = snapshot['assignment'], snapshot['orientation'], snapshot['slots']
    if a.shape != (model.n,) or o.shape != a.shape or slots.shape != (model.n, 2):
        raise AssertionError('Invalid solution dimensions.')
    if not np.isin(o, (0, 1)).all() or np.any(a < 0) or np.any(a >= N_TYPES):
        raise AssertionError('Invalid domino type or orientation.')
    if not np.array_equal(np.sort(slots.ravel()), np.arange(model.ncells)):
        raise AssertionError('Tiling has a hole, overlap, or out-of-bounds cell.')
    r0, c0 = np.divmod(slots[:, 0], model.w)
    r1, c1 = np.divmod(slots[:, 1], model.w)
    if not np.all((np.abs(r1-r0)+np.abs(c1-c0) == 1) & (slots[:, 0] < slots[:, 1])):
        raise AssertionError('Nonadjacent or noncanonical tile endpoints.')
    counts, k = stock(a)
    if not model.min_sets <= k.sum() <= model.max_sets:
        raise AssertionError('Purchased set bound violated.')
    assert np.all(counts <= k[:, None]) and int(counts.sum()) == model.n
    mse = model.total(slots, a, o)
    j = model.score(mse, int(k.sum()), weight)
    for key, actual in [('mse', mse), ('j', j)]:
        if not math.isclose(snapshot[key], actual, rel_tol=0, abs_tol=1e-9):
            raise AssertionError(f'{key}: incremental={snapshot[key]}, recomputed={actual}')
    if not np.array_equal(snapshot['sets'], k): raise AssertionError('Incorrect procurement report.')
    return mse, j, counts, k


@dataclass
class Move:
    kind: str
    affected: np.ndarray
    types: np.ndarray
    orientations: np.ndarray
    slots: object
    delta_mse: float
    delta_j: float
    counts: object = None
    sets: object = None


def move_for(state, kind, affected, types, orientations, slots=None, changes_inventory=False):
    idx = np.asarray(affected, dtype=int)
    ts, os = np.asarray(types, dtype=int), np.asarray(orientations, dtype=int)
    old_slots = state.slots[idx]
    ns = old_slots if slots is None else np.asarray(slots, dtype=int)
    model = state.model
    old = (model.cost0[old_slots[:, 0], state.assignment[idx], state.orientation[idx]]+
           model.cost1[old_slots[:, 1], state.assignment[idx], state.orientation[idx]]).sum()
    new = (model.cost0[ns[:, 0], ts, os]+model.cost1[ns[:, 1], ts, os]).sum()
    dm = float((new-old)/model.ncells)
    counts, sets, dk = None, None, 0
    if changes_inventory:
        counts = state.counts.copy().ravel()
        np.add.at(counts, state.assignment[idx], -1)
        np.add.at(counts, ts, 1)
        counts = counts.reshape(4, 55)
        if counts.min() < 0: raise AssertionError('Negative inventory.')
        sets = counts.max(axis=1)
        if sets.sum() > model.max_sets: return None
        dk = int(sets.sum())-state.total_sets
    return Move(kind, idx, ts, os, None if slots is None else ns, dm,
                dm+state.weight*dk/model.min_sets, counts, sets)


def apply(state, move):
    idx = move.affected
    state.assignment[idx] = move.types
    state.orientation[idx] = move.orientations
    if move.slots is not None:
        state.slots[idx] = move.slots
        state.tile_map[move.slots.ravel()] = np.repeat(idx, 2)
    if move.counts is not None:
        state.counts, state.sets = move.counts, move.sets
        state.total_sets = int(state.sets.sum())
    state.mse += move.delta_mse
    state.j += move.delta_j


def procurement_neighbors(k, minimum, maximum):
    k = np.asarray(k, dtype=int)
    proposals = []
    for c in range(4):
        if k.sum() < maximum:
            q = k.copy(); q[c] += 1; proposals.append(q)
        if k[c] > 0 and k.sum() > minimum:
            q = k.copy(); q[c] -= 1; proposals.append(q)
        if k[c] > 0:
            for d in range(4):
                if c != d:
                    q = k.copy(); q[c] -= 1; q[d] += 1; proposals.append(q)
    return proposals


def rebalance_move(state, rng):
    """Change purchased capacities, repairing excess types greedily (no LSA)."""
    choices = procurement_neighbors(state.sets, state.model.min_sets, state.model.max_sets)
    if not choices: return None
    capacity = choices[rng.randint(len(choices))]
    flat_capacity = np.repeat(capacity, 55)
    counts = state.counts.ravel().copy()
    excess = counts-flat_capacity
    if excess.max() <= 0: return None  # single-tile replacements can use added stock
    affected = []
    for t in np.flatnonzero(excess > 0):
        where = np.flatnonzero(state.assignment == t)
        # Remove the worst-fitting copies of the overrepresented type.
        costs = state.model.cost0[state.slots[where,0],t,state.orientation[where]]+state.model.cost1[state.slots[where,1],t,state.orientation[where]]
        affected.extend(where[np.argsort(costs)[-int(excess[t]):]].tolist())
    idx = np.asarray(affected, dtype=int)
    np.add.at(counts, state.assignment[idx], -1)
    new_types, new_orient = [], []
    for i in idx:
        costs = state.model.all_costs(state.slots[i]).copy()
        costs[counts >= flat_capacity] = np.inf
        flat = int(costs.argmin())
        t, o = divmod(flat, 2)
        if not np.isfinite(costs[t, o]): raise AssertionError('Greedy capacity repair failed.')
        new_types.append(t); new_orient.append(o); counts[t] += 1
    return move_for(state, 'rebalance', idx, new_types, new_orient, changes_inventory=True)


def retile_move(state, r, c):
    model = state.model
    p = r*model.w+c
    t00,t01,t10,t11 = state.tile_map[[p,p+1,p+model.w,p+model.w+1]]
    if t00 == t01 and t10 == t11 and t00 != t10:
        i,j = int(t00),int(t10); slots = np.array([[p,p+model.w],[p+1,p+model.w+1]])
    elif t00 == t10 and t01 == t11 and t00 != t01:
        i,j = int(t00),int(t01); slots = np.array([[p,p+1],[p+model.w,p+model.w+1]])
    else: return None
    pair = state.assignment[[i,j]]
    a, b = model.all_costs(slots[0]), model.all_costs(slots[1])
    direct = a[pair[0]].min()+b[pair[1]].min()
    reverse = a[pair[1]].min()+b[pair[0]].min()
    if reverse < direct: pair = pair[::-1]
    return move_for(state, 'retile', [i,j], pair, [a[pair[0]].argmin(),b[pair[1]].argmin()], slots)


def propose(state, rng):
    # Identical proposal distribution for all four heuristic methods.
    # Re-tile 40%, swap 20%, flip 10%, replacement 29%, capacity repair 1%.
    u = rng.random()
    n, model = state.model.n, state.model
    if u < .40:
        return retile_move(state, rng.randint(model.h-1), rng.randint(model.w-1))
    if u < .60:
        i = rng.randint(n); j = rng.randint(n-1); j += j >= i
        pair = state.assignment[[j,i]]
        if pair[0] == pair[1]: return None
        os = [model.all_costs(state.slots[i])[pair[0]].argmin(),
              model.all_costs(state.slots[j])[pair[1]].argmin()]
        return move_for(state, 'swap', [i,j], pair, os)
    if u < .70:
        i = rng.randint(n); t = state.assignment[i]
        if TYPE_DIGITS[t,0] == TYPE_DIGITS[t,1]: return None
        return move_for(state, 'flip', [i], [t], [1-state.orientation[i]])
    if u < .99:
        i = rng.randint(n); t = rng.randint(N_TYPES)
        if t == state.assignment[i]: return None
        o = model.all_costs(state.slots[i])[t].argmin()
        return move_for(state, 'replace', [i], [t], [o], changes_inventory=True)
    return rebalance_move(state, rng)


def render_solution(model, snapshot):
    board = Image.new('RGB', (model.w*CELL, model.h*CELL))
    cache = {}
    for slot,t,o in zip(snapshot['slots'],snapshot['assignment'],snapshot['orientation']):
        vertical = slot[1]-slot[0] == model.w
        key = (int(t),int(o),bool(vertical))
        if key not in cache:
            pair = TYPE_DIGITS[t] if o == 0 else TYPE_DIGITS[t,::-1]
            im = render_tile(PALETTE[TYPE_COLORS[t]], pair, RADIUS, cell=CELL)
            if vertical: im = im.transpose(Image.Transpose.ROTATE_270)
            cache[key] = im
        r,c = divmod(int(slot[0]), model.w)
        board.paste(cache[key], (c*CELL,r*CELL))
    return board


def mean_reconstruction(model, snapshot):
    pixels = np.empty((model.ncells,3))
    for end in (0,1):
        pixels[snapshot['slots'][:,end]] = model.template_colors[snapshot['assignment'],snapshot['orientation'],end]
    return pixels.reshape(model.h,model.w,3)


def calibrate_temperature(state, seed):
    rng = np.random.RandomState(seed+100003)
    deltas = []
    for _ in range(400):
        move = propose(state,rng)
        if move is not None and move.delta_j > 1e-12: deltas.append(move.delta_j)
    typical = float(np.median(deltas)) if deltas else 1e-5
    t0 = typical / -math.log(.8)
    return t0, max(t0*1e-4,1e-10)


def run(model, method, weight, seconds=60., seed=42, candidates=25, tenure=30):
    started = time.perf_counter(); deadline = started+seconds
    state = State(model,weight,seed)
    initial = state.snapshot()
    best = state.snapshot()
    rng = np.random.RandomState(seed)
    history, events = [], []
    step = 0; next_log = 5.; accepted = 0; proposals = 0
    move_counts = {name:0 for name in ('retile','swap','flip','replace','rebalance')}
    def record():
        history.append([time.perf_counter()-started, best['j'],best['mse'],int(best['sets'].sum()),step])
    def remember():
        nonlocal best
        if state.j < best['j']-1e-13:
            best = state.snapshot(); record()
    def install(a,o,mse,k):
        state.assignment,state.orientation = a,o
        state.refresh()
        if abs(state.mse-mse)>1e-10 or not np.array_equal(state.sets,k):
            raise AssertionError('Exact solver and full state disagree.')
    record()
    t0,tend = (None,None) if method=='baseline' else calibrate_temperature(state,seed)
    LOG.info('START %s lambda=%g; budget=%.1fs; initial sets=%s; T0=%s',method,weight,seconds,state.sets.tolist(),t0)
    if method == 'baseline' and weight == 0:
        # The procurement problem disappears at zero weight. No iterative
        # purchase search or idle wait is required for the fixed-tiling optimum.
        before = time.perf_counter()-started
        a,o,mse,k = model.unlimited_exact(state.slots)
        install(a,o,mse,k); step=1; remember()
        events.append(dict(kind='unlimited_fixed_tiling_assignment',step=step,
                           start_time=before,end_time=time.perf_counter()-started,
                           solves=1,hungarian_solves=0,mse=mse,j=state.j,sets=k.tolist()))
    elif method == 'baseline':
        # Best-first exploration of neighboring procurement vectors; tiling fixed.
        queue = [(state.j,0,tuple(state.sets))]; seen = set(); counter=0
        while queue and time.perf_counter()<deadline:
            _,_,q = heapq.heappop(queue)
            if q in seen: continue
            seen.add(q); step += 1
            before = time.perf_counter()-started
            a,o,mse,k = model.exact(state.slots,q)
            install(a,o,mse,k); remember()
            events.append(dict(kind='fixed_tiling_assignment',step=step,start_time=before,
                               end_time=time.perf_counter()-started,capacity=list(q),mse=mse,j=state.j,sets=k.tolist()))
            for neighbor in procurement_neighbors(np.array(q),model.min_sets,model.max_sets):
                key=tuple(neighbor)
                if key not in seen:
                    counter+=1; heapq.heappush(queue,(state.j,counter,key))
            elapsed=time.perf_counter()-started
            if elapsed>=next_log:
                LOG.info('solve=%d time=%.1fs best J=%.6f MSE=%.6f sets=%d',step,elapsed,best['j'],best['mse'],best['sets'].sum())
                next_log=elapsed+5.; record()
    else:
        is_ts = method in ('pure_ts','hybrid_ts')
        hybrid = method in ('hybrid_sa','hybrid_ts')
        schedule = [.2,.4,.6,.8,.95] if is_ts else [.55,.65,.75,.85,.95]
        next_match=0
        tabu = np.zeros(model.n,dtype=np.int64)
        next_record=.5
        while time.perf_counter()<deadline:
            step+=1
            elapsed=time.perf_counter()-started
            fraction=min(elapsed/seconds,1.)
            temperature=t0*(tend/t0)**fraction
            chosen=None
            for _ in range(candidates if is_ts else 1):
                proposals+=1
                move=propose(state,rng)
                if move is None: continue
                move_counts[move.kind]+=1
                if is_ts:
                    if np.any(tabu[move.affected]>step) and state.j+move.delta_j>=best['j']-1e-13: continue
                    if chosen is None or move.delta_j<chosen.delta_j: chosen=move
                elif move.delta_j<=0 or rng.random()<math.exp(-move.delta_j/max(temperature,1e-15)):
                    chosen=move
            if chosen is not None:
                apply(state,chosen); accepted+=1
                if is_ts: tabu[chosen.affected]=step+tenure+1
                remember()
            if hybrid and next_match<len(schedule) and fraction>=schedule[next_match]:
                before=dict(j=state.j,mse=state.mse,sets=state.sets.tolist())
                event_start=time.perf_counter()-started
                # Current-capacity exact solve is always included; other proposals
                # explicitly explore buying/removing/exchanging complete sets.
                qs=[state.sets.copy()]
                ns=procurement_neighbors(state.sets,model.min_sets,model.max_sets) if weight>0 else []
                if ns:
                    ix=rng.choice(len(ns),size=min(3,len(ns)),replace=False)
                    qs.extend(ns[i] for i in ix)
                solved=0
                for q in qs:
                    if solved>0 and time.perf_counter()>=deadline: break
                    a,o,mse,k=(model.exact(state.slots,q) if weight>0 else model.unlimited_exact(state.slots)); solved+=1
                    j=model.score(mse,int(k.sum()),weight)
                    if solved==1 and j>state.j+1e-9: raise AssertionError('Current-capacity matching increased objective.')
                    if j<state.j-1e-13:
                        install(a,o,mse,k); remember()
                events.append(dict(kind='hybrid_rematch',step=step,start_time=event_start,
                                   end_time=time.perf_counter()-started,solves=solved,before=before,
                                   assignment_mode='capacitated_hungarian' if weight>0 else 'unlimited_independent_slots',
                                   hungarian_solves=solved if weight>0 else 0,
                                   after=dict(j=state.j,mse=state.mse,sets=state.sets.tolist())))
                LOG.info('REMATCH %d: J %.6f -> %.6f; sets %d -> %d; solves=%d',next_match+1,before['j'],state.j,sum(before['sets']),state.total_sets,solved)
                tabu.fill(0); next_match+=1; record()
            elapsed=time.perf_counter()-started
            if elapsed>=next_record: record(); next_record=elapsed+.5
            if elapsed>=next_log:
                LOG.info('step=%d time=%.1fs best J=%.6f MSE=%.6f sets=%d',step,elapsed,best['j'],best['mse'],best['sets'].sum())
                next_log=elapsed+5.
    mse,j,_,k=validate(model,best,weight)
    best['mse'],best['j']=mse,j
    record()
    h=np.asarray(history,dtype=float)
    assert np.all(np.diff(h[:,0])>=0) and np.all(np.diff(h[:,1])<=1e-9)
    result=dict(**best,total_time=float(h[-1,0]),history=h,events=events,steps=step,
                config=dict(method=method,weight=weight,seconds=seconds,seed=seed,candidates=candidates,tenure=tenure,
                            initial_temperature=t0,final_temperature=tend,proposal_probabilities=[.4,.2,.1,.29,.01]),
                initial_mse=initial['mse'],initial_sets=initial['sets'].tolist(),initial_j=initial['j'],
                accepted=accepted,proposals=proposals,move_counts=move_counts)
    LOG.info('DONE %s lambda=%g J=%.8f MSE=%.8f sets=%s time=%.2fs',method,weight,j,mse,k.tolist(),result['total_time'])
    return result
