"""V2 TS repair for the progress presentation; original v2 stays unchanged.

Only the re-tile membership update differs from the original search function.
Parameters, RNG calls, tabu rules, acceptance and scoring are otherwise identical.
Run: python code/repair_v2_tabu_for_progress.py --workers 3
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from domino_art_v2_benchmark import H, W, slot_mse, compute_total_mse
from prepare_progress_figures import ROOT, PRESENT, IMAGES, inputs, audit, dump

def run_tabu_search_corrected(dominoes, slots, G, max_steps=500000, tenure=30, n_candidates=40, seed=99):
    rng = np.random.RandomState(seed)
    n_slots = len(slots)
    total_cells = G.size

    assignment = rng.permutation(n_slots)
    orientation = rng.randint(2, size=n_slots)
    tiles = list(slots)
    tile_map = {}
    for ti, (r1, c1, r2, c2) in enumerate(tiles):
        tile_map[(r1, c1)] = ti
        tile_map[(r2, c2)] = ti

    current_mse = compute_total_mse(assignment, orientation, tiles, dominoes, G)
    best_mse = current_mse
    best_a = assignment.copy()
    best_o = orientation.copy()
    best_t = tiles[:]
    mse_history = [current_mse]

    tabu_list = {}

    for step in range(max_steps):
        candidates = []
        for _ in range(n_candidates):
            op_type = rng.randint(3)
            if op_type == 0:
                i = rng.randint(n_slots)
                old_cost = slot_mse(tiles[i], dominoes[int(assignment[i])], G, int(orientation[i]))
                new_cost = slot_mse(tiles[i], dominoes[int(assignment[i])], G, 1 - int(orientation[i]))
                delta = (new_cost - old_cost) / total_cells
                candidates.append(('flip', (i,), delta))
            elif op_type == 1:
                i, j = rng.choice(n_slots, 2, replace=False)
                di, dj = int(assignment[i]), int(assignment[j])
                oi, oj = int(orientation[i]), int(orientation[j])
                old_sum = slot_mse(tiles[i], dominoes[di], G, oi) + slot_mse(tiles[j], dominoes[dj], G, oj)
                bn = float('inf')
                bni, bnj = oi, oj
                for ni in [0, 1]:
                    for nj in [0, 1]:
                        s = slot_mse(tiles[i], dominoes[dj], G, ni) + slot_mse(tiles[j], dominoes[di], G, nj)
                        if s < bn:
                            bn = s; bni, bnj = ni, nj
                delta = (bn - old_sum) / total_cells
                candidates.append(('swap', (i, j, bni, bnj), delta))
            else:
                r = rng.randint(H - 1)
                c = rng.randint(W - 1)
                t00 = tile_map.get((r, c)); t01 = tile_map.get((r, c + 1))
                t10 = tile_map.get((r + 1, c)); t11 = tile_map.get((r + 1, c + 1))
                if t00 is not None and t01 is not None and t10 is not None and t11 is not None:
                    if t00 == t01 and t10 == t11 and t00 != t10:
                        ti_a, ti_b = t00, t10
                        ns1, ns2 = (r, c, r + 1, c), (r, c + 1, r + 1, c + 1)
                        d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                        o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                        old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                        bns = float('inf'); bp = (d1, d2); bo1, bo2 = o1, o2
                        for perm in [(d1, d2), (d2, d1)]:
                            for oo1 in [0, 1]:
                                for oo2 in [0, 1]:
                                    s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                    if s < bns: bns = s; bp = perm; bo1, bo2 = oo1, oo2
                        candidates.append(('retile', (r, c, ti_a, ti_b, ns1, ns2, bp, bo1, bo2), (bns - old_s) / total_cells))
                    elif t00 == t10 and t01 == t11 and t00 != t01:
                        ti_a, ti_b = t00, t01
                        ns1, ns2 = (r, c, r, c + 1), (r + 1, c, r + 1, c + 1)
                        d1, d2 = int(assignment[ti_a]), int(assignment[ti_b])
                        o1, o2 = int(orientation[ti_a]), int(orientation[ti_b])
                        old_s = slot_mse(tiles[ti_a], dominoes[d1], G, o1) + slot_mse(tiles[ti_b], dominoes[d2], G, o2)
                        bns = float('inf'); bp = (d1, d2); bo1, bo2 = o1, o2
                        for perm in [(d1, d2), (d2, d1)]:
                            for oo1 in [0, 1]:
                                for oo2 in [0, 1]:
                                    s = slot_mse(ns1, dominoes[perm[0]], G, oo1) + slot_mse(ns2, dominoes[perm[1]], G, oo2)
                                    if s < bns: bns = s; bp = perm; bo1, bo2 = oo1, oo2
                        candidates.append(('retile', (r, c, ti_a, ti_b, ns1, ns2, bp, bo1, bo2), (bns - old_s) / total_cells))

        if not candidates:
            mse_history.append(best_mse)
            continue

        best_cand = None
        for ct, ci, cd in candidates:
            is_tabu = False
            if ct == 'flip': is_tabu = ci[0] in tabu_list
            elif ct == 'swap': is_tabu = (ci[0] in tabu_list) or (ci[1] in tabu_list)
            elif ct == 'retile': is_tabu = (ci[2] in tabu_list) or (ci[3] in tabu_list)
            if is_tabu and current_mse + cd >= best_mse:
                continue
            if best_cand is None or cd < best_cand[2]:
                best_cand = (ct, ci, cd)

        if best_cand is None:
            mse_history.append(best_mse)
            continue

        ct, ci, cd = best_cand
        current_mse += cd
        if ct == 'flip':
            orientation[ci[0]] = 1 - orientation[ci[0]]
            tabu_list[ci[0]] = tenure
        elif ct == 'swap':
            assignment[ci[0]], assignment[ci[1]] = assignment[ci[1]], assignment[ci[0]]
            orientation[ci[0]], orientation[ci[1]] = ci[2], ci[3]
            tabu_list[ci[0]] = tenure; tabu_list[ci[1]] = tenure
        elif ct == 'retile':
            r, c, ti_a, ti_b, ns1, ns2, bp, bo1, bo2 = ci
            tiles[ti_a] = ns1; tiles[ti_b] = ns2
            # Update membership from the ACTUAL new slots in both re-tile directions.
            # The historical version always registered vertical slots, even when ns1/ns2
            # were horizontal. Later moves could then create overlaps and holes.
            for tile_index, new_slot in ((ti_a, ns1), (ti_b, ns2)):
                nr1, nc1, nr2, nc2 = new_slot
                tile_map[(nr1, nc1)] = tile_index
                tile_map[(nr2, nc2)] = tile_index
            assignment[ti_a] = bp[0]; assignment[ti_b] = bp[1]
            orientation[ti_a] = bo1; orientation[ti_b] = bo2
            tabu_list[ti_a] = tenure; tabu_list[ti_b] = tenure

        if current_mse < best_mse:
            best_mse = current_mse
            best_a = assignment.copy()
            best_o = orientation.copy()
            best_t = tiles[:]

        tabu_list = {k: v - 1 for k, v in tabu_list.items() if v > 1}
        mse_history.append(best_mse)

        if (step + 1) % 100000 == 0:
            print(f"  TS step {step+1}/{max_steps}, MSE={current_mse:.4f}, best={best_mse:.4f}")

    ts_pct = [i / max_steps * 100 for i in range(len(mse_history))]
    return best_a, best_o, best_t, best_mse, ts_pct, mse_history


def recover_corrected(name):
    folder=PRESENT/'v2_ts_corrected'/name
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'ts.npz'
    if path.exists() and path.with_suffix('.json').exists():
        return name
    with (folder/'recovery.log').open('w',encoding='utf-8',buffering=1) as log:
        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            target,dominoes,slots=inputs(name)
            started=time.perf_counter()
            print(f'Starting corrected TS: {name}',flush=True)
            a,o,tiles,mse,x,y=run_tabu_search_corrected(dominoes,slots,target,
                max_steps=500000,tenure=30,n_candidates=40,seed=99)
            elapsed=time.perf_counter()-started
            check=audit(a,o,tiles,dominoes,target,mse)
            assert all(check[k] for k in ('permutation','orientations','adjacent','exact_cover','mse_matches')),check
            np.savez_compressed(path,assignment=a,orientation=o,tiles=tiles,
                                mse=mse,progress=x,history=y)
            dump(path.with_suffix('.json'),dict(image=name,method='ts_corrected',
                mse=float(mse),elapsed_seconds=elapsed,validation=check,
                config=dict(max_steps=500000,tenure=30,n_candidates=40,seed=99),
                change='Update tile_map using ns1/ns2 for either re-tile direction',
                timing_note='Concurrent replay for validation; not a serial speed comparison',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
            print(f'Complete: MSE={mse:.10f}, validation={check}',flush=True)
    return name


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(recover_corrected,IMAGES):
            print('Corrected TS verified:',name,flush=True)
