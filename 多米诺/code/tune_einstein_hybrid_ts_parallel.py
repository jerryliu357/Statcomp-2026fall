"""Run C (40 candidates) and D (tenure 15) concurrently in separate processes.

python -X utf8 -u code/tune_einstein_hybrid_ts_parallel.py
Add --force to rerun completed trials. Existing main results stay untouched.
Concurrent wall times are recorded but are not serial speedup measurements.
"""
import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import replace, asdict
from datetime import datetime
from pathlib import Path

import domino_art_v3_hybrid as hybrid
import matplotlib.pyplot as plt


FOLDER = hybrid.RESULTS_DIR / 'tuning_einstein_ts_parallel'
LABELS = {'C': 'C_candidates40', 'D': 'D_tenure15'}
MODE = 'concurrent_C_and_D'


def references():
    image = hybrid.FIGURES_DIR / 'einstein.jpg'
    target = hybrid.v2.quantile_quantize(hybrid.v2.load_image(str(image)))
    dominoes = hybrid.v2.generate_dominoes(hybrid.K)
    slots = hybrid.v2.build_horizontal_slots(hybrid.H, hybrid.W)
    results, configs = {}, {}
    for method in hybrid.METHODS:
        _, path = hybrid.cache_paths(hybrid.RESULTS_DIR, 'einstein', method)
        metadata = json.loads(path.read_text(encoding='utf-8'))
        config = hybrid.Config(**metadata['identity']['config'])
        identity = hybrid.cache_identity(image, target, config)
        result = hybrid.load_cache(hybrid.RESULTS_DIR, 'einstein', method, identity, dominoes, target)
        if result is None:
            raise RuntimeError(f'Missing verified reference cache: {method}')
        results[method], configs[method] = result, config
    return image, target, dominoes, slots, results, configs


def trial_config(letter, original):
    return replace(original, candidates=40) if letter == 'C' else replace(original, tenure=15)


def trial_identity(image, target, config):
    identity = hybrid.cache_identity(image, target, config)
    identity['execution_mode'] = MODE
    return identity


def run_trial(letter, force):
    label = LABELS[letter]
    folder = FOLDER / label
    folder.mkdir(parents=True, exist_ok=True)
    hybrid.LOG.setLevel(logging.INFO)
    hybrid.LOG.handlers.clear()
    log_path = folder / f'run_{datetime.now():%Y%m%d_%H%M%S_%f}.log'
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding='utf-8')):
        handler.setFormatter(logging.Formatter(f'[{label}] %(message)s'))
        hybrid.LOG.addHandler(handler)
    image, target, dominoes, slots, results, configs = references()
    config = trial_config(letter, configs['hybrid_ts'])
    identity = trial_identity(image, target, config)
    result = None if force else hybrid.load_cache(folder, 'einstein', 'hybrid_ts', identity, dominoes, target)
    started = datetime.now().astimezone().isoformat()
    hybrid.LOG.info('Execution mode: %s; PID=%s; started=%s', MODE, os.getpid(), started)
    hybrid.LOG.info('Parameters: %s', json.dumps(asdict(config)))
    if result is None:
        result = hybrid.run_ts(dominoes, slots, target, config)
        hybrid.save_cache(folder, 'einstein', 'hybrid_ts', identity, result)
    else:
        hybrid.LOG.info('CACHE: %.6f MSE, %.2fs originally measured.', result.best_mse, result.total_time)
    assert len(result.events) == 5
    all_results = dict(results, hybrid_ts=result)
    hybrid.save_comparison(all_results, dominoes, target, 'einstein', folder)
    manifest = dict(trial=label, execution_mode=MODE, pid=os.getpid(), started_at=started,
                    finished_at=datetime.now().astimezone().isoformat(), cached=result.cached,
                    measured_at=result.measured_at, parameters=asdict(config),
                    best_mse=result.best_mse, algorithm_wall_time_s=result.total_time,
                    timing_note='Concurrent CPU contention; do not compare as serial algorithm speedup.')
    (folder/'execution.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    hybrid.LOG.info('DONE: best=%.8f; concurrent wall time=%.2fs; saved=%s',
                    result.best_mse, result.total_time, folder)


def summarize():
    image, target, dominoes, _, refs, configs = references()
    pure, original = refs['pure_sa'], refs['hybrid_ts']
    records = []
    for label, method in [('Pure SA', 'pure_sa'), ('Original Hybrid-TS', 'hybrid_ts')]:
        result, config = refs[method], configs[method]
        records.append(dict(Trial=label, Best_MSE=result.best_mse, Wall_Time_s=result.total_time,
                            Execution='serial_reference', Steps=config.steps,
                            Candidates=config.candidates if method == 'hybrid_ts' else None,
                            Tenure=config.tenure if method == 'hybrid_ts' else None,
                            Rematch_Interval=config.rematch_every,
                            Improvement_vs_Pure_SA_pct=100*(pure.best_mse-result.best_mse)/pure.best_mse))
    parallel_results = {}
    for letter, label in LABELS.items():
        config = trial_config(letter, configs['hybrid_ts'])
        identity = trial_identity(image, target, config)
        result = hybrid.load_cache(FOLDER/label, 'einstein', 'hybrid_ts', identity, dominoes, target)
        if result is None:
            raise RuntimeError(f'Trial did not produce a valid cache: {label}')
        parallel_results[letter] = result
        records.append(dict(Trial=label, Best_MSE=result.best_mse, Wall_Time_s=result.total_time,
                            Execution=MODE, Steps=config.steps, Candidates=config.candidates,
                            Tenure=config.tenure, Rematch_Interval=config.rematch_every,
                            Improvement_vs_Pure_SA_pct=100*(pure.best_mse-result.best_mse)/pure.best_mse))
    with (FOLDER/'tuning_summary_einstein.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (FOLDER/'tuning_summary_einstein.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    for detail in (False, True):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axhline(pure.best_mse, color='blue', linestyle='--', linewidth=1, alpha=.6,
                   label=f'Pure SA reference MSE={pure.best_mse:.4f}')
        ax.axhline(original.best_mse, color='orange', linestyle='--', linewidth=1, alpha=.6,
                   label=f'Original TS reference MSE={original.best_mse:.4f}')
        for letter, color in [('C', 'green'), ('D', 'purple')]:
            result = parallel_results[letter]
            ax.step(result.times, result.best_history, where='post', color=color, linewidth=1.5,
                    label=f'{LABELS[letter]} (final={result.best_mse:.4f})')
            for event in result.events:
                ax.plot(event['end_time'], event['best_after'], 'o', color=color,
                        markerfacecolor='white', markersize=4)
        if detail:
            ax.set_ylim(min(pure.best_mse, *(r.best_mse for r in parallel_results.values()))-.05, 2.12)
        ax.set_xlabel('Elapsed Time (s; concurrent runs)')
        ax.set_ylabel('Best MSE')
        ax.set_title('Einstein Hybrid-TS: C / D Parallel Trials' + (' - Detail' if detail else ''))
        ax.grid(True, alpha=.3)
        ax.legend(loc='upper right', framealpha=1)
        fig.tight_layout()
        suffix = '_detail' if detail else ''
        fig.savefig(FOLDER/f'convergence_parallel_einstein{suffix}.png', dpi=150)
        plt.close(fig)
    print('\nTrial                    Best MSE    Wall time (s)    Execution', flush=True)
    for row in records:
        print(f"{row['Trial']:<24} {row['Best_MSE']:.6f}    {row['Wall_Time_s']:10.2f}    {row['Execution']}", flush=True)
    print('Saved:', FOLDER, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--worker', choices=list(LABELS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_trial(args.worker, args.force)
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    processes = []
    started = time.perf_counter()
    try:
        for letter in LABELS:
            command = [sys.executable, '-X', 'utf8', '-B', '-u', str(Path(__file__).resolve()), '--worker', letter]
            if args.force:
                command.append('--force')
            process = subprocess.Popen(command, stdout=sys.stdout, stderr=sys.stderr,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            processes.append((letter, process))
            print(f'Started {LABELS[letter]} concurrently: PID={process.pid}', flush=True)
        errors = [(letter, process.wait()) for letter, process in processes]
        if any(code != 0 for _, code in errors):
            raise RuntimeError(f'Worker failures: {errors}')
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    print(f'Both workers finished; elapsed including output generation: {time.perf_counter()-started:.2f}s', flush=True)
    summarize()


if __name__ == '__main__':
    main()
