"""Run isolated A/B tuning trials for Einstein Hybrid-TS.

python -X utf8 -u code/tune_einstein_hybrid_ts.py
Add --force to recompute the two trials. The original v3 results are not replaced.
Existing Baseline/Pure SA/Hybrid-SA results are loaded from their verified caches.
"""
import argparse
import csv
import json
import logging
import math
import sys
from dataclasses import replace, asdict
from datetime import datetime

import matplotlib.pyplot as plt

import domino_art_v3_hybrid as hybrid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    folder = hybrid.RESULTS_DIR / 'tuning_einstein_ts'
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / f'tuning_{datetime.now():%Y%m%d_%H%M%S_%f}.log'
    hybrid.LOG.handlers.clear()
    hybrid.LOG.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding='utf-8')):
        handler.setFormatter(logging.Formatter('%(message)s'))
        hybrid.LOG.addHandler(handler)
    log = hybrid.LOG.info
    log('Einstein Hybrid-TS A/B tuning; original results are preserved.')
    log('Log: %s', log_path)
    image_path = hybrid.FIGURES_DIR / 'einstein.jpg'
    target = hybrid.v2.quantile_quantize(hybrid.v2.load_image(str(image_path)))
    dominoes = hybrid.v2.generate_dominoes(hybrid.K)
    slots = hybrid.v2.build_horizontal_slots(hybrid.H, hybrid.W)
    references, reference_configs = {}, {}
    for method in hybrid.METHODS:
        _, meta_path = hybrid.cache_paths(hybrid.RESULTS_DIR, 'einstein', method)
        metadata = json.loads(meta_path.read_text(encoding='utf-8'))
        config = hybrid.Config(**metadata['identity']['config'])
        identity = hybrid.cache_identity(image_path, target, config)
        result = hybrid.load_cache(hybrid.RESULTS_DIR, 'einstein', method, identity, dominoes, target)
        if result is None:
            raise RuntimeError(f'A valid reference cache is required: {method}')
        references[method], reference_configs[method] = result, config
    original_config = reference_configs['hybrid_ts']
    trials = [('A_steps300k', replace(original_config, steps=300_000)),
              ('B_rematch10k', replace(original_config, steps=150_000, rematch_every=10_000))]
    experiments = [('Original Hybrid-TS', original_config, references['hybrid_ts'])]
    for label, config in trials:
        trial_folder = folder / label
        trial_folder.mkdir(exist_ok=True)
        identity = hybrid.cache_identity(image_path, target, config)
        result = None if args.force else hybrid.load_cache(
            trial_folder, 'einstein', 'hybrid_ts', identity, dominoes, target)
        log('\n%s\n%s: %s', '='*65, label, json.dumps(asdict(config)))
        if result is None:
            result = hybrid.run_ts(dominoes, slots, target, config)
            hybrid.save_cache(trial_folder, 'einstein', 'hybrid_ts', identity, result)
        else:
            log('CACHE: retaining original measured time %.3fs', result.total_time)
        if label == 'A_steps300k':
            # A must reproduce the existing trajectory up to the old budget.
            for event, old_event in zip(result.events, references['hybrid_ts'].events):
                assert event['step'] == old_event['step']
                for key in ('current_before', 'current_after', 'best_after'):
                    assert math.isclose(event[key], old_event[key], abs_tol=1e-8)
            log('[PASS] A reproduces all five original rematching checkpoints through step 150,000.')
        assert len(result.events) == config.steps // config.rematch_every
        all_results = dict(references, hybrid_ts=result)
        hybrid.save_convergence(all_results, 'einstein', trial_folder)
        hybrid.save_comparison(all_results, dominoes, target, 'einstein', trial_folder)
        hybrid.save_summary(all_results, 'einstein', trial_folder)
        experiments.append((label, config, result))
        log('Saved isolated trial: %s', trial_folder)

    pure = references['pure_sa']
    original = references['hybrid_ts']
    pure_hit = hybrid.first_hit(pure, pure.best_mse)
    rows = []
    for label, config, result in experiments:
        hit = hybrid.first_hit(result, pure.best_mse)
        rows.append(dict(Trial=label, Steps=config.steps, Candidates=config.candidates,
                         Tenure=config.tenure, Rematch_Interval=config.rematch_every,
                         Initial_Seed=config.initial_seed, Search_Seed=config.search_seed,
                         Best_MSE=result.best_mse, Total_Time_s=result.total_time,
                         Improvement_vs_Original_TS_pct=100*(original.best_mse-result.best_mse)/original.best_mse,
                         Improvement_vs_Pure_SA_pct=100*(pure.best_mse-result.best_mse)/pure.best_mse,
                         Time_to_Pure_SA_MSE_s=hit, Speedup_at_Pure_SA_MSE=pure_hit/hit if hit else None,
                         Pure_SA_MSE=pure.best_mse, Pure_SA_Total_Time_s=pure.total_time,
                         Cached=result.cached, Measured_At=result.measured_at))
    with (folder/'tuning_summary_einstein.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder/'tuning_summary_einstein.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    for detail in (False, True):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.step(pure.times, pure.best_history, where='post', color='blue', linewidth=1.5,
                label=f'Pure SA (final={pure.best_mse:.4f})')
        end = max(r.total_time for _, _, r in experiments)
        ax.axhline(pure.best_mse, color='blue', linestyle='--', linewidth=1, alpha=.3)
        for (label, _, result), color in zip(experiments, ['orange', 'green', 'purple']):
            ax.step(result.times, result.best_history, where='post', color=color, linewidth=1.5,
                    label=f'{label} (final={result.best_mse:.4f})')
            for event in result.events:
                ax.plot(event['end_time'], event['best_after'], 'o', color=color,
                        markerfacecolor='white', markersize=4)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Best MSE')
        ax.set_title('Einstein Hybrid-TS Tuning' + (' (Low-MSE Detail)' if detail else ''))
        if detail:
            ax.set_ylim(min([pure.best_mse]+[r.best_mse for _, _, r in experiments])-.05, 2.12)
            ax.set_xlim(0, end*1.03)
        ax.legend(loc='upper right', framealpha=1)
        ax.grid(True, alpha=.3)
        fig.tight_layout()
        suffix = '_detail' if detail else ''
        fig.savefig(folder/f'convergence_tuning_einstein{suffix}.png', dpi=150)
        plt.close(fig)
    log('\n%-23s %12s %12s %15s', 'Trial', 'Best MSE', 'Time (s)', 'vs Pure SA (%)')
    for row in rows:
        log('%-23s %12.6f %12.2f %15.2f', row['Trial'], row['Best_MSE'], row['Total_Time_s'],
            row['Improvement_vs_Pure_SA_pct'])
    log('Pure SA reference MSE: %.8f', pure.best_mse)
    log('Tuning completed: %s', folder)


if __name__ == '__main__':
    main()
