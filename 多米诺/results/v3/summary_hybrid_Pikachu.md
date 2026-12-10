## Hybrid Benchmark - Pikachu

| Algorithm | Final MSE | Total Time (s) | Improvement vs Pure SA (%) | Time to SA target (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Baseline (Hungarian) | 1.5989 | 0.43 | -43.28 | N/A | N/A |
| Pure SA | 1.1159 | 29.65 | 0.00 | 29.56 | 1.00 |
| Hybrid-SA | 1.5045 | 20.36 | -34.83 | N/A | N/A |
| Hybrid-TS | 1.0841 | 46.34 | 2.85 | 18.64 | 1.59 |

Time-to-target threshold: Pure SA final MSE = 1.1159090909.
N/A in time/speedup columns means the target was not reached; values below 1 mean slower.
Improvement = 100 * (Pure SA MSE - method MSE) / Pure SA MSE; negative means worse.
Times include initialization, search and exact matching, but exclude shared image preprocessing, plotting and file I/O.
Cached results retain original measurements. These are single-seed runs, not statistical averages.

| Algorithm | Measurement timestamp | Loaded from cache |
|---|---|---|
| Baseline (Hungarian) | 2026-12-10T15:58:07.834787+08:00 | True |
| Pure SA | 2026-12-10T15:58:37.491839+08:00 | True |
| Hybrid-SA | 2026-12-10T15:58:57.861752+08:00 | True |
| Hybrid-TS | 2026-12-10T15:59:44.209996+08:00 | True |
