## Hybrid Benchmark - fudan

| Algorithm | Final MSE | Total Time (s) | Improvement vs Pure SA (%) | Time to SA target (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Baseline (Hungarian) | 0.8705 | 0.42 | 94.14 | 0.42 | 0.06 |
| Pure SA | 14.8625 | 0.03 | 0.00 | 0.02 | 1.00 |
| Hybrid-SA | 0.8239 | 1.29 | 94.46 | 0.01 | 3.41 |
| Hybrid-TS | 0.7795 | 2.12 | 94.75 | 0.43 | 0.05 |

Time-to-target threshold: Pure SA final MSE = 14.8625000000.
N/A in time/speedup columns means the target was not reached; values below 1 mean slower.
Improvement = 100 * (Pure SA MSE - method MSE) / Pure SA MSE; negative means worse.
Times include initialization, search and exact matching, but exclude shared image preprocessing, plotting and file I/O.
Cached results retain original measurements. These are single-seed runs, not statistical averages.

| Algorithm | Measurement timestamp | Loaded from cache |
|---|---|---|
| Baseline (Hungarian) | 2026-12-10T15:52:24.681594+08:00 | False |
| Pure SA | 2026-12-10T15:52:24.731642+08:00 | False |
| Hybrid-SA | 2026-12-10T15:52:26.035611+08:00 | False |
| Hybrid-TS | 2026-12-10T15:52:28.171203+08:00 | False |
