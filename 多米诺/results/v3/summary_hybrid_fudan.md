## Hybrid Benchmark - fudan

| Algorithm | Final MSE | Total Time (s) | Improvement vs Pure SA (%) | Time to SA target (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Baseline (Hungarian) | 0.8705 | 0.42 | -117.61 | N/A | N/A |
| Pure SA | 0.4000 | 30.05 | 0.00 | 29.82 | 1.00 |
| Hybrid-SA | 0.7591 | 20.75 | -89.77 | N/A | N/A |
| Hybrid-TS | 0.3864 | 47.67 | 3.41 | 28.66 | 1.04 |

Time-to-target threshold: Pure SA final MSE = 0.4000000000.
N/A in time/speedup columns means the target was not reached; values below 1 mean slower.
Improvement = 100 * (Pure SA MSE - method MSE) / Pure SA MSE; negative means worse.
Times include initialization, search and exact matching, but exclude shared image preprocessing, plotting and file I/O.
Cached results retain original measurements. These are single-seed runs, not statistical averages.

| Algorithm | Measurement timestamp | Loaded from cache |
|---|---|---|
| Baseline (Hungarian) | 2026-12-10T15:54:49.819208+08:00 | True |
| Pure SA | 2026-12-10T15:55:19.880403+08:00 | True |
| Hybrid-SA | 2026-12-10T15:55:40.642523+08:00 | True |
| Hybrid-TS | 2026-12-10T15:56:28.325876+08:00 | True |
