## Hybrid Benchmark - einstein

| Algorithm | Final MSE | Total Time (s) | Improvement vs Pure SA (%) | Time to SA target (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Baseline (Hungarian) | 2.9727 | 0.45 | -69.21 | N/A | N/A |
| Pure SA | 1.7568 | 30.23 | 0.00 | 30.06 | 1.00 |
| Hybrid-SA | 2.4000 | 20.74 | -36.61 | N/A | N/A |
| Hybrid-TS | 1.8307 | 92.87 | -4.20 | N/A | N/A |

Time-to-target threshold: Pure SA final MSE = 1.7568181818.
N/A in time/speedup columns means the target was not reached; values below 1 mean slower.
Improvement = 100 * (Pure SA MSE - method MSE) / Pure SA MSE; negative means worse.
Times include initialization, search and exact matching, but exclude shared image preprocessing, plotting and file I/O.
Cached results retain original measurements. These are single-seed runs, not statistical averages.

| Algorithm | Measurement timestamp | Loaded from cache |
|---|---|---|
| Baseline (Hungarian) | 2026-12-10T15:56:29.471978+08:00 | True |
| Pure SA | 2026-12-10T15:56:59.712930+08:00 | True |
| Hybrid-SA | 2026-12-10T15:57:20.468304+08:00 | True |
| Hybrid-TS | 2026-12-10T16:11:17.237722+08:00 | False |
