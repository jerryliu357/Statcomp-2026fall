## Einstein: ordinary vs edge-weighted objectives

**SMOKE TEST: reduced weighted budgets; not a valid performance comparison.**

| Algorithm | Optimized objective | Full MSE | Edge MSE | Weighted MSE | Edge improvement (%) | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| Pure SA | ordinary | 1.7568 | 2.1814 | 1.8799 | 0.0000 | 30.23 |
| Pure SA | weighted | 16.2114 | 15.2465 | 16.2941 | -598.9339 | 0.08 |
| Hybrid-SA | ordinary | 2.4000 | 3.1070 | 2.5773 | 0.0000 | 20.74 |
| Hybrid-SA | weighted | 2.9250 | 0.7442 | 2.3824 | 76.0479 | 1.61 |
| Hybrid-TS | ordinary | 1.8364 | 2.4047 | 1.9847 | 0.0000 | 46.25 |
| Hybrid-TS | weighted | 3.0580 | 0.6419 | 2.4598 | 73.3075 | 2.56 |

Weights: w = 1 + 4 E; mean(w) = 1.48025351.
Edge mask: E > 0.3, 215/1760 pixels; same mask for all solutions.
E is computed with Sobel on resized raw grayscale, before quantile quantization or jitter.
Optimization J = sum(w * error^2) / N. Reported weighted MSE = sum(w * error^2) / sum(w).
All final metrics are re-evaluated on the identical quantile target; solutions are selected by their own optimized objective.
SA temperatures AND the Hybrid-SA temperature gate are multiplied by mean(w); budgets and random seeds match v3.
Ordinary results are cached v3 references. Weighted times may include concurrent CPU contention; no serial speedup is claimed.
One fixed seed per method; these results do not establish statistical significance.
Face detail crop (r0, r1, c0, c1): (9, 24, 12, 33).
