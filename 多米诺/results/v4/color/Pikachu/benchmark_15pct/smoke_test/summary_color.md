# Color reconstruction and whole-set procurement

25-combination design: 5 methods x 5 lambdas. Seed=42; nominal budget=2s each; serial execution.

| Method | Lambda | RGB MSE | Sets | J | Time (s) |
|---|---:|---:|---:|---:|---:|
| Fixed tiling + Hungarian | 0 | 0.027789 | 27 | 0.027789 | 2.13 |
| Pure SA | 0 | 0.026426 | 32 | 0.026426 | 2.00 |
| Pure TS | 0 | 0.026884 | 32 | 0.026884 | 2.00 |
| Hybrid-SA | 0 | 0.025654 | 32 | 0.025654 | 2.04 |
| Hybrid-TS | 0 | 0.025863 | 32 | 0.025863 | 2.20 |
| Fixed tiling + Hungarian | 0.003 | 0.028217 | 26 | 0.030092 | 2.07 |
| Pure SA | 0.003 | 0.033117 | 18 | 0.033492 | 2.00 |
| Pure TS | 0.003 | 0.033965 | 17 | 0.034152 | 2.00 |
| Hybrid-SA | 0.003 | 0.031612 | 19 | 0.032174 | 2.08 |
| Hybrid-TS | 0.003 | 0.032425 | 18 | 0.032800 | 2.05 |
| Fixed tiling + Hungarian | 0.01 | 0.029756 | 23 | 0.034131 | 2.12 |
| Pure SA | 0.01 | 0.034554 | 17 | 0.035179 | 2.00 |
| Pure TS | 0.01 | 0.036417 | 16 | 0.036417 | 2.00 |
| Hybrid-SA | 0.01 | 0.033436 | 17 | 0.034061 | 2.05 |
| Hybrid-TS | 0.01 | 0.033910 | 17 | 0.034535 | 2.03 |
| Fixed tiling + Hungarian | 0.03 | 0.033782 | 17 | 0.035657 | 2.10 |
| Pure SA | 0.03 | 0.037883 | 16 | 0.037883 | 2.00 |
| Pure TS | 0.03 | 0.036374 | 16 | 0.036374 | 2.00 |
| Hybrid-SA | 0.03 | 0.035698 | 16 | 0.035698 | 2.04 |
| Hybrid-TS | 0.03 | 0.035260 | 16 | 0.035260 | 2.04 |
| Fixed tiling + Hungarian | 0.1 | 0.035406 | 16 | 0.035406 | 2.13 |
| Pure SA | 0.1 | 0.040182 | 16 | 0.040182 | 2.00 |
| Pure TS | 0.1 | 0.036479 | 16 | 0.036479 | 2.00 |
| Hybrid-SA | 0.1 | 0.035444 | 16 | 0.035444 | 2.07 |
| Hybrid-TS | 0.1 | 0.034982 | 16 | 0.034982 | 2.04 |

## Model and interpretation

Grid 40x44: exactly 880 dominoes cover every cell, including the background. Four colored bodies; pure white pips; radius 15%. No white-body tiles.
Each purchased Double-9 set provides exactly one copy of each of 55 unordered point pairs. Sets of color c = max_t used[c,t]. Unused purchased tiles are allowed.
J = RGB_MSE + lambda * (K-16)/16, with 16 <= K <= 32. Equal cost per purchased set is assumed.
RGB MSE compares each rendered half-tile mean RGB to the resized original RGB target, both in [0,1]; it is not the old grayscale 0..9 MSE.
Loss templates include the actual pips, overlap, antialiasing, frame and divider. Final rendered pixels are independently checked against the optimized MSE.
Best means lowest J at the current lambda; MSE and set count of that incumbent can individually increase. J values across different lambdas are not directly ranked.
The baseline fixes horizontal tiling and searches procurement vectors using repeated exact assignments. It is not a globally optimal joint procurement solver.
All four heuristic methods share re-tile/swap/flip/replacement/capacity-repair probabilities 40/20/10/29/1%. Pure methods never call Hungarian.
SA temperature is calibrated from 400 initial proposal deltas (independent calibration seed), cooling exponentially over elapsed time. TS samples 25 attempts/step, tenure 30.
Hybrid-TS rematches at 20/40/60/80/95% of the time budget; Hybrid-SA at 55/65/75/85/95%. Current capacity and up to three neighboring procurement vectors are considered.
Exact matching is conditionally optimal for fixed capacities and fixed tiling; the full joint search remains heuristic.
Initialization, temperature calibration and exact matching are charged to the per-run time budget. Shared image/template preprocessing and plotting are excluded.
An in-flight search iteration or exact solve is allowed to finish, so measured time can slightly exceed the nominal budget. Time-limited trajectories can vary with machine load.
One fixed seed per combination: these results are descriptive and do not establish statistical significance.
All completed combinations are checksummed and cached. Each run directory includes a render, mean-color reconstruction, full type inventory, procurement list, convergence trace and matching events.

## Lowest-J method at each lambda

- lambda=0: Hybrid-SA, RGB MSE=0.025654, sets=32, J=0.025654.
- lambda=0.003: Fixed tiling + Hungarian, RGB MSE=0.028217, sets=26, J=0.030092.
- lambda=0.01: Hybrid-SA, RGB MSE=0.033436, sets=17, J=0.034061.
- lambda=0.03: Hybrid-TS, RGB MSE=0.035260, sets=16, J=0.035260.
- lambda=0.1: Hybrid-TS, RGB MSE=0.034982, sets=16, J=0.034982.
