# Color reconstruction and whole-set procurement

25-combination design: 5 methods x 5 lambdas. Seed=42; nominal budget=60s each; serial execution.

| Method | Lambda | RGB MSE | Sets | J | Time (s) |
|---|---:|---:|---:|---:|---:|
| Fixed tiling + Hungarian | 0 | 0.025858 | 32 | 0.025858 | 60.19 |
| Pure SA | 0 | 0.025421 | 32 | 0.025421 | 60.00 |
| Pure TS | 0 | 0.025423 | 32 | 0.025423 | 60.00 |
| Hybrid-SA | 0 | 0.025134 | 32 | 0.025134 | 60.00 |
| Hybrid-TS | 0 | 0.025216 | 32 | 0.025216 | 60.00 |
| Fixed tiling + Hungarian | 0.003 | 0.025858 | 32 | 0.028858 | 60.01 |
| Pure SA | 0.003 | 0.032506 | 17 | 0.032693 | 60.00 |
| Pure TS | 0.003 | 0.031944 | 18 | 0.032319 | 60.00 |
| Hybrid-SA | 0.003 | 0.030171 | 20 | 0.030921 | 60.00 |
| Hybrid-TS | 0.003 | 0.031074 | 19 | 0.031637 | 60.00 |
| Fixed tiling + Hungarian | 0.01 | 0.029840 | 22 | 0.033590 | 60.05 |
| Pure SA | 0.01 | 0.034810 | 16 | 0.034810 | 60.00 |
| Pure TS | 0.01 | 0.032740 | 17 | 0.033365 | 60.00 |
| Hybrid-SA | 0.01 | 0.030790 | 19 | 0.032665 | 60.00 |
| Hybrid-TS | 0.01 | 0.031709 | 18 | 0.032959 | 60.00 |
| Fixed tiling + Hungarian | 0.03 | 0.035062 | 16 | 0.035062 | 60.06 |
| Pure SA | 0.03 | 0.034983 | 16 | 0.034983 | 60.00 |
| Pure TS | 0.03 | 0.032707 | 17 | 0.034582 | 60.00 |
| Hybrid-SA | 0.03 | 0.034105 | 16 | 0.034105 | 60.00 |
| Hybrid-TS | 0.03 | 0.032524 | 17 | 0.034399 | 60.00 |
| Fixed tiling + Hungarian | 0.1 | 0.035062 | 16 | 0.035062 | 60.17 |
| Pure SA | 0.1 | 0.035700 | 16 | 0.035700 | 60.00 |
| Pure TS | 0.1 | 0.035570 | 16 | 0.035570 | 60.00 |
| Hybrid-SA | 0.1 | 0.034927 | 16 | 0.034927 | 60.00 |
| Hybrid-TS | 0.1 | 0.034225 | 16 | 0.034225 | 60.00 |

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

- lambda=0: Hybrid-SA, RGB MSE=0.025134, sets=32, J=0.025134.
- lambda=0.003: Fixed tiling + Hungarian, RGB MSE=0.025858, sets=32, J=0.028858.
- lambda=0.01: Hybrid-SA, RGB MSE=0.030790, sets=19, J=0.032665.
- lambda=0.03: Hybrid-SA, RGB MSE=0.034105, sets=16, J=0.034105.
- lambda=0.1: Hybrid-TS, RGB MSE=0.034225, sets=16, J=0.034225.
