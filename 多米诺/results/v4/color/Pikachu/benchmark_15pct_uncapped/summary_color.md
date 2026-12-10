# Color reconstruction and whole-set procurement

30-combination design: 5 methods x 6 lambdas. Seed=42; nominal budget=60s each; serial execution.

| Method | Lambda | RGB MSE | Sets | J | Time (s) |
|---|---:|---:|---:|---:|---:|
| Fixed tiling + exact | 0 | 0.016888 | 529 | 0.016888 | 0.00 |
| Pure SA | 0 | 0.016610 | 489 | 0.016610 | 60.00 |
| Pure TS | 0 | 0.017236 | 436 | 0.017236 | 60.00 |
| Hybrid-SA | 0 | 0.016469 | 533 | 0.016469 | 60.00 |
| Hybrid-TS | 0 | 0.016574 | 534 | 0.016574 | 60.00 |
| Fixed tiling + exact | 0.001 | 0.021582 | 64 | 0.024582 | 60.32 |
| Pure SA | 0.001 | 0.027635 | 25 | 0.028197 | 60.00 |
| Pure TS | 0.001 | 0.028816 | 23 | 0.029254 | 60.00 |
| Hybrid-SA | 0.001 | 0.026647 | 28 | 0.027397 | 60.00 |
| Hybrid-TS | 0.001 | 0.027553 | 25 | 0.028116 | 60.00 |
| Fixed tiling + exact | 0.002 | 0.023157 | 47 | 0.027032 | 60.41 |
| Pure SA | 0.002 | 0.031784 | 18 | 0.032034 | 60.00 |
| Pure TS | 0.002 | 0.031976 | 18 | 0.032226 | 60.00 |
| Hybrid-SA | 0.002 | 0.029537 | 21 | 0.030162 | 60.00 |
| Hybrid-TS | 0.002 | 0.030458 | 20 | 0.030958 | 60.00 |
| Fixed tiling + exact | 0.003 | 0.024305 | 39 | 0.028618 | 60.34 |
| Pure SA | 0.003 | 0.032769 | 17 | 0.032957 | 60.00 |
| Pure TS | 0.003 | 0.032943 | 17 | 0.033130 | 60.00 |
| Hybrid-SA | 0.003 | 0.030341 | 20 | 0.031091 | 60.00 |
| Hybrid-TS | 0.003 | 0.031090 | 19 | 0.031652 | 60.00 |
| Fixed tiling + exact | 0.01 | 0.029840 | 22 | 0.033590 | 60.30 |
| Pure SA | 0.01 | 0.034950 | 16 | 0.034950 | 60.00 |
| Pure TS | 0.01 | 0.032740 | 17 | 0.033365 | 60.00 |
| Hybrid-SA | 0.01 | 0.030793 | 19 | 0.032668 | 60.00 |
| Hybrid-TS | 0.01 | 0.032585 | 17 | 0.033210 | 60.00 |
| Fixed tiling + exact | 0.03 | 0.035062 | 16 | 0.035062 | 60.17 |
| Pure SA | 0.03 | 0.035010 | 16 | 0.035010 | 60.00 |
| Pure TS | 0.03 | 0.032707 | 17 | 0.034582 | 60.00 |
| Hybrid-SA | 0.03 | 0.034634 | 16 | 0.034634 | 60.00 |
| Hybrid-TS | 0.03 | 0.034204 | 16 | 0.034204 | 60.00 |

## Model and interpretation

Grid 40x44: exactly 880 dominoes cover every cell, including the background. Four colored bodies; pure white pips; radius 15%. No white-body tiles.
Each purchased Double-9 set provides exactly one copy of each of 55 unordered point pairs. Sets of color c = max_t used[c,t]. Unused purchased tiles are allowed.
J = RGB_MSE + lambda * (K-16)/16. No purchase ceiling. Equal cost per purchased set is assumed. The natural K <= 880 bound follows from only using 880 tiles and cannot exclude any layout.
RGB MSE compares each rendered half-tile mean RGB to the resized original RGB target, both in [0,1]; it is not the old grayscale 0..9 MSE.
Loss templates include the actual pips, overlap, antialiasing, frame and divider. Final rendered pixels are independently checked against the optimized MSE.
Best means lowest J at the current lambda; MSE and set count of that incumbent can individually increase. J values across different lambdas are not directly ranked.
At positive lambda, the baseline fixes horizontal tiling and searches procurement vectors using repeated exact assignments. It is not a globally optimal joint procurement solver.
At lambda=0, procurement disappears: fixed-tiling exact assignment chooses each slot independently with unlimited copies. The baseline then finishes immediately. Hybrid rematches use the same exact reduction, avoiding redundant stock columns. Pure methods retain their local search without global assignment.
All four heuristic methods share re-tile/swap/flip/replacement/capacity-repair probabilities 40/20/10/29/1%. Pure methods never call Hungarian.
SA temperature is calibrated from 400 initial proposal deltas (independent calibration seed), cooling exponentially over elapsed time. TS samples 25 attempts/step, tenure 30.
Hybrid-TS rematches at 20/40/60/80/95% of the time budget; Hybrid-SA at 55/65/75/85/95%. Current capacity and up to three neighboring procurement vectors are considered.
Exact matching is conditionally optimal for fixed capacities and fixed tiling; the full joint search remains heuristic.
Initialization, temperature calibration and exact matching are charged to the per-run time budget. Shared image/template preprocessing and plotting are excluded.
An in-flight search iteration or exact solve is allowed to finish, so measured time can slightly exceed the nominal budget. Time-limited trajectories can vary with machine load.
One fixed seed per combination: these results are descriptive and do not establish statistical significance.
Red-region MSE uses min(R-G,R-B)>0.20 on the resized target. This diagnostic mask is not used to optimize or weight the objective.
Old 32-set runs are reused only as explicitly labelled prior reference outcomes. They are not relabelled as uncapped search trajectories; their cap-rejected moves were not recorded. Formal uncapped runs start from the same original seed and initial stock.
All completed combinations are checksummed and cached. Each run directory includes a render, mean-color reconstruction, full type inventory, procurement list, convergence trace and matching events.

## Lowest-J method at each lambda

- lambda=0: Hybrid-SA, RGB MSE=0.016469, sets=533, J=0.016469.
- lambda=0.001: Fixed tiling + exact, RGB MSE=0.021582, sets=64, J=0.024582.
- lambda=0.002: Fixed tiling + exact, RGB MSE=0.023157, sets=47, J=0.027032.
- lambda=0.003: Fixed tiling + exact, RGB MSE=0.024305, sets=39, J=0.028618.
- lambda=0.01: Hybrid-SA, RGB MSE=0.030793, sets=19, J=0.032668.
- lambda=0.03: Hybrid-TS, RGB MSE=0.034204, sets=16, J=0.034204.

## Reused previous results

20 previously saved solutions were checked against the same target, renderer and objective and reused as labelled references. No previous optimizer was rerun. Their timing is not merged into uncapped convergence plots.

| Lambda | Best available method | Source | RGB MSE | Sets | Red tiles used |
|---:|---|---|---:|---:|---:|
| 0 | Hybrid-SA | uncapped | 0.016469 | 533 | 9 |
| 0.001 | Fixed tiling + exact | uncapped | 0.021582 | 64 | 8 |
| 0.002 | Fixed tiling + exact | uncapped | 0.023157 | 47 | 0 |
| 0.003 | Fixed tiling + exact | uncapped | 0.024305 | 39 | 0 |
| 0.01 | Hybrid-SA | previous_cap32 | 0.030790 | 19 | 0 |
| 0.03 | Hybrid-SA | previous_cap32 | 0.034105 | 16 | 0 |

## Re-score all saved feasible layouts

55 layouts (new uncapped runs plus all old capped runs) are re-scored at each lambda. This reuses previously computed solutions without claiming that they were obtained by a new run at the evaluation lambda. The result is a finite-candidate envelope, not a global optimum.

| Evaluation lambda | Method | Source | Original lambda | RGB MSE | Sets | Re-scored J | Red tiles |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | Hybrid-SA | uncapped | 0 | 0.016469 | 533 | 0.016469 | 9 |
| 0.001 | Fixed tiling + exact | uncapped | 0.001 | 0.021582 | 64 | 0.024582 | 8 |
| 0.002 | Fixed tiling + exact | uncapped | 0.002 | 0.023157 | 47 | 0.027032 | 0 |
| 0.003 | Hybrid-SA | previous_cap32 | 0 | 0.025134 | 32 | 0.028134 | 0 |
| 0.01 | Hybrid-SA | uncapped | 0.002 | 0.029537 | 21 | 0.032662 | 0 |
| 0.03 | Hybrid-SA | previous_cap32 | 0.03 | 0.034105 | 16 | 0.034105 | 0 |
