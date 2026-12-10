# Color reconstruction and whole-set procurement

**SMOKE TEST ONLY: reduced budgets for pipeline validation; not the formal experiment.**

30-combination design: 5 methods x 6 lambdas. Seed=42; nominal budget=2s each; serial execution.

| Method | Lambda | RGB MSE | Sets | J | Time (s) |
|---|---:|---:|---:|---:|---:|
| Fixed tiling + exact | 0 | 0.016888 | 529 | 0.016888 | 0.00 |
| Pure SA | 0 | 0.021942 | 104 | 0.021942 | 2.00 |
| Pure TS | 0 | 0.022950 | 85 | 0.022950 | 2.00 |
| Hybrid-SA | 0 | 0.016744 | 523 | 0.016744 | 2.00 |
| Hybrid-TS | 0 | 0.016669 | 530 | 0.016669 | 2.00 |
| Fixed tiling + exact | 0.001 | 0.028217 | 26 | 0.028842 | 2.02 |
| Pure SA | 0.001 | 0.027161 | 31 | 0.028098 | 2.00 |
| Pure TS | 0.001 | 0.031216 | 20 | 0.031466 | 2.00 |
| Hybrid-SA | 0.001 | 0.026467 | 30 | 0.027342 | 2.12 |
| Hybrid-TS | 0.001 | 0.030888 | 20 | 0.031138 | 2.09 |
| Fixed tiling + exact | 0.002 | 0.027789 | 27 | 0.029164 | 2.23 |
| Pure SA | 0.002 | 0.031281 | 21 | 0.031906 | 2.00 |
| Pure TS | 0.002 | 0.033914 | 17 | 0.034039 | 2.00 |
| Hybrid-SA | 0.002 | 0.031064 | 20 | 0.031564 | 2.19 |
| Hybrid-TS | 0.002 | 0.032503 | 18 | 0.032753 | 2.13 |
| Fixed tiling + exact | 0.003 | 0.028217 | 26 | 0.030092 | 2.18 |
| Pure SA | 0.003 | 0.031753 | 20 | 0.032503 | 2.00 |
| Pure TS | 0.003 | 0.034043 | 17 | 0.034230 | 2.00 |
| Hybrid-SA | 0.003 | 0.030834 | 20 | 0.031584 | 2.05 |
| Hybrid-TS | 0.003 | 0.032587 | 18 | 0.032962 | 2.14 |
| Fixed tiling + exact | 0.01 | 0.029756 | 23 | 0.034131 | 2.01 |
| Pure SA | 0.01 | 0.034541 | 17 | 0.035166 | 2.00 |
| Pure TS | 0.01 | 0.036456 | 16 | 0.036456 | 2.00 |
| Hybrid-SA | 0.01 | 0.032757 | 18 | 0.034007 | 2.05 |
| Hybrid-TS | 0.01 | 0.035009 | 16 | 0.035009 | 2.12 |
| Fixed tiling + exact | 0.03 | 0.033782 | 17 | 0.035657 | 2.11 |
| Pure SA | 0.03 | 0.038178 | 16 | 0.038178 | 2.00 |
| Pure TS | 0.03 | 0.036518 | 16 | 0.036518 | 2.00 |
| Hybrid-SA | 0.03 | 0.035166 | 16 | 0.035166 | 2.14 |
| Hybrid-TS | 0.03 | 0.035260 | 16 | 0.035260 | 2.11 |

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

- lambda=0: Hybrid-TS, RGB MSE=0.016669, sets=530, J=0.016669.
- lambda=0.001: Hybrid-SA, RGB MSE=0.026467, sets=30, J=0.027342.
- lambda=0.002: Fixed tiling + exact, RGB MSE=0.027789, sets=27, J=0.029164.
- lambda=0.003: Fixed tiling + exact, RGB MSE=0.028217, sets=26, J=0.030092.
- lambda=0.01: Hybrid-SA, RGB MSE=0.032757, sets=18, J=0.034007.
- lambda=0.03: Hybrid-SA, RGB MSE=0.035166, sets=16, J=0.035166.
