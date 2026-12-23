"""灰度实验。比较横铺匈牙利分配、局部搜索、模拟退火、禁忌搜索和遗传算法。"""
import numpy as np

import domino_core as core
import hybrid
from domino_core import State, apply_move, best_orientation, propose_move
from reporting import comparisons, convergence, plt, save, write_csv

NAMES = {'baseline': 'Baseline (Hungarian)', 'ls': 'LS', 'sa': 'SA', 'ts': 'TS', 'ga': 'GA'}


def run_ls(dominoes, slots, target, restarts=5, limit=200_000, seed=7):
    """一次扫描依次尝试翻转、交换和局部重铺，直到整轮没有改善。"""
    rng = np.random.RandomState(seed)
    n = len(slots)
    curves = []
    best = None
    for _ in range(restarts):
        s = State(dominoes, slots, target, rng.permutation(n), rng.randint(2, size=n))
        accepted = 0
        trace = [(0, s.current_mse)]
        while accepted < limit:
            before = accepted
            for op in range(3):
                for i in range(n):
                    move = propose_move(s, rng, op=op, i=i if op == 0 else None)
                    if move is not None and move.delta < -1e-10:
                        apply_move(s, move)
                        accepted += 1
                        if op == 2 or accepted == limit:
                            break
                if accepted == limit:
                    break
            if accepted - trace[-1][0] >= 100:
                trace.append((accepted, s.current_mse))
            if before == accepted:
                break
        if trace[-1][0] != accepted:
            trace.append((accepted, s.current_mse))
        curves.append(np.array(trace))
        if best is None or s.current_mse < best[3]:
            best = (s.assignment, s.orientation, s.tiles, s.current_mse)
    return best, curves


def run_ts(dominoes, slots, target, steps=500_000, candidates=40, tenure=30, seed=99):
    rng = np.random.RandomState(seed)
    n = len(slots)
    s = State(dominoes, slots, target, rng.permutation(n), rng.randint(2, size=n))
    history = np.empty(steps+1)
    history[0] = s.best_mse
    tabu = {}
    for step in range(1, steps+1):
        chosen = None
        for _ in range(candidates):
            move = propose_move(s, rng)
            if move is None:
                continue
            if any(i in tabu for i in move.affected) and s.current_mse + move.delta >= s.best_mse:
                continue
            if chosen is None or move.delta < chosen.delta:
                chosen = move
        if chosen is not None:
            apply_move(s, chosen)
            s.remember_best()
            for i in chosen.affected:
                tabu[i] = tenure
            tabu = {k: v-1 for k, v in tabu.items() if v > 1}
        history[step] = s.best_mse
        if step % 100_000 == 0:
            print(f'  TS {step}/{steps}  MSE={s.best_mse:.4f}', flush=True)
    return (s.best_assignment, s.best_orientation, s.best_tiles, s.best_mse,
            np.linspace(0, 100, steps+1), history)


def run_ga(dominoes, slots, G, pop_size=100, n_generations=500, elite_frac=0.1,
           cx_rate=0.8, mut_rate=0.2, seed=42):
    rng = np.random.RandomState(seed)
    n_slots = len(slots)
    total_cells = G.size
    n_elite = max(1, int(pop_size * elite_frac))

    cost_cache = {}
    for i in range(n_slots):
        for j in range(n_slots):
            cost_cache[(i, j)] = best_orientation(slots[j], dominoes[i], G)

    def evaluate(perm):
        total_err = sum(cost_cache[(perm[j], j)][0] for j in range(n_slots))
        return total_err / total_cells

    def order_crossover(p1, p2):
        n = len(p1)
        start, end = sorted(rng.choice(n, 2, replace=False))
        child = [None] * n
        child[start:end + 1] = p1[start:end + 1]
        kept = set(child[start:end + 1])
        remaining = [x for x in p2 if x not in kept]
        idx = 0
        for i in range(n):
            if child[i] is None:
                child[i] = remaining[idx]
                idx += 1
        return np.array(child)

    def swap_mutation(perm):
        i, j = rng.choice(n_slots, 2, replace=False)
        perm[i], perm[j] = perm[j], perm[i]
        return perm

    population = [rng.permutation(n_slots) for _ in range(pop_size)]
    fitness = np.array([evaluate(ind) for ind in population])
    best_idx = np.argmin(fitness)
    best_perm = population[best_idx].copy()
    best_mse = fitness[best_idx]
    mse_history = [best_mse]

    for gen in range(n_generations):
        elite_indices = np.argsort(fitness)[:n_elite]
        new_population = [population[i].copy() for i in elite_indices]

        while len(new_population) < pop_size:
            p1 = population[rng.choice(pop_size)]
            p2 = population[rng.choice(pop_size)]
            child = order_crossover(p1, p2) if rng.random() < cx_rate else p1.copy()
            if rng.random() < mut_rate:
                child = swap_mutation(child)
            new_population.append(child)

        population = new_population
        fitness = np.array([evaluate(ind) for ind in population])
        gen_best = np.argmin(fitness)
        if fitness[gen_best] < best_mse:
            best_mse = fitness[gen_best]
            best_perm = population[gen_best].copy()
        mse_history.append(best_mse)

        if (gen + 1) % 100 == 0:
            print(f"  GA gen {gen+1}/{n_generations}, best MSE={best_mse:.4f}")

    ga_pct = [i / n_generations * 100 for i in range(len(mse_history))]
    assignment = best_perm
    orientation = np.zeros(n_slots, dtype=int)
    for j in range(n_slots):
        _, orientation[j] = cost_cache[(assignment[j], j)]
    return assignment, orientation, slots, best_mse, ga_pct, mse_history


def export(folder, name, runs, curves):
    folder.mkdir(parents=True, exist_ok=True)
    best = min(curves, key=lambda trace: trace[-1, 1])
    runs['ls'] = (*runs['ls'][:4], best[:, 0]*100/max(1, best[-1, 0]), best[:, 1])
    write_csv(folder/f'ls_restarts_{name}.csv', [
        dict(Restart=i, Accepted=int(n), MSE=m)
        for i, trace in enumerate(curves, 1) for n, m in trace])
    if name == 'fudan':
        fig, ax = plt.subplots(figsize=(9, 3.2), layout='constrained')
        offset = 0
        for i, trace in enumerate(curves, 1):
            x, y = trace.T
            selected = trace is best
            ax.plot(x+offset, y, color='#146b40' if selected else '#279354',
                    lw=3.5 if selected else 2)
            ax.text(offset+x[-1]*.65, 6, f'#{i}\n{y[-1]:.4f}', ha='center',
                    weight='bold' if selected else 'normal',
                    color='#146b40' if selected else '#233645')
            offset += x[-1]
        ax.grid(alpha=.2)
        ax.set(xlabel='Accepted moves (cumulative)', ylabel='MSE', xlim=(0, offset))
        save(fig, folder/'ls_restarts_fudan.png')

    rows, history = [], []
    for method, label in NAMES.items():
        a, o, tiles, mse, x, y = runs[method]
        # 保存等间距的进度样本，并保留起点和终点。
        idx = np.unique(np.linspace(0, len(y)-1, min(len(y), 10_001), dtype=int))
        x, y = np.asarray(x)[idx], np.asarray(y)[idx]
        mse = round(mse*core.H*core.W)/(core.H*core.W)
        rows.append(dict(Image=name, Method=label, MSE=mse))
        runs[method] = (a, o, tiles, mse, x, y)
        history.extend(dict(Method=label, Progress_pct=p, MSE=v) for p, v in zip(x, y))
    write_csv(folder/f'trace_{name}.csv', history)
    comparisons(folder, name, NAMES, runs)
    convergence(folder, name, NAMES, runs)
    return rows


def main(folder):
    rows = []
    for name in core.IMAGES:
        print(f'Grayscale / {name}', flush=True)
        args = core.inputs(name)
        base = hybrid.run_baseline(*args, hybrid.CONFIGS['baseline'])
        ls, curves = run_ls(*args)
        config = hybrid.CONFIGS['pure_sa']
        history = np.empty(config.steps+1)
        sa = hybrid.run_sa(*args, config, current=history)
        runs = {
            'baseline': (base.assignment, base.orientation, base.tiles, base.best_mse,
                         [0., 100.], [base.best_mse]*2),
            'ls': ls,
            'sa': (sa.assignment, sa.orientation, sa.tiles, sa.best_mse,
                   np.linspace(0, 100, len(history)), history),
            'ts': run_ts(*args),
            'ga': run_ga(*args),
        }
        rows.extend(export(folder, name, runs, curves))
    write_csv(folder/'summary.csv', rows)
