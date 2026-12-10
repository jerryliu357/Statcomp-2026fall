"""Recover v2 plotting data without editing old algorithms; render progress figures.

python code/prepare_progress_figures.py recover --workers 3
python code/repair_v2_tabu_for_progress.py --workers 3
python code/prepare_progress_figures.py plot
python code/build_progress_notebook.py
Recovery is deterministic, cached, and never overwrites historical timing tables.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import domino_art_v1 as v1
import domino_art_v2_benchmark as v2
import fix_ls_v2 as ls_fix

ROOT = Path(__file__).resolve().parents[1]
PRESENT = ROOT / 'results' / 'presentation'
CACHE = PRESENT / 'v2_cache'
COLOR = ROOT / 'results/v4/color/Pikachu/benchmark_15pct_uncapped'
IMAGES = {'fudan': 'fudan.jpg', 'einstein': 'einstein.jpg', 'Pikachu': 'Pikachu.png'}
EXPECTED = {
    'fudan': dict(baseline=.8705, ls=.8750, sa=.4000, ts=.5398, ga=9.6557),
    'einstein': dict(baseline=2.9727, ls=2.3557, sa=1.7568, ts=2.1074, ga=11.4852),
    'Pikachu': dict(baseline=1.5989, ls=1.5170, sa=1.1159, ts=1.3159, ga=10.3023),
}
V2_NAMES = dict(baseline='Baseline', ls='Local Search', sa='Simulated Annealing',
                ts='Tabu Search', ga='Genetic Algorithm')
V3_NAMES = dict(baseline='Baseline (Hungarian)', pure_sa='Pure SA',
                hybrid_sa='Hybrid-SA', hybrid_ts='Hybrid-TS')
COLORS = dict(baseline='red', ls='green', sa='blue', ts='orange', ga='purple')
COLOR_COLORS = dict(baseline='red', pure_sa='blue', pure_ts='purple',
                    hybrid_sa='green', hybrid_ts='darkorange')


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_originals():
    path = PRESENT / 'original_manifest.json'
    if path.exists():
        return
    files = list((ROOT/'code').glob('*.py'))
    files += [p for p in (ROOT/'results').rglob('*')
              if p.is_file() and PRESENT not in p.parents and p.suffix != '.log']
    dump(path, {str(p.relative_to(ROOT)): sha(p) for p in files})


def inputs(name):
    target = v2.quantile_quantize(v2.load_image(str(ROOT/'figures'/IMAGES[name])))
    return target, v2.generate_dominoes(v2.K), v2.build_horizontal_slots(v2.H, v2.W)


def audit(a, o, tiles, dominoes, target, reported):
    counts = np.zeros(target.shape, dtype=int)
    adjacent = True
    for r1, c1, r2, c2 in tiles:
        counts[r1, c1] += 1
        counts[r2, c2] += 1
        adjacent &= abs(int(r1)-int(r2))+abs(int(c1)-int(c2)) == 1
    recomputed = v2.compute_total_mse(a, o, tiles, dominoes, target)
    rendered = v2.render_dominoes(a, o, tiles, dominoes, target)
    return dict(permutation=bool(np.array_equal(np.sort(a), np.arange(len(dominoes)))),
                orientations=bool(np.isin(o, [0, 1]).all()), adjacent=bool(adjacent),
                exact_cover=bool(np.all(counts == 1)), uncovered_cells=int(np.sum(counts == 0)),
                overlapping_cells=int(np.sum(counts > 1)),
                recomputed_mse=float(recomputed), rendered_mse=float(np.mean((rendered-target)**2)),
                mse_matches=bool(np.isclose(recomputed, reported, atol=1e-8, rtol=0)))


def recover_one(name):
    folder = CACHE/name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'recovery.log').open('a', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            print(f'[{time.strftime("%H:%M:%S")}] Recovering {name}', flush=True)
            target, ds, slots = inputs(name)
            for method in V2_NAMES:
                path = folder/f'{method}.npz'
                if path.exists() and path.with_suffix('.json').exists():
                    print(f'Cache hit: {method}', flush=True)
                    continue
                print(f'[{time.strftime("%H:%M:%S")}] START {method}', flush=True)
                started = time.perf_counter()
                extra = {}
                if method == 'baseline':
                    source = ROOT/'results/v3/cache'/f'{name}_baseline.npz'
                    with np.load(source) as data:
                        a, o, tiles = (data[k].copy() for k in ('assignment','orientation','tiles'))
                    mse = v2.compute_total_mse(a,o,tiles,ds,target)
                    x, y = [0., 100.], [mse, mse]
                    extra['reused_from'] = str(source.relative_to(ROOT))
                elif method == 'ls':
                    (a,o,tiles,mse), _, _ = v2.run_local_search(ds,slots,target,n_restarts=5)
                    detailed_mse, _, (steps, values) = ls_fix.run_ls_detailed(ds,slots,target)
                    assert np.isclose(mse,detailed_mse,atol=1e-8)
                    x = np.asarray(steps)/np.nanmax(steps)*100
                    y = values
                    extra['accepted_steps'] = steps
                elif method == 'sa':
                    rng = np.random.RandomState(42)
                    ia, io = rng.permutation(len(ds)), rng.randint(2,size=len(ds))
                    a,o,tiles,mse,y = v2.sa_optimize(ds,slots,target,ia,io,
                        n_iters=v2.SA_ITERATIONS,init_temp=500.,seed=42)
                    x = np.arange(len(y))/v2.SA_ITERATIONS*100
                    # The replay restores the CURRENT trajectory absent from the v3 cache.
                    source = ROOT/'results/v3/cache'/f'{name}_pure_sa.npz'
                    with np.load(source) as data:
                        extra['matches_v3_state'] = all(np.array_equal(data[k],arr)
                            for k,arr in [('assignment',a),('orientation',o),('tiles',tiles)])
                    assert extra['matches_v3_state'], 'Pure SA no longer matches the stored v3 solution'
                elif method == 'ts':
                    a,o,tiles,mse,x,y = v2.run_tabu_search(ds,slots,target,
                        max_steps=500000,tenure=30,n_candidates=40,seed=99)
                else:
                    a,o,tiles,mse,x,y = v2.run_ga(ds,slots,target,
                        pop_size=100,n_generations=500,seed=42)
                elapsed = time.perf_counter()-started
                validation = audit(a,o,tiles,ds,target,mse)
                rounded_matches = abs(float(mse)-EXPECTED[name][method]) <= .00005001
                np.savez_compressed(path, assignment=a, orientation=o, tiles=tiles,
                                    mse=float(mse), progress=x, history=y)
                dump(path.with_suffix('.json'), dict(method=method,image=name,
                     reported_mse=float(mse),recovery_seconds=elapsed,
                     historical_rounded_mse=EXPECTED[name][method],
                     historical_mse_matches=rounded_matches, validation=validation, **extra))
                print(f'[{time.strftime("%H:%M:%S")}] DONE {method}: MSE={mse:.10f}; '
                      f'historical_match={rounded_matches}; audit={validation}', flush=True)
            print(f'[{time.strftime("%H:%M:%S")}] COMPLETE {name}', flush=True)
    return name


def load_v2(name, corrected=False):
    results = {}
    for method in V2_NAMES:
        path = CACHE/name/f'{method}.npz'
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        assert meta['historical_mse_matches'], (name,method,'historical MSE mismatch')
        checks=['permutation','orientations','adjacent','mse_matches']
        if method!='ts': checks.append('exact_cover')
        assert all(meta['validation'][k] for k in checks), (name,method,meta)
        with np.load(path) as data:
            results[method] = {k:data[k].copy() for k in data.files}
    if corrected:
        path=PRESENT/'v2_ts_corrected'/name/'ts.npz'
        meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        assert all(meta['validation'][k] for k in
                   ('permutation','orientations','adjacent','exact_cover','mse_matches'))
        with np.load(path) as data:
            results['ts']={k:data[k].copy() for k in data.files}
    return results


def plot_v2_convergence(name, results, corrected=False):
    fig, ax = plt.subplots(figsize=(10,5.8))
    b = float(results['baseline']['mse'])
    ax.axhline(b,color='red',linestyle='--',linewidth=1,alpha=.5,
               label=f'Baseline (MSE={b:.4f})')
    for method in ('ls','sa','ts','ga'):
        r = results[method]
        label = ('LS (5 restarts)' if method=='ls' else
                 dict(sa='SA',ts='TS (corrected)' if corrected else 'TS (historical)',ga='GA')[method])
        ax.plot(r['progress'],r['history'],color=COLORS[method],linewidth=1.5,
                label=f'{label}; best={float(r["mse"]):.4f}')
    ax.set(xlabel='Relative Progress (%)',ylabel='MSE')
    fig.suptitle('MSE Convergence vs Relative Progress',y=.99)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),
               ncol=3,framealpha=1,fontsize=8.5)
    ax.grid(True,alpha=.3)
    note='LS: disconnected restarts; progress uses accepted moves. Progress is not elapsed time.'
    if not corrected: note+='\nHistorical TS has invalid tiling; see the verified comparison.'
    fig.text(.5,.012,note,ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.85])
    filename=f'convergence_verified_{name}.png' if corrected else f'convergence_{name}_fixed.png'
    dest = ROOT/'results/v2'/filename
    backup = PRESENT/'backups'/dest.relative_to(ROOT)
    if dest.exists() and not backup.exists():
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(dest,backup)
    fig.savefig(dest,dpi=150)
    plt.close(fig)


def plot_gray_comparison(name,results,names,dest):
    target,ds,_=inputs(name)
    fig,axes=plt.subplots(2,3,figsize=(18,12))
    axes=axes.ravel()
    axes[0].imshow(target/9,cmap='gray',vmin=0,vmax=1)
    axes[0].set_title('Quantile Target (0-9)')
    for ax,(method,label) in zip(axes[1:],names.items()):
        r=results[method]
        gray=v2.render_dominoes(r['assignment'],r['orientation'],r['tiles'],ds,target)
        ax.imshow(gray/9,cmap='gray',vmin=0,vmax=1)
        ax.set_title(f'{label}\nMSE={float(r["mse"]):.4f}')
    for ax in axes: ax.axis('off')
    fig.tight_layout()
    fig.savefig(dest,dpi=200)
    plt.close(fig)


def plot_ts_audit():
    from PIL import Image,ImageDraw
    fig,axes=plt.subplots(3,2,figsize=(13,18))
    records=[]
    for row,name in enumerate(IMAGES):
        target,ds,_=inputs(name)
        old=load_v2(name)['ts']
        new=load_v2(name,corrected=True)['ts']
        old_meta=json.loads((CACHE/name/'ts.json').read_text(encoding='utf-8'))
        counts=np.zeros(target.shape,dtype=int)
        for r1,c1,r2,c2 in old['tiles']:
            counts[r1,c1]+=1;counts[r2,c2]+=1
        for col,r in enumerate((old,new)):
            art=v1.render_domino_art(r['assignment'],r['orientation'],r['tiles'],ds,target,
                                     cell_size=14,style='A').convert('RGBA')
            if col==0:
                overlay=Image.new('RGBA',art.size,(0,0,0,0))
                draw=ImageDraw.Draw(overlay)
                for rr,cc in np.argwhere(counts!=1):
                    draw.rectangle((int(cc)*14,int(rr)*14,int(cc+1)*14-1,int(rr+1)*14-1),
                                   fill=(230,30,30,110))
                art=Image.alpha_composite(art,overlay)
                holes=int(np.sum(counts==0));overlaps=int(np.sum(counts>1))
                title=f'{name}: historical TS (invalid tiling)\nHoles={holes}; overlaps={overlaps}; invalid cells tinted red'
            else:
                title=f'{name}: corrected TS\nMSE={float(r["mse"]):.4f}; exact coverage verified'
            axes[row,col].imshow(art,interpolation='nearest')
            axes[row,col].set_title(title,fontsize=12)
            axes[row,col].axis('off')
        records.append(dict(image=name,legacy=old_meta['validation'],
                            legacy_reported_mse=float(old['mse']),corrected_mse=float(new['mse'])))
    fig.tight_layout()
    fig.savefig(PRESENT/'v2_ts_correction_comparison.png',dpi=150)
    plt.close(fig)
    dump(PRESENT/'v2_ts_correction_audit.json',records)


def plot_domino_comparison(name, results, names, dest):
    target,ds,_ = inputs(name)
    fig,axes = plt.subplots(2,3,figsize=(18,12))
    axes=axes.ravel()
    axes[0].imshow(target/9,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    axes[0].set_title('Quantile Target (0-9)')
    for ax,(method,label) in zip(axes[1:],names.items()):
        r=results[method]
        art=v1.render_domino_art(r['assignment'],r['orientation'],r['tiles'],ds,target,
                                 cell_size=14,style='A')
        ax.imshow(art,interpolation='nearest')
        ax.set_title(f'{label}\nMSE={float(r["mse"]):.4f}')
    for ax in axes: ax.axis('off')
    fig.tight_layout()
    fig.savefig(dest,dpi=200)
    plt.close(fig)


def plot_v3():
    for name in IMAGES:
        target,ds,_=inputs(name)
        results={}
        for method in V3_NAMES:
            base=ROOT/'results/v3/cache'/f'{name}_{method}'
            meta=json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
            assert sha(base.with_suffix('.npz'))==meta['array_sha256']
            with np.load(base.with_suffix('.npz')) as data:
                r={k:data[k].copy() for k in ('assignment','orientation','tiles')}
            r['mse']=meta['best_mse']
            check=audit(r['assignment'],r['orientation'],r['tiles'],ds,target,r['mse'])
            assert all(check[k] for k in ('permutation','orientations','adjacent','exact_cover','mse_matches'))
            results[method]=r
        plot_domino_comparison(name,results,V3_NAMES,
                              ROOT/'results/v3'/f'comparison_domino_hybrid_{name}.png')


def plot_v4_convergence():
    names=dict(baseline='Fixed tiling + exact',pure_sa='Pure SA',pure_ts='Pure TS',
               hybrid_sa='Hybrid-SA',hybrid_ts='Hybrid-TS')
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharex='col')
    for col,tag in enumerate(('0p001','0p002')):
        for method,label in names.items():
            folder=COLOR/f'lambda_{tag}'/method
            with (folder/'convergence.csv').open(encoding='utf-8-sig',newline='') as f:
                rows=list(csv.DictReader(f))
            t=np.array([float(r['Time_s']) for r in rows])
            j=np.array([float(r['Best_J']) for r in rows])
            k=np.array([int(r['Sets_of_Best_J']) for r in rows])
            color=COLOR_COLORS[method]
            axes[0,col].step(t,j,where='post',color=color,label=label,linewidth=1.5)
            axes[1,col].step(t,k,where='post',color=color,linewidth=1.5)
            if method.startswith('hybrid'):
                events=json.loads((folder/'matching_events.json').read_text(encoding='utf-8'))
                for event in events:
                    et=event['end_time']
                    idx=max(0,np.searchsorted(t,et,side='right')-1)
                    axes[0,col].plot(et,j[idx],'o',color=color,markerfacecolor='white',markersize=4)
        axes[0,col].set_title(f'Lambda = {tag.replace("p",".")}')
        axes[0,col].set_ylabel('Best combined objective J')
        axes[1,col].set_ylabel('Sets of best-J solution')
        axes[1,col].set_xlabel('Time (s)')
        for ax in axes[:,col]:
            ax.grid(alpha=.3)
            ax.set_xlim(left=0)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=5,bbox_to_anchor=(.5,.965),frameon=False)
    fig.suptitle('Color reconstruction / Purchase trade-off: search trajectories',fontsize=15,y=.995)
    fig.text(.5,.012,'Open circles: hybrid rematching completion. '
             'The incumbent minimizes J; its set count need not decrease.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.035,1,.925])
    fig.savefig(COLOR/'convergence_selected.png',dpi=170)
    plt.close(fig)


def plot_v4_face():
    """Same cached images/crops; use a presentation title about the actual trade-off."""
    from PIL import Image
    with (COLOR/'summary_color.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    weights=sorted({float(r['Lambda']) for r in rows})
    with np.load(COLOR/'inputs.npz') as data:
        target=data['target_rgb']
    fig,axes=plt.subplots(2,4,figsize=(18,6.8),squeeze=False,layout='constrained')
    axes.flat[0].imshow(target[11:23,3:21],interpolation='nearest')
    axes.flat[0].set_title('RGB target: face detail')
    for ax,w in zip(list(axes.flat)[1:],weights):
        r=min((r for r in rows if float(r['Lambda'])==w),key=lambda r:float(r['J']))
        tag='lambda_'+format(w,'g').replace('.','p')
        with Image.open(COLOR/tag/r['Method_ID']/'domino_art_Pikachu.png') as im:
            ax.imshow(im.crop((3*40,11*40,21*40,23*40)))
        ax.set_title(f'Lambda={w:g}: {r["Method"]}\nSets={r["Total_Sets"]}; '
                     f'red tiles={r["Red_Tiles_Used"]}',fontsize=10)
    for ax in axes.flat: ax.axis('off')
    fig.suptitle('Face details of the lowest-J method at each lambda',fontsize=16)
    dest=COLOR/'face_comparison_best_by_lambda.png'
    backup=PRESENT/'backups'/dest.relative_to(ROOT)
    if dest.exists() and not backup.exists():
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(dest,backup)
    fig.savefig(dest,dpi=170)
    plt.close(fig)


def plot_all():
    for name in IMAGES:
        historical=load_v2(name)
        plot_v2_convergence(name,historical)
        results=load_v2(name,corrected=True)
        names=dict(V2_NAMES,ts='Tabu Search (corrected)')
        plot_gray_comparison(name,results,names,ROOT/'results/v2'/f'comparison_verified_{name}.png')
        plot_v2_convergence(name,results,corrected=True)
        plot_domino_comparison(name,results,names,ROOT/'results/v2'/f'comparison_domino_{name}.png')
    plot_ts_audit()
    plot_v3()
    plot_v4_convergence()
    plot_v4_face()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['recover','plot','plot-cached'])
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    snapshot_originals()
    if args.action=='recover':
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name in pool.map(recover_one,IMAGES):
                print('Recovered:',name,flush=True)
    elif args.action=='plot-cached':
        plot_v3()
        plot_v4_convergence()
        plot_v4_face()
    else:
        plot_all()


if __name__=='__main__':
    main()
