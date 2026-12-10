"""Full color / whole-set procurement experiment: five methods x five lambdas.

python -X utf8 -B -u code/domino_art_v4_color_benchmark.py
python -X utf8 -B -u code/domino_art_v4_color_benchmark.py --plot-only
python -X utf8 -B -u code/domino_art_v4_color_benchmark.py --self-test

Default: 60 seconds per combination, serial execution, seed 42, max 32 sets.
Completed combinations are checksum-validated and reused on restart.
--force reruns; --smoke-test uses isolated 2-second correctness runs.
"""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import itertools
import json
import logging
import math
import platform
import time
import sys

import numpy as np
import scipy
from PIL import Image
import domino_art_v4_color_core as core
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGE = ROOT/'figures'/'Pikachu.png'
RESULTS = ROOT/'results'/'v4'/'color'/'Pikachu'/'benchmark_15pct'
DEFAULT_WEIGHTS = [0., .003, .01, .03, .1]


def dump(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,default=dump),encoding='utf-8')
    temp.replace(path)


def read_target():
    raw=Image.open(IMAGE).convert('RGBA')
    bg=Image.new('RGBA',raw.size,(255,255,255,255)); bg.alpha_composite(raw)
    return np.asarray(bg.convert('RGB').resize((44,40),Image.Resampling.LANCZOS),dtype=float)/255.


def tag(weight):
    return 'lambda_'+format(weight,'g').replace('.','p')


def identity(model,method,weight,seconds,seed):
    return dict(version=core.VERSION,method=method,weight=weight,seconds=seconds,seed=seed,
                max_sets=model.max_sets,grid=[model.h,model.w],radius=core.RADIUS,palette=core.PALETTE.tolist(),
                image_sha256=hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
                core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
                renderer_sha256=hashlib.sha256(Path(core.material.__file__).read_bytes()).hexdigest(),
                template_sha256=hashlib.sha256(model.template_colors.astype('<f8').tobytes()).hexdigest(),
                target_sha256=hashlib.sha256(model.target.astype('<f8').tobytes()).hexdigest(),
                execution='serial_equal_wall_clock_budget',numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version())


def save_cache(folder,ident,result):
    folder.mkdir(parents=True,exist_ok=True)
    arrays=('assignment','orientation','slots','sets','history')
    path=folder/'result.npz'; temp=folder/'result.npz.tmp'
    with temp.open('wb') as stream: np.savez_compressed(stream,**{k:result[k] for k in arrays})
    temp.replace(path)
    metadata={k:v for k,v in result.items() if k not in arrays}
    metadata.update(identity=ident,array_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    measured_at=datetime.now().astimezone().isoformat())
    write_json(folder/'result.json',metadata)


def load_cache(folder,ident,model):
    path=folder/'result.npz'; meta=folder/'result.json'
    if not path.exists() or not meta.exists(): return None
    data=json.loads(meta.read_text(encoding='utf-8'))
    if data['identity']!=ident: return None
    if data['array_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest(): raise ValueError('Cache checksum mismatch: '+str(path))
    with np.load(path,allow_pickle=False) as a:
        data.update({k:a[k].copy() for k in a.files})
    core.validate(model,data,ident['weight'])
    h=data['history']
    if h.ndim!=2 or h.shape[1]!=5 or not np.isfinite(h).all() or np.any(np.diff(h[:,0])<0) or np.any(np.diff(h[:,1])>1e-9):
        raise ValueError('Invalid cached convergence history.')
    assert math.isclose(h[-1,1],data['j'],abs_tol=1e-9)
    assert math.isclose(h[-1,0],data['total_time'],abs_tol=1e-9)
    return data


def write_csv(path,rows):
    if not rows: return
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    temp.replace(path)


def save_run_artifacts(folder,model,result,weight):
    _,_,counts,sets=core.validate(model,result,weight)
    board=core.render_solution(model,result)
    # Verify actual final render, including vertical tile rotation and frames.
    actual=np.asarray(board,dtype=float).reshape(model.h,core.CELL,model.w,core.CELL,3).mean(axis=(1,3))/255.
    means=core.mean_reconstruction(model,result)
    if not np.allclose(actual,means,atol=1e-12,rtol=0): raise AssertionError('Rendered pixels disagree with color model.')
    if abs(float(((actual-model.target)**2).mean())-result['mse'])>1e-12:
        raise AssertionError('Rendered RGB MSE disagrees with optimization.')
    board.save(folder/'domino_art_Pikachu.png')
    Image.fromarray(np.clip(np.round(means*255),0,255).astype(np.uint8)).resize((880,800),Image.Resampling.NEAREST).save(folder/'mean_color_Pikachu.png')
    procurement=[]; inventory=[]
    for c,name in enumerate(core.COLOR_NAMES):
        bought=55*int(sets[c]); used=int(counts[c].sum())
        procurement.append(dict(Color=name,Sets_Purchased=int(sets[c]),Tiles_Purchased=bought,
                                Tiles_Used=used,Tiles_Leftover=bought-used,Utilization_pct=100*used/bought if bought else None))
        for t,(d0,d1) in enumerate(core.PAIRS):
            inventory.append(dict(Color=name,Type=f'{d0}|{d1}',Purchased=int(sets[c]),
                                  Used=int(counts[c,t]),Leftover=int(sets[c]-counts[c,t])))
    assert sum(r['Tiles_Used'] for r in procurement)==880
    write_csv(folder/'procurement.csv',procurement)
    write_csv(folder/'inventory_by_type.csv',inventory)
    write_csv(folder/'convergence.csv',[dict(Time_s=t,Best_J=j,RGB_MSE_of_Best_J=e,
                                            Sets_of_Best_J=int(k),Iteration=int(s)) for t,j,e,k,s in result['history']])
    write_json(folder/'matching_events.json',result['events'])


def row_for(method,weight,result):
    k=int(result['sets'].sum())
    return dict(Method=core.NAMES[method],Method_ID=method,Lambda=weight,RGB_MSE=result['mse'],
                Total_Sets=k,Procurement_Penalty=(k-16)/16,J=result['j'],
                Yellow_Sets=int(result['sets'][0]),Red_Sets=int(result['sets'][1]),
                Charcoal_Sets=int(result['sets'][2]),Brown_Sets=int(result['sets'][3]),
                Tiles_Used=880,Tiles_Purchased=55*k,Tiles_Leftover=55*k-880,Utilization_pct=100*880/(55*k),
                Total_Time_s=result['total_time'],Time_Budget_s=result['config']['seconds'],
                Iterations=result['steps'],Exact_Solves=sum(e.get('solves',1) for e in result['events']),Seed=result['config']['seed'])


def comparison(model,items,path,title,domino=True):
    nrows=math.ceil((len(items)+1)/3)
    fig,axes=plt.subplots(nrows,3,figsize=(17,6*nrows),layout='constrained',squeeze=False)
    axes.flat[0].imshow(model.target,interpolation='nearest'); axes.flat[0].set_title('RGB Target (40 x 44)')
    for ax,(label,folder,result) in zip(list(axes.flat)[1:],items):
        if domino:
            with Image.open(folder/'domino_art_Pikachu.png') as im: ax.imshow(im.copy())
        else: ax.imshow(core.mean_reconstruction(model,result),interpolation='nearest')
        ax.set_title(f'{label}\nRGB MSE={result["mse"]:.5f} | Sets={int(result["sets"].sum())} | J={result["j"]:.5f}',fontsize=11)
    for ax in axes.flat: ax.axis('off')
    fig.suptitle(title,fontsize=17)
    fig.savefig(path,dpi=160,facecolor='white'); plt.close(fig)


def summarize(out,model,results,methods,weights,seconds,seed):
    rows=[row_for(m,w,results[m,w]) for w in weights for m in methods if (m,w) in results]
    write_csv(out/'summary_color.csv',rows); write_json(out/'summary_color.json',rows)
    if len(results)!=len(methods)*len(weights): return
    for w in weights:
        items=[(core.NAMES[m],out/tag(w)/m,results[m,w]) for m in methods]
        comparison(model,items,out/f'comparison_domino_{tag(w)}.png',f'Color / Procurement Comparison - Lambda={w:g}')
        comparison(model,items,out/f'comparison_rgb_{tag(w)}.png',f'Mean Rendered Colors - Lambda={w:g}',domino=False)
        fig,axes=plt.subplots(1,3,figsize=(17,4.8),layout='constrained')
        for m in methods:
            h=results[m,w]['history']
            for ax,col in zip(axes,[1,2,3]):
                ax.step(h[:,0],h[:,col],where='post',label=core.NAMES[m],color=core.COLORS[m],linewidth=1.3)
        for ax,ylabel in zip(axes,['Best combined objective J','RGB MSE of best-J solution','Sets of best-J solution']):
            ax.set_xlabel('Wall-clock time (s)'); ax.set_ylabel(ylabel); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.suptitle(f'Convergence - Lambda={w:g} (serial runs)',fontsize=15)
        fig.savefig(out/f'convergence_{tag(w)}.png',dpi=170); plt.close(fig)
    for m in methods:
        items=[(f'Lambda={w:g}',out/tag(w)/m,results[m,w]) for w in weights]
        comparison(model,items,out/f'comparison_weights_{m}.png',core.NAMES[m]+' - Color / Purchase Trade-off')
    winners=[min(methods,key=lambda m:results[m,w]['j']) for w in weights]
    items=[(f'Lambda={w:g}: {core.NAMES[m]}',out/tag(w)/m,results[m,w]) for w,m in zip(weights,winners)]
    comparison(model,items,out/'comparison_best_by_lambda.png','Lowest J among the tested methods at each lambda')
    from matplotlib.lines import Line2D
    fig,ax=plt.subplots(figsize=(11,6))
    markers=['o','s','^','D','X','P','v','*']
    for m in methods:
        for index,w in enumerate(weights):
            r=results[m,w]
            ax.scatter(int(r['sets'].sum()),r['mse'],color=core.COLORS[m],s=65,
                       marker=markers[index%len(markers)],alpha=.8,edgecolors='white',linewidths=.35)
    points=np.array([(r['Total_Sets'],r['RGB_MSE']) for r in rows])
    nondominated=[]
    for p in points:
        if not np.any(np.all(points<=p,axis=1)&np.any(points<p,axis=1)): nondominated.append(tuple(p))
    front=sorted(set(nondominated))
    if front: ax.plot(*np.array(front).T,'k--',alpha=.55)
    method_handles=[Line2D([],[],marker='o',linestyle='',color=core.COLORS[m],label=core.NAMES[m]) for m in methods]
    method_handles.append(Line2D([],[],linestyle='--',color='black',alpha=.55,label='Nondominated tested outcomes'))
    method_legend=ax.legend(handles=method_handles,loc='upper right',fontsize=8,title='Method')
    ax.add_artist(method_legend)
    weight_handles=[Line2D([],[],marker=markers[i%len(markers)],linestyle='',color='gray',label=f'{w:g}') for i,w in enumerate(weights)]
    ax.legend(handles=weight_handles,loc='lower left',fontsize=8,title='Lambda')
    ax.set_xlabel('Total purchased sets'); ax.set_ylabel('RGB MSE'); ax.set_title('Reconstruction vs Procurement (color = method, marker = lambda)')
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(out/'tradeoff_mse_sets.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,key,title,fmt in zip(axes,['mse','sets','j'],['RGB MSE','Purchased sets','Combined J'],['.4f','d','.4f']):
        matrix=np.array([[int(results[m,w]['sets'].sum()) if key=='sets' else results[m,w][key] for w in weights] for m in methods])
        im=ax.imshow(matrix,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(len(weights)),[f'{w:g}' for w in weights]); ax.set_xlabel('Lambda')
        ax.set_yticks(range(len(methods)),[core.NAMES[m] for m in methods],fontsize=9); ax.set_title(title)
        for i in range(len(methods)):
            for j in range(len(weights)):
                value=int(matrix[i,j]) if key=='sets' else matrix[i,j]
                ax.text(j,i,format(value,fmt),ha='center',va='center',fontsize=9,
                        color='white' if matrix[i,j]>(matrix.min()+matrix.max())/2 else 'black')
        fig.colorbar(im,ax=ax,fraction=.045)
    fig.savefig(out/'metrics_all_25.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,len(methods),figsize=(18,4.5),layout='constrained')
    for ax,m in zip(np.atleast_1d(axes),methods):
        bottom=np.zeros(len(weights))
        for c,name in enumerate(core.COLOR_NAMES):
            vals=np.array([results[m,w]['sets'][c] for w in weights])
            ax.bar(range(len(weights)),vals,bottom=bottom,color=core.PALETTE[c]/255.,label=name,edgecolor='gray',linewidth=.4)
            bottom+=vals
        ax.set_xticks(range(len(weights)),[f'{w:g}' for w in weights],rotation=45)
        ax.set_xlabel('Lambda'); ax.set_title(core.NAMES[m],fontsize=10); ax.set_ylabel('Purchased sets')
        ax.set_ylim(0,model.max_sets+2); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    np.atleast_1d(axes)[-1].legend(fontsize=8)
    fig.savefig(out/'procurement_by_color.png',dpi=180); plt.close(fig)
    text=['# Color reconstruction and whole-set procurement','',
          f'25-combination design: {len(methods)} methods x {len(weights)} lambdas. Seed={seed}; nominal budget={seconds:g}s each; serial execution.',
          '', '| Method | Lambda | RGB MSE | Sets | J | Time (s) |', '|---|---:|---:|---:|---:|---:|']
    if out.name == 'smoke_test':
        text.insert(2,'**SMOKE TEST ONLY: reduced budgets for pipeline validation; not the formal experiment.**\n')
    for r in rows:
        text.append(f"| {r['Method']} | {r['Lambda']:g} | {r['RGB_MSE']:.6f} | {r['Total_Sets']} | {r['J']:.6f} | {r['Total_Time_s']:.2f} |")
    text+=['','## Model and interpretation','',
           'Grid 40x44: exactly 880 dominoes cover every cell, including the background. Four colored bodies; pure white pips; radius 15%. No white-body tiles.',
           'Each purchased Double-9 set provides exactly one copy of each of 55 unordered point pairs. Sets of color c = max_t used[c,t]. Unused purchased tiles are allowed.',
           f'J = RGB_MSE + lambda * (K-16)/16, with 16 <= K <= {model.max_sets}. Equal cost per purchased set is assumed.',
           'RGB MSE compares each rendered half-tile mean RGB to the resized original RGB target, both in [0,1]; it is not the old grayscale 0..9 MSE.',
           'Loss templates include the actual pips, overlap, antialiasing, frame and divider. Final rendered pixels are independently checked against the optimized MSE.',
           'Best means lowest J at the current lambda; MSE and set count of that incumbent can individually increase. J values across different lambdas are not directly ranked.',
           'The baseline fixes horizontal tiling and searches procurement vectors using repeated exact assignments. It is not a globally optimal joint procurement solver.',
           'All four heuristic methods share re-tile/swap/flip/replacement/capacity-repair probabilities 40/20/10/29/1%. Pure methods never call Hungarian.',
           'SA temperature is calibrated from 400 initial proposal deltas (independent calibration seed), cooling exponentially over elapsed time. TS samples 25 attempts/step, tenure 30.',
           'Hybrid-TS rematches at 20/40/60/80/95% of the time budget; Hybrid-SA at 55/65/75/85/95%. Current capacity and up to three neighboring procurement vectors are considered.',
           'Exact matching is conditionally optimal for fixed capacities and fixed tiling; the full joint search remains heuristic.',
           'Initialization, temperature calibration and exact matching are charged to the per-run time budget. Shared image/template preprocessing and plotting are excluded.',
           'An in-flight search iteration or exact solve is allowed to finish, so measured time can slightly exceed the nominal budget. Time-limited trajectories can vary with machine load.',
           'One fixed seed per combination: these results are descriptive and do not establish statistical significance.',
           'All completed combinations are checksummed and cached. Each run directory includes a render, mean-color reconstruction, full type inventory, procurement list, convergence trace and matching events.',
           '', '## Lowest-J method at each lambda','']
    for w,m in zip(weights,winners):
        r=results[m,w]; text.append(f'- lambda={w:g}: {core.NAMES[m]}, RGB MSE={r["mse"]:.6f}, sets={int(r["sets"].sum())}, J={r["j"]:.6f}.')
    (out/'summary_color.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def self_test():
    lut=core.templates(); target=read_target(); model=core.Model(target,lut)
    state=core.State(model,.03,42)
    core.validate(model,state.snapshot(),.03)
    # Same point pair demands extra sets even when few total pieces are used.
    assert core.stock(np.array([55,55,55,55]))[1][1]==4
    assert core.stock(np.array([55,56,57,58]))[1][1]==1
    # Exhaustively validate orientation-aware rectangular matching on a tiny grid.
    tiny=core.Model(target[:2,:2],lut)
    ids=np.array([1,60,115])
    a,o,score=tiny.exact_from_ids(tiny.horizontal,ids)
    brute=min(tiny.total(tiny.horizontal,np.array(p),np.array(q))
              for p in itertools.permutations(ids,2) for q in itertools.product((0,1),repeat=2))
    assert abs(score-brute)<1e-12
    # Both directions of re-tiling, including tile-map bookkeeping.
    before=state.slots.copy()
    for _ in range(2):
        move=core.retile_move(state,0,0); assert move is not None
        core.apply(state,move); core.validate(model,state.snapshot(),.03)
        assert np.array_equal(state.tile_map[state.slots.ravel()],np.repeat(np.arange(model.n),2))
    assert np.array_equal(before,state.slots)
    rng=np.random.RandomState(771); seen=set()
    for _ in range(2000):
        move=core.propose(state,rng)
        if move is None: continue
        seen.add(move.kind); core.apply(state,move)
        core.validate(model,state.snapshot(),.03)
        assert np.array_equal(state.tile_map[state.slots.ravel()],np.repeat(np.arange(model.n),2))
    assert seen=={'retile','swap','flip','replace','rebalance'},seen
    # Conditional assignment must not increase J at the same capacities.
    a,o,mse,k=model.exact(state.slots,state.sets)
    assert model.score(mse,int(k.sum()),.03)<=state.j+1e-10
    snapshot=dict(assignment=a,orientation=o,slots=state.slots,mse=mse,sets=k,j=model.score(mse,int(k.sum()),.03))
    core.validate(model,snapshot,.03)
    board=core.render_solution(model,snapshot)
    means=np.asarray(board,dtype=float).reshape(40,40,44,40,3).mean(axis=(1,3))/255.
    assert np.allclose(means,core.mean_reconstruction(model,snapshot),atol=1e-12,rtol=0)
    assert abs(((means-model.target)**2).mean()-mse)<1e-12
    # Same seed and target => identical initial board for every lambda.
    for weight in DEFAULT_WEIGHTS:
        x=core.State(model,weight,42); y=core.State(model,0.,42)
        assert np.array_equal(x.assignment,y.assignment) and np.array_equal(x.orientation,y.orientation)
    print('[PASS] Stock/set accounting; exhaustive rectangular assignment; all five move types; incremental MSE/J; two-way re-tile maps; rendered-pixel loss; shared initialization.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--max-sets',type=int,default=32)
    parser.add_argument('--methods',nargs='+',choices=core.METHODS,default=list(core.METHODS))
    parser.add_argument('--lambdas',nargs='+',type=float,default=DEFAULT_WEIGHTS)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--smoke-test',action='store_true')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--force',action='store_true'); modes.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if args.seconds<=0 or not math.isfinite(args.seconds) or args.max_sets<16 or any(not math.isfinite(w) or w<0 for w in args.lambdas):
        parser.error('Positive finite time budget, >=16 sets and finite nonnegative lambdas required.')
    args.methods=list(dict.fromkeys(args.methods)); args.lambdas=list(dict.fromkeys(args.lambdas))
    if args.self_test: self_test(); return
    out=RESULTS/'smoke_test' if args.smoke_test else RESULTS
    seconds=2. if args.smoke_test else args.seconds
    out.mkdir(parents=True,exist_ok=True); (out/'logs').mkdir(exist_ok=True)
    log=core.LOG; log.setLevel(logging.INFO); log.handlers.clear(); log.propagate=False
    formatter=logging.Formatter('%(asctime)s %(message)s',datefmt='%H:%M:%S')
    handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(out/'logs'/f'run_{datetime.now():%Y%m%d_%H%M%S}.log',encoding='utf-8')]
    for h in handlers: h.setFormatter(formatter); log.addHandler(h)
    log.info('Preparing shared RGB templates; radius=15%; no white bodies.')
    model=core.Model(read_target(),core.templates(),args.max_sets)
    np.savez_compressed(out/'inputs.npz',target_rgb=model.target,template_colors=model.template_colors,palette=core.PALETTE)
    results={}; total=len(args.methods)*len(args.lambdas); start=time.perf_counter()
    for w in args.lambdas:
        for m in args.methods:
            folder=out/tag(w)/m
            ident=identity(model,m,w,seconds,args.seed)
            result=None if args.force else load_cache(folder,ident,model)
            if result is None:
                if args.plot_only: raise RuntimeError(f'Missing matching cache: {folder}')
                folder.mkdir(parents=True,exist_ok=True)
                handler=logging.FileHandler(folder/'search.log',encoding='utf-8'); handler.setFormatter(formatter); log.addHandler(handler)
                try:
                    result=core.run(model,m,w,seconds=seconds,seed=args.seed)
                    save_cache(folder,ident,result)
                finally: log.removeHandler(handler); handler.close()
            else: log.info('CACHE %s lambda=%g',m,w)
            save_run_artifacts(folder,model,result,w)
            results[m,w]=result
            write_csv(out/'summary_color.csv',[row_for(mm,ww,rr) for (mm,ww),rr in results.items()])
            write_json(out/'progress.json',dict(completed=len(results),total=total,last_method=m,last_lambda=w,
                                               elapsed_this_invocation=time.perf_counter()-start,all_complete=len(results)==total))
            log.info('PROGRESS %d/%d complete; last=%s lambda=%g',len(results),total,m,w)
    summarize(out,model,results,args.methods,args.lambdas,seconds,args.seed)
    log.info('ALL COMPLETE. Results: %s',out)
    for w in args.lambdas:
        m=min(args.methods,key=lambda x:results[x,w]['j']); r=results[m,w]
        print(f'lambda={w:g}: best J method={core.NAMES[m]}, RGB_MSE={r["mse"]:.6f}, sets={int(r["sets"].sum())}, J={r["j"]:.6f}',flush=True)


if __name__=='__main__':
    main()
