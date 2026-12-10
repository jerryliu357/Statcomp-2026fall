"""Uncapped color / whole-set procurement: five methods x six lambdas.

python -X utf8 -B -u code/domino_art_v4_color_uncapped.py
python -X utf8 -B -u code/domino_art_v4_color_uncapped.py --plot-only
python -X utf8 -B -u code/domino_art_v4_color_uncapped.py --self-test

Default: 60 seconds per combination, serial execution, seed 42, NO purchase cap.
The zero-weight fixed-tiling baseline finishes early with its exact optimum.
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
import domino_art_v4_color_uncapped_core as core
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGE = ROOT/'figures'/'Pikachu.png'
LEGACY_RESULTS = ROOT/'results'/'v4'/'color'/'Pikachu'/'benchmark_15pct'
RESULTS = ROOT/'results'/'v4'/'color'/'Pikachu'/'benchmark_15pct_uncapped'
DEFAULT_WEIGHTS = [0., .001, .002, .003, .01, .03]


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
                purchase_ceiling=None,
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
                Iterations=result['steps'],Exact_Solves=sum(e.get('solves',1) for e in result['events']),
                Hungarian_Solves=sum(e.get('hungarian_solves',e.get('solves',1)) for e in result['events']),
                Red_Tiles_Used=int(((result['assignment']//55)==1).sum()),
                Red_Region_MSE=result['red_region_mse'],Seed=result['config']['seed'],Purchase_Ceiling='None')


def enrich(model,result):
    rgb=model.target.reshape(-1,3)
    mask=np.minimum(rgb[:,0]-rgb[:,1],rgb[:,0]-rgb[:,2])>.20
    actual=core.mean_reconstruction(model,result).reshape(-1,3)
    result['red_region_mse']=float(((actual[mask]-rgb[mask])**2).mean())
    result['red_region_cells']=int(mask.sum())


def comparison(model,items,path,title,domino=True):
    ncols=4 if len(items)+1==7 else 3
    nrows=math.ceil((len(items)+1)/ncols)
    fig,axes=plt.subplots(nrows,ncols,figsize=(22.5 if ncols==4 else 17,6*nrows),layout='constrained',squeeze=False)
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
                if m=='baseline' and w==0:
                    ax.axhline(h[-1,col],label=core.NAMES[m]+' (solved)',color=core.COLORS[m],linewidth=1.3,linestyle='--')
                else:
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
    fig.savefig(out/f'metrics_all_{len(rows)}.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,len(methods),figsize=(18,4.5),layout='constrained')
    for ax,m in zip(np.atleast_1d(axes),methods):
        bottom=np.zeros(len(weights))
        for c,name in enumerate(core.COLOR_NAMES):
            vals=np.array([results[m,w]['sets'][c] for w in weights])
            ax.bar(range(len(weights)),vals,bottom=bottom,color=core.PALETTE[c]/255.,label=name,edgecolor='gray',linewidth=.4)
            bottom+=vals
        ax.set_xticks(range(len(weights)),[f'{w:g}' for w in weights],rotation=45)
        ax.set_xlabel('Lambda'); ax.set_title(core.NAMES[m],fontsize=10); ax.set_ylabel('Purchased sets')
        ax.set_ylim(0,max(bottom)*1.08+1); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    np.atleast_1d(axes)[-1].legend(fontsize=8)
    fig.savefig(out/'procurement_by_color.png',dpi=180); plt.close(fig)
    text=['# Color reconstruction and whole-set procurement','',
          f'{len(rows)}-combination design: {len(methods)} methods x {len(weights)} lambdas. Seed={seed}; nominal budget={seconds:g}s each; serial execution.',
          '', '| Method | Lambda | RGB MSE | Sets | J | Time (s) |', '|---|---:|---:|---:|---:|---:|']
    if out.name == 'smoke_test':
        text.insert(2,'**SMOKE TEST ONLY: reduced budgets for pipeline validation; not the formal experiment.**\n')
    for r in rows:
        text.append(f"| {r['Method']} | {r['Lambda']:g} | {r['RGB_MSE']:.6f} | {r['Total_Sets']} | {r['J']:.6f} | {r['Total_Time_s']:.2f} |")
    text+=['','## Model and interpretation','',
           'Grid 40x44: exactly 880 dominoes cover every cell, including the background. Four colored bodies; pure white pips; radius 15%. No white-body tiles.',
           'Each purchased Double-9 set provides exactly one copy of each of 55 unordered point pairs. Sets of color c = max_t used[c,t]. Unused purchased tiles are allowed.',
           'J = RGB_MSE + lambda * (K-16)/16. No purchase ceiling. Equal cost per purchased set is assumed. The natural K <= 880 bound follows from only using 880 tiles and cannot exclude any layout.',
           'RGB MSE compares each rendered half-tile mean RGB to the resized original RGB target, both in [0,1]; it is not the old grayscale 0..9 MSE.',
           'Loss templates include the actual pips, overlap, antialiasing, frame and divider. Final rendered pixels are independently checked against the optimized MSE.',
           'Best means lowest J at the current lambda; MSE and set count of that incumbent can individually increase. J values across different lambdas are not directly ranked.',
           'At positive lambda, the baseline fixes horizontal tiling and searches procurement vectors using repeated exact assignments. It is not a globally optimal joint procurement solver.',
           'At lambda=0, procurement disappears: fixed-tiling exact assignment chooses each slot independently with unlimited copies. The baseline then finishes immediately. Hybrid rematches use the same exact reduction, avoiding redundant stock columns. Pure methods retain their local search without global assignment.',
           'All four heuristic methods share re-tile/swap/flip/replacement/capacity-repair probabilities 40/20/10/29/1%. Pure methods never call Hungarian.',
           'SA temperature is calibrated from 400 initial proposal deltas (independent calibration seed), cooling exponentially over elapsed time. TS samples 25 attempts/step, tenure 30.',
           'Hybrid-TS rematches at 20/40/60/80/95% of the time budget; Hybrid-SA at 55/65/75/85/95%. Current capacity and up to three neighboring procurement vectors are considered.',
           'Exact matching is conditionally optimal for fixed capacities and fixed tiling; the full joint search remains heuristic.',
           'Initialization, temperature calibration and exact matching are charged to the per-run time budget. Shared image/template preprocessing and plotting are excluded.',
           'An in-flight search iteration or exact solve is allowed to finish, so measured time can slightly exceed the nominal budget. Time-limited trajectories can vary with machine load.',
           'One fixed seed per combination: these results are descriptive and do not establish statistical significance.',
           'Red-region MSE uses min(R-G,R-B)>0.20 on the resized target. This diagnostic mask is not used to optimize or weight the objective.',
           'Old 32-set runs are reused only as explicitly labelled prior reference outcomes. They are not relabelled as uncapped search trajectories; their cap-rejected moves were not recorded. Formal uncapped runs start from the same original seed and initial stock.',
           'All completed combinations are checksummed and cached. Each run directory includes a render, mean-color reconstruction, full type inventory, procurement list, convergence trace and matching events.',
           '', '## Lowest-J method at each lambda','']
    for w,m in zip(weights,winners):
        r=results[m,w]; text.append(f'- lambda={w:g}: {core.NAMES[m]}, RGB MSE={r["mse"]:.6f}, sets={int(r["sets"].sum())}, J={r["j"]:.6f}.')
    (out/'summary_color.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    transition_plots(out,model,results,methods,weights)
    reuse_legacy_reference(out,model,results,methods,weights)


def transition_plots(out,model,results,methods,weights):
    fig,axes=plt.subplots(1,3,figsize=(17,4.8),layout='constrained')
    for m in methods:
        values=[results[m,w] for w in weights]
        series=[[int(r['sets'][1]) for r in values],
                [int(((r['assignment']//55)==1).sum()) for r in values],
                [r['red_region_mse'] for r in values]]
        for ax,y in zip(axes,series):
            ax.plot(range(len(weights)),y,'o-',color=core.COLORS[m],label=core.NAMES[m],linewidth=1.3,markersize=4)
    for ax,label in zip(axes,['Purchased red sets','Red tiles actually used','Red-region RGB MSE']):
        ax.set_xticks(range(len(weights)),[f'{w:g}' for w in weights]);ax.set_xlabel('Lambda (categorical spacing)')
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.legend(fontsize=7)
    fig.suptitle('Does the purchase penalty remove red details?',fontsize=16)
    fig.savefig(out/'red_transition.png',dpi=180);plt.close(fig)
    winners=[min(methods,key=lambda m:results[m,w]['j']) for w in weights]
    ncols=min(4,len(weights)+1);nrows=math.ceil((len(weights)+1)/ncols)
    fig,axes=plt.subplots(nrows,ncols,figsize=(4.5*ncols,3.4*nrows),squeeze=False,layout='constrained')
    axes.flat[0].imshow(model.target[11:23,3:21],interpolation='nearest');axes.flat[0].set_title('RGB target: face detail')
    for ax,w,m in zip(list(axes.flat)[1:],weights,winners):
        r=results[m,w]
        with Image.open(out/tag(w)/m/'domino_art_Pikachu.png') as im:
            ax.imshow(im.crop((3*core.CELL,11*core.CELL,21*core.CELL,23*core.CELL)))
        ax.set_title(f'Lambda={w:g}: {core.NAMES[m]}\nSets={int(r["sets"].sum())}; red tiles={int(((r["assignment"]//55)==1).sum())}',fontsize=10)
    for ax in axes.flat:ax.axis('off')
    fig.suptitle('Face details of the lowest-J uncapped run at each lambda',fontsize=16)
    fig.savefig(out/'face_comparison_best_by_lambda.png',dpi=170);plt.close(fig)
    positive=[w for w in weights if w>0]
    if not positive:return
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    markers=['s','^','D','X','P','v']
    for m in methods:
        for i,w in enumerate(positive):
            r=results[m,w]
            ax.scatter(int(r['sets'].sum()),r['mse'],color=core.COLORS[m],marker=markers[i%len(markers)],s=65)
    from matplotlib.lines import Line2D
    legend=ax.legend(handles=[Line2D([],[],color=core.COLORS[m],marker='o',linestyle='',label=core.NAMES[m]) for m in methods],title='Method',fontsize=8,loc='upper right')
    ax.add_artist(legend)
    ax.legend(handles=[Line2D([],[],color='gray',marker=markers[i%len(markers)],linestyle='',label=f'{w:g}') for i,w in enumerate(positive)],title='Lambda',fontsize=8,loc='lower left')
    ax.set_xlabel('Total purchased sets');ax.set_ylabel('RGB MSE');ax.grid(alpha=.3)
    ax.set_title('Positive-lambda trade-off (zero-weight result excluded from this zoom)')
    fig.savefig(out/'tradeoff_positive_lambda.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,len(methods),figsize=(18,4.5),layout='constrained')
    for ax,m in zip(np.atleast_1d(axes),methods):
        bottom=np.zeros(len(positive))
        for color,name in enumerate(core.COLOR_NAMES):
            values=[int(results[m,w]['sets'][color]) for w in positive]
            ax.bar(range(len(positive)),values,bottom=bottom,color=core.PALETTE[color]/255.,edgecolor='gray',linewidth=.4,label=name)
            bottom+=values
        ax.set_xticks(range(len(positive)),[f'{w:g}' for w in positive],rotation=45)
        ax.set_title(core.NAMES[m],fontsize=10);ax.set_xlabel('Lambda');ax.set_ylabel('Purchased sets');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    np.atleast_1d(axes)[-1].legend(fontsize=8)
    fig.savefig(out/'procurement_positive_lambda.png',dpi=180);plt.close(fig)


def reuse_legacy_reference(out,model,results,methods,weights):
    """Reuse old feasible solutions as labelled references, never fake new runs."""
    if out.name=='smoke_test':return
    report_path=out/'summary_color.md'
    if report_path.exists():
        # This generated report tail is owned by this function. Rebuilding
        # comparison figures must not append duplicate reference sections.
        report_path.write_text(report_path.read_text(encoding='utf-8').split('\n## Reused previous results\n',1)[0],encoding='utf-8')
    rows=[];manifest=[];pool={w:[] for w in weights}
    for w in weights:
        for m in methods:
            current=results[m,w]
            pool[w].append((m,'uncapped',out/tag(w)/m,current))
            folder=LEGACY_RESULTS/tag(w)/m
            if not (folder/'result.json').exists():continue
            old=json.loads((folder/'result.json').read_text(encoding='utf-8'))
            npz=folder/'result.npz'
            assert hashlib.sha256(npz.read_bytes()).hexdigest()==old['array_sha256']
            ident=identity(model,m,w,current['config']['seconds'],current['config']['seed'])
            for key in ['image_sha256','template_sha256','target_sha256','palette','radius']:
                assert old['identity'][key]==ident[key],key
            with np.load(npz,allow_pickle=False) as a:old.update({k:a[k].copy() for k in a.files})
            core.validate(model,old,w);enrich(model,old)
            pool[w].append((m,'previous_cap32',folder,old))
            rows.append(dict(Method=core.NAMES[m],Lambda=w,Old_MSE=old['mse'],New_MSE=current['mse'],
                             Old_Sets=int(old['sets'].sum()),New_Sets=int(current['sets'].sum()),
                             Old_J=old['j'],New_J=current['j'],Delta_J=current['j']-old['j'],
                             Old_Red_Tiles=int(((old['assignment']//55)==1).sum()),New_Red_Tiles=int(((current['assignment']//55)==1).sum())))
            manifest.append(dict(method=m,weight=w,source=str(folder.resolve()),array_sha256=old['array_sha256'],
                                 role='reference_solution_only',valid_under_uncapped_model=True,
                                 search_condition='previous purchase ceiling 32; not an uncapped trajectory'))
    write_csv(out/'comparison_previous_cap32.csv',rows)
    write_json(out/'legacy_reuse_manifest.json',manifest)
    best_rows=[];items=[]
    for w in weights:
        m,source,folder,r=min(pool[w],key=lambda item:item[3]['j'])
        best_rows.append(dict(Lambda=w,Method=core.NAMES[m],Source=source,RGB_MSE=r['mse'],J=r['j'],
                             Sets=int(r['sets'].sum()),Yellow_Sets=int(r['sets'][0]),Red_Sets=int(r['sets'][1]),
                             Charcoal_Sets=int(r['sets'][2]),Brown_Sets=int(r['sets'][3]),
                             Red_Tiles_Used=int(((r['assignment']//55)==1).sum()),Red_Region_MSE=r['red_region_mse'],
                             Solution_Folder=str(folder.resolve())))
        items.append((f'Lambda={w:g}: {core.NAMES[m]} [{source}]',folder,r))
    write_csv(out/'best_available_by_lambda.csv',best_rows)
    comparison(model,items,out/'comparison_best_available.png','Best among same-lambda runs: new + labelled previous results')
    with (out/'summary_color.md').open('a',encoding='utf-8') as f:
        f.write('\n## Reused previous results\n\n')
        f.write(f'{len(manifest)} previously saved solutions were checked against the same target, renderer and objective and reused as labelled references. No previous optimizer was rerun. Their timing is not merged into uncapped convergence plots.\n\n')
        f.write('| Lambda | Best available method | Source | RGB MSE | Sets | Red tiles used |\n|---:|---|---|---:|---:|---:|\n')
        for r in best_rows:f.write(f'| {r["Lambda"]:g} | {r["Method"]} | {r["Source"]} | {r["RGB_MSE"]:.6f} | {r["Sets"]} | {r["Red_Tiles_Used"]} |\n')
    # A stored layout remains feasible at every nonnegative lambda. Re-score
    # all available layouts, including old lambda=0.1, without inventing runs
    # or changing the formal per-method timing/convergence comparisons.
    candidates=[(m,'uncapped',w,out/tag(w)/m,r) for (m,w),r in results.items()]
    for meta_path in sorted(LEGACY_RESULTS.glob('lambda_*/*/result.json')):
        r=json.loads(meta_path.read_text(encoding='utf-8'));m=r['identity']['method'];source_w=float(r['identity']['weight'])
        if m not in methods:continue
        path=meta_path.with_suffix('.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['array_sha256']
        ident=identity(model,m,source_w,r['config']['seconds'],r['config']['seed'])
        for key in ['image_sha256','template_sha256','target_sha256','palette','radius']:
            assert r['identity'][key]==ident[key],key
        with np.load(path,allow_pickle=False) as a:r.update({k:a[k].copy() for k in a.files})
        core.validate(model,r,source_w);enrich(model,r)
        candidates.append((m,'previous_cap32',source_w,meta_path.parent,r))
    pooled=[];pooled_items=[]
    for w in weights:
        m,source,source_w,folder,r=min(candidates,key=lambda t:model.score(t[4]['mse'],int(t[4]['sets'].sum()),w))
        scored_j=model.score(r['mse'],int(r['sets'].sum()),w)
        pooled.append(dict(Evaluation_Lambda=w,Method=core.NAMES[m],Source=source,Original_Run_Lambda=source_w,
                           RGB_MSE=r['mse'],Total_Sets=int(r['sets'].sum()),Rescored_J=scored_j,
                           Yellow_Sets=int(r['sets'][0]),Red_Sets=int(r['sets'][1]),Charcoal_Sets=int(r['sets'][2]),Brown_Sets=int(r['sets'][3]),
                           Red_Tiles_Used=int(((r['assignment']//55)==1).sum()),Red_Region_MSE=r['red_region_mse'],
                           Solution_Folder=str(folder.resolve())))
        pooled_items.append((f'Lambda={w:g}: {core.NAMES[m]}\n{source}, original lambda={source_w:g}',folder,dict(r,j=scored_j)))
    write_csv(out/'pooled_best_by_lambda.csv',pooled)
    write_json(out/'pooled_reuse_manifest.json',dict(total_candidates=len(candidates),
               candidates=[dict(method=m,source=source,original_lambda=w,folder=str(folder.resolve()),mse=r['mse'],sets=r['sets']) for m,source,w,folder,r in candidates],
               interpretation='Stored layouts re-scored at each lambda; not new optimizer runs, not a timing comparison or a global optimality certificate.'))
    comparison(model,pooled_items,out/'comparison_pooled_best.png','Re-scored saved layouts: best available J at each evaluation lambda')
    with (out/'summary_color.md').open('a',encoding='utf-8') as f:
        f.write('\n## Re-score all saved feasible layouts\n\n')
        f.write(f'{len(candidates)} layouts (new uncapped runs plus all old capped runs) are re-scored at each lambda. This reuses previously computed solutions without claiming that they were obtained by a new run at the evaluation lambda. The result is a finite-candidate envelope, not a global optimum.\n\n')
        f.write('| Evaluation lambda | Method | Source | Original lambda | RGB MSE | Sets | Re-scored J | Red tiles |\n|---:|---|---|---:|---:|---:|---:|---:|\n')
        for r in pooled:f.write(f'| {r["Evaluation_Lambda"]:g} | {r["Method"]} | {r["Source"]} | {r["Original_Run_Lambda"]:g} | {r["RGB_MSE"]:.6f} | {r["Total_Sets"]} | {r["Rescored_J"]:.6f} | {r["Red_Tiles_Used"]} |\n')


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
    # Unlimited per-slot minimization equals rectangular Hungarian with at
    # least n copies of every type, without allocating the full-size matrix.
    ua,uo,ue,uk=tiny.unlimited_exact(tiny.horizontal)
    _,_,ce,_=tiny.exact(tiny.horizontal,np.full(4,tiny.n))
    assert abs(ue-ce)<1e-12
    # The former boundary at 32 must not reject a legitimate replacement.
    probe=core.State(model,0.,42)
    probe.assignment[:]=np.arange(model.n)%55
    probe.assignment[:33]=0
    probe.refresh()
    assert probe.total_sets>32
    move=core.move_for(probe,'replace',[100],[55],[0],changes_inventory=True)
    assert move is not None
    core.apply(probe,move);core.validate(model,probe.snapshot(),0.)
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
    print('[PASS] Uncapped stock; lambda=0 exact reduction vs Hungarian; exhaustive small assignment; all five moves; incremental MSE/J; two-way tiling; rendered pixels; shared initialization.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--methods',nargs='+',choices=core.METHODS,default=list(core.METHODS))
    parser.add_argument('--lambdas',nargs='+',type=float,default=DEFAULT_WEIGHTS)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--smoke-test',action='store_true')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--force',action='store_true'); modes.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if args.seconds<=0 or not math.isfinite(args.seconds) or any(not math.isfinite(w) or w<0 for w in args.lambdas):
        parser.error('Positive finite time budget and finite nonnegative lambdas required.')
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
    model=core.Model(read_target(),core.templates())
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
                    enrich(model,result)
                    save_cache(folder,ident,result)
                finally: log.removeHandler(handler); handler.close()
            else: log.info('CACHE %s lambda=%g',m,w)
            enrich(model,result)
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
