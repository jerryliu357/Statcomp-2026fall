"""Small, exact schematics for the progress notebook; no optimization is run.

Exports PNG for notebooks and vector SVG for slides.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'results/presentation'
BLUE='#2777ad'
ORANGE='#c87a22'
INK='#303944'
DOTS={1:[(.5,.5)],2:[(.25,.25),(.75,.75)],
      4:[(.25,.25),(.75,.25),(.25,.75),(.75,.75)],
      5:[(.25,.25),(.75,.25),(.5,.5),(.25,.75),(.75,.75)]}


def configure():
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'svg.fonttype':'path','font.size':12,'figure.facecolor':'white',
                         'text.color':INK})
    OUT.mkdir(parents=True,exist_ok=True)


def save(fig,stem):
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{stem}.{ext}',dpi=180,facecolor='white')
    plt.close(fig)


def check_cover(tiles,shape):
    coverage=np.zeros(shape,dtype=int)
    for r1,c1,r2,c2 in tiles:
        assert abs(r1-r2)+abs(c1-c2)==1
        coverage[r1,c1]+=1;coverage[r2,c2]+=1
    assert np.all(coverage==1)


def board(ax,tiles):
    for r1,c1,r2,c2 in tiles:
        horizontal=r1==r2
        x,y=min(c1,c2),min(r1,r2)
        w,h=(2,1) if horizontal else (1,2)
        ax.add_patch(Rectangle((x+.035,y+.035),w-.07,h-.07,
            facecolor='#eef1f4' if horizontal else '#d6e8f5',edgecolor=INK,linewidth=1.8))
        if horizontal: ax.plot([x+1,x+1],[y+.15,y+.85],color='#8c98a2',linewidth=.85)
        else: ax.plot([x+.15,x+.85],[y+1,y+1],color='#8c98a2',linewidth=.85)
    ax.set(xlim=(-.12,6.12),ylim=(4.12,-.12),aspect='equal')
    ax.axis('off')


def tiling_schematic():
    horizontal=[(r,c,r,c+1) for r in range(4) for c in range(0,6,2)]
    mixed=horizontal.copy()
    for r,c in ((0,0),(2,2)):
        mixed.remove((r,c,r,c+1));mixed.remove((r+1,c,r+1,c+1))
        mixed.extend([(r,c,r+1,c),(r,c+1,r+1,c+1)])
    for tiles in (horizontal,mixed):check_cover(tiles,(4,6))
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.1))
    for ax,tiles,title in zip(axes,(horizontal,mixed),('全部横铺','横竖混合的合法密铺')):
        board(ax,tiles);ax.set_title(title,fontsize=17,pad=15)
    fig.suptitle('密铺结构：哪些相邻格子属于同一张骨牌？',fontsize=18,y=.99)
    fig.text(.5,.10,'两边都是 4 × 6 格、12 张牌，每格恰好覆盖一次',ha='center',fontsize=12)
    fig.text(.5,.035,'粗线：整张骨牌边界　细线：两端分界　灰色：横放　蓝色：竖放',ha='center',fontsize=11)
    fig.subplots_adjust(left=.035,right=.965,top=.82,bottom=.17,wspace=.16)
    save(fig,'tiling_structure_schematic')


def draw_tile(ax,slot,pair,color):
    r1,c1,r2,c2=slot
    horizontal=r1==r2
    x,y=min(c1,c2),min(r1,r2)
    w,h=(2,1) if horizontal else (1,2)
    ax.add_patch(Rectangle((x+.035,y+.035),w-.07,h-.07,facecolor='#282b30',
                          edgecolor=color,linewidth=3))
    for (r,c),digit in zip(((r1,c1),(r2,c2)),pair):
        for dx,dy in DOTS[digit]:
            ax.add_patch(Circle((c+dx,r+dy),.105,facecolor='white',edgecolor='none'))
    if horizontal:ax.plot([x+1,x+1],[y+.16,y+.84],color='#a8adb3',linewidth=1)
    else:ax.plot([x+.16,x+.84],[y+1,y+1],color='#a8adb3',linewidth=1)


def arrow(ax,start,end,label=None,double=False):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='<->' if double else '-|>',
                                mutation_scale=20,linewidth=1.8,color=INK))
    if label:ax.text((start[0]+end[0])/2,(start[1]+end[1])/2+.1,label,ha='center',fontsize=10)


def move_schematic():
    before=[[(0,0,0,1)],[(0,0,0,1),(1,0,1,1)],[(0,0,0,1),(1,0,1,1)]]
    after=[[(0,0,0,1)],[(0,0,0,1),(1,0,1,1)],[(0,0,1,0),(0,1,1,1)]]
    pairs_before=[[(2,5)],[(2,5),(1,4)],[(2,5),(1,4)]]
    pairs_after=[[(5,2)],[(1,4),(2,5)],[(2,5),(1,4)]]
    colors_before=[[BLUE],[BLUE,ORANGE],[BLUE,ORANGE]]
    colors_after=[[BLUE],[ORANGE,BLUE],[BLUE,ORANGE]]
    titles=['Flip｜翻转两端','Swap｜交换骨牌','Re-tile｜局部重铺']
    notes=['原位置不变\n2–5 → 5–2','交换两张牌的位置\n程序同时择优调整朝向','2 × 2 区域横竖互换\n保留原来的两张牌']
    fig=plt.figure(figsize=(11.8,8.4))
    gs=fig.add_gridspec(3,4,width_ratios=(1.7,2,.65,2),
                       left=.035,right=.975,top=.86,bottom=.10,hspace=.30,wspace=.10)
    fig.suptitle('三种局部调整：朝向、分配、结构',fontsize=19,y=.98)
    for i in range(3):
        text_ax=fig.add_subplot(gs[i,0]);text_ax.axis('off')
        text_ax.text(0,.70,titles[i],fontsize=15,fontweight='bold')
        text_ax.text(0,.32,notes[i],fontsize=11,linespacing=1.8)
        for j,(slots,pairs,colors) in enumerate(((before[i],pairs_before[i],colors_before[i]),
                                                (after[i],pairs_after[i],colors_after[i]))):
            check_cover(slots,(1,2) if i==0 else (2,2))
            ax=fig.add_subplot(gs[i,1 if j==0 else 3])
            for s,p,c in zip(slots,pairs,colors):draw_tile(ax,s,p,c)
            ax.set(xlim=(-.12,2.12),ylim=(1.65,-.65) if i==0 else (2.12,-.12),aspect='equal')
            ax.axis('off')
            if i==0:ax.set_title('操作前' if j==0 else '操作后',fontsize=14,pad=12)
        assert sorted(tuple(sorted(p)) for p in pairs_before[i])==sorted(tuple(sorted(p)) for p in pairs_after[i])
        ar=fig.add_subplot(gs[i,2]);ar.set(xlim=(0,1),ylim=(0,1));ar.axis('off')
        arrow(ar,(.05,.5),(.95,.5),double=i==2)
    fig.text(.5,.035,'蓝框：牌 A（2–5）　橙框：牌 B（1–4）｜颜色用于追踪同一张骨牌',
             fontsize=11,ha='center')
    save(fig,'flip_swap_retile_schematic')


def flow_box(ax,x,y,w,h,title,body,edge,face):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.015',
                               linewidth=1.6,edgecolor=edge,facecolor=face))
    ax.text(x+w/2,y+h*.72,title,fontsize=15,fontweight='bold',ha='center',va='center',color=edge)
    ax.text(x+w/2,y+h*.35,body,fontsize=11,ha='center',va='center',linespacing=1.6)


def hybrid_flow():
    fig,ax=plt.subplots(figsize=(12,5.9))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    fig.suptitle('Hybrid：外层搜索密铺结构，内层精确分配',fontsize=19,y=.98)
    flow_box(ax,.025,.65,.19,.21,'初始化','合法密铺\n初始骨牌分配',INK,'#f0f2f4')
    flow_box(ax,.295,.60,.31,.31,'外层：SA / TS','Re-tile 为主，调整密铺结构\n辅以 Swap / Flip 做局部搜索',BLUE,'#e9f3fb')
    flow_box(ax,.695,.60,.28,.31,'内层：匈牙利算法','固定当前密铺结构\n精确分配全部骨牌及朝向',ORANGE,'#fff3e2')
    arrow(ax,(.222,.755),(.287,.755))
    arrow(ax,(.613,.755),(.687,.755))
    ax.text(.65,.815,'定期触发',ha='center',fontsize=10)
    # Return from the exact assignment to the outer search.
    ax.plot([.835,.835,.555],[.59,.365,.365],color=INK,linewidth=1.8)
    arrow(ax,(.555,.365),(.555,.59))
    ax.text(.74,.33,'更新当前解与历史最优\n返回外层继续搜索',ha='center',va='top',fontsize=11,linespacing=1.5)
    flow_box(ax,.285,.045,.33,.18,'输出历史最优解','生成多米诺成品与指标',INK,'#f0f2f4')
    arrow(ax,(.385,.59),(.385,.235))
    ax.text(.365,.42,'预算结束',ha='right',fontsize=11)
    fig.text(.5,.025,'重匹配之间持续执行外层搜索；每次内层求解都以当时的密铺结构为固定条件。',ha='center',fontsize=11)
    fig.subplots_adjust(left=.015,right=.985,top=.89,bottom=.10)
    save(fig,'hybrid_search_flowchart')


def main():
    with plt.rc_context():
        configure()
        tiling_schematic();move_schematic();hybrid_flow()
    (OUT/'explanation_figures_validation.json').write_text(json.dumps({
        'tilings':'Both 4x6 boards are exact covers with 12 dominoes.',
        'moves':'Each before/after board is an exact cover; physical domino pairs are preserved.',
        'exports':['tiling_structure_schematic','flip_swap_retile_schematic','hybrid_search_flowchart'],
        'formats':['png','svg']},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved three validated explanatory figures as PNG and SVG.')


if __name__=='__main__':main()
