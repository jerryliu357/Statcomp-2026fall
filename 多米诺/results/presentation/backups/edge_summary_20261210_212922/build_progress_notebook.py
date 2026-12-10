"""Build and execute the image-led v1-v4 progress notebook (no optimization).

Run from any directory: python code/build_progress_notebook.py
Dependencies: numpy, matplotlib, Pillow, nbformat, nbclient, ipykernel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
PRESENT = ROOT/'results/presentation'
COLOR_REL = 'results/v4/color/Pikachu/benchmark_15pct_uncapped'
NOTEBOOK = ROOT/'多米诺艺术项目进展_v1-v4.ipynb'
IMAGE_NAMES = [('fudan','复旦校徽'),('einstein','爱因斯坦'),('Pikachu','皮卡丘')]
ASSETS = []


def overview():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import domino_art_v2_benchmark as v2
    raw=v2.load_image(str(ROOT/'figures/fudan.jpg'))
    target=v2.quantile_quantize(raw)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    axes[0].imshow(Image.open(ROOT/'figures/fudan.jpg').convert('L'),cmap='gray',vmin=0,vmax=255)
    axes[0].set_title('Original (grayscale)')
    axes[1].imshow(target,cmap='gray',vmin=0,vmax=9,interpolation='nearest')
    axes[1].set_title('Quantile Target: 40 x 44')
    axes[2].imshow(Image.open(ROOT/'results/v1/domino_art_fudan.png'),interpolation='nearest')
    axes[2].set_title('880 Dominoes / 16 Double-9 Sets')
    for ax in axes: ax.axis('off')
    fig.tight_layout()
    PRESENT.mkdir(parents=True,exist_ok=True)
    fig.savefig(PRESENT/'topic_overview.png',dpi=180)
    plt.close(fig)


def build():
    import nbformat as nbf
    cells=[]
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(text):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip(),metadata={
            'jupyter':{'source_hidden':True,'outputs_hidden':False},
            'tags':['hide-input'],'scrolled':False}))
    def figure(path,caption,width=1100):
        assert (ROOT/path).is_file(),path
        ASSETS.append(path)
        code(f'show({path!r}, {caption!r}, width={width})')

    md('''
    # 多米诺艺术：统计计算项目进展
    **从灰度拼图到彩色采购优化 · v1–v4**

    项目主题现调整为**多米诺骨牌艺术**：把图片分成网格，每张骨牌覆盖相邻两格，
    通过选择骨牌的位置、两端朝向及横竖密铺结构，使拼图尽量接近目标图像。
    这是一个带库存约束的组合优化问题，也能直观展示搜索算法的效果。

    **匈牙利算法**是求解最小成本匹配的精确算法：给定密铺结构和骨牌库存后，它能找到总误差最小的骨牌分配。
    在 **v1、v2 中，它作为 Baseline（基准解）和固定密铺下分配质量的精确参照**；在 v3 中，它进一步参与 Hybrid 的内部优化。

    [v1 基本模型](#v1) · [v2 算法比较](#v2) · [v3 混合算法](#v3) ·
    [v4 彩色重建与采购](#v4) · [补充与文件入口](#appendix)

    > 图片和表格已保存在 notebook 输出中，可直接阅读。重新运行只加载已有结果，不启动优化实验。
    ''')
    code('''
    from pathlib import Path
    from io import BytesIO
    import csv
    import json
    from PIL import Image as PILImage
    from IPython.display import display, Image, Markdown

    # 支持从项目目录或仓库根目录打开；所有资源均使用相对路径。
    bases = [Path.cwd(), *Path.cwd().parents]
    candidates = [p for b in bases for p in (b, b/'多米诺', b/'Pre_new'/'多米诺')]
    ROOT = next((p for p in candidates if (p/'code/domino_art_v2_benchmark.py').is_file()), None)
    if ROOT is None:
        raise FileNotFoundError('重新运行时请保留 notebook 与 code、results 的相对位置。')
    COLOR = ROOT/'results/v4/color/Pikachu/benchmark_15pct_uncapped'

    def show(relative, caption='', width=1100):
        path = ROOT/relative
        with PILImage.open(path) as source:
            picture = source.convert('RGB')
            # 内嵌足够清晰的预览；保留原始高清图，便于放大查看。
            picture.thumbnail((2000, 4000), PILImage.Resampling.LANCZOS)
            data = BytesIO()
            picture.save(data, format='PNG', optimize=True)
        if caption:
            display(Markdown('**' + caption + '**'))
        display(Image(data=data.getvalue(), width=min(width,picture.width)))

    def read_rows(path):
        with path.open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))

    def table(headers, rows):
        lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |']
        lines += ['| ' + ' | '.join(map(str,row)) + ' |' for row in rows]
        display(Markdown('\\n'.join(lines)))
    ''')
    figure('results/presentation/topic_overview.png','原图 → 库存匹配的目标 → 多米诺成品')
    md('''
    ### 先看懂密铺结构与三种调整

    **密铺结构**决定如何把网格划分成相邻两格一组。每张骨牌占一组，每格恰好覆盖一次。
    ''')
    figure('results/presentation/tiling_structure_schematic.png','同样的网格，可以全部横铺，也可以横竖混合')
    figure('results/presentation/flip_swap_retile_schematic.png','Flip 改朝向，Swap 改分配，Re-tile 改密铺结构')
    md('''
    **Flip** 在原位置交换一张牌的两端点数；**Swap** 交换两张牌的位置，并选择较优的两端朝向；
    **Re-tile** 把合法 2×2 区域内的两张横牌改为两张竖牌，或反向调整，始终保留原来的两张牌及点数组合。
    ''')
    md('''
    | 版本 | 核心问题 | 本阶段增加的内容 |
    |---|---|---|
    | v1 | 能否用真实库存拼出图像？ | 灰度建模、固定横铺精确分配、模拟退火 |
    | v2 | 不同搜索方法表现如何？ | 五种算法的统一比较 |
    | v3 | 搜索结构与精确分配能否结合？ | SA/TS + 定期匈牙利重匹配、真实时间轨迹 |
    | v4 | 彩色效果与购买成本如何取舍？ | 彩色骨牌、整套采购、重建损失与采购套数的权衡 |
    ''')
    md(r'''
    <a id="v1"></a>
    ## v1 · 基本模型与可行性

    **统一设定：**图像缩放为 $40\times44=1760$ 格；每张骨牌覆盖两格，共用 $880$ 张。
    Double-9 的两端点数为 $0\sim9$，不区分交换顺序，共 $55$ 种，因此使用 $16$ 套完整库存，每张牌恰好用一次。

    **目标图：**灰度图加入 $10^{-3}$ 微扰后按分位数量化，使每个点数恰好出现 $176$ 次，与库存的点数频次一致。
    优化 $\mathrm{MSE}=\frac1{1760}\sum_p(d_p-G_p)^2$；$G_p$ 是量化目标，$d_p$ 是该格放入的点数。

    **方法：**Baseline 固定全横铺，用匈牙利算法求精确最优分配，作为比较 SA 重建效果的基准；SA 从随机解出发，交替尝试翻转两端、交换两张牌、
    将 $2\times2$ 区域的两张牌横竖重铺。SA 共 $200$ 万步，$T_0=500$，指数降温至第 $100$ 万步为 $0.01$，随后继续降温。

    下列每个案例依次展示**灰度重建、搜索轨迹、多米诺成品**。灰度图和白点骨牌是同一解的两种表达；MSE 在点数网格上计算。
    ''')
    for name,title in IMAGE_NAMES:
        md(f'### {title}')
        figure(f'results/v1/comparison_{name}.png','灰度比较：原图、目标、Baseline 与 SA')
        figure(f'results/v1/convergence_{name}.png','SA 搜索轨迹：高温时允许接受较差解，曲线可以波动')
        figure(f'results/v1/domino_art_{name}.png','SA 最优解的实际骨牌排布',width=650)
    md('**观察：**三张图片均形成可辨认的结构；改变密铺结构后，SA 的灰度 MSE 低于固定横铺 Baseline。')

    md(r'''
    <a id="v2"></a>
    ## v2 · 五种算法的统一比较

    沿用 v1 的目标图、库存与 MSE。**Flip** 翻转一张牌的两端；**Swap** 交换两张牌并选择朝向；
    **Re-tile** 将合法 $2\times2$ 区域的横铺与竖铺互换。

    匈牙利算法在这里继续作为 **Baseline 和精确参照**：GA 同样固定横铺，可直接检查它与该结构最优分配的差距；
    LS、SA、TS 还可通过调整密铺结构进一步降低误差。

    | 方法 | 搜索方式 | 本次参数 |
    |---|---|---|
    | Baseline（基准解） | 固定横铺，匈牙利精确分配 | 朝向取两种放法中较优者 |
    | LS（Local Search，局部搜索） | 只接受严格改善；多次随机重启 | 5 次重启，每次最多 20 万次接受移动，不能改善则提前结束 |
    | SA（Simulated Annealing，模拟退火） | 允许按温度概率接受恶化 | 200 万步；温度与 v1 相同 |
    | TS（Tabu Search，禁忌搜索） | 候选移动中择优，禁忌表防止短期回退；优于历史最优可破禁 | 50 万步，每步 40 个候选，tenure=30 |
    | GA（Genetic Algorithm，遗传算法） | 固定横铺，排列编码、交叉与变异 | 种群 100，500 代，精英 10%，交叉 0.8，变异 0.2 |

    **读图：** 绿色为 LS 的 5 段独立重启轨迹，以累计接受移动数归一化；SA 保留当前解的波动，TS/GA 显示历史最优。
    横轴是各方法自身的进度百分比；图例给出各方法最佳 MSE。

    **校验补充：** 旧 TS 在竖铺转横铺后错误更新格子归属，后续移动可能造成重叠与空洞。
    本节使用新脚本仅修正这处索引后的 TS（标为 corrected），参数与种子不变；其余四种方法复用或复现原结果。
    全部展示解已检查每格恰好覆盖一次、库存完整、MSE 与实际点数网格一致。旧版对照见附录。
    ''')
    for name,title in IMAGE_NAMES:
        md(f'### {title}')
        figure(f'results/v2/comparison_verified_{name}.png','五种算法的灰度重建（TS 使用修正版）')
        figure(f'results/v2/convergence_verified_{name}.png','收敛比较：LS 五次独立重启，TS 使用修正版')
        figure(f'results/v2/comparison_domino_{name}.png','同一组解的多米诺排布比较')
    code('''
    v2_rows=[]
    for name,title in [('fudan','复旦'),('einstein','爱因斯坦'),('Pikachu','皮卡丘')]:
        values=[]
        for method in ['baseline','ls','sa','ts','ga']:
            path=(ROOT/f'results/presentation/v2_ts_corrected/{name}/ts.json' if method=='ts'
                  else ROOT/f'results/presentation/v2_cache/{name}/{method}.json')
            meta=json.loads(path.read_text(encoding='utf-8'))
            values.append(meta['mse'] if method=='ts' else meta['reported_mse'])
        best=min(values)
        formatted=[f'**{v:.4f}**' if abs(v-best)<1e-8 else f'{v:.4f}' for v in values]
        v2_rows.append([title,*formatted])
    table(['图像','Baseline','LS','SA','TS（修正）','GA'],v2_rows)
    ''')
    md(r'''
    **阶段分析：** 当前参数下，SA 在三张图上仍取得最低 MSE（复旦 0.4000、爱因斯坦 1.7568、皮卡丘 1.1159），修正版 TS 的结果与其对照见上表。
    Baseline 求解快，但只能优化固定横铺；LS 容易停在局部解；TS 每步需评估更多候选，运行开销较高。
    GA 的具体表现与编码、交叉算子及评估方式有关，见下面的分析。

    [原分析与历史运行时间](analysis/analysis_for_v2_baseline_comparison.md)保留原始运行记录；旧 TS 的密铺问题及修正对照见附录。
    修正版 TS 按原参数并行补跑，本节比较其合法排布与重建误差。
    ''')

    md('''
    ### 为什么当前 GA 方案效果较差？

    这套 GA 使用固定横铺的一维排列编码，在三张图上的最终 MSE 为 9.65–11.49。结合实现，可从三个方面理解其表现：

    1. **交叉容易打散局部图案。** OX 交叉保留一段排列，再按另一父代的顺序填入其余骨牌；许多牌会离开原来的二维位置，已经匹配好的局部图案容易被打散。
    2. **每个子代的评估开销较大。** 当前实现重新汇总全部 880 个槽位的误差；Flip、Swap、Re-tile 通常只需更新一两张牌的误差，能以较小开销进行更多次尝试。
    3. **编码中缺少密铺结构搜索。** 当前染色体只表示固定横铺下的骨牌顺序，没有通过 Re-tile 调整横竖密铺这一层自由度。

    **这一部分适合在 PPT 中单独讲一页：说明算法表现与编码、邻域及问题结构之间的关系。**
    ''')

    md(r'''
    <a id="v3"></a>
    ## v3 · 启发式搜索 + 匈牙利重匹配

    **外层：SA / TS 负责搜索、调整密铺结构。内层：固定当前密铺结构，使用匈牙利算法精确分配骨牌及两端朝向。**

    外层以 Re-tile 为主，辅以 Swap、Flip；到达预定时刻后调用内层重匹配，再带着更新后的解继续搜索。
    混合方法的邻域概率为 **Re-tile 60%、Swap 25%、Flip 15%**。
    ''')
    figure('results/presentation/hybrid_search_flowchart.png','外层搜索结构 → 定期调用内层精确分配 → 返回外层继续搜索')
    md(r'''

    | 方法 | 关键设置 |
    |---|---|
    | Baseline | 与 v2 同一固定横铺精确解 |
    | Pure SA | 完全保留 v2 的 200 万步与随机序列，增加计时、最优轨迹和状态保存 |
    | Hybrid-SA | 150 万步，$500\to0.01$ 指数降温；step≥60 万且 $T<1$ 后，每 15 万步重匹配 |
    | Hybrid-TS | 15 万步，每步 25 个候选，tenure=30；每 3 万步重匹配并清空禁忌表 |

    横轴改为**真实运行时间**，包含初始化、搜索和精确匹配，不含公共预处理与绘图。
    曲线为 Best MSE，空心圆标出重匹配完成时刻；加速比按达到 Pure SA 最终 MSE 所需的时间计算。
    ''')
    for name,title in IMAGE_NAMES:
        md(f'### {title}')
        figure(f'results/v3/comparison_hybrid_{name}.png','灰度重建：Baseline、Pure SA 与两种 Hybrid')
        figure(f'results/v3/convergence_hybrid_{name}.png','Best MSE 随真实时间的变化')
        figure(f'results/v3/comparison_domino_hybrid_{name}.png','同一组解的多米诺排布比较')
    code('''
    rows=[]
    for name,title in [('fudan','复旦'),('einstein','爱因斯坦'),('Pikachu','皮卡丘')]:
        data=read_rows(ROOT/f'results/v3/summary_hybrid_{name}.csv')
        values={r['Algorithm']:r for r in data}
        rows.append([title,*[f"{float(values[m]['Final MSE']):.4f}" for m in
            ['Baseline (Hungarian)','Pure SA','Hybrid-SA','Hybrid-TS']]])
    table(['图像','Baseline MSE','Pure SA MSE','Hybrid-SA MSE','Hybrid-TS MSE'],rows)
    ''')
    md('''
    **阶段结论：**Hybrid-TS 在复旦、皮卡丘上略优于 Pure SA；爱因斯坦仍由 Pure SA 取得更低 MSE。
    精确重匹配能快速改善当前结构下的分配，但结构搜索与触发策略仍决定最终效果。
    本节使用 v3 主实验；额外的爱因斯坦调参结果另行保存。
    ''')

    md(r'''
    <a id="v4"></a>
    ## v4 · 彩色重建与采购套数的权衡

    **问题变化：**仍用 $880$ 张骨牌覆盖全部画面（包括背景），但可购买黄、红、炭黑、棕四种底色的整套 Double-9，
    白点半径为单格宽度的 $15\%$。同色每套有 $55$ 种牌各一张；**可以有剩余，不必全部用完**。

    **如何计算颜色误差：**先真实渲染每种颜色、点数和朝向的骨牌，取每个半格的平均 RGB，
    包含白点重叠、抗锯齿、外框与中线；与缩放后的 RGB 原图比较。白点越多，通常越接近白色。
    $$L_{\rm RGB}=\frac{1}{3\times1760}\sum_{p=1}^{1760}\|\bar{\mathbf c}_p-\mathbf I_p\|_2^2.$$

    **如何计算采购：**$n_{c,t}$ 是颜色 $c$、牌型 $t$ 实际使用的数量。每套每种牌只有一张，
    因此该颜色至少买 $k_c=\max_t n_{c,t}$ 套，总套数 $K=\sum_c k_c$。
    例如使用 8 张黄色 9–9，即使其他黄色牌剩余很多，也至少要买 8 套黄色骨牌。
    $$\min J=L_{\rm RGB}+\lambda\frac{K-16}{16}.$$

    **Trade-off 就是重建损失与采购套数：**$\lambda$ 越大，越重视少买套数；$\lambda=0$ 只优化颜色相似度。
    $16=880/55$ 是按总张数计算的最低需求，但大量重复某一牌型可能需要更多套。各颜色单套价格假定相同。
    **v1–v3 评价灰度点数误差，v4 评价 $[0,1]$ 范围内的 RGB 颜色误差**，两者使用不同的数值尺度。
    ''')
    md('''
    **实验设计：5 种方法 × 6 个 λ，共 30 组。**
    λ ∈ {0, 0.001, 0.002, 0.003, 0.01, 0.03}；随机种子 42，每组名义预算 60 秒，按串行运行计时。
    最后一轮操作可以结束后退出，实际时间可能略超预算；λ=0 的固定横铺精确解可直接算完，提前结束。

    | 方法 | 在彩色模型中的做法 |
    |---|---|
    | Fixed tiling + exact | 固定横铺，搜索采购方案并精确分配；λ=0 时每个位置可独立选最匹配的牌 |
    | Pure SA / Pure TS | 搜索骨牌颜色、点数、朝向及密铺，同时更新采购需求 |
    | Hybrid-SA / Hybrid-TS | 在相应启发式中定期对固定密铺、给定库存做精确重匹配，并考察邻近采购方案 |

    正 λ 下，固定横铺方法交替搜索采购方案、求解该方案下的精确分配；“exact”对应其中的分配步骤。
    以下“最佳”均指**同一 λ 下，30 组实验中对应五种方法的最小 J**。
    ''')
    figure(f'{COLOR_REL}/comparison_best_by_lambda.png','每个 λ 下综合目标 J 最小的方法及成品')
    code('''
    color_rows=read_rows(COLOR/'summary_color.csv')
    weights=sorted({float(r['Lambda']) for r in color_rows})
    winners=[min((r for r in color_rows if float(r['Lambda'])==w),key=lambda r:float(r['J'])) for w in weights]
    table(['λ','最佳方法（按 J）','RGB MSE','采购总套数','黄 / 红 / 炭黑 / 棕（套）'],[
        [f"{float(r['Lambda']):g}",r['Method'],f"{float(r['RGB_MSE']):.6f}",r['Total_Sets'],
         ' / '.join(r[k] for k in ['Yellow_Sets','Red_Sets','Charcoal_Sets','Brown_Sets'])]
        for r in winners])
    ''')
    md('''
    λ=0 的最佳方案使用 533 套，说明只追求颜色重建会大量重复偏好的牌型。
    λ=0.001、0.002 的最佳方案分别为 64、47 套；继续增加权重，可降至 19、16 套，但重建误差提高。
    这展示了图像相似度与整套采购之间的实际取舍。
    ''')
    figure(f'{COLOR_REL}/face_comparison_best_by_lambda.png','脸部放大：观察脸颊颜色、眼睛与轮廓')
    md('''
    **局部细节：**最佳方案在 λ=0.001 时仍使用红色牌，而 λ=0.002 时不再购买红色套装。
    全图平均误差更受背景和大面积主体影响，小面积脸颊可能被牺牲；因此需要同时看整体指标与局部图像。
    ''')
    figure(f'{COLOR_REL}/metrics_all_30.png','全部 30 组结果：RGB MSE、采购套数与综合目标 J')
    md('不同 λ 的 J 使用不同权重，只在同一 λ 内比较算法排名；跨 λ 的取舍看 RGB MSE 与采购套数。')
    figure(f'{COLOR_REL}/tradeoff_mse_sets.png','重建损失—采购套数：全部实验结果')
    figure(f'{COLOR_REL}/tradeoff_positive_lambda.png','放大正 λ 的范围：更清楚地比较实用采购规模')
    md('图中虚线连接已测试方案中的非支配点，展示重建误差与采购套数之间的取舍。')
    figure(f'{COLOR_REL}/convergence_selected.png','λ=0.001 与 0.002：综合目标和采购量如何随搜索变化')
    md('''
    上排是历史最小 J，下排是该解对应的采购套数，会随最优 J 解的更新而增加或减少；空心圆表示 Hybrid 重匹配完成。
    当前这两个 λ 下固定横铺方法取得最低 J，后续可重点改进联合搜索的结构调整与采购策略。
    ''')

    md('''
    <a id="appendix"></a>
    ## 补充与文件入口

    ### v2 TS：旧版与修正版

    左列红色标出旧版排布中未覆盖或重复覆盖的格子，右列为修复索引更新后的合法密铺。
    旧版打印的 MSE 按骨牌槽位求和，因重叠与空洞而与实际输出网格的误差不同；修正版已验证完整覆盖和指标一致性。
    ''')
    figure('results/presentation/v2_ts_correction_comparison.png','同参数、同种子：旧 TS 的无效密铺与修正版对照')
    code('''
    records=json.loads((ROOT/'results/presentation/v2_ts_correction_audit.json').read_text(encoding='utf-8'))
    table(['图像','旧版报告值（无效密铺）','旧输出网格 MSE','空洞 / 重叠格','修正版 MSE'],[
        [r['image'],f"{r['legacy_reported_mse']:.4f}",f"{r['legacy']['rendered_mse']:.4f}",
         f"{r['legacy']['uncovered_cells']} / {r['legacy']['overlapping_cells']}",f"{r['corrected_mse']:.4f}"]
        for r in records])
    ''')
    md('''
    原算法代码和历史 comparison 保留；原 `convergence_*_fixed.png` 也已改为五段 LS 重启显示。
    正文采用 `comparison_verified_*`、`convergence_verified_*` 和 `comparison_domino_*`，统一对应合法解。

    **边缘加权实验（暂时搁置）：**曾尝试用 Sobel 梯度为爱因斯坦的五官与轮廓提高权重；
    当前展示以彩色重建与采购为主，此方向暂不展开。[已保存的边缘实验](results/v4/edge/einstein/lambda_4/summary_edge_einstein.md)

    **当前结论：**灰度模型已完成多算法和混合算法比较；彩色模型进一步把艺术效果与真实采购联系起来。
    结果来自固定种子的阶段实验，后续可补充多种子验证，并尝试保护脸颊等小面积颜色细节。

    | 文件 / 目录 | 用途 |
    |---|---|
    | [v1 代码](code/domino_art_v1.py) / [v2 代码](code/domino_art_v2_benchmark.py) | 灰度模型与五算法基准 |
    | [v3 代码](code/domino_art_v3_hybrid.py) / [v3 结果](results/v3/) | Hybrid 主实验与完整解缓存 |
    | [v4 彩色代码](code/domino_art_v4_color_uncapped.py) | 彩色与采购联合优化 |
    | [绘图辅助脚本](code/prepare_progress_figures.py) | 恢复绘图数据、生成新图；原算法文件保持不动 |
    | [TS 修正脚本](code/repair_v2_tabu_for_progress.py) | 仅修正重铺后的格子归属，按原参数补跑 |
    | [notebook 生成脚本](code/build_progress_notebook.py) | 读取结果并重建这份展示 |
    | [说明图生成脚本](code/draw_explanation_figures.py) | 密铺、三种调整与 Hybrid 流程图；同时导出 PNG / SVG |

    notebook 已内嵌图片；分享单个文件即可阅读已有输出。需要重新运行时，请同时保留 figures、results 与 code。
    ''')
    md(f'''
    **v4 数据与补充曲线：**[全部结果 CSV]({COLOR_REL}/summary_color.csv) ·
    [λ=0]({COLOR_REL}/convergence_lambda_0.png) · [λ=0.003]({COLOR_REL}/convergence_lambda_0p003.png) ·
    [λ=0.01]({COLOR_REL}/convergence_lambda_0p01.png) · [λ=0.03]({COLOR_REL}/convergence_lambda_0p03.png)。
    [保存解的重新评分参考]({COLOR_REL}/comparison_pooled_best.png)提供保存方案的补充比较；正文的算法成绩与计时来自前述 30 组实验。
    ''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.11'},
        'title':'多米诺艺术项目进展：v1–v4',
        'authors':[{'name':'统计计算项目组'}]})
    return notebook


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-execute',action='store_true')
    args=parser.parse_args()
    # Keep runtime files on the workspace drive, independent of the system temp drive.
    runtime=PRESENT/'notebook_runtime'
    runtime.mkdir(parents=True,exist_ok=True)
    for key in ('TEMP','TMP','IPYTHONDIR','JUPYTER_RUNTIME_DIR'):
        os.environ[key]=str(runtime)
    import nbformat
    from draw_explanation_figures import main as draw_explanations
    draw_explanations()
    overview()
    notebook=build()
    if not args.no_execute:
        from nbclient import NotebookClient
        NotebookClient(notebook,timeout=120,kernel_name='python3',
                       resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook,NOTEBOOK)
    report=dict(notebook=NOTEBOOK.name,cells=len(notebook.cells),
                code_cells=sum(c.cell_type=='code' for c in notebook.cells),
                figure_count=len(ASSETS),executed=not args.no_execute,
                assets={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ASSETS},
                errors=[o for c in notebook.cells if c.cell_type=='code'
                        for o in c.outputs if o.output_type=='error'])
    (PRESENT/'notebook_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='assets'},ensure_ascii=False,indent=2))
    print(f'Saved {NOTEBOOK} ({NOTEBOOK.stat().st_size/1024**2:.1f} MiB)')


if __name__=='__main__':
    main()
