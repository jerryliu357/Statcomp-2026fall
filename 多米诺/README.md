# 多米诺骨牌艺术（Domino Art）

## 已完成试验

### v1 — 基础 SA（当前版本）
- **密铺**：固定全横铺 Baseline（匈牙利精确最优） + SA 联合优化（Flip + Swap + Re-tile）
- **骨牌库**：16 套 Double-9（880 张，40×44 网格）
- **量化**：精确分位数匹配（0~9 各 176 像素），排序前加随机抖动消除平局条纹
- **SA 参数**：随机初始化，200 万步，固定降温曲线（100 万步到达 T_min）
- **渲染**：风格 A（去半格边框 + 骨牌整体外框 + 缩短中线）
- **测试图片**：fudan.jpg / einstein.jpg / Pikachu.png

| 图片 | Baseline MSE | SA 最终 MSE |
|---|---|---|
| fudan.jpg | 0.8705 | **0.4000** |
| einstein.jpg | 2.9727 | **1.7568** |
| Pikachu.png | 1.5989 | **1.1159** |

### 运行方式
```bash
python code/domino_art_v1.py
```
默认读取 `figures/fudan.jpg`，修改代码中 `image_path` 可换图。

## 计划拓展
- [ ] 其他算法对比（GA / Tabu Search / 精确算法 + 启发式融合）
- [ ] 感知加权目标函数（边缘梯度权重）
- [ ] 彩色多米诺（双色/多色骨牌）
- [ ] 两阶段混合搜索（高温 SA 探索 + Tabu 精修）
