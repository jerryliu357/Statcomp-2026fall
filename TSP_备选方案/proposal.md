## 方案二：一笔画艺术（TSP Art）

### 1）建模方式与理由

* **两阶段建模**：
1. **预处理（Weighted Voronoi Stippling）**：基于原图黑度 $\rho = 1 - I$ 做拒绝采样生成 $N$ 个初始点（如 $N = 1500 \sim 3000$），再跑加权 Lloyd 算法（质心 Voronoi 剖分）使点分布均匀且贴合明暗。
2. **组合优化（Euclidean TSP）**：寻找访问所有 $N$ 个点的排列 $\pi$，最小化闭合欧氏路径总长 $\min_{\pi} \sum_{i=1}^N \Vert{}p_{\pi_i} - p_{\pi_{i+1}}\Vert{}_2$。

* **理由**：
* 与课件中的 TSP 案例及排列编码完全对应。

* 由三角不等式可知，最优 TSP 路径一定**无自交边**，且为了缩短总长会优先在暗部高密度区密集往复、沿边界走线，从而自然勾勒出清晰的明暗与轮廓。

### 2）优化方式

* **Baseline**：贪心最近邻（Nearest Neighbor），用于展示初始“乱麻”交叉效果。
* **核心邻域**：**2-opt**（断开两条边并反转中间子路径，直观解开交叉）、可选 3-opt / Or-opt。
* **课程四大算法对比**：
* **Local Search**：2-opt 局部搜索（Steepest / Next Ascent）。
* **Simulated Annealing (SA)**：2-opt 邻域 + Metropolis 接受准则。
* **Tabu Search (TS)**：以最近断开/加入的边作为禁忌属性，跳出 2-opt 局部最优。
* **Genetic Algorithm (GA)**：排列编码 + 课件中的 Order Crossover + 2-opt 变异。

### 3）后续可能的创新

* **彩色多通道一笔画（CMYK / RGB 分层）**：将彩色图拆分为 3~4 个通道，分别做点画化和 TSP 求解，最后叠加渲染成彩色一笔画。
* **混合加速策略**：采用 **最近邻初始化 + SA 粗调 + 2-opt 精修** 的流水线，并引入 **k-d tree 候选近邻表**，将大规模点数（$N \ge 3000$）的搜索时间压缩一个数量级。

