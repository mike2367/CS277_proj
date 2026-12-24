# Demo vs 完整工程差距盘点

> 对照基准：`CS277_proj/docs/history/Event-Driven_AIVP_WorkPipeline.md`（Phase 0–6）
> Demo 现状：`CS277_proj/demo/`（PLAN.md D0–D4 全部完成，2026-11-22）
> 结论：demo 覆盖了每段的最薄切片；标签构造最接近工程形态，预测侧完全是占位。

| 工程阶段 | demo 已有 | 缺失部分 |
|---|---|---|
| **Phase 0 数据基座** | 10 股价格/新闻切片、sector_map 110 行（demo 内未用行业因子） | 全量 110 股管线；行业收益矩阵的正式使用；模块骨架 `src/tasks/anomaly_interval/` + config + 单测 |
| **Phase 1 清洗与锚定** | canonical 去重、UTC→美东锚定（10 股 22.5 万条） | 全量 87 万条；**Train/Valid/Test 三段切分 + canonical id 不跨边界断言**（demo 仅 2018–19/2020–21 两段，无验证集、无泄漏检查）；6 只代码不一致股的规范化 |
| **Stage 1 事件抽取** | 规则级 20 类 + 实体 + 数值强度 + scope/confidence | LLM 精标（proposal 降级链第一级→升级路径）；类型覆盖 30% → 全量；$\mathcal{A}_i$ 实体的相关性加权代表事件选择 |
| **Phase 2 标签构造（核心）** | 精简版：市场等权 + MAD 稳健尺度、M=2000 placebo、θ/ℓ、区间/R/v_peak/ICAR/δ | **行业因子 β_q 与 γ 状态变量**（正常收益模型只有市场项）；**Huber 估计**（现用 MAD 替代）；**M≥10⁴ placebo**；**z_t 状态变量（星期哑变量、波动率、成交额）**；**BH 校正受影响集合 E_i**；**行业层"先标准化再平均"+ block placebo**；重叠事件污染的完整处理（现只有 overlap 布尔标记）；标签质量报告（翻转率 vs α/估计窗/H 网格） |
| **Stage 2 依赖图** | D5 已完成：`graph_pipeline.py` 走通 G=(V,A,T) 全流程——分布式滞后面板估计、日分块 bootstrap 零分布、BH 校正、train-only 拟合与 `split.json`；产物 `graph_A.npz`（causal_matrix/lag_matrix，与 CS173 phase2 同形）、`graph_edges.csv`、`fig_depgraph.png` | **demo 规模下不可辨识**：日固定效应下有 74/420 条边，但图对称、97% 为正（共同的新闻量因子）；加新闻量控制后 0 条通过，跨窗口复制 0/0。真图须等全量 110 股（样本 11 倍）+ LLM 多标签（去掉 70% 的 Z0 与类型互斥） |
| **Phase 3 Baselines** | 只有"全局中位数"一个基线（区间长度 MAE） | 指标库全套（range P/R/F1、区间 IoU、端点 MAE、C-index、IPCW Brier、CRPS/pinball、集合 F1）；无监督组（iForest/Matrix Profile/OC-SVM/LSTM-AD）；变点组（CUSUM/PELT/GARCH 带/Lee–Mykland）；生存组（Cox/RSF/FinBERT+Surv）；强度三哨兵；单风险对照 |
| **Phase 4 主模型** | D2 经验分布占位（按类型查表） | **四头 Lag-Guided Transformer 整体**：竞争风险起点 hazard 头、区间长度头、强度分位数头、多标签集合头、一致性约束、联合训练早停、(A,T) 先验注入、分组报告（类型×行业×流动性） |
| **Phase 5 消融/稳健性** | — | 消融矩阵（去事件/去 A/去 T/随机化图/去市场状态/去行业/换骨干/仅价格）；H∈{5,10,20}、α∈{0.01,0.05} 网格；Kendall τ 不变性分析 |
| **Phase 6 可解释/报告** | 3 个人工预选案例 | 事件路径遮蔽实验；超预期财报/并购/处罚的系统案例研究；论文级图表汇总 |

**规模差**：10 股 × 7,696 事件 vs 110 股 × 87 万事件；检出 194 个异常区间。

**性质差**（比清单更要紧的三条）：

1. demo 的可信度卖点是 placebo 校准的**标签构造**，这块最接近工程形态，但缺行业因子和 Huber，扩到 110 股时行业共线与极端收益问题会放大；
2. **预测侧 demo 完全是占位**——工程的真正交付物（四头模型 + (A,T) 图 + 全套 baseline 对比）一样都还没有；
3. demo 无任何**切分纪律与评测基础设施**，工程的 G5/G7（图泄漏进标签选择）防线尚未建立。

## 建议顺序

Phase 2（标签管线全量化）→ Stage 2（学 A,T，可与 Phase 3 并行）→ Phase 3 baselines → Phase 4 四头模型 → Phase 5/6。
