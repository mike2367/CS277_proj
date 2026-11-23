# CausalStock-AI Demo 实施计划

> 依据：`docs/CausalStock_TI_v3_anomaly_interval_proposal(1).md` + `docs/CausalStock_TI_v3_实施大纲_v2.md`（副本位于项目根目录）
> 数据：CMIN-US（proposal §4.1），不变；建图仍为新闻+个股，只换预测对象。

## Demo 定位

只展示 v3 的一个差异化亮点，不是完整 pipeline：

> **placebo 校准的异常区间检测 + 强事件案例的端到端可视化**
> 输入：真实新闻事件 → 输出：ZCAR 曲线、校准阈值带、检测区间 [T_on, T_off]、方向 R、峰值强度 v_peak，外加 10 只股票批量结果汇总表。

砍掉：四头模型（用事件类型条件经验分布做预测占位）、行业层聚合、BH 集合判定、Transformer——演示中讲设计，不演示运行。

## 分步计划（约 5 个工作日）

| 阶段 | 内容 | 产物 | 验收 |
|---|---|---|---|
| D0 数据（0.5–1 天） | 拉 CMIN-US，取 10 只高流动性股（AAPL MSFT AMZN TSLA JPM XOM NVDA PFE BA DIS）2018–2021 日频价格 + 对应新闻；事件从新闻表筛强事件 ≥30 条 | `demo/data/prices.parquet`、`demo/data/events.parquet` | 10 只×约1008 交易日齐全；每条事件锚定到交易日 |
| D1 标签管线（1 天） | 大纲 Phase 2 精简版：池内等权市场收益（暂不做行业项）、120 日滚动估计、Patell 标准化、ZCAR、每股 M=2000 次 placebo → θ(0.05)、ℓ、区间提取、R、v_peak | `demo/src/labels/label_pipeline.py`（约 150 行） | placebo 误报率 3%–8%；≥60% 事件检出区间 |
| D2 极简预测（0.5 天） | 事件类型条件经验预测：按类型统计历史区间长度分布与峰值强度中位数 | `demo/src/baseline/predict.py` | 每事件输出预测区间长度桶 + 预测强度 |
| D3 可视化（1 天） | 主图：单事件案例页（ZCAR 曲线 + θ 阈值带 + 检测区间高亮 + 标题/类型标注 + 预测对照）；辅图：placebo 分位数曲线、误报率条形图 | `demo/figures/*.png` | 一张图讲清"阈值不是拍的、区间不是单点" |
| D4 展示壳（1 天） | Jupyter notebook（首选）或 Streamlit 单页；附 3 分钟讲解脚本 | `demo/app.ipynb` | 数据打包进 demo/data/，换机可重跑 |
| D5 Stage 2 依赖图（1.5 天） | 事件类型依赖图 G=(V,A,T)：分布式滞后面板（ticker+day 固定效应、新闻量控制）、日分块 bootstrap 零分布、BH q=0.05；产物形状与 CS173 phase2 的 causal_matrix/lag_matrix 一致 | demo/src/graph/graph_pipeline.py、data/graph_A.npz、data/graph_edges.csv、data/split.json、figures/fig_depgraph.png | 2018–19 拟合、2020–21 只读；420 对 0 条边通过 FDR 本身就是结论，代码原样扩到 110 只 |
| D5 Stage 2 依赖图（1.5 天） | 事件类型依赖图 G=(V,A,T)：分布式滞后面板（ticker+day 固定效应、新闻量控制）、日分块 bootstrap 零分布、BH q=0.05；产物形状与 CS173 phase2 的 causal_matrix/lag_matrix 一致 | demo/src/graph/graph_pipeline.py、data/graph_A.npz、data/graph_edges.csv、data/split.json、figures/fig_depgraph.png | 2018–19 拟合、2020–21 只读；420 对 0 条边通过 FDR 本身就是结论，代码原样扩到 110 只 |

## 演示叙事线（3 分钟）

1. 旧任务只问"涨跌/何时首动" → 我们问"异常从何时到何时、多强"（15 秒）
2. 阈值不是手工 1.96，是 placebo 分位数——误报率≈α 条形图（45 秒）
3. 案例图：真实财报新闻，ZCAR 穿越阈值带、区间高亮、方向与峰值强度（90 秒）
4. 批量表：10 股 × 30 事件检测率、区间长度分布、按事件类型分组（30 秒）

## 关键取舍

- 不训练任何神经网络；demo 可信度来自 placebo 校准的可视化
- 案例事件人工预选 2–3 个教科书式的（如 2020-03 BA、2020Q4 TSLA 入标普）防冷场
- 行业映射表照 proposal §4.2 获取（维基 S&P500 表 + yfinance 补），demo 里仅用于行业项的可选对照
