# Event-Driven AIVP 正式项目进展日志

> 对照 `docs/history/Event-Driven_AIVP_WorkPipeline.md`。demo 相关工作见 `demo/logs/`（冻结）。
> 覆盖范围：Phase 0（2026-11-22）、Phase 1（2026-11-22）、Phase 2（2026-11-23）。
> 代码全部位于 `src/tasks/anomaly_interval/`，为新实现，未迁移 demo 代码。
> 测试累计 19 项全部通过（`python -m unittest discover tests`）。

---

# Phase 0 · 环境与数据基座（2026-11-22）

## 做了什么

核对压缩包与数据完整性；补全行业映射；构建全池价格/收益/因子矩阵与交易日历；搭模块骨架与配置。

## 输入 / 代码 / 产物

| 步骤 | 输入文件 | 处理代码 | 产物文件（用途） |
|---|---|---|---|
| 0.1 压缩包核对 | `Project/download.7z`（683MB，即 proposal 所指的 data.7z） | python `py7zr` 列目录（一次性命令） | `data/audit_report.md`——数据审计：行数、时间范围、TSV/CSV 格式差异、ticker 不一致清单、"无分钟级数据"结论（决定日频为主粒度） |
| 0.2 行业映射 | 维基 S&P500 页面（存档 `data/sp500.html`）、yfinance（经代理 127.0.0.1:7897） | 一次性脚本（见审计报告） | `data/sector_map.csv`——110 行 ticker→GICS 行业；用途：行业等权收益的回归元、行业层聚合的分组依据 |
| 0.3 价格矩阵 | `data/CMIN-Dataset/CMIN-US/price/raw/*.csv` | 一次性构建脚本 | `data/precomputed/prices.parquet`——长表（date,ticker,adj_close,volume），后续一切价格计算的源 |
| | | | `data/precomputed/adj_close_matrix.parquet` / `returns_matrix.parquet`——1008×106 宽表，收益计算与估计窗的输入 |
| | | | `data/precomputed/calendar.json`——1008 个交易日历，锚定与索引对齐用 |
| | | | `data/precomputed/factor_returns.parquet`——`market_ew`（池内等权市场收益）+ 每行业 `sector_ew::*` 与成分数 `sector_n::*`（剔除自身用 (n·mean−r_s)/(n−1)），正常收益模型的因子输入 |
| 0.4 模块骨架 | 上述产物 | `src/tasks/anomaly_interval/config.yaml`——全部超参单一出处：种子 277、α=0.05/0.01、H=10、L=3、估计窗 120+gap3、placebo min_valid=200、ℓ 目标、BH q=0.05、切分点 | `config.py`——typed loader；`data_io.py`——产物 loader + ex-self 行业收益；`tests/test_anomaly_interval.py` 6 项（配置值、路径、矩阵形状、无极端收益、行业覆盖、ex-self 恒等式） |

**口径说明**：可用股票池为 106 只（104 精确匹配 + SNAP/UNP 大小写归一）；C/SPG/WFC 的价格文件是优先股、DDpA 无价格，排除；`sector_map.csv` 保留全量 110 行。

---

# Phase 1 · 新闻清洗与事件锚定（2026-11-22）

## 做了什么

转载去重（标题归一化哈希）→ UTC→美东交易日锚定（带双检验）→ 结构化事件抽取（20 类 k、实体 A、数值强度 M、时间 t，另加 scope/confidence）→ 故事级时间切分（防泄漏）。

## 输入 / 代码 / 产物

| 步骤 | 输入文件 | 处理代码 | 产物文件（用途） |
|---|---|---|---|
| 1.1 转载去重 | `data/CMIN-Dataset/CMIN-US/news/raw/*.csv`（871,759 行 TSV） | `src/tasks/anomaly_interval/news_io.py`（TSV 读取+类型化）；`dedup.py`（标题归一化、canonical id、双口径统计） | `data/precomputed/news_canonical.parquet`——全量新闻+canonical_id；统计：同 ticker 重复 25.26%、跨 ticker 故事级 24.82%，与 proposal 的 25.0%/24.7% 对上 |
| 1.2 锚定 | `news_canonical.parquet`、`calendar.json`、`returns_matrix.parquet`（检验用） | `src/tasks/anomaly_interval/anchor.py`——向量化锚定（盘前→当日，盘中/盘后/非交易日→次日）+ 三层时区检验 | `data/precomputed/news_anchored.parquet`——加 `anchor_date` 列；检验结论：小时分布峰值=美东 8–10 点开市、判别带（09:30–14:29 UTC）新闻与当日 \|r\| 相关更高（0.059 vs 0.041），UTC 解读坐实 |
| 1.3 结构化抽取 | `news_anchored.parquet` | `src/tasks/anomaly_interval/extract.py`——20 类字母编码规则体系、110 只别名词典实体解析（双侧词边界）、数值强度正则、scope/confidence | `data/precomputed/events.parquet`——651,552 事件（去同 ticker 重复后），列含 event_code/event_type/entities/magnitude_pct/magnitude_usd_bn/scope/confidence；类型覆盖 33.8% |
| 1.4 时间切分 | `events.parquet` | 一次性脚本（规则：故事按首次锚定日归属） | `data/precomputed/splits.json`——切分定义与计数（train 412,167 / valid 127,055 / test 112,330）；`events.parquet` 追加 `split` 列，断言 0 故事跨段 |
| 测试 | — | `tests/test_phase1.py` | 9 项：归一化、toy 统计、4 个锚定边界、抽取分类/强度/实体边界（Pixel→XEL 回归）、split 完整性 |

---

# Phase 2 · 正常收益与标签构造（2026-11-23）

## 做了什么

滚动 120 日 Huber 正常收益模型（市场+行业 ex-self+星期/波动率/成交额状态）→ Patell 标准化 + Boehmer 横截面修正的 SAR 面板 → 穷举 placebo 校准 θ/ℓ → 区间标签 + BH 波及集合 + 行业层聚合 → 质量报告。

## 输入 / 代码 / 产物

| 步骤 | 输入文件 | 处理代码 | 产物文件（用途） |
|---|---|---|---|
| 2.1 正常收益模型 | `returns_matrix.parquet`、`factor_returns.parquet`、`prices.parquet`（成交额状态）、`sector_map.csv` | `src/tasks/anomaly_interval/estimation.py`——状态变量构造、Huber IRLS（winsorized RMS 尺度）、逐股逐日估计、Patell 杠杆修正、Boehmer 横截面修正 | `data/precomputed/sar_panel.parquet`——**核心中间件**：修正后 SAR 面板 1008×106，placebo 与标签的共同输入 |
| | | | `sar_raw_panel.parquet`——修正前对照，消融/审计用 |
| | | | `ar_panel.parquet`——异常收益 AR 面板，ICAR 与方向 R 的计算来源 |
| | | | `s2_panel.parquet` / `h_panel.parquet`——逐日残差尺度与杠杆，Patell 分解审计用 |
| 2.2 placebo 校准 | `sar_panel.parquet`、`events.parquet`（真实事件日 ±L 排除） | `src/tasks/anomaly_interval/labels.py::Labeler.calibrate` | `data/precomputed/placebo_quantiles.csv`——每股 θ(0.05)/θ(0.01)、ℓ、两档实测 FPR、q99/q999 强度分位；**标签合法性的根基** |
| 2.3 区间标签 | `sar/ar_panel`、`placebo_quantiles.csv`、`events.parquet` | `labels.py::Labeler.label_events` | `data/precomputed/labels.parquet`——**项目主标签**：69,657 事件 × ([T_on,T_off], R, v_peak, ICAR, δ, severity, overlap/pre_drift, event_code/scope/split) |
| 2.4 波及集合 | `labels.parquet`、placebo Q 分布 | `labels.py::Labeler.affected_sets`（经验 p 值 + BH q=0.05） | `data/precomputed/affected_sets.parquet`——60,148 故事的受影响股票集合；伪事件对照 mean \|E\|=0.006 |
| 2.5 行业层 | `sar_panel`、`sector_map.csv`、`events.parquet` | `labels.py::Labeler.sector_labels`（先标准化再等权 + block placebo） | `data/precomputed/sector_labels.parquet` + `sector_calib.csv`——（故事×行业）标签与 11 行业 θ/FPR |
| 2.6 污染标记 | 同 2.3 | `labels.py` 内 overlap/pre_drift 列 | 已并入 `labels.parquet`（overlap 99.4%、pre-drift 8.45%） |
| 2.7 质量报告 | 上述全部 + 两套重估面板（est=100/150） | `src/tasks/anomaly_interval/quality.py` | `data/precomputed/label_quality.md`——翻转率网格、T_on 分布、placebo 验收、已知限制；**直接进论文标签质量一节** |
| 测试 | 合成数据 | `tests/test_phase2.py` | 4 项：Huber 抗离群恢复、连通段边界、ZCAR 定义恒等、方向语义（区间 ICAR 符号而非首次穿越） |

## 验收结果

| # | 结果 |
|---|---|
| 2.1 | 🟡 SAR 均值 −0.005 ✓，std 1.18（MAD 1.35→winsorized RMS；重尾下稳健尺度与无条件单位方差不可兼得，残差由 placebo 分位吸收） |
| 2.2 | ✅ FPR：α=0.05 实测 2.45%、α=0.01 实测 0.35%，双达标；θ∈[2.76,4.08]，ℓ=2（99% 股票） |
| 2.3 | ✅ 1,787 个异常区间（2.57%）；边界单测齐 |
| 2.4 | ✅ 伪事件对照 P(集合非空)=0.2% |
| 2.5 | ✅ θ_sector∈[0.46,0.94]，FPR 1.5–2.6% |
| 2.7 | ✅ δ 翻转 0.9–2.2%（定义稳健）；T_on 首日仅占 25.7%，区间任务设定成立 |

---

# Proposal §2/§3 完成度盘点（2026-11-22 记）

| 条目 | 状态 | 说明 |
|---|---|---|
| §2.1 事件锚定 | ✅ | Phase 1.2，双检验证实 UTC 解读 |
| §2.1 正常收益模型 | ✅ | Phase 2.1 完成（盘点时为🟡） |
| §2.2–2.5 | ✅ | Phase 2 全部完成 |
| §3.1 Stage 1 事件抽取 | ✅ 规则级 | proposal 称"沿用前期二十类体系"，但前期 LLM 抽取器不在本 repo，当前为对齐 schema 的新实现；LLM 精标是预留升级路径 |
| §3.2 Stage 2 依赖图 | ❌ 资产缺口 | 前期只有设计文档，无训练好的 (A,T) 产物或训练代码。决策：不阻塞 Phase 2；按 `docs/causal_lag_structure.md` 自行构造训练代码 |
| §3.3 Stage 3 多任务头 | ❌ | → Phase 4 |

---

# Issues and Challenges（累计，编号连续）

1. **压缩包名实不符（已解决）**：proposal 的 `data.7z` 实为 `Project/download.7z`，含 CMIN 克隆 + RFC 线数据，无分钟级数据 → 日频为主粒度确认。
2. **股票池 106 而非 110（已记录）**：优先股命名与缺价所致，见 Phase 0 口径说明。
3. **时区检验一度假阴性（已解决并深化）**：初版检验混合"时区解读"与"锚定规则"且检验功效不足；重设计为三层检验后获清晰证据。教训：弱诊断先评估检验功效。
4. **跨 ticker 口径歧义（已澄清）**：行级 48.4% vs 故事级 24.82%，两口径都留在 `dedup_stats`。
5. **抽取器限制（已知悉）**：规则路线（降级链第一级）；M_i 覆盖 2.8% 属标题文本天然限制；实体匹配已修双侧词边界并有回归测试，高频配对仍需人审。
6. **AMZN placebo 采样塌缩（已修，demo 期发现）**：高新闻密度股"远离事件 ±L 天"有效日只剩 1 个；护栏 min_valid=200 已固化进 `config.yaml`。
7. **MAD 尺度低估重尾波动（已修）**：改 winsorized RMS（3×MAD 截尾），SAR std 1.35→1.18。
8. **行业层 ±L 日级排除不可行（已调整）**：新闻天天有，按日期排除清空日历；block placebo 改全日历（零假设含日常新闻流，θ 偏保守），已写入报告已知限制。
9. **行业层 FPR 初版是恒等式（已修）**：sup 穿越率对分位数阈值恒等于 α；改为合格区间误报率口径（1.5–2.6%）。
10. **端点定义对 α 敏感（如实报告）**：α 0.05→0.01 时双检出区间端点 82.8% 变化；评估应以区间级指标（range-based F1）为主、端点 MAE 为辅。
11. **外网需显式代理（已解决）**：`127.0.0.1:7897` 显式传入有效；系统代理探测不可靠。

---

# 下一步

1. **Stage 2 资产缺口补齐**：按 `docs/causal_lag_structure.md` 构造 (A,T) 依赖图训练代码（proposal §3.2）；
2. Phase 3 baselines（WorkPipeline 3.1–3.6）。
