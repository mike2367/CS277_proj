# Stage 2 & Stage 3 统一基准与滞后依赖图实验报告（S&P 500 + SEC 8-K + 财经新闻）

## 1. 统一防泄露实验协议
- **股票池与跨度**：95 只 S&P 500 股票，2016–2023（Train: 2016–2020 `n=119,605`；Val: 2021 `n=23,940`；未触碰 OOS Test: 2022–2023 `n=46,645`）。
- **零前视约束**：决策时刻为交易日 `t` 09:30 ET；所有价格/收益/SAR 特征严格截止 `t-1` 收盘；所有 SEC 8-K 与财经新闻特征严格经 UTC→ET 锚定早于 `t` 09:30 ET；Placebo 阈值与滞后依赖图 $G=(V,A,T)$ 仅在 2016–2020 训练集拟合。
- **4 头预测目标**：基于修复版 Inclusive（`Day 0..9`）+ 双阈值滞回校准区间，联合评估 Occurrence（AP/AUROC/Brier）、Range-based F1 / IoU（Tatbul 2018）、3 分类方向 Macro-F1 / 条件方向 AUROC、Joint `(T_on, R)` NLL、右删失 Duration NLL 与 Intensity CRPS。

## 2. 主实验：全量 OOS 面板（2022–2023，n=46645，阳性率=5.28%）
| arm | ap | auroc | brier | range_f1 | mean_iou | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Global Prior | 0.0528 | 0.5000 | 0.0501 | 0.0742 | 0.5962 | 0.0182 | 0.5000 | 2.4190 | 1.4043 | 0.4695 |
| Isolation Forest (Price) | 0.0617 | 0.5345 | — | — | — | — | — | — | — | — |
| Price-Only (HGB) | 0.0722 | 0.5860 | 0.0500 | 0.0930 | 0.5860 | 0.3229 | 0.5897 | 2.4013 | 1.4099 | 0.4616 |
| Event-Only 8-K (HGB) | 0.1076 | 0.6109 | 0.0489 | 0.1211 | 0.6468 | 0.3773 | 0.4979 | 2.3399 | 1.4066 | 0.4537 |
| Local: Price+8K (Linear) | 0.1279 | 0.6487 | 0.0486 | 0.1420 | 0.6340 | 0.3836 | 0.6116 | 2.3117 | 1.4130 | 0.4507 |
| Local: Price+8K (RF 4-Head) | 0.1297 | 0.6478 | 0.0486 | 0.1300 | 0.6334 | 0.3774 | 0.5744 | 2.3284 | 1.4128 | 0.4486 |
| Local: Price+8K (Torch MLP) | 0.1297 | 0.6433 | 0.0485 | 0.1410 | 0.6319 | 0.3741 | 0.6035 | 2.3308 | 1.4328 | 0.4507 |
| Local: Price+8K (HGB) | 0.1249 | 0.6494 | 0.0487 | 0.1340 | 0.6323 | 0.3811 | 0.5854 | 2.3313 | 1.4097 | 0.4498 |
| Ours: +Lag-Aligned Graph (HGB) | 0.1277 | 0.6527 | 0.0485 | 0.1351 | 0.6068 | 0.3821 | 0.5877 | 2.3413 | 1.4098 | 0.4496 |
| Ours: +Lag-Aligned Graph (RF) | 0.1297 | 0.6458 | 0.0486 | 0.1341 | 0.6232 | 0.3802 | 0.5723 | 2.3254 | 1.4105 | 0.4475 |
| Ours: +Lag-Aligned Graph (MLP) | 0.1297 | 0.6433 | 0.0484 | 0.1446 | 0.6430 | 0.3781 | 0.6117 | 2.3357 | 1.4289 | 0.4478 |
| Ablation: +Static Graph (no T) | 0.1258 | 0.6498 | 0.0486 | 0.1382 | 0.6146 | 0.3801 | 0.5817 | 2.3442 | 1.4034 | 0.4489 |
| Ablation: +Rewired Graph | 0.1236 | 0.6538 | 0.0487 | 0.1375 | 0.6247 | 0.3781 | 0.5864 | 2.3358 | 1.4083 | 0.4500 |
| Ablation: +Global Pooling | 0.1393 | 0.6720 | 0.0482 | 0.1468 | 0.6421 | 0.3819 | 0.5963 | 2.3298 | 1.4016 | 0.4472 |

## 3. 核心切片 A：实质性 SEC 8-K 事件日（OOS n=1911，阳性率=16.54%）
| arm | ap | auroc | brier | range_f1 | mean_iou | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Price-Only (HGB) | 0.2282 | 0.6272 | 0.1451 | 0.2388 | 0.5763 | 0.3810 | 0.5245 | 1.6817 | 1.8413 | 0.7871 |
| Event-Only 8-K (HGB) | 0.2705 | 0.7166 | 0.1270 | 0.2860 | 0.6502 | 0.4041 | 0.5266 | 1.3223 | 1.7137 | 0.7568 |
| Local: Price+8K (HGB) | 0.3350 | 0.7333 | 0.1248 | 0.3183 | 0.6606 | 0.4287 | 0.5330 | 1.3444 | 1.7288 | 0.7427 |
| Ours: +Lag-Aligned Graph (HGB) | 0.3384 | 0.7386 | 0.1242 | 0.3240 | 0.6225 | 0.4200 | 0.5442 | 1.3595 | 1.7336 | 0.7476 |
| Ablation: +Static Graph (no T) | 0.3337 | 0.7349 | 0.1248 | 0.3247 | 0.6383 | 0.4097 | 0.4967 | 1.3695 | 1.7169 | 0.7445 |
| Ablation: +Rewired Graph | 0.3265 | 0.7264 | 0.1261 | 0.3278 | 0.6408 | 0.4099 | 0.5271 | 1.3510 | 1.7301 | 0.7456 |
| Ablation: +Global Pooling | 0.3767 | 0.7478 | 0.1224 | 0.3486 | 0.6496 | 0.4186 | 0.5411 | 1.3587 | 1.7280 | 0.7322 |

## 4. 核心切片 B：纯跨股溢出子集（No-Own-Event Spillover，OOS n=18377，阳性率=5.25%）
> 目标股在 `[t-3, t]` 自身无任何 SEC 8-K 实质事件，但其在依赖图上的邻居在 `[t-3, t]` 爆发实质 8-K 事件。
| arm | ap | auroc | brier | range_f1 | mean_iou | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Price-Only (HGB) | 0.0678 | 0.5652 | 0.0498 | 0.0856 | 0.5975 | 0.3261 | 0.5905 | 2.5978 | 1.2517 | 0.4334 |
| Event-Only 8-K (HGB) | 0.0764 | 0.5892 | 0.0493 | 0.1247 | 0.6602 | 0.3719 | 0.5317 | 2.5437 | 1.2782 | 0.4281 |
| Local: Price+8K (HGB) | 0.0926 | 0.6288 | 0.0491 | 0.1260 | 0.6645 | 0.3636 | 0.5801 | 2.5504 | 1.2737 | 0.4261 |
| Ours: +Lag-Aligned Graph (HGB) | 0.0944 | 0.6341 | 0.0491 | 0.1299 | 0.6352 | 0.3680 | 0.5805 | 2.5621 | 1.2779 | 0.4277 |
| Ablation: +Static Graph (no T) | 0.0933 | 0.6290 | 0.0492 | 0.1246 | 0.6454 | 0.3563 | 0.5835 | 2.5558 | 1.2768 | 0.4267 |
| Ablation: +Rewired Graph | 0.0909 | 0.6356 | 0.0491 | 0.1209 | 0.6453 | 0.3658 | 0.5777 | 2.5538 | 1.2774 | 0.4270 |
| Ablation: +Global Pooling | 0.0993 | 0.6489 | 0.0488 | 0.1343 | 0.6536 | 0.3706 | 0.5878 | 2.5392 | 1.2725 | 0.4251 |

### 20 日块状 Bootstrap 显著性检验（Ours Lag-Aligned Graph vs 对照组）
| cohort | comparison | metric | diff | ci_lo | ci_hi | p_val |
| --- | --- | --- | --- | --- | --- | --- |
| Full OOS (2022–2023) | Ours vs Price-Only (HGB) | ap | 0.0555 | 0.0408 | 0.0713 | 0.0000 |
| Full OOS (2022–2023) | Ours vs Price-Only (HGB) | auroc | 0.0667 | 0.0468 | 0.0864 | 0.0000 |
| Full OOS (2022–2023) | Ours vs Price-Only (HGB) | brier | -0.0015 | -0.0020 | -0.0011 | 0.0000 |
| Full OOS (2022–2023) | Ours vs Local: Price+8K (HGB) | ap | 0.0028 | -0.0031 | 0.0083 | 0.3360 |
| Full OOS (2022–2023) | Ours vs Local: Price+8K (HGB) | auroc | 0.0033 | -0.0042 | 0.0099 | 0.4640 |
| Full OOS (2022–2023) | Ours vs Local: Price+8K (HGB) | brier | -0.0002 | -0.0004 | 0.0001 | 0.1640 |
| Full OOS (2022–2023) | Ours vs Ablation: +Rewired Graph | ap | 0.0041 | -0.0010 | 0.0096 | 0.1040 |
| Full OOS (2022–2023) | Ours vs Ablation: +Rewired Graph | auroc | -0.0011 | -0.0109 | 0.0089 | 0.8400 |
| Full OOS (2022–2023) | Ours vs Ablation: +Rewired Graph | brier | -0.0002 | -0.0003 | 0.0000 | 0.0680 |
| Full OOS (2022–2023) | Ours vs Ablation: +Global Pooling | ap | -0.0116 | -0.0192 | -0.0035 | 0.0120 |
| Full OOS (2022–2023) | Ours vs Ablation: +Global Pooling | auroc | -0.0193 | -0.0325 | -0.0049 | 0.0040 |
| Full OOS (2022–2023) | Ours vs Ablation: +Global Pooling | brier | 0.0003 | 0.0001 | 0.0005 | 0.0040 |
| No-Own-Event Spillover | Ours vs Price-Only (HGB) | ap | 0.0267 | 0.0139 | 0.0425 | 0.0000 |
| No-Own-Event Spillover | Ours vs Price-Only (HGB) | auroc | 0.0689 | 0.0429 | 0.0950 | 0.0000 |
| No-Own-Event Spillover | Ours vs Price-Only (HGB) | brier | -0.0007 | -0.0012 | -0.0001 | 0.0040 |
| No-Own-Event Spillover | Ours vs Local: Price+8K (HGB) | ap | 0.0018 | -0.0048 | 0.0098 | 0.5960 |
| No-Own-Event Spillover | Ours vs Local: Price+8K (HGB) | auroc | 0.0053 | -0.0055 | 0.0135 | 0.3120 |
| No-Own-Event Spillover | Ours vs Local: Price+8K (HGB) | brier | -0.0000 | -0.0003 | 0.0003 | 0.9160 |
| No-Own-Event Spillover | Ours vs Ablation: +Rewired Graph | ap | 0.0036 | -0.0017 | 0.0110 | 0.2520 |
| No-Own-Event Spillover | Ours vs Ablation: +Rewired Graph | auroc | -0.0015 | -0.0148 | 0.0109 | 0.7920 |
| No-Own-Event Spillover | Ours vs Ablation: +Rewired Graph | brier | -0.0000 | -0.0003 | 0.0002 | 0.7880 |
| No-Own-Event Spillover | Ours vs Ablation: +Global Pooling | ap | -0.0048 | -0.0183 | 0.0054 | 0.3560 |
| No-Own-Event Spillover | Ours vs Ablation: +Global Pooling | auroc | -0.0148 | -0.0308 | 0.0033 | 0.1600 |
| No-Own-Event Spillover | Ours vs Ablation: +Global Pooling | brier | 0.0003 | -0.0000 | 0.0006 | 0.0760 |

## 5. 事件级波及集合预测（Affected Set $\mathcal{E}_i$，OOS 多股异动日）
| arm | n_events | set_micro_precision | set_micro_recall | set_micro_f1 | set_macro_f1 |
| --- | --- | --- | --- | --- | --- |
| Price-Only (HGB) | 472 | 0.0776 | 0.3467 | 0.1268 | 0.1196 |
| Local: Price+8K (HGB) | 472 | 0.1650 | 0.1942 | 0.1784 | 0.1546 |
| Ours: +Lag-Aligned Graph (HGB) | 472 | 0.2004 | 0.1578 | 0.1766 | 0.1487 |
| Ablation: +Rewired Graph | 472 | 0.1629 | 0.1966 | 0.1782 | 0.1558 |
| Ablation: +Global Pooling | 472 | 0.1624 | 0.2208 | 0.1871 | 0.1638 |

## 6. 冷启动股票零样本迁移（80 股训练 → 15 只未见股票 OOS 测试，n=7365）
| arm | ap | auroc | brier | range_f1 | mean_iou | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Price-Only (Cold 15) | 0.0546 | 0.5268 | 0.0465 | 0.0670 | 0.5520 | 0.3161 | 0.6491 | 2.2715 | 1.5381 | 0.3818 |
| Local: Price+8K (Cold 15) | 0.1266 | 0.6295 | 0.0448 | 0.1416 | 0.6074 | 0.3812 | 0.6258 | 2.1769 | 1.5388 | 0.3836 |
| Ours: +Lag-Aligned Graph (Cold 15) | 0.1230 | 0.6435 | 0.0447 | 0.1292 | 0.5955 | 0.3795 | 0.6078 | 2.1902 | 1.5292 | 0.3769 |
| Ablation: +Rewired Graph (Cold 15) | 0.1257 | 0.6391 | 0.0447 | 0.1529 | 0.6231 | 0.3867 | 0.6061 | 2.1866 | 1.5288 | 0.3760 |
| Ablation: +Global Pooling (Cold 15) | 0.1414 | 0.6653 | 0.0443 | 0.1474 | 0.6356 | 0.3906 | 0.6364 | 2.1771 | 1.5230 | 0.3797 |

## 7. 财经新闻 + VADER 情绪增量检验（2021–2022H1 训练 → 2022Q4–2023 OOS 测试，n=28785）
| arm | ap | auroc | brier | range_f1 | mean_iou | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Price-Only (News Era) | 0.0467 | 0.5228 | 0.0437 | 0.0476 | 0.5695 | 0.3392 | 0.6088 | 2.4901 | 1.4848 | 0.4720 |
| Price + 8K (News Era) | 0.0836 | 0.6038 | 0.0425 | 0.0955 | 0.6295 | 0.3616 | 0.6065 | 2.4036 | 1.4829 | 0.4635 |
| Price + 8K + News/Sentiment | 0.0781 | 0.5979 | 0.0428 | 0.0767 | 0.6144 | 0.3538 | 0.6158 | 2.3957 | 1.4778 | 0.4669 |
| Price + 8K + News + Graph (Ours) | 0.0815 | 0.6047 | 0.0425 | 0.0989 | 0.6163 | 0.3531 | 0.6027 | 2.4085 | 1.4691 | 0.4694 |

## 8. 生成图表
- `docs/figures/fig_stage1_lift.png`：SEC 8-K + S&P 500 新闻分层 Lift 与大盘股新闻稀释效应图
- `docs/figures/fig_stage3_lag_graph.png`：学习得到的有向事件→异常滞后依赖图 $G=(V, A, T)$ 与滞后分布
- `docs/figures/fig_stage3_ablation.png`：全量 OOS 与 No-Own-Event Spillover 切片特征/图消融对比
