# Stage 3 补充实验：分层依赖图（Market Virtual Node + 残差滞后邻域图）

## 1. 设计动机
此前实验发现全市场截面池化（Global Market Node，捕捉财报季与宏观系统性风险广度）与局部稀疏滞后图（捕捉特定行业/同行滞后传播）承载的是**正交的两层信号**。本实验将两者解耦为分层图输入：`[X_price, X_8k, G_global, G_ours - G_global]`，并设立严格同等维度的 `Market + Static Peer` 与 `Market + Rewired Peer` 对照。

## 2. 全量 OOS 面板（2022–2023，n=46,645）
| arm | ap | auroc | brier | range_f1 | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local (Price+8K) [HGB] | 0.1249 | 0.6494 | 0.0487 | 0.1340 | 0.3811 | 0.5854 | 2.3313 | 1.4097 | 0.4498 |
| Sparse Lag-Peer [HGB] | 0.1277 | 0.6527 | 0.0485 | 0.1351 | 0.3821 | 0.5877 | 2.3413 | 1.4098 | 0.4496 |
| Global Market Node [HGB] | 0.1393 | 0.6720 | 0.0482 | 0.1468 | 0.3819 | 0.5963 | 2.3298 | 1.4016 | 0.4472 |
| Hier: Mkt+StaticPeer [HGB] | 0.1369 | 0.6712 | 0.0482 | 0.1480 | 0.3826 | 0.5847 | 2.3368 | 1.3990 | 0.4474 |
| Hier: Mkt+RewiredPeer [HGB] | 0.1379 | 0.6725 | 0.0482 | 0.1458 | 0.3867 | 0.6002 | 2.3320 | 1.4024 | 0.4484 |
| Ours: Hier Mkt+LagPeer [HGB] | 0.1396 | 0.6717 | 0.0481 | 0.1452 | 0.3785 | 0.5841 | 2.3377 | 1.4079 | 0.4495 |
| Global Market Node [RF] | 0.1399 | 0.6651 | 0.0482 | 0.1465 | 0.3848 | 0.5969 | 2.3153 | 1.4005 | 0.4476 |
| Hier: Mkt+RewiredPeer [RF] | 0.1392 | 0.6633 | 0.0482 | 0.1496 | 0.3876 | 0.5956 | 2.3179 | 1.4025 | 0.4483 |
| Ours: Hier Mkt+LagPeer [RF] | 0.1402 | 0.6648 | 0.0482 | 0.1529 | 0.3828 | 0.5861 | 2.3218 | 1.4044 | 0.4482 |
| Global Market Node [MLP] | 0.1406 | 0.6643 | 0.0481 | 0.1520 | 0.3857 | 0.6231 | 2.3102 | 1.4208 | 0.4451 |
| Ours: Hier Mkt+LagPeer [MLP] | 0.1378 | 0.6615 | 0.0482 | 0.1497 | 0.3855 | 0.6060 | 2.3773 | 1.4213 | 0.4506 |

## 3. 实质 SEC 8-K 事件日（OOS n=1,911）
| arm | ap | auroc | brier | range_f1 | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local (Price+8K) [HGB] | 0.3350 | 0.7333 | 0.1248 | 0.3183 | 0.4287 | 0.5330 | 1.3444 | 1.7288 | 0.7427 |
| Sparse Lag-Peer [HGB] | 0.3384 | 0.7386 | 0.1242 | 0.3240 | 0.4200 | 0.5442 | 1.3595 | 1.7336 | 0.7476 |
| Global Market Node [HGB] | 0.3767 | 0.7478 | 0.1224 | 0.3486 | 0.4186 | 0.5411 | 1.3587 | 1.7280 | 0.7322 |
| Hier: Mkt+StaticPeer [HGB] | 0.3563 | 0.7448 | 0.1232 | 0.3386 | 0.4098 | 0.5231 | 1.3712 | 1.7253 | 0.7308 |
| Hier: Mkt+RewiredPeer [HGB] | 0.3639 | 0.7468 | 0.1227 | 0.3506 | 0.4252 | 0.5254 | 1.3559 | 1.7360 | 0.7384 |
| Ours: Hier Mkt+LagPeer [HGB] | 0.3792 | 0.7493 | 0.1220 | 0.3351 | 0.4235 | 0.5380 | 1.3722 | 1.7466 | 0.7454 |

## 4. 纯跨股溢出子集（No-Own-Event Spillover，OOS n=18,377）
| arm | ap | auroc | brier | range_f1 | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local (Price+8K) [HGB] | 0.0926 | 0.6288 | 0.0491 | 0.1260 | 0.3636 | 0.5801 | 2.5504 | 1.2737 | 0.4261 |
| Sparse Lag-Peer [HGB] | 0.0944 | 0.6341 | 0.0491 | 0.1299 | 0.3680 | 0.5805 | 2.5621 | 1.2779 | 0.4277 |
| Global Market Node [HGB] | 0.0993 | 0.6489 | 0.0488 | 0.1343 | 0.3706 | 0.5878 | 2.5392 | 1.2725 | 0.4251 |
| Hier: Mkt+StaticPeer [HGB] | 0.1010 | 0.6481 | 0.0488 | 0.1311 | 0.3607 | 0.5751 | 2.5488 | 1.2687 | 0.4271 |
| Hier: Mkt+RewiredPeer [HGB] | 0.0992 | 0.6503 | 0.0488 | 0.1334 | 0.3687 | 0.5918 | 2.5376 | 1.2714 | 0.4260 |
| Ours: Hier Mkt+LagPeer [HGB] | 0.1020 | 0.6486 | 0.0488 | 0.1315 | 0.3629 | 0.5707 | 2.5546 | 1.2749 | 0.4280 |

## 5. 冷启动零样本迁移（15 只未见股票，OOS n=7,365）
| arm | ap | auroc | brier | range_f1 | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local (Price+8K) [HGB] | 0.1266 | 0.6295 | 0.0448 | 0.1416 | 0.3812 | 0.6258 | 2.1769 | 1.5388 | 0.3836 |
| Sparse Lag-Peer [HGB] | 0.1230 | 0.6435 | 0.0447 | 0.1292 | 0.3795 | 0.6078 | 2.1902 | 1.5292 | 0.3769 |
| Global Market Node [HGB] | 0.1414 | 0.6653 | 0.0443 | 0.1474 | 0.3906 | 0.6364 | 2.1771 | 1.5230 | 0.3797 |
| Hier: Mkt+StaticPeer [HGB] | 0.1400 | 0.6674 | 0.0443 | 0.1404 | 0.3812 | 0.6322 | 2.1863 | 1.5093 | 0.3782 |
| Hier: Mkt+RewiredPeer [HGB] | 0.1388 | 0.6650 | 0.0444 | 0.1482 | 0.3813 | 0.6157 | 2.1815 | 1.5287 | 0.3763 |
| Ours: Hier Mkt+LagPeer [HGB] | 0.1355 | 0.6715 | 0.0443 | 0.1445 | 0.4009 | 0.6267 | 2.1939 | 1.5109 | 0.3793 |

## 6. 事件级波及集合预测（Affected Set $\mathcal{E}_i$，472 个多股异动日）
| arm | n_events | set_micro_precision | set_micro_recall | set_micro_f1 | set_macro_f1 |
| --- | --- | --- | --- | --- | --- |
| Local (Price+8K) [HGB] | 472 | 0.1650 | 0.1942 | 0.1784 | 0.1546 |
| Sparse Lag-Peer [HGB] | 472 | 0.2004 | 0.1578 | 0.1766 | 0.1487 |
| Global Market Node [HGB] | 472 | 0.1624 | 0.2208 | 0.1871 | 0.1638 |
| Hier: Mkt+StaticPeer [HGB] | 472 | 0.1492 | 0.2661 | 0.1912 | 0.1699 |
| Hier: Mkt+RewiredPeer [HGB] | 472 | 0.1612 | 0.2249 | 0.1878 | 0.1620 |
| Ours: Hier Mkt+LagPeer [HGB] | 472 | 0.1463 | 0.2690 | 0.1895 | 0.1675 |

## 7. 20 日块状 Bootstrap 显著性检验（Hier-Ours vs 对照组）
| cohort | comparison | metric | diff | ci_lo | ci_hi | p_val |
| --- | --- | --- | --- | --- | --- | --- |
| Full OOS | Hier-Ours vs Local (Price+8K) [HGB] | ap | 0.0147 | 0.0046 | 0.0243 | 0.0067 |
| Full OOS | Hier-Ours vs Local (Price+8K) [HGB] | auroc | 0.0222 | 0.0059 | 0.0354 | 0.0067 |
| Full OOS | Hier-Ours vs Local (Price+8K) [HGB] | brier | -0.0005 | -0.0009 | -0.0002 | 0.0067 |
| Full OOS | Hier-Ours vs Sparse Lag-Peer [HGB] | ap | 0.0119 | 0.0047 | 0.0185 | 0.0000 |
| Full OOS | Hier-Ours vs Sparse Lag-Peer [HGB] | auroc | 0.0189 | 0.0059 | 0.0305 | 0.0000 |
| Full OOS | Hier-Ours vs Sparse Lag-Peer [HGB] | brier | -0.0004 | -0.0006 | -0.0002 | 0.0000 |
| Full OOS | Hier-Ours vs Global Market Node [HGB] | ap | 0.0002 | -0.0036 | 0.0051 | 0.8867 |
| Full OOS | Hier-Ours vs Global Market Node [HGB] | auroc | -0.0004 | -0.0038 | 0.0025 | 0.7533 |
| Full OOS | Hier-Ours vs Global Market Node [HGB] | brier | -0.0000 | -0.0001 | 0.0001 | 0.4333 |
| Full OOS | Hier-Ours vs Hier: Mkt+RewiredPeer [HGB] | ap | 0.0016 | -0.0019 | 0.0064 | 0.3200 |
| Full OOS | Hier-Ours vs Hier: Mkt+RewiredPeer [HGB] | auroc | -0.0008 | -0.0044 | 0.0021 | 0.5533 |
| Full OOS | Hier-Ours vs Hier: Mkt+RewiredPeer [HGB] | brier | -0.0000 | -0.0002 | 0.0000 | 0.3667 |
| No-Own-Event Spillover | Hier-Ours vs Local (Price+8K) [HGB] | ap | 0.0093 | -0.0003 | 0.0261 | 0.0600 |
| No-Own-Event Spillover | Hier-Ours vs Local (Price+8K) [HGB] | auroc | 0.0197 | -0.0038 | 0.0368 | 0.0800 |
| No-Own-Event Spillover | Hier-Ours vs Local (Price+8K) [HGB] | brier | -0.0003 | -0.0006 | 0.0000 | 0.0667 |
| No-Own-Event Spillover | Hier-Ours vs Sparse Lag-Peer [HGB] | ap | 0.0076 | -0.0017 | 0.0226 | 0.1200 |
| No-Own-Event Spillover | Hier-Ours vs Sparse Lag-Peer [HGB] | auroc | 0.0144 | -0.0056 | 0.0294 | 0.1533 |
| No-Own-Event Spillover | Hier-Ours vs Sparse Lag-Peer [HGB] | brier | -0.0003 | -0.0006 | -0.0000 | 0.0267 |
| No-Own-Event Spillover | Hier-Ours vs Global Market Node [HGB] | ap | 0.0027 | -0.0030 | 0.0117 | 0.3533 |
| No-Own-Event Spillover | Hier-Ours vs Global Market Node [HGB] | auroc | -0.0003 | -0.0080 | 0.0060 | 0.8867 |
| No-Own-Event Spillover | Hier-Ours vs Global Market Node [HGB] | brier | -0.0000 | -0.0002 | 0.0001 | 0.6867 |
| No-Own-Event Spillover | Hier-Ours vs Hier: Mkt+RewiredPeer [HGB] | ap | 0.0028 | -0.0017 | 0.0135 | 0.2733 |
| No-Own-Event Spillover | Hier-Ours vs Hier: Mkt+RewiredPeer [HGB] | auroc | -0.0017 | -0.0076 | 0.0031 | 0.4533 |
| No-Own-Event Spillover | Hier-Ours vs Hier: Mkt+RewiredPeer [HGB] | brier | -0.0000 | -0.0002 | 0.0002 | 0.9067 |

## 8. 反事实删边案例分析（OOS 真实跨股溢出异常，仅遮蔽残差滞后邻域边 `G_ours - G_global`）
| ticker | date | top_peer | edge_w | lag | T_on | T_off | R | p_full | p_masked | delta_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TGT | 2022-02-23 | HD | 0.2619 | 1 | 5 | 10 | 1 | 0.4344 | 0.1646 | 26.9782 |
| APH | 2023-07-26 | MSFT | 0.1355 | 0 | 1 | 3 | 1 | 0.3534 | 0.1553 | 19.8118 |
| IPGP | 2023-07-31 | APH | 0.1571 | 3 | 2 | 10 | -1 | 0.2692 | 0.0991 | 17.0070 |
| KEY | 2023-04-19 | PRU | 0.1335 | 0 | 4 | 10 | -1 | 0.2578 | 0.1021 | 15.5721 |
| F | 2023-10-26 | GM | 0.1371 | 0 | 2 | 10 | -1 | 0.2053 | 0.0918 | 11.3518 |

## 9. 新增主图
- `docs/figures/fig_stage3_hierarchical_graph.png`：四大切片分层图消融对比 + 真实 OOS 反事实删边案例
