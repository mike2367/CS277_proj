# Journal-Grade Comprehensive Benchmark Report (KDD / ICAIF / IEEE TKDE Standard)

## 1. Main OOS Benchmark (2022–2023, n=46,645, 95 S&P 500 Stocks, Official SEC 8-K + SEC SIC Taxonomy)
> Stochastic neural models (`DeepHit`, `LagHurdleNet`) averaged over 3 random seeds `(277, 278, 279)`: DeepHit AP std = `0.0008`, LagHurdleNet AP std = `0.0006`.
| model | ap | auroc | brier | ece | c_index | ibs | range_f1 | dir_macro_f1 | dir_cond_auroc | conditional_joint_nll | censored_duration_nll | intensity_crps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUSUM (SAR Changepoint) | 0.0627 | 0.5370 | — | — | — | — | — | — | — | — | — | — |
| Lee-Mykland (2008) Jump | 0.0573 | 0.5129 | — | — | — | — | — | — | — | — | — | — |
| EWMA-GARCH Volatility | 0.0546 | 0.4935 | — | — | — | — | — | — | — | — | — | — |
| Global Prior | 0.0528 | 0.5000 | 0.0501 | 0.0111 | 0.5000 | 0.0421 | 0.0742 | 0.0182 | 0.5000 | 2.4190 | 1.4043 | 0.4695 |
| Isolation Forest (Price) | 0.0617 | 0.5345 | — | — | — | — | — | — | — | — | — | — |
| Competing-Risks Cox (Local) | 0.1295 | 0.6520 | 0.0489 | 0.0214 | 0.6487 | 0.0406 | 0.1257 | 0.3813 | 0.6136 | 2.3132 | 1.4043 | 0.4695 |
| DeepHit (Local, No Graph) | 0.1303 | 0.6496 | 0.0488 | 0.0204 | 0.6468 | 0.0408 | 0.1385 | 0.3818 | 0.6039 | 2.3233 | 1.2400 | 0.4522 |
| Local (Price+8K) [HGB] | 0.1249 | 0.6494 | 0.0489 | 0.0201 | 0.6471 | 0.0409 | 0.1340 | 0.3811 | 0.5854 | 2.3313 | 1.4097 | 0.4498 |
| 2-Scale: Mkt + SIC Industry [HGB] | 0.1379 | 0.6717 | 0.0484 | 0.0135 | 0.6730 | 0.0405 | 0.1473 | 0.3832 | 0.5981 | 2.3321 | 1.4007 | 0.4466 |
| 3-Scale Control: Mkt+SIC+Rewired [HGB] | 0.1390 | 0.6737 | 0.0484 | 0.0137 | 0.6741 | 0.0405 | 0.1454 | 0.3846 | 0.6002 | 2.3369 | 1.4028 | 0.4466 |
| 3-Scale LagHurdle-HGB (Mkt+SIC+LagPeer) | 0.1400 | 0.6716 | 0.0483 | 0.0140 | 0.6724 | 0.0405 | 0.1448 | 0.3812 | 0.5877 | 2.3413 | 1.4028 | 0.4474 |
| LagHurdleNet (3-Scale Gated) | 0.1299 | 0.6602 | 0.0486 | 0.0111 | 0.6618 | 0.0407 | 0.1481 | 0.3817 | 0.6069 | 2.3524 | 1.2713 | 0.4501 |
| LagHurdle-Hybrid (Ours, 3-Scale) | 0.1410 | 0.6731 | 0.0483 | 0.0126 | 0.6753 | 0.0404 | 0.1556 | 0.3841 | 0.6133 | 2.3129 | 1.2612 | 0.4436 |

## 2. Economic Risk-Warning Utility (Tail-Loss Capture @ Fixed Pre-Open Alert Budgets)
| model | recall_at_5pct | lift_at_5pct | tail_capture_at_5pct | recall_at_10pct | tail_capture_at_10pct | tail_capture_at_20pct |
| --- | --- | --- | --- | --- | --- | --- |
| CUSUM (SAR Changepoint) | 0.0711 | 1.4218 | 0.0601 | 0.1353 | 0.1203 | 0.2368 |
| Lee-Mykland (2008) Jump | 0.0646 | 1.2918 | 0.0596 | 0.1149 | 0.1112 | 0.2235 |
| EWMA-GARCH Volatility | 0.0634 | 1.2674 | 0.0871 | 0.1060 | 0.1419 | 0.2780 |
| Global Prior | 0.0532 | 1.0643 | 0.0503 | 0.1304 | 0.1262 | 0.2889 |
| Isolation Forest (Price) | 0.0613 | 1.2268 | 0.0592 | 0.1267 | 0.1303 | 0.2702 |
| Competing-Risks Cox (Local) | 0.1771 | 3.5422 | 0.1746 | 0.2717 | 0.2729 | 0.4097 |
| DeepHit (Local, No Graph) | 0.1787 | 3.5747 | 0.1749 | 0.2697 | 0.2659 | 0.4002 |
| Local (Price+8K) [HGB] | 0.1682 | 3.3635 | 0.1666 | 0.2571 | 0.2499 | 0.3990 |
| 2-Scale: Mkt + SIC Industry [HGB] | 0.1787 | 3.5747 | 0.1760 | 0.2790 | 0.2755 | 0.4226 |
| 3-Scale Control: Mkt+SIC+Rewired [HGB] | 0.1795 | 3.5910 | 0.1765 | 0.2766 | 0.2702 | 0.4289 |
| 3-Scale LagHurdle-HGB (Mkt+SIC+LagPeer) | 0.1779 | 3.5585 | 0.1734 | 0.2782 | 0.2738 | 0.4338 |
| LagHurdleNet (3-Scale Gated) | 0.1798 | 3.5964 | 0.1793 | 0.2740 | 0.2717 | 0.4138 |
| LagHurdle-Hybrid (Ours, 3-Scale) | 0.1864 | 3.7291 | 0.1859 | 0.2799 | 0.2743 | 0.4322 |

## 3. 20-Day Chronological Block Bootstrap Significance (LagHurdle-Hybrid vs Baselines)
| comparison | metric | diff | ci_lo | ci_hi | p_val |
| --- | --- | --- | --- | --- | --- |
| LagHurdle-Hybrid vs EWMA-GARCH Volatility | ap | 0.0864 | 0.0645 | 0.1064 | 0.0000 |
| LagHurdle-Hybrid vs EWMA-GARCH Volatility | auroc | 0.1796 | 0.1399 | 0.2096 | 0.0000 |
| LagHurdle-Hybrid vs Competing-Risks Cox (Local) | ap | 0.0115 | -0.0017 | 0.0243 | 0.1100 |
| LagHurdle-Hybrid vs Competing-Risks Cox (Local) | auroc | 0.0211 | -0.0002 | 0.0372 | 0.0550 |
| LagHurdle-Hybrid vs DeepHit (Local, No Graph) | ap | 0.0091 | -0.0022 | 0.0197 | 0.1250 |
| LagHurdle-Hybrid vs DeepHit (Local, No Graph) | auroc | 0.0205 | 0.0028 | 0.0334 | 0.0150 |
| LagHurdle-Hybrid vs Local (Price+8K) [HGB] | ap | 0.0161 | 0.0066 | 0.0257 | 0.0050 |
| LagHurdle-Hybrid vs Local (Price+8K) [HGB] | auroc | 0.0236 | 0.0063 | 0.0371 | 0.0050 |
| LagHurdle-Hybrid vs 3-Scale Control: Mkt+SIC+Rewired [HGB] | ap | 0.0020 | -0.0023 | 0.0060 | 0.3500 |
| LagHurdle-Hybrid vs 3-Scale Control: Mkt+SIC+Rewired [HGB] | auroc | -0.0007 | -0.0075 | 0.0049 | 0.8250 |

## 4. Market-Regime Robustness Across 2021 (Bull) / 2022 (Rate-Hike Bear) / 2023 (AI & Banking Turmoil)
| model | year | ap | auroc |
| --- | --- | --- | --- |
| EWMA-GARCH | 2021 | 0.0207 | 0.4425 |
| EWMA-GARCH | 2022 | 0.0564 | 0.4546 |
| EWMA-GARCH | 2023 | 0.0523 | 0.5040 |
| DeepHit (Local) | 2021 | 0.0880 | 0.6773 |
| DeepHit (Local) | 2022 | 0.1292 | 0.6308 |
| DeepHit (Local) | 2023 | 0.1347 | 0.6588 |
| LagHurdleNet (3-Scale) | 2021 | 0.0913 | 0.6983 |
| LagHurdleNet (3-Scale) | 2022 | 0.1351 | 0.6630 |
| LagHurdleNet (3-Scale) | 2023 | 0.1347 | 0.6506 |
| LagHurdle-Hybrid (Ours) | 2021 | 0.0918 | 0.7032 |
| LagHurdle-Hybrid (Ours) | 2022 | 0.1362 | 0.6662 |
| LagHurdle-Hybrid (Ours) | 2023 | 0.1472 | 0.6600 |

## 5. Adaptive Multi-Scale Gate Weights Learned by `LagHurdleNet` (OOS)
| regime | gate_self | gate_mkt | gate_sic_ind | gate_lag_peer |
| --- | --- | --- | --- | --- |
| Own Material SEC 8-K | 0.1488 | 0.3556 | 0.2400 | 0.2556 |
| No-Own-Event Peer Spillover | 0.1907 | 0.4102 | 0.1884 | 0.2108 |
| Quiet Day | 0.2107 | 0.4181 | 0.1725 | 0.1988 |

## 6. Event-Driven Directional Strategy Backtest (Top-5% Alerts, 10 bps Round-Trip Transaction Cost)
| model | iv_net_bps | iv_hit_rate | iv_sharpe | fixed1d_net_bps | fixed10d_net_bps |
| --- | --- | --- | --- | --- | --- |
| Competing-Risks Cox (Local) | 8.3707 | 0.4884 | -0.2722 | 0.5606 | 19.9775 |
| LagHurdleNet (3-Scale Gated) | -8.0157 | 0.4919 | -0.2204 | -5.8155 | -6.6861 |
| LagHurdle-Hybrid (Ours, 3-Scale) | -5.5784 | 0.4979 | -0.4620 | -14.6814 | -10.5000 |

## 7. Generated Publication Figures
- `docs/figures/paper_fig2_multiscale_gates.png`
- `docs/figures/paper_fig3_calibration_survival.png`
- `docs/figures/paper_fig4_economic_utility.png`
