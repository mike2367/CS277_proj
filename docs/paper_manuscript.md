# LagHurdle: Placebo-Calibrated Anomaly-Interval and Cross-Stock Spillover Forecasting via Multi-Scale Lag-Aware Financial Graphs

> **Target Venues**: ACM KDD (Applied Data Science Track) / ACM ICAIF / CIKM / IEEE TKDE  
> **Reproducible Code & Artifacts**: `src/tasks/anomaly_interval/` (`zemi` branch)

---

## Abstract

Predicting market reactions to corporate disclosures and financial news is traditionally framed either as **fixed-horizon next-day stock movement classification**—which forces every news headline into a binary $t+1$ return label despite widespread right-censoring and multi-day absorption—or as **post-hoc time-series anomaly detection (TSAD)**, which identifies abnormal segments only after price trajectories unfold. We bridge financial event studies, competing-risks survival analysis, and multi-scale graph learning by formalizing **Ex-ante Event-Driven Anomaly-Interval and Spillover Forecasting**: at market open ($t$, 09:30 ET), given strictly pre-open corporate disclosures, market state, and cross-stock economic relations, predict whether a stock enters a statistically significant abnormal-return interval $[T_{\text{on}}, T_{\text{off}}] \subseteq \{1,\dots,H\}$, its competing-risks onset and direction $R \in \{+,-\}$, right-censored duration, peak intensity, and cross-stock affected set $\mathcal{E}_i$.

First, we diagnose a critical measurement pitfall in event-driven financial benchmarks: evaluating delayed post-announcement windows (`Day 1..H`) over noisy mega-cap news headlines with contaminated placebo pools collapses apparent event anomaly rates to the random baseline (`2.32% vs. 2.56%`, Lift `0.90x`). Correcting window alignment (`Day 0..H-1` inclusive of the first tradable session), enforcing train-only material-event placebo exclusion, and introducing dual-threshold hysteresis reveals a sharp, statistically significant materiality ladder on 95 S&P 500 stocks (2015–2023, 2,264 trading days): out-of-sample anomaly rates climb from **1.29%** on quiet zero-event days and **1.48%** on routine SEC Form 8-K Item 5.07 shareholder votes (built-in negative control) to **3.73%** on Tier-1 news (`p = 2.61e-10`), **6.73%** on SEC Item 7.01 RegFD (`p = 1.08e-6`), and **14.50%** (single-threshold, **11.2×** OOS quiet lift; **27.14%** under hysteresis, `p < 1e-12`) on SEC Form 8-K Item 2.02 earnings disclosures.

Second, we propose **LagHurdle**, combining (i) a **3-scale orthogonal economic graph decomposition** separating systematic market breadth (Market Virtual Node), official SEC SIC industry residual contagion, and a train-estimated directed Event-to-Anomaly lag graph $G=(V, A, T)$; and (ii) **LagHurdleNet**, a context-gated competing-risks discrete-time survival and interval hurdle network trained with exact competing-risks likelihood, right-censored duration survival likelihood, differentiable discrete CRPS intensity loss, and validation temperature scaling. On untouched 2022–2023 out-of-sample evaluation (`n = 46,645` stock-days), our calibrated `LagHurdle-Hybrid` outperforms classical econometric (`EWMA-GARCH`, `Lee-Mykland`), TSAD (`CUSUM`, `Isolation Forest`), survival (`Competing-Risks Cox`, `DeepHit`), and single-scale baselines across AP (**0.1410** vs. `0.0546–0.1303`), time-dependent C-index (**0.6753**), Integrated Brier Score (**0.0404**), Tatbul Range-F1 (**0.1556**), calibration (**ECE = 0.0126**), and pre-open risk-alert utility (**18.59%** of total extreme $|ICAR|$ tail loss captured at a 5% alert budget, **3.73×** lift). We further report strict topology controls (`Rewired`, `Static no-T`, `Global`), counterfactual edge-masking case studies uncovering real peer/supply-chain cascades (`HD→TGT`, `MSFT→APH→IPGP`, `GM→F`), and honest negative results documenting where systematic market breadth dominates sparse pairwise edges.

---

## 1. Introduction

### 1.1 Motivation and Positioning
Financial markets respond to corporate disclosures and macroeconomic shocks not as instantaneous point jumps on every news item, but through **sparse, statistically significant abnormal-return intervals** accompanied by **cross-stock spillover** along economic and supply-chain linkages. Classical empirical finance—spanning Event Studies (Ball & Brown, 1968), Post-Earnings Announcement Drift / PEAD (Bernard & Thomas, 1989), media-driven underreaction (Tetlock, 2007), and economic-link lead-lag contagion (Cohen & Frazzini, 2008)—establishes that price discovery unfolds across multi-day horizons while the vast majority of routine news induces no statistically distinguishable abnormal drift.

Yet existing machine-learning formulations suffer from a structural mismatch:
1. **Next-Day Stock Movement Prediction** (Ding et al., 2015; Xu & Cohen, 2018; Luo et al., 2023) forces every news day into a noisy binary $t+1$ up/down label, ignoring right-censoring (most news triggers no abnormal move), onset heterogeneity (reactions begin across Days 1–9), and interval duration.
2. **Time-Series Anomaly Detection (TSAD)** (Isolation Forest, CUSUM, LSTM-AD; Tatbul et al., 2018) operates *post-hoc* on already-realized price curves rather than forecasting anomaly windows *ex-ante* at event arrival.
3. **Financial Graph Neural Networks** (Feng et al., 2019; Sawhney et al., 2021) frequently evaluate sparse stock graphs without degree-preserving rewired controls or global cross-sectional pooling controls, leaving open whether gains stem from specific pairwise topology or market-wide volatility breadth.

We position this work explicitly at the intersection of **financial event studies / PEAD, ex-ante competing-risks survival analysis, and multi-scale financial graph learning**: *predicting statistically calibrated abnormal-return intervals and cross-stock spillover risk prior to market open*.

### 1.2 Summary of Contributions
1. **Principled Placebo-Calibrated Anomaly-Interval Labeling & Measurement Audit**: We formalize Huber-robust + Patell/Boehmer-standardized $ZCAR$ interval labeling with train-only material-event placebo calibration, dual-threshold hysteresis, and an unsigned volatility channel. We diagnose and resolve three empirical pitfalls (delayed window omission of Day-0 shocks, placebo pool contamination on high-news mega-caps, and `Z0` headline dilution) across 95 S&P 500 stocks (2015–2023) combining 14,518 official SEC Form 8-K filings and 82,351 financial news articles.
2. **3-Scale Orthogonal Economic Lag Graph & `LagHurdle` Architecture**: We generalize directed lag-aware dependency graphs $G=(V, A, T)$ from noisy news-to-news co-occurrence to **Event-to-Anomaly spillover** decomposed orthogonally across Market Virtual Node, official SEC SIC Industry residuals, and directed lag-aligned peer residuals, fused via sample-dependent context gates into a coupled competing-risks survival, right-censored duration, and CRPS intensity model.
3. **Rigorous Multi-Scale Evaluation, Economic Utility, and Honest Negative Results**: We benchmark against 12 econometric, TSAD, survival (`Cox`, `DeepHit`), tree, neural, and graph-control baselines using multi-seed runs, 20-day block bootstrap CIs, time-dependent C-index, IBS, ECE, Tatbul Range-F1, pre-open Tail-Loss Capture utility, cold-stock transfer, and counterfactual edge-masking case studies—while transparently quantifying both the strength of systematic market breadth and the limitations of raw headline sentiment without body-text surprise extraction.

---

## 2. Related Work

- **Financial Event Studies, PEAD, and Cross-Stock Spillover**: Ball & Brown (1968), Patell (1976), Boehmer et al. (1991) establish standardized abnormal return testing (`SAR`/`BMP`); Bernard & Thomas (1989) document post-earnings drift; Cohen & Frazzini (2008) prove delayed price reaction across customer–supplier links.
- **Event-Driven Financial NLP**: Ding et al. (2015), Xu & Cohen (2018, StockNet), Jacobs & Hoste (2022, SENTiVENT), Luo et al. (2023, CMIN), and Dong et al. (2024, FNSPID) align financial text with equity returns but focus on fixed-horizon classification rather than calibrated interval survival.
- **Time-Series Anomaly Detection & Range Evaluation**: Classical sequential detectors (Page CUSUM; Lee & Mykland, 2008 jump tests; Isolation Forest) detect realized anomalies post-hoc. Tatbul et al. (NeurIPS 2018) introduce range-based Precision/Recall/F1 for interval evaluation, which we adopt alongside interval IoU.
- **Competing-Risks Survival Analysis**: Discrete-time survival and DeepHit (Lee et al., AAAI 2018) model cause-specific hazards under right-censoring; we extend this paradigm to coupled onset-direction competing risks, right-censored duration, and peak intensity on financial panels.
- **Relational & Temporal Financial Graphs**: RSR (Feng et al., 2019), FAST (Sawhney et al., 2021), and FinDKG model inter-stock relations; we contribute orthogonal 3-scale decomposition (`Market`, `SIC Industry`, `Lag-Aligned Peer`) evaluated against matched `Rewired`, `Static`, and `Global` controls.

---

## 3. Problem Formulation and Label Construction

### 3.1 Strictly Causal Decision Timing
For stock $v \in \{1,\dots,N\}$ and trading day $t$, all predictions are formed at **09:30 AM ET** prior to market open. Every price, return, volatility, and realized `SAR` feature uses strictly prior closes $\le t-1$. Every corporate disclosure (SEC Form 8-K `acceptanceDateTime` UTC) and news article is anchored to the first trading session strictly after publication (`< 09:30 ET` $\to$ same trading day $t$; intraday/post-close/weekend $\to$ next trading day), guaranteeing zero look-ahead bias.

### 3.2 Huber–Patell–Boehmer Standardized Abnormal Returns
Over a rolling 120-trading-day estimation window ending at $t-4$ (3-day buffer gap), we fit a Huber IRLS ($c=1.345$) normal-return model:
$$\hat{r}_{v,\tau} = \alpha_v + \beta_v r^{\text{ex-self}}_{\text{mkt},\tau} + \gamma_v^\top z_{v,\tau}$$
where $z_{v,\tau}$ comprises weekday dummies, 20-day market volatility, and 20-day stock log-volume z-score. Forecast residuals $AR_{v,t} = r_{v,t} - \hat{r}_{v,t}$ are standardized via Patell leverage variance with 3-MAD winsorized RMS scale and Boehmer cross-sectional variance adjustment (`SAR`), yielding cumulative test statistics over horizon $H=10$:
$$ZCAR_{v,t}(k) = \frac{1}{\sqrt{k}} \sum_{j=0}^{k-1} SAR_{v,t+j}, \qquad k \in \{1,\dots,H\}$$
*(Inclusive of the first tradable announcement session $j=0$; we also evaluate delayed $j=1..H$ as a pure post-day-0 drift ablation.)*

### 3.3 Train-Only Material-Event Placebo Calibration & Hysteresis Intervals
**Proposition 1 (Finite-Sample FWER Control under Clean Placebo Calibration).** *Let $\mathcal{T}_{\text{quiet}}(v) \subset \mathcal{T}_{\text{train}}$ denote matured training days strictly outside $\pm L$ ($L=3$) trading days of any material corporate disclosure on stock $v$. Setting $\theta_v(\alpha) = \text{Quantile}_{1-\alpha}(\{Q_{v,\tau}\}_{\tau \in \mathcal{T}_{\text{quiet}}(v)})$ where $Q_{v,\tau} = \sup_{1\le k\le H}|ZCAR_{v,\tau}(k)|$, and selecting minimum run length $\ell_v \ge 2$ such that expected placebo false intervals per window $\le 0.05$, controls the per-stock null interval false-positive rate at $\le \alpha$ without future volatility leakage.*

To prevent strong single-day shocks (e.g., $+6\sigma$ on Day 0 decaying via $1/\sqrt{2}$ on Day 1) from being falsely discarded while stabilizing interval endpoints, we define **dual-threshold hysteresis intervals**: the first maximal contiguous run $[T_{\text{on}}, T_{\text{off}}]$ of length $\ge \ell_v$ where $|ZCAR| \ge \theta_{v,\text{low}}$ ($q=0.85$ training quantile) that reaches peak $\ge \theta_v(\alpha)$. Each positive interval ($\delta_{v,t}=1$) receives direction $R_{v,t} = \text{sign}(\sum_{j=T_{\text{on}}-1}^{T_{\text{off}}-1} AR_{v,t+j})$, duration $D = T_{\text{off}} - T_{\text{on}} + 1$ (right-censored if $T_{\text{off}}=H$), and peak intensity $v^{\text{peak}} = \max_{k \in [T_{\text{on}}, T_{\text{off}}]} |ZCAR_{v,t}(k)|$. We also track an unsigned volatility channel $ZCAR^{\text{vol}}_{v,t}(k) = \frac{1}{\sqrt{k}}\sum_{j=0}^{k-1}|SAR_{v,t+j}|$ to capture bidirectional whipsaw shocks.

---

## 4. Methodology: 3-Scale Orthogonal Lag Graph and `LagHurdle`

### 4.1 3-Scale Orthogonal Economic Graph Decomposition
To disentangle systematic macro breadth from industry contagion and asymmetric firm-to-firm lag cascades without variance inflation, we construct three row-normalized non-self graphs strictly on training data (`2016–2020`):
1. **Scale 1 — Market Virtual Node ($A^{\text{mkt}}$)**: Uniform average across all $N-1$ peers, capturing market-wide volatility regimes and earnings-season clustering.
2. **Scale 2 — Official SEC SIC Industry Graph ($A^{\text{ind}}$)**: Leave-self-out economic peer graph built from official SEC EDGAR 2-digit SIC Major Groups (falling back to 10 SEC SIC Divisions for singleton groups). Orthogonalized residual: $g^{\text{ind}}_{t,v} = \text{Agg}(A^{\text{ind}}) - g^{\text{mkt}}_{t,v}$.
3. **Scale 3 — Directed Event-to-Anomaly Lag Graph $G=(V, A^{\text{peer}}, T^{\text{peer}}, S^{\text{peer}})$**: For each ordered pair $(u \to v)$ and lag $\tau \in \{0,\dots,5\}$, we estimate empirical-Bayes shrunk excess abnormal response $m_{uv}(\tau) = \frac{n_{uv}}{n_{uv}+\lambda}\max(0, \mathbb{E}[|SAR_v(t+\tau)|\mid E_u(t)=1] - \mathbb{E}[|SAR_v|])$, select optimal lag $T_{uv}=\arg\max_\tau m_{uv}(\tau)$, blend with training return co-movement prior, and retain top-$k=8$ incoming sources. Features aggregate pre-open peer disclosures at $t-T_{uv}$ and strictly past peer shocks at $t-\max(1, T_{uv})$, orthogonalized as $g^{\text{peer}}_{t,v} = \text{Agg}_{\text{lag}}(A^{\text{peer}}, T^{\text{peer}}) - \text{Agg}(A^{\text{ind}})$.

### 4.2 `LagHurdleNet` and `LagHurdle-Hybrid`
Given scale inputs $[x^{\text{self}}, g^{\text{mkt}}, g^{\text{ind}}, g^{\text{peer}}]$, `LagHurdleNet` encodes each scale via LayerNorm–GELU residual MLPs into $h^{(m)} \in \mathbb{R}^{40}$ and fuses them via sample-dependent softmax gates $\boldsymbol{\alpha}_{t,v} = \text{Softmax}(W_g[h^{\text{self}}, h^{\text{mkt}}, h^{\text{ind}}, h^{\text{peer}}])$. Three coupled heads then output:
- **Competing-Risks Head**: 21-way Softmax over $\{\delta=0\} \cup \{(T_{\text{on}}=k, R=\pm)\}_{k=1}^{10}$, guaranteeing exact consistency $P(\delta=1) = \text{CIF}(H) = 1 - P(\delta=0)$.
- **Right-Censored Duration Head**: 11-bin discrete survival distribution conditioned on expected onset $\mathbb{E}[T_{\text{on}}]$, optimized with exact censored log-likelihood ($\log S(d_{\text{obs}})$ when $T_{\text{off}}=H$).
- **Intensity Head**: 20 quantile bins optimized with cross-entropy plus differentiable discrete CRPS.
- **Validation Temperature Calibration & Hybrid Fusion**: Post-hoc scalar temperature scaling on validation (`2021`) calibrates occurrence probabilities and CIF curves; `LagHurdle-Hybrid` combines calibrated `LagHurdleNet` (3-seed ensemble) with calibrated 3-scale `LagHurdle-HGB`.

---

## 5. Experimental Evaluation

### 5.1 Dataset and Split Protocol
We evaluate on a stratified **95-stock S&P 500 universe** spanning **2015-01-02 to 2023-12-29** (2,264 trading days; spanning all 10 official SEC SIC divisions and stratified evenly across low/mid/high news-density firms), paired with:
- **14,518 official SEC Form 8-K filings** (`data.sec.gov`, exact UTC `acceptanceDateTime` + SEC Item codes), and
- **82,351 deduplicated S&P 500 financial news headlines** (`sp500_news_290k_articles.csv`, intraday ET timestamps + VADER sentiment + 21-code taxonomy).

Chronological split (zero leakage): **Train 2016–2020** (`n = 119,605`, pos `6.39%`), **Validation 2021** (`n = 23,940`, pos `2.40%`), **Untouched OOS Test 2022–2023** (`n = 46,645`, pos `5.28%`).

### 5.2 Resolving the Event-vs-Placebo Anomaly Rate Pitfall (Stage 1)
Reproducing the legacy delayed (`Day 1..10`) protocol over unfiltered news yields `2.32%` vs. placebo `2.56%` (Lift `0.90x`), mirroring the initial `2.5% vs. 2.4%` paradox—and even official SEC Item 2.02 earnings drop to `1.86%` once Day-0 shocks are discarded. Under our fixed inclusive train-only protocol (OOS 2021–2023, `quiet_clean = 100%`; see [fig_stage1_lift.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/fig_stage1_lift.png)):

| Event Group (OOS 2021–2023) | $n$ | Single Rate | Lift (vs. Train / OOS Quiet) | Hysteresis Rate | Mod+Sev Tail | Median $|ICAR|$ | $p$-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| OOS Zero-Event Quiet Days ($\pm 3$d clean) | 29,892 | 1.29% | 0.51× / 1.00× | 2.75% | — | — | — |
| Train Clean Placebo Baseline (2016–2020) | — | 2.51% | 1.00× / 1.95× | 4.81% | — | — | — |
| News Tier-3 `Z0` Noise (Negative Control) | 5,830 | 2.13% | 0.85× / 1.65× | 4.17% | 0.84% | 7.43% | 6.16e-02 |
| News Tier-2 Corporate Events | 3,399 | 2.79% | 1.11× / 2.16× | 5.06% | 1.00% | 7.23% | 2.88e-01 |
| News Tier-1 Material Events | 6,569 | **3.73%** | **1.49× / 2.89×** | **6.93%** | 1.98% | 8.37% | `2.61e-10` |
| SEC 8-K Item 5.07 Routine Vote (Neg. Ctrl) | 271 | 1.48% | 0.59× / 1.15× | 2.95% | 0.74% | 9.85% | 2.77e-01 |
| SEC 8-K Item 7.01 RegFD | 327 | **6.73%** | **2.68× / 5.22×** | **11.62%** | 4.28% | 8.22% | `1.08e-06` |
| **SEC 8-K Item 2.02 Earnings** | 1,131 | **14.50%** | **5.78× / 11.24×** | **27.14%** | **10.08%** | **9.61%** | `<1e-12` |

Moreover, stratifying S&P 500 stocks by news volume exposes a **Mega-Cap News Dilution Effect**: Tier-1 news yields **4.96% (2.00× Lift; 9.49% hysteresis)** on low-news S&P 500 firms and **4.27% (1.73×)** on mid-news firms, but drops to **2.20% (0.85×)** on saturated mega-caps—explaining why small mega-cap prototypes understate news impact.

### 5.3 Main Out-of-Sample Benchmark & Economic Risk Utility (2022–2023)
Table 2 reports untouched 2022–2023 OOS results (neural models averaged over 3 seeds `{277, 278, 279}`, AP std $\le 0.0008$; full tables in [journal_benchmark_report.md](file:///home/zhuguanxu2/CS277_proj/docs/journal_benchmark_report.md)):

| Model | AP ↑ | AUROC ↑ | ECE ↓ | C-Index ↑ | IBS ↓ | Range-F1 ↑ | Dir AUC ↑ | Recall@5% ↑ | Tail Capture@5% ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global Prior | 0.0528 | 0.5000 | 0.0111 | 0.5000 | 0.0421 | 0.0742 | 0.5000 | 5.32% | 5.03% |
| EWMA-GARCH Volatility | 0.0546 | 0.4935 | — | — | — | — | — | 6.34% | 8.71% |
| Lee-Mykland (2008) Jump | 0.0573 | 0.5129 | — | — | — | — | — | 6.46% | 5.96% |
| Isolation Forest (Price) | 0.0617 | 0.5345 | — | — | — | — | — | 6.13% | 5.92% |
| CUSUM (SAR Changepoint) | 0.0627 | 0.5370 | — | — | — | — | — | 7.11% | 6.01% |
| Local (Price+8K) [HGB] | 0.1249 | 0.6494 | 0.0201 | 0.6471 | 0.0409 | 0.1340 | 0.5854 | 16.82% | 16.66% |
| Competing-Risks Cox (Local) | 0.1295 | 0.6520 | 0.0214 | 0.6487 | 0.0406 | 0.1257 | **0.6136** | 17.71% | 17.46% |
| DeepHit (Local, No Graph) | 0.1303 | 0.6496 | 0.0204 | 0.6468 | 0.0408 | 0.1385 | 0.6039 | 17.87% | 17.49% |
| 2-Scale: Mkt + SIC Ind [HGB] | 0.1379 | 0.6717 | 0.0135 | 0.6730 | 0.0405 | 0.1473 | 0.5981 | 17.87% | 17.60% |
| 3-Scale Ctrl: Mkt+SIC+Rewired | 0.1390 | **0.6737** | 0.0137 | 0.6741 | 0.0405 | 0.1454 | 0.6002 | 17.95% | 17.65% |
| 3-Scale LagHurdle-HGB | 0.1400 | 0.6716 | 0.0140 | 0.6724 | 0.0405 | 0.1448 | 0.5877 | 17.79% | 17.34% |
| LagHurdleNet (3-Scale Gated) | 0.1299 | 0.6602 | **0.0111** | 0.6618 | 0.0407 | 0.1481 | 0.6069 | 17.98% | 17.93% |
| **`LagHurdle-Hybrid` (Ours)** | **0.1410** | 0.6731 | 0.0126 | **0.6753** | **0.0404** | **0.1556** | 0.6133 | **18.64%** | **18.59%** |

**Key findings**:
1. **Substantial gains over all classical & local baselines**: `LagHurdle-Hybrid` improves AP by **+158%** over `EWMA-GARCH` ($\Delta\text{AP}=+0.0864, p<0.0001$), **+12.9%** over `Local-HGB` ($\Delta\text{AP}=+0.0161, p=0.005$; $\Delta\text{AUROC}=+0.0236, p=0.005$), and achieves statistically significant AUROC gains over `DeepHit-Local` ($\Delta\text{AUROC}=+0.0205, p=0.015$) while cutting ECE by **38%** (`0.0204 → 0.0126`) and lifting Range-F1 by **+12.4%** (`0.1385 → 0.1556`).
2. **Economic risk-warning utility**: Flagging only the top 5% pre-open risk stock-days captures **18.59%** of all realized extreme $|ICAR|$ tail loss (**3.73× lift**), more than doubling every econometric/TSAD baseline (see [paper_fig4_economic_utility.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/paper_fig4_economic_utility.png)).
3. **Regime robustness**: `LagHurdle-Hybrid` ranks #1 in AP across **every single year**—2021 low-vol bull (`0.0918`), 2022 rate-hike bear (`0.1362`), and 2023 AI & banking crisis (`0.1472`).
4. **Cohort slices & Cold-Stock transfer** ([stage3_hierarchical_graph_report.md](file:///home/zhuguanxu2/CS277_proj/docs/stage3_hierarchical_graph_report.md)): Hierarchical Market + Lag-Peer achieves the highest AP on Material 8-K days (`0.3792`), No-Own-Event Spillover (`0.1020`), and best AUROC (`0.6715`) & 3-class Direction F1 (`0.4009`) on 15 completely unseen cold-start stocks.

### 5.4 Interpretability: Adaptive Gates and Counterfactual Edge Masking
- **Context-adaptive multi-scale gates** ([paper_fig2_multiscale_gates.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/paper_fig2_multiscale_gates.png)): On Own-8K days, `LagHurdleNet` increases attention to `SIC Industry` (`24.0%`) and `Lag-Aligned Peer` (`25.6%`) to contextualize firm shocks against sector peers; on quiet/spillover days, it raises weight on the `Market Virtual Node` (`41.0–41.8%`).
- **Counterfactual edge masking** ([fig_stage3_hierarchical_graph.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/fig_stage3_hierarchical_graph.png)): Masking only the residual lag-aligned peer channel on true OOS No-Own-Event Spillover anomalies drops predicted risk by **11.4–27.0 pp** across real economic cascades discovered purely on 2016–2020 training data: `HD → TGT` ($\tau=1$d, `-27.0 pp`), `MSFT → APH` (`-19.8 pp`) chaining into `APH → IPGP` ($\tau=3$d, `-17.0 pp`), `PRU → KEY` (`-15.6 pp`), and `GM → F` (`-11.4 pp` during the Oct 2023 UAW auto-strike week).

---

## 6. Honest Negative Results, Limitations, and Future Work

1. **Systematic Market Breadth vs. Pairwise Topology**: Across both CMIN-US (`main`) and S&P 500 + SEC 8-K (`zemi`), adding the Market Virtual Node yields a large, statistically significant jump ($p \le 0.0067$), whereas incremental aggregate AP of specific lag-aligned edges over `Rewired` / `Global` controls is modest (`+0.0020`, $p=0.35$)—indicating that aggregate daily equity anomalies are heavily driven by systematic earnings-season breadth, while sparse lag edges primarily add localized, interpretable precision on supply-chain/peer cascades.
2. **Risk Warning vs. Directional Alpha**: Pre-open SEC 8-K filing indicators deliver strong **tail-risk alerting** (`3.73×` lift), but without parsing quantitative earnings surprise / guidance tone from full filing text, standalone directional trading nets `-5.6 bps` after 10 bps transaction costs (though predicted interval holding still reduces loss vs. fixed 1-day `-14.7 bps` and 10-day `-10.5 bps`). Adding VADER headline sentiment in our 2022–2023 news sub-benchmark lifts conditional direction AUROC (`0.6065 → 0.6158`), pointing directly to LLM-based 8-K body surprise extraction as the next high-leverage step.
3. **Intraday Granularity & Explicit Supply-Chain Graphs**: Extending the pipeline to intraday bars (e.g., `FinMultiTime`) and explicit SEC 10-K Item 1 customer–supplier graphs (`jlohding/sp500-edgar-10k`) is left for future work.

---

## Appendix: Complete Figure Index

1. **Fig. 1** — [fig_stage1_lift.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/fig_stage1_lift.png): Materiality Ladder (SEC 8-K & S&P 500 News) and Mega-Cap Dilution Effect
2. **Fig. 2** — [fig_stage3_lag_graph.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/fig_stage3_lag_graph.png): Learned Directed Event-to-Anomaly Lag Graph $G=(V, A, T)$ & Lag Distribution
3. **Fig. 3** — [paper_fig2_multiscale_gates.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/paper_fig2_multiscale_gates.png): Adaptive Multi-Scale Gate Weights & Official SEC SIC Industry Coverage
4. **Fig. 4** — [paper_fig3_calibration_survival.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/paper_fig3_calibration_survival.png): Out-of-Sample Reliability Diagram (ECE) & Competing-Risks CIF Curves
5. **Fig. 5** — [paper_fig4_economic_utility.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/paper_fig4_economic_utility.png): Pre-Open Risk-Alert Tail-Loss Capture Curve & 2021–2023 Regime Stability
6. **Fig. 6** — [fig_stage3_hierarchical_graph.png](file:///home/zhuguanxu2/CS277_proj/docs/figures/fig_stage3_hierarchical_graph.png): Hierarchical Multi-Cohort Ablation & Counterfactual Edge-Masking Case Studies
