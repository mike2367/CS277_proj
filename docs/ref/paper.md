# Reference Papers

Papers that contribute to, or can improve, the CausalLagStock lag-aware event-type
propagation foundation. Focus is on SOTA work from 2023 onward (environment date
2026-10). Each row states the technique/idea we can adopt and, where relevant, how it
addresses a gap (G1–G7) from `docs/causal_lag_structure.md`.

## 1. Directly Related: Lagged / Causal Event-News Prediction

| Paper | Brief content | Source URL | Technique / idea we can use or improve |
|---|---|---|---|
| CausalStock (NeurIPS 2024) | End-to-end lag-dependent temporal causal discovery for news-driven multi-stock movement, with LLM news denoising | https://arxiv.org/abs/2411.06391 | Closest baseline: **lag-dependent temporal causal discovery** over stock graph. Adopt its function-based (causal-discovery) formulation to ground `T`; use as the primary Stage 3 baseline and for cross-checking our event-type vs. stock-level abstraction |
| CausalLagStock (ICDM draft, in repo) | Lag-aware event-type propagation graph `(A,T)` injected into Neural ODE + HGB | `ICDM_CausalLagStock.pdf` | Our foundation. Improve: per-edge uncertainty (G4), external lag validation (G1), leak audit (G5) |
| DeltaLag (2025) | First end-to-end deep method for **dynamic lead-lag** with pair-specific lag values via sparsified cross-attention | https://arxiv.org/abs/2511.00390 | Time-varying lead-lag: replace the static `T` with a regime-conditioned / time-varying lag `T_t`; sparsified cross-attention is a drop-in for the SparseCausalAttention layer |
| CSHT — Granger-Causal Hypergraph Transformer (2025) | Granger-causal hyperedges over assets, Riemannian (sphere) embedding, causally masked attention | https://arxiv.org/abs/2510.04357 | **Granger causality** to statistically test edges (G1); hyperedges to model multi-source→target propagation beyond pairwise `A` |
| Causal Inference in Financial Event Studies (2025) | Shows misspecified factor models bias event-study effects; proposes synthetic-control estimators | https://arxiv.org/abs/2511.15123 | Rigorous verification (G1,G2): use synthetic control / matching instead of naive CAR to test whether high-`A` edges precede abnormal returns |
| RICE-Alpha (2026) | Reliability-informed correction using **event graphs** with point-in-time chronology and transition reliability for LLM agents | https://arxiv.org/abs/2609.34004 | Event continuity / availability modeling; reliability calibration of event transitions — addresses selecting which historical edges are trustworthy (G2,G4) |
| StockMem (2025) | Event-reflection dual-layer memory; horizontal consolidation + longitudinal event-evolution tracking | https://arxiv.org/abs/2512.02720 | Longitudinal event-evolution memory to model multi-step event chains behind `A`; alternative to static `T` for chained propagation |

## 2. Event Extraction and Structured News Representation (Stage 1)

| Paper | Brief content | Source URL | Technique / idea we can use or improve |
|---|---|---|---|
| Beyond Sentiment: Structured Information Extraction from Financial News (2026) | LLaMA-3.1-70B extracts 6 semantic dimensions (event type, scope, horizon, confidence...) on 41,618 FNSPID pairs; shows independent predictive value | https://arxiv.org/abs/2607.28496 | Directly upgrades Stage 1 features: add **explicit temporal-horizon and semantic-confidence dims**, which should sharpen `T`. Test whether these dims predict lag directly |
| LLM-Enhanced Dynamic Financial Knowledge Graphs (2026) | LLM-measured **cross-entity signal propagation** via supplier/customer/competitor networks for alpha discovery | https://arxiv.org/abs/2607.10932 | Cross-entity propagation: connect event-type graph `(A,T)` to firm-to-firm graphs; explains edges that reflect economic links not covered by event co-occurrence (G2) |
| EFSA (ACL 2024) | Event-level financial sentiment as company–industry–event–sentiment quintuples | https://aclanthology.org/2024.acl-long.402/ | Richer event grounding (industry-level scope) for the `f_i` profile and for scope feature `q_scope` |
| FINEED / MACK matrix-chunking (LREC-COLING 2024) | Text-to-event extraction with complex financial entity recognition | https://doi.org/10.63317/4mmw6j567pvg | Robust entity linking for affected-ticker set `V_i`, improving multi-ticker edge evidence |

## 3. Continuous-Time and Point-Process Modeling (Stage 3)

| Paper | Brief content | Source URL | Technique / idea we can use or improve |
|---|---|---|---|
| Neural ODE (NeurIPS 2018, foundational) | Continuous-depth dynamics `dh/dt = f(h,t)` | https://arxiv.org/abs/1806.07366 | Basis of the Stage 3 propagator; adopt adjoint method / adaptive solvers already used (`dopri5`) |
| Multivariate Quadratic Hawkes (2025) | Non-parametric calibration of cross-excitation kernels from tick data | https://arxiv.org/abs/2509.21244 | Hawkes **cross-excitation kernels** give a probabilistic, identified notion of lag and self/cross feedback — a principled alternative/prior for `T` with uncertainty (G4) |
| Graph Neural Poisson Models for Supply Chain (2025) | Models edge-occurrence as non-homogeneous Poisson process with GNN-driven intensity | https://arxiv.org/abs/2508.12044 | Poisson intensity over event pairs turns `A` into a rate estimate with likelihood-based confidence (G4); transferable to event-type edge occurrence |
| Sparse Temporal Attention (in repo) | Fourier time encoding + lag-gated attention + NOTEARS penalty | `src/phase2/causal_discovery.py` | Improve with irregular-time attention (`Time2Vec`/`tPatch`) to handle non-uniform `Δτ` |

## 4. Stock Prediction Architectures (Stage 3 Baselines / Backbones)

| Paper | Brief content | Source URL | Technique / idea we can use or improve |
|---|---|---|---|
| MASTER (AAAI 2024) | Market-guided Transformer for momentary + cross-time stock correlations | https://arxiv.org/abs/2312.15235 | Cross-time attention backbone; adapt its market-guided gating to condition `A` on regime |
| StockMixer (AAAI 2024) | Simple yet strong MLP mixing indicators/time/stocks | https://dl.acm.org/doi/10.1145/3631895 | Strong, cheap baseline; sanity ceiling for our Neural ODE |
| MDGNN (AAAI 2024) | Multi-relational **dynamic** graph over stocks + entities | https://arxiv.org/abs/2402.06633 | Dynamic multi-relational graph: extend single `(A,T)` to per-relation lag matrices (industry, supply-chain, ownership) |
| HireVAE (2023) | Online adaptive factor model with hierarchical regime-switch VAE | https://arxiv.org/abs/2306.02848 | Regime-switching: condition `T`/`A` on latent market regime (addresses G2 confounds) |
| KASPER — KAN for stock prediction + explainable regimes (2025) | Kolmogorov–Arnold networks with interpretable regime decomposition | https://arxiv.org/abs/2507.18983 | Interpretable regime units; validate that learned `T` is stable within a regime (G6) |
| Nyström Attention for Cross-Sectional Stock Prediction (2026) | Shows Nyström attention matches full attention at scale | https://arxiv.org/abs/2609.08106 | Scale Stage 2/3 to large universes cheaply |

## 5. Evaluation, Leakage and Reproducibility

| Paper | Brief content | Source URL | Technique / idea we can use or improve |
|---|---|---|---|
| Temporal Leakage in Financial News NLP (2026) | 49,799-article audit: random splits inflate MCC 1.1×–6.5×; FinBERT fine-tuning re-amplifies the gap | https://arxiv.org/abs/2608.17223 | Adopt its leakage-audit protocol verbatim for G5/G7; enforces our chronological, purged split claims |
| Point-in-Time Financial RAG (2026) | Frozen-LLM RAG with market-feedback adaptive retrieval, multi-horizon residual-return targets | https://arxiv.org/abs/2605.31201 | Point-in-time evidence discipline; multi-horizon framing aligned with Stage 2 supervision |
| FinTradeBench (2026) | Financial reasoning benchmark for LLMs with trading-relevant tasks | https://arxiv.org/abs/2603.19225 | Benchmark harness for Stage 1 extraction quality and downstream comparability |
| AlphaFin (2024) | Retrieval-augmented stock-chain reasoning + benchmark | https://arxiv.org/abs/2403.12582 | Chain-reasoning evaluation of event→event→price paths, complementary to `(A,T)` |

## 6. Datasets Papers (see `ref/data.md` for links)

| Paper | Brief content | Source URL | Technique / idea we can use or improve |
|---|---|---|---|
| FNSPID (KDD 2024) | Large-scale time-aligned financial news + price dataset | https://arxiv.org/abs/2402.06698 | Canonical Stage 1/2/3 corpus; establishes time-alignment methodology |
| CausalStock: Causality-Guided Multi-Memory Interaction Network (ACL 2023) | Stock movement prediction with causality-guided memory and transfer-entropy attention | https://aclanthology.org/2023.acl-long.679/ | CMIN-US dataset + a causal-attention baseline for Stage 3 |
| TradeTheEvent (2021) | Corporate event detection for event-driven trading; event taxonomy | https://arxiv.org/abs/2105.12825 | Event schema design and event-magnitude labeling for Stage 1 |

## 7. Prioritized Adoption Plan

1. **Verification first (G1,G4,G5):** Granger-causal testing (`2510.04357`),
   synthetic-control event study (`2511.15123`), leakage audit (`2608.17223`),
   bootstrap/CI over `T`.
2. **Sharpen `T`:** time-varying lag via DeltaLag (`2511.00390`) and Hawkes
   cross-excitation (`2509.21244`); regime conditioning via HireVAE (`2306.02848`).
3. **Upgrade Stage 1:** multi-dimensional structured extraction (`2607.28496`);
   cross-entity propagation (`2607.10932`).
4. **Backbones/baselines:** MASTER (`2312.15235`), StockMixer, MDGNN, CausalStock.
5. **All comparisons** reported under one chronological, purged, leak-audited protocol.

## Notes

- Venue/year reflect the arXiv/DOI record at retrieval (2026-10-09); some 2026 entries
  are preprints.
- Papers [1]–[3] and [14]–[21] of the in-repo ICDM draft remain useful background but
  predate 2023 or are already cited; this list adds post-2023 SOTA.

---

# Appendix — Lag Measurement Methodology Reference

Method specification for constructing and validating **event→price-reaction lags (trading days)**,
supporting `docs/archive/pipeline_design_causal_lag_26-10-09.md` Stage 2. Every formula below was verified against a
primary source; provenance is marked **[V-TEX]** (arXiv LaTeX source — authoritative), **[V-PAGE]** /
**[V-HTML]** (fetched page), **[UNVERIFIED]** (flagged, not invented). Full texts are cached in
`ref/lit_cache/` (LaTeX under `ref/lit_cache/tex/<id>/`) so every formula can be re-checked.

> **Central negative result.** No paper establishes an accepted, independently validated
> ground-truth lag label between a news event and its price reaction. The literature supplies
> *estimators* of delay and *unvalidated* LLM scores, not a benchmark of known true lags. Hence gap
> **G1** is a real gap in the literature. Frame the work as building a defensible **estimator** with
> explicit assumptions, quantified uncertainty, and placebo validation — not as obtaining ground truth.

## A.1 Event-study abnormal returns

**[V-PAGE]** [EventStudyTools, *Expected return models*](https://www.eventstudytools.com/expected-return-models).
The organising identity $AR_{it}=R_{it}-E(R_{it}\mid X_t)$: $R_{it}$ is data, $E(\cdot)$ is the
modelling choice. A cleaner benchmark ⇒ lower residual variance ⇒ more powerful test.

| Model | Specification |
|---|---|
| Mean-adjusted | $AR_{it}=R_{it}-\bar R_i$, $\bar R_i=\frac{1}{L_1}\sum_{t=T_0}^{T_1}R_{it}$ |
| Market-adjusted | $AR_{it}=R_{it}-R_{mt}$ (imposes $\beta{=}1,\alpha{=}0$; no estimation window) |
| **Market model (default)** | $R_{it}=\alpha_i+\beta_iR_{mt}+\varepsilon_{it}$ |
| **FF3** | $R_{it}-R_{ft}=\alpha_i+b_i(R_{mt}-R_{ft})+s_iSMB_t+h_iHML_t+\varepsilon_{it}$, $AR_{it}=\hat\varepsilon_{it}$ |
| Carhart 4-factor | FF3 $+\,u_iUMD_t$ |
| GARCH(1,1) variance | $\sigma_t^2=\omega+\gamma_1\varepsilon_{t-1}^2+\delta_1\sigma_{t-1}^2$ |

Estimation window 120–250 days, **disjoint from and gapped before** the event window — the gap
matters because information frequently leaks before the stamped event date.

**Standardisation (Patell), with forecast-error correction:**

$$
SAR_{it}=\frac{AR_{it}}{S_{AR_{i0}}},
\qquad
S^2_{AR_{i0}}=s_i^2\Big[1+\tfrac{1}{M_i}+\tfrac{(R_{mt}-\bar R_m)^2}{\sum_\tau(\bar R_m-R_{m\tau})^2}\Big]
$$

**Clustering [V-PAGE]** (Kothari–Warner 2007 eq. 10): with mean pairwise correlation $\bar r$, the
true SE of the mean inflates by $\approx\sqrt{1+(N-1)\bar r}$. At $\bar r=0.02$, $N=100$ this is
≈**1.4×** the naive SE, and **over-rejection worsens as $N$ grows** — so use BMP / Adjusted BMP /
Generalized Rank T rather than a plain cross-sectional $t$.

## A.2 Turning a reaction into a lag label

*Synthesis, not a citation — no paper defines a lag label.* Four operationalisations, answering
different questions:

| Def. | Formula | Answers | Key failure mode |
|---|---|---|---|
| (a) peak | $\hat L^{(a)}=\arg\max_{t\in W}\lvert SAR_{it}\rvert$ | *when biggest* | volatility clustering biases argmax; announcement-day vol spike manufactures spurious lag-0 |
| **(b) first crossing** | $\hat L^{(b)}=\min\{t\in W:\lvert SAR_{it}\rvert>c\}$ | *when it starts* | $c$ arbitrariness (report sensitivity) |
| (c) fitted IRF | $\hat L^{(c)}=\arg\max_h\lvert\Theta_h^{(y\leftarrow x)}\rvert$ | *when the model says it peaks* | identification: Cholesky ordering that puts news first **imposes** lag 0 |
| (d) half-life | $\hat L^{(d)}=\ln 2/\hat\lambda$ | *how long it lasts* | severely under-identified; a permanent re-rating yields an arbitrary large value |

**Recommendation: (b) with a statistically standardised threshold** ($|SAR|>c$), reporting (a) and (d)
as robustness. Never use the cumulative variant as primary — it is monotone by construction and
therefore always returns a label, including for pure noise.

**Censoring rule (critical).** Insignificant reaction ⇒ **censored, not lag 0 and not lag $H$.**
Survival treatment is more honest than a coerced point label.

**Confounders.** Own-firm confounding ⇒ clean window or control, report drop rate. Market-wide moves
⇒ Adjusted BMP + sector factor, or synthetic control ([2511.15123](https://arxiv.org/abs/2511.15123),
which shows misspecified factor models bias event-study effects). Anticipation ⇒ test $t<0$; a
significant pre-trend means "lag 0" may be leakage. **Volume is harmless, proximity is harmful.**

## A.3 Causality-based alternatives

**Granger [V-TEX]** — restricted vs. unrestricted, $H_0:\beta_1=\dots=\beta_p=0$:

$$
F=\frac{(RSS_r-RSS_u)/p}{RSS_u/(T-2p-1)}\sim F_{p,\,T-2p-1}
$$

Lag read as $\arg\max_\ell\lvert\hat A_{\ell,ij}\rvert$ or the **first individually significant $\ell$**
after multiple-comparison correction. CSHT ([2510.04357](https://arxiv.org/abs/2510.04357)) uses max lag
$K{=}5$ with FDR-adjusted $p<0.01$, but publishes no F-test formula — cite the standard one.

**Transfer entropy [V-TEX]** ([2206.10173](https://arxiv.org/abs/2206.10173)) — **the most natural
existing lag formalism**, since the shift parameter *is* the lag:

$$
TE^{B\to A}(\delta t)=H(A^+\mid A)-H(A^+\mid A,B),
\qquad
\hat L_{\text{TE}}=\arg\max_{\delta t\ge0}TE^{B\to A}(\delta t)\ \ \text{or}\ \ \max\{\delta t:\ TE\ \text{significant}\}
$$

Finite-sample bias: likelihood-ratio asymptotics converge slowly; small symbol counts are more robust.
Weakness — data hunger: ~250 daily obs/year is marginal.

**Hawkes [V-TEX]** ([2509.21244](https://arxiv.org/abs/2509.21244)) — multivariate quadratic:

$$
\lambda_{i,t}=\lambda_{i,\infty}+\sum_j\int_{-\infty}^{t}L_j^i(t-s)\,dP_s^j+\sum_{j\le k}\iint_{-\infty}^{t}K_{jk}^i(t-s,t-u)\,dP_s^j\,dP_u^k
$$

Delay $=\arg\max_\tau\phi_{j\to i}(\tau)$ or, more robustly, the kernel's **mean delay**. Stationarity
needs $\int\phi<1$. **Convention warning:** MQHawkes superscripts mark the **affected** asset, the
opposite of `causal_lag_structure.md`'s source-to-target $A[c_j,c_i]$ — reconcile before importing.
Their results are at **1-minute** resolution; daily bars are far coarser than this model's regime.

**DYNOTEARS [V-TEX]** ([2002.00498](https://arxiv.org/abs/2002.00498)) — the directly relevant
temporal form:

$$
\mathbf X=\mathbf XW+\mathbf YA+\mathbf Z,
\qquad
\min_{W,A}\ \tfrac{1}{2n}\lVert\mathbf X-\mathbf XW-\mathbf YA\rVert_F^2+\lambda_W\lVert W\rVert_1+\lambda_A\lVert A\rVert_1
\quad\text{s.t. } W \text{ acyclic}
$$

*"The edges in $A$ go only forward in time and thus they do not create cycles"* — acyclicity is needed
only for the **contemporaneous** $W$. Lag read off the inter-slice matrices: $[A_\ell]_{ji}\neq0$ ⇒ $j$
at lag $\ell$ influences $i$ now. Acyclicity via $h(W)=\operatorname{tr}e^{W\circ W}-d$ ([1803.01422](https://arxiv.org/abs/1803.01422)).
**Identifiability** requires non-Gaussian errors *or* standard Gaussian errors, plus **no unobserved
confounding** — this is the hard part, stated explicitly by the authors.

**DeltaLag cautionary result [V-TEX]** ([2511.00390](https://arxiv.org/abs/2511.00390)): learned lags
are nearly **uniform over 1–9 days** and momentum is weak; ~10 bps/day. A daily lag target may be
**near-irreducible** — hence the constant-lag and random-lag baselines are mandatory.

## A.4 LLM duration as a weak label

**CausalStock's Duration [V-TEX], Appendix A.** An unanchored 0–10 ordinal for the *potential* impact
period, containing an explicit **anti-abstention** instruction ("avoid assigning all-zero scores… make
an effort to derive scores") — the opposite of what a censoring-aware label needs. Verified by
exhaustive source search: **never validated** against a realised lag, and no ablation.

**"Beyond Sentiment" [V-TEX]** ([2607.28496](https://arxiv.org/abs/2607.28496)) — six dimensions,
temporal one is `time_horizon` ∈ {short, long}, **binary**. FinBERT+NonSent F1 $=0.594$ vs FinBERT
$0.576$ ($p<0.0001$) — event type, impact subject, horizon and confidence contribute **independently
beyond sentiment**; `time_horizon` importance $0.151\pm0.017$. Caveats the authors state: LLaMA-3.1-70B's
**training cutoff overlaps their 2019–2023 evaluation period** (contamination risk for any LLM-derived
lag label), `confidence` is explicitly uncalibrated, and they used **random not temporal splits**.

**Use.** Only as a *fitted prior* after passing the falsification test — Spearman $\rho$(Duration, $\hat L$)
significantly positive — with $\hat L\sim\text{LogNormal}(\mu(s),\sigma^2)$ parameters estimated on
labelled observations. Validation requirements: inter-seed/temporal stability, monotonicity against a
realised lag, frozen prompt, version-pinned model with reported cutoff.

## A.5 Leakage and validity checklist

**[V-TEX]** [2608.17223](https://arxiv.org/abs/2608.17223) (EMNLP 2026): random-vs-temporal **MCC
inflation 1.1×–6.5×**, growing with capacity; frozen FinBERT 1.1×, fine-tuning re-amplifies to 2.7×;
general news near-random under temporal validation (MCC ≤0.06). Reusable **2×2 taxonomy: audit ratio ×
locked-test signal**, separating "no leak, no signal" from "leak, spurious signal".

Mechanisms: **near-duplicates, overlapping return windows, regime memorisation**; also firm-name
memorisation (ORG-masking shows residual "signal" can be pure entity recall).

Purging/embargo **[V-TEX]** ([2609.29530](https://arxiv.org/abs/2609.29530)): $\alpha+\beta\le1+\Lambda$,
$\alpha+\min\{\beta,\delta/T\}\le1$; leakage bias $\le2M\beta_{\text{mix}}(\delta)$; size all gaps as
$H+c\tau$ with $c\approx2$–$3$. On pure noise, shuffled 5-fold reports IC $+0.32$ while contiguous
5-fold reports $+0.004$. Origin of the practice: López de Prado (2018), *Advances in Financial Machine
Learning*.

**Checklist:** censoring rate as a headline number · placebo period ($d_{-30..-1}$, ATT$\approx0$) ·
random/reversed/degree-preserving graph permutations · pre-trend test · clean-window screening + drop
rate · report $\bar r$ and the inflation factor · multi-seed LLM labels · BH at $q{=}0.05$ (+ Bonferroni
if selected after a pilot) · cross-corpus/regime transfer · locked test consulted once · per-fold
breakdown, not only the pooled metric.

## A.6 Unverified

| Item | Status |
|---|---|
| MacKinlay (1997) full text | 403/404 on all mirrors; A.1 formulas sourced via EventStudyTools, which traces each to its primary reference — **second-hand** |
| SEC EDGAR `acceptanceDateTime` format/timezone | **Not verified** — `sec.gov`/`data.sec.gov` returned 403 (UA policy). The 10-req/s limit *is* confirmed from SEC's own block page |
| BLS CPI release times | **Not verified** — `bls.gov` 403 (Akamai). Not used as an anchor for this reason |
| KSG / k-NN transfer-entropy estimator | Only the binned/symbolic TE of 2206.10173 is verified |
| Any independent, validated ground-truth lag benchmark | **Not found** — the central negative result |
| FNSPID license | Conflicting HF card vs. GitHub README; unresolved |

