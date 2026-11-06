# CausalLagStock — Learned Event-Type Lag Structure

Formal specification of the event-type propagation layer as currently implemented in
`CausalLagstock/`. All notation follows the ICDM draft
(`CausalLagstock/ICDM_CausalLagStock.pdf`, `docs/_icdm_text.txt`).

## 0. Task Framing — Predicting the Lag Itself

Existing news-driven predictors answer *"will the price go up or down?"*. This project asks
a different question: **given an event of a known type affecting a known stock, how many
trading days until the effect materialises?** The predicted object is a lag, not a direction.

Formally, we learn a map from a grounded event–stock pair to a delay distribution over
trading days:

$$
f_\theta:\ (x_i,\ u)\ \longmapsto\ p_\theta\!\left(L_{i,u} \mid x_i, u\right),
\qquad L_{i,u}\in\{1,\dots,H\}\cup\{\textsf{censored}\},
$$

where $x_i$ is a grounded event record (§1) and $u$ is a stock. Both sides are categorical
objects — events carry a type $c_i\in\{1..K\}$, stocks carry a sector/exposure profile —
hence the "classification on both events and stocks" framing: those classifier outputs are
the **conditioning** variables, and the lag is the **regressed/classified target**. The
staged construction is specified in `docs/archive/pipeline_design_causal_lag_26-10-09.md`.

### 0.1 No ground-truth lag label exists

Verified by direct source inspection, not assumed:

- CausalStock's only lag-adjacent quantity is an LLM-scored *"duration of the news impact"*
  on an unanchored 0–10 ordinal scale. An exhaustive search of its LaTeX source found
  "Duration" in **exactly five places, all definitional** — no regression against realised
  lags, no correlation, no ablation.
- DeltaLag ([arXiv:2511.00390](https://arxiv.org/abs/2511.00390)) reports learned lags nearly
  **uniform over 1–9 days** and documents weak momentum, i.e. lead-lag that does not persist.
- CausalStock explicitly **refuses to discover its graph from news**
  ([Appendix B](https://arxiv.org/html/2411.06391v1)): *"Considering the instability of news
  data, we only leverage price data to discover causal graph G to meet the Causal Stationary
  assumption."* News non-stationarity breaks the stationarity needed for identification.

Gap **G1** below — *"no ground-truth lag benchmark"* — is therefore a genuine gap in the
literature, not a gap in our reading of it.

**Consequence.** We do not frame this project as *recovering* a hidden ground truth, but as
**constructing a defensible lag estimator** with (i) an explicit operational definition,
(ii) stated identification assumptions, (iii) quantified uncertainty, and (iv) placebo
falsification. The label is a *measurement with error*, and the downstream stage treats it
as such.

### 0.2 Two design corrections adopted from the verified literature

| # | Correction | Rationale |
|---|---|---|
| **C1** | **Discretise the lag.** Replace the continuous scalar $T=\operatorname{softplus}(\tilde T)$ with per-lag-bin edge structure $\mathbf{G}=[G_1,\dots,G_H]$. | CausalStock's discrete form is strictly better identified than a continuous learned delay: it cannot suffer the kernel-width/lag trade-off (**G3**), and it yields a natural posterior + censoring structure (**G4**). |
| **C2** | **Do not estimate the lag structure from the news stream alone.** Estimate temporal structure on **price data**; use news only to *condition* it. | Exactly the discipline CausalStock follows and the current Stage 2 (§2) violates. |

### 0.3 Structural problems this project must fix

Two are already self-documented as gaps, and both corrupt a lag target:

- **G7 (chronology):** $T$ is estimated once on the full event stream, so its cross-split
  stability is unmeasured — the lag structure has seen the test period.
- **G5 (target leakage):** Phase 3 selects the horizon label per sample using $(A,T)$-derived
  weights (`src/phase3/build_dataset.py::select_horizon_labels`), so $T$ **influences its own
  evaluation target**. For a project whose *output* is the lag, G5 is not a caveat — it is
  fatal. The fix (nested design; fixed non-graph horizon rule in the outer segment) is in
  `docs/archive/pipeline_design_causal_lag_26-10-09.md` Stage 4.

### 0.4 Event timing drives the design

Measured on CMIN-US AAPL (58,899 events): **49.52%** of news arrives after the close,
**37.63%** intraday, **12.85%** pre-open, and **7.78%** on non-trading days. Half the events
could not have traded on their own date, so naively using "days since event date"
manufactures a spurious lag-0 spike. Stage 1 therefore defines an explicit event →
trading-session anchor before any lag is computed.

## 1. Objects and Notation

Let the event-type schema have $K = 20$ types (families M1–M6, C1–C8, K1–K4, G1–G2;
`src/phase1/event_types.py`). The learned object is a single global directed graph,
shared across all stocks and time, represented by two $K \times K$ matrices:

$$
A \in [0,1]^{K \times K}, \qquad T \in \mathbb{R}_{>0}^{K \times K}.
$$

- $A[c_j, c_i]$ — directed **propagation strength** from source type $c_j$ to target
  type $c_i$ (source-to-target convention).
- $T[c_j, c_i]$ — **preferred delay** in trading days of edge $c_j \to c_i$.

For an event stream over a ticker, an earlier source event $j$ and later target event
$i$ satisfy $\tau_j < \tau_i$, with observed gap
$\Delta\tau_{ij} = \tau_i - \tau_j$.

Each event is grounded by Stage 1 into $x_i = (e_i, c_i, \tau_i, f_i, V_i)$ with
FinBERT embedding $e_i \in \mathbb{R}^{768}$, type $c_i \in \{1,\dots,K\}$, timestamp
$\tau_i$, profile $f_i \in \mathbb{R}^5$, affected tickers $V_i$ (`src/phase1/llm_event_labeling.py`).

## 2. Parametrization (Phase 2, `src/phase2/causal_discovery.py`)

Both matrices are unconstrained parameters passed through monotone links:

$$
A = \sigma(\tilde{A}), \qquad
T = \operatorname{softplus}(\tilde{T}),
\qquad \sigma(z) = \frac{1}{1+e^{-z}},\quad
\operatorname{softplus}(z) = \log(1+e^{z}).
$$

Initialization: $\tilde{A} \sim \mathcal{N}(-1, 0.25^2)$ (so $A \approx 0.27$ at init),
$\tilde{T}$ set from $\operatorname{softplus}^{-1}$ of $\mathcal{U}[1,10]$.
Rows are indexed by source, columns by target. A single parameter pair
$(\tilde{A}, \tilde{T})$ is shared across all $R=4$ attention layers.

## 3. Lag-Aware Sparse Causal Attention

For a target event $i$ and source event $j$ (both in the same window), the attention
score before softmax is

$$
s_{ij} = \underbrace{\frac{(W_Q h_i)^\top (W_K h_j)}{\sqrt{d}}}_{\text{content}}
\;+\; \underbrace{\log\!\big(A[c_j, c_i] + \epsilon\big)}_{\text{propagation strength}}
\;-\; \underbrace{\frac{\big(|\tau_i - \tau_j| - T[c_j, c_i]\big)^2}{2\sigma^2}}_{\text{lag mismatch}}
\;+\; M_{ij},
$$

with $M_{ij} = 0$ if $\tau_j < \tau_i$ (future→past blocked) and $M_{ij} = -\infty$ otherwise.
$\sigma = 2.0$ is the kernel bandwidth; attention weights are
$\alpha_{ij} = \operatorname{softmax}_j(s_{ij})$.

The Gaussian term is a **delay-matching kernel**: an edge $c_j \to c_i$ contributes most
when its observed gap $|\tau_i - \tau_j|$ is near its learned preferred delay
$T[c_j, c_i]$ (implementation uses $\exp(-0.5\,(\cdot)^2/\sigma^2)$ inside the log-sum).

## 4. Graph Regularization

$$
R_{\text{graph}} = \lambda_{\text{sparse}}\lVert A\rVert_1
+ \lambda_{\text{dag}}\, h(A)^2
- \lambda_{\text{var}}\operatorname{Var}(A),
\qquad
h(A) = \operatorname{tr}\!\big(e^{A \odot A}\big) - K,
$$

a soft NOTEARS acyclicity penalty ($\odot$ elementwise product, $e^{\cdot}$ matrix
exponential approximated by a 10-term series). The negative-variance term prevents
graph collapse to a near-constant matrix. Defaults
$\lambda_{\text{sparse}} = 5\text{e-}4$, $\lambda_{\text{dag}} = 0.05$,
$\lambda_{\text{var}} = 0.001$; total weight $\rho = 0.2$.

## 5. Horizon Weighting (Lag → Supervision Coupling)

Let $q = c_L$ be the target type (last event in the window). For candidate horizons
$H = \{1,3,5,7,10\}$, the relevance weight is

$$
\tilde{w}_h \;\propto\; \sum_{j=1}^{L} A[c_j, q]\,
\exp\!\left(-\frac{(T[c_j, q] - h)^2}{2\sigma_h^2}\right),
\qquad
w_h = \frac{\tilde{w}_h}{\sum_{h'\in H} \tilde{w}_{h'}},
$$

with $\sigma_h$ = `--lag-loss-sigma` (default 5.0). Short-lag edges emphasize short
horizons, long-lag edges shift supervision to longer horizons.

Weighted multi-horizon cross-entropy:

$$
\mathcal{L}_{\text{pred}} =
\frac{\sum_b \sum_{h \in H} M_{b,h}\, w_{b,h}\, \alpha_{b,h}\, \ell_{b,h}}
     {\sum_b \sum_{h \in H} M_{b,h}\, w_{b,h}\, \alpha_{b,h}},
\qquad
\ell_{b,h} = -\log p_{b,h}\!\big(z^{(h)}_b\big),
$$

$$
\mathcal{L} = \mathcal{L}_{\text{pred}} + \rho\, R_{\text{graph}}.
$$

$M_{b,h} = \mathbf{1}[z^{(h)}_b \neq -100]$ masks horizons whose forward close is missing.

### Label definition (Phase 2, `src/phase2/dataset.py`)

For horizon $h$ and threshold $\theta = 0.005$:

$$
r^{(h)}_{u,t} = \frac{p^c_{u,t+h} - p^c_{u,t}}{p^c_{u,t}},
\qquad
z^{(h)} =
\begin{cases}
0 \;(\text{up}) & r^{(h)} > \theta,\\
1 \;(\text{down}) & r^{(h)} < -\theta,\\
2 \;(\text{flat}) & \text{otherwise}.
\end{cases}
$$

## 6. Downstream Use (Phase 3)

The frozen $(A, T)$ drive a continuous-time Neural ODE over type-specific latent states
$S \in \mathbb{R}^{K \times d_s}$ (`src/phase3/neural_ode_model.py`):

$$
\frac{dS}{dt} = f\big([\,S,\ \operatorname{agg}(S,t),\ t\,]\big) - \operatorname{softplus}(\delta)\,S,
\qquad
\operatorname{agg}(S,t)[q] = \sum_p A[p,q]\,\sigma\!\big(\beta\,(t - T[p,q])\big)\,S[p].
$$

The gate $\sigma(\beta(t - T[p,q]))$ activates source type $p$'s contribution to target
$q$ once propagation time $t$ passes the learned delay. Ablation modes: `full` ($A,T$),
`no_graph`, `a_only` ($T$ dropped), `t_only` ($A$ dropped), `random` (permuted $A,T$).

## 7. What Is *Not* Verified (Open Items)

The lag matrix $T$ is **learned and used, but never independently validated**. Concrete gaps:

- **G1 — No ground-truth lag benchmark.** $T$ is supervised only through the
  cross-entropy in §5; there is no external set of known event-pair delays (e.g.
  macro-release → policy, litigation → governance) to score $T$ against, so edges cannot
  be called correct. The draft states interventional causality is *not* claimed
  (Sec. III, V) — the matrix is a predictive association, not identified lag.
- **G2 — Identification confounds.** Event co-occurrence is observational; an edge may
  reflect shared market regime, reporting cycles, or analyst coverage rather than
  transmission. No negative controls beyond the `random` placebo.
- **G3 — Collapse / degeneracy risk.** $A$ previously collapsed to near-constant
  off-diagonal values; the variance term only mitigates this. $T$'s identifiability under
  the Gaussian kernel is untested (kernel width $\sigma$ and $T$ trade off).
- **G4 — Point estimate only.** No uncertainty, confidence interval, or posterior over
  $T$; no significance test per edge.
- **G5 — Selection leakage into $T$.** Phase 3 picks the horizon label per sample using
  $(A,T)$ derived weights (`src/phase3/build_dataset.py::select_horizon_labels`), so $T$
  influences its own evaluation target. Needs a leak-audited protocol.
- **G6 — Sensitivity unanalyzed.** No study of robustness of $T$ to $\sigma$, $\theta$,
  horizon set $H$, seed, or dataset (FNSPID vs. CMIN-US).
- **G7 — Chronology integrity.** Stage 2/3 splits are purged chronological, but $T$ is
  estimated once on the full event stream; cross-split stability of $T$ is unmeasured.

## 8. Minimal Verification Plan

1. **Stability:** estimate $T$ across $S$ seeds and train/val folds; report per-edge
   std and rank correlation (Spearman) between runs.
2. **Placebo suite:** random, reversed, degree-preserving shuffled $A,T$; require the
   learned graph to beat all (extends current `random` mode).
3. **External anchors:** build a small curated set of event pairs with literature/lag
   priors (inflation→rate, litigation→exec change) and score sign/rank agreement.
4. **Identifiability:** fix $\sigma$, scan it, and test whether $T$ stays invariant under
   reparametrization.
5. **Uncertainty:** bootstrap $T$ over event windows; report CIs and edgewise stability
   selection.
6. **Leak audit:** re-derive Phase 3 labels with a fixed (non-graph) horizon rule and
   compare; confirm the graph's claimed gain survives.

## References (in-repo)

- `docs/_icdm_text.txt` — extracted ICDM draft.
- `src/phase1/event_types.py` — 20-type schema.
- `src/phase2/causal_discovery.py` — $A,T$ parameters, attention, regularizer.
- `src/phase2/train.py` — horizon loss, graph payload/summary.
- `src/phase3/build_dataset.py` — graph-conditioned horizon label selection.
- `src/phase3/neural_ode_model.py` — ODE propagator using $(A,T)$.
