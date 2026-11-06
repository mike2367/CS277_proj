# Pipeline Design — Event→Stock Time-Lag Prediction

**Document ID:** `pipeline_design_causal_lag_26-10-09` · **Date:** 2026-10-09 · **Status:** archived design record (superseded; retained for the event→lag task)
**Foundation:** CausalStock (NeurIPS 2024) · in-repo `CausalLagstock` · CMIN-US
**Context:** task framing in `docs/causal_lag_structure.md` §0; dataset selection in `ref/data.md` §6; stage checklist in `docs/todo_stages_26-10-09.md`.

*Reading guide.* Every equation block carries a one-line "purpose" — in the heading that introduces it
or in the explanation immediately after it. Financial terms are explained at first use. The target of
the whole pipeline is the lag $\hat L$: how many trading days after an event of type $c$ the effect on
stock $u$ becomes detectable.

---

## Stage 1 — Event extraction and classification

*Goal: turn each news item into a small event record we can predict lags from.*

### 1.1 The record, reduced to independent information

The `CausalLagstock` schema carries a five-dimensional profile. Applying the rule *"keep a field only if
it adds information not already implied by the others, and can actually be measured in this corpus"*
removes most of it:

| Field | Keep? | Why |
|---|---|---|
| $c_i$ event type | ✅ | The main conditioning variable; 20-way categorical |
| $\tau_i$ publication time | ✅ | Needed for the anchor and for chronological splits |
| $u$ affected stock | ✅ | The other conditioning variable |
| $m_i$ magnitude | ✅ | Signed strength — not implied by type |
| $\text{pol}_i$ polarity | ⚠️ | **Merged into $m_i$** as its sign; keeping both is redundant |
| $s_i$ surprise | ⚠️ | **Dropped** — needs a consensus/forecast number, which CMIN headlines do not carry. The draft's fallback (trailing 3-day return) is *market data*, not event data, so it belongs to Stage 2's price window, not here |
| $q_i^{\text{scope}}$ scope | ❌ | **Dropped** — almost every CMIN-US row is company-specific by construction (one ticker per file), so the field is near-constant |
| $n_i$ novelty | ❌ | **Dropped** — a near-duplicate discount that requires embedding every item's 10 predecessors; high cost, and its effect is largely absorbed by the fact that duplicates also produce similar Stage 2 reactions |
| $r_i^{\text{cred}}$ credibility | ❌ | **Dropped** — CMIN-US has no `Publisher` column and thin bodies, so it cannot be measured. FNSPID could supply it later (D3) |

This leaves three quantities per event: a type, a time, and a stock, plus one optional numeric —

$$
x_i=\big(c_i,\ \tau_i,\ u_i,\ m_i\big),
\qquad m_i\in\mathbb{R}\ \text{(signed magnitude; polarity is its sign).}
$$

Only **one** feature vector is now defined instead of five separate scalars with their own masks and
imputation rules. The FinBERT embedding $e_i$ is kept as an *optional* extra input for Stage 3 (it is
already computed locally), but nothing in Stages 2 or 4 depends on it.

*(If FNSPID is adopted later as D3, credibility and novelty can be reintroduced as genuine columns rather
than imputed guesses. The design above does not change: they would append to $x_i$.)*

### 1.2 Event type assignment

One LLM call per headline returns `(event_type, magnitude)` or `NONE` when the headline is not a
financial event; the prompt is the schema-constrained one in
`CausalLagstock/src/phase1/llm_event_labeling.py`. Written once to `events.jsonl`, reused by every later
stage, so the cost is paid once. A human spot-checks ~100 random labels per event family; if accuracy on
the dominant families (`C1` earnings, `K1` analyst actions) is poor, the prompt is revised before any
model is trained — labels are upstream of everything, so this check comes first.

### 1.3 Session anchor

A headline published after the close, or on a weekend, cannot affect the close of that same calendar day.
We therefore measure all lags from the **anchor day**

$$
a_i=\min\big\{d\in\mathcal{D}_u:\ \text{close}(d)>\tau_i\big\},
$$

where $\mathcal{D}_u$ is the stock's set of trading days and $\text{close}(d)$ is the closing time of day
$d$. In words: the anchor is the first trading session that ends after publication. Stage 2 then counts
lag days $t=1,2,\dots,H$ from $a_i$.

---

## Stage 2 — Lag measurement (the label)

*Goal: derive the target $\hat L$ — the number of trading days until the event's effect is detectable —
with an explicit censoring class. This stage produces the project's training label.*

**Abnormal returns** — *purpose: isolate the stock's reaction to the event from its normal market-driven
movement, so the "effect" is measured cleanly.*

The **Fama–French 3-factor model** is a standard asset-pricing model: a stock's expected return is
explained by (1) the **market factor** $R_m$ — the broad market's return, (2) **SMB** (*small-minus-big*) —
the return spread between small and large companies, (3) **HML** (*high-minus-low*) — the spread between
"value" and "growth" stocks. Each stock has its own sensitivities (loadings) $\beta_u,s_u,h_u$, estimated
by regression on a 120–250 day window that is **disjoint from and gapped before** the event window (the
gap matters because information frequently leaks before the stamped event date):

$$
E[R_{u,t}]=\alpha_u+\beta_u R_{m,t}+s_u\,\text{SMB}_t+h_u\,\text{HML}_t,
\qquad
AR_{u,t}=R_{u,t}-E[R_{u,t}]
$$

*Purpose: $E[R_{u,t}]$ is the return the model says stock $u$ "should" have on day $t$ given market
conditions; the **abnormal return** $AR_{u,t}$ is the actual return minus that expectation — the part of
the move attributable to the event (plus noise). $\alpha_u$ is the stock's idiosyncratic baseline. The
Carhart 4-factor adds a momentum factor as robustness.*

**Patell standardisation** — *purpose: make abnormal returns comparable across stocks by dividing by each
stock's own expected noise scale; an event moving a volatile stock by 1% is not the same signal as one
moving a calm stock by 1%.*

$$
SAR_{u,t}=\frac{AR_{u,t}}{S_{AR_{u,0}}},
\qquad
S_{AR_{u,0}}^2=s_u^2\Big[1+\tfrac{1}{M_u}+\tfrac{(R_{m,t}-\bar R_m)^2}{\sum_\tau(\bar R_m-R_{m,\tau})^2}\Big]
$$

*Purpose: $SAR$ is the **standardised abnormal return** — $AR$ scaled by its expected standard deviation.
The variance $S^2$ is the **forecast-error correction**: base residual variance $s_u^2$, inflated by a
$1/M_u$ term (parameter estimation error over $M_u$ estimation days) and by a term that grows when the
event-day market return $R_{m,t}$ is far from its estimation-window mean $\bar R_m$ (forecast
extrapolation is more uncertain away from the data we fitted on).*

**Primary label — first crossing** — *purpose: define the lag as the *first* day the standardised
reaction exceeds a statistical threshold — i.e. when the effect *starts*, not when it peaks.*

$$
\hat L_{i,u}=\min\Big\{t\in\{1..H\}:\ |SAR_{u,\,t_0+t}|>c\Big\}
$$

*Purpose: scan forward from the anchor day $t_0$ (Stage 1) up to horizon $H$ trading days; the lag is the
first day whose |standardised abnormal return| exceeds the threshold $c$ (e.g. $c=1.96$, a 5% two-sided
level). Setting $c$ from a statistical criterion rather than a fixed basis-point number makes the label
volatility-appropriate.*

**Censoring** — *purpose: represent "no detectable reaction within the window" honestly.*

$$
\hat L_{i,u}=\textsf{censored}\quad\text{iff}\quad \max_{t\le H}|SAR_{u,t_0+t}|\le c
$$

*Purpose: if the threshold is never crossed in $\{1..H\}$, the observation is **right-censored** — the
reaction, if any, is slower than the window — rather than being coerced to $H$ or $0$. Coercion is the
standard error to avoid: it converts "no evidence" into a confident label. The censored class is handled
by the censored-class term in Stage 3's loss.*

**Robustness labels** — *purpose: check label reliability; systematic disagreement between definitions
is itself a finding (e.g. reactions that start late but peak strongly).*

$$
\hat L_{i,u}^{(\text{peak})}=\arg\max_{t\le H}\big|SAR_{u,t_0+t}\big|,
\qquad
\hat L^{(\text{halflife})}=\min\Big\{t:\ \textstyle\sum_{s\le t}|SAR|\ge\tfrac12\sum_{s\le H}|SAR|\Big\}
$$

*Purpose: the first is the day of the largest standardised reaction ("when it peaks"); the second is the
day by which half of the total absolute reaction within the window has accumulated ("when half the effect
is in"). The **Spearman rank correlation between the three definitions** is reported as a
label-reliability diagnostic.*

**Confound control** — *purpose: stop unrelated events or market moves from being mistaken for the
event's own reaction.*

- **Clean window:** require no other firm event in $[-g,H+g]$; report the drop rate.
- **Market-wide moves:** the FF3 market factor already removes broad moves; for residual cross-sectional
  correlation, report the inflation factor $\sqrt{1+(N-1)\bar r}$ where $\bar r$ is the average pairwise
  correlation of abnormal returns ($N$ events sharing a date) — a plain test over-rejects when events are
  clustered in calendar time.
- **Volatility spikes:** Patell standardisation (above); GARCH-based variance as robustness.
- **Pre-trend / anticipation test:** a significant reaction at $t<0$ means the market moved *before* the
  event — leakage, not lag-0; test it explicitly and record it rather than silently labelling.

---

## Stage 3 — Lag prediction model

*Goal: predict which lag day (or "no effect within $H$") each event–stock pair gets. This is a
classification over the lag classes.*

### 3.1 Input and output

**Input (per event–stock sample):**

- $c$ — event type (categorical, 20 classes) and its magnitude $m$
- $u$ — stock identity; in CMIN-US the ticker directly
- $P_{u,t}$ — the stock's recent price-window statistics around the anchor day (we already compute
  abnormal returns in Stage 2, so the price input is a small vector of those $SAR$ values rather than raw
  OHLC bars)

**Output (per sample):**

$$
\hat y\in\{1,2,\dots,H,\textsf{cens}\},
$$

a single class: the predicted lag day, or the "censored" class meaning no effect detected within the
$H$-day window. The model does **not** output a continuous number; it outputs a probability for each of
$H{+}1$ classes via a softmax over logits:

$$
\text{logits } z=(z_1,\dots,z_H,z_{\textsf{cens}}),
\qquad
\hat p_k=\frac{e^{z_k}}{\sum_{j=1}^{H+1}e^{z_j}},
\qquad k=1,\dots,H,\textsf{cens}.
$$

*Purpose: $\hat p_k$ is the predicted probability of class $k$. Softmax ensures the $H{+}1$ probabilities
sum to 1, with no further constraints. This is ordinary multiclass classification.*

### 3.2 Model structure

A small feed-forward network with three blocks:

1. **Event block** — one-hot/embedding of $c$ → vector $e_c$; concatenate magnitude $m$:
   $v_{\text{event}}=[e_c,\ m]$.
2. **Stock block** — one-hot/embedding of $u$ → vector $e_u$; concatenate the price-window summary
   $v_{\text{price}}$:
   $v_{\text{stock}}=[e_u,\ v_{\text{price}}]$.
3. **Fusion + head** — concatenate $[v_{\text{event}}, v_{\text{stock}}]$, pass through one hidden layer
   with ReLU, then a final linear layer to the $H{+}1$ logits $z$.

All blocks are **learnable**; the only parameters are the two embedding tables and the linear weights of
the fusion/head. The Bayesian-integral formulation from CausalStock is *not* implemented directly.
Instead, its practical equivalent is used: a **single graph tensor** that is also learned by gradient
descent. If a sparse/structured version is wanted, the graph can be estimated separately (e.g. by
counting how often type $c$ leads type $c'$ at lag $h$ in the training labels) and fed to the fusion as an
extra feature.

### 3.3 Learnable parameters

| Parameter | Shape | Role |
|---|---|---|
| $E_{\text{event}}$ | $20\times d$ | event-type embedding table ($d$ = embedding width, e.g. 32) |
| $E_{\text{stock}}$ | $N_{\text{stocks}}\times d$ | stock embedding table |
| $W_{\text{fuse}}$ | $d_{\text{in}}\times d_{\text{hidden}}$ | fusion hidden layer, $d_{\text{in}}=(d{+}1)+(d{+}\lvert v_{\text{price}}\rvert)$ |
| $b_{\text{fuse}}$ | $d_{\text{hidden}}$ | bias |
| $W_{\text{head}}$ | $d_{\text{hidden}}\times(H{+}1)$ | final logits layer |
| $b_{\text{head}}$ | $H{+}1$ | bias |

The graph tensor $\mathbf{G}$ (if used as a feature) is either a learned matrix or a separately estimated
matrix; it is **not** a variational posterior over graphs.

### 3.4 Training objective (loss)

Two label cases from Stage 2:

- **Observed lag** — $z\in\{1..H\}$: the true class is known.
- **Censored** — no crossing in $\{1..H\}$: we only know the true lag is $>H$, not its value.

Use the **cross-entropy** loss on observed cases, plus a **censoring term** on censored cases: for a
censored sample, the model should place probability on the censored class itself, i.e. on "no effect
within $H$". This is the *discrete survival* idea, but it reduces to ordinary classification because the
censored class is just one of the $H{+}1$ outputs:

$$
\mathcal{L}=-\sum_{\text{observed } i}\log \hat p^{(z_i)}_i
\;-\;\sum_{\text{censored } i}\log \hat p^{(\textsf{cens})}_i.
$$

*Purpose: the first sum rewards assigning high probability to the true lag; the second rewards assigning
high probability to the censored class. No special survival-function machinery is required.*

### 3.5 Optional graph regulariser

If a separate graph tensor $\mathbf{G}$ is trained, add a small sparsity/acyclicity penalty to keep it
interpretable. This is a *regularisation* choice, not a required part of the baseline model:

$$
R_{\text{graph}}=\lambda_{\text{sparse}}\|\mathbf{G}\|_1
+\lambda_{\text{dag}}\big(\mathrm{tr}\,e^{\mathbf{G}\circ\mathbf{G}}-K\big)^2
-\lambda_{\text{var}}\operatorname{Var}(\mathbf{G}),
\qquad
\mathcal{L}_{\text{total}}=\mathcal{L}+\rho R_{\text{graph}}.
$$

*Purpose: $\lVert\mathbf{G}\rVert_1$ shrinks weak edges to zero; the acyclicity term discourages directed
cycles; the variance term prevents collapse to a constant matrix. These terms are optional and only
matter if we want the learned graph itself as an inspectable output.*

---

## Stage 4 — Validation, uncertainty, leakage

*Goal: make the reported lag credible.*

**Uncertainty** — *purpose: the point estimate $\hat L$ is not the deliverable; its distribution is.*

**Bootstrap** the whole pipeline — resample events *and re-derive the labels inside each replicate*
(because the label is itself estimated, bootstrapping only the model would understate uncertainty) —
giving confidence intervals on $\hat L$ and on every predicted class probability; report per-edge
confidence intervals on $G_h[c_j,c_i]$; report the label distribution itself, since uniformity
is a finding.

**Placebos** — *purpose: prove the learned structure carries signal rather than fitting noise. The
learned $\mathbf{G}$ must beat all of these:* a placebo period $d_{-30..-1}$ where the average treatment
effect should be ≈0; random / reversed / degree-preserving permutations of $\mathbf{G}$; shuffled
event→stock assignment; and two mandatory baselines — always predicting the modal lag, and predicting a
random lag. A daily lag target may be near-irreducible (DeltaLag's lags are nearly uniform over 1–9
days), so beating a constant predictor is the minimum bar for claiming signal.

**Leakage audit** — *purpose: prevent future information from entering training, which inflates metrics
1.1×–6.5× (arXiv:2608.17223).* The 2×2 taxonomy (audit ratio × locked-test signal) separates "no leak, no
signal" from "leak, spurious signal".

- **Purged, embargoed, chronological splits:** train on earlier periods only; drop training examples
  whose label window reaches into the validation period (**purging**) and leave a gap (**embargo**) after
  the split boundary; size all gaps as $H+c\tau$ with $c\approx2$–$3$ ($H$ = label horizon, $\tau$ = typical
  event spacing).
- **Nested design (fixes G5):** the outer evaluation segment uses a fixed, non-graph horizon rule;
  graph-derived quantities are tuned only inside the inner loop — otherwise the lag structure selects its
  own evaluation target.
- **Cross-split stability of $\mathbf{G}$ (fixes G7):** re-estimate the structure per fold and report
  per-edge Spearman correlation between folds; a structure that only exists when fitted on the full
  stream is not a structure.
- **$c$- and $H$-sensitivity curves:** the label is a step function of the threshold $c$ and window $H$,
  so both must be swept and reported.
- **Censoring rate** as a headline number — it bounds the achievable label quality.
- **Test set consulted once:** hyperparameters on validation only; the test set touched exactly once for
  the final number.
