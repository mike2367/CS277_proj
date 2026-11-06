# Stage To-Do List — Event→Stock Time-Lag Prediction

**Document ID:** `todo_stages_26-10-09` · **Date:** 2026-10-09 · **Status:** planning checklist
**Pipeline:** `docs/archive/pipeline_design_causal_lag_26-10-09.md` · **Task framing:** `docs/causal_lag_structure.md` §0 · **Data:** `ref/data.md` §6

Legend: `[x]` done · `[ ]` open · **(depends on: …)** explicit dependency.

---

## Stage 1 — Event extraction and classification

- [ ] Confirm LLM API access (`LLM_API_KEY_FILE` / `OPENAI_API_KEY`); CMIN-US news is read from `data/CMIN-Dataset/CMIN-US/news/raw/*.csv` (columns: `date,time,ticker,name,title,summary,link`). **(blocker: environment)**
- [ ] Implement `load_news()` → per-ticker event stream with `(time, title, ticker)`.
- [ ] Build LLM prompt returning `(event_type ∈ {M1..G2,NONE}, magnitude ∈ [-10,10])` per headline, temperature 0.1, one JSON per row. Reuse the existing prompt in `CausalLagstock/src/phase1/llm_event_labeling.py`.
- [ ] Write results to `events.jsonl` — once, then reused by Stages 2–4.
- [ ] Human spot-check ~100 labels per event family (earnings, analyst, M&A, macro); if dominant-family accuracy is poor, revise prompt before training.
- [ ] Implement **session anchor** mapping: `a_i = min{d ∈ D_u : close(d) > τ_i}` using each stock's trading calendar; output `(a_i, t_0)` for every event.
- [ ] Emit final record `x_i = (c_i, τ_i, u_i, m_i)`; drop surprise/scope/novelty/credibility fields (deductive simplification in §1.1).
- [ ] **Milestone:** `events.jsonl` exists with session anchors, spot-check report written.

---

## Stage 2 — Lag measurement (the label)

- [ ] Load CMIN-US price bars (`data/CMIN-Dataset/CMIN-US/price/raw/*.csv`, `Date,Open,High,Low,Close,Adj Close,Volume`); build per-ticker daily return series.
- [ ] Estimate Fama–French 3-factor loadings `(α_u, β_u, s_u, h_u)` on a 120–250-day estimation window, **disjoint and gapped** before each event window.
- [ ] Compute abnormal returns `AR_{u,t}` and Patell-standardised `SAR_{u,t}` (forecast-error corrected).
- [ ] Implement **first-crossing label**: `L̂ = min{t ∈ {1..H}: |SAR| > c}` with statistical `c` (e.g. 1.96).
- [ ] Implement **censoring**: `censored` iff `max_{t≤H}|SAR| ≤ c`; never coerce to `H` or `0`.
- [ ] Compute robustness labels (peak-day, half-life) for the Spearman reliability diagnostic.
- [ ] Confound control: clean-window screening, market-wide clustering check (`sqrt(1+(N−1)r̄)`), pre-trend test.
- [ ] Output `lags.parquet` with `(event_id, stock, anchor, L̂, censored, SAR path, robustness labels)`.
- [ ] **Milestone:** report censoring rate + label distribution. If nearly uniform, stop and reassess viability.

---

## Stage 3 — Lag prediction model

- [ ] Build feature tensors from `events.jsonl` + `lags.parquet`: event type `c`, magnitude `m`, stock `u`, price-window summary `P_{u,t}`.
- [ ] Define label `z ∈ {1..H, cens}` from Stage 2 (`cens` = censored class).
- [ ] Implement small feed-forward model:
  - event block: embedding of `c` + magnitude
  - stock block: embedding of `u` + price summary
  - fusion + ReLU + head → `H+1` logits
- [ ] Softmax output over `H+1` classes; training objective = cross-entropy for observed lags + log-prob of censored class for censored.
- [ ] Train/validate with purged chronological splits (no random splits).
- [ ] Optional: train/analyze graph tensor `G` (per-lag, per-type-pair) as an extra feature; add sparsity/acyclicity regulariser only if the graph is an inspectable output.
- [ ] **Milestone:** baseline beats modal-lag and random-lag on the held-out temporal split; report class-wise accuracy/coverage.

---

## Stage 4 — Validation, uncertainty, leakage

- [ ] Bootstrap whole pipeline (resample events *and* re-derive labels) → CIs on `L̂`, per-class probabilities, and graph edges.
- [ ] Run placebos: placebo period, random/reversed/degree-preserving `G`, shuffled event→stock, constant-lag, random-lag.
- [ ] Purged + embargoed chronological splits; size gaps `H + cτ`, `c≈2–3`; lock test set (consult once).
- [ ] Nested design: fixed non-graph horizon rule in outer segment; tune graph quantities only inside.
- [ ] Cross-split stability of `G`: per-edge Spearman between folds.
- [ ] `c` and `H` sensitivity curves; report censoring rate as headline.
- [ ] **Milestone:** leakage-audit table (2×2), uncertainty intervals, all placebo/baseline comparisons.
