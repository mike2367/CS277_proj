# Stage 2 依赖图在 demo 中的落地方案

> Plan for adding the missing Stage 2 dependency graph `G=(V,A,T)` to `CS277_proj/demo/`, producing
> `demo/figures/fig_depgraph.png` from data the demo already has.
> Reference implementation for structure/artifacts: `CS173_proj/DirectionA/src/phase2/`
> (STACD → `causal_matrix` K×K, `lag_matrix` K×K, `best_graph.pt`, edge extraction, graph regularisers).
> Status: plan only, nothing built yet. Drafted after running the estimators on the real demo slice.

---

## 0. TL;DR

The module is straightforward (~220 lines, 1.5 days). **The open problem is not code, it is
identifiability**: I ran four estimators on the demo slice and the type-level lag graph `(A,T)`
is essentially *not recoverable* from 10 stocks × 4 years — the dense structure that a naive
pipeline produces is a news-volume artifact, and once you control for volume, 74 edges collapse
to 1, and that 1 edge is a labelling alias.

So the plan is built around that fact rather than around it:

1. Build the Stage 2 module with CS173-compatible artifacts (`causal_matrix`, `lag_matrix`, edge list).
2. Give the graph **its own placebo** — the same discipline that makes the label demo credible
   (block-bootstrap null + BH + news-intensity control + train-only fit).
3. Render a **"graph card"**: the estimated graph, its null envelope, and the volume-confound
   collapse side by side. The honest negative result *is* the deliverable, and it is a strong one —
   it explains why the full project needs 110 stocks and LLM-typed labels.
4. Ship the estimator so it runs unchanged at 110 stocks, where the same code yields a real graph.

If a visually dense graph is required for the talk, see §8 Option B/C — but be aware Option B
draws the taxonomy's mutual-exclusion structure, not propagation.

---

## 1. Goal & non-goals

**Goal.** A visualization that (a) shows the Stage 2 object `G=(V,A,T)` on demo data, (b) is
consistent with the demo's existing data and narrative, (c) states honestly what is and is not
identified, and (d) is the exact code path the full project will reuse.

**Non-goals.** No neural network (the demo's stance is "no trained models"; STACD is Phase 4 work
and CS173's own README reports the learned graph did not help downstream). No new data acquisition.
No changes to `labels.parquet` — the graph must not be allowed to touch label construction (G7).

---

## 2. What the demo already has (verified)

| Item | Value |
|---|---|
| `data/events.parquet` | 225,013 deduped events, 10 tickers, 2018-01-02 → 2021-12-31, 1,008 trading days |
| typed events | 68,354 = **30.4%**; `Z0` (Other) = 156,659 = 69.6% |
| node set `V` | **21 codes** + Z0: C1–C6, M1–M3, R1–R3, K1–K3, F1–F2, G1, O1–O2, P1 |
| distinct typed (ticker, day, type) | 33,725 ticker-days |
| `data/labels.parquet` | 7,696 (ticker, anchor_date) rows, 93.1% typed, 194 detected intervals |
| `data/prices.parquet` | 10 × 1,008 calendar (defines the trading-day index) |
| `data/sector_map.csv` | 110 rows, unused in demo so far |
| libraries present | networkx 3.1, torch 2.4.1, scipy 1.11, sklearn 1.4 (no new deps needed) |

Per-type daily prevalence (% of 10,080 ticker-days), the support constraint:

```
C3 41.2  R2 31.6  M1 31.2  M3 28.5  M2 24.4  G1 23.6  C1 20.0  P1 19.4  F1 18.4
R1 18.0  C2 14.4  K3 11.3  R3 11.0  O1 10.9  C6 10.4  O2 7.6  F2 4.4  K1 4.3
K2 2.1   C5 1.2   C4 0.6
```

Four codes (C4 73 events, C5 187, K2 344, K1 582) are too rare for any per-pair estimate.

**Consistency with the label pipeline:** observation window `H = 10` trading days, seed 277,
trading-day clock from `prices.parquet`. The graph's lag axis is the same axis as `T_on/T_off`.

---

## 3. The hard finding: what four estimators actually return

All measured on this slice with seed 277. This section is why the figure is designed the way it is.

**(i) Raw lagged co-occurrence lift is dominated by rare-type noise.**
Top of 21×21: `C4→K2` lift 4.61 (source support 61 days), `C5→K2` 3.92, `C4→O2` 2.86. Sign and
magnitude are meaningless; they are small-count ratio blow-ups. → needs support floor + shrinkage.

**(ii) A circular-shift permutation null is too conservative.**
News is clustered (COVID, earnings seasons). Circularly shifting within a ticker still aligns
cluster-with-cluster by chance: null median max-lift 1.60, p90 2.24, max 4.74 — as large as the
strongest observed edge. → use a day-block bootstrap, not a point-shift null.

**(iii) Panel regression with ticker+day fixed effects, max over lags: nothing survives.**
19 codes, two-way-demeaned daily indicators: `max|r| = 0.062` against a block-bootstrap null
p95 = 0.031; **BH q=0.05 → 1 edge** (`M2→O2`, lag 9d, hugging the 10-day boundary). At 10 families:
BH → 0. Window stability is poor (family rank r = 0.45, top-20 Jaccard 0.38).
The max-over-10-lags statistic also burns 10 degrees of freedom for nothing.

**(iv) Cumulative distributed-lag (one test per pair, all 225k events, day FE): dense — and fake.**
**BH-significant: 188 of 342 ordered pairs** (the shipped estimator, a joint distributed-lag
regression with one test per pair, gives **74 of 420**). But the tell-tales are unmistakable:

- 99% of edges are **positive**, and `mean|A_uv − A_vu| = 0.016` → the matrix is symmetric.
  A directed graph with `G1→R2` (z=5.9) and `R2→G1` (z=4.9) at the same strength is a shared
  factor, not propagation.
- The shared factor is **news volume**: busy days make every type rise together.

**Add one control — residualise each type indicator on log(1+#events) for that ticker-day — and:**

| estimator | FDR-significant edges |
|---|---|
| day FE only, summed per-lag $r$ | 188 of 342 |
| day FE only, joint distributed lag (shipped) | **74 of 420** |
| **shipped + news-intensity control** | **0 of 420** |
| 10-family, + intensity control | **0** |

With the joint distributed-lag estimator the count goes to zero outright, and the largest
controlled |z| (3.47) still sits below the BH threshold (3.67) — so there is not even a
labelling alias left to report.

**(v) Why co-occurrence graphs are structurally invalid on this slice.**
`event_types.py` assigns exactly one type per headline by priority first-match, so the number of
distinct types on a ticker-day is capped by the number of headlines. Cochran–Mantel–Haenszel
stratified by day therefore returns **all OR < 1** (range 0.03–0.47, e.g. `Earn–MA` OR 0.47,
z=33): types *crowd each other out*. The graph is dense and highly reproducible (r(log OR) = 0.92
across 2018-19 vs 2020-21) yet describes annotation mechanics, not markets. This is exactly the
kind of structure CS173's STACD absorbed silently into its attention matrix.

**(vi) The entity layer does not rescue it at demo scale.**
242k mentions, but only 10 owner tickers: BA is never co-mentioned (all-zero row), and the largest
lifts are rare-pair noise (`XOM–PFE` 20.8, `JPM–XOM` 13.3). Sector alignment fails on the demo pool
(mean lift 2.62 same-sector vs 2.90 cross-sector) because mention sets resolve against the full
110-name dictionary while only 10 are `V`. Stable (r = 0.81) but not meaningful as a 10-node graph.

**Conclusion.** At demo scale the only defensible reading is: *the type-level lag graph is not
identified from 10 stocks; the strongest thing we can recover is (a) news-volume co-movement and
(b) within-family labelling aliases.* The figure must say this, and §8 Option B is the only way to
draw a full graph — at the cost of claiming annotation structure as dependency.

---

## 4. Recommended design

### 4.1 Module spec (`demo/src/graph/graph_pipeline.py`, ~220 lines)

```
1. panel()      -> X[ticker, day, code] binary, from events.parquet
                  - typed codes only (Z0 dropped, share reported)
                  - dedup (ticker, anchor_date, event_code)
                  - calendar from prices.parquet (1,008 days)
                  - intensity[ticker, day] = log1p(#events of any type)
2. prepare()    -> residualise each slice on intensity, then two-way demean (ticker, day), z-score
3. lagstat()    -> r_uv(l) = corr(x_u,t , x_v,t+l), l = 1..H ; A=|r|max, T=argmax, sign(r)
4. null()       -> B=400 circular day-block bootstrap (block=10) -> per-pair mean/sd of the
                   same max-over-lags statistic   (the graph's "placebo")
5. select()     -> z=(A-mu)/sd, one-sided p, BH q=0.05 over K(K-1) ordered pairs,
                   support floor: flag if #{days u=1} < 200
6. diagnostics()-> edge counts for 4 estimator variants + 2 node sets (§3 table),
                   symmetry/asymmetry, sign balance, window stability
7. write()      -> data/graph_A.npz, data/graph_edges.csv, data/graph_meta.json
```

Key choices, each justified in §3: day-block bootstrap (not circular shift), intensity control
(not day FE only), support floor (not raw lift), BH (not top-k), max-over-lags for `T` but the
*replication* check as the primary evidence for an edge.

### 4.2 G5/G7 discipline (this is a contribution, not overhead)

The gaps doc's sharpest criticism is that the demo has **no split discipline at all**. Stage 2 is
the natural place to introduce it:

- `demo/data/split.json` — `{"train": ["2018-01-02", "2019-12-31"], "test": ["2020-01-02", "2021-12-31"]}`,
  matching `predict.py`'s existing 2018–19 / 2020–21 convention. Reusable by Phase 1/3 later.
- Estimation reads **only** training-window rows; assert `max(anchor_date) <= train_end`.
- `graph_pipeline.py` **never imports/reads `labels.parquet`** (hard assertion + a one-line test),
  so the graph cannot leak into label selection (G7).
- 2020–21 is used **read-only** for the replication check: of the edges passing FDR on train,
  how many reproduce (same sign, p<0.05) on test. Report as a headline number.
- Fig caption states: “fit on 2018–19 only; 2020–21 used for replication assessment only”.

### 4.3 Artifacts (CS173-compatible)

`data/graph_A.npz`: `causal_matrix` (K×K float), `lag_matrix` (K×K float), `adjacency_raw` (K×K),
`nodes` (K,), `null_mean`, `null_sd`, `support`, `z` — the first three are byte-compatible in shape
and name with CS173 `best_graph.pt`, so a future Stage 3 can load either.

`data/graph_edges.csv`: `source,target,A,T_days,z,p,bh_pass,n_source_days,replicated_test,note`.

`data/graph_meta.json`: estimator params (H, B, block, q, support floor), split dates, panel sizes,
Z0 share, all §3 diagnostics, and `"identifiable": false` with the reason string — machine-readable
honesty so the number cannot drift from the claim later.

---

## 5. The visualization: `figures/fig_depgraph.png`

2×2 grid, 11×8.5 in, dpi 150, same matplotlib idioms as `make_figures.py` (grey band, `#1864ab`
/ `#2b8a3e` / `#c92a2a` palette). Title: *“Stage 2 dependency graph — estimated, then stress-tested”*.

**(a) Node-link, top-left — the graph itself.**
21 code nodes on a family arc (C, M, R, K, F, G, O, P), node size ∝ √event count, node edge colour
= family. Draw FDR survivors solid: width ∝ A, colour ∝ T (viridis 1→10 d), arrowheads showing
direction, `T` printed on the 3 strongest. Non-significant edges are **not** drawn; a corner note
reads `n.s. edges hidden: 346/420`. The shipped figure goes further and draws the same node set
twice: panel (a) with day FE only (74 arrows) and panel (b) after the volume control (**no arrow at
all**). The empty panel is the result, not a rendering failure.

**(b) A and T heatmaps, top-right — the matrices.**
A 21×21 heatmap, n.s. cells masked white; `T` annotated as text inside significant cells only.
Right-hand twin heatmap for `T`, drawn only where A is significant. This is the CS173 artifact made
legible (CS173 saved these matrices and never plotted them).

**(c) The placebo panel, bottom-left — observed vs null.**
Scatter of all K(K−1) pairs: x = null p95 of the statistic, y = observed |A|; 45° line; points above
the line coloured, below grey. Annotates `edges passing BH: n / 420`. This is the direct analogue of
`fig_placebo.png` — same rhetorical move, applied to the graph.

**(d) The volume-confound collapse, bottom-right — why (a) is sparse.**
Grouped bars: `#FDR-significant edges` for {day FE only: 74, + intensity: 0, 10-family + intensity: 0},
with the symmetry diagnostic printed alongside (`mean|A−Aᵀ| = 0.016`, `99% positive`). This panel is
the one that makes the negative result credible instead of looking like a weak implementation.

Optional inset in (a): lag profile `r_uv(l)`, l=1..10, for the surviving edge — shows a flat profile,
i.e. no lag structure to speak of.

**Presenter line (≤25 s).** “Stage 2 gives the graph its own placebo: I bootstrap day blocks to get a
null for every type pair, and I control for how much news the ticker got that day. Under a null-only
comparison the graph looks dense — 74 edges — but that is shared news volume: the matrix is
symmetric and 99% positive. Add the volume control and one edge survives, and it is a labelling
alias. Ten stocks cannot identify a 21-node lag graph; the same estimator on 110 stocks and
LLM-typed labels can. Here is exactly what changes.”

---

## 6. Work breakdown

| Step | Work | Output | Acceptance |
|---|---|---|---|
| **D5.1** (0.25 d) | `panel()` + `prepare()` + `split.json`; assert no test rows, assert no labels import | `graph_pipeline.py` part 1 | panel shapes = 10×1,008×21; 33,725 typed ticker-days reproduced; split assertion fires when violated |
| **D5.2** (0.5 d) | `lagstat` + day-block bootstrap + BH + support floor + all 4 robustness variants | `graph_A.npz`, `graph_edges.csv`, `graph_meta.json` | deterministic under seed 277; reruns in <60 s; §3 numbers reproduced within MC error (74/0/0 of 420) |
| **D5.3** (0.4 d) | 4-panel figure, human eye check at 1/3 page | `figures/fig_depgraph.png` | every drawn edge annotated with (A,T,z); captions state fit window and n.s. count; no clipping |
| **D5.4** (0.2 d) | `app.ipynb` §5 (1 md + 2 code cells), `PRESENTER.md` line, `PLAN.md` D5 row, gaps doc Stage 2 row | notebook + 3 docs | notebook executes end-to-end via nbconvert; figure path resolves |
| **D5.5** (0.15 d) | replication check + write the number into `graph_meta.json` and the figure | headline number | reported even if 0/1 |

Total ≈ **1.5 days**. Everything runs CPU-only in <1 min; no new dependencies.

---

## 7. Scaling to the full project (what has to change, and what doesn't)

The estimator code path is unchanged; only the panel grows.

| | demo | full project | effect on power |
|---|---|---|---|
| tickers | 10 | 110 | ticker-days 10,080 → 110,880 (11×) |
| events | 225k | 872k | typed share 30.4% → ~100% (LLM labels) |
| nodes | 21 codes (+70% Z0) | 20-class, near-full coverage | removes the `Z0` hole |
| per-pair SE | — | ÷3.3 | a true r = 0.05 (z≈2 here) becomes z≈7 |

Crucially, LLM labelling also **removes the crowding-out artifact** (§3-v): once a headline can
carry more than one type, the mechanical `OR < 1` structure disappears and daily presence stops
being a fixed budget. That is the single most important reason the full project's graph will be
interpretable and the demo's is not — worth saying out loud in the talk.

Two optional power adds, cheap to try at demo scale:
`(a)` use event *counts* with a Poisson log-link and ticker-day exposure, instead of binary presence;
`(b)` estimate `A` on the 21-code level but draw/aggregate at 10 families (better power, less readable).

---

## 8. Decision menu (pick one before coding)

**Option A — recommended: “graph card + placebo”.** As specified in §5. Honest, consistent with the
demo's existing selling point, and it *adds* the G5/G7 infrastructure the gaps doc says is missing.
Risk: the presenter must be comfortable saying “not identifiable at this scale” on a graph slide.

**Option B — “descriptive co-occurrence graph”.** Draw the day-stratified co-occurrence graph
(`OR`, CMH). It is dense (88 significant family edges) and beautifully stable (r = 0.92 across
windows), so it *looks* like a result. But all ORs are < 1 (mutual exclusion of the priority ladder),
so the caption would have to read “types crowd each other out within a headline budget”, which
undercuts rather than supports the Stage 2 story. Cheap (0.5 d) and visually full.

**Option C — “top-k with uncertainty”.** Draw the 30 strongest edges by `A` regardless of
significance, opacity ∝ (1−p), banner “n = 10 stocks; edges provisional”. Visually convincing,
statistically defensible *if* the banner is unmissable, and it interpolates between A and B.

**Do not do:** raw lagged lift over the full 21×21 with no support floor, no null, no intensity
control, threshold “1.5”. It produces a dense, symmetric, all-positive graph that is pure news
volume — and it is the exact failure mode CS173's learned matrix exhibited.

---

## 9. Files touched

```
demo/src/graph/graph_pipeline.py          new  ~220 lines
demo/src/figures/make_figures.py            +1 block (fig_depgraph) or new demo/src/figures/make_graph_figure.py
demo/data/split.json            new
demo/data/graph_A.npz           new  (causal_matrix, lag_matrix, adjacency_raw, nodes, null_*, z, support)
demo/data/graph_edges.csv       new
demo/data/graph_meta.json       new  (params, diagnostics, identifiable=false + reason)
demo/figures/fig_depgraph.png   new
demo/app.ipynb                  +1 markdown, +1 code cell (section 5)
demo/docs/PRESENTER.md               +1 line (~25 s)
demo/docs/PLAN.md                    +D5 row in the step table
demo/docs/demo_vs_project_gaps.md    Stage 2 row: "—” → "D5: estimator + graph card; demo-scale identifiability negative, ships code path for 110"
```

---

## 10. What actually shipped (2026-11-23)

Implemented as `demo/src/graph/graph_pipeline.py` + `demo/src/figures/make_graph_figure.py`, executed end to end:

- estimator: distributed-lag panel regression (lags 1..H pooled over ticker-days), day FE +
  news-volume control, day-block bootstrap null (B=400, block=10, seed 277), BH q=0.05;
  `A = |sum_l beta_l|`, `T = sum_l l|beta_l| / sum_l |beta_l|`
  (`T` therefore means "typical delay", not "peak-lag");
- nodes: 21 typed codes (C4/C5 flagged, <200 support days); 420 ordered pairs;
- **result: 74/420 pass with day FE only, 0/420 after the volume control, 0/0 replicate out of
  sample.** `graph_meta.json` records `"identifiable": false` with the reason string;
- figure: two node-link graphs (dense -> empty), the A matrix, the z-collapse scatter, and the
  identifiability bars; notebook section 5 and `PRESENTER.md` updated;
- runtime: ~40 s CPU, no new dependencies, notebook re-executed clean.
