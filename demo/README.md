# Graph analysis

Run these notebooks top-to-bottom with the `languageM` environment:

- [Analysis](../src/notebooks/analysis/anomaly_interval.ipynb): circular graph and case studies.
- [Baselines](../src/notebooks/baselines/anomaly_interval.ipynb): saved metrics and model comparison.

Plotting code and settings live directly in the notebooks. Both read the compact, frozen [figure inputs](../data/graph_experiment/figures.json), display results inline, and save 400-dpi PNGs.

`output/graph_experiment/` contains only `circular_graphs.png`, `cases.png`, and `baseline_comparison.png`. Other generated artifacts, including checkpoints, were moved to managed recycling. Model inference requires restoring or regenerating those artifacts; figure regeneration is independent of them.

The 2021 scores are reused research results. Retained graph links are construction inputs, and case distributions condition on an anomaly.

`app.ipynb` remains the older 10-stock, 21-event-type demo and writes to its own `data/` and `figures/` folders.

---

# CausalStock-AI Demo (`app.ipynb`)

One differentiated piece of the v3 pipeline, end to end on a 10-stock slice of CMIN-US:
**placebo-calibrated anomaly-interval labels → event-type dependency graph → figures**.
No trained models; credibility comes from calibration, not from fitting.

## Layout

```
demo/
├── app.ipynb                     entry point: rebuilds everything, shows the 6 figures
├── src/
│   ├── data/build_data.py        D0  slice 10 tickers, dedup news, UTC->ET anchoring
│   ├── events/event_types.py     Stage 1  21-code taxonomy, entities, magnitude, scope
│   ├── labels/label_pipeline.py  Phase 2  normal-return model, ZCAR, placebo theta/ell, intervals
│   ├── baseline/predict.py       D2  event-type conditional profile (4-head model placeholder)
│   ├── graph/graph_pipeline.py   Stage 2  G=(V,A,T): distributed-lag panel, block-bootstrap null, BH
│   └── figures/                  all plots (case studies, placebo, types, intervals, graph, taxonomy)
├── data/                         artifacts (parquet/csv/npz/json) - rebuildable, gitignored (92 MB)
├── figures/                      generated PNGs
└── docs/                         PLAN, gaps vs full project, Stage 2 design, 3-minute script, log
```

## Run

```powershell
cd demo
python app.ipynb            # or open it and Run All (~2 min, rebuilds data/ and figures/)
```

Single steps, in order (each is standalone, paths are resolved from the file location):

```powershell
python src/data/build_data.py
python src/events/event_types.py
python src/labels/label_pipeline.py
python src/baseline/predict.py
python src/graph/graph_pipeline.py
python src/figures/make_figures.py
```

## What it establishes

| | result |
|---|---|
| placebo calibration | per-stock theta in [3.46, 4.76], ell = 2 days, realised false-positive rate 2.4% vs target alpha = 5% |
| labels | 7,696 (ticker, day) events → 194 anomaly intervals (2.5%), onsets spread over days 1–9 |
| event types | 21 codes / 10 families, 68,354 of 225,013 headlines typed (30.4%); detection rate varies 9x across types |
| Stage 2 graph | 74 of 420 ordered pairs pass FDR with day fixed effects only, **0 of 420** once news volume is controlled — the demo slice cannot identify a 21-node lag graph, and `data/graph_meta.json` says so |

## Provenance

Inputs are read from `../data/CMIN-Dataset/CMIN-US` (news TSV + price CSV). Everything under
`data/` and `figures/` is reproducible from source with the commands above; seeds are fixed
(277) and the notebook was executed end to end.

See `docs/demo_vs_project_gaps.md` for what this deliberately leaves out versus the full
proposal, and `docs/PLAN_stage2_graph.md` for the graph's estimator and its negative result.
