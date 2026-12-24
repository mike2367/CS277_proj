# LagHurdle

LagHurdle forecasts abnormal return intervals at each market opening. The final study covers 87 issuers and 42,804 test stock-days in 2022–2023.

[Read the report](report/main.pdf)   /   [Follow the pipeline](docs/pipeline.md)   /   [Browse the figures](docs/figures/)   /   [Inspect the fitted graph](docs/figures/graph/circular.png)

## Inspect the graph

Open [the gallery](docs/figures/index.html) locally in a browser. Choose a recipient or click its ticker on the circle to inspect all eight incoming sources, their normalized weights and their delays. The static [labeled graph](docs/figures/graph/labeled_sources.png) shows one source per recipient. The [edge table](results/graph/edges.csv) contains all 696 links.

## Repository layout

| Location | Contents |
|---|---|
| [Report](report/) | LaTeX source, bibliography, compiled paper and the six selected figures |
| [Documentation](docs/) | Mathematical pipeline, full figure gallery, proposals, presentation materials and earlier plans in `history/` |
| [Study inputs](data/external/stage1/) | Daily prices, SEC filings, company metadata and headlines |
| [Filing audit](data/audits/edgar_checks.csv) | Acceptance times, opening dates and SEC links for 18 filings |
| [Benchmark](results/benchmark/metrics.json) | Model scores, uncertainty estimates, subgroups, sensitivity analysis, input hashes and software versions |
| [Graph](results/graph/) | Issuer attributes and directed links |
| [Diagnostics](results/diagnostics/) | Monthly rates, interval counts, intensity bins, case forecasts and daily alert rankings |
| [Source](src/tasks/anomaly_interval/) | Data preparation, estimation, evaluation and figure generation |
| [Tests](tests/) | Forecasting, data integrity and earlier project checks |
| [Demo](demo/) | Earlier CMIN-US demonstration with a different universe |

The report uses a subset of the documentation figures. Shared images have identical relative paths and contents in both figure directories.

## Reproduce the study

Run these commands from the repository root with Python 3.11. The benchmark runs offline on CPU after dependency installation.

```bash
python -m pip install -r requirements-final.txt
python -m pytest tests -q
python -m src.tasks.anomaly_interval.run_journal_benchmark --out output/laghurdle
```

Choose a new output directory for each fit. The run saves split tables, predictions, the benchmark summary, graph tables, diagnostics and plots there. To evaluate the saved forecasts again, run the following command with the same directory.

```bash
python -m src.tasks.anomaly_interval.final_evaluation output/laghurdle
```

Compare `output/laghurdle/benchmark/metrics.json` with the published benchmark. Software and numerical differences can affect fitted trees, neural scores and daily rankings.

## Refresh the published figures

Run `python -m src.tasks.anomaly_interval.final_figures` to redraw the 28 plots and offline gallery from the tables in `results/`. The command reads the figure references in `report/main.tex` and copies the selected plots to `report/figures/`. To compile the paper, run these commands in `report/`.

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Optional CMIN-US checks

Six integration tests require earlier study data. They skip when the local tables and sector map are absent. To build those tables from the extracted `data/CMIN-Dataset/CMIN-US/` files and the 110-ticker map in `demo/data/sector_map.csv`, run the following commands from the repository root.

```bash
python -m src.tasks.anomaly_interval.prepare_legacy
python -m pytest tests -q
```
