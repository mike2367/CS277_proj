# LagHurdle

The final report uses 87 issuers and 42,804 test observations. [Read the report](main.pdf) or inspect the [results](results.json).

## Run the benchmark

Run these commands from the repository root in a Python 3.11 environment. The benchmark uses the four CSV inputs in `data/external/stage1/` and runs offline on CPU once dependencies are installed.

```bash
python -m pip install -r requirements-final.txt
python -m pytest tests -q
python -m src.tasks.anomaly_interval.run_journal_benchmark --out output/laghurdle
```

Choose a new output directory for each fit. The command writes the data hashes, split tables, model predictions, sensitivity checks, `results.json` and figures there. To repeat the evaluation from saved predictions, run the following command with the same directory.

```bash
python -m src.tasks.anomaly_interval.final_evaluation output/laghurdle
```

Compare the new summary with `report/results.json`. The run records package versions and seeds. Floating-point differences can change fitted trees, neural forecasts and alert rankings. The filing audit in `edgar_checks.csv` links 18 observations to SEC records.

## Optional CMIN-US tests

Six integration tests use the earlier CMIN-US data. They skip when the local inputs have not been prepared. With the original `data/CMIN-Dataset/CMIN-US/` archive extracted and the 110-ticker sector map in `demo/data/sector_map.csv`, run these commands.

```bash
python -m src.tasks.anomaly_interval.prepare_legacy
python -m pytest tests -q
```

## Refresh the figures

Run `python -m src.tasks.anomaly_interval.final_figures` from the repository root to regenerate all six plots from `report/results.json` and copy identical images to `docs/figures/`.

## Compile the report

In `report/`, run pdfLaTeX, BibTeX and two more pdfLaTeX passes. The LaTeX source uses the figures in this directory.

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
