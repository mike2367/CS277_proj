# CS277_proj

Research code for the CS277 project. Layout follows the `SI364_proj` convention: source under `src/`, data under `data/`, run output under `output/`, documents under `docs/`.

Two rules shape the tree:

- **Code is named for the research task**, never for a person, member, or slide number.
- **Presentation exports and Marp source live in `docs/presentation/`**, with image assets in `docs/presentation/imgs/`.

## Layout

```
CS277_proj/
├── src/
│   ├── tasks/
│   │   └── rfc_bench/                  # RFC-BENCH Task 1 work
│   │       ├── llm_client.py           # OpenAI-compatible client (env-configured)
│   │       ├── prompts.py              # pre-registered prompt variants E1..E6
│   │       ├── detection_experiments.ipynb  # LLM results, category plots, dry-run configuration
│   │       ├── evaluate_detection.py       # batch execution, parser and metrics
│   │       ├── reconstruct_pairs.py    # rebuild originals from released URLs
│   │       ├── surface_analysis.ipynb      # surface controls with executed tables and charts
│   │       ├── surface_baselines.py        # reusable estimators called by the notebook
│   │       ├── presentation.py             # verified Marp source and chart generator
│   │       ├── release_probe.py         # category signal in the release alone
│   │       └── figures.py               # paper-figure renderer for a deliverable
│   └── utils/
│       └── paths.py                    # data / runs / results roots + .env loader
├── data/                               # gitignored
│   └── rfc-bench/{release,cache}/, pairs.jsonl
├── output/detection/261106-calibrated-semantic-detection/ # latest results only
├── docs/
│   ├── pipeline_design_26-11-06.md     # ACTIVE spec: RFC-BENCH Task 1
│   ├── causal_lag_structure.md         # task framing for the archived design
│   ├── archive/                        # superseded records, original dates
│   ├── issues_26_11_06.md              # private register (gitignored)
│   └── todo_26_11_06.md                # private checklist (gitignored)
├── doc/prompts/                        # run prompts and briefs (gitignored)
└── README.md
```

## Paths and credentials

`src/utils/paths.py` resolves `DATA`, `RFC_DATA`, `RUNS` (`output/detection/261106-calibrated-semantic-detection`, override with `CS277_RUNS`) and the legacy paper-package `RESULTS` (`../pre-26-11-10/member3`, override with `CS277_RESULTS`). The current experiment deck is always generated in `docs/presentation/`. It also loads the gitignored `.env`, which supplies `DEEPSEEK_BASE_URL`, `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL`.

## Running

```bash
# rebuild pairs from the released URLs (network; cached HTML is reused)
python src/tasks/rfc_bench/reconstruct_pairs.py --limit 1000

# evaluate a prompt variant; print summary, then dispose of temporary outputs
python src/tasks/rfc_bench/evaluate_detection.py --variant semantic_consistency --threshold 0.20 --concurrency 4

# explore and recompute surface controls with inline figures
jupyter lab src/tasks/rfc_bench/surface_analysis.ipynb

# inspect saved LLM experiments and configure the evaluator (dry-run by default)
jupyter lab src/tasks/rfc_bench/detection_experiments.ipynb

# rebuild the current Marp presentation and its imgs/ assets
python -m src.tasks.rfc_bench.presentation
```

## Final result — 6 November 2026

**The calibrated semantic detector exceeds the 65% strong-score target on both evaluations.** It examines direction, numerical constraints, intensity/grammar and causal relations, then applies a threshold of 0.20 fitted on 638 development items from seven tickers. It receives one paragraph, no original, no category label and no retrieval; it is development-calibrated rather than zero-shot.

| Frozen evaluation | Items | Concurrent original control | Calibrated detector | Gain |
|---|---:|---:|---:|---:|
| Historical held-out tickers | 962 | 64.76% | **68.61%** | +3.85 points |
| Fresh confirmation: 62 unused tickers | 800 | 63.38% | **68.25%** | +4.875 points |

Both have zero invalid responses; all items are length-matched. The fresh confirmation also meets the stricter +4-point/all-category promotion rule. The historical held-out comparison does not: Numerical and Flipping decline slightly. The 95% paired ticker-bootstrap accuracy intervals are 66.06–72.68% and 66.11–70.57%, respectively; these describe this constructed corpus.

The diagnosed issue was asymmetric detection: historical E1 accepted 89.25% of originals but caught only 37.25% of edits. Semantic checks improve the raw score; development-only threshold fitting reduces false negatives. The fresh test was constructed once after freezing the prompt/threshold, with unchanged rules and no score-based filtering. Both evaluations and the uncalibrated ablation remain in the report.

Limits: isolated plausible numerical edits can remain unidentifiable, and rule-built edits lack independent expert validity review. This is not a published RFC-BENCH reproduction or evidence of broad factual reliability. Earlier six-prompt comparisons, surface controls and the interrupted E5 result remain aggregate context in the summary/notebooks; their raw trial folders are discarded.

The current presentation is `docs/presentation/RFC-BENCH_task1_deck.pptx` (15 slides), exported with Marp. The same folder contains its editable Markdown, PDF/HTML, speaker notes and verified metrics. PNG/SVG assets live in `docs/presentation/imgs/`; original/edited keywords remain highlighted.

## Offline verification and presentation

Use Python with NumPy, pandas, SciPy, scikit-learn, matplotlib and Jupyter. The verified local interpreter is `C:\Users\fer20\anaconda3\python.exe` (scikit-learn 1.4.2). Both notebooks include executed outputs. Surface analysis recomputes full and matched-subset baselines; detection experiments validate saved results and preview the two-call protocol.

```bash
python -m unittest discover -s tests -v
jupyter lab src/tasks/rfc_bench/surface_analysis.ipynb
jupyter lab src/tasks/rfc_bench/detection_experiments.ipynb
python -m src.tasks.rfc_bench.presentation
python -m src.tasks.rfc_bench.verify_paper_numbers
```

The notebooks default to offline work. `surface_baselines.py` contains shared testable functions, not a separate command-line experiment. Its notebook keeps derived results and figures inline. `evaluate_detection.py` is the clearly named batch entry point; its notebook keeps `RUN_MODEL = False` by default. Failed calls remain invalid JSONL rows so rescoring preserves their denominator.

The presentation builder checks item identities and generates the Marp Markdown, charts, notes and evidence manifest. Export from this repository with Marp CLI (Node.js and Edge/Chrome required):

```bash
npx @marp-team/marp-cli@4.5.1 docs/presentation/RFC-BENCH_task1_deck.md --html --allow-local-files --pptx
npx @marp-team/marp-cli@4.5.1 docs/presentation/RFC-BENCH_task1_deck.md --html --allow-local-files --pdf
```

## Which result to use

Open `output/detection/261106-calibrated-semantic-detection/results.md`. Use `detection_experiments.ipynb` for calibration, comparison, error and uncertainty plots.

The dated folder contains only:

- `results.md`: final findings, acceptance decisions and category trade-offs.
- `summary.json`: frozen protocol, development aggregates, both test summaries and earlier comparison aggregates.
- `predictions.jsonl`: final candidate decisions and concurrent original-control decisions, distinguished by `evaluation_set`.

The fresh confirmation input is `data/cmin-pairs/confirmation-261106.jsonl`; its deterministic constructor is `build_pairs_cmin.confirmation_pairs`. Existing data remain unchanged. Do not pool the two test sets into a replacement headline metric.

## Output retention

Follow SI364's task/date/descriptive-result convention: `output/detection/YYMMDD-method-description/`. Keep only the selected final delivery. Experiment execution uses a system temporary directory and disposes of raw outputs by default; explicitly retain a selected delivery with `--output-dir`. Figures and exploration stay in notebooks. No timestamped trial folders, audits, search downloads, scratch scripts/logs or QA renders survive completion; diagnostic handoffs require an explicit user request.
