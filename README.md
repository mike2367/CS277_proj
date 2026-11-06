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
├── output/detection/261106-direct-paragraph-classification/ # latest results only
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

`src/utils/paths.py` resolves `DATA`, `RFC_DATA`, `RUNS` (`output/detection/261106-direct-paragraph-classification`, override with `CS277_RUNS`) and the legacy paper-package `RESULTS` (`../pre-26-11-10/member3`, override with `CS277_RESULTS`). The current experiment deck is always generated in `docs/presentation/`. It also loads the gitignored `.env`, which supplies `DEEPSEEK_BASE_URL`, `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL`.

## Running

```bash
# rebuild pairs from the released URLs (network; cached HTML is reused)
python src/tasks/rfc_bench/reconstruct_pairs.py --limit 1000

# evaluate a prompt variant; print summary, then dispose of temporary outputs
python src/tasks/rfc_bench/evaluate_detection.py --variant zero_shot --concurrency 4

# explore and recompute surface controls with inline figures
jupyter lab src/tasks/rfc_bench/surface_analysis.ipynb

# inspect saved LLM experiments and configure the evaluator (dry-run by default)
jupyter lab src/tasks/rfc_bench/detection_experiments.ipynb

# rebuild the current Marp presentation and its imgs/ assets
python -m src.tasks.rfc_bench.presentation
```

## Current state

Verified recovery, 2026-11-06:

- Primary data: **800 accepted CMIN pairs**, 200 per category, 41 tickers, built by `rules-v1`. The 87 reconstructed RFC pairs are historical continuity only.
- E1 on all 1,600 items: **0.6325** accuracy and length-matched accuracy, 0 invalid, macro-F1 0.6059, MCC 0.3102.
- Matched 400-item ladder: E1 **0.6300**, E2 0.5850, E3 0.6000, E4 0.6050, E5 **0.6450**, E6 0.4975. All have 0 invalid. **No variant promoted**: E5 gains 0.0150, below 0.04, with mixed category direction.
- Corrected surface controls fit vocabulary, IDF and scaling within each training fold, then pool out-of-fold predictions. On 1,600 items: lexical **0.6950**, style **0.5144**, combined **0.6800**. On the same 400-item ladder: lexical **0.6600**, style **0.5125**, combined **0.6275**. These are supervised diagnostics, not zero-shot comparisons. Earlier global-preprocessing/fold-mean figures are superseded.
- E5 extension is **interrupted**: 1,362 saved / 1,600 planned, 238 missing, 1 invalid among saved, 680 complete pairs and 2 one-sided pairs. E5 **0.6458** versus E1 **0.6370** on the identical 1,361 valid saved items. This does not establish a stable effect or independent replication.
- E6b is implemented and tested, but **unrun**. No new model calls were made during recovery.
- The client now honors generator URL/model/key overrides. Earlier generator 401s may have resulted from misrouting; current generator availability is **unverified**. No credentials changed.
- The member-3 paper summary remains a separate three-page deck with its script, shared facts and backup tables. Its numeric verifier reports 696 matches, 0 mismatches and 38 explicitly reviewed unsourced/derived mentions.

The current presentation is `docs/presentation/RFC-BENCH_task1_deck.pptx` (12 slides), exported with Marp. The same folder contains its editable Marp Markdown (`.md`), PDF/HTML, speaker notes and `verified_results.json` with source hashes; PNG/SVG charts are under `imgs/`. Original and edited keywords are highlighted separately. Edit the Markdown to change the slides; the standard Marp PPTX contains rendered slides and presenter notes. `RESULTS_task1_pilot.md` is historical, not the current result.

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

Open `output/detection/261106-direct-paragraph-classification/results.md` for the result and decision. Use `detection_experiments.ipynb` for its visual comparison. The retained research reference is **direct paragraph classification without examples (E1)**: 63.25% accuracy on 1,600 items. It meets the numerical minimum (60% overall, 58% length-matched) but misses the strong 65% bar. No tested alternative met the predefined promotion rule. This supports a limited experimental report, not a robust-detector or benchmark-reproduction claim; the rule-built edits still lack independent human validation.

The dated folder contains only three files:

- `results.md`: readable result, full comparison and interpretation.
- `summary.json`: the retained result's metrics and completed experiment aggregates.
- `predictions.jsonl`: individual decisions from the retained method, for downstream analysis.

“Verify” and “Verify Thinking” are historical prompt-variant identifiers: list suspicious claims before classification, with or without extended reasoning. They were experiments, not unfinished agent verification. Their folders and per-item outputs are removed; their aggregate findings remain in the final comparison.

## Output retention

Follow SI364's task/date/descriptive-result convention: `output/detection/YYMMDD-method-description/`. The current delivery date is 6 November 2026; its existing model predictions were generated on 5 November, not rerun during packaging. Keep only the selected delivery, never a `latest` alias or a directory per completed trial.

Experiment execution stages work in the system temporary directory, prints its summary and disposes of per-item files. Use `--output-dir output/detection/YYMMDD-method-description` only when explicitly retaining a selected result. Keep exploratory numbers and figures in the executed notebook; do not export per-arm dumps. Remove superseded delivery folders when a replacement is selected. No audits, search downloads, scratch scripts, logs or QA renders survive completion; diagnostic handoffs require an explicit user request.
