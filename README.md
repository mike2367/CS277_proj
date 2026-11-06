# CS277_proj

Research code for the CS277 project. Layout follows the `SI364_proj` convention: source under `src/`, data under `data/`, run output under `output/`, documents under `docs/`.

Two rules shape the tree:

- **Code is named for the research task**, never for a person, member, or slide number.
- **Course-presentation results live outside this repository**, in `../pre-26-11-10/<task>/`. This repo holds code, data and experiment output only.

## Layout

```
CS277_proj/
├── src/
│   ├── tasks/
│   │   └── rfc_bench/                  # RFC-BENCH Task 1 work
│   │       ├── llm_client.py           # OpenAI-compatible client (env-configured)
│   │       ├── prompts.py              # pre-registered prompt variants E1..E6
│   │       ├── run_task1.py            # batch runner + metrics
│   │       ├── reconstruct_pairs.py    # rebuild originals from released URLs
│   │       ├── task1_probe.py           # lexical/style ceiling probe
│   │       ├── release_probe.py         # category signal in the release alone
│   │       └── figures.py               # paper-figure renderer for a deliverable
│   └── utils/
│       └── paths.py                    # data / runs / results roots + .env loader
├── data/                               # gitignored
│   └── rfc-bench/{release,cache}/, pairs.jsonl
├── output/rfc_bench/<stamp>-<variant>/ # gitignored run artefacts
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

`src/utils/paths.py` resolves `DATA`, `RFC_DATA`, `RUNS` (`output/rfc_bench`, override with `CS277_RUNS`) and `RESULTS` (`../pre-26-11-10/member3`, override with `CS277_RESULTS`). It also loads the gitignored `.env`, which supplies `DEEPSEEK_BASE_URL`, `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL`.

## Running

```bash
# rebuild pairs from the released URLs (network; cached HTML is reused)
python src/tasks/rfc_bench/reconstruct_pairs.py --limit 1000

# one prompt variant over the pairs (writes output/rfc_bench/<stamp>-<variant>/)
python src/tasks/rfc_bench/run_task1.py --variant zero_shot --concurrency 4

# lexical ceiling probe with length-matched control
python src/tasks/rfc_bench/task1_probe.py

# figures for the course presentation (writes to ../pre-26-11-10/member3/figures)
python src/tasks/rfc_bench/figures.py
```

## Current state

- Two pair sets: the 87 reconstructed RFC pairs (continuity only) and the primary **800 accepted CMIN pairs**, 200 per category, 41 tickers, built by the deterministic `rules-v1` generator.
- E1 `zero_shot` on all 1,600 CMIN items: **0.6325** all-item and length-matched, 0 invalid, macro-F1 0.6059, MCC 0.3102.
- Matched 200-pair ladder (400 items): E1 **0.6300**, E2 0.5850, E3 0.6000, E4 0.6050, E5 **0.6450** (inconclusive), E6 0.4975. **No variant is promoted** (none reaches +0.04; E5's +0.0150 is inside noise).
- E5 extended replication on the funded transport: **0.6458** length-matched at 1,362/1,600 items (682/800 pairs, invalid 1 = 0.07 %). Stable +0.016 over E1 but still under +0.04 with mixed per-category direction — not promoted.
- E6b `contrastive_equiv` (detail-preserving rewrite + explicit EQUIVALENT verdict) is pre-registered (D-02 in the issues register) and implemented in `prompts.py`/`run_task1.py`; not yet run.
- Surface controls on the same items: lexical TF-IDF **0.6734** all-item / 0.6725 length-matched, style 0.5134, lexical + style 0.6350. The LLM does not beat a surface classifier.
- Transport: the vendor host was unresponsive; the evaluator runs on `https://api.deepseek.com` as `deepseek-chat` (reported model `deepseek-flash`, DeepSeek-V4.1-Flash). Thinking requires the `deepseek-reasoner` alias and a 16,384-token budget.
- Member-3 package closed: deck 3 pages (130,263 B, with the page-8 "diagnostic contrast, not a same-task improvement" caption), script file present, verifier `MATCH 696 · MISMATCH 0 · UNSOURCED 38 · exit 0`.
- Active plan: `docs/pipeline_design_26-11-06.md`. Details in `../pre-26-11-10/member3/RESULTS_task1_pilot.md`.
