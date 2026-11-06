# CS277 Task-1 results: speaker notes

Verified 2026-11-06. Approximately 10–12 minutes. The separate member-3 paper script remains three minutes.

## Slide 1: Calibrating financial news manipulation detection

The intervention targets an overly conservative decision boundary and insufficient attention to local semantic edits. The threshold was selected using 638 development items on seven tickers. The historical held-out cohort has 34 other tickers, and the confirmation cohort has 62 entirely new tickers. Both have contemporaneous E1 controls. We distinguish exceeding 65 percent from satisfying the additional four-point and category-consistency promotion rule.

## Slide 2: Task definition and research question

Each original and its edit becomes a separate input. The detector never sees their relationship. Labels record which text the construction process changed; the news originals themselves have not received an independent truth audit. This distinction limits what accuracy means. The promotion criterion was fixed at a gain of at least four percentage points on the length-matched items, with consistent direction across categories.

## Slide 3: Original data construction and acceptance gates

The released benchmark omits the original paragraphs. Only 87 URL-reconstructed pairs were available, so that set is retained for continuity. The primary set uses real CMIN paragraphs and deterministic rules. There are no duplicate normalized originals among the 800 accepted pairs. Length matching is automatic for this set; that does not remove lexical shortcuts or establish that every edit is a valid manipulation. A different-family generator and human review remain future work.

## Slide 4: A real accepted input pair

This is an actual accepted pair, not a fabricated illustration. The rule reverses the direction in the source paragraph while preserving the surrounding content. The detector may exploit a tension with the surrounding wording, or may simply judge either version plausible. The pair construction provides the evaluation labels, but a fluent directional reversal is not guaranteed to create a contradiction.

## Slide 5: The actual prompt and stored prediction

The system message shown here is read directly from prompts.py. The output is a real saved false negative from the contemporaneous E1 control. Its true label is edited, but the response TRUE maps to predicted label zero. This is a concrete false negative. The retained E1 control is recalculated from saved predictions. Earlier alternative experiments are represented by their final aggregates; their per-item files have been discarded. The verified-results JSON records input-file hashes.

## Slide 6: Earlier variants on one matched evaluation set

The ladder contains one reference and five interventions. It is not six independent improvements. E5 changes the reasoning setting while retaining the verification prompt. E6 uses two model calls but has no external reference. E6b adds an explicit equivalence choice and a detail-preserving rewrite, but has no measured result and is excluded from the results table. All six measured runs have 400 saved rows and zero invalid verdicts.

## Slide 7: Earlier variants did not qualify for promotion

The table uses identical input identities, rather than comparing summaries from different runs. All item counts and metrics reproduce the saved evidence. E5 has the largest accuracy but falls short of the effect-size criterion and loses on two categories. E2, E3, E4 and E6 are below E1. The result is no promotion, not proof that prompting can never help. The full E1 anchor is 1,012 correct of 1,600, or 63.25%, with macro-F1 0.6059 and MCC 0.3102.

## Slide 8: Earlier prompt comparison: 400 matched items

The chart shows the same 400-item comparison as the table. E6 drops to 49.75%, with MCC close to zero. A self-generated rewrite cannot supply independent evidence of external facts. Detail loss and the forced A/B choice are plausible explanations for this failure, but these are hypotheses rather than identified causes. The unrun E6b protocol was designed to test part of that explanation.

## Slide 9: Surface cues remain predictive after correcting the probe

The original probe fitted its vocabulary and scaling globally, and reported unweighted fold means beside pooled length-matched accuracy. That mixed denominators and exposed preprocessing to held-out text. The corrected pipeline fits preprocessing inside each training fold and pools all out-of-fold predictions. Lexical accuracy is now 69.50%, style 51.44%, and combined 68.00%. The chart uses lexical-only category scores, not the combined model mislabeled as lexical in prior text. Supervised and zero-shot results have different information budgets.

## Slide 10: The interrupted E5 run is descriptive evidence

The interrupted run has 1,362 rows, covering 680 complete pairs and two one-sided pairs. One row is invalid, leaving 1,361 for accuracy. E5 gets 879 correct, while E1 gets 867 correct on exactly those same items. The exact difference is 12 divided by 1,361, about 0.88 percentage points. Comparing 64.58% to E1 on the entire 1,600-item set exaggerates that difference. This is not an independent replication, because it reuses data from the original ladder, and the missing items may be selective.

## Slide 11: Diagnosed failure and the targeted change

The historical full E1 result accepted 89.25 percent of originals but detected only 37.25 percent of edits. We introduced a semantic-check rubric and calibrated its operating point rather than repeatedly sampling outputs. Calibration uses a fixed grid on development accuracy. Seven development tickers are disjoint from the historical held-out test; the fresh confirmation excludes all original tickers. The score parser reads the explicit final field, including same-line formatting, without consulting labels.

## Slide 12: Frozen detector on two evaluation sets

Each test includes an original zero-shot control rerun against the same provider at the same time. The uncalibrated semantic result uses the same model scores with a fixed 0.50 threshold, so no extra samples or averaging are involved. The fresh test is one fixed construction from 62 unused tickers, using unchanged edit rules. It is not resampled after inspecting accuracy.

## Slide 13: Category direction and promotion remain separate

The numerical category contains changes that remain plausible and unconstrained by the paragraph. Such edits may require evidence unavailable in this task. We do not hide these failures by changing the dataset or selecting a threshold after evaluating either cohort.

## Slide 14: What the final evidence supports

The fresh confirmation addresses reuse of the historical dataset, but both test sets share the rules-v1 construction and source corpus. Passing a numerical score bar does not establish broad misinformation reliability. The paired ticker-bootstrap intervals and near-duplicate sensitivity are included in the final result summary. No trial raw files or agent diagnostic artifacts are retained.

## Slide 15: Deliverables and reproducible inference

The source prompt, development ticker split and calibrated threshold are recorded with hashes. The candidate and reference calls were performed in this improvement run. Final outputs contain both evaluations and their limitations, while all development raw data, temporary runs, logs and render checks are removed after verification.

## Reproduce

From CS277_proj, with Python plus NumPy, SciPy, scikit-learn and matplotlib:

```text
python -m unittest discover -s tests -v
jupyter lab src/tasks/rfc_bench/surface_analysis.ipynb
jupyter lab src/tasks/rfc_bench/detection_experiments.ipynb
python -m src.tasks.rfc_bench.presentation
```

Export `RFC-BENCH_task1_deck.md` using Marp CLI with `--html --allow-local-files --pptx` (or `--pdf`). Marp exports rendered slides and presenter notes; edit the Markdown to change slide content. The notebooks default to offline work.

## Evidence sources

- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\output\detection\261106-calibrated-semantic-detection\summary.json` (SHA-256 `8f0e1beeb62a8e3625909f6a97fcb43ad36dd5536153108ba0f5cf4771a6ab38`)
- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\output\detection\261106-calibrated-semantic-detection\predictions.jsonl` (SHA-256 `ce9fcc7fd88a103cfc2ab7e3950f4ecdc58c8122602ca33fd8d81d50c668e6cb`)
- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\data\cmin-pairs\pairs.jsonl` (SHA-256 `ea814312a8d844d4f6a327b63aed169e3ac431054cade3db1960f44b4c64c7c2`)
- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\data\cmin-pairs\confirmation-261106.jsonl` (SHA-256 `0bca64a67a99053d705ed1ee1c10c7bc93e8a830856df649b6d3ce6d5cc823d2`)