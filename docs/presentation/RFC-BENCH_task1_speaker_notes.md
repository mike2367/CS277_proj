# CS277 Task-1 results: speaker notes

Verified 2026-11-06. Approximately 8–10 minutes. The separate member-3 paper script remains three minutes.

## Slide 1: Detecting financial news manipulation

We study detection when the model receives one paragraph without a reference. On 800 locally built pairs, the zero-shot LLM gets 63.25% accuracy. A supervised lexical classifier gets 69.50% using predictions from held-out ticker folds. These are different learning settings, so the control measures exploitable surface signal. It is not a like-for-like zero-shot model ranking. Our main controlled comparison is the six-variant LLM ladder on exactly the same 400 items.

## Slide 2: Task definition and research question

Each original and its edit becomes a separate input. The detector never sees their relationship. Labels record which text the construction process changed; the news originals themselves have not received an independent truth audit. This distinction limits what accuracy means. The promotion criterion was fixed at a gain of at least four percentage points on the length-matched items, with consistent direction across categories.

## Slide 3: Data construction and acceptance gates

The released benchmark omits the original paragraphs. Only 87 URL-reconstructed pairs were available, so that set is retained for continuity. The primary set uses real CMIN paragraphs and deterministic rules. There are no duplicate normalized originals among the 800 accepted pairs. Length matching is automatic for this set; that does not remove lexical shortcuts or establish that every edit is a valid manipulation. A different-family generator and human review remain future work.

## Slide 4: A real accepted input pair

This is an actual accepted pair, not a fabricated illustration. The rule reverses the direction in the source paragraph while preserving the surrounding content. The detector may exploit a tension with the surrounding wording, or may simply judge either version plausible. The pair construction provides the evaluation labels, but a fluent directional reversal is not guaranteed to create a contradiction.

## Slide 5: The actual prompt and stored prediction

The system message shown here is read directly from prompts.py. The output is a real saved prediction about Elastic, associated with AMZN in the source metadata. Its true label is edited, but the response TRUE maps to predicted label zero. This is a concrete false negative. The retained E1 result is recalculated from saved predictions. Completed alternative experiments are represented by their final aggregates; their per-item files have been discarded. The verified-results JSON records input-file hashes.

## Slide 6: Six variants on one matched evaluation set

The ladder contains one reference and five interventions. It is not six independent improvements. E5 changes the reasoning setting while retaining the verification prompt. E6 uses two model calls but has no external reference. E6b adds an explicit equivalence choice and a detail-preserving rewrite, but has no measured result and is excluded from the results table. All six measured runs have 400 saved rows and zero invalid verdicts.

## Slide 7: The best estimate does not meet the promotion rule

The table uses identical input identities, rather than comparing summaries from different runs. All item counts and metrics reproduce the saved evidence. E5 has the largest accuracy but falls short of the effect-size criterion and loses on two categories. E2, E3, E4 and E6 are below E1. The result is no promotion, not proof that prompting can never help. The full E1 anchor is 1,012 correct of 1,600, or 63.25%, with macro-F1 0.6059 and MCC 0.3102.

## Slide 8: Matched prompt comparison

The chart shows the same 400-item comparison as the table. E6 drops to 49.75%, with MCC close to zero. A self-generated rewrite cannot supply independent evidence of external facts. Detail loss and the forced A/B choice are plausible explanations for this failure, but these are hypotheses rather than identified causes. The unrun E6b protocol was designed to test part of that explanation.

## Slide 9: Surface cues remain predictive after correcting the probe

The original probe fitted its vocabulary and scaling globally, and reported unweighted fold means beside pooled length-matched accuracy. That mixed denominators and exposed preprocessing to held-out text. The corrected pipeline fits preprocessing inside each training fold and pools all out-of-fold predictions. Lexical accuracy is now 69.50%, style 51.44%, and combined 68.00%. The chart uses lexical-only category scores, not the combined model mislabeled as lexical in prior text. Supervised and zero-shot results have different information budgets.

## Slide 10: The interrupted E5 run is descriptive evidence

The interrupted run has 1,362 rows, covering 680 complete pairs and two one-sided pairs. One row is invalid, leaving 1,361 for accuracy. E5 gets 879 correct, while E1 gets 867 correct on exactly those same items. The exact difference is 12 divided by 1,361, about 0.88 percentage points. Comparing 64.58% to E1 on the entire 1,600-item set exaggerates that difference. This is not an independent replication, because it reuses data from the original ladder, and the missing items may be selective.

## Slide 11: What the evidence supports

The task is challenging, but the observed E1 result is 13.25 percentage points above a balanced 50% reference. The minimum bar is met by several measured variants, including E1, E3, E4 and E5. None reaches the registered 65% strong bar on the complete ladder, and none qualifies for promotion. Neither a supervised lexical advantage nor an unsuccessful prompt intervention identifies a general reasoning limitation. The original paper’s different tasks and data must remain separate from our results.

## Slide 12: Deliverables and research handoff

The deliverable is an auditable experimental result, including negative outcomes. The code fixes address client routing, retained failure rows, E6b parsing and fold-local feature fitting. The paper-summary member-3 package remains separate from our own experiments. No new API experiment was launched during this recovery. Generator availability remains unverified after fixing the routing bug, so earlier 401 errors are not sufficient to diagnose that provider. Future runs should begin with a small authorized connectivity check and an explicit experimental plan.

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

- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\output\detection\261106-direct-paragraph-classification\summary.json` (SHA-256 `6389dba2a8966a9eec473e8d304ea76d914805231354a944e47183e878181f23`)
- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\output\detection\261106-direct-paragraph-classification\predictions.jsonl` (SHA-256 `ff534a1aab775db754f9e8a39ddcbd378a2b79fc1aee4c24730b9a8709ce59d0`)
- `D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\data\cmin-pairs\pairs.jsonl` (SHA-256 `ea814312a8d844d4f6a327b63aed169e3ac431054cade3db1960f44b4c64c7c2`)