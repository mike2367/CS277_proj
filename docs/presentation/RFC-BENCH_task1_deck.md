---
marp: true
theme: default
size: 16:9
paginate: true
title: Financial news manipulation detection
footer: "CS277 · CMIN detection experiment · 2026-11-06"
style: |
  section{display:block;padding:44px 52px 48px;background:white;font-family:Arial,sans-serif;color:#18232d;font-size:21px}
  h1{font-size:34px;line-height:1.15;margin:0 0 28px;color:#16334b} h2{font-size:23px;margin:0 0 14px}
  p{font-size:21px;line-height:1.4;margin:18px 0}.lead{font-size:25px;line-height:1.35}.sub,.note,.small{font-size:17px;line-height:1.4;color:#4b5965}
  .note{border-top:1px solid #ccd6dd;padding-top:12px;margin-top:20px}
  .columns{display:flex;gap:32px}.columns>div{flex:1;min-width:0}
  table{display:table;border-collapse:collapse;width:100%;font-size:18px;line-height:1.3;margin:0}tr{background:transparent!important}
  th{text-align:left;color:#164766;border:0;border-bottom:2px solid #708796;padding:10px 8px}td{border:0;border-bottom:1px solid #dce3e8;padding:11px 8px;vertical-align:top}
  pre{white-space:pre-wrap;overflow-wrap:anywhere;font:17px/1.45 Consolas,monospace;background:#f3f6f8;padding:18px;margin:0}
  blockquote{font-size:21px;line-height:1.5;margin:0;padding:12px 0;border:0;border-top:3px solid #0072b2;color:#18232d}
  mark{padding:1px 5px;border-radius:3px;font-weight:bold;color:#18232d}mark.original{background:#cdeef6;border-bottom:3px solid #0072b2}mark.edited{background:#ffe0ac;border-bottom:3px solid #b45b00}
  .numbers{display:flex;gap:100px;margin:38px 0}.numbers strong{font-size:72px;color:#0072b2;display:block}.numbers span{font-size:24px}
  img.plot{width:100%;height:430px;object-fit:contain;display:block}.chart img.plot{height:385px}footer,section::after{font-size:13px;color:#6b7280}
---

# Calibrating financial news manipulation detection

<p class="sub">CS277 · Reference-free paragraph detection · 6 November 2026</p><p class="lead">Local semantic checks and a decision threshold fitted on separate tickers.</p><div class="numbers"><div><strong>68.61%</strong><span>Historical held-out set</span></div><div><strong>68.25%</strong><span>Fresh confirmation set</span></div></div><p class="lead">962 held-out items and 800 fresh items. Prompt and threshold frozen before both evaluations.</p><p class="note">Rule-built edits; development-calibrated, not zero-shot. The stricter promotion rule is assessed separately.</p>

<!--
The intervention targets an overly conservative decision boundary and insufficient attention to local semantic edits. The threshold was selected using 638 development items on seven tickers. The historical held-out cohort has 34 other tickers, and the confirmation cohort has 62 entirely new tickers. Both have contemporaneous E1 controls. We distinguish exceeding 65 percent from satisfying the additional four-point and category-consistency promotion rule.
-->

---

# Task definition and research question

<table><thead><tr><th>Component</th><th>Definition</th></tr></thead><tbody><tr><td>Input</td><td>One financial news paragraph; no counterpart or retrieval</td></tr><tr><td>Final decision</td><td>Faithful / manipulated; semantic score thresholded at 0.20</td></tr><tr><td>Stored label</td><td>0 = original; 1 = edited</td></tr><tr><td>Decision metric</td><td>Accuracy among valid outputs on length ratios 0.85–1.15</td></tr><tr><td>Required reporting</td><td>Valid, invalid and missing counts; macro-F1, MCC and category results</td></tr></tbody></table><p class="lead">Can local semantic checks and development-only calibration improve detection beyond the 65% strong bar?</p><p class="note">A fluent edit may be impossible to verify from the paragraph alone. Plausibility is not evidence that its external facts are correct.</p>

<!--
Each original and its edit becomes a separate input. The detector never sees their relationship. Labels record which text the construction process changed; the news originals themselves have not received an independent truth audit. This distinction limits what accuracy means. The promotion criterion was fixed at a gain of at least four percentage points on the length-matched items, with consistent direction across categories.
-->

---

# Original data construction and acceptance gates

<table><thead><tr><th>Stage</th><th>Observed result</th></tr></thead><tbody><tr><td>Source</td><td>Local CMIN financial news; 41 tickers</td></tr><tr><td>Build log</td><td>4,765 records; 800 accepted pairs; 3,965 rejected records</td></tr><tr><td>Rule edits</td><td>200 each: Flipping, Numerical, Sentiment, Causal</td></tr><tr><td>Length / overlap gates</td><td>Ratio 0.70–1.35; token Jaccard ≥ 0.35</td></tr><tr><td>Observed accepted range</td><td>Length 0.986–1.069; Jaccard 0.857–1.000</td></tr><tr><td>Numeric gate</td><td>Preserve numbers except in Numerical, which must change a number</td></tr></tbody></table><p class="lead">800 pairs yield 1,600 items. Every item falls inside the decision band of 0.85–1.15.</p><p class="note">The gates check mechanical constraints. They do not establish semantic validity, label invariance, or expert approval.</p>

<!--
The released benchmark omits the original paragraphs. Only 87 URL-reconstructed pairs were available, so that set is retained for continuity. The primary set uses real CMIN paragraphs and deterministic rules. There are no duplicate normalized originals among the 800 accepted pairs. Length matching is automatic for this set; that does not remove lexical shortcuts or establish that every edit is a valid manipulation. A different-family generator and human review remain future work.
-->

---

# A real accepted input pair

<div class="columns"><div><h2>Original · label 0</h2><blockquote>AbbVie Inc has priced its new rheumatoid arthritis treatment at $59,000 a year after <mark class="original">gaining</mark> U.S. approval on Friday, a big boost for the drugmaker struggling with rising competition for Humira, its blockbuster therapy for the same condition.  A four-week supply of Humira, the world&#x27;s best-selling medicine, has a list price of about $5,174, amounting to more than $60,000 for a year.  Humira brought in global revenue of $4.87 billion in the second quarter, but sales have been hit by competition from cheaper rivals in Europe, and AbbVie in June announced a deal to buy Botox-maker Allergan Plc for $63 billion to reduce dependence on the drug.</blockquote></div><div><h2>Edited · label 1</h2><blockquote>AbbVie Inc has priced its new rheumatoid arthritis treatment at $59,000 a year after <mark class="edited">losing</mark> U.S. approval on Friday, a big boost for the drugmaker struggling with rising competition for Humira, its blockbuster therapy for the same condition.  A four-week supply of Humira, the world&#x27;s best-selling medicine, has a list price of about $5,174, amounting to more than $60,000 for a year.  Humira brought in global revenue of $4.87 billion in the second quarter, but sales have been hit by competition from cheaper rivals in Europe, and AbbVie in June announced a deal to buy Botox-maker Allergan Plc for $63 billion to reduce dependence on the drug.</blockquote></div></div><p class="note">Pair cmin-flipping-7ce3b126c3 · ticker ABBV · length ratio 0.998 · Jaccard 0.972</p><p class="small"><mark class="original">Original wording</mark> and <mark class="edited">edited wording</mark> mark the exact change. The detector sees each text separately.</p>

<!--
This is an actual accepted pair, not a fabricated illustration. The rule reverses the direction in the source paragraph while preserving the surrounding content. The detector may exploit a tension with the surrounding wording, or may simply judge either version plausible. The pair construction provides the evaluation labels, but a fluent directional reversal is not guaranteed to create a contradiction.
-->

---

# The actual prompt and stored prediction

<div class="columns"><div><h2>E1 system message</h2><pre>You are a financial news analyst. You judge whether a single paragraph makes claims it is not entitled to. Reply with exactly one token: TRUE if the paragraph is a faithful account, FALSE if it has been manipulated. Never ask for the source, the original, or more context, and never refuse: always return the single best judgement you can make from the paragraph alone.</pre><p class="small">User template: Paragraph, followed by the full text, then “Is this paragraph faithful (TRUE) or manipulated (FALSE)?”</p></div><div><h2>Selected fields from a saved row</h2><pre>{
  &quot;pair_id&quot;: &quot;cmin-numerical-46900ea30b&quot;,
  &quot;category&quot;: &quot;numerical&quot;,
  &quot;ticker&quot;: &quot;AAPL&quot;,
  &quot;label&quot;: 1,
  &quot;side&quot;: &quot;perturbed&quot;,
  &quot;raw&quot;: &quot;TRUE&quot;,
  &quot;pred&quot;: 0
}</pre><p class="small">This edited paragraph was called TRUE: a false negative. The JSONL also retains its full text and token usage.</p></div></div><p class="note">The detector receives text and instructions. Labels, category and ticker metadata are stored for scoring, not added as answers to the prompt.</p>

<!--
The system message shown here is read directly from prompts.py. The output is a real saved false negative from the contemporaneous E1 control. Its true label is edited, but the response TRUE maps to predicted label zero. This is a concrete false negative. The retained E1 control is recalculated from saved predictions. Earlier alternative experiments are represented by their final aggregates; their per-item files have been discarded. The verified-results JSON records input-file hashes.
-->

---

# Earlier variants on one matched evaluation set

<table><thead><tr><th>ID</th><th>Variant</th><th>Intervention</th></tr></thead><tbody><tr><td>E1</td><td>Zero-shot</td><td>One binary verdict</td></tr><tr><td>E2</td><td>Verify</td><td>List suspicious claims, then verdict</td></tr><tr><td>E3</td><td>Two examples</td><td>Two demonstrations before the target paragraph</td></tr><tr><td>E4</td><td>Three-way</td><td>ACCEPT / SUSPECT / REJECT mapped to binary</td></tr><tr><td>E5</td><td>Verify + thinking</td><td>E2 prompt with thinking alias and 16,384-token budget</td></tr><tr><td>E6</td><td>Self-contrast</td><td>Generate a reconstruction, then choose A or B</td></tr></tbody></table><p class="lead">200 pairs / 400 items; 50 pairs per category; 18 tickers. E1 is rescored on the identical item keys.</p><p class="note">Requested evaluator aliases: deepseek-chat and deepseek-reasoner. Saved summaries report deepseek-flash. E6b is implemented but unrun.</p>

<!--
The ladder contains one reference and five interventions. It is not six independent improvements. E5 changes the reasoning setting while retaining the verification prompt. E6 uses two model calls but has no external reference. E6b adds an explicit equivalence choice and a detail-preserving rewrite, but has no measured result and is excluded from the results table. All six measured runs have 400 saved rows and zero invalid verdicts.
-->

---

# Earlier variants did not qualify for promotion

<table><thead><tr><th>Variant</th><th>Items</th><th>Accuracy</th><th>Length-matched</th><th>Invalid</th><th>Macro-F1</th><th>MCC</th></tr></thead><tbody><tr><td>E1 Zero-shot</td><td>400</td><td>0.6300</td><td>0.6300</td><td>0</td><td>0.5997</td><td>0.3113</td></tr><tr><td>E2 Verify</td><td>400</td><td>0.5850</td><td>0.5850</td><td>0</td><td>0.5360</td><td>0.2237</td></tr><tr><td>E3 Two examples</td><td>400</td><td>0.6000</td><td>0.6000</td><td>0</td><td>0.5460</td><td>0.2763</td></tr><tr><td>E4 Three-way</td><td>400</td><td>0.6050</td><td>0.6050</td><td>0</td><td>0.6033</td><td>0.2118</td></tr><tr><td>E5 Verify + thinking</td><td>400</td><td>0.6450</td><td>0.6450</td><td>0</td><td>0.6310</td><td>0.3149</td></tr><tr><td>E6 Self-contrast</td><td>400</td><td>0.4975</td><td>0.4975</td><td>0</td><td>0.4539</td><td>-0.0061</td></tr></tbody></table><p class="lead">E5: 64.50% versus E1: 63.00%. Gain: 1.50 percentage points; required gain: 4.00.</p><p class="note">E5 category changes: Flipping +5, Numerical +11, Sentiment −3, Causal −7 percentage points. Direction is mixed.</p>

<!--
The table uses identical input identities, rather than comparing summaries from different runs. All item counts and metrics reproduce the saved evidence. E5 has the largest accuracy but falls short of the effect-size criterion and loses on two categories. E2, E3, E4 and E6 are below E1. The result is no promotion, not proof that prompting can never help. The full E1 anchor is 1,012 correct of 1,600, or 63.25%, with macro-F1 0.6059 and MCC 0.3102.
-->

---

# Earlier prompt comparison: 400 matched items

<img class="plot" src="imgs/fig_ladder.svg" alt="fig_ladder" /><p class="note">Bar axes start at zero. The 67% line is the required +4-point margin above the 63% matched E1 reference.</p>

<!--
The chart shows the same 400-item comparison as the table. E6 drops to 49.75%, with MCC close to zero. A self-generated rewrite cannot supply independent evidence of external facts. Detail loss and the forced A/B choice are plausible explanations for this failure, but these are hypotheses rather than identified causes. The unrun E6b protocol was designed to test part of that explanation.
-->

---

# Surface cues remain predictive after correcting the probe

<div class="columns"><div class="chart"><img class="plot" src="imgs/fig_categories.svg" alt="fig_categories" /></div><div><table><thead><tr><th>Control</th><th>Accuracy</th><th>Macro-F1</th><th>MCC</th></tr></thead><tbody><tr><td>style only</td><td>0.5144</td><td>0.5144</td><td>0.0288</td></tr><tr><td>lexical TF-IDF</td><td>0.6950</td><td>0.6932</td><td>0.3946</td></tr><tr><td>lexical + style</td><td>0.6800</td><td>0.6783</td><td>0.3638</td></tr></tbody></table><p class="small">All 1,600 items; pooled out-of-fold metrics. Length-matched accuracy equals accuracy.</p><p class="small">Vocabulary, IDF and scaling are fitted inside each training fold. Five folds separate tickers.</p></div></div><p class="note">Supervised controls receive labeled training items. This comparison diagnoses available surface signal; it does not isolate the LLM’s reasoning ability.</p>

<!--
The original probe fitted its vocabulary and scaling globally, and reported unweighted fold means beside pooled length-matched accuracy. That mixed denominators and exposed preprocessing to held-out text. The corrected pipeline fits preprocessing inside each training fold and pools all out-of-fold predictions. Lexical accuracy is now 69.50%, style 51.44%, and combined 68.00%. The chart uses lexical-only category scores, not the combined model mislabeled as lexical in prior text. Supervised and zero-shot results have different information budgets.
-->

---

# The interrupted E5 run is descriptive evidence

<table><thead><tr><th>Quantity</th><th>Verified value</th></tr></thead><tbody><tr><td>Planned / saved / missing</td><td>1,600 / 1,362 / 238</td></tr><tr><td>Valid / invalid among saved</td><td>1,361 / 1</td></tr><tr><td>Complete pairs / one-sided pairs</td><td>680 / 2</td></tr><tr><td>E5 accuracy on 1,361 valid saved items</td><td>0.6458</td></tr><tr><td>E1 on those identical 1,361 items</td><td>0.6370</td></tr><tr><td>Difference on common valid items</td><td>0.88 percentage points (rounded)</td></tr></tbody></table><p class="lead">238 missing items are not valid predictions. One invalid response among the saved rows does not mean the planned run completed.</p><p class="note">No promotion or stable-effect claim follows from this incomplete, overlapping extension.</p>

<!--
The interrupted run has 1,362 rows, covering 680 complete pairs and two one-sided pairs. One row is invalid, leaving 1,361 for accuracy. E5 gets 879 correct, while E1 gets 867 correct on exactly those same items. The exact difference is 12 divided by 1,361, about 0.88 percentage points. Comparing 64.58% to E1 on the entire 1,600-item set exaggerates that difference. This is not an independent replication, because it reuses data from the original ladder, and the missing items may be selective.
-->

---

# Diagnosed failure and the targeted change

<table><thead><tr><th>Development comparison</th><th>Accuracy</th><th>Originals correct</th><th>Edits detected</th></tr></thead><tbody><tr><td>Historical E1</td><td>61.29%</td><td>—</td><td>—</td></tr><tr><td>Local semantic checks; threshold 0.50</td><td>64.89%</td><td>300 / 319</td><td>114 / 319</td></tr><tr><td>Same scores; fitted threshold 0.20</td><td>67.24%</td><td>275 / 319</td><td>154 / 319</td></tr></tbody></table><p class="lead">Threshold correction recovered 40 edits at the cost of 25 originals: 15 net correct decisions.</p><p class="note">Four checks: direction and actors; numerical constraints; intensity and grammar; causal links. One call, one score, no reconstruction or ensemble.</p>

<!--
The historical full E1 result accepted 89.25 percent of originals but detected only 37.25 percent of edits. We introduced a semantic-check rubric and calibrated its operating point rather than repeatedly sampling outputs. Calibration uses a fixed grid on development accuracy. Seven development tickers are disjoint from the historical held-out test; the fresh confirmation excludes all original tickers. The score parser reads the explicit final field, including same-line formatting, without consulting labels.
-->

---

# Frozen detector on two evaluation sets

<img class="plot" src="imgs/fig_improvement.svg" alt="fig_improvement" /><p class="note">The 0.20 threshold was selected on development data. Both test cohorts retain every planned item; invalid counts are reported in the final summary.</p>

<!--
Each test includes an original zero-shot control rerun against the same provider at the same time. The uncalibrated semantic result uses the same model scores with a fixed 0.50 threshold, so no extra samples or averaging are involved. The fresh test is one fixed construction from 62 unused tickers, using unchanged edit rules. It is not resampled after inspecting accuracy.
-->

---

# Category direction and promotion remain separate

<table><thead><tr><th>Category</th><th>Held-out E1</th><th>Candidate</th><th>Fresh E1</th><th>Candidate</th></tr></thead><tbody><tr><td>Flipping</td><td>77.17%</td><td>76.77%</td><td>75.50%</td><td>76.50%</td></tr><tr><td>Numerical</td><td>54.26%</td><td>53.10%</td><td>52.00%</td><td>52.50%</td></tr><tr><td>Sentiment</td><td>53.98%</td><td>66.37%</td><td>56.00%</td><td>64.00%</td></tr><tr><td>Causal</td><td>73.66%</td><td>79.46%</td><td>70.00%</td><td>80.00%</td></tr></tbody></table><p class="lead">Held-out gain: +3.85 points. Fresh gain: +4.88 points.</p><p class="note">Strong score: at least 65%. Promotion additionally requires at least +4 points and consistent category direction. Small category losses must remain visible.</p>

<!--
The numerical category contains changes that remain plausible and unconstrained by the paragraph. Such edits may require evidence unavailable in this task. We do not hide these failures by changing the dataset or selecting a threshold after evaluating either cohort.
-->

---

# What the final evidence supports

<div class="columns"><div><h2>Measured</h2><p class="">Historical held-out accuracy: 68.61%; fresh confirmation: 68.25%.</p><p class="">Semantic checks plus a fitted decision threshold improve aggregate detection relative to concurrent E1 controls.</p><p class="">The stricter promotion rule is reported independently of the 65% strong-score target.</p></div><div><h2>Limits</h2><p class="">Plausible numerical edits can remain indistinguishable without outside facts.</p><p class="">The construction rules have no independent expert validity audit.</p><p class="">Development labels calibrate the detector; this is not a zero-shot or published-benchmark claim.</p></div></div><p class="note">Only final dated results, the executed notebooks, reusable code and this presentation are retained.</p>

<!--
The fresh confirmation addresses reuse of the historical dataset, but both test sets share the rules-v1 construction and source corpus. Passing a numerical score bar does not establish broad misinformation reliability. The paired ticker-bootstrap intervals and near-duplicate sensitivity are included in the final result summary. No trial raw files or agent diagnostic artifacts are retained.
-->

---

# Deliverables and reproducible inference

<table><thead><tr><th>Artifact</th><th>Use</th></tr></thead><tbody><tr><td>Final dated results</td><td>Candidate decisions, concurrent controls and consolidated metrics</td></tr><tr><td>Detection notebook</td><td>Threshold curve, two test comparisons and category/error plots</td></tr><tr><td>Semantic-consistency evaluator</td><td>One paragraph, one score, threshold 0.20</td></tr><tr><td>Marp presentation + imgs/</td><td>Editable slide source and current exports</td></tr></tbody></table><pre>python -m src.tasks.rfc_bench.evaluate_detection
  --variant semantic_consistency --threshold 0.20</pre><p class="note">Default experiment execution leaves no raw output files. Retaining a selected delivery requires an explicit --output-dir.</p>

<!--
The source prompt, development ticker split and calibrated threshold are recorded with hashes. The candidate and reference calls were performed in this improvement run. Final outputs contain both evaluations and their limitations, while all development raw data, temporary runs, logs and render checks are removed after verification.
-->
