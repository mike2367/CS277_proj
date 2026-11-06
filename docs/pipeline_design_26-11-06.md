# Pipeline Design — RFC-BENCH Reference-Free Detection

**Document ID:** `pipeline_design_26-11-06` · **Date:** 2026-11-06 · **Status:** active design spec
**Benchmark:** Jiang et al., *All That Glisters Is Not Gold*, ACL 2026, arXiv:2601.04160v3
**Registers:** `docs/issues_26_11_06.md` · `docs/todo_26_11_06.md` · **Run contract:** `doc/prompts/michael_d_prompt.md`
**Prior task:** the event→lag design is archived at `docs/archive/pipeline_design_causal_lag_26-10-09.md`

This document specifies the task, the data path, the code structure, and the experiment ladder. It is the single authoritative pipeline for the RFC-BENCH task and is updated in place as results land.

---

## 1. Task and objective

Task 1 of RFC-BENCH asks whether a model flags a manipulated financial paragraph when no original and no external evidence are available. The published picture: all 14 evaluated LLMs sit between **0.452 and 0.536** accuracy on 1,826 pairs (MCC −0.113 to +0.070); the strongest number anywhere on the task is **0.584**, from GPT-4.1 with two demonstrations; Task 2, which supplies the original, reaches **0.977**.

The objective of this pipeline is narrow and falsifiable:

> Raise Task 1 accuracy on reconstructed pairs above **0.60** (strong bar 0.65) without test-set tuning, sample aggregation, or a length artefact — and report a clean negative if that is not achievable.

---

## 2. Task definition

| Item | Definition |
|---|---|
| Input | one paragraph; no original, no retrieval |
| Output | binary `true` (faithful) / `false` (manipulated) |
| Item pool | each pair contributes 2 items: original → label 0, released rewrite → label 1 |
| Metrics | accuracy, macro-F1, MCC, invalid count (unparseable output) |
| Decision metric | **accuracy on the length-matched subset** (length ratio 0.85–1.15) |
| Splits | `GroupKFold(k=5)` on ticker for any fitted component; a ticker never straddles |
| Label caveat | `false` merges internally inconsistent, unverifiable and factually wrong; part of measured failure is calibration, not detection |

---

## 3. Data path

### 3.1 What the release provides

| Property | Value |
|---|---|
| Source | `CarolynJiang/RFC-Bench-Dataset` (MIT) |
| Instances | 1,000 final pairs + 121 hard cases |
| Categories | Flipping 306 · Numerical 353 · Sentiment 153 · Causal 188 |
| Fields | ticker, date, url, perturbed paragraph (title additionally in hard cases) |
| Originals | **not redistributed** — the faithful class is absent by construction |
| Coverage | 1,000 of the paper's 1,826 pairs |

### 3.2 Reconstruction

`src/tasks/rfc_bench/reconstruct_pairs.py`:

1. fetch the article at the released URL (HTML cached under `data/rfc-bench/cache/`);
2. split the released rewrite into headline and body;
3. extract candidate paragraphs (≥ 120 characters) plus the page description;
4. align the body against single paragraphs and adjacent pairs by token Jaccard;
5. keep the pair only if Jaccard ≥ 0.25; record Jaccard and length ratio.

Measured on the pilot: **87/100** pairs, mean Jaccard 0.605 (min 0.25), length ratio 0.872 ± 0.265. Items whose alignment is poor are dropped, never repaired: a badly aligned pair converts Task 1 into length detection.

### 3.3 Confound controls

| Control | Purpose | Pilot value |
|---|---|---|
| Length-matched subset (0.85–1.15) | removes the reconstruction length gap | lexical accuracy **0.549** vs 0.620 unmatched |
| Unpaired control (rewrite vs unrelated article body) | separates generator style from task signal | **0.467** ≈ chance |
| Style-only model | isolates surface form | 0.615 unmatched |

These three are mandatory companions to any reported accuracy. A variant that wins only on unmatched pairs has measured the reconstruction, not the task.

---

## 4. Repository structure for this task

```
CS277_proj/
├── src/
│   ├── tasks/rfc_bench/
│   │   ├── llm_client.py         # OpenAI-compatible client, env config, retries, usage
│   │   ├── prompts.py            # E1–E6 prompt variants
│   │   ├── evaluate_detection.py          # batch runner, parser, metrics
│   │   ├── reconstruct_pairs.py  # release → pairs
│   │   ├── surface_analysis.ipynb     # executed surface analysis and visualizations
│   │   ├── surface_baselines.py       # reusable fold-local estimators
│   │   ├── detection_experiments.ipynb # saved LLM results, charts and run configuration
│   │   ├── release_probe.py      # category signal in the release alone
│   │   └── figures.py            # paper-figure renderer for a deliverable
│   └── utils/paths.py            # DATA / RFC_DATA / RUNS / RESULTS + .env loader
├── data/rfc-bench/{release,cache}/, pairs.jsonl      # gitignored
├── output/detection/261106-calibrated-semantic-detection/               # latest final results only
├── docs/                                             # spec, registers, archive
└── doc/prompts/                                      # gitignored run contracts
```

Rules: files are named for the research task, never for a person, member or slide number. The current presentation and Marp source live in `docs/presentation/`, with PNG/SVG assets in `docs/presentation/imgs/`.

---

## 5. Method ladder (pre-registered, six variants)

| ID | Variant | Mechanism | Falsifier |
|---|---|---|---|
| E1 | `zero_shot` | single binary judgement | reference point |
| E2 | `verify` | list unsupported claims, then verdict | ≤ E1 → structured reasoning does not help |
| E3 | `few_shot_2` | two in-context examples | ≤ E1 → exemplars do not transfer |
| E4 | `three_way` | ACCEPT / SUSPECT / REJECT → binary | ≤ E1 → finer label space adds nothing |
| E5 | `verify` + thinking | deliberation enabled | ≤ E2 → depth is not the bottleneck |
| E6 | `contrastive` | generate the faithful paraphrase, then compare | ≤ E2 → the gap is not an information deficit |

Adding a seventh variant requires a recorded decision naming the gap it targets and its falsifier. Forbidden regardless of outcome: self-consistency, voting, temperature sweeps, repeated sampling with aggregation, checkpoint or output averaging, and prompt selection against evaluation metrics beyond these six.

---

## 6. Acceptance bars

| Bar | Condition |
|---|---|
| Instrumented run | completes, invalid ≤ 1 %, per-category reported |
| **Minimum claim** | all-item accuracy ≥ **0.60** and length-matched ≥ 0.58 |
| Strong claim | ≥ **0.65** with the same constraints |
| Promotion rule | length-matched gain ≥ 0.04 over the reference variant, consistent per-category direction |
| Rejection | all six variants ≤ 0.58 length-matched → prompting does not solve Task 1; report and stop |
| Never acceptable | a gain that vanishes on length-matched pairs, or invalid > 1 % |

---

## 7. Runtime, credentials and cost

| Control | Setting |
|---|---|
| Endpoint | `https://xuseny.online/v1`, model `deepseek-v4.1-flash` |
| Credentials | gitignored `.env`: `DEEPSEEK_BASE_URL`, `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`; loaded by `paths.load_env()` |
| Thinking | **disabled** (`reasoning_effort="none"`) for E1–E4, E6 — with it enabled the model spends the whole `max_tokens` budget internally and returns empty content; enabled only for E5 |
| Token cost | ~70 completion tokens/item with thinking off; ~350 with it on |
| Call caps | `--max-calls 4000` per invocation; 20,000 per window |
| Concurrency | 4; raise only if no 429s |
| Hardware | CPU only; no GPU work, no local model training |

Our model is **not** the paper's (`DeepSeek-chat` / `DeepSeek-reasoner`), and our items are reconstructed. No comparison against Table 5 is admissible; the reference point is our own E1 on the same pairs.

---

## 8. Artefacts

| Path | Content |
|---|---|
| `data/rfc-bench/release/` | release CSVs |
| `data/rfc-bench/cache/` | fetched article HTML |
| `data/rfc-bench/pairs.jsonl` | reconstructed pairs with Jaccard and length ratio |
| `output/detection/261106-calibrated-semantic-detection/predictions.jsonl` | per-item raw output, parsed label, usage |
| `output/detection/261106-calibrated-semantic-detection/summary.json` | metrics, per-category, elapsed |

`output/` is gitignored. Durable numbers are copied into §9 before closure.

---

## 9. Results

Window 2026-11-06, run `md-261105-2340`. Two evaluation sets share the same 800 accepted pairs, item order and parser: **E1 on all 1,600 items** (large-sample anchor) and the **pre-registered ladder on the first 200 accepted pairs** (400 items, 50 per category, 18 tickers). The matched set is the primary comparison; E1 on it is rescored from the full run, not re-called. Transport and generator substitutions are recorded in §11 and I-17/I-18.

| Variant | Items | Acc | Length-matched acc | Invalid | Macro-F1 | MCC | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| E1 `zero_shot` | 400 | **0.6300** | **0.6300** | 0 | 0.5997 | 0.3113 | reference |
| E2 `verify` | 400 | 0.5850 | 0.5850 | 0 | 0.5360 | 0.2237 | **rejected** — 0.6300 → 0.5850 (McNemar p = 0.025) |
| E3 `few_shot_2` | 400 | 0.6000 | 0.6000 | 0 | 0.5460 | 0.2763 | **rejected** — 0.6300 → 0.6000 (p = 0.058) |
| E4 `three_way` | 400 | 0.6050 | 0.6050 | 0 | 0.6033 | 0.2118 | **rejected** — 0.6300 → 0.6050 (p = 0.337) |
| E5 `verify_thinking` | 400 | 0.6450 | 0.6450 | 0 | 0.6310 | 0.3149 | **not promoted** — 0.6300 → 0.6450 (+0.0150, p = 0.598), under the +0.04 rule, direction mixed |
| E6 `contrastive` | 400 | 0.4975 | 0.4975 | 0 | 0.4539 | −0.0061 | **rejected** — 0.6300 → 0.4975 (p = 0.0009), MCC at chance |

**E1 on all 1,600 items: 0.6325 all-item and length-matched, 0 invalid, macro-F1 0.6059, MCC 0.3102** — the subset reproduces the full-set level (0.6300 vs 0.6325), so the ladder is not a favourable slice. **Best variant is E5 at 0.6450**, a +0.0150 gain that is inside noise and fails both the +0.04 margin and the consistent-direction condition: flipping 0.76 (+0.05), numerical 0.66 (+0.11), sentiment 0.52 (−0.03), causal 0.64 (−0.07). No variant is promoted.

**Corrected controls on the same 400 items (recovery audit, 2026-11-06):**

Vocabulary, IDF and style scaling are fitted on training folds only. Primary metrics pool all out-of-fold predictions. These supervised diagnostics have a different information budget from zero-shot LLM calls.

| Control | Items | Acc | Length-matched acc | Macro-F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Lexical TF-IDF, ticker GroupKFold | 400 | **0.6600** | **0.6600** | 0.6591 | 0.3216 |
| Style only | 400 | 0.5125 | 0.5125 | 0.5118 | 0.0251 |
| Lexical + style | 400 | 0.6275 | 0.6275 | 0.6252 | 0.2581 |
| Unpaired LLM control (historical) | 400 | 0.6250 | 0.6429 (n=84) | 0.5955 | 0.2970 |

The old probe fitted preprocessing on the full corpus before splitting and mixed unweighted fold means with pooled length-matched scores. Its 0.6734/0.6725 lexical figures are superseded. On the full 1,600 items the corrected lexical score is 0.6950, style 0.5144, combined 0.6800 (§11.1). On the matched 400 items lexical accuracy exceeds E1, while the combined control is slightly below E1. This diagnoses available surface signal, not the cause of LLM errors.

All accepted items fall inside the 0.85–1.15 length band. Nominal McNemar values in the historical ladder table describe item-level discordance; paired texts and multiple tested prompts limit their interpretation. No statistical significance claim is needed for the observed failure to meet the fixed +0.04 margin.

### 9.1 Decisions

- **E5 is inconclusive, not promoted.** The complete 400-item ladder gives 0.6450 versus E1 0.6300, below the +0.04 margin with mixed category direction. The interrupted extension saved 1,362 of 1,600 planned items: 238 missing, 1 invalid among the saved rows, 680 complete pairs and 2 one-sided pairs. E5 has 879/1,361 correct (**0.6458**), while E1 has 867/1,361 (**0.6370**) on the identical valid saved items. The difference is 12/1,361 = 0.0088. Neither comparing against the full E1 set nor calling this a stable, independent replication is justified. The earlier balance-exhausted run remains excluded because it did not complete with acceptable invalid counts.
- **E4 is rejected.** 0.6300 → 0.6050 (p = 0.337); its macro-F1 is the highest of the non-thinking variants (0.6033) but accuracy and MCC are below E1, i.e. the three-way labels redistribute errors rather than reduce them.
- **E3 is rejected.** 0.6300 → 0.6000; two in-context examples do not transfer to CMIN paragraphs and the per-category direction is mixed.
- **E2 is rejected.** 0.6300 → 0.5850 (p = 0.025); structured claim listing loses accuracy, concentrated in causal (0.58 vs 0.71) and numerical (0.53 vs 0.55).
- **E6 is rejected on mechanism, not just score.** 0.4975 with MCC −0.0061. Inspection shows why: the reconstruction call drops the manipulated detail (e.g. removes "intentionally"), but it also drops detail from faithful paragraphs, so paragraph A is systematically the more specific/suspicious option and the model defaults to A. The comparison has no calibrated reference; the forced A/B choice is near-random.
- **The unpaired control is degenerate for Task 1.** Each item is judged alone, so the model never sees the counterpart and its accuracy is invariant to pairing (0.6250 vs 0.6300 paired). It cannot separate style from signal in a single-paragraph task; the lexical probe's per-category profile carries that role instead.
- **Overall:** the minimum accuracy bar is met by E1, E3, E4 and E5 on the complete ladder. No variant reaches the strong 0.65 bar or the +0.04 promotion margin. The tested prompt interventions do not provide a qualifying improvement on this rule-built set. This is not proof that prompting cannot help generally, nor a reproduction of the paper's absolute benchmark results.

### 9.2 Continuity: the 87 RFC pairs

The 87 reconstructed pairs remain a continuity series, not the primary set. E1 with the I-14 anti-refusal clause and the alternate transport: **0.6034 all-item, 0.6020 length-matched (n=98), 0 invalid**, versus the 2026-11-05 pilot 0.5848 / 0.5729 with 3 invalid. The +0.0186 all-item change is a prompt revision (one uniform clause) plus a transport change; it is not a method improvement and no promotion is claimed. Nothing here is compared to the paper's Table 5.

---

## 10. Reporting contract

Every milestone: variant, item count, accuracy, **length-matched accuracy**, invalid count, macro-F1, MCC, per-category accuracy. Absolute values first; deltas supplementary. A rejected variant keeps its numbers in the register. Report `promote / reject / inconclusive` with the falsifier that decided it.

---

## 11. Data source decision (2026-11-05, after the access block)

The RFC-BENCH originals proved unreachable: `finance.yahoo.com` returns `429`/`403` at the root and `403` on article paths from this network, and a real browser receives the same `lang="zh"` block page, so the block is IP-level and no client workaround was attempted (I-13). The 87 cached pairs remain a continuity set only.

Pairs are therefore built from the local corpus:

| Property | Choice |
|---|---|
| Originals | real financial news paragraphs from `data/CMIN-Dataset` (60 files scanned for the accepted set; 5.96 MB pair file) |
| Generator | **`rules-v1`**, deterministic minimal edits inside `build_pairs_cmin.py` — forced substitution (I-17): `kimi-k3.1-pro` is not in this account group |
| Evaluator | `deepseek-chat` on `https://api.deepseek.com`, reported by the provider as `deepseek-flash` = DeepSeek-V4.1-Flash (I-18) |
| Builder | `src/tasks/rfc_bench/build_pairs_cmin.py --generator rules`, records carry source file/row, rule id, constraint flags and reject reason |
| Constraints | length ratio 0.70–1.35; token Jaccard ≥ 0.35; numbers preserved (flipping, sentiment, causal) or changed (numerical) |
| Realised set | **800 accepted pairs, 200 per category, 41 tickers**; length ratio 0.986–1.069 (mean 1.010); token Jaccard 0.857–1.000 (mean 0.966). Mechanical gates pass; semantic validity is not independently audited |

Limits that must travel with every result: CMIN spans 2018–2022, the rewrites are rule edits rather than expert-validated human rewrites, and the edit cues are visible to a surface model. The mandatory lexical probe measures that exposure (§11.1); the unpaired control and the length-matched subset remain mandatory.

### 11.1 Corrected surface baseline (recovery audit, 2026-11-06)

`surface_analysis.ipynb`, using shared estimators in `surface_baselines.py`, on 800 accepted pairs (1,600 items), five ticker groups, with vocabulary, IDF and style scaling learned inside each training fold. All metrics below pool held-out predictions. No ticker crosses a fold and the accepted set contains 800 distinct normalized originals.

| Model | All-item acc | Length-matched acc | Macro-F1 | MCC |
|---|---:|---:|---:|---:|
| Style only | 0.5144 | 0.5144 | 0.5144 | 0.0288 |
| Lexical TF-IDF (1–2 grams) | **0.6950** | **0.6950** | 0.6932 | 0.3946 |
| Lexical + style | 0.6800 | 0.6800 | 0.6783 | 0.3638 |

Lexical-only category accuracies: flipping 0.5550, numerical 0.5275, sentiment 0.7150, causal 0.9825. Combined-model category accuracies: flipping 0.5275, numerical 0.5350, sentiment 0.7075, causal 0.9500. Previous documents mislabeled combined-model category scores as lexical-only.

The old 0.6996 all-item / 0.6994 length-matched lexical result is retained in historical probe directories but superseded. It used global preprocessing and an unweighted fold mean for all-item accuracy. The corrected supervised lexical control is still above E1 0.6325. This is evidence of exploitable surface cues, not a like-for-like zero-shot ranking or proof of the model's reasoning mechanism.

All 1,600 items fall in the length band. Equal all-item and length-matched accuracy is therefore expected; it does not prove the absence of all length or lexical artifacts.

**Verified access, 2026-11-05 (run `df170eaf`, search intermediates disposed of after use).** `huggingface.co` is unreachable from this network; `hf-mirror.com` serves the Hub API and file bytes. No candidate ships paragraphs with their manipulations, so the builder stays necessary. FNSPID is the only larger paragraph pool: `Stock_news/All_external.csv` (5.73 GB) is 1.71 % non-empty in sampled regions and positionally heterogeneous, and `nasdaq_exteral_data.csv` (23.2 GB) is symbol-sorted so a Range read returns one ticker at a time. Both are optional scale-ups requiring a user-side download, not a benchmark substitute. Gated corpora (`TheFinAI/en-fmd`, `Brianferrell787/financial-news-multisource`) need a Hub token acceptance before they can be evaluated at all.


## 12. Recovery handoff (2026-11-06)

The OpenCode conversation stopped at the provider free-usage limit while reviewing its presentation. The current 15-slide deck, speaker notes, charts and source-hashed `verified_results.json` are under `docs/presentation/`. The evidence builder is `src/tasks/rfc_bench/presentation.py`.

Targeted fixes: honor the generator endpoint override; redact keys in HTTP errors and fail immediately on HTTP 402; write failed calls as invalid prediction rows; parse E6b's explicit verdict rather than incidental words; fit probe preprocessing within folds and pool held-out metrics. Offline regression tests cover these failures. Only the current completed comparisons are retained.

E6b remains unrun and E5 remains interrupted, as requested in the original chat. No new model calls or GPU jobs were made during recovery. Generator availability is unverified after the routing fix, so the earlier 401 must not be treated as a conclusive diagnosis of the generator's credentials. Model identifiers are recorded as requested/reported strings; no provider-version equivalence is established by this audit.


### Presentation and notebook workflow revision

The source presentation is now Marp Markdown, exported to PowerPoint, PDF and HTML. Exact source/edited token differences are highlighted in blue/amber without changing the paragraph text. The batch evaluator is `evaluate_detection.py`; the reader-facing workflow is `detection_experiments.ipynb`. Surface analysis is an executed notebook, `surface_analysis.ipynb`, with data checks, pooled metrics, category plots and confusion matrices. Its small shared estimator module is `surface_baselines.py`. The notebooks preserve the established scoring protocol and default to offline execution.

Output retention: follow the SI364 task/date/descriptive-result convention. The retained delivery is `output/detection/261106-calibrated-semantic-detection/`: `results.md` is the readable decision, `summary.json` holds final metrics/comparison aggregates, and `predictions.jsonl` holds the frozen semantic detector and concurrent E1 controls on both final evaluation sets. Completed trial folders and per-item dumps are disposed of; development and earlier findings survive as aggregates in the summary and notebook. Experiment runs retain no files unless `--output-dir` explicitly names a selected dated delivery. No `latest` alias, audit or diagnostic handoff is retained without an explicit request.

Acceptance interpretation before E7: E1 meets the numerical minimum on the rule-built CMIN set (63.25% overall and length-matched, 0 invalid), but no completed prompt variant reaches the 65% strong bar or qualifies for promotion. This supports a completed experiment with limited/negative findings, not a robust detector, general reasoning-deficit claim or reproduction of the original benchmark. Independent validation of the constructed edits remains outstanding.


## 13. Mechanism-directed improvement protocol (6 November 2026)

User-authorized E7 targets the observed asymmetric errors: original specificity 89.25%, edited recall 37.25%. It replaces a single opaque verdict with local semantic checks and a manipulation score, then calibrates one threshold using development labels. It uses no original at inference, category labels, retrieval, generated comparison, voting or ensemble. Development tickers satisfy SHA-256(ticker) modulo 5 = 0: 319 pairs, seven tickers. The remaining 481 pairs/34 tickers are held out from candidate development. Existing E1 aggregate performance has been seen, so this is a prospective intervention on the existing set, not a newly collected external test.

Freeze prompt and threshold before the held-out call. Fit the threshold on development accuracy over the fixed 0.05–0.95 grid in steps of 0.05; break ties toward 0.5, then higher thresholds. Report all 962 held-out items, length-matched accuracy, invalid rate, macro-F1, MCC and category direction against the same-item E1. Strong criterion: accuracy >=65%, invalid <=1%. Promotion additionally requires >=4 percentage points over same-item E1 with consistent category direction. Do not tune after inspecting held-out results. Preserve development/final aggregates in the final report, dispose of trial raw outputs and temporary files. Rule-built data validity remains a limitation, never repaired by silently dropping difficult test examples.

The held-out comparison will rerun the original E1 prompt contemporaneously on the same 962 items and provider, rather than rely only on yesterday’s predictions. A train-fitted TF-IDF similarity check found one held-out original with cosine similarity >0.90 to a development original; retain it in the primary test and report an exclusion sensitivity analysis separately.

E7 uses labeled development examples solely to fit its decision threshold, so it is not a zero-shot method and must be labeled accordingly. Include its uncalibrated 0.50 decision as an ablation to distinguish the semantic-check prompt from the threshold correction. No sampled-output averaging or ensemble is used. All primary scores keep the fixed held-out denominator; invalid responses are reported explicitly rather than hidden.

Frozen before held-out execution: E7 semantic-consistency prompt SHA-256 `1a4e1126cc1ef84ba908ed7ed1f42039bc42912aec746504ea8728e75e4d3148`; threshold **0.20**. Development (638 items): original E1 61.29%; E7 at 0.50 64.89%; calibrated E7 67.24%, 0 invalid. Category accuracies: flipping 73.97%, numerical 62.68%, sentiment 60.34%, causal 72.16%; all exceed the corresponding development E1 values. Final SCORE parsing accepts the explicit terminal field whether preceded by a newline or sentence whitespace; no label-dependent parsing is used.

Fresh confirmation, frozen before any candidate held-out result is inspected: use all available CMIN-US raw files, exclude the original 41 tickers and normalized originals, order candidates by SHA-256("confirmation-261106:" + source-text SHA-1), accept 100 pairs per category with at most five pairs per category/ticker, applying unchanged rules-v1 and acceptance gates. No filtering based on model scores or semantic difficulty. Run the frozen E7/0.20 and a contemporaneous E1 on all 800 items once. The primary historical held-out result is still reported even if confirmation is worse; do not resample this confirmation to reach a threshold. The frozen constructor is `build_pairs_cmin.confirmation_pairs`.


## 14. Frozen E7 result and acceptance (6 November 2026)

| Evaluation | Items | Concurrent E1 | Semantic score at 0.50 | Calibrated E7 at 0.20 | Invalid | Decision |
|---|---:|---:|---:|---:|---:|---|
| heldout | 962 | 0.6476 | 0.6757 | **0.6861** | 0 | strong score passes; promotion does not pass |
| confirmation | 800 | 0.6338 | 0.6700 | **0.6825** | 0 | strong score passes; promotion passes |

Accuracy rises from 64.76% to 68.61% on the 962 historical held-out items and from 63.38% to 68.25% on the 800 fresh items. Both exceed the fixed 65% strong-score criterion without changing the frozen prompt/threshold. The fresh comparison gains 4.875 percentage points with all category directions positive; the historical comparison gains 3.85 points and slightly regresses on Numerical/Flipping, so its stricter promotion verdict remains negative. The latter set had prior diagnostic inspection; the fresh set is the clean confirmation.

The fresh set has 100 pairs per category from 62 unused tickers, no normalized duplicate originals and no old/fresh TF-IDF cosine similarity above 0.90. The historical set has one such near-duplicate to development; its exclusion sensitivity is recorded separately without changing the primary denominator. Reported provider model is deepseek-flash for candidate and controls. The candidate is a single scored call, with no ensemble or output averaging. Development score fitting is explicitly supervised calibration.

Final artifacts: `output/detection/261106-calibrated-semantic-detection/{results.md,summary.json,predictions.jsonl}`, executed notebooks and the updated 15-slide Marp presentation. The final fresh input is `data/cmin-pairs/confirmation-261106.jsonl`. All development raw predictions, temporary runs/logs and old delivery folders are disposed of after verification. Numerical edits and semantic label validity remain research limitations; these results do not establish a general misinformation detector.
