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
│   │   ├── run_task1.py          # batch runner, parser, metrics
│   │   ├── reconstruct_pairs.py  # release → pairs
│   │   ├── task1_probe.py        # lexical/style ceiling + length control
│   │   ├── release_probe.py      # category signal in the release alone
│   │   └── figures.py            # paper-figure renderer for a deliverable
│   └── utils/paths.py            # DATA / RFC_DATA / RUNS / RESULTS + .env loader
├── data/rfc-bench/{release,cache}/, pairs.jsonl      # gitignored
├── output/rfc_bench/<stamp>-<variant>/               # gitignored run artefacts
├── docs/                                             # spec, registers, archive
└── doc/prompts/                                      # gitignored run contracts
```

Rules: files are named for the research task, never for a person, member or slide number. Course-presentation results live outside this repository in `../pre-26-11-10/<task>/`; this repository holds code, data and run output only.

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
| `output/rfc_bench/<stamp>-<variant>/predictions.jsonl` | per-item raw output, parsed label, usage |
| `output/rfc_bench/<stamp>-<variant>/summary.json` | metrics, per-category, elapsed |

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

**Controls on the same 400 items:**

| Control | Items | Acc | Length-matched acc | Macro-F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Lexical TF-IDF, `GroupKFold` on ticker | 400 | **0.6734** | **0.6725** | 0.6674 | 0.3606 |
| Style only | 400 | 0.5134 | 0.5125 | 0.5079 | 0.0273 |
| Lexical + style | 400 | 0.6350 | 0.6325 | 0.6330 | 0.2729 |
| Unpaired LLM control (`zero_shot`) | 400 | 0.6250 | 0.6429 (n=84) | 0.5955 | 0.2970 |

The full-set probe (its own 1,600 items) gives: lexical 0.6996 / 0.6994, style 0.5152, lexical + style 0.6728 / 0.6737. **E1 is at the lexical + style level (0.6300 vs 0.6350) and below TF-IDF alone (0.6734): the model does not beat a surface classifier on this set.** Its per-category profile differs — better on flipping (0.71 vs 0.520 lexical) and much worse on causal (0.71 vs 0.890) and sentiment (0.55 vs 0.610) — but the aggregate is surface-level.

Every accepted rule edit keeps the length ratio in 0.988–1.060, so all 400 items are inside the length-matched band and the decision metric equals all-item accuracy by construction. At n = 400 the paired design resolves differences of roughly 4–7 points at 80 % power (McNemar, observed discordance 8.5–22.5 %), so a true +0.04 effect is at the edge of detectability; the observed estimates are +0.015 or lower, which does not support promotion.

### 9.1 Decisions

- **E5 is inconclusive, not promoted.** Deliberation is the only variant with a positive point estimate (+0.0150) but the gain is not significant (p = 0.598), below the +0.04 rule, and inconsistent across categories. Two larger replications were run on the now-funded `https://api.deepseek.com` transport (`deepseek-reasoner`, budget 16384): an earlier attempt stopped at 1,255/1,600 items when the balance was exhausted (345 invalid, 21.6 %), and a 2026-11-06 run captured 1,362/1,600 items (682/800 pairs) before its process was stopped, at **0.6458** length-matched, MCC 0.3185, invalid 1 (0.07 %). Both larger samples land within 0.002 of the 400-item 0.6450, so the +0.0158 over E1 (0.6325) is stable but still under the +0.04 margin, with the same mixed direction (flipping 0.775, numerical 0.688, sentiment 0.518, causal 0.602). Depth may help slightly and the effect is not a small-sample artefact, but it does not clear the promotion bar; E5 stays not promoted.
- **E4 is rejected.** 0.6300 → 0.6050 (p = 0.337); its macro-F1 is the highest of the non-thinking variants (0.6033) but accuracy and MCC are below E1, i.e. the three-way labels redistribute errors rather than reduce them.
- **E3 is rejected.** 0.6300 → 0.6000; two in-context examples do not transfer to CMIN paragraphs and the per-category direction is mixed.
- **E2 is rejected.** 0.6300 → 0.5850 (p = 0.025); structured claim listing loses accuracy, concentrated in causal (0.58 vs 0.71) and numerical (0.53 vs 0.55).
- **E6 is rejected on mechanism, not just score.** 0.4975 with MCC −0.0061. Inspection shows why: the reconstruction call drops the manipulated detail (e.g. removes "intentionally"), but it also drops detail from faithful paragraphs, so paragraph A is systematically the more specific/suspicious option and the model defaults to A. The comparison has no calibrated reference; the forced A/B choice is near-random.
- **The unpaired control is degenerate for Task 1.** Each item is judged alone, so the model never sees the counterpart and its accuracy is invariant to pairing (0.6250 vs 0.6300 paired). It cannot separate style from signal in a single-paragraph task; the lexical probe's per-category profile carries that role instead.
- **Overall:** the minimum claim (≥0.60 all-item, ≥0.58 length-matched) is met by the E1 reference only; the strong 0.65 bar is not met by any variant with adequate sample (E5 0.6450 is 0.005 short and inside noise); and the surface probe beats every LLM variant. On this rule-built set, **prompting does not solve reference-free detection** — the result is a clean negative, not a promoted method.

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
| Realised set | **800 accepted pairs, 200 per category, 41 tickers, 0 constraint violations**; length ratio 0.988–1.060 (mean 1.007); token Jaccard 0.895–1.000 (mean 0.970) |

Limits that must travel with every result: CMIN spans 2018–2022, the rewrites are rule edits rather than expert-validated human rewrites, and the edit cues are visible to a surface model. The mandatory lexical probe measures that exposure (§11.1); the unpaired control and the length-matched subset remain mandatory.

### 11.1 Surface baseline on the rule-built pairs (measured 2026-11-06)

`src/tasks/rfc_bench/task1_probe.py` on the 800 accepted pairs (1,600 items), `GroupKFold(k=5)` on the 41 tickers:

| Model | All-item acc | Length-matched acc | Macro-F1 | MCC |
|---|---:|---:|---:|---:|
| Style only | 0.5152 | 0.5150 | 0.5124 | 0.0307 |
| Lexical TF-IDF (1–2 grams) | **0.6996** | **0.6994** | 0.6940 | 0.4143 |
| Lexical + style | 0.6728 | 0.6737 | 0.6706 | 0.3501 |

Per-category accuracy of the lexical + style model: causal **0.935**, sentiment 0.682, numerical 0.542, flipping 0.535. The causal connectives and the inserted sentiment intensifiers are therefore near-perfectly separable by surface form, while flipping and numerical edits are not. Consequence: the LLM ladder is judged against a **0.6996 lexical ceiling**, not against 0.50, and a variant that only matches the probe has not demonstrated semantic detection. This is a property of the rule generator, disclosed with every result.

Because every accepted rule edit keeps the length ratio inside 0.988–1.060, all 1,600 items fall inside the 0.85–1.15 length-matched band; the decision metric and all-item accuracy therefore coincide by construction, and the length artefact that limited the reconstructed RFC pairs cannot operate here.

**Verified access, 2026-11-05 (run `df170eaf`, evidence in `output/source_search/`).** `huggingface.co` is unreachable from this network; `hf-mirror.com` serves the Hub API and file bytes. No candidate ships paragraphs with their manipulations, so the builder stays necessary. FNSPID is the only larger paragraph pool: `Stock_news/All_external.csv` (5.73 GB) is 1.71 % non-empty in sampled regions and positionally heterogeneous, and `nasdaq_exteral_data.csv` (23.2 GB) is symbol-sorted so a Range read returns one ticker at a time. Both are optional scale-ups requiring a user-side download, not a benchmark substitute. Gated corpora (`TheFinAI/en-fmd`, `Brianferrell787/financial-news-multisource`) need a Hub token acceptance before they can be evaluated at all.
