# From financial paragraphs to detection and diagnosis

A single-paragraph detector identifies possible manipulation; a paired-input classifier identifies the kind of edit when the original is available. Both use fixed prompts and the same evaluation pairs, with different inputs and label spaces.

Let $x_j^{(0)}$ and $x_j^{(1)}$ denote original and edited paragraphs, $g_j$ their ticker, $k_j\in\mathcal K$ the edit category, and $\mathbf 1[\cdot]$ the indicator function. Here $\mathcal K=\{\text{Flipping, Numerical, Sentiment, Causal}\}$.

## 1. Input paragraphs and construction labels

CMIN supplies original financial news; deterministic category-specific edits produce

$$
x_j^{(1)}=T_{k_j}(x_j^{(0)}).
$$

Construction gates constrain length and token overlap, preserving numbers except in Numerical edits. Task 1 receives each paragraph separately, with label $y=0$ for the original and $y=1$ for the edit. Task 2 receives the explicitly identified pair and predicts $k_j$. Construction labels, pair IDs and ticker metadata never enter either model prompt.

## 2. Task 1: reference-free detection

For fixed model $M$ and detection prompt $P_1$,

$$
r_i=M(P_1,x_i),\qquad s_i=\frac{\operatorname{parseScore}(r_i)}{100},\qquad
\hat y_i=\mathbf 1[s_i\geq\tau^*].
$$

The prompt checks direction/actors, numerical relationships, intensity/certainty and causal links. One call returns short local evidence and a terminal `SCORE: 0–100`. No original counterpart or retrieval is supplied.

Let $\mathcal D$ contain development items selected by $\operatorname{SHA256}(g_j)\bmod5=0$. Fit

$$
\tau^*=\underset{\tau\in\{0.05,0.10,\ldots,0.95\}}{\arg\max}
\frac1{|\mathcal D|}\sum_{i\in\mathcal D}\mathbf 1[\mathbf 1[s_i\geq\tau]=y_i].
$$

All development scores must be valid. Ties favor proximity to 0.50, then the larger threshold. The selected $\tau^*=0.20$ and prompt remain frozen during evaluation; no model weights are trained.

## 3. Task 2: comparative diagnosis

With fixed diagnosis prompt $P_2$,

$$
r_j^{(2)}=M(P_2,x_j^{(0)},x_j^{(1)}),\qquad
\hat k_j=\operatorname{parseType}(r_j^{(2)})\in\mathcal K.
$$

The model compares changed wording and identifies the primary semantic edit: reversed direction/claim (Flipping), altered magnitude (Numerical), changed intensity/certainty (Sentiment), or changed causal/temporal relation (Causal). One call returns short evidence and exactly one terminal `TYPE: <category>`. There are no demonstrations, fitted thresholds, generated references or test-set tuning.

Both evaluators request `deepseek-chat` with temperature 0 and reasoning disabled. Returned model identifiers are retained with every prediction. Unparseable outputs and exhausted request failures remain invalid observations.

## 4. Evaluation on the same pairs

| Set | Pairs / tickers | Task 1 | Task 2 |
|---|---:|---|---|
| Development | 319 / 7 | 638 items; threshold fitting | Not used |
| Held-out | 481 / 34 | 962 single-paragraph decisions | 481 edit-type decisions |
| Fresh confirmation | 400 / 62 | 800 single-paragraph decisions | 400 edit-type decisions |

Fresh confirmation excludes every original-corpus ticker. Inputs and cohort membership are checked against the retained Task-1 records. Prompt and input hashes preserve the Task-2 protocol.

For valid predictions $\mathcal V$, accuracy is $|\mathcal V|^{-1}\sum_{i\in\mathcal V}\mathbf 1[\hat y_i=y_i]$, substituting $\hat k_j,k_j$ for Task 2. Report macro-F1, MCC, invalid counts, per-category accuracy and 95% ticker-cluster bootstrap intervals (5,000 resamples). Task 2 also reports a four-class confusion matrix with an invalid-output column. Task 1 additionally reports length-matched accuracy (ratio 0.85–1.15) and a concurrent zero-shot reference.

Task-1 acceptance requires ≥65% accuracy; promotion also requires ≥4 percentage-point gain and no category regression. Task 2 measures paired semantic diagnosis, so its accuracy is not a same-task improvement over Task 1. Both measure local rule-built edits, without independent expert validity review or evidence of general factual reliability.
