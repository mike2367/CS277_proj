---
marp: true
theme: default
size: 16:9
paginate: true
title: LagHurdle
author: CS277 Project Team, ShanghaiTech University
style: |
  section {
    box-sizing: border-box;
    padding: 42px 64px 48px;
    background: white;
    color: #142e43;
    font-family: Arial, sans-serif;
    justify-content: flex-start;
    font-size: 29px;
    line-height: 1.24;
  }
  section::after { color: #607b89; font-size: 17px; right: 58px; bottom: 22px; }
  h1, h2, p { margin: 0; padding: 0; }
  h1 { font-size: 43px; color: #142e43; line-height: 1.18; letter-spacing: -.6px; }
  h2 { font-size: 25px; font-weight: 400; margin: 15px 0 19px; color: #006f68; }
  section>p:has(img) { flex: 1; display: flex; align-items: center; justify-content: center; }
  section>p>img { max-width: 100%; max-height: 478px; object-fit: contain; }
  section.cover { padding-left: 76px; justify-content: center; }
  section.cover h1 { font-size: 88px; margin: 25px 0 18px; letter-spacing: -2px; }
  section.cover h2 { font-size: 38px; color: #3e5869; margin: 0 0 70px; }
  section.cover p { font-size: 23px; color: #607b89; }
  section.cover p:first-of-type { color: #006f68; font-weight: bold; }
  section.ring { justify-content: center; }
  section.ring h1 { font-size: 40px; }
  section.ring p { margin-top: 27px; font-size: 26px; }
  section.ring strong { font-size: 68px; color: #006f68; }
  section.closing p { font-size: 31px; margin: 28px 0 0; }
  section.closing strong { font-size: 110px; color: #006f68; }
  section.closing h2 { margin: 8px 0; color: #142e43; font-size: 40px; font-weight: 700; }
  section.closing h1 { margin-bottom: 30px; }
  section.scores table { width: 90%; display: table; font-size: 26px; margin: 23px auto 24px; }
  section.scores th, section.scores td { background: white; border: none; border-bottom: 1px solid #c8d6dd; padding: 11px 22px; }
  section.scores th { color: #006f68; }
  section.scores strong { color: #006f68; }
  section.scores p { font-size: 23px; text-align: center; }
---

<!-- _class: cover -->
<!-- _paginate: false -->

![bg right:48% 92%](figures/cover/issuer_network.png)

CS277 Final Project

# LagHurdle

## Forecasting abnormal returns after corporate disclosures

CS277 Project Team
ShanghaiTech University

<!--
At the market open, which companies face an unusually large price move over the next ten trading sessions?

We studied whether a company’s own filings or its peers’ activity gave the better warning.

Sources
CS277 Project Team, LagHurdle, abstract and Figure 2. The cover shows the strongest incoming link for each of the 87 issuers, fitted on 2016–2020 data.
-->

---

# Netflix and Apple had similar risk forecasts

## Netflix’s interval lasted seven sessions. Apple never crossed its threshold

![w:1150](../../figures/case_studies/earnings_paths.png)

<!--
At the open, the model gave Netflix a 31.3% chance of an abnormal interval and Apple 30.4%. Home Depot’s forecast was lower, yet it also had a large move.

We measure the return left after accounting for market conditions. Shading marks a sustained run in the cumulative score. The high threshold must be reached at least once.

Sources
LagHurdle report, Figure 3 and §3.1. The three paths use the first Item 2.02 filing for each issuer in 2022.
-->

---

# What can we forecast at the market open?

## We used earlier filings and prior closes to forecast risk over ten trading sessions

![w:1150](../../figures/method/pipeline.png)

<!--
The upper path uses information available at 09:30 New York time. A filing at or after the open enters the next session.

The lower path measures the outcome. We require a run of at least two sessions above the lower threshold with at least one high crossing. Both thresholds come from the issuer’s training history.

We trained on 2016–2020, validated on 2021 and tested on 2022–2023. Every ten-session outcome ends inside its own split.

Sources
LagHurdle report, Figure 1, Table 1 and §§2.1–2.3. See also docs/pipeline.md.
-->

---

# Abnormal intervals followed 29.5% of earnings days

## The rate was 3.9% on days with no filing within three trading sessions

![w:1150](../../figures/outcomes/filing_rates.png)

<!--
Read the teal bars for the rule used to train and score the models. We counted 218 intervals among 740 earnings stock-days and 1,182 among 30,235 comparison days.

The 7.54-fold ratio describes an association. The no-filing comparison uses a window on both sides of the opening, only for this retrospective analysis.

Sources
LagHurdle report, §3.1. results/benchmark/metrics.json, cohorts. Counts refer to issuer openings, so same-day filings are combined.
-->

---

<!-- _class: ring -->

![bg right:64% 97%](../../figures/graph/circular.png)

# The fitted graph connects 87 issuers

**696** directed links

Each issuer has eight incoming links.

The right circle shows the strongest link for each issuer.

<!--
The two circles keep issuers in identical positions, grouped by industry. Arrows point to the recipient and colors distinguish fitted delays of zero to five trading sessions.

We estimated the links from training-period responses after filings and positive return correlations. Every model input respects the opening-time cutoff.

Sources
LagHurdle report, Figure 2 and §2.4. results/graph/edges.csv contains the 696 fitted links.
-->

---

# Which companies contributed to Target’s forecast?

## Home Depot carried 26.1% of Target’s peer weight, with a one-session delay

![w:1150](../../figures/graph/recipient_examples.png)

<!--
Home Depot is the strongest source for Target. For NVIDIA, KLA has the largest incoming weight, 17.9%, at five sessions.

The weights sum to one for each recipient. They describe how the model combines information and cannot establish that one firm caused another firm’s return.

Sources
LagHurdle report, §2.4. results/graph/edges.csv, recipients TGT and NVDA. HD to TGT has weight 0.261390 and delay 1.
-->

---

<!-- _class: scores -->

# Market-wide information gave the best ranking

## Average precision across 42,804 stock-days in 2022–2023

| Model | Average precision |
|:-------|------------------:|
| Prices | 0.0726 |
| Prices and filings | 0.1272 |
| **Market** | **0.1372** |
| Lag peers | 0.1344 |
| Hybrid | 0.1368 |

The market model pools activity across issuers. The peer model also uses industry and lagged links.

<!--
Only 5.20% of test stock-days had an interval. Average precision measures whether the ranking places these positives near the top. Higher is better.

The first three bars use the same tree model. Adding filings raised average precision by 0.0546. Aggregating market-wide activity added another 0.0100.

The lag model also includes industry and directed peer features. The hybrid mixes its forecasts with a gated neural network.

Sources
LagHurdle report, Table 2 and §3.2. results/benchmark/metrics.json, models.price, local, market, lag and hybrid.
-->

---

# Peer links added no clear ranking gain

## The 95% intervals for the lag model’s comparisons all include zero

![w:1150](../../figures/benchmark/paired_differences.png)

<!--
In the left panel, the local model adds filings to prices. The market model adds broad activity across other issuers. Both gains stay above zero.

The lag model scored 0.0029 below the market model, with an interval from −0.0077 to +0.0030. Holding delays fixed or reassigning sources produced similar rankings.

We resampled whole blocks of trading days 1,000 times. Each draw kept all issuers together. The two panels use different horizontal scales.

Sources
LagHurdle report, Figure 4 and §2.6. results/benchmark/metrics.json, bootstrap.
-->

---

# Only 54 links kept the same delay

## Of 696 links in each training half, 244 appeared in both graphs

![w:1150](../../figures/robustness/seeds_and_edges.png)

<!--
The neural models varied across random seeds. We used three runs and averaged their forecasts before scoring.

For the graph check, we fitted the same method separately on consecutive halves of training. The small overlap makes it difficult to interpret any single delay as a persistent economic relationship.

Sources
LagHurdle report, §§3.3 and 4. results/benchmark/metrics.json, graph and seeds.
-->

---

# Two thirds of intervals were still active on day ten

## The hybrid had the highest interval F1 at 0.155, but often missed the endpoint

![w:1150](../../figures/outcomes/onset_and_censoring.png)

<!--
Of 2,227 positive stock-days, 918 had onset on day one. For 1,495, the interval continued through the last observed session.

An interval still active at the cutoff has an unknown end. We score duration with a survival loss. Where a prediction and observation both exist, the mean end error was 2.03 sessions.

Interval F1 measures overlap and penalizes misses. It addresses a different question from average precision.

Sources
LagHurdle report, §3.4 and Table 2. results/diagnostics/intervals.csv. Hybrid range F1 is 0.154856.
-->

---

# The hybrid underestimated risk after earnings

## It forecast a 24.6% interval rate by day ten. We observed 29.5%

![w:1150](../../figures/calibration/risk_and_onset.png)

<!--
The points above the diagonal show where the observed event rate exceeded the average forecast. On the right, the solid earnings curve exceeds the dashed forecast.

The positive rate fell to 2.22% in validation and rose to 5.20% in testing. The probability adjustment fitted on 2021 did not transfer well.

Sources
LagHurdle report, Figure 5 and §3.5. results/benchmark/metrics.json, incidence and calibration_curves.
-->

---

# Four daily alerts caught 17.5% of positive cases

## The hybrid flagged 390 of 2,227 positive stock-days across 87 issuers

![w:1150](../../figures/alerts/precision_recall.png)

<!--
At each opening, we selected the four highest scores independently of every other day. The vertical dotted line marks this capacity.

The hybrid produced 1,968 alerts. Of these, 390 were followed by an interval, giving 19.82% precision. Recall uses all 2,227 positives as its denominator.

Adjacent ten-session windows may reflect the same price shock, so these are stock-days rather than independent events.

Sources
LagHurdle report, §3.8. results/diagnostics/daily_ranking.csv, hybrid at four alerts.
-->

---

<!-- _class: closing -->

# The alerts help prioritize stocks for review

**19.8%**

## of flagged stock-days had an abnormal interval

Across all stock-days, the rate was 5.2%.

Filings and market activity improved risk ranking.
Peer delays and return direction remained uncertain.

<!--
Reviewing the four alerts concentrated abnormal intervals at 3.81 times the base rate. The market model gave the strongest ranking overall.

A separate directional check lost 13.03 basis points per alert after a hypothetical ten-basis-point round trip. The most defensible use here is prioritizing stocks for review.

Sources
LagHurdle report, §§3.8 and 5. results/benchmark/metrics.json, models.hybrid and simulation.hybrid.
-->
