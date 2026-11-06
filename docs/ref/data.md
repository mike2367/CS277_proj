# Reference Data Sources

Candidate datasets, feeds, and structured inputs for the CausalLagStock foundation
(event-type lag discovery + lag-aware stock-movement prediction). URLs verified as
reachable on 2026-10-09 unless noted. "Where to use" maps each source onto the pipeline
of `docs/causal_lag_structure.md` (Stage 1 event grounding, Stage 2 lag learning,
Stage 3 prediction, or Verification).

## 1. Core Task Datasets

| Source | Brief content | Source URL | Data type | Where to use |
|---|---|---|---|---|
| FNSPID | 15.7M time-aligned financial news + 29.7M price records for 4,775 S&P 500 firms, 1999–2023 | https://huggingface.co/datasets/Zihan1004/FNSPID | News text + daily OHLCV, time-aligned | Stage 1 raw news; Stage 2/3 price series; already the primary corpus in `src/phase2/download_data.py` |
| CMIN-Dataset | Aligned US/CN financial text + prices used by Causality-Guided Multi-Memory Interaction Network (ACL 2023) | https://github.com/MidJiang/CMIN-Dataset | News text + daily prices, multi-market | Stage 2/3 second-domain evaluation (CMIN-US arm used in the ICDM draft); cross-market robustness of the lag matrix |
| StockNet | ACL-2018 tweet + historical-price benchmark, S&P 500, 2014–2016 | https://github.com/yumoxu/stocknet-dataset | Tweets + daily OHLCV | Stage 3 baseline comparison; social-signal ablation vs. news |
| EDT (TradeTheEvent) | Event-annotated corporate news, event detection + magnitude, CRSP-aligned | https://github.com/Zhihan1996/TradeTheEvent | Structured event labels + prices | Stage 1 extraction supervision; event-type taxonomy grounding; verification anchors |

## 2. News, Filings and Event Corpora (extend Stage 1)

| Source | Brief content | Source URL | Data type | Where to use |
|---|---|---|---|---|
| SEC EDGAR full-text + APIs | All US public filings (8-K, 10-Q, 10-K, Form 4), structured company facts | https://www.sec.gov/edgar/sec-api-documentation | Official company filings + XBRL facts | Stage 1 grounding of company/exec/insider events (C1,C3,C5,K2); point-in-time timestamps for verification |
| SENTiVENT | Gold company-specific economic event corpus (ACE/ERE-compatible triggers, args, coreference) | https://github.com/Ghostwritten/SENTiVENT | Annotated event corpus | Stage 1 event-type mapping; edge-level verification of event pairs |
| EFSA | Event-level financial sentiment with company–industry–event–sentiment quintuples | https://github.com/DAMO-NLP-SG/EFSA | Annotated event–sentiment | Stage 1 polarity/scope labels; richer event features |
| Financial PhraseBank | 4,840 human-annotated financial sentiment sentences | https://huggingface.co/datasets/takala/financial_phrasebank | Sentence sentiment labels | FinBERT sanity check / polarity head warm-start |
| Macro-financial releases (FRED) | Official macro time series (CPI, rates, GDP, unemployment) with exact release timestamps | https://fred.stlouisfed.org/ | Numerical macro time series + release calendar | Stage 1 M-series event grounding; Stage 2 **ground-truth lag anchors** (macro release → policy/rate edges) |
| GDELT | Global news event database, coded events with dates and geography | https://www.gdeltproject.org/ | Global coded events, daily | Stage 1 geopolitical event (G1,G2) coverage; cross-asset macro propagation |

## 3. Market, Cross-Sectional and Alternative Data (augment Stage 2/3)

| Source | Brief content | Source URL | Data type | Where to use |
|---|---|---|---|---|
| Alpha Vantage | Intraday/daily OHLCV, technical indicators, earnings calendar, FX, macro | https://www.alphavantage.co/ | Market time series + fundamentals API | Stage 3 price-window enrichment (volume/vol features); event-window alignment beyond close-to-close |
| Yahoo Finance / yfinance | Free daily/intraday OHLCV, splits, dividends, sector metadata | https://github.com/ranaroussi/yfinance | Market time series + metadata | Already used in `download_sp100_prices.py`; sector/industry relations for stock graph |
| NASDAQ / exchange calendars | Trading-day calendars per venue | https://www.nasdaq.com/market-activity | Calendar | Trading-day lag `T` normalization, holiday alignment for `Δτ` |
| Options / implied volatility surfaces | IV surface, Greeks, term structure | https://www.cboe.com/delayed_quotes/ | Options quotes | Stage 3 horizon calibration; test whether `T` edges predict IV-term shifts |
| Short interest / borrow data | Bi-monthly short interest, borrow rates | https://www.finra.org/finra-data/short-interest | Position/flow data | Stage 3 event-conditioned flow features; verification of litigation/earnings edges |
| Institutional holdings (13F) | Quarterly holdings of large managers | https://www.sec.gov/edgar/sec-api-documentation | Holdings filings | Cross-stock propagation graphs; ownership-weighted `A` priors |
| Supply-chain / customer-supplier graphs | Firm-to-firm trade relations (10-K disclosures, Compustat segment) | https://github.com/ruc-aimc-lab/SupplyChain | Firm relation graph | Stock-level graph for Stage 3; cross-firm edge priors to compare with `A` |

## 4. Recommended Additions (specific to lag verification)

| Source | Brief content | Source URL | Data type | Where to use |
|---|---|---|---|---|
| Event-study / abnormal-return toolkits | Carhart/Fama-French factor returns for CAR estimation | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html | Factor returns | Verification G1: compute CARs to test if high-`A` edges are followed by significant abnormal returns at lag `T` |
| Sell-side analyst revisions | Consensus estimates and rating changes | https://www.lseg.com/en/data-analytics (I/B/E/S), paid | Analyst + consensus | K1 edges; surprise computation `s_i` in Stage 1 Eq. (5) |
| Earnings call transcripts | Prepared remarks + Q&A with speaker | https://www.sec.gov/edgar/sec-api-documentation (8-K/EX-99) | Transcript text | C1 event grounding; intraday lag resolution |
| Intraday news-tick alignment | Minute-level news arrival + quote/trade | commercial (e.g. Polygon https://polygon.io/) | High-frequency ticks | Sharpen `T` below daily resolution; test sub-day delays |

## 6. Core Dataset Selection (for the lag-prediction project)

Candidate selection for **`docs/archive/pipeline_design_causal_lag_26-10-09.md`**, whose target is the event→stock
lag. A corpus qualifies only if it has (1) timestamps fine enough to anchor an event to a
trading session, (2) aligned daily prices, (3) enough events per stock, (4) redistributable
terms. No candidate satisfies all four; we therefore use two datasets for complementary roles.

Measured directly on the local copies (not from documentation):

| Property | **CMIN-US** | **CMIN-CN** | **FNSPID** |
|---|---|---|---|
| Location | `data/CMIN-Dataset/CMIN-US` | `data/CMIN-Dataset/CMIN-CN` | HF cache (partial) |
| Tickers | 110 (top US by mkt cap) | 300 (CSI300) | 4,775 |
| News records | **871,759** | **1,344,835** | 15.7M (5.7 GB cached) |
| Span | 2018-01-01 → 2021-12-31 | 2018-01-01 → 2021-12-31 | 1999 → 2023 |
| **News timestamp precision** | **intraday (`HH:MM:SS`)** | **date-only ($h\equiv0$)** | **date-only in practice**¹ |
| Price bars | 110,879 daily | daily | daily |
| Event-type annotation | ✗ raw text | ✗ raw text | ✗ raw text |
| Ticker↔price join | 110/110 | 300/300 | partial |
| License | MIT | MIT | conflicting² |

¹ **Measured:** of 3,000,001 scanned FNSPID rows, **1.87%** had a non-midnight time; the modal
value was `00:00` (2,944,028 rows). `Date` is `YYYY-MM-DD 00:00:00 UTC` — a date with a cosmetic
time component. Do **not** treat FNSPID as intraday.
² FNSPID's HF card says CC BY-NC-4.0 ("Commercial use… strictly prohibited") while the GitHub
README (2024-07-24) says "All the right for commercial use and research use are released."
**Unresolved — settle before publication.** CMIN's MIT is unambiguous.

**Decision — two datasets, three roles:**

- **D1. CMIN-US — primary corpus.** The only candidate with intraday news timestamps **and**
  complete local price alignment **and** a clean license; 871,759 events across 110 tickers is
  ample for per-type lag estimation. Headline results are computed here.
- **D2. CMIN-CN — cross-market replication.** Same schema, disjoint market, 1.34M events. Its
  date-only timestamps make it unusable for fine lag resolution, so it serves strictly as a
  *transfer* test: does lag structure estimated on US events predict binned lags on CN events?
- **D3. FNSPID — scale / regime extension (deferred).** Adds 1999–2023 and 4,775 tickers for
  regime-stability tests. Deferred because the local cache is partial (5.7 GB), timestamps are
  date-only, and the license is unresolved. Its `Publisher`/`Author`/`Url` columns are
  nonetheless the best available source for the **source-credibility** feature $r^{\text{cred}}_i$,
  which CMIN lacks.

**Rejected, with reasons:** **StockNet** — tweets, 88 tickers, 2014–2016, too small.
**EDT/TradeTheEvent** — has the closest thing to reaction horizons (minute-level `pub_time`,
1/2/3-day closes) but is **hard-capped at 3 trading days**, truncating exactly the lags this
project measures; tickers are auto-assigned with author-acknowledged errors. **EFSA** (7 coarse
+ 43 fine human types, Fleiss $\kappa{=}0.62$) and **SENTiVENT** (Rich-ERE-derived) carry
excellent taxonomies but **no prices at all**, so neither can produce a lag label.

### Corrections to this document

Three URLs above are wrong and should be used in their corrected form:

| Wrong | Correct |
|---|---|
| `github.com/MidJiang/CMIN-Dataset` | **`github.com/BigRoddy/CMIN-Dataset`** |
| `github.com/DAMO-NLP-SG/EFSA` | **`github.com/cty1934/EFSA`** |
| `github.com/Ghostwritten/SENTiVENT` | **`github.com/GillesJ/sentivent-*`** |

Also note: **FRED** `releases/dates` returns **date-only** (`{release_id, release_name, date}`)
and requires a free API key; intraday release times exist **only on the HTML release calendar**
("All times are US Central Time"). Use `output_type=4` (Initial Release Only) and ALFRED vintages
for point-in-time discipline. SEC EDGAR and BLS returned **403** from this environment
(User-Agent/edge policy), so `acceptanceDateTime` format and CPI release times remain
**unverified** and are not used as anchors.

## 5. Notes and Caveats

- Rows marked paid/commercial (I/B/E/S, Refinitiv, CBOE live, Polygon) require a license;
  free mirrors are inconsistent.
- FNSPID / Financial PhraseBank downloads from HuggingFace intermittently time out in
  CI; pin a commit or mirror to a local snapshot.
- SEC EDGAR requires a descriptive `User-Agent` header; direct browser HEAD requests may
  return 403.
- All event timestamps must be converted to a single exchange-timezone trading calendar
  before computing `Δτ`; otherwise `T` absorbs holiday artifacts (see G7).
- Prefer point-in-time vintages (FRED ALFRED, EDGAR acceptance timestamps) over revised
  series to avoid look-ahead in `τ_i` and in lag labels.
