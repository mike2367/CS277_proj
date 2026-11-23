"""D0: build demo data slice — 10 tickers, prices + anchored deduped events.

Data quirks handled here (see data/audit_report.md):
  - news files are TSV, price files are CSV
  - news timestamps are UTC (proposal §2.1 hour-distribution check); anchor rule:
      intraday (09:30-16:00 ET)  -> next trading day
      after close / non-trading  -> next trading day
      before open on trading day -> same day
  - tickers C/SPG/WFC/DDpA have no common-stock price file; SNAP/UNP are case
    variants. The 10 demo tickers are all exact matches, so no remap needed.
"""
import hashlib, os
from datetime import time as dtime
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMIN = os.path.join(ROOT, "..", "data", "CMIN-Dataset", "CMIN-US")
OUT = os.path.join(ROOT, "data")
TICKERS = ["AAPL", "MSFT", "AMZN", "TSLA", "JPM", "XOM", "NVDA", "PFE", "BA", "DIS"]

STRONG_PAT = (r"earning|eps\b|profit|revenue|guidance|forecast|merger|acqui|takeover|"
              r"\bdeal\b|fda|lawsuit|\bsec\b|downgrade|upgrade|dividend|buyback|"
              r"recall|bankrupt|layoff|\bceo\b|stock split|s&p 500")

def build_prices() -> pd.DataFrame:
    frames = []
    for t in TICKERS:
        p = pd.read_csv(os.path.join(CMIN, "price", "raw", f"{t}.csv"),
                        parse_dates=["Date"])
        p = p.rename(columns={"Date": "date", "Adj Close": "adj_close"})
        p["ticker"] = t
        frames.append(p[["date", "ticker", "adj_close", "Volume"]]
                      .rename(columns={"Volume": "volume"}))
    prices = (pd.concat(frames).sort_values(["ticker", "date"])
              .reset_index(drop=True))
    prices.to_parquet(os.path.join(OUT, "prices.parquet"))
    return prices

def build_events(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    frames = []
    for t in TICKERS:
        d = pd.read_csv(os.path.join(CMIN, "news", "raw", f"{t}.csv"),
                        sep="\t", dtype=str)
        d["ticker"] = t
        frames.append(d)
    news = pd.concat(frames, ignore_index=True)
    news["ts_utc"] = pd.to_datetime(news["time"], utc=True)
    news["ts_et"] = news["ts_utc"].dt.tz_convert("America/New_York")
    norm = (news["title"].str.lower()
            .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    news["canonical_id"] = [hashlib.md5(s.encode()).hexdigest()[:16] for s in norm]
    news = news.sort_values("ts_utc")
    events = news[~news.duplicated(["ticker", "canonical_id"])].copy()

    cal = calendar.sort_values()
    day_pos = {d: i for i, d in enumerate(cal)}

    def anchor(ts: pd.Timestamp) -> pd.Timestamp:
        d = ts.normalize()
        i = day_pos.get(d, -1)
        tm = ts.time()
        if i >= 0 and dtime(9, 30) <= tm <= dtime(16, 0):   # intraday -> next day
            j = i + 1
        elif i >= 0 and tm < dtime(9, 30):                  # pre-open -> same day
            j = i
        else:                                                # after close / holiday
            j = np.searchsorted(cal.values, np.datetime64(d)) 
            if i >= 0:                                       # trading day, post-close
                j = i + 1
        return cal[min(j, len(cal) - 1)]

    events["anchor_date"] = [anchor(ts) for ts in events["ts_et"]]
    events["is_strong"] = norm[events.index].str.contains(STRONG_PAT, regex=True)
    cols = ["ticker", "ts_utc", "ts_et", "anchor_date", "title", "summary",
            "link", "canonical_id", "is_strong"]
    events[cols].to_parquet(os.path.join(OUT, "events.parquet"))
    return events[cols]

if __name__ == "__main__":
    prices = build_prices()
    cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
    events = build_events(cal)
    print(f"prices: {len(prices)} rows, {prices['ticker'].nunique()} tickers, "
          f"{cal.min().date()} -> {cal.max().date()}, {len(cal)} trading days")
    print(f"events: {len(events)} deduped (from {events['is_strong'].size} kept), "
          f"strong: {int(events['is_strong'].sum())}")
    print(events.groupby("ticker").size())
