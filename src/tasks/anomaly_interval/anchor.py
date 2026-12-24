"""Phase 1.2: UTC -> America/New_York session anchoring (proposal §2.1).

Rule (timestamps are UTC per the corpus hour-distribution check):
  trading day, 09:30 <= t <= 16:00 ET  -> next trading day
  trading day, t < 09:30 ET            -> same trading day
  after close / weekend / holiday      -> next trading day
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_OPEN, MIN_CLOSE = 9 * 60 + 30, 16 * 60


def anchor_dates(ts_utc: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """First strictly later opening. Never fold releases beyond the sample into its last day."""
    if calendar.empty or not calendar.is_monotonic_increasing or calendar.has_duplicates:
        raise ValueError("Expected a non-empty, increasing trading calendar")
    et = pd.DatetimeIndex(ts_utc).tz_convert("America/New_York")
    days = et.normalize().tz_localize(None).to_numpy()
    mins = (et.hour * 60 + et.minute).to_numpy()
    cal = calendar.to_numpy()
    idx = np.searchsorted(cal, days)
    idx = np.clip(idx, 0, len(cal) - 1)
    is_trading = cal[idx] == days
    anchor = idx + np.where(is_trading & (mins >= MIN_OPEN), 1, 0)
    valid = (~et.isna()) & (days >= cal[0]) & (days <= cal[-1]) & (anchor < len(cal))
    result = np.full(len(days), np.datetime64("NaT"), dtype=cal.dtype)
    result[valid] = cal[anchor[valid]]
    return pd.Series(result, index=ts_utc.index, name="anchor_date")


def anchor_validation(news: pd.DataFrame, ret: pd.DataFrame, adj: pd.DataFrame,
                      calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Internal timezone check (proposal §4.2): ET-anchored daily news counts
    must correlate more strongly with same-day |r| and volume than naive
    UTC-date counts."""
    from . import config
    prices = pd.read_parquet(config.load().precomputed / "prices.parquet")
    vol = prices.pivot(index="date", columns="ticker", values="volume").sort_index()
    absr = ret.abs()

    et = pd.DatetimeIndex(news["ts_utc"]).tz_convert("America/New_York")
    rows = []
    for scheme, days in [
        ("A_ts_as_ET_naive", pd.DatetimeIndex(news["ts_utc"]).tz_convert(None).normalize()),
        ("B_ts_as_UTC_to_ET_date", et.tz_localize(None).normalize()),
        ("C_B_plus_anchor_rule", anchor_dates(news["ts_utc"], calendar)),
    ]:
        counts = (pd.DataFrame({"ticker": news["ticker"].to_numpy(), "day": days})
                  .value_counts().rename("n").reset_index())
        merged = counts.merge(
            absr.stack().rename("abs_r"), left_on=["day", "ticker"], right_index=True
        ).merge(
            vol.stack().rename("volume"), left_on=["day", "ticker"], right_index=True
        )
        rows.append({
            "scheme": scheme,
            "corr_|r|": round(merged["n"].corr(merged["abs_r"], method="spearman"), 4),
            "corr_volume": round(merged["n"].corr(merged["volume"], method="spearman"), 4),
        })
    return pd.DataFrame(rows).set_index("scheme")
