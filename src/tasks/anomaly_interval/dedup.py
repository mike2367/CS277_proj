"""Phase 1.1: canonical story id and syndication dedup statistics.

canonical id = md5 of the normalised title (lowercase, non-alnum -> space,
collapsed). A story is any distinct canonical id; a news row is a duplicate
if an earlier row (by UTC time) carries the same id under the same ticker.
Cross-ticker syndication = id appearing under more than one ticker.
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

_NORM = re.compile(r"[^a-z0-9]+")


def normalize_title(title: str) -> str:
    return _NORM.sub(" ", str(title).lower()).strip()


def canonical_id(title: str) -> str:
    return hashlib.md5(normalize_title(title).encode()).hexdigest()[:16]


def add_canonical(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["canonical_id"] = [canonical_id(t) for t in out["title"]]
    return out


def dedup_stats(df: pd.DataFrame) -> dict:
    """df needs columns ticker, ts_utc, canonical_id (sorted or not)."""
    d = df.sort_values("ts_utc")
    same_ticker_dup = d.duplicated(["ticker", "canonical_id"]).mean()
    cross = d.groupby("canonical_id")["ticker"].nunique()
    syndicated_ids = set(cross[cross > 1].index)
    return {
        "rows": len(d),
        "stories": d["canonical_id"].nunique(),
        "same_ticker_dup_share": round(float(same_ticker_dup), 4),
        # proposal wording: share of stories appearing under >1 ticker
        "cross_ticker_story_share": round(float(cross.gt(1).mean()), 4),
        # row-level view of the same phenomenon (larger, kept for reference)
        "cross_ticker_row_share": round(float(d["canonical_id"].isin(syndicated_ids).mean()), 4),
    }
