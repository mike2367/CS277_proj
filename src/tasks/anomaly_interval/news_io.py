"""Read the raw CMIN-US news files (TSV) into one typed dataframe."""
from __future__ import annotations

import glob
import os

import pandas as pd

from .config import Cfg, load

_COLS = ["date", "time", "ticker", "name", "title", "summary", "link"]


def read_raw_news(cfg: Cfg | None = None, tickers: list[str] | None = None) -> pd.DataFrame:
    cfg = cfg or load()
    files = sorted(glob.glob(os.path.join(cfg.cmin, "news", "raw", "*.csv")))
    frames = []
    for f in files:
        tk = os.path.basename(f)[:-4].upper()
        if tickers is not None and tk not in tickers:
            continue
        d = pd.read_csv(f, sep="\t", dtype=str)
        d.columns = [c.strip().lower() for c in d.columns]
        d["ticker"] = tk
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out["ts_utc"] = pd.to_datetime(out["time"], utc=True)
    return out
