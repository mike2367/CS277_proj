"""Loaders over data/precomputed (built in Phase 0.3)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import Cfg, load


def load_returns(cfg: Cfg | None = None) -> pd.DataFrame:
    cfg = cfg or load()
    return pd.read_parquet(cfg.precomputed / "returns_matrix.parquet")


def load_adj_close(cfg: Cfg | None = None) -> pd.DataFrame:
    cfg = cfg or load()
    return pd.read_parquet(cfg.precomputed / "adj_close_matrix.parquet")


def load_factors(cfg: Cfg | None = None) -> pd.DataFrame:
    cfg = cfg or load()
    return pd.read_parquet(cfg.precomputed / "factor_returns.parquet")


def load_calendar(cfg: Cfg | None = None) -> pd.DatetimeIndex:
    cfg = cfg or load()
    return pd.DatetimeIndex(json.load(open(cfg.precomputed / "calendar.json")))


def load_sector_map(cfg: Cfg | None = None) -> pd.Series:
    cfg = cfg or load()
    return pd.read_csv(cfg.sector_map).set_index("ticker")["gics_sector"]


def sector_ex_self(ret: pd.DataFrame, factors: pd.DataFrame, ticker: str,
                   sector: pd.Series) -> pd.Series:
    """Equal-weight sector return excluding the ticker itself.

    factor stores (n * mean); ex-self = (n*mean - r_s) / (n - 1).
    """
    sec = sector[ticker]
    n = int(factors[f"sector_n::{sec}"].iloc[0])
    assert n >= 2, f"sector {sec} has <2 usable members"
    return (n * factors[f"sector_ew::{sec}"] - ret[ticker]) / (n - 1)
