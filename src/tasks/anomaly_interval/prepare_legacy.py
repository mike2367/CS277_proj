"""Rebuild optional CMIN-US integration data from local files without a network connection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import REPO
from .anchor import anchor_dates
from .config import load
from .dedup import add_canonical
from .extract import extract_frame


def price_tables(folder: Path, sector: pd.Series):
    frames = []
    for source in sorted(folder.glob("*.csv")):
        ticker = source.stem.upper()
        if ticker not in sector.index:
            continue  # preferred shares are not the matching common stocks
        df = pd.read_csv(source, usecols=["Date", "Adj Close", "Volume"], parse_dates=["Date"])
        df.columns = [name.lower().replace(" ", "_") for name in df.columns]
        frames.append(df.assign(ticker=ticker))
    prices = pd.concat(frames, ignore_index=True)
    adj = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    returns = adj.pct_change(fill_method=None)
    factors = pd.DataFrame({"market_ew": returns.mean(axis=1)})
    for group, members in sector.reindex(adj.columns).groupby(sector):
        r = returns[members.index]
        factors["sector_ew::" + group] = r.mean(axis=1)
        factors["sector_n::" + group] = len(members)
    return prices, adj, returns, factors


def events_table(cfg, cal):
    rows = []
    for path in sorted((cfg.cmin / "news" / "raw").glob("*.csv")):
        news = pd.read_csv(path, sep="\t", usecols=["time", "title"], dtype=str)
        news["ts_utc"] = pd.to_datetime(news.pop("time"), format="mixed", utc=True, errors="coerce")
        rows.append(news.assign(ticker=path.stem.upper()))
    news = pd.concat(rows, ignore_index=True).dropna(subset=["ts_utc", "title"])
    news["anchor_date"] = anchor_dates(news.ts_utc, cal)
    news = add_canonical(news.dropna(subset=["anchor_date"])).sort_values("ts_utc", kind="stable")
    news = news.drop_duplicates(["ticker", "canonical_id"]).reset_index(drop=True)
    first = news.groupby("canonical_id").anchor_date.transform("min")
    # Keep only copies from the story's original split. A later copy never moves backwards.
    def split(date):
        return np.select([date <= cfg.train_end, date <= cfg.valid_end], ["train", "valid"], "test")
    news["split"] = split(news.anchor_date)
    return extract_frame(news[news.split == split(first)], cfg)


def main():
    cfg = load()
    mapping = cfg.sector_map if cfg.sector_map.exists() else REPO / "demo/data/sector_map.csv"
    if not mapping.is_file() or not (cfg.cmin / "news/raw").is_dir():
        raise FileNotFoundError("CMIN-US and the local 110-ticker sector map are required")
    sectors = pd.read_csv(mapping, dtype=str)
    sectors["ticker"] = sectors.ticker.str.upper()
    sector = sectors.set_index("ticker").gics_sector
    prices, adj, returns, factors = price_tables(cfg.cmin / "price/raw", sector)
    if adj.shape != (1008, 106) or not adj.columns.is_unique:
        raise ValueError(f"Unexpected CMIN-US universe {adj.shape}")
    events = events_table(cfg, adj.index)
    if events.groupby("canonical_id").split.nunique().max() != 1:
        raise ValueError("A story crossed splits")
    target = cfg.precomputed
    target.mkdir(exist_ok=True)
    tables = {"prices": prices, "adj_close_matrix": adj, "returns_matrix": returns,
              "factor_returns": factors, "events": events}
    for name, frame in tables.items():
        path = target / (name + ".parquet")
        if not path.exists():
            frame.to_parquet(path)
    if not cfg.sector_map.exists():
        sectors.to_csv(cfg.sector_map, index=False)
    calendar = target / "calendar.json"
    if not calendar.exists():
        calendar.write_text(json.dumps(adj.index.strftime("%Y-%m-%d").tolist()), encoding="utf8")
    print("Prices", adj.shape, "events", events.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
