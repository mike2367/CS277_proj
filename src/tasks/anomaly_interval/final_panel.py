"""Training-defined issuer universe, aligned panel and signal blocks for the final report."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from .graph.relations import lag_aligned_graph_features, sic_division, sic_industry_graph
from .run_stage1_validation import DATA_DIR, build_huber_panels, load_sec_8k_events
from .run_stage23_benchmark import build_daily_panel, flatten_split

PRICES = DATA_DIR / "sp500_prices_2015_2023.csv"
FILINGS = DATA_DIR / "sec_8k_filings.csv"
NEWS = DATA_DIR / "sp500_news_290k_articles.csv"
COMPANIES = DATA_DIR / "sec_company_metadata.csv"
SPLITS = (("2016-01-01", "2020-12-31"), ("2021-01-01", "2021-12-31"), ("2022-01-01", "2023-12-31"))


def input_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (PRICES, FILINGS, NEWS, COMPANIES)}


def select_issuers(prices, filings, meta, train_end):
    """Distinct SEC issuers with continuous price history and filings observed by the cutoff."""
    hist = prices.loc[prices.date <= train_end]
    close = hist.pivot(index="date", columns="ticker", values="adj_close")
    complete = close.gt(0).all()
    traded = hist.loc[hist.date >= "2016-01-01"].groupby("ticker").volume.min().gt(0)
    seen = set(filings.loc[filings.anchor_date <= train_end, "ticker"])
    meta = meta.set_index("ticker").sort_index()
    reasons = {}
    used = set()
    keep = []
    for symbol in close.columns:
        if not complete[symbol]:
            reason = "incomplete price history"
        elif not traded.get(symbol, False):
            reason = "zero trading volume"
        elif symbol not in meta.index or pd.isna(meta.loc[symbol, "sic"]):
            reason = "missing SIC"
        elif symbol not in seen:
            reason = "no training filing"
        elif meta.loc[symbol, "cik"] in used:
            reason = "duplicate issuer"
        else:
            used.add(meta.loc[symbol, "cik"])
            keep.append(symbol)
            continue
        reasons[symbol] = reason
    return keep, reasons


def prepare():
    prices = pd.read_csv(PRICES, parse_dates=["date"])
    cal = pd.DatetimeIndex(prices.date.unique()).sort_values()
    tickers = sorted(prices.ticker.unique())
    meta = pd.read_csv(COMPANIES, dtype=str)
    cutoff = SPLITS[0][1]
    sec = load_sec_8k_events(FILINGS, cal, tickers, cutoff)
    universe, removed = select_issuers(prices, sec, meta, cutoff)
    sec = sec[sec.ticker.isin(universe)].copy()
    meta = meta.set_index("ticker").loc[universe]
    meta["group"] = meta.sic2.map(sic_division)
    sar, ar, ret = build_huber_panels(PRICES, universe=universe)
    start = cal.searchsorted(SPLITS[0][0])
    if not np.isfinite(sar.iloc[start - 20:]).all().all():
        raise ValueError("Missing standardized returns in the study period or feature lookback")
    panel = build_daily_panel(sar, ar, ret, PRICES, sec, NEWS, train_end=cutoff)
    a, lag, sign = sic_industry_graph(universe, meta.sic.to_dict())
    r = ret.fillna(0).to_numpy()
    industry, _ = lag_aligned_graph_features(
        a, lag, sign, ret=r, sar=sar.fillna(0).to_numpy(),
        ev_8k_mat=panel["ev_8k_mat"], ev_8k_earn=panel["ev_8k_earn"],
        ev_news_t1=np.zeros_like(r), ev_news_sent=np.zeros_like(r), use_lag_alignment=False,
    )
    industry = industry[:, :, :10].astype(np.float32)
    panel["industry"] = industry - panel["G_global"]
    for name in ("ours", "rewired", "static"):
        panel[name] = panel["G_" + name] - industry
    volume = prices.pivot(index="date", columns="ticker", values="volume")[universe]
    close = prices.pivot(index="date", columns="ticker", values="adj_close")[universe]
    liquidity = (volume * close).loc[slice(*SPLITS[0])].median()
    meta["liquidity"] = pd.qcut(liquidity, 3, labels=["low", "middle", "high"])
    panel.update(sar=sar, ar=ar, ret=ret, meta=meta, sec=sec, excluded=removed)
    return panel


def splits(panel, periods=SPLITS):
    frames = []
    for lo, hi in periods:
        df, t, s = flatten_split(panel, lo, hi)
        if not len(df) or panel["cal"][t[-1] + panel["horizon"] - 1] > pd.Timestamp(hi):
            raise ValueError(f"Invalid outcome boundary for {lo} to {hi}")
        df["group"] = panel["meta"].group.to_numpy()[s]
        df["liquidity"] = panel["meta"].liquidity.to_numpy()[s]
        df["has_news"] = panel["ev_news_cnt"][t, s] > 0
        frames.append(df)
    return frames


def features(panel, df, blocks):
    t, s = df.t_idx.to_numpy(), df.s_idx.to_numpy()
    return np.concatenate([panel[k][t, s] for k in blocks], axis=1).astype(np.float32)


def save_panel(panel, out: Path):
    """Save non-pickled inputs for label checks and independent evaluation."""
    for k in ("sec", "meta", "calib"):
        panel[k].to_csv(out / (k + ".csv"), index=k != "sec")
    np.savez_compressed(out / "panel.npz", dates=panel["cal"].to_numpy(),
                        tickers=np.asarray(panel["tickers"], dtype=str),
                        **{k: np.asarray(panel[k]) for k in (
                            "sar", "ar", "ret", "A_graph", "T_graph", "ev_8k_mat",
                            "ev_8k_earn", "ev_8k_any", "ev_news_cnt", "delta", "delta_single")})
