"""Extend local common-stock price coverage through a separate, verified supplement."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "output" / "graph_experiment"
SOURCE = ROOT.parent / "CausalLagstock"
VENDOR_CSVS = SOURCE / "data" / "meta_prices"
VENDOR_SCRIPT = SOURCE / "src" / "phase2" / "download_meta_prices.py"
FIELDS = {
    "Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close",
    "Adj Close": "adj_close", "Volume": "volume",
}
PRICE_COLUMNS = list(FIELDS.values())[1:-1]
BASE_NAME = "prices.parquet"
SUPPLEMENT_NAME = "price_supplement.parquet"
MANIFEST_NAME = "price_coverage_extension.json"
PRICE_CLASS = {
    "C": {
        "issuer": "Citigroup Inc.",
        "source": "https://www.citigroup.com/global/investors/stockholder-services",
    },
    "SPG": {
        "issuer": "Simon Property Group, Inc.",
        "source": "https://www.sec.gov/Archives/edgar/data/1063761/000110465926019419/spg-20251231x10k.pdf#page=57",
    },
    "WFC": {
        "issuer": "Wells Fargo & Company",
        "source": "https://www.wellsfargo.com/about/investor-relations/shareholder-information/",
    },
}
OVERLAP = ("AAPL", "MSFT", "JPM")
RETURN_TOLERANCE = 1e-5


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_price_slice(path, calendar):
    frame = pd.read_csv(path, usecols=list(FIELDS)).rename(columns=FIELDS)
    frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    if frame.date.isna().any() or frame.date.duplicated().any():
        raise ValueError(f"Missing or duplicate source dates in {path.name}")
    frame = (frame[frame.date.between(calendar[0], calendar[-1])]
             .sort_values("date", ignore_index=True))
    if not pd.DatetimeIndex(frame.date).equals(calendar):
        raise ValueError(f"Source trading dates disagree with the frozen calendar in {path.name}")
    frame[PRICE_COLUMNS + ["volume"]] = frame[PRICE_COLUMNS + ["volume"]].apply(pd.to_numeric)
    prices = frame[PRICE_COLUMNS].to_numpy()
    volume = frame.volume.to_numpy()
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"Invalid OHLC or adjusted close values in {path.name}")
    if not np.isfinite(volume).all() or (volume < 0).any() or (volume % 1 != 0).any():
        raise ValueError(f"Invalid share volumes in {path.name}")
    frame["volume"] = frame.volume.astype("int64")
    return frame


def combine_price_coverage(base, supplement):
    if list(base.columns) != list(supplement.columns):
        raise ValueError("The supplementary price schema disagrees with the frozen price schema")
    base_tickers = set(base.ticker)
    supplement_tickers = set(supplement.ticker)
    if len(base_tickers) != 106 or supplement_tickers != set(PRICE_CLASS) or base_tickers & supplement_tickers:
        raise ValueError("Ticker sets disagree with the frozen 106 plus three common-stock files")
    combined = pd.concat([base, supplement], ignore_index=True)
    if len(supplement) != 3024 or combined.duplicated(["ticker", "date"]).any():
        raise ValueError("Expected 3,024 unique supplementary rows and no duplicate ticker dates")
    return combined.sort_values(["ticker", "date"], ignore_index=True)


def load_extended_prices(output_dir=OUTPUT):
    """Return the 109-ticker panel in memory using its two verified Parquet inputs."""
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    base_path, supplementary_path = output_dir / BASE_NAME, output_dir / SUPPLEMENT_NAME
    for path, entry in [(base_path, "frozen_base"), (supplementary_path, "supplement")]:
        if sha256(path) != manifest[entry]["sha256"]:
            raise ValueError(f"Price input hash disagrees with the coverage manifest: {path.name}")
    return combine_price_coverage(pd.read_parquet(base_path), pd.read_parquet(supplementary_path))


def build_price_supplement():
    base_path = OUTPUT / BASE_NAME
    panel_path = OUTPUT / "full_panel.npz"
    base = pd.read_parquet(base_path)
    with np.load(panel_path) as panel:
        calendar = pd.DatetimeIndex(panel["calendar"].astype("datetime64[ns]"))
        news_tickers = set(panel["tickers"])
    if (len(calendar) != 1008 or str(calendar[0].date()) != "2018-01-02"
            or str(calendar[-1].date()) != "2021-12-31"
            or not pd.DatetimeIndex(sorted(base.date.unique())).equals(calendar)):
        raise ValueError("Expected the frozen 1,008-date CMIN-US calendar")
    frames = []
    sources = {}
    for ticker, identity in PRICE_CLASS.items():
        path = VENDOR_CSVS / f"{ticker}.csv"
        frame = read_price_slice(path, calendar)
        frames.append(frame.assign(ticker=ticker))
        sources[ticker] = {
            "issuer": identity["issuer"], "share_class": "NYSE-traded common stock",
            "share_class_source": identity["source"], "vendor_symbol": ticker,
            "source_file": path.relative_to(ROOT.parent).as_posix(), "source_sha256": sha256(path),
            "retained_rows": len(frame), "min_adjusted_close": float(frame.adj_close.min()),
            "min_volume": int(frame.volume.min()),
        }
    supplement = pd.concat(frames, ignore_index=True)[base.columns]
    combined = combine_price_coverage(base, supplement)
    if news_tickers - set(combined.ticker) != {"DDPA"}:
        raise ValueError("Expected DDPA as the sole unresolved news ticker")
    overlap = {}
    for ticker in OVERLAP:
        path = VENDOR_CSVS / f"{ticker}.csv"
        new = read_price_slice(path, calendar).set_index("date").adj_close
        frozen = base.loc[base.ticker == ticker].set_index("date").adj_close
        if not frozen.index.equals(calendar) or not np.isfinite(frozen).all() or (frozen <= 0).any():
            raise ValueError(f"Frozen compatibility asset is missing valid calendar prices: {ticker}")
        returns = pd.concat([frozen.rename("frozen"), new.rename("vendor")], axis=1).pct_change().iloc[1:]
        max_difference = float((returns.frozen - returns.vendor).abs().max())
        correlation = float(returns.frozen.corr(returns.vendor))
        if not np.isfinite(correlation) or not max_difference < RETURN_TOLERANCE:
            raise ValueError(f"Adjusted returns disagree across sources for {ticker}: {max_difference:g}")
        overlap[ticker] = {
            "source_file": path.relative_to(ROOT.parent).as_posix(), "source_sha256": sha256(path),
            "daily_returns": len(returns), "max_absolute_return_difference": max_difference,
            "pearson_return_correlation": correlation,
            "median_vendor_to_frozen_adjusted_close_ratio": float((new / frozen).median()),
        }
    parquet = supplement.to_parquet(index=False)
    metadata = {
        "frozen_base": {"file": BASE_NAME, "sha256": sha256(base_path),
                        "tickers": int(base.ticker.nunique()), "rows": len(base),
                        "scope": "The completed graph-prediction experiment used these 106 price tickers."},
        "supplement": {"file": SUPPLEMENT_NAME, "sha256": hashlib.sha256(parquet).hexdigest(),
                       "tickers": list(PRICE_CLASS), "rows": len(supplement), "bytes": len(parquet)},
        "in_memory_union": {"tickers": int(combined.ticker.nunique()), "rows": len(combined),
                            "loader": "demo.src.data.extend_price_coverage.load_extended_prices()"},
        "calendar": {"source_file": panel_path.name, "source_sha256": sha256(panel_path),
                     "first_date": str(calendar[0].date()), "last_date": str(calendar[-1].date()),
                     "trading_dates": len(calendar), "exact_match_for_every_new_ticker": True},
        "local_sources": sources,
        "preferred_share_exclusions": {"C": "C-PJ", "SPG": "SPG-PJ", "WFC": "WFC-PL", "DDPA": "CTA-PB"},
        "unresolved": {"DDPA": "A safe historical common-stock mapping is unavailable."},
        "vendor_provenance": {"package": "yfinance", "auto_adjust": False,
                              "script_path": VENDOR_SCRIPT.relative_to(ROOT.parent).as_posix(),
                              "script_sha256": sha256(VENDOR_SCRIPT),
                              "note": "Existing CSVs were read locally. Their original acquisition timestamp and package version are unavailable."},
        "fields": {"close": "Vendor Close as supplied with auto_adjust=False. Its native treatment of stock splits is retained.",
                   "adj_close": "Vendor Adj Close as supplied, with the vendor's corporate-action adjustments for adjusted-return calculations.",
                   "volume": "Vendor trading volume in shares."},
        "source_compatibility": {"max_allowed_absolute_daily_return_difference": RETURN_TOLERANCE,
                                 "purpose": "CSV and vendor consistency guard only. Historical adjusted price levels can differ across snapshots.",
                                 "overlap_tickers": overlap},
        "evaluation_scope": "Supplemental prices extend available data coverage. Existing graph, labels, and held-out predictions retain their reported universes and results.",
    }
    (OUTPUT / SUPPLEMENT_NAME).write_bytes(parquet)
    (OUTPUT / MANIFEST_NAME).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return metadata


def main():
    metadata = build_price_supplement()
    combined = load_extended_prices()
    assert len(combined) == metadata["in_memory_union"]["rows"]
    assert combined.ticker.nunique() == metadata["in_memory_union"]["tickers"]
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
