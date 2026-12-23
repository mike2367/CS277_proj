"""Stage 1 external benchmark downloader:
1. S&P 500 daily prices/ratios (20 yrs) + 290k S&P 500 news articles from
   HuggingFace `pmoe7/SP_500_Stocks_Data-ratios_news_price_10_yrs`.
2. Official SEC EDGAR Form 8-K filings (`acceptanceDateTime`, `items`) via
   `data.sec.gov/submissions/CIK{cik}.json` (free public API, rate-limited).

All downloaded files are stored under gitignored `data/external/stage1/`.
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import requests

from src.utils.paths import REPO

OUT_DIR = REPO / "data" / "external" / "stage1"
HF_BASE = "https://huggingface.co/datasets/pmoe7/SP_500_Stocks_Data-ratios_news_price_10_yrs/resolve/main"
SEC_HEADERS = {"User-Agent": "ShanghaiTechCS277 research@shanghaitech.edu.cn"}


def download_file(url: str, dest: Path, headers: dict | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"[download] {url} -> {dest}")
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
    print(f"[done] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def fetch_sp500_base(out_dir: Path = OUT_DIR) -> None:
    zpath = download_file(f"{HF_BASE}/sp500_daily_ratios_20yrs.zip", out_dir / "sp500_daily_ratios_20yrs.zip")
    extract_dir = out_dir / "prices_raw"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(extract_dir)
        print(f"[unzip] extracted to {extract_dir}")
    download_file(f"{HF_BASE}/sp500_news_290k_articles.csv", out_dir / "sp500_news_290k_articles.csv")
    download_file("https://www.sec.gov/files/company_tickers.json", out_dir / "sec_company_tickers.json", headers=SEC_HEADERS)


def fetch_sec_8k(tickers: list[str], out_dir: Path = OUT_DIR, min_year: int = 2015, sleep_s: float = 0.12) -> Path:
    """Fetch official SEC Form 8-K filings (including archive pages back to `min_year`)."""
    ticker_map_path = out_dir / "sec_company_tickers.json"
    if not ticker_map_path.exists():
        download_file("https://www.sec.gov/files/company_tickers.json", ticker_map_path, headers=SEC_HEADERS)
    raw_map = json.loads(ticker_map_path.read_text("utf-8"))
    tk_to_cik = {
        str(v["ticker"]).upper(): str(v["cik_str"]).zfill(10)
        for v in raw_map.values()
    }

    out_csv = out_dir / "sec_8k_filings.csv"
    rows: list[dict] = []
    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)

    def _collect(tk: str, cik: str, block: dict):
        forms = block.get("form", [])
        fdates = block.get("filingDate", [])
        accs = block.get("acceptanceDateTime", [])
        items = block.get("items", [])
        acc_nums = block.get("accessionNumber", [])
        for form, fdate, acc_dt, it, acc_no in zip(forms, fdates, accs, items, acc_nums):
            if form not in ("8-K", "8-K/A"):
                continue
            if not fdate or int(fdate[:4]) < min_year:
                continue
            item_str = ",".join(it) if isinstance(it, list) else str(it or "")
            rows.append({
                "ticker": tk,
                "cik": cik,
                "form": form,
                "filing_date": fdate,
                "acceptance_utc": acc_dt,
                "items": item_str,
                "accession": acc_no,
            })

    ok_tickers = 0
    for idx, tk in enumerate(tickers, 1):
        cik = tk_to_cik.get(tk.upper())
        if not cik:
            continue
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        try:
            r = sess.get(url, timeout=20)
            if r.status_code != 200:
                print(f"[warn] {tk} (CIK {cik}) HTTP {r.status_code}")
                time.sleep(sleep_s)
                continue
            data = r.json()
            recent = data.get("filings", {}).get("recent", {})
            _collect(tk, cik, recent)
            # Check if we need older archive files to cover back to min_year
            fdates = recent.get("filingDate", [])
            oldest = int(fdates[-1][:4]) if fdates else 9999
            if oldest > min_year:
                for fmeta in data.get("filings", {}).get("files", []):
                    fname = fmeta.get("name")
                    f_to = int(str(fmeta.get("filingTo", "9999"))[:4])
                    if f_to < min_year or not fname:
                        continue
                    time.sleep(sleep_s)
                    ra = sess.get(f"https://data.sec.gov/submissions/{fname}", timeout=20)
                    if ra.status_code == 200:
                        _collect(tk, cik, ra.json())
            ok_tickers += 1
        except Exception as exc:
            print(f"[warn] {tk}: {exc}")
        time.sleep(sleep_s)
        if idx % 25 == 0:
            print(f"[progress] fetched {idx}/{len(tickers)} tickers ({len(rows)} 8-K rows so far)")

    import pandas as pd
    df = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "accession"])
    df.to_csv(out_csv, index=False)
    print(f"[done] saved {len(df)} SEC 8-K filings across {ok_tickers} tickers -> {out_csv}")
    return out_csv


def fetch_prices(tickers: list[str], out_dir: Path = OUT_DIR, start: str = "2015-01-01", end: str = "2024-01-01", sleep_s: float = 0.08) -> Path:
    """Fetch daily adjusted close & volume via Yahoo Finance v8 chart API (with Stooq CSV fallback)."""
    import io
    import pandas as pd

    out_csv = out_dir / "sp500_prices_2015_2023.csv"
    if out_csv.exists() and out_csv.stat().st_size > 100_000:
        print(f"[skip] {out_csv.name} already exists")
        return out_csv

    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(pd.Timestamp(end, tz="UTC").timestamp())
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})

    frames = []
    ok = 0
    for idx, tk in enumerate(tickers, 1):
        df_tk = None
        # Primary: Yahoo Finance v8 chart endpoint
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?period1={p1}&period2={p2}&interval=1d&events=div,splits"
            r = sess.get(url, timeout=15)
            if r.status_code == 200:
                res = r.json()["chart"]["result"][0]
                ts = res["timestamp"]
                quote = res["indicators"]["quote"][0]
                adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", quote["close"])
                df_tk = pd.DataFrame({
                    "date": pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d"),
                    "ticker": tk,
                    "close": quote["close"],
                    "adj_close": adj,
                    "volume": quote["volume"],
                }).dropna(subset=["adj_close"])
        except Exception:
            df_tk = None

        # Fallback: Stooq daily CSV
        if df_tk is None or len(df_tk) < 200:
            try:
                r = sess.get(f"https://stooq.com/q/d/l/?s={tk.lower()}.us&i=d", timeout=15)
                if r.status_code == 200 and "Date,Open" in r.text[:40]:
                    s_df = pd.read_csv(io.StringIO(r.text))
                    s_df = s_df[(s_df["Date"] >= start) & (s_df["Date"] < end)]
                    df_tk = pd.DataFrame({
                        "date": s_df["Date"],
                        "ticker": tk,
                        "close": s_df["Close"],
                        "adj_close": s_df["Close"],
                        "volume": s_df["Volume"],
                    }).dropna(subset=["adj_close"])
            except Exception:
                df_tk = None

        if df_tk is not None and len(df_tk) >= 200:
            frames.append(df_tk)
            ok += 1
        else:
            print(f"[warn] price fetch failed for {tk}")
        time.sleep(sleep_s)
        if idx % 25 == 0:
            print(f"[progress] prices fetched {idx}/{len(tickers)} ({ok} ok)")

    full = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "ticker"])
    full.to_csv(out_csv, index=False)
    print(f"[done] saved {len(full)} price rows across {ok} tickers -> {out_csv}")
    return out_csv


def fetch_sec_metadata(tickers: list[str], out_dir: Path = OUT_DIR, sleep_s: float = 0.11) -> Path:
    """Fetch official SEC EDGAR company metadata (4-digit SIC, 2-digit Major Group, sicDescription)."""
    import pandas as pd

    out_csv = out_dir / "sec_company_metadata.csv"
    if out_csv.exists() and out_csv.stat().st_size > 1000:
        print(f"[skip] {out_csv.name} already exists")
        return out_csv

    ticker_map_path = out_dir / "sec_company_tickers.json"
    raw_map = json.loads(ticker_map_path.read_text("utf-8"))
    tk_to_cik = {str(v["ticker"]).upper(): str(v["cik_str"]).zfill(10) for v in raw_map.values()}

    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)
    rows = []
    for idx, tk in enumerate(tickers, 1):
        cik = tk_to_cik.get(tk.upper())
        if not cik:
            continue
        try:
            r = sess.get(f"https://data.sec.gov/submissions/CIK{cik}.json", timeout=20)
            if r.status_code == 200:
                d = r.json()
                sic = str(d.get("sic", "") or "").zfill(4) if d.get("sic") else ""
                rows.append({
                    "ticker": tk.upper(),
                    "cik": cik,
                    "name": d.get("name", ""),
                    "sic": sic,
                    "sic2": sic[:2] if len(sic) >= 2 else "",
                    "sic_desc": d.get("sicDescription", ""),
                })
        except Exception as exc:
            print(f"[warn] meta {tk}: {exc}")
        time.sleep(sleep_s)
        if idx % 25 == 0:
            print(f"[progress] metadata fetched {idx}/{len(tickers)}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["ticker"])
    df.to_csv(out_csv, index=False)
    print(f"[done] saved {len(df)} SEC metadata rows -> {out_csv}")
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["base", "sec8k", "prices", "meta", "all"], default="base")
    ap.add_argument("--tickers-file", type=str, default=None)
    ap.add_argument("--min-year", type=int, default=2015)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.step in ("base", "all"):
        fetch_sp500_base(OUT_DIR)
    if args.step in ("sec8k", "prices", "meta", "all"):
        if not args.tickers_file:
            raise SystemExit("--tickers-file required for sec8k/prices/meta step")
        tickers = [t.strip() for t in Path(args.tickers_file).read_text("utf-8").splitlines() if t.strip()]
        if args.step in ("meta", "all"):
            fetch_sec_metadata(tickers, OUT_DIR)
        if args.step in ("sec8k", "all"):
            fetch_sec_8k(tickers, OUT_DIR, min_year=args.min_year)
        if args.step in ("prices", "all"):
            fetch_prices(tickers, OUT_DIR, start=f"{args.min_year}-01-01", end="2024-01-01")


if __name__ == "__main__":
    main()
