"""Rebuild the scaled CMIN-US panel and evaluate a train-only dependency graph."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.stats import binomtest, spearmanr
from threadpoolctl import threadpool_limits

from demo.src.graph import graph_pipeline as legacy
from demo.src.data.build_data import STRONG_PAT
from demo.src.events.event_types import COMPILED, MARKET_RE, PCT_RE, SECTOR_RE, USD_RE


ROOT = Path(__file__).resolve().parents[3]
CMIN = ROOT / "data" / "CMIN-Dataset" / "CMIN-US"
OUT = ROOT / "output" / "graph_experiment"
BINS = ((1, 2), (3, 5), (6, 10))
H = BINS[-1][-1]
TRAIN_END = np.datetime64("2019-12-31")
VALID_END = np.datetime64("2020-12-31")
SEED = 277
DRAWS = 9999
SUPPORT_MIN = 200
Q = 0.05


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def anchor_dates(utc, calendar):
    """Return dates for news available before the trading-day 09:30 ET decision."""
    et = utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    local_date = et.to_numpy(dtype="datetime64[D]")
    local_time = et - et.dt.normalize()
    pos = np.searchsorted(calendar, local_date)
    same_day = calendar[np.minimum(pos, len(calendar) - 1)] == local_date
    pos += same_day & (local_time >= pd.Timedelta(hours=9, minutes=30)).to_numpy()
    good = et.notna().to_numpy() & (local_date >= calendar[0]) & (pos < len(calendar))
    result = np.full(len(utc), np.datetime64("NaT"), dtype="datetime64[D]")
    result[good] = calendar[pos[good]]
    return result


def anchor_self_check():
    calendar = np.array(["2020-07-02", "2020-07-06", "2020-11-02", "2020-11-03"],
                        dtype="datetime64[D]")
    utc = pd.Series(pd.to_datetime([
        "2020-07-02 13:29:59", "2020-07-02 13:30:00", "2020-07-02 20:30:00",
        "2020-07-03 13:00:00", "2020-07-05 13:00:00", "2020-11-02 14:29:59",
        "2020-11-02 14:30:00", "2020-11-03 14:30:00", "2020-07-01 13:00:00",
        None,
    ], utc=True))
    expected = np.array([
        "2020-07-02", "2020-07-06", "2020-07-06", "2020-07-06", "2020-07-06",
        "2020-11-02", "2020-11-03", "NaT", "NaT", "NaT",
    ], dtype="datetime64[D]")
    np.testing.assert_array_equal(anchor_dates(utc, calendar), expected)


def trading_panel():
    """Build the union trading calendar and preserve missing ticker price rows."""
    news_files = {p.stem.upper(): p for p in sorted((CMIN / "news" / "raw").glob("*.csv"))}
    price_files = {p.stem.upper(): p for p in sorted((CMIN / "price" / "raw").glob("*.csv"))}
    if not news_files or not price_files:
        raise FileNotFoundError(f"Missing CMIN-US news or price inputs under {CMIN}")
    common = sorted(news_files.keys() & price_files.keys())
    frames = []
    for ticker in common:
        frame = pd.read_csv(price_files[ticker], parse_dates=["Date"])
        frame = frame.rename(columns={"Date": "date", "Adj Close": "adj_close", "Volume": "volume",
                                      "Open": "open", "High": "high", "Low": "low", "Close": "close"})
        frames.append(frame.assign(ticker=ticker))
    prices = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"], ignore_index=True)
    if prices.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate CMIN-US ticker-date price rows")
    calendar = np.sort(prices.date.unique()).astype("datetime64[D]")
    return news_files, price_files, prices, calendar


def build_full_data(coverage_only=False):
    def add_coverage(events, stats, tickers):
        years = [2018, 2019, 2020, 2021]
        counts = (events.groupby(["ticker", events.anchor_date.dt.year]).size().unstack(fill_value=0)
                  .reindex(index=tickers, columns=years, fill_value=0))
        bounds = events.groupby("ticker").anchor_date.agg(["min", "max"]).reindex(tickers)
        stats["news_coverage"] = {
            "count_unit": "Deduplicated owner-title headlines by anchored trading year.",
            "calendar_gap_interpretation": "The frozen panel zero-fills all ticker-days, including periods before the first or after the last anchored headline. Zeros outside those bounds cannot distinguish no events from missing news coverage.",
            "tickers_with_anchored_news_by_year": {
                str(year): int((counts[year] > 0).sum()) for year in years
            },
            "by_ticker": {
                str(ticker): {
                    "first_anchor_date": str(bounds.at[ticker, "min"].date())
                    if pd.notna(bounds.at[ticker, "min"]) else None,
                    "last_anchor_date": str(bounds.at[ticker, "max"].date())
                    if pd.notna(bounds.at[ticker, "max"]) else None,
                    "headlines_by_year": {str(year): int(counts.at[ticker, year]) for year in years},
                    "no_train_news": bool(counts.at[ticker, 2018] + counts.at[ticker, 2019] == 0),
                }
                for ticker in tickers
            },
        }

    if coverage_only:
        stats = json.loads((OUT / "data_audit.json").read_text(encoding="utf-8"))
        events = pd.read_parquet(OUT / "events.parquet", columns=["ticker", "anchor_date"])
        with np.load(OUT / "full_panel.npz") as panel:
            add_coverage(events, stats, panel["tickers"])
        write_json("data_audit.json", stats)
        print(json.dumps(stats["news_coverage"]["tickers_with_anchored_news_by_year"]), flush=True)
        return

    start = perf_counter()
    anchor_self_check()
    news_files, price_files, prices, calendar = trading_panel()
    tickers = np.array(sorted(news_files))
    codes = np.array(sorted(code for code, _, _ in COMPILED))
    family_for = {code: family for code, family, _ in COMPILED}
    families = np.array([family_for[code] for code in codes])
    total = np.zeros((len(tickers), len(calendar)), dtype=np.int32)
    counts = np.zeros(total.shape + (len(codes),), dtype=np.int32)
    dedup_total = np.zeros_like(total)
    stats = {
        "raw_news_rows": 0,
        "missing_or_empty_normalized_title": 0,
        "invalid_timestamp": 0,
        "out_of_calendar_raw": 0,
        "owner_title_duplicates": 0,
        "out_of_calendar_after_dedup": 0,
    }
    frames = []
    strong_pat = re.compile(STRONG_PAT)
    for s, ticker in enumerate(tickers):
        news = pd.read_csv(news_files[ticker], sep="\t", dtype=str, usecols=["title", "time"])
        stats["raw_news_rows"] += len(news)
        news["normalized_title"] = (news.title.str.lower()
                                    .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
        good_title = news.normalized_title.notna() & (news.normalized_title != "")
        stats["missing_or_empty_normalized_title"] += int((~good_title).sum())
        news["ts_utc"] = pd.to_datetime(news.time, format="mixed", utc=True, errors="coerce")
        good_time = news.ts_utc.notna()
        stats["invalid_timestamp"] += int((~good_time & good_title).sum())
        news = news.loc[good_title & good_time, ["title", "ts_utc", "normalized_title"]].copy()
        news["anchor_date"] = anchor_dates(news.ts_utc, calendar)
        stats["out_of_calendar_raw"] += int(news.anchor_date.isna().sum())
        raw_days = np.searchsorted(calendar, news.anchor_date.dropna().to_numpy(dtype="datetime64[D]"))
        total[s] = np.bincount(raw_days, minlength=len(calendar))
        events = news.sort_values("ts_utc", kind="stable").drop_duplicates("normalized_title")
        stats["owner_title_duplicates"] += len(news) - len(events)
        stats["out_of_calendar_after_dedup"] += int(events.anchor_date.isna().sum())
        events = events.loc[events.anchor_date.notna()].copy()
        events["ticker"] = ticker
        events["canonical_id"] = events.normalized_title.map(
            lambda title: hashlib.md5(title.encode()).hexdigest()[:16]
        )
        events["is_strong"] = events.normalized_title.str.contains(strong_pat)
        events["event_code"] = "Z0"
        events["confidence"] = 0.1
        for code, _, pattern in COMPILED:
            remaining = events.index[events.event_code == "Z0"]
            hits = events.loc[remaining, "title"].str.count(pattern)
            hits = hits[hits > 0]
            events.loc[hits.index, "event_code"] = code
            events.loc[hits.index, "confidence"] = (0.55 + 0.1 * hits).clip(upper=0.9)
        events["event_type"] = events.event_code.map(family_for).fillna("Other")
        market = events.title.map(lambda title: bool(MARKET_RE.search(title)))
        sector = events.title.map(lambda title: bool(SECTOR_RE.search(title)))
        events["scope"] = np.select([market, sector], ["market", "sector"], default="firm")
        events["magnitude_pct"] = events.title.map(
            lambda title: max((float(pct) for pct in PCT_RE.findall(title)), default=np.nan)
        )
        events["magnitude_usd_bn"] = events.title.map(
            lambda title: max((float(n) * (1 if unit.lower() in ("bn", "billion") else 0.001)
                               for n, unit in USD_RE.findall(title)), default=np.nan)
        )
        days = np.searchsorted(calendar, events.anchor_date.to_numpy(dtype="datetime64[D]"))
        dedup_total[s] = np.bincount(days, minlength=len(calendar))
        type_pos = pd.Index(codes).get_indexer(events.event_code)
        typed = type_pos >= 0
        np.add.at(counts[s], (days[typed], type_pos[typed]), 1)
        frames.append(events.drop(columns="normalized_title"))
        if (s + 1) % 25 == 0:
            print(f"Anchored headlines for {s + 1}/{len(tickers)} tickers", flush=True)
    events = pd.concat(frames, ignore_index=True)
    first_date = events.groupby("canonical_id").anchor_date.transform("min")
    events["first_anchor_date"] = first_date
    split = np.searchsorted([TRAIN_END, VALID_END], events.anchor_date.to_numpy(dtype="datetime64[D]"),
                            side="left")
    first_split = np.searchsorted([TRAIN_END, VALID_END], first_date.to_numpy(dtype="datetime64[D]"),
                                  side="left")
    later_repeats = events.loc[split > first_split, "canonical_id"].nunique()
    x = counts > 0
    assert int(dedup_total.sum()) == len(events)
    assert int(counts.sum()) == int((events.event_code != "Z0").sum())
    assert (counts.sum(axis=2) <= dedup_total).all() and (dedup_total <= total).all()
    OUT.mkdir(parents=True, exist_ok=True)
    events.to_parquet(OUT / "events.parquet", index=False)
    prices.to_parquet(OUT / "prices.parquet", index=False)
    np.savez_compressed(OUT / "full_panel.npz", x=x, counts=counts, total=total, dedup_total=dedup_total,
                        calendar=calendar, tickers=tickers, codes=codes, families=families)
    stats.update({
        "news_files": len(news_files),
        "price_files": len(price_files),
        "matched_tickers": int(prices.ticker.nunique()),
        "matched_price_rows": len(prices),
        "news_only": sorted(news_files.keys() - price_files.keys()),
        "price_only": sorted(price_files.keys() - news_files.keys()),
        "matched_case_variants": [key for key in sorted(news_files.keys() & price_files.keys())
                                  if news_files[key].stem != price_files[key].stem],
        "price_missing_adjusted_close": int(prices.adj_close.isna().sum()),
        "calendar_start": str(calendar[0]),
        "calendar_end": str(calendar[-1]),
        "calendar_days": len(calendar),
        "raw_anchored_valid_headlines": int(total.sum()),
        "dedup_anchored_headlines": len(events),
        "typed_headlines": int(counts.sum()),
        "typed_ticker_day_nodes": int(x.sum()),
        "z0_share": float((events.event_code == "Z0").mean()),
        "counts_by_code": {k: int(v) for k, v in events.event_code.value_counts().sort_index().items()},
        "canonical_ids": int(events.canonical_id.nunique()),
        "canonical_ids_on_multiple_tickers": int((events.groupby("canonical_id").ticker.nunique() > 1).sum()),
        "canonical_ids_spanning_any_split": int(later_repeats),
        "later_split_rows_repeating_prior_canonical_ids": {
            "validation": int(((split == 1) & (split > first_split)).sum()),
            "test": int(((split == 2) & (split > first_split)).sum()),
        },
        "cross_split_policy": "Earliest anchor per ID is exported. Later copies stay in the raw panel and are flagged for prediction.",
        "dedup_policy": "Keep owner and normalized title's earliest valid UTC timestamp before calendar filtering.",
        "anchor_policy": "America/New_York pre-09:30 on calendar day stays; at/after 09:30 or nontrading day rolls forward. Outside calendar rejected.",
        "typing": "Existing title-only priority first-match rules; no LLM typing.",
        "panel_total_policy": "total counts valid anchored titles before owner/title dedup; dedup_total and typed counts use its retained rows.",
        "runtime_seconds": perf_counter() - start,
    })
    add_coverage(events, stats, tickers)
    write_json("data_audit.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


def lag_means(values, first, last, lead=False):
    """Average daily values over each inclusive lag bin."""
    direction = 1 if lead else -1
    return np.stack([
        np.mean([values[:, first + direction * lag:last + direction * lag]
                 for lag in range(lo, hi + 1)], axis=0)
        for lo, hi in BINS
    ], axis=-1)


def corrected_fit(counts, total, lead=False, end_trim=0, compute_scores=True):
    """Frisch–Waugh–Lovell fit after jointly projecting ticker and date effects."""
    stocks, days, nodes = counts.shape
    last = days - end_trim
    sample_days = last - H
    if sample_days <= 0 or (lead and end_trim < H):
        raise ValueError("The sample lacks the required lag or lead history")
    presence = counts > 0
    y = presence[:, H:last, :]
    support = y.sum(axis=(0, 1))
    own = lag_means(presence, H, last)
    source = lag_means(presence, H, last, lead=True) if lead else own
    beta = np.zeros((nodes, nodes, len(BINS)))
    scores = np.zeros((sample_days, nodes, nodes, len(BINS)))
    source_rank = np.zeros((nodes, nodes), dtype=int)
    active_dates = np.zeros_like(source_rank)
    active_blocks = np.zeros_like(source_rank)
    for u in range(nodes):
        for v in range(nodes):
            if u == v:
                continue
            other_volume = np.log1p(total - counts[:, :, u] - counts[:, :, v])
            volume = np.concatenate([
                other_volume[:, H:last, None], lag_means(other_volume, H, last)
            ], axis=2)
            design = np.concatenate([
                own[:, :, v, :], volume, volume ** 2, source[:, :, u, :], y[:, :, v, None],
            ], axis=2)
            design -= design.mean(axis=0, keepdims=True)
            design -= design.mean(axis=1, keepdims=True)
            flat = design.reshape(stocks * sample_days, -1)
            nuisance, tested = flat[:, :-4], flat[:, -4:]
            # The eigensolve is on the small nuisance Gram matrix only.
            coef = np.linalg.lstsq(nuisance.T @ nuisance, nuisance.T @ tested, rcond=1e-10)[0]
            residual = tested - nuisance @ coef
            rx, ry = residual[:, :-1], residual[:, -1]
            effect, _, rank, _ = np.linalg.lstsq(rx.T @ rx, rx.T @ ry, rcond=1e-10)
            beta[u, v] = effect
            source_rank[u, v] = rank
            if compute_scores:
                daily = (rx * ry[:, None]).reshape(stocks, sample_days, len(BINS)).sum(axis=0)
                scores[:, u, v] = daily
                active = (np.abs(daily) > 1e-12).any(axis=1)
                active_dates[u, v] = active.sum()
                active_blocks[u, v] = np.add.reduceat(active, np.arange(0, sample_days, 20)).astype(bool).sum()
    eligible = (support[:, None] >= SUPPORT_MIN) & (support[None, :] >= SUPPORT_MIN)
    eligible &= source_rank == len(BINS)
    return dict(beta=beta, scores=scores, support=support, rank=source_rank, eligible=eligible,
                active_dates=active_dates, active_blocks20=active_blocks)


def adjust(pvalues):
    """BH and Holm over the full off-diagonal family, including p=1 for unsupported pairs."""
    off = ~np.eye(pvalues.shape[0], dtype=bool)
    p = pvalues[off]
    order = np.argsort(p)
    p_sorted = p[order]
    j = np.arange(1, len(p) + 1)
    bh = np.ones_like(pvalues)
    holm = np.ones_like(pvalues)
    bh[off] = np.minimum.accumulate((p_sorted * len(p) / j)[::-1])[::-1][np.argsort(order)]
    holm[off] = np.minimum(1, np.maximum.accumulate(p_sorted * (len(p) + 1 - j)))[np.argsort(order)]
    return bh, holm


def score_null(fit, bandwidth, draws=DRAWS):
    """Use a shared Bartlett dependent multiplier over the original date scores."""
    shape = fit["eligible"].shape
    b = len(BINS)
    scores = fit["scores"].reshape(len(fit["scores"]), -1)
    days = scores.shape[0]
    centered = scores - scores.mean(axis=0)
    padded = np.pad(centered, ((bandwidth - 1, bandwidth - 1), (0, 0)))
    rolling = np.vstack((np.zeros(padded.shape[1]), padded.cumsum(axis=0)))
    rolling = rolling[bandwidth:] - rolling[:-bandwidth]
    scale = np.sqrt(np.sum(rolling ** 2, axis=0) / bandwidth)
    informative = scale.reshape(*shape, b) > 1e-12
    eligible = fit["eligible"] & informative.all(axis=2)
    safe_scale = np.where(scale > 1e-12, scale, np.inf)
    statistic = (scores.sum(axis=0) / safe_scale).reshape(*shape, b)
    rng = np.random.default_rng(SEED)
    innovations = rng.standard_normal((draws, days + bandwidth - 1))
    cumsum = np.pad(innovations.cumsum(axis=1), ((0, 0), (1, 0)))
    multipliers = (cumsum[:, bandwidth:] - cumsum[:, :-bandwidth]) / np.sqrt(bandwidth)
    active = np.repeat(eligible.ravel(), b)
    null_max = np.abs(multipliers @ (centered[:, active] / safe_scale[active]))
    null_max = null_max.reshape(draws, int(eligible.sum()), b).max(axis=-1)
    exceedances = np.full(shape, draws, dtype=int)
    exceedances[eligible] = (null_max >= np.abs(statistic[eligible]).max(axis=-1)).sum(axis=0)
    pvalues = (1 + exceedances) / (1 + draws)
    bh, holm = adjust(pvalues)
    return dict(pvalues=pvalues, bh=bh, holm=holm, mask=bh <= Q, holm_mask=holm <= Q,
                statistic=statistic, exceedances=exceedances, eligible=eligible)


def graph_artifacts():
    start = perf_counter()
    with np.load(OUT / "full_panel.npz") as panel:
        counts, total = panel["counts"], panel["dedup_total"]
        calendar, codes, families = panel["calendar"], panel["codes"], panel["families"]
    tr = calendar <= TRAIN_END
    pilot_start = perf_counter()
    pilot = corrected_fit(counts[:12, :100, :9], total[:12, :100])
    pilot_stats = score_null(pilot, 20, draws=399)
    pilot_seconds = perf_counter() - pilot_start
    print(f"Runtime pilot 12 stocks x 100 days x 9 nodes: {pilot_seconds:.2f}s, "
          f"{pilot_stats['eligible'].sum()}/72 eligible pairs", flush=True)
    train_start = perf_counter()
    fit = corrected_fit(counts[:, tr], total[:, tr])
    inference = score_null(fit, 20)
    sensitivity = score_null(fit, 40)
    train_seconds = perf_counter() - train_start
    winner = np.abs(inference["statistic"]).argmax(axis=-1)
    dense = fit["beta"]
    chosen = np.take_along_axis(dense, winner[:, :, None], axis=2)[:, :, 0]
    np.savez_compressed(
        OUT / "train_graph.npz", beta=dense, mask=inference["mask"], pvalues=inference["pvalues"],
        eligible=inference["eligible"], holm_mask=inference["holm_mask"], codes=codes,
        families=families, bins=np.array(BINS), bandwidth=20, support=fit["support"],
        statistic=inference["statistic"], exceedances=inference["exceedances"],
        train_start=calendar[tr][0], train_end=calendar[tr][-1],
        beta_units="probability difference per +1.0 in mean source daily binary presence in bin",
        direction="beta[source, target, lag_bin]",
    )
    train_summary = {}
    for label, r in (("bandwidth20", inference), ("bandwidth40", sensitivity)):
        edge_mask = r["mask"]
        edge_beta = np.take_along_axis(dense, np.abs(r["statistic"]).argmax(axis=-1)[..., None],
                                       axis=-1)[..., 0][edge_mask]
        smallest = np.unravel_index(r["pvalues"].argmin(), r["pvalues"].shape)
        tail_ci = binomtest(int(r["exceedances"][smallest]), DRAWS).proportion_ci()
        train_summary[label] = {
            "eligible_pairs": int(r["eligible"].sum()),
            "bh_edges": int(edge_mask.sum()),
            "holm_edges": int(r["holm_mask"].sum()),
            "positive_bh_edges": int((edge_beta > 0).sum()),
            "negative_bh_edges": int((edge_beta < 0).sum()),
            "smallest_pair": [str(codes[i]) for i in smallest] if r["eligible"].any() else None,
            "min_p": float(r["pvalues"].min()),
            "min_p_exceedances": int(r["exceedances"][smallest]),
            "min_p_exact_95ci_for_draw_tail_probability": [tail_ci.low, tail_ci.high],
        }
    print(f"Train fit and both score nulls: {train_seconds:.2f}s, "
          f"BH20 {inference['mask'].sum()}/420, Holm20 {inference['holm_mask'].sum()}/420",
          flush=True)
    tables = {}
    test_effects = {}
    off = ~np.eye(len(codes), dtype=bool)
    for year, dates in (("2020", ~tr & (calendar <= VALID_END)), ("2021", calendar > VALID_END)):
        refit = corrected_fit(counts[:, dates], total[:, dates], compute_scores=False)
        compare = refit["eligible"] & inference["eligible"] & off
        at_train_bin = np.take_along_axis(refit["beta"], winner[..., None], axis=-1)[..., 0]
        same_sign = (np.sign(at_train_bin) == np.sign(chosen))
        train_effect_bin = np.abs(dense).argmax(axis=-1)
        test_effect_bin = np.abs(refit["beta"]).argmax(axis=-1)
        same_effect_bin = train_effect_bin == test_effect_bin
        selected = inference["mask"] & compare
        tables[year] = {
            "calendar_days": int(dates.sum()),
            "estimation_dates": int(dates.sum()) - H,
            "common_eligible_pairs": int(compare.sum()),
            "coefficient_rank_spearman_common_eligible_same_train_bin": (
                float(spearmanr(chosen[compare], at_train_bin[compare]).statistic)
                if compare.sum() > 1 else None
            ),
            "same_train_bin_sign_count": int((same_sign & compare).sum()),
            "same_largest_absolute_coefficient_bin_count": int((same_effect_bin & compare).sum()),
            "train_bh_edges_evaluable": int(selected.sum()),
            "train_bh_edges_sign_agree": int((same_sign & selected).sum()),
            "train_bh_edges_largest_coefficient_bin_agree": int((same_effect_bin & selected).sum()),
            "eligibility": "Support and source-bin rank. Descriptive refit with no new edge test.",
        }
        test_effects[year] = (at_train_bin, test_effect_bin, refit["eligible"], same_sign)
    rows = []
    for u, v in zip(*np.where(off)):
        j = winner[u, v]
        row = dict(source=codes[u], target=codes[v], source_family=families[u], target_family=families[v],
                   eligible=inference["eligible"][u, v], source_support=fit["support"][u],
                   target_support=fit["support"][v], source_bin_rank=fit["rank"][u, v],
                   active_score_dates=fit["active_dates"][u, v],
                   active_score_20day_blocks=fit["active_blocks20"][u, v],
                   selected_bin_low=BINS[j][0], selected_bin_high=BINS[j][1], beta=chosen[u, v],
                   sign=int(np.sign(chosen[u, v])), max_abs_score=np.abs(inference["statistic"][u, v]).max())
        for i, (lo, hi) in enumerate(BINS):
            row[f"beta_days_{lo}_{hi}"] = dense[u, v, i]
        for bandwidth, fitted in ((20, inference), (40, sensitivity)):
            for name in ("pvalues", "bh", "holm", "mask", "holm_mask", "exceedances"):
                row[f"{name}_{bandwidth}"] = fitted[name][u, v]
        for year, (at_train_bin, test_bin, test_eligible, same_sign) in test_effects.items():
            row[f"beta_at_train_score_bin_{year}"] = at_train_bin[u, v]
            row[f"largest_abs_beta_bin_{year}"] = "-".join(map(str, BINS[test_bin[u, v]]))
            row[f"eligible_{year}"] = test_eligible[u, v]
            row[f"sign_agrees_{year}"] = same_sign[u, v] if test_eligible[u, v] else None
        rows.append(row)
    pd.DataFrame(rows).sort_values(["pvalues_20", "max_abs_score"], ascending=[True, False]).to_csv(
        OUT / "graph_edges.csv", index=False
    )
    memory = psutil.Process().memory_info()
    summary = {
        "population": {"news_tickers": int(counts.shape[0]), "nodes": len(codes),
                       "ordered_hypotheses": len(rows), "train_calendar_days": int(tr.sum()),
                       "train_estimation_days": int(tr.sum()) - H,
                       "train_estimation_ticker_days": counts.shape[0] * (int(tr.sum()) - H),
                       "train_start": str(calendar[tr][0]), "train_end": str(calendar[tr][-1]),
                       "node_support_train_estimation_days": dict(zip(codes, fit["support"].tolist())),
                       "labels_read": False},
        "method": {
            "estimand": "Change in target daily occupancy probability per unit increase in the mean source occupancy in one lag bin, conditional on controls and the other two source bins.",
            "nuisance": "Joint ticker/date fixed effects; target own mean binary presence in all three past bins; contemporaneous log1p and binwise mean daily log1p of deduplicated headline count excluding source and target, plus each quantity squared.",
            "score": "Residualized source-bin by restricted-model target residual, summed across tickers per original date; max of three absolute Bartlett-studentized scores per pair.",
            "bootstrap": "Common noncircular Gaussian moving-average multipliers applied to centered date scores. B=9999, p=(1+exceedances)/(1+B), primary 20-day and sensitivity 40-day bandwidths.",
            "assumptions": "Approximate calibration assumes weak enough dependence across trading dates and a suitable conditional mean. Date scores retain contemporaneous dependence across stocks.",
            "interpretation": "Observational conditional associations. The dense estimates are frozen predictive features. Synthetic calibration is reported separately.",
            "support_min_both_nodes": SUPPORT_MIN, "q": Q, "bins": BINS, "seed": SEED,
        },
        "train": train_summary,
        "sensitivity_common_bh_edges": int((inference["mask"] & sensitivity["mask"]).sum()),
        "descriptive_out_of_window": tables,
        "pilot": {"stocks": 12, "days": 100, "nodes": 9, "draws": 399, "runtime_seconds": pilot_seconds},
        "train_runtime_seconds": train_seconds,
        "runtime_seconds": perf_counter() - start,
        "process_memory_mib": getattr(memory, "peak_wset", memory.rss) / 2 ** 20,
        "process_memory_measure": "peak working set" if hasattr(memory, "peak_wset") else "final RSS",
    }
    write_json("graph_metrics.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def synthetic_panels(rng):
    """Create matched null and planted panels, all with three exclusive typed marks."""
    stocks, days, nodes = 12, 240, 3
    independent = np.zeros((stocks, days, nodes), dtype=np.int32)
    independent_draw = rng.random(independent.shape)
    independent[:, 0] = independent_draw[:, 0] < (0.14 / 0.7)
    for t in range(1, days):
        independent[:, t] = independent_draw[:, t] < (0.14 + 0.30 * independent[:, t - 1])
    independent_total = independent.sum(axis=2) + rng.poisson(8, size=(stocks, days))
    shocks = rng.standard_normal((stocks + 1, days))
    ar = shocks.copy()
    for t in range(1, days):
        ar[:, t] = 0.88 * ar[:, t - 1] + np.sqrt(1 - 0.88 ** 2) * shocks[:, t]
    volume = rng.poisson(np.exp(2.05 + 0.20 * ar[-1] + 0.70 * ar[:-1]
                                + 0.3 * rng.standard_normal((stocks, 1))))
    exclusive = rng.multinomial(volume, [0.06, 0.08, 0.09, 0.77])
    typed = exclusive[:, :, :nodes]
    fixed = typed.copy()
    reserve = exclusive[:, :, -1].copy()
    additive = typed.copy()
    additive_volume = volume.copy()
    for target, lag in ((1, 3), (2, 8)):
        source = typed[:, :-lag, 0] > 0
        shift = source & (rng.random(source.shape) < 0.70) & (reserve[:, lag:] > 0)
        fixed[:, lag:, target] += shift
        reserve[:, lag:] -= shift
        extra = rng.poisson(5, size=source.shape) * source
        additive_volume[:, lag:] += extra
        additive[:, lag:, target] += rng.binomial(extra, 0.15)
    assert np.array_equal(fixed.sum(axis=2) + reserve, volume)
    return {
        "independent": (independent, independent_total),
        "persistent_exclusive": (typed, volume),
        "fixed_volume_plant": (fixed, volume),
        "additive_coverage_plant": (additive, additive_volume),
    }


def synthetic_experiment(summarize_only=False):
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    off = ~np.eye(3, dtype=bool)
    plants = {(0, 1): 3, (0, 2): 8}
    rows = []
    for rep in range(0 if summarize_only else 20):
        for scenario, (counts, total) in synthetic_panels(rng).items():
            is_planted = scenario.endswith("_plant")
            x = counts > 0
            volume = np.log1p(total)
            days = np.arange(x.shape[1] - H)
            results = {}
            for method, volume_control in (("legacy_naive", False), ("legacy_volume", True)):
                started = perf_counter()
                # Use original legacy estimator and its matched block draws unchanged.
                forward = legacy.fit(x, volume, days, control=volume_control)
                backward = legacy.fit(x[:, ::-1], volume[:, ::-1], days,
                                      control=volume_control) if is_planted else None
                _, holm = adjust(forward["p"])
                results[method] = {
                    "pvalues": forward["p"], "mask": forward["mask"], "holm": holm <= Q,
                    "strength": np.abs(forward["z"]), "beta": forward["S"],
                    "bin": np.searchsorted([2.5, 5.5], forward["T"]),
                    "timing": forward["T"], "center": forward["null_mu"],
                    "lead_p": backward["p"] if backward is not None else None,
                    "lead_strength": np.abs(backward["z"]) if backward is not None else None,
                    "lead_mask": backward["mask"] if backward is not None else None,
                    "seconds": perf_counter() - started,
                }
            started = perf_counter()
            conditional = corrected_fit(counts, total, end_trim=H)
            leads = corrected_fit(counts, total, lead=True, end_trim=H) if is_planted else None
            shared_seconds = perf_counter() - started
            for bandwidth in (20, 40):
                started = perf_counter()
                corrected = score_null(conditional, bandwidth)
                lead_result = score_null(leads, bandwidth) if leads is not None else None
                winner = np.abs(corrected["statistic"]).argmax(axis=-1)
                results[f"conditional_{bandwidth}"] = {
                    "pvalues": corrected["pvalues"], "mask": corrected["mask"],
                    "holm": corrected["holm_mask"], "strength": np.abs(corrected["statistic"]).max(axis=-1),
                    "beta": np.take_along_axis(conditional["beta"], winner[..., None], axis=-1)[..., 0],
                    "bin": winner, "timing": None, "center": None,
                    "lead_p": lead_result["pvalues"] if lead_result is not None else None,
                    "lead_strength": (np.abs(lead_result["statistic"]).max(axis=-1)
                                      if lead_result is not None else None),
                    "lead_mask": lead_result["mask"] if lead_result is not None else None,
                    "seconds": shared_seconds / 2 + perf_counter() - started,
                }
            for method, result in results.items():
                for u, v in zip(*np.where(off)):
                    strength = result["strength"][u, v]
                    lead_strength = result["lead_strength"]
                    predicted_bin = int(result["bin"][u, v])
                    rows.append({
                        "panel": rep + 1, "scenario": scenario, "method": method,
                        "source": int(u), "target": int(v),
                        "truth_lag": plants.get((u, v)) if is_planted else None,
                        "reverse_of_planted": is_planted and (v, u) in plants,
                        "beta": float(result["beta"][u, v]), "bin_low": BINS[predicted_bin][0],
                        "bin_high": BINS[predicted_bin][1],
                        "legacy_continuous_lag": (
                            float(result["timing"][u, v]) if result["timing"] is not None else None
                        ),
                        "legacy_shared_bootstrap_mean": (
                            float(result["center"][u, v]) if result["center"] is not None else None
                        ),
                        "p": float(result["pvalues"][u, v]),
                        "selected_bh": bool(result["mask"][u, v]),
                        "selected_holm": bool(result["holm"][u, v]),
                        "rank_by_abs_statistic": int(1 + (result["strength"][off] > strength).sum()),
                        "lead_p": float(result["lead_p"][u, v]) if is_planted else None,
                        "lead_selected_bh": bool(result["lead_mask"][u, v]) if is_planted else None,
                        "lead_rank_by_abs_statistic": (
                            int(1 + (lead_strength[off] > lead_strength[u, v]).sum())
                            if lead_strength is not None else None
                        ),
                        "fit_runtime_seconds": result["seconds"],
                    })
        if (rep + 1) % 5 == 0:
            print(f"Synthetic matched panels completed: {rep + 1}/20", flush=True)
    if summarize_only:
        frame = pd.read_csv(OUT / "synthetic_metrics.csv", float_precision="round_trip")
        prior = json.loads((OUT / "synthetic_metrics.json").read_text(encoding="utf-8"))
        runtime_seconds = prior["runtime_seconds"]
    else:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "synthetic_metrics.csv", index=False)
        runtime_seconds = None
    results = []
    for (scenario, method), group in frame.groupby(["scenario", "method"]):
        panels = group.groupby("panel")
        bh_any = int(panels.selected_bh.any().sum())
        holm_any = int(panels.selected_holm.any().sum())
        bh_ci = binomtest(bh_any, len(panels)).proportion_ci()
        holm_ci = binomtest(holm_any, len(panels)).proportion_ci()
        plants_rows = group[group.truth_lag.notna()].copy()
        plants_rows["sign_correct"] = plants_rows.beta > 0
        plants_rows["bin_correct"] = plants_rows.truth_lag.between(plants_rows.bin_low,
                                                                  plants_rows.bin_high)
        true_pairs = {}
        for (_, _, lag), pair in plants_rows.groupby(["source", "target", "truth_lag"]):
            true_pairs[str(int(lag))] = {
                "bh_recovered": int(pair.selected_bh.sum()),
                "holm_recovered": int(pair.selected_holm.sum()),
                "positive_effect": int(pair.sign_correct.sum()),
                "correct_lag_bin": int(pair.bin_correct.sum()),
                "bh_recovered_with_positive_sign_and_correct_bin": int(
                    (pair.selected_bh & pair.sign_correct & pair.bin_correct).sum()),
                "median_rank_of_6": float(pair.rank_by_abs_statistic.median()),
                "median_chronological_lead_rank_of_6": float(pair.lead_rank_by_abs_statistic.median()),
                "positive_lag_pair_selected_as_lead": int(pair.lead_selected_bh.sum()),
                "median_beta": float(pair.beta.median()),
                "median_legacy_shared_bootstrap_mean": (
                    float(pair.legacy_shared_bootstrap_mean.median()) if method.startswith("legacy") else None
                ),
            }
        nonplanted_pairs = group[group.truth_lag.isna()]
        reverse_pairs = group[group.reverse_of_planted]
        fixed_decomposition = None
        if scenario == "fixed_volume_plant":
            common_parent = (group.source == 1) & (group.target == 2)
            common_parent_lead = (group.source == 2) & (group.target == 1)
            forward_remaining = (group.truth_lag.isna() & ~common_parent & ~group.reverse_of_planted)
            lead_selected = group.lead_selected_bh.eq(True)
            reverse_time = lead_selected & group.reverse_of_planted
            lead_shared = lead_selected & common_parent_lead
            fixed_decomposition = {
                "nonplanted_bh_1_to_2_shared_parent": int((group.selected_bh & common_parent).sum()),
                "nonplanted_bh_reverse_of_direct_plant": int(reverse_pairs.selected_bh.sum()),
                "nonplanted_bh_other": int((group.selected_bh & forward_remaining).sum()),
                "lead_bh_reverse_time_of_direct_plant": int(reverse_time.sum()),
                "lead_bh_2_to_1_shared_parent": int(lead_shared.sum()),
                "lead_bh_other": int((lead_selected & ~reverse_time & ~lead_shared).sum()),
            }
        results.append({
            "scenario": scenario, "method": method, "panels": len(panels),
            "panels_with_any_bh_edge": bh_any, "panels_with_any_holm_edge": holm_any,
            "any_bh_fraction_exact95ci": [bh_ci.low, bh_ci.high],
            "any_holm_fraction_exact95ci": [holm_ci.low, holm_ci.high],
            "independent_null_bh_above_nominal_95_interval": (
                bool(bh_ci.low > Q) if scenario == "independent" else None
            ),
            "nonplanted_bh_edges": int(nonplanted_pairs.selected_bh.sum()),
            "nonplanted_holm_edges": int(nonplanted_pairs.selected_holm.sum()),
            "reverse_bh_edges": int(reverse_pairs.selected_bh.sum()),
            "reverse_holm_edges": int(reverse_pairs.selected_holm.sum()),
            "median_reverse_rank_of_6": (
                float(reverse_pairs.rank_by_abs_statistic.median()) if true_pairs else None
            ),
            "chronological_lead_bh_edges": int(group.lead_selected_bh.sum()) if true_pairs else None,
            "fixed_volume_pair_decomposition": fixed_decomposition,
            "plants_by_lag": true_pairs,
            "summed_runtime_seconds": float(panels.fit_runtime_seconds.first().sum()),
        })
    summary = {
        "design": {"matched_panels": 20, "stocks": 12, "calendar_days": 240, "nodes": 3,
                   "seed": SEED, "corrected_draws": DRAWS, "legacy_draws": legacy.B_NULL,
                   "null_independent": "Three independent Bernoulli series per ticker with own first-order persistence: probability 0.14 plus 0.30 times the previous binary observation.",
                   "null_persistent_exclusive": "Serial AR(1) market and ticker log-volume shocks, daily Poisson totals, independent multinomial headline marks conditional on volume.",
                   "fixed_volume_plant": "Source occupancy at lag 3/8 switches one untyped story into target 1/2 with probability 0.70 when an untyped story is present.",
                   "additive_coverage_plant": "Source occupancy at lag 3/8 generates Poisson(5) stories, 15% marked target 1/2, the rest untyped.",
                   "lead_comparison": "Legacy uses reversed chronological order. Conditional uses the target's chronological past and future source bins. The planted lags permit reverse-time mirrors and shared-parent lead associations.",
                   "sample_comparison": "All fits score the same central dates with ten dates on either side. Legacy drops the last ten dates of its clock before constructing lag histories.",
                   "nonplanted_pairs": "Pair counts are relative to the two direct interventions. Shared parents, temporal dependence, exclusivity, conditioning and reverse-time alignment can produce secondary associations.",
                   "fixed_volume_alignment": "Targets 1 and 2 share source 0 at lags 3 and 8. That induces an expected target-1 to target-2 alignment at lag 5, and the opposing alignment in the lead analysis.",
                   "scope": "The independent arm is the closest null for nominal calibration. The persistent exclusive arm has zero direct transmission but can have nonzero conditional linear projections. Twenty panels cannot establish nominal size even with zero selections."},
        "comparisons": results,
        "runtime_seconds": perf_counter() - start if runtime_seconds is None else runtime_seconds,
    }
    write_json("synthetic_metrics.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "graph", "synthetic", "self-check"))
    stage = parser.parse_args().stage
    with threadpool_limits(limits=2, user_api="blas"):
        if stage == "self-check":
            anchor_self_check()
            print("Trading-day anchor self-check passed.")
        elif stage == "graph":
            graph_artifacts()
        elif stage == "synthetic":
            synthetic_experiment()
        else:
            build_full_data()


if __name__ == "__main__":
    main()
