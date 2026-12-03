"""Frozen chronological anomaly-interval comparison with lag-graph controls."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "graph_experiment"
SEED = 277
H, EST, GAP = 10, 120, 3
MIN_HISTORY = 108
ALPHA, MIN_CLEAN, PROFILE_PRIOR = 0.05, 200, 20
LAG_BINS = ((1, 2), (3, 5), (6, 10))
LAG_PERMUTATION = (1, 2, 0)
BLOCK, N_BOOT = 20, 1000
LOGISTIC = dict(C=0.1, max_iter=500, solver="lbfgs", class_weight=None, random_state=SEED)
RIDGE = dict(alpha=100, solver="cholesky")
SPLITS = {
    "train": ("2018-01-01", "2019-12-31"),
    "validation": ("2020-01-01", "2020-12-31"),
    "test": ("2021-01-01", "2021-12-31"),
}
PRED_COLUMNS = ["p_delta", "p_R_plus", "pred_T_on", "pred_T_off", "pred_duration", "pred_v_peak"]


def write_protocol(out):
    """Freeze choices before fitting or inspecting evaluation metrics."""
    protocol = {
        "seed": SEED,
        "splits": {key: list(bounds) for key, bounds in SPLITS.items()},
        "eligibility": "One matched stock/session with available, retained news and a complete finite horizon within its split.",
        "cutoff": "09:30 America/New_York, strictly earlier headline timestamps. Prices end at the prior session close.",
        "novelty": "Lowercase ASCII alphanumeric title words. Keep owner/title dedup from graph input. Assign the first anchor split globally across owners and suppress all later-split copies.",
        "price_source": "CMIN adjusted closes and volume. Point-in-time corporate-action histories are unavailable.",
        "normal_returns": {
            "method": "Rolling intercept and OLS on equal-weight leave-self-out market and sector returns. MAD residual scale, multiplied by the square root of one plus forward OLS leverage.",
            "window": EST,
            "gap": GAP,
            "minimum_complete_returns": MIN_HISTORY,
            "missing": "No price/return fill. Fit on finite estimation rows and require every forward residual.",
        },
        "labels": {
            "horizon": H,
            "outcomes": "Cumulative standardized abnormal returns for close returns t+1 through t+10. The first sufficiently long absolute-threshold run defines the interval. R is the sign of within-interval cumulative abnormal returns, with an exact zero assigned positive.",
            "censoring": "An interval reaching t+10 has a right-censored endpoint. Score the observed span.",
            "calibration": "Per stock, use all finite fully matured training windows with no raw headline within three trading days if at least 200 qualify. Otherwise use all fully matured finite training windows. Use the 0.95 maximum absolute ZCAR quantile and shortest run length with at most 0.05 expected qualifying runs per window. Post-training exceedance uses mixed-event dates.",
            "alpha": ALPHA,
            "minimum_clean": MIN_CLEAN,
        },
        "heads": {
            "logistic": LOGISTIC,
            "ridge": RIDGE,
            "targets": "Occurrence and conditional positive direction probabilities. Conditional ridge point estimates for onset, inclusive duration and log(v_peak). Clip onset and duration to the observed horizon. Calculate offset as onset + duration - 1 and exponentiate the intensity estimate.",
        },
        "transforms": "Training rows determine continuous-feature medians and standardization, and observed ticker categories. Entirely missing training columns use zero. No test-based refitting.",
        "arms": {
            "global": "Training outcome rates and conditional medians.",
            "type_profile": "Most confident currently available code. Rates and conditional medians shrink toward global values, with training pseudo-count 20.",
            "family_profile": "Same representative event as type_profile, grouped by taxonomy family.",
            "market_ticker": "Ticker encoding and lagged market/sector returns and volatility.",
            "rich": "Market/ticker plus stock returns, volatility and volume, current event-code counts and representative code, ten raw daily binary type lags, and current and ten lagged days of total and untyped news volume.",
            "rich_same_type": "Rich plus one same-type lag channel per typed destination, using equally weighted means of the three lag-bin means.",
            "rich_graph_BH": "Rich plus one train-weighted channel per typed destination using only BH edges. Run if any BH edge passes.",
            "rich_graph_BH_random_topology": "BH arm with the per-source signed lag vectors reassigned among its nonself destinations.",
            "rich_graph_BH_permuted_lag": "BH arm with its three lag-bin weights rotated.",
            "rich_graph_dense_exploratory": "Rich plus one train-weighted channel per typed destination using all estimated coefficients, exploratory regardless of BH status.",
            "rich_graph_dense_exploratory_random_topology": "Dense exploratory arm with the per-source signed lag vectors reassigned among its nonself destinations.",
            "rich_graph_dense_exploratory_permuted_lag": "Dense exploratory arm with its three lag-bin weights rotated.",
        },
        "graph_features": {
            "lag_bins": [list(bounds) for bounds in LAG_BINS],
            "lag_permutation_zero_indexed": list(LAG_PERMUTATION),
            "formula": "Destination currently present × sum(source lag-bin mean × signed source-to-destination coefficient) / sum(abs(destination incoming coefficients)). Same channel width for all augmented arms.",
            "randomization": "Independent seed 277 per graph variant. Within each source, permute full signed lag vectors including zero vectors over nonself destinations. Preserves source degree and coefficient vectors. For a complete dense graph it reassigns edge weights.",
        },
        "validation": "2020 diagnostic only. Target, split, models, feature sets and thresholds fixed before fitting.",
        "evaluation": {
            "primary": "2021 paired Brier difference versus rich and rich_same_type. Compare matched random topology and permuted lag controls to assess specificity.",
            "decision": "An empty BH graph leaves validated graph utility unresolved. Dense coefficients yield exploratory evidence. Favor the graph only if improvement is distinct from the matched controls with uncertainty reported.",
            "joint_classes": "Argmax of 1-p_delta, p_delta*(1-p_R_plus), p_delta*p_R_plus. Conditional direction classification at 0.5.",
            "bootstrap": "Paired noncircular contiguous trading-day moving blocks with stock rows kept together. Use the point estimate on all test rows and percentile 95% intervals over resampled fitted predictions, conditional on these fits.",
            "bootstrap_block_days": BLOCK,
            "bootstrap_samples": N_BOOT,
        },
    }
    path = out / "prediction_protocol.json"
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior["protocol"] != protocol:
            raise ValueError("The existing prediction protocol differs from this code.")
    else:
        path.write_text(json.dumps({
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol,
        }, indent=2) + "\n", encoding="utf-8")


def split_at(dates):
    dates = np.asarray(dates, dtype="datetime64[D]")
    split = np.full(len(dates), "history", dtype="<U10")
    for key, (start, end) in SPLITS.items():
        split[(dates >= np.datetime64(start)) & (dates <= np.datetime64(end))] = key
    return split


def causal_news(events, calendar, news_tickers, codes):
    """Build observable stock-day news and enforce first-split title novelty."""
    events = events.copy()
    anchors = pd.DatetimeIndex(events["anchor_date"])
    cutoff = (anchors + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    sessions = calendar.get_indexer(anchors)
    owners = pd.Index(news_tickers).get_indexer(events["ticker"])
    if (sessions < 0).any() or (owners < 0).any():
        raise ValueError("Event ticker or anchor is outside the graph panel.")

    events["date_pos"] = sessions
    events["news_stock_pos"] = owners
    events["split"] = split_at(anchors)
    events["available"] = pd.DatetimeIndex(pd.to_datetime(events["ts_utc"], utc=True)) < cutoff
    raw = events.groupby("split").size()
    unavailable = events[~events["available"]].groupby("split").size()
    events = events[events["available"]].copy()
    events["normalized_title"] = (events["title"].fillna("").str.lower()
                                  .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    first_anchor = events.groupby("normalized_title", sort=False)["anchor_date"].transform("min")
    # Keep empty normalized titles separately because they convey no valid duplicate key.
    repeated = (split_at(first_anchor) != events["split"]) & events["normalized_title"].ne("")
    duplicate_counts = events[repeated].groupby("split").size()
    events = events[~repeated]
    audit = {
        split: {
            "heads_after_upstream_owner_dedup": int(raw.get(split, 0)),
            "heads_after_cutoff_rejected": int(unavailable.get(split, 0)),
            "heads_from_earlier_split_rejected": int(duplicate_counts.get(split, 0)),
            "heads_retained": int((events["split"] == split).sum()),
        }
        for split in SPLITS
    }

    types = pd.Index([*codes, "Z0"]).get_indexer(events["event_code"])
    if (types < 0).any():
        raise ValueError("Event code is outside the declared taxonomy.")
    counts = np.zeros((len(news_tickers), len(calendar), len(codes) + 1), dtype=np.int32)
    np.add.at(counts, (events["news_stock_pos"], events["date_pos"], types), 1)
    # Choose a deterministic representative from the retained observable articles.
    day_events = (
        events.sort_values(["confidence", "ts_utc", "canonical_id"], ascending=[False, True, True])
        .drop_duplicates(["news_stock_pos", "date_pos"])
        [["ticker", "anchor_date", "news_stock_pos", "date_pos", "canonical_id", "event_code",
          "event_type", "confidence", "scope", "is_strong"]]
        .reset_index(drop=True)
    )
    return counts, day_events, audit


def price_state(prices, calendar, tickers, sector_map):
    """Return price matrices and matched-stock leave-self-out factors."""
    close = prices.pivot(index="ticker", columns="date", values="adj_close").reindex(
        index=tickers, columns=calendar).to_numpy(float)
    volume = prices.pivot(index="ticker", columns="date", values="volume").reindex(
        index=tickers, columns=calendar).to_numpy(float)
    close[~np.isfinite(close) | (close <= 0)] = np.nan
    volume[~np.isfinite(volume) | (volume < 0)] = np.nan
    returns = np.full(close.shape, np.nan)
    returns[:, 1:] = close[:, 1:] / close[:, :-1] - 1
    observed = np.isfinite(returns)
    available = np.where(observed, returns, 0)

    peer_count = observed.sum(axis=0) - observed
    market = np.divide(available.sum(axis=0) - available, peer_count,
                       out=np.full_like(returns, np.nan), where=peer_count > 0)
    sectors = sector_map.reindex(tickers).to_numpy()
    if pd.isna(sectors).any():
        raise ValueError("Every price ticker needs a sector assignment.")
    sector = np.full_like(returns, np.nan)
    for group in np.unique(sectors):
        members = sectors == group
        member_returns = available[members]
        member_observed = observed[members]
        peers = member_observed.sum(axis=0) - member_observed
        sector[members] = np.divide(member_returns.sum(axis=0) - member_returns, peers,
                                    out=np.full_like(member_returns, np.nan), where=peers > 0)
    return returns, volume, market, sector


def return_paths(returns, market, sector):
    """Compute forward ZCAR and abnormal returns for observable full horizons."""
    zcar = np.full((*returns.shape, H), np.nan)
    ar = np.full_like(zcar, np.nan)
    horizon_scale = np.sqrt(np.arange(1, H + 1))
    for stock, stock_returns in enumerate(returns):
        design = np.column_stack([np.ones(len(stock_returns)), market[stock], sector[stock]])
        available = np.isfinite(stock_returns) & np.isfinite(design).all(axis=1)
        for anchor in range(EST + GAP + 1, len(stock_returns) - H):
            forward = slice(anchor + 1, anchor + H + 1)
            if not available[forward].all():
                continue
            fit = slice(anchor - GAP - EST, anchor - GAP)
            finite = available[fit]
            if finite.sum() < MIN_HISTORY:
                continue
            x = design[fit][finite]
            y = stock_returns[fit][finite]
            beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            if rank != x.shape[1]:
                continue
            resid = y - x @ beta
            scale = 1.4826 * np.median(np.abs(resid - np.median(resid)))
            if not np.isfinite(scale) or scale <= np.finfo(float).eps:
                continue
            future_x = design[forward]
            abnormal = stock_returns[forward] - future_x @ beta
            # Use the factor design leverage, including the intercept, in the predictive scale.
            leverage = (future_x.T * np.linalg.solve(x.T @ x, future_x.T)).sum(axis=0)
            standardized = abnormal / (scale * np.sqrt(1 + leverage))
            ar[stock, anchor] = abnormal
            zcar[stock, anchor] = np.cumsum(standardized) / horizon_scale
    return zcar, ar


def run_lengths(zcar, theta):
    """Measure each contiguous hit run at its start position."""
    hit = np.abs(zcar) >= theta
    lengths = np.zeros(hit.shape, dtype=np.int8)
    lengths[..., -1] = hit[..., -1]
    for day in range(H - 2, -1, -1):
        lengths[..., day] = hit[..., day] * (1 + lengths[..., day + 1])
    lengths[..., 1:] *= ~hit[..., :-1]
    return lengths


def calibrate(zcar, raw_news, calendar, tickers):
    """Freeze per-stock thresholds from matured training windows only."""
    split = split_at(calendar)
    mature = np.zeros(len(calendar), dtype=bool)
    mature[:-H] = split[:-H] == split[H:]
    train = mature & (split == "train")
    train_news = (raw_news > 0) & (split == "train")
    padded = np.pad(train_news, ((0, 0), (GAP, GAP)))
    clean = ~sliding_window_view(padded, 2 * GAP + 1, axis=1).any(axis=-1)
    finite = np.isfinite(zcar).all(axis=-1)
    records = []
    for index, ticker in enumerate(tickers):
        all_train = finite[index] & train
        clean_train = all_train & clean[index]
        use_clean = clean_train.sum() >= MIN_CLEAN
        chosen = clean_train if use_clean else all_train
        paths = zcar[index, chosen]
        if not len(paths):
            raise ValueError(f"No fully matured training calibration windows for {ticker}.")
        theta = np.quantile(np.abs(paths).max(axis=-1), 1 - ALPHA)
        lengths = run_lengths(paths, theta)
        expected = np.array([(lengths >= ell).sum(axis=-1).mean() for ell in range(1, H + 1)])
        met = np.flatnonzero(expected <= ALPHA)
        ell = int(met[0] + 1) if len(met) else H
        record = {
            "ticker": ticker,
            "theta": theta,
            "ell": ell,
            "calibration_source": "clean_training" if use_clean else "all_mature_training",
            "n_mature_train": int(all_train.sum()),
            "n_clean_mature_train": int(clean_train.sum()),
            "n_calibration": int(chosen.sum()),
            "last_calibration_anchor": calendar[chosen].max(),
            "last_calibration_maturity": calendar[np.flatnonzero(chosen)[-1] + H],
            "calibration_expected_runs": expected[ell - 1],
            "calibration_run_constraint_met": bool(len(met)),
            "calibration_any_exceedance": (lengths >= ell).any(axis=-1).mean(),
        }
        for key in ("validation", "test"):
            eligible = finite[index] & mature & (split == key)
            post = run_lengths(zcar[index, eligible], theta)
            record[f"{key}_mixed_n"] = int(eligible.sum())
            record[f"{key}_mixed_any_exceedance"] = (
                (post >= ell).any(axis=-1).mean() if len(post) else np.nan)
        records.append(record)
    return pd.DataFrame(records)


def build_labels(day_events, zcar, ar, calibration, calendar):
    """Keep matched stock-days with complete finite outcomes inside each split."""
    rows = day_events.merge(
        calibration[["ticker", "theta", "ell"]].assign(stock_pos=np.arange(len(calibration))),
        on="ticker", how="inner", validate="many_to_one",
    ).sort_values(["date_pos", "ticker"]).reset_index(drop=True)
    positions = rows["date_pos"].to_numpy()
    maturity = positions + H
    split = split_at(calendar)
    rows["split"] = split[positions]
    same_split = (maturity < len(calendar)) & (split[positions] != "history")
    same_split[same_split] = split[positions[same_split]] == split[maturity[same_split]]
    finite = np.isfinite(zcar[rows["stock_pos"], positions]).all(axis=-1)
    coverage = {}
    for key in SPLITS:
        in_split = rows["split"].eq(key).to_numpy()
        coverage[key] = {
            "observable_matched_news_days": int(in_split.sum()),
            "purged_horizon_or_split_boundary": int((in_split & ~same_split).sum()),
            "nonfinite_outcome_within_boundary": int((in_split & same_split & ~finite).sum()),
            "eligible": int((in_split & same_split & finite).sum()),
        }
    rows = rows[same_split & finite].reset_index(drop=True)
    rows.insert(0, "row_id", np.arange(len(rows)))
    rows["maturity_date"] = calendar[rows["date_pos"].to_numpy() + H]
    scores = zcar[rows["stock_pos"], rows["date_pos"]]
    abnormal = ar[rows["stock_pos"], rows["date_pos"]]
    possible = run_lengths(scores, rows["theta"].to_numpy()[:, None])
    qualifying = possible >= rows["ell"].to_numpy()[:, None]
    detected = qualifying.any(axis=1)
    onset = qualifying.argmax(axis=1)
    length = possible[np.arange(len(rows)), onset]
    offset = onset + length - 1
    days = np.arange(H)
    inside = (days >= onset[:, None]) & (days <= offset[:, None])
    intensity = np.max(np.where(inside, np.abs(scores), 0), axis=1)
    icar = np.sum(np.where(inside, abnormal, 0), axis=1)
    rows["delta"] = detected.astype(np.int8)
    rows["T_on"] = np.where(detected, onset + 1, np.nan)
    rows["T_off"] = np.where(detected, offset + 1, np.nan)
    rows["duration"] = np.where(detected, length, np.nan)
    rows["v_peak"] = np.where(detected, intensity, np.nan)
    rows["ICAR"] = np.where(detected, icar, np.nan)
    rows["R"] = np.where(detected, np.where(icar >= 0, 1, -1), 0)
    rows["right_censored"] = detected & (offset + 1 == H)
    return rows, coverage


def causal_features(state, counts, rows, codes):
    """Read price history through t-1 and headline history through the decision cutoff."""
    returns, volume, market, sector = state
    stock = rows["stock_pos"].to_numpy()
    news_stock = rows["news_stock_pos"].to_numpy()
    session = rows["date_pos"].to_numpy()
    train = rows["split"].eq("train")
    prior = session - 1
    market_features, market_names = [], []
    stock_features, stock_names = [], []
    for name, daily in (("market", market), ("sector", sector), ("stock", returns)):
        past_log_return = pd.DataFrame(np.log1p(daily.T))
        target = stock_features if name == "stock" else market_features
        names = stock_names if name == "stock" else market_names
        target.append(daily[stock, prior])
        names.append(f"{name}_return_1")
        for width in (5, 20):
            change = np.expm1(past_log_return.rolling(width).sum().to_numpy().T)
            target.append(change[stock, prior])
            names.append(f"{name}_return_{width}")
        volatility = pd.DataFrame(daily.T).rolling(20).std().to_numpy().T
        target.append(volatility[stock, prior])
        names.append(f"{name}_volatility_20")

    logged_volume = np.log1p(volume)
    recent_volume = pd.DataFrame(logged_volume.T).rolling(20).mean().to_numpy().T
    stock_features.extend([logged_volume[stock, prior],
                           (logged_volume - recent_volume)[stock, prior]])
    stock_names.extend(["stock_log_volume_1", "stock_log_volume_minus_20d_mean"])

    ticker_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ticker = ticker_encoder.fit(rows.loc[train, ["ticker"]]).transform(rows[["ticker"]])
    market_features = np.column_stack([*market_features, ticker]).astype(np.float32)
    market_names.extend(ticker_encoder.get_feature_names_out().tolist())
    type_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    representative = type_encoder.fit(rows.loc[train, ["event_code"]]).transform(rows[["event_code"]])

    ordered_lags = np.arange(H + 1)
    history_count = counts[news_stock[:, None], session[:, None] - ordered_lags, :]
    presence = history_count[:, :, :-1] > 0
    current = presence[:, 0, :]
    history_bins = np.stack([presence[:, first:last + 1].mean(axis=1)
                             for first, last in LAG_BINS], axis=2)
    log_totals = np.log1p(history_count.sum(axis=2))
    log_untyped = np.log1p(history_count[:, :, -1])
    rich = np.column_stack([
        market_features, *stock_features, np.log1p(history_count[:, 0, :-1]),
        representative, presence[:, 1:, :].reshape(len(rows), -1), log_totals, log_untyped,
    ]).astype(np.float32)
    rich_names = (
        market_names + stock_names
        + [f"current_log_count_{code}" for code in codes]
        + type_encoder.get_feature_names_out().tolist()
        + [f"presence_lag_{day}_{code}" for day in range(1, H + 1) for code in codes]
        + [f"log_total_news_lag_{day}" for day in ordered_lags]
        + [f"log_Z0_news_lag_{day}" for day in ordered_lags]
    )
    return market_features, rich, history_bins, current, market_names, rich_names


def graph_features(history, current, graph, codes):
    """Return equal-width signed lag channels and their frozen controls."""
    if not np.array_equal(graph["codes"], codes):
        raise ValueError("Panel and graph taxonomies use different code order.")
    if not np.array_equal(graph["bins"], LAG_BINS):
        raise ValueError("The graph lag bins differ from the frozen comparison.")
    beta = np.nan_to_num(graph["beta"], nan=0.0)
    expected_shape = (len(codes), len(codes), len(LAG_BINS))
    if beta.shape != expected_shape:
        raise ValueError(f"Expected graph coefficients with shape {expected_shape}.")
    diagonal = np.arange(len(codes))
    beta[diagonal, diagonal] = 0
    mask = graph["mask"].astype(bool)
    mask[diagonal, diagonal] = False

    variants = {"rich_graph_dense_exploratory": beta}
    if mask.any():
        variants["rich_graph_BH"] = beta * mask[..., None]
    channels = {"rich_same_type": (current * history.mean(axis=2)).astype(np.float32)}
    weights = {}
    for name, original in variants.items():
        random_topology = original.copy()
        rng = np.random.default_rng(SEED)
        for src in range(len(codes)):
            targets = diagonal[diagonal != src]
            random_topology[src, targets] = original[src, rng.permutation(targets)]
        weights.update({
            name: original,
            f"{name}_random_topology": random_topology,
            f"{name}_permuted_lag": original[:, :, LAG_PERMUTATION],
        })
    for name, coeff in weights.items():
        scale = np.abs(coeff).sum(axis=(0, 2))
        normalized = np.divide(coeff, scale[None, :, None], out=np.zeros_like(coeff),
                               where=scale[None, :, None] > 0)
        channels[name] = (current * np.einsum("nsl,sdl->nd", history, normalized)).astype(np.float32)
    return channels, weights, int(mask.sum())


def baseline_predictions(rows, group=None):
    """Use empirical training rates and conditional medians with optional group shrinkage."""
    train = rows[rows["split"].eq("train")]
    detected = train[train["delta"].eq(1)]
    targets = ["T_on", "duration", "v_peak"]
    p_delta = train["delta"].mean()
    p_plus = detected["R"].eq(1).mean()
    medians = detected[targets].median().to_numpy()
    estimates = np.tile([p_delta, p_plus, *medians], (len(rows), 1))
    if group is not None:
        for value, examples in train.groupby(group, sort=False):
            positives = examples[examples["delta"].eq(1)]
            locations = rows[group].eq(value)
            estimates[locations, 0] = (
                examples["delta"].sum() + PROFILE_PRIOR * p_delta) / (len(examples) + PROFILE_PRIOR)
            estimates[locations, 1] = (
                positives["R"].eq(1).sum() + PROFILE_PRIOR * p_plus) / (len(positives) + PROFILE_PRIOR)
            if len(positives):
                estimates[locations, 2:] = (
                    len(positives) * positives[targets].median().to_numpy() + PROFILE_PRIOR * medians
                ) / (len(positives) + PROFILE_PRIOR)
    duration = np.minimum(estimates[:, 3], H - estimates[:, 2] + 1)
    return np.column_stack(
        [estimates[:, :3], estimates[:, 2] + duration - 1, duration, estimates[:, 4]])


def fit_heads(features, rows):
    """Fit fixed linear heads and preprocessing on train rows only."""
    started = perf_counter()
    train = rows["split"].eq("train").to_numpy()
    detected = train & rows["delta"].eq(1).to_numpy()
    features = features.copy()
    usable_columns = np.isfinite(features[train]).any(axis=0)
    medians = np.zeros(features.shape[1], dtype=features.dtype)
    medians[usable_columns] = np.nanmedian(features[train][:, usable_columns], axis=0)
    missing = np.where(~np.isfinite(features))
    features[missing] = medians[missing[1]]
    scaler = StandardScaler().fit(features[train])
    features = scaler.transform(features)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        detect_head = LogisticRegression(**LOGISTIC).fit(features[train], rows.loc[train, "delta"])
        direction_head = LogisticRegression(**LOGISTIC).fit(
            features[detected], rows.loc[detected, "R"].eq(1))
        shape_targets = rows.loc[detected, ["T_on", "duration", "v_peak"]].to_numpy()
        shape_targets[:, 2] = np.log(shape_targets[:, 2])
        shape_head = Ridge(**RIDGE).fit(features[detected], shape_targets)
    onset, duration, log_peak = shape_head.predict(features).T
    onset = onset.clip(1, H)
    duration = np.clip(duration, 1, H - onset + 1)
    peak = np.exp(log_peak)
    estimates = np.column_stack([
        detect_head.predict_proba(features)[:, 1],
        direction_head.predict_proba(features)[:, 1],
        onset, onset + duration - 1, duration, peak,
    ])
    if not np.isfinite(estimates).all():
        raise ValueError("A prediction head generated nonfinite estimates.")
    fit_diagnostics = {
        "n_features": features.shape[1],
        "n_entirely_missing_training_columns": int((~usable_columns).sum()),
        "occurrence_iterations": int(detect_head.n_iter_[0]),
        "direction_iterations": int(direction_head.n_iter_[0]),
        "warnings": [str(warning.message) for warning in caught],
        "seconds": perf_counter() - started,
    }
    return estimates, fit_diagnostics


def score_predictions(rows, estimates):
    actual = rows["delta"].to_numpy()
    signs = rows["R"].to_numpy()
    positive = actual == 1
    p_delta, p_plus, onset, offset, duration, peak = estimates.T
    direction = signs[positive] == 1
    joint = np.argmax(np.column_stack([1 - p_delta, p_delta * (1 - p_plus), p_delta * p_plus]), axis=1)
    expected_joint = np.where(positive, np.where(signs > 0, 2, 1), 0)
    return {
        "n": len(rows),
        "n_positives": int(positive.sum()),
        "n_positive_direction": int(direction.sum()),
        "n_negative_direction": int((~direction).sum()),
        "n_right_censored_positives": int(rows["right_censored"].sum()),
        "n_pred_anomaly_positive": int((joint == 2).sum()),
        "n_pred_anomaly_negative": int((joint == 1).sum()),
        "prevalence": float(actual.mean()),
        "brier": brier_score_loss(actual, p_delta),
        "average_precision": average_precision_score(actual, p_delta),
        "log_loss": log_loss(actual, p_delta, labels=[0, 1]),
        "auroc": roc_auc_score(actual, p_delta),
        "direction_accuracy": accuracy_score(direction, p_plus[positive] >= 0.5),
        "direction_macro_f1": f1_score(direction, p_plus[positive] >= 0.5, average="macro",
                                       labels=[False, True], zero_division=0),
        "joint_macro_f1": f1_score(expected_joint, joint, average="macro",
                                   labels=[0, 1, 2], zero_division=0),
        "onset_mae": float(np.mean(np.abs(rows.loc[positive, "T_on"] - onset[positive]))),
        "offset_mae": float(np.mean(np.abs(rows.loc[positive, "T_off"] - offset[positive]))),
        "duration_mae": float(np.mean(np.abs(rows.loc[positive, "duration"] - duration[positive]))),
        "v_peak_mae": float(np.mean(np.abs(rows.loc[positive, "v_peak"] - peak[positive]))),
    }


def paired_intervals(rows, results):
    """Bootstrap paired differences over trading-day blocks, keeping each day's stocks together."""
    test = rows["split"].eq("test").to_numpy()
    actual = rows[test].reset_index(drop=True)
    on_days = actual["date_pos"].to_numpy()
    on_days = on_days - on_days.min()
    n_days = on_days.max() + 1
    n_blocks = int(np.ceil(n_days / BLOCK))
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n_days - BLOCK + 1, size=(N_BOOT, n_blocks))
    sessions = (starts[..., None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :n_days]
    positive = actual["delta"].eq(1).to_numpy()
    differences = []
    target_columns = {"onset_mae": ("T_on", 2), "offset_mae": ("T_off", 3),
                      "duration_mae": ("duration", 4), "v_peak_mae": ("v_peak", 5)}
    graph_arms = [name for name in ("rich_graph_BH", "rich_graph_dense_exploratory")
                  if name in results]
    for arm in graph_arms:
        contrasts = ["rich", "rich_same_type", f"{arm}_random_topology", f"{arm}_permuted_lag"]
        for baseline in contrasts:
            left, right = results[arm][test], results[baseline][test]
            truth = actual["delta"].to_numpy()
            daily_loss = {"brier": ((left[:, 0] - truth)**2 - (right[:, 0] - truth)**2,
                                    np.ones(len(actual), dtype=bool))}
            for metric, (target, col) in target_columns.items():
                truth = actual.loc[positive, target].to_numpy()
                daily_loss[metric] = (np.abs(left[positive, col] - truth)
                                      - np.abs(right[positive, col] - truth), positive)
            for metric, (paired, take) in daily_loss.items():
                summed = np.bincount(on_days[take], weights=paired, minlength=n_days)
                counts = np.bincount(on_days[take], minlength=n_days)
                denominator = counts[sessions].sum(axis=1)
                use = denominator > 0
                deltas = summed[sessions].sum(axis=1)[use] / denominator[use]
                lo, hi = np.quantile(deltas, [0.025, 0.975]) if len(deltas) else (np.nan, np.nan)
                differences.append({
                    "split": "test", "arm": arm, "baseline": baseline, "metric": metric,
                    "n": len(paired), "n_dates_calendar": n_days, "n_dates_with_pairs": int((counts > 0).sum()),
                    "delta": paired.mean(), "ci_95_low": lo, "ci_95_high": hi,
                    "bootstrap_reps": N_BOOT, "finite_reps": len(deltas),
                })
    return pd.DataFrame(differences)


def prediction_diagnostics(out):
    """Explain the frozen forecasts from their saved rows and outcomes."""
    manifest = json.loads((out / "prediction_metrics.json").read_text(encoding="utf-8"))
    for name, expected in manifest["input_sha256"].items():
        path = ROOT / "demo" / "data" / name if name == "sector_map.csv" else out / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"The saved fit input hash differs for {name}.")
    if hashlib.sha256((out / "prediction_protocol.json").read_bytes()).hexdigest() != manifest["protocol_sha256"]:
        raise ValueError("The saved fitting protocol hash differs.")

    labels = pd.read_parquet(out / "labels.parquet").set_index("row_id").sort_index()
    predictions = pd.read_parquet(out / "predictions.parquet")
    probabilities = predictions.pivot(index="row_id", columns="arm", values="p_delta")
    pd.testing.assert_index_equal(probabilities.index, labels.index)
    if not np.logical_and(probabilities >= 0, probabilities <= 1).all().all():
        raise ValueError("Each saved arm needs one finite probability per label row.")
    fitted_metrics = pd.DataFrame(manifest["scores"]).set_index(["arm", "split"])
    edges = np.array([0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1])
    outcomes = labels["delta"].to_numpy()
    epsilon = np.finfo(float).eps
    nominal_levels = [0.01, 0.1, 0.5, 0.9, 0.99]
    summaries, calibration = [], []
    for arm, forecasts in probabilities.items():
        loss = (forecasts.to_numpy() - outcomes) ** 2
        clipped = forecasts.clip(epsilon, 1 - epsilon).to_numpy()
        logloss = np.where(outcomes == 1, -np.log(clipped), -np.log1p(-clipped))
        bucket = np.minimum(np.searchsorted(edges, forecasts, side="right") - 1, len(edges) - 2)
        for split in SPLITS:
            take = labels["split"].eq(split).to_numpy()
            p, y = forecasts.to_numpy()[take], outcomes[take]
            reference = fitted_metrics.loc[(arm, split)]
            np.testing.assert_allclose(
                [take.sum(), y.sum(), loss[take].mean(), logloss[take].mean()],
                reference[["n", "n_positives", "brier", "log_loss"]].to_numpy(float),
                atol=1e-12, rtol=0,
            )
            summaries.append({
                "arm": arm, "split": split, "n": len(p), "n_positive": int(y.sum()),
                "event_rate": float(y.mean()),
                "mean_probability": float(p.mean()), "std_probability": float(p.std()),
                **dict(zip(("p01", "p10", "p50", "p90", "p99"), np.quantile(p, nominal_levels))),
                "max_probability": float(p.max()),
                "fraction_probability_gt_0_1": float(np.mean(p > 0.1)),
                "fraction_probability_gt_0_5": float(np.mean(p > 0.5)),
            })
            for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
                select = take & (bucket == index)
                values = forecasts.to_numpy()[select]
                n = len(values)
                calibration.append({
                    "arm": arm, "split": split, "bin_lower": lower, "bin_upper": upper,
                    "n": n, "n_positive": int(outcomes[select].sum()),
                    "mean_probability": values.mean() if n else np.nan,
                    "event_rate": outcomes[select].mean() if n else np.nan,
                    "brier": loss[select].mean() if n else np.nan,
                    "log_loss": logloss[select].mean() if n else np.nan,
                    "min_probability": values.min() if n else np.nan,
                    "max_probability": values.max() if n else np.nan,
                })

    with np.load(out / "full_panel.npz") as panel:
        train_day = split_at(panel["calendar"]) == "train"
        news_observed = panel["dedup_total"][:, train_day].sum(axis=1) > 0
        seen = labels["ticker"].isin(panel["tickers"][news_observed])
    partitions = labels[["split"]].assign(
        calendar_quarter=labels["anchor_date"].dt.to_period("Q").astype(str),
        representative_family=labels["event_type"],
        train_news_ticker=np.where(seen, "seen", "unseen"),
    )
    rich = probabilities["rich"].to_numpy()
    rich_loss = (rich - outcomes) ** 2
    decomposition, slices = [], []
    with np.load(out / "prediction_features.npz") as features:
        np.testing.assert_array_equal(features["row_id"], labels.index.to_numpy())
        for arm in probabilities.columns:
            if not (arm.startswith("rich_graph_") or arm == "rich_same_type"):
                continue
            p = probabilities[arm].to_numpy()
            loss = (p - outcomes) ** 2
            difference = p - rich
            linear = 2 * (rich - outcomes) * difference
            squared = difference ** 2
            pair_loss = loss - rich_loss
            np.testing.assert_allclose(pair_loss, linear + squared, atol=1e-12, rtol=0)
            exposed = (features[arm] != 0).any(axis=1)
            arm_groups = partitions.assign(
                graph_channel=np.where(exposed, "exposed", "unexposed"),
                all_rows="all",
            )
            for partition in ("all_rows", "calendar_quarter", "representative_family",
                              "graph_channel", "train_news_ticker"):
                for (split, group), indexes in arm_groups.groupby(["split", partition]).indices.items():
                    y = outcomes[indexes]
                    delta = pair_loss[indexes]
                    linear_mean, squared_mean = linear[indexes].mean(), squared[indexes].mean()
                    positive_weighted = np.where(y == 1, delta, 0).mean()
                    negative_weighted = np.where(y == 0, delta, 0).mean()
                    np.testing.assert_allclose(
                        [linear_mean + squared_mean, positive_weighted + negative_weighted],
                        delta.mean(), atol=1e-12, rtol=0,
                    )
                    target = decomposition if partition == "all_rows" else slices
                    target.append({
                        "arm": arm, "baseline": "rich", "split": split,
                        "partition": partition, "group": group,
                        "n": len(y), "n_positive": int(y.sum()), "event_rate": y.mean(),
                        "mean_probability": p[indexes].mean(),
                        "rich_mean_probability": rich[indexes].mean(),
                        "brier": loss[indexes].mean(), "rich_brier": rich_loss[indexes].mean(),
                        "delta_brier": delta.mean(),
                        "linear_term": linear_mean, "squared_term": squared_mean,
                        "positive_brier_contribution": positive_weighted,
                        "negative_brier_contribution": negative_weighted,
                    })

    # Select the cases from labels before joining any model outputs.
    case_columns = ["ticker", "anchor_date", "event_code", "event_type", "delta", "T_on",
                    "T_off", "duration", "R", "v_peak", "right_censored"]
    cases = (
        labels[labels["split"].eq("test") & labels["delta"].eq(1)]
        .sort_values(["anchor_date", "event_type", "ticker", "row_id"])
        .drop_duplicates("event_type").head(3)[case_columns]
    )
    example_arms = ["global", "type_profile", "rich", "rich_graph_BH", "rich_graph_dense_exploratory"]
    for arm in example_arms:
        chosen = predictions.loc[predictions["arm"].eq(arm)].set_index("row_id")[PRED_COLUMNS]
        cases = cases.join(chosen.add_prefix(f"{arm}_"))

    pd.DataFrame(calibration).to_csv(out / "probability_calibration.csv", index=False)
    pd.DataFrame(slices).to_csv(out / "probability_error_slices.csv", index=False)
    cases.to_csv(out / "prediction_examples.csv")
    evidence = {
        "fit_source_sha256": manifest["source_sha256"],
        "postprocess_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "verified_fit_input_sha256": manifest["input_sha256"],
        "verified_fit_protocol_sha256": manifest["protocol_sha256"],
        "readout_input_sha256": {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in ("labels.parquet", "predictions.parquet", "prediction_features.npz",
                         "prediction_metrics.json")
        },
        "probability_bins": edges.tolist(),
        "bin_closure": "Lower edge included. Upper edge included only in the final bin.",
        "graph_channel": "Exposed when at least one appended channel for that arm is nonzero.",
        "training_news_ticker": "Seen if the ticker has any deduplicated headline anchored in 2018–2019.",
        "paired_brier": "Graph minus rich. Linear term 2 E[(p_rich-y)(p_graph-p_rich)]. Squared term E[(p_graph-p_rich)^2]. Class contributions divide by the full slice count.",
        "partitions": "The quarter, representative family, graph exposure and training-news ticker partitions each cover the full split. Rows from multiple partitions overlap.",
        "illustrations": "First positive 2021 example per family by anchor date, family, ticker and row ID. Take the first three distinct families in that same order.",
        "example_row_ids": cases.index.tolist(),
        "probability_summary": summaries,
        "paired_brier_decomposition": decomposition,
    }
    (out / "probability_diagnostics.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Readout complete: {len(summaries)} split/arm summaries and {len(slices)} paired slices.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--stage", choices=["protocol", "labels", "all"], default="all")
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    if args.diagnostics_only:
        prediction_diagnostics(args.output)
        return
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_protocol(out)
    if args.stage == "protocol":
        print(f"Frozen protocol: {out / 'prediction_protocol.json'}", flush=True)
        return

    started = perf_counter()
    paths = {name: out / name for name in ("full_panel.npz", "events.parquet", "prices.parquet")}
    paths["sector_map.csv"] = ROOT / "demo" / "data" / "sector_map.csv"
    with np.load(paths["full_panel.npz"]) as panel:
        calendar = pd.DatetimeIndex(panel["calendar"].astype("datetime64[ns]"))
        news_tickers = panel["tickers"]
        codes = panel["codes"]
        raw_news = panel["total"]
    events = pd.read_parquet(paths["events.parquet"], columns=[
        "ticker", "anchor_date", "ts_utc", "title", "canonical_id", "event_code", "event_type",
        "confidence", "scope", "is_strong",
    ])
    prices = pd.read_parquet(paths["prices.parquet"], columns=["ticker", "date", "adj_close", "volume"])
    price_tickers = sorted(prices["ticker"].unique())
    matched = pd.Index(news_tickers).get_indexer(price_tickers)
    if (matched < 0).any():
        raise ValueError("Price ticker missing from the graph panel.")
    sector_map = pd.read_csv(paths["sector_map.csv"]).set_index("ticker")["gics_sector"]
    sector_map.index = sector_map.index.str.upper()
    counts, day_events, news_audit = causal_news(events, calendar, news_tickers, codes)
    del events
    state = price_state(prices, calendar, price_tickers, sector_map)
    with threadpool_limits(limits=1):
        zcar, abnormal = return_paths(state[0], state[2], state[3])
    calibration = calibrate(zcar, raw_news[matched], calendar, price_tickers)
    rows, coverage = build_labels(day_events, zcar, abnormal, calibration, calendar)
    rows.to_parquet(out / "labels.parquet", index=False)
    calibration.to_csv(out / "label_calibration.csv", index=False)
    label_summary = {
        "n_news_tickers": len(news_tickers),
        "n_price_tickers": len(price_tickers),
        "news_only_tickers": sorted(set(news_tickers) - set(price_tickers)),
        "n_no_price_fill_missing_close_rows": len(calendar) * len(price_tickers) - len(prices),
        "news": news_audit,
        "coverage": coverage,
        "calibration_sources": calibration["calibration_source"].value_counts().to_dict(),
        "n_unmet_run_constraints": int((~calibration["calibration_run_constraint_met"]).sum()),
        "seconds": perf_counter() - started,
    }
    for key in SPLITS:
        examples = rows[rows["split"].eq(key)]
        label_summary["coverage"][key].update({
            "n_tickers": examples["ticker"].nunique(),
            "n_dates": examples["anchor_date"].nunique(),
            "first_anchor": str(examples["anchor_date"].min().date()),
            "last_anchor": str(examples["anchor_date"].max().date()),
            "last_maturity": str(examples["maturity_date"].max().date()),
            "typed_day_fraction": float(np.mean(counts[
                examples["news_stock_pos"], examples["date_pos"], :-1].any(axis=1))),
            "n_positive": int(examples["delta"].sum()),
            "n_censored": int(examples["right_censored"].sum()),
        })
    print(f"Labels complete: {len(rows)} matched stock-days.", flush=True)
    (out / "prediction_label_summary.json").write_text(
        json.dumps(label_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.stage == "labels":
        return
    del zcar, abnormal

    paths["train_graph.npz"] = out / "train_graph.npz"
    market, rich, history, current, market_names, rich_names = causal_features(state, counts, rows, codes)
    with np.load(paths["train_graph.npz"]) as graph:
        if graph["train_end"] > np.datetime64(SPLITS["train"][1]):
            raise ValueError("Graph fit extends beyond the training split.")
        channels, weights, n_bh = graph_features(history, current, graph, codes)
        graph_train_start, graph_train_end = str(graph["train_start"]), str(graph["train_end"])
    np.savez_compressed(
        out / "prediction_features.npz",
        row_id=rows["row_id"].to_numpy(), market=market,
        market_names=np.asarray(market_names), rich=rich, rich_names=np.asarray(rich_names),
        graph_channel_names=codes, lag_bin_history=history, current_typed_presence=current,
        **channels, **{f"{arm}_coefficients": coeff for arm, coeff in weights.items()},
    )

    results = {
        "global": baseline_predictions(rows),
        "type_profile": baseline_predictions(rows, "event_code"),
        "family_profile": baseline_predictions(rows, "event_type"),
    }
    diagnostics = {}
    with threadpool_limits(limits=1):
        results["market_ticker"], diagnostics["market_ticker"] = fit_heads(market, rows)
        results["rich"], diagnostics["rich"] = fit_heads(rich, rows)
        for arm, extra in channels.items():
            results[arm], diagnostics[arm] = fit_heads(np.column_stack([rich, extra]), rows)
            print(f"Fit complete: {arm}", flush=True)

    all_metrics, row_predictions = [], []
    for arm, estimates in results.items():
        prediction = pd.DataFrame(estimates, columns=PRED_COLUMNS)
        prediction.insert(0, "arm", arm)
        prediction.insert(0, "row_id", rows["row_id"])
        row_predictions.append(prediction)
        for key in SPLITS:
            mask = rows["split"].eq(key)
            all_metrics.append({"arm": arm, "split": key, **score_predictions(rows[mask], estimates[mask])})
    pd.concat(row_predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(all_metrics).to_csv(out / "prediction_metrics.csv", index=False)
    paired_intervals(rows, results).to_csv(out / "prediction_uncertainty.csv", index=False)
    evidence = {
        "prediction_label_summary": label_summary,
        "n_graph_BH_edges": n_bh,
        "validated_graph_status": "evaluated" if n_bh else "unresolved_empty_BH_mask",
        "graph_train_start": graph_train_start,
        "graph_train_end": graph_train_end,
        "fits": diagnostics,
        "scores": all_metrics,
        "input_sha256": {
            name: hashlib.sha256(file.read_bytes()).hexdigest() for name, file in paths.items()
        },
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((out / "prediction_protocol.json").read_bytes()).hexdigest(),
        "seconds": perf_counter() - started,
    }
    (out / "prediction_metrics.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Prediction comparison complete in {evidence['seconds']:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
