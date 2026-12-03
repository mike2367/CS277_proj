"""First-open chronology and train-only inclusive interval labels."""
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from demo.src.baseline.graph_prediction_experiment import run_lengths
from ..config import CONFIG

NY = ZoneInfo("America/New_York")
HORIZON, ALPHA, GAP = 10, .05, 3


def peak_bins(values, train):
    edges = np.unique(np.quantile(values[train], np.linspace(0, 1, CONFIG["intensity_bins"] + 1)[1:-1]))
    bins = np.searchsorted(edges, values, side="right")
    support = np.array([np.median(values[train & (bins == b)]) if np.any(train & (bins == b))
                        else np.median(values[train]) for b in range(len(edges) + 1)])
    return bins, support


def classify_split(dates):
    years = pd.DatetimeIndex(dates).year
    return np.select([np.isin(years,[2018,2019]),years==2020,years==2021,years==2023],
                     ["train","validation","reused","external"],default="history")


def first_open_after(timestamps, calendar):
    """Map each recorded UTC timestamp to the first scheduled NY 09:30 strictly after it."""
    opens = pd.DatetimeIndex(calendar).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)
    recorded = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    return opens.searchsorted(recorded, side="right")


def same_split_mature(anchor, calendar, horizon):
    split = classify_split(calendar)
    maturity = np.asarray(anchor) + horizon
    valid = maturity < len(calendar)
    output = np.zeros(len(anchor), dtype=bool)
    output[valid] = (split[np.asarray(anchor)[valid]] == split[maturity[valid]]) & (split[np.asarray(anchor)[valid]] != "history")
    return output


def calibrate_inclusive(zcar, raw_news, calendar, tickers):
    """Train-only per-stock inclusive-horizon theta and run-length calibration."""
    split = classify_split(calendar)
    mature = np.zeros(len(calendar), bool)
    mature[:-(HORIZON - 1)] = split[:-(HORIZON - 1)] == split[HORIZON - 1:]
    train = mature & (split == "train")
    train_news = (raw_news > 0) & (split == "train")
    padded = np.pad(train_news, ((0, 0), (GAP, GAP)))
    clean = ~sliding_window_view(padded, 2 * GAP + 1, axis=1).any(axis=-1)
    finite = np.isfinite(zcar).all(axis=-1)
    records = []
    for index, ticker in enumerate(tickers):
        all_train = finite[index] & train; clean_train = all_train & clean[index]
        chosen = clean_train if clean_train.sum() >= 60 else all_train
        paths = zcar[index, chosen]
        if not len(paths):
            raise ValueError("No inclusive training calibration windows for " + str(ticker))
        theta = float(np.quantile(np.abs(paths).max(axis=-1), 1 - ALPHA))
        lengths = run_lengths(paths, theta)
        expected = np.array([(lengths >= ell).sum(axis=-1).mean() for ell in range(1, HORIZON + 1)])
        met = np.flatnonzero(expected <= ALPHA); ell = int(met[0] + 1) if len(met) else HORIZON
        records.append({"ticker": ticker, "theta": theta, "ell": ell, "source": "clean_training" if chosen is clean_train else "all_mature_training", "n": int(chosen.sum()), "expected_runs": float(expected[ell - 1])})
    return pd.DataFrame(records)


def inclusive_labels(rows, zcar, abnormal, calibration, calendar):
    """Label aligned decision t from return_paths anchor t-1, hence close(t)..close(t+9)."""
    rows = rows.merge(calibration[["ticker", "theta", "ell"]], on="ticker", how="left", validate="many_to_one")
    positions, stock = rows.date_pos.to_numpy(), rows.stock_pos.to_numpy()
    scores, ar = zcar[stock, positions - 1], abnormal[stock, positions - 1]
    finite = np.isfinite(scores).all(axis=1)
    rows = rows.loc[finite].copy().reset_index(drop=True); scores, ar = scores[finite], ar[finite]
    possible = run_lengths(scores, rows.theta.to_numpy()[:, None]); qualifying = possible >= rows.ell.to_numpy()[:, None]
    hit = qualifying.any(1); onset = qualifying.argmax(1); duration = possible[np.arange(len(rows)), onset]; offset = onset + duration - 1
    inside = (np.arange(HORIZON) >= onset[:, None]) & (np.arange(HORIZON) <= offset[:, None])
    rows.insert(0, "alignment_row_id", np.arange(len(rows)))
    rows["delta"] = hit.astype(np.int8); rows["T_on"] = np.where(hit, onset + 1, np.nan); rows["duration"] = np.where(hit, duration, np.nan); rows["T_off"] = np.where(hit, offset + 1, np.nan); rows["v_peak"] = np.where(hit, np.max(np.where(inside, np.abs(scores), 0), axis=1), np.nan); rows["R"] = np.where(hit, np.where(np.sum(np.where(inside, ar, 0), axis=1) >= 0, 1, -1), 0); rows["right_censored"] = hit & (offset + 1 == HORIZON)
    return rows
