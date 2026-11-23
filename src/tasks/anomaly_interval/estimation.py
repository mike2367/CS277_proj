"""Phase 2.1: normal-return model — rolling 120-day Huber estimation with
market + sector (ex-self) + state controls, Patell-standardised SAR panel.

Proposal §2.1: r_hat = alpha + beta_m*r_mkt + beta_q*r_sec + gamma'z_t,
Huber-robust. z_t = weekday dummies + volatility state + turnover state.
Patell forecast variance s^2(1+h) with full multivariate leverage h
(the intercept-inclusive form of the classic 1/M + market-leverage term).
Boehmer et al. (1991) event-induced variance correction: cross-sectional
per-date scale factor c_d normalised by its own estimation-window mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Cfg, load
from . import data_io

HUBER_C, HUBER_ITERS, RIDGE = 1.345, 6, 1e-8


def build_state(ret: pd.DataFrame, prices: pd.DataFrame, cfg: Cfg):
    """z_t panels: weekday dummies (T×4), market vol state (T,),
    per-stock turnover state (T×N) from rolling 20d log-volume z-score."""
    cal = ret.index
    dow = pd.get_dummies(cal.dayofweek).iloc[:, 1:5].to_numpy(float)      # Mon dropped
    mkt = data_io.load_factors(cfg)["market_ew"]
    vol_state = mkt.rolling(20).std().to_numpy()
    vol = prices.pivot(index="date", columns="ticker", values="volume").sort_index()
    vol = vol.reindex(index=cal, columns=ret.columns)
    lv = np.log(vol.replace(0, np.nan))
    turnover = ((lv - lv.rolling(20).mean()) / lv.rolling(20).std()).to_numpy()
    return dow, vol_state, turnover


def huber_fit(X: np.ndarray, y: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(HUBER_ITERS):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        w = np.minimum(1.0, HUBER_C * s / np.abs(r))
        XtW = X.T * w
        beta = np.linalg.solve(XtW @ X + RIDGE * np.eye(X.shape[1]), XtW @ y)
    r = y - X @ beta
    mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
    # RMS of residuals winsorised at 3*MAD: robust to extreme event days yet
    # RMS-consistent, so SAR has unit variance under the null (MAD alone
    # under-scales heavy-tailed residuals -> SAR std ~1.35; plain RMS is
    # outlier-driven). E[min(Z,3)^2]=0.9994 so no consistency constant needed.
    s = float(np.sqrt(np.mean(np.minimum(np.abs(r), 3.0 * mad) ** 2))) + 1e-12
    return beta, s, np.linalg.inv(X.T @ X + RIDGE * np.eye(X.shape[1]))


def estimate_panels(cfg: Cfg | None = None):
    """Returns dict of T×N panels: sar (BMP-adjusted), sar_raw, ar, s2, h."""
    cfg = cfg or load()
    ret = data_io.load_returns(cfg)
    factors = data_io.load_factors(cfg)
    sector = data_io.load_sector_map(cfg)
    prices = pd.read_parquet(cfg.precomputed / "prices.parquet")
    cal = ret.index
    T, N = ret.shape
    est, gap = cfg.label.est_window, cfg.label.est_gap
    tickers = list(ret.columns)

    dow, vol_state, turnover = build_state(ret, prices, cfg)
    mkt = factors["market_ew"].to_numpy()
    R = ret.to_numpy()

    ar = np.full((T, N), np.nan)
    hlever = np.full((T, N), np.nan)
    s2 = np.full((T, N), np.nan)
    start = est + gap + 1                       # row 0 returns are NaN

    for j, tk in enumerate(tickers):
        sec_ex = data_io.sector_ex_self(ret, data_io.load_factors(cfg), tk, sector).to_numpy()
        for d in range(start, T):
            lo, hi = d - gap - est, d - gap
            y = R[lo:hi, j]
            X = np.column_stack([np.ones(est), mkt[lo:hi], sec_ex[lo:hi],
                                 dow[lo:hi], vol_state[lo:hi], turnover[lo:hi, j]])
            ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
            if ok.sum() < est * 0.9 or np.isnan(R[d, j]):
                continue
            beta, s, XtX_inv = huber_fit(X[ok], y[ok])
            x_d = np.concatenate([[1.0, mkt[d], sec_ex[d]], dow[d],
                                  [vol_state[d], turnover[d, j]]])
            ar[d, j] = R[d, j] - x_d @ beta
            hlever[d, j] = x_d @ XtX_inv @ x_d
            s2[d, j] = s * s

    sar_raw = ar / np.sqrt(s2 * (1.0 + hlever))
    sar_raw = pd.DataFrame(sar_raw, index=cal, columns=tickers)

    # Boehmer event-induced variance correction: cross-sectional scale
    cs = np.sqrt((sar_raw ** 2).mean(axis=1))
    c_norm = cs / cs.rolling(cfg.label.est_window, min_periods=60).mean()
    sar = sar_raw.div(c_norm.replace(0, np.nan), axis=0)

    return {
        "sar": pd.DataFrame(sar, index=cal, columns=tickers),
        "sar_raw": sar_raw,
        "ar": pd.DataFrame(ar, index=cal, columns=tickers),
        "s2": pd.DataFrame(s2, index=cal, columns=tickers),
        "h": pd.DataFrame(hlever, index=cal, columns=tickers),
        "est_start": start,
    }


def zcar_from_sar(sar: pd.DataFrame) -> np.ndarray:
    """Cumulative-sum panel for O(1) ZCAR queries: ZCAR(t0,k) =
    (CUM[t0+k] - CUM[t0]) / sqrt(k). Row 0 = 0."""
    return np.vstack([np.zeros((1, sar.shape[1])),
                      sar.fillna(0).to_numpy().cumsum(axis=0)])
