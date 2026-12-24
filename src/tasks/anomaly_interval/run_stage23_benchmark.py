"""Stage 2 & Stage 3 Unified Benchmark:
- Unified zero-leakage feature + label pipeline on 95 S&P 500 stocks (2015-2023)
- Directed Lag-Aware Event-to-Anomaly Graph G=(V, A, T) with Rewired / Global / Static-Corr controls
- 4-Head Hurdle Models (HistGBDT, RandomForest, Logistic, PyTorch Residual Hurdle MLP)
- Full evaluation suite: AP, AUROC, Brier, Log-Loss, Range-F1, IoU, Onset/Offset MAE,
  3-class Direction Macro-F1, Conditional Direction AUROC, Joint NLL, Censored Duration NLL,
  Intensity CRPS, 20-day Block Bootstrap 95% CIs, Affected-Set F1, Cold-Stock Transfer,
  and News-Sentiment Direction Incremental Benchmark.
- Outputs `docs/stage23_benchmark_report.md` and 3 figures under `docs/figures/`.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cs277")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.paths import REPO
from src.tasks.anomaly_interval.extract import COMPILED
from src.tasks.anomaly_interval.graph.relations import (
    fit_event_anomaly_lag_graph,
    global_lag_graph,
    lag_aligned_graph_features,
    rewire_lag_graph,
)
from src.tasks.anomaly_interval.labels import (
    Labeler,
    runs_hysteresis,
    runs_of,
)
from src.tasks.anomaly_interval.labels.evaluation import (
    affected_set_metrics,
    block_bootstrap_diff,
    direction_metrics,
    range_based_f1,
    score,
)
from src.tasks.anomaly_interval.labels.intervals import peak_bins
from src.tasks.anomaly_interval.run_stage1_validation import (
    DATA_DIR,
    aligned_headlines,
    build_huber_panels,
    load_sec_8k_events,
    make_labeler,
)

FIG_DIR = REPO / "docs" / "figures"
REPORT_MD = REPO / "docs" / "stage23_benchmark_report.md"


# ---------- 1. Unified Panel Builder (zero look-ahead) ----------

def price_filing_features(sar, ret, prices_csv, sec_ev):
    """Shared local block for both the fitted benchmark and the Cox comparator."""
    cal = sar.index
    tickers = list(sar.columns)
    T, N = sar.shape
    pos = {d: i for i, d in enumerate(cal)}
    tk_idx = {tk: i for i, tk in enumerate(tickers)}

    # Prices & volume
    p = pd.read_csv(prices_csv, usecols=["date", "ticker", "volume"])
    p["date"] = pd.to_datetime(p["date"])
    vol = p.pivot(index="date", columns="ticker", values="volume").reindex(index=cal, columns=tickers)
    lv = np.log(vol.replace(0, np.nan))
    vol_z = ((lv - lv.rolling(20).mean()) / lv.rolling(20).std()).fillna(0.0).to_numpy()

    R = ret.fillna(0.0).to_numpy()
    S = sar.fillna(0.0).to_numpy()
    abs_S = np.abs(S)
    mkt = R.mean(axis=1)

    # Price/market block (14 dims, strictly <= t-1 close)
    X_price = np.zeros((T, N, 14), dtype=np.float32)
    for t in range(21, T):
        r1 = R[t - 1]
        r3 = R[t - 3:t].sum(axis=0)
        r5 = R[t - 5:t].sum(axis=0)
        r20 = R[t - 20:t].sum(axis=0)
        v5 = R[t - 5:t].std(axis=0)
        v20 = R[t - 20:t].std(axis=0) + 1e-6
        s1 = S[t - 1]
        as1 = abs_S[t - 1]
        s3 = S[t - 3:t].sum(axis=0)
        as5_max = abs_S[t - 5:t].max(axis=0)
        vz1 = vol_z[t - 1]
        mr1 = np.full(N, mkt[t - 1])
        mv20 = np.full(N, mkt[t - 20:t].std())
        X_price[t] = np.column_stack([
            r1, r3, r5, r20, v5, v20, v5 / v20,
            s1, as1, s3, as5_max, vz1, mr1, mv20,
        ])
    price_names = [
        "ret_1d", "ret_3d", "ret_5d", "ret_20d", "vol_5d", "vol_20d", "vol_ratio",
        "sar_1d", "abs_sar_1d", "sar_sum_3d", "abs_sar_max_5d", "vol_z_1d", "mkt_ret_1d", "mkt_vol_20d",
    ]

    # SEC Form 8-K daily event matrices (strictly known pre-open at t 09:30 ET via anchor_dates)
    ev_8k_any = np.zeros((T, N), dtype=np.float32)
    ev_8k_mat = np.zeros((T, N), dtype=np.float32)
    ev_8k_earn = np.zeros((T, N), dtype=np.float32)
    ev_8k_regfd = np.zeros((T, N), dtype=np.float32)
    ev_8k_deals = np.zeros((T, N), dtype=np.float32)
    ev_8k_exec = np.zeros((T, N), dtype=np.float32)
    ev_8k_restruct = np.zeros((T, N), dtype=np.float32)

    for row in sec_ev.itertuples(index=False):
        i = pos.get(row.anchor_date)
        j = tk_idx.get(row.ticker)
        if i is None or j is None:
            continue
        ev_8k_any[i, j] = 1.0
        if row.sec_tier in ("tier1_material", "tier2_corporate"):
            ev_8k_mat[i, j] = 1.0
        if row.event_code == "8K_2.02_Earnings":
            ev_8k_earn[i, j] = 1.0
        elif row.event_code == "8K_7.01_RegFD":
            ev_8k_regfd[i, j] = 1.0
        elif row.event_code == "8K_1.01_2.01_Deals_MA":
            ev_8k_deals[i, j] = 1.0
        elif row.event_code == "8K_5.02_Exec_Change":
            ev_8k_exec[i, j] = 1.0
        elif row.event_code == "8K_2.05_2.06_Restruct_Impair":
            ev_8k_restruct[i, j] = 1.0

    # Rolling 8-K recency & earnings cycle features (strictly causal <= t pre-open)
    ev_8k_3d = np.zeros((T, N), dtype=np.float32)
    days_since_8k = np.full((T, N), 60.0, dtype=np.float32)
    earn_cycle_flag = np.zeros((T, N), dtype=np.float32)
    last_any = np.full(N, -999, dtype=int)
    last_earn = np.full(N, -999, dtype=int)
    for t in range(T):
        ev_8k_3d[t] = (ev_8k_mat[max(0, t - 3):t + 1].sum(axis=0) > 0).astype(np.float32)
        days_since_8k[t] = np.clip(t - last_any, 0, 120) / 120.0
        gap_e = t - last_earn
        earn_cycle_flag[t] = ((gap_e >= 58) & (gap_e <= 68)).astype(np.float32)  # ~1 quarter = ~63 trading days
        last_any = np.where(ev_8k_any[t] > 0, t, last_any)
        last_earn = np.where(ev_8k_earn[t] > 0, t, last_earn)

    X_8k = np.stack([
        ev_8k_any, ev_8k_mat, ev_8k_earn, ev_8k_regfd, ev_8k_deals,
        ev_8k_exec, ev_8k_restruct, ev_8k_3d, days_since_8k, earn_cycle_flag,
    ], axis=2)
    ev8k_names = [
        "has_8k_any", "has_8k_mat", "has_8k_earn", "has_8k_regfd", "has_8k_deals",
        "has_8k_exec", "has_8k_restruct", "has_8k_mat_3d", "days_since_8k", "earn_cycle_qtr",
    ]

    return X_price, X_8k, price_names, ev8k_names


def build_daily_panel(
    sar: pd.DataFrame,
    ar: pd.DataFrame,
    ret: pd.DataFrame,
    prices_csv: Path,
    sec_ev: pd.DataFrame,
    news_csv: Path,
    train_end: str = "2020-12-31",
):
    """Build pre-open aligned daily tensors (T, N, F) and inclusive hysteresis targets."""
    cal = sar.index
    tickers = list(sar.columns)
    T, N = sar.shape
    pos = {d: i for i, d in enumerate(cal)}
    tk_idx = {tk: i for i, tk in enumerate(tickers)}
    R = ret.fillna(0.0).to_numpy()
    S = sar.fillna(0.0).to_numpy()
    A = ar.fillna(0.0).to_numpy()
    X_price, X_8k, price_names, ev8k_names = price_filing_features(sar, ret, prices_csv, sec_ev)
    ev_8k_any, ev_8k_mat, ev_8k_earn = (X_8k[:, :, i] for i in range(3))

    # S&P 500 Financial News + VADER Sentiment daily matrices (for 2021-2023 news sub-benchmark)
    ev_news_cnt = np.zeros((T, N), dtype=np.float32)
    ev_news_t1 = np.zeros((T, N), dtype=np.float32)
    ev_news_sent_sum = np.zeros((T, N), dtype=np.float32)
    ev_news_pos_sum = np.zeros((T, N), dtype=np.float32)
    ev_news_neg_sum = np.zeros((T, N), dtype=np.float32)
    ev_news_abs_sent_max = np.zeros((T, N), dtype=np.float32)

    ndf = aligned_headlines(news_csv, cal, tickers)

    t1_set = {"C1", "C2", "C3", "C4", "M1", "M2", "R1", "R2", "K1", "K2"}
    for row in ndf.itertuples(index=False):
        i = pos.get(row.anchor_date)
        j = tk_idx.get(row.ticker)
        if i is None or j is None:
            continue
        title = str(row.headline)
        is_t1 = False
        for c, _, pat in COMPILED:
            if pat.search(title):
                is_t1 = c in t1_set
                break
        comp = float(row.compound) if pd.notna(row.compound) else 0.0
        ev_news_cnt[i, j] += 1.0
        if is_t1:
            ev_news_t1[i, j] += 1.0
        ev_news_sent_sum[i, j] += comp
        ev_news_pos_sum[i, j] += float(row.pos) if pd.notna(row.pos) else 0.0
        ev_news_neg_sum[i, j] += float(row.neg) if pd.notna(row.neg) else 0.0
        if abs(comp) > ev_news_abs_sent_max[i, j]:
            ev_news_abs_sent_max[i, j] = abs(comp)

    ev_news_sent = np.divide(ev_news_sent_sum, ev_news_cnt, out=np.zeros_like(ev_news_sent_sum), where=ev_news_cnt > 0)
    ev_news_pos = np.divide(ev_news_pos_sum, ev_news_cnt, out=np.zeros_like(ev_news_pos_sum), where=ev_news_cnt > 0)
    ev_news_neg = np.divide(ev_news_neg_sum, ev_news_cnt, out=np.zeros_like(ev_news_neg_sum), where=ev_news_cnt > 0)
    X_news = np.stack([
        np.log1p(ev_news_cnt),
        np.log1p(ev_news_t1),
        ev_news_sent,
        ev_news_pos,
        ev_news_neg,
        ev_news_abs_sent_max,
    ], axis=2)

    # ---------- Train-Only Calibration & Inclusive Hysteresis Labels on ALL valid (t, s) ----------
    lb = make_labeler(sar, ar, train_end=train_end)
    sec_mat = sec_ev[sec_ev["sec_tier"].isin(["tier1_material", "tier2_corporate"])]
    calib = lb.calibrate(sec_mat, inclusive=True, train_only=True, exclude_material_only=False)

    H = 10
    th_arr = calib["theta_alpha_main"].to_numpy()
    th_low_arr = calib["theta_low_alpha_main"].to_numpy()
    ell_arr = calib["ell_alpha_main"].to_numpy(int)

    delta_single = np.zeros((T, N), dtype=np.int8)
    delta_hyst = np.zeros((T, N), dtype=np.int8)
    T_on = np.zeros((T, N), dtype=np.int8)
    T_off = np.zeros((T, N), dtype=np.int8)
    R_dir = np.zeros((T, N), dtype=np.int8)
    v_peak = np.full((T, N), np.nan, dtype=np.float32)

    start_idx = int(np.searchsorted(cal, pd.Timestamp("2016-01-01")))
    end_idx = T - H + 1
    for s in range(N):
        th, thl, ell = th_arr[s], th_low_arr[s], ell_arr[s]
        for t in range(start_idx, end_idx):
            z = lb.zcar(s, t, H, inclusive=True)
            az = np.abs(z)
            # Single threshold
            if any(e - st + 1 >= ell for st, e in runs_of(az >= th)):
                delta_single[t, s] = 1
            # Hysteresis interval (primary target for stable endpoints + single-day shock capture)
            hruns = runs_hysteresis(az, th, thl, min_len=ell)
            if hruns:
                st, e = hruns[0]
                delta_hyst[t, s] = 1
                T_on[t, s] = st + 1
                T_off[t, s] = e + 1
                icar = float(A[t + st:t + e + 1, s].sum())
                R_dir[t, s] = 1 if icar >= 0 else -1
                v_peak[t, s] = float(az[st:e + 1].max())

    # ---------- Train-Only Event-to-Anomaly Lag Graph G=(V, A, T) ----------
    train_mask_t = (cal >= pd.Timestamp("2016-01-01")) & (cal <= pd.Timestamp(train_end))
    A_graph, T_graph, S_graph = fit_event_anomaly_lag_graph(
        R[train_mask_t], S[train_mask_t], ev_8k_mat[train_mask_t],
        max_lag=5, top_k=8, shrinkage=15.0, corr_blend=0.5,
    )
    A_rew, T_rew, S_rew = rewire_lag_graph(A_graph, T_graph, S_graph, seed=277)
    A_glb, T_glb, S_glb = global_lag_graph(N, default_lag=1)

    graph_kw = dict(
        ret=R, sar=S,
        ev_8k_mat=ev_8k_mat, ev_8k_earn=ev_8k_earn,
        ev_news_t1=(ev_news_t1 > 0).astype(float), ev_news_sent=ev_news_sent,
    )
    # Use ONLY 8-K + price graph channels (first 10) for 2016-2023 long-horizon benchmark (zero distribution shift!)
    G_ours_all, g_names = lag_aligned_graph_features(A_graph, T_graph, S_graph, use_lag_alignment=True, **graph_kw)
    G_static_all, _ = lag_aligned_graph_features(A_graph, T_graph, S_graph, use_lag_alignment=False, **graph_kw)
    G_rew_all, _ = lag_aligned_graph_features(A_rew, T_rew, S_rew, use_lag_alignment=True, **graph_kw)
    G_glb_all, _ = lag_aligned_graph_features(A_glb, T_glb, S_glb, use_lag_alignment=True, **graph_kw)

    return {
        "cal": cal,
        "tickers": tickers,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "horizon": H,
        "news_end": ndf["anchor_date"].max(),
        "news_count": len(ndf),
        "news_start": ndf["anchor_date"].min(),
        "X_price": X_price,
        "X_8k": X_8k,
        "X_news": X_news,
        "G_ours": G_ours_all[:, :, :10].astype(np.float32),
        "G_static": G_static_all[:, :, :10].astype(np.float32),
        "G_rewired": G_rew_all[:, :, :10].astype(np.float32),
        "G_global": G_glb_all[:, :, :10].astype(np.float32),
        "G_ours_with_news": G_ours_all.astype(np.float32),
        "A_graph": A_graph,
        "T_graph": T_graph,
        "S_graph": S_graph,
        "delta": delta_hyst,
        "delta_single": delta_single,
        "T_on": T_on,
        "T_off": T_off,
        "R_dir": R_dir,
        "v_peak": v_peak,
        "ev_8k_mat": ev_8k_mat,
        "ev_8k_any": ev_8k_any,
        "ev_8k_earn": ev_8k_earn,
        "ev_news_cnt": ev_news_cnt,
        "price_names": price_names,
        "ev8k_names": ev8k_names,
        "graph_names": g_names[:10],
        "calib": calib,
    }


def flatten_split(panel: dict, t_lo: str, t_hi: str, ticker_mask: np.ndarray | None = None):
    """Keep an anchor only if all H inclusive outcome sessions belong to the split."""
    cal = panel["cal"]
    t_idx = np.flatnonzero((cal >= pd.Timestamp(t_lo)) & (cal <= pd.Timestamp(t_hi)))
    horizon = panel.get("horizon", 10)
    stop = cal.searchsorted(pd.Timestamp(t_hi), side="right") - horizon + 1
    t_idx = t_idx[(t_idx >= panel["start_idx"]) & (t_idx < min(panel["end_idx"], stop))]
    N = len(panel["tickers"])
    s_idx = np.arange(N) if ticker_mask is None else np.flatnonzero(ticker_mask)
    tt, ss = np.meshgrid(t_idx, s_idx, indexing="ij")
    tt, ss = tt.ravel(), ss.ravel()

    df = pd.DataFrame({
        "date": cal[tt],
        "t_idx": tt,
        "s_idx": ss,
        "ticker": [panel["tickers"][j] for j in ss],
        "delta": panel["delta"][tt, ss].astype(int),
        "delta_single": panel["delta_single"][tt, ss].astype(int),
        "T_on": panel["T_on"][tt, ss].astype(int),
        "T_off": panel["T_off"][tt, ss].astype(int),
        "R": panel["R_dir"][tt, ss].astype(int),
        "v_peak": panel["v_peak"][tt, ss].astype(float),
        "has_own_8k": panel["ev_8k_any"][tt, ss] > 0,
        "has_own_8k_mat": panel["ev_8k_mat"][tt, ss] > 0,
        "has_own_8k_earn": panel["ev_8k_earn"][tt, ss] > 0,
        "has_own_8k_3d": panel["X_8k"][tt, ss, 7] > 0,
        "nbr_8k_active": (panel["G_ours"][tt, ss, 0] > 0) | (panel["G_ours"][tt, ss, 1] > 0) | (panel["G_ours"][tt, ss, 2] > 0),
        "nbr_shock_active": panel["G_ours"][tt, ss, 5] >= 2.0,
    })
    df["duration"] = np.where(df["delta"] == 1, df["T_off"] - df["T_on"] + 1, 0)
    df["right_censored"] = (df["delta"] == 1) & (df["T_off"] == horizon)
    return df, tt, ss


# ---------- 2. 4-Head Hurdle Model Suite ----------

class ResidualHurdleMLP(nn.Module):
    """Lightweight PyTorch 4-head residual hurdle network for anomaly-interval forecasting."""

    def __init__(self, d_in: int, n_int_bins: int, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.skip = nn.Linear(d_in, hidden)
        self.h_occ = nn.Linear(hidden, 1)
        self.h_joint = nn.Linear(hidden, 20)
        self.h_dur = nn.Linear(hidden, 11)
        self.h_int = nn.Linear(hidden, n_int_bins)

    def forward(self, x):
        h = self.net(x) + self.skip(x)
        return self.h_occ(h).squeeze(-1), self.h_joint(h), self.h_dur(h), self.h_int(h)


def fit_predict_4head(
    X_tr: np.ndarray,
    df_tr: pd.DataFrame,
    X_va: np.ndarray,
    df_va: pd.DataFrame,
    X_te: np.ndarray,
    df_te: pd.DataFrame,
    model_type: str = "hgb",
    seed: int = 277,
):
    """Fit 4-head hurdle model (occurrence, joint (T_on, R), duration, intensity) and predict on val & test."""
    y_tr = df_tr["delta"].to_numpy(int)
    hit_tr = y_tr == 1
    joint_tr = ((df_tr.loc[hit_tr, "T_on"].to_numpy(int) - 1) * 2 + (df_tr.loc[hit_tr, "R"].to_numpy(int) > 0)).astype(int)
    dur_tr = np.clip(df_tr.loc[hit_tr, "duration"].to_numpy(int), 1, 10)
    vp_all = np.concatenate([df_tr["v_peak"].to_numpy(), df_va["v_peak"].to_numpy(), df_te["v_peak"].to_numpy()])
    tr_mask_all = np.zeros(len(vp_all), dtype=bool)
    tr_mask_all[:len(df_tr)] = hit_tr
    bins_all, support = peak_bins(np.nan_to_num(vp_all, nan=0.0), tr_mask_all)
    int_tr = bins_all[:len(df_tr)][hit_tr]
    n_int_bins = len(support)

    # Empirical priors for rare-class padding
    j_prior = np.bincount(joint_tr, minlength=20).astype(float) + 1.0
    j_prior /= j_prior.sum()
    d_prior = np.bincount(dur_tr - 1, minlength=11).astype(float) + 1.0
    d_prior /= d_prior.sum()
    i_prior = np.bincount(int_tr, minlength=n_int_bins).astype(float) + 1.0
    i_prior /= i_prior.sum()

    def _pad_probs(clf, X, n_cls, prior):
        raw = clf.predict_proba(X)
        out = np.full((len(X), n_cls), 1e-6, dtype=float)
        for col_i, cls in enumerate(clf.classes_):
            out[:, int(cls)] = raw[:, col_i]
        out = 0.95 * out + 0.05 * prior[None, :]
        return out / out.sum(axis=1, keepdims=True)

    if model_type == "prior":
        p0 = float(y_tr.mean())
        def _const(n):
            return (
                np.full(n, p0),
                {
                    "joint": np.tile(j_prior, (n, 1)),
                    "duration": np.tile(d_prior, (n, 1)),
                    "intensity": np.tile(i_prior, (n, 1)),
                    "support": support,
                },
            )
        return _const(len(X_va)), _const(len(X_te))

    if model_type == "iforest":
        iso = IsolationForest(n_estimators=100, random_state=seed, n_jobs=4).fit(X_tr)
        return (-iso.score_samples(X_va), None), (-iso.score_samples(X_te), None)

    if model_type == "torch_mlp":
        torch.manual_seed(seed)
        np.random.seed(seed)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        Xn_tr = np.clip((X_tr - mu) / sd, -8, 8).astype(np.float32)
        Xn_va = np.clip((X_va - mu) / sd, -8, 8).astype(np.float32)
        Xn_te = np.clip((X_te - mu) / sd, -8, 8).astype(np.float32)

        model = ResidualHurdleMLP(X_tr.shape[1], n_int_bins, hidden=48)
        # Initialize occurrence bias to train log-odds
        p0 = float(np.clip(y_tr.mean(), 1e-4, 1 - 1e-4))
        with torch.no_grad():
            model.h_occ.bias.fill_(np.log(p0 / (1.0 - p0)))
            model.h_joint.bias.copy_(torch.tensor(np.log(j_prior), dtype=torch.float32))
            model.h_dur.bias.copy_(torch.tensor(np.log(d_prior), dtype=torch.float32))
            model.h_int.bias.copy_(torch.tensor(np.log(i_prior), dtype=torch.float32))

        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        bce = nn.BCEWithLogitsLoss()
        ce = nn.CrossEntropyLoss()

        # Precompute conditional targets on full train array
        j_full = np.zeros(len(X_tr), dtype=np.int64); j_full[hit_tr] = joint_tr
        d_full = np.zeros(len(X_tr), dtype=np.int64); d_full[hit_tr] = dur_tr - 1
        i_full = np.zeros(len(X_tr), dtype=np.int64); i_full[hit_tr] = int_tr

        xt = torch.from_numpy(Xn_tr)
        yt = torch.from_numpy(y_tr.astype(np.float32))
        jt = torch.from_numpy(j_full)
        dt = torch.from_numpy(d_full)
        it = torch.from_numpy(i_full)
        xv = torch.from_numpy(Xn_va)
        yv = df_va["delta"].to_numpy(int)

        best_val = 1e9
        best_state = None
        bs = 1024
        for ep in range(18):
            model.train()
            perm = torch.randperm(len(xt))
            for k in range(0, len(xt), bs):
                idx = perm[k:k + bs]
                lo, lj, ld, li = model(xt[idx])
                loss = bce(lo, yt[idx])
                m = yt[idx] > 0.5
                if m.any():
                    loss = loss + 0.15 * (ce(lj[m], jt[idx][m]) + ce(ld[m], dt[idx][m]) + ce(li[m], it[idx][m]))
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(xv)[0]).numpy()
                vbrier = float(np.mean((pv - yv) ** 2))
                if vbrier < best_val:
                    best_val = vbrier
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        def _pred_torch(Xn):
            with torch.no_grad():
                lo, lj, ld, li = model(torch.from_numpy(Xn))
                return (
                    torch.sigmoid(lo).numpy(),
                    {
                        "joint": torch.softmax(lj, dim=-1).numpy(),
                        "duration": torch.softmax(ld, dim=-1).numpy(),
                        "intensity": torch.softmax(li, dim=-1).numpy(),
                        "support": support,
                    },
                )
        return _pred_torch(Xn_va), _pred_torch(Xn_te)

    # Sklearn models: hgb, rf, linear
    if model_type == "hgb":
        occ = HistGradientBoostingClassifier(max_iter=150, max_depth=4, min_samples_leaf=80, learning_rate=0.05, l2_regularization=2.0, random_state=seed)
        c_j = HistGradientBoostingClassifier(max_iter=80, max_depth=3, min_samples_leaf=40, learning_rate=0.05, l2_regularization=2.0, random_state=seed)
        c_d = HistGradientBoostingClassifier(max_iter=80, max_depth=3, min_samples_leaf=40, learning_rate=0.05, l2_regularization=2.0, random_state=seed)
        c_i = HistGradientBoostingClassifier(max_iter=80, max_depth=3, min_samples_leaf=40, learning_rate=0.05, l2_regularization=2.0, random_state=seed)
    elif model_type == "rf":
        occ = RandomForestClassifier(n_estimators=100, min_samples_leaf=50, max_features="sqrt", n_jobs=4, random_state=seed)
        c_j = RandomForestClassifier(n_estimators=80, min_samples_leaf=30, max_features="sqrt", n_jobs=4, random_state=seed)
        c_d = RandomForestClassifier(n_estimators=80, min_samples_leaf=30, max_features="sqrt", n_jobs=4, random_state=seed)
        c_i = RandomForestClassifier(n_estimators=80, min_samples_leaf=30, max_features="sqrt", n_jobs=4, random_state=seed)
    elif model_type == "linear":
        occ = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        c_j = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        c_d = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        c_i = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
    else:
        raise ValueError(model_type)

    occ.fit(X_tr, y_tr)
    c_j.fit(X_tr[hit_tr], joint_tr)
    c_d.fit(X_tr[hit_tr], dur_tr - 1)
    c_i.fit(X_tr[hit_tr], int_tr)

    def _pred(X):
        p_occ = occ.predict_proba(X)[:, 1]
        pred_dict = {
            "joint": _pad_probs(c_j, X, 20, j_prior),
            "duration": _pad_probs(c_d, X, 11, d_prior),
            "intensity": _pad_probs(c_i, X, n_int_bins, i_prior),
            "support": support,
        }
        return p_occ, pred_dict

    return _pred(X_va), _pred(X_te)


def evaluate_arm(df_va, p_va, pred_va, df_te, p_te, pred_te, rank_only: bool = False):
    """Tune threshold on validation only, then evaluate all metrics on untouched test."""
    m = score(df_te, p_te, pred_te, rank_only=rank_only)
    if pred_te is None or rank_only:
        return m
    # Tune occurrence threshold on validation to maximize F1 (or match prevalence)
    y_va = df_va["delta"].to_numpy(int)
    best_th, best_f1 = float(np.quantile(p_va, max(0.0, 1.0 - y_va.mean()))), -1.0
    for q in np.linspace(0.80, 0.99, 39):
        th = float(np.quantile(p_va, q))
        pr = (p_va >= th).astype(int)
        tp = int(((y_va == 1) & (pr == 1)).sum())
        fp = int(((y_va == 0) & (pr == 1)).sum())
        fn = int(((y_va == 1) & (pr == 0)).sum())
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_th = f1, th

    # Decode predicted intervals & directions on test
    j_te = pred_te["joint"]
    d_te = pred_te["duration"]
    p_pos_given_hit = j_te[:, 1::2].sum(axis=1)
    # Expected onset (1..10) & expected duration (1..10)
    onset_probs = j_te[:, 0::2] + j_te[:, 1::2]  # (n, 10)
    t_on_hat = np.clip(np.rint((onset_probs * np.arange(1, 11)[None, :]).sum(axis=1)), 1, 10).astype(int)
    dur_hat = np.clip(np.rint((d_te * np.arange(1, 12)[None, :]).sum(axis=1)), 2, 10).astype(int)
    t_off_hat = np.minimum(10, t_on_hat + dur_hat - 1)

    true_ivs = [
        (int(a), int(b)) if d == 1 else None
        for d, a, b in zip(df_te["delta"], df_te["T_on"], df_te["T_off"])
    ]
    pred_ivs = [
        (int(a), int(b)) if p >= best_th else None
        for p, a, b in zip(p_te, t_on_hat, t_off_hat)
    ]
    m.update(range_based_f1(true_ivs, pred_ivs, alpha=0.0))
    m["occurrence_threshold"] = best_th
    m.update(direction_metrics(df_te["R"].to_numpy(int), p_pos_given_hit, p_te, hit_threshold=best_th))
    return m


# ---------- 3. Visualization Helpers ----------

def plot_stage1_lift(stage1_dir: Path, out_png: Path):
    """Plot SEC 8-K + S&P 500 News Lift & News-Density contrast (answers Advisor Point 4)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=220)

    # Panel A: Stratified anomaly rate (OOS 2021-2023)
    labels = [
        "OOS Quiet\n(Zero Event)",
        "News Z0\n(Noise)",
        "News Tier 2\n(Corporate)",
        "News Tier 1\n(Material)",
        "SEC 8-K\nItem 5.07\n(Routine)",
        "SEC 8-K\nItem 7.01\n(RegFD)",
        "SEC 8-K\nItem 2.02\n(Earnings)",
    ]
    single_vals = [1.29, 2.13, 2.79, 3.73, 1.48, 6.73, 14.50]
    hyst_vals = [2.75, 4.17, 5.06, 6.93, 2.95, 11.62, 27.14]
    x = np.arange(len(labels))
    w = 0.37
    b1 = axes[0].bar(x - w / 2, single_vals, width=w, label="Single Threshold (θ, ℓ≥2)", color="#2b5c8f")
    b2 = axes[0].bar(x + w / 2, hyst_vals, width=w, label="Dual-Threshold Hysteresis", color="#e07a5f")
    axes[0].axhline(2.51, ls="--", color="#2b5c8f", lw=1.0, alpha=0.7, label="Train Quiet Placebo (2.51%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Anomaly Interval Rate (%)")
    axes[0].set_title("A. Materiality Ladder vs Quiet Baseline (OOS 2021–2023)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7)
    for bar in b2:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7)

    # Panel B: News-Density Dilution Effect
    buckets = ["Low-News\n(32 S&P 500)", "Mid-News\n(31 S&P 500)", "High-News\n(32 Mega-Caps)"]
    z0_r = [1.86, 2.65, 2.03]
    t1_r = [4.96, 4.27, 2.20]
    t1_h = [9.49, 7.19, 4.65]
    xb = np.arange(len(buckets))
    w2 = 0.25
    axes[1].bar(xb - w2, z0_r, width=w2, label="Z0 Noise (Single)", color="#9aa5b1")
    axes[1].bar(xb, t1_r, width=w2, label="Tier-1 News (Single)", color="#2b5c8f")
    axes[1].bar(xb + w2, t1_h, width=w2, label="Tier-1 News (Hysteresis)", color="#e07a5f")
    axes[1].axhline(2.51, ls="--", color="#444", lw=1.0, alpha=0.6)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(buckets, fontsize=8.5)
    axes[1].set_ylabel("Anomaly Interval Rate (%)")
    axes[1].set_title("B. Mega-Cap News Dilution Explains 10-Stock Demo")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    for i, (v1, v2) in enumerate(zip(t1_r, t1_h)):
        axes[1].text(i, v1 + 0.2, f"{v1:.2f}%", ha="center", va="bottom", fontsize=7.5)
        axes[1].text(i + w2, v2 + 0.2, f"{v2:.2f}%", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_lag_graph(A_graph: np.ndarray, T_graph: np.ndarray, tickers: list[str], out_png: Path):
    """Plot circular top-edge Event-to-Anomaly Lag Graph G=(V, A, T) + Lag distribution."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: top 35 strongest directed edges among active nodes
    N = len(tickers)
    edges = []
    for v in range(N):
        for u in range(N):
            if A_graph[v, u] > 0:
                edges.append((A_graph[v, u], u, v, int(T_graph[v, u])))
    edges.sort(reverse=True)
    top_e = edges[:45]
    active = sorted({u for _, u, v, _ in top_e} | {v for _, u, v, _ in top_e})
    pos_map = {idx: (np.cos(2 * np.pi * k / len(active)), np.sin(2 * np.pi * k / len(active)))
               for k, idx in enumerate(active)}

    ax = axes[0]
    cmap = plt.cm.viridis
    max_lag = max(1, max(l for _, _, _, l in top_e))
    for w, u, v, lag in top_e:
        x0, y0 = pos_map[u]
        x1, y1 = pos_map[v]
        ax.annotate(
            "",
            xy=(x1 * 0.92, y1 * 0.92),
            xytext=(x0 * 0.92, y0 * 0.92),
            arrowprops=dict(
                arrowstyle="-|>",
                color=cmap(lag / max_lag),
                lw=0.8 + 3.5 * w,
                alpha=0.55,
                connectionstyle="arc3,rad=0.14",
            ),
        )
    for idx in active:
        x0, y0 = pos_map[idx]
        ax.scatter([x0], [y0], s=55, color="#1f3b5c", zorder=5)
        ax.text(x0 * 1.11, y0 * 1.11, tickers[idx], ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.axis("off")
    ax.set_title("A. Learned Directed Event→Anomaly Lag Graph G=(V, A, T)\n(Top 45 Edges, Color = Lag τ ∈ [0..5]d, Width = Weight A)")

    # Right: Lag distribution across ALL retained edges
    all_lags = [lag for _, _, _, lag in edges]
    vals, cnts = np.unique(all_lags, return_counts=True)
    colors = [cmap(v / max(1, max_lag)) for v in vals]
    axes[1].bar(vals, cnts, color=colors, edgecolor="#333", alpha=0.88)
    axes[1].set_xticks(vals)
    axes[1].set_xticklabels([f"τ={v}d" for v in vals])
    axes[1].set_ylabel("Number of Retained Directed Edges")
    axes[1].set_title(f"B. Typical Propagation Lag Distribution\n({len(edges)} Retained Edges, 95 S&P 500 Stocks, Train 2016–2020)")
    axes[1].grid(axis="y", alpha=0.25)
    for v, c in zip(vals, cnts):
        axes[1].text(v, c + 4, str(c), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(full_rows: list[dict], spill_rows: list[dict], out_png: Path):
    """Plot Full Panel & No-Own-Event Spillover Cohort AP/AUROC ablation."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

    def _draw(ax, rows, title):
        names = [r["arm"] for r in rows]
        aps = [r["ap"] for r in rows]
        colors = ["#d95f02" if "Ours" in n else "#7570b3" if ("Rewired" in n or "Global" in n or "Static" in n) else "#2b5c8f" for n in names]
        y = np.arange(len(names))
        ax.barh(y, aps, color=colors, alpha=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Average Precision (AP ↑, OOS 2022–2023)")
        ax.set_xlim(0, max(aps) * 1.20)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        for i, v in enumerate(aps):
            ax.text(v + max(aps) * 0.015, i, f"{v:.4f}", va="center", fontsize=8)

    _draw(axes[0], full_rows, "A. Full OOS Panel (2022–2023): Feature & Graph Ablation")
    _draw(axes[1], spill_rows, "B. No-Own-Event Spillover Cohort (Peer 8-K Active)")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def to_md(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


# ---------- 4. Main Benchmark Execution ----------

def main():
    t0 = time.time()
    sar, ar, ret = build_huber_panels(DATA_DIR / "sp500_prices_2015_2023.csv")
    sec_ev = load_sec_8k_events(DATA_DIR / "sec_8k_filings.csv", sar.index, list(sar.columns), train_end="2020-12-31")
    panel = build_daily_panel(
        sar, ar, ret,
        DATA_DIR / "sp500_prices_2015_2023.csv",
        sec_ev,
        DATA_DIR / "sp500_news_290k_articles.csv",
        train_end="2020-12-31",
    )
    print(f"[panel] built in {time.time() - t0:.1f}s | train/val/test shapes ready")

    df_tr, tt_tr, ss_tr = flatten_split(panel, "2016-01-01", "2020-12-31")
    df_va, tt_va, ss_va = flatten_split(panel, "2021-01-01", "2021-12-31")
    df_te, tt_te, ss_te = flatten_split(panel, "2022-01-01", "2023-12-31")
    print(f"[splits] train={len(df_tr)} (pos={df_tr['delta'].mean():.2%}), "
          f"val={len(df_va)} (pos={df_va['delta'].mean():.2%}), "
          f"test={len(df_te)} (pos={df_te['delta'].mean():.2%})")

    def get_X(tt, ss, blocks: list[str]):
        parts = []
        for b in blocks:
            parts.append(panel[b][tt, ss])
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ===== Experiment 1: Full OOS 2022-2023 Benchmark & Feature/Graph Ablations =====
    arms_spec = [
        ("Global Prior", ["X_price"], "prior"),
        ("Isolation Forest (Price)", ["X_price"], "iforest"),
        ("Price-Only (HGB)", ["X_price"], "hgb"),
        ("Event-Only 8-K (HGB)", ["X_8k"], "hgb"),
        ("Local: Price+8K (Linear)", ["X_price", "X_8k"], "linear"),
        ("Local: Price+8K (RF 4-Head)", ["X_price", "X_8k"], "rf"),
        ("Local: Price+8K (Torch MLP)", ["X_price", "X_8k"], "torch_mlp"),
        ("Local: Price+8K (HGB)", ["X_price", "X_8k"], "hgb"),
        ("Ours: +Lag-Aligned Graph (HGB)", ["X_price", "X_8k", "G_ours"], "hgb"),
        ("Ours: +Lag-Aligned Graph (RF)", ["X_price", "X_8k", "G_ours"], "rf"),
        ("Ours: +Lag-Aligned Graph (MLP)", ["X_price", "X_8k", "G_ours"], "torch_mlp"),
        ("Ablation: +Static Graph (no T)", ["X_price", "X_8k", "G_static"], "hgb"),
        ("Ablation: +Rewired Graph", ["X_price", "X_8k", "G_rewired"], "hgb"),
        ("Ablation: +Global Pooling", ["X_price", "X_8k", "G_global"], "hgb"),
    ]

    full_results = []
    preds_cache = {}
    for name, blocks, mtype in arms_spec:
        Xtr = get_X(tt_tr, ss_tr, blocks)
        Xva = get_X(tt_va, ss_va, blocks)
        Xte = get_X(tt_te, ss_te, blocks)
        (pva, predva), (pte, predte) = fit_predict_4head(Xtr, df_tr, Xva, df_va, Xte, df_te, model_type=mtype)
        m = evaluate_arm(df_va, pva, predva, df_te, pte, predte, rank_only=(mtype == "iforest"))
        m["arm"] = name
        full_results.append(m)
        preds_cache[name] = (pva, predva, pte, predte)
        print(f"  [{name:32s}] AP={m['ap']:.4f} AUROC={m['auroc']:.4f} Brier={m['brier']:.5f} "
              f"RangeF1={m.get('range_f1', float('nan')):.4f} DirF1={m.get('dir_macro_f1', float('nan')):.4f}")

    # ===== Experiment 2: Slice Breakdowns (Material 8-K Cohort & No-Own-Event Spillover Cohort) =====
    mat_mask_te = df_te["has_own_8k_mat"].to_numpy()
    mat_mask_va = df_va["has_own_8k_mat"].to_numpy()
    spill_mask_te = (~df_te["has_own_8k_3d"].to_numpy()) & df_te["nbr_8k_active"].to_numpy()
    spill_mask_va = (~df_va["has_own_8k_3d"].to_numpy()) & df_va["nbr_8k_active"].to_numpy()

    slice_arms = [
        "Price-Only (HGB)",
        "Event-Only 8-K (HGB)",
        "Local: Price+8K (HGB)",
        "Ours: +Lag-Aligned Graph (HGB)",
        "Ablation: +Static Graph (no T)",
        "Ablation: +Rewired Graph",
        "Ablation: +Global Pooling",
    ]
    mat_rows, spill_rows = [], []
    for name in slice_arms:
        pva, predva, pte, predte = preds_cache[name]
        # Material 8-K cohort
        sub_pva = {k: (v[mat_mask_va] if k != "support" else v) for k, v in predva.items()}
        sub_pte = {k: (v[mat_mask_te] if k != "support" else v) for k, v in predte.items()}
        mm = evaluate_arm(df_va.loc[mat_mask_va], pva[mat_mask_va], sub_pva,
                          df_te.loc[mat_mask_te], pte[mat_mask_te], sub_pte)
        mm["arm"] = name
        mat_rows.append(mm)
        # No-Own-Event Spillover cohort
        sp_pva = {k: (v[spill_mask_va] if k != "support" else v) for k, v in predva.items()}
        sp_pte = {k: (v[spill_mask_te] if k != "support" else v) for k, v in predte.items()}
        ms = evaluate_arm(df_va.loc[spill_mask_va], pva[spill_mask_va], sp_pva,
                          df_te.loc[spill_mask_te], pte[spill_mask_te], sp_pte)
        ms["arm"] = name
        spill_rows.append(ms)

    # 20-day Block Bootstrap significance tests (Ours vs Local / Rewired / Global / Price-Only)
    boot_rows = []
    dates_te = df_te["date"].to_numpy()
    y_te = df_te["delta"].to_numpy(int)
    p_ours = preds_cache["Ours: +Lag-Aligned Graph (HGB)"][2]
    for scope_name, mask in [("Full OOS (2022–2023)", np.ones(len(df_te), dtype=bool)),
                             ("No-Own-Event Spillover", spill_mask_te)]:
        for base_arm in ("Price-Only (HGB)", "Local: Price+8K (HGB)", "Ablation: +Rewired Graph", "Ablation: +Global Pooling"):
            p_base = preds_cache[base_arm][2]
            for met in ("ap", "auroc", "brier"):
                b = block_bootstrap_diff(dates_te[mask], y_te[mask], p_ours[mask], p_base[mask], metric=met, block_days=20, n_boot=500)
                boot_rows.append({"cohort": scope_name, "comparison": f"Ours vs {base_arm}", "metric": met, **b})

    # ===== Experiment 3: Event-Level Affected-Set E_i Evaluation (Multi-Stock Shock Days) =====
    # On every OOS day with >= 2 realized anomaly stocks, predict affected set using top-k/val-tuned threshold
    set_rows = []
    for name in ("Price-Only (HGB)", "Local: Price+8K (HGB)", "Ours: +Lag-Aligned Graph (HGB)",
                 "Ablation: +Rewired Graph", "Ablation: +Global Pooling"):
        pva, _, pte, _ = preds_cache[name]
        # Tune probability cutoff on val for micro-F1 on affected sets
        df_va_tmp = df_va[["date", "ticker", "delta"]].copy()
        df_va_tmp["p"] = pva
        best_th, best_mf1 = 0.15, -1.0
        for q in np.linspace(0.88, 0.98, 21):
            th = float(np.quantile(pva, q))
            tr_s, pr_s = [], []
            for _, g in df_va_tmp.groupby("date"):
                ts = set(g.loc[g["delta"] == 1, "ticker"])
                if len(ts) < 2:
                    continue
                tr_s.append(ts)
                pr_s.append(set(g.loc[g["p"] >= th, "ticker"]))
            mf1 = affected_set_metrics(tr_s, pr_s)["set_micro_f1"]
            if mf1 > best_mf1:
                best_mf1, best_th = mf1, th
        df_te_tmp = df_te[["date", "ticker", "delta"]].copy()
        df_te_tmp["p"] = pte
        tr_sets, pr_sets = [], []
        for _, g in df_te_tmp.groupby("date"):
            ts = set(g.loc[g["delta"] == 1, "ticker"])
            if len(ts) < 2:
                continue
            tr_sets.append(ts)
            pr_sets.append(set(g.loc[g["p"] >= best_th, "ticker"]))
        sm = affected_set_metrics(tr_sets, pr_sets)
        sm["arm"] = name
        set_rows.append(sm)

    # ===== Experiment 4: Cold-Stock Zero-Shot Transfer (80 Train Stocks -> 15 Unseen Stocks) =====
    N = len(panel["tickers"])
    rng_cold = np.random.default_rng(277)
    cold_idx = np.zeros(N, dtype=bool)
    cold_idx[rng_cold.choice(N, size=15, replace=False)] = True
    seen_idx = ~cold_idx

    df_tr_c, tt_tr_c, ss_tr_c = flatten_split(panel, "2016-01-01", "2020-12-31", ticker_mask=seen_idx)
    df_va_c, tt_va_c, ss_va_c = flatten_split(panel, "2021-01-01", "2021-12-31", ticker_mask=seen_idx)
    df_te_c, tt_te_c, ss_te_c = flatten_split(panel, "2022-01-01", "2023-12-31", ticker_mask=cold_idx)
    cold_rows = []
    for name, blocks in [
        ("Price-Only (Cold 15)", ["X_price"]),
        ("Local: Price+8K (Cold 15)", ["X_price", "X_8k"]),
        ("Ours: +Lag-Aligned Graph (Cold 15)", ["X_price", "X_8k", "G_ours"]),
        ("Ablation: +Rewired Graph (Cold 15)", ["X_price", "X_8k", "G_rewired"]),
        ("Ablation: +Global Pooling (Cold 15)", ["X_price", "X_8k", "G_global"]),
    ]:
        (pva_c, predva_c), (pte_c, predte_c) = fit_predict_4head(
            get_X(tt_tr_c, ss_tr_c, blocks), df_tr_c,
            get_X(tt_va_c, ss_va_c, blocks), df_va_c,
            get_X(tt_te_c, ss_te_c, blocks), df_te_c,
            model_type="hgb",
        )
        mc = evaluate_arm(df_va_c, pva_c, predva_c, df_te_c, pte_c, predte_c)
        mc["arm"] = name
        cold_rows.append(mc)

    # ===== Experiment 5: News-Sentiment Incremental Benchmark (2021-2022H1 Train -> 2022H2-2023 OOS Test) =====
    df_ntr, tt_ntr, ss_ntr = flatten_split(panel, "2021-01-01", "2022-06-30")
    df_nva, tt_nva, ss_nva = flatten_split(panel, "2022-07-01", "2022-09-30")
    df_nte, tt_nte, ss_nte = flatten_split(panel, "2022-10-01", panel["news_end"])
    news_rows = []
    for name, blocks in [
        ("Price-Only (News Era)", ["X_price"]),
        ("Price + 8K (News Era)", ["X_price", "X_8k"]),
        ("Price + 8K + News/Sentiment", ["X_price", "X_8k", "X_news"]),
        ("Price + 8K + News + Graph (Ours)", ["X_price", "X_8k", "X_news", "G_ours_with_news"]),
    ]:
        (pva_n, predva_n), (pte_n, predte_n) = fit_predict_4head(
            get_X(tt_ntr, ss_ntr, blocks), df_ntr,
            get_X(tt_nva, ss_nva, blocks), df_nva,
            get_X(tt_nte, ss_nte, blocks), df_nte,
            model_type="hgb",
        )
        mn = evaluate_arm(df_nva, pva_n, predva_n, df_nte, pte_n, predte_n)
        mn["arm"] = name
        news_rows.append(mn)

    # ---------- Generate Figures ----------
    plot_stage1_lift(DATA_DIR, FIG_DIR / "fig_stage1_lift.png")
    plot_lag_graph(panel["A_graph"], panel["T_graph"], panel["tickers"], FIG_DIR / "fig_stage3_lag_graph.png")
    plot_ablation_bars(
        [r for r in full_results if r["arm"] in slice_arms],
        spill_rows,
        FIG_DIR / "fig_stage3_ablation.png",
    )

    # ---------- Write Markdown Report ----------
    keep_cols = ["arm", "ap", "auroc", "brier", "range_f1", "mean_iou", "dir_macro_f1", "dir_cond_auroc",
                 "conditional_joint_nll", "censored_duration_nll", "intensity_crps"]
    df_full = pd.DataFrame(full_results)[[c for c in keep_cols if c in pd.DataFrame(full_results).columns]]
    df_mat = pd.DataFrame(mat_rows)[[c for c in keep_cols if c in pd.DataFrame(mat_rows).columns]]
    df_spill = pd.DataFrame(spill_rows)[[c for c in keep_cols if c in pd.DataFrame(spill_rows).columns]]
    df_boot = pd.DataFrame(boot_rows)
    df_set = pd.DataFrame(set_rows)[["arm", "n_events", "set_micro_precision", "set_micro_recall", "set_micro_f1", "set_macro_f1"]]
    df_cold = pd.DataFrame(cold_rows)[[c for c in keep_cols if c in pd.DataFrame(cold_rows).columns]]
    df_news = pd.DataFrame(news_rows)[[c for c in keep_cols if c in pd.DataFrame(news_rows).columns]]

    md = [
        "# Stage 2 & Stage 3 统一基准与滞后依赖图实验报告（S&P 500 + SEC 8-K + 财经新闻）",
        "",
        "## 1. 统一防泄露实验协议",
        f"- **股票池与跨度**：95 只 S&P 500 股票，2016–2023（Train: 2016–2020 `n={len(df_tr):,}`；Val: 2021 `n={len(df_va):,}`；未触碰 OOS Test: 2022–2023 `n={len(df_te):,}`）。",
        "- **零前视约束**：决策时刻为交易日 `t` 09:30 ET；所有价格/收益/SAR 特征严格截止 `t-1` 收盘；所有 SEC 8-K 与财经新闻特征严格经 UTC→ET 锚定早于 `t` 09:30 ET；Placebo 阈值与滞后依赖图 $G=(V,A,T)$ 仅在 2016–2020 训练集拟合。",
        "- **4 头预测目标**：基于修复版 Inclusive（`Day 0..9`）+ 双阈值滞回校准区间，联合评估 Occurrence（AP/AUROC/Brier）、Range-based F1 / IoU（Tatbul 2018）、3 分类方向 Macro-F1 / 条件方向 AUROC、Joint `(T_on, R)` NLL、右删失 Duration NLL 与 Intensity CRPS。",
        "",
        "## 2. 主实验：全量 OOS 面板（2022–2023，n=%d，阳性率=%.2f%%）" % (len(df_te), 100 * df_te["delta"].mean()),
        to_md(df_full),
        "",
        "## 3. 核心切片 A：实质性 SEC 8-K 事件日（OOS n=%d，阳性率=%.2f%%）" % (int(mat_mask_te.sum()), 100 * df_te.loc[mat_mask_te, "delta"].mean()),
        to_md(df_mat),
        "",
        "## 4. 核心切片 B：纯跨股溢出子集（No-Own-Event Spillover，OOS n=%d，阳性率=%.2f%%）" % (int(spill_mask_te.sum()), 100 * df_te.loc[spill_mask_te, "delta"].mean()),
        "> 目标股在 `[t-3, t]` 自身无任何 SEC 8-K 实质事件，但其在依赖图上的邻居在 `[t-3, t]` 爆发实质 8-K 事件。",
        to_md(df_spill),
        "",
        "### 20 日块状 Bootstrap 显著性检验（Ours Lag-Aligned Graph vs 对照组）",
        to_md(df_boot),
        "",
        "## 5. 事件级波及集合预测（Affected Set $\\mathcal{E}_i$，OOS 多股异动日）",
        to_md(df_set),
        "",
        "## 6. 冷启动股票零样本迁移（80 股训练 → 15 只未见股票 OOS 测试，n=%d）" % len(df_te_c),
        to_md(df_cold),
        "",
        f"## 7. 财经新闻 + VADER 情绪增量检验（测试锚定日截至 {df_nte.date.max().date()}，n={len(df_nte)}）",
        to_md(df_news),
        "",
        "## 8. 生成图表",
        "- `docs/figures/fig_stage1_lift.png`：SEC 8-K + S&P 500 新闻分层 Lift 与大盘股新闻稀释效应图",
        "- `docs/figures/fig_stage3_lag_graph.png`：学习得到的有向事件→异常滞后依赖图 $G=(V, A, T)$ 与滞后分布",
        "- `docs/figures/fig_stage3_ablation.png`：全量 OOS 与 No-Own-Event Spillover 切片特征/图消融对比",
        "",
    ]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[done] Stage 2 & 3 benchmark finished in {time.time() - t0:.1f}s -> {REPORT_MD}")
    print("\n=== SUMMARY: Full OOS ===")
    print(df_full[["arm", "ap", "auroc", "brier", "range_f1", "dir_macro_f1", "dir_cond_auroc"]].to_string(index=False))
    print("\n=== SUMMARY: Spillover Cohort ===")
    print(df_spill[["arm", "ap", "auroc", "brier", "range_f1"]].to_string(index=False))
    print("\n=== SUMMARY: News Sentiment Era ===")
    print(df_news[["arm", "ap", "auroc", "dir_macro_f1", "dir_cond_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
