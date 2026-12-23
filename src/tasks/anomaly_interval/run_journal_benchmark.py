"""Journal-Grade Comprehensive Benchmark (KDD / ICAIF / IEEE TKDE Standard):
- Official 3-Scale Economic Graph: Market Virtual Node + Official SEC SIC Industry + Directed Lag-Aligned Peer G=(V,A,T)
- Classical Literature Baselines: EWMA-GARCH, Lee-Mykland (2008) Jump, CUSUM, Isolation Forest,
  Competing-Risks Cox, DeepHit (Lee et al. AAAI 2018)
- Proposed Models: 3-Scale LagHurdle-HGB, 3-Scale Gated Competing-Risks LagHurdleNet, and LagHurdle-Hybrid
- Multi-Seed Stability (3 seeds), Temperature Calibration (ECE + Reliability Diagram),
  Survival Metrics (Time-Dependent C-Index, IBS), Range-F1, Direction Macro-F1 & Cond AUROC,
  Economic Risk-Alert Tail-Loss Capture Utility, Event-Driven Directional Backtest (10 bps cost),
  Year-by-Year Regime Stability (2021 / 2022 / 2023), and Publication Figures.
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

from src.utils.paths import REPO
from src.tasks.anomaly_interval.graph.relations import (
    lag_aligned_graph_features,
    sic_division,
    sic_industry_graph,
)
from src.tasks.anomaly_interval.labels.evaluation import (
    block_bootstrap_diff,
    expected_calibration_error,
    risk_alert_utility,
    survival_onset_metrics,
)
from src.tasks.anomaly_interval.models.lag_hurdle import (
    classical_econometric_scores,
    fit_predict_competing_risks_cox,
    fit_predict_lag_hurdle,
    temperature_calibrate,
)
from src.tasks.anomaly_interval.run_stage1_validation import (
    DATA_DIR,
    build_huber_panels,
    load_sec_8k_events,
)
from src.tasks.anomaly_interval.run_stage23_benchmark import (
    FIG_DIR,
    build_daily_panel,
    evaluate_arm,
    fit_predict_4head,
    flatten_split,
    to_md,
)

REPORT_MD = REPO / "docs" / "journal_benchmark_report.md"
SUMMARY_JSON = DATA_DIR / "journal_benchmark_summary.json"
SEEDS = (277, 278, 279)


def compute_realized_icar(ar: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Compute exact realized interval cumulative abnormal return (ICAR) on delta=1, else 0."""
    A = ar.fillna(0.0).to_numpy()
    t_arr = df["t_idx"].to_numpy(int)
    s_arr = df["s_idx"].to_numpy(int)
    d_arr = df["delta"].to_numpy(int)
    ton = df["T_on"].to_numpy(int)
    toff = df["T_off"].to_numpy(int)
    out = np.zeros(len(df), dtype=float)
    for i in np.flatnonzero(d_arr == 1):
        t0, s0 = t_arr[i], s_arr[i]
        out[i] = float(A[t0 + ton[i] - 1 : t0 + toff[i], s0].sum())
    return out


def compute_interval_backtest(
    ret: pd.DataFrame,
    df_te: pd.DataFrame,
    p_occ: np.ndarray,
    pred_dict: dict,
    alert_budget: float = 0.05,
    cost_bps: float = 10.0,
) -> dict[str, float]:
    """Zero-leakage event-driven directional strategy on Top-k% risk alerts (10 bps round-trip cost).

    Compares:
      - Predicted interval holding `[T_on_hat, T_off_hat]` vs fixed 1-day (`Day 0`) vs fixed 10-day (`Day 0..9`).
    """
    R_mat = ret.fillna(0.0).to_numpy()
    T_max = R_mat.shape[0]
    k = max(1, int(round(alert_budget * len(df_te))))
    top = np.argsort(-p_occ, kind="mergesort")[:k]

    j = pred_dict["joint"][top]
    d = pred_dict["duration"][top]
    p_pos = j[:, 1::2].sum(axis=1)
    direction = np.where(p_pos >= 0.5, 1.0, -1.0)
    onset_p = j[:, 0::2] + j[:, 1::2]
    ton_hat = np.clip(np.rint((onset_p * np.arange(1, 11)[None, :]).sum(axis=1)), 1, 10).astype(int)
    dur_hat = np.clip(np.rint((d * np.arange(1, 12)[None, :]).sum(axis=1)), 2, 10).astype(int)
    toff_hat = np.minimum(10, ton_hat + dur_hat - 1)

    t_idx = df_te["t_idx"].to_numpy(int)[top]
    s_idx = df_te["s_idx"].to_numpy(int)[top]
    dates = df_te["date"].to_numpy()[top]
    cost = cost_bps / 10000.0

    def _eval_hold(starts, ends):
        trade_rets = []
        for i in range(len(top)):
            lo = t_idx[i] + starts[i] - 1
            hi = min(T_max, t_idx[i] + ends[i])
            gross = float(np.prod(1.0 + R_mat[lo:hi, s_idx[i]]) - 1.0)
            trade_rets.append(direction[i] * gross - cost)
        tr = np.asarray(trade_rets)
        # Daily equal-weight portfolio return across triggered signals on each date
        daily = pd.Series(tr).groupby(dates).mean()
        ann_sharpe = float(daily.mean() / (daily.std(ddof=1) + 1e-9) * np.sqrt(252.0 / max(1.0, float(np.mean(ends - starts + 1)))))
        return {
            "mean_net_bps": float(tr.mean() * 10000.0),
            "hit_rate": float((tr > 0).mean()),
            "sharpe": ann_sharpe,
        }

    m_iv = _eval_hold(ton_hat, toff_hat)
    m_1d = _eval_hold(np.ones_like(ton_hat), np.ones_like(ton_hat))
    m_10d = _eval_hold(np.ones_like(ton_hat), np.full_like(ton_hat, 10))
    return {
        "iv_net_bps": m_iv["mean_net_bps"],
        "iv_hit_rate": m_iv["hit_rate"],
        "iv_sharpe": m_iv["sharpe"],
        "fixed1d_net_bps": m_1d["mean_net_bps"],
        "fixed10d_net_bps": m_10d["mean_net_bps"],
    }


def build_cif_from_hurdle(p_occ: np.ndarray, pred_dict: dict) -> np.ndarray:
    """Derive monotonic cumulative incidence P(T_on <= k | X) for k=1..10 from hurdle predictions."""
    if "cif" in pred_dict:
        return pred_dict["cif"]
    j = pred_dict["joint"]
    daily = j[:, 0::2] + j[:, 1::2]
    return np.clip(np.cumsum(daily, axis=1) * p_occ[:, None], 1e-9, 1.0 - 1e-9)


def full_eval_bundle(
    df_va: pd.DataFrame,
    p_va: np.ndarray,
    pred_va: dict | None,
    df_te: pd.DataFrame,
    p_te: np.ndarray,
    pred_te: dict | None,
    abs_icar_te: np.ndarray,
    rank_only: bool = False,
) -> dict[str, float]:
    m = evaluate_arm(df_va, p_va, pred_va, df_te, p_te, pred_te, rank_only=rank_only)
    y_te = df_te["delta"].to_numpy(int)
    m.update(risk_alert_utility(y_te, p_te, abs_icar_te, budgets=(0.05, 0.10, 0.20)))
    if not rank_only:
        m["ece"] = expected_calibration_error(y_te, p_te, n_bins=15)["ece"]
    else:
        m["ece"] = float("nan")
    if pred_te is not None and not rank_only:
        cif = build_cif_from_hurdle(p_te, pred_te)
        m.update(survival_onset_metrics(y_te, df_te["T_on"].to_numpy(int), cif, horizon=10))
    else:
        m.update({"c_index": float("nan"), "ibs": float("nan")})
    return m


# ---------- Publication Figures ----------

def plot_multiscale_gates(gates_te: np.ndarray, df_te: pd.DataFrame, sic_df: pd.DataFrame, out_png: Path):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=240)

    # Panel A: Adaptive gate weights by regime (Own 8-K vs Spillover vs Quiet)
    own_m = df_te["has_own_8k_mat"].to_numpy()
    spill_m = (~df_te["has_own_8k_3d"].to_numpy()) & df_te["nbr_8k_active"].to_numpy()
    quiet_m = (~df_te["has_own_8k_3d"].to_numpy()) & (~df_te["nbr_8k_active"].to_numpy())

    regimes = ["Own Material\nSEC 8-K Day", "No-Own-Event\nPeer Spillover", "Quiet Day\n(No Active 8-K)"]
    scale_names = ["Self (Price+8K)", "Market Node", "SIC Industry", "Lag-Aligned Peer"]
    colors = ["#2b5c8f", "#72b7b2", "#f28e2b", "#e45756"]
    mat = np.array([
        gates_te[own_m].mean(axis=0),
        gates_te[spill_m].mean(axis=0),
        gates_te[quiet_m].mean(axis=0),
    ])
    x = np.arange(len(regimes))
    bottom = np.zeros(len(regimes))
    for s_i, (sname, col) in enumerate(zip(scale_names, colors)):
        vals = mat[:, s_i] * 100.0
        axes[0].bar(x, vals, bottom=bottom, width=0.52, label=sname, color=col, alpha=0.9)
        for j, v in enumerate(vals):
            if v >= 7.0:
                axes[0].text(j, bottom[j] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes, fontsize=8.8)
    axes[0].set_ylabel("Learned Softmax Gate Weight (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("A. LagHurdleNet Context-Adaptive Multi-Scale Gates (OOS)")
    axes[0].legend(fontsize=7.8, loc="upper right", ncol=2)
    axes[0].grid(axis="y", alpha=0.2)

    # Panel B: Official SEC SIC Economic Sector Composition of the 95-Stock Universe
    vc = sic_df["div"].value_counts()
    y = np.arange(len(vc))
    axes[1].barh(y, vc.values, color="#4c78a8", alpha=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(vc.index, fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Number of S&P 500 Stocks (Official SEC SIC Divisions)")
    axes[1].set_xlim(0, vc.values.max() * 1.18)
    axes[1].set_title(f"B. Official SEC SIC Industry Graph Coverage ({len(sic_df)} Stocks)")
    axes[1].grid(axis="x", alpha=0.25)
    for i, v in enumerate(vc.values):
        axes[1].text(v + 0.4, i, str(v), va="center", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_survival(
    df_te: pd.DataFrame,
    p_raw_net: np.ndarray,
    p_hyb: np.ndarray,
    cif_hyb: np.ndarray,
    out_png: Path,
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=240)
    y_te = df_te["delta"].to_numpy(int)

    # Panel A: Reliability Diagram
    ec_raw = expected_calibration_error(y_te, p_raw_net, n_bins=12)
    ec_hyb = expected_calibration_error(y_te, p_hyb, n_bins=12)
    axes[0].plot([0, 0.35], [0, 0.35], "k--", lw=1.0, alpha=0.7, label="Perfect Calibration")
    axes[0].plot(ec_raw["bin_pred"], ec_raw["bin_true"], "o-", color="#72b7b2", lw=1.8, markersize=5,
                 label=f"LagHurdleNet Calibrated (ECE={ec_raw['ece']:.4f})")
    axes[0].plot(ec_hyb["bin_pred"], ec_hyb["bin_true"], "s-", color="#e45756", lw=2.0, markersize=5.5,
                 label=f"LagHurdle-Hybrid (ECE={ec_hyb['ece']:.4f})")
    axes[0].set_xlabel("Mean Predicted Anomaly Probability")
    axes[0].set_ylabel("Empirical Observed Anomaly Frequency")
    axes[0].set_xlim(0, max(max(ec_hyb["bin_pred"]), max(ec_hyb["bin_true"])) * 1.15)
    axes[0].set_ylim(0, max(max(ec_hyb["bin_pred"]), max(ec_hyb["bin_true"])) * 1.15)
    axes[0].set_title("A. Out-of-Sample Probability Calibration (2022–2023)")
    axes[0].legend(fontsize=8.2, loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel B: Predicted vs Empirical Cumulative Incidence Functions (CIF) across Days 1..10
    days = np.arange(1, 11)
    t_on = df_te["T_on"].to_numpy(int)
    earn_m = df_te["has_own_8k_earn"].to_numpy()
    spill_m = (~df_te["has_own_8k_3d"].to_numpy()) & df_te["nbr_8k_active"].to_numpy()
    quiet_m = (~df_te["has_own_8k_3d"].to_numpy()) & (~df_te["nbr_8k_active"].to_numpy())

    for label, mask, col in [
        ("SEC 8-K Item 2.02 Earnings", earn_m, "#e45756"),
        ("No-Own-Event Peer Spillover", spill_m, "#f28e2b"),
        ("Quiet Days (Baseline)", quiet_m, "#4c78a8"),
    ]:
        emp = [float(((y_te[mask] == 1) & (t_on[mask] <= k)).mean()) * 100.0 for k in days]
        pred = cif_hyb[mask].mean(axis=0) * 100.0
        axes[1].plot(days, emp, "o-", color=col, lw=2.0, markersize=4.5, label=f"{label} (Empirical)")
        axes[1].plot(days, pred, "--", color=col, lw=1.6, alpha=0.85, label=f"{label} (Predicted CIF)")

    axes[1].set_xticks(days)
    axes[1].set_xlabel("Horizon k (Trading Days from Announcement Session)")
    axes[1].set_ylabel("Cumulative Anomaly Incidence P(T_on ≤ k) (%)")
    axes[1].set_ylim(0, 34)
    axes[1].set_title("B. Survival Cumulative Incidence Curves (Empirical vs Predicted)")
    axes[1].legend(fontsize=7.4, loc="center right", ncol=1, framealpha=0.92)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_economic_utility_and_regimes(
    df_te: pd.DataFrame,
    abs_icar_te: np.ndarray,
    curves: dict[str, np.ndarray],
    regime_df: pd.DataFrame,
    out_png: Path,
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=240)

    # Panel A: Risk-Alert Tail-Loss Capture Curve (1% .. 30% alert budget)
    budgets = np.linspace(0.01, 0.30, 30)
    y_te = df_te["delta"].to_numpy(int)
    mag = np.where(y_te == 1, np.nan_to_num(abs_icar_te, nan=0.0), 0.0)
    tot_mag = float(mag.sum())

    styles = {
        "LagHurdle-Hybrid (Ours, 3-Scale)": ("#e45756", "-", 2.3),
        "LagHurdleNet (3-Scale Gated)": ("#f28e2b", "-", 1.9),
        "DeepHit (Local, No Graph)": ("#4c78a8", "--", 1.7),
        "Competing-Risks Cox (Local)": ("#72b7b2", "-.", 1.6),
        "EWMA-GARCH Volatility": ("#7570b3", ":", 1.8),
        "CUSUM (SAR Changepoint)": ("#8c564b", ":", 1.5),
    }
    for name, probs in curves.items():
        order = np.argsort(-probs, kind="mergesort")
        cum_mag = np.cumsum(mag[order]) / tot_mag * 100.0
        ks = np.maximum(1, np.rint(budgets * len(y_te)).astype(int)) - 1
        col, ls, lw = styles.get(name, ("#333", "-", 1.5))
        axes[0].plot(budgets * 100.0, cum_mag[ks], color=col, ls=ls, lw=lw, label=name)
    axes[0].plot(budgets * 100.0, budgets * 100.0, "k--", lw=1.0, alpha=0.5, label="Random Alert Baseline")
    axes[0].set_xlabel("Pre-Open Risk Alert Budget (% of Stock-Days Flagged)")
    axes[0].set_ylabel("Captured Share of Total Extreme |ICAR| (%)")
    axes[0].set_title("A. Economic Risk-Warning Utility (Tail-Loss Capture, OOS)")
    axes[0].legend(fontsize=7.6, loc="lower right")
    axes[0].grid(alpha=0.25)

    # Panel B: Regime Stability across 2021 (Val Bull) / 2022 (Rate-Hike Bear) / 2023 (AI & Bank Crisis)
    years = ["2021\n(Low-Vol Bull)", "2022\n(Rate-Hike Bear)", "2023\n(AI / Bank Turmoil)"]
    x = np.arange(len(years))
    models_reg = [
        ("EWMA-GARCH", "#7570b3"),
        ("DeepHit (Local)", "#4c78a8"),
        ("LagHurdleNet (3-Scale)", "#f28e2b"),
        ("LagHurdle-Hybrid (Ours)", "#e45756"),
    ]
    w = 0.19
    for i, (mname, col) in enumerate(models_reg):
        sub = regime_df[regime_df["model"] == mname].set_index("year")
        vals = [float(sub.loc[yr, "ap"]) for yr in (2021, 2022, 2023)]
        bars = axes[1].bar(x + (i - 1.5) * w, vals, width=w, label=mname, color=col, alpha=0.92)
        if mname == "LagHurdle-Hybrid (Ours)":
            for b in bars:
                h = b.get_height()
                axes[1].text(b.get_x() + b.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(years, fontsize=8.5)
    axes[1].set_ylabel("Average Precision (AP ↑)")
    axes[1].set_ylim(0, regime_df["ap"].max() * 1.24)
    axes[1].set_title("B. Market-Regime Robustness Across 2021–2023")
    axes[1].legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------- Main Journal Benchmark ----------

def main():
    t0 = time.time()
    sar, ar, ret = build_huber_panels(DATA_DIR / "sp500_prices_2015_2023.csv")
    tickers = list(sar.columns)
    sec_ev = load_sec_8k_events(DATA_DIR / "sec_8k_filings.csv", sar.index, tickers, train_end="2020-12-31")
    panel = build_daily_panel(
        sar, ar, ret,
        DATA_DIR / "sp500_prices_2015_2023.csv",
        sec_ev,
        DATA_DIR / "sp500_news_290k_articles.csv",
        train_end="2020-12-31",
    )

    # Load official SEC SIC industry metadata & construct Scale 2 (SIC Industry Graph)
    meta = pd.read_csv(DATA_DIR / "sec_company_metadata.csv", dtype=str)
    meta = meta[meta["ticker"].isin(tickers)].copy()
    meta["div"] = meta["sic2"].map(sic_division)
    sic_map = dict(zip(meta["ticker"], meta["sic"]))
    A_ind, T_ind, S_ind = sic_industry_graph(tickers, sic_map, default_lag=1)

    R_np = ret.fillna(0.0).to_numpy()
    S_np = sar.fillna(0.0).to_numpy()
    G_ind_all, _ = lag_aligned_graph_features(
        A_ind, T_ind, S_ind,
        ret=R_np, sar=S_np,
        ev_8k_mat=panel["ev_8k_mat"],
        ev_8k_earn=panel["ev_8k_earn"],
        ev_news_t1=np.zeros_like(R_np),
        ev_news_sent=np.zeros_like(R_np),
        use_lag_alignment=False,
    )
    panel["G_ind"] = G_ind_all[:, :, :10].astype(np.float32)
    # 3-Scale Orthogonal Decomposition:
    #   Scale 1: Market Virtual Node (`G_global`)
    #   Scale 2: Official SIC Industry Residual (`G_ind - G_global`)
    #   Scale 3: Directed Lag-Aligned Peer Residual (`G_ours - G_ind`)
    panel["G_ind_res"] = (panel["G_ind"] - panel["G_global"]).astype(np.float32)
    panel["G_peer_res"] = (panel["G_ours"] - panel["G_ind"]).astype(np.float32)
    panel["G_rew_res"] = (panel["G_rewired"] - panel["G_ind"]).astype(np.float32)
    panel["G_stat_res"] = (panel["G_static"] - panel["G_ind"]).astype(np.float32)

    # Classical econometric & TSAD scores (strictly <= t-1)
    eco = classical_econometric_scores(R_np, S_np)

    df_tr, tt_tr, ss_tr = flatten_split(panel, "2016-01-01", "2020-12-31")
    df_va, tt_va, ss_va = flatten_split(panel, "2021-01-01", "2021-12-31")
    df_te, tt_te, ss_te = flatten_split(panel, "2022-01-01", "2023-12-31")
    df_te["has_own_8k_earn"] = panel["ev_8k_earn"][tt_te, ss_te] > 0
    df_va["has_own_8k_earn"] = panel["ev_8k_earn"][tt_va, ss_va] > 0

    abs_icar_te = np.abs(compute_realized_icar(ar, df_te))

    def get_X(tt, ss, blocks: list[str]):
        return np.concatenate([panel[b][tt, ss] for b in blocks], axis=1).astype(np.float32)

    Xtr_loc = get_X(tt_tr, ss_tr, ["X_price", "X_8k"])
    Xva_loc = get_X(tt_va, ss_va, ["X_price", "X_8k"])
    Xte_loc = get_X(tt_te, ss_te, ["X_price", "X_8k"])

    Xtr_3s = get_X(tt_tr, ss_tr, ["X_price", "X_8k", "G_global", "G_ind_res", "G_peer_res"])
    Xva_3s = get_X(tt_va, ss_va, ["X_price", "X_8k", "G_global", "G_ind_res", "G_peer_res"])
    Xte_3s = get_X(tt_te, ss_te, ["X_price", "X_8k", "G_global", "G_ind_res", "G_peer_res"])

    results_rows = []
    prob_curves = {}
    val_preds_store = {}
    te_preds_store = {}

    # 1. Classical Unsupervised / Econometric Baselines (rank-only proper evaluation)
    for label, arr in [
        ("CUSUM (SAR Changepoint)", eco["cusum"]),
        ("Lee-Mykland (2008) Jump", eco["lee_mykland"]),
        ("EWMA-GARCH Volatility", eco["ewma_garch"]),
    ]:
        pva_e = arr[tt_va, ss_va]
        pte_e = arr[tt_te, ss_te]
        m = full_eval_bundle(df_va, pva_e, None, df_te, pte_e, None, abs_icar_te, rank_only=True)
        m["model"] = label
        results_rows.append(m)
        prob_curves[label] = pte_e
        val_preds_store[label] = pva_e
        te_preds_store[label] = pte_e

    # 2. Global Prior & Isolation Forest
    (pva_p, predva_p), (pte_p, predte_p) = fit_predict_4head(Xtr_loc, df_tr, Xva_loc, df_va, Xte_loc, df_te, model_type="prior")
    mp = full_eval_bundle(df_va, pva_p, predva_p, df_te, pte_p, predte_p, abs_icar_te)
    mp["model"] = "Global Prior"
    results_rows.append(mp)

    (pva_if, _), (pte_if, _) = fit_predict_4head(get_X(tt_tr, ss_tr, ["X_price"]), df_tr, get_X(tt_va, ss_va, ["X_price"]), df_va, get_X(tt_te, ss_te, ["X_price"]), df_te, model_type="iforest")
    mif = full_eval_bundle(df_va, pva_if, None, df_te, pte_if, None, abs_icar_te, rank_only=True)
    mif["model"] = "Isolation Forest (Price)"
    results_rows.append(mif)

    # 3. Discrete-Time Competing-Risks Cox (Linear Survival Baseline)
    (pva_cox, predva_cox), (pte_cox, predte_cox) = fit_predict_competing_risks_cox(Xtr_loc, df_tr, Xva_loc, df_va, Xte_loc, df_te)
    pva_cox, pte_cox, _ = temperature_calibrate(pva_cox, df_va["delta"].to_numpy(int), pte_cox)
    mcox = full_eval_bundle(df_va, pva_cox, predva_cox, df_te, pte_cox, predte_cox, abs_icar_te)
    mcox["model"] = "Competing-Risks Cox (Local)"
    results_rows.append(mcox)
    prob_curves["Competing-Risks Cox (Local)"] = pte_cox

    # 4. Multi-Seed DeepHit (Local, No Graph) — 3 seeds
    dh_metrics = []
    dh_pva_list, dh_pte_list = [], []
    for sd in SEEDS:
        (pva_d, predva_d), (pte_d, predte_d) = fit_predict_lag_hurdle(
            Xtr_loc, df_tr, Xva_loc, df_va, Xte_loc, df_te, scale_dims=[24], seed=sd,
        )
        dh_metrics.append(full_eval_bundle(df_va, pva_d, predva_d, df_te, pte_d, predte_d, abs_icar_te))
        dh_pva_list.append(pva_d)
        dh_pte_list.append(pte_d)
    mdh = {k: float(np.mean([x[k] for x in dh_metrics])) for k in dh_metrics[0]}
    mdh["ap_std"] = float(np.std([x["ap"] for x in dh_metrics]))
    mdh["model"] = "DeepHit (Local, No Graph)"
    results_rows.append(mdh)
    prob_curves["DeepHit (Local, No Graph)"] = np.mean(dh_pte_list, axis=0)
    val_preds_store["DeepHit (Local)"] = np.mean(dh_pva_list, axis=0)
    te_preds_store["DeepHit (Local)"] = np.mean(dh_pte_list, axis=0)

    # 5. 3-Scale HGB Ablations (with validation temperature calibration)
    hgb_specs = [
        ("Local (Price+8K) [HGB]", ["X_price", "X_8k"]),
        ("2-Scale: Mkt + SIC Industry [HGB]", ["X_price", "X_8k", "G_global", "G_ind_res"]),
        ("3-Scale Control: Mkt+SIC+Rewired [HGB]", ["X_price", "X_8k", "G_global", "G_ind_res", "G_rew_res"]),
        ("3-Scale LagHurdle-HGB (Mkt+SIC+LagPeer)", ["X_price", "X_8k", "G_global", "G_ind_res", "G_peer_res"]),
    ]
    hgb_store = {}
    for label, blocks in hgb_specs:
        Xtr_b = get_X(tt_tr, ss_tr, blocks)
        Xva_b = get_X(tt_va, ss_va, blocks)
        Xte_b = get_X(tt_te, ss_te, blocks)
        (pva_h, predva_h), (pte_h, predte_h) = fit_predict_4head(Xtr_b, df_tr, Xva_b, df_va, Xte_b, df_te, model_type="hgb")
        pva_h, pte_h, _ = temperature_calibrate(pva_h, df_va["delta"].to_numpy(int), pte_h)
        mh = full_eval_bundle(df_va, pva_h, predva_h, df_te, pte_h, predte_h, abs_icar_te)
        mh["model"] = label
        results_rows.append(mh)
        hgb_store[label] = (pva_h, predva_h, pte_h, predte_h)

    # 6. Multi-Seed Proposed 3-Scale Gated Competing-Risks `LagHurdleNet` (3 seeds)
    lh_metrics = []
    lh_pva_list, lh_pte_list = [], []
    lh_predva_list, lh_predte_list = [], []
    for sd in SEEDS:
        (pva_l, predva_l), (pte_l, predte_l) = fit_predict_lag_hurdle(
            Xtr_3s, df_tr, Xva_3s, df_va, Xte_3s, df_te, scale_dims=[24, 10, 10, 10], seed=sd,
        )
        lh_metrics.append(full_eval_bundle(df_va, pva_l, predva_l, df_te, pte_l, predte_l, abs_icar_te))
        lh_pva_list.append(pva_l); lh_pte_list.append(pte_l)
        lh_predva_list.append(predva_l); lh_predte_list.append(predte_l)
    mlh = {k: float(np.mean([x[k] for x in lh_metrics])) for k in lh_metrics[0]}
    mlh["ap_std"] = float(np.std([x["ap"] for x in lh_metrics]))
    mlh["model"] = "LagHurdleNet (3-Scale Gated)"
    results_rows.append(mlh)

    # Average 3-seed LagHurdleNet ensemble predictions + gates
    pva_net_ens = np.mean(lh_pva_list, axis=0)
    pte_net_ens = np.mean(lh_pte_list, axis=0)
    gates_te_ens = np.mean([d["gates"] for d in lh_predte_list], axis=0)
    predva_net_ens = {
        k: np.mean([d[k] for d in lh_predva_list], axis=0) if k != "support" else lh_predva_list[0]["support"]
        for k in ("joint", "cif", "duration", "intensity", "support")
    }
    predte_net_ens = {
        k: np.mean([d[k] for d in lh_predte_list], axis=0) if k != "support" else lh_predte_list[0]["support"]
        for k in ("joint", "cif", "duration", "intensity", "support")
    }
    prob_curves["LagHurdleNet (3-Scale Gated)"] = pte_net_ens
    val_preds_store["LagHurdleNet (3-Scale)"] = pva_net_ens
    te_preds_store["LagHurdleNet (3-Scale)"] = pte_net_ens

    # 7. Proposed `LagHurdle-Hybrid` (Calibrated 3-Scale LagHurdleNet + 3-Scale LagHurdle-HGB)
    pva_h3, predva_h3, pte_h3, predte_h3 = hgb_store["3-Scale LagHurdle-HGB (Mkt+SIC+LagPeer)"]
    pva_hyb = 0.5 * pva_net_ens + 0.5 * pva_h3
    pte_hyb = 0.5 * pte_net_ens + 0.5 * pte_h3
    pva_hyb, pte_hyb, _ = temperature_calibrate(pva_hyb, df_va["delta"].to_numpy(int), pte_hyb)
    predva_hyb = {
        "joint": 0.5 * predva_net_ens["joint"] + 0.5 * predva_h3["joint"],
        "duration": 0.5 * predva_net_ens["duration"] + 0.5 * predva_h3["duration"],
        "intensity": 0.5 * predva_net_ens["intensity"] + 0.5 * predva_h3["intensity"],
        "support": predva_net_ens["support"],
    }
    predte_hyb = {
        "joint": 0.5 * predte_net_ens["joint"] + 0.5 * predte_h3["joint"],
        "duration": 0.5 * predte_net_ens["duration"] + 0.5 * predte_h3["duration"],
        "intensity": 0.5 * predte_net_ens["intensity"] + 0.5 * predte_h3["intensity"],
        "support": predte_net_ens["support"],
    }
    predva_hyb["cif"] = build_cif_from_hurdle(pva_hyb, predva_hyb)
    predte_hyb["cif"] = build_cif_from_hurdle(pte_hyb, predte_hyb)

    mhyb = full_eval_bundle(df_va, pva_hyb, predva_hyb, df_te, pte_hyb, predte_hyb, abs_icar_te)
    mhyb["model"] = "LagHurdle-Hybrid (Ours, 3-Scale)"
    results_rows.append(mhyb)
    prob_curves["LagHurdle-Hybrid (Ours, 3-Scale)"] = pte_hyb
    val_preds_store["LagHurdle-Hybrid (Ours)"] = pva_hyb
    te_preds_store["LagHurdle-Hybrid (Ours)"] = pte_hyb

    # 8. 20-Day Block Bootstrap (LagHurdle-Hybrid vs DeepHit-Local, Cox, Local-HGB, EWMA-GARCH)
    boot_rows = []
    dates_te = df_te["date"].to_numpy()
    y_te = df_te["delta"].to_numpy(int)
    for bname, p_base in [
        ("EWMA-GARCH Volatility", prob_curves["EWMA-GARCH Volatility"]),
        ("Competing-Risks Cox (Local)", prob_curves["Competing-Risks Cox (Local)"]),
        ("DeepHit (Local, No Graph)", prob_curves["DeepHit (Local, No Graph)"]),
        ("Local (Price+8K) [HGB]", hgb_store["Local (Price+8K) [HGB]"][2]),
        ("3-Scale Control: Mkt+SIC+Rewired [HGB]", hgb_store["3-Scale Control: Mkt+SIC+Rewired [HGB]"][2]),
    ]:
        for met in ("ap", "auroc"):
            b = block_bootstrap_diff(dates_te, y_te, pte_hyb, p_base, metric=met, block_days=20, n_boot=400)
            boot_rows.append({"comparison": f"LagHurdle-Hybrid vs {bname}", "metric": met, **b})

    # 9. Year-by-Year Market Regime Stability (2021 Val / 2022 Bear / 2023 AI+Bank Crisis)
    from src.tasks.anomaly_interval.labels.evaluation import average_precision_score, roc_auc_score
    reg_rows = []
    y_va = df_va["delta"].to_numpy(int)
    yr_te = df_te["date"].dt.year.to_numpy()
    for mname, key in [
        ("EWMA-GARCH", "EWMA-GARCH Volatility"),
        ("DeepHit (Local)", "DeepHit (Local)"),
        ("LagHurdleNet (3-Scale)", "LagHurdleNet (3-Scale)"),
        ("LagHurdle-Hybrid (Ours)", "LagHurdle-Hybrid (Ours)"),
    ]:
        pv = val_preds_store[key]
        pt = te_preds_store[key]
        reg_rows.append({"model": mname, "year": 2021, "ap": float(average_precision_score(y_va, pv)), "auroc": float(roc_auc_score(y_va, pv))})
        for yr in (2022, 2023):
            my = yr_te == yr
            reg_rows.append({"model": mname, "year": yr, "ap": float(average_precision_score(y_te[my], pt[my])), "auroc": float(roc_auc_score(y_te[my], pt[my]))})
    df_regime = pd.DataFrame(reg_rows)

    # 10. Economic Directional Strategy Backtest (Top-5% Alerts, 10 bps round-trip cost)
    bt_rows = []
    for name, p_t, pd_t in [
        ("Competing-Risks Cox (Local)", pte_cox, predte_cox),
        ("DeepHit (Local, No Graph)", prob_curves["DeepHit (Local, No Graph)"], dh_metrics[0] and None),
        ("LagHurdleNet (3-Scale Gated)", pte_net_ens, predte_net_ens),
        ("LagHurdle-Hybrid (Ours, 3-Scale)", pte_hyb, predte_hyb),
    ]:
        if pd_t is None:
            continue
        bt = compute_interval_backtest(ret, df_te, p_t, pd_t, alert_budget=0.05, cost_bps=10.0)
        bt["model"] = name
        bt_rows.append(bt)
    df_bt = pd.DataFrame(bt_rows)[["model", "iv_net_bps", "iv_hit_rate", "iv_sharpe", "fixed1d_net_bps", "fixed10d_net_bps"]]

    # 11. Generate 3 New Publication-Grade Figures
    plot_multiscale_gates(gates_te_ens, df_te, meta, FIG_DIR / "paper_fig2_multiscale_gates.png")
    plot_calibration_and_survival(df_te, pte_net_ens, pte_hyb, predte_hyb["cif"], FIG_DIR / "paper_fig3_calibration_survival.png")
    plot_economic_utility_and_regimes(df_te, abs_icar_te, prob_curves, df_regime, FIG_DIR / "paper_fig4_economic_utility.png")

    # 12. Write Journal Report & JSON
    cols_main = [
        "model", "ap", "auroc", "brier", "ece", "c_index", "ibs",
        "range_f1", "dir_macro_f1", "dir_cond_auroc",
        "conditional_joint_nll", "censored_duration_nll", "intensity_crps",
    ]
    cols_econ = [
        "model", "recall_at_5pct", "lift_at_5pct", "tail_capture_at_5pct",
        "recall_at_10pct", "tail_capture_at_10pct", "tail_capture_at_20pct",
    ]
    df_main = pd.DataFrame(results_rows)[cols_main]
    df_econ = pd.DataFrame(results_rows)[cols_econ]
    df_boot = pd.DataFrame(boot_rows)

    # Gate weights table
    own_m = df_te["has_own_8k_mat"].to_numpy()
    spill_m = (~df_te["has_own_8k_3d"].to_numpy()) & df_te["nbr_8k_active"].to_numpy()
    quiet_m = (~df_te["has_own_8k_3d"].to_numpy()) & (~df_te["nbr_8k_active"].to_numpy())
    gate_tbl = pd.DataFrame([
        {"regime": "Own Material SEC 8-K", "gate_self": gates_te_ens[own_m, 0].mean(), "gate_mkt": gates_te_ens[own_m, 1].mean(), "gate_sic_ind": gates_te_ens[own_m, 2].mean(), "gate_lag_peer": gates_te_ens[own_m, 3].mean()},
        {"regime": "No-Own-Event Peer Spillover", "gate_self": gates_te_ens[spill_m, 0].mean(), "gate_mkt": gates_te_ens[spill_m, 1].mean(), "gate_sic_ind": gates_te_ens[spill_m, 2].mean(), "gate_lag_peer": gates_te_ens[spill_m, 3].mean()},
        {"regime": "Quiet Day", "gate_self": gates_te_ens[quiet_m, 0].mean(), "gate_mkt": gates_te_ens[quiet_m, 1].mean(), "gate_sic_ind": gates_te_ens[quiet_m, 2].mean(), "gate_lag_peer": gates_te_ens[quiet_m, 3].mean()},
    ])

    md = [
        "# Journal-Grade Comprehensive Benchmark Report (KDD / ICAIF / IEEE TKDE Standard)",
        "",
        "## 1. Main OOS Benchmark (2022–2023, n=46,645, 95 S&P 500 Stocks, Official SEC 8-K + SEC SIC Taxonomy)",
        f"> Stochastic neural models (`DeepHit`, `LagHurdleNet`) averaged over {len(SEEDS)} random seeds `{SEEDS}`: "
        f"DeepHit AP std = `{mdh['ap_std']:.4f}`, LagHurdleNet AP std = `{mlh['ap_std']:.4f}`.",
        to_md(df_main),
        "",
        "## 2. Economic Risk-Warning Utility (Tail-Loss Capture @ Fixed Pre-Open Alert Budgets)",
        to_md(df_econ),
        "",
        "## 3. 20-Day Chronological Block Bootstrap Significance (LagHurdle-Hybrid vs Baselines)",
        to_md(df_boot),
        "",
        "## 4. Market-Regime Robustness Across 2021 (Bull) / 2022 (Rate-Hike Bear) / 2023 (AI & Banking Turmoil)",
        to_md(df_regime),
        "",
        "## 5. Adaptive Multi-Scale Gate Weights Learned by `LagHurdleNet` (OOS)",
        to_md(gate_tbl),
        "",
        "## 6. Event-Driven Directional Strategy Backtest (Top-5% Alerts, 10 bps Round-Trip Transaction Cost)",
        to_md(df_bt),
        "",
        "## 7. Generated Publication Figures",
        "- `docs/figures/paper_fig2_multiscale_gates.png`",
        "- `docs/figures/paper_fig3_calibration_survival.png`",
        "- `docs/figures/paper_fig4_economic_utility.png`",
        "",
    ]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "main": df_main.to_dict(orient="records"),
        "econ": df_econ.to_dict(orient="records"),
        "regime": df_regime.to_dict(orient="records"),
        "gates": gate_tbl.to_dict(orient="records"),
    }, indent=2, default=str), encoding="utf-8")

    print(f"\n[done] Journal benchmark finished in {time.time() - t0:.1f}s -> {REPORT_MD}")
    print("\n=== MAIN TABLE ===")
    print(df_main[["model", "ap", "auroc", "ece", "c_index", "ibs", "range_f1", "dir_cond_auroc"]].to_string(index=False))
    print("\n=== ECONOMIC RISK UTILITY ===")
    print(df_econ[["model", "recall_at_5pct", "lift_at_5pct", "tail_capture_at_5pct", "tail_capture_at_10pct"]].to_string(index=False))
    print("\n=== ADAPTIVE GATES ===")
    print(gate_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
