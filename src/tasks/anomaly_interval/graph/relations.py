"""Stock relations, lag-aware Event-to-Anomaly dependency graph G=(V, A, T),
and matched controls (Rewired, Global, Static-Correlation)."""
from __future__ import annotations

import numpy as np


def normalized(a):
    return np.divide(
        a,
        a.sum(-1, keepdims=True),
        out=np.zeros_like(a, dtype=float),
        where=a.sum(-1, keepdims=True) > 0,
    )


def rewire_relation(a, seed=277):
    """Permute each recipient's nonself sources, preserving its positive weight multiset."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(a)
    for day in range(len(a)):
        n = a.shape[1]
        for target in range(n):
            weights = a[day, target]
            count = int((weights > 0).sum())
            if count:
                chosen = rng.permutation(np.flatnonzero(np.arange(n) != target))[:count]
                out[day, target, chosen] = weights[weights > 0]
    return out


def correlation_graph(history, k=8):
    """Nonself strongest positive correlations; caller supplies only past returns."""
    x = np.asarray(history, float)
    valid = np.isfinite(x)
    mean = np.divide(np.nansum(x, axis=1), valid.sum(1), out=np.zeros(len(x)), where=valid.sum(1) > 0)
    centered = np.where(valid, x - mean[:, None], 0)
    norm = np.linalg.norm(centered, axis=1)
    corr = np.divide(
        centered @ centered.T,
        norm[:, None] * norm[None, :],
        out=np.zeros((len(x), len(x))),
        where=(norm[:, None] * norm[None, :]) > 0,
    )
    eligible = valid.sum(1) >= 40
    corr *= eligible[:, None] & eligible[None, :]
    np.fill_diagonal(corr, 0)
    corr = np.maximum(corr, 0)
    order = np.argsort(-corr, axis=1, kind="stable")
    mask = np.zeros_like(corr, bool)
    np.put_along_axis(mask, order[:, :k], True, axis=1)
    return corr * mask


def relation_moments(features, relation):
    """Weighted source mean, dispersion and source-minus-target contrast for one relation."""
    mean = np.einsum("tij,tjf->tif", relation, features)
    second = np.einsum("tij,tjf->tif", relation, features ** 2)
    dispersion = np.sqrt(np.maximum(second - mean ** 2, 0))
    return np.concatenate([mean, dispersion, mean - features], axis=2)


def fit_event_anomaly_lag_graph(
    train_ret: np.ndarray,
    train_sar: np.ndarray,
    train_event_mask: np.ndarray,
    *,
    max_lag: int = 5,
    top_k: int = 8,
    shrinkage: float = 15.0,
    corr_blend: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit directed Event(u) -> Anomaly(v) lag graph G = (V, A, T) strictly on training data.

    Parameters
    ----------
    train_ret : (T_tr, N) float array of training daily returns.
    train_sar : (T_tr, N) float array of training standardized abnormal returns.
    train_event_mask : (T_tr, N) binary/float indicator of material source events on stock u.
    max_lag : maximum trading-day propagation lag tau in {0, 1, ..., max_lag}.
    top_k : retain top-k strongest incoming source edges per target v.
    shrinkage : empirical-Bayes shrinkage n / (n + shrinkage) on event-count support.
    corr_blend : blend weight for positive return-correlation prior (economic co-movement).

    Returns
    -------
    A_norm : (N, N) row-normalized incoming weights, where A_norm[v, u] is weight of source u -> target v.
    T_lag  : (N, N) integer typical lag tau in {0..max_lag} for each edge (u -> v).
    S_sign : (N, N) signed propagation strength (positive = same-direction co-movement, negative = substitution).
    """
    T_tr, N = train_sar.shape
    abs_sar = np.abs(np.nan_to_num(train_sar, nan=0.0))
    signed_sar = np.nan_to_num(train_sar, nan=0.0)
    ev = (np.nan_to_num(train_event_mask, nan=0.0) > 0).astype(float)

    base_abs = abs_sar.mean(axis=0)  # (N,)
    # Return correlation prior on training data only
    corr_prior = correlation_graph(train_ret.T, k=min(20, N - 1))  # (N, N)

    best_score = np.zeros((N, N), dtype=float)
    best_lag = np.ones((N, N), dtype=np.int32)
    best_sign = np.zeros((N, N), dtype=float)

    ev_counts = ev.sum(axis=0)  # (N,) per source u
    for tau in range(0, max_lag + 1):
        if tau == 0:
            ev_src = ev
            tgt_abs = abs_sar
            tgt_sgn = signed_sar
            src_sgn = signed_sar * ev
        else:
            ev_src = ev[:-tau]
            tgt_abs = abs_sar[tau:]
            tgt_sgn = signed_sar[tau:]
            src_sgn = signed_sar[:-tau] * ev[:-tau]

        # cnt[u] = number of event days on u in this aligned slice
        cnt = ev_src.sum(axis=0)  # (N,)
        # sum_abs[v, u] = sum_t abs_sar[t+tau, v] * ev[t, u]
        sum_abs = tgt_abs.T @ ev_src  # (N, N)
        cond_mean = np.divide(sum_abs, cnt[None, :], out=np.zeros((N, N)), where=cnt[None, :] > 0)
        excess = cond_mean - base_abs[:, None]
        # Empirical-Bayes shrinkage
        shrunk = np.maximum(excess, 0.0) * (cnt[None, :] / (cnt[None, :] + shrinkage))

        # Signed directional alignment (only when source shock is observed at tau >= 1, or co-move at tau=0)
        sum_prod = tgt_sgn.T @ src_sgn  # (N, N)
        src_norm = np.sqrt((src_sgn ** 2).sum(axis=0))[None, :]
        tgt_norm = np.sqrt((tgt_sgn ** 2).sum(axis=0))[:, None]
        sgn_corr = np.divide(sum_prod, src_norm * tgt_norm, out=np.zeros((N, N)), where=(src_norm * tgt_norm) > 0)

        better = shrunk > best_score
        best_score = np.where(better, shrunk, best_score)
        best_lag = np.where(better, tau, best_lag)
        best_sign = np.where(better, sgn_corr, best_sign)

    np.fill_diagonal(best_score, 0.0)
    # Normalize spillover score to [0, 1] scale and blend with economic correlation prior
    max_s = float(best_score.max()) if best_score.max() > 0 else 1.0
    score_norm = best_score / max_s
    combined = (1.0 - corr_blend) * score_norm + corr_blend * corr_prior
    np.fill_diagonal(combined, 0.0)

    # Keep top-k strictly positive incoming sources per target v
    order = np.argsort(-combined, axis=1, kind="stable")
    mask = np.zeros((N, N), dtype=bool)
    np.put_along_axis(mask, order[:, :top_k], True, axis=1)
    mask &= combined > 0
    A_raw = combined * mask
    A_norm = normalized(A_raw)
    T_out = np.where(mask, best_lag, 0)
    S_out = np.where(mask, np.where(best_sign != 0, best_sign, corr_prior), 0.0)
    return A_norm, T_out, S_out


def rewire_lag_graph(
    A_norm: np.ndarray,
    T_lag: np.ndarray,
    S_sign: np.ndarray,
    seed: int = 277,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute each recipient's non-self source nodes while preserving exact degree, weight & lag multisets."""
    rng = np.random.default_rng(seed)
    N = A_norm.shape[0]
    A_r = np.zeros_like(A_norm)
    T_r = np.zeros_like(T_lag)
    S_r = np.zeros_like(S_sign)
    for v in range(N):
        pos = np.flatnonzero(A_norm[v] > 0)
        if len(pos) == 0:
            continue
        chosen = rng.permutation(np.flatnonzero(np.arange(N) != v))[:len(pos)]
        A_r[v, chosen] = A_norm[v, pos]
        T_r[v, chosen] = T_lag[v, pos]
        S_r[v, chosen] = S_sign[v, pos]
    return A_r, T_r, S_r


def global_lag_graph(N: int, default_lag: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform non-self global pooling control graph."""
    A = np.ones((N, N), dtype=float)
    np.fill_diagonal(A, 0.0)
    A = normalized(A)
    T = np.full((N, N), default_lag, dtype=np.int32)
    np.fill_diagonal(T, 0)
    S = np.ones((N, N), dtype=float)
    np.fill_diagonal(S, 0.0)
    return A, T, S


def sic_division(sic2: str) -> str:
    """Map 2-digit SEC SIC Major Group to standard US SIC Division (10 macro economic sectors)."""
    try:
        code = int(str(sic2)[:2])
    except Exception:
        return "UNKNOWN"
    if 1 <= code <= 9:
        return "AGRI"
    if 10 <= code <= 14:
        return "MINING_ENERGY"
    if 15 <= code <= 17:
        return "CONSTRUCTION"
    if 20 <= code <= 39:
        # Split Manufacturing into Tech/Elec (35-38), Pharma/Chem (28-29), Industrial/Consumer
        if code in (35, 36, 38):
            return "MFG_TECH_ELEC"
        if code in (28, 29):
            return "MFG_CHEM_PHARMA_OIL"
        return "MFG_INDUSTRIAL_CONS"
    if 40 <= code <= 49:
        return "TRANS_COMM_UTIL"
    if 50 <= code <= 51:
        return "WHOLESALE"
    if 52 <= code <= 59:
        return "RETAIL"
    if 60 <= code <= 67:
        return "FINANCE_REIT"
    if 70 <= code <= 89:
        return "SERVICES_SW"
    return "OTHER"


def sic_industry_graph(
    tickers: list[str],
    sic_map: dict[str, str],
    default_lag: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build official leave-self-out SEC SIC economic industry graph.

    Connects firms sharing the exact 2-digit SIC Major Group (weight 1.0); for singleton
    2-digit groups, falls back to broader SIC economic division (weight 0.5).
    """
    N = len(tickers)
    sic2 = [str(sic_map.get(t, "")).zfill(4)[:2] if sic_map.get(t) else "" for t in tickers]
    div = [sic_division(s) for s in sic2]
    A = np.zeros((N, N), dtype=float)
    for i in range(N):
        # Exact 2-digit SIC peers
        for j in range(N):
            if i != j and sic2[i] and sic2[i] == sic2[j]:
                A[i, j] = 1.0
        # Fallback to SIC division if fewer than 2 exact 2-digit peers
        if A[i].sum() < 2:
            for j in range(N):
                if i != j and div[i] != "UNKNOWN" and div[i] == div[j] and A[i, j] == 0.0:
                    A[i, j] = 0.5
    A_norm = normalized(A)
    T = np.where(A_norm > 0, default_lag, 0).astype(np.int32)
    S = np.where(A_norm > 0, 1.0, 0.0)
    return A_norm, T, S


def lag_aligned_graph_features(
    A_norm: np.ndarray,
    T_lag: np.ndarray,
    S_sign: np.ndarray,
    *,
    ret: np.ndarray,
    sar: np.ndarray,
    ev_8k_mat: np.ndarray,
    ev_8k_earn: np.ndarray,
    ev_news_t1: np.ndarray,
    ev_news_sent: np.ndarray,
    use_lag_alignment: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Build 12 strictly leak-free, lag-aligned graph spillover features at decision moment (t, 09:30 ET).

    Leakage discipline:
    - All price/return/SAR arrays are strictly accessed at <= t-1 (prior close).
    - Event indicators (`ev_8k_mat`, `ev_8k_earn`, `ev_news_t1`, `ev_news_sent`) are anchored
      strictly before `t 09:30 ET`, so index `t` is known pre-open!
    """
    T_days, N = sar.shape
    ret_c = np.nan_to_num(ret, nan=0.0)
    sar_c = np.nan_to_num(sar, nan=0.0)
    abs_sar = np.abs(sar_c)

    # Precompute strictly past (<= t-1) rolling summaries per stock u
    ret_1d_prev = np.vstack([np.zeros((1, N)), ret_c[:-1]])
    ret_5d_prev = np.zeros((T_days, N), dtype=float)
    vol_5d_prev = np.zeros((T_days, N), dtype=float)
    sar_abs_max3 = np.zeros((T_days, N), dtype=float)
    sar_active_5d = np.zeros((T_days, N), dtype=float)
    ev_8k_earn_3d = np.zeros((T_days, N), dtype=float)

    for t in range(1, T_days):
        lo5 = max(0, t - 5)
        lo3 = max(0, t - 3)
        ret_5d_prev[t] = ret_c[lo5:t].sum(axis=0)
        vol_5d_prev[t] = ret_c[lo5:t].std(axis=0)
        sar_abs_max3[t] = abs_sar[lo3:t].max(axis=0)
        z5 = np.abs(sar_c[lo5:t].sum(axis=0)) / np.sqrt(max(1, t - lo5))
        sar_active_5d[t] = (z5 >= 2.0).astype(float)
        # Known pre-open at t: earnings 8-K in [t-3, t]
        ev_8k_earn_3d[t] = (ev_8k_earn[lo3:t + 1].sum(axis=0) > 0).astype(float)

    # 1-8: Standard matrix-multiplied neighbor aggregates
    f_8k_today = ev_8k_mat @ A_norm.T                          # (T, N) known pre-open day t
    f_8k_earn_3d = ev_8k_earn_3d @ A_norm.T                    # (T, N) known pre-open [t-3, t]
    f_news_t1_today = ev_news_t1 @ A_norm.T                    # (T, N) known pre-open day t
    f_news_sent_today = ev_news_sent @ A_norm.T                # (T, N) known pre-open day t
    f_ret_1d = ret_1d_prev @ A_norm.T                          # (T, N) prior close t-1
    f_ret_5d = ret_5d_prev @ A_norm.T                          # (T, N) prior [t-5, t-1]
    f_vol_5d = vol_5d_prev @ A_norm.T                          # (T, N) prior [t-5, t-1]
    f_sar_max3 = sar_abs_max3 @ A_norm.T                       # (T, N) prior [t-3, t-1]
    f_sar_active = sar_active_5d @ A_norm.T                    # (T, N) prior [t-5, t-1]

    # 9-11: Edge-specific lag-aligned channels using T_lag (when use_lag_alignment=True; else fixed lag=1)
    f_ev_lag = np.zeros((T_days, N), dtype=float)
    f_shock_lag_abs = np.zeros((T_days, N), dtype=float)
    f_shock_lag_sgn = np.zeros((T_days, N), dtype=float)

    unique_lags = sorted(set(int(x) for x in np.unique(T_lag))) if use_lag_alignment else [1]
    A_signed = A_norm * np.sign(np.where(S_sign != 0, S_sign, 1.0))

    for tau in unique_lags:
        if use_lag_alignment:
            W_tau = np.where(T_lag == tau, A_norm, 0.0)
            Ws_tau = np.where(T_lag == tau, A_signed, 0.0)
        else:
            W_tau = A_norm
            Ws_tau = A_signed
        if not np.any(W_tau):
            continue
        # Event channel can use lag tau >= 0 (pre-open known at t - tau)
        if tau == 0:
            f_ev_lag += ev_8k_mat @ W_tau.T
        elif tau < T_days:
            f_ev_lag[tau:] += ev_8k_mat[:-tau] @ W_tau.T
        # Realized SAR shock MUST use lag >= 1 (strictly prior close <= t-1)
        s_tau = max(1, tau)
        if s_tau < T_days:
            f_shock_lag_abs[s_tau:] += abs_sar[:-s_tau] @ W_tau.T
            f_shock_lag_sgn[s_tau:] += sar_c[:-s_tau] @ Ws_tau.T

    feats = np.stack([
        f_8k_today,
        f_ev_lag,
        f_8k_earn_3d,
        f_shock_lag_abs,
        f_shock_lag_sgn,
        f_sar_max3,
        f_sar_active,
        f_ret_1d,
        f_ret_5d,
        f_vol_5d,
        f_news_t1_today,
        f_news_sent_today,
    ], axis=2)
    names = [
        "nbr_8k_today",
        "nbr_8k_lag_aligned",
        "nbr_8k_earn_3d",
        "nbr_shock_lag_abs",
        "nbr_shock_lag_signed",
        "nbr_sar_max3",
        "nbr_sar_active_5d",
        "nbr_ret_1d",
        "nbr_ret_5d",
        "nbr_vol_5d",
        "nbr_news_t1_today",
        "nbr_news_sent_today",
    ]
    return feats, names
