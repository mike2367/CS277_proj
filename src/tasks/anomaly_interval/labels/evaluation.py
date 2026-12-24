"""Unified scoring implementation for anomaly-interval forecasting benchmarks.

Provides:
- Proper occurrence losses & ranking scores (`brier`, `log_loss`, `ap`, `auroc`)
- Conditional hurdle metrics (`conditional_joint_nll`, `censored_duration_nll`, `intensity_crps`)
- Range-based Precision / Recall / F1 (Tatbul et al., NeurIPS 2018), Interval IoU, Onset/Offset MAE
- 3-class Direction Macro-F1 (-1 / 0 / +1) & conditional direction accuracy / AUROC
- Event-level affected-set Precision / Recall / F1
- Chronological block-bootstrap paired confidence intervals and p-values
"""
from __future__ import annotations

import numpy as np

try:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
except ImportError:
    def log_loss(y_true, y_pred, labels=(0, 1)):
        y = np.asarray(y_true, dtype=float)
        p = np.clip(np.asarray(y_pred, dtype=float), 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    def average_precision_score(y_true, y_score):
        y = np.asarray(y_true, dtype=int)
        s = np.asarray(y_score, dtype=float)
        n_pos = int(y.sum())
        if n_pos == 0:
            return 0.0
        order = np.argsort(-s, kind="mergesort")
        y_ord = y[order]
        tp = np.cumsum(y_ord)
        prec = tp / np.arange(1, len(y_ord) + 1)
        return float(prec[y_ord == 1].sum() / n_pos)

    def roc_auc_score(y_true, y_score):
        y = np.asarray(y_true, dtype=int)
        s = np.asarray(y_score, dtype=float)
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        # Average ties
        s_ord = s[order]
        i = 0
        n = len(s_ord)
        while i < n:
            j = i + 1
            while j < n and s_ord[j] == s_ord[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
            i = j
        sum_pos = ranks[y == 1].sum()
        return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def discrete_crps(probability, support, actual):
    probability = np.asarray(probability)
    support = np.asarray(support)
    first = (probability * np.abs(support[None, :] - np.asarray(actual)[:, None])).sum(axis=1)
    distances = np.abs(support[:, None] - support[None, :])
    return first - 0.5 * np.einsum("ni,ij,nj->n", probability, distances, probability)


def conditional_metrics(rows, prediction):
    hit = rows.delta.eq(1).to_numpy()
    positive = rows.loc[hit]
    if not hit.any():
        return {
            k: float("nan")
            for k in ("conditional_joint_nll", "censored_duration_nll", "intensity_crps")
        }
    joint = prediction["joint"][hit]
    duration = prediction["duration"][hit]
    state = (positive.T_on.to_numpy(int) - 1) * 2 + (positive.R.to_numpy() > 0)
    mass = joint[np.arange(len(positive)), state.astype(int)]
    observed = positive.duration.to_numpy(int)
    survival = (duration * (np.arange(1, 12) >= observed[:, None])).sum(axis=1)
    point = duration[np.arange(len(positive)), observed - 1]
    likelihood = np.where(positive.right_censored.to_numpy(bool), survival, point)
    return {
        "conditional_joint_nll": float(-np.log(np.clip(mass, 1e-12, 1)).mean()),
        "censored_duration_nll": float(-np.log(np.clip(likelihood, 1e-12, 1)).mean()),
        "intensity_crps": float(
            discrete_crps(prediction["intensity"][hit], prediction["support"], positive.v_peak).mean()
        ),
    }


def score(rows, probability, prediction=None, rank_only=False):
    """Proper losses and ranking scores on one chronological split."""
    y = rows.delta.to_numpy(int)
    probability = np.asarray(probability, dtype=float)
    if not rank_only:
        probability = np.clip(probability, 1e-9, 1 - 1e-9)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "brier": float("nan") if rank_only else float(np.mean((probability - y) ** 2)),
        "log_loss": float("nan") if rank_only else float(log_loss(y, probability, labels=[0, 1])),
        "ap": float(average_precision_score(y, probability)),
        "auroc": float(roc_auc_score(y, probability)),
        **(conditional_metrics(rows, prediction) if prediction is not None else {}),
    }


def range_based_f1(
    true_intervals: list[tuple[int, int] | None],
    pred_intervals: list[tuple[int, int] | None],
    alpha: float = 0.0,
) -> dict[str, float]:
    """Range-based Precision/Recall/F1 (Tatbul et al., NeurIPS 2018) + Interval IoU & Endpoint MAE.

    Each element is either `(T_on, T_off)` (inclusive 1-indexed) or `None` (no anomaly).
    Under flat positional weighting with existence reward `alpha` in [0, 1]:
      recall_i    = alpha * I(overlap > 0) + (1 - alpha) * (overlap / len_true)
      precision_i = overlap / len_pred
    """
    rec_scores: list[float] = []
    prec_scores: list[float] = []
    ious: list[float] = []
    onset_errs: list[float] = []
    offset_errs: list[float] = []

    for tr, pr in zip(true_intervals, pred_intervals):
        if tr is not None:
            t_on, t_off = int(tr[0]), int(tr[1])
            t_len = max(1, t_off - t_on + 1)
            if pr is None:
                rec_scores.append(0.0)
            else:
                p_on, p_off = int(pr[0]), int(pr[1])
                ov = max(0, min(t_off, p_off) - max(t_on, p_on) + 1)
                rec = alpha * (1.0 if ov > 0 else 0.0) + (1.0 - alpha) * (ov / t_len)
                rec_scores.append(rec)
                union = t_len + max(1, p_off - p_on + 1) - ov
                ious.append(ov / union if union > 0 else 0.0)
                onset_errs.append(abs(p_on - t_on))
                offset_errs.append(abs(p_off - t_off))
        if pr is not None:
            p_on, p_off = int(pr[0]), int(pr[1])
            p_len = max(1, p_off - p_on + 1)
            if tr is None:
                prec_scores.append(0.0)
            else:
                t_on, t_off = int(tr[0]), int(tr[1])
                ov = max(0, min(t_off, p_off) - max(t_on, p_on) + 1)
                prec_scores.append(ov / p_len)

    r = float(np.mean(rec_scores)) if rec_scores else float("nan")
    p = float(np.mean(prec_scores)) if prec_scores else float("nan")
    f1 = (2.0 * p * r / (p + r)) if (np.isfinite(p) and np.isfinite(r) and (p + r) > 0) else 0.0
    return {
        "range_precision": p,
        "range_recall": r,
        "range_f1": float(f1),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "onset_mae": float(np.mean(onset_errs)) if onset_errs else float("nan"),
        "offset_mae": float(np.mean(offset_errs)) if offset_errs else float("nan"),
    }


def direction_metrics(
    y_dir: np.ndarray,
    p_pos_given_hit: np.ndarray,
    p_hit: np.ndarray,
    hit_threshold: float | None = None,
) -> dict[str, float]:
    """3-class Macro-F1 (-1, 0, +1) plus conditional direction accuracy & AUROC on delta=1."""
    y = np.asarray(y_dir, dtype=int)
    p_pos = np.clip(np.asarray(p_pos_given_hit, dtype=float), 1e-9, 1.0 - 1e-9)
    p_occ = np.clip(np.asarray(p_hit, dtype=float), 1e-9, 1.0 - 1e-9)

    if hit_threshold is None:
        # Prevalence-matched threshold if caller did not supply validation-tuned threshold
        prev = float((y != 0).mean())
        hit_threshold = float(np.quantile(p_occ, max(0.0, 1.0 - prev))) if 0.0 < prev < 1.0 else 0.5

    pred_3 = np.where(p_occ >= hit_threshold, np.where(p_pos >= 0.5, 1, -1), 0)
    f1s = []
    for cls in (-1, 0, 1):
        tp = int(((y == cls) & (pred_3 == cls)).sum())
        fp = int(((y != cls) & (pred_3 == cls)).sum())
        fn = int(((y == cls) & (pred_3 != cls)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)

    hit = y != 0
    if hit.sum() >= 2 and len(np.unique(y[hit])) == 2:
        y_bin = (y[hit] > 0).astype(int)
        cond_acc = float(((p_pos[hit] >= 0.5).astype(int) == y_bin).mean())
        cond_auc = float(roc_auc_score(y_bin, p_pos[hit]))
        cond_brier = float(np.mean((p_pos[hit] - y_bin) ** 2))
    else:
        cond_acc = cond_auc = cond_brier = float("nan")

    return {
        "dir_macro_f1": float(np.mean(f1s)),
        "dir_cond_acc": cond_acc,
        "dir_cond_auroc": cond_auc,
        "dir_cond_brier": cond_brier,
    }


def affected_set_metrics(
    true_sets: list[set[str]],
    pred_sets: list[set[str]],
) -> dict[str, float]:
    """Event-level affected-stock set Precision, Recall, and F1 (micro and macro)."""
    tp_sum = fp_sum = fn_sum = 0
    f1_macro_list: list[float] = []
    for tr, pr in zip(true_sets, pred_sets):
        tp = len(tr & pr)
        fp = len(pr - tr)
        fn = len(tr - pr)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        if len(tr) > 0 or len(pr) > 0:
            denom = 2 * tp + fp + fn
            f1_macro_list.append((2.0 * tp / denom) if denom > 0 else 0.0)
    p_mic = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    r_mic = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    f1_mic = (2.0 * p_mic * r_mic / (p_mic + r_mic)) if (p_mic + r_mic) > 0 else 0.0
    return {
        "set_micro_precision": float(p_mic),
        "set_micro_recall": float(r_mic),
        "set_micro_f1": float(f1_mic),
        "set_macro_f1": float(np.mean(f1_macro_list)) if f1_macro_list else float("nan"),
        "n_events": len(true_sets),
    }


def block_bootstrap_diff(
    dates: np.ndarray,
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_base: np.ndarray,
    metric: str = "ap",
    block_days: int = 20,
    n_boot: int = 500,
    seed: int = 277,
) -> dict[str, float]:
    """Paired 20-trading-day chronological block bootstrap for (metric(model) - metric(base))."""
    uniq_days = np.sort(np.unique(dates))
    day_to_idx = {d: i for i, d in enumerate(uniq_days)}
    day_idx = np.array([day_to_idx[d] for d in dates])
    blocks = [np.flatnonzero((day_idx >= s) & (day_idx < s + block_days))
              for s in range(0, len(uniq_days), block_days)]
    blocks = [b for b in blocks if len(b) > 0]
    if not blocks:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_val": float("nan")}

    def _eval(idx):
        y = y_true[idx]
        pm = p_model[idx]
        pb = p_base[idx]
        if metric == "ap":
            if y.sum() == 0:
                return float("nan")
            return average_precision_score(y, pm) - average_precision_score(y, pb)
        if metric == "auroc":
            if y.sum() == 0 or y.sum() == len(y):
                return float("nan")
            return roc_auc_score(y, pm) - roc_auc_score(y, pb)
        if metric == "brier":
            return float(np.mean((pm - y) ** 2) - np.mean((pb - y) ** 2))
        raise ValueError(f"Unsupported metric: {metric}")

    point = _eval(np.arange(len(y_true)))
    rng = np.random.default_rng(seed)
    diffs = []
    n_blocks = len(blocks)
    for _ in range(n_boot):
        pick = rng.integers(0, n_blocks, size=n_blocks)
        sample = np.concatenate([blocks[i] for i in pick])
        v = _eval(sample)
        if np.isfinite(v):
            diffs.append(v)
    if not diffs:
        return {"diff": float(point), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_val": float("nan")}
    arr = np.asarray(diffs)
    p_two = 2.0 * (1 + min(np.sum(arr <= 0.0), np.sum(arr >= 0.0))) / (len(arr) + 1)
    return {
        "diff": float(point),
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "p_val": min(1.0, p_two),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> dict[str, object]:
    """Expected Calibration Error (ECE) with quantile bins + reliability curve arrays."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-9, 1.0 - 1e-9)
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return {"ece": float(abs(y.mean() - p.mean())), "bin_pred": [float(p.mean())], "bin_true": [float(y.mean())]}
    bins = np.searchsorted(edges[1:-1], p, side="right")
    ece = 0.0
    bin_pred, bin_true, bin_n = [], [], []
    n = len(y)
    for b in range(len(edges) - 1):
        m = bins == b
        if not np.any(m):
            continue
        pm = float(p[m].mean())
        ym = float(y[m].mean())
        cnt = int(m.sum())
        ece += (cnt / n) * abs(pm - ym)
        bin_pred.append(pm)
        bin_true.append(ym)
        bin_n.append(cnt)
    return {"ece": float(ece), "bin_pred": bin_pred, "bin_true": bin_true, "bin_n": bin_n}


def survival_onset_metrics(
    delta: np.ndarray,
    t_on: np.ndarray,
    cif_all: np.ndarray,
    horizon: int = 10,
) -> dict[str, float]:
    """Time-dependent Concordance Index (C-index) & Integrated Brier Score (IBS) for onset survival.

    Parameters
    ----------
    delta : (N,) binary event indicator (1 = anomaly onset observed in 1..H, 0 = right-censored at H).
    t_on  : (N,) integer onset day in 1..H when delta=1 (ignored when delta=0).
    cif_all : (N, H) predicted cumulative incidence P(T_on <= k | X) for k=1..H.
    """
    d = np.asarray(delta, dtype=int)
    t = np.where(d == 1, np.clip(np.asarray(t_on, dtype=int), 1, horizon), horizon + 1)
    cif = np.clip(np.asarray(cif_all, dtype=float), 1e-9, 1.0 - 1e-9)

    # Integrated Brier Score across horizons k = 1..H (administrative censoring at H -> no IPCW loss inside 1..H)
    briers = []
    for k in range(1, horizon + 1):
        yk = ((d == 1) & (t <= k)).astype(float)
        briers.append(float(np.mean((cif[:, k - 1] - yk) ** 2)))
    ibs = float(np.mean(briers))

    # Time-dependent C-index: compare risk at event time t_i across comparable pairs (t_i < t_j)
    # Vectorized exact calculation over observed events (fast even for N=50,000 via stratified sampling if huge)
    ev_idx = np.flatnonzero(d == 1)
    if len(ev_idx) == 0:
        return {"c_index": float("nan"), "ibs": ibs, "brier_h1": briers[0], "brier_h5": briers[min(4, horizon - 1)], "brier_h10": briers[-1]}
    rng = np.random.default_rng(277)
    if len(ev_idx) > 2500:
        ev_idx = rng.choice(ev_idx, size=2500, replace=False)
    # Subsample comparator pool if N > 8000 for speed (unbiased Monte-Carlo C-index, SE < 0.001)
    pool = np.arange(len(d)) if len(d) <= 8000 else rng.choice(len(d), size=8000, replace=False)
    t_pool = t[pool]
    concordant = 0.0
    comparable = 0.0
    for i in ev_idx:
        ti = t[i]
        comp = t_pool > ti
        if not np.any(comp):
            continue
        ri = cif[i, ti - 1]
        rj = cif[pool[comp], ti - 1]
        concordant += float(np.sum(ri > rj) + 0.5 * np.sum(ri == rj))
        comparable += float(np.sum(comp))
    c_index = float(concordant / comparable) if comparable > 0 else float("nan")
    return {
        "c_index": c_index,
        "ibs": ibs,
        "brier_h1": briers[0],
        "brier_h5": briers[min(4, horizon - 1)],
        "brier_h10": briers[-1],
    }


def risk_alert_utility(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    abs_icar: np.ndarray,
    budgets: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict[str, float]:
    """Economic risk-warning utility at fixed alert budgets (Top-k% predicted risk days).

    Measures:
    - `recall_at_5pct` / `10pct` / `20pct`: share of realized anomalies flagged in top-k% risk budget
    - `tail_loss_capture_at_5pct` / `10pct`: share of total realized extreme |ICAR| magnitude captured
    - `lift_at_5pct`: anomaly rate in top-5% alerts divided by base rate
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    mag = np.where(y == 1, np.nan_to_num(np.abs(abs_icar), nan=0.0), 0.0)
    n = len(y)
    tot_pos = max(1, int(y.sum()))
    tot_mag = float(mag.sum()) if mag.sum() > 0 else 1.0
    base_rate = float(y.mean()) if y.mean() > 0 else 1e-9

    order = np.argsort(-p, kind="mergesort")
    out: dict[str, float] = {}
    for b in budgets:
        k = max(1, int(round(b * n)))
        top = order[:k]
        pct = int(round(b * 100))
        rec = float(y[top].sum() / tot_pos)
        cap = float(mag[top].sum() / tot_mag)
        prec = float(y[top].mean())
        out[f"recall_at_{pct}pct"] = rec
        out[f"precision_at_{pct}pct"] = prec
        out[f"lift_at_{pct}pct"] = prec / base_rate
        out[f"tail_capture_at_{pct}pct"] = cap
    return out

