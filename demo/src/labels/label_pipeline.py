"""D1: placebo-calibrated anomaly-interval labels (proposal §2, demo simplification).

Fixes over the midterm prototype (pass `--legacy` to reproduce the old delayed/unfiltered numbers):
1. Inclusive forward window (`slice(t0, t0 + H)`): includes first tradable session `t0`
   after news publication instead of discarding day-0 announcement shock.
2. Material-event-only placebo exclusion: blocks +-L days around material typed events
   (`event_code != "Z0"`) instead of every daily noise mention so heavy-news tickers retain
   clean quiet days rather than falling back to all trading days.
3. Train-only calibration (`<= 2019-12-31`): prevents 2020-2021 volatility look-ahead.
4. Dual-threshold hysteresis (`delta_hyst`) and unsigned volatility channel (`delta_vol`),
   plus stratified materiality-tier lift diagnostics (Tier 1 vs Tier 2 vs Tier 3 Z0 vs Quiet).
"""
import argparse
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data")
H, EST, GAP, ALPHA, M_PLACEBO = 10, 120, 3, 0.05, 2000
TRAIN_END = pd.Timestamp("2019-12-31")
TIER1_CODES = frozenset({"C1", "C2", "C3", "C4", "M1", "M2", "R1", "R2", "K1", "K2"})
TIER2_CODES = frozenset({"C5", "C6", "M3", "R3", "K3", "F1", "F2", "G1", "O1", "O2", "P1"})


def classify_materiality(code):
    if code in TIER1_CODES:
        return "tier1_material"
    if code in TIER2_CODES:
        return "tier2_corporate"
    return "tier3_noise_z0"


def runs(mask):
    """Connected True-runs as (start, end) inclusive."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0]))))
    return list(zip(idx[::2], idx[1::2] - 1))


def runs_hysteresis(abs_vals, th_high, th_low, min_len=2):
    low = min(float(th_low), float(th_high))
    return [
        (st, e)
        for st, e in runs(abs_vals >= low)
        if (e - st + 1) >= min_len and float(np.max(abs_vals[st:e + 1])) >= th_high
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true",
                    help="Reproduce midterm delayed t0+1..t0+H & unfiltered full-calendar placebo")
    args = ap.parse_args()

    inclusive = not args.legacy
    train_only = not args.legacy
    material_only_placebo = not args.legacy
    offset = 0 if inclusive else 1
    rng = np.random.default_rng(277)

    prices = pd.read_parquet(os.path.join(OUT, "prices.parquet"))
    events = pd.read_parquet(os.path.join(OUT, "events.parquet"))

    P = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    TICKERS = list(P.columns)
    T, N = P.shape
    RET = P.pct_change().to_numpy()
    MKT = np.nanmean(RET, axis=1)
    CAL = P.index

    def zcar_window(s, t0):
        lo = t0 - GAP - EST
        if lo < 1 or (t0 + offset + H) > T:
            return None
        rs = RET[lo:t0 - GAP, s]
        rm = MKT[lo:t0 - GAP]
        ok = ~np.isnan(rs) & ~np.isnan(rm)
        rs, rm = rs[ok], rm[ok]
        if len(rs) < EST * 0.9:
            return None
        beta = np.cov(rs, rm, ddof=0)[0, 1] / np.var(rm)
        alpha = rs.mean() - beta * rm.mean()
        resid = rs - alpha - beta * rm
        s2 = (1.4826 * np.median(np.abs(resid - np.median(resid)))) ** 2
        sxx = np.sum((rm - rm.mean()) ** 2)
        fwd = slice(t0 + offset, t0 + offset + H)
        rm_f = MKT[fwd]
        ar = RET[fwd, s] - (alpha + beta * rm_f)
        sf2 = s2 * (1 + 1 / len(rs) + (rm_f - rm.mean()) ** 2 / sxx)
        sar = ar / np.sqrt(sf2)
        denom = np.sqrt(np.arange(1, H + 1))
        zcar = np.cumsum(sar) / denom
        abs_zcar = np.cumsum(np.abs(sar)) / denom
        return zcar, abs_zcar, sar, ar

    # ---------- placebo: per-stock theta and ell ----------
    pos = {d: i for i, d in enumerate(CAL)}
    ev_block = events
    if material_only_placebo and "event_code" in events.columns:
        mat = events[events["event_code"].notna() & (events["event_code"] != "Z0")]
        if len(mat):
            ev_block = mat
    ev_days = ev_block[["ticker", "anchor_date"]].drop_duplicates()
    real_days = {s: set() for s in range(N)}
    for tk, d in ev_days.itertuples(index=False):
        if tk in TICKERS and d in pos:
            real_days[TICKERS.index(tk)].add(pos[d])

    max_t0 = T - offset - H
    if train_only and isinstance(CAL, pd.DatetimeIndex):
        train_pos = int(np.searchsorted(CAL, TRAIN_END, side="right"))
        train_max = train_pos - offset - H
        if train_max >= EST + GAP + 1:
            max_t0 = min(max_t0, train_max)
    all_valid = list(range(EST + GAP + 1, max_t0 + 1))
    min_valid = min(200, max(30, len(all_valid) // 2)) if train_only else 200

    theta, theta_low, ell, placebo_fpr, placebo_src = {}, {}, {}, {}, {}
    theta_vol, ell_vol, placebo_vol_fpr = {}, {}, {}
    ZCAR_PL = {s: [] for s in range(N)}
    for s in range(N):
        blocked = set()
        for d in real_days[s]:
            blocked.update(range(d - GAP, d + GAP + 1))
        clean_valid = [i for i in all_valid if i not in blocked]
        if len(clean_valid) >= min_valid:
            valid = clean_valid
            placebo_src[s] = "quiet_clean"
        else:
            valid = all_valid
            placebo_src[s] = "all_fallback"
        take = rng.choice(valid, size=min(M_PLACEBO, len(valid)), replace=False)
        Q, Qv, Zv_list = [], [], []
        for t0 in take:
            w = zcar_window(s, t0)
            if w is None:
                continue
            ZCAR_PL[s].append(w[0])
            Zv_list.append(w[1])
            Q.append(np.max(np.abs(w[0])))
            Qv.append(np.max(w[1]))
        th = float(np.quantile(Q, 1 - ALPHA))
        th_l = min(float(np.quantile(np.abs(ZCAR_PL[s]), 0.85)), th)
        theta[s], theta_low[s] = th, th_l
        hit = [np.abs(z) >= th for z in ZCAR_PL[s]]
        for l in range(1, H + 1):
            exp_false = np.mean([sum(e - st + 1 >= l for st, e in runs(m)) for m in hit])
            if exp_false <= 0.05:
                ell[s] = max(l, 2)
                break
        else:
            ell[s] = H
        placebo_fpr[s] = float(np.mean([any(e - st + 1 >= ell[s] for st, e in runs(m)) for m in hit]))

        th_v = float(np.quantile(Qv, 1 - ALPHA))
        theta_vol[s] = th_v
        hit_v = [zv >= th_v for zv in Zv_list]
        for l in range(1, H + 1):
            exp_v = np.mean([sum(e - st + 1 >= l for st, e in runs(m)) for m in hit_v])
            if exp_v <= 0.05:
                ell_vol[s] = max(l, 2)
                break
        else:
            ell_vol[s] = H
        placebo_vol_fpr[s] = float(np.mean([any(e - st + 1 >= ell_vol[s] for st, e in runs(m)) for m in hit_v]))

    # ---------- real event labels ----------
    rows = []
    day_events = (
        events.sort_values(["confidence"], ascending=False)
        .groupby(["ticker", "anchor_date"], sort=False)
        .agg(
            is_strong=("is_strong", "any"),
            n_items=("canonical_id", "size"),
            title=("title", "first"),
            canonical_id=("canonical_id", "first"),
            event_type=("event_type", "first"),
            event_code=("event_code", "first"),
            scope=("scope", "first"),
        )
    )
    for (tk, anch), g in day_events.iterrows():
        s = TICKERS.index(tk)
        t0 = pos.get(anch)
        if t0 is None:
            continue
        w = zcar_window(s, t0)
        if w is None:
            continue
        zcar, abs_zcar, sar, ar = w
        abs_z = np.abs(zcar)
        iv = next(((st, e) for st, e in runs(abs_z >= theta[s]) if e - st + 1 >= ell[s]), None)
        hyst_hit = int(len(runs_hysteresis(abs_z, theta[s], theta_low[s], min_len=ell[s])) > 0)
        vol_hit = int(any(e - st + 1 >= ell_vol[s] for st, e in runs(abs_zcar >= theta_vol[s])))
        overlap = any(abs(t0 - d) <= GAP and d != t0 for d in real_days[s])
        tier = classify_materiality(g["event_code"])
        if iv is None:
            rows.append((
                tk, anch, g["canonical_id"], g["title"], bool(g["is_strong"]), overlap,
                None, None, 0, 0, np.nan, np.nan,
                g["event_type"], g["event_code"], g["scope"], tier, hyst_hit, vol_hit,
            ))
        else:
            st, e = iv
            sl = slice(st, e + 1)
            icar = float(ar[sl].sum())
            rows.append((
                tk, anch, g["canonical_id"], g["title"], bool(g["is_strong"]), overlap,
                st + 1, e + 1, np.sign(icar), 1, float(np.max(abs_z[sl])), icar,
                g["event_type"], g["event_code"], g["scope"], tier, hyst_hit, vol_hit,
            ))

    labels = pd.DataFrame(rows, columns=[
        "ticker", "anchor_date", "canonical_id", "title", "is_strong", "overlap",
        "T_on", "T_off", "R", "delta", "v_peak", "ICAR",
        "event_type", "event_code", "scope", "materiality_tier", "delta_hyst", "delta_vol",
    ])
    labels.to_parquet(os.path.join(OUT, "labels.parquet"))

    stats = pd.DataFrame({
        "ticker": TICKERS,
        "theta": [theta[s] for s in range(N)],
        "theta_low": [theta_low[s] for s in range(N)],
        "ell": [ell[s] for s in range(N)],
        "placebo_fpr": [placebo_fpr[s] for s in range(N)],
        "placebo_vol_fpr": [placebo_vol_fpr[s] for s in range(N)],
        "placebo_source": [placebo_src[s] for s in range(N)],
    })
    stats.to_csv(os.path.join(OUT, "placebo_stats.csv"), index=False)

    base_fpr = stats["placebo_fpr"].mean()
    print(stats.to_string(index=False))
    print(f"\nmode: {'LEGACY' if args.legacy else 'FIXED (inclusive + train-only + material-placebo)'}")
    print(f"placebo FPR: mean={base_fpr:.4f} (target ~{ALPHA}), vol_fpr={stats['placebo_vol_fpr'].mean():.4f}")
    for tier in ("tier3_noise_z0", "tier2_corporate", "tier1_material"):
        sub = labels[labels["materiality_tier"] == tier]
        if len(sub):
            rate = sub["delta"].mean()
            print(f"  {tier:16s}: n={len(sub):5d}, rate={rate:.4f} (lift={rate/base_fpr:.2f}x), "
                  f"hyst={sub['delta_hyst'].mean():.4f}, vol={sub['delta_vol'].mean():.4f}")


if __name__ == "__main__":
    main()
