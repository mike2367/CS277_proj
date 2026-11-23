"""D1: placebo-calibrated anomaly-interval labels (proposal §2, demo simplification).

Simplifications vs proposal: equal-weight market from the 10 demo tickers only
(no sector term), OLS instead of Huber. Everything else follows the proposal:
120-day estimation window with a 3-day gap, Patell standardisation, ZCAR,
per-stock placebo quantile threshold theta(alpha), run-length ell(alpha) chosen
so placebo expected false intervals per window <= 0.05, H=10 trading days.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data")
H, EST, GAP, ALPHA, M_PLACEBO = 10, 120, 3, 0.05, 2000
RNG = np.random.default_rng(277)

prices = pd.read_parquet(os.path.join(OUT, "prices.parquet"))
events = pd.read_parquet(os.path.join(OUT, "events.parquet"))

P = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index()
TICKERS = list(P.columns)
T, N = P.shape
RET = P.pct_change().to_numpy()              # simple returns, row 0 = NaN
MKT = np.nanmean(RET, axis=1)
CAL = P.index

def zcar_window(s, t0):
    """(ZCAR, SAR, AR) over forward days 1..H for stock s anchored at index t0."""
    lo = t0 - GAP - EST
    if lo < 1 or t0 + H >= T:
        return None
    rs = RET[lo:t0 - GAP, s]; rm = MKT[lo:t0 - GAP]
    ok = ~np.isnan(rs) & ~np.isnan(rm)
    rs, rm = rs[ok], rm[ok]
    if len(rs) < EST * 0.9:
        return None
    beta = np.cov(rs, rm, ddof=0)[0, 1] / np.var(rm)
    alpha = rs.mean() - beta * rm.mean()
    resid = rs - alpha - beta * rm
    s2 = (1.4826 * np.median(np.abs(resid - np.median(resid)))) ** 2  # MAD, Huber-lite
    sxx = np.sum((rm - rm.mean()) ** 2)
    fwd = slice(t0 + 1, t0 + H + 1)
    rm_f = MKT[fwd]
    ar = RET[fwd, s] - (alpha + beta * rm_f)
    sf2 = s2 * (1 + 1 / len(rs) + (rm_f - rm.mean()) ** 2 / sxx)
    sar = ar / np.sqrt(sf2)
    zcar = np.cumsum(sar) / np.sqrt(np.arange(1, H + 1))
    return zcar, sar, ar

def runs(mask):
    """Connected True-runs as (start, end) inclusive."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(idx[::2], idx[1::2] - 1))

# ---------- placebo: per-stock theta and ell ----------
real_days = {s: set() for s in range(N)}
ev_days = events[["ticker", "anchor_date"]].drop_duplicates()
pos = {d: i for i, d in enumerate(CAL)}
for tk, d in ev_days.itertuples(index=False):
    real_days[TICKERS.index(tk)].add(pos[d])

theta, ell, placebo_fpr = {}, {}, {}
ZCAR_PL = {s: [] for s in range(N)}
for s in range(N):
    blocked = set()
    for d in real_days[s]:
        blocked.update(range(d - GAP, d + GAP + 1))   # proposal: +-L=3 around events
    valid = [i for i in range(EST + GAP + 1, T - H - 1) if i not in blocked]
    if len(valid) < 200:   # heavy-news tickers: too few far-from-event days
        valid = list(range(EST + GAP + 1, T - H - 1))
    take = RNG.choice(valid, size=min(M_PLACEBO, len(valid)), replace=False)
    Q = []
    for t0 in take:
        w = zcar_window(s, t0)
        if w is None:
            continue
        ZCAR_PL[s].append(w[0])
        Q.append(np.max(np.abs(w[0])))
    th = np.quantile(Q, 1 - ALPHA)
    theta[s] = th
    hit = [np.abs(z) >= th for z in ZCAR_PL[s]]
    for l in range(1, H + 1):
        exp_false = np.mean([sum(e - st + 1 >= l for st, e in runs(m)) for m in hit])
        if exp_false <= 0.05:
            ell[s] = l
            break
    else:
        ell[s] = H
    placebo_fpr[s] = np.mean([any(e - st + 1 >= ell[s] for st, e in runs(m)) for m in hit])

# ---------- real event labels ----------
rows = []
# representative event of the day: highest-confidence typed event (fallback any)
day_events = (events.sort_values(["confidence"], ascending=False)
              .groupby(["ticker", "anchor_date"], sort=False)
              .agg(is_strong=("is_strong", "any"), n_items=("canonical_id", "size"),
                   title=("title", "first"), canonical_id=("canonical_id", "first"),
                   event_type=("event_type", "first"), event_code=("event_code", "first"),
                   scope=("scope", "first")))
for (tk, anch), g in day_events.iterrows():
    s = TICKERS.index(tk); t0 = pos.get(anch)
    if t0 is None:
        continue
    strong = bool(g["is_strong"]); cid = g["canonical_id"]; title = g["title"]
    w = zcar_window(s, t0)
    if w is None:
        continue
    zcar, sar, ar = w
    mask = np.abs(zcar) >= theta[s]
    iv = next(((st, e) for st, e in runs(mask) if e - st + 1 >= ell[s]), None)
    overlap = any(abs(t0 - d) <= GAP and d != t0 for d in real_days[s])
    if iv is None:
        rows.append((tk, anch, cid, title, strong, overlap, None, None, 0, 0,
                     np.nan, np.nan, g["event_type"], g["event_code"], g["scope"]))
    else:
        st, e = iv
        sl = slice(st, e + 1)
        icar = ar[sl].sum()
        rows.append((tk, anch, cid, title, strong, overlap, st + 1, e + 1,
                     np.sign(icar), 1, np.max(np.abs(zcar[sl])), icar,
                     g["event_type"], g["event_code"], g["scope"]))

labels = pd.DataFrame(rows, columns=[
    "ticker", "anchor_date", "canonical_id", "title", "is_strong", "overlap",
    "T_on", "T_off", "R", "delta", "v_peak", "ICAR",
    "event_type", "event_code", "scope"])
labels.to_parquet(os.path.join(OUT, "labels.parquet"))

stats = pd.DataFrame({
    "ticker": TICKERS,
    "theta": [theta[s] for s in range(N)],
    "ell": [ell[s] for s in range(N)],
    "placebo_fpr": [placebo_fpr[s] for s in range(N)],
})
stats.to_csv(os.path.join(OUT, "placebo_stats.csv"), index=False)

clean = labels[~labels["overlap"]]
print(stats.to_string(index=False))
print(f"\nplacebo FPR: mean={stats['placebo_fpr'].mean():.3f} (target ~{ALPHA})")
print(f"labels: {len(labels)} events, detection rate (clean): {clean['delta'].mean():.3f}")
print(f"detection rate strong/clean: {clean[clean['is_strong']]['delta'].mean():.3f}")
print(f"overlap-flagged share: {labels['overlap'].mean():.3f}")
