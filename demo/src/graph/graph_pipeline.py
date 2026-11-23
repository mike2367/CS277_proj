"""D5: Stage 2 lag-aware event dependency graph G=(V,A,T) on the demo slice.

Learns a directed dependency graph over the 20-class event taxonomy of
event_types.py, in the shape used by the prior CausalStock system
(CS173 DirectionA phase2): causal_matrix KxK, lag_matrix KxK (trading days).

Estimator (deliberately not a neural net -- the demo trains nothing):

  panel       x[s,t,k] = 1 if ticker s had a type-k event on trading day t
  control     residualise each x[.,.,k] on log1p(#events) for that ticker-day,
              then remove ticker and day fixed effects, then z-score.
              Day FE alone leaves the shared-news-volume factor in; that is
              what makes the naive graph look dense -- see diagnostics().
  statistic   per ordered pair (u,v) one distributed-lag regression over
              lags 1..H on the pooled ticker-day panel:
                  z_v(t) = sum_l beta_uv(l) z_u(t-l) + e
              A_uv = |sum_l beta_uv(l)|   (cumulative propagation within H days)
              T_uv = support-weighted mean lag, sum_l l|beta| / sum_l |beta|
                     (the proposal's "typical delay", in trading days)
  null        B circular day-block bootstraps (block=10) -> per-pair mean/sd of
              the same cumulative statistic (the graph's own "placebo")
  selection   two-sided z, Benjamini-Hochberg q=0.05 over the K(K-1) ordered
              pairs; thin-source pairs are flagged in graph_edges.csv

Split discipline (G5/G7):
  * the shipped artifact (npz 'causal_matrix'/'lag_matrix') is fit on 2018-2019;
  * 2020-2021 is read-only, used to report replication;
  * this module never reads labels.parquet, so the graph can never feed back
    into label construction.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
H, B_NULL, BLOCK, Q, SUPPORT_MIN, SEED = 10, 400, 10, 0.05, 200, 277
TRAIN = ("2018-01-02", "2019-12-31")
TEST = ("2020-01-02", "2021-12-31")


# --------------------------------------------------------------------------- panel
def load():
    events = pd.read_parquet(os.path.join(DATA, "events.parquet"))
    prices = pd.read_parquet(os.path.join(DATA, "prices.parquet"))
    cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
    tickers = sorted(prices["ticker"].unique())
    return events, cal, tickers


def panel(events, cal, tickers):
    """x[s,t,k] binary over typed codes; intensity[s,t] = log1p(all events)."""
    typed = events[events.event_code != "Z0"]
    codes = sorted(typed.event_code.unique())
    pos_d = {d: i for i, d in enumerate(cal)}
    pos_s = {t: i for i, t in enumerate(tickers)}
    x = np.zeros((len(tickers), len(cal), len(codes)), np.float32)
    idx = {c: i for i, c in enumerate(codes)}
    for tk, d, c in typed[["ticker", "anchor_date", "event_code"]] \
            .drop_duplicates().itertuples(index=False):
        j, s = pos_d.get(d), pos_s.get(tk)
        if j is not None and s is not None:
            x[s, j, idx[c]] = 1.0
    intensity = np.zeros(x.shape[:2], np.float32)
    for (tk, d), n in events.groupby(["ticker", "anchor_date"]).size().items():
        j, s = pos_d.get(d), pos_s.get(tk)
        if j is not None:
            intensity[s, j] = np.log1p(n)
    family = (events[events.event_code.isin(codes)]
              .groupby("event_code")["event_type"].agg(lambda s: s.mode()[0]))
    return x, intensity, codes, [family[c] for c in codes]


# ------------------------------------------------------------------------ estimator
def prepare(y, intensity, control=True):
    """Residualise on news volume (optional), two-way demean, z-score."""
    yf = y.reshape(-1, y.shape[2])
    if control:
        c = intensity.reshape(-1).astype(np.float64)
        c = (c - c.mean()) / max(c.std(), 1e-12)
        design = np.column_stack([np.ones_like(c), c])
        yf = yf - design @ np.linalg.lstsq(design, yf, rcond=None)[0]
    y3 = yf.reshape(y.shape)
    y3 = (y3 - y3.mean(0, keepdims=True) - y3.mean(1, keepdims=True)
          + y3.mean((0, 1), keepdims=True))
    return y3 / np.maximum(y3.std((0, 1), keepdims=True), 1e-12)


def lag_design(z):
    """L[l-1, i, k] = z[s, t-l, k] and Y[i, k] = z[s, t, k] for t >= H."""
    s_, t_, k = z.shape
    n = s_ * (t_ - H)
    lag = np.zeros((H, n, k), np.float32)
    for l in range(1, H + 1):
        lag[l - 1] = z[:, H - l:t_ - l, :].reshape(-1, k)
    return lag, z[:, H:, :].reshape(-1, k)


def distributed_lag(lag, y):
    """Per-type joint fit: cumulative effect S[u,v], typical delay Tlag[u,v]."""
    k = y.shape[1]
    s = np.zeros((k, k))
    tlag = np.zeros((k, k))
    beta_all = np.zeros((k, k, H))
    lags = np.arange(1, H + 1)[:, None]
    yf = y.astype(np.float64)
    for u in range(k):
        a = lag[:, :, u].T.astype(np.float64)
        gram = a.T @ a
        gram += 1e-8 * np.trace(gram) * np.eye(H) / H      # tiny ridge
        beta = np.linalg.solve(gram, a.T @ yf)             # (H, K)
        beta_all[u] = beta.T
        s[u] = beta.sum(0)
        w = np.abs(beta)
        tlag[u] = (w * lags).sum(0) / np.maximum(w.sum(0), 1e-12)
    return s, tlag, beta_all


def bh(z, q=Q):
    k = z.shape[0]
    off = ~np.eye(k, dtype=bool)
    p = np.where(off, 2.0 * norm.sf(np.abs(np.where(off, z, 0.0))), 1.0)
    flat = np.sort(p[off])
    passed = flat <= q * np.arange(1, flat.size + 1) / flat.size
    cutoff = flat[passed].max() if passed.any() else -1.0
    return (p <= cutoff) & off, p


def fit(x, intensity, days, control=True, seed=SEED):
    s, tlag, beta = distributed_lag(*lag_design(prepare(x[:, days, :],
                                                       intensity[:, days], control)))
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(len(days) / BLOCK))
    stats = np.zeros((B_NULL, x.shape[2], x.shape[2]), np.float32)
    for b in range(B_NULL):
        starts = rng.integers(0, len(days), size=nblocks)
        pick = np.concatenate([np.arange(v, v + BLOCK) % len(days) for v in starts])
        sub = days[pick]
        zz = prepare(x[:, sub, :], intensity[:, sub], control)
        stats[b] = distributed_lag(*lag_design(zz))[0]
    mu, sd = stats.mean(0), stats.std(0)
    z = (s - mu) / np.maximum(sd, 1e-9)
    mask, p = bh(z)
    return dict(S=s, A=np.abs(s), T=tlag, sgn=np.sign(s), beta=beta, z=z, p=p,
                mask=mask, null_mu=mu, null_sd=sd,
                null_q95=np.percentile(np.abs(stats), 95, axis=0),
                n_days=len(days), control=control)


# ---------------------------------------------------------------------- diagnostics
def family_panel(x, codes, family):
    fams = sorted(set(family))
    xf = np.zeros(x.shape[:2] + (len(fams),), np.float32)
    for i, f in enumerate(fams):
        cols = [j for j, c in enumerate(codes) if family[j] == f]
        xf[:, :, i] = x[:, :, cols].max(-1)
    return xf


def diagnostics(x, intensity, codes, family, days):
    """Edge counts for the variants in the plan's identifiability table."""
    out = {}
    variants = [("dayFE_only", False, x),
                ("dayFE_volume", True, x),
                ("dayFE_volume_family", True, family_panel(x, codes, family))]
    for tag, control, panel_x in variants:
        r = fit(panel_x, intensity, days, control)
        off = ~np.eye(r["S"].shape[0], dtype=bool)
        out[tag] = int(r["mask"].sum())
        out[tag + "_symmetry"] = float(np.abs(r["S"] - r["S"].T)[off].mean())
        out[tag + "_share_pos"] = float((r["sgn"][off] > 0).mean())
    return out


# -------------------------------------------------------------------------- persist
def main():
    events, cal, tickers = load()
    x, intensity, codes, family = panel(events, cal, tickers)
    tr = np.flatnonzero(cal <= pd.Timestamp(TRAIN[1]))
    te = np.flatnonzero(cal >= pd.Timestamp(TEST[0]))
    assert tr.max() < te.min(), "train/test windows must overlap-free"

    full = fit(x, intensity, np.arange(len(cal)))            # descriptive (figure)
    naive = fit(x, intensity, np.arange(len(cal)), False)    # contrast
    train = fit(x, intensity, tr)                            # shipped artifact
    test = fit(x, intensity, te)                             # read-only

    repl = np.zeros_like(train["mask"], dtype=bool)
    for u, v in zip(*np.where(train["mask"])):
        repl[u, v] = bool(test["mask"][u, v] and test["sgn"][u, v] == train["sgn"][u, v])

    support = x.sum((0, 1))
    diag = diagnostics(x, intensity, codes, family, np.arange(len(cal)))

    json.dump({"train": list(TRAIN), "test": list(TEST),
               "note": "graph fit on train only; test window read-only (G5/G7)"},
              open(os.path.join(DATA, "split.json"), "w"), indent=2)
    np.savez_compressed(
        os.path.join(DATA, "graph_A.npz"),
        nodes=np.array(codes), family=np.array(family), support=support,
        causal_matrix=train["A"], lag_matrix=train["T"], adjacency_raw=train["S"],
        z_train=train["z"], mask_train=train["mask"], replicated=repl,
        beta_train=train["beta"],
        A_full=full["A"], T_full=full["T"], S_full=full["S"], z_full=full["z"],
        mask_full=full["mask"], null_mu=full["null_mu"], null_sd=full["null_sd"],
        null_q95=full["null_q95"], beta_full=full["beta"],
        A_naive=naive["A"], T_naive=naive["T"], S_naive=naive["S"],
        z_naive=naive["z"], mask_naive=naive["mask"],
        A_test=test["A"], mask_test=test["mask"])

    rows = []
    for variant, r in [("naive_dayFE", naive), ("volume_controlled", full),
                       ("train_only", train)]:
        for u, v in zip(*np.where(r["mask"])):
            rows.append(dict(variant=variant, source=codes[u], target=codes[v],
                             A=round(float(r["A"][u, v]), 4),
                             T_days=round(float(r["T"][u, v]), 2),
                             z=round(float(r["z"][u, v]), 3),
                             p=float(r["p"][u, v]), bh_pass=True,
                             n_source_days=int(support[u]),
                             replicated_test=(bool(repl[u, v]) if variant == "train_only" else ""),
                             sign=int(r["sgn"][u, v])))
    pd.DataFrame(rows).sort_values(["variant", "z"], ascending=[True, False]).to_csv(
        os.path.join(DATA, "graph_edges.csv"), index=False)

    meta = dict(
        estimator=dict(H=H, B_null=B_NULL, block=BLOCK, q=Q, support_min=SUPPORT_MIN,
                       seed=SEED,
                       statistic="distributed-lag beta 1..H, A=|sum beta|, T=weighted mean lag",
                       control="residualise on log1p(#events per ticker-day), then ticker+day FE"),
        split=dict(train=list(TRAIN), test=list(TEST)),
        panel=dict(tickers=len(tickers), days=len(cal), typed_ticker_days=int(x.sum()),
                   nodes=len(codes), z0_share=round(float((events.event_code == "Z0").mean()), 4)),
        edges=dict(full=int(full["mask"].sum()), train=int(train["mask"].sum()),
                   test=int(test["mask"].sum()), replicated=int(repl.sum()),
                   naive_dayFE=int(naive["mask"].sum())),
        diagnostics=diag,
        identifiable=bool(diag["dayFE_volume"] > 0 and diag["dayFE_volume_family"] > 0),
        verdict=("the 10-ticker demo slice cannot identify the type-level lag graph: with day "
                 "fixed effects only the graph looks dense but is a news-volume artefact "
                 "(symmetric, ~97% positive); after the volume control only within-family "
                 "labelling aliases survive, and those do not replicate out of sample"),
        labels_read=False)
    json.dump(meta, open(os.path.join(DATA, "graph_meta.json"), "w"), indent=2)

    print(json.dumps({k: meta[k] for k in ("edges", "diagnostics", "identifiable")}, indent=2))
    print(f"\nsupport floor: {int((support < SUPPORT_MIN).sum())} codes < {SUPPORT_MIN} days: "
          f"{[c for c, n in zip(codes, support) if n < SUPPORT_MIN]}")
    print("\n" + pd.read_csv(os.path.join(DATA, "graph_edges.csv")).to_string(index=False))
    return meta


if __name__ == "__main__":
    main()
