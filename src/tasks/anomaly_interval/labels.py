"""Phase 2.2-2.6: placebo-calibrated anomaly interval labels.

Exhaustive placebo (all valid pseudo event days per stock, ~860) instead of
M=10^4 resampling with replacement: strictly less Monte-Carlo noise; config
keeps placebo_M as documentation of the proposal floor. Pseudo days keep
+-L=3 from real anchored event days; stocks with fewer than
placebo_min_valid=200 such days fall back to all valid days (demo lesson).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Cfg, load
from . import data_io


def runs_of(mask: np.ndarray):
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(idx[::2], idx[1::2] - 1))           # inclusive (start, end)


class Labeler:
    def __init__(self, cfg: Cfg | None = None):
        cfg = cfg or load()
        self.cfg = cfg
        self.sar = pd.read_parquet(cfg.precomputed / "sar_panel.parquet")
        self.ar = pd.read_parquet(cfg.precomputed / "ar_panel.parquet")
        self.cal = self.sar.index
        self.tickers = list(self.sar.columns)
        self.cum = np.vstack([np.zeros((1, len(self.tickers))),
                              self.sar.fillna(0).to_numpy().cumsum(axis=0)])
        self.arv = self.sar.fillna(0).to_numpy()
        self.arr = self.ar.fillna(0).to_numpy()
        self.pos = {d: i for i, d in enumerate(self.cal)}
        self.start = cfg.label.est_window + cfg.label.est_gap + 1

    def zcar(self, s: int, t0: int, H: int) -> np.ndarray:
        k = np.arange(1, H + 1)
        return (self.cum[t0 + k, s] - self.cum[t0, s]) / np.sqrt(k)

    # ---------- 2.2 placebo calibration ----------
    def calibrate(self, events: pd.DataFrame, H: int | None = None) -> pd.DataFrame:
        cfg = self.cfg
        T = self.sar.shape[0]
        H = H or cfg.label.horizon_H
        L = cfg.label.event_gap_L
        real = {s: set() for s in range(len(self.tickers))}
        for tk, d in events[["ticker", "anchor_date"]].drop_duplicates().itertuples(index=False):
            if tk in self.tickers and d in self.pos:
                real[self.tickers.index(tk)].add(self.pos[d])
        rows = {}
        self.placebo_Q = {}
        self.placebo_z = {}
        for s, tk in enumerate(self.tickers):
            blocked = set()
            for d in real[s]:
                blocked.update(range(d - L, d + L + 1))
            valid = [i for i in range(self.start, T - H - 1) if i not in blocked]
            if len(valid) < cfg.label.placebo_min_valid:
                valid = list(range(self.start, T - H - 1))
            Z = np.array([self.zcar(s, t0, H) for t0 in valid])       # (n,H)
            self.placebo_z[s] = Z
            Q = np.abs(Z).max(axis=1)
            self.placebo_Q[s] = Q
            rec = {"ticker": tk, "n_placebo": len(valid)}
            for a_name, a in (("alpha_main", cfg.label.alpha_main),
                              ("alpha_robust", cfg.label.alpha_robust)):
                th = np.quantile(Q, 1 - a)
                rec[f"theta_{a_name}"] = th
                masks = np.abs(Z) >= th
                exp_int = [np.mean([len([1 for st, e in runs_of(m) if e - st + 1 >= l])
                                    for m in masks]) for l in range(1, H + 1)]
                ell = next((l for l in range(1, H + 1) if exp_int[l - 1] <=
                            cfg.label.max_expected_false_intervals), H)
                ell = max(ell, cfg.label.persistence_min)
                rec[f"ell_{a_name}"] = ell
                rec[f"fpr_{a_name}"] = float(np.mean([
                    any(e - st + 1 >= ell for st, e in runs_of(m)) for m in masks]))
            rec["q99"], rec["q999"] = np.quantile(Q, 0.99), np.quantile(Q, 0.999)
            rows[tk] = rec
        self.calib = pd.DataFrame(list(rows.values())).set_index("ticker")
        return self.calib

    # ---------- 2.3 labels ----------
    def label_events(self, events: pd.DataFrame, alpha_name: str = "alpha_main",
                     H: int | None = None) -> pd.DataFrame:
        cfg = self.cfg
        H = H or cfg.label.horizon_H
        th = self.calib[f"theta_{alpha_name}"].to_dict()
        ell = self.calib[f"ell_{alpha_name}"].to_dict()
        day = (events.sort_values("confidence", ascending=False)
               .groupby(["ticker", "anchor_date"], sort=False)
               .agg(n_items=("canonical_id", "size"), title=("title", "first"),
                    canonical_id=("canonical_id", "first"),
                    event_code=("event_code", "first"), scope=("scope", "first"),
                    split=("split", "first")))
        anchor_days = {s: set() for s in range(len(self.tickers))}
        for tk, d in day.index:
            if tk in self.tickers and d in self.pos:
                anchor_days[self.tickers.index(tk)].add(self.pos[d])
        out = []
        T = self.sar.shape[0]
        for (tk, d), g in day.iterrows():
            if tk not in self.tickers or d not in self.pos:
                continue
            s = self.tickers.index(tk)
            t0 = self.pos[d]
            if t0 < self.start or t0 + H >= self.sar.shape[0]:
                continue
            z = self.zcar(s, t0, H)
            mask = np.abs(z) >= th[tk]
            iv = next(((st, e) for st, e in runs_of(mask) if e - st + 1 >= ell[tk]), None)
            overlap = any(0 < abs(t0 - o) <= cfg.label.event_gap_L for o in anchor_days[s])
            pre = float(self.arv[max(t0 - 3, self.start):t0, s].sum() / np.sqrt(3))
            rec = dict(ticker=tk, anchor_date=d, canonical_id=g["canonical_id"],
                       title=g["title"], n_items=int(g["n_items"]),
                       event_code=g["event_code"], scope=g["scope"], split=g["split"],
                       overlap=bool(overlap), pre_drift=bool(abs(pre) >= 2.0))
            if iv is None:
                rec.update(T_on=pd.NA, T_off=pd.NA, R=0, delta=0,
                           v_peak=np.nan, ICAR=np.nan, Q=float(np.abs(z).max()))
            else:
                st, e = iv
                sl = slice(t0 + 1 + st, t0 + 1 + e + 1)
                icar = float(self.arr[sl, s].sum())
                rec.update(T_on=st + 1, T_off=e + 1, R=int(np.sign(icar)), delta=1,
                           v_peak=float(np.abs(z[st:e + 1]).max()), ICAR=icar,
                           Q=float(np.abs(z).max()))
            out.append(rec)
        lab = pd.DataFrame(out)
        q99 = self.calib["q99"].to_dict(); q999 = self.calib["q999"].to_dict()
        vp = lab["v_peak"].to_numpy()
        sev = np.full(len(lab), "", dtype=object)
        for i, (tk, v) in enumerate(zip(lab["ticker"], vp)):
            if np.isnan(v):
                continue
            sev[i] = "severe" if v >= q999[tk] else "moderate" if v >= q99[tk] else "mild"
        lab["severity"] = sev
        return lab

    # ---------- 2.4 affected set (BH over candidate stocks) ----------
    def affected_sets(self, lab: pd.DataFrame) -> pd.DataFrame:
        q = self.cfg.bh_q
        rows = []
        for cid, g in lab.groupby("canonical_id"):
            p = np.array([np.mean(self.placebo_Q[self.tickers.index(tk)] >= qq)
                          for tk, qq in zip(g["ticker"], g["Q"])])
            order = np.argsort(p)
            m = len(p)
            thr = q * (np.arange(1, m + 1)) / m
            passed = p[order] <= thr
            k = passed.nonzero()[0].max() + 1 if passed.any() else 0
            members = sorted(g["ticker"].to_numpy()[order[:k]])
            rows.append({"canonical_id": cid, "n_candidates": m,
                         "members": ",".join(members), "n_members": len(members)})
        return pd.DataFrame(rows)

    # ---------- 2.5 sector-level aggregation with block placebo ----------
    def sector_labels(self, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Sector layer aggregates member ZCAR curves (standardise-then-average);
        block placebo draws one pseudo day common to ALL members, preserving
        cross-sectional correlation."""
        cfg = self.cfg
        H, L = cfg.label.horizon_H, cfg.label.event_gap_L
        sector = data_io.load_sector_map(cfg)
        T = self.sar.shape[0]
        # Note: +-L date-level exclusion is infeasible in this corpus (news on
        # essentially every day empties the calendar). Block placebo uses ALL
        # valid days: the null then includes typical news flow, which biases
        # theta upward => conservative. Documented in the quality report.
        valid = list(range(self.start, T - H - 1))
        rows, lab_rows = [], []
        for sec, members in sector.groupby(sector):
            cols = [self.tickers.index(t) for t in members.index if t in self.tickers]
            if len(cols) < 2:
                continue
            # block placebo: same pseudo day for every member
            Zb = np.array([np.mean([self.zcar(s, t0, H) for s in cols], axis=0)
                           for t0 in valid])
            Qb = np.abs(Zb).max(axis=1)
            th = np.quantile(Qb, 1 - cfg.label.alpha_main)
            # honest FPR: share of placebo windows with a qualified run (>=2
            # consecutive days above theta), NOT the tautological sup-crossing
            fpr = float(np.mean([any(e - st + 1 >= cfg.label.persistence_min
                                     for st, e in runs_of(np.abs(z) >= th))
                                 for z in Zb]))
            rows.append({"sector": sec, "n_members": len(cols),
                         "theta_sector": th, "fpr_sector": fpr})
        calib_sec = pd.DataFrame(rows).set_index("sector")
        # sector label per (story, sector): members' mean ZCAR vs theta_sector
        day = (events.sort_values("confidence", ascending=False)
               .groupby(["ticker", "anchor_date"], sort=False)
               .agg(canonical_id=("canonical_id", "first")).reset_index())
        for (cid, d), g in day.groupby(["canonical_id", "anchor_date"]):
            if d not in self.pos:
                continue
            t0 = self.pos[d]
            if t0 < self.start or t0 + H >= T:
                continue
            for sec, members in sector.groupby(sector):
                cols = [self.tickers.index(t) for t in members.index if t in self.tickers]
                if len(cols) < 2:
                    continue
                zg = np.mean([self.zcar(s, t0, H) for s in cols], axis=0)
                lab_rows.append({"canonical_id": cid, "anchor_date": d, "sector": sec,
                                 "sector_delta": int(np.abs(zg).max() >= calib_sec.loc[sec, "theta_sector"]),
                                 "sector_v_peak": float(np.abs(zg).max())})
        return pd.DataFrame(lab_rows), calib_sec
