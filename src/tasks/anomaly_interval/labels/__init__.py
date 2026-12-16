"""Phase 2.2-2.6: placebo-calibrated anomaly interval labels.

Key statistical design and fixes:
- Window alignment: supports both `inclusive=True` (default, Day 0..H-1 including
  the first tradable session `t0` after publication) and `inclusive=False`
  (Day 1..H pure post-day-0 drift), with consistent `ICAR` slicing on both.
- De-contaminated placebo calibration: `train_only=True` restricts placebo
  windows to matured training dates (`<= cfg.train_end`) to prevent look-ahead
  leakage; `exclude_material_only=True` excludes `+-L` around material typed
  events (`event_code != "Z0"`) rather than every daily noise mention so
  high-news stocks retain clean quiet days instead of falling back to all days.
- Dual-threshold hysteresis (`runs_hysteresis`): triggers on `>= theta_high`
  and tracks persistence while `>= theta_low`, reducing single-day strong shock
  false negatives and endpoint sensitivity.
- Volatility / unsigned channel (`abs_zcar`): detects bidirectional whipsaw
  shocks that cancel out in signed `ZCAR`.
- Materiality stratification (`classify_materiality`, `stratified_lift_report`):
  separates Tier-1 material shocks, Tier-2 corporate events, and Tier-3 `Z0`
  noise against the quiet-day placebo baseline.

Submodules `evaluation` and `intervals` provide archival evaluation metrics
and interval utilities used by `baseline` models.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..config import Cfg, load
from .. import data_io

# Event materiality tiers aligned with extract.py 21-code taxonomy
TIER1_CODES = frozenset({"C1", "C2", "C3", "C4", "M1", "M2", "R1", "R2", "K1", "K2"})
TIER2_CODES = frozenset({"C5", "C6", "M3", "R3", "K3", "F1", "F2", "G1", "O1", "O2", "P1"})


def classify_materiality(code: str | None) -> str:
    """Map an event code to Tier-1 material, Tier-2 corporate, or Tier-3 noise."""
    if code in TIER1_CODES:
        return "tier1_material"
    if code in TIER2_CODES:
        return "tier2_corporate"
    return "tier3_noise_z0"


def runs_of(mask: np.ndarray):
    """Return inclusive `(start, end)` index tuples for contiguous True runs."""
    mask = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(idx[::2], idx[1::2] - 1))


def run_lengths(zcar: np.ndarray, theta: float) -> np.ndarray:
    """Measure each contiguous hit run (`|zcar| >= theta`) at its start position."""
    hit = np.abs(zcar) >= theta
    horizon = hit.shape[-1]
    lengths = np.zeros(hit.shape, dtype=np.int8)
    lengths[..., -1] = hit[..., -1]
    for day in range(horizon - 2, -1, -1):
        lengths[..., day] = hit[..., day] * (1 + lengths[..., day + 1])
    lengths[..., 1:] *= ~hit[..., :-1]
    return lengths


def runs_hysteresis(
    abs_values: np.ndarray,
    theta_high: float,
    theta_low: float,
    min_len: int = 2,
) -> list[tuple[int, int]]:
    """Dual-threshold hysteresis runs: contiguous segments >= `theta_low` that
    reach >= `theta_high` at least once and span at least `min_len` days."""
    vals = np.asarray(abs_values, dtype=float)
    low = min(float(theta_low), float(theta_high))
    out: list[tuple[int, int]] = []
    for st, e in runs_of(vals >= low):
        if (e - st + 1) >= min_len and float(np.max(vals[st:e + 1])) >= theta_high:
            out.append((int(st), int(e)))
    return out


class Labeler:
    def __init__(self, cfg: Cfg | None = None):
        cfg = cfg or load()
        self.cfg = cfg
        self.sar = pd.read_parquet(cfg.precomputed / "sar_panel.parquet")
        self.ar = pd.read_parquet(cfg.precomputed / "ar_panel.parquet")
        self.cal = self.sar.index
        self.tickers = list(self.sar.columns)
        self.arv = self.sar.fillna(0).to_numpy()
        self.arr = self.ar.fillna(0).to_numpy()
        self.cum = np.vstack([np.zeros((1, len(self.tickers))), self.arv.cumsum(axis=0)])
        self.cum_abs = np.vstack([np.zeros((1, len(self.tickers))), np.abs(self.arv).cumsum(axis=0)])
        self.pos = {d: i for i, d in enumerate(self.cal)}
        self.start = cfg.label.est_window + cfg.label.est_gap + 1
        self._calib_inclusive = True
        self._calib_use_hysteresis = False

    def _ensure_cum_abs(self) -> np.ndarray:
        if not hasattr(self, "cum_abs") or self.cum_abs is None:
            self.cum_abs = np.vstack([
                np.zeros((1, self.arv.shape[1])),
                np.abs(self.arv).cumsum(axis=0),
            ])
        return self.cum_abs

    def zcar(self, s: int, t0: int, H: int, inclusive: bool = True) -> np.ndarray:
        """Signed ZCAR over H days.

        - `inclusive=True` (default): `sar[t0 .. t0+H-1]` (includes first tradable day `t0`).
        - `inclusive=False`: `sar[t0+1 .. t0+H]` (pure post-day-0 drift).
        """
        offset = 0 if inclusive else 1
        k = np.arange(1, H + 1)
        base = t0 + offset
        return (self.cum[base + k, s] - self.cum[base, s]) / np.sqrt(k)

    def abs_zcar(self, s: int, t0: int, H: int, inclusive: bool = True) -> np.ndarray:
        """Unsigned volatility-channel cumulative |SAR| / sqrt(k) over H days."""
        cum_abs = self._ensure_cum_abs()
        offset = 0 if inclusive else 1
        k = np.arange(1, H + 1)
        base = t0 + offset
        return (cum_abs[base + k, s] - cum_abs[base, s]) / np.sqrt(k)

    def _window_upper_bound(self, H: int, inclusive: bool, train_only: bool) -> int:
        T = self.sar.shape[0]
        offset = 0 if inclusive else 1
        # Need base + H <= T  (since cum has length T + 1), so t0 <= T - offset - H
        max_t0 = T - offset - H
        if train_only and isinstance(self.cal, pd.DatetimeIndex) and hasattr(self, "cfg") and self.cfg is not None:
            train_end = pd.Timestamp(self.cfg.train_end)
            train_pos = int(np.searchsorted(self.cal, train_end, side="right"))
            # Window ends at index `t0 + offset + H - 1 < train_pos`
            train_max_t0 = train_pos - offset - H
            if train_max_t0 >= self.start:
                max_t0 = min(max_t0, train_max_t0)
        return max_t0

    # ---------- 2.2 placebo calibration ----------
    def calibrate(
        self,
        events: pd.DataFrame,
        H: int | None = None,
        *,
        inclusive: bool = True,
        train_only: bool = True,
        exclude_material_only: bool = True,
        hysteresis_q: float = 0.85,
        use_hysteresis: bool = False,
    ) -> pd.DataFrame:
        cfg = self.cfg
        H = H or cfg.label.horizon_H
        L = cfg.label.event_gap_L
        self._calib_inclusive = inclusive
        self._calib_use_hysteresis = use_hysteresis

        # Choose which events define the +-L exclusion zone around real events
        ev_block = events
        if exclude_material_only and "event_code" in events.columns:
            mat = events[events["event_code"].notna() & (events["event_code"] != "Z0")]
            if len(mat) > 0:
                ev_block = mat

        real = {s: set() for s in range(len(self.tickers))}
        for tk, d in ev_block[["ticker", "anchor_date"]].drop_duplicates().itertuples(index=False):
            if tk in self.tickers and d in self.pos:
                real[self.tickers.index(tk)].add(self.pos[d])

        max_t0 = self._window_upper_bound(H, inclusive=inclusive, train_only=train_only)
        all_valid = list(range(self.start, max_t0 + 1))
        min_valid = min(cfg.label.placebo_min_valid, max(30, len(all_valid) // 2)) if train_only else cfg.label.placebo_min_valid

        rows = {}
        self.placebo_Q = {}
        self.placebo_z = {}
        self.placebo_Q_vol = {}
        for s, tk in enumerate(self.tickers):
            blocked = set()
            for d in real[s]:
                blocked.update(range(d - L, d + L + 1))
            clean_valid = [i for i in all_valid if i not in blocked]
            if len(clean_valid) >= min_valid:
                valid = clean_valid
                source = "quiet_clean"
            else:
                valid = all_valid
                source = "all_fallback"

            Z = np.array([self.zcar(s, t0, H, inclusive=inclusive) for t0 in valid])
            Zv = np.array([self.abs_zcar(s, t0, H, inclusive=inclusive) for t0 in valid])
            self.placebo_z[s] = Z
            Q = np.abs(Z).max(axis=1)
            Qv = Zv.max(axis=1)
            self.placebo_Q[s] = Q
            self.placebo_Q_vol[s] = Qv

            rec = {
                "ticker": tk,
                "n_placebo": len(valid),
                "n_clean_available": len(clean_valid),
                "placebo_source": source,
            }
            th_low_base = float(np.quantile(np.abs(Z), hysteresis_q))
            th_vol_low_base = float(np.quantile(Zv, hysteresis_q))
            for a_name, a in (("alpha_main", cfg.label.alpha_main),
                              ("alpha_robust", cfg.label.alpha_robust)):
                th = float(np.quantile(Q, 1 - a))
                th_low = min(th_low_base, th)
                rec[f"theta_{a_name}"] = th
                rec[f"theta_low_{a_name}"] = th_low
                masks = np.abs(Z) >= th
                exp_int = [
                    np.mean([
                        len([1 for st, e in runs_of(m) if e - st + 1 >= l])
                        for m in masks
                    ])
                    for l in range(1, H + 1)
                ]
                ell = next(
                    (l for l in range(1, H + 1) if exp_int[l - 1] <= cfg.label.max_expected_false_intervals),
                    H,
                )
                ell = max(ell, cfg.label.persistence_min)
                rec[f"ell_{a_name}"] = ell
                rec[f"fpr_{a_name}"] = float(np.mean([
                    any(e - st + 1 >= ell for st, e in runs_of(m)) for m in masks
                ]))
                rec[f"fpr_hyst_{a_name}"] = float(np.mean([
                    len(runs_hysteresis(np.abs(z), th, th_low, min_len=ell)) > 0
                    for z in Z
                ]))

                # Volatility / unsigned |SAR| channel calibration
                th_v = float(np.quantile(Qv, 1 - a))
                th_v_low = min(th_vol_low_base, th_v)
                rec[f"theta_vol_{a_name}"] = th_v
                rec[f"theta_vol_low_{a_name}"] = th_v_low
                masks_v = Zv >= th_v
                exp_v = [
                    np.mean([
                        len([1 for st, e in runs_of(m) if e - st + 1 >= l])
                        for m in masks_v
                    ])
                    for l in range(1, H + 1)
                ]
                ell_v = next(
                    (l for l in range(1, H + 1) if exp_v[l - 1] <= cfg.label.max_expected_false_intervals),
                    H,
                )
                ell_v = max(ell_v, cfg.label.persistence_min)
                rec[f"ell_vol_{a_name}"] = ell_v
                rec[f"fpr_vol_{a_name}"] = float(np.mean([
                    any(e - st + 1 >= ell_v for st, e in runs_of(m)) for m in masks_v
                ]))

            rec["q99"] = float(np.quantile(Q, 0.99))
            rec["q999"] = float(np.quantile(Q, 0.999))
            rows[tk] = rec
        self.calib = pd.DataFrame(list(rows.values())).set_index("ticker")
        return self.calib

    # ---------- 2.3 labels ----------
    def label_events(
        self,
        events: pd.DataFrame,
        alpha_name: str = "alpha_main",
        H: int | None = None,
        *,
        inclusive: bool | None = None,
        use_hysteresis: bool | None = None,
    ) -> pd.DataFrame:
        cfg = self.cfg
        H = H or cfg.label.horizon_H
        if inclusive is None:
            inclusive = getattr(self, "_calib_inclusive", True)
        if use_hysteresis is None:
            use_hysteresis = getattr(self, "_calib_use_hysteresis", False)
        offset = 0 if inclusive else 1

        th = self.calib[f"theta_{alpha_name}"].to_dict()
        th_low = (
            self.calib[f"theta_low_{alpha_name}"].to_dict()
            if f"theta_low_{alpha_name}" in self.calib.columns
            else th
        )
        ell = self.calib[f"ell_{alpha_name}"].to_dict()
        has_vol = f"theta_vol_{alpha_name}" in self.calib.columns
        th_vol = self.calib[f"theta_vol_{alpha_name}"].to_dict() if has_vol else None
        ell_vol = self.calib[f"ell_vol_{alpha_name}"].to_dict() if has_vol else None

        day = (
            events.sort_values("confidence", ascending=False)
            .groupby(["ticker", "anchor_date"], sort=False)
            .agg(
                n_items=("canonical_id", "size"),
                title=("title", "first"),
                canonical_id=("canonical_id", "first"),
                event_code=("event_code", "first"),
                scope=("scope", "first"),
                split=("split", "first"),
            )
        )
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
            if t0 < self.start or (t0 + offset + H) > T:
                continue

            z = self.zcar(s, t0, H, inclusive=inclusive)
            abs_z = np.abs(z)
            if use_hysteresis:
                hyst_runs = runs_hysteresis(abs_z, th[tk], th_low[tk], min_len=ell[tk])
                iv = hyst_runs[0] if hyst_runs else None
            else:
                mask = abs_z >= th[tk]
                iv = next(((st, e) for st, e in runs_of(mask) if e - st + 1 >= ell[tk]), None)

            hyst_hit = len(runs_hysteresis(abs_z, th[tk], th_low[tk], min_len=ell[tk])) > 0
            overlap = any(0 < abs(t0 - o) <= cfg.label.event_gap_L for o in anchor_days[s])
            pre = float(self.arv[max(t0 - 3, self.start):t0, s].sum() / np.sqrt(3))
            rec = dict(
                ticker=tk,
                anchor_date=d,
                canonical_id=g["canonical_id"],
                title=g["title"],
                n_items=int(g["n_items"]),
                event_code=g["event_code"],
                materiality_tier=classify_materiality(g["event_code"]),
                scope=g["scope"],
                split=g["split"],
                overlap=bool(overlap),
                pre_drift=bool(abs(pre) >= 2.0),
                delta_hyst=int(hyst_hit),
            )
            if iv is None:
                rec.update(
                    T_on=pd.NA,
                    T_off=pd.NA,
                    R=0,
                    delta=0,
                    v_peak=np.nan,
                    ICAR=np.nan,
                    Q=float(abs_z.max()),
                )
            else:
                st, e = iv
                # Aligned with zcar(): inclusive -> arr[t0+st : t0+e+1]; delayed -> arr[t0+1+st : t0+1+e+1]
                sl = slice(t0 + offset + st, t0 + offset + e + 1)
                icar = float(self.arr[sl, s].sum())
                rec.update(
                    T_on=st + 1,
                    T_off=e + 1,
                    R=int(np.sign(icar)),
                    delta=1,
                    v_peak=float(abs_z[st:e + 1].max()),
                    ICAR=icar,
                    Q=float(abs_z.max()),
                )

            if has_vol and th_vol is not None and ell_vol is not None:
                zv = self.abs_zcar(s, t0, H, inclusive=inclusive)
                iv_v = next(((st, e) for st, e in runs_of(zv >= th_vol[tk]) if e - st + 1 >= ell_vol[tk]), None)
                if iv_v is None:
                    rec.update(delta_vol=0, T_on_vol=pd.NA, T_off_vol=pd.NA, v_peak_vol=np.nan)
                else:
                    stv, ev = iv_v
                    rec.update(
                        delta_vol=1,
                        T_on_vol=stv + 1,
                        T_off_vol=ev + 1,
                        v_peak_vol=float(zv[stv:ev + 1].max()),
                    )
            out.append(rec)

        lab = pd.DataFrame(out)
        if len(lab) == 0:
            return lab
        q99 = self.calib["q99"].to_dict()
        q999 = self.calib["q999"].to_dict()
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
            p = np.array([
                np.mean(self.placebo_Q[self.tickers.index(tk)] >= qq)
                for tk, qq in zip(g["ticker"], g["Q"])
            ])
            order = np.argsort(p)
            m = len(p)
            thr = q * (np.arange(1, m + 1)) / m
            passed = p[order] <= thr
            k = passed.nonzero()[0].max() + 1 if passed.any() else 0
            members = sorted(g["ticker"].to_numpy()[order[:k]])
            rows.append({
                "canonical_id": cid,
                "n_candidates": m,
                "members": ",".join(members),
                "n_members": len(members),
            })
        return pd.DataFrame(rows)

    # ---------- 2.5 sector-level aggregation with block placebo ----------
    def sector_labels(self, events: pd.DataFrame, *, inclusive: bool | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Sector layer aggregates member ZCAR curves (standardise-then-average);
        block placebo draws one pseudo day common to ALL members, preserving
        cross-sectional correlation."""
        cfg = self.cfg
        H = cfg.label.horizon_H
        if inclusive is None:
            inclusive = getattr(self, "_calib_inclusive", True)
        offset = 0 if inclusive else 1
        sector = data_io.load_sector_map(cfg)
        T = self.sar.shape[0]
        max_t0 = self._window_upper_bound(H, inclusive=inclusive, train_only=True)
        valid = list(range(self.start, max_t0 + 1))
        rows, lab_rows = [], []
        for sec, members in sector.groupby(sector):
            cols = [self.tickers.index(t) for t in members.index if t in self.tickers]
            if len(cols) < 2:
                continue
            Zb = np.array([
                np.mean([self.zcar(s, t0, H, inclusive=inclusive) for s in cols], axis=0)
                for t0 in valid
            ])
            Qb = np.abs(Zb).max(axis=1)
            th = float(np.quantile(Qb, 1 - cfg.label.alpha_main))
            fpr = float(np.mean([
                any(e - st + 1 >= cfg.label.persistence_min for st, e in runs_of(np.abs(z) >= th))
                for z in Zb
            ]))
            rows.append({
                "sector": sec,
                "n_members": len(cols),
                "theta_sector": th,
                "fpr_sector": fpr,
            })
        calib_sec = pd.DataFrame(rows).set_index("sector")
        day = (
            events.sort_values("confidence", ascending=False)
            .groupby(["ticker", "anchor_date"], sort=False)
            .agg(canonical_id=("canonical_id", "first"))
            .reset_index()
        )
        for (cid, d), _ in day.groupby(["canonical_id", "anchor_date"]):
            if d not in self.pos:
                continue
            t0 = self.pos[d]
            if t0 < self.start or (t0 + offset + H) > T:
                continue
            for sec, members in sector.groupby(sector):
                cols = [self.tickers.index(t) for t in members.index if t in self.tickers]
                if len(cols) < 2:
                    continue
                zg = np.mean([self.zcar(s, t0, H, inclusive=inclusive) for s in cols], axis=0)
                lab_rows.append({
                    "canonical_id": cid,
                    "anchor_date": d,
                    "sector": sec,
                    "sector_delta": int(np.abs(zg).max() >= calib_sec.loc[sec, "theta_sector"]),
                    "sector_v_peak": float(np.abs(zg).max()),
                })
        return pd.DataFrame(lab_rows), calib_sec


def _two_prop_pvalue(k1: int, n1: int, p0: float) -> float:
    """Two-sided normal approximation p-value for proportion k1/n1 vs baseline p0."""
    if n1 <= 0 or p0 <= 0.0 or p0 >= 1.0:
        return float("nan")
    se = math.sqrt(p0 * (1.0 - p0) / n1)
    if se == 0.0:
        return float("nan")
    z = (k1 / n1 - p0) / se
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def stratified_lift_report(
    lab: pd.DataFrame,
    calib: pd.DataFrame,
    *,
    split: str | None = None,
    alpha_name: str = "alpha_main",
) -> pd.DataFrame:
    """Compare anomaly rates across materiality tiers vs quiet-day placebo baseline."""
    df = lab.copy()
    if split is not None and "split" in df.columns:
        df = df[df["split"] == split]
    if "materiality_tier" not in df.columns:
        df["materiality_tier"] = df["event_code"].map(classify_materiality)

    fpr_col = f"fpr_{alpha_name}"
    base_rate = float(calib[fpr_col].mean()) if fpr_col in calib.columns else float("nan")
    vol_base = float(calib[f"fpr_vol_{alpha_name}"].mean()) if f"fpr_vol_{alpha_name}" in calib.columns else float("nan")

    rows = [{
        "group": "quiet_placebo_baseline",
        "n": int(calib["n_placebo"].sum()) if "n_placebo" in calib.columns else 0,
        "n_detected": int(round(base_rate * calib["n_placebo"].sum())) if "n_placebo" in calib.columns and not math.isnan(base_rate) else 0,
        "anomaly_rate": base_rate,
        "lift_vs_placebo": 1.0,
        "hyst_rate": float(calib[f"fpr_hyst_{alpha_name}"].mean()) if f"fpr_hyst_{alpha_name}" in calib.columns else float("nan"),
        "vol_anomaly_rate": vol_base,
        "severe_rate": float("nan"),
        "median_abs_icar": float("nan"),
        "p_value": float("nan"),
    }]

    groups = [
        ("all_events", df),
        ("tier3_noise_z0", df[df["materiality_tier"] == "tier3_noise_z0"]),
        ("tier2_corporate", df[df["materiality_tier"] == "tier2_corporate"]),
        ("tier1_material", df[df["materiality_tier"] == "tier1_material"]),
    ]
    for name, sub in groups:
        n = len(sub)
        if n == 0:
            rows.append({
                "group": name, "n": 0, "n_detected": 0,
                "anomaly_rate": float("nan"), "lift_vs_placebo": float("nan"),
                "hyst_rate": float("nan"), "vol_anomaly_rate": float("nan"),
                "severe_rate": float("nan"), "median_abs_icar": float("nan"),
                "p_value": float("nan"),
            })
            continue
        k = int((sub["delta"] == 1).sum())
        rate = k / n
        det = sub[sub["delta"] == 1]
        sev_rate = float((sub["severity"].isin(["moderate", "severe"])).mean()) if "severity" in sub.columns else float("nan")
        med_icar = float(det["ICAR"].abs().median()) if len(det) and "ICAR" in det.columns else float("nan")
        rows.append({
            "group": name,
            "n": n,
            "n_detected": k,
            "anomaly_rate": rate,
            "lift_vs_placebo": (rate / base_rate) if base_rate and base_rate > 0 else float("nan"),
            "hyst_rate": float(sub["delta_hyst"].mean()) if "delta_hyst" in sub.columns else float("nan"),
            "vol_anomaly_rate": float(sub["delta_vol"].mean()) if "delta_vol" in sub.columns else float("nan"),
            "severe_rate": sev_rate,
            "median_abs_icar": med_icar,
            "p_value": _two_prop_pvalue(k, n, base_rate),
        })
    return pd.DataFrame(rows)
