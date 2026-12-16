import unittest

import numpy as np
import pandas as pd

from src.tasks.anomaly_interval.config import Cfg, LabelCfg
from src.tasks.anomaly_interval.estimation import huber_fit
from src.tasks.anomaly_interval.labels import (
    Labeler,
    classify_materiality,
    run_lengths,
    runs_hysteresis,
    runs_of,
    stratified_lift_report,
)


class HuberTests(unittest.TestCase):
    def test_recovers_coefficients_with_outliers(self):
        rng = np.random.default_rng(0)
        n = 200
        X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
        beta_true = np.array([0.5, 2.0, -1.0])
        y = X @ beta_true + rng.normal(scale=0.3, size=n)
        y[::17] += 10.0                      # 6% gross outliers
        beta, s, XtX_inv = huber_fit(X, y)
        np.testing.assert_allclose(beta, beta_true, atol=0.15)
        self.assertLess(s, 0.6)              # scale not blown up by outliers
        self.assertEqual(XtX_inv.shape, (3, 3))


class RunsOfTests(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(runs_of(np.array([False, False])), [])
        self.assertEqual(runs_of(np.array([True, True, False, True])),
                         [(0, 1), (3, 3)])
        m = np.zeros(10, dtype=bool); m[8:] = True
        self.assertEqual(runs_of(m), [(8, 9)])   # truncation at window end

    def test_run_lengths_matches_runs_of(self):
        z = np.array([[0.0, 3.0, 3.5, 0.0, 4.0, 0.0]])
        lengths = run_lengths(z, 2.5)
        self.assertEqual(lengths[0].tolist(), [0, 2, 0, 0, 1, 0])

    def test_hysteresis_captures_single_day_shock_with_decay(self):
        # Day 0: +6 sigma shock, Day 1: 0 -> ZCAR = [6.0, 4.24, 3.46, 3.0, ...]
        sar = np.array([6.0] + [0.0] * 9)
        zcar = np.cumsum(sar) / np.sqrt(np.arange(1, 11))
        th_high, th_low = 4.5, 3.0
        # Single high threshold drops it because only day 0 >= 4.5 (run len 1 < 2)
        single_runs = [(st, e) for st, e in runs_of(np.abs(zcar) >= th_high) if e - st + 1 >= 2]
        self.assertEqual(single_runs, [])
        # Hysteresis captures it cleanly across days 0..3 where |zcar| >= 3.0 and peak >= 4.5
        hyst = runs_hysteresis(np.abs(zcar), th_high, th_low, min_len=2)
        self.assertEqual(hyst, [(0, 3)])


class LabelLogicTests(unittest.TestCase):
    """Interval semantics on synthetic SAR series via a tiny fake Labeler."""

    def _fake(self, sar_row, ar_row=None, dates=None):
        lb = Labeler.__new__(Labeler)
        idx = dates if dates is not None else pd.RangeIndex(len(sar_row))
        lb.sar = pd.DataFrame({"S": sar_row}, index=idx)
        lb.ar = pd.DataFrame({"S": sar_row if ar_row is None else ar_row}, index=idx)
        lb.cal = lb.sar.index
        lb.tickers = ["S"]
        lb.arv = lb.sar.fillna(0).to_numpy()
        lb.arr = lb.ar.fillna(0).to_numpy()
        lb.cum = np.vstack([np.zeros((1, 1)), lb.arv.cumsum(axis=0)])
        lb.cum_abs = np.vstack([np.zeros((1, 1)), np.abs(lb.arv).cumsum(axis=0)])
        lb.pos = {d: i for i, d in enumerate(lb.cal)}
        lb.start = 10
        lb.cfg = Cfg(
            seed=277,
            label=LabelCfg(
                alpha_main=0.05, alpha_robust=0.01, horizon_H=10, event_gap_L=3,
                est_window=5, est_gap=3, placebo_M=100, placebo_min_valid=20,
                max_expected_false_intervals=0.05, persistence_min=2,
            ),
            bh_q=0.05,
            train_end="2019-12-31",
            valid_end="2020-12-31",
            cmin=pd.Path(".") if hasattr(pd, "Path") else None,
            precomputed=None,
            sector_map=None,
        )
        return lb

    def test_zcar_matches_definition(self):
        sar = np.arange(1, 21, dtype=float)
        lb = self._fake(sar)
        z_inc = lb.zcar(0, 0, 5, inclusive=True)
        z_del = lb.zcar(0, 0, 5, inclusive=False)
        for k in range(1, 6):
            self.assertAlmostEqual(z_inc[k - 1], sar[:k].sum() / np.sqrt(k))
            self.assertAlmostEqual(z_del[k - 1], sar[1:1 + k].sum() / np.sqrt(k))

    def test_sign_uses_interval_icar_not_first_cross(self):
        # crosses +theta on day1 (noise spike), then persistent negative
        sar = np.array([3.0, -2.0, -2.0, -2.0, -2.0] + [0.0] * 15)
        lb = self._fake(sar)
        z = lb.zcar(0, 0, 10)
        th = 2.0
        mask = np.abs(z) >= th
        iv = next(((st, e) for st, e in runs_of(mask) if e - st + 1 >= 2), None)
        self.assertIsNotNone(iv)
        st, e = iv
        icar = sar[st:e + 1].sum()
        self.assertEqual(np.sign(icar), -1)    # interval direction is negative

    def test_icar_alignment_matches_inclusive_day0(self):
        # Verify ICAR includes t0 when inclusive=True (fixing prior off-by-one bug)
        dates = pd.bdate_range("2018-01-02", periods=600)
        rng = np.random.default_rng(7)
        sar = rng.normal(0.0, 0.8, size=600)
        ar = sar * 0.01
        t0 = 520  # in 2020 (out-of-sample relative to train_end 2019-12-31)
        # Put a strong shock right at t0 and t0+1, then revert at t0+2 so interval is strictly [t0, t0+1]
        sar[t0] = 6.0
        sar[t0 + 1] = 5.0
        sar[t0 + 2] = -11.0
        ar[t0] = 0.10
        ar[t0 + 1] = 0.08
        ar[t0 + 2] = -0.50  # if ICAR wrongly shifted by +1, it would include t0+2 and flip negative!

        lb = self._fake(sar, ar_row=ar, dates=dates)
        events = pd.DataFrame([{
            "ticker": "S",
            "anchor_date": dates[t0],
            "canonical_id": "cid1",
            "title": "Earnings beat",
            "event_code": "C1",
            "scope": "firm",
            "split": "valid",
            "confidence": 0.9,
        }])
        lb.calibrate(events, inclusive=True, train_only=True, exclude_material_only=True)
        lab = lb.label_events(events, inclusive=True)
        self.assertEqual(len(lab), 1)
        row = lab.iloc[0]
        self.assertEqual(row["delta"], 1)
        self.assertEqual(row["T_on"], 1)
        self.assertGreater(row["ICAR"], 0.0)
        self.assertAlmostEqual(row["ICAR"], ar[t0:t0 + int(row["T_off"])].sum())
        self.assertEqual(row["materiality_tier"], "tier1_material")

    def test_material_only_placebo_avoids_noise_fallback_and_is_train_only(self):
        dates = pd.bdate_range("2018-01-02", periods=650)
        rng = np.random.default_rng(42)
        sar = rng.normal(0.0, 1.0, size=650)
        # Inject massive shock in 2020 (post train_end): must NOT inflate train-only theta
        sar[550:560] = 25.0
        lb = self._fake(sar, dates=dates)

        # Daily Z0 noise on EVERY single day + only 5 material C1 events
        rows = [
            {
                "ticker": "S", "anchor_date": d, "canonical_id": f"z{i}",
                "title": "Market wrap", "event_code": "Z0", "scope": "firm",
                "split": "train" if d <= pd.Timestamp("2019-12-31") else "valid",
                "confidence": 0.1,
            }
            for i, d in enumerate(dates)
        ]
        for idx in (50, 120, 200, 300, 400):
            rows.append({
                "ticker": "S", "anchor_date": dates[idx], "canonical_id": f"m{idx}",
                "title": "Earnings beat", "event_code": "C1", "scope": "firm",
                "split": "train", "confidence": 0.9,
            })
        events = pd.DataFrame(rows)

        # With exclude_material_only=True -> stays quiet_clean (no fallback!)
        cal_mat = lb.calibrate(events, train_only=True, exclude_material_only=True)
        self.assertEqual(cal_mat.loc["S", "placebo_source"], "quiet_clean")
        # Train-only theta must ignore the 2020 +25 sigma shock
        self.assertLess(cal_mat.loc["S", "theta_alpha_main"], 6.0)

        # Legacy exclude_material_only=False -> daily Z0 blocks every day -> all_fallback
        cal_all = lb.calibrate(events, train_only=True, exclude_material_only=False)
        self.assertEqual(cal_all.loc["S", "placebo_source"], "all_fallback")

    def test_volatility_channel_catches_whipsaw_shock(self):
        dates = pd.bdate_range("2018-01-02", periods=600)
        rng = np.random.default_rng(123)
        sar = rng.normal(0.0, 0.8, size=600)
        # Bidirectional whipsaw at t0=520: +6, -6, +6, -6 (cancels in signed ZCAR!)
        t0 = 520
        sar[t0:t0 + 4] = [6.0, -6.0, 6.0, -6.0]
        lb = self._fake(sar, dates=dates)
        events = pd.DataFrame([{
            "ticker": "S", "anchor_date": dates[t0], "canonical_id": "whip1",
            "title": "Volatile earnings", "event_code": "C3", "scope": "firm",
            "split": "valid", "confidence": 0.8,
        }])
        lb.calibrate(events, inclusive=True, train_only=True)
        lab = lb.label_events(events, inclusive=True)
        self.assertEqual(int(lab.iloc[0]["delta"]), 0)      # signed ZCAR cancels out
        self.assertEqual(int(lab.iloc[0]["delta_vol"]), 1)  # volatility channel catches it!

    def test_stratified_lift_report(self):
        self.assertEqual(classify_materiality("C1"), "tier1_material")
        self.assertEqual(classify_materiality("G1"), "tier2_corporate")
        self.assertEqual(classify_materiality("Z0"), "tier3_noise_z0")
        lab = pd.DataFrame([
            {"event_code": "C1", "delta": 1, "delta_hyst": 1, "delta_vol": 1, "severity": "severe", "ICAR": 0.12, "split": "valid"},
            {"event_code": "C2", "delta": 1, "delta_hyst": 1, "delta_vol": 1, "severity": "moderate", "ICAR": -0.09, "split": "valid"},
            {"event_code": "Z0", "delta": 0, "delta_hyst": 0, "delta_vol": 0, "severity": "", "ICAR": np.nan, "split": "valid"},
            {"event_code": "Z0", "delta": 0, "delta_hyst": 0, "delta_vol": 0, "severity": "", "ICAR": np.nan, "split": "valid"},
        ])
        calib = pd.DataFrame([{"n_placebo": 500, "fpr_alpha_main": 0.025, "fpr_hyst_alpha_main": 0.03, "fpr_vol_alpha_main": 0.025}])
        rep = stratified_lift_report(lab, calib, split="valid").set_index("group")
        self.assertAlmostEqual(rep.loc["tier1_material", "anomaly_rate"], 1.0)
        self.assertAlmostEqual(rep.loc["tier1_material", "lift_vs_placebo"], 40.0)
        self.assertAlmostEqual(rep.loc["tier3_noise_z0", "anomaly_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
