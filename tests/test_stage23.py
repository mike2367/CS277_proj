import unittest

import numpy as np
import pandas as pd

from src.tasks.anomaly_interval.graph.relations import (
    fit_event_anomaly_lag_graph,
    global_lag_graph,
    lag_aligned_graph_features,
    rewire_lag_graph,
    sic_industry_graph,
)
from src.tasks.anomaly_interval.labels.evaluation import (
    affected_set_metrics,
    block_bootstrap_diff,
    direction_metrics,
    expected_calibration_error,
    range_based_f1,
    risk_alert_utility,
    score,
    survival_onset_metrics,
)
from src.tasks.anomaly_interval.models.lag_hurdle import (
    LagHurdleNet,
    classical_econometric_scores,
    temperature_calibrate,
)


class Stage2MetricsTests(unittest.TestCase):
    def test_range_based_f1_exact_and_partial(self):
        true_iv = [(1, 4), (3, 6), None]
        pred_iv = [(1, 4), (5, 8), None]
        m = range_based_f1(true_iv, pred_iv, alpha=0.0)
        # First exact match (1.0), second overlap=2 / len=4 -> 0.5
        self.assertAlmostEqual(m["range_precision"], 0.75)
        self.assertAlmostEqual(m["range_recall"], 0.75)
        self.assertAlmostEqual(m["range_f1"], 0.75)
        self.assertAlmostEqual(m["onset_mae"], 1.0)
        self.assertAlmostEqual(m["offset_mae"], 1.0)

    def test_direction_and_affected_set_metrics(self):
        y_dir = np.array([1, -1, 0, 0, 1, -1])
        p_pos = np.array([0.9, 0.1, 0.5, 0.5, 0.8, 0.2])
        p_hit = np.array([0.8, 0.7, 0.1, 0.2, 0.9, 0.85])
        dm = direction_metrics(y_dir, p_pos, p_hit, hit_threshold=0.5)
        self.assertAlmostEqual(dm["dir_macro_f1"], 1.0)
        self.assertAlmostEqual(dm["dir_cond_acc"], 1.0)
        self.assertAlmostEqual(dm["dir_cond_auroc"], 1.0)

        sm = affected_set_metrics([{"A", "B"}, {"C"}], [{"A", "C"}, {"C"}])
        self.assertAlmostEqual(sm["set_micro_precision"], 2 / 3)
        self.assertAlmostEqual(sm["set_micro_recall"], 2 / 3)
        self.assertAlmostEqual(sm["set_micro_f1"], 2 / 3)

    def test_block_bootstrap_and_score(self):
        rng = np.random.default_rng(0)
        dates = np.repeat(np.arange(60), 5)
        y = (rng.random(300) < 0.15).astype(int)
        p_good = np.clip(0.1 + 0.6 * y + rng.normal(0, 0.1, 300), 0.01, 0.99)
        p_bad = np.full(300, 0.15)
        b = block_bootstrap_diff(dates, y, p_good, p_bad, metric="ap", block_days=10, n_boot=100)
        self.assertGreater(b["diff"], 0.2)
        self.assertGreater(b["ci_lo"], 0.0)
        df = pd.DataFrame({"delta": y})
        s = score(df, p_good)
        self.assertGreater(s["auroc"], 0.9)


class Stage3LagGraphTests(unittest.TestCase):
    def test_recovers_planted_lag_and_rewire_preserves_multisets(self):
        rng = np.random.default_rng(277)
        T, N = 500, 6
        ret = rng.normal(0.0, 0.01, size=(T, N))
        sar = rng.normal(0.0, 0.8, size=(T, N))
        ev = np.zeros((T, N), dtype=float)
        # Plant strong causal lag=2 spillover from stock 0 -> stock 1
        ev[20::10, 0] = 1.0
        sar[22::10, 1] = 6.0

        A, T_lag, S = fit_event_anomaly_lag_graph(ret, sar, ev, max_lag=5, top_k=2, shrinkage=2.0, corr_blend=0.1)
        self.assertAlmostEqual(np.diag(A).sum(), 0.0)
        self.assertGreater(A[1, 0], 0.5)
        self.assertEqual(int(T_lag[1, 0]), 2)

        Ar, Tr, _ = rewire_lag_graph(A, T_lag, S, seed=42)
        self.assertAlmostEqual(np.diag(Ar).sum(), 0.0)
        for v in range(N):
            np.testing.assert_allclose(np.sort(Ar[v]), np.sort(A[v]))
            np.testing.assert_array_equal(np.sort(Tr[v]), np.sort(T_lag[v]))

    def test_lag_aligned_features_have_zero_price_lookahead(self):
        rng = np.random.default_rng(7)
        T, N = 40, 5
        ret = rng.normal(0, 0.01, size=(T, N))
        sar = rng.normal(0, 1.0, size=(T, N))
        ev = (rng.random((T, N)) < 0.1).astype(float)
        A, T_lag, S = global_lag_graph(N, default_lag=1)
        f1, _ = lag_aligned_graph_features(
            A, T_lag, S, ret=ret, sar=sar, ev_8k_mat=ev, ev_8k_earn=ev, ev_news_t1=ev, ev_news_sent=ev
        )
        # Perturb returns & SAR on day t=25 and all future days >= 25
        ret2 = ret.copy(); ret2[25:] += 50.0
        sar2 = sar.copy(); sar2[25:] += 50.0
        f2, _ = lag_aligned_graph_features(
            A, T_lag, S, ret=ret2, sar=sar2, ev_8k_mat=ev, ev_8k_earn=ev, ev_news_t1=ev, ev_news_sent=ev
        )
        # Decision day t=25 features MUST be 100% invariant to day >= 25 close returns/SAR!
        np.testing.assert_allclose(f1[:26], f2[:26])


class JournalComponentsTests(unittest.TestCase):
    def test_sic_industry_graph_and_econometric_scores_causal(self):
        tks = ["A", "B", "C", "D"]
        sic = {"A": "3674", "B": "3674", "C": "3672", "D": "6021"}
        A, T_lag, _ = sic_industry_graph(tks, sic)
        self.assertAlmostEqual(np.diag(A).sum(), 0.0)
        # A, B, C share SIC2=36 -> equal incoming weights 0.5 each
        self.assertAlmostEqual(A[0, 1], 0.5)
        self.assertAlmostEqual(A[0, 2], 0.5)
        self.assertAlmostEqual(A[0, 3], 0.0)

        rng = np.random.default_rng(1)
        ret = rng.normal(0, 0.01, size=(50, 4))
        sar = rng.normal(0, 1.0, size=(50, 4))
        e1 = classical_econometric_scores(ret, sar)
        ret2 = ret.copy(); ret2[30:] += 10.0
        sar2 = sar.copy(); sar2[30:] += 10.0
        e2 = classical_econometric_scores(ret2, sar2)
        for k in ("ewma_garch", "lee_mykland", "cusum"):
            np.testing.assert_allclose(e1[k][:31], e2[k][:31])

    def test_survival_ece_risk_utility_and_lag_hurdle_net(self):
        import torch
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        p = np.array([0.9, 0.7, 0.1, 0.1, 0.05, 0.05, 0.02, 0.02, 0.01, 0.01])
        icar = np.array([0.12, 0.08] + [0.01] * 8)
        u = risk_alert_utility(y, p, icar, budgets=(0.20,))
        self.assertAlmostEqual(u["recall_at_20pct"], 1.0)
        self.assertAlmostEqual(u["tail_capture_at_20pct"], 1.0)

        ec = expected_calibration_error(y, p, n_bins=5)
        self.assertGreaterEqual(ec["ece"], 0.0)

        cif = np.cumsum(np.full((10, 10), 0.05), axis=1) * p[:, None] * 2.0
        sv = survival_onset_metrics(y, np.array([1, 2] + [0] * 8), np.clip(cif, 1e-6, 0.99), horizon=10)
        self.assertGreater(sv["c_index"], 0.9)

        pv, pt, temp = temperature_calibrate(p, y, p)
        self.assertGreater(temp, 0.0)
        self.assertEqual(len(pv), 10)
        self.assertEqual(len(pt), 10)

        net = LagHurdleNet(scale_dims=[8, 4, 4, 4], n_int_bins=10, hidden=16)
        l_cr, l_dur, l_int, gates = net(torch.randn(5, 20))
        self.assertEqual(l_cr.shape, (5, 21))
        self.assertEqual(l_dur.shape, (5, 11))
        self.assertEqual(l_int.shape, (5, 10))
        self.assertEqual(gates.shape, (5, 4))
        np.testing.assert_allclose(gates.detach().numpy().sum(axis=1), np.ones(5), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
