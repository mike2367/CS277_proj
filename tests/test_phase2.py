import unittest

import numpy as np
import pandas as pd

from src.tasks.anomaly_interval.estimation import huber_fit
from src.tasks.anomaly_interval.labels import runs_of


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


class LabelLogicTests(unittest.TestCase):
    """Interval semantics on synthetic SAR series via a tiny fake Labeler."""

    def _fake(self, sar_row):
        from src.tasks.anomaly_interval.labels import Labeler
        lb = Labeler.__new__(Labeler)
        lb.sar = pd.DataFrame({"S": sar_row})
        lb.ar = pd.DataFrame({"S": sar_row})
        lb.cal = lb.sar.index
        lb.tickers = ["S"]
        lb.cum = np.vstack([np.zeros((1, 1)), lb.sar.fillna(0).to_numpy().cumsum(axis=0)])
        lb.arv = lb.sar.fillna(0).to_numpy()
        lb.arr = lb.ar.fillna(0).to_numpy()
        return lb

    def test_zcar_matches_definition(self):
        sar = np.arange(1, 21, dtype=float)
        lb = self._fake(sar)
        z = lb.zcar(0, 0, 5)
        for k in range(1, 6):
            self.assertAlmostEqual(z[k - 1], sar[:k].sum() / np.sqrt(k))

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


if __name__ == "__main__":
    unittest.main()
