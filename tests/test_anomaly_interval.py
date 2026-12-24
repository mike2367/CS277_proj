import unittest

import numpy as np
import pandas as pd

from src.tasks.anomaly_interval import config, data_io


def needs_cmin(test):
    cfg = config.load()
    return unittest.skipUnless(
        cfg.precomputed.exists() or cfg.sector_map.exists(),
        "Optional CMIN-US integration data absent. Run python -m src.tasks.anomaly_interval.prepare_legacy",
    )(test)


class ConfigTests(unittest.TestCase):
    def test_loads_expected_values(self):
        cfg = config.load()
        self.assertEqual(cfg.seed, 277)
        self.assertEqual(cfg.label.horizon_H, 10)
        self.assertEqual(cfg.label.est_window, 120)
        self.assertAlmostEqual(cfg.label.alpha_main, 0.05)
        self.assertLess(cfg.train_end, cfg.valid_end)

    @needs_cmin
    def test_paths_exist(self):
        cfg = config.load()
        self.assertTrue(cfg.precomputed.is_dir())
        self.assertTrue(cfg.sector_map.is_file())


@needs_cmin
class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config.load()
        cls.ret = data_io.load_returns(cls.cfg)
        cls.cal = data_io.load_calendar(cls.cfg)
        cls.sector = data_io.load_sector_map(cls.cfg)

    def test_matrix_shape_and_calendar(self):
        self.assertEqual(self.ret.shape, (1008, 106))
        self.assertEqual(len(self.cal), 1008)
        self.assertTrue(self.cal.is_monotonic_increasing)

    def test_no_extreme_returns(self):
        self.assertEqual(int((self.ret.abs() > 0.8).sum().sum()), 0)

    def test_sector_map_covers_universe(self):
        self.assertTrue(set(self.ret.columns) <= set(self.sector.index))
        self.assertEqual(self.sector[list(self.ret.columns)].isna().sum(), 0)

    def test_sector_ex_self_identity(self):
        factors = data_io.load_factors(self.cfg)
        for t in ("AAPL", "XOM"):
            ex = data_io.sector_ex_self(self.ret, factors, t, self.sector)
            sec = self.sector[t]
            members = [c for c in self.sector[self.sector == sec].index if c in self.ret]
            others = [c for c in members if c != t]
            np.testing.assert_allclose(
                ex.dropna().to_numpy(),
                self.ret[others].mean(axis=1).dropna().to_numpy(), rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
