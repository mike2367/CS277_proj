import json
import unittest

import pandas as pd

from src.tasks.anomaly_interval import anchor, config, dedup, extract


class DedupTests(unittest.TestCase):
    def test_canonical_normalisation(self):
        a = dedup.canonical_id("Apple Beats Q3 Estimates!")
        b = dedup.canonical_id("apple   beats q3 estimates")
        self.assertEqual(a, b)
        self.assertNotEqual(a, dedup.canonical_id("Apple misses Q3"))

    def test_stats_on_toy_frame(self):
        df = pd.DataFrame({
            "ticker": ["A", "A", "B", "B"],
            "ts_utc": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-03"], utc=True),
            "title": ["Fed cuts rates", "Fed cuts rates", "Fed cuts rates", "Apple soars"],
        })
        df = dedup.add_canonical(df)
        s = dedup.dedup_stats(df)
        self.assertEqual(s["rows"], 4)
        self.assertEqual(s["stories"], 2)
        self.assertAlmostEqual(s["same_ticker_dup_share"], 0.25)
        self.assertAlmostEqual(s["cross_ticker_story_share"], 0.5)


class AnchorTests(unittest.TestCase):
    CAL = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])  # Thu Fri Mon

    def _anchor(self, ts):
        return anchor.anchor_dates(
            pd.Series([pd.Timestamp(ts, tz="UTC")]), self.CAL).iloc[0]

    def test_preopen_anchors_same_day(self):
        # 13:00 UTC = 08:00 ET (EST, winter) on Thu
        self.assertEqual(str(self._anchor("2020-01-02 13:00").date()), "2020-01-02")

    def test_intraday_anchors_next_day(self):
        # 18:00 UTC = 13:00 ET on Thu -> Fri
        self.assertEqual(str(self._anchor("2020-01-02 18:00").date()), "2020-01-03")

    def test_post_close_anchors_next_day(self):
        # 22:00 UTC = 17:00 ET on Thu -> Fri
        self.assertEqual(str(self._anchor("2020-01-02 22:00").date()), "2020-01-03")

    def test_weekend_anchors_monday(self):
        # Sat 15:00 UTC -> Mon
        self.assertEqual(str(self._anchor("2020-01-04 15:00").date()), "2020-01-06")


class ExtractTests(unittest.TestCase):
    def test_family_assignment(self):
        df = pd.DataFrame({
            "ticker": ["AAPL", "TSLA", "XOM", "JPM"],
            "title": ["Apple beats Q3 earnings estimates",
                      "Tesla to acquire battery startup in $2 billion deal",
                      "Exxon raises dividend by 3%",
                      "Fed signals rate cut amid inflation concerns"],
        })
        out = extract.extract_frame(df)
        self.assertEqual(out["event_code"].tolist(), ["C1", "M1", "F1", "R1"])
        self.assertEqual(out["event_type"].tolist(),
                         ["Earnings", "M&A", "Financing", "Macro/Reg"])
        self.assertEqual(out["scope"].tolist()[-1], "market")
        self.assertAlmostEqual(out.loc[1, "magnitude_usd_bn"], 2.0)
        self.assertAlmostEqual(out.loc[2, "magnitude_pct"], 3.0)

    def test_no_substring_entity_hits(self):
        df = pd.DataFrame({
            "ticker": ["AAPL"],
            "title": ["Forget Your iPhone X, Ignore The Samsung And Pixel 2 Choices"],
        })
        out = extract.extract_frame(df)
        ents = json.loads(out["entities"].iloc[0])
        self.assertNotIn("XEL", ents["mentioned"])


class SplitIntegrityTests(unittest.TestCase):
    @unittest.skipUnless(config.load().precomputed.exists() or config.load().sector_map.exists(),
                         "Optional CMIN-US integration data absent. Run python -m src.tasks.anomaly_interval.prepare_legacy")
    def test_no_story_crosses_splits(self):
        ev = pd.read_parquet(config.load().precomputed / "events.parquet",
                             columns=["canonical_id", "split"])
        chk = ev.groupby("canonical_id")["split"].nunique()
        self.assertEqual(int((chk > 1).sum()), 0)
        self.assertEqual(set(ev["split"].unique()), {"train", "valid", "test"})


if __name__ == "__main__":
    unittest.main()
