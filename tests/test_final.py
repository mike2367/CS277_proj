"""Regression checks for the offline benchmark, independent of private CMIN-US files."""
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.tasks.anomaly_interval.anchor import anchor_dates
from src.tasks.anomaly_interval.final_evaluation import (
    bootstrap_ap, clean_json, daily_top_k, event_set_evaluation, isolated_events, next_close_check,
)
from src.tasks.anomaly_interval.final_panel import FILINGS, PRICES, select_issuers
from src.tasks.anomaly_interval.final_figures import PLOTS, selection
from src.tasks.anomaly_interval.figure_data import load_tables
from src.tasks.anomaly_interval.final_sensitivity import detect
from src.tasks.anomaly_interval.labels import runs_hysteresis
from src.tasks.anomaly_interval.labels.evaluation import block_bootstrap_diff
from src.tasks.anomaly_interval.models.cox import breslow
from src.tasks.anomaly_interval.run_journal_benchmark import mixture
from src.tasks.anomaly_interval.run_stage1_validation import aligned_headlines, load_sec_8k_events
from src.tasks.anomaly_interval.run_stage23_benchmark import flatten_split
from src.utils.paths import REPO


class ReportTests(unittest.TestCase):
    def test_figures_match_report_and_docs(self):
        source = (REPO / "report/main.tex").read_text(encoding="utf-8")
        names = selection(source)
        self.assertTrue({"method/pipeline", "graph/circular"} <= names < set(PLOTS))
        for folder, expected in [("docs", set(PLOTS)), ("report", names)]:
            base = REPO / folder / "figures"
            self.assertEqual({p.relative_to(base).as_posix() for p in base.rglob("*.png")},
                             {name+".png" for name in expected})
        for name in names:
            file = Path("figures") / (name+".png")
            self.assertTrue((REPO / "docs" / file).read_bytes() == (REPO / "report" / file).read_bytes(), name)
        self.assertFalse(list((REPO / "report").rglob("*.json")))
        self.assertFalse(list((REPO / "report").rglob("*.csv")))

    def test_graph_data_and_gallery(self):
        r = load_tables(REPO / "results")
        links = r["edges"]
        self.assertEqual(set(r["metadata"]["tickers"]), set(r["issuers"].index))
        self.assertEqual(set(links.recipient), set(r["issuers"].index))
        self.assertEqual(len(links), 696)
        self.assertFalse(links.duplicated(["source", "recipient"]).any())
        self.assertFalse((links.source == links.recipient).any())
        self.assertTrue(links.delay.between(0, 5).all())
        np.testing.assert_allclose(links.groupby("recipient").weight.sum(), 1.)
        np.testing.assert_array_equal(np.bincount(links.delay), r["graph"]["lags"])
        for _, group in links.groupby("recipient"):
            self.assertTrue(group.weight.is_monotonic_decreasing)
            self.assertEqual(group.incoming_rank.tolist(), list(range(1, 9)))
        html = (REPO / "docs/figures/index.html").read_text(encoding="utf8")
        payload = json.loads(re.search(r"const \{nodes,sections\}=(.+);", html).group(1))
        plots = {name for section in payload["sections"].values() for name, _, _ in section}
        self.assertEqual(plots, set(PLOTS))
        self.assertEqual(len(payload["nodes"]), len(r["issuers"]))
        for node in payload["nodes"]:
            incoming = links[links.recipient == node["symbol"]]
            self.assertEqual([x[0] for x in node["sources"]], incoming.source.tolist())
            np.testing.assert_allclose([x[1:] for x in node["sources"]], incoming[["weight", "delay"]])


class CalendarTests(unittest.TestCase):
    def test_cutoff_and_out_of_range_do_not_clip(self):
        cal = pd.DatetimeIndex(["2022-03-11", "2022-03-14", "2022-03-15"])
        ts = pd.Series(pd.to_datetime(["2022-03-11 14:29:59", "2022-03-11 14:30:00",
                                      "2022-03-14 13:30:00", "2022-03-15 13:30:00",
                                      "2023-01-01 00:00:00", None], utc=True))
        dates = anchor_dates(ts, cal)
        self.assertEqual(dates.iloc[:3].tolist(), cal.tolist())
        self.assertTrue(dates.iloc[3:].isna().all())

    def test_complete_window_includes_last_legal_day(self):
        cal = pd.bdate_range("2020-12-01", periods=30)
        p = dict(cal=cal, start_idx=0, end_idx=21, tickers=["A", "B"], horizon=10,
                 X_8k=np.zeros((30, 2, 10)), G_ours=np.zeros((30, 2, 10)))
        for k in ("delta", "delta_single", "T_on", "T_off", "R_dir", "v_peak",
                  "ev_8k_any", "ev_8k_mat", "ev_8k_earn"):
            p[k] = np.zeros((30, 2))
        frame, t, _ = flatten_split(p, cal[0], cal[14])
        self.assertEqual(len(frame), 12)
        self.assertEqual(t.max()+9, 14)
        _, t, _ = flatten_split(p, cal[15], cal[-1])
        self.assertEqual(t.max()+9, len(cal)-1)

    def test_edgar_cross_check_and_study_end(self):
        checks = pd.read_csv(REPO / "data/audits/edgar_checks.csv", dtype=str)
        cal = pd.DatetimeIndex(pd.read_csv(PRICES, usecols=["date"]).date.unique()).sort_values()
        sec = load_sec_8k_events(FILINGS, cal, list(checks.ticker), "2020-12-31").set_index("canonical_id")
        self.assertEqual(len(checks), 18)
        self.assertEqual(sec.ts_utc.max().year, 2023)
        for row in checks.itertuples():
            filing = sec.loc[row.accession]
            expected = pd.Timestamp(row.accepted_et, tz="America/New_York").tz_convert("UTC")
            self.assertEqual(filing.ts_utc, expected)
            self.assertEqual(filing.ticker, row.ticker)
            self.assertIn(row.item, filing["items"].split(","))
            self.assertEqual(filing.anchor_date, pd.Timestamp(row.anchor_date))

    def test_headlines_first_occurrence_and_missing_time(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "headlines.csv"
            pd.DataFrame({"ticker": ["A"]*4, "headline": ["Hi!", "hi", "other", "late"],
                          "time": ["10:00AM", "09:00AM", None, "04:00PM"],
                          "date": ["Jan-03-22"]*3 + ["Jan-04-22"]}).to_csv(f, index=False)
            result = aligned_headlines(f, pd.bdate_range("2022-01-03", periods=2), ["A"])
            self.assertEqual(result.title.tolist(), ["hi"])
            self.assertEqual(result.anchor_date.iloc[0], pd.Timestamp("2022-01-03"))

    def test_syndication_retains_only_tickers_at_first_open(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "headlines.csv"
            pd.DataFrame({"ticker": ["A", "B", "C"], "headline": ["Story"]*3,
                          "time": ["08:00AM", "09:00AM", "10:00AM"],
                          "date": ["Jan-03-22"]*3}).to_csv(f, index=False)
            rows = aligned_headlines(f, pd.bdate_range("2022-01-03", periods=2), list("ABC"))
            self.assertEqual(rows.ticker.tolist(), ["A", "B"])
            self.assertEqual(rows.anchor_date.nunique(), 1)

    def test_issuer_filter_ignores_future_missingness_and_filings(self):
        prices = pd.DataFrame(dict(ticker=list("ABCABC"), date=pd.to_datetime(["2019-01-02"]*3+["2022-01-03"]*3),
                                   adj_close=[2, 3, 4, np.nan, 3, 4], volume=[5]*6))
        sec = pd.DataFrame(dict(ticker=list("ABC"), anchor_date=prices.date.iloc[[0, 1, 5]].values))
        meta = pd.DataFrame(dict(ticker=list("ABC"), sic=["0123"]*3, cik=[1, 1, 2]))
        keep, excluded = select_issuers(prices, sec, meta, "2020-12-31")
        self.assertEqual(keep, ["A"])
        self.assertEqual(excluded, {"B": "duplicate issuer", "C": "no training filing"})


class MetricTests(unittest.TestCase):
    def test_cox_breslow_tied_failures_and_censoring(self):
        # Two tied events out of four at risk, then one event in the two remaining subjects.
        time = np.array([1, 1, 2, 2])
        coef, base = breslow(np.zeros((4, 1)), time, np.array([True, True, False, True]), horizon=2)
        np.testing.assert_allclose(coef, 0.)
        np.testing.assert_allclose(base, [.5, .5])

    def test_fixed_budget_and_execution(self):
        df = pd.DataFrame(dict(date=[1]*4+[2]*4, ticker=list("DCBADCBA"),
                               t_idx=[1]*4+[2]*4, s_idx=list(range(4))*2))
        p = np.array([.9]*4+[.1]*4)
        np.testing.assert_array_equal(daily_top_k(df, p, 1), [3, 7])
        r = np.zeros((4, 4))
        r[1] = .75
        joint = np.zeros((8, 20))
        joint[:, 1] = 1
        result = next_close_check(df, p, joint, r)
        self.assertAlmostEqual(result["net_bps"], -10.)

    def test_event_set_keeps_zero_outcome_events(self):
        df = pd.DataFrame(dict(date=[1, 1, 2, 2, 3, 3], ticker=list("ABABAB"), group="G",
                               delta=[0, 0, 1, 1, 0, 1], has_own_8k=[True, False]*3, has_own_8k_3d=False))
        sec = pd.DataFrame(dict(anchor_date=[1, 2, 2, 3], canonical_id=list("abcd"), sec_tier="tier1_material"))
        subset = isolated_events(df, sec)
        self.assertEqual(subset.event.tolist(), ["a", "d"])
        p = np.ones(6)*.2
        result = event_set_evaluation(subset, subset, p, p)
        self.assertEqual(result["empty"], 1)
        self.assertAlmostEqual(result["set_micro_precision"], .5)
        self.assertAlmostEqual(result["set_micro_recall"], 1.)

    def test_mixture_weights_conditional_heads_by_mass(self):
        def part(p, x):
            return dict(p=np.array([p]), support=np.arange(2),
                        **{k: np.array([x]) for k in ("joint", "duration", "intensity")})
        combined = mixture([part(.1, [1., 0.]), part(.9, [0., 1.])])
        np.testing.assert_allclose(combined["joint"], [[.1, .9]])
        self.assertAlmostEqual(combined["p"][0], .5)

    def test_vectorized_detector_matches_interval_definition(self):
        z = np.abs(np.random.default_rng(4).normal(size=(90, 10)))
        for m in (2, 3, 5):
            expected = [bool(runs_hysteresis(row, 1.5, .6, m)) for row in z]
            np.testing.assert_array_equal(detect(z, 1.5, .6, m), expected)

    def test_bootstrap_equivalent_with_ties_and_short_last_block(self):
        rng = np.random.default_rng(7)
        dates = np.repeat(np.arange(57), 3)
        y = rng.integers(0, 2, len(dates))
        a, b = rng.integers(0, 6, (2, len(y))).astype(float)
        ref = block_bootstrap_diff(dates, y, a, b, n_boot=80)
        val = bootstrap_ap(dates, y, {"a": a, "b": b}, [("a", "b")], draws=80)[0]
        for key in ("diff", "ci_lo", "ci_hi"):
            self.assertAlmostEqual(ref[key], val[key], places=10)

    def test_summary_is_strict_json(self):
        self.assertEqual(json.dumps(clean_json({"a": np.float32(np.nan)}), allow_nan=False), '{"a": null}')
