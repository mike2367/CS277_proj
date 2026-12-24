"""Small, inspectable exports from the evaluated run. Matrix rows are recipients."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


def export_graph(panel, metadata, directory):
    symbols = panel["tickers"]
    nodes = metadata.set_index("ticker").loc[symbols, ["name", "sic", "group", "liquidity"]]
    weights, delays = panel["A_graph"], panel["T_graph"]
    if not np.allclose(weights.sum(axis=1), 1) or weights.diagonal().any():
        raise ValueError("Expected row-normalized non-self graph")
    v, u = np.nonzero(weights)
    edges = pd.DataFrame({"source": symbols[u], "recipient": symbols[v],
                          "weight": weights[v, u], "delay": delays[v, u]})
    edges.sort_values(["recipient", "weight", "source"], ascending=[True, False, True], inplace=True)
    edges["incoming_rank"] = edges.groupby("recipient").cumcount()+1
    directory.mkdir(exist_ok=True, parents=True)
    nodes.to_csv(directory / "issuers.csv")
    edges.to_csv(directory / "edges.csv", index=False)


def export_diagnostics(out, panel, test):
    """Store only aggregates needed to redraw the supplementary diagnostics."""
    folder = out / "diagnostics"
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(out / "test_hybrid.npz") as z:
        probability = z["p"]
        joint = z["joint"].reshape(-1, 10, 2).sum(axis=2)
        lengths = z["duration"]
        peak = z["intensity"] @ z["support"]
    frame = test[["date", "delta", "T_on", "duration", "right_censored", "v_peak"]].copy()
    frame["risk"] = probability
    frame["predicted_peak"] = peak
    monthly = frame.groupby(frame.date.dt.strftime("%Y-%m")).agg(
        rows=("delta", "size"), hits=("delta", "sum"), observed=("delta", "mean"), forecast=("risk", "mean"))
    monthly.to_csv(folder / "monthly.csv")
    positive = frame[frame.delta == 1].copy()
    positive["bin"] = pd.qcut(positive.predicted_peak, 10, labels=False, duplicates="drop")
    positive.groupby("bin").agg(n=("v_peak", "size"), forecast=("predicted_peak", "mean"),
                                 observed=("v_peak", "mean"), median=("v_peak", "median")).to_csv(folder / "intensity.csv")
    days = np.arange(1, 11)
    frequency = pd.DataFrame({"day": days,
        "onsets": [(positive.T_on == d).sum() for d in days],
        "predicted_onsets": (probability[:, None] * joint).sum(axis=0),
        "finished": [(~positive.right_censored & (positive.duration == d)).sum() for d in days],
        "censored": [(positive.right_censored & (positive.duration == d)).sum() for d in days]})
    frequency.to_csv(folder / "intervals.csv", index=False)
    cases = []
    for ticker in ("NFLX", "AAPL", "HD"):
        row = test[test.has_own_8k_earn & (test.ticker == ticker)].iloc[0]
        i = row.name
        for k in days:
            cases.append(dict(ticker=ticker, day=k, observed=int(row.T_on <= k <= row.T_off),
                              onset_mass=probability[i]*joint[i, k-1],
                              expected_length=lengths[i] @ np.arange(1, 12)))
    pd.DataFrame(cases).to_csv(folder / "case_forecasts.csv", index=False)
    # A fixed cross-sectional quota on each date; retain every attainable budget.
    companies = len(panel["tickers"])
    if len(test) % companies or not np.array_equal(test.s_idx.to_numpy().reshape(-1, companies),
                                                    np.tile(np.arange(companies), (len(test)//companies, 1))):
        raise ValueError("The alert curve requires complete, ticker-ordered panels")
    curves = []
    y = test.delta.to_numpy().reshape(-1, companies)
    for name in ("price", "local", "market", "lag", "hybrid"):
        with np.load(out / f"test_{name}.npz") as z:
            rank = np.argsort(-z["p"].reshape(y.shape), axis=1, kind="stable")
        hits = np.take_along_axis(y, rank, axis=1).sum(axis=0).cumsum()
        for k, count in enumerate(hits, 1):
            curves.append(dict(model=name, daily_alerts=k, hits=count,
                               precision=count/(k*len(y)), recall=count/y.sum()))
    pd.DataFrame(curves).to_csv(folder / "daily_ranking.csv", index=False)


def export_tables(out: Path, summary, panel, test):
    """Write benchmark, graph and diagnostic inputs without copying raw predictions."""
    target = out / "benchmark"
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    export_graph(panel, pd.read_csv(out / "meta.csv", dtype=str), out / "graph")
    export_diagnostics(out, panel, test)


def load_tables(folder: Path):
    r = json.loads((folder / "benchmark/metrics.json").read_text(encoding="utf8"))
    r["issuers"] = pd.read_csv(folder / "graph/issuers.csv", dtype=str).set_index("ticker")
    r["edges"] = pd.read_csv(folder / "graph/edges.csv")
    for name in ("monthly", "intensity", "intervals", "case_forecasts", "daily_ranking"):
        r["intensity_bins" if name == "intensity" else name] = pd.read_csv(
            folder / "diagnostics" / (name + ".csv"))
    return r
