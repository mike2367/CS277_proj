"""Evaluate the saved forecasts without retraining or changing the test population."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, mean_pinball_loss

from .final_panel import PRICES, input_hashes
from .final_sensitivity import sensitivity, rank_stability
from .graph.relations import fit_event_anomaly_lag_graph
from .models import temperature_calibrate
from .models.cox import predict_cox
from threadpoolctl import threadpool_limits
from .labels.evaluation import (affected_set_metrics, block_bootstrap_diff, expected_calibration_error,
                                survival_onset_metrics)
from .run_stage23_benchmark import evaluate_arm, price_filing_features


def graph_stability(panel):
    """Refit on two disjoint halves of the training years and compare incoming edges."""
    cal = pd.DatetimeIndex(panel["dates"])
    indices = np.flatnonzero((cal.year >= 2016) & (cal.year <= 2020))
    graphs = [fit_event_anomaly_lag_graph(panel["ret"][idx], panel["sar"][idx],
                                           panel["ev_8k_mat"][idx]) for idx in np.array_split(indices, 2)]
    (a, t, _), (b, u, _) = graphs
    shared = (a > 0) & (b > 0)
    return dict(shared=shared.sum(), edges_first=(a > 0).sum(), edges_second=(b > 0).sum(),
                jaccard=shared.sum()/((a > 0) | (b > 0)).sum(), identical_lags=((t == u) & shared).sum(),
                lags=np.bincount(panel["T_graph"][panel["A_graph"] > 0], minlength=6))


def cox_predictions(panel, sec, tr, va, te):
    dates, tickers = pd.DatetimeIndex(panel["dates"]), panel["tickers"]
    sar = pd.DataFrame(panel["sar"], index=dates, columns=tickers)
    ret = pd.DataFrame(panel["ret"], index=dates, columns=tickers)
    price, filings, _, _ = price_filing_features(sar, ret, PRICES, sec)
    np.testing.assert_array_equal(filings[:, :, 1], panel["ev_8k_mat"])
    local = np.concatenate([price, filings], axis=2)
    with threadpool_limits(limits=1):
        (pv, jv), (pt, jt) = predict_cox(tr, *[local[d.t_idx, d.s_idx] for d in (tr, va, te)])
    cv, ct, temperature = temperature_calibrate(pv, va.delta.to_numpy(), pt)
    return [dict(p=p, joint=j, raw=raw, temperature=temperature) for p, j, raw in [(cv, jv, pv), (ct, jt, pt)]]


def daily_top_k(frame, scores, k=4):
    """Use only each session's cross-section. Break ties lexically by ticker."""
    ranked = frame[["date", "ticker"]].assign(score=np.asarray(scores), pos=np.arange(len(frame)))
    if k < 1 or not np.isfinite(ranked.score).all() or ranked.duplicated(["date", "ticker"]).any():
        raise ValueError("Rank finite scores once per ticker and date with a positive budget")
    ordered = ranked.sort_values(["date", "score", "ticker"], ascending=[True, False, True])
    return ordered.groupby("date", sort=False).head(k).pos.to_numpy()


def interval_magnitude(df, ar):
    t, s = df.t_idx.to_numpy(), df.s_idx.to_numpy()
    cum = np.vstack([np.zeros(ar.shape[1]), np.nancumsum(ar, axis=0)])
    return np.where(df.delta == 1, np.abs(cum[t+df.T_off.to_numpy(), s] -
                                         cum[t+df.T_on.to_numpy()-1, s]), 0.0)


def alert_scores(df, scores, mag, k=4):
    idx = daily_top_k(df, scores, k)
    y = df.delta.to_numpy()
    return dict(alerts=len(idx), recall=y[idx].sum()/y.sum(), precision=y[idx].mean(),
                lift=y[idx].mean()/y.mean(), capture=mag[idx].sum()/mag.sum())


def next_close_check(df, scores, conditional, returns):
    """Enter at anchor close and exit next close. No use of the overnight gap preceding the signal."""
    idx = daily_top_k(df, scores)
    sub = df.iloc[idx]
    direction = np.where(conditional[idx, 1::2].sum(axis=1) >= .5, 1, -1)
    gross = direction * returns[sub.t_idx.to_numpy()+1, sub.s_idx.to_numpy()]
    if not np.isfinite(gross).all():
        raise ValueError("Missing execution prices")
    return dict(n=len(idx), gross_bps=gross.mean()*1e4, net_bps=gross.mean()*1e4-10,
                positive_net=(gross > .001).mean())


def isolated_events(df, filings):
    """Each included open has exactly one material filing across issuers, selected without outcomes."""
    events = filings[filings.sec_tier.isin(["tier1_material", "tier2_corporate"])]
    events = events[~events.anchor_date.duplicated(keep=False)].set_index("anchor_date")
    ids = df.date.map(events.canonical_id)
    eligible = ids.notna() & ~df.has_own_8k & ~df.has_own_8k_3d
    return df.loc[eligible, ["ticker", "group", "delta", "date"]].assign(event=ids[eligible])


def event_set_evaluation(val, test, pv, pt, by_group=False):
    """Micro-F1 threshold chosen on validation only. Keep empty realized sets."""
    def dataset(frame, scores):
        data = frame.assign(score=scores[frame.index.to_numpy()])
        if by_group:
            data = data.groupby(["event", "group"], as_index=False).agg(
                delta=("delta", "max"), score=("score", "max"))
        return data
    va, te = dataset(val, pv), dataset(test, pt)
    def f1(threshold):
        alerts = va.score >= threshold
        return 2 * va.delta[alerts].sum() / max(1, alerts.sum() + va.delta.sum())
    threshold = max(np.quantile(va.score, np.linspace(.80, .99, 39)), key=f1)
    key = "group" if by_group else "ticker"
    true, pred = [], []
    for _, frame in te.groupby("event"):
        true.append(set(frame.loc[frame.delta == 1, key]))
        pred.append(set(frame.loc[frame.score >= threshold, key]))
    return dict(affected_set_metrics(true, pred), threshold=threshold, targets=len(te),
                empty=sum(not x for x in true), validation_events=va.event.nunique())


def empirical_groups(te, panel, sec):
    """Zero-disclosure controls use filings alone. No assumption of continuous news coverage."""
    t, s = te.t_idx.to_numpy(), te.s_idx.to_numpy()
    count = pd.DataFrame(panel["ev_8k_any"]).rolling(7, center=True, min_periods=1).sum().to_numpy()[t, s]
    prior = pd.DataFrame(panel["sar"]).rolling(3).sum().to_numpy()[t-1, s] / np.sqrt(3)
    votes = sec[sec["items"].fillna("").str.contains(r"(?:^|,)\s*5\.07(?:,|$)")]
    vote = pd.MultiIndex.from_frame(te[["ticker", "date"]]).isin(
        pd.MultiIndex.from_frame(votes[["ticker", "anchor_date"]]))
    earnings = te.has_own_8k_earn.to_numpy()
    cohorts = {"No filing within three sessions": count == 0,
               "Shareholder vote, no earnings": vote & ~earnings,
               "Other material filing": te.has_own_8k_mat.to_numpy() & ~earnings,
               "Earnings": earnings,
               "Isolated earnings, no prior shock": earnings & (count == 1) & (np.abs(prior) < 2)}
    rows = []
    for name, mask in cohorts.items():
        frame = te[mask]
        rows.append(dict(group=name, n=len(frame), single_hits=int(frame.delta_single.sum()),
                         single=frame.delta_single.mean(), hits=int(frame.delta.sum()), rate=frame.delta.mean()))
    return rows


def intensity_summary(train, test, pred, sar):
    tr, te = train[train.delta == 1], test[test.delta == 1]
    observed = te.v_peak.to_numpy()
    def category(df):
        return np.select([df.has_own_8k_earn, df.has_own_8k_mat, df.has_own_8k], [3, 2, 1], 0)
    typical = tr.v_peak.median()
    event_median = tr.groupby(category(tr)).v_peak.median()
    p = pred["intensity"][test.delta.to_numpy() == 1]
    grid = pred["support"]
    quantiles = {q: grid[(p.cumsum(axis=1) >= q).argmax(axis=1)] for q in (.1, .5, .9)}
    estimates = {"constant": np.full(len(te), typical),
                 "filing_category": event_median.reindex(category(te)).fillna(typical).to_numpy(),
                 "first_close_oracle": abs(sar[te.t_idx, te.s_idx]), "hybrid": quantiles[.5]}
    return {"mae": {k: np.mean(np.abs(observed-est)) for k, est in estimates.items()},
            "pinball": {str(q): mean_pinball_loss(observed, v, alpha=q) for q, v in quantiles.items()},
            "rho": spearmanr(observed, p @ grid).statistic}


def subgroup_results(te, scores):
    rows = []
    for col, keys in [("year", te.date.dt.year), ("industry", te.group), ("liquidity", te.liquidity),
                      ("filing", np.select([te.has_own_8k_earn, te.has_own_8k_mat, te.has_own_8k],
                                           ["earnings", "other material", "other filing"], default="none"))]:
        for name, df in te.groupby(keys):
            rows.append({"slice": col, "group": str(name), "n": len(df), "positives": df.delta.sum(),
                         "rate": df.delta.mean(),
                         **{model: average_precision_score(df.delta, scores[model][df.index])
                            for model in ("local", "market", "lag", "hybrid")}})
    return rows


def news_results(df):
    hits = df[df.delta == 1]
    y = (hits.R > 0).to_numpy(int)
    result = dict(n=len(df), start=str(df.date.min().date()), end=str(df.date.max().date()),
                  n_news=int(df.has_news.sum()), hits=len(hits))
    for name in ("local", "news"):
        result[name] = dict(ap=average_precision_score(df.delta, df[name]),
                            direction=roc_auc_score(y, hits[name+"_dir"]))
    result["difference"] = block_bootstrap_diff(
        hits.date.to_numpy(), y, hits.news_dir.to_numpy(), hits.local_dir.to_numpy(),
        metric="auroc", n_boot=1000)
    return result


def clean_json(x):
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def bootstrap_ap(dates, y, scores, comparisons, draws=1000, seed=277):
    """Resample intact date blocks. Sort each model once and keep all score ties together."""
    _, day = np.unique(dates, return_inverse=True)
    block = day // 20
    n = block.max() + 1
    rng = np.random.default_rng(seed)
    counts = np.array([np.bincount(row, minlength=n) for row in rng.integers(n, size=(draws, n))])
    ap = {}
    for model in sorted({name for pair in comparisons for name in pair}):
        score = scores[model]
        order = np.argsort(-score, kind="stable")
        observed = y[order]
        positives = np.flatnonzero(observed)
        # At each positive, precision uses all items up through the final tied score.
        ends = np.searchsorted(-score[order], -score[order][positives], side="right") - 1
        b = block[order]
        estimates = []
        for freq in counts:
            weights = freq[b]
            tp = (observed * weights).cumsum()[ends]
            total = weights.cumsum()[ends]
            precision = tp / np.maximum(total, 1)
            estimates.append(np.sum(precision * weights[positives]) / tp[-1] if tp[-1] else np.nan)
        ap[model] = np.asarray(estimates)
    rows = []
    for model, base in comparisons:
        differences = ap[model] - ap[base]
        lo, hi = np.nanquantile(differences, [.025, .975])
        point = average_precision_score(y, scores[model]) - average_precision_score(y, scores[base])
        rows.append(dict(model=model, baseline=base, diff=point, ci_lo=lo, ci_hi=hi,
                         draws=int(np.isfinite(differences).sum())))
    return rows


def evaluate(out: Path):
    meta = json.loads((out / "fit.json").read_text(encoding="utf8"))
    if meta["inputs"] != input_hashes():
        raise ValueError("Source data changed since training")
    with np.load(out / "panel.npz") as saved:
        panel = dict(saved)
    tr, va, te = [pd.read_csv(out / (name+".csv"), parse_dates=["date"]) for name in ("train", "val", "test")]
    sec = pd.read_csv(out / "sec.csv", parse_dates=["anchor_date"])
    cal = pd.read_csv(out / "calib.csv")
    cases_va, cases_te = isolated_events(va, sec), isolated_events(te, sec)
    y = te.delta.to_numpy()
    mag = interval_magnitude(te, panel["ar"])
    dates = te.date.to_numpy()
    results = dict(metadata=meta, splits={}, models={}, cohorts=empirical_groups(te, panel, sec),
                   calibration=dict(single=cal.fpr_alpha_main.mean(), hysteresis=cal.fpr_hyst_alpha_main.mean(),
                                    fallback=int((cal.placebo_source != "quiet_clean").sum())),
                   sets={}, bootstrap=[], simulation={}, seeds={}, calibration_curves={})
    for name, frame in zip(("train", "validation", "test"), (tr, va, te)):
        results["splits"][name] = dict(n=len(frame), hits=frame.delta.sum(), rate=frame.delta.mean(),
                                       first=str(frame.date.min().date()), last=str(frame.date.max().date()),
                                       maturity=str(pd.Timestamp(panel["dates"][frame.t_idx.max()+9]).date()))
    results["onset"] = dict(first=(te.loc[te.delta == 1, "T_on"] == 1).mean(),
                            censored=te.right_censored.sum()/y.sum())
    scores = {}
    results["graph"] = graph_stability(panel)
    for name in [*meta["models"], "cox"]:
        if name == "cox":
            v, t = cox_predictions(panel, sec, tr, va, te)
            # Supply the same training-only duration/intensity priors as the linear comparator.
            for split, pred in zip(("val", "test"), (v, t)):
                with np.load(out / f"{split}_prior.npz") as prior:
                    pred.update({k: prior[k] for k in ("duration", "support", "intensity")})
        else:
            with np.load(out / f"val_{name}.npz") as z, np.load(out / f"test_{name}.npz") as w:
                v, t = dict(z), dict(w)
        pv, pt = v["p"], t["p"]
        scores[name] = pt
        ranked = "joint" not in t
        r = evaluate_arm(va, pv, None if ranked else v, te, pt, None if ranked else t, rank_only=ranked)
        if name != "prior":
            r.update(alert_scores(te, pt, mag))
        if not ranked:
            curve = expected_calibration_error(y, pt)
            r["ece"] = curve["ece"]
            if "raw" in t:
                r["raw_ece"] = expected_calibration_error(y, t["raw"])["ece"]
                r["raw_brier"] = np.mean((y - t["raw"])**2)
                r["temperature"] = float(t["temperature"])
            if "seed_scores" in t:
                results["seeds"][name] = [average_precision_score(y, x) for x in t["seed_scores"]]
            if name == "net":
                results["gates"] = {}
                for cohort, mask in (("Earnings", te.has_own_8k_earn),
                                     ("Other filing", te.has_own_8k & ~te.has_own_8k_earn),
                                     ("No filing", ~te.has_own_8k)):
                    results["gates"][cohort] = t["gates"][mask.to_numpy()].mean(axis=0)
            # Conditional onset masses sum to one. Reattach calibrated occurrence only once.
            cif = pt[:, None] * np.cumsum(t["joint"].reshape(len(y), 10, 2).sum(axis=2), axis=1)
            np.testing.assert_allclose(cif[:, -1], pt, atol=1e-6)
            r.update(survival_onset_metrics(y, te.T_on.to_numpy(), cif))
            if name in ("local", "market", "lag", "hybrid", "rewired", "static"):
                results["sets"][name] = {scope: event_set_evaluation(cases_va, cases_te, pv, pt, group)
                                         for scope, group in [("stocks", False), ("groups", True)]}
                results["simulation"][name] = next_close_check(te, pt, t["joint"], panel["ret"])
                results["calibration_curves"][name] = curve
            if name == "hybrid":
                results["intensity"] = intensity_summary(tr, te, t, panel["sar"])
                results["examples"] = []
                for ticker in ("NFLX", "AAPL", "HD"):
                    row = te[te.has_own_8k_earn & (te.ticker == ticker)].iloc[0]
                    z = panel["sar"][row.t_idx:row.t_idx+10, row.s_idx].cumsum() / np.sqrt(np.arange(1, 11))
                    thresholds = cal.loc[cal.ticker == ticker].iloc[0]
                    results["examples"].append(dict(ticker=ticker, date=str(row.date.date()),
                        risk=pt[row.name], on=row.T_on, off=row.T_off, path=z,
                        high=thresholds.theta_alpha_main, low=thresholds.theta_low_alpha_main))
                slices = {"Earnings": te.has_own_8k_earn, "No filing": ~te.has_own_8k,
                          "Other filing": te.has_own_8k & ~te.has_own_8k_earn}
                results["incidence"] = {}
                for label, mask in slices.items():
                    observed = (te.T_on[mask].to_numpy()[:, None] <= np.arange(1, 11)) & y[mask, None].astype(bool)
                    results["incidence"][label] = dict(n=mask.sum(), observed=observed.mean(axis=0),
                                                       predicted=cif[mask].mean(axis=0))
        results["models"][name] = r
        print(f"{name:12s} AP {r['ap']:.5f}", flush=True)
    results["subgroups"] = subgroup_results(te, scores)
    results["news"] = news_results(pd.read_csv(out / "news.csv", parse_dates=["date"]))
    results["budgets"] = {name: [alert_scores(te, scores[name], mag, k) for k in (1, 2, 4, 8, 16)]
                          for name in ("price", "local", "market", "lag", "hybrid")}
    if not (out / "sensitivity.csv").exists():
        sensitivity(out)
    results["sensitivity"] = rank_stability(out).to_dict("records")
    results["bootstrap"] = bootstrap_ap(dates, y, scores, [
        ("local", "price"), ("market", "local"), ("lag", "market"),
        ("lag", "static"), ("lag", "rewired"), ("hybrid", "local"),
        ("hybrid", "market"), ("hybrid", "lag"), ("hybrid", "net_local"), ("hybrid", "cox")])
    summary = clean_json(results)
    (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    from .final_figures import render
    render(out, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    evaluate(parser.parse_args().out)
