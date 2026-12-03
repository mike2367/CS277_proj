"""Measure the frozen 20-day score test's size on a full-shape independent null."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from demo.src.graph.full_graph_experiment import (
    BINS, DRAWS, H, OUT as GRAPH_OUT, Q, ROOT, SEED, SUPPORT_MIN, TRAIN_END,
    adjust, corrected_fit, score_null,
)


OUT = GRAPH_OUT / "full_shape_calibration"
SHAPE = (110, 503, 21)
REPLICATES = 200
RHO = 0.30
BURN_IN = 100
BANDWIDTH = 20
CAP_SECONDS = 35 * 60
OUTPUT_RESERVE_SECONDS = 45
FROZEN_ARTIFACTS = (
    "events.parquet", "prices.parquet", "full_panel.npz", "data_audit.json", "train_graph.npz",
    "graph_edges.csv", "graph_metrics.json", "synthetic_metrics.csv", "synthetic_metrics.json",
    "label_calibration.csv", "labels.parquet", "prediction_features.npz", "prediction_protocol.json",
    "prediction_metrics.csv", "prediction_metrics.json", "prediction_uncertainty.csv",
    "predictions.parquet", "calibration/protocol.json", "calibration/calibration_metrics.json",
)
FROZEN_SOURCE = (
    "demo/src/graph/full_graph_experiment.py", "demo/src/graph/graph_calibration_experiment.py",
    "demo/src/baseline/graph_prediction_experiment.py",
)


def fingerprints():
    paths = [ROOT / p for p in FROZEN_SOURCE]
    paths += [GRAPH_OUT / p for p in FROZEN_ARTIFACTS]
    paths.append(Path(__file__).resolve())
    receipt = {}
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt[path.relative_to(ROOT).as_posix()] = {
            "sha256": digest, "mtime_ns": path.stat().st_mtime_ns,
        }
    return receipt


def inherited_profile():
    with np.load(GRAPH_OUT / "full_panel.npz") as panel:
        training = panel["calendar"] <= TRAIN_END
        x = panel["x"][:, training]
        total = panel["dedup_total"][:, training]
        codes, tickers, calendar = panel["codes"], panel["tickers"], panel["calendar"][training]
    if x.shape != SHAPE or total.shape != SHAPE[:2] or x.dtype != np.bool_:
        raise ValueError("The frozen binary training panel has unexpected dimensions or dtype")
    occupied = x[:, H:]
    total = total[:, H:]
    if (total < occupied.sum(axis=2)).any():
        raise ValueError("An inherited headline total is smaller than the number of occupied types")
    prevalence = occupied.mean(axis=1)
    background = total.mean(axis=1) - prevalence.sum(axis=1)
    if (background < 0).any():
        raise ValueError("The inherited mean implies a negative background Poisson rate")
    np.testing.assert_allclose(background, (total - occupied.sum(axis=2)).mean(axis=1), atol=1e-12)
    return prevalence, background, codes, tickers, calendar


def protocol(prevalence, background, codes, tickers, calendar, receipt):
    return {
        "question": "Does the frozen 20-day graph score procedure control family-wise rejection on a known no-cross-type null at the real graph's dimensions?",
        "pipeline_step": "No real graph fitting or reranking, price label calculation, or prediction.",
        "design": {"planned_panels": REPLICATES, "seed": SEED,
                   "tickers": SHAPE[0], "calendar_days": SHAPE[1], "types": codes.tolist(),
                   "profile_calendar_start": str(calendar[0]), "profile_calendar_end": str(calendar[-1]),
                   "scored_dates_per_panel": SHAPE[1] - H, "first_scored_zero_based_index": H,
                   "profile_first_estimation_date": str(calendar[H]), "burn_in_days": BURN_IN,
                   "lag_one_autocorrelation": RHO, "sample_size_adaptation": False},
        "generator": {
            "typed_prevalence": "Each ticker/type p equals its inherited binary occupancy mean over 2018–2019 estimation dates.",
            "transition": "Independent Bernoulli stationary start with p. Thereafter event probability is (1 − 0.30) × p + 0.30 × previous occupancy.",
            "background": "Independent Poisson count with rate mean inherited dedup total minus sum of mean typed binary occupancies per ticker.",
            "null": "Pair-excluded volume contains only other independent types and background. Holding target and nuisance paths fixed, a stationary source has ticker-specific constant mean and the residuals sum to zero within ticker.",
            "coverage_limit": "Inherited zero frequencies remain structural zeros. The generator does not represent shared volume shocks, serial unobserved coverage or news-free spells beyond its Markov law.",
            "zero_news_tickers": tickers[(prevalence == 0).all(axis=1) & (background == 0)].tolist(),
            "background_rate_by_ticker": dict(zip(tickers.tolist(), background.tolist())),
            "per_code_prevalence_across_tickers": {
                str(code): {"min": float(p.min()), "mean": float(p.mean()), "max": float(p.max()),
                            "zero_prevalence_tickers": int((p == 0).sum())}
                for code, p in zip(codes, prevalence.T)
            },
        },
        "inference": {"method": "Frozen corrected_fit and score_null", "bandwidth_days": BANDWIDTH,
                      "lags": [list(pair) for pair in BINS], "draws": DRAWS,
                      "multipliers": "The frozen test uses one fixed seed and the same multiplier draws for each panel.",
                      "support_min_for_each_node": SUPPORT_MIN, "family_hypotheses": 420,
                      "unsupported_p": 1, "minimum_p": 1 / (DRAWS + 1), "alpha": Q,
                      "primary": "Any Holm rejection per independent panel, with two-sided exact binomial 95% interval.",
                      "secondary": "Any BH rejection, selection counts, p quantiles and support diagnostics.",
                      "smallest_holm_threshold": Q / 420,
                      "tail_resolution": "At the first Holm step a passing pair requires zero exceedances."},
        "compute": {"cap_seconds": CAP_SECONDS, "blas_threads": 2,
                    "serialization_reserve_seconds": OUTPUT_RESERVE_SECONDS,
                    "partial_policy": "If cost reaches the cap, report all finished panels with their realized denominator. A new panel starts only when its previous longest runtime plus output time fits."},
        "frozen_fingerprints": receipt,
    }


def make_markov_panel(rng, prevalence, background, days):
    state = rng.random(prevalence.shape) < prevalence
    onset = (1 - RHO) * prevalence
    for _ in range(BURN_IN):
        state = rng.random(prevalence.shape) < onset + RHO * state
    paths = np.empty((days,) + prevalence.shape, dtype=bool)
    paths[0] = state
    for t in range(1, days):
        paths[t] = rng.random(prevalence.shape) < onset + RHO * paths[t - 1]
    counts = paths.transpose(1, 0, 2).astype(np.int32)
    total = counts.sum(axis=2, dtype=np.int32) + rng.poisson(
        background[:, None], size=counts.shape[:2]
    ).astype(np.int32)
    return counts, total


def self_check():
    rng = np.random.default_rng(SEED)
    p = np.array([[0.0, 0.2, 0.9], [0.02, 0.5, 1.0]])
    background = np.array([0., 2.])
    x, total = make_markov_panel(rng, p, background, days=20_000)
    assert not x[0, :, 0].any() and x[1, :, 2].all()
    np.testing.assert_allclose(x.mean(axis=1), p, atol=.02)
    previous, nxt = x[:, :-1], x[:, 1:]
    for state in (0, 1):
        rows = previous == state
        n = rows.sum(axis=1)
        observed = np.divide((rows * nxt).sum(axis=1), n, where=n > 0, out=np.zeros_like(p))
        expected = (1 - RHO) * p + RHO * state
        np.testing.assert_allclose(observed[n >= 200], expected[n >= 200], atol=.08)
    background_sample = total - x.sum(axis=2)
    assert (background_sample >= 0).all()
    np.testing.assert_allclose(background_sample.mean(axis=1), background, atol=.04)
    print("Toy Markov stationary means, transition probabilities, structural zeros, and background passed.")


def summarize(panels, pairs, supports, observed, prevalence, codes, info, runtime):
    result = {"protocol": info, "completed_panels": len(panels), "completed_as_planned": len(panels) == REPLICATES,
              "runtime_seconds": runtime,
              "pair_tests": len(pairs), "eligible_pair_tests": int(pairs.eligible.sum()),
              "eligible_pairs_per_panel_range": [int(panels.eligible_pairs.min()), int(panels.eligible_pairs.max())],
              "zero_exceedance_pair_tests": int((pairs.exceedances == 0).sum()),
              "panels_with_any_zero_exceedance": int((panels.zero_exceedance_pairs > 0).sum()),
              "min_p": float(pairs.p.min()),
              "marginal_eligible_p_quantiles": {
                  str(q): float(pairs.loc[pairs.eligible, "p"].quantile(q)) if pairs.eligible.any() else None
                  for q in (0.00, .01, .05, .25, .50, .75, .95, 1.00)
              },
              "max_absolute_realized_occupancy_prevalence_error": float(np.max(np.abs(observed - prevalence))),
              "per_node_support": {
                  str(code): {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max()),
                              "panels_below_support_min": int((n < SUPPORT_MIN).sum()),
                              "generated_mean_occupancy": float(o.mean()),
                              "inherited_mean_occupancy": float(p.mean())}
                  for code, n, o, p in zip(codes, supports.T, observed.T, prevalence.T)
              }}
    for name in ("holm", "bh"):
        numbers = panels[f"{name}_edges"].to_numpy()
        selections = int((numbers > 0).sum())
        interval = binomtest(selections, len(panels)).proportion_ci()
        result[name] = {
            "panels_with_any": selections, "fraction": selections / len(panels),
            "fraction_exact_95ci": [interval.low, interval.high],
            "total_selected_pairs": int(numbers.sum()), "max_selected_pairs_per_panel": int(numbers.max()),
        }
    memory = psutil.Process().memory_info()
    result["process_memory_mib"] = getattr(memory, "peak_wset", memory.rss) / 2 ** 20
    result["process_memory_measure"] = "peak working set" if hasattr(memory, "peak_wset") else "final RSS"
    return result


def run_calibration(profile, info):
    saved = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    if saved != info:
        raise ValueError("The current source or inherited data differ from the frozen full-shape protocol")
    prevalence, background, codes, _, _ = profile
    started = perf_counter()
    rng = np.random.default_rng(SEED)
    pair_rows, panel_rows, supports = [], [], []
    observed = np.zeros_like(prevalence, dtype=np.int64)
    u, v = np.where(~np.eye(SHAPE[2], dtype=bool))
    longest_panel_seconds = 0.
    for rep in range(1, REPLICATES + 1):
        if perf_counter() - started + longest_panel_seconds + OUTPUT_RESERVE_SECONDS >= CAP_SECONDS:
            break
        start = perf_counter()
        counts, total = make_markov_panel(rng, prevalence, background, SHAPE[1])
        observed += counts[:, H:].sum(axis=1)
        fit = corrected_fit(counts, total)
        inference = score_null(fit, BANDWIDTH)
        p = inference["pvalues"]
        bh, holm = adjust(p)
        supports.append(fit["support"])
        seconds = perf_counter() - start
        longest_panel_seconds = max(longest_panel_seconds, seconds)
        panel_rows.append({
            "panel": rep, "hypotheses": len(u), "scored_dates": SHAPE[1] - H,
            "eligible_pairs": int(inference["eligible"].sum()), "min_p": float(p.min()),
            "zero_exceedance_pairs": int((inference["exceedances"][u, v] == 0).sum()),
            "bh_edges": int((bh <= Q).sum()), "holm_edges": int((holm <= Q).sum()),
            "runtime_seconds": seconds,
        })
        pair_rows.append(pd.DataFrame({
            "panel": rep, "source": codes[u], "target": codes[v],
            "source_support": fit["support"][u], "target_support": fit["support"][v],
            "eligible": inference["eligible"][u, v], "p": p[u, v],
            "exceedances": inference["exceedances"][u, v], "p_bh": bh[u, v], "p_holm": holm[u, v],
            "max_abs_statistic": np.abs(inference["statistic"][u, v]).max(axis=1),
        }))
        if rep == 1 or rep % 25 == 0:
            print(f"Full-shape calibration: {rep}/{REPLICATES} panels complete "
                  f"({perf_counter() - started:.1f}s)", flush=True)
    if not panel_rows:
        raise RuntimeError("The run ended before completing its first panel")
    if fingerprints() != info["frozen_fingerprints"]:
        raise RuntimeError("A frozen input or existing model artifact changed during calibration")
    panels, pairs = pd.DataFrame(panel_rows), pd.concat(pair_rows, ignore_index=True)
    observed = observed / (len(panels) * (SHAPE[1] - H))
    pairs.to_csv(OUT / "full_shape_pairs.csv", index=False)
    panels.to_csv(OUT / "full_shape_panels.csv", index=False)
    result = summarize(panels, pairs, np.stack(supports), observed, prevalence, codes, info,
                       perf_counter() - started)
    (OUT / "full_shape_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    print(f"Full-shape calibration wrote verified-input results for {len(panel_rows)}/{REPLICATES} panels.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("protocol", "self-check", "run"))
    stage = parser.parse_args().stage
    with threadpool_limits(limits=2, user_api="blas"):
        if stage == "self-check":
            self_check()
            return
        profile = inherited_profile()
        info = protocol(*profile, fingerprints())
        if stage == "protocol":
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "protocol.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
        else:
            run_calibration(profile, info)


if __name__ == "__main__":
    main()
