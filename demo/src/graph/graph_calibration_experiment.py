"""Check the graph tests on known synthetic processes without refitting the real graph."""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from demo.src.graph.full_graph_experiment import (
    BINS, DRAWS, H, OUT as GRAPH_OUT, Q, SEED, SUPPORT_MIN, adjust, corrected_fit, lag_means, score_null,
)


OUT = GRAPH_OUT / "calibration"
ALPHA = 0.14
RHO = 0.30
PI = ALPHA / (1 - RHO)
BURN_IN = 100
STOCKS = 12
NODES = 3
REPLICATES = 200
INDEPENDENT_DRAWS = 1999
EXCLUSIVE_DRAWS = 999
MARKOV_BATCH = 256
MULTINOMIAL_BATCH = 32
MARK_PROB = np.array([0.06, 0.08, 0.09, 0.77])
OFF_DIAGONAL = ~np.eye(NODES, dtype=bool)
BANDWIDTHS = (20, 40)
DESIGN = (("independent", 240), ("independent", 503), ("persistent_exclusive", 503))
CAP_SECONDS = 45 * 60

PROTOCOL = {
    "question": "Does the frozen test reject too often at a finite trading horizon when the null is exact, or when observed control volume only proxies true intensity?",
    "design": [{"process": process, "clock_days": days, "panels": REPLICATES}
               for process, days in DESIGN],
    "fixed_before_p_values": True,
    "rng": {"seed": SEED, "observed_panels_and_reference": "one fixed NumPy RNG stream",
            "multipliers": "original fixed seed and draws, shared across panels"},
    "stocks": STOCKS,
    "nodes": NODES,
    "lags": [list(pair) for pair in BINS],
    "score_window": "Use all dates from zero-based index 10 through the terminal date. Unlike the first suite, drop no dates at the right boundary.",
    "frozen_test": {"method": "Original pair-excluded-volume conditional score",
                    "draws": DRAWS, "bandwidths": list(BANDWIDTHS),
                    "node_min_support": SUPPORT_MIN, "minimum_p": 1 / (DRAWS + 1)},
    "independent": {
        "process": "Three independent binary Markov nodes in each ticker, with an independent Poisson(8) background count.",
        "transition": {"offset": ALPHA, "previous_occupancy_coefficient": RHO},
        "stationary_initial_probability": PI,
        "observed_burn_in_days": BURN_IN,
        "reference": "Condition on target and other-node/background paths. Redraw the entire source trajectory from its known stationary law. Its two target comparisons share all redraws.",
        "studentizer": "Fixed analytic variance of the weighted Markov trajectory. Both observed and redrawn scores use the same target-specific weights and scale.",
        "draws": INDEPENDENT_DRAWS,
        "batch": MARKOV_BATCH,
        "minimum_p": 1 / (INDEPENDENT_DRAWS + 1),
        "interpretation": "The pure independent DGP gives a zero-projection null for the frozen test. The known-trajectory reference uses a different valid statistic as a calibration benchmark.",
    },
    "persistent_exclusive": {
        "process": "Market and ticker stationary AR(1) log-volume driven Poisson totals, then independent daily multinomial headline marks conditional on the entire total array.",
        "volume_ar_coefficient": 0.88,
        "log_volume": "2.05 + .20*market_AR + .70*ticker_AR + .30*ticker_effect, with independent standard normal ticker effects.",
        "category_probabilities_including_untyped": MARK_PROB.tolist(),
        "reference": "Hold true Poisson volume fixed. Subtract true per-day occupancy means from source and target marks, and redraw all categories jointly given volume.",
        "studentizer": "Fixed analytic variance of the martingale score. Each summand is the target occupancy variance times the variance of the mean source occupancy in the corresponding previous bin.",
        "draws": EXCLUSIVE_DRAWS,
        "batch": MULTINOMIAL_BATCH,
        "minimum_p": 1 / (EXCLUSIVE_DRAWS + 1),
        "interpretation": "True conditional mark scores have zero expectation. The frozen pair-excluded volume control can leave nonzero conditional linear projections even in the absence of direct transmission.",
    },
    "comparison": {"rank_p": "(1 + number of absolute-max reference scores at least observed) / (1 + draws)",
                   "families": "Apply BH and Holm over all six ordered pairs. Keep unsupported pairs at p=1.",
                   "family_level": Q, "interval": "Two-sided exact binomial 95% interval for the fraction of panels with any selected edge.",
                   "uniformity": "Describe marginal empirical p-value CDF and score quantiles. Adjustments share dependent pair tests, so emphasize Holm for nominal family-wise control.",
                   "limits": "Known data-generating laws make reference tests possible here. This experiment leaves the real graph, labels, and prediction outputs untouched."},
    "runtime": {"blas_threads": 2, "cap_seconds": CAP_SECONDS, "sample_size_adaptation": False},
}


def markov_paths(rng, days, drawings, stocks, burn_in=0):
    state = rng.random((drawings, stocks)) < PI
    for _ in range(burn_in):
        state = rng.random(state.shape) < ALPHA + RHO * state
    paths = np.empty((days, drawings, stocks), dtype=bool)
    paths[0] = state
    for t in range(1, days):
        paths[t] = rng.random(state.shape) < ALPHA + RHO * paths[t - 1]
    return paths.transpose(1, 2, 0)


def exclusive_panel(rng, days):
    innovations = rng.standard_normal((STOCKS + 1, days))
    ar = innovations.copy()
    for t in range(1, days):
        ar[:, t] = .88 * ar[:, t - 1] + np.sqrt(1 - .88 ** 2) * innovations[:, t]
    total = rng.poisson(np.exp(2.05 + .20 * ar[-1] + .70 * ar[:-1]
                               + .30 * rng.standard_normal((STOCKS, 1))))
    return rng.multinomial(total, MARK_PROB)[..., :NODES], total


def oracle_weights(counts, total, source, target):
    """Represent the restricted conditional score as a linear function of raw source occupancies."""
    stocks, days, _ = counts.shape
    occupancy = counts > 0
    response = occupancy[:, H:, target]
    other = np.log1p(total - counts[:, :, source] - counts[:, :, target])
    volume = np.concatenate([other[:, H:, None], lag_means(other, H, days)], axis=-1)
    own = lag_means(occupancy[:, :, target], H, days)
    design = np.concatenate([own, volume, volume ** 2, response[..., None]], axis=-1)
    design -= design.mean(axis=0, keepdims=True)
    design -= design.mean(axis=1, keepdims=True)
    design = design.reshape(-1, design.shape[-1])
    controls, y = design[:, :-1], design[:, -1]
    beta = np.linalg.lstsq(controls.T @ controls, controls.T @ y, rcond=1e-10)[0]
    residual = (y - controls @ beta).reshape(stocks, days - H)
    weights = np.zeros((stocks, days, len(BINS)))
    for b, (lo, hi) in enumerate(BINS):
        for lag in range(lo, hi + 1):
            weights[:, H - lag:days - lag, b] += residual / (hi - lo + 1)
    return weights


def markov_sd(weights):
    """Compute the stationary binary Markov Toeplitz quadratic form in linear time."""
    previous = np.zeros_like(weights[:, 0])
    variance = (weights ** 2).sum(axis=(0, 1))
    for t in range(1, weights.shape[1]):
        previous = RHO * (previous + weights[:, t - 1])
        variance += 2 * (weights[:, t] * previous).sum(axis=0)
    return np.sqrt(PI * (1 - PI) * np.maximum(variance, 0))


def randomization_p(observed, draws):
    """Return reference rank p-values with the observed score included and upper ties counted."""
    exceedances = (draws >= observed).sum(axis=0)
    return (1 + exceedances) / (1 + len(draws)), exceedances


def independent_reference(counts, total, rng):
    stocks, days, nodes = counts.shape
    pvalues = np.ones((nodes, nodes))
    eligible = np.zeros_like(pvalues, dtype=bool)
    exceedances = np.full_like(pvalues, INDEPENDENT_DRAWS, dtype=int)
    stat = np.zeros((nodes, nodes, len(BINS)))
    for u in range(nodes):
        targets = [v for v in range(nodes) if u != v]
        weights = np.stack([oracle_weights(counts, total, u, v) for v in targets], axis=2)
        sd = markov_sd(weights)
        valid = (sd > 1e-12).all(axis=-1)
        eligible[u, targets] = valid
        safe_sd = np.where(sd > 1e-12, sd, np.inf)
        normalized = (weights / safe_sd).reshape(stocks * days, -1)
        source = (counts[:, :, u] > 0).ravel().astype(float) - PI
        stat[u, targets] = (source @ normalized).reshape(len(targets), len(BINS))
        reference = np.empty((INDEPENDENT_DRAWS, len(targets)))
        for start in range(0, INDEPENDENT_DRAWS, MARKOV_BATCH):
            size = min(MARKOV_BATCH, INDEPENDENT_DRAWS - start)
            paths = markov_paths(rng, days, size, stocks).reshape(size, -1).astype(float) - PI
            scores = (paths @ normalized).reshape(size, len(targets), len(BINS))
            reference[start:start + size] = np.abs(scores).max(axis=-1)
        p, k = randomization_p(np.abs(stat[u, targets]).max(axis=-1), reference)
        pvalues[u, targets] = np.where(valid, p, 1)
        exceedances[u, targets] = np.where(valid, k, INDEPENDENT_DRAWS)
    return dict(pvalues=pvalues, statistic=stat, eligible=eligible, exceedances=exceedances)


def exclusive_score(occupancy, conditional_mean):
    """Within-stock lag scores for a batch of categorical mark panels given true volume."""
    drawings, stocks, days, nodes = occupancy.shape
    residual = occupancy - conditional_mean
    histories = lag_means(residual.reshape(drawings * stocks, days, nodes), H, days)
    predictors = histories.reshape(drawings, -1, nodes * len(BINS)).transpose(0, 2, 1)
    outcomes = residual[:, :, H:].reshape(drawings, -1, nodes)
    score = (predictors @ outcomes).reshape(drawings, nodes, len(BINS), nodes)
    return score.transpose(0, 1, 3, 2)


def exclusive_reference(counts, total, rng):
    stocks, days, nodes = counts.shape
    conditional_mean = -np.expm1(total[..., None] * np.log1p(-MARK_PROB[:nodes]))
    ber_var = conditional_mean * (1 - conditional_mean)
    widths = np.array([hi - lo + 1 for lo, hi in BINS])
    lag_variance = lag_means(ber_var, H, days) / widths
    sd = np.sqrt(np.einsum("stul,stv->uvl", lag_variance, ber_var[:, H:]))
    valid = (sd > 1e-12).all(axis=-1) & OFF_DIAGONAL
    safe_sd = np.where(sd > 1e-12, sd, np.inf)
    stat = exclusive_score((counts > 0)[None], conditional_mean)[0] / safe_sd
    observed = np.abs(stat).max(axis=-1)
    reference = np.empty((EXCLUSIVE_DRAWS, nodes, nodes))
    for start in range(0, EXCLUSIVE_DRAWS, MULTINOMIAL_BATCH):
        size = min(MULTINOMIAL_BATCH, EXCLUSIVE_DRAWS - start)
        marks = rng.multinomial(total, MARK_PROB, size=(size, stocks, days))[..., :nodes]
        reference[start:start + size] = np.abs(exclusive_score(marks > 0, conditional_mean) / safe_sd).max(axis=-1)
    p, k = randomization_p(observed, reference)
    return dict(pvalues=np.where(valid, p, 1), statistic=stat, eligible=valid,
                exceedances=np.where(valid, k, EXCLUSIVE_DRAWS))


def summarize(pairs, panels, runtime_seconds):
    summary = []
    for (process, clock_days, method), family_group in panels.groupby(["process", "clock_days", "method"]):
        edge_group = pairs[(pairs.process == process) & (pairs.clock_days == clock_days)
                           & (pairs.method == method)]
        tested = edge_group[edge_group.eligible]
        row = {
            "process": process, "clock_days": int(clock_days), "method": method,
            "panels": len(family_group), "scored_dates_per_panel": int(clock_days) - H,
            "pair_tests": len(edge_group), "eligible_pair_tests": len(tested),
            "reported_p_resolution": float(1 / (1 + edge_group.reference_draws.iloc[0])),
            "marginal_p_mean_eligible": float(tested.p.mean()),
            "marginal_p_cdf_eligible": {str(q): float((tested.p <= q).mean())
                                       for q in (0.01, 0.025, 0.05, 0.10, 0.50)},
            "median_max_abs_score": float(tested.max_abs_statistic.median()),
            "p_eligible_quantiles": {str(q): float(tested.p.quantile(q))
                                     for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95)},
            "target_support_eligible_min": int(tested.target_support.min()),
            "target_support_eligible_median": float(tested.target_support.median()),
            "total_method_seconds": float(family_group.runtime_seconds.sum()),
        }
        for correction in ("bh", "holm"):
            selections = int(family_group[f"any_{correction}"].sum())
            ci = binomtest(selections, len(family_group)).proportion_ci()
            row[f"panels_with_any_{correction}"] = selections
            row[f"any_{correction}_fraction"] = selections / len(family_group)
            row[f"any_{correction}_fraction_exact95ci"] = [ci.low, ci.high]
        summary.append(row)
    memory = psutil.Process().memory_info()
    return {"protocol": PROTOCOL, "comparisons": summary, "runtime_seconds": runtime_seconds,
            "process_memory_mib": getattr(memory, "peak_wset", memory.rss) / 2 ** 20,
            "process_memory_measure": "peak working set" if hasattr(memory, "peak_wset") else "final RSS"}


def run_calibration():
    protocol_path = OUT / "protocol.json"
    if json.loads(protocol_path.read_text(encoding="utf-8")) != PROTOCOL:
        raise ValueError("Protocol receipt differs from the current frozen experiment")
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    pair_rows, panel_rows = [], []
    for process, days in DESIGN:
        for replicate in range(1, REPLICATES + 1):
            if perf_counter() - start >= CAP_SECONDS:
                raise TimeoutError("Calibration reached the fixed 45-minute cap")
            if process == "independent":
                counts = markov_paths(rng, days, NODES, STOCKS, BURN_IN).transpose(1, 2, 0).astype(int)
                total = counts.sum(axis=-1) + rng.poisson(8, size=counts.shape[:2])
                reference, reference_draws = independent_reference, INDEPENDENT_DRAWS
            else:
                counts, total = exclusive_panel(rng, days)
                reference, reference_draws = exclusive_reference, EXCLUSIVE_DRAWS
            fit_start = perf_counter()
            fit = corrected_fit(counts, total)
            fit_seconds = perf_counter() - fit_start
            methods = []
            for bandwidth in BANDWIDTHS:
                method_start = perf_counter()
                inference = score_null(fit, bandwidth)
                seconds = fit_seconds / len(BANDWIDTHS) + perf_counter() - method_start
                methods.append((f"original_conditional_{bandwidth}", inference, DRAWS, seconds))
            method_start = perf_counter()
            oracle = reference(counts, total, rng)
            methods.append(("known_dgp_reference", oracle, reference_draws, perf_counter() - method_start))
            for method, result, draws, seconds in methods:
                p = result["pvalues"]
                bh, holm = adjust(p)
                common = dict(process=process, clock_days=days, panel=replicate, method=method,
                              stocks=STOCKS, scored_days=days - H, reference_draws=draws)
                panel_rows.append(dict(
                    **common, eligible_pairs=int(result["eligible"].sum()), min_p=float(p.min()),
                    bh_edges=int((bh <= Q).sum()), holm_edges=int((holm <= Q).sum()),
                    any_bh=bool((bh <= Q).any()), any_holm=bool((holm <= Q).any()),
                    runtime_seconds=seconds,
                ))
                for u, v in zip(*np.where(OFF_DIAGONAL)):
                    stat = result["statistic"][u, v]
                    pair_rows.append(dict(
                        **common, source=int(u), target=int(v), eligible=bool(result["eligible"][u, v]),
                        source_support=int(fit["support"][u]), target_support=int(fit["support"][v]),
                        p=float(p[u, v]), exceedances=int(result["exceedances"][u, v]),
                        p_bh=float(bh[u, v]), p_holm=float(holm[u, v]),
                        max_abs_statistic=float(np.abs(stat).max()), score_days_1_2=float(stat[0]),
                        score_days_3_5=float(stat[1]), score_days_6_10=float(stat[2]),
                    ))
            if replicate % 25 == 0:
                print(f"{process} T={days}: {replicate}/{REPLICATES} panels complete", flush=True)
    pairs = pd.DataFrame(pair_rows)
    panels = pd.DataFrame(panel_rows)
    pairs.to_csv(OUT / "calibration_pairs.csv", index=False)
    panels.to_csv(OUT / "calibration_panels.csv", index=False)
    result = summarize(pairs, panels, perf_counter() - start)
    (OUT / "calibration_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")


def self_check():
    stocks, days, nodes = 5, 27, NODES
    stock, day, node = np.indices((stocks, days, nodes))
    counts = ((stock * (node + 1) + day * (node + 2) + day // 3) % (node + 3) == 0).astype(int)
    total = counts.sum(axis=-1) + 3 + (stock[..., 0] + 2 * day[..., 0]) % 7
    weights = oracle_weights(counts, total, 0, 1)
    applied = ((counts[:, :, 0] > 0)[..., None] * weights).sum(axis=(0, 1))
    fit = corrected_fit(counts, total)
    np.testing.assert_allclose(applied, fit["scores"][:, 0, 1].sum(axis=0), atol=1e-11)
    toeplitz = RHO ** np.abs(np.arange(days)[:, None] - np.arange(days))
    analytic = np.sqrt(PI * (1 - PI) * np.einsum("sdb,de,seb->b", weights, toeplitz, weights))
    np.testing.assert_allclose(markov_sd(weights), analytic, atol=1e-11)
    p, exceedances = randomization_p(np.array([1, 2]), np.array([[1, 0], [0, 3], [2, 0]]))
    np.testing.assert_array_equal(exceedances, [2, 1])
    np.testing.assert_array_equal(p, [.75, .50])
    occupancy = counts > 0
    means = -np.expm1(total[..., None] * np.log1p(-MARK_PROB[:nodes]))
    residual = occupancy - means
    expected = []
    for lo, hi in BINS:
        expected.append(sum((residual[:, H - lag:days - lag, 0] * residual[:, H:, 1]).sum()
                            for lag in range(lo, hi + 1)) / (hi - lo + 1))
    np.testing.assert_allclose(exclusive_score(occupancy[None], means)[0, 0, 1], expected, atol=1e-11)
    rng = np.random.default_rng(SEED)
    repeated_volume = rng.multinomial(total, [0, 0, 0, 1], size=(2, stocks, days))
    np.testing.assert_array_equal(repeated_volume[..., -1], np.broadcast_to(total, (2, stocks, days)))
    print("FWL weights, Markov Toeplitz variance, rank ties and categorical batch scores verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("protocol", "self-check", "run"))
    stage = parser.parse_args().stage
    with threadpool_limits(limits=2, user_api="blas"):
        if stage == "self-check":
            self_check()
        elif stage == "protocol":
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
        else:
            run_calibration()


if __name__ == "__main__":
    main()
