"""Transfer the frozen anomaly heads to three newly matched common stocks."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from demo.src.baseline import graph_prediction_experiment as frozen
from demo.src.data.extend_price_coverage import load_extended_prices, sha256


COLD_TICKERS = ("C", "SPG", "WFC")
BASE_STOCKS, BASE_TRAIN_STOCKS = 106, 105
BASE_LABELS, BASE_TRAIN = 68109, 31901
REPLAY_TOLERANCE = 1e-8
PREFERRED_TOLERANCE = 1e-10
ARMS = (
    "global", "type_profile", "family_profile", "market_ticker", "rich", "rich_same_type",
    "rich_graph_dense_exploratory", "rich_graph_dense_exploratory_random_topology",
    "rich_graph_dense_exploratory_permuted_lag", "rich_graph_BH",
    "rich_graph_BH_random_topology", "rich_graph_BH_permuted_lag",
)


def cold_protocol():
    return {
        "holdout_tickers": list(COLD_TICKERS),
        "stock_selection": "All three missing common-stock files recovered from the local price supplement. Selection precedes inspection of their outcomes.",
        "fixed_reference": "The original 106 price stocks retain their original factors. Each new stock uses the arithmetic mean of available original-106 returns and the arithmetic mean of available original-106 sector-peer returns. The new stocks contribute to neither reference factor.",
        "supervised_fit": "Reconstruct the original 12 fits on the exact 31,901 original training rows from 105 tickers. Reuse the frozen 110-name news graph and all original preprocessing. The three cold stocks contributed historical news to the graph and have zero impact on the supervised heads.",
        "eligibility": "Evaluate the new tickers on observable 2021 news anchors with a complete finite horizon inside 2021. Reuse the original 09:30 ET availability and first-split title novelty rules and prior-close feature alignment.",
        "label_calibration": "Pass only 2018–2019 paths and news to the original per-stock threshold and run-length calibration. Apply original 120-session estimation, 3-session gap, 10-session horizon and the same mixed-event fallback. Evaluate the observed span if day 10 right-censors the endpoint.",
        "replay": {
            "original_rows": BASE_LABELS,
            "training_rows": BASE_TRAIN,
            "preferred_absolute_tolerance": PREFERRED_TOLERANCE,
            "maximum_absolute_tolerance": REPLAY_TOLERANCE,
            "training_feature_check": "Exact numeric replay of all original training blocks and frozen graph coefficients. Check names and original row identifiers.",
        },
        "evaluation": "Report all original occurrence, direction and interval metrics by new stock and pooled. Paired bootstrap uses the original 20 trading-day blocks and 1,000 draws on new 2021 predictions. Existing 2020 rows enter only the original forecast replay.",
        "interpretation": "Cold-supervised-stock transfer within the same market period and news graph. Dense graph results remain exploratory and the random control preserves source degree, with destination exposure allowed to differ.",
        "seed": frozen.SEED,
        "splits": {key: list(bounds) for key, bounds in frozen.SPLITS.items()},
        "logistic": frozen.LOGISTIC,
        "ridge": frozen.RIDGE,
        "arms": list(ARMS),
    }


def extend_state(base_prices, supplement, calendar, sector_map):
    """Append new-stock states using the unchanged reference returns."""
    base_tickers = sorted(base_prices["ticker"].unique())
    new_tickers = sorted(supplement["ticker"].unique())
    base = frozen.price_state(base_prices, calendar, base_tickers, sector_map)
    added_returns, added_volume, _, _ = frozen.price_state(
        supplement, calendar, new_tickers, sector_map)
    observed = np.isfinite(base[0])
    available = np.where(observed, base[0], 0)
    peer_count = observed.sum(axis=0)
    market = np.divide(available.sum(axis=0), peer_count,
                       out=np.full(len(calendar), np.nan), where=peer_count > 0)

    base_sectors = sector_map.reindex(base_tickers).to_numpy()
    new_sectors = sector_map.reindex(new_tickers).to_numpy()
    sector = np.full_like(added_returns, np.nan)
    for index, group in enumerate(new_sectors):
        peers = base_sectors == group
        if not peers.any():
            raise ValueError(f"No reference sector peers for {new_tickers[index]}.")
        count = observed[peers].sum(axis=0)
        np.divide(available[peers].sum(axis=0), count, out=sector[index], where=count > 0)
    added = (added_returns, added_volume, np.broadcast_to(market, added_returns.shape), sector)
    state = tuple(np.concatenate([left, right], axis=0) for left, right in zip(base, added))
    return state, base_tickers, new_tickers


def replay_predictions(arm, estimates, archived, original_ids):
    """Require the saved predictions to agree for every original row and head."""
    expected = archived.loc[archived["arm"].eq(arm)].sort_values("row_id")
    np.testing.assert_array_equal(expected["row_id"], original_ids)
    actual = estimates[:len(original_ids)]
    difference = np.abs(actual - expected[frozen.PRED_COLUMNS].to_numpy())
    if not np.isfinite(difference).all() or (difference > REPLAY_TOLERANCE).any():
        raise ValueError(f"Reconstruction for {arm} exceeded the {REPLAY_TOLERANCE:g} replay tolerance. "
                         f"Maximum absolute difference {difference.max():g}.")
    return {
        "n_rows": len(expected),
        "maximum_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
        "n_values_exceeding_preferred_tolerance": int((difference > PREFERRED_TOLERANCE).sum()),
        "maximum_absolute_difference_by_head": dict(zip(frozen.PRED_COLUMNS, difference.max(axis=0))),
        "mean_absolute_difference_by_head": dict(zip(frozen.PRED_COLUMNS, difference.mean(axis=0))),
    }


def cold_scores(rows, estimates):
    """Keep the original metrics, marking undefined one-class or empty scores."""
    if rows["delta"].nunique() == 2:
        return {**frozen.score_predictions(rows, estimates), "undefined_reason": None}
    y = rows["delta"].to_numpy()
    signs = rows["R"].to_numpy()
    positive = y == 1
    target_sign = signs[positive] == 1
    p, p_plus, onset, offset, length, peak = estimates.T
    joint = np.argmax(np.column_stack([1 - p, p * (1 - p_plus), p * p_plus]), axis=1)
    joint_truth = np.where(positive, np.where(signs > 0, 2, 1), 0)
    n, detected = len(y), int(positive.sum())
    return {
        "n": n, "n_positives": detected,
        "n_positive_direction": int(target_sign.sum()),
        "n_negative_direction": detected - int(target_sign.sum()),
        "n_right_censored_positives": int(rows["right_censored"].sum()),
        "n_pred_anomaly_positive": int((joint == 2).sum()),
        "n_pred_anomaly_negative": int((joint == 1).sum()),
        "prevalence": float(y.mean()) if n else None,
        "brier": float(np.mean((p - y) ** 2)) if n else None,
        "log_loss": frozen.log_loss(y, p, labels=[0, 1]) if n else None,
        "average_precision": None,
        "auroc": None,
        "direction_accuracy": frozen.accuracy_score(target_sign, p_plus[positive] >= 0.5) if detected else None,
        "direction_macro_f1": frozen.f1_score(target_sign, p_plus[positive] >= 0.5, average="macro",
                                              labels=[False, True], zero_division=0) if detected else None,
        "joint_macro_f1": frozen.f1_score(joint_truth, joint, labels=[0, 1, 2], average="macro",
                                        zero_division=0) if n else None,
        "onset_mae": float(np.mean(np.abs(rows.loc[positive, "T_on"] - onset[positive]))) if detected else None,
        "offset_mae": float(np.mean(np.abs(rows.loc[positive, "T_off"] - offset[positive]))) if detected else None,
        "duration_mae": float(np.mean(np.abs(rows.loc[positive, "duration"] - length[positive]))) if detected else None,
        "v_peak_mae": float(np.mean(np.abs(rows.loc[positive, "v_peak"] - peak[positive]))) if detected else None,
        "undefined_reason": ("No eligible 2021 rows" if not n else
                             "One occurrence class absent" if detected else
                             "No observed positive intervals"),
    }


def self_check():
    """Exercise the reference and replay assertions on tiny synthetic inputs."""
    calendar = pd.date_range("2019-01-02", periods=3)
    sectors = pd.Series({"A": "financial", "B": "financial", "D": "real", "X": "financial", "Y": "real"})
    base = pd.DataFrame({
        "ticker": np.repeat(["A", "B", "D"], 3), "date": np.tile(calendar, 3),
        "adj_close": [100, 110, 110, 100, 120, 120, 100, 130, 130],
        "volume": 10,
    })
    supplement = pd.DataFrame({
        "ticker": np.repeat(["X", "Y"], 3), "date": np.tile(calendar, 2),
        "adj_close": [500, 600, 500, 400, 500, 600], "volume": 20,
    })
    state, base_tickers, new_tickers = extend_state(base, supplement, calendar, sectors)
    assert base_tickers == ["A", "B", "D"] and new_tickers == ["X", "Y"]
    for original, appended in zip(frozen.price_state(base, calendar, base_tickers, sectors), state):
        np.testing.assert_array_equal(original, appended[:3])
    np.testing.assert_allclose(state[2][3:, 1], [0.2, 0.2])
    np.testing.assert_allclose(state[3][3:, 1], [0.15, 0.3])
    supplement.loc[supplement["date"].eq(calendar[1]), "adj_close"] *= 5
    changed, _, _ = extend_state(base, supplement, calendar, sectors)
    np.testing.assert_array_equal(changed[2], state[2])
    np.testing.assert_array_equal(changed[3], state[3])
    np.testing.assert_array_equal(changed[0][:3], state[0][:3])
    assert not np.array_equal(changed[0][3:, 1], state[0][3:, 1])

    mock = np.tile(np.arange(6, dtype=float), (3, 1))
    archive = pd.DataFrame(mock[:2], columns=frozen.PRED_COLUMNS).assign(arm="dummy", row_id=[0, 1])
    assert replay_predictions("dummy", mock, archive, np.arange(2))["maximum_absolute_difference"] == 0
    mock[0, 0] = REPLAY_TOLERANCE * 2
    try:
        replay_predictions("dummy", mock, archive, np.arange(2))
    except ValueError:
        pass
    else:
        raise AssertionError("The replay assertion accepted a changed original forecast.")
    print("Synthetic cold-stock reference and replay checks passed.")


def run():
    started = perf_counter()
    inputs = frozen.OUT
    out = inputs / "cold_stock"
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    protocol = cold_protocol()
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("The cold-stock protocol differs from the frozen specification.")
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    manifest = json.loads((inputs / "prediction_metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((inputs / "probability_diagnostics.json").read_text(encoding="utf-8"))
    sectors_path = frozen.ROOT / "demo" / "data" / "sector_map.csv"
    for name, expected in manifest["input_sha256"].items():
        path = sectors_path if name == sectors_path.name else inputs / name
        if sha256(path) != expected:
            raise ValueError(f"Frozen fit input differs: {name}.")
    for name, expected in audit["readout_input_sha256"].items():
        if sha256(inputs / name) != expected:
            raise ValueError(f"Frozen fitted artifact differs: {name}.")
    if (sha256(inputs / "prediction_protocol.json") != manifest["protocol_sha256"]
            or manifest["source_sha256"] != audit["fit_source_sha256"]
            or sha256(Path(frozen.__file__)) != audit["postprocess_source_sha256"]):
        raise ValueError("Frozen fitting protocol or audited model source differs.")
    coverage_path = inputs / "price_coverage_extension.json"
    price_coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    if price_coverage["calendar"]["source_sha256"] != manifest["input_sha256"]["full_panel.npz"]:
        raise ValueError("The price supplement uses a different reference calendar.")

    prices = load_extended_prices(inputs)
    supplemental = prices["ticker"].isin(COLD_TICKERS)
    sector_map = pd.read_csv(sectors_path).set_index("ticker")["gics_sector"]
    sector_map.index = sector_map.index.str.upper()
    with np.load(inputs / "full_panel.npz") as panel:
        calendar = pd.DatetimeIndex(panel["calendar"].astype("datetime64[ns]"))
        news_tickers, codes, raw_news = panel["tickers"], panel["codes"], panel["total"]
    state, base_tickers, new_tickers = extend_state(
        prices.loc[~supplemental], prices.loc[supplemental], calendar, sector_map)
    reference_count = len(base_tickers)
    if reference_count != BASE_STOCKS or tuple(new_tickers) != COLD_TICKERS:
        raise ValueError("Expected the fixed 106-stock pool and all three supplementary stocks.")
    events = pd.read_parquet(inputs / "events.parquet", columns=[
        "ticker", "anchor_date", "ts_utc", "title", "canonical_id", "event_code", "event_type",
        "confidence", "scope", "is_strong",
    ])
    counts, day_events, _ = frozen.causal_news(events, calendar, news_tickers, codes)
    del events
    test_days = frozen.split_at(day_events["anchor_date"]) == "test"
    cold_events = day_events.loc[test_days & day_events["ticker"].isin(new_tickers)]
    with threadpool_limits(limits=1):
        zcar, ar = frozen.return_paths(state[0][reference_count:], state[2][reference_count:],
                                       state[3][reference_count:])
    train_stop = calendar.searchsorted(frozen.SPLITS["validation"][0])
    cold_news_idx = pd.Index(news_tickers).get_indexer(new_tickers)
    if (cold_news_idx < 0).any():
        raise ValueError("A supplementary ticker is missing from the frozen news universe.")
    calibration = frozen.calibrate(zcar[:, :train_stop], raw_news[cold_news_idx, :train_stop],
                                    calendar[:train_stop], new_tickers)
    calibration = calibration[[col for col in calibration if not col.startswith(("validation_", "test_"))]]
    test_calendar = frozen.split_at(calendar) == "test"
    posttrain = np.isfinite(zcar).all(axis=-1) & test_calendar
    calibration["test_mixed_n"] = posttrain.sum(axis=1)
    calibration["test_mixed_any_exceedance"] = [
        float(np.mean((frozen.run_lengths(paths[valid], theta) >= ell).any(axis=1))) if valid.any() else np.nan
        for paths, valid, theta, ell in zip(zcar, posttrain, calibration["theta"], calibration["ell"])
    ]
    cold, coverage = frozen.build_labels(cold_events, zcar, ar, calibration, calendar)
    cold["stock_pos"] += reference_count
    cold["row_id"] += BASE_LABELS
    if not cold["split"].eq("test").all():
        raise ValueError("Supplementary labels need to lie entirely in 2021.")
    del zcar, ar

    original = pd.read_parquet(inputs / "labels.parquet").sort_values("row_id", ignore_index=True)
    original_ids = original["row_id"].to_numpy()
    np.testing.assert_array_equal(original_ids, np.arange(BASE_LABELS))
    np.testing.assert_array_equal(np.asarray(base_tickers)[original["stock_pos"]], original["ticker"])
    prior_train = original["split"].eq("train").to_numpy()
    if (prior_train.sum() != BASE_TRAIN or original.loc[prior_train, "ticker"].nunique() != BASE_TRAIN_STOCKS
            or original["ticker"].isin(COLD_TICKERS).any()):
        raise ValueError("The replay training rows differ from the fixed supervised population.")
    rows = pd.concat([original, cold], ignore_index=True)
    reconstruction = pd.concat([original.loc[prior_train], cold], ignore_index=True)
    market, rich, history, current, market_names, rich_names = frozen.causal_features(
        state, counts, reconstruction, codes)

    with np.load(inputs / "train_graph.npz") as graph:
        channels, coefficients, n_bh = frozen.graph_features(history, current, graph, codes)
    if n_bh != manifest["n_graph_BH_edges"] or tuple(channels) != ARMS[5:]:
        raise ValueError("The cold-stock comparison graph arms differ from the frozen inventory.")
    regenerated = {"market": market, "rich": rich, "lag_bin_history": history,
                   "current_typed_presence": current, **channels}
    archived = pd.read_parquet(inputs / "predictions.parquet")
    if set(archived["arm"]) != set(ARMS) or len(archived) != len(ARMS) * BASE_LABELS:
        raise ValueError("The archived original predictions are incomplete.")

    replay, diagnostic, estimates = {}, {}, {}
    with np.load(inputs / "prediction_features.npz") as cache, threadpool_limits(limits=1):
        np.testing.assert_array_equal(cache["row_id"], original_ids)
        np.testing.assert_array_equal(cache["market_names"], market_names)
        np.testing.assert_array_equal(cache["rich_names"], rich_names)
        np.testing.assert_array_equal(cache["graph_channel_names"], codes)
        if market.shape[1] != 113 or rich.shape[1] != 394:
            raise ValueError("The feature encoders must use the frozen training categories.")
        for key, regenerated_values in regenerated.items():
            np.testing.assert_array_equal(regenerated_values[:BASE_TRAIN], cache[key][prior_train],
                                          err_msg=f"Original training features differ in {key}.")
        for arm, weight in coefficients.items():
            np.testing.assert_array_equal(weight, cache[f"{arm}_coefficients"])

        for arm, group in (("global", None), ("type_profile", "event_code"), ("family_profile", "event_type")):
            full = frozen.baseline_predictions(rows, group)
            replay[arm] = replay_predictions(arm, full, archived, original_ids)
            estimates[arm] = full[BASE_LABELS:].copy()
        rich_matrix = np.concatenate([cache["rich"], rich[BASE_TRAIN:]], axis=0)
        for arm in ARMS[3:]:
            if arm == "market_ticker":
                features = np.concatenate([cache["market"], market[BASE_TRAIN:]], axis=0)
            elif arm == "rich":
                features = rich_matrix
            else:
                added = np.concatenate([cache[arm], channels[arm][BASE_TRAIN:]], axis=0)
                features = np.column_stack([rich_matrix, added])
            full, diagnostic[arm] = frozen.fit_heads(features, rows)
            replay[arm] = replay_predictions(arm, full, archived, original_ids)
            estimates[arm] = full[BASE_LABELS:].copy()
            print(f"Replay {arm}: max abs difference {replay[arm]['maximum_absolute_difference']:g}.", flush=True)

    coverage_by_ticker = {}
    for ticker in new_tickers:
        seen = cold_events.loc[cold_events["ticker"].eq(ticker), "date_pos"]
        scored = cold[cold["ticker"].eq(ticker)]
        purged = int((seen + frozen.H >= len(calendar)).sum())
        coverage_by_ticker[ticker] = {
            "observable_news_days": len(seen),
            "purged_horizon_or_split_boundary": purged,
            "nonfinite_outcome_within_boundary": len(seen) - purged - len(scored),
            "eligible": len(scored), "n_positive": int(scored["delta"].sum()),
            "n_right_censored_positives": int(scored["right_censored"].sum()),
            "first_anchor": None if scored.empty else str(scored["anchor_date"].min().date()),
            "last_anchor": None if scored.empty else str(scored["anchor_date"].max().date()),
            "last_maturity": None if scored.empty else str(scored["maturity_date"].max().date()),
        }

    predictions, metrics = [], []
    stocks = cold["ticker"].to_numpy()
    for arm, predictions_array in estimates.items():
        prediction_rows = pd.DataFrame(predictions_array, columns=frozen.PRED_COLUMNS)
        prediction_rows.insert(0, "arm", arm)
        prediction_rows.insert(0, "row_id", cold["row_id"])
        predictions.append(prediction_rows)
        for ticker in ("pooled", *new_tickers):
            select = np.ones(len(cold), dtype=bool) if ticker == "pooled" else stocks == ticker
            metrics.append({
                "arm": arm, "split": "test", "scope": ticker,
                **cold_scores(cold.loc[select], predictions_array[select]),
            })
    enough_dates = (
        not cold.empty and cold["date_pos"].max() - cold["date_pos"].min() + 1 >= frozen.BLOCK)
    if enough_dates:
        with warnings.catch_warnings():
            if not cold["delta"].any():
                warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
                warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
            paired = frozen.paired_intervals(cold, estimates)
        paired["undefined_reason"] = np.where(
            paired["n"].eq(0), "No observed positive intervals", "")
        bootstrap_reason = None
    else:
        paired = pd.DataFrame(columns=[
            "split", "arm", "baseline", "metric", "n", "n_dates_calendar", "n_dates_with_pairs",
            "delta", "ci_95_low", "ci_95_high", "bootstrap_reps", "finite_reps", "undefined_reason",
        ])
        bootstrap_reason = "Less than one 20-session block of eligible anchors."

    cold.to_parquet(out / "labels.parquet", index=False)
    calibration.to_csv(out / "label_calibration.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    np.savez_compressed(
        out / "features.npz", row_id=cold["row_id"].to_numpy(),
        market_names=np.asarray(market_names), rich_names=np.asarray(rich_names),
        graph_channel_names=codes, **{key: value[BASE_TRAIN:] for key, value in regenerated.items()},
    )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    paired.to_csv(out / "uncertainty.csv", index=False)
    evidence = {
        "protocol_sha256": sha256(protocol_path),
        "cold_source_sha256": sha256(Path(__file__)),
        "original_fit_source_sha256": manifest["source_sha256"],
        "audited_frozen_module_sha256": audit["postprocess_source_sha256"],
        "verified_frozen_fit_input_sha256": manifest["input_sha256"],
        "verified_frozen_artifact_sha256": audit["readout_input_sha256"],
        "verified_frozen_fit_protocol_sha256": manifest["protocol_sha256"],
        "price_supplement_sha256": price_coverage["supplement"]["sha256"],
        "price_coverage_extension_sha256": sha256(coverage_path),
        "price_loader_source_sha256": sha256(frozen.ROOT / "demo" / "src" / "data" / "extend_price_coverage.py"),
        "frozen_train_tickers": BASE_TRAIN_STOCKS,
        "price_reference_tickers": reference_count,
        "n_graph_BH_edges": n_bh,
        "exact_numeric_training_feature_replay": list(regenerated),
        "exact_graph_coefficient_replay": list(coefficients),
        "original_rows_replayed_per_arm": BASE_LABELS,
        "replay_maximum_absolute_difference": max(item["maximum_absolute_difference"] for item in replay.values()),
        "replay_mean_absolute_difference": float(np.mean([item["mean_absolute_difference"] for item in replay.values()])),
        "replay": replay, "fits": diagnostic,
        "coverage": coverage["test"], "coverage_by_ticker": coverage_by_ticker,
        "bootstrap_unavailable_reason": bootstrap_reason,
        "metrics": metrics,
        "seconds": perf_counter() - started,
    }
    (out / "provenance.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Cold-stock transfer complete: {len(cold)} new 2021 examples in {evidence['seconds']:.1f} seconds.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-check", action="store_true", help="Run synthetic invariance checks only.")
    action.add_argument("--show-protocol", action="store_true", help="Print the fixed protocol without data access.")
    action.add_argument("--execute", action="store_true", help="Run the fixed cold-stock transfer evaluation.")
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.show_protocol:
        print(json.dumps(cold_protocol(), indent=2))
    else:
        run()


if __name__ == "__main__":
    main()
