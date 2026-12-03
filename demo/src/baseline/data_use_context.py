"""Pre-score RF comparisons for observable news across stock owners."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from demo.src.baseline import data_use_experiment as main_study
from demo.src.baseline.data_use_features import EVENT_COLUMNS, causal_event_rows
from demo.src.baseline.graph_prediction_experiment import LAG_BINS, PRED_COLUMNS, SEED, score_predictions

SECTOR_MAP = main_study.ROOT / "demo" / "data" / "sector_map.csv"
BOTH = ("peer_news", "story_reach")
ARMS = {"rf_peer_news": ("peer_news",), "rf_story_reach": ("story_reach",), "rf_cross_owner": BOTH,
        "rf_context_graph": (*BOTH, "coarse_graph"), "rf_context_self": (*BOTH, "coarse_self"),
        "rf_context_rewired": (*BOTH, "coarse_rewired")}
CONTRASTS = (("rf_peer_news", "rf_fine"), ("rf_story_reach", "rf_fine"), ("rf_cross_owner", "rf_fine"),
             ("rf_cross_owner", "rf_peer_news"), ("rf_cross_owner", "rf_story_reach"),
             ("rf_context_graph", "rf_cross_owner"), ("rf_context_graph", "rf_context_self"),
             ("rf_context_graph", "rf_context_rewired"), ("rf_context_graph", "rf_coarse_graph"))


def peer_panel(counts, sectors):
    """Compute market and fixed-sector news means using other collection owners."""
    owners = len(sectors)
    market = (counts.sum(axis=0, keepdims=True) - counts) / max(owners - 1, 1)
    sector = np.zeros(counts.shape, dtype=np.float32)
    unmapped = pd.isna(sectors)
    no_sector_peer = np.ones(owners, dtype=bool)
    for label in pd.unique(sectors[~unmapped]):
        use = np.flatnonzero(sectors == label)
        if len(use) > 1:
            same = counts[use]
            sector[use] = (same.sum(axis=0, keepdims=True) - same) / (len(use) - 1)
            no_sector_peer[use] = False
    flags = np.column_stack((np.full(owners, owners == 1), no_sector_peer, unmapped))
    values = np.concatenate((np.log1p(market).astype(np.float32), np.log1p(sector)), axis=2)
    return values, flags


def reach_panel(events, n_owners, n_days):
    """Measure same-session title reach across the retained observable owner corpus."""
    cols = ["news_stock_pos", "date_pos", "normalized_title"]
    rows = events.loc[:, cols]
    valid = rows.normalized_title.ne("")
    unique = rows.loc[valid].drop_duplicates(cols)
    selected = pd.concat((unique, rows.loc[~valid]), ignore_index=True)
    known = selected.normalized_title.ne("").to_numpy()
    reach = np.ones(len(selected), dtype=np.float32)
    reach[known] = selected.loc[known].groupby(["date_pos", "normalized_title"], sort=False)["news_stock_pos"].transform("size")
    day = selected.news_stock_pos.to_numpy() * n_days + selected.date_pos.to_numpy()
    n = n_owners * n_days
    total = np.bincount(day, minlength=n)
    weights = [np.log1p(reach), 1 / reach, reach == 1]
    means = [np.bincount(day, weights=stat, minlength=n) / np.maximum(total, 1) for stat in weights]
    largest = np.zeros(n, dtype=np.float32)
    np.maximum.at(largest, day, reach)
    values = np.column_stack((*means, largest, total == 0)).reshape(n_owners, n_days, -1).astype(np.float32)
    audit = {"owner_day_title_rows": len(selected), "multi_owner_rows": int((reach > 1).sum()),
             "empty_title_rows": int((~known).sum()), "largest_reach": int(reach.max(initial=0))}
    return values, audit


def row_windows(values, owners, sessions, names):
    """Aggregate windows ending by the anchored prediction session."""
    blocks, feature_names = [], []
    for first, last in ((0, 0), *LAG_BINS):
        positions = sessions[:, None] - np.arange(first, last + 1)
        present = positions >= 0
        by_session = values[owners[:, None], positions.clip(min=0)]
        total = np.where(present[..., None], by_session, 0.0).sum(axis=1)
        mean = total / np.maximum(1, present.sum(axis=1, keepdims=True))
        blocks.extend((mean, (~present).any(axis=1)))
        window = f"lag_{first}_{last}" if last else "current"
        feature_names.extend([f"{window}_{name}" for name in names] + [f"{window}_incomplete_history"])
    return np.column_stack(blocks).astype(np.float32), feature_names


def prepare(base, main, out, sector_path):
    if out.exists() or (main / "metrics.csv").exists() or (main / "predictions.parquet").exists():
        raise FileExistsError("Context requires a fresh output and unscored main forecasts.")
    start = perf_counter()
    protocol = json.loads((main / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((main / "frozen_checkpoints.json").read_text(encoding="utf-8"))
    main_hashes = {name: main_study.sha(main / name) for name in ("protocol.json", "frozen_checkpoints.json", "design.npz")}
    if (main_hashes["protocol.json"] != frozen["protocol_sha256"]
            or main_hashes["design.npz"] != protocol["design_sha256"]):
        raise ValueError("Frozen main design failed verification.")
    source_hashes = {name: main_study.sha(base / name) for name in ("events.parquet", "full_panel.npz", "labels.parquet")}
    if any(protocol["source_sha256"][name] != digest for name, digest in source_hashes.items()):
        raise ValueError("Context inputs differ from the frozen main data.")
    rows = main_study.read_rows(base)
    with np.load(main / "design.npz", allow_pickle=False) as design:
        np.testing.assert_array_equal(design["row_id"], rows.row_id)
    with np.load(base / "full_panel.npz", allow_pickle=False) as panel:
        calendar = pd.DatetimeIndex(panel["calendar"].astype("datetime64[ns]"))
        tickers = panel["tickers"]
        codes = [*panel["codes"].tolist(), "Z0"]
    events, audit = causal_event_rows(pd.read_parquet(base / "events.parquet", columns=EVENT_COLUMNS), calendar, tickers)
    if audit != protocol["feature_audit"]["news"]:
        raise ValueError("Peer news availability differs from the main study.")
    sectors = pd.read_csv(sector_path).set_index("ticker")["gics_sector"]
    sectors.index = sectors.index.str.upper()
    sectors = sectors.reindex(tickers).to_numpy(dtype=object)
    n_owners, n_days = len(tickers), len(calendar)
    shape = (n_owners, n_days, len(codes))
    types = pd.Index(codes).get_indexer(events.event_code)
    index = (events.news_stock_pos * n_days + events.date_pos) * len(codes) + types
    counts = np.bincount(index, minlength=np.prod(shape)).reshape(shape)
    daily_peer, flags = peer_panel(counts, sectors)
    daily_reach, reach_audit = reach_panel(events, n_owners, n_days)
    row_owner, row_day = rows.news_stock_pos.to_numpy(), rows.date_pos.to_numpy()
    np.testing.assert_array_equal(tickers[row_owner], rows.ticker.to_numpy())
    np.testing.assert_array_equal(calendar[row_day].to_numpy(), rows.anchor_date.to_numpy())
    peer_names = [f"{universe}_peer_mean_{code}" for universe in ("market", "sector") for code in codes]
    reach_names = ["mean_log1p_reach", "mean_inverse_reach", "exclusive_fraction", "max_reach", "no_owner_story"]
    peer, peer_names = row_windows(daily_peer, row_owner, row_day, peer_names)
    reach, reach_names = row_windows(daily_reach, row_owner, row_day, reach_names)
    peer = np.column_stack((peer, flags[row_owner])).astype(np.float32)
    peer_names += ["no_market_peer", "no_sector_peer", "unmapped_sector"]
    out.mkdir(parents=True)
    np.savez(out / "design.npz", row_id=rows.row_id.to_numpy(), peer_news=peer, story_reach=reach)
    states = {"owners": tickers, "sectors": sectors, "codes": codes, "lag_bins": LAG_BINS,
              "peer_news_names": peer_names, "story_reach_names": reach_names}
    joblib.dump(states, out / "feature_transforms.joblib", compress=3)
    record = {
        "prepared_at": datetime.now(timezone.utc).isoformat(), "prepare_seconds": perf_counter() - start,
        "arms": ARMS, "contrasts": CONTRASTS, "base_blocks": main_study.FINE, "config": main_study.CONFIG,
        "designated_context_graph": "rf_context_graph",
        "source_sha256": main_study.sha(Path(__file__)), "sector_map_sha256": main_study.sha(sector_path),
        "main_hashes": main_hashes, "data_hashes": source_hashes,
        "design_sha256": main_study.sha(out / "design.npz"), "state_sha256": main_study.sha(out / "feature_transforms.joblib"),
        "row_counts": rows.groupby("split").size().to_dict(), "context_widths": {"peer_news": peer.shape[1], "story_reach": reach.shape[1]},
        "peers": "All retained other news owners, including zero-news owners, within the market or same fixed sector. "
                 "Apply log1p to each daily mean before lag pooling. No price or outcome inputs. Sector classification timing is unverified.",
        "reach": "Distinct retained owners of a normalized title on the same anchor session. This measures collection "
                 "coverage. Deduplicate nonempty title/owner/session combinations and give empty titles private reach one.",
        "audit": {"retained_news": audit, "reach": reach_audit, "owners": n_owners,
                  "no_sector_peer_owners": int(flags[:, 1].sum()), "unmapped_sector_owners": int(flags[:, 2].sum())},
    }
    (out / "protocol.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows):,} context rows in {record['prepare_seconds']:.1f}s", flush=True)


def checked_protocol(base, main, out, sector_path):
    path = out / "protocol.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    if (d["source_sha256"] != main_study.sha(Path(__file__)) or d["sector_map_sha256"] != main_study.sha(sector_path)
            or d["design_sha256"] != main_study.sha(out / "design.npz")
            or d["state_sha256"] != main_study.sha(out / "feature_transforms.joblib")
            or d["arms"] != {name: list(blocks) for name, blocks in ARMS.items()}):
        raise ValueError("Context protocol inputs changed.")
    for folder, hashes in ((base, d["data_hashes"]), (main, d["main_hashes"])):
        if any(main_study.sha(folder / name) != digest for name, digest in hashes.items()):
            raise ValueError("A frozen input changed.")
    return main_study.sha(path)


def matrix(main, out, rows, blocks):
    inherited = tuple(name for name in blocks if name.startswith("coarse_"))
    added = tuple(name for name in blocks if name not in inherited)
    rich = main_study.feature_matrix(main, rows, (*main_study.FINE, *inherited))
    return np.column_stack((rich, main_study.feature_matrix(out, rows, added)))


def fit(base, main, out, sector_path, arm):
    started = perf_counter()
    path = out / "checkpoints" / f"{arm}.joblib"
    if path.exists() or (out / "frozen_checkpoints.json").exists() or (main / "metrics.csv").exists():
        raise FileExistsError("Fit requires a new checkpoint and the score gate closed.")
    protocol_hash = checked_protocol(base, main, out, sector_path)
    rows = main_study.read_rows(base, ("train",), targets=True)
    train = rows.split.eq("train").to_numpy()
    values, preprocessing = main_study.standardize(matrix(main, out, rows, ARMS[arm]), train)
    fit_started = perf_counter()
    model = RandomForestClassifier(**main_study.CONFIG["forest"], n_jobs=main_study.CONFIG["threads"],
                                   random_state=SEED).fit(values, rows.delta)
    conditional = main_study.fit_conditional(values, rows, train)
    diagnostic = {"arm": arm, "n_fit": len(rows), "n_fit_positive": int(rows.delta.sum()),
                  "n_features": values.shape[1], "fit_seconds": perf_counter() - fit_started,
                  "total_seconds": perf_counter() - started}
    if diagnostic["total_seconds"] > main_study.CONFIG["max_fit_seconds"]:
        raise TimeoutError(f"{arm} exceeded the fit limit.")
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "learner": "rf", "conditional": conditional, "calibration": None,
                 "preprocessing": preprocessing, "diagnostics": diagnostic, "protocol_sha256": protocol_hash}, path, compress=3)
    print(f"Fit {arm} in {diagnostic['fit_seconds']:.2f}s", flush=True)


def freeze(base, main, out, sector_path):
    path = out / "frozen_checkpoints.json"
    if path.exists() or (main / "metrics.csv").exists():
        raise FileExistsError("Freeze requires the score gate closed and a new manifest.")
    protocol_hash = checked_protocol(base, main, out, sector_path)
    hashes = {}
    for arm in ARMS:
        checkpoint = out / "checkpoints" / f"{arm}.joblib"
        bundle = joblib.load(checkpoint)
        if bundle["protocol_sha256"] != protocol_hash or bundle["diagnostics"]["arm"] != arm:
            raise ValueError(f"Invalid checkpoint identity for {arm}.")
        hashes[arm] = main_study.sha(checkpoint)
    path.write_text(json.dumps({"frozen_at": datetime.now(timezone.utc).isoformat(), "protocol_sha256": protocol_hash,
                                "checkpoints": hashes}, indent=2), encoding="utf-8")
    print(f"Froze {len(hashes)} context checkpoints", flush=True)


def paired_intervals(rows, forecasts):
    config = main_study.CONFIG["bootstrap"]
    days = rows.date_pos.to_numpy() - int(rows.date_pos.min())
    n_days, block = int(days.max()) + 1, config["block_days"]
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, max(n_days - block + 1, 1), size=(config["repetitions"], math.ceil(n_days / block)))
    sampled = (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :n_days]
    weights = np.vstack([np.ones(n_days), [np.bincount(sample, minlength=n_days) for sample in sampled]]).astype(np.int16)
    scores = {arm: main_study.metric_samples(rows, estimate, days, weights) for arm, estimate in forecasts.items()}
    for arm, control in CONTRASTS:
        for metric, values in scores[arm].items():
            differences = values - scores[control][metric]
            finite = differences[1:][np.isfinite(differences[1:])]
            low, high = np.quantile(finite, [0.025, 0.975])
            positive_only = metric.startswith("direction_") or metric.endswith("_mae")
            yield {"arm": arm, "control": control, "metric": metric, "n": int(rows.delta.sum()) if positive_only else len(rows),
                   "delta": float(differences[0]), "ci_95_low": float(low), "ci_95_high": float(high),
                   "block_days": block, "finite_reps": len(finite)}


def score(base, main, out, sector_path):
    protocol_hash = checked_protocol(base, main, out, sector_path)
    frozen = json.loads((out / "frozen_checkpoints.json").read_text(encoding="utf-8"))
    if (frozen["protocol_sha256"] != protocol_hash or set(frozen["checkpoints"]) != set(ARMS)
            or any(main_study.sha(out / "checkpoints" / f"{arm}.joblib") != digest
                   for arm, digest in frozen["checkpoints"].items())):
        raise ValueError("Context checkpoint manifest did not verify.")
    main_manifest = json.loads((main / "frozen_checkpoints.json").read_text(encoding="utf-8"))
    controls = {arm: main / "checkpoints" / f"{arm}.joblib" for arm in ("rf_fine", "rf_coarse_graph")}
    if any(main_study.sha(path) != main_manifest["checkpoints"][arm] for arm, path in controls.items()):
        raise ValueError("A frozen RF comparator changed.")
    rows = main_study.read_rows(base, ("validation", "test"), targets=True)
    forecasts = {}
    for arm, path in controls.items():
        bundle = joblib.load(path)
        values, _ = main_study.standardize(main_study.feature_matrix(main, rows, bundle["blocks"]),
                                          state=bundle["preprocessing"])
        forecasts[arm] = main_study.predict_arm(bundle, values)[0]
    diagnostics = []
    for arm, columns in ARMS.items():
        bundle = joblib.load(out / "checkpoints" / f"{arm}.joblib")
        values, _ = main_study.standardize(matrix(main, out, rows, columns), state=bundle["preprocessing"])
        forecasts[arm] = main_study.predict_arm(bundle, values)[0]
        diagnostics.append(bundle["diagnostics"])
    metrics, predictions, intervals = [], [], []
    for split in ("validation", "test"):
        keep = rows.split.eq(split).to_numpy()
        actual = rows.loc[keep]
        selected = {arm: estimate[keep] for arm, estimate in forecasts.items()}
        for arm in ARMS:
            estimate = selected[arm]
            metrics.append({"arm": arm, "split": split, "learner": "rf", "mean_probability": float(estimate[:, 0].mean()),
                            **score_predictions(actual, estimate)})
            frame = pd.DataFrame(estimate, columns=PRED_COLUMNS)
            frame.insert(0, "row_id", actual.row_id.to_numpy())
            frame.insert(0, "arm", arm)
            frame.insert(0, "split", split)
            predictions.append(frame)
        intervals.extend({"split": split, **result} for result in paired_intervals(actual, selected))
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(intervals).to_csv(out / "uncertainty.csv", index=False)
    (out / "fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(f"Scored {len(ARMS)} cross-owner arms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "freeze", "score"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--base", type=Path, default=main_study.BASE)
    parser.add_argument("--main", type=Path, default=main_study.OUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sector-map", type=Path, default=SECTOR_MAP)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    out = args.output or args.main / "context"
    if args.stage == "fit" and args.arm is None:
        parser.error("fit requires --arm")
    if args.stage in ("prepare", "fit") and args.deadline and datetime.now(timezone.utc) >= args.deadline:
        parser.error("The authorized fit window has ended")
    inputs = (args.base, args.main, out, args.sector_map)
    with threadpool_limits(limits=main_study.CONFIG["threads"]):
        if args.stage == "fit":
            fit(*inputs, args.arm)
        elif args.stage == "prepare":
            prepare(*inputs)
        elif args.stage == "freeze":
            freeze(*inputs)
        else:
            score(*inputs)


if __name__ == "__main__":
    main()
