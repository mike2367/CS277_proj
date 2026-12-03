"""Frozen data-use comparison on the established news and price examples."""

import argparse
import hashlib
import json
import math
import time
import warnings
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from demo.src.baseline.graph_prediction_experiment import (
    H, LOGISTIC, PRED_COLUMNS, RIDGE, SEED, score_predictions,
)

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "output" / "graph_experiment"
OUT = BASE / "data_use"
ROW_COLUMNS = ["row_id", "ticker", "anchor_date", "news_stock_pos", "date_pos",
               "canonical_id", "event_code", "split", "maturity_date"]
TARGET_COLUMNS = ["delta", "R", "T_on", "T_off", "duration", "v_peak", "right_censored"]
SOURCE_FILES = ("data_use_experiment.py", "data_use_features.py")
CONFIG = {
    "seed": SEED, "max_fit_seconds": 1200, "threads": 4,
    "forest": {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 50},
    "mlp": {"hidden_layer_sizes": [24], "batch_size": 1024, "alpha": 0.01,
            "learning_rate_init": 0.0003, "max_epochs": 24},
    "isolation": {"n_estimators": 100, "max_samples": 256, "contamination": "auto"},
    "graph": {"width": 32, "fine_incoming": 4, "fine_min_node": 200, "fine_min_joint": 20},
    "linear_direction": LOGISTIC, "ridge_shape": RIDGE,
    "prefix_boundary": "2019-07-01", "calibration_end": "2019-12-31",
    "bootstrap": {"repetitions": 1000, "block_days": 20},
}

RICH = ("rich",)
SEMANTIC = (*RICH, "semantic")
TEXT = (*SEMANTIC, "text")
FINE = (*TEXT, "fine")
ARMS = {
    "rf_coarse_graph": ("rf", (*FINE, "coarse_graph")),
    "rf_rich": ("rf", RICH),
    "rf_fine": ("rf", FINE),
    "rf_coarse_self": ("rf", (*FINE, "coarse_self")),
    "rf_coarse_rewired": ("rf", (*FINE, "coarse_rewired")),
    "rf_semantic": ("rf", SEMANTIC),
    "rf_text": ("rf", TEXT),
    "rf_fine_graph": ("rf", (*FINE, "fine_graph")),
    "rf_fine_self": ("rf", (*FINE, "fine_self")),
    "rf_fine_rewired": ("rf", (*FINE, "fine_rewired")),
    "mlp_rich": ("mlp", RICH),
    "mlp_fine": ("mlp", FINE),
    "mlp_coarse_self": ("mlp", (*FINE, "coarse_self")),
    "mlp_coarse_graph": ("mlp", (*FINE, "coarse_graph")),
    "mlp_coarse_rewired": ("mlp", (*FINE, "coarse_rewired")),
    "if_rich_raw": ("if_raw", RICH),
    "if_fine_raw": ("if_raw", FINE),
    "if_prefix_calibrated": ("if_calibrated", ("prefix_rich",)),
    "rf_prefix_calibrated": ("rf_calibrated", ("prefix_rich",)),
}

CONTRASTS = (
    ("rf_coarse_graph", "rf_rich"), ("rf_coarse_graph", "rf_fine"),
    ("rf_coarse_graph", "rf_coarse_self"), ("rf_coarse_graph", "rf_coarse_rewired"),
    ("rf_semantic", "rf_rich"), ("rf_text", "rf_semantic"), ("rf_fine", "rf_text"),
    ("rf_fine_graph", "rf_fine_self"), ("rf_fine_graph", "rf_fine_rewired"),
    ("rf_fine_graph", "rf_fine"), ("rf_fine_graph", "rf_coarse_graph"),
    ("mlp_fine", "mlp_rich"), ("mlp_coarse_graph", "mlp_fine"),
    ("mlp_coarse_graph", "mlp_coarse_self"), ("mlp_coarse_graph", "mlp_coarse_rewired"),
    ("rf_coarse_graph", "type_profile"), ("rf_coarse_graph", "Ours"),
    ("if_prefix_calibrated", "rf_prefix_calibrated"),
)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def read_rows(base, splits=(), *, targets=False):
    columns = ROW_COLUMNS + (TARGET_COLUMNS if targets else [])
    filters = [("split", "in", list(splits))] if splits else None
    rows = pd.read_parquet(base / "labels.parquet", columns=columns, filters=filters)
    if not rows.row_id.is_unique:
        raise ValueError("Row IDs must be unique.")
    return rows.sort_values("row_id", ignore_index=True)


def fine_graph(current, history, train, config):
    """Estimate directed, exploratory lag correlations from observable training rows."""
    current = current[train].astype(np.float64)
    history = history[train].astype(np.float64)
    target = current - current.mean(axis=0)
    target_norm = np.linalg.norm(target, axis=0)
    eligible_target = current.sum(axis=0) >= config["fine_min_node"]
    coefficients = np.zeros((current.shape[1], current.shape[1], history.shape[2]))
    for index in range(history.shape[2]):
        lag = history[:, :, index]
        source = lag - lag.mean(axis=0)
        denominator = np.linalg.norm(source, axis=0)[:, None] * target_norm
        active = (lag > 0).astype(np.float64)
        joint = active.T @ current
        support = ((active.sum(axis=0) >= config["fine_min_node"])[:, None]
                   & eligible_target & (joint >= config["fine_min_joint"]))
        coefficients[:, :, index] = np.divide(source.T @ target, denominator,
                                              out=np.zeros_like(denominator),
                                              where=support & (denominator > 0))
    diagonal = np.arange(current.shape[1])
    coefficients[diagonal, diagonal] = 0
    strength = np.abs(coefficients).max(axis=2)
    order = np.argsort(-strength, axis=0, kind="stable")
    for destination in range(current.shape[1]):
        coefficients[order[config["fine_incoming"]:, destination], destination] = 0
    return coefficients.astype(np.float32)


def lag_inputs(current, history, coefficients):
    """Keep current states and the three lag bins, with signed source-to-destination mixing."""
    scale = np.abs(coefficients).sum(axis=(0, 2))
    normalized = np.divide(coefficients, scale[None, :, None], out=np.zeros_like(coefficients),
                           where=scale[None, :, None] > 0)
    messages = np.einsum("nsl,sdl->ndl", history, normalized, optimize=True)
    return np.column_stack((current, history.reshape(len(current), -1),
                            (history + messages).reshape(len(current), -1))).astype(np.float32)


def encode_graphs(current, history, coefficients, train):
    """Fit one outcome-free lag projection across equal-width topology controls."""
    from demo.src.baseline.neural_graph_experiment import rewired_prior

    mask = np.any(coefficients != 0, axis=2)
    rewired, rewired_mask, swaps = rewired_prior(coefficients, mask, CONFIG["seed"])
    weights = {"self": np.zeros_like(coefficients), "graph": coefficients, "rewired": rewired}
    training = [lag_inputs(current[train], history[train], beta) for beta in weights.values()]
    projection = PCA(n_components=CONFIG["graph"]["width"], svd_solver="randomized",
                     random_state=CONFIG["seed"]).fit(np.concatenate(training))
    blocks = {name: projection.transform(lag_inputs(current, history, beta)).astype(np.float32)
              for name, beta in weights.items()}
    audit = {"training_rows": int(train.sum()), "nodes": int(mask.shape[0]), "edges": int(mask.sum()),
             "rewire_swaps": swaps, "rewired_overlap": int((mask & rewired_mask).sum()),
             "width": int(projection.n_components_)}
    return blocks, {"weights": weights, "projection": projection}, audit


def prepare(base, out):
    from demo.src.baseline.data_use_features import build_data_use_features

    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    features_path = out / "design.npz"
    if protocol_path.exists() or features_path.exists():
        raise FileExistsError("Prepared experiment already exists. Supply a fresh output path.")
    start = time.perf_counter()
    rows = read_rows(base)
    frozen = base / "prediction_features.npz"
    with np.load(frozen, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["row_id"], rows.row_id.to_numpy())
        rich = data["rich"]
        rich_names = data["rich_names"]
        current = data["current_typed_presence"].astype(np.float32)
        history = data["lag_bin_history"].astype(np.float32)
        coefficients = data["rich_graph_BH_coefficients"].astype(np.float32)
    train = rows.split.eq("train").to_numpy()
    features = build_data_use_features(base, rows)
    blocks = {"rich": rich, **features["blocks"]}
    prefix_columns = ~np.char.startswith(rich_names, "ticker_") & ~np.char.startswith(rich_names, "event_code_")
    fine_coefficients = fine_graph(features["current"], features["history"], train, CONFIG["graph"])
    coarse_blocks, coarse_state, coarse_audit = encode_graphs(current, history, coefficients, train)
    fine_blocks, fine_state, fine_audit = encode_graphs(features["current"], features["history"],
                                                      fine_coefficients, train)
    blocks.update({f"coarse_{name}": data for name, data in coarse_blocks.items()})
    blocks.update({f"fine_{name}": data for name, data in fine_blocks.items()})
    if {name for _, columns in ARMS.values() for name in columns} - {*blocks, "prefix_rich"}:
        raise ValueError("A planned feature block is missing.")
    if any(block.ndim != 2 or len(block) != len(rows) for block in blocks.values()):
        raise ValueError("A feature matrix has invalid dimensions or row alignment.")
    np.savez(features_path, row_id=rows.row_id.to_numpy(), prefix_columns=prefix_columns, **blocks)
    transform_path = out / "feature_transforms.joblib"
    joblib.dump({"article": features["state"], "coarse": coarse_state, "fine": fine_state,
                 "rich_names": rich_names, "news_names": features["feature_names"],
                 "fine_codes": features["fine_codes"]}, transform_path, compress=3)
    protocol = {
        "prepared_at": datetime.now(timezone.utc).isoformat(), "prepare_seconds": time.perf_counter() - start,
        "config": CONFIG, "arms": ARMS, "contrasts": CONTRASTS, "designated": "rf_coarse_graph",
        "score_scope": "Fixed validation 2020 and research-reused 2021. Prepare and fit do not read 2021 target "
                       "columns. New 2021 arm scores are generated after the checkpoint manifest is frozen.",
        "main_panel": "Train-only medians and scale. RF fit fixed. MLP picks minimum 2020 Brier from 24 epochs. "
                      "Shared train-only conditional logistic and Ridge recipes on each arm's inputs.",
        "isolation_panel": "Raw score is higher input isolation, evaluated only as a ranking. The probability "
                           "pair fits models in purged pre-July-2019, fits logistic calibrators on July–December "
                           "2019, and uses the same rich numeric inputs with learned one-hots excluded. "
                           "The original label thresholds use all 2018–2019, so the pair evaluates chronological "
                           "calibration on the frozen label task rather than a reconstructed 2019 deployment.",
        "graph_panel": "One signed lag propagation plus projection with train-only shared PCA per node taxonomy. "
                       "The coarse prior uses the full training stock panel. Fine links are directed, support-screened "
                       "correlations on news-eligible, mature training examples. Coarse and fine also change fitting cohorts "
                       "and link estimators.",
        "n_rows": rows.groupby("split").size().to_dict(), "n_block_features": {name: x.shape[1] for name, x in blocks.items()},
        "source_sha256": {name: sha(base / name) for name in ("labels.parquet", "prediction_features.npz",
                                                               "events.parquet", "full_panel.npz")},
        "design_sha256": sha(features_path), "transforms_sha256": sha(transform_path),
        "code_sha256": source_hashes(),
        "feature_audit": features["audit"], "coarse_graph": coarse_audit, "fine_graph": fine_audit,
    }
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows):,} rows in {protocol['prepare_seconds']:.1f} s", flush=True)


def feature_matrix(out, rows, blocks):
    with np.load(out / "design.npz", allow_pickle=False) as design:
        ids = pd.Index(design["row_id"])
        index = ids.get_indexer(rows.row_id)
        if np.any(index < 0) or not ids.is_unique:
            raise ValueError("Evaluation rows do not align to the frozen design.")
        if blocks == ("prefix_rich",):
            return design["rich"][index][:, design["prefix_columns"]]
        return np.column_stack([design[name][index] for name in blocks])


def standardize(values, train=None, state=None):
    finite = np.isfinite(values)
    if state is None:
        fit = np.where(finite[train], values[train], np.nan)
        have = np.isfinite(fit).any(axis=0)
        median = np.zeros(values.shape[1], dtype=np.float32)
        median[have] = np.nanmedian(fit[:, have], axis=0)
        state = (median, StandardScaler().fit(np.where(np.isfinite(fit), fit, median)))
    median, scaler = state
    return scaler.transform(np.where(finite, values, median)).astype(np.float32), state


def chronological_masks(rows):
    date = pd.to_datetime(rows.anchor_date)
    maturity = pd.to_datetime(rows.maturity_date)
    boundary, end = map(pd.Timestamp, (CONFIG["prefix_boundary"], CONFIG["calibration_end"]))
    train = rows.split.eq("train")
    prefix = train & date.lt(boundary) & maturity.lt(boundary)
    calibration = train & date.ge(boundary) & maturity.le(end)
    return prefix.to_numpy(), calibration.to_numpy()


def fit_conditional(values, rows, train):
    detected = train & rows.delta.eq(1).to_numpy()
    direction = LogisticRegression(**LOGISTIC).fit(values[detected], rows.loc[detected, "R"].eq(1))
    shape = rows.loc[detected, ["T_on", "duration", "v_peak"]].to_numpy(dtype=float)
    shape[:, 2] = np.log(shape[:, 2])
    return direction, Ridge(**RIDGE).fit(values[detected], shape)


def fit_mlp(values, rows, train):
    config = CONFIG["mlp"].copy()
    epochs = config.pop("max_epochs")
    config["hidden_layer_sizes"] = tuple(config["hidden_layer_sizes"])
    model = MLPClassifier(**config, random_state=CONFIG["seed"], max_iter=1)
    validation = rows.split.eq("validation").to_numpy()
    fit_x, fit_y = values[train], rows.loc[train, "delta"].to_numpy()
    val_x, val_y = values[validation], rows.loc[validation, "delta"].to_numpy()
    best = None
    progress = []
    for epoch in range(1, epochs + 1):
        model.partial_fit(fit_x, fit_y, classes=[0, 1])
        loss = brier_score_loss(val_y, model.predict_proba(val_x)[:, 1])
        if best is None or loss < best[0]:
            best = (float(loss), epoch, deepcopy(model))
        progress.append({"epoch": epoch, "train_loss": float(model.loss_), "validation_brier": float(loss)})
    return best[2], {"selected_epoch": best[1], "training_curve": progress}


def predict_arm(bundle, values):
    model = bundle["model"]
    learner = bundle["learner"]
    conditional = bundle["conditional"]
    raw = -model.score_samples(values) if learner.startswith("if_") else model.predict_proba(values)[:, 1]
    calibration = bundle["calibration"]
    if learner == "if_raw":
        return None, raw
    probability = calibration.predict_proba(raw[:, None])[:, 1] if calibration is not None else raw
    if conditional is None:
        return probability, raw
    direction, shape = conditional
    onset, duration, log_peak = shape.predict(values).T
    onset = np.clip(onset, 1, H)
    duration = np.clip(duration, 1, H - onset + 1)
    predictions = np.column_stack((probability, direction.predict_proba(values)[:, 1], onset,
                                   onset + duration - 1, duration, np.exp(log_peak)))
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite supervised predictions.")
    return predictions, raw


def fit_arm(base, out, arm):
    if (out / "frozen_checkpoints.json").exists():
        raise FileExistsError("Once frozen the experiment cannot fit another checkpoint.")
    path = out / "checkpoints" / f"{arm}.joblib"
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}")
    began = time.perf_counter()
    learner, blocks = ARMS[arm]
    protocol_path = out / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol["arms"][arm] != [learner, list(blocks)] or protocol["config"] != CONFIG
            or protocol["code_sha256"] != source_hashes()):
        raise ValueError(f"Fit recipe for {arm} differs from the prepared experiment.")
    fit_splits = ("train", "validation") if learner == "mlp" else ("train",)
    rows = read_rows(base, fit_splits, targets=learner != "if_raw")
    calibrated = learner.endswith("_calibrated")
    if calibrated:
        fit, calibration_rows = chronological_masks(rows)
    else:
        fit = rows.split.eq("train").to_numpy()
    values, preprocessing = standardize(feature_matrix(out, rows, blocks), fit)
    y = None if learner.startswith("if_") else rows.loc[fit, "delta"].to_numpy()
    diagnostics = {"arm": arm, "learner": learner, "blocks": blocks, "n_features": values.shape[1],
                   "n_fit": int(fit.sum()), "n_fit_positive": int(y.sum()) if y is not None else None}
    started = time.perf_counter()
    calibration = conditional = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if learner == "mlp":
            model, history = fit_mlp(values, rows, fit)
            diagnostics.update(history)
        elif learner.startswith("if_"):
            model = IsolationForest(**CONFIG["isolation"], random_state=CONFIG["seed"],
                                    n_jobs=CONFIG["threads"]).fit(values[fit])
        else:
            model = RandomForestClassifier(**CONFIG["forest"], random_state=CONFIG["seed"],
                                           n_jobs=CONFIG["threads"]).fit(values[fit], y)
        if calibrated:
            x = values[calibration_rows]
            score = -model.score_samples(x) if learner.startswith("if_") else model.predict_proba(x)[:, 1]
            calibration_y = rows.loc[calibration_rows, "delta"].to_numpy()
            calibration = LogisticRegression(random_state=CONFIG["seed"], C=100.0).fit(score[:, None], calibration_y)
            diagnostics.update(n_calibration=int(calibration_rows.sum()), n_calibration_positive=int(calibration_y.sum()),
                               calibration_slope=float(calibration.coef_[0, 0]),
                               prefix_last_maturity=str(rows.loc[fit, "maturity_date"].max()),
                               calibration_first_anchor=str(rows.loc[calibration_rows, "anchor_date"].min()))
        elif learner in ("rf", "mlp"):
            conditional = fit_conditional(values, rows, fit)
    diagnostics.update(fit_seconds=time.perf_counter() - started, total_seconds=time.perf_counter() - began,
                       warnings=[str(w.message) for w in caught])
    if diagnostics["total_seconds"] > CONFIG["max_fit_seconds"]:
        raise TimeoutError(f"{arm} exceeded the arm limit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"learner": learner, "blocks": blocks, "model": model, "calibration": calibration,
                 "conditional": conditional, "preprocessing": preprocessing, "diagnostics": diagnostics,
                 "protocol_sha256": sha(protocol_path)}, path, compress=3)
    print(f"Fit {arm} in {diagnostics['fit_seconds']:.1f} s on {diagnostics['n_fit']:,} rows", flush=True)


def freeze(out, allow_incomplete=False):
    freeze_path = out / "frozen_checkpoints.json"
    if freeze_path.exists():
        raise FileExistsError("Checkpoint manifest already frozen.")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    if sha(out / "design.npz") != protocol["design_sha256"]:
        raise ValueError("Feature cache differs from the prepared experiment.")
    if (sha(out / "feature_transforms.joblib") != protocol["transforms_sha256"]
            or source_hashes() != protocol["code_sha256"]):
        raise ValueError("Feature transforms differ from the prepared experiment.")
    protocol_sha = sha(out / "protocol.json")
    manifest = {}
    for arm in ARMS:
        path = out / "checkpoints" / f"{arm}.joblib"
        if path.is_file():
            checkpoint = joblib.load(path)
            if checkpoint["protocol_sha256"] != protocol_sha or checkpoint["diagnostics"]["arm"] != arm:
                raise ValueError(f"{arm} checkpoint was fitted under another protocol.")
            manifest[arm] = sha(path)
    missing = sorted(set(ARMS) - set(manifest))
    if missing and not allow_incomplete:
        raise FileNotFoundError(f"Missing planned checkpoints: {missing}")
    if not manifest:
        raise FileNotFoundError("No fitted checkpoints.")
    freeze_path.write_text(json.dumps({"frozen_at": datetime.now(timezone.utc).isoformat(),
                                       "checkpoints": manifest, "missing": missing,
                                       "protocol_sha256": protocol_sha}, indent=2), encoding="utf-8")
    print(f"Froze {len(manifest)} checkpoints", flush=True)


def ranking_samples(y, probability, days, day_weights):
    """Repeat weighted AP and AUROC with tied scores pooled before integration."""
    order = np.argsort(-probability, kind="stable")
    y, probability, days = y[order], probability[order], days[order]
    starts = np.r_[0, np.flatnonzero(probability[1:] != probability[:-1]) + 1]
    ap, auc = [], []
    for chunk in range(0, len(day_weights), 64):
        weight = day_weights[chunk:chunk + 64, days]
        positive = np.add.reduceat(weight * y, starts, axis=1)
        negative = np.add.reduceat(weight * ~y, starts, axis=1)
        cumulative_positive = np.cumsum(positive, axis=1)
        cumulative_total = np.cumsum(positive + negative, axis=1)
        precision = np.divide(cumulative_positive, cumulative_total, where=cumulative_total > 0,
                              out=np.zeros(cumulative_total.shape))
        n_positive = cumulative_positive[:, -1]
        n_negative = negative.sum(axis=1)
        ap.append(np.divide((precision * positive).sum(axis=1), n_positive, where=n_positive > 0,
                            out=np.zeros(n_positive.shape)))
        area = ((cumulative_positive - 0.5 * positive) * negative).sum(axis=1)
        denominator = n_positive * n_negative
        auc.append(np.divide(area, denominator, where=denominator > 0,
                             out=np.full(denominator.shape, np.nan)))
    return np.concatenate(ap), np.concatenate(auc)


def metric_samples(rows, estimates, days, day_weights):
    probability = estimates if estimates.ndim == 1 else estimates[:, 0]
    positive = rows.delta.eq(1).to_numpy()
    all_rows = np.ones(len(rows), dtype=bool)
    n_days = day_weights.shape[1]

    def count(take):
        return day_weights @ np.bincount(days[take], minlength=n_days)

    def average(value, take):
        numerator = day_weights @ np.bincount(days[take], weights=value, minlength=n_days)
        denominator = count(take)
        return np.divide(numerator, denominator, where=denominator > 0,
                         out=np.full(denominator.shape, np.nan))

    def macro_f1(actual, forecast, eligible, labels):
        terms = []
        for label in labels:
            target = eligible & (actual == label)
            predicted = eligible & (forecast == label)
            denominator = count(target) + count(predicted)
            terms.append(np.divide(2 * count(target & predicted), denominator, where=denominator > 0,
                                   out=np.zeros(denominator.shape)))
        return np.mean(terms, axis=0)

    ap, auc = ranking_samples(positive, probability, days, day_weights)
    eps = np.finfo(probability.dtype).eps
    clipped = np.clip(probability, eps, 1 - eps)
    result = {
        "brier": average((probability - positive) ** 2, all_rows),
        "log_loss": average(-np.log(np.where(positive, clipped, 1 - clipped)), all_rows),
        "average_precision": ap, "auroc": auc,
    }
    if estimates.ndim == 1:
        return result
    accuracy = rows.R.eq(1).to_numpy()
    predicts_positive_sign = estimates[:, 1] >= 0.5
    result["direction_accuracy"] = average((accuracy == predicts_positive_sign)[positive], positive)
    result["direction_macro_f1"] = macro_f1(accuracy, predicts_positive_sign, positive, [False, True])
    joint = np.argmax(np.column_stack((1 - probability, probability * (1 - estimates[:, 1]),
                                       probability * estimates[:, 1])), axis=1)
    expected_joint = np.where(positive, np.where(accuracy, 2, 1), 0)
    result["joint_macro_f1"] = macro_f1(expected_joint, joint, all_rows, [0, 1, 2])
    for name, target, column in (("onset_mae", "T_on", 2), ("offset_mae", "T_off", 3),
                                 ("duration_mae", "duration", 4), ("v_peak_mae", "v_peak", 5)):
        result[name] = average(np.abs(estimates[positive, column] - rows.loc[positive, target].to_numpy()), positive)
    return result


def paired_intervals(rows, predictions):
    block_days = CONFIG["bootstrap"]["block_days"]
    repetitions = CONFIG["bootstrap"]["repetitions"]
    days = rows.date_pos.to_numpy() - int(rows.date_pos.min())
    n_days = int(days.max()) + 1
    start_count = max(n_days - block_days + 1, 1)
    rng = np.random.default_rng(CONFIG["seed"])
    starts = rng.integers(0, start_count, size=(repetitions, math.ceil(n_days / block_days)))
    sessions = (starts[..., None] + np.arange(block_days)).reshape(repetitions, -1)[:, :n_days]
    day_weights = np.vstack([np.ones(n_days, dtype=np.int16),
                             [np.bincount(sample, minlength=n_days) for sample in sessions]]).astype(np.int16)
    samples = {arm: metric_samples(rows, forecasts, days, day_weights) for arm, forecasts in predictions.items()}
    positive_n = int(rows.delta.sum())
    conditional = {"onset_mae", "offset_mae", "duration_mae", "v_peak_mae", "direction_accuracy", "direction_macro_f1"}
    comparisons = []
    for arm, control in CONTRASTS:
        if arm not in samples or control not in samples:
            continue
        for name, values in samples[arm].items():
            if name not in samples[control]:
                continue
            difference = values - samples[control][name]
            delta = difference[1:][np.isfinite(difference[1:])]
            if len(delta):
                low, high = np.quantile(delta, [0.025, 0.975])
                comparisons.append({"arm": arm, "control": control, "metric": name,
                                    "n": positive_n if name in conditional else len(rows),
                                    "delta": float(difference[0]), "ci_95_low": float(low), "ci_95_high": float(high),
                                    "block_days": block_days, "finite_reps": len(delta)})
    return comparisons


def score(base, out):
    protocol_path = out / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    freeze_info = json.loads((out / "frozen_checkpoints.json").read_text(encoding="utf-8"))
    if (sha(protocol_path) != freeze_info["protocol_sha256"]
            or sha(out / "design.npz") != protocol["design_sha256"]
            or source_hashes() != protocol["code_sha256"]
            or sha(base / "labels.parquet") != protocol["source_sha256"]["labels.parquet"]):
        raise ValueError("Frozen protocol, feature design, or label source was changed.")
    for arm, digest in freeze_info["checkpoints"].items():
        if sha(out / "checkpoints" / f"{arm}.joblib") != digest:
            raise ValueError(f"Frozen checkpoint was changed: {arm}")
    rows = read_rows(base, ["validation", "test"], targets=True)
    split_forecasts = {"validation": {}, "test": {}}
    metrics, predictions, timings = [], [], []
    for arm in freeze_info["checkpoints"]:
        bundle = joblib.load(out / "checkpoints" / f"{arm}.joblib")
        values, _ = standardize(feature_matrix(out, rows, bundle["blocks"]), state=bundle["preprocessing"])
        estimates, raw = predict_arm(bundle, values)
        learner = bundle["learner"]
        timings.append(bundle["diagnostics"])
        for split, forecasts in split_forecasts.items():
            use = rows.split.eq(split).to_numpy()
            actual = rows.loc[use]
            y = actual.delta.to_numpy()
            result = {"arm": arm, "split": split, "learner": learner, "n": len(y),
                      "n_positives": int(y.sum()), "prevalence": float(y.mean())}
            if learner.startswith("if_"):
                result.update(raw_average_precision=average_precision_score(y, raw[use]),
                              raw_auroc=roc_auc_score(y, raw[use]))
            if estimates is None:
                result.update(average_precision=result["raw_average_precision"], auroc=result["raw_auroc"])
                prediction = pd.DataFrame({"raw_score": raw[use]})
            elif estimates.ndim == 1:
                probability = estimates[use]
                result.update(brier=brier_score_loss(y, probability), log_loss=log_loss(y, probability, labels=[0, 1]),
                              average_precision=average_precision_score(y, probability), auroc=roc_auc_score(y, probability),
                              mean_probability=float(probability.mean()))
                prediction = pd.DataFrame({"p_delta": probability, "raw_score": raw[use]})
                forecasts[arm] = probability
            else:
                result.update(score_predictions(actual, estimates[use]))
                result["mean_probability"] = float(estimates[use, 0].mean())
                prediction = pd.DataFrame(estimates[use], columns=PRED_COLUMNS)
                forecasts[arm] = estimates[use]
            prediction.insert(0, "row_id", actual.row_id.to_numpy())
            prediction.insert(0, "arm", arm)
            prediction.insert(0, "split", split)
            metrics.append(result)
            predictions.append(prediction)
    for path, arm in ((base / "predictions.parquet", "type_profile"), (base / "neural" / "predictions.parquet", "Ours")):
        baseline = pd.read_parquet(path, filters=[("arm", "=", arm)], columns=["row_id", *PRED_COLUMNS])
        match = rows[["row_id"]].merge(baseline, on="row_id", how="left", validate="one_to_one")[PRED_COLUMNS]
        if not np.isfinite(match.to_numpy()).all():
            raise ValueError(f"Carried-forward {arm} predictions do not align.")
        for split, forecasts in split_forecasts.items():
            forecasts[arm] = match.loc[rows.split.eq(split)].to_numpy()
    contrasts = []
    for split, forecasts in split_forecasts.items():
        contrasts.extend({"split": split, **row} for row in paired_intervals(rows.loc[rows.split.eq(split)], forecasts))
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(contrasts).to_csv(out / "uncertainty.csv", index=False)
    (out / "fit_diagnostics.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"Scored {len(freeze_info['checkpoints'])} frozen arms on {len(rows):,} validation/test rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "freeze", "score"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    parser.add_argument("--allow-incomplete", action="store_true", help="Freeze a documented partial run.")
    args = parser.parse_args()
    if args.stage == "fit" and args.arm is None:
        parser.error("fit requires --arm")
    if args.stage in ("prepare", "fit") and args.deadline is not None and datetime.now(timezone.utc) >= args.deadline:
        parser.error("The authorized fit window has passed")
    with threadpool_limits(limits=CONFIG["threads"]):
        if args.stage == "prepare":
            prepare(args.base, args.output)
        elif args.stage == "fit":
            fit_arm(args.base, args.output, args.arm)
        elif args.stage == "freeze":
            freeze(args.output, allow_incomplete=args.allow_incomplete)
        else:
            score(args.base, args.output)


if __name__ == "__main__":
    main()
