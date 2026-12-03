"""Fixed-protocol GPU graph-learning comparison on the frozen news/price examples."""
import argparse
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from demo.src.baseline.graph_prediction_experiment import PRED_COLUMNS, score_predictions
from demo.src.baseline.neural_graph_models import METHODS, NeuralGraphModel

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "output" / "graph_experiment"
OUT = BASE / "neural"
CONFIG = dict(seed=277, max_epochs=24, batch_size=1024, hidden_dim=24,
              lr=3e-4, weight_decay=1e-2, lr_schedule="warmup_cosine",
              warmup_epochs=3, min_lr_ratio=.05, save_ckpt=True,
              ckpt_every_n_epochs=10, use_saved_ckpt=False,
              conditional_weight=.1, reconstruction_weight=.1,
              gpu_idle_to_compute_ratio=.4,
              deadline="2026-12-02T02:26:44+00:00")
CELLS = np.array([(a, b, b-a+1) for a in range(1, 10) for b in range(a+1, 11)], dtype=np.float32)
COST = np.abs(CELLS[:, None] - CELLS[None, :]).mean(axis=2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data():
    rows = pd.read_parquet(BASE / "labels.parquet").sort_values("row_id").reset_index(drop=True)
    with np.load(BASE / "prediction_features.npz") as f:
        np.testing.assert_array_equal(rows.row_id.to_numpy(), f["row_id"])
        names = f["rich_names"].tolist()
        codes = f["graph_channel_names"].tolist()
        raw = f["rich"].copy()
        daily = np.stack([raw[:, [names.index(f"presence_lag_{lag}_{c}") for c in codes]]
                          for lag in range(10, 0, -1)] + [f["current_typed_presence"].copy()], axis=2)
        beta = f["rich_graph_BH_coefficients"].copy()
    train = rows.split.eq("train").to_numpy()
    median = np.nanmedian(raw[train], axis=0)
    median = np.nan_to_num(median)
    context = np.where(np.isfinite(raw), raw, median)
    mean, std = context[train].mean(axis=0), context[train].std(axis=0)
    std = np.maximum(std, 1e-6)
    context = np.clip((context - mean) / std, -20, 20).astype(np.float32)
    positive = train & rows.delta.eq(1).to_numpy()
    lookup = {(int(a), int(b)): i for i, (a, b, _) in enumerate(CELLS)}
    interval = np.zeros(len(rows), dtype=np.int64)
    for i in np.flatnonzero(rows.delta.eq(1)):
        interval[i] = lookup[(int(rows.T_on.iloc[i]), int(rows.T_off.iloc[i]))]
    rate = float(rows.loc[train, "delta"].mean())
    direction = float(rows.loc[positive, "R"].eq(1).mean())
    counts = np.bincount(interval[positive], minlength=45) + 1
    bias = np.r_[math.log(rate / (1-rate)), math.log(direction / (1-direction)),
                 np.log(counts / counts.sum()), np.median(np.log(rows.loc[positive, "v_peak"]))]
    targets = np.column_stack([rows.delta, rows.R.eq(1), interval,
                               np.log(rows.v_peak.fillna(1).to_numpy())]).astype(np.float32)
    mask = np.any(beta != 0, axis=2)
    return rows, context, daily.astype(np.float32), targets, beta.astype(np.float32), mask, bias.astype(np.float32), dict(median=median, mean=mean, std=std, codes=np.array(codes))


def rewired_prior(beta, mask, seed=277):
    """Directed double-edge swaps preserve each type's in/out degree and source lag profiles."""
    rng = np.random.default_rng(seed)
    edges = [tuple(x) for x in np.argwhere(mask)]
    values = [beta[a, b].copy() for a, b in edges]
    existing = set(edges)
    swaps = 0
    for _ in range(5000):
        i, j = rng.choice(len(edges), 2, replace=False)
        a, b = edges[i]
        c, d = edges[j]
        if a == c or b == d or a == d or c == b or (a, d) in existing or (c, b) in existing:
            continue
        existing.remove((a, b)); existing.remove((c, d))
        edges[i], edges[j] = (a, d), (c, b)
        existing.update([edges[i], edges[j]])
        swaps += 1
    result = np.zeros_like(beta)
    for (a, b), value in zip(edges, values):
        result[a, b] = value
    changed = np.any(result != 0, axis=2)
    np.testing.assert_array_equal(mask.sum(0), changed.sum(0))
    np.testing.assert_array_equal(mask.sum(1), changed.sum(1))
    assert swaps and not np.array_equal(mask, changed)
    return result, changed, swaps


def decode(logits):
    """Select a coherent observed interval minimizing equal-weight endpoint/duration MAE."""
    probability = torch.sigmoid(logits[:, :2]).cpu().numpy()
    pmf = torch.softmax(logits[:, 2:47], dim=1).cpu().numpy()
    action = (pmf @ COST.T).argmin(axis=1)
    cells = CELLS[action]
    peak = logits[:, 47].clamp(-5, 8).exp().cpu().numpy()
    return np.column_stack([probability, cells[:, 0], cells[:, 1], cells[:, 2], peak])


def loss_parts(logits, target):
    occurrence = F.binary_cross_entropy_with_logits(logits[:, 0], target[:, 0])
    use = target[:, 0] > .5
    conditional = logits.sum() * 0
    if use.any():
        conditional = (F.binary_cross_entropy_with_logits(logits[use, 1], target[use, 1])
                       + F.cross_entropy(logits[use, 2:47], target[use, 2].long())
                       + F.smooth_l1_loss(logits[use, 47], target[use, 3]))
    return occurrence + CONFIG["conditional_weight"] * conditional, occurrence, conditional


def gpu_sample():
    if not torch.cuda.is_available():
        return {}
    result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    values = [int(v.strip()) for v in result.stdout.splitlines()[0].split(",")]
    return dict(utilization_percent=values[0], used_mib=values[1], total_mib=values[2])


@torch.no_grad()
def predict(model, context, daily, indices):
    model.eval()
    values = []
    for chunk in indices.split(2048):
        values.append(decode(model(context[chunk], daily[chunk])))
    return np.concatenate(values)


def fit_one(method, context, daily, target, rows, beta, mask, bias, cfg, resume=None):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = context.device
    model = NeuralGraphModel(context.shape[1], method, torch.as_tensor(beta, device=device),
                             torch.as_tensor(mask, device=device), hidden=cfg["hidden_dim"]).to(device)
    with torch.no_grad():
        model.head.bias.copy_(torch.as_tensor(bias, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    def schedule(epoch):
        if epoch < cfg["warmup_epochs"]:
            return (epoch + 1) / cfg["warmup_epochs"]
        progress = (epoch - cfg["warmup_epochs"]) / max(1, cfg["max_epochs"] - cfg["warmup_epochs"])
        return cfg["min_lr_ratio"] + (1-cfg["min_lr_ratio"]) * .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    run_dir = Path(resume) if resume else OUT / "checkpoints" / method
    run_dir.mkdir(parents=True, exist_ok=True)
    train = torch.as_tensor(np.flatnonzero(rows.split.eq("train")), device=device)
    validation = torch.as_tensor(np.flatnonzero(rows.split.eq("validation")), device=device)
    start_epoch, best, best_epoch = 0, float("inf"), -1
    history = []
    if resume:
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng_cpu"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng_cuda"].cpu())
        start_epoch, best, best_epoch = state["epoch"] + 1, state["best"], state["best_epoch"]
        history = pd.read_csv(run_dir / "metrics.csv").to_dict("records")
    started = time.perf_counter()
    for epoch in range(start_epoch, cfg["max_epochs"]):
        if datetime.now(timezone.utc) >= datetime.fromisoformat(cfg["deadline"]):
            raise TimeoutError("Research deadline reached; no additional training authorized.")
        model.train()
        batches = train[torch.randperm(len(train), device=device)].split(cfg["batch_size"])
        total, occ, cond, aux, n = 0., 0., 0., 0., 0
        epoch_start = time.perf_counter()
        for batch in batches:
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(context[batch], daily[batch])
            loss, occurrence, conditional = loss_parts(logits, target[batch])
            reconstruction = logits.sum() * 0
            if method == "masked_SAGE":
                hidden = torch.rand_like(daily[batch]) < .25
                masked = daily[batch].masked_fill(hidden, 0)
                recovered = model.forward_aux(masked)
                per_cell = F.binary_cross_entropy_with_logits(recovered, daily[batch], reduction="none")
                reconstruction = per_cell[hidden].mean()
                loss = loss + cfg["reconstruction_weight"] * reconstruction
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {method} loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            count = len(batch)
            total += float(loss.detach()) * count
            occ += float(occurrence.detach()) * count
            cond += float(conditional.detach()) * count
            aux += float(reconstruction.detach()) * count
            n += count
            # Explicit compute duty-cycle pacing reserves shared GPU headroom.
            if device.type == "cuda":
                time.sleep((time.perf_counter()-step_start) * cfg["gpu_idle_to_compute_ratio"])
        val_predictions = predict(model, context, daily, validation)
        truth = rows.loc[rows.split.eq("validation"), "delta"].to_numpy()
        val_brier = float(np.mean((val_predictions[:, 0] - truth)**2))
        scheduler.step()
        entry = dict(epoch=epoch+1, train_loss=total/n, train_occurrence=occ/n,
                     train_conditional=cond/n, train_reconstruction=aux/n,
                     val_brier=val_brier, val_mean_probability=float(val_predictions[:, 0].mean()),
                     lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter()-epoch_start)
        if (epoch+1) % 5 == 0:
            entry.update({f"gpu_{k}": v for k, v in gpu_sample().items()})
        history.append(entry)
        if val_brier < best:
            best, best_epoch = val_brier, epoch + 1
            torch.save(dict(state_dict=model.state_dict(), epoch=best_epoch, config=cfg,
                            method=method, validation_brier=best), run_dir / "best.pt")
        state = dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), epoch=epoch, best=best, best_epoch=best_epoch,
                     rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                     config=cfg, method=method)
        torch.save(state, run_dir / "last.pt")
        if (epoch+1) % cfg["ckpt_every_n_epochs"] == 0:
            torch.save(state, run_dir / f"epoch_{epoch+1}.pt")
        pd.DataFrame(history).to_csv(run_dir / "metrics.csv", index=False)
        print(json.dumps(dict(method=method, **entry)), flush=True)
    return dict(method=method, epochs_run=cfg["max_epochs"], selected_epoch=best_epoch,
                validation_brier=best, seconds=time.perf_counter()-started,
                parameters=sum(p.numel() for p in model.parameters()), checkpoint=str(run_dir / "best.pt"),
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else 0.)


def evaluate(rows, context, daily, beta, mask, methods, fits, device):
    # Every selected checkpoint is frozen before the first 2021 neural score is computed.
    frozen = {m: sha(OUT / "checkpoints" / m / "best.pt") for m in methods}
    (OUT / "frozen_checkpoints.json").write_text(json.dumps(dict(frozen_at=datetime.now(timezone.utc).isoformat(),
                                                              checkpoints=frozen), indent=2), encoding="utf-8")
    all_scores, all_predictions = [], []
    for method in methods:
        b, m = (rewired_prior(beta, mask)[:2] if method == "Ours_rewired" else (beta, mask))
        model = NeuralGraphModel(context.shape[1], method, torch.as_tensor(b, device=device),
                                 torch.as_tensor(m, device=device), hidden=CONFIG["hidden_dim"]).to(device)
        checkpoint = torch.load(OUT / "checkpoints" / method / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        for split in ("train", "validation", "test"):
            use = rows.split.eq(split).to_numpy()
            indices = torch.as_tensor(np.flatnonzero(use), device=device)
            estimates = predict(model, context, daily, indices)
            all_scores.append(dict(arm=method, split=split, **score_predictions(rows[use], estimates),
                                   mean_probability=float(estimates[:, 0].mean())))
            p = pd.DataFrame(estimates, columns=PRED_COLUMNS)
            p.insert(0, "row_id", rows.loc[use, "row_id"].to_numpy())
            p.insert(0, "arm", method)
            all_predictions.append(p)
        assert sha(OUT / "checkpoints" / method / "best.pt") == frozen[method]
    pd.DataFrame(all_scores).to_csv(OUT / "metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_parquet(OUT / "predictions.parquet", index=False)
    return all_scores


def analyze(rows):
    """Compare saved neural predictions with matched controls and carried-forward baselines."""
    metrics = pd.read_csv(OUT / "metrics.csv")
    original = pd.read_csv(BASE / "prediction_metrics.csv")
    original["status"] = "carried forward"
    metrics["status"] = "newly fitted"
    pd.concat([original, metrics], ignore_index=True).to_csv(OUT / "all_metrics.csv", index=False)
    candidates = [m for m, (family, _) in METHODS.items() if family != "Control"]
    validation = metrics[(metrics.split == "validation") & metrics.arm.isin(candidates)]
    selected = str(validation.sort_values(["brier", "arm"]).iloc[0].arm)
    test = rows[rows.split == "test"].reset_index(drop=True)
    neural = pd.read_parquet(OUT / "predictions.parquet")
    old = pd.read_parquet(BASE / "predictions.parquet")
    forecasts = {}
    for frame in (neural, old):
        for arm, group in frame.groupby("arm"):
            aligned = test[["row_id"]].merge(group, on="row_id", how="left", validate="one_to_one")
            forecasts[arm] = aligned[PRED_COLUMNS].to_numpy()
            assert np.isfinite(forecasts[arm]).all()
    days = test.date_pos.to_numpy() - int(test.date_pos.min())
    n_days = int(days.max()) + 1
    rng = np.random.default_rng(CONFIG["seed"])
    starts = rng.integers(0, n_days-20+1, size=(1000, math.ceil(n_days/20)))
    sessions = (starts[..., None] + np.arange(20)).reshape(1000, -1)[:, :n_days]
    positive = test.delta.eq(1).to_numpy()
    pairs = [("Ours", b) for b in ("MLP", "temporal_self", "Ours_rewired", "Ours_no_prior", "rich", "global", "type_profile", "family_profile")]
    if selected != "Ours":
        pairs += [(selected, b) for b in ("MLP", "temporal_self", "Ours", "type_profile")]
    contrasts = []
    for arm, baseline in pairs:
        left, right = forecasts[arm], forecasts[baseline]
        truth = test.delta.to_numpy()
        losses = {"brier": ((left[:, 0]-truth)**2 - (right[:, 0]-truth)**2, np.ones(len(test), dtype=bool))}
        for name, column, label in (("onset_mae", 2, "T_on"), ("offset_mae", 3, "T_off"),
                                    ("duration_mae", 4, "duration"), ("v_peak_mae", 5, "v_peak")):
            target = test.loc[positive, label].to_numpy()
            losses[name] = (np.abs(left[positive, column]-target)-np.abs(right[positive, column]-target), positive)
        for metric, (loss, take) in losses.items():
            sums = np.bincount(days[take], weights=loss, minlength=n_days)
            counts = np.bincount(days[take], minlength=n_days)
            den = counts[sessions].sum(axis=1)
            delta = sums[sessions].sum(axis=1)[den > 0] / den[den > 0]
            lo, hi = np.quantile(delta, [.025, .975])
            contrasts.append(dict(arm=arm, baseline=baseline, metric=metric, delta=float(loss.mean()),
                                  ci_95_low=float(lo), ci_95_high=float(hi), finite_reps=len(delta),
                                  n=int(take.sum()), bootstrap_samples=1000, block_days=20))
    pd.DataFrame(contrasts).to_csv(OUT / "uncertainty.csv", index=False)
    diagnostics = dict(validation_selected_candidate=selected, full_model="Ours", selection="2020 Brier only",
                       interpretations="All 2021 results reuse an inspected evaluation set; paired intervals condition on fitted models and do not correct method multiplicity.",
                       completed_methods=list(metrics.arm.unique()), input_rows=len(rows), test_rows=len(test),
                       test_positive=int(positive.sum()), sources_sha256={p.name: sha(p) for p in (OUT / "metrics.csv", OUT / "predictions.parquet")})
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--epochs", type=int, default=CONFIG["max_epochs"])
    parser.add_argument("--stage", choices=["train", "evaluate", "analyze", "all"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", help="Explicit existing method checkpoint directory; one method only.")
    args = parser.parse_args()
    if args.stage == "analyze":
        analyze(pd.read_parquet(BASE / "labels.parquet").sort_values("row_id").reset_index(drop=True))
        return
    if args.resume and len(args.methods) != 1:
        parser.error("--resume requires exactly one method")
    cfg = dict(CONFIG, max_epochs=args.epochs)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [BASE / name for name in ("labels.parquet", "prediction_features.npz", "train_graph.npz",
                                     "prediction_protocol.json", "predictions.parquet", "prediction_metrics.json")]
    inputs = {p.name: sha(p) for p in paths}
    rows, context, daily, target, beta, mask, bias, preprocessing = load_data()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.65)
    context, daily, target = [torch.as_tensor(x, device=device) for x in (context, daily, target)]
    protocol = dict(config=cfg, methods={m: METHODS[m] for m in args.methods}, input_sha256=inputs,
                    context_features=context.shape[1], node_shape=list(daily.shape[1:]),
                    interval_cells=CELLS.tolist(), interval_action="minimum posterior expected equal-weight onset/offset/duration absolute error",
                    loss="Uniform-row occurrence BCE + 0.1*(positive-only direction BCE + interval CE + log-peak Huber); masked_SAGE adds .1 masked raw-feature BCE, without context in its reconstruction path",
                    model_selection="Minimum 2020 validation Brier; all checkpoints frozen before reused 2021 exploratory evaluation",
                    full_model="Ours: GRU + prior-gated learned directed graph; predefined before fitting",
                    rewiring="seed277 directed double-edge swaps preserve per-type in/out degree and source lag coefficient vectors",
                    device=str(device), gpu_name=torch.cuda.get_device_name() if device.type == "cuda" else None,
                    sources={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("neural_graph_models.py"))})
    protocol_path = OUT / "protocol.json"
    if args.stage != "evaluate":
        if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8"))["input_sha256"] != inputs:
            raise ValueError("Frozen input identities changed")
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        np.savez_compressed(OUT / "preprocessing.npz", **preprocessing)
    else:
        saved = json.loads(protocol_path.read_text(encoding="utf-8"))
        assert inputs == saved["input_sha256"]
        assert saved["sources"] == protocol["sources"]
    fit_path = OUT / "fits.json"
    fits = json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.exists() else {}
    started = time.perf_counter()
    if args.stage != "evaluate":
        for method in args.methods:
            if method in fits and not args.resume:
                raise FileExistsError(f"Refusing to overwrite completed {method}; use explicit resume")
            b, m, swaps = (*rewired_prior(beta, mask),) if method == "Ours_rewired" else (beta, mask, 0)
            fits[method] = fit_one(method, context, daily, target, rows, b, m, bias, cfg, args.resume)
            fits[method]["rewire_swaps"] = swaps
            fit_path.write_text(json.dumps(fits, indent=2), encoding="utf-8")
    if args.stage != "train":
        scores = evaluate(rows, context, daily, beta, mask, args.methods, fits, device)
        (OUT / "evaluation.json").write_text(json.dumps(dict(scores=scores, fits=fits, seconds=time.perf_counter()-started,
                                                             input_sha256=inputs), indent=2), encoding="utf-8")
        analyze(rows)
    assert inputs == {p.name: sha(p) for p in paths}
    print(json.dumps(dict(status="complete", methods=args.methods, seconds=time.perf_counter()-started)), flush=True)


if __name__ == "__main__":
    main()
