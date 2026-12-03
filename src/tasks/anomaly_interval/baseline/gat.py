"""Official snapshot GATv2 comparator and its hurdle objective."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv
from ..config import CONFIG, GAT, OUT
from ..labels.evaluation import score
from .forest import empirical_prior, global_prediction


def edges(adjacency, relations):
    """Batch daily directed graphs as a disjoint PyG edge list, source to recipient."""
    day, target, source = (adjacency > 0).nonzero(as_tuple=True)
    n = adjacency.size(1)
    edge_index = torch.stack((day * n + source, day * n + target))
    return edge_index, relations[day, target, source]


class SnapshotGATv2(nn.Module):
    """Official PyG GATv2 convolution plus the shared project hurdle heads."""
    def __init__(self, intensity_width):
        super().__init__()
        self.input = nn.Linear(50, GAT["hidden"])
        self.gat = GATv2Conv(GAT["hidden"], GAT["hidden"], heads=GAT["heads"], concat=False,
                             edge_dim=2, add_self_loops=False, dropout=0., residual=False)
        self.combine = nn.Linear(2 * GAT["hidden"], GAT["hidden"])
        head_width = GAT["hidden"] + CONFIG["event_pcs"] + 9
        self.occurrence = nn.Linear(head_width, 1)
        self.joint = nn.Linear(head_width, 20)
        self.duration = nn.Linear(head_width, 11)
        self.intensity = nn.Linear(head_width, intensity_width)

    def forward(self, local, adjacency, relations):
        batch, n, _ = local.shape
        state = torch.tanh(self.input(local))
        edge_index, edge_attr = edges(adjacency, relations)
        message = self.gat(state.reshape(batch * n, -1), edge_index, edge_attr).reshape(batch, n, -1)
        state = torch.tanh(self.combine(torch.cat((state, message), dim=-1)))
        value = torch.cat((local[..., 8:40], local[..., 41:], state), dim=-1)
        return {"occurrence": self.occurrence(value).squeeze(-1), "joint": self.joint(value),
                "duration": self.duration(value), "intensity": self.intensity(value)}


def initialize_prior(model, data, prior=None):
    """Set input-independent empirical initial distributions for every output head."""
    prior = empirical_prior(data) if prior is None else prior
    with torch.no_grad():
        for head, distribution in ((model.occurrence, np.asarray([1 - prior["occurrence"], prior["occurrence"]])), (model.joint, prior["joint"]), (model.duration, prior["duration"]), (model.intensity, prior["intensity"])):
            nn.init.zeros_(head.weight)
            if head is model.occurrence:
                head.bias.copy_(torch.tensor(np.log(distribution[1] / distribution[0]), dtype=head.bias.dtype, device=head.bias.device))
            else:
                head.bias.copy_(torch.tensor(np.log(np.maximum(distribution, 1e-12)), dtype=head.bias.dtype, device=head.bias.device))
    return prior


def tensors_from(data, local, device=torch.device("cpu")):
    shape = local.shape[:2]; values = {name: np.zeros(shape, dtype=dtype) for name, dtype in (("y", np.float32), ("joint", np.int64), ("duration", np.int64), ("censored", bool), ("intensity", np.int64))}
    for name, source in (("y", "target"), ("joint", "joint"), ("duration", "duration"), ("censored", "censored"), ("intensity", "intensity")): values[name][data["day"], data["stock"]] = data[source]
    return {"local": torch.from_numpy(local).to(device), **{name: torch.from_numpy(value).to(device) for name, value in values.items()}, "hit": torch.from_numpy(values["y"].astype(bool)).to(device), "row": {"day": data["day"], "stock": data["stock"]}, "support": data["support"]}


def hurdle_loss(output, tensors, mask):
    denominator = mask.sum().clamp_min(1)
    occurrence = F.binary_cross_entropy_with_logits(output["occurrence"][mask], tensors["y"][mask], reduction="sum") / denominator
    positive = mask & tensors["hit"]
    if not positive.any():
        return occurrence
    joint = F.cross_entropy(output["joint"][positive], tensors["joint"][positive], reduction="sum") / denominator
    log_duration = F.log_softmax(output["duration"][positive], dim=1); duration = tensors["duration"][positive]; censored = tensors["censored"][positive]
    observed = log_duration.gather(1, duration[:, None]).squeeze(1)
    survival = torch.logsumexp(log_duration.masked_fill(torch.arange(11, device=duration.device)[None, :] < duration[:, None], torch.finfo(log_duration.dtype).min), dim=1)
    duration_loss = -torch.where(censored, survival, observed).sum() / denominator
    intensity = F.cross_entropy(output["intensity"][positive], tensors["intensity"][positive], reduction="sum") / denominator
    return occurrence + joint + duration_loss + intensity


@torch.no_grad()
def predict(model, tensors, adjacency, relations):
    """Return occurrence and conditional distributions in frozen row order."""
    model.eval()
    parts = {name: [] for name in ("occurrence", "joint", "duration", "intensity")}
    for start in range(0, len(tensors["local"]), GAT["batch_days"]):
        end = start + GAT["batch_days"]
        output = model(tensors["local"][start:end], adjacency[start:end], relations[start:end])
        for name in parts:
            parts[name].append(output[name].cpu().numpy())
    values = {name: np.concatenate(value) for name, value in parts.items()}
    day, stock = tensors["row"]["day"], tensors["row"]["stock"]
    return values["occurrence"][day, stock], {"joint": torch.softmax(torch.from_numpy(values["joint"]), -1).numpy()[day, stock],
            "duration": torch.softmax(torch.from_numpy(values["duration"]), -1).numpy()[day, stock],
            "intensity": torch.softmax(torch.from_numpy(values["intensity"]), -1).numpy()[day, stock], "support": tensors["support"]}




def fit(output=OUT / "gat", prepared=OUT, device="cpu"):
    """Fit the fixed GATv2 comparator on the financial panel."""
    output = Path(output)
    if (output / "gatv2.pt").exists():
        raise FileExistsError("GAT checkpoint already exists.")
    output.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA comparator fit requested but unavailable.")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.65)
    data = joblib.load(Path(prepared) / "design.joblib")
    local = data["local"]; data = data["data"]; tensors = tensors_from(data, local, torch.device(device)); adjacency = torch.from_numpy(data["graph"].astype(np.float32)).to(device); relations = torch.from_numpy(data["relations"].astype(np.float32)).to(device)
    rows = data["rows"]; train, validation = rows.split.eq("train").to_numpy(), rows.split.eq("validation").to_numpy()
    mask = torch.zeros(adjacency.shape[:2], dtype=torch.bool, device=device); mask[data["day"][train], data["stock"][train]] = True; fit_days = torch.nonzero(mask.any(1), as_tuple=False).flatten().cpu().numpy()
    _, global_occurrence, global_cp = global_prediction(data, "validation"); normalizer = score(rows.loc[validation], global_occurrence, global_cp)
    torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"]); model = SnapshotGATv2(len(data["support"])).to(device); initialize_prior(model, data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=GAT["learning_rate"], weight_decay=GAT["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (epoch + 1) / GAT["warmup_epochs"] if epoch < GAT["warmup_epochs"] else GAT["min_lr_ratio"] + (1 - GAT["min_lr_ratio"]) * .5 * (1 + np.cos(np.pi * (epoch - GAT["warmup_epochs"]) / (GAT["epochs"] - GAT["warmup_epochs"]))))
    best, best_state, history = float("inf"), None, []
    for epoch in range(GAT["epochs"]):
        model.train(); order = np.random.default_rng(CONFIG["seed"] + epoch).permutation(fit_days); total = 0.; batches = 0
        for start in range(0, len(order), GAT["batch_days"]):
            batch = order[start:start + GAT["batch_days"]]; optimizer.zero_grad(); output_value = model(tensors["local"][batch], adjacency[batch], relations[batch]); targets = {name: tensors[name][batch] for name in ("y", "joint", "duration", "censored", "intensity", "hit")}; loss = hurdle_loss(output_value, targets, mask[batch]); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step(); total += float(loss.detach()); batches += 1
        scheduler.step(); logits, cp = predict(model, tensors, adjacency, relations); record = score(rows.loc[validation], torch.sigmoid(torch.from_numpy(logits[validation])).numpy(), {key: value[validation] if key != "support" else value for key, value in cp.items()}); value = np.mean([record[key] / normalizer[key] for key in ("brier", "conditional_joint_nll", "censored_duration_nll", "intensity_crps")])
        if value < best: best, best_state, best_epoch = value, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, epoch + 1
        history.append({"epoch": epoch + 1, "train_loss": total / batches, "selection": value, **record})
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "best_epoch": best_epoch, "config": {**CONFIG, **GAT}}, output / "gatv2.pt")
    logits, cp = predict(model, tensors, adjacency, relations)
    occurrence = torch.sigmoid(torch.from_numpy(logits)).numpy()
    records = []
    for split in ("validation", "reused"):
        take = rows.split.eq(split).to_numpy()
        records.append({"model": "Adapted snapshot GATv2", "split": split, "best_epoch": best_epoch,
                        **score(rows.loc[take], occurrence[take], {k: v[take] if k != "support" else v for k, v in cp.items()})})
    np.savez_compressed(output / "predictions.npz", alignment_row_id=rows.alignment_row_id.to_numpy(), occurrence=occurrence, **cp)
    pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    return records
