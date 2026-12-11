"""Fixed settings, local artifact locations, and typed access to config.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.utils.paths import REPO

# Active graph-experiment settings (from main)
OUT = REPO / "output/graph_experiment/event_graph/alignment/financial_features/owner_verified_v2/forest"
SEMANTIC = REPO / "output/graph_experiment/final/semantic"
SENTIVENT = REPO / "data/external/sentivent"
CONFIG = {"seed": 277, "trees": 100, "leaf": 50, "threads": 4,
          "duration_em_steps": 3, "intensity_bins": 20, "event_pcs": 32}
GAT = {"epochs": 40, "batch_days": 16, "hidden": 16, "heads": 1,
       "learning_rate": .001, "weight_decay": .01, "warmup_epochs": 3, "min_lr_ratio": .05}

# Phase 0-2 YAML configuration loader (from caoyr)
DEFAULT = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class LabelCfg:
    alpha_main: float
    alpha_robust: float
    horizon_H: int
    event_gap_L: int
    est_window: int
    est_gap: int
    placebo_M: int
    placebo_min_valid: int
    max_expected_false_intervals: float
    persistence_min: int


@dataclass(frozen=True)
class Cfg:
    seed: int
    label: LabelCfg
    bh_q: float
    train_end: str
    valid_end: str
    cmin: Path
    precomputed: Path
    sector_map: Path


def load(path: str | os.PathLike | None = None) -> Cfg:
    import yaml

    with open(path or DEFAULT, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    lab = raw["label"]
    return Cfg(
        seed=int(raw["seed"]),
        label=LabelCfg(**{k: (float(v) if isinstance(v, float) else v) for k, v in lab.items()}),
        bh_q=float(raw["set"]["bh_q"]),
        train_end=raw["split"]["train_end"],
        valid_end=raw["split"]["valid_end"],
        cmin=REPO / raw["paths"]["cmin"],
        precomputed=REPO / raw["paths"]["precomputed"],
        sector_map=REPO / raw["paths"]["sector_map"],
    )
