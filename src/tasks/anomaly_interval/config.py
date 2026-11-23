"""Typed access to config.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]          # CS277_proj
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
