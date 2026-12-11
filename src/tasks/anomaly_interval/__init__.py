"""Anomaly-interval task (CausalStock-AI / Event-Driven AIVP) and archival forecasting.

Combines:
- Phase 0-2 configuration, data access, event extraction/anchoring, estimation,
  and placebo-calibrated labeling over precomputed artifacts (`config`, `data_io`,
  `anchor`, `dedup`, `estimation`, `extract`, `labels`, `news_io`, `quality`).
- Reproducible archival anomaly-interval forecasting subpackages (`baseline`,
  `events`, `graph`, `labels.evaluation`, `labels.intervals`).
"""
from . import config, data_io

__all__ = ["config", "data_io"]
