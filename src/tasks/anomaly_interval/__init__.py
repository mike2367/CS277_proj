"""Anomaly-interval task (CausalStock-AI / Event-Driven AIVP).

Phase 0 scope: configuration + data access over the precomputed artifacts
in data/precomputed. Label construction (Phase 2) and models (Phase 4)
plug into this module later; the demo/ scripts are the reference impl.
"""
from . import config, data_io

__all__ = ["config", "data_io"]
