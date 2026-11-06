"""Path and credential resolution shared by the CS277 task code.

Code lives in CS277_proj. Three artefact roots exist:

  * ``RUNS``    - dated retained detection result (gitignored)
  * ``DIAGNOSIS`` - dated retained comparative-diagnosis result (gitignored)
  * ``RESULTS`` - presentation results for a course task, outside this repository

Override either with ``CS277_RUNS`` / ``CS277_RESULTS``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # CS277_proj
DATA = REPO / "data"
RFC_DATA = DATA / "rfc-bench"                       # release CSVs, html cache, pairs
RUNS = Path(os.environ.get("CS277_RUNS", REPO / "output" / "detection" / "261106-calibrated-semantic-detection"))
DIAGNOSIS = REPO / "output" / "diagnosis" / "261106-comparative-diagnosis"
RESULTS = Path(
    os.environ.get("CS277_RESULTS", REPO.parent / "pre-26-11-10" / "member3")
)


def load_env(path: Path | None = None) -> dict[str, str]:
    """Load KEY=VALUE pairs from the repository .env without overriding the shell."""
    env_path = path or (REPO / ".env")
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text("utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded
