"""Fixed settings and local artifact locations for the active experiment."""
from src.utils.paths import REPO

OUT = REPO / "output/graph_experiment/event_graph/alignment/financial_features/owner_verified_v2/forest"
SEMANTIC = REPO / "output/graph_experiment/final/semantic"
SENTIVENT = REPO / "data/external/sentivent"
CONFIG = {"seed": 277, "trees": 100, "leaf": 50, "threads": 4,
          "duration_em_steps": 3, "intensity_bins": 20, "event_pcs": 32}
GAT = {"epochs": 40, "batch_days": 16, "hidden": 16, "heads": 1,
       "learning_rate": .001, "weight_decay": .01, "warmup_epochs": 3, "min_lr_ratio": .05}
