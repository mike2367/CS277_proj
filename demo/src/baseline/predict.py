"""D2: event-type conditional empirical prediction (placeholder for the
4-head model). For each event type, learn from detected intervals:
  P(delta=1), interval length distribution, median v_peak, P(R=+).
Chronological split: fit on 2018-2019, evaluate on 2020-2021.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")

lab = pd.read_parquet(os.path.join(DATA, "labels.parquet"))
lab["year"] = pd.to_datetime(lab["anchor_date"]).dt.year
train, test = lab[lab.year <= 2019], lab[lab.year >= 2020]

det = train[train.delta == 1].copy()
det["length"] = det.T_off - det.T_on + 1
det["pos"] = (det.R > 0).astype(float)
g = det.groupby("event_type")
prof = pd.DataFrame({
    "n_train": train.groupby("event_type").size(),
    "P_detect": train.groupby("event_type")["delta"].mean(),
    "len_med": g["length"].median(),
    "len_q25": g["length"].quantile(.25),
    "len_q75": g["length"].quantile(.75),
    "v_peak_med": g["v_peak"].median(),
    "P_pos": g["pos"].mean(),
}).fillna(0).round(3)

# evaluate on test detected subset: does type condition anything real?
t_det = test[test.delta == 1].merge(prof, on="event_type", how="left")
global_len_med = det["length"].median()
type_mae = (t_det.T_off - t_det.T_on + 1 - t_det.len_med).abs().mean()
base_mae = (t_det.T_off - t_det.T_on + 1 - global_len_med).abs().mean()

prof.to_csv(os.path.join(DATA, "type_profiles.csv"))
print(prof.sort_values("P_detect", ascending=False).to_string())
print(f"\ntest detected: {len(t_det)}")
print(f"length MAE — type-conditional: {type_mae:.2f} days | global-median baseline: {base_mae:.2f} days")
print(f"improvement: {100*(1-type_mae/base_mae):.1f}%")
