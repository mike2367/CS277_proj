"""Reproduce the LagHurdle benchmark. Run from the repository root with python -m."""
from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

from src.utils.paths import REPO
from .final_panel import input_hashes, prepare, save_panel, splits, features
from .models import (classical_econometric_scores, fit_predict_lag_hurdle,
                     fit_predict_multinomial, temperature_calibrate)
from .run_stage23_benchmark import fit_predict_4head

SEEDS = (277, 278, 279)
LOCAL = ["X_price", "X_8k"]
MARKET = LOCAL + ["G_global"]
INDUSTRY = MARKET + ["industry"]
FULL = INDUSTRY + ["ours"]


def mixture(parts):
    """Equal weights on predictive distributions. Conditional heads are weighted by hit mass."""
    p = np.mean([item["p"] for item in parts], axis=0)
    if not all(np.array_equal(item["support"], parts[0]["support"]) for item in parts):
        raise ValueError("Cannot mix different intensity grids")
    result = {"p": p, "support": parts[0]["support"]}
    for key in ("joint", "duration", "intensity"):
        mass = np.mean([item["p"][:, None] * item[key] for item in parts], axis=0)
        result[key] = mass / mass.sum(axis=1, keepdims=True)
    return result


def calibrate(pair, validation):
    pv, pt, temperature = temperature_calibrate(pair[0]["p"], validation.delta.to_numpy(), pair[1]["p"])
    return [{**part, "raw": part["p"], "p": prob, "temperature": temperature}
            for part, prob in zip(pair, (pv, pt))]


def fit_models(panel, frames, out):
    tr, va, te = frames
    models = {}
    def save(name, pair):
        print("Saved", name, flush=True)
        models[name] = pair
        for split, pred in zip(("val", "test"), pair):
            np.savez_compressed(out / f"{split}_{name}.npz", **pred)

    def args(blocks):
        return [item for frame in frames for item in (features(panel, frame, blocks), frame)]

    def pack(predictions):
        # Recompute the marginal CIF from the calibrated risk and the conditional joint head.
        return [{"p": p.astype(float), **{k: v for k, v in (heads or {}).items() if k != "cif"}}
                for p, heads in predictions]

    scores = classical_econometric_scores(panel["ret"].fillna(0).to_numpy(),
                                          panel["sar"].fillna(0).to_numpy())
    for name, values in scores.items():
        key = {"ewma_garch": "ewma", "lee_mykland": "jump"}.get(name, name)
        save(key, [{"p": values[df.t_idx.to_numpy(), df.s_idx.to_numpy()]} for df in (va, te)])
    save("prior", pack(fit_predict_4head(*args(LOCAL), model_type="prior")))
    save("isolation", pack(fit_predict_4head(*args(["X_price"]), model_type="iforest")))
    save("logit", calibrate(pack(fit_predict_multinomial(*args(LOCAL))), va))
    for name, blocks in [("price", ["X_price"]), ("filing", ["X_8k"]), ("local", LOCAL),
                         ("market", MARKET), ("industry", INDUSTRY), ("static", INDUSTRY + ["static"]),
                         ("rewired", INDUSTRY + ["rewired"]), ("lag", FULL)]:
        save(name, calibrate(pack(fit_predict_4head(*args(blocks))), va))

    for name, blocks in (("net_local", LOCAL), ("net", FULL)):
        arrays = args(blocks)
        draws = []
        for seed in SEEDS:
            raw = pack(fit_predict_lag_hurdle(*arrays, scale_dims=[24] + [10] * (len(blocks)-2),
                                              seed=seed, calibrate=False))
            draws.append(raw)
            print(name, seed, "complete", flush=True)
        blended = [mixture(part) for part in zip(*draws)]
        for i in range(2):
            blended[i]["seed_scores"] = np.stack([draw[i]["p"] for draw in draws])
            blended[i]["gates"] = np.mean([draw[i]["gates"] for draw in draws], axis=0)
        save(name, calibrate(blended, va))
    hybrid = [mixture(parts) for parts in zip(models["net"], models["lag"])]
    save("hybrid", calibrate(hybrid, va))
    return list(models)


def fit_news(panel, out):
    periods = [("2021-01-01", "2022-06-30"), ("2022-07-01", "2022-09-30"),
               ("2022-10-01", panel["news_end"])]
    frames = splits(panel, periods)
    te = frames[-1]
    saved = te[["date", "ticker", "delta", "R", "has_news"]].copy()
    for name, blocks in [("local", LOCAL), ("news", LOCAL + ["X_news"])]:
        args = [item for df in frames for item in (features(panel, df, blocks), df)]
        _, (p, pred) = fit_predict_4head(*args)
        saved[name] = p
        saved[name + "_dir"] = pred["joint"][:, 1::2].sum(axis=1)
    saved.to_csv(out / "news.csv", index=False)
    return [len(df) for df in frames]


def fit(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    metadata = dict(inputs=input_hashes(), python=platform.python_version(), numpy=np.__version__,
                    pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                    torch=torch.__version__, seeds=SEEDS)
    with threadpool_limits(limits=1):
        panel = prepare()
        frames = splits(panel)
        save_panel(panel, out)
        for split, df in zip(("train", "val", "test"), frames):
            print(split, len(df), "rows,", df.delta.sum(), "positives", flush=True)
            df.to_csv(out / f"{split}.csv", index=False)
        metadata.update(tickers=panel["tickers"], excluded=panel["excluded"], filings=len(panel["sec"]),
                        news_count=panel["news_count"], news_start=str(panel["news_start"].date()),
                        news_end=str(panel["news_end"].date()))
        (out / "panel.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        metadata["models"] = fit_models(panel, frames, out)
        metadata["news_rows"] = fit_news(panel, out)
    (out / "fit.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=REPO / "output" / ("laghurdle_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    print("Output:", args.out, flush=True)
    fit(args.out)
    if not args.fit_only:
        from .final_evaluation import evaluate
        evaluate(args.out)


if __name__ == "__main__":
    main()
