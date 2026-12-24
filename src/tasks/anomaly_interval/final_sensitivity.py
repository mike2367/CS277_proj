"""Label sensitivity on common test anchors, with no test-dependent refitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score

from .final_panel import PRICES, SPLITS
from .labels import run_lengths
from .run_stage1_validation import build_huber_panels


def paths(sar, horizon):
    """Absolute cumulative standardized residuals, indexed by anchor, ticker and offset."""
    windows = np.lib.stride_tricks.sliding_window_view(sar, horizon, axis=0)
    return np.abs(windows.cumsum(axis=2)) / np.sqrt(np.arange(1, horizon + 1))


def detect(z, high, low, persistence):
    """Whether any contiguous low-threshold run is long enough and reaches the high mark."""
    length = np.zeros(z.shape[:-1], dtype=int)
    peak = np.zeros_like(length, dtype=bool)
    hits = peak.copy()
    for day in range(z.shape[-1]):
        above = z[..., day] >= low
        length = (length + 1) * above
        peak = (peak | (z[..., day] >= high)) & above
        hits |= peak & (length >= persistence)
    return hits


def sensitivity(out: Path):
    with np.load(out / "panel.npz") as data:
        cal, names = pd.DatetimeIndex(data["dates"]), data["tickers"].tolist()
        sar, material, original = data["sar"], data["ev_8k_mat"], data["delta"]
    first = cal.searchsorted(SPLITS[0][0])
    end = cal.searchsorted(SPLITS[0][1], side="right")
    # A common set includes only anchors with 20 complete future sessions.
    test = np.arange(cal.searchsorted(SPLITS[2][0]), len(cal) - 20 + 1)
    quiet = pd.DataFrame(material).rolling(7, center=True, min_periods=1).max().to_numpy() == 0
    results, labels = [], {}
    for est in (120, 60, 180):
        if est == 120:
            residual = sar
        else:
            alt, _, _ = build_huber_panels(PRICES, est=est, universe=names)
            residual = alt.to_numpy()
        if not np.isfinite(residual[first:]).all():
            raise ValueError("A sensitivity run has invalid outcomes")
        for horizon in (5, 10, 20):
            z = paths(residual, horizon)
            train = np.arange(first, end - horizon + 1)
            for alpha in (.05, .01):
                cuts = []
                for i in range(len(names)):
                    sample = z[train[quiet[train, i]], i]
                    if len(sample) < 200:
                        raise ValueError("Too few placebo dates")
                    high = np.quantile(sample.max(axis=1), 1 - alpha)
                    low = min(high, np.quantile(sample, .85))
                    rl = run_lengths(sample, high)
                    ell = next((k for k in range(2, horizon+1)
                                if np.mean((rl >= k).sum(axis=1)) <= .05), horizon)
                    cuts.append((high, low, ell))
                hit = detect(z[test], *np.asarray(cuts).T)
                if (est, horizon, alpha) == (120, 10, .05):
                    np.testing.assert_array_equal(hit, original[test])
                changed = hit != original[test]
                union = (hit | original[test]).sum()
                key = f"e{est}_h{horizon}_a{int(alpha*100)}"
                labels[key] = hit.ravel()
                results.append(dict(key=key, est=est, horizon=horizon, alpha=alpha,
                                    n=hit.size, rate=hit.mean(), flip=changed.mean(),
                                    jaccard=(hit & original[test]).sum()/union))
                print(key, "prevalence", hit.mean(), "changed", changed.mean(), flush=True)
    np.savez_compressed(out / "sensitivity_labels.npz", **labels)
    pd.DataFrame(results).to_csv(out / "sensitivity.csv", index=False)


def rank_stability(out):
    """Evaluate the same frozen scores against each alternative target definition."""
    summary = pd.read_csv(out / "sensitivity.csv")
    arms = ["price", "local", "market", "industry", "static", "rewired", "lag", "net", "hybrid"]
    with np.load(out / "sensitivity_labels.npz") as labels:
        for name in arms:
            with np.load(out / f"test_{name}.npz") as pred:
                scores = pred["p"]
            summary[name] = [average_precision_score(labels[key], scores[:len(labels[key])])
                             for key in summary.key]
    ranks = summary[arms].rank(axis=1)
    reference = ranks.loc[summary.key == "e120_h10_a5"].iloc[0]
    summary["rank_tau"] = [kendalltau(reference, row).statistic for _, row in ranks.iterrows()]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    sensitivity(parser.parse_args().out)
