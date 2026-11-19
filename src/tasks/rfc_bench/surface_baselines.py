"""Reusable estimators for the financial-news surface analysis notebook.

Open ``src/notebooks/analysis/rfc_bench/surface_analysis.ipynb`` for the experiment,
inline tables, data checks, category plots and confusion matrices. ``evaluate``
returns a result dictionary; it never starts an API call or writes artifacts.
Preprocessing is fitted inside training folds; primary metrics pool out-of-fold predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402

PAIRS = paths.DATA / "cmin-pairs" / "pairs.jsonl"
LM_BAND = (0.85, 1.15)


def load(path: Path, limit: int | None = None) -> list[dict]:
    """Accepted records, first occurrence per ``id`` (RFC rows carry no flag)."""
    rows: list[dict] = []
    seen: set = set()
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("accepted", True) or r.get("id") in seen:
            continue
        seen.add(r.get("id"))
        rows.append(r)
    return rows[:limit] if limit else rows


def pair_ratio(r: dict):
    """Record ``len_ratio``, falling back to ``checks.len_ratio`` (CMIN records)."""
    ratio = r.get("len_ratio")
    if ratio is None:
        ratio = (r.get("checks") or {}).get("len_ratio")
    return ratio


STYLE = {
    "len": lambda t: len(t),
    "words": lambda t: len(t.split()),
    "commas": lambda t: t.count(","),
    "pct": lambda t: t.count("%"),
    "digits": lambda t: sum(c.isdigit() for c in t),
    "upper_ratio": lambda t: sum(c.isupper() for c in t) / max(len(t), 1),
    "dollar": lambda t: t.count("$"),
    "sentences": lambda t: t.count(".") + t.count("!") + t.count("?"),
}


def style_matrix(texts: list[str]) -> np.ndarray:
    X = np.vstack([[fn(t) for fn in STYLE.values()] for t in texts]).astype(float)
    return X


def cv_score(texts, y, groups, ratios, n_splits: int, mode: str, cats=None) -> dict:
    """Fit vocabulary, IDF and style scaling inside each training fold only.

    Primary metrics pool out-of-fold predictions, matching the LLM denominator.
    Fold means and their spread remain separately available as diagnostics.
    """
    gkf = GroupKFold(n_splits=n_splits)
    accs, f1s, mccs = [], [], []
    oof = np.zeros(len(y), dtype=int)
    texts = np.asarray(texts)
    fold_records = []
    for tr, te in gkf.split(texts, y, groups):
        lex = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        sty = make_pipeline(FunctionTransformer(style_matrix), StandardScaler(),
                            FunctionTransformer(csr_matrix))
        features = {"style only": sty, "lexical TF-IDF": lex,
                    "lexical + style": FeatureUnion([("lexical", lex), ("style", sty)])}[mode]
        clf = make_pipeline(features, LogisticRegression(max_iter=3000, C=1.0))
        clf.fit(texts[tr], y[tr])
        pred = clf.predict(texts[te])
        oof[te] = pred
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
        mccs.append(matthews_corrcoef(y[te], pred))
        fold_records.append({"train_tickers": sorted(set(groups[tr])),
                             "test_tickers": sorted(set(groups[te])),
                             "test_items": len(te)})
    band = np.isfinite(ratios) & (ratios >= LM_BAND[0]) & (ratios <= LM_BAND[1])
    return {
        "acc": float(accuracy_score(y, oof)), "acc_sd": float(np.std(accs)),
        "macro_f1": float(f1_score(y, oof, average="macro")),
        "mcc": float(matthews_corrcoef(y, oof)),
        "fold_mean_acc": float(np.mean(accs)),
        "fold_mean_macro_f1": float(np.mean(f1s)), "fold_mean_mcc": float(np.mean(mccs)),
        "acc_len_matched": float(accuracy_score(y[band], oof[band])) if band.any() else None,
        "n_len_matched": int(band.sum()),
        "per_category": {c: float(accuracy_score(y[np.asarray(cats) == c],
                                                  oof[np.asarray(cats) == c]))
                         for c in sorted(set(cats))} if cats is not None else {},
        "oof_predictions": oof.tolist(), "folds": fold_records,
    }


def evaluate(pairs_path: Path = PAIRS, limit: int | None = None) -> dict:
    """Evaluate lexical/style controls for all accepted pairs or a fixed prefix."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    pairs = load(pairs_path, limit)
    if not pairs:
        raise ValueError(f"no accepted records in {pairs_path}")
    texts, y, groups, cats = [], [], [], []
    for p in pairs:
        texts += [p["original"], p.get("body") or p["perturbed"]]
        y += [0, 1]
        groups += [p["ticker"], p["ticker"]]
        cats += [p["category"], p["category"]]
    y = np.array(y)
    groups = np.array(groups)

    ratios = np.array([pair_ratio(p) if pair_ratio(p) is not None else np.nan
                       for p in pairs], dtype=float)
    ratios = np.repeat(ratios, 2)
    jac = [p.get("jaccard", (p.get("checks") or {}).get("token_jaccard")) for p in pairs]
    jac = [v for v in jac if isinstance(v, (int, float))]
    finite = ratios[np.isfinite(ratios)]
    n_splits = min(5, len(set(groups)))
    if n_splits < 2:
        raise SystemExit("aborting: need at least 2 tickers for GroupKFold")
    results = {}
    for name in ("style only", "lexical TF-IDF", "lexical + style"):
        r = cv_score(texts, y, groups, ratios, n_splits, name, cats)
        results[name] = r
    per_cat = results["lexical + style"]["per_category"]
    return {
        "pairs_file": str(pairs_path),
        "pairs": len(pairs), "items": len(texts),
        "protocol": "train-fold preprocessing; pooled out-of-fold metrics; ticker GroupKFold",
        "item_keys": [[p["id"], side] for p in pairs for side in ("original", "perturbed")],
        "alignment_jaccard_mean": float(np.mean(jac)) if jac else None,
        "len_ratio_mean": float(finite.mean()) if finite.size else None,
        "len_band": list(LM_BAND),
        "results": results,
        "per_category": per_cat,
    }
