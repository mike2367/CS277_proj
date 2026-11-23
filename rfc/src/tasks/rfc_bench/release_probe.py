"""Probe: what signal the released RFC-BENCH rewrites carry on their own.

The public release (CarolynJiang/RFC-Bench-Dataset, 1,000 instances) contains only
perturbed paragraphs plus ticker/date/url. It has no originals, so Task 1
(original vs perturbed) cannot be reconstructed and the paper's LLM baselines
cannot be reproduced. What can be measured is whether the rewrite text alone
predicts its manipulation category, which bounds generator/style leakage.

Two feature blocks are compared:
  lexical  - TF-IDF word 1-2 grams
  style    - length, punctuation, digits, case, sentence shape

Both are evaluated with GroupKFold on ticker, so paragraphs from the same stock
never straddle the split.
"""

from __future__ import annotations

import csv
import io
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402

BASE = "https://huggingface.co/datasets/CarolynJiang/RFC-Bench-Dataset/resolve/main/gold-label-set"
CATEGORIES = ["flipping", "numerical", "sentiment", "causal"]
OUT = paths.RFC_DATA / "release"
OUT.mkdir(parents=True, exist_ok=True)


def download() -> list[dict]:
    rows: list[dict] = []
    for cat in CATEGORIES:
        path = OUT / f"{cat}.csv"
        if not path.exists():
            url = f"{BASE}/{cat}_gold_label-1.csv"
            with urllib.request.urlopen(url, timeout=120) as resp:
                path.write_bytes(resp.read())
        text = path.read_bytes().decode("utf-8", errors="replace")
        for rec in csv.DictReader(io.StringIO(text)):
            body = (rec.get("Perturbed") or "").strip()
            if body:
                rows.append({"category": cat, "ticker": rec.get("Ticker", "?"), "text": body})
    return rows


STYLE_PATTERNS = {
    "len": lambda t: len(t),
    "words": lambda t: len(t.split()),
    "sentences": lambda t: t.count(".") + t.count("!") + t.count("?"),
    "commas": lambda t: t.count(","),
    "pct": lambda t: t.count("%"),
    "digits": lambda t: sum(c.isdigit() for c in t),
    "upper": lambda t: sum(c.isupper() for c in t),
    "quotes": lambda t: t.count('"') + t.count("'"),
    "parens": lambda t: t.count("("),
    "dashes": lambda t: t.count("-"),
    "ellipsis": lambda t: t.count("…"),
    "digits_per_word": lambda t: sum(c.isdigit() for c in t) / max(len(t.split()), 1),
    "upper_ratio": lambda t: sum(c.isupper() for c in t) / max(len(t), 1),
}


def style_matrix(texts: list[str]) -> np.ndarray:
    cols = []
    for name, fn in STYLE_PATTERNS.items():
        cols.append(np.array([fn(t) for t in texts], dtype=float))
    X = np.vstack(cols).T
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def evaluate(name: str, X, y, groups) -> dict:
    gkf = GroupKFold(n_splits=5)
    accs, f1s = [], []
    for tr, te in gkf.split(X, y, groups):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
    return {
        "features": name,
        "acc_mean": float(np.mean(accs)),
        "acc_sd": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "folds": [round(a, 4) for a in accs],
    }


def main() -> None:
    rows = download()
    texts = [r["text"] for r in rows]
    cats = [r["category"] for r in rows]
    y = np.array(cats)
    groups = np.array([r["ticker"] for r in rows])

    order = [c for c in CATEGORIES]
    counts = {c: int((y == c).sum()) for c in order}
    majority = max(counts.values()) / len(y)

    print(f"instances={len(rows)}  tickers={len(set(groups))}")
    print("category counts:", counts)
    print(f"majority-class baseline acc={majority:.4f}")

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    X_lex = tfidf.fit_transform(texts)
    print(f"lexical features={X_lex.shape[1]}")

    results = [
        evaluate("lexical TF-IDF 1-2gram", X_lex, y, groups),
        evaluate("style only", style_matrix(texts), y, groups),
    ]
    for r in results:
        print(
            f"{r['features']:<24} acc={r['acc_mean']:.4f} (sd {r['acc_sd']:.3f}) "
            f"macroF1={r['macro_f1_mean']:.4f} folds={r['folds']}"
        )


if __name__ == "__main__":
    main()
