"""Task 1 probe on reconstructed pairs.

Each pair contributes two Task 1 items: the original paragraph (label 0) and
the released rewrite (label 1). Models are compared with GroupKFold on ticker so
paragraphs from one stock never straddle the split.

Length and surface style are evaluated separately because the reconstructed
originals are matched spans, not the benchmark's own originals; a classifier
that wins on length alone would be measuring my alignment, not the task. Every
model therefore reports all-item accuracy and accuracy on the length-matched
band (pair length ratio 0.85-1.15).

By default the probe reads the CMIN pair file and keeps only ``accepted``
records, de-duplicated by ``id``. ``--pairs data/rfc-bench/pairs.jsonl`` keeps
the 87-pair continuity set. Writes to ``output/rfc_bench/probe-<stamp>/`` only.

Usage:
  python src/tasks/rfc_bench/task1_probe.py
  python src/tasks/rfc_bench/task1_probe.py --pairs data/rfc-bench/pairs.jsonl
  python src/tasks/rfc_bench/task1_probe.py --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupKFold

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


def style_matrix(texts: list[str]) -> csr_matrix:
    X = np.vstack([[fn(t) for fn in STYLE.values()] for t in texts]).astype(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return csr_matrix((X - mu) / sd)


def cv_score(X, y, groups, ratios, n_splits: int) -> dict:
    gkf = GroupKFold(n_splits=n_splits)
    accs, f1s, mccs = [], [], []
    oof = np.zeros(len(y), dtype=int)
    for tr, te in gkf.split(X, y, groups):
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        oof[te] = pred
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
        mccs.append(matthews_corrcoef(y[te], pred))
    band = np.isfinite(ratios) & (ratios >= LM_BAND[0]) & (ratios <= LM_BAND[1])
    return {
        "acc": float(np.mean(accs)), "acc_sd": float(np.std(accs)),
        "macro_f1": float(np.mean(f1s)), "mcc": float(np.mean(mccs)),
        "acc_len_matched": float(accuracy_score(y[band], oof[band])) if band.any() else None,
        "n_len_matched": int(band.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=PAIRS,
                    help="pair file; default is the CMIN set, pass "
                         "data/rfc-bench/pairs.jsonl for the 87-pair continuity set")
    ap.add_argument("--limit", type=int, default=None, help="records to keep after filtering")
    args = ap.parse_args()

    if not args.pairs.exists():
        raise SystemExit(f"pairs file not found: {args.pairs} "
                         f"(RFC continuity set: data/rfc-bench/pairs.jsonl)")
    pairs = load(args.pairs, args.limit)
    if not pairs:
        raise SystemExit(f"no accepted records in {args.pairs}")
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
    jac = [p["jaccard"] for p in pairs if isinstance(p.get("jaccard"), (int, float))]
    finite = ratios[np.isfinite(ratios)]
    n_splits = min(5, len(set(groups)))
    if n_splits < 2:
        raise SystemExit("aborting: need at least 2 tickers for GroupKFold")
    print(f"pairs={len(pairs)} items={len(texts)} tickers={len(set(groups))} folds={n_splits}")
    jac_txt = (f"jaccard mean={np.mean(jac):.3f} (min {np.min(jac):.2f})" if jac
               else "jaccard not recorded")
    ratio_txt = (f"len_ratio mean={finite.mean():.3f} sd={finite.std():.3f}" if finite.size
                 else "len_ratio not recorded")
    print(f"alignment: {jac_txt}  {ratio_txt}")
    print(f"class balance: {np.bincount(y).tolist()}")

    lex = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_lex = lex.fit_transform(texts)
    sty = style_matrix(texts)
    name_stack = [("style only", sty), ("lexical TF-IDF", X_lex),
                  ("lexical + style", hstack([X_lex, sty]).tocsr())]

    results = {}
    for name, X in name_stack:
        r = cv_score(X, y, groups, ratios, n_splits)
        results[name] = r
        lm = ("n/a" if r["acc_len_matched"] is None
              else f"{r['acc_len_matched']:.4f} (n={r['n_len_matched']})")
        print(f"{name:<18} acc={r['acc']:.4f} (sd {r['acc_sd']:.3f}) "
              f"len-matched={lm} macroF1={r['macro_f1']:.4f} MCC={r['mcc']:.4f}")

    # category-wise accuracy for the combined model, split by fold is skipped here:
    # recompute with a single grouped holdout for interpretability
    gkf = GroupKFold(n_splits=n_splits)
    per_cat = {}
    for tr, te in gkf.split(hstack([X_lex, sty]), y, groups):
        X = hstack([X_lex, sty]).tocsr()
        clf = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        for c, yi, pi in zip(np.array(cats)[te], y[te], pred):
            per_cat.setdefault(c, []).append(int(yi == pi))
    print("\nper-category Task 1 accuracy (combined model):")
    for c in sorted(per_cat):
        v = per_cat[c]
        print(f"  {c:<10} n={len(v):<4} acc={sum(v)/len(v):.3f}")

    stamp = datetime.now(timezone.utc).strftime("%y%m%d-%H%M%S")
    out = paths.RUNS / f"probe-{stamp}" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "pairs_file": str(args.pairs),
        "pairs": len(pairs), "items": len(texts),
        "alignment_jaccard_mean": float(np.mean(jac)) if jac else None,
        "len_ratio_mean": float(finite.mean()) if finite.size else None,
        "len_band": list(LM_BAND),
        "results": results,
        "per_category": {c: sum(v) / len(v) for c, v in per_cat.items()},
    }, indent=2), "utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
