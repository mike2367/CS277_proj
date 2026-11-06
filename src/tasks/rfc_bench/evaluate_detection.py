"""Task 1 (reference-free detection) runner over reconstructed pairs.

Each pair yields two items: the original paragraph (label 0) and the released
rewrite (label 1). By default the CMIN pair file is used and only ``accepted``
records are kept, de-duplicated by ``id``. Prints the metric summary and discards temporary per-item output by default.
Use ``--output-dir`` only for a result explicitly selected for delivery, under
``output/detection/YYMMDD-descriptive-method/``.

Summary keys: ``acc``, ``macro_f1``, ``mcc``, ``invalid``, ``n_valid`` over all
items, plus ``per_category_acc``, plus ``len_matched`` - the decision metric in
the spec: ``{"n", "acc", "macro_f1", "mcc", "invalid"}`` computed over the items
whose pair ``len_ratio`` lies in [0.85, 1.15]. ``n`` counts the items in that
band and ``invalid`` those among them that failed to parse; every ``len_matched``
field is null (reported N/A) when no pair carries ``len_ratio``.

E6 ``contrastive`` is a two-call protocol kept next to the single-call path:
call 1 rewrites the paragraph as a faithful account, call 2 asks which of the
evaluated paragraph (A) and the reconstruction (B) is the manipulated one.
A -> label 1, B -> label 0. Any failed call or unparseable verdict is invalid.

Usage:
  python -m src.tasks.rfc_bench.evaluate_detection --variant semantic_consistency --threshold 0.20 --dry-run
  python -m src.tasks.rfc_bench.evaluate_detection --variant zero_shot --limit 4 --dry-run
  python -m src.tasks.rfc_bench.evaluate_detection --variant zero_shot --tag e1
  python -m src.tasks.rfc_bench.evaluate_detection --variant verify_thinking --tag e5
  python -m src.tasks.rfc_bench.evaluate_detection --variant zero_shot --control unpaired
  python -m src.tasks.rfc_bench.evaluate_detection --pairs data/rfc-bench/pairs.jsonl
  python -m src.tasks.rfc_bench.evaluate_detection --score-only output/detection/261106-calibrated-semantic-detection/predictions.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tempfile import TemporaryDirectory
from shutil import copyfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.tasks.rfc_bench import llm_client, prompts  # noqa: E402
from src.utils import paths  # noqa: E402

POSITIVE = re.compile(r"\b(FALSE|REJECT|SUSPECT|MANIPULATED)\b", re.I)
NEGATIVE = re.compile(r"\b(TRUE|ACCEPT|FAITHFUL)\b", re.I)
CONTRASTIVE_TAG = re.compile(r"\b(?:ANSWER|CHOICE|CHOOSE|VERDICT)\s*[:.\-]?\s*([AB])\b", re.I)
CONTRASTIVE_MANIP = re.compile(
    r"\b([AB])\b\s*(?:is|seems|appears)(?:\s+to\s+be)?\s+(?:the\s+)?"
    r"(?:manipulated|altered|inconsistent|suspect|fabricated)\b"
    r"|\b(?:manipulated|altered|inconsistent|suspect|fabricated)\b"
    r"\s*(?:one|paragraph|version|option)?\s*(?:is|:)?\s*([AB])\b",
    re.I)
CONTRASTIVE_PICK = re.compile(r"\b(?:paragraph|option|choice|version)\s+([AB])\b", re.I)
CONTRASTIVE_AB = re.compile(r"\b([AB])\b")
# E6b equivalence verdict: no manipulation present.
EQUIVALENT = re.compile(r"\b(EQUIVALENT|EQUAL|IDENTICAL|SAME|BOTH\s+FAITHFUL|NO\s+MANIPULATION)\b", re.I)
LM_BAND = (0.85, 1.15)


def parse_label(text: str) -> int | None:
    """1 = manipulated, 0 = faithful, None = invalid output.

    The verbose variants lead with the verdict ("**FALSE — manipulated.**") or end
    with it ("VERDICT: TRUE"), so both positions are checked; the earliest verdict
    token wins when a paragraph mentions both.
    """
    verdict = re.search(r"VERDICT:\s*(TRUE|FALSE|ACCEPT|REJECT|SUSPECT)", text, re.I)
    if verdict:
        return 0 if verdict.group(1).upper() in ("TRUE", "ACCEPT") else 1
    hits: list[tuple[int, int]] = []
    for rx, lab in ((POSITIVE, 1), (NEGATIVE, 0)):
        hits.extend((m.start(), lab) for m in rx.finditer(text))
    if not hits:
        return None
    return min(hits)[1]


def parse_contrastive(text: str) -> int | None:
    """E6 verdict: A = the evaluated paragraph is manipulated (1), B = it is faithful (0).

    Explicit tokens win ("ANSWER: A", "A is manipulated", "paragraph B"), then a
    bare A/B reply, then the sole A/B letter in the text. A reply that mentions
    both letters without an explicit choice is ambiguous and therefore invalid
    rather than guessed.
    """
    tagged = CONTRASTIVE_TAG.search(text)
    if tagged:
        return 1 if tagged.group(1).upper() == "A" else 0
    manip = CONTRASTIVE_MANIP.search(text)
    if manip:
        letter = (manip.group(1) or manip.group(2)).upper()
        return 1 if letter == "A" else 0
    pick = CONTRASTIVE_PICK.search(text)
    if pick:
        return 1 if pick.group(1).upper() == "A" else 0
    hits = CONTRASTIVE_AB.findall(text)
    if not hits:
        return None
    if len({h.upper() for h in hits}) > 1:
        return None
    return 1 if hits[0].upper() == "A" else 0


def parse_equiv(text: str) -> int | None:
    """E6b verdict: A manipulated -> 1, B manipulated -> 0, EQUIVALENT (both faithful) -> 0.

    Accept the requested token or an explicit final verdict. Incidental words
    such as "same" or "not equivalent" in an explanation are not verdicts.
    """
    cleaned = text.strip().replace('**', '').replace('`', '')
    tagged = re.findall(r"\b(?:ANSWER|CHOICE|VERDICT)\s*:\s*(EQUIVALENT|[AB])\b",
                        cleaned, re.I)
    bare = re.fullmatch(r"(EQUIVALENT|[AB])[.!]?", cleaned, re.I)
    token = tagged[-1].upper() if tagged else (bare.group(1).upper() if bare else None)
    return (1 if token == "A" else 0) if token else None


def development_ticker(ticker: str) -> bool:
    """Frozen ticker split: SHA-256 modulo five equals zero is development."""
    return int(hashlib.sha256(ticker.encode()).hexdigest(), 16) % 5 == 0


def parse_semantic_score(text: str) -> float | None:
    """Require the declared final score; do not interpret numbers in evidence."""
    match = re.search(r"\bSCORE:\s*(100|[0-9]{1,2})\s*[.]?\s*$", text.strip(), re.I)
    return int(match.group(1)) / 100 if match else None


def calibrate_threshold(items: list[dict], probabilities: list[float | None]) -> float:
    """Fit one operating point on development tickers only, with a fixed grid."""
    if not items or any(not development_ticker(it['ticker']) for it in items):
        raise ValueError('calibration accepts development tickers only')
    valid = [(it['label'], p) for it, p in zip(items, probabilities) if p is not None]
    if len(valid) != len(items):
        raise ValueError('finish all development predictions before calibration')
    thresholds = [n / 100 for n in range(5, 100, 5)]
    return float(max(thresholds, key=lambda t: (
        sum(int(p >= t) == y for y, p in valid), -abs(t - .5), t)))


def read_pairs(pairs_path: Path) -> list[dict]:
    """Accepted records only, first occurrence per ``id`` (RFC rows have no flag)."""
    rows: list[dict] = []
    seen: set = set()
    for line in pairs_path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("accepted", True):
            continue
        rid = r.get("id")
        if rid in seen:
            continue
        seen.add(rid)
        rows.append(r)
    return rows


def pair_ratio(r: dict):
    """Record ``len_ratio``, falling back to ``checks.len_ratio`` (CMIN records)."""
    ratio = r.get("len_ratio")
    if ratio is None:
        ratio = (r.get("checks") or {}).get("len_ratio")
    return ratio


def load_items(pairs_path: Path, limit: int | None, control: str = "paired") -> list[dict]:
    rows = read_pairs(pairs_path)
    if limit:
        rows = rows[:limit]
    if control == "unpaired" and len(rows) < 2:
        raise SystemExit("aborting: unpaired control needs at least 2 records")
    items = []
    n = len(rows)
    for i, r in enumerate(rows):
        if control == "unpaired":
            # Rewrite i against the original of record (i + n//2) % n. Both items
            # carry the realised length ratio of that presented couple, because
            # the record's own ratio no longer describes the pair a model sees.
            other = rows[(i + n // 2) % n]
            ratio = round(len(r.get("body") or r["perturbed"]) / max(len(other["original"]), 1), 3)
            items.append({"pair_id": other["id"], "counterpart": r["id"],
                          "category": other["category"], "ticker": other["ticker"],
                          "text": other["original"], "label": 0, "side": "original",
                          "len_ratio": ratio, "control": control})
            items.append({"pair_id": r["id"], "counterpart": other["id"],
                          "category": r["category"], "ticker": r["ticker"],
                          "text": r.get("body") or r["perturbed"], "label": 1,
                          "side": "perturbed", "len_ratio": ratio, "control": control})
            continue
        items.append({"pair_id": r["id"], "category": r["category"], "ticker": r["ticker"],
                      "text": r["original"], "label": 0, "side": "original",
                      "len_ratio": pair_ratio(r), "control": control})
        items.append({"pair_id": r["id"], "category": r["category"], "ticker": r["ticker"],
                      "text": r.get("body") or r["perturbed"], "label": 1,
                      "side": "perturbed", "len_ratio": pair_ratio(r), "control": control})
    return items


def score(items: list[dict], preds: list[int | None], _with_len_matched: bool = True) -> dict:
    mask = [p is not None for p in preds]
    y = np.array([it["label"] for it, m in zip(items, mask) if m])
    p = np.array([pr for pr, m in zip(preds, mask) if m])
    invalid = int(len(preds) - mask.count(True))
    if len(y) == 0:
        out = {"acc": None, "macro_f1": None, "mcc": None, "invalid": invalid, "n_valid": 0}
        if _with_len_matched:
            out["len_matched"] = len_matched(items, preds)
        return out
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    f1s = []
    for cls in (0, 1):
        tpc = int(((p == cls) & (y == cls)).sum())
        ppc = int((p == cls).sum()); act = int((y == cls).sum())
        prec = tpc / ppc if ppc else 0.0
        rec = tpc / act if act else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    out = {
        "acc": round(float((tp + tn) / len(y)), 4),
        "macro_f1": round(float(sum(f1s) / 2), 4),
        "mcc": round(float((tp * tn - fp * fn) / denom), 4) if denom else 0.0,
        "invalid": invalid,
        "n_valid": int(len(y)),
    }
    if _with_len_matched:
        out["len_matched"] = len_matched(items, preds)
    return out


def len_matched(items: list[dict], preds: list[int | None]) -> dict:
    """Decision metric: metrics on items whose pair length ratio is in LM_BAND.

    ``n`` counts items in the band, ``invalid`` those among them that failed to
    parse; equal-length subclass metrics are computed over the parsable items.
    Every field is None (N/A) when no pair carries a usable ``len_ratio``.
    """
    idx = [i for i, it in enumerate(items)
           if isinstance(it.get("len_ratio"), (int, float))
           and LM_BAND[0] <= it["len_ratio"] <= LM_BAND[1]]
    if not idx:
        return {"n": 0, "acc": None, "macro_f1": None, "mcc": None, "invalid": None}
    sub = score([items[i] for i in idx], [preds[i] for i in idx], _with_len_matched=False)
    return {"n": len(idx), "acc": sub["acc"], "macro_f1": sub["macro_f1"],
            "mcc": sub["mcc"], "invalid": sub["invalid"]}


def by_category(items: list[dict], preds: list[int | None]) -> dict[str, float]:
    by_cat: dict[str, list[int]] = {}
    for it, pr in zip(items, preds):
        if pr is None:
            continue
        by_cat.setdefault(it["category"], []).append(int(pr == it["label"]))
    return {c: round(sum(v) / len(v), 4) for c, v in by_cat.items()}


def sum_usage(*parts: dict) -> dict:
    """Add token counts over several calls (E6 makes two per item)."""
    total: dict = {}
    for part in parts:
        for k, v in (part or {}).items():
            if isinstance(v, (int, float)):
                total[k] = total.get(k, 0) + v
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="zero_shot", choices=sorted(prompts.VARIANTS))
    ap.add_argument("--pairs", type=Path, default=paths.DATA / "cmin-pairs" / "pairs.jsonl",
                    help="pair file; default is the CMIN set, pass "
                         "data/rfc-bench/pairs.jsonl for the 87-pair continuity set")
    ap.add_argument("--split", choices=["all", "development", "heldout"], default="all")
    ap.add_argument("--threshold", type=float, default=.5)
    ap.add_argument("--control", default="paired", choices=["paired", "unpaired"],
                    help="unpaired: rewrite i against the original of record "
                         "(i + n//2) %% n, i.e. no true counterpart")
    ap.add_argument("--tag", default=None, help="experiment label in the summary (default: variant)")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="explicit dated delivery directory; omitted means no retained files")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--reasoning", default="none", choices=["none", "default"])
    ap.add_argument("--timeout", type=int, default=180, help="per-request timeout in seconds")
    ap.add_argument("--max-calls", type=int, default=4000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-only", type=Path, default=None,
                    help="score an existing predictions.jsonl instead of calling the model")
    args = ap.parse_args()
    if not 0 < args.threshold < 1:
        ap.error("threshold must be between zero and one")
    if args.concurrency < 1 or args.timeout < 1 or args.max_calls < 1:
        ap.error("concurrency, timeout and max-calls must be positive")
    if args.limit is not None and args.limit < 1:
        ap.error("limit must be positive")
    tag = args.tag or (args.variant if args.control == "paired" else f"{args.variant}-unpaired")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        ap.error("tag must contain only letters, numbers, underscores or hyphens")

    if args.score_only:
        rows = [json.loads(l) for l in args.score_only.read_text("utf-8").splitlines() if l.strip()]
        items = [{"pair_id": r.get("pair_id"), "category": r.get("category"),
                  "label": r.get("label"), "len_ratio": r.get("len_ratio")} for r in rows]
        preds = [pr if pr in (0, 1) else None for pr in (r.get("pred") for r in rows)]
        summary = {"variant": "score_only", "source": str(args.score_only), "items": len(items),
                   **score(items, preds), "per_category_acc": by_category(items, preds)}
        print(json.dumps(summary, indent=2))
        return

    if not args.pairs.exists():
        raise SystemExit(f"pairs file not found: {args.pairs} "
                         f"(RFC continuity set: data/rfc-bench/pairs.jsonl)")

    items = load_items(args.pairs, args.limit, args.control)
    if args.split != "all":
        items = [it for it in items if development_ticker(it["ticker"]) == (args.split == "development")]
    if not items:
        raise SystemExit("aborting: no accepted pairs")
    two_call = args.variant in ("contrastive", "contrastive_equiv")
    calls_per_item = 2 if two_call else 1
    if len(items) * calls_per_item > args.max_calls:
        raise SystemExit(f"aborting: {len(items) * calls_per_item} calls exceeds "
                         f"--max-calls {args.max_calls}")

    if args.dry_run:
        band = [it for it in items
                if isinstance(it.get("len_ratio"), (int, float))
                and LM_BAND[0] <= it["len_ratio"] <= LM_BAND[1]]
        cats: dict[str, int] = {}
        for it in items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        preview = {
            "dry_run": True, "split": args.split, "threshold": args.threshold, "variant": args.variant, "tag": tag, "control": args.control,
            "pairs_file": str(args.pairs), "accepted_records": len(read_pairs(args.pairs)),
            "items": len(items), "len_matched_items": len(band),
            "per_category_items": cats,
            "messages": (prompts.build_contrastive_messages(items[0]["text"], "<reconstruction>")
                         if args.variant == "contrastive"
                         else prompts.build_messages(args.variant, items[0]["text"]))
                         if items else [],
            "sample": items[0] if items else None,
        }
        if two_call:
            compare = (prompts.build_equiv_contrastive_messages
                       if args.variant == "contrastive_equiv"
                       else prompts.build_contrastive_messages)
            preview["messages"] = prompts.build_messages(args.variant, items[0]["text"])
            preview["comparison_messages"] = compare(items[0]["text"], "<reconstruction>")
        preview["planned_calls"] = len(items) * calls_per_item
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        return

    destination = args.output_dir
    print(f"variant={args.variant} control={args.control} items={len(items)} out={destination or 'temporary; discarded after summary'}")

    thinking = args.variant == "verify_thinking"
    if thinking and args.reasoning != "default":
        print("note: verify_thinking forces thinking on; --reasoning ignored")
    reasoning = None if (thinking or args.reasoning == "default") else "none"
    max_tokens = 16384 if thinking else (400 if args.variant in ("verify", "semantic_consistency") else 80)

    def work(it: dict) -> tuple[dict, str, dict, dict, list[str]]:
        if args.variant in ("contrastive", "contrastive_equiv"):
            # Call 1: faithful reconstruction of the evaluated paragraph.
            rec = llm_client.chat(prompts.build_messages(args.variant, it["text"]),
                                  max_tokens=500, reasoning_effort="none",
                                  timeout=args.timeout)
            if not rec["text"]:
                raise llm_client.ChatError("empty reconstruction")
            # Call 2: which of original (A) / reconstruction (B) is manipulated.
            build_compare = (prompts.build_equiv_contrastive_messages
                             if args.variant == "contrastive_equiv"
                             else prompts.build_contrastive_messages)
            cmp_ = llm_client.chat(
                build_compare(it["text"], rec["text"]),
                max_tokens=80, reasoning_effort="none", timeout=args.timeout)
            return (it, cmp_["text"], sum_usage(rec.get("usage"), cmp_.get("usage")),
                    {"reconstruction": rec["text"]},
                    [rec.get("model"), cmp_.get("model")])
        res = llm_client.chat(
            prompts.build_messages(args.variant, it["text"]),
            max_tokens=max_tokens, reasoning_effort=reasoning,
            timeout=args.timeout,
        )
        return it, res["text"], res.get("usage", {}), {}, [res.get("model")]

    # Experiments leave no files unless a retained delivery was explicitly requested.
    with TemporaryDirectory(prefix="cs277-evaluation-") as temp:
        outdir = Path(temp)
        preds: list[int | None] = [None] * len(items)
        reported: set[str] = set()
        started = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {ex.submit(work, it): i for i, it in enumerate(items)}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    it, text, usage, extra, models = fut.result()
                except llm_client.ChatError as exc:
                    print(f"  call failed {idx}: {exc}")
                    it, text, usage, models = items[idx], "", {}, []
                    extra = {"error": str(exc)}
                reported.update(m for m in models if m)
                if args.variant == "semantic_consistency":
                    probability = parse_semantic_score(text)
                    extra["manipulation_score"] = probability
                    preds[idx] = int(probability >= args.threshold) if probability is not None else None
                elif args.variant == "contrastive":
                    preds[idx] = parse_contrastive(text)
                elif args.variant == "contrastive_equiv":
                    preds[idx] = parse_equiv(text)
                else:
                    preds[idx] = parse_label(text)
                with (outdir / "predictions.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({**it, **extra, "raw": text, "pred": preds[idx],
                                         "usage": usage, "requested_model": llm_client.config()["model"],
                                         "reported_models": models}, ensure_ascii=False) + "\n")
                done += 1
                if done % 25 == 0:
                    print(f"  {done}/{len(items)} elapsed={time.time()-started:.0f}s")

        requested = llm_client.config()["model"]
        summary = {"variant": args.variant, "split": args.split, "threshold": args.threshold, "model": requested,
                   "requested_model": requested, "reported_models": sorted(reported),
                   "tag": tag, "control": args.control, "pairs": str(args.pairs),
                   "items": len(items), "elapsed_s": round(time.time() - started, 1),
                   **score(items, preds)}
        summary["per_category_acc"] = by_category(items, preds)
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
            for filename in ("predictions.jsonl", "summary.json"):
                copyfile(outdir / filename, destination / filename)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
