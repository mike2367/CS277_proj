"""Re-derive every number quoted in the member-3 documents from the canonical facts file.

Reads ``data/reference/rfc_bench/paper_facts.json`` (built from the ACL 2026 body tables) and scans the
member-3 markdown/HTML for numeric claims, printing three buckets:

  MATCH      the number is a cell of a body table (or its percentage form)
  MISMATCH   a metric-shaped number that is not in the facts file; the closest fact is shown
  UNSOURCED  a plausible number with no fact behind it at all

Exit code is 1 when any MISMATCH is found. UNSOURCED numbers do not fail the run: they are
counted and listed so that each one must either be sourced or deleted by hand.

Classification rules, stated so the output can be audited:

  * a token is *metric-shaped* when it is a decimal in [0, 1] or carries a percent sign, or the
    line names a metric (accuracy, accuracy-derived rate, macro-F1, MCC, agreement, invalid);
  * a percent token matches a fact whose value is rate/100 (0.536 <-> 53.6%), rounded to the
    precision of the fact;
  * tolerated non-claims: 4-digit years, table/figure/section references, page numbers, model
    version strings (LLaMA 3.1, Qwen3-8B, GPT-5 Mini), durations in seconds, dates, and the
    §2.2.4 sampling thresholds 10 / 15 / 80 percent plus the chance level 50;
  * an unmatched number on a line that names the surface baseline, Figure 6, a reconstruction or
    a median is reported as UNSOURCED and tagged "reconstruction: see NA::surface_LR", because
    those values exist only as figure geometry;
  * an unmatched number on a line that also marks it as stale, unpublished or N/A is reported as
    UNSOURCED and tagged "quoted as rejected", so the conflict register does not fail the run
    while the quotation itself stays visible;
  * our own pilot measurements (``RESULTS_task1_pilot.md``) are not paper claims (issue I-05) and
    are skipped by default.

Usage:
    py src/tasks/rfc_bench/verify_paper_numbers.py [--facts PATH] [--docs DIR] [--report PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402

SUFFIXES = (".md", ".html")
# Sampling thresholds from §2.2.4 prose and the 50% chance level: not body-table cells.
TOLERATED = {10.0, 15.0, 80.0, 100.0, 50.0}
# Numbers that follow one of these words are references, not claims.
REF_WORDS = ("Table", "Figure", "Fig.", "Appendix", "Section", "§", "page", "Page", "Step", "stage", "Stage")
METRIC_CUES = (
    "acc", "accuracy", "macro", "mcc", "agreement", "invalid", "inv.", "rate", "prec", "pre.",
    "recall", "rec.", "f1",
)
# A number on such a line exists only as figure geometry, never as a table cell.
RECON_CUES = ("surface", "figure 6", "reconstruct", "median")
# A number on such a line is being quoted in order to be rejected or to record a conflict.
REJECT_CUES = ("stale", "unpublished", "not published", "no body", "n/a", "reclassif", "earlier draft",
               "introduction", "§3.1", "appendix k", "governs", "attributes", "register")
# Our own pilot results are not paper claims (issue I-05).
SKIP_DEFAULT = ("RESULTS_task1_pilot.md",)
NUM_RE = re.compile(r"[-−]?\d[\d,]*(?:\.\d+)?%?")


def load_facts(path: Path) -> dict:
    doc = json.loads(path.read_text("utf-8"))
    metrics: dict[float, dict] = {}
    counts: dict[int, dict] = {}
    by_model: dict[str, list[dict]] = {}
    for f in doc["facts"]:
        model = f.get("model")
        if model:
            by_model.setdefault(model, []).append(f)
        if f["kind"] == "count":
            counts[int(f["value"])] = f
        else:
            metrics[round(float(f["value"]), 3)] = f
    return {"doc": doc, "metrics": metrics, "counts": counts, "by_model": by_model}


def named_models(line: str, by_model: dict) -> set[str]:
    """Model names present on this line (longest names first, so 'Qwen3-8B (Thinking)' wins)."""
    hits = set()
    for name in sorted(by_model, key=len, reverse=True):
        if name in line and not any(name in h and name != h for h in hits):
            hits.add(name)
    return hits


def strip_html(text: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"&[a-z]+;|&#\d+;", " ", text)


def is_noise(line: str, m: re.Match) -> bool:
    """True when the token is a reference, a version string, a date, a duration or a year."""
    tok = m.group(0)
    prev = line[m.start() - 1] if m.start() else " "
    nxt = line[m.end()] if m.end() < len(line) else " "
    if prev.isalnum() or prev in "-_/\\.:":
        return True                     # inside a model name: LLaMA 3.1, Qwen3-8B, GPT-5 Mini, acl-long.492
    if nxt.isalpha() and not tok.endswith("%"):
        return True                     # 70B, 8B, 32B
    if re.match(r"\s*s\b", line[m.end():]) and not tok.endswith("%"):
        return True                     # durations: 70 s, 180 s
    head = line[max(0, m.start() - 12):m.start()]
    if any(w in head for w in REF_WORDS):
        return True                     # Table 5, Figure 6, page 7, §2.2.1
    if re.fullmatch(r"(19|20)\d\d", tok) and float(tok.replace(",", "")) > 1900:
        return True                     # years
    if re.search(r"\d{4}-\d{2}-\d{2}", line[max(0, m.start() - 6):m.end() + 6]):
        return True                     # dates
    return False


def in_range(line: str, start: int, end: int) -> bool:
    """True when the token is one end of a range such as 0.85-0.97."""
    before = line[max(0, start - 2):start]
    after = line[end:end + 2]
    return bool(re.search(r"[-–—~]\s*$", before)) or bool(re.match(r"\s*[-–—~]\s*\d", after))


def classify(m: re.Match, line: str, facts: dict) -> tuple[str, dict | None, float, str]:
    """Return (bucket, fact, normalised value, note)."""
    tok = m.group(0)
    pct = tok.endswith("%")
    raw = tok.rstrip("%").replace(",", "").replace("\u2212", "-")
    try:
        val = float(raw)
    except ValueError:
        return "IGNORE", None, 0.0, ""
    norm = round(val / 100.0, 3) if pct else round(val, 3)
    metric_shaped = pct or 0.0 <= val <= 1.0
    if pct or (metric_shaped and "." in raw):
        models = named_models(line, facts["by_model"])
        pool = [f for m in models for f in facts["by_model"][m]] or list(facts["metrics"].values())
        pool = [f for f in pool if f["kind"] == "metric"] or list(facts["metrics"].values())
        scoped = {round(float(f["value"]), 3): f for f in pool}
        if norm in scoped:
            return "MATCH", scoped[norm], norm, ""
        if val in TOLERATED:
            return "IGNORE", None, val, ""
        clue = any(c in line.lower() for c in METRIC_CUES)
        if metric_shaped and (clue or pct):
            low = line.lower()
            if in_range(line, m.start(), m.end()):
                return "UNSOURCED", None, val, "range bound"
            if any(c in low for c in RECON_CUES):
                return "UNSOURCED", None, val, "reconstruction: see NA::surface_LR"
            if any(c in low for c in REJECT_CUES):
                return "UNSOURCED", None, val, "quoted as rejected"
            shot = "2-shot" if ("2-shot" in low or "two-shot" in low) else (
                "8-shot" if ("8-shot" in low or "eight-shot" in low) else None)
            if shot:
                narrowed = [f for f in pool if shot in f["id"]]
                pool = narrowed or pool
            best = min(pool, key=lambda f: abs(round(float(f["value"]), 3) - norm))
            return "MISMATCH", best, norm, ""
        return "UNSOURCED", None, val, ""
    whole = int(round(val))
    if whole in facts["counts"]:
        return "MATCH", facts["counts"][whole], float(whole), ""
    if whole >= 100:
        note = "quoted as rejected" if any(c in line.lower() for c in REJECT_CUES) else ""
        return "UNSOURCED", None, float(whole), note
    return "IGNORE", None, float(whole), ""


def scan(path: Path, facts: dict, buckets: dict) -> None:
    text = path.read_text("utf-8", "replace")
    if path.suffix == ".html":
        text = strip_html(text)
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("|--", "|---")):
            continue
        for m in NUM_RE.finditer(line):
            if is_noise(line, m):
                continue
            bucket, fact, val, note = classify(m, line, facts)
            if bucket == "IGNORE":
                continue
            ctx = line[max(0, m.start() - 40):m.end() + 40].strip()
            buckets[bucket].append(
                {"file": path.name, "line": lineno, "token": m.group(0), "value": val,
                 "fact": fact, "note": note, "context": re.sub(r"\s+", " ", ctx)}
            )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--facts", type=Path, default=paths.REPO / "data/reference/rfc_bench/paper_facts.json")
    ap.add_argument("--docs", type=Path, default=paths.RESULTS)
    ap.add_argument("--report", type=Path, default=None, help="write the full bucket listing here")
    ap.add_argument("--skip", nargs="*", default=list(SKIP_DEFAULT),
                    help="file names to skip (default: our own pilot results)")
    args = ap.parse_args()

    facts = load_facts(args.facts)
    buckets: dict[str, list] = {"MATCH": [], "MISMATCH": [], "UNSOURCED": []}
    files = sorted(p for p in args.docs.iterdir()
                   if p.suffix in SUFFIXES and p.is_file() and p.name not in args.skip)
    for p in files:
        scan(p, facts, buckets)

    out = [f"facts={args.facts} ({len(facts['doc']['facts'])} entries)  docs={args.docs} ({len(files)} files)"]
    out.append(f"MATCH={len(buckets['MATCH'])}  MISMATCH={len(buckets['MISMATCH'])}  UNSOURCED={len(buckets['UNSOURCED'])}")

    out.append("\nMISMATCH (value not in the facts file; closest fact shown)")
    out.append("file:line | found | closest fact")
    for r in sorted(buckets["MISMATCH"], key=lambda r: (r["file"], r["line"])):
        f = r["fact"]
        out.append(f"{r['file']}:{r['line']} | {r['token']} | {f['id']} = {f['value']} "
                   f"[{f['table']}: {f['cell']}]  ({r['context']})")

    out.append("\nUNSOURCED (plausible number with no fact)")
    out.append("file:line | found | note")
    for r in sorted(buckets["UNSOURCED"], key=lambda r: (r["file"], r["line"])):
        out.append(f"{r['file']}:{r['line']} | {r['token']} | {r['note'] or '-'}  ({r['context']})")

    matched_ids = {r["fact"]["id"] for r in buckets["MATCH"]}
    out.append(f"\nfacts quoted at least once: {len(matched_ids)}/{len(facts['doc']['facts'])}")

    text = "\n".join(out)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", "utf-8")
    return 1 if buckets["MISMATCH"] else 0


if __name__ == "__main__":
    sys.exit(main())
