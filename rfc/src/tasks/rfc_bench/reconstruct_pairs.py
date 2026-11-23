"""Reconstruct original-perturbed pairs for a bounded Task 1 pilot.

The public release supplies perturbed paragraphs and article URLs but no originals.
This fetches the linked Yahoo Finance page, extracts candidate paragraphs, and
selects the paragraph that aligns best with the released rewrite, so that the
reconstructed pair stays close to minimal in length. Alignment quality is recorded
(Jaccard overlap, length ratio) and reported, because a badly aligned pair would
turn Task 1 into a length-detection task.

Usage:
  python reconstruct_pairs.py --limit 5 --dry-run
  python reconstruct_pairs.py --limit 100
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402

BASE = "https://huggingface.co/datasets/CarolynJiang/RFC-Bench-Dataset/resolve/main/gold-label-set"
CATEGORIES = ["flipping", "numerical", "sentiment", "causal"]
RELEASE = paths.RFC_DATA / "release"
CACHE = paths.RFC_DATA / "cache"
PAIRS = paths.RFC_DATA / "pairs.jsonl"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

TAG = re.compile(r"<[^>]+>")
PARA = re.compile(r"<p[^>]*>(.*?)</p>", re.S | re.I)
SCRIPT = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)
META_DESC = re.compile(r'<meta[^>]+name="description"[^>]+content="([^"]+)"', re.I)
ENTITY = [("&amp;", "&"), ("&#x27;", "'"), ("&#39;", "'"), ("&quot;", '"'),
          ("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&mdash;", "—"),
          ("&ndash;", "–"), ("&hellip;", "…"), ("&rsquo;", "'"), ("&ldquo;", '"'),
          ("&rdquo;", '"')]


def clean(text: str) -> str:
    text = TAG.sub(" ", text)
    for a, b in ENTITY:
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9%$]+", text.lower()) if len(w) > 2}


def fetch(url: str) -> str:
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-120:]
    path = CACHE / f"{key}.html"
    if path.exists():
        return path.read_text("utf-8", "replace")
    last: Exception | None = None
    backoff = (5.0, 15.0)  # retryable failures only; at most two attempts per URL
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=12) as resp:
                html = resp.read().decode("utf-8", "replace")
            path.write_text(html, "utf-8")
            return html
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 999):
                break
        except Exception as exc:
            last = exc
            if "RemoteDisconnected" not in type(exc).__name__:
                break
        if attempt + 1 < 2:
            time.sleep(backoff[attempt] * random.uniform(0.8, 1.2))
    raise last


def candidates(html: str) -> list[str]:
    body = SCRIPT.sub(" ", html)
    paras = [clean(m) for m in PARA.findall(body)]
    paras = [p for p in paras if len(p) >= 120]
    desc = META_DESC.findall(html)
    out = [clean(d) for d in desc if len(clean(d)) >= 80]
    return out + paras


def align(perturbed: str, paras: list[str]) -> tuple[str, float]:
    target = tokens(perturbed)
    best, best_j = "", 0.0
    for i, p in enumerate(paras):
        for span in (p, " ".join(paras[i:i + 2])):
            t = tokens(span)
            if not t:
                continue
            j = len(target & t) / len(target | t)
            if j > best_j:
                best, best_j = span, j
    return best, best_j


def split_headline(text: str) -> tuple[str, str]:
    """Released rewrites prefix a headline to the edited paragraph."""
    head, _, rest = text.partition("\n")
    if rest.strip() and len(head) < 250 and not head.rstrip().endswith("."):
        return head.strip(), rest.strip()
    return "", text.strip()


def load_release() -> list[dict]:
    rows = []
    for cat in CATEGORIES:
        path = RELEASE / f"{cat}.csv"
        if not path.exists():
            with urllib.request.urlopen(f"{BASE}/{cat}_gold_label-1.csv", timeout=120) as r:
                path.write_bytes(r.read())
        text = path.read_bytes().decode("utf-8", "replace")
        for i, rec in enumerate(csv.DictReader(io.StringIO(text))):
            body = (rec.get("Perturbed") or "").strip()
            if body and rec.get("Link"):
                rows.append({"id": f"{cat}-{i:04d}", "category": cat,
                             "ticker": rec.get("Ticker", "?"), "url": rec["Link"].strip(),
                             "perturbed": body})
    return rows


def stratify(rows: list[dict], limit: int) -> list[dict]:
    """Fill categories round-robin so unused quota flows to categories with stock."""
    per = {c: [r for r in rows if r["category"] == c] for c in CATEGORIES}
    target = min(limit, len(rows))
    picked: list[dict] = []
    depth = 0
    while len(picked) < target:
        added = False
        for c in CATEGORIES:
            if depth < len(per[c]) and len(picked) < target:
                picked.append(per[c][depth])
                added = True
        if not added:
            break
        depth += 1
    return picked


def build_record(r: dict) -> dict | None:
    """Fetch, align and package one pair; None when the item must be dropped."""
    try:
        html = fetch(r["url"])
    except Exception as e:
        print(f"  fetch fail {r['id']}: {type(e).__name__}")
        return None
    cands = candidates(html)
    headline, body = split_headline(r["perturbed"])
    original, jacc = align(body or r["perturbed"], cands)
    if jacc < 0.25 or not original:
        print(f"  align fail {r['id']}: jaccard={jacc:.3f} cands={len(cands)}")
        return None
    return {**r, "headline": headline, "body": body or r["perturbed"],
            "original": original, "jaccard": round(jacc, 4),
            "len_ratio": round(len(original) / max(len(body or r["perturbed"]), 1), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    RELEASE.mkdir(parents=True, exist_ok=True)
    rows = stratify(load_release(), args.limit)
    print(f"selected {len(rows)} items")

    done = 0
    out_path = PAIRS.with_name("pairs.dry.jsonl") if args.dry_run else PAIRS
    with out_path.open("w", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = []
            for r in rows:
                futures.append(ex.submit(build_record, r))
                time.sleep(0.3)  # pace submissions; the pool still overlaps requests
            for fut in as_completed(futures):
                rec = fut.result()
                if rec is None:
                    continue
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done += 1
                if args.dry_run:
                    print(f"\n[{rec['id']}] ticker={rec['ticker']} jacc={rec['jaccard']:.3f} ratio={rec['len_ratio']}")
                    print("  ORIG:", rec["original"][:260])
                    print("  PERT:", rec["perturbed"][:260])
    print(f"reconstructed {done}/{len(rows)} pairs -> {out_path}")


if __name__ == "__main__":
    main()
