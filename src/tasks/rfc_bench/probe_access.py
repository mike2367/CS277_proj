"""Probe whether the article source is reachable again after the network switch."""
from __future__ import annotations

import csv
import io
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
CATS = ["flipping", "numerical", "sentiment", "causal"]


def cache_key(url: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", url)[-120:]


def main() -> None:
    release = paths.RFC_DATA / "release"
    cache = paths.RFC_DATA / "cache"
    rows: list[dict] = []
    for c in CATS:
        text = (release / f"{c}.csv").read_text("utf-8", "replace")
        rows += [r for r in csv.DictReader(io.StringIO(text)) if (r.get("Link") or "").strip()]

    uncached = [r for r in rows if not (cache / f"{cache_key(r['Link'].strip())}.html").exists()]
    print(f"release rows={len(rows)} cached={len(rows)-len(uncached)} uncached={len(uncached)}")

    usable = 0
    for r in uncached[:5]:
        url = r["Link"].strip()
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=15) as resp:
                html = resp.read().decode("utf-8", "replace")
            blocked = 'lang="zh"' in html[:400] or "blocked" in html[:4000].lower()
            fine = resp.status == 200 and not blocked and "<p" in html
            print(f"{resp.status} bytes={len(html)} blockpage={blocked} usable={fine} "
                  f"{time.time()-t0:.1f}s {url[:70]}")
            usable += int(fine)
        except urllib.error.HTTPError as exc:
            print(f"HTTP {exc.code} {time.time()-t0:.1f}s {url[:70]}")
        except Exception as exc:
            print(f"{type(exc).__name__} {time.time()-t0:.1f}s {url[:70]}")

    print(f"RESULT usable={usable}/5")


if __name__ == "__main__":
    main()
