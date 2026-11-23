"""Check alternate routes for the missing originals.

1. Wayback snapshots for blocked article URLs.
2. Availability of same-project financial misinformation datasets on the Hub.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

ARTICLES = [
    "https://finance.yahoo.com/news/zacks-investment-ideas-feature-highlights-2017524.html",
    "https://finance.yahoo.com/news/bank-america-reaffirms-buy-meta-2017524.html",
    "https://finance.yahoo.com/m/74395e94-599f-3014-a6af-9a5e34a66863/trade.html",
]
DATASETS = [
    "CarolynJiang/RFC-Bench-Dataset",
    "lzw1008/COLING25-FMD",
    "TheFinAI/COLING25-FMD",
]


def get(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def main() -> None:
    print("== wayback availability ==")
    for url in ARTICLES:
        api = "https://archive.org/wayback/available?url=" + urllib.parse.quote(url, safe="")
        try:
            snap = json.loads(get(api)).get("archived_snapshots", {}).get("closest", {})
            print(f"  {snap.get('status')} {snap.get('timestamp')}  {url[:60]}")
        except Exception as exc:
            print(f"  ERR {type(exc).__name__}  {url[:60]}")

    print("== hub datasets ==")
    for ds in DATASETS:
        try:
            info = json.loads(get(f"https://huggingface.co/api/datasets/{ds}"))
            files = [s["rfilename"] for s in info.get("siblings", [])]
            print(f"  OK {ds}: {len(files)} files; sample={files[:6]}")
        except urllib.error.HTTPError as exc:
            print(f"  HTTP {exc.code} {ds}")
        except Exception as exc:
            print(f"  ERR {type(exc).__name__} {ds}")


if __name__ == "__main__":
    main()
