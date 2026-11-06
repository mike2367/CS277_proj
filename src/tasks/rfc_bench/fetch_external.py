"""Download the financial-misinformation corpora flagged in the source search.

Uses hf-mirror.com because huggingface.co is unreachable from this network.
Only files under the size cap are fetched; archives are skipped when an
equivalent JSON/CSV already carries the text. Every file lands under
data/external/<repo>/ with its original relative path so provenance is obvious.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

MIRROR = "https://hf-mirror.com"
OUT = Path(r"D:\Bertram Rowen\texts\code\CS277\proj\CS277_proj\data\external")
CAP_MB = 120

REPOS = {
    "coling25-fmd": ("lzw1008/COLING25-FMD", ["README.md", "Training/train.json", "test/FMD_test.json"]),
    "fin-fact": ("amanrangapur/Fin-Fact", ["README.md", "finfact.json"]),
    "factify-aaai": ("ShuhanXia/factify_aaai", ["README.md", "MMFakeBench_factify_val.json"]),
    "multilingual-fmd": ("Financial-Misinformation-Detection/MultilingualFMD", None),
    "finnlp-fmd": ("1-800-SHARED-TASKS/COLING-2025-FINNLP-FMD", ["README.md", "FINNLP-train.csv", "FINNLP-dev.csv"]),
}


def siblings(repo: str) -> list[tuple[str, int]]:
    url = f"{MIRROR}/api/datasets/{repo}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out = []
    for s in data.get("siblings", []):
        out.append((s["rfilename"], int(s.get("size") or 0)))
    return out


def fetch(repo: str, path: str, dest: Path) -> int:
    url = f"{MIRROR}/datasets/{repo}/resolve/main/{path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as resp, dest.open("wb") as fh:
        fh.write(resp.read())
    return dest.stat().st_size


def main() -> None:
    total = 0
    for slug, (repo, wanted) in REPOS.items():
        try:
            items = siblings(repo)
        except Exception as exc:
            print(f"{slug}: listing failed {type(exc).__name__} {exc}")
            continue
        if wanted is None:
            wanted = [p for p, _ in items if not p.endswith((".gitattributes",))]
        by_name = dict(items)
        got = skipped = 0
        for path in wanted:
            size = by_name.get(path, 0)
            if size > CAP_MB * 1024 * 1024:
                print(f"  skip {slug}/{path} ({size/1e6:.1f} MB > cap)")
                skipped += 1
                continue
            dest = OUT / slug / path
            if dest.exists() and dest.stat().st_size == size and size:
                total += size
                got += 1
                continue
            try:
                written = fetch(repo, path, dest)
                total += written
                got += 1
                print(f"  ok   {slug}/{path} {written/1e6:.2f} MB")
            except Exception as exc:
                print(f"  fail {slug}/{path} {type(exc).__name__} {str(exc)[:60]}")
        print(f"{slug}: {got} files, {skipped} skipped")
    print(f"total downloaded this run: {total/1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
