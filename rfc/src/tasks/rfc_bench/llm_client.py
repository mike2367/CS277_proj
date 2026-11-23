"""Minimal OpenAI-compatible chat client for the RFC-BENCH runs.

The provider is reached through env config (see src/utils/paths.load_env):

    DEEPSEEK_BASE_URL   e.g. https://xuseny.online/v1
    DEEPSEEK_API_KEY
    DEEPSEEK_MODEL      e.g. deepseek-v4.1-flash

Only the standard library is used so workers do not need extra installs.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402


class ChatError(RuntimeError):
    pass


def config() -> dict[str, str]:
    paths.load_env()
    base = os.environ.get("DEEPSEEK_BASE_URL", "").rstrip("/")
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    model = os.environ.get("DEEPSEEK_MODEL", "")
    missing = [n for n, v in (("DEEPSEEK_BASE_URL", base), ("DEEPSEEK_API_KEY", key),
                              ("DEEPSEEK_MODEL", model)) if not v]
    if missing:
        raise ChatError(f"missing env: {', '.join(missing)} (expected in repo .env)")
    return {"base": base, "key": key, "model": model}


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
    reasoning_effort: str | None = "none",
    retries: int = 4,
    timeout: int = 120,
    model: str | None = None,
    base: str | None = None,
    key: str | None = None,
) -> dict:
    """Return {"text", "usage", "model", "elapsed"}; raise ChatError after retries.

    reasoning_effort="none" disables the model's internal thinking, which otherwise
    consumes the whole max_tokens budget and returns empty content.

    model/base/key override the default DEEPSEEK_* configuration, so a second
    model family can generate data that the default model later evaluates.
    """
    cfg = config() if not all((base, key, model)) else {}
    base = (base or cfg["base"]).rstrip("/")
    key = key or cfg["key"]
    model = model or cfg["model"]
    payload_obj = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload_obj["reasoning_effort"] = reasoning_effort
    payload = json.dumps(payload_obj).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    last = ""
    for attempt in range(retries):
        started = time.time()
        req = urllib.request.Request(
            f"{base}/chat/completions", data=payload, headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]["message"]
            return {
                "text": (choice.get("content") or "").strip(),
                "usage": body.get("usage", {}),
                "model": body.get("model", model),
                "elapsed": round(time.time() - started, 2),
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', 'replace').replace(key, '[redacted]')
            last = f"HTTP {exc.code}: {detail[:300]}"
            if exc.code in (400, 401, 402, 403, 404):
                raise ChatError(last) from exc
        except Exception as exc:  # network, timeout, malformed json
            last = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < retries:
            time.sleep(min(2 ** attempt, 20))
    raise ChatError(f"retries exhausted: {last}")
