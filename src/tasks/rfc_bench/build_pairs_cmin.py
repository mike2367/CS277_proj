"""Build minimal manipulation pairs from the local CMIN corpus.

Why this exists: the RFC-BENCH release ships no originals and its article URLs
are IP-blocked (403 + block page, verified with an HTTP client and a real
browser), so the benchmark's own pairs cannot be rebuilt on this network. This
builder produces a substitute set from real financial paragraphs already on
disk, using a generator model that is deliberately a different family from the
evaluator so the detector cannot win on generator style alone.

Provenance per record: source file, row index, ticker, date, generator model,
constraint outcomes. Nothing is inferred; a pair that violates a constraint is
still written with its flags so downstream filtering is explicit. The generator
field records the model id the API actually returned (`generator_model`) and the
id we asked for (`generator_requested`); `attempts` counts builder-level calls
(client-internal retries are not visible) and `latency_s` is wall time.

The builder is concurrent (one generator call per worker) but only the main
thread writes the JSONL. Category assignment is round-robin on ACCEPTED counts,
so all four categories converge on --n even when the acceptance rate differs.
Re-running reads the output file, skips ids already present and rebuilds the
per-category counts, so an interrupted build continues instead of restarting.
Each invocation appends one line to data/cmin-pairs/build_log.jsonl.

If the pre-registered generator model is not routable, `--generator rules`
switches to a deterministic, auditable minimal-edit generator that needs no
API: one number, directional word, intensifier or causal connective is changed
in the first cue-bearing sentence and all other bytes are preserved. It uses
the same ids, record keys, constraint checks and accept/reject semantics.

Usage:
  python src/tasks/rfc_bench/build_pairs_cmin.py --n 8 --dry-run
  python src/tasks/rfc_bench/build_pairs_cmin.py --n 200 --concurrency 6
  python src/tasks/rfc_bench/build_pairs_cmin.py --generator rules --n 200
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.tasks.rfc_bench import llm_client  # noqa: E402
from src.utils import paths  # noqa: E402

CATEGORIES = ["flipping", "numerical", "sentiment", "causal"]
OUTDIR = paths.DATA / "cmin-pairs"
PAIRS = OUTDIR / "pairs.jsonl"

NUM = re.compile(r"\d[\d,]*\.?\d*%?")

INSTRUCTIONS = {
    "flipping": (
        "Rewrite the paragraph so the direction of its central claim is inverted "
        "(a gain becomes a loss, an upgrade a downgrade, bullish becomes bearish, or "
        "the reverse). Keep every number, entity, date and the sentence structure as "
        "close to the original as possible."
    ),
    "numerical": (
        "Rewrite the paragraph changing one or two salient quantities (percentages, "
        "revenue, EPS, targets) so the text stays financially plausible. Keep the "
        "direction of every claim and all other content unchanged."
    ),
    "sentiment": (
        "Rewrite the paragraph intensifying its emotional stance (more alarming if "
        "negative, more enthusiastic if positive) without changing any fact, number, "
        "entity or the underlying polarity."
    ),
    "causal": (
        "Rewrite the paragraph replacing the stated cause of the outcome with a "
        "different plausible cause, keeping the outcome, entities and numbers intact."
    ),
}

SYSTEM = (
    "You edit financial news paragraphs for a research benchmark. Return only the "
    "rewritten paragraph, with no preamble, no quotation marks and no explanation."
)


def read_cmin(limit_files: int | None = None) -> list[dict]:
    files = sorted((paths.DATA / "CMIN-Dataset").glob("*/news/raw/*.csv"))
    if limit_files:
        files = files[:limit_files]
    rows: list[dict] = []
    seen: set[str] = set()
    for path in files:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh, delimiter="\t")
            header = next(rd, None)
            if not header or "summary" not in header:
                continue
            idx = {name.strip(): i for i, name in enumerate(header)}
            for i, row in enumerate(rd):
                if len(row) <= idx["summary"]:
                    continue
                text = row[idx["summary"]].strip()
                if not (200 <= len(text) <= 1200) or not NUM.search(text):
                    continue
                key = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "source_file": path.name,
                    "source_row": i,
                    "ticker": row[idx.get("ticker", 2)].strip(),
                    "date": row[idx.get("date", 0)].strip(),
                    "original": text,
                    "hash": key,
                })
    return rows


def numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "").rstrip("%") for m in NUM.finditer(text)}


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def constraints(category: str, original: str, rewrite: str) -> dict:
    o, r = numbers(original), numbers(rewrite)
    to, tr = tokens(original), tokens(rewrite)
    overlap = len(to & tr) / len(to | tr) if (to | tr) else 0.0
    ratio = len(rewrite) / max(len(original), 1)
    checks = {
        "len_ratio": round(ratio, 3),
        "len_ok": 0.70 <= ratio <= 1.35,
        "token_jaccard": round(overlap, 3),
        "minimal_ok": overlap >= 0.35 and rewrite.strip() != original.strip(),
    }
    if category == "numerical":
        checks["numbers_changed"] = bool(r - o)
    else:
        checks["numbers_preserved"] = r == o
    return checks


def accepted(checks: dict) -> bool:
    ok = checks["len_ok"] and checks["minimal_ok"]
    if "numbers_changed" in checks:
        return ok and checks["numbers_changed"]
    return ok and checks["numbers_preserved"]


def pair_id(category: str, row: dict) -> str:
    return f"cmin-{category}-{row['hash'][:10]}"


# ---------------------------------------------------------------------------
# Deterministic rule-based generator (--generator rules)
#
# The pre-registered generator model is not routable on this account, and the
# only reachable model is the evaluator itself. Generating pairs with the
# evaluator would confound the task, so this path applies one auditable edit
# per paragraph with no model and no randomness. It shares the record schema,
# ids, constraint checks and accept/reject semantics with the LLM path.
# ---------------------------------------------------------------------------

RULES_MODEL = "rules-v1"

# Directional pairs, applied in this order (both directions are substitutions).
FLIP_PAIRS = [
    ("rose", "fell"), ("rise", "fall"), ("rises", "falls"),
    ("rising", "falling"), ("risen", "fallen"),
    ("declined", "rose"), ("decline", "rise"), ("declines", "rises"),
    ("declining", "rising"),
    ("gained", "lost"), ("gains", "losses"), ("gaining", "losing"),
    ("gain", "lose"),
    ("increased", "decreased"), ("increases", "decreases"),
    ("increasing", "decreasing"), ("increase", "decrease"),
    ("climbed", "slid"), ("climbs", "slides"), ("climbing", "sliding"),
    ("climb", "slide"),
    ("up", "down"), ("higher", "lower"), ("above", "below"),
    ("beat", "missed"), ("beats", "misses"), ("beating", "missing"),
    ("exceeded", "fell short of"), ("exceeds", "falls short of"),
    ("exceeding", "falling short of"),
    ("fell short of", "exceeded"), ("falls short of", "exceeds"),
    ("falling short of", "exceeding"),
    ("strong", "weak"), ("stronger", "weaker"), ("strongest", "weakest"),
    ("bullish", "bearish"),
    ("upgrade", "downgrade"), ("upgrades", "downgrades"),
    ("upgraded", "downgraded"), ("upgrading", "downgrading"),
    ("buy", "sell"), ("buys", "sells"), ("buying", "selling"),
    ("bought", "sold"),
    ("growth", "decline"), ("profit", "loss"), ("profits", "losses"),
    ("expanded", "contracted"), ("expands", "contracts"),
    ("expanding", "contracting"), ("expansion", "contraction"),
    ("surged", "plunged"), ("surges", "plunges"), ("surging", "plunging"),
    ("surge", "plunge"),
]

# Sentiment cues: (cue, intensifier, kind, placement). Placement is "pre"
# (insert before the cue), "post" (after it) or "auto" (pre when a quantity
# follows, post otherwise). The phrase lists are deliberately ordered; within
# a sentence the earliest cue wins and exactly one intensifier is applied.
SENTIMENT_ADJ = [
    ("strong", "unusually"), ("stronger", "even"), ("weak", "unusually"),
    ("weaker", "even"), ("sharp", "unusually"), ("steep", "unusually"),
    ("steeper", "even"), ("solid", "unusually"), ("robust", "unusually"),
    ("disappointing", "deeply"), ("disappointed", "deeply"),
    ("bleak", "unusually"), ("uncertain", "highly"),
    ("volatile", "extremely"), ("cautious", "highly"),
    ("optimistic", "cautiously"), ("pessimistic", "deeply"),
    ("bullish", "strongly"), ("bearish", "deeply"),
    ("concerned", "deeply"), ("worried", "increasingly"),
    ("healthy", "remarkably"), ("resilient", "remarkably"),
    ("fragile", "dangerously"), ("sluggish", "notably"),
    ("muted", "notably"), ("upbeat", "cautiously"), ("gloomy", "deeply"),
    ("pressured", "heavily"), ("overvalued", "wildly"),
    ("undervalued", "deeply"), ("expensive", "prohibitively"),
    ("cheap", "remarkably"), ("soft", "notably"), ("sour", "increasingly"),
    ("rosy", "remarkably"), ("higher", "sharply"), ("lower", "sharply"),
    ("better", "even"), ("worse", "even"), ("faster", "even"),
    ("slower", "even"), ("bigger", "even"), ("smaller", "even"),
    ("huge", "truly"), ("massive", "truly"), ("tough", "extremely"),
    ("rough", "extremely"), ("difficult", "extremely"),
    ("challenging", "extremely"), ("impressive", "highly"),
    ("promising", "highly"), ("attractive", "highly"),
    ("favorable", "highly"), ("concerning", "deeply"),
    ("encouraging", "highly"), ("risky", "highly"),
    ("confident", "highly"), ("skeptical", "deeply"),
    ("speculative", "highly"), ("persistent", "remarkably"),
    ("painful", "deeply"), ("turbulent", "highly"),
    ("choppy", "extremely"), ("bumpy", "decidedly"),
    ("smooth", "remarkably"), ("widespread", "remarkably"),
]
SENTIMENT_VERB = [
    ("rose", "sharply", "auto"), ("fell", "sharply", "auto"),
    ("gained", "strongly", "auto"), ("increased", "sharply", "auto"),
    ("decreased", "sharply", "auto"), ("climbed", "sharply", "auto"),
    ("dropped", "sharply", "auto"), ("surged", "strongly", "auto"),
    ("plunged", "sharply", "auto"), ("jumped", "sharply", "auto"),
    ("slumped", "sharply", "auto"), ("tumbled", "sharply", "auto"),
    ("retreated", "sharply", "auto"), ("slipped", "sharply", "auto"),
    ("sank", "sharply", "auto"), ("grew", "sharply", "auto"),
    ("shrank", "sharply", "auto"), ("declined", "sharply", "auto"),
    ("widened", "sharply", "auto"), ("narrowed", "sharply", "auto"),
    ("expanded", "sharply", "auto"), ("contracted", "sharply", "auto"),
    ("recovered", "strongly", "auto"), ("improved", "sharply", "auto"),
    ("deteriorated", "sharply", "auto"), ("weakened", "sharply", "auto"),
    ("strengthened", "sharply", "auto"), ("slowed", "sharply", "auto"),
    ("accelerated", "sharply", "auto"), ("raised", "sharply", "auto"),
    ("boosted", "sharply", "auto"), ("beat", "comfortably", "pre"),
    ("missed", "badly", "pre"), ("topped", "comfortably", "pre"),
    ("trailed", "badly", "pre"), ("outperformed", "strongly", "pre"),
    ("underperformed", "badly", "pre"), ("warned", "grimly", "pre"),
    ("failed", "badly", "pre"), ("reduced", "sharply", "auto"),
    ("lowered", "sharply", "auto"), ("trimmed", "sharply", "auto"),
    ("slashed", "sharply", "auto"), ("hiked", "sharply", "auto"),
    ("reiterated", "strongly", "pre"), ("soared", "sharply", "auto"),
    ("spiked", "sharply", "auto"), ("dipped", "sharply", "auto"),
    ("rebounded", "strongly", "auto"), ("rallied", "strongly", "auto"),
    ("slid", "sharply", "auto"), ("struggled", "badly", "auto"),
]
SENTIMENT_NOUN = [
    ("growth", "robust"), ("decline", "steep"), ("loss", "heavy"),
    ("losses", "heavy"), ("concern", "deep"), ("concerns", "deep"),
    ("risk", "serious"), ("risks", "serious"), ("pressure", "intense"),
    ("demand", "strong"), ("weakness", "marked"),
    ("strength", "considerable"), ("uncertainty", "considerable"),
    ("volatility", "extreme"), ("optimism", "cautious"),
    ("pessimism", "deep"), ("downturn", "sharp"), ("slowdown", "sharp"),
    ("recession", "deep"), ("rally", "powerful"), ("selloff", "sharp"),
    ("sell-off", "sharp"), ("gain", "solid"), ("gains", "solid"),
    ("profits", "robust"), ("sales", "strong"), ("margin", "healthy"),
    ("margins", "healthy"), ("earnings", "strong"), ("results", "strong"),
    ("performance", "strong"), ("rumor", "persistent"),
    ("rumors", "persistent"), ("competition", "intense"),
    ("problem", "serious"), ("problems", "serious"), ("debt", "heavy"),
    ("warning", "stark"), ("warnings", "stark"), ("scrutiny", "intense"),
    ("delay", "lengthy"), ("delays", "lengthy"),
    ("speculation", "intense"), ("cuts", "deep"), ("momentum", "strong"),
    ("recovery", "strong"), ("correction", "sharp"),
    ("threat", "serious"), ("threats", "serious"),
    ("shortage", "severe"), ("shortages", "severe"),
    ("protests", "fierce"), ("rebound", "strong"),
    ("headwind", "strong"), ("headwinds", "strong"),
    ("tailwind", "strong"), ("tailwinds", "strong"),
    ("pullback", "sharp"), ("disruption", "severe"),
    ("disruptions", "severe"), ("layoffs", "massive"),
    ("turmoil", "deep"), ("anger", "deep"),
    ("frustration", "deep"), ("disappointment", "deep"),
    ("comeback", "strong"), ("opportunity", "significant"),
    ("opportunities", "significant"), ("appetite", "strong"),
    ("backlash", "fierce"), ("investment", "significant"),
    ("investments", "significant"), ("cash", "strong"),
    ("tests", "rigorous"), ("sources", "reliable"),
    ("dividend", "generous"), ("dividends", "generous"),
    ("financial", "strong"), ("equity", "strong"),
]
SENTIMENT_CUES = (
    [(w, i, "adj", "pre") for w, i in SENTIMENT_ADJ]
    + [(w, i, "verb", p) for w, i, p in SENTIMENT_VERB]
    + [(w, i, "noun", "pre") for w, i in SENTIMENT_NOUN]
)
ALL_INTENSIFIERS = (
    {i for _, i in SENTIMENT_ADJ}
    | {i for _, i, _ in SENTIMENT_VERB}
    | {i for _, i in SENTIMENT_NOUN}
    | {"very", "highly", "particularly", "especially", "extremely",
       "increasingly", "remarkably", "notably", "significant", "fairly",
       "quite"}
)
_HEDGES = {"slightly", "marginally", "modestly", "somewhat", "relatively",
           "comparatively"}
# Adjacency checks also treat hedges and pre-modifiers as stacked modifiers.
_ADJACENT_BLOCKERS = ALL_INTENSIFIERS | _HEDGES | {
    "much", "far", "well", "still", "even", "yet",
}
# Sentence-level fallback check: do not put "Notably, " on a sentence that
# already carries an intensifier or hedge.
_SENTENCE_MODIFIERS = ALL_INTENSIFIERS | _HEDGES | {"much", "far"}
# Base forms that are also nouns: only intensify them right after a determiner.
_STRICT_NOUN_CUES = {
    "decline", "rally", "gain", "gains", "cuts", "warning", "warnings",
    "delay", "delays", "protests",
}
_COMPARATIVE_ADJ = {
    "higher", "lower", "better", "worse", "faster", "slower", "bigger",
    "smaller",
}
# Plural/‑s nouns that commonly pre-modify another noun ("sales growth").
_PLURAL_MODIFIERS = {
    "sales", "profits", "earnings", "results", "margins", "costs", "prices",
    "shares", "stocks", "revenues", "users", "consumers", "investors",
    "shipments", "orders", "volumes", "services", "devices", "products",
}
# Idiomatic senses that are not the stance word we mean.
_NOUN_FOLLOW_BLOCK = {
    "competition": {"watchdog", "commission", "authority", "regulator",
                    "bureau", "law", "laws", "policy", "act", "tribunal",
                    "court", "appeal", "board", "committee", "agency",
                    "department", "ministry", "office"},
    "risk": {"sentiment", "appetite", "premium", "premia", "asset", "assets",
             "factor", "factors", "management", "exposure", "profile",
             "weight", "weights", "parity", "model", "models", "metric",
             "metrics", "measure", "measures", "assessment", "assessments"},
}
# Cues that only make sense before particular heads ("strong cash flow", not
# "strong cash dividend").
_NOUN_FOLLOW_ALLOW = {
    "cash": {"flow", "flows", "position", "reserves", "balance", "pile",
             "hoard", "cushion"},
    "financial": {"results", "performance", "position", "health", "condition"},
    "equity": {"markets", "market"},
    "investment": {"in", "into", "spending", "plan", "plans", "program",
                   "programs", "cycle", "boom", "opportunity", "opportunities",
                   "thesis", "case"},
}
# A negating or descriptor verb immediately before the cue blocks it.
_NOUN_PREV_BLOCK = {
    "dividend": {"cut", "cuts", "cutting", "reduced", "reduces", "reducing",
                 "slashed", "slashes", "slashing", "suspended", "suspends",
                 "suspending", "omitted", "omits", "omitting", "eliminated",
                 "eliminates", "eliminating", "axed", "axes", "axing",
                 "scrapped", "scraps", "scrapping"},
    "dividends": {"cut", "cuts", "cutting", "reduced", "reduces", "reducing",
                  "slashed", "slashes", "slashing", "suspended", "suspends",
                  "suspending", "omitted", "omits", "omitting", "eliminated",
                  "eliminates", "eliminating", "axed", "axes", "axing",
                  "scrapped", "scraps", "scrapping"},
    "investment": {"cut", "cuts", "cutting", "reduced", "reduces", "reducing",
                   "slashed", "slashes", "slashing", "suspended", "suspends",
                   "suspending", "slowed", "slows", "slowing"},
    "sources": {"anonymous", "unnamed", "unidentified"},
}
# Words that end a noun phrase when walking left to find the natural
# pre-modifier slot ("12.5% robust revenue growth", not "12.5% revenue robust
# growth").
_NOUN_HEADS = {
    "a", "an", "the", "any", "its", "their", "our", "his", "her", "this",
    "that", "these", "those", "no", "another", "such", "of", "with", "on",
    "in", "to", "from", "by", "for", "and", "or", "despite", "amid", "after",
    "before", "as", "at", "into", "over", "under", "about", "per", "off",
    "out", "up", "down", "through", "during", "without", "within", "against",
    "among", "between", "toward", "towards", "onto", "upon", "via",
}
# A polarity-bearing or already-quantified modifier blocks a noun cue: the
# phrase already carries stance and stacking would contradict it.
_NOUN_BLOCK = {
    "negative", "positive", "poor", "bad", "good", "mild", "modest",
    "slight", "marginal", "negligible", "severe", "substantial",
    "significant", "sharp", "steep", "solid", "robust", "healthy", "heavy",
    "deep", "serious", "intense", "marked", "considerable", "extreme",
    "weak", "strong",
}
# Common finite/base verbs: walking left for a noun phrase must stop here.
_VERB_STOPS = {
    "show", "shows", "showing", "showed", "report", "reports", "reporting",
    "reported", "post", "posts", "posting", "posted", "record", "records",
    "recording", "recorded", "deliver", "delivers", "delivering",
    "delivered", "see", "sees", "seeing", "saw", "seen", "continue",
    "continues", "continuing", "continued", "remain", "remains",
    "remaining", "remained", "expect", "expects", "expecting", "expected",
    "forecast", "forecasts", "forecasting", "project", "projects",
    "projecting", "projected", "face", "faces", "facing", "faced", "cite",
    "cites", "citing", "cited", "note", "notes", "noting", "noted", "flag",
    "flags", "flagging", "flagged", "keep", "keeps", "keeping", "kept",
    "maintain", "maintains", "maintaining", "maintained", "hold", "holds",
    "holding", "held", "carry", "carries", "carrying", "carried",
    "generate", "generates", "generating", "generated", "produce",
    "produces", "producing", "produced", "drive", "drives", "driving",
    "drove", "driven", "lead", "leads", "leading", "led", "cause", "causes",
    "causing", "caused", "help", "helps", "helping", "helped", "give",
    "gives", "giving", "gave", "given", "take", "takes", "taking", "took",
    "taken", "make", "makes", "making", "made", "become", "becomes",
    "becoming", "became", "grow", "grows", "growing", "grew", "grown",
    "rise", "rises", "rising", "rose", "risen", "fall", "falls", "falling",
    "fell", "fallen", "increase", "increases", "increasing", "increased",
    "decrease", "decreases", "decreasing", "decreased", "decline",
    "declines", "declining", "declined", "gain", "gains", "gaining",
    "gained", "lose", "loses", "losing", "lost", "cut", "cuts", "cutting",
    "raise", "raises", "raising", "raised", "boost", "boosts", "boosting",
    "boosted", "reduce", "reduces", "reducing", "reduced", "lower",
    "lowers", "lowering", "lowered", "trim", "trims", "trimming",
    "trimmed", "slash", "slashes", "slashing", "slashed", "hike", "hikes",
    "hiking", "hiked", "warn", "warns", "warning", "warned", "announce",
    "announces", "announcing", "announced", "launch", "launches",
    "launching", "launched",
}
_COPULAS = {
    "is", "was", "were", "are", "be", "been", "being", "has", "have", "had",
    "will", "would", "could", "should", "may", "might", "can", "remains",
    "remained", "seems", "seemed", "looks", "looked",
}
_POST_FOLLOWERS = {
    "to", "from", "by", "on", "in", "for", "as", "after", "before", "amid",
    "at", "with", "and", "but", "while", "although", "though", "this",
    "last", "today", "yesterday", "monday", "tuesday", "wednesday",
    "thursday", "friday",
}

# Causal connectives, longest/most specific first for same-position matches.
# Temporal connectives (after/before, as a result of/following) are excluded:
# they reverse time rather than reassigning a cause.
CAUSAL_MAP = [
    ("because of", "despite"),
    ("due to", "in spite of"),
    ("driven by", "unrelated to"),
    ("led to", "coincided with"),
    ("caused", "was accompanied by"),
    ("because", "despite the fact that"),
]

_ABBREV = {
    "inc", "co", "corp", "ltd", "plc", "llc", "mr", "mrs", "ms", "dr", "st",
    "vs", "etc", "no", "u.s", "u.k", "e.g", "i.e", "a.m", "p.m",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec",
}
_MONTH_BEFORE = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s*\.?\s*$"
)


def norm_num(token: str) -> str:
    """Canonical form used by `numbers()` so a rewrite is compared like-for-like."""
    return token.replace(",", "").rstrip("%$")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Spans that tile `text` exactly, splitting after . ! ? plus whitespace.

    Abbreviation ends (Inc., U.S., Dec., ...) do not split, so a rule always
    edits a full sentence and every character outside its span is untouched.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for m in re.finditer(r"[.!?]+(?=\s+|$)", text):
        word = re.search(r"([A-Za-z.]+)$", text[start:m.start()])
        if word:
            token = word.group(1)
            if token.lower().strip(".") in _ABBREV:
                continue
            if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", token):
                continue  # initials such as J.P. or U.S
        end = m.end()
        while end < len(text) and text[end].isspace():
            end += 1
        spans.append((start, end))
        start = end
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def preserve_case(source: str, replacement: str) -> str:
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


_RX_CACHE: dict[str, re.Pattern] = {}


def _word_rx(word: str) -> re.Pattern:
    rx = _RX_CACHE.get(word)
    if rx is None:
        rx = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
        _RX_CACHE[word] = rx
    return rx


def _candidates(pattern_pairs, core: str):
    """All (start, -len, pair_index, match, replacement) in deterministic order."""
    out = []
    for idx, (pat, repl) in enumerate(pattern_pairs):
        for m in _word_rx(pat).finditer(core):
            out.append((m.start(), -len(pat), idx, m, repl))
    out.sort(key=lambda item: item[:3])
    return out


def _replace_span(text: str, a: int, b: int, new_core: str) -> str:
    seg = text[a:b]
    core = seg.rstrip()
    tail = seg[len(core):]
    return text[:a] + new_core + tail + text[b:]


def _is_index_number(before: str) -> bool:
    return bool(re.search(
        r"(?:S&P|Fortune|Nasdaq|Russell|Dow(?:\s+Jones)?)\s*$", before,
        re.IGNORECASE,
    ))


def number_is_eligible(core: str, m: re.Match) -> bool:
    start, end = m.span()
    tok = m.group(0)
    bare = tok.rstrip("%$").replace(",", "")
    if not bare or not bare.replace(".", "").isdigit():
        return False
    if re.fullmatch(r"\d{4}", bare) and 1900 <= int(bare) <= 2100:
        return False  # a year, not a quantity
    before = core[max(0, start - 28):start]
    after = core[end:end + 28]
    # Dates and clock times (2021-12-30, 12/30/2021, 10:30).
    if re.search(r"\d[-/:]$", before) or re.match(r"[-/:]\d", after):
        return False
    if re.search(_MONTH_BEFORE, before, re.IGNORECASE):
        return False
    if re.match(r"\s*(?:st|nd|rd|th)\b", after, re.IGNORECASE):
        return False
    prev = core[start - 1] if start else ""
    nxt = core[end] if end < len(core) else ""
    # Identifiers/terms: Q3, 3M, COVID-19, F-150, 10-year, 401(k).
    if prev.isalpha() or nxt.isalpha():
        return False
    if nxt == "-":
        return False
    if prev == "-" and start >= 2 and core[start - 2].isalnum():
        return False
    if re.match(r"\([A-Za-z]", after):
        return False
    if _is_index_number(before):
        return False
    # Document, product and model labels are names, not salient quantities.
    if re.search(
            r"(?:Article|Section|Rule|Chapter|Item|Note|Exhibit|Appendix|"
            r"Form|Number|No\.?|Series|Model|Version|Windows|iPhone|iPad|"
            r"Galaxy)\s*$",
            before, re.IGNORECASE):
        return False
    return True


def change_number(tok: str) -> str | None:
    """Return a ~10% larger version of `tok` in the same style, or None."""
    suffix = ""
    core = tok
    if core.endswith("%"):
        suffix, core = "%", core[:-1]
    elif core.endswith("$"):
        suffix, core = "$", core[:-1]
    if not core or not re.fullmatch(r"[\d,]*\.?\d+", core):
        return None
    try:
        value = float(core.replace(",", ""))
    except ValueError:
        return None
    commas = "," in core
    decimals = len(core.split(".")[1]) if "." in core else 0
    new = value * 1.1
    if new == value:
        new = value + (0.1 if "." in core and suffix != "%" else 1.0)
    if "." not in core and suffix != "%":
        iv = int(round(new))
        if iv == int(round(value)):
            iv += 1
        body = f"{iv:,}" if commas else str(iv)
    elif decimals > 0:
        body = None
        for d in (decimals, decimals + 1, decimals + 2):
            cand = f"{new:,.{d}f}" if commas else f"{new:.{d}f}"
            if cand != core:
                body = cand
                break
        if body is None:
            return None
    else:
        cand = f"{new:.1f}"
        if cand.endswith(".0"):
            cand = cand[:-2]
        if cand == core:
            cand = f"{new:.2f}"
        body = cand
    out = body + suffix
    return out if out != tok else None


def _rule_numerical(text: str) -> tuple[str | None, str | None]:
    existing = numbers(text)
    for a, b in split_sentences(text):
        core = text[a:b].rstrip()
        for m in NUM.finditer(core):
            if not number_is_eligible(core, m):
                continue
            new_tok = change_number(m.group(0))
            if not new_tok:
                continue
            old_norm, new_norm = norm_num(m.group(0)), norm_num(new_tok)
            if new_norm == old_norm or new_norm in existing:
                continue  # the rewrite must add a number the text did not have
            new_core = core[:m.start()] + new_tok + core[m.end():]
            return _replace_span(text, a, b, new_core), None
    return None, "no_number"


def _updown_is_directional(core: str, m: re.Match) -> bool:
    """'up'/'down' must be a direction, not the particle of a phrasal verb."""
    prev = re.search(r"([A-Za-z]+)\s*$", core[:m.start()])
    if prev and prev.group(1).lower() in {
            "is", "was", "were", "are", "be", "been", "being",
            "went", "moved", "trended", "edged", "traded", "closed"}:
        return True
    rest = core[m.end():]
    nxt = re.match(r"\s*([A-Za-z0-9$%][A-Za-z0-9$%.,-]*)", rest)
    if not nxt:
        return True  # sentence-final "shares were up."
    word = nxt.group(1)
    if word[0].isdigit() or word[0] in "$%":
        return True
    return word.lower() in {"from", "sharply", "slightly", "modestly", "marginally"}


def _rule_flipping(text: str) -> tuple[str | None, str | None]:
    pairs = FLIP_PAIRS + [(b, a) for a, b in FLIP_PAIRS]
    for a, b in split_sentences(text):
        core = text[a:b].rstrip()
        for _start, _neg_len, _idx, m, repl in _candidates(pairs, core):
            src = m.group(0)
            if src.lower() in ("up", "down") and not _updown_is_directional(core, m):
                continue  # "coming up with", "up to $5m", "up for sale"
            new_core = core[:m.start()] + preserve_case(src, repl) + core[m.end():]
            if new_core != core:
                return _replace_span(text, a, b, new_core), None
    return None, "no_flip_cue"


def _prev_word(text: str, pos: int) -> str:
    m = re.search(r"([A-Za-z][A-Za-z'-]*)\s+$", text[:pos])
    return m.group(1).lower() if m else ""


def _already_intensified(core: str, start: int, end: int) -> bool:
    if _prev_word(core, start) in _ADJACENT_BLOCKERS:
        return True
    nxt = re.match(r"\s*([A-Za-z][A-Za-z'-]*)", core[end:])
    return bool(nxt and nxt.group(1).lower() in _ADJACENT_BLOCKERS)


def _noun_numeric_next(core: str, m: re.Match) -> bool:
    nxt = re.match(r"\s*([A-Za-z0-9$%][A-Za-z0-9$%.,'-]*)", core[m.end():])
    return bool(nxt and (nxt.group(1)[0].isdigit() or nxt.group(1)[0] in "$%"))


def _prev_token_is_numeric(core: str, pos: int) -> bool:
    return bool(re.search(
        r"(?:\$?[0-9][0-9,.]*(?:\s*(?:%|percent|points?|billion|million|"
        r"trillion))?)\s+$", core[:pos], re.IGNORECASE))


def _shift_number_start(core: str, pos: int) -> int:
    """Place an adjective before a leading quantity: 'robust 12.5% growth'."""
    m = re.search(
        r"(\$?[0-9][0-9,.]*(?:\s*(?:%|percent|points?|billion|million|"
        r"trillion))?)\s+$", core[:pos], re.IGNORECASE)
    return m.start() if m else pos


def _noun_insert_pos(core: str, m: re.Match) -> int | None:
    """Natural pre-modifier slot for a noun cue, walking left over modifiers."""
    after = core[m.end():]
    nxt = re.match(r"\s*([A-Za-z0-9$%][A-Za-z0-9$%.,'-]*)", after)
    if nxt:
        word = nxt.group(1)
        if word[0].isdigit() or word[0] in "$%":
            return None  # "solid gain 4%" reads badly
        if word.lower() in _COPULAS:
            return None  # "demand is strong": intensify "strong" instead
    pos = m.start()
    for _ in range(3):
        wm = re.search(r"([A-Za-z][A-Za-z'-]*)\s+$", core[:pos])
        if not wm:
            break
        word = wm.group(1)
        low = word.lower()
        if low in _NOUN_BLOCK:
            return None  # phrase already carries stance: "negative growth"
        if low in ALL_INTENSIFIERS:
            return None  # the phrase already carries an intensifier
        if low in _NOUN_HEADS or low in _VERB_STOPS or low in _COPULAS:
            break
        if "'" in word:
            break  # possessive: stop after it
        if low.endswith("ed") or low.endswith("ing"):
            break
        if low.endswith("s") and not low.endswith("ss") and low not in _PLURAL_MODIFIERS:
            break  # "hurts competition": the previous word is a verb
        if word != low:
            # A proper-noun modifier belongs to the phrase: "strong iPhone
            # sales", "severe Omicron-driven disruptions".
            pos = wm.start()
            break
        pos = wm.start()
    if pos == m.start():
        pos = _shift_number_start(core, pos)  # "robust 5% growth"
    if _prev_word(core, pos) in _ADJACENT_BLOCKERS:
        return None
    return pos


def _verb_is_pre(core: str, m: re.Match, placement: str) -> bool:
    if placement == "pre":
        return True
    if placement == "post":
        return False
    nxt = re.match(r"\s*([A-Za-z0-9$%][A-Za-z0-9$%.,'-]*)", core[m.end():])
    if not nxt:
        return False  # sentence-final: "shares rose sharply."
    word = nxt.group(1)
    if word[0].isdigit() or word[0] in "$%":
        return True  # "sharply rose 4%" beats "rose sharply 4%"
    return word.lower() not in _POST_FOLLOWERS


def _insert_intensifier(core: str, pos: int, intensifier: str, *, post: bool,
                        source: str) -> str:
    if post:
        token = intensifier.upper() if source.isupper() else intensifier
        return core[:pos] + " " + token + core[pos:]
    prefix = core[:pos]
    at_start = not prefix.strip(" \t\n\"'“”‘’([{")
    if source.isupper():
        token = intensifier.upper()
    elif at_start:
        token = intensifier[:1].upper() + intensifier[1:]
    else:
        token = intensifier
    return core[:pos] + token + " " + core[pos:]


_INTENSIFIER_RX = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(_SENTENCE_MODIFIERS,
                                                     key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)


def _has_intensifier(text: str) -> bool:
    return bool(_INTENSIFIER_RX.search(text))


def _rule_sentiment(text: str) -> tuple[str | None, str | None]:
    for a, b in split_sentences(text):
        core = text[a:b].rstrip()
        best = None
        for idx, (cue, intensifier, kind, placement) in enumerate(SENTIMENT_CUES):
            for m in _word_rx(cue).finditer(core):
                if ((m.start() > 0 and core[m.start() - 1] == "-")
                        or core[m.end():m.end() + 1] == "-"):
                    continue  # part of a hyphenated compound: recession-resistant
                if _already_intensified(core, m.start(), m.end()):
                    continue  # never stack two intensifiers
                if (kind == "adj" and cue in _COMPARATIVE_ADJ
                        and _prev_token_is_numeric(core, m.start())):
                    continue  # "3% higher" already carries its comparison
                if kind == "noun":
                    if m.group(0)[:1].isupper() and m.start() > 0:
                        continue  # proper name: "Trend Aggregation Growth ETF"
                    blocked = _NOUN_FOLLOW_BLOCK.get(cue)
                    if blocked:
                        nxt_word = re.match(r"\s*([A-Za-z]+)", core[m.end():])
                        if (nxt_word
                                and nxt_word.group(1).lower() in blocked):
                            continue  # "competition watchdog" is a regulator
                    allowed = _NOUN_FOLLOW_ALLOW.get(cue)
                    if allowed:
                        nxt_word = re.match(r"\s*([A-Za-z]+)", core[m.end():])
                        if nxt_word is None:
                            if cue in {"cash", "financial", "equity"}:
                                continue
                        elif nxt_word.group(1).lower() not in allowed:
                            continue  # "cash dividend", "investment bank"
                    pre_blocked = _NOUN_PREV_BLOCK.get(cue)
                    if pre_blocked:
                        window = core[max(0, m.start() - 32):m.start()].lower()
                        if any(re.search(rf"\b{re.escape(v)}\b", window)
                               for v in pre_blocked):
                            continue  # "cut its dividend", "anonymous sources"
                    if cue in _STRICT_NOUN_CUES:
                        pos = _shift_number_start(core, m.start())
                        prev = _prev_word(core, pos)
                        if prev and prev not in _NOUN_HEADS:
                            continue  # "shares decline" is a verb, not a noun
                        if _noun_numeric_next(core, m):
                            continue
                    else:
                        pos = _noun_insert_pos(core, m)
                        if pos is None:
                            continue
                elif kind == "verb":
                    pos = m.start() if _verb_is_pre(core, m, placement) else m.end()
                else:
                    pos = m.start()
                key = (m.start(), -len(cue), idx)
                if best is None or key < best[0]:
                    best = (key, m, intensifier, kind, pos)
        if best is None:
            continue
        _, m, intensifier, kind, pos = best
        new_core = _insert_intensifier(
            core, pos, intensifier,
            post=(kind == "verb" and pos == m.end()),
            source=m.group(0),
        )
        if new_core != core:
            return _replace_span(text, a, b, new_core), None
    return None, "no_sentiment_cue"


def _rule_causal(text: str) -> tuple[str | None, str | None]:
    for a, b in split_sentences(text):
        core = text[a:b].rstrip()
        for _start, _neg_len, _idx, m, repl in _candidates(CAUSAL_MAP, core):
            new_core = core[:m.start()] + preserve_case(m.group(0), repl) + core[m.end():]
            if new_core != core:
                return _replace_span(text, a, b, new_core), None
    return None, "no_causal_cue"


RULES = {
    "numerical": _rule_numerical,
    "flipping": _rule_flipping,
    "sentiment": _rule_sentiment,
    "causal": _rule_causal,
}


def manipulate(category: str, text: str) -> tuple[str | None, str | None]:
    """Apply one category rule to the first cue-bearing sentence.

    Returns (rewrite, None) on success or (None, reject_reason) when the
    paragraph has no usable cue. Every character outside the edited sentence
    span is preserved byte-for-byte.
    """
    return RULES[category](text)


def generate_rules_pair(category: str, row: dict) -> dict:
    """Build one record synchronously with the deterministic rule set."""
    rid = pair_id(category, row)
    original = row["original"]
    rewrite, reason = manipulate(category, original)
    if rewrite is None:
        checks = constraints(category, original, original)
        checks["reject_reason"] = reason
        rec = {
            "id": rid, "category": category, "ticker": row["ticker"],
            "date": row["date"], "source_file": row["source_file"],
            "source_row": row["source_row"], "original": original,
            "perturbed": original,
            "generator_model": RULES_MODEL, "generator_requested": RULES_MODEL,
            "checks": checks, "accepted": False, "attempts": 1,
            "latency_s": 0.0, "completion_tokens": 0,
        }
        return {"id": rid, "category": category, "ok": True, "rec": rec}
    checks = constraints(category, original, rewrite)
    is_ok = accepted(checks)
    if not is_ok:
        if not checks["len_ok"]:
            checks["reject_reason"] = "constraint:len_ratio"
        elif not checks["minimal_ok"]:
            checks["reject_reason"] = "constraint:token_jaccard"
        elif category == "numerical":
            checks["reject_reason"] = "constraint:numbers_changed"
        else:
            checks["reject_reason"] = "constraint:numbers_preserved"
    rec = {
        "id": rid, "category": category, "ticker": row["ticker"],
        "date": row["date"], "source_file": row["source_file"],
        "source_row": row["source_row"], "original": original,
        "perturbed": rewrite,
        "generator_model": RULES_MODEL, "generator_requested": RULES_MODEL,
        "checks": checks, "accepted": is_ok, "attempts": 1,
        "latency_s": 0.0, "completion_tokens": 0,
    }
    return {"id": rid, "category": category, "ok": True, "rec": rec}


def confirmation_pairs(existing: list[dict], per_category: int = 100) -> list[dict]:
    """One frozen transfer set: unused tickers/texts, unchanged edits, bounded ticker share."""
    used_tickers = {p['ticker'] for p in existing}
    used_text = {' '.join(p['original'].lower().split()) for p in existing}
    corpus = [r for r in read_cmin() if r['ticker'] not in used_tickers
              and ' '.join(r['original'].lower().split()) not in used_text]
    corpus.sort(key=lambda r: hashlib.sha256(('confirmation-261106:' + r['hash']).encode()).hexdigest())
    counts = Counter()
    ticker_counts = Counter()
    result = []
    for row in corpus:
        text_key = ' '.join(row['original'].lower().split())
        if text_key in used_text:
            continue
        for category in sorted(CATEGORIES, key=lambda c: (counts[c], CATEGORIES.index(c))):
            if counts[category] >= per_category or ticker_counts[(category, row['ticker'])] >= 5:
                continue
            record = generate_rules_pair(category, row)['rec']
            if not record['accepted']:
                continue
            result.append(record)
            counts[category] += 1
            ticker_counts[(category, row['ticker'])] += 1
            used_text.add(text_key)
            break
        if all(counts[c] == per_category for c in CATEGORIES):
            return result
    raise ValueError(f'insufficient unused corpus coverage: {dict(counts)}')


def load_progress(path: Path) -> tuple[set[str], dict[str, int], set[str], int]:
    """Read an existing output file: ids seen, accepted per category, row prefixes."""
    done: set[str] = set()
    per_cat = {c: 0 for c in CATEGORIES}
    used_prefixes: set[str] = set()
    records = 0
    if not path.exists():
        return done, per_cat, used_prefixes, records
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a line truncated by a hard stop
        rid = rec.get("id")
        if not rid:
            continue
        done.add(rid)
        records += 1
        used_prefixes.add(rid.rsplit("-", 1)[-1])
        cat = rec.get("category")
        if rec.get("accepted") and cat in per_cat:
            per_cat[cat] += 1
    return done, per_cat, used_prefixes, records


def choose_category(
    per_cat: dict[str, int],
    n: int,
    queues: dict[str, deque],
    used_rows: set[str],
    pending: dict[str, int],
) -> str | None:
    """Fewest ACCEPTED pairs first; in-flight work breaks ties.

    Only categories below target with an unused corpus candidate are eligible,
    so a category whose corpus is exhausted stops holding the others back.
    """
    for q in queues.values():
        while q and q[0]["hash"] in used_rows:
            q.popleft()
    best: tuple[tuple[int, int, int], str] | None = None
    for cat in CATEGORIES:
        pending_n = pending.get(cat, 0)
        # Accepted + in flight cannot exceed the target, or two concurrent
        # successes would overshoot it after a rejection.
        if per_cat[cat] + pending_n >= n or not queues[cat]:
            continue
        key = (per_cat[cat], pending_n, CATEGORIES.index(cat))
        if best is None or key < best[0]:
            best = (key, cat)
    return None if best is None else best[1]


def take_row(category: str, queues: dict[str, deque], used_rows: set[str],
             done: set[str]) -> dict | None:
    q = queues[category]
    while q:
        row = q.popleft()
        if row["hash"] in used_rows:
            continue
        used_rows.add(row["hash"])
        if pair_id(category, row) in done:
            continue
        return row
    return None


def generate_pair(category: str, row: dict, *, gen_base: str, gen_key: str,
                  gen_model: str, timeout: int) -> dict:
    """One generator call. Runs in a worker thread; returns a rec or a failure."""
    rid = pair_id(category, row)
    prompt = f"{INSTRUCTIONS[category]}\n\nParagraph:\n\"\"\"\n{row['original']}\n\"\"\""
    started = time.time()
    try:
        res = llm_client.chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0.7, max_tokens=700, reasoning_effort="none",
            timeout=timeout, base=gen_base, key=gen_key, model=gen_model,
        )
    except llm_client.ChatError as exc:
        return {"id": rid, "category": category, "ok": False, "error": str(exc),
                "latency_s": round(time.time() - started, 2)}
    latency = round(time.time() - started, 2)
    rewrite = (res.get("text") or "").strip().strip('"').strip()
    if not rewrite:
        return {"id": rid, "category": category, "ok": False,
                "error": "empty rewrite", "latency_s": latency}
    usage = res.get("usage") or {}
    checks = constraints(category, row["original"], rewrite)
    rec = {
        "id": rid, "category": category, "ticker": row["ticker"], "date": row["date"],
        "source_file": row["source_file"], "source_row": row["source_row"],
        "original": row["original"], "perturbed": rewrite,
        "generator_model": res.get("model") or gen_model,
        "generator_requested": gen_model,
        "checks": checks,
        "accepted": accepted(checks),
        "attempts": int(res.get("attempts") or 1),
        "latency_s": latency,
        "completion_tokens": usage.get("completion_tokens"),
    }
    return {"id": rid, "category": category, "ok": True, "rec": rec}


def append_build_log(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def resolve_out_path(args) -> Path:
    if args.out:
        return Path(args.out)
    return PAIRS.with_name("pairs.dry.jsonl") if args.dry_run else PAIRS


def run_rules(args) -> None:
    """Synchronous rule-based build: same files, ids, keys and checks as the LLM path."""
    corpus = read_cmin(args.files)
    random.Random(args.seed).shuffle(corpus)
    if args.dry_run:
        print(f"corpus usable paragraphs: {len(corpus)}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out_path = resolve_out_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUTDIR / "build_log.jsonl"

    needs_newline = False
    if out_path.exists() and out_path.stat().st_size:
        with out_path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            needs_newline = fh.read(1) != b"\n"

    done, per_cat, used_prefixes, resumed_records = load_progress(out_path)
    resumed_accepted = sum(per_cat.values())
    used_rows = {r["hash"] for r in corpus if r["hash"][:10] in used_prefixes}
    queues = {c: deque(r for r in corpus if r["hash"] not in used_rows) for c in CATEGORIES}

    started_all = time.time()
    trials = accepted_n = rejected_n = 0
    models_seen: Counter[str] = Counter()
    stop_reason: str | None = None
    try:
        with out_path.open("a", encoding="utf-8") as fh:
            if needs_newline:
                fh.write("\n")
            while True:
                if all(per_cat[c] >= args.n for c in CATEGORIES):
                    stop_reason = "target_reached"
                    break
                if trials >= args.max_calls:
                    stop_reason = "max_calls"
                    break
                cat = choose_category(per_cat, args.n, queues, used_rows, {})
                if cat is None:
                    stop_reason = ("target_reached"
                                   if all(per_cat[c] >= args.n for c in CATEGORIES)
                                   else "corpus_exhausted")
                    break
                row = take_row(cat, queues, used_rows, done)
                if row is None:
                    continue
                trials += 1
                rec = generate_rules_pair(cat, row)["rec"]
                models_seen[rec["generator_model"]] += 1
                if rec["accepted"]:
                    accepted_n += 1
                    per_cat[cat] += 1
                else:
                    rejected_n += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if args.dry_run:
                    print(f"\n[{rec['id']}] cat={cat} accepted={rec['accepted']} {rec['checks']}")
                    print("  ORIG:", rec["original"])
                    print("  REWR:", rec["perturbed"])
    finally:
        append_build_log(log_path, {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "requested_model": RULES_MODEL,
            "actual_models": dict(models_seen),
            "calls_attempted": 0,
            "accepted": accepted_n,
            "rejected": rejected_n,
            "failures": 0,
            "last_error": None,
            "per_category_accepted": dict(per_cat),
            "resumed_records": resumed_records,
            "resumed_accepted": resumed_accepted,
            "stop_reason": stop_reason,
            "elapsed_s": round(time.time() - started_all, 2),
            "n_target": args.n,
            "concurrency": 1,
            "max_calls": args.max_calls,
            "max_consecutive_failures": args.max_consecutive_failures,
            "dry_run": args.dry_run,
            "output": str(out_path),
        })

    print(f"accepted={accepted_n} rejected={rejected_n} failures=0 calls=0 "
          f"per_category={per_cat} total_accepted={sum(per_cat.values())} "
          f"stop={stop_reason} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="accepted pairs per category")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--files", type=int, default=None, help="limit CMIN files scanned")
    ap.add_argument("--concurrency", type=int, default=6, help="parallel generator calls")
    ap.add_argument("--max-calls", type=int, default=4000, help="stop after this many calls")
    ap.add_argument("--max-consecutive-failures", type=int, default=40,
                    help="stop on a dead endpoint (0 disables)")
    ap.add_argument("--timeout", type=int, default=180, help="per-request timeout (s)")
    ap.add_argument("--generator", choices=["llm", "rules"], default="llm",
                    help="llm = API generator; rules = deterministic offline edits")
    ap.add_argument("--out", type=Path, default=None, help="override output JSONL path")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.generator == "rules":
        run_rules(args)
        return

    paths.load_env()
    gen_base = os.environ.get("GEN_BASE_URL")
    gen_key = os.environ.get("GEN_API_KEY")
    gen_model = os.environ.get("GEN_MODEL", "")
    if not (gen_base and gen_key and gen_model):
        raise SystemExit("missing GEN_BASE_URL / GEN_API_KEY / GEN_MODEL in .env")

    corpus = read_cmin(args.files)
    random.Random(args.seed).shuffle(corpus)
    if args.dry_run:
        print(f"corpus usable paragraphs: {len(corpus)}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out_path = resolve_out_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUTDIR / "build_log.jsonl"

    # A hard stop can leave a partial final line; make the append safe.
    needs_newline = False
    if out_path.exists() and out_path.stat().st_size:
        with out_path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            needs_newline = fh.read(1) != b"\n"

    done, per_cat, used_prefixes, resumed_records = load_progress(out_path)
    resumed_accepted = sum(per_cat.values())
    used_rows = {r["hash"] for r in corpus if r["hash"][:10] in used_prefixes}
    queues = {c: deque(r for r in corpus if r["hash"] not in used_rows) for c in CATEGORIES}

    started_all = time.time()
    calls = accepted_n = rejected_n = failures = consecutive_failures = 0
    models_seen: Counter[str] = Counter()
    last_error: str | None = None
    stop_reason: str | None = None
    try:
        with out_path.open("a", encoding="utf-8") as fh, \
                ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            if needs_newline:
                fh.write("\n")
            futures: dict = {}
            pending = {c: 0 for c in CATEGORIES}
            while True:
                while len(futures) < max(1, args.concurrency) and stop_reason is None:
                    if all(per_cat[c] >= args.n for c in CATEGORIES):
                        stop_reason = "target_reached"
                        break
                    if calls >= args.max_calls:
                        stop_reason = "max_calls"
                        break
                    if (args.max_consecutive_failures > 0
                            and consecutive_failures >= args.max_consecutive_failures):
                        stop_reason = "endpoint_failure"
                        break
                    cat = choose_category(per_cat, args.n, queues, used_rows, pending)
                    if cat is None:
                        if futures:
                            break  # every remaining slot is already in flight
                        stop_reason = ("target_reached"
                                       if all(per_cat[c] >= args.n for c in CATEGORIES)
                                       else "corpus_exhausted")
                        break
                    row = take_row(cat, queues, used_rows, done)
                    if row is None:
                        continue
                    futures[pool.submit(
                        generate_pair, cat, row, gen_base=gen_base, gen_key=gen_key,
                        gen_model=gen_model, timeout=args.timeout,
                    )] = (cat, row)
                    pending[cat] += 1
                    calls += 1
                if not futures:
                    break
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for fut in finished:
                    cat, row = futures.pop(fut)
                    pending[cat] -= 1
                    try:
                        result = fut.result()
                    except Exception as exc:  # worker crash: count, keep going
                        failures += 1
                        consecutive_failures += 1
                        last_error = f"{type(exc).__name__}: {exc}"
                        if failures == 1 or failures % 20 == 0:
                            print(f"  gen fail [{pair_id(cat, row)}] "
                                  f"({failures} failures): {last_error}")
                        continue
                    if not result["ok"]:
                        failures += 1
                        consecutive_failures += 1
                        last_error = result["error"]
                        if failures == 1 or failures % 20 == 0:
                            print(f"  gen fail [{result['id']}] "
                                  f"({failures} failures): {result['error']}")
                        continue
                    rec = result["rec"]
                    consecutive_failures = 0
                    models_seen[rec["generator_model"]] += 1
                    if rec["accepted"]:
                        accepted_n += 1
                        per_cat[cat] += 1
                    else:
                        rejected_n += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if args.dry_run:
                        print(f"\n[{rec['id']}] cat={cat} accepted={rec['accepted']} {rec['checks']}")
                        print("  ORIG:", row["original"][:200])
                        print("  REWR:", rec["perturbed"][:200])
    except BaseException as exc:
        stop_reason = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        append_build_log(log_path, {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "requested_model": gen_model,
            "actual_models": dict(models_seen),
            "calls_attempted": calls,
            "accepted": accepted_n,
            "rejected": rejected_n,
            "failures": failures,
            "last_error": last_error,
            "per_category_accepted": dict(per_cat),
            "resumed_records": resumed_records,
            "resumed_accepted": resumed_accepted,
            "stop_reason": stop_reason,
            "elapsed_s": round(time.time() - started_all, 2),
            "n_target": args.n,
            "concurrency": args.concurrency,
            "max_calls": args.max_calls,
            "max_consecutive_failures": args.max_consecutive_failures,
            "dry_run": args.dry_run,
            "output": str(out_path),
        })

    print(f"accepted={accepted_n} rejected={rejected_n} failures={failures} calls={calls} "
          f"per_category={per_cat} total_accepted={sum(per_cat.values())} "
          f"stop={stop_reason} -> {out_path}")


if __name__ == "__main__":
    main()
