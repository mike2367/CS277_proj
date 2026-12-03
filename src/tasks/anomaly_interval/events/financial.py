"""Frozen title-only owner-subject financial-event feature panel; no fitting."""
import re

import numpy as np
import pandas as pd

from src.utils.paths import REPO


CHANNELS = ("preview", "schedule", "completed_neutral", "completed_beat", "completed_miss",
            "eps_present", "consensus_present", "unknown")
FINANCE = re.compile(r"\b(?:earnings?|eps|earnings\s+per\s+share|financial\s+results?|quarter(?:ly)?\s+(?:results?|report)|q[1-4]\s+(?:earnings|results?))\b", re.I)
PREVIEW = re.compile(r"\b(?:preview|ahead of|before|into|expected|estimate(?:s)?|coming|what to watch|to report|will report)\b", re.I)
SCHEDULE = re.compile(r"\b(?:announces?\s+(?:date|webcast|conference|call)|sets?\s+(?:date|webcast)|to report)\b", re.I)
BEAT = re.compile(r"\b(?:beat(?:s)?|topped?|above estimates?|better than expected)\b", re.I)
MISS = re.compile(r"\b(?:miss(?:es|ed)?|fell short|below estimates?|weaker than expected)\b", re.I)
EPS = re.compile(r"\b(?:eps|earnings\s+per\s+share|diluted\s+earnings\s+per\s+share)\b[^$\d]{0,20}\$?[0-9]+(?:\.[0-9]+)?", re.I)
CONSENSUS = re.compile(r"\b(?:consensus|estimate(?:s)?|expected)\b[^$\d]{0,24}\$?[0-9]+(?:\.[0-9]+)?", re.I)


def aliases(tickers):
    root = REPO / "data" / "CMIN-Dataset" / "CMIN-US" / "news" / "raw"; result = {}
    for ticker in tickers:
        name = pd.read_csv(root / (str(ticker) + ".csv"), sep="\t", usecols=["name"], nrows=5, engine="python").name.dropna().iloc[0]
        core = re.sub(r"\b(inc|corp|corporation|ltd|llc|plc|co|company|group|holdings?|sa|nv|ag)\b\.?", "", str(name), flags=re.I).strip(" .,")
        values = {str(ticker)}
        if len(core) >= 4: values.add(core)
        if len(core.split()) > 1 and len(core.split()[0]) >= 5: values.add(core.split()[0])
        result[str(ticker)] = tuple(sorted((value for value in values if len(value) >= 3), key=lambda value: (-len(value), value.lower())))
    return result


def owner_pattern(names):
    lookup = {alias.lower(): ticker for ticker, values in names.items() for alias in values}
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(alias) for alias in sorted(lookup, key=len, reverse=True)) + r")(?![A-Za-z0-9])", re.I), lookup


def classify_title(title, ticker, names, pattern=None, lookup=None):
    """Return fixed channel counts from title grammar, never outcome values."""
    hits = list(FINANCE.finditer(title)); mentions = []
    if pattern is None: pattern, lookup = owner_pattern(names)
    for match in pattern.finditer(title):
        name = match.group(1); mentions.append((match.start(), match.end(), lookup[name.lower()], name))
    if not hits or not mentions: return None
    subject = []
    for start, end, known_ticker, name in mentions:
        clause_end = min([point for point in (title.find(";", end), title.find(":", end), title.find(".", end)) if point >= 0] or [len(title)])
        clause = title[end:clause_end]
        possessive = bool(re.match(r"\s*(?:'s|’s)\b", clause, re.I))
        direct = bool(re.match(r"\s*(?:\([^)]*\)\s*)?(?:reports?|reported|announces?|posted|posts|beats?|miss(?:es|ed)?)\b", clause, re.I))
        for hit in hits:
            distance = max(start, hit.start()) - min(end, hit.end())
            if distance <= 55 and (possessive or direct): subject.append((distance, known_ticker, name, start, end, hit))
    values = np.zeros(len(CHANNELS), dtype=np.float32)
    own = [item for item in subject if item[1] == ticker]
    if not own:
        values[-1] = 1
        return values
    distance, _, _, start, end, hit = min(own, key=lambda item: item[0])
    competitors = [item for item in subject if item[1] != ticker and item[5].span() == hit.span() and item[0] <= distance]
    if competitors:
        values[-1] = 1
        return values
    clause_start = max(title.rfind(";", 0, start), title.rfind(":", 0, start), title.rfind(".", 0, start)) + 1
    clause = title[clause_start:min([point for point in (title.find(";", end), title.find(":", end), title.find(".", end)) if point >= 0] or [len(title)])]
    if BEAT.search(clause): values[3] = 1
    elif MISS.search(clause): values[4] = 1
    elif SCHEDULE.search(clause): values[1] = 1
    elif PREVIEW.search(clause): values[0] = 1
    elif re.search(r"\b(?:reports?|reported|announces?\s+financial\s+results|posted|posts)\b", clause, re.I): values[2] = 1
    else: values[-1] = 1
    if not values[-1]: values[5] = bool(EPS.search(clause)); values[6] = bool(CONSENSUS.search(clause))
    return values


def full_panel(ledger, calendar, tickers):
    names = aliases(tickers)
    pattern, lookup = owner_pattern(names)
    trigger = re.compile(r"\b(?:earnings?|eps|earnings\s+per\s+share|quarterly\s+(?:results?|report)|financial\s+results?|(?:q[1-4]|first|second|third|fourth)[\s-]*quarter\s+(?:results?|report))\b", re.I)
    counts = np.zeros((len(tickers), len(calendar)), np.int32)
    typed = np.zeros((*counts.shape, len(CHANNELS)), np.float32)
    reports = np.zeros(counts.shape, np.float32)
    owners = {str(ticker): i for i, ticker in enumerate(tickers)}
    for row in ledger.itertuples(index=False):
        stock, day, title = owners[str(row.ticker)], int(row.aligned_date_pos), str(row.title)
        counts[stock, day] += 1
        value = classify_title(title, str(row.ticker), names, pattern, lookup)
        if value is not None:
            typed[stock, day] += value
        mentions = [m for alias in names[str(row.ticker)] for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", title, re.I)]
        reports[stock, day] += any(max(a.start(), b.start()) - min(a.end(), b.end()) <= 80 for a in mentions for b in trigger.finditer(title))
    return counts, np.log1p(typed), reports
