"""Phase 1.3: structured event extraction e_i = (k_i, A_i, M_i, t_i).

Fresh implementation for the anomaly_interval module (the demo scripts were
a prototype and are not reused). Schema follows proposal §3.1 and
docs/proposals/Event-Driven_AIVP_Proposal.md:

  k_i  20-class letter-coded taxonomy (C=earnings/guidance, M=M&A,
       R=macro/regulation/litigation, K=analyst, F=financing,
       G=governance, O=operational, P=product; Z0=Other).
       High-precision title rules, priority first-match. LLM/weak-
       supervision rungs of the fallback chain are future work.
  A_i  owner ticker + cross-mentioned companies via an alias dictionary
       built from all 110 name columns; BOTH word boundaries enforced
       (substring traps like Pi"xel"->XEL are excluded by construction).
  M_i  numeric attributes parsed from the title: percent moves and USD
       amounts normalised to $bn.
  S_i  scope firm/sector/market;  C_i  rule-strength confidence in (0.1,0.9].
"""
from __future__ import annotations

import glob
import json
import os
import re

import pandas as pd

from .config import Cfg, load

TAXONOMY: list[tuple[str, str, str]] = [
    ("C1", "Earnings",   r"beats?|tops? .{0,20}(estimate|expectation)|better-than-expected|profit (rises|jumps|surge)"),
    ("C2", "Earnings",   r"miss(es|ed)?|falls? short|disappoint|profit (falls|drops|declines|slumps)|loss (widens|grows)"),
    ("C3", "Earnings",   r"\bearnings?\b|\beps\b|quarterly results|\bq[1-4]\b.{0,30}(results|report)|\brevenue\b"),
    ("C4", "Guidance",   r"raises? .{0,25}(guidance|outlook|forecast)|boosts? .{0,20}(guidance|outlook)|upped .{0,10}guidance|hikes? .{0,20}forecast"),
    ("C5", "Guidance",   r"(cuts?|lowers?|trims?|slashes?) .{0,25}(guidance|outlook|forecast)|warns? .{0,25}(profit|revenue|earnings|sales)|profit warning"),
    ("C6", "Guidance",   r"guidance|outlook|forecast"),
    ("M1", "M&A",        r"to (acquire|buy)|buys? .{0,20}(stake|unit|business)|takeover (bid|offer)|merger .{0,20}(agreement|deal)|\$[\d.]+ (billion|million) (deal|takeover|acquisition)"),
    ("M2", "M&A",        r"stake|spin-?off|\bsell(s|ing)?\b.{0,25}(unit|business|division|stake)|\bipo\b|spac"),
    ("M3", "M&A",        r"merger|acquisition|takeover|buyout|\bdeals?\b"),
    ("R1", "Macro/Reg",  r"\bfed\b|fomc|rate (hike|cut)|interest rates?|inflation|\bcpi\b|jobs report|payrolls|treasury|stimulus|monetary policy"),
    ("R2", "Macro/Reg",  r"\bsec\b|antitrust|\bftc\b|\bdoj\b|regulat\w+|tariff|sanction|congress|white house|biden|trump|\beu\b.{0,20}(fine|probe|regulat)"),
    ("R3", "Litigation", r"lawsuit|\bsue[sd]?\b|\bsuing\b|class action|settlement|\bcourt\b|judge (rules|ruling)|legal battle|lead plaintiff"),
    ("K1", "Analyst",    r"upgrades?\b|upgraded to|raised to (buy|overweight|outperform)|initiates? .{0,20}(buy|outperform)"),
    ("K2", "Analyst",    r"downgrades?\b|downgraded to|cut to (sell|underweight|underperform)|initiates? .{0,20}(sell|underperform)"),
    ("K3", "Analyst",    r"price target|\bpt\b .{0,15}(raised|cut|hiked)|analysts? (say|expect|see)"),
    ("F1", "Financing",  r"dividend|buyback|repurchase|buy[- ]back"),
    ("F2", "Financing",  r"\boffering\b|share sale|notes? (sale|offering)|bond (sale|offering)|debt (deal|sale)|stock split|share split|\bsplit\b"),
    ("G1", "Management", r"\bceos?\b|\bcfos?\b|\bcoos?\b|chief .{0,20}(officer|executive)|resigns?|steps? down|appoints?|names? .{0,15}ceo|board of directors"),
    ("O1", "Operational",r"layoffs?|job cuts?|\bstrike\b|factory|plant (closure|shutdown)|production (halt|cut|ramp)|supply chain|deliveries"),
    ("O2", "Operational",r"recall|grounding|\bhalt|outage|data breach|cyberattack|hack"),
    ("P1", "Product",    r"launch|unveils?|releases? .{0,20}(iphone|model|chip|service|platform|app)|rolls? out|\bfda\b approv\w+|approv\w+ .{0,15}\bfda\b"),
]
COMPILED = [(c, f, re.compile(p, re.I)) for c, f, p in TAXONOMY]

_STOP = r"\b(inc|corp|corporation|ltd|llc|plc|co|company|group|holdings?|sa|nv|ag)\b\.?"
_SECTOR_RE = re.compile(r"\b(banks?|banking|semiconductors?|chipmakers?|tech stocks|technology sector|"
                        r"energy stocks|oil (stocks|prices|market)|airlines?|automakers?|carmakers?|"
                        r"retailers?|pharma|biotech|health ?care stocks|utilities|real estate stocks|"
                        r"miners?|mining)\b", re.I)
_MARKET_RE = re.compile(r"wall street|s&p ?500|dow jones|nasdaq|stock market|u\.s\. stocks|global stocks|"
                        r"\bfed\b|fomc|u\.s\. economy|treasury|market rout|sell-?off", re.I)
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_USD_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)\s*(billion|bn|million|mln|m)\b", re.I)


def build_alias(cfg: Cfg | None = None) -> dict[str, str]:
    cfg = cfg or load()
    alias: dict[str, str] = {}
    for f in glob.glob(os.path.join(cfg.cmin, "news", "raw", "*.csv")):
        tk = os.path.basename(f)[:-4].upper()
        try:
            name = pd.read_csv(f, sep="\t", usecols=["name"], dtype=str)["name"].dropna().iloc[0]
        except Exception:
            continue
        core = re.sub(_STOP, "", name, flags=re.I).strip(" .,").lower()
        if len(core) >= 4:
            alias[core] = tk
        if len(tk) >= 3:
            alias[tk.lower()] = tk
        parts = core.split()
        if len(parts) > 1 and len(parts[0]) >= 5:
            alias.setdefault(parts[0], tk)
    return alias


def _alias_regex(alias: dict[str, str]) -> re.Pattern:
    body = "|".join(re.escape(a) for a in sorted(alias, key=len, reverse=True))
    # BOTH boundaries: prevents Pi"xel" -> XEL substring hits
    return re.compile(r"(?<![A-Za-z0-9])\$?(" + body + r")\b", re.I)


def extract_frame(news: pd.DataFrame, cfg: Cfg | None = None) -> pd.DataFrame:
    """news: columns ticker, title (others passed through). Returns the same
    frame with event_code/event_type/entities/n_entities/magnitude_pct/
    magnitude_usd_bn/scope/confidence appended."""
    cfg = cfg or load()
    alias = build_alias(cfg)
    alias_re = _alias_regex(alias)

    titles = news["title"].fillna("").tolist()
    owners = news["ticker"].tolist()

    codes, types, scopes, confs = [], [], [], []
    for t in titles:
        code, fam, nhits = "Z0", "Other", 0
        for c, f, pat in COMPILED:
            hits = pat.findall(t)
            if hits:
                code, fam, nhits = c, f, len(hits)
                break
        codes.append(code)
        types.append(fam)
        confs.append(0.1 if code == "Z0" else min(0.9, 0.55 + 0.1 * nhits))
        scopes.append("market" if _MARKET_RE.search(t) else
                      "sector" if _SECTOR_RE.search(t) else "firm")

    ents, nents, mags_p, mags_u = [], [], [], []
    for t, owner in zip(titles, owners):
        mentioned = sorted({alias[m.group(1).lower()] for m in alias_re.finditer(t)
                            if m.group(1).lower() in alias} - {owner})
        ents.append(json.dumps({"owner": owner, "mentioned": mentioned}, ensure_ascii=False))
        nents.append(len(mentioned) + 1)
        pcts = [float(x) for x in _PCT_RE.findall(t)]
        usds = [float(v) * (1 if u.lower() in ("billion", "bn") else 0.001)
                for v, u in _USD_RE.findall(t)]
        mags_p.append(max(pcts) if pcts else None)
        mags_u.append(max(usds) if usds else None)

    out = news.copy()
    out["event_code"] = codes
    out["event_type"] = types
    out["entities"] = ents
    out["n_entities"] = nents
    out["magnitude_pct"] = mags_p
    out["magnitude_usd_bn"] = mags_u
    out["scope"] = scopes
    out["confidence"] = confs
    return out
