"""Measure headline typing and feed-owner coverage on a frozen three-arm audit."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from demo.src.events import event_types as legacy
from demo.src.graph import full_graph_experiment as frozen


OUT = frozen.OUT / "typing_quality"
EVENTS = frozen.OUT / "events.parquet"
PANEL = frozen.OUT / "full_panel.npz"
ARMS = ("inherited", "tight", "tight_owner")
YEAR, SEED, PER_STRATUM, BOOTSTRAPS = 2019, 277, 12, 2000
OWNER_DISTANCE = 80
TARGETS = {"C1", "M1"}
RULE_INDEX = {code: i for i, (code, _, _) in enumerate(legacy.COMPILED)}
CODES = {*RULE_INDEX, "Z0"}
STRATA = (
    "C1_changed_by_tight", "M1_changed_by_tight", "target_owner_abstains",
    "other_owner_abstains", "target_unchanged", "other_typed_unchanged", "inherited_Z0",
)
PAIRS = (("C1", "C2"), ("C1", "C3"), ("C2", "C3"), ("M1", "M3"), ("K1", "F1"))
MODALITIES = {"actual", "announced", "speculative", "recommendation", "unclear"}
ROLES = {"primary", "explicitly_exposed", "incidental", "unclear"}

C1_FIXED = re.compile(legacy.TAXONOMY[RULE_INDEX["C1"]][2].split("|", 1)[1], re.I)
BEAT = re.compile(r"\bbeats?\b", re.I)
EARNINGS_CONTEXT = re.compile(r"\b(?:earnings?|eps|profits?|revenues?|estimates?|expectations?)\b", re.I)
BEAT_MODAL = re.compile(
    r"\b(?:could|would|will|may|might|should|can|must|forecast|expected|projected|likely|poised|set)\b"
    r"[^.!?;:]{0,24}$", re.I,
)
M1_ACTION = re.compile(r"\bto\s+(?:acquire|buy)\b", re.I)
M1_EXPLICIT = re.compile(
    r"\bbuys?\b.{0,20}\b(?:stake|unit|business)\b|\btakeover (?:bid|offer)\b|"
    r"\bmerger\b.{0,20}\b(?:agreement|deal)\b|\$[\d.]+ (?:billion|million) (?:takeover|acquisition)\b", re.I,
)
M1_AMOUNT = re.compile(r"\$[\d.]+ (?:billion|million) deal\b", re.I)
M1_TRANS = re.compile(r"\b(?:takeover|merger|acquisition|buyout|acquires?|acquired)\b", re.I)
M1_ASSET = re.compile(r"(?:\s+[\w.'’-]+){0,4}\s+(?:stake|unit|business|division|subsidiary)\b", re.I)
M1_RECOMMEND = re.compile(r"\b(?:stocks?|shares?|etfs?|funds?)\s+to\s+buy\b", re.I)
M1_MODAL = re.compile(
    r"\b(?:could|might|may|possibly|potential|reportedly|rumou?rs?|rumou?red|in talks|"
    r"considers?|considering|weighs?|weighing|mulls?|mulling|speculation|"
    r"expected to|likely to|analysts?\s+(?:expects?|predicts?|says?|sees?|speculates?))\b|"
    r"(?:[:–—-]|,)\s*(?:an?\s+)?analysts?\b|\?\s*$", re.I,
)
M1_CONFIRM = re.compile(r"\b(?:agrees?|agreed|announces?|announced|signs?|signed)\b", re.I)
TARGET_START = re.compile(r"\s+(?:(?:the|a|an)\s+)?", re.I)
DEVELOPMENT_TITLES = (
    "An Indian startup thinks it can beat Amazon and Flipkart at the grocery game",
    "Chevron Should Beat Exxon as Your Favorite Big Oil Stock in 2018",
    "3 Great Battery Stocks to Buy in 2018",
    "Amazon to Buy Target in 2018: Analyst",
)


def alias_pattern(aliases):
    names = "|".join(map(re.escape, sorted(aliases, key=lambda name: (-len(name), name))))
    return re.compile(rf"(?<!\w)\$?(?P<name>{names})(?!\w)" if names else r"(?!)", re.I)


def find_aliases(title, aliases, pattern):
    found = []
    for match in pattern.finditer(title):
        text = match["name"]
        ticker = aliases[text.lower()]
        if text.lower() != ticker.lower() or text == ticker or match[0].startswith("$"):
            found.append((match.start(), match.end(), ticker))
    return found


def c1_triggers(title):
    triggers = [match.span() for match in C1_FIXED.finditer(title)]
    for match in BEAT.finditer(title):
        start, end = match.span()
        if (EARNINGS_CONTEXT.search(title[max(0, start - 40):end + 40])
                and not BEAT_MODAL.search(title[max(0, start - 48):start])
                and not title.rstrip().endswith("?")):
            triggers.append((start, end))
    return triggers


def m1_triggers(title, names):
    triggers = [match.span() for match in M1_EXPLICIT.finditer(title)]
    if M1_TRANS.search(title):
        triggers.extend(match.span() for match in M1_AMOUNT.finditer(title))
    recommendations = {match.end() for match in M1_RECOMMEND.finditer(title)}
    for match in M1_ACTION.finditer(title):
        start, end = match.span()
        if end in recommendations:
            continue
        target_start = TARGET_START.match(title, end)
        target = next((ticker for lo, _, ticker in names if target_start and lo == target_start.end()), None)
        actor = any(0 <= start - hi <= OWNER_DISTANCE and ticker != target for _, hi, ticker in names)
        confirm = M1_CONFIRM.search(title[max(0, start - OWNER_DISTANCE):start])
        if M1_ASSET.match(title, end) or (target and (actor or confirm or match[0].lower().endswith("acquire"))):
            triggers.append((start, end))
    if triggers and M1_MODAL.search(title):
        return [], triggers if names else [], "M1_speculative"
    if triggers:
        return triggers, [], ""
    return [], [], "M1_recommendation" if recommendations else "M1_transaction_context_missing"


def tight_type(title, inherited, names):
    if inherited not in TARGETS:
        return inherited, [], ""
    reasons, speculative = [], []
    for code, _, pattern in legacy.COMPILED[RULE_INDEX[inherited]:]:
        if code == "C1":
            triggers = c1_triggers(title)
            if not triggers:
                reasons.append("C1_financial_actual_context_missing")
        elif code == "M1":
            if not pattern.search(title):
                continue
            triggers, speculative, reason = m1_triggers(title, names)
            if reason:
                reasons.append(reason)
        else:
            triggers = [match.span() for match in pattern.finditer(title)]
            if code == "M3":
                triggers.extend(speculative)
        if triggers:
            return code, triggers, "|".join(reasons)
    return "Z0", [], "|".join(reasons)


def classify(title, owner, inherited, scope, aliases, pattern):
    names = find_aliases(title, aliases, pattern) if inherited in TARGETS or (scope == "firm" and inherited != "Z0") else []
    tight, triggers, reason = tight_type(title, inherited, names)
    if tight == "Z0" or scope != "firm":
        return tight, tight, reason, False
    if not triggers:
        rule = legacy.COMPILED[RULE_INDEX[tight]][2]
        triggers = [match.span() for match in rule.finditer(title)]
    near_owner = any(
        ticker == owner and max(start - hi, lo - end, 0) <= OWNER_DISTANCE
        for lo, hi, ticker in names for start, end in triggers
    )
    return tight, tight if near_owner else "Z0", reason, not near_owner


def canonical_id(title):
    normalized = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return hashlib.md5(normalized.encode()).hexdigest()[:16]


def audit_sample(events, company_names):
    population = events.loc[
        (events.anchor_date.dt.year == YEAR) & (events.first_anchor_date.dt.year == YEAR)
        & ~events.canonical_id.isin(map(canonical_id, DEVELOPMENT_TITLES))
    ].copy()
    inherited, tight, owner = (population[arm] for arm in ARMS)
    target = inherited.isin(TARGETS)
    population["row_stratum"] = np.select(
        [inherited.eq("C1") & inherited.ne(tight), inherited.eq("M1") & inherited.ne(tight),
         target & tight.ne(owner), tight.ne(owner), target, inherited.ne("Z0")],
        list(range(len(STRATA) - 1)), default=len(STRATA) - 1,
    )
    groups = population.groupby("canonical_id", sort=True).row_stratum.min()
    population["stratum"] = population.canonical_id.map(groups)
    rng = np.random.default_rng(SEED)
    selected = []
    strata = {}
    for idx, name in enumerate(STRATA):
        ids = groups.index[groups.eq(idx)].to_numpy()
        take = min(PER_STRATUM, len(ids))
        selected.extend(rng.choice(ids, size=take, replace=False))
        strata[name] = {
            "population_stories": len(ids), "sample_stories": take,
            "population_owner_rows": int(population.stratum.eq(idx).sum()),
            "population_rows_in_original_row_stratum": int(population.row_stratum.eq(idx).sum()),
            "weight": len(ids) / take if take else None,
        }
    sample = population.loc[population.canonical_id.isin(selected)].sort_values("row_id")
    sample = sample.iloc[rng.permutation(len(sample))].copy()
    sample["id"] = [f"q{i + 1:04d}" for i in range(len(sample))]
    sample["stratum"] = sample.stratum.map(dict(enumerate(STRATA)))
    sample["row_stratum"] = sample.row_stratum.map(dict(enumerate(STRATA)))
    sample["weight"] = sample.stratum.map({name: info["weight"] for name, info in strata.items()}).astype(float)
    sample["date"] = sample.anchor_date.dt.strftime("%Y-%m-%d")
    sample["companyname"] = sample.ticker.map(company_names)
    if sample.companyname.isna().any():
        raise ValueError("Missing company name for an audited owner")
    for name, info in strata.items():
        info["sample_owner_rows"] = int(sample.stratum.eq(name).sum())
    blind = sample[["id", "ticker", "companyname", "date", "title"]].to_dict("records")
    key = sample[["id", "row_id", "canonical_id", "ticker", "scope", *ARMS,
                  "stratum", "row_stratum", "weight"]].to_dict("records")
    return blind, {"strata": strata, "rows": key}


def read_company_names(tickers):
    paths = {file.stem.upper(): file for file in (frozen.CMIN / "news" / "raw").glob("*.csv")}
    names = {}
    for ticker in sorted(set(tickers)):
        values = pd.read_csv(paths[ticker], sep="\t", usecols=["name"], nrows=5, dtype=str).name.dropna()
        if not values.empty:
            names[ticker] = values.iloc[0]
    return names


def protocol():
    paths = [Path(__file__), Path(legacy.__file__), Path(frozen.__file__), EVENTS, PANEL]
    patterns = (C1_FIXED, BEAT, EARNINGS_CONTEXT, BEAT_MODAL, M1_ACTION, M1_EXPLICIT, M1_AMOUNT,
                M1_TRANS, M1_ASSET, M1_RECOMMEND, M1_MODAL, M1_CONFIRM, TARGET_START)
    return {
        "arms": list(ARMS), "seed": SEED, "source_and_input_sha256": {
            str(path.relative_to(frozen.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        }, "alias_sha256": hashlib.sha256(json.dumps(legacy.ALIAS, sort_keys=True).encode()).hexdigest(),
        "rule_patterns": {str(i): pattern.pattern for i, pattern in enumerate(patterns)},
        "rules": {
            "inherited": "Read exact priority-first original codes and scopes from the full frozen event table.",
            "C1": "Keep the other inherited C1 alternatives. Bare beat needs financial context within 40 title characters and no nearby preceding modal or headline-ending question.",
            "M1": "Require a transaction marker, asset object or named target with role context. An explicit announcement or declarative concrete nonmodal deal intention qualifies as M1 regardless of completion. Stock recommendation cues do not support the buy trigger. Concrete modal M&A with a named company may fall through to M3 at the original M3 priority.",
            "modality": "Actual earnings outcomes, announced or actual concrete M&A, speculative M&A, recommendations and unclear modality are distinct audit labels. Speculation can be a valid broad M3 topic without meeting M1 announcement semantics.",
            "owner": "Firm-only abstention to Z0 unless a known owner alias is within 80 characters of a selected type trigger. Longest whole alias first. Bare ticker aliases require case or dollar sign. Market and sector codes keep inherited scope and bypass this gate.",
        },
        "audit": {
            "population": "Owner rows anchored in 2019 for canonical titles first anchored in 2019. Known 2018 development title IDs excluded. Estimates apply to this population.",
            "year": YEAR, "canonical_stratum_priority": list(STRATA), "stories_per_stratum": PER_STRATUM,
            "development_canonical_exclusions": [canonical_id(t) for t in DEVELOPMENT_TITLES],
            "sampling": "Prioritize each canonical story by its highest-priority eligible owner row stratum. Simple random draw within each disjoint story stratum. Include all 2019 owners for selected stories and use N_h/n_h for each row. Take all stories when undersupplied.",
            "blinding": "Shuffle rows across strata and share only id, ticker, companyname, date and title with two independent model annotators.",
            "annotation_fields": ["id", "plausible_codes", "modality", "material_actor_role", "evidence_quote", "confidence"],
            "modalities": sorted(MODALITIES), "material_actor_roles": sorted(ROLES),
            "confidence": ["low", "medium", "high"], "bootstrap_draws": BOOTSTRAPS,
            "annotation_policy": "Judges use only the title and provided row fields. The news-file company name identifies the owner. Do not consult historical deal outcomes or external facts. Use exact title evidence. Empty codes or low confidence are uncertain. An owner proxy abstention does not establish irrelevance.",
            "primary_estimands": "Code precision includes all headline scopes. Joint code and material owner-role precision and its retention denominator use firm-scope rows. Report sector and market scope separately. Missing or unclear material-owner evidence is an uncertain role, not an incidental role.",
        },
        "graph": {
            "calendar_end": str(frozen.TRAIN_END), "lag_bins": [list(pair) for pair in frozen.BINS],
            "support_min": frozen.SUPPORT_MIN, "bandwidths": [20, 40], "score_draws": frozen.DRAWS,
            "prior_pairs": [list(pair) for pair in PAIRS],
            "nuisance_sensitivity": "For each prior pair, apply frozen corrected_fit to the two relabeled counts with total adjusted to keep inherited pair-excluded daily volume. Report coefficients descriptively.",
            "financial_predictions": "Frozen 2021 prediction files are excluded from this experiment. No prediction model fits or scores.",
        },
    }


def write_json(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) == value:
            return
        raise FileExistsError(f"Frozen artifact differs: {path}")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def verify_protocol():
    path = OUT / "protocol.json"
    if json.loads(path.read_text(encoding="utf-8")) != protocol():
        raise ValueError("Current experiment source or input differs from frozen protocol")


def panel_counts(events, calendar, tickers, codes):
    stocks = pd.Index(tickers).get_indexer(events.ticker)
    days = pd.Index(calendar).get_indexer(events.anchor_date)
    if min(stocks, default=0) < 0 or min(days, default=0) < 0:
        raise ValueError("Events do not match the frozen ticker and trading-day axes")
    counts = {}
    for arm in ARMS:
        tags = pd.Index(codes).get_indexer(events[arm])
        typed = tags >= 0
        if not np.array_equal(typed, events[arm].ne("Z0").to_numpy()):
            raise ValueError(f"Unknown code in {arm}")
        values = np.zeros((len(tickers), len(calendar), len(codes)), dtype=np.int32)
        np.add.at(values, (stocks[typed], days[typed], tags[typed]), 1)
        counts[arm] = values
    return counts


def coverage(events, counts, calendar, codes):
    train = calendar <= frozen.TRAIN_END
    baseline = counts["inherited"][:, train] > 0
    original_typed = events.inherited.ne("Z0")
    output = {"all_headlines": len(events), "original_typed_headlines": int(original_typed.sum()), "arms": {}}
    for arm in ARMS:
        occupancy = counts[arm][:, train] > 0
        typed = events[arm].ne("Z0")
        output["arms"][arm] = {
            "typed_headlines": int(typed.sum()), "coverage": float(typed.mean()),
            "retained_original_typed": int((typed & original_typed).sum()),
            "same_original_typed_code": int((events[arm].eq(events.inherited) & original_typed).sum()),
            "retyped_original": int((events[arm].ne(events.inherited) & typed & original_typed).sum()),
            "abstained_original_typed": int((~typed & original_typed).sum()),
            "changed_source_code_all_headlines": int(events[arm].ne(events.inherited).sum()),
            "headline_codes": {str(code): int(n) for code, n in events[arm].value_counts().sort_index().items()},
            "typed_headlines_by_scope": {str(scope): int(n) for scope, n in events.loc[typed].scope.value_counts().items()},
            "train_ticker_day_nodes": int(occupancy.sum()),
            "train_ticker_day_nodes_lost": int((baseline & ~occupancy).sum()),
            "train_ticker_day_nodes_gained": int((~baseline & occupancy).sum()),
            "train_ticker_day_nodes_by_code": dict(zip(codes, occupancy.sum(axis=(0, 1)).tolist())),
            "train_estimation_support_by_code": dict(zip(codes, occupancy[:, frozen.H:].sum(axis=(0, 1)).tolist())),
            "train_ticker_days_with_any_typed_headline": int(occupancy.any(axis=2).sum()),
        }
    return output


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol())
    events = pd.read_parquet(EVENTS, columns=["ticker", "anchor_date", "first_anchor_date", "canonical_id",
                                             "title", "event_code", "scope"])
    events = events.rename(columns={"event_code": "inherited"}).assign(row_id=np.arange(len(events)))
    aliases = legacy.ALIAS
    pattern = alias_pattern(aliases)
    typed = [classify(title, owner, code, scope, aliases, pattern)
             for title, owner, code, scope in events[["title", "ticker", "inherited", "scope"]].itertuples(index=False, name=None)]
    events[["tight", "tight_owner", "tight_reason", "owner_abstains"]] = pd.DataFrame(typed, index=events.index)
    blind, key = audit_sample(events, read_company_names(events.ticker))
    with np.load(PANEL) as panel:
        calendar, tickers, codes = (panel[name] for name in ("calendar", "tickers", "codes"))
        counts = panel_counts(events, calendar, tickers, codes)
        np.testing.assert_array_equal(counts["inherited"], panel["counts"])
        for arm in ARMS:
            if (counts[arm].sum(axis=2) > panel["dedup_total"]).any():
                raise ValueError(f"Typed volume exceeds original all-story volume for {arm}")
    columns = ["row_id", "canonical_id", "ticker", "anchor_date", "scope", *ARMS, "tight_reason", "owner_abstains"]
    path = OUT / "assignments.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), events[columns])
    else:
        events[columns].to_parquet(path, index=False)
    write_json(OUT / "coverage.json", coverage(events, counts, calendar, codes))
    write_json(OUT / "audit_key.json", key)
    write_json(OUT / "audit_blinded.json", blind)
    print(f"Frozen {len(events):,} owner rows and {len(blind)} blinded annotation rows.", flush=True)


def read_annotations(path, titles):
    rows = json.loads(path.read_text(encoding="utf-8"))
    labels = {}
    for row in rows:
        ident, choices = row["id"], row["plausible_codes"]
        if ident not in titles or ident in labels:
            raise ValueError(f"Unknown or duplicate annotation ID {ident!r} in {path}")
        if not isinstance(choices, list) or not set(choices) <= CODES or ("Z0" in choices and len(choices) > 1):
            raise ValueError(f"Invalid plausible codes for {ident} in {path}")
        if row["modality"] not in MODALITIES or row["material_actor_role"] not in ROLES:
            raise ValueError(f"Invalid modality or actor role for {ident} in {path}")
        if row["confidence"] not in {"high", "medium", "low"}:
            raise ValueError(f"Invalid confidence for {ident} in {path}")
        quote = row["evidence_quote"]
        if not isinstance(quote, str) or (quote and quote not in titles[ident]):
            raise ValueError(f"Evidence for {ident} must be a verbatim portion of the title in {path}")
        if not quote.strip() and row["confidence"] != "low":
            raise ValueError(f"Medium/high confidence requires a title quote for {ident} in {path}")
        labels[ident] = row
    if set(labels) != set(titles):
        raise ValueError(f"Missing annotation IDs in {path}: {sorted(titles.keys() - labels.keys())}")
    return labels


def code_verdict(code, label):
    if code == "Z0":
        return -2  # No emission.
    if not label["plausible_codes"] or label["confidence"] == "low":
        return -1
    if code not in label["plausible_codes"]:
        return 0
    if code not in TARGETS:
        return 1
    modality = label["modality"]
    if modality == "unclear":
        return -1
    return int(modality == "actual" or (code == "M1" and modality == "announced"))


def role_verdict(label):
    if label["confidence"] == "low" or label["material_actor_role"] == "unclear":
        return -1
    return int(label["material_actor_role"] in {"primary", "explicitly_exposed"})


def metric_counts(mask, weights):
    return {"sample": int(mask.sum()), "weighted_owner_rows": float(weights[0, mask].sum())}


def precision(verdict, weights, select):
    right, wrong = select & (verdict == 1), select & (verdict == 0)
    numerator = weights[:, right].sum(axis=1)
    denominator = numerator + weights[:, wrong].sum(axis=1)
    rates = np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)
    draws = rates[1:][np.isfinite(rates[1:])]
    return {
        "typed": metric_counts(select & (verdict >= -1), weights),
        "correct": metric_counts(right, weights), "incorrect": metric_counts(wrong, weights),
        "adjudicable": metric_counts(right | wrong, weights),
        "uncertain": metric_counts(select & (verdict == -1), weights),
        "precision_adjudicable": float(rates[0]) if np.isfinite(rates[0]) else None,
        "cluster_ci95": np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None,
        "defined_bootstrap_draws": len(draws),
    }, rates


def paired_precision(first, second):
    changes = second - first
    draws = changes[1:][np.isfinite(changes[1:])]
    return {
        "second_minus_first": float(changes[0]) if np.isfinite(changes[0]) else None,
        "cluster_ci95": np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None,
        "defined_bootstrap_draws": len(draws),
    }


def audit_weights(sample, strata):
    rng = np.random.default_rng(SEED)
    weights = np.broadcast_to(sample.weight.to_numpy(), (BOOTSTRAPS + 1, len(sample))).copy()
    for name, info in strata.items():
        in_stratum = sample.stratum.eq(name).to_numpy()
        if not in_stratum.any():
            continue
        clusters, indices = np.unique(sample.loc[in_stratum, "canonical_id"], return_inverse=True)
        n, population = len(clusters), info["population_stories"]
        if n != info["sample_stories"] or n > population:
            raise ValueError(f"Mismatched number of sampled canonical stories for {name}")
        if n == population:
            continue
        draws = rng.multinomial(n - 1, np.full(n, 1 / n), size=BOOTSTRAPS)
        # Rescale whole-story bootstrap deviations for sampling without replacement.
        fpc = np.sqrt(1 - n / population)
        weights[1:, in_stratum] *= 1 + fpc * (n / (n - 1) * draws[:, indices] - 1)
    return weights


def summarize(first, second):
    verify_protocol()
    if first.resolve() == second.resolve():
        raise ValueError("Two independently annotated files are required")
    key = json.loads((OUT / "audit_key.json").read_text(encoding="utf-8"))
    titles = {row["id"]: row["title"] for row in json.loads((OUT / "audit_blinded.json").read_text(encoding="utf-8"))}
    labels = [read_annotations(path, titles) for path in (first, second)]
    sample = pd.DataFrame(key["rows"])
    if set(sample.id) != set(titles) or not sample.id.is_unique:
        raise ValueError("Unblinded and blinded audit IDs disagree")
    weights = audit_weights(sample, key["strata"])
    everyone = np.ones(len(sample), dtype=bool)
    scopes = {scope: sample.scope.eq(scope).to_numpy() for scope in ("firm", "sector", "market")}
    primary_scope = {"code": everyone, "code_and_material_role": scopes["firm"]}
    role_a, role_b = (np.array([role_verdict(label[identity]) for identity in sample.id]) for label in labels)
    consensus_role = np.where(role_a == role_b, role_a, -1)
    output = {
        "population": "2019 anchored owner rows from eligible canonical stories first anchored in 2019",
        "sample_owner_rows": len(sample), "sample_stories": int(sample.canonical_id.nunique()),
        "strata": key["strata"], "annotations_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in (first, second)],
        "primary_estimands": "Code precision uses all scopes. Joint code and material owner-role precision uses firm scope. Market and sector estimates are reported by scope.",
        "uncertainty": "Two blinded model judges. Non-adjudicable emissions are excluded from the precision denominator and counted explicitly. Intervals resample canonical clusters jointly within strata with finite population correction. They do not capture shared assessor error.",
        "agreement": {}, "precision": {}, "by_stratum": {}, "by_scope": {}, "retention": {}, "paired": {},
    }
    for field in ("plausible_codes", "modality", "material_actor_role", "confidence"):
        left, right = ([label[ident][field] for ident in sample.id] for label in labels)
        if field == "plausible_codes":
            left, right = list(map(set, left)), list(map(set, right))
        agree = np.array([a == b for a, b in zip(left, right)])
        output["agreement"][field] = {"agreements": metric_counts(agree, weights),
                                      "disagreements": metric_counts(~agree, weights)}
    output["agreement"]["material_role_by_scope"] = {
        scope: {name: metric_counts(select & (consensus_role == n), weights)
                for name, n in (("material", 1), ("incidental", 0), ("uncertain", -1))}
        for scope, select in scopes.items()
    }
    verdicts, rates = {}, {}
    original = sample.inherited.ne("Z0").to_numpy()
    output["original_typed_denominator"] = {metric: metric_counts(original & select, weights)
                                             for metric, select in primary_scope.items()}
    for arm in ARMS:
        judged_a, judged_b = (
            np.array([code_verdict(code, label[ident]) for code, ident in zip(sample[arm], sample.id)])
            for label in labels
        )
        topical = np.where(judged_a == judged_b, judged_a, -1)
        joint = np.where(topical == -2, -2, np.where(
            (topical == 0) | (consensus_role == 0), 0,
            np.where((topical == 1) & (consensus_role == 1), 1, -1),
        ))
        verdicts[arm] = {"code": topical, "code_and_material_role": joint}
        output["agreement"][f"{arm}_code_verdict_disagrees"] = metric_counts(judged_a != judged_b, weights)
        output["precision"][arm] = {}
        rates[arm] = {}
        for metric, verdict in verdicts[arm].items():
            select = primary_scope[metric]
            output["precision"][arm][metric], rates[arm][metric] = precision(verdict, weights, select)
            for scope, scope_rows in scopes.items():
                row, _ = precision(verdict, weights, scope_rows)
                output["by_scope"].setdefault(scope, {}).setdefault(arm, {})[metric] = row
            for stratum in STRATA:
                row, _ = precision(verdict, weights[:1], select & sample.stratum.eq(stratum).to_numpy())
                output["by_stratum"].setdefault(stratum, {}).setdefault(arm, {})[metric] = row
        retyped = sample[arm].ne(sample.inherited).to_numpy()
        abstains = sample[arm].eq("Z0").to_numpy()
        output["retention"][arm] = {}
        for metric, verdict in verdicts[arm].items():
            relevant_original = original & primary_scope[metric]
            baseline_verdict = verdicts["inherited"][metric]
            valid = relevant_original & (baseline_verdict == 1)
            uncertain = relevant_original & (baseline_verdict == -1)
            metrics = {
                "original_valid_same_code": valid & ~retyped,
                "original_valid_retyped": valid & retyped & ~abstains,
                "original_valid_abstained": valid & abstains,
                "original_uncertain_same_code": uncertain & ~retyped,
                "original_uncertain_retyped": uncertain & retyped & ~abstains,
                "original_uncertain_abstained": uncertain & abstains,
                "valid_emissions_within_original_typed": relevant_original & (verdict == 1),
                "invalid_emissions_within_original_typed": relevant_original & (verdict == 0),
                "uncertain_emissions_within_original_typed": relevant_original & (verdict == -1),
                "abstentions_within_original_typed": relevant_original & abstains,
            }
            output["retention"][arm][metric] = {label: metric_counts(mask, weights) for label, mask in metrics.items()}
    output["tight_owner_gate_losses"] = {
        metric: {"valid": metric_counts((verdict == 1) & sample.tight.ne(sample.tight_owner).to_numpy(), weights),
                 "uncertain": metric_counts((verdict == -1) & sample.tight.ne(sample.tight_owner).to_numpy(), weights)}
        for metric, verdict in verdicts["tight"].items()
    }
    for baseline, candidate in (("inherited", "tight"), ("tight", "tight_owner"), ("inherited", "tight_owner")):
        paired = output["paired"][f"{candidate}_minus_{baseline}"] = {}
        for metric in verdicts[baseline]:
            left, right = verdicts[baseline][metric], verdicts[candidate][metric]
            common = primary_scope[metric] & (left >= 0) & (right >= 0)
            common_left, left_rates = precision(left, weights, common)
            common_right, right_rates = precision(right, weights, common)
            paired[metric] = {
                "arm_specific_adjudicable_emissions": paired_precision(rates[baseline][metric], rates[candidate][metric]),
                "common_adjudicable_emissions": metric_counts(common, weights),
                "common_precision_first": common_left["precision_adjudicable"],
                "common_precision_second": common_right["precision_adjudicable"],
                "common_emissions_difference": paired_precision(left_rates, right_rates),
            }
    write_json(OUT / "audit_summary.json", output)
    print(f"Summarized {len(sample)} jointly audited owner rows in {output['sample_stories']} canonical stories.", flush=True)


def graph():
    verify_protocol()
    if not (OUT / "audit_summary.json").is_file():
        raise ValueError("The blinded audit summary must precede the graph readout")
    events = pd.read_parquet(OUT / "assignments.parquet", columns=["ticker", "anchor_date", *ARMS])
    with np.load(PANEL) as panel:
        calendar, tickers, codes = (panel[name] for name in ("calendar", "tickers", "codes"))
        train = calendar <= frozen.TRAIN_END
        total = panel["dedup_total"][:, train]
        counts = panel_counts(events.loc[events.anchor_date <= frozen.TRAIN_END], calendar[train], tickers, codes)
        np.testing.assert_array_equal(counts["inherited"], panel["counts"][:, train])
    fits = {arm: frozen.corrected_fit(counts[arm], total) for arm in ARMS}
    tests = {band: {arm: frozen.score_null(fits[arm], band) for arm in ARMS} for band in (20, 40)}
    common = {band: np.logical_and.reduce([tests[band][arm]["eligible"] for arm in ARMS]) for band in tests}
    output = {
        "train_days": int(train.sum()), "tickers": len(tickers), "train_all_story_volume": int(total.sum()),
        "common_eligible_pairs": {str(band): int(mask.sum()) for band, mask in common.items()},
        "remarks": "The frozen binned model uses paired source and target counts to exclude their headlines from deduplicated total volume. Each arm uses the same raw story panel and its own pair-excluded volume. Edge counts are exploratory. The fixed-volume sensitivity reports descriptive coefficients only.",
        "arms": {}, "prior_pairs": {},
    }
    for arm in ARMS:
        output["arms"][arm] = {
            "support_by_code": dict(zip(codes, fits[arm]["support"].tolist())),
            "inference": {str(band): {
                "eligible_pairs": int(tests[band][arm]["eligible"].sum()),
                "bh_edges": int(tests[band][arm]["mask"].sum()),
                "holm_edges": int(tests[band][arm]["holm_mask"].sum()),
                "bh_edges_among_common_eligible": int((tests[band][arm]["mask"] & mask).sum()),
                "holm_edges_among_common_eligible": int((tests[band][arm]["holm_mask"] & mask).sum()),
            } for band, mask in common.items()},
        }
    pair_rows = []
    for u, source in enumerate(codes):
        for v, target in enumerate(codes):
            if u == v:
                continue
            for arm in ARMS:
                fit = fits[arm]
                pair_rows.append({"source": source, "target": target, "arm": arm,
                                  "source_support": fit["support"][u], "target_support": fit["support"][v],
                                  "source_rank": fit["rank"][u, v],
                                  **{f"beta_{lo}_{hi}": fit["beta"][u, v, j] for j, (lo, hi) in enumerate(frozen.BINS)},
                                  **{f"{name}_{band}": tests[band][arm][name][u, v]
                                     for band in tests for name in ("eligible", "pvalues", "bh", "holm", "mask", "holm_mask")}})
    for pair in PAIRS:
        u, v = (int(np.flatnonzero(codes == code)[0]) for code in pair)
        baseline = total - counts["inherited"][:, :, [u, v]].sum(axis=2)
        directions = ((0, 1, u, v), (1, 0, v, u))
        results = output["prior_pairs"]["/".join(pair)] = {}
        for arm in ARMS:
            pair_counts = counts[arm][:, :, [u, v]]
            other = total - pair_counts.sum(axis=2)
            fixed_fit = frozen.corrected_fit(pair_counts, baseline + pair_counts.sum(axis=2), compute_scores=False)
            results[arm] = {
                "other_volume_changed_ticker_days": int(np.count_nonzero(other != baseline)),
                "other_volume_mean_absolute_count_change": float(np.mean(np.abs(other - baseline))),
                "other_volume_mean_absolute_log1p_change": float(np.mean(np.abs(np.log1p(other) - np.log1p(baseline)))),
                "effects": {f"{codes[a]}->{codes[b]}": {
                    "source_support": int(fits[arm]["support"][a]), "target_support": int(fits[arm]["support"][b]),
                    "eligible_20": bool(tests[20][arm]["eligible"][a, b]),
                    "standard_beta": fits[arm]["beta"][a, b].tolist(),
                    "standard_minus_inherited_beta": (fits[arm]["beta"][a, b] - fits["inherited"]["beta"][a, b]).tolist(),
                    "fixed_other_volume_beta": fixed_fit["beta"][i, j].tolist(),
                    "fixed_other_volume_minus_inherited_beta": (fixed_fit["beta"][i, j] - fits["inherited"]["beta"][a, b]).tolist(),
                } for i, j, a, b in directions},
            }
            if arm == "inherited":
                np.testing.assert_allclose(fixed_fit["beta"][0, 1], fits[arm]["beta"][u, v], atol=1e-12)
                np.testing.assert_allclose(fixed_fit["beta"][1, 0], fits[arm]["beta"][v, u], atol=1e-12)
    path = OUT / "graph_pairs.csv"
    table = pd.DataFrame(pair_rows)
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
    else:
        table.to_csv(path, index=False, mode="x")
    write_json(OUT / "graph_summary.json", output)
    print(f"Compared {len(ARMS)} training-only graphs, shared eligible pairs {output['common_eligible_pairs']}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    audit = sub.add_parser("summarize")
    audit.add_argument("first", type=Path)
    audit.add_argument("second", type=Path)
    sub.add_parser("graph")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.stage == "prepare":
            prepare()
        elif args.stage == "summarize":
            summarize(args.first, args.second)
        else:
            graph()


if __name__ == "__main__":
    main()
