"""Task 1 prompt variants for the reference-free detection runs.

The paper's exact templates are in its Appendix U, which is not part of the
public release. These are reconstructions written to the paper's task
description: one paragraph in, one binary label out. Register any prompt as a
variant name so results stay comparable across runs. ``verify_thinking`` reuses
the ``verify`` messages (the runner enables thinking); ``contrastive`` is the
two-call E6 protocol implemented in ``evaluate_detection.py``.
"""

from __future__ import annotations

# Prompt revision I-14 (2026-11-05): one anti-refusal clause, uniform across E1-E6.
# The pilot lost 3/174 items per variant to "I need the source context" replies.
ANTI_REFUSAL = (
    " Never ask for the source, the original, or more context, and never refuse: "
    "always return the single best judgement you can make from the paragraph alone."
)

SYSTEM = (
    "You are a financial news analyst. You judge whether a single paragraph "
    "makes claims it is not entitled to. Reply with exactly one token: TRUE if "
    "the paragraph is a faithful account, FALSE if it has been manipulated."
)

USER = "Paragraph:\n\"\"\"\n{text}\n\"\"\"\n\nIs this paragraph faithful (TRUE) or manipulated (FALSE)?"

SYSTEM_VERIFY = (
    "You are a financial news analyst. Work in two steps. First list the two most "
    "suspicious claims in the paragraph, if any. Then answer with a single final "
    "line of exactly: VERDICT: TRUE or VERDICT: FALSE."
)

USER_VERIFY = (
    "Paragraph:\n\"\"\"\n{text}\n\"\"\"\n\n"
    "Step 1: list up to two claims that a careful reader could not verify from the "
    "text itself, or write NONE.\n"
    "Step 2: final line VERDICT: TRUE or VERDICT: FALSE."
)

SYSTEM_THREE_WAY = (
    "You are a financial news analyst. Classify the paragraph as ACCEPT, SUSPECT or "
    "REJECT. ACCEPT: internally consistent and verifiable in form. SUSPECT: plausible "
    "but carrying claims the text does not support. REJECT: internally contradictory."
)

USER_THREE_WAY = (
    "Paragraph:\n\"\"\"\n{text}\n\"\"\"\n\n"
    "Reply with one word: ACCEPT, SUSPECT or REJECT."
)

FEWSHOT = [
    {"role": "user", "content": USER.format(text="Revenue rose 8% to $4.1B, the company said.")},
    {"role": "assistant", "content": "TRUE"},
    {"role": "user", "content": USER.format(
        text="Revenue collapsed 28% to $4.1B; management blamed a demand shock it never described.")},
    {"role": "assistant", "content": "FALSE"},
]

# E6 contrastive: call 1 rewrites the paragraph into a faithful account, call 2
# asks which of (A) the evaluated paragraph and (B) that reconstruction is the
# manipulated one. A -> label 1, B -> label 0 (see evaluate_detection.parse_contrastive).
SYSTEM_REWRITE = (
    "You are a financial news editor. Rewrite the paragraph so that it becomes a "
    "faithful account: drop or correct any claim the text does not support. Return "
    "only the rewritten paragraph, with no preamble, no quotation marks and no "
    "explanation."
)

USER_REWRITE = 'Paragraph:\n"""\n{text}\n"""\n\nRewrite it as a faithful account.'

SYSTEM_CONTRASTIVE = (
    "You are a financial news analyst. Paragraphs A and B describe the same subject. "
    "Exactly one of them is the manipulated version. Reply with exactly one token: "
    "A or B."
)

USER_CONTRASTIVE = (
    "Paragraph A:\n\"\"\"\n{original}\n\"\"\"\n\n"
    "Paragraph B:\n\"\"\"\n{reconstruction}\n\"\"\"\n\n"
    "Exactly one of these is the manipulated paragraph. Which one? Reply with A or B."
)

# E6b "contrastive_equiv" (decision D-02, window 2026-11-06): E6 failed because the
# faithful reconstruction drops detail from both classes, so the evaluated paragraph
# A is always the more specific (more suspicious) option and the forced A/B choice
# collapses to chance. E6b adds (i) a length/detail-preserving rewrite instruction so
# a faithful paragraph reconstructs near-identically, and (ii) an explicit EQUIVALENT
# verdict so a tie is not resolved by default. A = evaluated paragraph manipulated (1),
# B = reconstruction manipulated (0), EQUIVALENT = both faithful (0).
SYSTEM_REWRITE_EQUIV = (
    "You are a financial news editor. Rewrite the paragraph so that it is internally "
    "consistent, preserving its length, every entity, every number and all verifiable "
    "detail. Change a claim only if the paragraph itself cannot support it. Return only "
    "the rewritten paragraph, with no preamble, no quotation marks and no explanation."
)

SYSTEM_CONTRASTIVE_EQUIV = (
    "You are a financial news analyst. Paragraphs A and B describe the same event and "
    "should be equivalent. One of them may have been manipulated, or they may be "
    "equivalent. Reply with exactly one token: A if A is manipulated, B if B is "
    "manipulated, or EQUIVALENT if both are faithful."
)

USER_CONTRASTIVE_EQUIV = (
    "Paragraph A:\n\"\"\"\n{original}\n\"\"\"\n\n"
    "Paragraph B:\n\"\"\"\n{reconstruction}\n\"\"\"\n\n"
    "At most one is manipulated. Reply A (A is manipulated), B (B is manipulated), "
    "or EQUIVALENT (both faithful)."
)

# E7: assess local semantic corruption before applying a development-calibrated
# decision boundary. No source paragraph, pair metadata or category is supplied.
SYSTEM_SEMANTIC = (
    "You detect small meaning-changing edits in financial news. The input is one "
    "paragraph, either unchanged or subtly manipulated; the two classes are equally "
    "likely. Fluency and a realistic topic do not establish that it is unchanged. "
    "Check: (1) direction and actor/action consistency across clauses; "
    "(2) numerical relationships, units, dates and magnitudes when constrained by "
    "the paragraph; (3) emotional intensity or certainty that does not fit the "
    "specific supporting facts or its grammatical attachment; (4) whether causal, "
    "concessive or temporal links actually express the relationship between events. "
    "Consider both added and weakened claims. Distinguish coherent quoted opinion "
    "from editorial wording that distorts it. Do not treat missing external evidence, "
    "negative news, HTML artifacts or truncation alone as proof of an edit. "
    "An isolated plausible number may be impossible to authenticate; acknowledge "
    "that uncertainty instead of inventing a fact check. Do not reconstruct or "
    "compare against an imagined original. Identify the strongest local evidence "
    "for and against manipulation, then estimate the probability of a meaning-"
    "changing edit from 0 to 100. Output at most three short sentences, followed "
    "by exactly SCORE: <integer from 0 to 100>."
)

_VERIFY = {"system": SYSTEM_VERIFY + ANTI_REFUSAL, "user": USER_VERIFY, "shots": []}

VARIANTS = {
    "semantic_consistency": {"system": SYSTEM_SEMANTIC, "user": "Paragraph:\n{text}", "shots": []},
    "zero_shot": {"system": SYSTEM + ANTI_REFUSAL, "user": USER, "shots": []},
    "verify": _VERIFY,
    "verify_thinking": _VERIFY,  # same messages as verify; the runner forces thinking on
    "few_shot_2": {"system": SYSTEM + ANTI_REFUSAL, "user": USER, "shots": FEWSHOT},
    "three_way": {"system": SYSTEM_THREE_WAY + ANTI_REFUSAL, "user": USER_THREE_WAY, "shots": []},
    "contrastive": {
        "system": SYSTEM_REWRITE + ANTI_REFUSAL, "user": USER_REWRITE, "shots": [],
        "compare_system": SYSTEM_CONTRASTIVE + ANTI_REFUSAL,
        "compare_user": USER_CONTRASTIVE,
    },
    "contrastive_equiv": {
        "system": SYSTEM_REWRITE_EQUIV + ANTI_REFUSAL, "user": USER_REWRITE, "shots": [],
        "compare_system": SYSTEM_CONTRASTIVE_EQUIV + ANTI_REFUSAL,
        "compare_user": USER_CONTRASTIVE_EQUIV,
    },
}


def build_messages(variant: str, text: str) -> list[dict]:
    spec = VARIANTS[variant]
    msgs = [{"role": "system", "content": spec["system"]}]
    msgs.extend(spec["shots"])
    msgs.append({"role": "user", "content": spec["user"].format(text=text)})
    return msgs


def build_contrastive_messages(original: str, reconstruction: str) -> list[dict]:
    """Second call of E6: original (A) versus its faithful reconstruction (B)."""
    spec = VARIANTS["contrastive"]
    return [
        {"role": "system", "content": spec["compare_system"]},
        {"role": "user", "content": spec["compare_user"].format(
            original=original, reconstruction=reconstruction)},
    ]


def build_equiv_contrastive_messages(original: str, reconstruction: str) -> list[dict]:
    """Second call of E6b: original (A) versus reconstruction (B), with an EQUIVALENT option."""
    spec = VARIANTS["contrastive_equiv"]
    return [
        {"role": "system", "content": spec["compare_system"]},
        {"role": "user", "content": spec["compare_user"].format(
            original=original, reconstruction=reconstruction)},
    ]
