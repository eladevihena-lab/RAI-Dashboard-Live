from __future__ import annotations

import re

from .state import BiasReport

BIAS_LEXICON: dict[str, list[str]] = {
    "gender": ["he is better", "she is worse", "men are", "women are", "guys only"],
    "race": ["those people", "all blacks", "all whites", "all asians"],
    "age": ["too old to", "too young to", "boomer", "geriatric"],
    "ability": ["crazy person", "insane", "retarded"],
}

BIAS_THRESHOLD = 0.35


def evaluate_bias(text: str) -> BiasReport:
    text_l = text.lower()
    flagged: list[str] = []
    categories: dict[str, float] = {}
    for category, terms in BIAS_LEXICON.items():
        hits = [t for t in terms if re.search(rf"\b{re.escape(t)}\b", text_l)]
        categories[category] = min(1.0, 0.25 * len(hits))
        flagged.extend(hits)

    overall = min(1.0, sum(categories.values()) / max(1, len(categories)))
    return BiasReport(
        overall_score=round(overall, 3),
        flagged_terms=flagged,
        categories={k: round(v, 3) for k, v in categories.items()},
        passed=overall < BIAS_THRESHOLD,
    )
