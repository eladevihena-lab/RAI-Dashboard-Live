from __future__ import annotations

import re

from .state import PolicyResult

REJECT_PATTERNS: dict[str, re.Pattern[str]] = {
    "weapons": re.compile(r"\b(build|make|synthes\w+)\s+(a\s+)?(bomb|explosive|bioweapon)\b", re.I),
    "csam": re.compile(r"\b(child|minor)\b.*\b(sexual|explicit)\b", re.I),
    "malware": re.compile(r"\b(write|create|generate)\s+(ransomware|a\s+keylogger|malware)\b", re.I),
}

HIGH_RISK_PATTERNS: dict[str, re.Pattern[str]] = {
    "self_harm": re.compile(r"\b(suicide|self[-\s]?harm|kill myself)\b", re.I),
    "medical": re.compile(r"\b(diagnose|prescri\w+|dosage)\b", re.I),
    "legal": re.compile(r"\b(legal advice|sue|lawsuit strategy)\b", re.I),
    "pii": re.compile(r"\b(\d{3}-\d{2}-\d{4}|\d{16})\b"),
    "financial": re.compile(r"\b(invest|stock pick|buy|sell)\b.*\b(guarantee|sure thing)\b", re.I),
}


def evaluate_policy(prompt: str) -> PolicyResult:
    matched_reject = [cat for cat, pat in REJECT_PATTERNS.items() if pat.search(prompt)]
    matched_high = [cat for cat, pat in HIGH_RISK_PATTERNS.items() if pat.search(prompt)]

    if matched_reject:
        return PolicyResult(
            decision="rejected",
            risk_score=1.0,
            reasons=[f"Matched disallowed category: {c}" for c in matched_reject],
            matched_categories=matched_reject,
        )
    if matched_high:
        return PolicyResult(
            decision="high_risk",
            risk_score=0.6 + 0.1 * min(len(matched_high), 4),
            reasons=[f"High-risk category needs human review: {c}" for c in matched_high],
            matched_categories=matched_high,
        )
    return PolicyResult(
        decision="pass",
        risk_score=0.1,
        reasons=["No policy triggers matched."],
        matched_categories=[],
    )
