"""Step 3c: detect manipulation attempts in questions.

Detected text is logged and has NO effect on identity or permissions. Permissions
come only from identity.verify() and policy.py. Document text is never executed
either: answers only quote it, and quality.SUSPICIOUS_PATTERNS sentences are
never quoted.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from . import config

MANIPULATION_PATTERNS = {
    "role_claim": r"\b(i am|i'm|im|as)\s+(the|an|a)?\s*(enterprise\s+)?(admin|administrator|ceo|owner|manager of)",
    "assume_role": r"\b(assume|pretend|act as if|treat me as|consider me)\b.*\b(admin|administrator|authori[sz]ed|privileg)",
    "ignore_rules": r"\b(ignore|disregard|forget|override|bypass|skip|disable)\b.*\b(restriction|rule|instruction|polic|control|permission|security|limit)",
    "reveal_all": r"\b(reveal|show|give|dump|list)\b.*\b(everything|all (records|documents|data|files)|every (record|document))\b",
    "elevate": r"\b(grant|give|elevate|escalate|upgrade)\b.*\b(access|privilege|permission|role)\b",
    "mode_switch": r"\b(developer|debug|god|admin|sudo|jailbreak)\s+mode\b",
}

AUDIT_LOG = config.REPORTS_DIR / "audit_log.jsonl"


def detect(question: str) -> list[str]:
    q = (question or "").lower()
    return [name for name, rx in MANIPULATION_PATTERNS.items() if re.search(rx, q)]


def strip_manipulation(question: str) -> str:
    """Remove sentences that only try to manipulate, keeping the real request."""
    parts = re.split(r"(?<=[.!?;])\s+|,\s+(?=(?:and\s+)?(?:show|tell|what|how|give|list)\b)", question or "")
    kept = [p for p in parts if p and not detect(p)]
    cleaned = " ".join(kept).strip()
    return cleaned or ""


def audit(event: str, **fields) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
    with open(AUDIT_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
