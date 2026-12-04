"""Step 3b: explicit, rule-based access control applied BEFORE retrieval.

A record is visible to a verified user only if the rule for the user's role and
the record's sensitivity level allows it. Records with no sensitivity label, or
a label the policy does not know, are visible to nobody.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config
from .identity import Identity

POLICY_PATH = config.CONFIG_DIR / "access_policy.json"


def load_policy(path: Path = POLICY_PATH) -> dict:
    return json.loads(Path(path).read_text())


def normalize_level(sensitivity, policy: dict) -> str | None:
    if sensitivity is None or (isinstance(sensitivity, float) and pd.isna(sensitivity)):
        return None
    s = str(sensitivity).strip()
    s = policy.get("sensitivity_aliases", {}).get(s, s)
    return s if s in policy["levels"] else None


def can_access(identity: Identity, department, sensitivity, policy: dict) -> bool:
    level = normalize_level(sensitivity, policy)
    if level is None:
        return False
    rule = policy["roles"].get(identity.role, {}).get(level, "none")
    if rule == "all":
        return True
    if rule == "own":
        return bool(department) and str(department) == identity.department
    return False


def access_mask(identity: Identity, knowledge: pd.DataFrame, policy: dict) -> pd.Series:
    """Boolean mask of records this user may see (sensitivity rules only)."""
    return pd.Series(
        [can_access(identity, d, s, policy) for d, s in zip(knowledge.department, knowledge.sensitivity)],
        index=knowledge.index,
    )


def answerable_mask(knowledge: pd.DataFrame) -> pd.Series:
    """Records not held for human review."""
    return ~knowledge.hold_for_review.astype(bool)


def permitted_mask(identity: Identity, knowledge: pd.DataFrame, policy: dict) -> pd.Series:
    """The only records the retriever is allowed to look at for this user."""
    return access_mask(identity, knowledge, policy) & answerable_mask(knowledge)
