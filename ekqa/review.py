"""Step 5a: human review decisions.

A person records a decision per record in data/review_decisions.csv. Only these
decisions can release a held record, set a missing department or sensitivity,
or set approval_status. Quality flags stay attached either way, so caveats keep
showing and suspicious sentences are still never quoted.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from . import config
from .policy import load_policy

DECISIONS_PATH = config.DATA_DIR / "review_decisions.csv"
DECISION_COLUMNS = ["record_id", "decision", "department", "sensitivity", "reviewer", "reviewed_at", "note"]


def load_decisions() -> pd.DataFrame:
    if not DECISIONS_PATH.exists():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    return pd.read_csv(DECISIONS_PATH, dtype=str, keep_default_na=False).replace({"": None})


def record_decision(record_id: str, decision: str, reviewer: str, knowledge: pd.DataFrame,
                    department: str | None = None, sensitivity: str | None = None,
                    note: str | None = None) -> dict:
    """Validate and append one decision. Raises ValueError on anything invalid."""
    if decision not in {"approve", "reject"}:
        raise ValueError("decision must be 'approve' or 'reject'")
    if not reviewer:
        raise ValueError("a reviewer name is required")
    match = knowledge[knowledge.record_id == record_id]
    if match.empty:
        raise ValueError(f"unknown record {record_id}")
    rec = match.iloc[0]
    known_depts = set(knowledge.loc[knowledge.origin == "baseline", "department"].dropna())
    policy = load_policy()
    allowed_labels = set(policy["levels"]) | set(policy.get("sensitivity_aliases", {}))
    if decision == "approve":
        dept = department or rec.department
        sens = sensitivity or rec.sensitivity
        if not dept or dept not in known_depts:
            raise ValueError(f"approve needs a known department (one of: {', '.join(sorted(known_depts))})")
        if not sens or sens not in allowed_labels:
            raise ValueError(f"approve needs a sensitivity label (one of: {', '.join(sorted(allowed_labels))})")
    row = {"record_id": record_id, "decision": decision, "department": department,
           "sensitivity": sensitivity, "reviewer": reviewer,
           "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note}
    decisions = pd.concat([load_decisions(), pd.DataFrame([row])], ignore_index=True)
    DECISIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(DECISIONS_PATH, index=False)
    return row


def apply_decisions(checked: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """The latest decision per record wins."""
    out = checked.copy()
    latest = decisions.drop_duplicates("record_id", keep="last").set_index("record_id")
    for idx, r in out.iterrows():
        if r.record_id not in latest.index:
            continue
        d = latest.loc[r.record_id]
        if d.decision == "approve":
            if d.department:
                out.at[idx, "department"] = d.department
            if d.sensitivity:
                out.at[idx, "sensitivity"] = d.sensitivity
            out.at[idx, "approval_status"] = "approved"
            out.at[idx, "hold_for_review"] = False
            out.at[idx, "hold_reason"] = ""
        else:
            out.at[idx, "approval_status"] = "rejected"
            out.at[idx, "hold_for_review"] = True
            out.at[idx, "hold_reason"] = "rejected by reviewer"
        out.at[idx, "reviewed_by"] = d.reviewer
    return out
