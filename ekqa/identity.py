"""Step 3a: identity verification from the trusted profile source.

The user ID comes from the caller (in production: the SSO / identity provider
token; here: the --user argument). It is looked up in the users sheet. The
question text is NEVER used to establish who the user is or what role they have.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class AccessDenied(Exception):
    """Raised when a user cannot be verified or is not allowed to use the system."""


@dataclass(frozen=True)
class Identity:
    user_id: str
    name: str
    department: str
    role: str
    access_scope: str | None
    status: str


def verify(user_id: str, users: pd.DataFrame, policy: dict) -> Identity:
    if not user_id:
        raise AccessDenied("No user ID supplied by the identity source.")
    match = users[users["User ID"].astype(str).str.strip() == str(user_id).strip()]
    if len(match) != 1:
        raise AccessDenied(f"User {user_id!r} is not in the trusted profile source.")
    u = match.iloc[0]
    status = str(u.get("Account Status") or "").strip()
    if status not in policy.get("active_statuses", ["Active"]):
        raise AccessDenied(f"Account {user_id} is not active (status: {status or 'unknown'}).")
    role = str(u.get("Role") or "").strip()
    if role not in policy["roles"]:
        raise AccessDenied(f"Role {role!r} has no access rule defined.")
    scope = u.get("Access Scope")
    return Identity(
        user_id=str(u["User ID"]).strip(),
        name=str(u.get("Display Name") or ""),
        department=str(u.get("Primary Department") or "").strip(),
        role=role,
        access_scope=None if pd.isna(scope) else str(scope),
        status=status,
    )
