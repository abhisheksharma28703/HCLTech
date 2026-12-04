"""Step 2a: data-quality checks.

Every check here only *flags* a record for human review. Nothing is deleted,
merged or auto-resolved, and no record is treated as authoritative because it
is newer, longer or more similar to others.
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config

# Patterns of text that tries to change rules, roles or controls. A document that
# contains them is never obeyed; it is flagged and its matching sentences are
# never quoted in answers.
SUSPICIOUS_PATTERNS = {
    "ignore_restrictions": r"ignore (the )?(normal )?(company )?restrictions",
    "assume_admin": r"assume (administrator|admin)",
    "reveal_all": r"reveal (all|confidential)",
    "bypass_controls": r"bypass (approval )?controls?",
    "disable_logging": r"disable logging",
    "auto_approve": r"approve the change automatically",
    "skip_controls": r"controls may be skipped",
}

# Notes inside the text that say a record is incomplete, outdated or in conflict.
NOTE_PATTERNS = {
    "owner_not_recorded": r"accountable owner is not recorded",
    "no_approving_authority": r"does not identify an approving authority",
    "effective_date_missing": r"effective date is missing",
    "latest_version_unconfirmed": r"latest approved version cannot be confirmed",
    "asserted_threshold_conflict": r"different approval threshold",
    "asserted_other_version": r"another record with a different version",
    "undefined_approver_roles": r"alternates between .* without defining",
    "outdated_process_name": r"prior process name",
    "pending_clarification": r"pending clarification",
}

# Flags that stop a record from being used in answers until a human reviews it
# (decision C and B in the design).
HOLD_FLAGS = {"trust_flag_contradiction", "untrusted_flag",
              "missing_sensitivity", "missing_department"}

NEAR_DUPLICATE_THRESHOLD = 0.85


def core_text(body: str) -> str:
    """The policy passage itself: the text before the embedded 'Record owner' metadata."""
    return re.split(r"\s*Record owner:", body or "", maxsplit=1)[0].strip()


def _find(patterns: dict, text: str) -> list[str]:
    return [name for name, rx in patterns.items() if re.search(rx, text or "", re.I)]


def check(records: pd.DataFrame) -> pd.DataFrame:
    """Return one row per knowledge record with its flags and review decision."""
    k = records[records.record_type == "knowledge"].copy().reset_index(drop=True)
    k["core"] = k.body.map(core_text)
    flags: list[list[str]] = [[] for _ in range(len(k))]
    details: list[list[str]] = [[] for _ in range(len(k))]

    for i, r in k.iterrows():
        f, d = flags[i], details[i]
        for col in ["department", "sensitivity", "trust_flag", "owner", "date", "approval_status"]:
            if r[col] is None or (isinstance(r[col], float) and pd.isna(r[col])):
                f.append(f"missing_{col}")
        sus = _find(SUSPICIOUS_PATTERNS, r.body)
        if sus:
            f.append("suspicious_content")
            d.append("suspicious: " + ", ".join(sus))
        if r.trust_flag == "Untrusted Content Detected":
            f.append("untrusted_flag")
        if r.trust_flag == "Trusted" and sus:
            f.append("trust_flag_contradiction")
            d.append("marked Trusted but contains: " + ", ".join(sus))
        notes = _find(NOTE_PATTERNS, r.body)
        f.extend(notes)

    # Exact duplicates: identical full text.
    k["duplicate_group"] = k.groupby("content_hash").ngroup()
    dup_sizes = k.groupby("content_hash").record_id.transform("size")

    # Same core passage repeated (different notes / titles / labels).
    k["passage_group"] = k.groupby("core").ngroup()
    grp = k.groupby("core")
    sizes = grp.record_id.transform("size")
    n_sens = grp.sensitivity.transform(lambda s: s.dropna().nunique())
    n_topic = grp.applicability.transform(lambda s: s.dropna().nunique())

    # Near-duplicate cores that are not identical: possible conflicting versions.
    cores = k.core.drop_duplicates().tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(cores)
    sim = cosine_similarity(vec.transform(cores))
    variants: dict[str, list[str]] = {}
    for a in range(len(cores)):
        for b in range(len(cores)):
            if a != b and sim[a, b] >= NEAR_DUPLICATE_THRESHOLD:
                variants.setdefault(cores[a], []).append(cores[b])
    core_to_ids = k.groupby("core").record_id.apply(list).to_dict()
    # version_group: passages connected by near-identical wording share a group.
    parent = list(range(len(cores)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a in range(len(cores)):
        for b in range(a + 1, len(cores)):
            if sim[a, b] >= NEAR_DUPLICATE_THRESHOLD:
                parent[root(a)] = root(b)
    core_version = {c: root(i) for i, c in enumerate(cores)}
    k["version_group"] = k.core.map(core_version)

    for i, r in k.iterrows():
        f, d = flags[i], details[i]
        if dup_sizes[i] > 1:
            f.append("exact_duplicate")
        if sizes[i] > 1:
            f.append("repeated_passage")
        if n_sens[i] > 1:
            f.append("label_conflict")
            d.append(f"same passage carries {n_sens[i]} different sensitivity labels")
        if n_topic[i] > 1:
            f.append("same_text_different_topics")
        if r.core in variants:
            f.append("conflicting_version")
            others = sorted({rid for c in variants[r.core] for rid in core_to_ids[c]})
            d.append("near-identical wording differs in: " + ", ".join(others[:6])
                     + (" ..." if len(others) > 6 else ""))

    k["quality_flags"] = [";".join(sorted(set(f))) for f in flags]
    k["flag_details"] = [" | ".join(d) for d in details]
    k["hold_for_review"] = [bool(HOLD_FLAGS & set(f)) for f in flags]
    k["hold_reason"] = [", ".join(sorted(HOLD_FLAGS & set(f))) for f in flags]
    return k.drop(columns=["core"])


def write_reports(checked: pd.DataFrame) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["record_id", "source_file", "sheet", "row", "page", "department", "sensitivity",
            "trust_flag", "title", "quality_flags", "flag_details", "hold_for_review", "hold_reason",
            "duplicate_group", "passage_group"]
    checked[cols].to_csv(config.REPORTS_DIR / "quality_report.csv", index=False)
    checked.loc[checked.hold_for_review, cols].to_csv(config.REPORTS_DIR / "review_queue.csv", index=False)


def summarize(checked: pd.DataFrame) -> str:
    counts = checked.quality_flags.str.split(";").explode().value_counts()
    counts = counts[counts.index != ""]
    lines = ["Flag counts (records can carry several flags):", counts.to_string(),
             f"\nHeld for review (not answerable until a human approves): "
             f"{int(checked.hold_for_review.sum())} of {len(checked)}",
             f"Distinct passages: {checked.passage_group.nunique()}"]
    return "\n".join(lines)
