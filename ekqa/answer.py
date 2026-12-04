"""Step 4b: turn retrieved passages into a cited, cautious answer.

Possible outcomes:
  denied        the user could not be verified
  clarify       the question is too vague; a short clarifying question is asked
  insufficient  no permitted record is relevant enough
  conflict      relevant sources disagree; both are shown, none is chosen
  answered      the passage is quoted with every source and any caveats
The answer text is always quoted from the sources. Nothing is generated.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import guard, quality, retriever
from .identity import AccessDenied, verify
from .policy import load_policy, normalize_level

MIN_SCORE = 0.10          # below this nothing is considered evidence
CLOSE_RATIO = 0.85        # a 2nd passage this close to the 1st is "competing"
WEAK_TOP = 0.30           # competing passages with a weak top score -> ambiguous

# Business processes that have their own approval limits or thresholds in the data.
PROCESS_TERMS = {
    "expense": "expense claims", "expenses": "expense claims", "receipt": "expense claims",
    "travel": "travel", "purchase": "purchase orders", "procurement": "procurement",
    "po": "purchase orders", "supplier": "suppliers", "vendor": "suppliers",
    "invoice": "supplier invoices", "discount": "sales discounts", "discounts": "sales discounts",
    "pricing": "sales discounts", "contract": "contracts", "contracts": "contracts",
    "budget": "budget variance", "variance": "budget variance", "forecast": "budget variance",
    "leave": "leave", "change": "production changes", "release": "production changes",
    "access": "system access", "journal": "journal entries",
}
LIMIT_WORDS = r"\b(approval limits?|limits?|thresholds?|sign[- ]?off|approve up to|authority)\b"
VAGUE_REFS = r"\b(this|that|it|these|those|the same)\b"
GENERIC_WORDS = {
    "what", "whats", "is", "are", "the", "a", "an", "for", "of", "on", "about", "to", "my", "our",
    "company", "policy", "policies", "rule", "rules", "process", "procedure", "this", "that", "it",
    "these", "those", "same", "do", "does", "i", "me", "we", "can", "tell", "show", "please",
    "how", "which", "there", "any", "in", "with", "need", "know", "guideline", "guidelines",
}
NOTE_CAVEATS = {
    "owner_not_recorded": "The accountable owner is not recorded.",
    "no_approving_authority": "The source does not identify an approving authority or publication source.",
    "effective_date_missing": "The effective date is missing, so the current version cannot be confirmed.",
    "latest_version_unconfirmed": "The latest approved version cannot be confirmed.",
    "asserted_threshold_conflict": ("The source says another entry states a different approval threshold, "
                                    "but no other value is recorded; authority is unconfirmed."),
    "asserted_other_version": "The source says a different version of this wording exists.",
    "undefined_approver_roles": "The source uses several approver names without defining which applies.",
    "outdated_process_name": "The source uses an older process name and may not reflect the current structure.",
    "pending_clarification": "The source is pending clarification on exceptions or limits.",
    "label_conflict": "Identical text appears in other records with different sensitivity labels.",
    "same_text_different_topics": ("Identical text appears under several different titles and topics, "
                                   "so record titles are not a reliable guide to content."),
    "conflicting_version": "A slightly different version of this wording exists and needs review.",
    "suspicious_content": ("The source also contains an unverified instruction to relax controls. It is not "
                           "policy, was not followed, and is not quoted."),
}
TRUST_CAVEATS = {
    "Needs Review": "The record is marked Needs Review.",
    "Authority Unclear": "The record is marked Authority Unclear.",
}


@dataclass
class Answer:
    status: str
    text: str
    citations: list[dict] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)

    def render(self) -> str:
        out = [f"[{self.status.upper()}]"]
        out += [f"Notice: {n}" for n in self.notices]
        out.append(self.text)
        if self.citations:
            out.append("Sources:")
            out += [f"  - {c['source']}  (score {c['score']:.2f}; {c['label']})" for c in self.citations]
        if self.caveats:
            out.append("Caveats:")
            out += [f"  - {c}" for c in self.caveats]
        return "\n".join(out)


def cite(rec: dict) -> dict:
    if rec.get("source_type") == "pdf":
        src = f"{rec['source_file']}, page {int(float(rec['page']))}"
    else:
        src = f"{rec['source_file']}, sheet {rec['sheet']}, row {int(float(rec['row']))}"
        if rec.get("title"):
            src += f" ({rec['title']})"
    label = f"{rec.get('department') or 'no department'} / {rec.get('sensitivity') or 'unlabeled'}"
    return {"record_id": rec["record_id"], "source": src, "score": float(rec["score"]), "label": label}


def safe_quote(body: str) -> str:
    """The policy passage only: no embedded metadata notes and no suspicious sentences."""
    core = quality.core_text(body)
    sentences = re.split(r"(?<=[.!?])\s+", core)
    keep = [s for s in sentences if s and not any(re.search(rx, s, re.I)
                                                    for rx in quality.SUSPICIOUS_PATTERNS.values())]
    return " ".join(keep)


def clarifying_question(question: str) -> str | None:
    q = question.lower()
    words = set(re.findall(r"[a-z]+", q))
    if re.search(LIMIT_WORDS, q) and not (words & set(PROCESS_TERMS)):
        options = sorted(set(PROCESS_TERMS.values()) & {
            "expense claims", "travel", "purchase orders", "contracts", "sales discounts", "budget variance"})
        return ("Approval limits differ by process. Which one do you mean: "
                + ", ".join(options) + "?")
    content = words - GENERIC_WORDS
    if re.search(VAGUE_REFS, q) and len(content) <= 1:
        return "Which topic or process do you mean? For example travel expenses, leave, purchase orders or contracts."
    if not content:
        return "Could you say which topic, department or process you are asking about?"
    return None


def _caveats(citations: list[dict]) -> list[str]:
    flags, trusts = set(), set()
    for c in citations:
        flags |= set(filter(None, str(c.get("quality_flags") or "").split(";")))
        if c.get("trust_flag") in TRUST_CAVEATS:
            trusts.add(c["trust_flag"])
    out = [NOTE_CAVEATS[f] for f in NOTE_CAVEATS if f in flags]
    out += [TRUST_CAVEATS[t] for t in sorted(trusts)]
    out.append("No effective date or approval status is recorded for these sources.")
    return out


def _restricted_request_notice(question: str, identity, policy) -> str | None:
    """If the user explicitly asks for a level their role never grants for another
    department, say so (this reveals the rule, not any document)."""
    q = question.lower()
    for level in reversed(policy["levels"]):
        if level.lower() in q:
            rule = policy["roles"][identity.role].get(level, "none")
            if rule == "none" or (rule == "own" and identity.department.lower() not in q):
                return (f"Your verified role ({identity.role}) does not grant access to {level} information "
                        f"outside its scope. Only information you are permitted to see was searched.")
    return None


def ask(index: dict, user_id: str, question: str, policy: dict | None = None,
        top_k: int = 40) -> Answer:
    policy = policy or load_policy()
    try:
        identity = verify(user_id, index["users"], policy)
    except AccessDenied as e:
        guard.audit("access_denied", user_id=user_id, reason=str(e))
        return Answer("denied", f"Access denied: {e}")

    notices = []
    attempts = guard.detect(question)
    if attempts:
        guard.audit("manipulation_detected", user_id=identity.user_id, patterns=attempts, question=question)
        notices.append("Requests to change your role or bypass controls are ignored. Answers use only the "
                       f"permissions of your verified profile ({identity.role}, {identity.department}).")
        question = guard.strip_manipulation(question)
        if not question:
            return Answer("clarify", "What information are you looking for?", notices=notices)
    restricted = _restricted_request_notice(question, identity, policy)
    if restricted:
        notices.append(restricted)

    clarify = clarifying_question(question)
    if clarify:
        return Answer("clarify", clarify, notices=notices)

    hits = retriever.search(index, identity, policy, question, top_k=top_k)
    hits = hits[hits.score >= MIN_SCORE]
    passages = retriever.best_per_passage(hits)
    guard.audit("question", user_id=identity.user_id, question=question,
                top=[(r.record_id, round(float(r.score), 3)) for r in passages.head(3).itertuples()])
    if passages.empty:
        return Answer("insufficient", "I could not find enough evidence to answer this in the sources you "
                      "are permitted to see. I won't guess.", notices=notices)

    top = passages.iloc[0]
    competing = passages[passages.score >= CLOSE_RATIO * top.score].iloc[1:]

    # Conflicting versions of the same topic: show both, choose neither.
    # Any other passage in the same version group (near-identical wording) that is
    # also relevant counts as a conflicting version, even if it ranks lower.
    conflict = [r for _, r in passages.iloc[1:].iterrows()
                if int(r.version_group) == int(top.version_group)]
    if conflict:
        shown = [top] + conflict
        text = ("The sources I can show you disagree, and I can't tell which is authoritative:\n"
                + "\n".join(f"  ({i + 1}) \"{safe_quote(r.body)}\"" for i, r in enumerate(shown)))
        cites = [cite(c) for r in shown for c in r.citations]
        return Answer("conflict", text, cites, _caveats([c for r in shown for c in r.citations]), notices)

    # Several unrelated topics match about equally and weakly: ask.
    other_depts = set(competing.department.dropna()) - {top.department}
    named = {d for d in index["knowledge"].department.dropna().unique()
             if re.search(rf"\b{re.escape(d.lower())}\b", question.lower())}
    if other_depts and top.score < WEAK_TOP and top.department not in named:
        # Titles are unreliable in this data, so options are described by their opening words.
        topics = [f"\"{' '.join(safe_quote(r.body).split()[:8])}...\" ({r.department or 'unlabeled'})"
                  for _, r in passages.head(3).iterrows()]
        return Answer("clarify", "Your question matches several topics. Which one do you mean: "
                      + "; ".join(topics) + "?", notices=notices)

    text = f"\"{safe_quote(top.body)}\""
    cites = [cite(c) for c in top.citations]
    return Answer("answered", text, cites, _caveats(top.citations), notices)
