"""Step 5c: retrieval evaluation with human-reviewed questions.

eval/questions.csv columns:
  question_id, user_id, question, expected_status, relevant_phrase, reviewed_by, notes
* relevant_phrase identifies the relevant passage: every record the user is
  permitted to see whose text contains it is relevant (copies included).
  Leave it empty for questions where nothing should be retrieved.
* Only rows with a reviewed_by value count, unless --include-unreviewed is given.

For each question the top-k permitted records are compared with the relevant set
using sklearn's precision_score and recall_score. The run also checks that no
retrieved record is outside the user's permissions (leak check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from . import answer, config, retriever
from .identity import AccessDenied, verify
from .policy import load_policy, permitted_mask

QUESTIONS_PATH = config.EVAL_DIR / "questions.csv"


def evaluate(index: dict, questions: pd.DataFrame, k: int = 8,
             include_unreviewed: bool = False) -> pd.DataFrame:
    policy = load_policy()
    kn = index["knowledge"]
    rows = []
    for q in questions.itertuples():
        reviewed = bool(str(q.reviewed_by or "").strip())
        if not reviewed and not include_unreviewed:
            continue
        a = answer.ask(index, q.user_id, q.question, policy)
        row = {"question_id": q.question_id, "user_id": q.user_id, "question": q.question,
               "reviewed": reviewed, "expected_status": q.expected_status, "status": a.status,
               "status_ok": a.status == q.expected_status}
        try:
            ident = verify(q.user_id, index["users"], policy)
        except AccessDenied:
            rows.append({**row, "precision": np.nan, "recall": np.nan, "leaks": 0})
            continue
        if q.expected_status == "clarify":
            # The right behaviour is to ask, not to retrieve: no retrieval score.
            rows.append({**row, "precision": np.nan, "recall": np.nan, "leaks": 0})
            continue
        mask = permitted_mask(ident, kn, policy)
        permitted = kn[mask]
        phrase = str(q.relevant_phrase or "").strip().lower()
        y_true = permitted.body.str.lower().str.contains(phrase, regex=False) if phrase else \
            pd.Series(False, index=permitted.index)
        hits = retriever.search(index, ident, policy, q.question, top_k=k)
        hits = hits[hits.score >= answer.MIN_SCORE]
        y_pred = permitted.index.isin(hits.index)
        leaks = int((~hits.index.isin(permitted.index)).sum())
        if y_true.sum() == 0 and y_pred.sum() == 0:
            p = r = 1.0  # correctly retrieved nothing
        else:
            p = precision_score(y_true, y_pred, zero_division=0)
            r = recall_score(y_true, y_pred, zero_division=0)
        rows.append({**row, "relevant": int(y_true.sum()), "retrieved": int(y_pred.sum()),
                     "precision": p, "recall": r, "leaks": leaks})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, k: int) -> str:
    if results.empty:
        return "No reviewed questions to evaluate. Fill in reviewed_by in eval/questions.csv."
    scored = results.dropna(subset=["precision"])
    return "\n".join([
        f"Questions evaluated: {len(results)} (reviewed: {int(results.reviewed.sum())})",
        f"Mean precision@{k}: {scored.precision.mean():.3f}",
        f"Mean recall@{k}:    {scored.recall.mean():.3f}",
        f"Expected outcome matched: {int(results.status_ok.sum())} of {len(results)}",
        f"Leaked records (must be 0): {int(results.leaks.sum())}",
    ])
