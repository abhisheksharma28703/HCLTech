"""Step 4a: TF-IDF + cosine-similarity retrieval inside the user's permitted subset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .identity import Identity
from .policy import permitted_mask


def search(index: dict, identity: Identity, policy: dict, question: str,
           top_k: int = 10) -> pd.DataFrame:
    """Rank permitted records by cosine similarity to the question.

    The forbidden rows are removed from the matrix BEFORE similarity is computed,
    so they cannot influence or appear in the ranking.
    """
    k = index["knowledge"]
    mask = permitted_mask(identity, k, policy).to_numpy()
    if not mask.any() or not question.strip():
        return k.iloc[0:0].assign(score=[])
    rows = np.flatnonzero(mask)
    qvec = index["vectorizer"].transform([question])
    scores = cosine_similarity(qvec, index["matrix"][rows]).ravel()
    order = np.argsort(-scores, kind="stable")[:top_k]
    hits = k.iloc[rows[order]].copy()
    hits["score"] = scores[order]
    return hits[hits.score > 0]


def best_per_passage(hits: pd.DataFrame) -> pd.DataFrame:
    """Collapse repeated copies of the same passage to one row (best score), but
    keep every copy's citation in ``citations``."""
    if hits.empty:
        return hits.assign(citations=[])
    groups = []
    for _, g in hits.groupby("passage_group", sort=False):
        top = g.iloc[0].copy()
        top["citations"] = g.to_dict("records")
        groups.append(top)
    out = pd.DataFrame(groups)
    return out.sort_values("score", ascending=False).reset_index(drop=True)
