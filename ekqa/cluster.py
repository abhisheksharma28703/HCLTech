"""Step 2c: K-means clustering of the TF-IDF vectors.

Clusters are SUGGESTIONS that help a reviewer organize the collection. They are
never used to decide that records are duplicates, correct or authoritative, and
never used for access decisions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import config

SEED = 42
DISCLAIMER = ("Clusters are suggestions only. Being in the same cluster does not prove "
              "that records are duplicates, correct, current or authoritative.")


def choose_k(matrix, k_min: int = 5, k_max: int = 45) -> tuple[int, dict[int, float]]:
    """Pick k with the best silhouette score (cosine) in [k_min, k_max]."""
    # K-means cannot find more clusters than there are distinct vectors.
    n_distinct = len({row.tobytes() for row in matrix.toarray().round(8)})
    k_max = min(k_max, n_distinct - 1, matrix.shape[0] - 1)
    k_min = min(k_min, k_max)
    scores = {}
    for k in range(k_min, k_max + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(matrix)
        scores[k] = float(silhouette_score(matrix, labels, metric="cosine"))
    best = max(scores, key=scores.get)
    return best, scores


def fit(matrix, k: int | None = None) -> tuple[KMeans, dict[int, float]]:
    scores = {}
    if k is None:
        k, scores = choose_k(matrix)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(matrix)
    return km, scores


def top_terms(km: KMeans, vectorizer, n: int = 8) -> dict[int, list[str]]:
    terms = np.array(vectorizer.get_feature_names_out())
    return {c: terms[np.argsort(center)[::-1][:n]].tolist()
            for c, center in enumerate(km.cluster_centers_)}


def report(records: pd.DataFrame, km: KMeans, vectorizer) -> pd.DataFrame:
    """One row per cluster: size, top terms, department / sensitivity / source mix."""
    terms = top_terms(km, vectorizer)
    rows = []
    for c, g in records.groupby("cluster"):
        rows.append({
            "cluster": c,
            "size": len(g),
            "top_terms": ", ".join(terms[int(c)]),
            "departments": g.department.fillna("(none)").value_counts().to_dict(),
            "sensitivity_mix": g.sensitivity.fillna("(none)").value_counts().to_dict(),
            "sources": g.source_type.value_counts().to_dict(),
            "distinct_passages": g.passage_group.nunique() if "passage_group" in g else None,
            "members": ";".join(g.record_id),
            "note": DISCLAIMER,
        })
    return pd.DataFrame(rows)
