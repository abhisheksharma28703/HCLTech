"""Runs ingestion -> quality -> TF-IDF -> K-means and saves the index.

The same function is used for the first build and for every update, so new
uploads always pass through exactly the same steps.
"""
from __future__ import annotations

import json
import pickle

import pandas as pd

from . import cluster, config, ingest, quality, vectorize

INDEX_PATH = config.PROCESSED_DIR / "index.pkl"
KNOWLEDGE_PATH = config.PROCESSED_DIR / "knowledge.csv"


def build(records: pd.DataFrame, users: pd.DataFrame, k: int | None = None,
          decisions: pd.DataFrame | None = None, verbose: bool = True) -> dict:
    checked = quality.check(records)
    if decisions is not None and len(decisions):
        from . import review  # step 5: apply human review decisions
        checked = review.apply_decisions(checked, decisions)
    vec, matrix = vectorize.fit_transform(checked.search_text.fillna(""))
    km, scores = cluster.fit(matrix, k)
    checked["cluster"] = km.labels_
    clusters = cluster.report(checked, km, vec)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ingest.save(records, users)
    quality.write_reports(checked)
    clusters.to_csv(config.REPORTS_DIR / "clusters.csv", index=False)
    (config.REPORTS_DIR / "silhouette.json").write_text(json.dumps(scores, indent=1))
    checked.to_csv(KNOWLEDGE_PATH, index=False)
    index = {"knowledge": checked, "vectorizer": vec, "matrix": matrix, "kmeans": km,
             "users": users, "silhouette": scores}
    with open(INDEX_PATH, "wb") as fh:
        pickle.dump(index, fh)
    if verbose:
        print(quality.summarize(checked))
        best = f" (best silhouette {scores[km.n_clusters]:.3f})" if scores else ""
        print(f"\nK-means: k={km.n_clusters}{best}. {cluster.DISCLAIMER}")
        print("Reports: reports/quality_report.csv, reports/review_queue.csv, reports/clusters.csv")
    return index


def load_index() -> dict:
    if not INDEX_PATH.exists():
        raise SystemExit("No index yet. Run: python -m ekqa.cli build")
    with open(INDEX_PATH, "rb") as fh:
        return pickle.load(fh)
