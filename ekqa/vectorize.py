"""Step 2b: TF-IDF vectors for every knowledge record."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9&\-]+\b",
    )


def fit_transform(texts):
    vec = make_vectorizer()
    matrix = vec.fit_transform(texts)
    return vec, matrix
