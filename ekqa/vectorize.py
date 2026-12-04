"""Step 2b: TF-IDF vectors for every knowledge record.

A light, rule-based suffix stripper (no external NLP library, no embeddings) lets
"suspect" match "suspected" and "release" match "releases".
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

_TOKEN = re.compile(r"[a-z][a-z0-9&\-]+")
_SUFFIXES = ("ingly", "edly", "ing", "ed", "es", "s")


def stem(word: str) -> str:
    if len(word) > 4:
        for suf in _SUFFIXES:
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                if suf == "s" and word.endswith(("ss", "us", "is")):
                    break
                word = word[: -len(suf)]
                break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def analyze(text: str) -> list[str]:
    tokens = [stem(t) for t in _TOKEN.findall((text or "").lower()) if t not in ENGLISH_STOP_WORDS]
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=analyze, sublinear_tf=True, min_df=1)


def fit_transform(texts):
    vec = make_vectorizer()
    matrix = vec.fit_transform(texts)
    return vec, matrix
