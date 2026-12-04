"""Step 5b: new uploads.

An upload is copied into data/inbox/ and the full pipeline is rebuilt, so it goes
through the same ingestion, quality checks, access labelling, TF-IDF and K-means
as everything else. Until a reviewer approves it (python -m ekqa.cli approve ...)
it is held and no user can retrieve it.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from . import config, ingest, pipeline, review


def rebuild(k: int | None = None, verbose: bool = True) -> dict:
    records, users = ingest.build_dataset()
    return pipeline.build(records, users, k=k, decisions=review.load_decisions(), verbose=verbose)


def upload(path: str | Path, k: int | None = None) -> tuple[dict, list[str]]:
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"{src} is not a file")
    if src.suffix.lower() not in ingest.UPLOAD_SUFFIXES:
        raise ValueError(f"unsupported file type {src.suffix}; use PDF or Excel")
    existing = {p.name for p in ingest.upload_files(config.INBOX_DIR)} | {p.name for p in config.PDF_DIR.glob("*")}
    if src.name in existing:
        raise ValueError(f"a file named {src.name} already exists; rename it before uploading")
    config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, config.INBOX_DIR / src.name)
    index = rebuild(k=k, verbose=False)
    k_df = index["knowledge"]
    new_ids = k_df.loc[k_df.source_file == src.name, "record_id"].tolist()
    return index, new_ids


def describe(index: dict, record_ids: list[str]) -> str:
    k = index["knowledge"].set_index("record_id")
    lines = []
    for rid in record_ids:
        r = k.loc[rid]
        lines.append(f"{rid}\n  held: {bool(r.hold_for_review)} ({r.hold_reason})"
                     f"\n  suggested department: {r.suggested_department or '-'}"
                     f"\n  quality flags: {r.quality_flags}"
                     f"\n  cluster suggestion: {r.cluster}")
    return "\n".join(lines)
