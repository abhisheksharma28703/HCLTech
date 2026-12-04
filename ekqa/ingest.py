"""Step 1: ingest every workbook sheet and every PDF page into one combined dataset.

Rules followed here:
* Every sheet is read (pandas, sheet_name=None). The real header row is detected,
  because Enterprise_Repository has a blank first row.
* Each spreadsheet row becomes readable "Column: value" text; the original
  columns are kept untouched in ``original_columns`` (JSON).
* Each PDF page becomes its own record.
* Metadata is only copied from the source. Nothing missing is guessed: a field
  that does not exist in the source stays empty (and step 2 flags it).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from . import config

COLUMNS = [
    "record_id", "record_type", "source_type", "source_file", "sheet", "row", "page",
    "department", "suggested_department", "owner", "date", "approval_status",
    "sensitivity", "trust_flag", "title", "document_type", "review_cycle",
    "applicability", "text", "search_text", "body", "content_hash",
    "original_columns", "file_metadata", "origin",
]

_OWNER_RE = re.compile(r"Record owner:\s*([^.]+)\.")
_CYCLE_RE = re.compile(r"Review cycle:\s*([^.]+)\.")
_APPLIC_RE = re.compile(r"Applicability:\s*([^.]+)\.")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def content_hash(text: str) -> str:
    """Hash of lower-cased, whitespace-normalized text (for exact-duplicate checks)."""
    return hashlib.sha256(normalize_space(text).lower().encode("utf-8")).hexdigest()[:16]


def core_text(body: str) -> str:
    """The passage itself: the text before the embedded 'Record owner' metadata
    and the data-quality notes that follow it."""
    return re.split(r"\s*Record owner:", body or "", maxsplit=1)[0].strip()


def make_search_text(department, body: str) -> str:
    """Text used for TF-IDF. Titles, topics and document types are left out because
    the data shows they are unreliable (the same passage appears under 8 different
    titles), and the embedded notes are left out because they describe record
    quality, not content. Those stay in ``text`` and are shown as caveats."""
    core = core_text(body)
    return f"Department: {department} | {core}" if department else core


def parse_embedded_metadata(text: str) -> dict:
    """Pull the metadata sentences that the sources embed in their text."""
    def grab(rx):
        m = rx.search(text or "")
        return m.group(1).strip() if m else None
    return {"owner": grab(_OWNER_RE), "review_cycle": grab(_CYCLE_RE),
            "applicability": grab(_APPLIC_RE)}


def _clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def detect_header_row(raw: pd.DataFrame, scan: int = 10) -> int:
    """Return the index of the first row that looks like a header: at least two
    non-empty cells and every non-empty cell is text."""
    for i in range(min(scan, len(raw))):
        cells = [c for c in raw.iloc[i].tolist() if _clean(c) is not None]
        if len(cells) >= 2 and all(isinstance(c, str) for c in cells):
            return i
    return 0


def row_to_text(row: dict, skip: set[str] | None = None) -> str:
    """Render a row as 'Column: value | Column: value', skipping empty cells."""
    skip = skip or set()
    parts = [f"{k}: {v}" for k, v in row.items() if v is not None and k not in skip]
    return " | ".join(parts)


def read_workbook(path: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Read every sheet. Returns (records, sheets) where ``sheets`` holds each
    sheet as a clean DataFrame (with an ``excel_row`` column) for later use."""
    path = Path(path)
    raw_sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    records, sheets = [], {}
    for sheet_name, raw in raw_sheets.items():
        h = detect_header_row(raw)
        headers = [normalize_space(c) if _clean(c) is not None else f"column_{j + 1}"
                   for j, c in enumerate(raw.iloc[h].tolist())]
        body = raw.iloc[h + 1:].copy()
        body.columns = headers
        body["excel_row"] = body.index + 1  # pandas index 0 == Excel row 1
        body = body[body.drop(columns="excel_row").map(_clean).notna().any(axis=1)]
        sheets[sheet_name] = body.reset_index(drop=True)
        record_type = config.SHEET_TYPES.get(sheet_name, "reference")

        for _, r in body.iterrows():
            orig = {c: _clean(r[c]) for c in headers}
            raw_text = orig.get("Raw_Text") or ""
            meta = parse_embedded_metadata(raw_text)
            excel_row = int(r["excel_row"])
            records.append({
                "record_id": f"XLSX:{sheet_name}:R{excel_row}",
                "record_type": record_type,
                "source_type": "xlsx",
                "source_file": path.name,
                "sheet": sheet_name,
                "row": excel_row,
                "page": None,
                "department": orig.get("Department"),
                "suggested_department": None,
                "owner": meta["owner"],
                # The workbook has no date or approval column: left empty on purpose.
                "date": orig.get("Date") or orig.get("Effective_Date"),
                "approval_status": orig.get("Approval_Status"),
                "sensitivity": orig.get("Sensitivity"),
                "trust_flag": orig.get("Trust_Flag"),
                "title": orig.get("Title"),
                "document_type": orig.get("Document_Type"),
                "review_cycle": meta["review_cycle"],
                "applicability": meta["applicability"],
                "text": row_to_text(orig),
                "search_text": (make_search_text(orig.get("Department"), raw_text) if raw_text
                                else row_to_text(orig, skip=config.GOVERNANCE_COLUMNS)),
                "body": raw_text or row_to_text(orig),
                "content_hash": content_hash(raw_text or row_to_text(orig)),
                "original_columns": json.dumps(orig, default=str, ensure_ascii=False),
                "file_metadata": None,
            })
    return pd.DataFrame(records, columns=COLUMNS), sheets


def _department_from_owner(owner: str | None, known: set[str]) -> str | None:
    """'HR Operations' -> 'HR' only if 'HR' is a department that exists in the
    workbook. This is a *suggestion* for a human reviewer, never an access label."""
    if not owner:
        return None
    candidate = re.sub(r"\s+Operations$", "", owner).strip()
    return candidate if candidate in known else None


def read_pdf(path: Path, known_departments: set[str] | None = None) -> pd.DataFrame:
    """One record per page. PDFs carry no department or sensitivity, so those stay
    empty; the file's own creation date is stored as file metadata, not as the
    document date."""
    path = Path(path)
    reader = PdfReader(str(path))
    info = reader.metadata or {}
    file_meta = {k.lstrip("/"): str(v) for k, v in dict(info).items()}
    file_meta["page_count"] = len(reader.pages)
    records = []
    for i, page in enumerate(reader.pages, start=1):
        text = normalize_space(page.extract_text() or "")
        meta = parse_embedded_metadata(text)
        records.append({
            "record_id": f"PDF:{path.name}:p{i}",
            "record_type": "knowledge",
            "source_type": "pdf",
            "source_file": path.name,
            "sheet": None,
            "row": None,
            "page": i,
            "department": None,
            "suggested_department": _department_from_owner(meta["owner"], known_departments or set()),
            "owner": meta["owner"],
            "date": None,
            "approval_status": None,
            "sensitivity": None,
            "trust_flag": None,
            "title": file_meta.get("Title") or None,
            "document_type": None,
            "review_cycle": meta["review_cycle"],
            "applicability": meta["applicability"],
            "text": f"Source: {path.name} | Page: {i} | Content: {text}",
            "search_text": make_search_text(None, text),
            "body": text,
            "content_hash": content_hash(text),
            "original_columns": None,
            "file_metadata": json.dumps(file_meta, ensure_ascii=False),
        })
    return pd.DataFrame(records, columns=COLUMNS)


def build_dataset(workbook: Path = config.WORKBOOK_PATH,
                  pdf_dir: Path = config.PDF_DIR,
                  inbox: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (combined records, users table).

    Files in ``inbox`` (new uploads) go through exactly the same readers and are
    marked ``origin='upload'`` with an ``UPLOAD:`` record-ID prefix. Identity data
    is only ever taken from the baseline workbook, never from an upload."""
    inbox = config.INBOX_DIR if inbox is None else inbox
    wb_records, sheets = read_workbook(workbook)
    known = set(wb_records.loc[wb_records.record_type == "knowledge", "department"].dropna())
    pdf_frames = [read_pdf(p, known) for p in sorted(Path(pdf_dir).glob("*.pdf"))]
    frames = [wb_records.assign(origin="baseline")]
    frames += [f.assign(origin="baseline") for f in pdf_frames if not f.empty]
    for f in upload_files(inbox):
        if f.suffix.lower() == ".pdf":
            up = read_pdf(f, known)
        else:
            up, _ = read_workbook(f)
            # An uploaded workbook can never add or change users.
            up = up[up.record_type != "identity"]
        if not up.empty:
            frames.append(up.assign(origin="upload", record_id="UPLOAD:" + up.record_id))
    records = pd.concat(frames, ignore_index=True)
    users = sheets.get("users", pd.DataFrame())
    return records, users


UPLOAD_SUFFIXES = {".pdf", ".xlsx", ".xls"}


def upload_files(inbox: Path | None) -> list[Path]:
    if not inbox or not Path(inbox).exists():
        return []
    return sorted(p for p in Path(inbox).iterdir() if p.suffix.lower() in UPLOAD_SUFFIXES)


def save(records: pd.DataFrame, users: pd.DataFrame) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    records.to_csv(config.RECORDS_PATH, index=False)
    users.to_csv(config.USERS_PATH, index=False)


def load_records() -> pd.DataFrame:
    return pd.read_csv(config.RECORDS_PATH, dtype=object, keep_default_na=False).replace({"": None})


def summarize(records: pd.DataFrame) -> str:
    lines = [f"Total records: {len(records)}"]
    lines.append(records.groupby(["source_type", "record_type"]).size().rename("records").to_string())
    k = records[records.record_type == "knowledge"]
    lines.append("\nKnowledge records with an empty field:")
    for col in ["department", "owner", "date", "approval_status", "sensitivity", "trust_flag"]:
        lines.append(f"  {col:16s} {int(k[col].isna().sum()):4d} of {len(k)}")
    return "\n".join(lines)
