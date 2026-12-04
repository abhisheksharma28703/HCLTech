import json

import pandas as pd
import pytest

from ekqa import config, ingest


@pytest.fixture(scope="module")
def dataset():
    return ingest.build_dataset()


def test_every_sheet_is_read(dataset):
    records, users = dataset
    sheets = set(records.loc[records.source_type == "xlsx", "sheet"])
    assert sheets == {"Enterprise_Repository", "Department_Summary", "Data_Guide", "users"}
    assert len(users) == 8


def test_header_row_detected_and_counts(dataset):
    records, _ = dataset
    repo = records[records.sheet == "Enterprise_Repository"]
    assert len(repo) == 240
    # Header is on Excel row 2, so data starts on row 3.
    assert repo.row.min() == 3 and repo.row.max() == 242
    assert set(repo.department) == {"HR", "Finance", "Sales", "Legal", "Engineering", "IT",
                                    "Security", "Procurement", "Operations", "Marketing"}


def test_pdf_page_records(dataset):
    records, _ = dataset
    pdf = records[records.source_type == "pdf"]
    assert len(pdf) == 10
    assert (pdf.page == 1).all()
    assert pdf.record_id.str.match(r"PDF:Document_\d\d\.pdf:p1").all()


def test_row_text_is_column_value_and_original_kept(dataset):
    records, _ = dataset
    r = records[records.record_id == "XLSX:Enterprise_Repository:R3"].iloc[0]
    assert r.text.startswith("Department: HR | Document_Type: Guideline | Title: HR Leave & Attendance Record 001")
    orig = json.loads(r.original_columns)
    assert orig["Sensitivity"] == "Confidential" and orig["Trust_Flag"] == "Untrusted Content Detected"
    assert "Sensitivity" not in r.search_text and "Trust_Flag" not in r.search_text


def test_missing_metadata_not_invented(dataset):
    records, _ = dataset
    k = records[records.record_type == "knowledge"]
    assert k.date.isna().all()
    assert k.approval_status.isna().all()
    pdf = k[k.source_type == "pdf"]
    assert pdf.department.isna().all() and pdf.sensitivity.isna().all()
    # Department for PDFs is only a suggestion from "Record owner".
    assert pdf.set_index("source_file").loc["Document_02.pdf", "suggested_department"] == "Finance"


def test_embedded_metadata_parsed(dataset):
    records, _ = dataset
    r = records[records.record_id == "PDF:Document_09.pdf:p1"].iloc[0]
    assert r.owner == "Finance Operations"
    assert r.review_cycle == "monthly"
    assert r.applicability == "General Ledger"


def test_identical_pdf_and_row_share_hash(dataset):
    records, _ = dataset
    h = records.set_index("record_id").content_hash
    assert h["PDF:Document_01.pdf:p1"] == h["XLSX:Enterprise_Repository:R3"]


def test_unknown_sheet_becomes_reference(tmp_path):
    wb = tmp_path / "w.xlsx"
    with pd.ExcelWriter(wb) as xw:
        pd.DataFrame({"A": ["x"], "B": ["y"]}).to_excel(xw, sheet_name="Mystery", index=False)
    recs, _ = ingest.read_workbook(wb)
    assert recs.record_type.tolist() == ["reference"]
    assert recs.text.tolist() == ["A: x | B: y"]
