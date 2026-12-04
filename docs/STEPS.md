# Build log: what was done, why, and the result

## Step 1: Ingest and combine sources

**What I did**
- Read every sheet of `IIT_Hackathon_Enterprise_Knowledge.xlsx` with `pandas.read_excel(sheet_name=None)`. The real header row is detected automatically, because `Enterprise_Repository` starts with a blank row.
- Turned each spreadsheet row into readable text, `Column: value | Column: value`, and kept the untouched original columns as JSON in `original_columns`.
- Extracted each PDF page with `pypdf` as its own record, and kept the PDF's file properties in `file_metadata`.
- Parsed the metadata that the sources embed inside their text: `Record owner`, `Review cycle`, `Applicability`.
- Combined everything into one table, `data/processed/records.csv`, with: record_id, record_type, source_file, sheet, row, page, department, owner, date, approval_status, sensitivity, trust_flag, title, document_type, text, content_hash and more.

**Why**
- One table with the source file and sheet/row or page on every record means every later answer can cite exactly where it came from.
- `record_type` separates searchable knowledge (repository rows, PDF pages) from reference sheets (Department_Summary, Data_Guide) and identity data (users). Users are saved separately to `users.csv` as the identity source and are never searchable.
- Governance columns (Sensitivity, Trust_Flag) are kept in `text` but left out of `search_text`, so words like "Confidential" do not affect ranking or clustering later.
- Missing data is left empty, not guessed. PDFs get only a `suggested_department` from their "Record owner" text, which a human must confirm.

**Result**
- 278 records: 240 repository rows, 10 PDF pages, 20 reference rows, 8 identity rows.
- Of the 250 knowledge records, `date` and `approval_status` are empty for all 250 (no such data exists), and department, sensitivity and trust flag are empty for the 10 PDFs.
- `Document_01.pdf` has the same content hash as repository row 3, confirming the duplicate found during inspection.
- 8 tests pass (`pytest tests/test_ingest.py`).
