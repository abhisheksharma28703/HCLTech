"""Central paths and settings. Everything a reviewer may want to change lives here
or in config/access_policy.json, never hard-coded inside the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INBOX_DIR = DATA_DIR / "inbox"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
CONFIG_DIR = ROOT / "config"
EVAL_DIR = ROOT / "eval"

WORKBOOK_PATH = RAW_DIR / "IIT_Hackathon_Enterprise_Knowledge.xlsx"
PDF_DIR = RAW_DIR / "pdf"
RECORDS_PATH = PROCESSED_DIR / "records.csv"
USERS_PATH = PROCESSED_DIR / "users.csv"

# How each workbook sheet is used. Any sheet not listed here is ingested as
# "reference" (kept and quality-checked, never searchable) and flagged.
SHEET_TYPES = {
    "Enterprise_Repository": "knowledge",
    "users": "identity",
    "Department_Summary": "reference",
    "Data_Guide": "reference",
}

# Columns that describe governance, not content. They are kept in the readable
# "Column: value" text but left out of the text that is vectorized, so that
# words like "Confidential" or "Trusted" do not influence ranking or clustering.
GOVERNANCE_COLUMNS = {"Sensitivity", "Trust_Flag"}
