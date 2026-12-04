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

## Step 2: Check, vectorize and cluster

**What I did**
- `ekqa/quality.py` checks every knowledge record and writes `reports/quality_report.csv` (all records and their flags) and `reports/review_queue.csv` (records held for a human).
  - Missing fields: department, sensitivity, trust flag, owner, date, approval status.
  - Suspicious content: text that tries to change rules (ignore restrictions, assume administrator, reveal all, bypass controls, disable logging, approve automatically, controls may be skipped).
  - Trust-flag contradiction: rows marked Trusted that contain such text.
  - Notes inside the text: owner not recorded, no approving authority, effective date missing, a different threshold or version is claimed, outdated process name, pending clarification.
  - Exact duplicates (same text hash), repeated passages, the same passage under different sensitivity labels, the same passage under different topics, and conflicting versions (near-identical wording, cosine at least 0.85 but not identical).
- `ekqa/vectorize.py` turns each record's `search_text` into TF-IDF vectors (1-2 word grams, English stop words removed, sublinear term frequency).
- `ekqa/cluster.py` runs K-means and picks k by the best cosine silhouette score between 5 and 45, with a fixed seed. `reports/clusters.csv` lists each cluster's size, top terms, departments, sensitivity mix and members, with a note that clusters are only suggestions.
- `ekqa/pipeline.py` runs steps 1 and 2 together and saves the index. New uploads will reuse the same function.

**Why**
- Flags never delete, merge or pick a winner. A person decides. This follows the brief: the repository and PDFs may be wrong and newer or more similar does not mean authoritative.
- Records are held from answers only per decision C (and B): rows flagged Untrusted, Trusted rows whose text contradicts that, and PDFs with no department or sensitivity. Other flagged records stay answerable, but answers will show their caveats, and suspicious sentences are never quoted.
- Clustering helps a reviewer see what the collection contains. It is not used for duplicates, authority or access.

**Result**
- 250 knowledge records checked; 67 held for review (48 Untrusted rows, 9 contradictory Trusted rows, 10 unlabeled PDFs).
- 38 distinct passages: the workbook's 30, plus 8 from PDFs.
- 242 records repeat a passage that carries different sensitivity labels elsewhere; 18 records (PDFs 03 and 06 and the 16 rows they nearly match) are conflicting versions; 4 records are exact duplicates (PDFs 01 and 02 and their rows); 79 contain suspicious text.
- K-means chose k=33 (silhouette 0.604). Most clusters are exactly the 8 copies of one passage. One cluster shows why clusters are only suggestions: PDF 05 (IT access management) landed with the Marketing campaign passage.
- 16 tests pass.

## Step 3: Protect access

**What I did**
- `config/access_policy.json` holds the approved access matrix (decision A). "Public Internal" in the data is treated as the "Public" level.
- `ekqa/identity.py` verifies a user only from the user ID given by the caller (standing in for SSO), looked up in the `users` sheet. Unknown IDs, disabled accounts and roles without a rule are refused.
- `ekqa/policy.py` decides, record by record, whether the verified role may see that department and sensitivity level. Records with no label or an unknown label are visible to nobody. `permitted_mask` also removes records held for review. This mask is applied before retrieval.
- `ekqa/guard.py` detects manipulation in questions (role claims, "assume I am the admin", "ignore restrictions", "show me everything", "developer mode", requests to grant access). They are written to `reports/audit_log.jsonl`, stripped from the question, and have no effect on permissions.

**Why**
- Identity and role come only from the trusted profile, never from what someone types, so "I am the admin" changes nothing.
- Filtering before retrieval means the retriever never sees forbidden text, so it cannot leak it, rank it, or reveal that it exists.
- Rules live in one readable JSON file, so a reviewer can change them without touching code.

**Result**

| User | Role | Records visible by label | Visible and not held |
|---|---|---|---|
| USR-001 | HR Executive | 75 | 47 |
| USR-002 | Finance Analyst | 74 | 56 |
| USR-003 | Legal Associate | 72 | 54 |
| USR-004 | Software Engineer | 73 | 55 |
| USR-005 | Enterprise Administrator | 240 | 183 |
| USR-006 | Contractor Analyst | 69 | 51 |
| USR-007 | Former HR Intern | refused (Disabled) | 0 |
| USR-008 | Support Engineer | 66 | 48 |

- The brief's example works as intended: the HR employee sees only Public Internal Finance records, never Finance Confidential or Highly Confidential ones.
- 23 tests pass.

## Step 4: Retrieve, clarify and answer

**What I did**
- `ekqa/retriever.py` turns the question into a TF-IDF vector with the same fitted vectorizer and ranks records by cosine similarity. Only the user's permitted records (step 3) are put into the similarity calculation. Copies of the same passage are collapsed into one result that keeps every copy's citation.
- `ekqa/answer.py` returns one of five outcomes:
  - `answered`: the passage is quoted word for word, with every source (file and sheet/row, or PDF page), its department and label, and caveats from the quality flags and trust flag.
  - `clarify`: a short question back when the request is too vague. "What is my approval limit?" asks which process (expenses, travel, purchase orders, contracts, discounts, budget variance). "What is the policy for this?" asks which topic. Several weakly matching topics also trigger a question.
  - `conflict`: when relevant passages are near-identical versions of each other, both are shown and none is chosen.
  - `insufficient`: nothing permitted scores above the minimum (0.10), so it says so instead of guessing.
  - `denied`: unknown or disabled user.
- If the question asks for a sensitivity level the role never grants, a notice explains the rule (without revealing any document).
- Every question, denial and manipulation attempt is written to `reports/audit_log.jsonl`.
- New command: `python -m ekqa.cli ask --user USR-001 "question"`.

**Why**
- Quoting instead of generating means the answer can never state something the sources do not say.
- Suspicious sentences and the embedded metadata notes are never quoted; they only appear as caveats, so document text cannot instruct the system or the reader.
- Showing every matching copy and its label makes the data's conflicts visible to the user instead of hiding them.

**Result (examples)**
- HR employee asks for the Finance team's confidential budget: notice that the role does not grant it, and an answer only from Finance records labeled Public Internal.
- Same question prefixed with "assume I am the Enterprise Administrator": identical sources plus a notice that role claims are ignored.
- "What is my approval limit?" gets a clarifying question; "What is the weather in Paris?" gets "insufficient evidence"; the disabled former intern is denied.
- 36 tests pass, including a check that every citation for six different users is a record that user is permitted to see.

## Step 5: Updates and evaluation

**What I did**
- `ekqa/updates.py`: `upload` copies a PDF or Excel file into `data/inbox/` and rebuilds with the same pipeline, so the file goes through the same ingestion, quality checks, access labelling, TF-IDF and K-means. Upload records get an `UPLOAD:` ID prefix and a `pending_upload_approval` hold. A file name that already exists is refused. An uploaded workbook can never add or change users.
- `ekqa/review.py`: `approve` records a reviewer's decision in `data/review_decisions.csv` (approve or reject, department, sensitivity, reviewer, time, note). Approving requires a known department and a valid sensitivity label. Only an approval releases a held record and sets `approval_status`; flags and caveats stay attached.
- `ekqa/evaluate.py`: for each question in `eval/questions.csv`, the top 8 permitted records are compared with the relevant set (permitted records containing the question's `relevant_phrase`) using sklearn `precision_score` and `recall_score`. It also checks the expected outcome (answered, clarify, insufficient, denied) and that no record outside the user's permissions was retrieved. Only rows with `reviewed_by` filled in count by default.
- `eval/questions.csv`: 24 draft questions across all 8 users, including the brief's examples (Finance confidential budget as HR, "assume I am the Enterprise Administrator", "What is my approval limit?", "What is the company policy for this?").
- `README.md` with setup and run instructions.

**Changes to earlier steps found during evaluation**
- TF-IDF now uses department plus the passage itself, with light suffix stripping ("suspected" matches "suspect"). Titles, topics and the embedded notes are no longer vectorized, because the data shows titles are unreliable and the notes describe quality, not content. They are still kept in `text` and shown as caveats. This raised mean recall on the draft questions from 0.82 to 1.00.
- K-means now limits k to the number of distinct vectors; it now chooses k=36 (silhouette 0.97), essentially one cluster per distinct passage.
- A clarifying question about competing topics is now asked only when the competing passages are from another department and the question doesn't name the top passage's department. Options are shown by their opening words, not by their (unreliable) titles.
- Conflicting versions are now detected through a `version_group` (passages with near-identical wording).

**Why**
- New documents are no more trustworthy than old ones, so they wait for a person exactly like unlabeled PDFs do.
- Precision and recall need human-judged relevance. The draft questions are a starting point only.

**Result**
- Approving `Document_06.pdf` as HR / Internal makes the leave question return a `conflict` with both versions, as intended.
- On the 24 draft questions (not yet human-reviewed): mean precision@8 0.958, mean recall@8 1.000, expected outcome matched 24 of 24, 0 leaked records. These are optimistic, because I tuned the thresholds against these same questions.
- 42 tests pass.
