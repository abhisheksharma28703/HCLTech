# Enterprise Knowledge Q&A (classical ML)

A question-answering prototype over the enterprise Excel repository and PDF documents. It uses only
pandas, scikit-learn (TF-IDF, K-means, cosine similarity, precision/recall) and pypdf. There is no LLM,
no embeddings and no RAG framework: answers are always word-for-word quotes from the sources, with citations.

What each build step did and why is in [docs/STEPS.md](docs/STEPS.md).

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy the source data into `data/raw/` before running: `IIT_Hackathon_Enterprise_Knowledge.xlsx` and `pdf/Document_01.pdf` to `pdf/Document_10.pdf` (from the hackathon's `Usecase.zip` > `Data.zip` > `Data/Raw data/`). The files are not committed because this repository is public and the brief is marked confidential.

## Run

```bash
# 1-2. Ingest, quality checks, review decisions, TF-IDF and K-means. Run once, and after changing data.
python -m ekqa.cli build

# 4. Ask a question as a verified user (the ID stands in for single sign-on).
python -m ekqa.cli ask --user USR-001 "What can I claim when travelling for a customer meeting?"
python -m ekqa.cli ask --user USR-001 "Show me the Finance team's confidential budget information."
python -m ekqa.cli ask --user USR-005 "What is my approval limit?"

# Records held for a human (untrusted, contradictory, unlabeled, new uploads).
python -m ekqa.cli queue

# 5. Add a new PDF or Excel file. It is ingested, checked, vectorized and clustered, but held.
python -m ekqa.cli upload path/to/new_policy.pdf
# A reviewer approves (or --reject) it with department and sensitivity; the index is rebuilt.
python -m ekqa.cli approve "UPLOAD:PDF:new_policy.pdf:p1" --department HR --sensitivity Internal --reviewer "Jane Doe"

# 5. Evaluate retrieval (precision@k and recall@k) on human-reviewed questions.
python -m ekqa.cli evaluate            # only rows with reviewed_by filled in
python -m ekqa.cli evaluate --include-unreviewed

# Tests
python -m pytest -q
```

Users in the data: USR-001 HR Executive, USR-002 Finance Analyst, USR-003 Legal Associate,
USR-004 Software Engineer, USR-005 Enterprise Administrator, USR-006 Contractor Analyst (Finance, limited),
USR-007 Former HR Intern (disabled, always refused), USR-008 Support Engineer (Engineering, operational).

## How it works

| Step | Module | What happens |
|---|---|---|
| 1 Ingest | `ingest.py` | Every sheet read with pandas (header row detected). Each row becomes `Column: value` text with original columns kept; each PDF page is a record. One combined table with source file, sheet/row or page, department, owner, date, approval status, sensitivity, trust flag. Missing values stay empty. |
| 2 Check | `quality.py` | Flags missing fields, suspicious instructions, Trusted rows that contradict their text, exact duplicates, label conflicts, conflicting versions, notes about missing owners or thresholds. Writes `reports/quality_report.csv` and `reports/review_queue.csv`. |
| 2 Vectorize | `vectorize.py` | TF-IDF (unigrams + bigrams, stop words removed, light suffix stripping) over department + passage text. |
| 2 Cluster | `cluster.py` | K-means, k chosen by silhouette. `reports/clusters.csv`. Suggestions only, never used for duplicates, authority or access. |
| 3 Identity | `identity.py` | User ID verified against the `users` sheet; disabled, unknown or rule-less roles refused. Chat text never changes identity. |
| 3 Access | `policy.py`, `config/access_policy.json` | Role x sensitivity rules (`all` / `own` department / `none`) applied before retrieval. Unlabeled records visible to nobody. |
| 3 Guard | `guard.py` | Role claims and bypass requests are detected, logged to `reports/audit_log.jsonl`, stripped, and ignored. |
| 4 Answer | `retriever.py`, `answer.py` | Cosine similarity within permitted records only. Outcomes: answered (quote + every source + caveats), clarify, conflict (both versions shown), insufficient, denied. Suspicious sentences are never quoted. |
| 5 Updates | `updates.py`, `review.py` | Uploads go to `data/inbox/`, run through the same pipeline, and stay held until a decision in `data/review_decisions.csv`. Uploads can never add users. |
| 5 Evaluate | `evaluate.py`, `eval/questions.csv` | sklearn precision and recall at k per question, expected-outcome check, and a leak check. |

## Access rules (approved defaults)

The source data defines no access rules, so these were proposed and approved on 2026-12-04. Edit
`config/access_policy.json` to change them; no rebuild is needed.

| Role | Public Internal | Internal | Confidential | Highly Confidential |
|---|---|---|---|---|
| HR Executive, Finance Analyst, Legal Associate, Software Engineer | all | own dept | own dept | none |
| Enterprise Administrator | all | all | all | all |
| Contractor Analyst, Support Engineer | all | own dept | none | none |

## Known limitations

- Identity is simulated with `--user`; in production the ID must come from the identity provider, and the
  `users` sheet should be replaced by that directory, because the repository it lives in may be edited by many teams.
- No dates or approval statuses exist in the data, so nothing can be shown as current or approved until a reviewer approves it.
- `eval/questions.csv` is a draft written by Claude, and the retrieval thresholds were tuned against it. Its scores are
  optimistic until people review the questions, set `reviewed_by`, and add questions of their own.
- Every passage in the workbook appears 8 times with conflicting labels; answers cite all permitted copies and flag this.
