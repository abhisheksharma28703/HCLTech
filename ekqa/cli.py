"""Command-line entry point: python -m ekqa.cli <command> ..."""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import answer, evaluate, ingest, pipeline, review, updates


def cmd_ingest(_args) -> None:
    records, users = ingest.build_dataset()
    ingest.save(records, users)
    print(ingest.summarize(records))
    print("\nSaved data/processed/records.csv and data/processed/users.csv")


def cmd_build(args) -> None:
    updates.rebuild(k=args.k)


def cmd_ask(args) -> None:
    index = pipeline.load_index()
    print(answer.ask(index, args.user, args.question).render())


def cmd_upload(args) -> None:
    try:
        index, new_ids = updates.upload(args.path, k=args.k)
    except ValueError as e:
        sys.exit(f"Upload refused: {e}")
    print(f"Ingested {len(new_ids)} record(s). They are held until a reviewer approves them.\n")
    print(updates.describe(index, new_ids))
    print("\nApprove with: python -m ekqa.cli approve <record_id> --department <Dept> "
          "--sensitivity <Label> --reviewer <name>")


def cmd_review(args) -> None:
    review_decision = "reject" if args.reject else "approve"
    index = pipeline.load_index()
    try:
        row = review.record_decision(args.record_id, review_decision, args.reviewer, index["knowledge"],
                                     args.department, args.sensitivity, args.note)
    except ValueError as e:
        sys.exit(f"Decision refused: {e}")
    print(f"Recorded: {row}")
    updates.rebuild(k=args.k, verbose=False)
    print("Index rebuilt.")


def cmd_queue(_args) -> None:
    k = pipeline.load_index()["knowledge"]
    q = k[k.hold_for_review][["record_id", "department", "sensitivity", "trust_flag", "hold_reason",
                              "suggested_department"]]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(q.to_string(index=False))
    print(f"\n{len(q)} record(s) held for review.")


def cmd_evaluate(args) -> None:
    index = pipeline.load_index()
    qs = pd.read_csv(evaluate.QUESTIONS_PATH, dtype=str, keep_default_na=False)
    res = evaluate.evaluate(index, qs, k=args.k, include_unreviewed=args.include_unreviewed)
    out = evaluate.config.REPORTS_DIR / "evaluation.csv"
    res.to_csv(out, index=False)
    print(evaluate.summarize(res, args.k))
    print(f"Per-question results: {out.relative_to(evaluate.config.ROOT)}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ekqa", description="Enterprise knowledge Q&A (classical ML)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Step 1 only: read workbook + PDFs into one dataset").set_defaults(func=cmd_ingest)

    b = sub.add_parser("build", help="Steps 1-2: ingest, quality checks, review decisions, TF-IDF, K-means")
    b.add_argument("--k", type=int, default=None, help="fix the number of clusters (default: silhouette)")
    b.set_defaults(func=cmd_build)

    a = sub.add_parser("ask", help="Step 4: ask a question as a verified user")
    a.add_argument("--user", required=True, help="user ID from the identity source, e.g. USR-001")
    a.add_argument("question")
    a.set_defaults(func=cmd_ask)

    u = sub.add_parser("upload", help="Step 5: add a PDF or Excel file; it is held until approved")
    u.add_argument("path")
    u.add_argument("--k", type=int, default=None)
    u.set_defaults(func=cmd_upload)

    r = sub.add_parser("approve", help="Step 5: record a reviewer decision for one record and rebuild")
    r.add_argument("record_id")
    r.add_argument("--reviewer", required=True)
    r.add_argument("--department")
    r.add_argument("--sensitivity", help="Public Internal, Internal, Confidential or Highly Confidential")
    r.add_argument("--reject", action="store_true", help="reject instead of approve")
    r.add_argument("--note")
    r.add_argument("--k", type=int, default=None)
    r.set_defaults(func=cmd_review)

    sub.add_parser("queue", help="List records held for review").set_defaults(func=cmd_queue)

    e = sub.add_parser("evaluate", help="Step 5: precision and recall on eval/questions.csv")
    e.add_argument("--k", type=int, default=8)
    e.add_argument("--include-unreviewed", action="store_true",
                   help="also score draft questions that no human has reviewed yet")
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
