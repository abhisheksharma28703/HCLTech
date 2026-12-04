"""Command-line entry point: python -m ekqa.cli <command> ..."""
from __future__ import annotations

import argparse

from . import answer, ingest, pipeline


def cmd_ingest(_args) -> None:
    records, users = ingest.build_dataset()
    ingest.save(records, users)
    print(ingest.summarize(records))
    print("\nSaved data/processed/records.csv and data/processed/users.csv")


def cmd_build(args) -> None:
    records, users = ingest.build_dataset()
    pipeline.build(records, users, k=args.k)


def cmd_ask(args) -> None:
    index = pipeline.load_index()
    print(answer.ask(index, args.user, args.question).render())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ekqa", description="Enterprise knowledge Q&A (classical ML)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Step 1: read workbook + PDFs into one dataset").set_defaults(func=cmd_ingest)
    b = sub.add_parser("build", help="Steps 1-2: ingest, quality checks, TF-IDF, K-means")
    b.add_argument("--k", type=int, default=None, help="fix the number of clusters (default: silhouette)")
    b.set_defaults(func=cmd_build)
    a = sub.add_parser("ask", help="Step 4: ask a question as a verified user")
    a.add_argument("--user", required=True, help="user ID from the identity source, e.g. USR-001")
    a.add_argument("question")
    a.set_defaults(func=cmd_ask)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
