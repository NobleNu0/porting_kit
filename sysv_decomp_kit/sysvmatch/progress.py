"""Report how much of the target has a body, and why each body is trusted.

Reads the index DB: every function, and the ledger's body kind and evidence for those that have an entry.

Usage: python -m sysvmatch.progress [--json]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def progress(db_path: Path | str) -> dict:
    from liftcore.progress import provenance
    from sysvmatch.ledger import ensure_ledger_schema

    conn = sqlite3.connect(str(db_path))
    try:
        ensure_ledger_schema(conn)
        conn.commit()
        return provenance(conn, addr="va")
    finally:
        conn.close()


def format_progress(doc: dict) -> str:
    from liftcore.progress import format_provenance

    return "\n".join(format_provenance(doc))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--db", type=Path, default=None, help="default: the target's index DB")
    args = ap.parse_args(argv)
    if args.db is None:
        from sysvmatch import target as _T

        args.db = _T.db_path()
    doc = progress(args.db)
    print(json.dumps(doc, indent=1) if args.json else format_progress(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
