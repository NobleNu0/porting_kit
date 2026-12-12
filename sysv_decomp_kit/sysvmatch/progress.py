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
    from sysvmatch.ledger import ensure_ledger_schema

    conn = sqlite3.connect(str(db_path))
    try:
        ensure_ledger_schema(conn)
        n_fn, n_bytes = conn.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM functions").fetchone()
        rows = conn.execute(
            "SELECT l.body_kind, l.evidence, COUNT(*), COALESCE(SUM(f.size), 0) FROM verification_ledger l "
            "JOIN functions f ON f.va = l.va WHERE l.status = 'pass' GROUP BY l.body_kind, l.evidence"
        ).fetchall()
        groups = conn.execute(
            "SELECT rewrite_group, COUNT(*) FROM verification_ledger WHERE rewrite_group != '' AND status = 'pass' "
            "GROUP BY rewrite_group ORDER BY rewrite_group"
        ).fetchall()
    finally:
        conn.close()
    matrix: dict[str, dict[str, int]] = {}
    covered = covered_bytes = 0
    for kind, evidence, n, b in rows:
        matrix.setdefault(kind, {})[evidence] = n
        covered += n
        covered_bytes += b
    return {
        "functions": n_fn,
        "bytes": n_bytes,
        "with_evidence": covered,
        "with_evidence_bytes": covered_bytes,
        "without_evidence": n_fn - covered,
        "by_body_kind": matrix,
        "rewrite_groups": dict(groups),
    }


def format_progress(doc: dict) -> str:
    pct = 100.0 * doc["with_evidence"] / max(1, doc["functions"])
    pct_b = 100.0 * doc["with_evidence_bytes"] / max(1, doc["bytes"])
    lines = [
        f"functions: {doc['functions']:,} ({doc['bytes']:,} B)",
        f"with evidence: {doc['with_evidence']:,} ({pct:.1f}%, {pct_b:.1f}% of bytes); "
        f"without: {doc['without_evidence']:,}",
    ]
    evidences = sorted({e for row in doc["by_body_kind"].values() for e in row})
    if evidences:
        w = max(12, *(len(e) for e in evidences))
        lines.append("")
        lines.append("body kind".ljust(14) + "".join(e.rjust(w + 2) for e in evidences))
        for kind in ("lifted", "deobfuscated", "rewritten"):
            row = doc["by_body_kind"].get(kind, {})
            if row:
                lines.append(kind.ljust(14) + "".join(f"{row.get(e, 0):,}".rjust(w + 2) for e in evidences))
    if doc["rewrite_groups"]:
        lines.append("")
        lines.append("rewrite groups: " + ", ".join(f"{g} ({n})" for g, n in doc["rewrite_groups"].items()))
    return "\n".join(lines)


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
