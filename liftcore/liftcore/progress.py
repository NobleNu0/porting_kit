"""How much of a target has a body, and why each body is trusted: functions with a passing ledger row, by body
kind and evidence. Both front ends' progress reports include it."""
from __future__ import annotations

import sqlite3
from typing import Any

from liftcore.tiers import BODY_KINDS


def provenance(conn: sqlite3.Connection, addr: str = "va") -> dict[str, Any]:
    """`addr` is the address column of `functions` and of the ledger ("va" or "rva"). The ledger needs its
    provenance columns (ledger.ensure_provenance_columns)."""
    n_fn, n_bytes = conn.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM functions").fetchone()
    has_ledger = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'verification_ledger'").fetchone()
    rows, groups = [], []
    if has_ledger:
        passing = "l.status = 'pass'" if _has_column(conn, "status") else "1"  # the Win64 ledger has no status
        rows = conn.execute(
            f"SELECT l.body_kind, l.evidence, COUNT(*), COALESCE(SUM(f.size), 0) FROM verification_ledger l "
            f"JOIN functions f ON f.{addr} = l.{addr} WHERE {passing} GROUP BY l.body_kind, l.evidence"
        ).fetchall()
        groups = conn.execute(
            f"SELECT l.rewrite_group, COUNT(*) FROM verification_ledger l WHERE l.rewrite_group != '' AND {passing} "
            f"GROUP BY l.rewrite_group ORDER BY l.rewrite_group"
        ).fetchall()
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


def _has_column(conn: sqlite3.Connection, col: str) -> bool:
    return any(r[1] == col for r in conn.execute("PRAGMA table_info(verification_ledger)"))


def format_provenance(doc: dict[str, Any]) -> list[str]:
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
        for kind in BODY_KINDS:
            row = doc["by_body_kind"].get(kind, {})
            if row:
                lines.append(kind.ljust(14) + "".join(f"{row.get(e, 0):,}".rjust(w + 2) for e in evidences))
    if doc["rewrite_groups"]:
        lines.append("")
        lines.append("rewrite groups: " + ", ".join(f"{g} ({n})" for g, n in doc["rewrite_groups"].items()))
    return lines
