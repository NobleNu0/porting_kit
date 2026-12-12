"""The verification ledger both front ends keep: a `verification_ledger` table in the index DB and a
`verified_ledger.json` next to it, one row per function. Each front end has its own columns for the binary
(SysV: `va`, `bin_sha256`; Win64: `rva`, `pe_sha256`); the provenance columns are shared."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# (name, declaration) of the provenance columns. ensure_provenance_columns adds them to a ledger created before
# they existed; its rows read as lifted bodies compared with the original, with their tier as evidence.
PROVENANCE_COLUMNS = (
    ("body_kind", "TEXT NOT NULL DEFAULT 'lifted'"),
    ("evidence", "TEXT NOT NULL DEFAULT ''"),
    ("reference", "TEXT NOT NULL DEFAULT 'original'"),
    ("rewrite_group", "TEXT NOT NULL DEFAULT ''"),
)
# Above this many rows, verified_ledger.json is written one row per line (small diffs, fast to load).
ROW_PER_LINE_OVER = 500


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_provenance_columns(conn: sqlite3.Connection, table: str = "verification_ledger") -> None:
    have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if not have:
        return
    for name, decl in PROVENANCE_COLUMNS:
        if name not in have:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.execute(f"UPDATE {table} SET evidence = tier WHERE evidence = ''")


def format_rows(rows: list[dict[str, Any]]) -> str:
    if len(rows) > ROW_PER_LINE_OVER:
        return "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n"
    return json.dumps(rows, indent=2) + "\n"


def load_json_ledger(path: Path, key: str) -> dict[str, dict[str, Any]]:
    """Rows of a verified_ledger.json by lower-case address (`key` is "va" or "rva"); {} if absent or unreadable."""
    if not path.exists():
        return {}
    try:
        return {e[key].lower(): e for e in json.loads(path.read_text(encoding="utf-8"))}
    except (ValueError, KeyError, TypeError, AttributeError):
        return {}


def write_json_ledger(path: Path, rows: Iterable[dict[str, Any]], key: str) -> None:
    """Writes the rows sorted by address, atomically (a reader never sees a partial file)."""
    ordered = sorted(rows, key=lambda r: int(r[key], 16))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(format_rows(ordered), encoding="utf-8")
    os.replace(tmp, path)
