#!/usr/bin/env python3
"""
Runner-only atomic ledger committer (SysV counterpart of `x64match.ledger`).
Reads a verification runner JSON report, hashes source and target binary bytes, enforces kill_rate >= 0.85
for test-based evidence, and commits verified functions to the index DB and a verified_ledger.json next to it.

Each ledger row says what the body is and why it is trusted (docs/FORMATS.md, "Verification ledger"):

  body_kind      lifted | deobfuscated | rewritten
  evidence       diff_sysv | diff_sysv_linked | smt_bin_equiv | obj_identical | parity | parity_recorded | none
  reference      what the body was compared with: "original" or the SHA-256 of the body it replaced
  rewrite_group  rewrite group name, empty for single functions

A report item may set all four; `evidence` defaults to the item's `tier`, the rest to lifted/original/"".

Usage: python -m sysvmatch.ledger <index.sqlite> <report.json> <target.elf>
"""

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from liftcore import ledger as _core
from liftcore import tiers as _tiers
from liftcore.ledger import PROVENANCE_COLUMNS, sha256_file  # noqa: F401  (re-exported)
from liftcore.tiers import BODY_KINDS, MIN_KILL_RATE, PROOF_EVIDENCE  # noqa: F401  (re-exported)

EVIDENCE_KINDS = (*_tiers.SYSV_EVIDENCE, "none")


def ensure_ledger_schema(conn: sqlite3.Connection) -> None:
    """Add the provenance columns to a ledger created before they existed (rows keep lifted/original)."""
    _core.ensure_provenance_columns(conn)


def _item_row(item: dict, root: str, bin_sha: str, now_iso: str, suite: str, src_sha_cache: dict) -> dict:
    if item.get("status") != "pass":
        raise RuntimeError(f"Refusing to commit non-passing result: {item}")
    tier = item["tier"]
    evidence = item.get("evidence") or tier
    body_kind = item.get("body_kind", "lifted")
    kill_rate = float(item.get("kill_rate", 0.0))
    _tiers.check_commit(item.get("func_name"), body_kind, evidence, kill_rate, allowed=EVIDENCE_KINDS)
    src_rel = item["src_file"]
    src_abs = src_rel if os.path.isabs(src_rel) else os.path.join(root, src_rel)
    src_sha = src_sha_cache.get(src_abs)
    if src_sha is None:
        src_sha = src_sha_cache[src_abs] = sha256_file(src_abs)
    va_int = int(item["va"], 16) if isinstance(item["va"], str) else int(item["va"])
    return {
        "va": f"0x{va_int:08x}",
        "func_name": item["func_name"],
        "tier": tier,
        "status": "pass",
        "src_file": src_rel,
        "src_sha256": src_sha,
        "bin_sha256": bin_sha,
        "compiler_flags": item.get("compiler_flags", ""),
        "max_ulp": int(item.get("max_ulp", 0)),
        "kill_rate": kill_rate,
        "test_count": int(item.get("test_count", 0)),
        "verified_at": now_iso,
        "body_kind": body_kind,
        "evidence": evidence,
        "reference": item.get("reference", "original"),
        "rewrite_group": item.get("rewrite_group", ""),
        "_suite": suite,
    }


def commit_report(db_path: str, report: dict, bin_path: str, root: str) -> int:
    """Validate every item of `report`, then commit them all (or none). Returns the number committed."""
    ledger_json_path = os.path.join(os.path.dirname(db_path), "verified_ledger.json")
    bin_sha = sha256_file(bin_path)
    if report.get("bin_sha256") and report["bin_sha256"] != bin_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: report={report['bin_sha256']} vs actual={bin_sha}")
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    suite = report.get("suite", "gate1")
    src_sha_cache: dict[str, str] = {}
    rows = [_item_row(item, root, bin_sha, now_iso, suite, src_sha_cache) for item in report.get("results", [])]

    ledger_dict = _core.load_json_ledger(Path(ledger_json_path), "va")

    cols = ("va", "func_name", "tier", "status", "src_file", "src_sha256", "bin_sha256", "compiler_flags",
            "max_ulp", "kill_rate", "test_count", "verified_at", "body_kind", "evidence", "reference", "rewrite_group")
    conn = sqlite3.connect(db_path)
    try:
        ensure_ledger_schema(conn)
        conn.executemany(
            f"INSERT OR REPLACE INTO verification_ledger ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            [tuple(int(r["va"], 16) if c == "va" else r[c] for c in cols) for r in rows],
        )
        conn.executemany(
            "UPDATE functions SET name=?, status=?, verified_method=? WHERE va=?",
            [(r["func_name"], r["evidence"], f"runner_ledger:{r['_suite']}", int(r["va"], 16)) for r in rows],
        )
        conn.commit()
    finally:
        conn.close()

    for r in rows:
        ledger_dict[r["va"]] = {k: v for k, v in r.items() if not k.startswith("_")}
    _core.write_json_ledger(Path(ledger_json_path), ledger_dict.values(), "va")
    return len(rows)


def main():
    if len(sys.argv) < 4:
        print("Usage: python -m sysvmatch.ledger <index.sqlite> <report.json> <target.elf>")
        sys.exit(1)
    db_path, report_path, bin_path = sys.argv[1], sys.argv[2], sys.argv[3]
    # Relative shard paths in reports are relative to the target work_dir (or $SYSVMATCH_WORK_DIR / cwd).
    root = os.environ.get("SYSVMATCH_WORK_DIR") or os.getcwd()
    try:
        from sysvmatch.target import try_get_target
        _t = try_get_target()
        if _t is not None:
            root = str(_t.work_dir)
    except Exception:
        pass
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    committed = commit_report(db_path, report, bin_path, root)
    print(f"Committed {committed} verified function(s) to {db_path}.")


if __name__ == "__main__":
    main()
