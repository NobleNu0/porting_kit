#!/usr/bin/env python3
"""
Runner-only atomic ledger committer (SysV counterpart of `x64match.ledger`).
Reads a verification runner JSON report, hashes source and target binary bytes,
enforces kill_rate >= 0.85, and commits verified functions to the index DB
and a verified_ledger.json next to it.

Usage: python -m sysvmatch.ledger <index.sqlite> <report.json> <target.elf>
"""

import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) < 4:
        print("Usage: python -m sysvmatch.ledger <index.sqlite> <report.json> <target.elf>")
        sys.exit(1)

    db_path = sys.argv[1]
    report_path = sys.argv[2]
    bin_path = sys.argv[3]
    # Relative shard paths in reports are relative to the target work_dir (or $SYSVMATCH_WORK_DIR / cwd).
    root = os.environ.get("SYSVMATCH_WORK_DIR") or os.getcwd()
    try:
        from sysvmatch.target import try_get_target
        _t = try_get_target()
        if _t is not None:
            root = str(_t.work_dir)
    except Exception:
        pass
    ledger_json_path = os.path.join(os.path.dirname(db_path), "verified_ledger.json")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    bin_sha = sha256_file(bin_path)
    if report.get("bin_sha256") and report["bin_sha256"] != bin_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: report={report['bin_sha256']} vs actual={bin_sha}")

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    committed = 0
    rows_sql = []
    fn_updates = []
    ledger_dict = {}
    src_sha_cache: dict[str, str] = {}

    if os.path.exists(ledger_json_path):
        try:
            with open(ledger_json_path, "r", encoding="utf-8") as lf:
                for entry in json.load(lf):
                    ledger_dict[entry["va"].lower()] = entry
        except Exception:
            ledger_dict = {}

    for item in report.get("results", []):
        if item.get("status") != "pass":
            raise RuntimeError(f"Refusing to commit non-passing result: {item}")
        kill_rate = float(item.get("kill_rate", 0.0))
        if kill_rate < 0.85:
            raise RuntimeError(f"Refusing to commit {item.get('func_name')}: kill_rate {kill_rate} < 0.85")

        src_rel = item["src_file"]
        src_abs = src_rel if os.path.isabs(src_rel) else os.path.join(root, src_rel)
        src_sha = src_sha_cache.get(src_abs)
        if src_sha is None:
            src_sha = sha256_file(src_abs)
            src_sha_cache[src_abs] = src_sha
        va_int = int(item["va"], 16) if isinstance(item["va"], str) else int(item["va"])
        tier = item["tier"]
        max_ulp = int(item.get("max_ulp", 0))
        test_count = int(item.get("test_count", 0))
        compiler_flags = item.get("compiler_flags", "")
        func_name = item["func_name"]
        suite = report.get("suite", "gate1")

        rows_sql.append((
            va_int, func_name, tier, "pass", src_rel, src_sha, bin_sha,
            compiler_flags, max_ulp, kill_rate, test_count, now_iso
        ))
        fn_updates.append((func_name, tier, f"runner_ledger:{suite}", va_int))
        ledger_dict[f"0x{va_int:08x}"] = {
            "va": f"0x{va_int:08x}",
            "func_name": func_name,
            "tier": tier,
            "status": "pass",
            "src_file": src_rel,
            "src_sha256": src_sha,
            "bin_sha256": bin_sha,
            "compiler_flags": compiler_flags,
            "max_ulp": max_ulp,
            "kill_rate": kill_rate,
            "test_count": test_count,
            "verified_at": now_iso,
        }
        committed += 1

    conn = sqlite3.connect(db_path)
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO verification_ledger (
                va, func_name, tier, status, src_file, src_sha256, bin_sha256,
                compiler_flags, max_ulp, kill_rate, test_count, verified_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows_sql,
        )
        conn.executemany(
            "UPDATE functions SET name=?, status=?, verified_method=? WHERE va=?",
            fn_updates,
        )
        conn.commit()
    finally:
        conn.close()

    ordered = sorted(ledger_dict.values(), key=lambda r: int(r["va"], 16))
    tmp_json_path = ledger_json_path + ".tmp"
    with open(tmp_json_path, "w", encoding="utf-8") as lf:
        if len(ordered) > 5000:
            json.dump(ordered, lf, separators=(",", ":"))
        else:
            json.dump(ordered, lf, indent=2)
    os.replace(tmp_json_path, ledger_json_path)

    print(f"Committed {committed} verified function(s) to {db_path} and {ledger_json_path}.")


if __name__ == "__main__":
    main()
