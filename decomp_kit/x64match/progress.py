"""Byte-first Win64-MSVC verification progress reporter."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from liftcore.ledger import ensure_provenance_columns
from liftcore.progress import format_provenance, provenance

WIN64_TIERS = ("diff_win64", "diff_win64_linked", "smt_bin_equiv")


def compute_progress_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    tot_f, tot_b = conn.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions").fetchone()
    in_f, in_b = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE status != 'out_of_scope'"
    ).fetchone()
    oos_f, oos_b = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE status = 'out_of_scope'"
    ).fetchone()
    pd_f, pd_b = conn.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE is_pdata = 1").fetchone()
    lf_f, lf_b = conn.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE is_pdata = 0").fetchone()

    w64_f, w64_b = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE status IN ('diff_win64','diff_win64_linked','smt_bin_equiv')"
    ).fetchone()
    bin_smt_f, bin_smt_b = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE status = 'smt_bin_equiv'"
    ).fetchone()
    linked_f, linked_b = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size),0) FROM functions WHERE status = 'diff_win64_linked'"
    ).fetchone()

    has_ledger = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='verification_ledger'"
    ).fetchone()
    norm_asm_cnt = 0
    if has_ledger:
        norm_asm_cnt = conn.execute(
            "SELECT COUNT(*) FROM verification_ledger WHERE norm_asm_match = 1"
        ).fetchone()[0]

    return {
        "total_fns": int(tot_f),
        "total_bytes": int(tot_b),
        "in_scope_fns": int(in_f),
        "in_scope_bytes": int(in_b),
        "oos_fns": int(oos_f),
        "oos_bytes": int(oos_b),
        "pdata_fns": int(pd_f),
        "pdata_bytes": int(pd_b),
        "leaf_fns": int(lf_f),
        "leaf_bytes": int(lf_b),
        "verified_fns": int(w64_f),
        "verified_bytes": int(w64_b),
        "smt_bin_equiv_fns": int(bin_smt_f),
        "smt_bin_equiv_bytes": int(bin_smt_b),
        "diff_win64_linked_fns": int(linked_f),
        "diff_win64_linked_bytes": int(linked_b),
        "norm_asm_match": int(norm_asm_cnt),
        "in_scope_pct": (w64_b / max(1, in_b)) * 100.0,
    }


def show_progress(db_path: Path, *, show_all: bool = False) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path))
    try:
        st = compute_progress_stats(conn)
        in_b = st["in_scope_bytes"]
        tot_b = st["total_bytes"]
        print("=== Win64 Semantic Decompilation Progress (Byte-First) ===")
        print(
            f"  Indexed code           : {tot_b:,d} B ({tot_b/1048576:.2f} MiB) | {st['total_fns']:,d} fns "
            f"(.pdata={st['pdata_fns']:,d} / {st['pdata_bytes']:,d} B, leaf={st['leaf_fns']:,d} / {st['leaf_bytes']:,d} B)"
        )
        print(
            f"  In-scope target        : {in_b:,d} B ({in_b/1048576:.2f} MiB) | {st['in_scope_fns']:,d} fns "
            f"[OOS={st['oos_bytes']:,d} B / {st['oos_fns']:,d}]"
        )
        print(
            f"  Win64-MSVC Verified    : {st['verified_bytes']:,d} B ({st['in_scope_pct']:.2f}% of in-scope bytes | {st['verified_fns']:,d} fns)"
        )
        print(
            f"    - smt_bin_equiv      : {st['smt_bin_equiv_bytes']:,d} B ({st['smt_bin_equiv_fns']:,d} fns)"
        )
        print(
            f"    - diff_win64_linked  : {st['diff_win64_linked_bytes']:,d} B ({st['diff_win64_linked_fns']:,d} fns)"
        )
        print(
            f"    - norm_asm_match     : {st['norm_asm_match']:,d} fns"
        )

        print(f"\n{'Size Bucket (In-Scope)':24s} {'Bytes':>12s} {'% Bytes':>8s} {'Funcs':>9s} {'Win64 B':>10s}")
        for lbl, cond in [
            ("<= 128 B", "size <= 128"),
            ("129..512 B", "size > 128 AND size <= 512"),
            ("513..2048 B", "size > 512 AND size <= 2048"),
            ("2049..4096 B", "size > 2048 AND size <= 4096"),
            ("> 4096 B", "size > 4096"),
        ]:
            cnt, sb, wb = conn.execute(
                f"""SELECT COUNT(*), COALESCE(SUM(size),0),
                           COALESCE(SUM(CASE WHEN status IN ('diff_win64','diff_win64_linked','smt_bin_equiv') THEN size ELSE 0 END),0)
                    FROM functions WHERE status != 'out_of_scope' AND {cond}"""
            ).fetchone()
            print(f"{lbl:24s} {sb:12,d} {sb/max(1,in_b)*100:7.1f}% {cnt:9,d} {wb:10,d}")

        if show_all:
            rows = conn.execute(
                "SELECT rva, size, name, status, verified_method FROM functions WHERE status IN ('diff_win64','diff_win64_linked','smt_bin_equiv') ORDER BY rva"
            ).fetchall()
            print(f"\n=== Runner-Verified Win64-MSVC Functions ({len(rows)}) ===")
            for rva, sz, name, status, vm in rows:
                print(f"  {hex(rva):10s} ({sz:4d}B) [{status:17s}] {name or '':38s} ({vm or ''})")
        else:
            print("\n=== Status Breakdown ===")
            for st_k, cnt, sb in conn.execute(
                "SELECT status, COUNT(*), COALESCE(SUM(size),0) FROM functions GROUP BY status ORDER BY status"
            ).fetchall():
                print(f"  {st_k:18s}: {sb:10,d} B | {cnt:7,d} fns")
        ensure_provenance_columns(conn)
        conn.commit()
        st["provenance"] = provenance(conn, addr="rva")
        print("\n=== Body kind by evidence (ledger) ===")
        for ln in format_provenance(st["provenance"]):
            print(f"  {ln}" if ln else "")
        return st
    finally:
        conn.close()
