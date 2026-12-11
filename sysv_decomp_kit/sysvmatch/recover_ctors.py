"""Recover exact CFG boundaries for non-FDE `.ctors` initializers and commit updates."""
from __future__ import annotations

import hashlib
import sqlite3
import time
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from capstone.x86 import X86_OP_IMM

from sysvmatch import target as _T
from sysvmatch.lifter import _disasm_cfg
from sysvmatch.verify import _elf_va_to_off



def _size_bucket(sz: int) -> str:
    if sz <= 128:
        return "<=128"
    if sz <= 512:
        return "129..512"
    if sz <= 2048:
        return "513..2048"
    if sz <= 4096:
        return "2049..4096"
    return ">4096"


def main() -> None:
    t0 = time.monotonic()
    elf_bytes = _T.elf_path().read_bytes()

    conn = sqlite3.connect(_T.db_path())
    all_vas = [r[0] for r in conn.execute("SELECT va FROM functions ORDER BY va").fetchall()]
    ctors = conn.execute("SELECT va FROM functions WHERE is_ctor=1 AND size=0 ORDER BY va").fetchall()

    print(f"[recover_ctors] Scanning {len(ctors):,} zero-size .ctors entries...", flush=True)
    updates: list[tuple[int, int, str, str, int]] = []
    skipped: Counter[str] = Counter()
    total_bytes = 0

    for (va,) in ctors:
        pos = bisect_right(all_vas, va)
        text_end = _T.layout().code_end
        next_va = all_vas[pos] if pos < len(all_vas) else text_end
        bound_va = min(next_va, text_end)
        max_span = min(131072, bound_va - va)
        if max_span <= 0:
            skipped["zero_span"] += 1
            continue
        fo = _elf_va_to_off(va)
        if fo is None or fo + max_span > len(elf_bytes):
            skipped["bad_offset"] += 1
            continue

        code = elf_bytes[fo : fo + max_span]
        insns, _jts, _blks, dec_ok = _disasm_cfg(code, va, elf_bytes, _elf_va_to_off)
        if not dec_ok or not insns:
            skipped["disasm_incomplete"] += 1
            continue

        end_va = max(ins.address + ins.size for ins in insns)
        sz = end_va - va
        if not (1 <= sz <= max_span):
            skipped["bad_size"] += 1
            continue

        has_terminator = any(
            ins.mnemonic == "ret"
            or (
                ins.mnemonic == "jmp"
                and (not ins.operands or ins.operands[0].type != X86_OP_IMM or not (va <= ins.operands[0].imm < end_va))
            )
            for ins in insns
        )
        if not has_terminator:
            skipped["no_terminator"] += 1
            continue

        sha = hashlib.sha256(elf_bytes[fo : fo + sz]).hexdigest()
        bkt = _size_bucket(sz)
        updates.append((end_va, sz, sha, bkt, va))
        total_bytes += sz

    conn.executemany(
        "UPDATE functions SET end_va=?, size=?, code_sha256=?, size_bucket=? WHERE va=?",
        updates,
    )
    conn.commit()
    conn.close()

    dt = time.monotonic() - t0
    print(
        f"[recover_ctors] Recovered {len(updates):,}/{len(ctors):,} non-FDE .ctors "
        f"({total_bytes:,} B) in {dt:.1f}s | skipped: {dict(skipped)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
