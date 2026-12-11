"""Sound position-independent duplicate-body collapse across identical code_sha256 groups."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from capstone.x86 import X86_OP_IMM, X86_REG_RIP

from sysvmatch import target as _T
from sysvmatch.batch_runner import _init_batch_worker, _process_batch
from sysvmatch.elf_obj import DEFAULT_SYS_CFLAGS, compile_sysv_obj, ensure_runtime_pch
from sysvmatch.lifter import _COND_JCC, _disasm_cfg
from sysvmatch.verify import _elf_va_to_off



def is_position_independent(code: bytes, va: int, elf_bytes: bytes) -> bool:
    """Strictly check that `code` has no RIP-rel memory ops, no external imm jumps/calls, no jump tables, no rdtsc."""
    insns, jump_tables, _blks, dec_ok = _disasm_cfg(code, va, elf_bytes, _elf_va_to_off)
    if not dec_ok or not insns:
        return False
    if jump_tables:
        return False
    end_va = va + len(code)
    for ins in insns:
        mn = ins.mnemonic
        if mn in ("rdtsc", "rdtscp"):
            return False
        for op in ins.operands:
            if hasattr(op, "mem") and op.type == 3 and op.mem.base == X86_REG_RIP:
                return False
        if mn in ("call", "jmp") or mn in _COND_JCC:
            if ins.operands and ins.operands[0].type == X86_OP_IMM:
                tgt = ins.operands[0].imm
                if not (va <= tgt < end_va):
                    return False
            elif mn in ("call", "jmp"):
                # Direct only for safety, wait: indirect call through arg vtable ([rdi]) is still PIC!
                pass
    return True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _rewrite_for_pic_alias(rep_va: int, sha12: str, cpp_code: str) -> tuple[str, str, str]:
    """Rename svm_va_{rep_va:08x} -> svm_pic_{sha12} and extract its C++ prototype prefix for aliases."""
    old_sym = f"svm_va_{rep_va:08x}"
    pic_sym = f"svm_pic_{sha12}"
    renamed = cpp_code.replace(old_sym, pic_sym)

    body_lines: list[str] = []
    ret_type = "uint64_t"
    param_sig = "()"
    sig_re = re.compile(rf'^extern\s+"C"\s+([^\s]+)\s+{re.escape(pic_sym)}(\([^)]*\))\s*\{{?')
    for ln in renamed.splitlines():
        s = ln.strip()
        if s == '#include "svm_runtime.hpp"':
            continue
        m = sig_re.match(s)
        if m and param_sig == "()":
            ret_type, param_sig = m.group(1), m.group(2)
        body_lines.append(ln)
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    return pic_sym, f"{ret_type} __SYM__{param_sig}", "\n".join(body_lines)


def main() -> None:
    t0 = time.monotonic()
    ensure_runtime_pch()
    elf_bytes = _T.elf_path().read_bytes()
    bin_sha = _sha256_file(_T.elf_path())

    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    dup_rows = conn.execute(
        """
        SELECT code_sha256, va, size, size_bucket, subsystem
        FROM functions
        WHERE size > 0 AND status = 'unverified' AND code_sha256 IN (
            SELECT code_sha256 FROM functions
            WHERE size > 0 AND status = 'unverified'
            GROUP BY code_sha256 HAVING COUNT(*) > 1
        )
        ORDER BY code_sha256, va
        """
    ).fetchall()
    conn.close()

    groups: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for sha, va, sz, bkt, sub in dup_rows:
        groups[sha].append((va, sz, bkt, sub))

    print(f"[pic_dups] Found {len(groups):,} duplicate code_sha256 groups ({len(dup_rows):,} funcs)", flush=True)

    pic_groups: dict[str, list[tuple[int, int, str, str]]] = {}
    rej_reasons: Counter[str] = Counter()
    for sha, members in groups.items():
        rep_va, sz, _, _ = members[0]
        fo = _elf_va_to_off(rep_va)
        if fo is None or fo + sz > len(elf_bytes):
            rej_reasons["bad_offset"] += 1
            continue
        code = elf_bytes[fo : fo + sz]
        if is_position_independent(code, rep_va, elf_bytes):
            pic_groups[sha] = members
        else:
            rej_reasons["non_pic"] += 1

    pic_func_total = sum(len(m) for m in pic_groups.values())
    pic_byte_total = sum(sum(x[1] for x in m) for m in pic_groups.values())
    print(
        f"[pic_dups] Strictly PIC eligible: {len(pic_groups):,} groups "
        f"({pic_func_total:,} funcs, {pic_byte_total:,} B) | skipped: {dict(rej_reasons)}",
        flush=True,
    )

    rep_list = [members[0] for members in pic_groups.values()]
    batches = [rep_list[i : i + 64] for i in range(0, len(rep_list), 64)]

    rep_outcomes: dict[int, dict[str, Any]] = {}
    fail_reasons: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=12, initializer=_init_batch_worker) as ex:
        futs = [ex.submit(_process_batch, b, 0.85) for b in batches]
        for fut in as_completed(futs):
            for res in fut.result():
                rep_outcomes[res["va"]] = res
                if not res["verified"]:
                    fail_reasons[res["reason"]] += 1

    verified_groups: list[tuple[str, dict[str, Any], list[tuple[int, int, str, str]]]] = []
    for sha, members in sorted(pic_groups.items(), key=lambda kv: kv[1][0][0]):
        rep_va = members[0][0]
        out = rep_outcomes.get(rep_va)
        if out and out["verified"]:
            verified_groups.append((sha, out, members))

    ver_funcs = sum(len(m) for _, _, m in verified_groups)
    ver_bytes = sum(sum(x[1] for x in m) for _, _, m in verified_groups)
    print(
        f"[pic_dups] Verified representatives: {len(verified_groups):,}/{len(pic_groups):,} "
        f"-> {ver_funcs:,} funcs ({ver_bytes:,} B) | top fails: {fail_reasons.most_common(6)}",
        flush=True,
    )

    out_dir = _T.work_dir() / "shards" / "pic_dups"
    out_dir.mkdir(parents=True, exist_ok=True)
    _T.reports_dir().mkdir(parents=True, exist_ok=True)
    cflags = " ".join(DEFAULT_SYS_CFLAGS)

    # Shard emitted files cleanly (~2,500 member aliases per .cpp)
    shards: list[list[tuple[str, dict[str, Any], list[tuple[int, int, str, str]]]]] = []
    cur_shard: list[tuple[str, dict[str, Any], list[tuple[int, int, str, str]]]] = []
    cur_aliases = 0
    for item in verified_groups:
        m_cnt = len(item[2])
        if cur_shard and cur_aliases + m_cnt > 2500:
            shards.append(cur_shard)
            cur_shard = []
            cur_aliases = 0
        cur_shard.append(item)
        cur_aliases += m_cnt
    if cur_shard:
        shards.append(cur_shard)

    committed_total = 0
    for s_idx, sh in enumerate(shards):
        parts: list[str] = ['#include "svm_runtime.hpp"', ""]
        report_results: list[dict[str, Any]] = []
        src_path = out_dir / f"pic_dups_{s_idx:04d}.cpp"
        src_rel = src_path.relative_to(_T.work_dir()).as_posix()

        for sha, out, members in sh:
            sha12 = sha[:12]
            rep_va = members[0][0]
            pic_sym, proto_tmpl, body = _rewrite_for_pic_alias(rep_va, sha12, out["cpp_code"])
            parts.append(body)
            parts.append('extern "C" {')
            for va, _sz, _bkt, _sub in members:
                alias_sym = f"svm_va_{va:08x}"
                decl = proto_tmpl.replace("__SYM__", alias_sym)
                parts.append(f'    {decl} __attribute__((alias("{pic_sym}")));')
                report_results.append({
                    "va": f"0x{va:08x}",
                    "func_name": alias_sym,
                    "tier": out["tier"],
                    "status": "pass",
                    "src_file": src_rel,
                    "compiler_flags": cflags,
                    "max_ulp": 0,
                    "kill_rate": float(out["kill_rate"]),
                    "test_count": int(out["cases_run"]),
                })
            parts.append("}")
            parts.append("")

        shard_cpp = "\n".join(parts) + "\n"
        src_path.write_text(shard_cpp, encoding="utf-8")
        ok_cc, _, cc_err = compile_sysv_obj(shard_cpp)
        if not ok_cc:
            raise RuntimeError(f"PIC dup shard {src_path} failed compile:\n{cc_err[:600]}")

        rep_path = _T.reports_dir() / f"pic_dups_{s_idx:04d}.json"
        rep_path.write_text(
            json.dumps({"suite": "pic_dups", "bin_sha256": bin_sha, "results": report_results}, indent=2),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "sysvmatch.ledger", str(_T.db_path()), str(rep_path), str(_T.elf_path())],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"commit_ledger failed: {proc.stderr or proc.stdout}")
        committed_total += len(report_results)

    dt = time.monotonic() - t0
    print(f"[pic_dups] Committed {committed_total:,} funcs ({ver_bytes:,} B) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
