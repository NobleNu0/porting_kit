#!/usr/bin/env python3
"""Fuse the C++20 shard corpus into a Windows (COFF) DLL / static library with a VA dispatch table.

Pipeline: collect shards in shadowing-priority order -> (optional) equivalence-verified de-obfuscation with
direct-callee fusion -> per-function patch-safety / ABI gating -> dispatch table {va,size,flags,fn} ->
`__svm_va_X` bridges (intra-corpus jump, PLT dispatch slot, runtime-hook slot, or original-image jump) ->
clang-cl-compatible objects -> lld-link DLL and/or llvm-lib static archive (ThinLTO optional).

``--complete`` builds the standalone corpus: every lifted function is admitted, function-address constants
are rewritten to native pointers, and guest calls with no C++ body trap with a report instead of jumping
into original code that is no longer mapped.

Toolchain: ``$SYSVMATCH_WIN_CLANGXX`` (default ``clang++``; must target ``x86_64-pc-windows-msvc`` / COFF,
e.g. LLVM for Windows invoked from WSL) and ``$SYSVMATCH_WIN_LLVM_LIB`` (default ``llvm-lib``). All paths
are passed relative to the target work_dir, so a Windows clang driven from WSL works unchanged.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import struct
import subprocess
import time
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RBP, X86_REG_RSP

from liftcore import dispatch as _dispatch
from liftcore.ledger import sha256_file
from sysvmatch import overrides as _overrides
from sysvmatch import target as _T
from sysvmatch import abi_check as _abi_check
from sysvmatch.deobfuscate import _is_real_definition, _load_recovered_syms, deobfuscate_shard_cpp

RUNTIME_INC = _T.RUNTIME_INCLUDE_DIR

# Set by _init_paths() from the active target (see sysvmatch.target).
BUILD_DIR = Path("build_win")
OBJ_DIR = BUILD_DIR / "decomp_objs"
DEOBF_DIR = BUILD_DIR / "decomp_deobf"
DIRECT_CALLEE_MAP_PATH = BUILD_DIR / "direct_callee_map.json"
PCH_PATH = BUILD_DIR / "svm_runtime_win.hpp.pch"
CORPUS_DEOBF_REPORT = Path("corpus_deobfuscation.json")
IMAGE_BASE = _T.DEFAULT_IMAGE_BASE

# Runtime hooks routed through g_svm_hook_dispatch[i] (target.json `native_hook_rvas`, order = slot index).
_NATIVE_HOOK_RVAS: tuple[int, ...] = ()
_NATIVE_HOOK_IDX: dict[int, int] = {}
# Functions the host patches at runtime (hooks + target.json `runtime_hook_vas`, e.g. instrumentation
# probes); never bypassed by an intra-corpus direct jump.
_RUNTIME_HOOK_VAS: frozenset[int] = frozenset()


def _root() -> Path:
    return _T.work_dir()


def _rel(p: Path) -> str:
    """Path relative to the work dir (POSIX separators), as handed to the Windows toolchain."""
    return Path(os.path.relpath(Path(p).resolve(), _root().resolve())).as_posix()


def _init_paths(complete: bool) -> None:
    global BUILD_DIR, OBJ_DIR, DEOBF_DIR, DIRECT_CALLEE_MAP_PATH, PCH_PATH, CORPUS_DEOBF_REPORT, IMAGE_BASE
    global _NATIVE_HOOK_RVAS, _NATIVE_HOOK_IDX, _RUNTIME_HOOK_VAS
    t = _T.get_target()
    BUILD_DIR = t.work_dir / ("build_complete" if complete else "build_win")
    OBJ_DIR = BUILD_DIR / "decomp_objs"
    DEOBF_DIR = BUILD_DIR / "decomp_deobf"
    DIRECT_CALLEE_MAP_PATH = BUILD_DIR / "direct_callee_map.json"
    PCH_PATH = BUILD_DIR / "svm_runtime_win.hpp.pch"
    CORPUS_DEOBF_REPORT = _T.reports_dir() / ("complete_corpus.json" if complete else "corpus_deobfuscation.json")
    IMAGE_BASE = t.image_base
    _NATIVE_HOOK_RVAS = tuple(t.native_hook_rvas)
    _NATIVE_HOOK_IDX = {va: idx for idx, va in enumerate(_NATIVE_HOOK_RVAS)}
    _RUNTIME_HOOK_VAS = frozenset(_NATIVE_HOOK_RVAS) | frozenset(t.runtime_hook_vas)

LLVM_CLANGXX = os.environ.get("SYSVMATCH_WIN_CLANGXX", "clang++")
LLVM_LIB = os.environ.get("SYSVMATCH_WIN_LLVM_LIB", "llvm-lib")

DEF_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+(svm_va_([0-9a-fA-F]{8}))\s*\(')
CALLEE_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+__svm_va_([0-9a-fA-F]{8})\s*\(')
PIC_START_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+(svm_pic_[0-9a-fA-F]+)\s*\(')
PIC_ALIAS_RE = re.compile(r'(?:[A-Za-z0-9_:]+)\s+svm_va_([0-9a-fA-F]{8})\s*\(\)\s*__attribute__\(\(alias\("([^"]+)"\)\)\)')

_UNSAFE_MNEMONICS = {
    "xgetbv",
    "syscall",
    "fxsave",
    "fxsave64",
    "fxrstor",
    "fxrstor64",
    "xsave",
    "xsave64",
    "xrstor",
    "xrstor64",
}

_SAFE_RSP_AND_MASKS = frozenset({
    0xFFFFFFFFFFFFFFF0,  # -16
    0xFFFFFFFFFFFFFFE0,  # -32
    0xFFFFFFFFFFFFFFC0,  # -64
})

_ATOMIC_LOCK_MNEMS = frozenset({
    "add", "sub", "inc", "dec", "and", "or", "xor", "xadd",
    "cmpxchg", "cmpxchg8b", "cmpxchg16b", "btc", "btr", "bts", "xchg",
})

_RAX_PAT = re.compile(r"\brax\b")
_RAX_ASG = re.compile(r"^\s*rax\s*=")
_RDX_PAT = re.compile(r"\brdx\b")
_RDX_ASG = re.compile(r"^\s*rdx\s*=")
_YMM0_PAT = re.compile(r"\bymm\[0\]")
_YMM1_PAT = re.compile(r"\bymm\[1\]")
_LBL_LINE_RE = re.compile(r"^\s*(L_[0-9a-fA-F]{8}):;\s*$")
_IF_GOTO_RE = re.compile(r"^\s*if\s*\((.+)\)\s*goto\s+(L_[0-9a-fA-F]{8})\s*;\s*$")
_GOTO_RE = re.compile(r"^\s*goto\s+(L_[0-9a-fA-F]{8})\s*;\s*$")
_CASE_GOTO_RE = re.compile(r"case\s+0x[0-9a-fA-F]+ULL:\s*goto\s+(L_[0-9a-fA-F]{8})\s*;")


def _line_reads_reg(reg: str, text: str) -> bool:
    if reg == "rax":
        return bool(_RAX_PAT.search(text))
    if reg == "rdx":
        return bool(_RDX_PAT.search(text))
    return f"ymm[{reg[3]}]" in text


def _full_gpr_write(reg: str, stmt: str) -> tuple[bool, bool]:
    """Return (is_full_write, reads_reg_on_rhs_or_before_write)."""
    s = stmt.strip()
    pat = _RAX_PAT if reg == "rax" else _RDX_PAT
    asg = _RAX_ASG if reg == "rax" else _RDX_ASG
    if asg.match(s):
        return True, bool(pat.search(s.split("=", 1)[1]))
    if "svm::rdtsc(" in s or "svm::rdtscp(" in s:
        return True, False
    if reg == "rdx" and ("svm::umul64(" in s or "svm::imul64(" in s):
        return True, bool(pat.search(s.split(";", 1)[0]))
    if reg == "rdx" and (
        "static_cast<int32_t>(static_cast<uint32_t>(rax)) < 0" in s
        or "static_cast<int64_t>(rax) < 0" in s
    ):
        return True, False
    return False, bool(pat.search(s))


_CTOR_VAS_CACHE: set[int] | None = None


def _get_ctor_vas() -> set[int]:
    global _CTOR_VAS_CACHE
    if _CTOR_VAS_CACHE is not None:
        return _CTOR_VAS_CACHE
    p = _T.get_target().ctors_csv
    s: set[int] = set()
    if p is not None and p.exists():
        for ln in p.read_text("utf-8", errors="replace").splitlines()[1:]:
            parts = ln.split(",")
            if len(parts) >= 3:
                try:
                    s.add(int(parts[2].strip(), 16))
                except ValueError:
                    pass
    _CTOR_VAS_CACHE = s
    return s


def _full_ymm_write(idx_str: str, stmt: str) -> tuple[bool, bool]:
    """Return (is_full_write, reads_ymm_before_overwrite) for YMM[0]/YMM[1]."""
    s = stmt.strip()
    pat = f"ymm[{idx_str}]"
    if s.startswith(f"{pat} ="):
        return True, (pat in s.split("=", 1)[1])
    if s.startswith(f"{pat}.lo ="):
        parts = [p.strip() for p in s.split(";") if p.strip()]
        if f"{pat}.hi =" in s:
            rhs_all = " ; ".join(p.split("=", 1)[1] for p in parts if "=" in p)
            return True, (pat in rhs_all)
        return True, (pat in parts[0].split("=", 1)[1])
    if s.startswith(f"{pat}.lo.lo ="):
        parts = [p.strip() for p in s.split(";") if p.strip()]
        if any(p.startswith(f"{pat}.lo.hi = 0ULL") for p in parts):
            rhs_all = " ; ".join(p.split("=", 1)[1] for p in parts if "=" in p)
            return True, (pat in rhs_all)
    if s.startswith("{ svm::Xmm _t = ") and f"{pat}.lo =" in s:
        before_wr = s.split(f"{pat}.lo =", 1)[0]
        if pat not in before_wr:
            return True, False
    return False, (pat in s)


def _reg_read_after_cfg(
    lines: list[str],
    fn_end: int,
    call_idx: int,
    lbl_map: dict[str, int],
    reg: str,
    *,
    check_return: bool,
    max_steps: int = 100,
) -> bool:
    """Intra-procedural CFG BFS testing if `reg` may be read after lines[call_idx] before overwrite/next call."""
    q: deque[int] = deque([call_idx + 1])
    visited: set[int] = {call_idx + 1}
    steps = 0
    while q:
        k = q.popleft()
        while k <= fn_end:
            steps += 1
            if steps > max_steps:
                return check_return
            ln = lines[k]
            st = ln.strip()
            if ln.startswith("}") or st == "}" or st == "__builtin_trap();" or st.startswith("SVM_LIFT_FAULT("):
                break
            if not st or _LBL_LINE_RE.match(ln):
                k += 1
                if k in visited:
                    break
                visited.add(k)
                continue
            if "__svm_va_" in st or "reinterpret_cast<" in st:
                if "reinterpret_cast<" in st and ">(" in st:
                    after_cast = st.split(">(", 1)[1]
                    tgt_expr = after_cast.split(")(", 1)[0] if ")(" in after_cast else ""
                    if tgt_expr and _line_reads_reg(reg, tgt_expr):
                        return True
                break
            if st.startswith("return "):
                if check_return and _line_reads_reg(reg, st):
                    return True
                break
            if st.startswith("switch ("):
                if _line_reads_reg(reg, st):
                    return True
                sk = k + 1
                while sk <= fn_end and lines[sk].strip() != "}":
                    cm = _CASE_GOTO_RE.search(lines[sk])
                    if cm:
                        ti = lbl_map.get(cm.group(1))
                        if ti is not None and ti not in visited:
                            visited.add(ti)
                            q.append(ti)
                    sk += 1
                break
            gm = _GOTO_RE.match(st)
            if gm:
                ti = lbl_map.get(gm.group(1))
                if ti is not None and ti not in visited:
                    visited.add(ti)
                    q.append(ti)
                break
            igm = _IF_GOTO_RE.match(st)
            if igm:
                if _line_reads_reg(reg, igm.group(1)):
                    return True
                ti = lbl_map.get(igm.group(2))
                if ti is not None and ti not in visited:
                    visited.add(ti)
                    q.append(ti)
                if k + 1 <= fn_end and (k + 1) not in visited:
                    visited.add(k + 1)
                    q.append(k + 1)
                break
            if reg in ("rax", "rdx"):
                w, ru = _full_gpr_write(reg, st)
            else:
                w, ru = _full_ymm_write(reg[3], st)
            if w:
                if ru:
                    return True
                break
            if ru:
                return True
            k += 1
            if k in visited:
                break
            visited.add(k)
    return False

def build_cflags(
    opt_level: str = "O3",
    march: str = "x86-64-v3",
    thinlto: bool = False,
    arch: str = "x86_64",
    coverage: bool = False,
) -> list[str]:
    flags = [
        "-std=c++20",
        f"-{opt_level}",
        "-DNDEBUG",
        "-ffp-contract=off",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-stack-protector",
        f"-DSVM_FIXED_IMAGE_BASE=0x{IMAGE_BASE:x}ULL",
        "-DSVM_NAMED_FAULTS=1",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    if coverage:
        flags.extend(COVERAGE_CFLAGS)
    if arch == "arm64":
        # Windows on ARM by default; $SYSVMATCH_ARM64_TARGET picks another triple (e.g. aarch64-linux-gnu).
        flags.append(f"--target={os.environ.get('SYSVMATCH_ARM64_TARGET') or 'aarch64-pc-windows-msvc'}")
        # ARM64 hosts map the x86 intrinsics in svm_runtime.hpp through SIMDe (MIT, header-only):
        # point $SIMDE_INCLUDE at the directory that contains simde/.
        if os.environ.get("SIMDE_INCLUDE"):
            flags.extend(["-isystem", os.environ["SIMDE_INCLUDE"]])
    else:
        flags.extend([
            "-D_DLL",
            "-D_MT",
            "-Xclang",
            "--dependent-lib=msvcrt",
            f"-march={march}",
        ])
        if thinlto:
            flags.extend(["-flto=thin", "-fuse-ld=lld"])
    return flags


# One coverage flag per lifted function; its PC-table entry is the function's own address (svm_coverage.hpp).
# -fno-inline-functions keeps lifted functions out of line so each keeps its flag (runtime helpers are
# always_inline and are still inlined).
COVERAGE_CFLAGS: tuple[str, ...] = ("-fsanitize-coverage=func,inline-bool-flag,pc-table", "-fno-inline-functions")
NO_COVERAGE_CFLAGS: tuple[str, ...] = ("-fno-sanitize-coverage=func,inline-bool-flag,pc-table",)

_CFLAGS = build_cflags()


def va_to_file_offset(phdrs, va: int):
    for p_type, _flags, p_off, p_va, _pa, p_fsz, _msz, _align in phdrs:
        if p_type == 1 and p_va <= va < p_va + p_fsz:
            return p_off + (va - p_va)
    return None


def check_patch_safe(
    md: Cs,
    code: bytes,
    va: int,
    size: int,
    ret_type: str,
    allow_atomic_lock: bool = False,
    switch_jmp_count: int = 0,
    allow_musttail_indirect: bool = False,
    n_stk: int = 4,
    max_fwd_rsp_off: int = 32,
) -> bool:
    if va < 0x100 or size < 1 or len(code) < 1:
        return False
    insns = list(md.disasm(code, va))
    if not insns:
        return False

    has_fp = any(ins.mnemonic == "mov" and ins.op_str == "rbp, rsp" for ins in insns[:8])
    has_call = any(ins.mnemonic == "call" for ins in insns)
    indir_jmp_count = 0
    unresolved_pie_jt = False
    for ins_idx, ins in enumerate(insns):
        mn = ins.mnemonic
        base_mn = mn[5:] if mn.startswith("lock ") else mn
        if ins.prefix[0] == 0xF0:
            if not (allow_atomic_lock and base_mn in _ATOMIC_LOCK_MNEMS):
                return False
        if base_mn == "xchg" and "[" in ins.op_str:
            if not allow_atomic_lock:
                return False
        if base_mn in _UNSAFE_MNEMONICS:
            return False
        if mn == "ret" and ins.op_str.strip() != "":
            return False
        if ins.operands and ins.operands[0].type == X86_OP_REG and ins.operands[0].reg == X86_REG_RSP:
            if mn == "mov":
                if not (len(ins.operands) == 2 and ins.operands[1].type == X86_OP_REG and ins.operands[1].reg == X86_REG_RBP):
                    return False
            elif mn in ("sub", "add"):
                if not (len(ins.operands) == 2 and ins.operands[1].type == X86_OP_IMM):
                    return False
            elif mn == "lea":
                if not (
                    len(ins.operands) == 2
                    and ins.operands[1].type == X86_OP_MEM
                    and ins.operands[1].mem.base in (X86_REG_RBP, X86_REG_RSP)
                    and ins.operands[1].mem.index == 0
                ):
                    return False
            elif mn == "and":
                if not (
                    len(ins.operands) == 2
                    and ins.operands[1].type == X86_OP_IMM
                    and (ins.operands[1].imm & 0xFFFFFFFFFFFFFFFF) in _SAFE_RSP_AND_MASKS
                ):
                    return False
            elif mn not in ("cmp", "test", "push", "pop"):
                return False
        if has_fp and has_call and ins.operands and ins.operands[0].type == X86_OP_MEM:
            m = ins.operands[0].mem
            if m.base == X86_REG_RSP and m.index == 0 and 32 <= m.disp < 128:
                # Only treat as outgoing stack arg when followed within 16 insns by a call/tail-jmp
                follows_call = False
                for la in range(ins_idx + 1, min(len(insns), ins_idx + 17)):
                    lmn = insns[la].mnemonic
                    if lmn in ("call", "jmp"):
                        follows_call = True
                        break
                    if lmn == "ret" or (
                        lmn in ("sub", "add")
                        and insns[la].operands
                        and insns[la].operands[0].type == X86_OP_REG
                        and insns[la].operands[0].reg == X86_REG_RSP
                    ):
                        break
                if follows_call and (m.disp + 8) > max_fwd_rsp_off:
                    return False
        if has_fp:
            for op in ins.operands:
                if op.type == X86_OP_MEM and op.mem.base == X86_REG_RBP and op.mem.index == 0 and op.mem.disp >= 16 + n_stk * 8:
                    return False
        if mn == "jmp" and ins.operands:
            op0 = ins.operands[0]
            if op0.type in (X86_OP_REG, X86_OP_MEM):
                indir_jmp_count += 1
                if op0.type == X86_OP_REG and switch_jmp_count == 0:
                    win_mns = [insns[k].mnemonic for k in range(max(0, ins_idx - 5), ins_idx)]
                    if "movsxd" in win_mns and "add" in win_mns:
                        unresolved_pie_jt = True
        if size >= 5 and (mn.startswith("j") or mn == "loop"):
            for op in ins.operands:
                if op.type == X86_OP_IMM:
                    tgt = op.imm
                    if va < tgt < va + 5:
                        return False

    if indir_jmp_count > 0:
        if unresolved_pie_jt and switch_jmp_count == 0:
            return False
        if indir_jmp_count > switch_jmp_count and not allow_musttail_indirect:
            return False

    is_void_ctor = va in _get_ctor_vas()
    has_ret_insn = any(ins.mnemonic == "ret" for ins in insns)
    if ret_type == "uint64_t" and not is_void_ctor and has_ret_insn:
        xmm0_live_ret = False
        rax_write = False
        for ins in insns:
            ops_s = ins.op_str
            parts = [p.strip() for p in ops_s.split(",")]
            dst = parts[0] if len(parts) >= 2 else ""
            srcs = parts[1:] if len(parts) >= 2 else parts
            if xmm0_live_ret and (
                any("xmm0" in s or "ymm0" in s for s in srcs)
                or (ins.mnemonic in ("ucomiss", "ucomisd", "vucomiss", "vucomisd", "comiss", "comisd", "vcomiss", "vcomisd") and ("xmm0" in dst or "ymm0" in dst))
            ):
                xmm0_live_ret = False
            if ins.mnemonic == "call":
                rax_write = True
                xmm0_live_ret = False
            if dst in ("rax", "eax", "ax", "al"):
                rax_write = True
            elif dst in ("xmm0", "ymm0"):
                xmm0_live_ret = True
        if xmm0_live_ret and not rax_write:
            return False

        canary_idx: set[int] = set()
        for i in range(len(insns) - 2):
            if insns[i].mnemonic == "mov" and insns[i + 1].mnemonic == "cmp" and insns[i + 2].mnemonic == "jne":
                if "rbp - " in insns[i + 1].op_str:
                    canary_idx.update((i, i + 1, i + 2))
            if (
                i + 3 < len(insns)
                and insns[i].mnemonic == "mov"
                and insns[i + 1].mnemonic == "mov"
                and insns[i + 2].mnemonic == "cmp"
                and insns[i + 3].mnemonic == "jne"
                and "rbp - " in insns[i + 2].op_str
            ):
                canary_idx.update((i, i + 1, i + 2, i + 3))

        _cmp_mns = {"cmp", "test", "ucomiss", "ucomisd", "vucomiss", "vucomisd", "comiss", "comisd", "vcomiss", "vcomisd"}
        _unary_wr_mns = {"inc", "dec", "neg", "not"}

        def scan_back(start_idx: int) -> str:
            xmm0_consumed = False
            for k in range(start_idx, max(-1, start_idx - 45), -1):
                if k in canary_idx:
                    continue
                pi = insns[k]
                pm = pi.mnemonic
                if pm in ("ret", "jmp", "call", "ud2", "int3"):
                    break
                if pm in ("pop", "leave", "nop", "vzeroupper") or (
                    pm in ("add", "lea")
                    and pi.operands
                    and pi.operands[0].type == X86_OP_REG
                    and pi.operands[0].reg == X86_REG_RSP
                ):
                    continue
                ops_s = pi.op_str
                parts = [p.strip() for p in ops_s.split(",")]
                if pm in _cmp_mns:
                    if any("xmm0" in p or "ymm0" in p for p in parts):
                        xmm0_consumed = True
                    continue
                if len(parts) >= 2:
                    dst = parts[0]
                    srcs = parts[1:]
                elif pm in _unary_wr_mns or pm.startswith("set"):
                    dst = parts[0]
                    srcs = []
                else:
                    dst = ""
                    srcs = parts
                if dst in ("rax", "eax", "ax", "al"):
                    return "rax"
                if dst in ("xmm0", "ymm0"):
                    return "none" if xmm0_consumed else "xmm0"
                if any("xmm0" in s or "ymm0" in s for s in srcs):
                    xmm0_consumed = True
            return "none"

        for ri, ins in enumerate(insns):
            if ins.mnemonic != "ret":
                continue
            r_res = scan_back(ri - 1)
            if r_res == "xmm0":
                return False
            if r_res == "none":
                ep_start_idx = ri
                for k in range(ri - 1, max(-1, ri - 13), -1):
                    if k in canary_idx:
                        ep_start_idx = k
                        continue
                    pm = insns[k].mnemonic
                    if pm in ("ret", "jmp", "ud2", "int3") or pm.startswith("j"):
                        break
                    if pm in ("pop", "leave", "nop", "vzeroupper") or (
                        pm in ("add", "lea")
                        and insns[k].operands
                        and insns[k].operands[0].type == X86_OP_REG
                        and insns[k].operands[0].reg == X86_REG_RSP
                    ):
                        ep_start_idx = k
                        continue
                    break
                ep_start_addr = insns[ep_start_idx].address
                ep_end_addr = ins.address
                for ji, jins in enumerate(insns):
                    if jins.mnemonic == "jmp" and jins.operands and jins.operands[0].type == X86_OP_IMM:
                        tgt = jins.operands[0].imm
                        if ep_start_addr <= tgt <= ep_end_addr:
                            if scan_back(ji - 1) == "xmm0":
                                return False

    # Guard A: reject live-out xmm1/ymm1 (SysV 2-XMM return) when lifted signature returns uint64_t or single __m128
    if ret_type in ("uint64_t", "__m128"):
        _cmp_mns_a = {"cmp", "test", "ucomiss", "ucomisd", "vucomiss", "vucomisd", "comiss", "comisd", "vcomiss", "vcomisd"}
        for ri, ins in enumerate(insns):
            if ins.mnemonic != "ret":
                continue
            xmm1_read = False
            for k in range(ri - 1, max(-1, ri - 30), -1):
                pi = insns[k]
                pm = pi.mnemonic
                if pm in ("ret", "jmp", "call", "ud2", "int3"):
                    break
                parts = [p.strip() for p in pi.op_str.split(",")]
                if not parts:
                    continue
                dst = parts[0]
                srcs = parts[1:]
                if any("xmm1" in s or "ymm1" in s for s in srcs):
                    xmm1_read = True
                elif pm in _cmp_mns_a and ("xmm1" in dst or "ymm1" in dst):
                    xmm1_read = True
                elif dst in ("xmm1", "ymm1"):
                    if not xmm1_read:
                        return False
                    break
    return True


COMPLETE_SHARD_DIR_PREFIX = "complete_unverified"
# --complete only, highest priority: bodies that supersede an existing (possibly verified) body, for
# example a re-lift made after a lifter fix. First definition wins, so these shadow the stale copy, and
# the stale copy is removed during de-obfuscation (see strip_superseded_defs).
COMPLETE_OVERRIDE_DIR = "complete_overrides"
OVERRIDES_DIR = _overrides.OVERRIDES_DIR
PIC_DUPS_DIR = "pic_dups"


def shards_root() -> Path:
    return _T.work_dir() / "shards"


def collect_shards(include_complete: bool = False) -> tuple[list[Path], list[Path]]:
    """Shard files under <work_dir>/shards/<stage>/ in shadowing-priority order.

    The first definition of a `svm_va_X` wins (dedup_shards and the build keep it), so order matters:
    target.json `shard_priority` lists stage-dir name prefixes, highest first (put re-verification and
    ABI-upgrade passes ahead of the stages they supersede); unlisted dirs follow alphabetically, then
    `complete_unverified*` (lifted_unverified tier, only with include_complete), then `pic_dups`
    (alias stubs for byte-identical PIC functions) last. With include_complete, `complete_overrides`
    comes before everything else. `overrides/` is never listed here: its manifest decides what is admitted
    (sysvmatch.overrides), and admitted bodies go before all of these.
    """
    root = shards_root()
    if not root.is_dir():
        return [], []
    prio = list(_T.get_target().shard_priority)
    all_dirs = [
        d for d in root.iterdir()
        if d.is_dir() and d.name != OVERRIDES_DIR and (
            include_complete
            or not (d.name.startswith(COMPLETE_SHARD_DIR_PREFIX) or d.name == COMPLETE_OVERRIDE_DIR)
        )
    ]

    def priority_key(p: Path) -> tuple[int, str]:
        nm = p.name
        if nm == COMPLETE_OVERRIDE_DIR:
            return (-1, nm)
        if nm == PIC_DUPS_DIR:
            return (len(prio) + 2, nm)
        if nm.startswith(COMPLETE_SHARD_DIR_PREFIX):
            return (len(prio) + 1, nm)
        for i, pre in enumerate(prio):
            if nm.startswith(pre):
                return (i, nm)
        return (len(prio), nm)

    ordered = sorted(all_dirs, key=priority_key)
    shards: list[Path] = []
    pic_dups: list[Path] = []
    for d in ordered:
        if d.name == PIC_DUPS_DIR:
            pic_dups.extend(sorted(d.glob("pic_dups_*.cpp")))
        else:
            shards.extend(sorted(d.glob("shard_*.cpp")))
    return shards, pic_dups


def load_plt_map() -> dict[int, int]:
    """Return {plt_va: slot} for g_svm_plt_dispatch, in target `plt_csv` row order (columns: index, plt_va, ...).

    The host fills g_svm_plt_dispatch[] (svm_decomp_init_plt) with its import implementations in the same order.
    """
    import csv

    p = _T.get_target().plt_csv
    if p is None or not p.exists():
        return {}
    plt_map: dict[int, int] = {}
    with p.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            plt_map[int(row["plt_va"], 16)] = int(row.get("index", len(plt_map)))
    return plt_map


def ensure_win_pch(rebuild: bool, pch_path: Path = PCH_PATH) -> None:
    hdr = RUNTIME_INC / "svm_runtime.hpp"
    if not rebuild and pch_path.exists() and pch_path.stat().st_mtime >= hdr.stat().st_mtime:
        return
    pch_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = pch_path.with_name(f"{pch_path.stem}.{os.getpid()}.pch")
    cmd = [
        LLVM_CLANGXX,
        "-x",
        "c++-header",
        *_CFLAGS,
        "-Wno-pragma-once-outside-header",
        f"-I{_rel(RUNTIME_INC)}",
        _rel(hdr),
        "-o",
        _rel(tmp_p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_root()))
    if res.returncode != 0:
        tmp_p.unlink(missing_ok=True)
        raise RuntimeError(f"Clang PCH build failed:\n{res.stderr or res.stdout}")
    os.replace(tmp_p, pch_path)


def compile_one(
    src: Path,
    obj_path: Path,
    rebuild: bool,
    use_pch: bool = True,
    pch_path: Path = PCH_PATH,
    extra_flags: tuple[str, ...] = (),
) -> None:
    if (
        not rebuild
        and obj_path.exists()
        and obj_path.stat().st_mtime >= src.stat().st_mtime
        and (not use_pch or obj_path.stat().st_mtime >= pch_path.stat().st_mtime)
    ):
        return
    tmp_obj = obj_path.with_name(f"{obj_path.stem}.{os.getpid()}.tmp.obj")
    cmd = [LLVM_CLANGXX, *_CFLAGS, *extra_flags]
    if use_pch:
        cmd.extend(["-include-pch", _rel(pch_path)])
    cmd.extend([
        "-I",
        _rel(RUNTIME_INC),
        "-c",
        _rel(src),
        "-o",
        _rel(tmp_obj),
    ])
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_root()))
    if res.returncode != 0:
        tmp_obj.unlink(missing_ok=True)
        raise RuntimeError(f"Failed compiling {src}:\n{res.stderr}")
    os.replace(tmp_obj, obj_path)


_DEOBF_SYMS = None
_DEOBF_DIRECT_MAP: dict[int, tuple[str, str, int]] | None = None
_DEOBF_CODEPTR_VAS: frozenset[int] | None = None
_DEOBF_SUPERSEDED_VAS: frozenset[int] | None = None
_DEOBF_DEF_NSTK: dict[int, int] | None = None
_DEOBF_SUMMARIES: dict[int, frozenset[str]] | None = None
_DEOBF_GATE: tuple[object, dict] | None = None  # (deobf_gate.Checker, verdict cache) when de-obfuscation is verified
_SHARD_DEF_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+svm_va_([0-9a-fA-F]{8})\s*\(')


def shard_defined_vas(text: str) -> set[int]:
    lines = text.splitlines()
    return {int(m.group(1), 16) for i, ln in enumerate(lines)
            if (m := _SHARD_DEF_RE.match(ln)) and _is_real_definition(lines, i)}


_ARITY_DECL_RE = re.compile(
    r'^(extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+((?:__)?svm_va_([0-9a-fA-F]{8}))\s*\()([^)]*)(\).*)$'
)
_ARITY_CAST_RE = re.compile(
    r'reinterpret_cast<([A-Za-z0-9_:]+)\(SVM_SYSV_ABI \*\)\(([^)]*)\)>\(reinterpret_cast<uintptr_t>\(((?:__)?svm_va_([0-9a-fA-F]{8}))\)\)\('
)
_ARITY_CALL_RE = re.compile(r'(?<![A-Za-z0-9_])((?:__)?svm_va_([0-9a-fA-F]{8}))\(')
_ARITY_REF_RE = re.compile(r'(?<![A-Za-z0-9_])((?:__)?svm_va_[0-9a-fA-F]{8})\b')
_STK_ARG_RE = re.compile(r"^svm::rd<uint64_t>\(rsp \+ (\d+)ULL\)$")


def _split_call_args(s: str, open_idx: int) -> tuple[list[str], int] | None:
    """Top-level args of the call whose `(` is at `open_idx`; returns (args, index of the closing `)`)."""
    depth, start, args = 0, open_idx + 1, []
    for i in range(open_idx, len(s)):
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                args.append(s[start:i].strip())
                return args, i
        elif c == "," and depth == 1:
            args.append(s[start:i].strip())
            start = i + 1
    return None


def reconcile_call_arity(text: str, def_nstk: dict[int, int]) -> tuple[str, int, int]:
    """--complete: widen short-arity declarations/calls of other TUs' functions to the definition's stack arity.

    A caller lifted before its callee's ABI was known passes the default 4 stack args, while the callee
    body reads more (for example a by-value iterator pair in slots 2..5): the extra slots were whatever
    the caller's native frame held. Both the bridge (`__svm_va_X`) and pre-fused direct (`svm_va_X`) forms
    are widened; the missing args are the caller's own simulated outgoing slots
    `svm::rd<uint64_t>(rsp + 8*(k+1))`, exactly where the guest caller stored them. A symbol is only
    widened in a file when every reference there is a call site of that standard form (otherwise it is
    left as-is and counted as skipped).
    Returns (text, call sites widened, call sites skipped).
    """
    lines = text.split("\n")
    decl_n: dict[str, int] = {}  # symbol -> stack args it is declared with (only short ones)
    sym_va: dict[str, int] = {}
    for ln in lines:
        m = _ARITY_DECL_RE.match(ln)
        if m:
            name, va = m.group(2), int(m.group(3), 16)
            ps = [x.strip() for x in m.group(4).split(",")]
            n_u = sum(1 for x in ps if x == "uint64_t")
            if va in def_nstk and len(ps) == n_u + 8 and all(x == "__m128" for x in ps[n_u:]) and n_u - 6 < def_nstk[va]:
                if name in decl_n and decl_n[name] != n_u - 6:
                    decl_n[name] = -1  # inconsistent duplicate declarations: leave alone
                else:
                    decl_n[name] = n_u - 6
                sym_va[name] = va
    decl_n = {k: v for k, v in decl_n.items() if v >= 0}
    if not decl_n:
        return text, 0, 0

    def plan_line(ln: str):
        sites, bad, cast_spans = [], set(), []
        for cm in _ARITY_CAST_RE.finditer(ln):
            cast_spans.append((cm.start(), cm.end()))
            if cm.group(3) in decl_n:
                sites.append((cm.end() - 1, cm.group(3), cm))
        for m in _ARITY_CALL_RE.finditer(ln):
            if m.group(1) in decl_n and not any(a <= m.start() < b for a, b in cast_spans):
                sites.append((m.end() - 1, m.group(1), None))
        ok, spans = [], []
        for oi, name, cm in sites:
            r = _split_call_args(ln, oi)
            n_old = decl_n[name]
            if r is None or len(r[0]) != 6 + n_old + 8:
                bad.add(name)
                continue
            offs = [int(mm.group(1)) if (mm := _STK_ARG_RE.match(a)) else -1 for a in r[0][6 : 6 + n_old]]
            if offs != [8 * (k + 1) for k in range(n_old)]:
                bad.add(name)
                continue
            spans.append((oi, r[1], name))
            ok.append((oi, name, cm, r))
        for oi, ci, name in spans:  # nested widenable calls would invalidate indices: leave both alone
            inner = {n2 for o2, _c2, n2 in spans if oi < o2 < ci}
            if inner:
                bad.update(inner | {name})
        return ok, bad

    plans = [plan_line(ln) if "svm_va_" in ln and not _ARITY_DECL_RE.match(ln) else ([], set()) for ln in lines]
    bad_syms: set[str] = set().union(*(b for _, b in plans))
    # Every textual reference outside a declaration must be a widenable call site, or the widened
    # declaration would no longer match it.
    refs: dict[str, int] = {}
    for ln in lines:
        if not _ARITY_DECL_RE.match(ln):
            for rm in _ARITY_REF_RE.finditer(ln):
                refs[rm.group(1)] = refs.get(rm.group(1), 0) + 1
    sites_ok: dict[str, int] = {}
    for ok, _b in plans:
        for st in ok:
            sites_ok[st[1]] = sites_ok.get(st[1], 0) + 1
    bad_syms |= {n for n in decl_n if refs.get(n, 0) != sites_ok.get(n, 0)}
    # The bridge and direct names of one function are fused into one name later: widen both or neither.
    bad_vas = {sym_va[n] for n in bad_syms if n in sym_va}
    widen = {n for n in decl_n if sym_va[n] not in bad_vas}
    n_skip = sum(refs.get(n, 0) for n in decl_n if n not in widen)
    n_done = 0
    for li, ln in enumerate(lines):
        m = _ARITY_DECL_RE.match(ln)
        if m:
            if m.group(2) in widen:
                lines[li] = m.group(1) + ", ".join(["uint64_t"] * (6 + def_nstk[sym_va[m.group(2)]]) + ["__m128"] * 8) + m.group(5)
            continue
        ok = [st for st in plans[li][0] if st[1] in widen]
        for oi, name, cm, (args, close_i) in sorted(ok, key=lambda st: -st[0]):  # right-to-left keeps indices valid
            n_old, n_new = decl_n[name], def_nstk[sym_va[name]]
            extra = [f"svm::rd<uint64_t>(rsp + {8 * (k + 1)}ULL)" for k in range(n_old, n_new)]
            new_args = args[: 6 + n_old] + extra + args[6 + n_old :]
            ln = ln[:oi] + "(" + ", ".join(new_args) + ")" + ln[close_i + 1 :]
            if cm is not None:
                tys = ",".join(["uint64_t"] * (6 + n_new) + ["__m128"] * 8)
                ln = ln[: cm.start()] + f"reinterpret_cast<{cm.group(1)}(SVM_SYSV_ABI *)({tys})>(reinterpret_cast<uintptr_t>({name}))" + ln[cm.end() - 1 :]
            n_done += 1
        lines[li] = ln
    return "\n".join(lines), n_done, n_skip


def strip_superseded_defs(text: str, vas: frozenset[int]) -> tuple[str, int]:
    """Drop whole `svm_va_X` definitions for X in `vas` (an override shard holds the replacement body).

    Lifted shards reach other functions only through `__svm_va_X` bridge declarations, so removing a body
    leaves no dangling same-TU reference; a stale one would fail the -Werror compile rather than link wrong.
    """
    lines = text.splitlines()
    out: list[str] = []
    dropped = 0
    i, n = 0, len(lines)
    while i < n:
        m = _SHARD_DEF_RE.match(lines[i])
        if m and int(m.group(1), 16) in vas and _is_real_definition(lines, i):
            j = i
            if not lines[i].rstrip().endswith("}"):
                while j + 1 < n and not lines[j].startswith("}"):
                    j += 1
            dropped += 1
            i = j + 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), dropped

# `lea reg, [rip+func]` lifts to `reg = static_cast<uint64_t>(svm::va(0xFUNC));`: a guest .text address.
# With no original code mapped that address is PAGE_NOACCESS, so --complete builds rewrite it to the
# native function pointer (the same pointer remap_code_relocs_direct writes into vtables/callbacks,
# keeping code-vs-data function-pointer comparisons consistent).
def strip_superseded_into(shards: list[Path], vas: frozenset[int], out_dir: Path) -> list[Path]:
    """Without the de-obfuscation pass: copies of the shards that define a superseded VA, minus those bodies.

    Override files keep their bodies. Returns the shard list to compile, in the same order."""
    out: list[Path] = []
    for sp in shards:
        if sp.parent.name in (COMPLETE_OVERRIDE_DIR, OVERRIDES_DIR):
            out.append(sp)
            continue
        txt = sp.read_text("utf-8", errors="replace")
        new_txt, n_drop = strip_superseded_defs(txt, vas)
        if n_drop == 0:
            out.append(sp)
            continue
        dp = out_dir / sp.parent.name / sp.name
        dp.parent.mkdir(parents=True, exist_ok=True)
        if not dp.exists() or dp.read_text("utf-8", errors="replace") != new_txt:
            dp.write_text(new_txt, encoding="utf-8")
        out.append(dp)
    return out


_CODEPTR_RE = re.compile(r"static_cast<uint64_t>\(svm::va\(0x([0-9A-Fa-f]+)ULL\)\)")


def codeptr_symbol(va: int) -> str:
    return f"svm_fp_{va:08x}"


def rewrite_code_ptrs(txt: str, codeptr_vas: frozenset[int] | set[int]) -> tuple[str, set[int]]:
    """Rewrite guest function-address materializations to native pointers; returns (text, used VAs)."""
    used: set[int] = set()

    def _sub(m: re.Match[str]) -> str:
        va = int(m.group(1), 16)
        if va not in codeptr_vas:
            return m.group(0)
        used.add(va)
        return f"reinterpret_cast<uint64_t>({codeptr_symbol(va)})"

    out = _CODEPTR_RE.sub(_sub, txt)
    if not used:
        return txt, used
    decls = "\n".join(f'extern "C" void* const {codeptr_symbol(va)};' for va in sorted(used))
    anchor = out.find('#include "svm_runtime.hpp"')
    if anchor != -1:
        eol = out.find("\n", anchor)
        out = out[: eol + 1] + decls + "\n" + out[eol + 1 :]
    else:
        out = decls + "\n" + out
    return out, used


def _init_deobf_worker(
    direct_map_path: str, codeptr_vas: list[int] | None = None, superseded_vas: list[int] | None = None,
    def_nstk: dict[int, int] | None = None, verify_tier: str = "none", cache_path: str = "",
    summaries_path: str = "",
) -> None:
    global _DEOBF_SYMS, _DEOBF_DIRECT_MAP, _DEOBF_CODEPTR_VAS, _DEOBF_SUPERSEDED_VAS, _DEOBF_DEF_NSTK, _DEOBF_GATE
    global _DEOBF_SUMMARIES
    sp = Path(summaries_path) if summaries_path else None
    # parameter -> kind (an older file: a list of parameters)
    _DEOBF_SUMMARIES = ({int(k, 16): (dict(v) if isinstance(v, dict) else frozenset(v))
                         for k, v in json.loads(sp.read_text("utf-8")).items()} if sp is not None and sp.exists() else None)
    _DEOBF_SYMS = _load_recovered_syms()
    p = Path(direct_map_path)
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        _DEOBF_DIRECT_MAP = {int(k): (v[0], v[1], int(v[2])) for k, v in raw.items()}
    else:
        _DEOBF_DIRECT_MAP = None
    _DEOBF_CODEPTR_VAS = frozenset(codeptr_vas) if codeptr_vas else None
    _DEOBF_SUPERSEDED_VAS = frozenset(superseded_vas) if superseded_vas else None
    _DEOBF_DEF_NSTK = def_nstk or None
    if verify_tier != "none":
        from sysvmatch import deobf_gate

        cp = Path(cache_path) if cache_path else None
        cache = json.loads(cp.read_text("utf-8")) if cp is not None and cp.exists() else {}
        checker, _close = deobf_gate.make_checker(verify_tier)  # the worker's sandbox lives as long as the worker
        _DEOBF_GATE = (checker, cache)
    else:
        _DEOBF_GATE = None


def prepare_shard_text(raw_txt: str, shard: Path, superseded_vas: frozenset[int] | None,
                       def_nstk: dict[int, int] | None) -> tuple[str, int, int]:
    """A shard as the corpus builds it: definitions an override supersedes are dropped (except from override
    shards themselves) and, in --complete, call sites are widened to their callee's stack arity. Returns the
    text and the call sites widened and skipped."""
    if superseded_vas and shard.parent.name not in (COMPLETE_OVERRIDE_DIR, OVERRIDES_DIR):
        raw_txt, _n_dropped = strip_superseded_defs(raw_txt, superseded_vas)
    n_widened = n_wskip = 0
    if def_nstk:
        raw_txt, n_widened, n_wskip = reconcile_call_arity(raw_txt, def_nstk)
    return raw_txt, n_widened, n_wskip


def _deobfuscate_shard_task(task: tuple[str, str, bool]) -> tuple[dict[str, int], list[int], list[int], list[dict], dict]:
    src_s, dst_s, rebuild = task
    src_p = Path(src_s)
    dst_p = Path(dst_s)
    assert _DEOBF_SYMS is not None
    sym_map, struct_layouts = _DEOBF_SYMS
    raw_txt, n_widened, n_wskip = prepare_shard_text(src_p.read_text("utf-8", errors="replace"), src_p,
                                                     _DEOBF_SUPERSEDED_VAS, _DEOBF_DEF_NSTK)
    verdicts: list[dict] = []
    cache_updates: dict = {}
    if "SVM_RW_FORWARD(" in raw_txt:  # hand-written rewrites: parity is their evidence, the passes leave them alone
        from sysvmatch.deobfuscate import ALL_PASSES, shard_function_spans

        deob_txt, stats = deobfuscate_shard_cpp(raw_txt, disabled_by_va={
            va: ALL_PASSES for va, _a, _b in shard_function_spans(raw_txt.splitlines())})
        deob_txt = raw_txt
    elif _DEOBF_GATE is not None:
        from sysvmatch import deobf_gate

        checker, cache = _DEOBF_GATE
        res = deobf_gate.gate_shard(raw_txt, checker, cache, sym_map=sym_map, struct_layouts=struct_layouts,
                                    direct_callee_map=_DEOBF_DIRECT_MAP, summaries=_DEOBF_SUMMARIES)
        deob_txt, stats = res.text, res.stats
        verdicts = [v.to_json() for v in res.verdicts.values()]
        cache_updates = res.cache_updates
    else:
        deob_txt, stats = deobfuscate_shard_cpp(
            raw_txt,
            sym_map=sym_map,
            struct_layouts=struct_layouts,
            direct_callee_map=_DEOBF_DIRECT_MAP,
            summaries=_DEOBF_SUMMARIES,
        )
    used_fp: set[int] = set()
    if _DEOBF_CODEPTR_VAS:
        deob_txt, used_fp = rewrite_code_ptrs(deob_txt, _DEOBF_CODEPTR_VAS)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if rebuild or not dst_p.exists() or dst_p.read_text("utf-8", errors="replace") != deob_txt:
        dst_p.write_text(deob_txt, encoding="utf-8")
    rem_callees = [int(hva, 16) for _rt, hva in CALLEE_RE.findall(deob_txt)]
    stats["arity_widened"] = n_widened
    stats["arity_skipped"] = n_wskip
    return stats, rem_callees, sorted(used_fp), verdicts, cache_updates


# ---- stages ------------------------------------------------------------------------------------------------------
# main() runs these in order: collect, scan, dispatch, supersede, pic, deobfuscate, bridges, report, exports,
# compile, link. Each takes what earlier stages produced and returns a value; a StageLog records each stage's counts
# and the content hash of every file it wrote in <build>/build_manifest.json.

class StageLog:
    """Per-stage record of a build (<build>/build_manifest.json): counts, the files a stage wrote with their
    SHA-256, and seconds. Everything but `seconds` depends only on the inputs, so two builds of the same inputs
    have equal manifests apart from timing."""

    def __init__(self, path: Path | None, base: Path) -> None:
        self.path = path
        self.base = base
        self.stages: list[dict[str, Any]] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[dict[str, Any]]:
        rec: dict[str, Any] = {"name": name, "counts": {}, "outputs": {}}
        t = time.time()
        try:
            yield rec
        finally:
            rec["seconds"] = round(time.time() - t, 3)
            self.stages.append(rec)
            self.flush()

    def wrote(self, rec: dict[str, Any], *paths: Path) -> None:
        for p in paths:
            if p.exists():
                try:
                    key = os.path.relpath(p, self.base).replace(os.sep, "/")
                except ValueError:  # another drive
                    key = str(p)
                rec["outputs"][key] = hashlib.sha256(p.read_bytes()).hexdigest()

    def flush(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"version": 1, "stages": self.stages}, indent=1) + "\n", encoding="utf-8")


def write_if_changed(path: Path, text: str) -> bool:
    """Writes `text` unless the file already holds it (its mtime then stays, so its object is not rebuilt)."""
    if path.exists() and path.read_text("utf-8", errors="replace") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


@dataclass
class BuildContext:
    args: argparse.Namespace
    out_dir: Path  # <work>/build_win, build_complete, or build_arm64
    obj_dir: Path
    pch: Path
    runtime_hook_vas: frozenset[int]  # never bypassed by a direct jump
    portable_bridges: bool
    log: StageLog
    t0: float = field(default_factory=time.time)

    @property
    def deobf_run(self) -> bool:
        """De-obfuscate in this build (x86-64, whole corpus); otherwise earlier de-obfuscated shards may be reused."""
        return bool(self.args.deobfuscate and self.args.arch == "x86_64" and self.args.shard_limit <= 0)


@dataclass
class Collected:
    shards: list[Path]  # admitted overrides first, then shards in shadowing order
    pic_dups: list[Path]
    override_adm: Any  # overrides.Admission
    excluded_vas: set[int]


def stage_collect(ctx: BuildContext, excluded_vas: set[int]) -> Collected:
    """Shards in shadowing order, with manifest-listed override bodies (re-lifts, rewrites) first so their
    definition wins; SVM_REWRITE lines expanded into explicit adapters; absorbed group members excluded."""
    args = ctx.args
    shards, pic_dups = collect_shards(include_complete=args.complete)
    override_adm = _overrides.admit_from_disk(shards_root(), _T.db_path(), complete=args.complete,
                                              allow_unproven_groups=args.allow_unproven_groups)
    protos = _overrides.manifest_protos(override_adm.admitted)
    expanded_dir = ctx.out_dir / "overrides_expanded" / OVERRIDES_DIR  # keeps the dir name the passes skip
    override_files: list[Path] = []
    for i, fp in enumerate(override_adm.files):
        txt = fp.read_text("utf-8", errors="replace")
        exp = _overrides.expand_rewrites(txt, protos)
        if exp != txt:
            fp = expanded_dir / f"{i:03d}_{fp.name}"
            write_if_changed(fp, exp)
        override_files.append(fp)
    shards = override_files + shards
    for ob, why in override_adm.rejected:
        print(f"[win-dll] override 0x{ob.va:08x} ({ob.file.name}) not admitted: {why}", flush=True)
    # Absorbed functions of admitted rewrite groups leave the corpus; nothing outside the group may reach them.
    from sysvmatch.indexer import relative_relocs

    _overrides.enforce_closed_groups(override_adm, shards + pic_dups, relative_relocs(_T.get_target()))
    excluded_vas = excluded_vas | override_adm.absorbed
    if not shards:
        raise RuntimeError("No verified C++20 shards found")
    return Collected(shards, pic_dups, override_adm, excluded_vas)


_DEF_LINE_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+(svm_va_([0-9a-fA-F]{8}))\s*\(')
_CALL_VA_RE = re.compile(r"__svm_va_([0-9a-fA-F]{8})\(")
_FWD_RSP_RE = re.compile(r"svm::rd<uint64_t>\(rsp \+ (\d+)ULL\)")
_MUSTTAIL_RE = re.compile(r"^(\s*)return\s+reinterpret_cast<([^(]+)\(\s*(?:SVM_SYSV_ABI\s+)?\*\)\(([^)]*)\)>\((.+?)\)\(([^;]*)\);\s*$")
_EXT_DECL_RE = re.compile(
    r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+__svm_va_([0-9a-fA-F]{8})\s*\(([^)]*)\)',
    re.MULTILINE,
)


@dataclass
class ShardScan:
    """What the gates need to know about each defined function (the first definition of a VA wins)."""
    defined: list[tuple[int, str, str, int]] = field(default_factory=list)  # (va, return type, symbol, n_args)
    referenced_callees: set[int] = field(default_factory=set)
    expected_ret_types: dict[int, set[str]] = field(default_factory=dict)  # callee -> what its callers read
    switch_count_by_va: dict[int, int] = field(default_factory=dict)
    musttail_safe_vas: set[int] = field(default_factory=set)
    indir_tail_vas: set[int] = field(default_factory=set)
    max_fwd_rsp_by_va: dict[int, int] = field(default_factory=dict)
    bridge_decl_sigs: dict[int, tuple[str, int]] = field(default_factory=dict)  # callee -> (return type, n_args)
    clobber_callers: set[int] = field(default_factory=set)
    atomic_vas: set[int] = field(default_factory=set)


def scan_shards(shards: list[Path]) -> ShardScan:
    sc = ShardScan()
    seen_def_vas: set[int] = set()
    has_good_indir_tail: set[int] = set()
    has_bad_indir_tail: set[int] = set()
    shard_texts: list[tuple[list[str], list[tuple[int, int, dict[str, int]]]]] = []
    for sp in shards:
        txt = sp.read_text("utf-8", errors="replace")
        file_callee_ret: dict[int, str] = {}
        for exp_rt, hex_va in CALLEE_RE.findall(txt):
            cva = int(hex_va, 16)
            sc.referenced_callees.add(cva)
            file_callee_ret[cva] = exp_rt
        for m_ex in _EXT_DECL_RE.finditer(txt):
            e_rt, e_va, e_args = m_ex.group(1), int(m_ex.group(2), 16), m_ex.group(3).strip()
            e_na = len([a for a in e_args.split(",") if a.strip()]) if (e_args and e_args != "void") else 0
            sc.bridge_decl_sigs.setdefault(e_va, (e_rt, e_na))
        lines = txt.splitlines()
        nlines = len(lines)
        best_spans: list[tuple[int, int, dict[str, int]]] = []
        idx = 0
        while idx < nlines:
            ln = lines[idx]
            m_d = _DEF_LINE_RE.match(ln)
            if not (m_d and _is_real_definition(lines, idx)):
                idx += 1
                continue
            ret_type, sym, hex_va = m_d.group(1), m_d.group(2), m_d.group(3)
            hdr_end = idx
            while hdr_end + 1 < nlines and "{" not in lines[hdr_end]:
                hdr_end += 1
            hdr_join = " ".join(lines[idx : hdr_end + 1])
            p0 = hdr_join.find("(")
            p1 = hdr_join.find(")", p0 + 1) if p0 != -1 else -1
            arg_slice = hdr_join[p0 + 1 : p1].strip() if (p0 != -1 and p1 > p0) else ""
            n_args = len([a for a in arg_slice.split(",") if a.strip()]) if (arg_slice and arg_slice != "void") else 0
            cur_va = int(hex_va, 16)

            if ln.rstrip().endswith("}"):
                fn_end = idx
            else:
                fn_end = hdr_end
                while fn_end + 1 < nlines and not lines[fn_end].startswith("}"):
                    fn_end += 1

            if cur_va not in seen_def_vas:
                seen_def_vas.add(cur_va)
                sc.defined.append((cur_va, ret_type, sym, n_args))
                lbl_map: dict[str, int] = {}
                for k in range(idx + 1, fn_end + 1):
                    lm = _LBL_LINE_RE.match(lines[k])
                    if lm:
                        lbl_map[lm.group(1)] = k
                best_spans.append((idx, fn_end, lbl_map))
                for k in range(idx + 1, fn_end + 1):
                    fln = lines[k]
                    if "switch (" in fln and "- svm::va(0)" in fln:
                        sc.switch_count_by_va[cur_va] = sc.switch_count_by_va.get(cur_va, 0) + 1
                    if "return reinterpret_cast<" in fln:
                        mmt = _MUSTTAIL_RE.match(fln)
                        if mmt:
                            t_ret = mmt.group(2).strip()
                            t_args = [a for a in mmt.group(3).split(",") if a.strip()]
                            tgt_e = mmt.group(4)
                            if (
                                t_ret == ret_type
                                and len(t_args) == n_args
                                and "__svm_va_" not in tgt_e
                                and "stk[" not in fln
                                and "&stk" not in fln
                            ):
                                has_good_indir_tail.add(cur_va)
                            else:
                                has_bad_indir_tail.add(cur_va)
                        else:
                            has_bad_indir_tail.add(cur_va)
                    for m_c in _CALL_VA_RE.finditer(fln):
                        cva = int(m_c.group(1), 16)
                        exp_rt = file_callee_ret.get(cva)
                        if not exp_rt:
                            continue
                        fst = fln.strip()
                        if fst.startswith("return ") or fst.startswith("if ("):
                            sc.expected_ret_types.setdefault(cva, set()).add(exp_rt)
                        elif exp_rt == "svm::Ret128":
                            rdx_used = _reg_read_after_cfg(
                                lines, fn_end, k, lbl_map, "rdx", check_return=True, max_steps=400,
                            )
                            rax_used = _reg_read_after_cfg(
                                lines, fn_end, k, lbl_map, "rax", check_return=True, max_steps=400,
                            )
                            if rdx_used:
                                sc.expected_ret_types.setdefault(cva, set()).add("svm::Ret128")
                            elif rax_used:
                                sc.expected_ret_types.setdefault(cva, set()).add("uint64_t")
                            else:
                                sc.expected_ret_types.setdefault(cva, set()).add("void")
                        elif exp_rt == "uint64_t":
                            rax_used = _reg_read_after_cfg(
                                lines, fn_end, k, lbl_map, "rax", check_return=True, max_steps=400,
                            )
                            sc.expected_ret_types.setdefault(cva, set()).add("uint64_t" if rax_used else "void")
                        else:
                            sc.expected_ret_types.setdefault(cva, set()).add(exp_rt)
                    if "__svm_va_" in fln or "reinterpret_cast<" in fln or f" {cur_va:08x}(" in fln or f"svm_va_{cur_va:08x}(" in fln:
                        for m_rsp in _FWD_RSP_RE.finditer(fln):
                            off_rsp = int(m_rsp.group(1))
                            if off_rsp > sc.max_fwd_rsp_by_va.get(cur_va, 32):
                                sc.max_fwd_rsp_by_va[cur_va] = off_rsp
            idx = fn_end + 1
        shard_texts.append((lines, best_spans))

    sc.musttail_safe_vas = has_good_indir_tail - has_bad_indir_tail
    sc.indir_tail_vas = has_good_indir_tail | has_bad_indir_tail

    # Return-type ABI clobbers, by intra-procedural CFG liveness
    ret128_callees = {cva for cva, rts in sc.expected_ret_types.items() if "svm::Ret128" in rts or "svm::RetXmm2" in rts}
    xmm_callees = {cva for cva, rts in sc.expected_ret_types.items() if "__m128" in rts}
    clobber_callers = sc.clobber_callers
    for lines, best_spans in shard_texts:
        for fn_start, fn_end, lbl_map in best_spans:
            m_d = _DEF_LINE_RE.match(lines[fn_start])
            if not m_d:
                continue
            cur_va = int(m_d.group(3), 16)
            for idx in range(fn_start + 1, fn_end + 1):
                ln = lines[idx]
                if "svm::atomic_" in ln:
                    sc.atomic_vas.add(cur_va)
                if cur_va in clobber_callers:
                    continue
                is_indir = "reinterpret_cast<" in ln
                if ("__svm_va_" in ln or is_indir) and "rdx = 0ULL;" in ln:
                    m_c = _CALL_VA_RE.search(ln)
                    if is_indir or (m_c and int(m_c.group(1), 16) in ret128_callees):
                        if _reg_read_after_cfg(lines, fn_end, idx, lbl_map, "rdx", check_return=False, max_steps=100):
                            clobber_callers.add(cur_va)
                            continue
                if ("__svm_va_" in ln or is_indir) and "rax =" in ln and "ymm[0] = svm::Ymm{};" in ln:
                    m_c = _CALL_VA_RE.search(ln)
                    if is_indir or (m_c and int(m_c.group(1), 16) in xmm_callees):
                        if _reg_read_after_cfg(lines, fn_end, idx, lbl_map, "ymm0", check_return=False, max_steps=100):
                            clobber_callers.add(cur_va)
                            continue
                if ("__svm_va_" in ln or is_indir) and "rax = 0ULL;" in ln:
                    if _reg_read_after_cfg(lines, fn_end, idx, lbl_map, "rax", check_return=False, max_steps=100):
                        clobber_callers.add(cur_va)
                        continue
                if "for (int _zi = 1; _zi < 16; ++_zi) ymm[_zi] = svm::Ymm{};" in ln:
                    if _reg_read_after_cfg(lines, fn_end, idx, lbl_map, "ymm1", check_return=False, max_steps=41):
                        clobber_callers.add(cur_va)
    return sc


@dataclass
class PicSet:
    """Canonical bodies of byte-identical PIC functions and the VAs that alias them."""
    bodies: dict[str, str] = field(default_factory=dict)
    ret: dict[str, str] = field(default_factory=dict)  # body -> its return type
    aliases: list[tuple[int, str]] = field(default_factory=list)
    musttail_safe: set[str] = field(default_factory=set)
    atomic: set[str] = field(default_factory=set)


def collect_pic(pic_dups: list[Path]) -> PicSet:
    """Canonical PIC stubs and aliases, by brace matching (ELF `__attribute__((alias))` is not used on COFF)."""
    ps = PicSet()
    for pp in pic_dups:
        ptxt = pp.read_text("utf-8", errors="replace")
        for m in PIC_START_RE.finditer(ptxt):
            p_rt, psym = m.group(1), m.group(2)
            if psym not in ps.bodies:
                start = m.start()
                brace_pos = ptxt.find("{", m.end())
                if brace_pos != -1:
                    depth = 0
                    end_pos = brace_pos
                    for pos in range(brace_pos, len(ptxt)):
                        ch = ptxt[pos]
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                end_pos = pos + 1
                                break
                    body = ptxt[start:end_pos]
                    if "SVM_SYSV_ABI" not in body.split("{", 1)[0]:
                        body = body.replace(f'extern "C" {p_rt} ', f'extern "C" SVM_SYSV_ABI {p_rt} ', 1)
                    if "svm::atomic_" in body:
                        ps.atomic.add(psym)
                    p_hdr_line = body.split("{", 1)[0]
                    hp0, hp1 = p_hdr_line.find("("), p_hdr_line.rfind(")")
                    h_slice = p_hdr_line[hp0 + 1 : hp1].strip() if (hp0 != -1 and hp1 > hp0) else ""
                    h_na = len([a for a in h_slice.split(",") if a.strip()]) if (h_slice and h_slice != "void") else 0
                    p_lines = body.splitlines()
                    mt_ok = False
                    mt_bad = False
                    new_p_lines: list[str] = []
                    for pln in p_lines:
                        if "return reinterpret_cast<" in pln:
                            mmt = _MUSTTAIL_RE.match(pln)
                            if mmt:
                                t_ret = mmt.group(2).strip()
                                t_args = [a for a in mmt.group(3).split(",") if a.strip()]
                                tgt_e = mmt.group(4)
                                if t_ret == p_rt and len(t_args) == h_na and "__svm_va_" not in tgt_e and "stk[" not in pln and "&stk" not in pln:
                                    mt_ok = True
                                    if "SVM_MUSTTAIL" not in pln:
                                        pln = f"{mmt.group(1)}SVM_MUSTTAIL {pln.lstrip()}"
                                else:
                                    mt_bad = True
                            else:
                                mt_bad = True
                        new_p_lines.append(pln)
                    if mt_ok and not mt_bad:
                        ps.musttail_safe.add(psym)
                        body = "\n".join(new_p_lines)
                    ps.bodies[psym] = body
                    ps.ret[psym] = p_rt
        for hex_va, target_sym in PIC_ALIAS_RE.findall(ptxt):
            ps.aliases.append((int(hex_va, 16), target_sym))
    return ps


@dataclass
class Dispatch:
    """The dispatch table and what the gates decided."""
    table_entries: list[tuple[int, int, int, str]] = field(default_factory=list)  # (va, size, flags, symbol)
    def_sig_by_va: dict[int, tuple[str, str, int]] = field(default_factory=dict)  # va -> (symbol, ret, n_args)
    complete_risks: dict[int, list[str]] = field(default_factory=dict)  # --complete: gates admitted anyway
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def sym_by_va(self) -> dict[int, str]:
        return {va: sym for va, _sz, _fl, sym in self.table_entries}


def _n_params(header: str) -> int:
    p0, p1 = header.find("("), header.rfind(")")
    s = header[p0 + 1 : p1].strip() if (p0 != -1 and p1 > p0) else ""
    return len([a for a in s.split(",") if a.strip()]) if (s and s != "void") else 0


def stage_dispatch(ctx: BuildContext, sc: ShardScan, ps: PicSet, excluded_vas: set[int]) -> Dispatch:
    """Per-function patch-safety and ABI gates. A hybrid build drops what fails one; --complete admits every
    lifted function (standalone never patches original .text) and records each gate as an ABI risk."""
    args = ctx.args
    runtime_hook_vas = ctx.runtime_hook_vas
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    func_sizes = dict(conn.execute("SELECT va, size FROM functions").fetchall())
    conn.close()
    orig_img = _T.elf_path().read_bytes()  # original image bytes (read-only input)
    e_phoff = struct.unpack_from("<Q", orig_img, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", orig_img, 54)
    phdrs = [struct.unpack_from("<IIQQQQQQ", orig_img, e_phoff + i * e_phentsize) for i in range(e_phnum)]
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True

    abi_ret_by_va: dict[int, str] = {}
    abi_sigs_path = _T.get_target().abi_signatures
    if abi_sigs_path is not None and abi_sigs_path.exists():
        try:
            abi_doc = json.loads(abi_sigs_path.read_text(encoding="utf-8"))
            for k, v in abi_doc.get("sigs", {}).items():
                rk = v.get("r", "i64")
                if rk != "i64":
                    abi_ret_by_va[int(k, 16)] = rk
        except Exception as exc:
            print(f"[win-dll] WARN: could not load {abi_sigs_path}: {exc}", flush=True)

    def abi_ret_compatible(va: int, ret_type: str) -> bool:
        return _abi_check.index_compatible(abi_ret_by_va.get(va, "i64"), ret_type)

    caller_ret_compatible = _abi_check.caller_compatible
    d = Dispatch()
    cnt = dict.fromkeys(("abi_mismatch_filtered", "small_direct", "atomic_lock_kept", "switch_only_kept",
                         "indirect_tail_kept"), 0)
    seen_vas: set[int] = set()
    complete_risks = d.complete_risks

    def gate(va: int, reason: str) -> bool:
        """True = reject (hybrid). In --complete, record the risk and admit."""
        if args.complete:
            complete_risks.setdefault(va, []).append(reason)
            return False
        return True

    def admissible(va: int, ret_type: str) -> tuple[int, int] | None:
        """(size, file offset) of a function the ABI gates admit, else None."""
        seen_vas.add(va)
        if va in excluded_vas or (va in runtime_hook_vas and not args.complete):
            return None
        if va in sc.clobber_callers and gate(va, "clobber_caller"):
            return None
        if not abi_ret_compatible(va, ret_type):
            cnt["abi_mismatch_filtered"] += 1
            if gate(va, f"abi_ret:{abi_ret_by_va.get(va)}!={ret_type}"):
                return None
        exp_set = sc.expected_ret_types.get(va)
        if not caller_ret_compatible(ret_type, exp_set) and gate(va, f"caller_ret:{sorted(exp_set or [])}!={ret_type}"):
            return None
        sz = func_sizes.get(va, 0)
        off = va_to_file_offset(phdrs, va)
        if sz < 1 or off is None or off + sz > len(orig_img):
            return None
        return sz, off

    def admit(va: int, sz: int, patch_ok: bool, sym: str, ret_type: str, n_args: int,
              is_atom: bool, sw_cnt: int, is_mt: bool) -> None:
        if not (patch_ok or args.complete):
            return
        flags = 0 if (sz >= 5 and patch_ok and va not in complete_risks) else 1
        cnt["small_direct"] += bool(flags)
        cnt["atomic_lock_kept"] += is_atom
        cnt["switch_only_kept"] += sw_cnt > 0
        cnt["indirect_tail_kept"] += is_mt
        d.table_entries.append((va, sz, flags, sym))
        d.def_sig_by_va[va] = (sym, ret_type, n_args)

    for va, ret_type, sym, n_args in sc.defined:
        if va in seen_vas:
            continue
        loc = admissible(va, ret_type)
        if loc is None:
            continue
        sz, off = loc
        is_atom = va in sc.atomic_vas
        is_mt = va in sc.musttail_safe_vas
        sw_cnt = 0 if va in sc.indir_tail_vas else sc.switch_count_by_va.get(va, 0)
        patch_ok = check_patch_safe(
            md, orig_img[off : off + sz], va, sz, ret_type,
            allow_atomic_lock=is_atom, switch_jmp_count=sw_cnt,
            allow_musttail_indirect=is_mt,
            n_stk=max(4, n_args - 14), max_fwd_rsp_off=sc.max_fwd_rsp_by_va.get(va, 32),
        )
        admit(va, sz, patch_ok, sym, ret_type, n_args, is_atom, sw_cnt, is_mt)

    for va, psym in ps.aliases:
        if va in seen_vas or psym not in ps.bodies:
            continue
        p_rt = ps.ret.get(psym, "uint64_t")
        loc = admissible(va, p_rt)
        if loc is None:
            continue
        sz, off = loc
        is_atom = psym in ps.atomic
        is_mt = psym in ps.musttail_safe
        p_na = _n_params(ps.bodies[psym].split("{", 1)[0])
        patch_ok = check_patch_safe(
            md, orig_img[off : off + sz], va, sz, p_rt,
            allow_atomic_lock=is_atom,
            allow_musttail_indirect=is_mt,
            n_stk=max(4, p_na - 14),
        )
        admit(va, sz, patch_ok, psym, p_rt, p_na, is_atom, 0, is_mt)

    d.table_entries.sort(key=lambda t: t[0])
    d.counts = cnt
    if args.strict_abi and args.complete and complete_risks:
        risk_path = write_risk_ledger(complete_risks)
        kinds = risk_kinds(complete_risks)
        raise SystemExit(f"--strict-abi: {len(complete_risks)} functions in the ABI risk ledger ({kinds}); see {risk_path}")
    return d


def risk_kinds(complete_risks: dict[int, list[str]]) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for rs in complete_risks.values():
        for r in rs:
            k = r.split(":", 1)[0]
            kinds[k] = kinds.get(k, 0) + 1
    return kinds


def write_risk_ledger(complete_risks: dict[int, list[str]]) -> Path:
    risk_path = _T.reports_dir() / "complete_abi_risks.json"
    risk_path.parent.mkdir(parents=True, exist_ok=True)
    risk_path.write_text(json.dumps(
        {f"0x{va:08x}": rs for va, rs in sorted(complete_risks.items())}, indent=0) + "\n", encoding="utf-8")
    return risk_path


@dataclass
class Supersede:
    vas: frozenset[int]  # bodies an admitted override (or, in --complete, complete_overrides/) replaces
    def_nstk: dict[int, int]  # --complete: stack arity of each definition, for widening older call sites
    codeptr_vas: frozenset[int]  # --complete: function addresses rewritten to native pointers


def stage_supersede(ctx: BuildContext, col: Collected, d: Dispatch) -> Supersede:
    """Admitted override bodies (and, in --complete, complete_overrides/) replace same-VA bodies elsewhere: the
    stale copies are stripped during de-obfuscation, or into <build>/decomp_stripped/ without it. In --complete,
    callers lifted before their callee's stack arity was known get widened call sites."""
    args = ctx.args
    superseded_vas: frozenset[int] = col.override_adm.vas
    if args.complete:
        superseded_vas |= frozenset().union(*(
            shard_defined_vas(sp.read_text("utf-8", errors="replace")) for sp in col.shards
            if sp.parent.name == COMPLETE_OVERRIDE_DIR
        ))
    if superseded_vas:
        print(f"[win-dll] overrides: {len(superseded_vas)} bodies supersede earlier copies "
              f"({len(col.override_adm.unproven)} admitted without evidence)", flush=True)
    def_nstk: dict[int, int] = (
        {va: n - 14 for va, (_s, _r, n) in d.def_sig_by_va.items() if n - 14 > 4} if args.complete else {}
    )
    codeptr_vas: frozenset[int] = frozenset(d.sym_by_va) if args.complete else frozenset()
    return Supersede(superseded_vas, def_nstk, codeptr_vas)


@dataclass
class TextStats:
    """What the text passes over the corpus add up: call sites widened, code pointers used."""
    arity_widened: int = 0
    arity_skipped: int = 0
    codeptr_used: set[int] = field(default_factory=set)


def stage_pic(ctx: BuildContext, ps: PicSet, sup: Supersede, ts: TextStats) -> tuple[Path, str]:
    """The COFF-compatible canonical PIC file."""
    pic_text = "\n".join(sorted(ps.bodies.values())) + "\n"
    if sup.def_nstk:
        pic_text, _pw, _ps = reconcile_call_arity(pic_text, sup.def_nstk)
        ts.arity_widened += _pw
        ts.arity_skipped += _ps
    if sup.codeptr_vas:
        pic_text, pic_fp = rewrite_code_ptrs(pic_text, sup.codeptr_vas)
        ts.codeptr_used |= pic_fp
    pic_cpp = ctx.out_dir / "decomp_pic_canon.cpp"
    write_if_changed(pic_cpp, pic_text)
    return pic_cpp, pic_text


_CORPUS_STATS = (
    "functions_processed", "dead_flags_removed", "unused_locals_pruned", "fallthrough_gotos_removed",
    "dead_labels_removed", "structured_ifs", "structured_if_else", "structured_loops", "fused_conditions",
    "stack_frames_elided", "musttail_annotated", "folded_identities", "direct_callees_fused", "lines_before",
    "lines_after",
)


@dataclass
class DeobfResult:
    compile_shards: list[Path]
    bridge_callees: set[int]
    corpus_agg: dict[str, Any] | None = None  # None when this build did not de-obfuscate
    t_start: float = 0.0

    @property
    def fused_callees(self) -> int:
        return self.corpus_agg["direct_callees_fused"] if self.corpus_agg else 0


def stage_deobfuscate(ctx: BuildContext, col: Collected, sc: ShardScan, d: Dispatch, sup: Supersede,
                      pic_text: str, ts: TextStats) -> DeobfResult:
    """Equivalence-checked de-obfuscation into <build>/decomp_deobf/ (fuses direct C++ callees too). Without it,
    earlier de-obfuscated shards are reused when all exist, else the raw shards (minus superseded bodies) build."""
    args = ctx.args
    shards = col.shards
    runtime_hook_vas = ctx.runtime_hook_vas
    superseded_vas = sup.vas
    res = DeobfResult(shards, set(sc.referenced_callees))
    if ctx.deobf_run:
        res.t_start = time.time()
        DEOBF_DIR.mkdir(parents=True, exist_ok=True)
        # Direct callee map for the workers (no runtime hooks, no mismatched signatures)
        write_if_changed(DIRECT_CALLEE_MAP_PATH, json.dumps(
            {str(k): list(v) for k, v in d.def_sig_by_va.items() if k not in runtime_hook_vas}))
        # Parameter summaries for direct callees only: a runtime hook may replace a body with code that reads more.
        from sysvmatch.deobfuscate import callee_summaries, typed_summaries

        summaries_path = ctx.out_dir / "callee_summaries.json"

        def built_text(sp: Path) -> str:  # as the workers see it: an override supersedes the stale definition
            txt = sp.read_text("utf-8", errors="replace")
            if superseded_vas and sp.parent.name not in (COMPLETE_OVERRIDE_DIR, OVERRIDES_DIR):
                txt = strip_superseded_defs(txt, frozenset(superseded_vas))[0]
            return txt

        texts = [built_text(sp) for sp in shards]
        summ = typed_summaries(texts, callee_summaries(texts, only=[k for k in d.def_sig_by_va if k not in runtime_hook_vas]))
        write_if_changed(summaries_path, json.dumps(
            {f"0x{k:x}": dict(sorted(v.items())) for k, v in sorted(summ.items())}) + "\n")
        deobf_paths = [DEOBF_DIR / sp.parent.name / sp.name for sp in shards]
        tasks = [(str(sp), str(dp), args.rebuild) for sp, dp in zip(shards, deobf_paths)]
        corpus_agg: dict[str, Any] = {"shards_processed": len(shards), **dict.fromkeys(_CORPUS_STATS, 0)}
        res.bridge_callees = {int(hva, 16) for _rt, hva in CALLEE_RE.findall(pic_text)}
        verdict_cache_path = ctx.out_dir / "deobf_verdicts.json"
        verdict_cache = json.loads(verdict_cache_path.read_text("utf-8")) if verdict_cache_path.exists() else {}
        all_verdicts: list[dict] = []
        with ProcessPoolExecutor(
            max_workers=min(12, os.cpu_count() or 8), initializer=_init_deobf_worker,
            initargs=(str(DIRECT_CALLEE_MAP_PATH), sorted(sup.codeptr_vas) or None, sorted(superseded_vas) or None,
                      sup.def_nstk or None, args.deobf_verify, str(verdict_cache_path), str(summaries_path)),
        ) as dex:
            for st, rem_callees, used_fp, verdicts, cache_updates in dex.map(_deobfuscate_shard_task, tasks, chunksize=8):
                all_verdicts += verdicts
                verdict_cache.update(cache_updates)
                ts.arity_widened += st.get("arity_widened", 0)
                ts.arity_skipped += st.get("arity_skipped", 0)
                res.bridge_callees.update(rem_callees)
                ts.codeptr_used.update(used_fp)
                for k in _CORPUS_STATS:
                    corpus_agg[k] += st[k]
        res.compile_shards = deobf_paths
        if args.deobf_verify != "none":
            write_if_changed(verdict_cache_path, json.dumps(verdict_cache, indent=0, sort_keys=True) + "\n")
            n_by = {s: sum(1 for v in all_verdicts if v["status"] == s) for s in ("pass", "fail", "unproven")}
            quarantined: dict[str, int] = {}
            for v in all_verdicts:
                if v["status"] == "pass":
                    for q in v["quarantined"]:
                        quarantined[q] = quarantined.get(q, 0) + 1
            corpus_agg["deobf_verify"] = args.deobf_verify
            corpus_agg["deobf_pass"], corpus_agg["deobf_fail"], corpus_agg["deobf_unproven"] = (
                n_by["pass"], n_by["fail"], n_by["unproven"])
            corpus_agg["deobf_quarantined"] = quarantined
            corpus_agg["deobf_not_shipped"] = [v for v in all_verdicts if v["status"] != "pass"][:500]
        else:
            corpus_agg["deobf_verify"] = "none"
            corpus_agg["deobf_pass"] = corpus_agg["deobf_fail"] = 0
            corpus_agg["deobf_unproven"] = corpus_agg["functions_processed"]
        res.corpus_agg = corpus_agg
    elif args.deobfuscate and DEOBF_DIR.exists():
        deobf_paths = [DEOBF_DIR / sp.parent.name / sp.name for sp in shards]
        if all(dp.exists() for dp in deobf_paths):
            res.bridge_callees = {int(hva, 16) for _rt, hva in CALLEE_RE.findall(pic_text)}
            for dp in deobf_paths:
                txt = dp.read_text("utf-8", errors="replace")
                res.bridge_callees.update(int(hva, 16) for _rt, hva in CALLEE_RE.findall(txt))
                if sup.codeptr_vas:  # written by an earlier build: find the native pointers they use
                    ts.codeptr_used.update(va for va in (int(h, 16) for h in _CODEPTR_USE_RE.findall(txt))
                                           if va in sup.codeptr_vas)
            res.compile_shards = deobf_paths
    if res.compile_shards is shards and args.complete:
        res.compile_shards = text_pass_into(shards, sup, ts, ctx.out_dir / "decomp_text")
    elif superseded_vas and res.compile_shards is shards:
        res.compile_shards = strip_superseded_into(shards, superseded_vas, ctx.out_dir / "decomp_stripped")
    return res


_CODEPTR_USE_RE = re.compile(r"(?<![A-Za-z0-9_])svm_fp_([0-9a-fA-F]{8})\b")


def text_pass_into(shards: list[Path], sup: Supersede, ts: TextStats, out_dir: Path) -> list[Path]:
    """--complete without de-obfuscation: the same text passes the de-obfuscation workers apply (superseded
    bodies dropped, call sites widened, function addresses made native pointers), into `out_dir`."""
    out: list[Path] = []
    superseded = frozenset(sup.vas) or None
    for sp in shards:
        txt, n_w, n_s = prepare_shard_text(sp.read_text("utf-8", errors="replace"), sp, superseded,
                                           sup.def_nstk or None)
        if sup.codeptr_vas:
            txt, used = rewrite_code_ptrs(txt, sup.codeptr_vas)
            ts.codeptr_used |= used
        ts.arity_widened += n_w
        ts.arity_skipped += n_s
        dst = out_dir / sp.parent.name / sp.name
        write_if_changed(dst, txt)
        out.append(dst)
    return out


def bridge_text(callees: Iterable[int], sym_by_va: dict[int, str], def_sig_by_va: dict[int, tuple[str, str, int]],
                decl_sigs: dict[int, tuple[str, int]], plt_map: dict[int, int], n_plt: int,
                runtime_hook_vas: frozenset[int], portable: bool, arch: str, complete: bool
                ) -> tuple[str, dict[str, int], list[int]]:
    """The `__svm_va_X` bridge of each called VA: a direct jump to the corpus body, a runtime-hook slot, a PLT slot,
    or the original image (--complete: a trap that names the missing function). x86-64 assembly, or pure C++20
    SVM_MUSTTAIL thunks when `portable`. Returns the text, the count of each kind and the VAs left unresolved."""
    bridge_lines = ["    .text"]
    pbridge_decls: list[str] = [
        '#include "svm_runtime.hpp"',
        "",
        f"extern \"C\" void* g_svm_plt_dispatch[{n_plt}];",
        f"extern \"C\" void* g_svm_hook_dispatch[{len(_NATIVE_HOOK_RVAS)}];",
        "",
    ]
    pbridge_fwd_seen: set[str] = set()
    pbridge_defs: list[str] = []
    cnt = dict.fromkeys(("direct", "plt_direct", "hook_direct", "orig"), 0)
    missing_guest_vas: list[int] = []
    for cva in sorted(callees):
        name = f"__svm_va_{cva:08x}"
        direct_sym = sym_by_va.get(cva)
        if portable:
            if direct_sym is not None and cva in def_sig_by_va:
                _, br_rt, br_na = def_sig_by_va[cva]
            else:
                br_rt, br_na = decl_sigs.get(cva, ("uint64_t", 18))
            br_nstk = max(4, br_na - 14)
            param_names = ["a0", "a1", "a2", "a3", "a4", "a5"] + [f"s{si}" for si in range(br_nstk)] + [f"x{xi}" for xi in range(8)]
            param_types = ["uint64_t"] * (6 + br_nstk) + ["__m128"] * 8
            sig_params = ", ".join(f"{pt} {pn}" for pt, pn in zip(param_types, param_names))
            fn_ptr_t = f"{br_rt} (SVM_SYSV_ABI *)({', '.join(param_types)})"
            call_args = ", ".join(param_names)
            head = f'extern "C" SVM_SYSV_ABI {br_rt} {name}({sig_params}) {{'
            if direct_sym is not None and cva not in runtime_hook_vas:
                cnt["direct"] += 1
                if direct_sym not in pbridge_fwd_seen:
                    pbridge_fwd_seen.add(direct_sym)
                    pbridge_decls.append(f'extern "C" SVM_SYSV_ABI {br_rt} {direct_sym}({", ".join(param_types)});')
                pbridge_defs.extend([head, f"    SVM_MUSTTAIL return {direct_sym}({call_args});", "}"])
            elif cva in _NATIVE_HOOK_IDX:
                cnt["hook_direct"] += 1
                pbridge_defs.extend([head, f"    SVM_MUSTTAIL return reinterpret_cast<{fn_ptr_t}>"
                                     f"(g_svm_hook_dispatch[{_NATIVE_HOOK_IDX[cva]}])({call_args});", "}"])
            elif cva in plt_map:
                cnt["plt_direct"] += 1
                pbridge_defs.extend([head, f"    SVM_MUSTTAIL return reinterpret_cast<{fn_ptr_t}>"
                                     f"(g_svm_plt_dispatch[{plt_map[cva]}])({call_args});", "}"])
            else:
                cnt["orig"] += 1
                missing_guest_vas.append(cva)
                if arch == "arm64" or complete:  # no original .text to jump into
                    void_all = " ".join(f"(void){pn};" for pn in param_names)
                    pbridge_defs.extend([head, f"    {void_all}",
                                         f"    svm_lift_fault(4u, 0x{cva:08x}ULL, 0);  // SVM_FAULT_MISSING_FN", "}"])
                else:
                    pbridge_defs.extend([head, f"    SVM_MUSTTAIL return reinterpret_cast<{fn_ptr_t}>"
                                         f"(0x{IMAGE_BASE + cva:x}ULL)({call_args});", "}"])
            continue
        bridge_lines.extend([f"    .globl {name}", f"{name}:"])
        if direct_sym is not None and cva not in runtime_hook_vas:
            cnt["direct"] += 1
            bridge_lines.append(f"    jmp {direct_sym}")
        elif cva in _NATIVE_HOOK_IDX:
            cnt["hook_direct"] += 1
            bridge_lines.append(f"    jmp *g_svm_hook_dispatch+{_NATIVE_HOOK_IDX[cva] * 8}(%rip)")
        elif cva in plt_map:
            cnt["plt_direct"] += 1
            bridge_lines.append(f"    jmp *g_svm_plt_dispatch+{plt_map[cva] * 8}(%rip)")
        else:
            cnt["orig"] += 1
            missing_guest_vas.append(cva)
            if complete:
                # No original .text in standalone: report which guest function has no C++20 body, then abort.
                bridge_lines.extend([f"    movl $0x{cva:x}, %edi", "    jmp svm_missing_guest_fn"])
            else:
                bridge_lines.extend([f"    movabs $0x{IMAGE_BASE + cva:x}, %r11", "    jmp *%r11"])
    if portable:
        return "\n".join(pbridge_decls + [""] + pbridge_defs) + "\n", cnt, missing_guest_vas
    return "\n".join(bridge_lines) + "\n", cnt, missing_guest_vas


@dataclass
class Bridges:
    path: Path  # decomp_bridge.S, or decomp_bridge_portable.cpp
    counts: dict[str, int]
    missing_guest_vas: list[int]
    n_plt: int


def stage_bridges(ctx: BuildContext, sc: ShardScan, d: Dispatch, de: DeobfResult) -> Bridges:
    plt_map = load_plt_map()
    n_plt = max(1, (max(plt_map.values()) + 1) if plt_map else 1)
    text, cnt, missing = bridge_text(de.bridge_callees, d.sym_by_va, d.def_sig_by_va, sc.bridge_decl_sigs, plt_map,
                                     n_plt, ctx.runtime_hook_vas, ctx.portable_bridges, ctx.args.arch,
                                     ctx.args.complete)
    path = ctx.out_dir / ("decomp_bridge_portable.cpp" if ctx.portable_bridges else "decomp_bridge.S")
    write_if_changed(path, text)
    return Bridges(path, cnt, missing, n_plt)


def dispatch_manifest(ctx: BuildContext, col: Collected, d: Dispatch, de: DeobfResult, br: Bridges,
                      binary_sha256: str) -> _dispatch.DispatchManifest:
    """What stands in for each original function: the dispatch table's lifted or override bodies, and in a
    standalone build a trap for each called function the build has no body for. A hybrid build runs those in
    the original image, so they are not listed."""
    rewrites = {b.va: b.group for b in col.override_adm.admitted if b.kind == "rewrite"}
    entries = {va: _dispatch.DispatchEntry(va, sym, "rewritten" if va in rewrites else "lifted", rewrites.get(va, ""))
               for va, _sz, _fl, sym in d.table_entries}
    if ctx.args.complete:
        for va in br.missing_guest_vas:
            entries.setdefault(va, _dispatch.DispatchEntry(va, "", "trap"))
    return _dispatch.DispatchManifest(tuple(entries.values()), binary_sha256=binary_sha256, arch=ctx.args.arch,
                                      deobfuscated=de.corpus_agg is not None)


def stage_report(ctx: BuildContext, col: Collected, d: Dispatch, sup: Supersede, de: DeobfResult, br: Bridges,
                 ts: TextStats, overrides_report: dict) -> None:
    """The corpus report (CORPUS_DEOBF_REPORT) of a de-obfuscating build; --strict-deobf stops here."""
    args = ctx.args
    corpus_agg = de.corpus_agg
    assert corpus_agg is not None
    lb = max(1, corpus_agg["lines_before"])
    corpus_agg["line_reduction_pct"] = round(100.0 * (corpus_agg["lines_before"] - corpus_agg["lines_after"]) / lb, 2)
    corpus_agg["switch_only_kept"] = d.counts["switch_only_kept"]
    corpus_agg["indirect_tail_kept"] = d.counts["indirect_tail_kept"]
    corpus_agg["remaining_direct_bridges"] = br.counts["direct"]
    corpus_agg["plt_direct_bridges"] = br.counts["plt_direct"]
    corpus_agg["hook_direct_bridges"] = br.counts["hook_direct"]
    corpus_agg["orig_image_bridges"] = br.counts["orig"]
    corpus_agg["dispatch_entries"] = len(d.table_entries)
    corpus_agg["overrides"] = overrides_report
    if args.complete:
        corpus_agg["complete_mode"] = True
        corpus_agg["complete_overrides"] = len(sup.vas)
        corpus_agg["arity_widened_call_sites"] = ts.arity_widened
        corpus_agg["arity_skipped_call_sites"] = ts.arity_skipped
        corpus_agg["code_ptrs_rewritten"] = len(ts.codeptr_used)
        corpus_agg["missing_guest_fns"] = [f"0x{v:08x}" for v in br.missing_guest_vas]
        corpus_agg["abi_risk_counts"] = risk_kinds(d.complete_risks)
        write_risk_ledger(d.complete_risks)

    corpus_agg["elapsed_sec"] = round(time.time() - de.t_start, 2)
    CORPUS_DEOBF_REPORT.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_DEOBF_REPORT.write_text(json.dumps(corpus_agg, indent=2) + "\n", encoding="utf-8")
    print(f"[win-dll] De-obfuscation evidence ({corpus_agg['deobf_verify']}): {corpus_agg['deobf_pass']:,} pass, "
          f"{corpus_agg['deobf_fail']:,} fail, {corpus_agg['deobf_unproven']:,} unproven (raw bodies built)", flush=True)
    if args.strict_deobf and (corpus_agg["deobf_fail"] or corpus_agg["deobf_unproven"]):
        raise SystemExit(f"--strict-deobf: {corpus_agg['deobf_fail']} failed and {corpus_agg['deobf_unproven']} "
                         f"unproven de-obfuscated bodies (see {CORPUS_DEOBF_REPORT})")
    print(
        f"[win-dll] De-obfuscated {len(col.shards)} shards ({corpus_agg['functions_processed']:,} funcs) in "
        f"{corpus_agg['elapsed_sec']:.1f}s: dead_flags={corpus_agg['dead_flags_removed']:,}, "
        f"unused_locals={corpus_agg['unused_locals_pruned']:,}, struct_ifs={corpus_agg['structured_ifs']:,}, "
        f"if_else={corpus_agg['structured_if_else']:,}, loops={corpus_agg['structured_loops']:,}, "
        f"fused_conds={corpus_agg['fused_conditions']:,}, stk_elided={corpus_agg['stack_frames_elided']:,}, "
        f"musttail={corpus_agg['musttail_annotated']:,}, fused_calls={corpus_agg['direct_callees_fused']:,}, "
        f"lines_reduced={corpus_agg['line_reduction_pct']:.2f}% "
        f"({corpus_agg['lines_before']:,} -> {corpus_agg['lines_after']:,})",
        flush=True,
    )


def exports_text(table_entries: list[tuple[int, int, int, str]], n_plt: int, dllexport: bool, complete: bool,
                 coverage: bool, codeptr_used: Iterable[int]) -> str:
    """The single-dispatch C API (which avoids the PE32+ limit of 65,535 exports): the function table,
    svm_lookup_func, the PLT and hook slots and their initializers; --complete adds native code pointers and
    the default body of each dispatch hook."""
    exp_attr = "__declspec(dllexport) " if dllexport else ""
    table_sym_by_va = {va: sym for va, _sz, _fl, sym in table_entries}
    unique_syms = sorted(set(table_sym_by_va.values()))
    lines = [
        "#include <algorithm>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <cstdlib>",
        "#include <cstring>",
        "",
        "#define SVM_FAULT_IMPLEMENTATION",
        '#include "svm_fault.hpp"',
        *(["#define SVM_COVERAGE_IMPLEMENTATION", '#include "svm_coverage.hpp"'] if coverage else []),
        "",
        'extern "C" uint32_t g_svm_win_teb_tls_offset = 0;',
        f'extern "C" uint64_t g_svm_win_image_base = 0x{IMAGE_BASE:x}ULL;',
        f'extern "C" [[gnu::used]] void* g_svm_plt_dispatch[{n_plt}] = {{}};',
        f'extern "C" [[gnu::used]] void* g_svm_hook_dispatch[{len(_NATIVE_HOOK_RVAS)}] = {{}};',
        "",
        f"static constexpr std::uint64_t kNativeHookRvas[{len(_NATIVE_HOOK_RVAS)}] = {{" +
        ", ".join(f"0x{va:08x}ULL" for va in _NATIVE_HOOK_RVAS) + "};",
        "",
        "struct SvmFuncTableEntry {",
        "    std::uint64_t va;",
        "    std::uint32_t size;",
        "    std::uint32_t flags;",
        "    void* fn_ptr;",
        "};",
        "",
        'extern "C" {',
        *(f"void {s}();" for s in unique_syms),
        "}",
        "",
        "static const SvmFuncTableEntry kFuncTable[] = {",
        *(f"    {{0x{va:08x}ULL, {sz}u, {fl}u, reinterpret_cast<void*>(&{sym})}}," for va, sz, fl, sym in table_entries),
        "};",
        "",
    ]
    if complete:
        hook_defaults = ", ".join(
            f"reinterpret_cast<void*>(&{table_sym_by_va[hva]})" if hva in table_sym_by_va else "nullptr"
            for hva in _NATIVE_HOOK_RVAS
        )
        lines.extend([
            "// Native function pointers for `lea reg, [rip+func]` sites (see rewrite_code_ptrs).",
            *(f'extern "C" void* const {codeptr_symbol(va)} = reinterpret_cast<void*>(&{table_sym_by_va[va]});'
              for va in sorted(codeptr_used)),
            "",
            "// Standalone default for each dispatch hook = its lifted C++20 body (overrides replace it).",
            f"static void* const kNativeHookDefaults[{len(_NATIVE_HOOK_RVAS)}] = {{{hook_defaults}}};",
            "",
            "#if defined(__x86_64__) || defined(_M_X64)",
            "#define SVM_MISSING_FN_ABI __attribute__((sysv_abi))  // entered from the asm bridges with rva in edi",
            "#else",
            "#define SVM_MISSING_FN_ABI",
            "#endif",
            'extern "C" void* g_svm_missing_guest_handler = nullptr;',
            'extern "C" [[noreturn]] SVM_MISSING_FN_ABI void svm_missing_guest_fn(std::uint64_t rva) {',
            "    using Handler = void (*)(std::uint64_t);",
            "    if (g_svm_missing_guest_handler) reinterpret_cast<Handler>(g_svm_missing_guest_handler)(rva);",
            "    svm_lift_fault(4u, rva, 0);  // SVM_FAULT_MISSING_FN",
            "}",
            "",
        ])
    hook_init = (
        "        g_svm_hook_dispatch[i] = kNativeHookDefaults[i] ? kNativeHookDefaults[i]"
        " : reinterpret_cast<void*>(image_base + kNativeHookRvas[i]);"
        if complete else
        "        g_svm_hook_dispatch[i] = reinterpret_cast<void*>(image_base + kNativeHookRvas[i]);"
    )
    lines.extend([
        f'extern "C" {exp_attr}void svm_decomp_init(std::uint64_t image_base, std::uint32_t teb_tls_offset) {{',
        "    g_svm_win_image_base = image_base;",
        "    g_svm_win_teb_tls_offset = teb_tls_offset;",
        f"    for (std::size_t i = 0; i < {len(_NATIVE_HOOK_RVAS)}u; ++i) {{",
        hook_init,
        "    }",
        "}",
        "",
        f'extern "C" {exp_attr}void svm_decomp_init_plt(const void* const* table, std::size_t count) {{',
        "    if (!table) return;",
        f"    const std::size_t n = (count < {n_plt}u) ? count : {n_plt}u;",
        "    std::memcpy(g_svm_plt_dispatch, table, n * sizeof(void*));",
        "}",
        "",
        f'extern "C" {exp_attr}void svm_decomp_init_hooks(const void* const* table, std::size_t count) {{',
        "    if (!table) return;",
        f"    const std::size_t n = (count < {len(_NATIVE_HOOK_RVAS)}u) ? count : {len(_NATIVE_HOOK_RVAS)}u;",
        "    for (std::size_t i = 0; i < n; ++i) {",
        "        if (table[i]) g_svm_hook_dispatch[i] = const_cast<void*>(table[i]);",
        "    }",
        "}",
        "",
        f'extern "C" {exp_attr}const SvmFuncTableEntry* svm_get_func_table(std::size_t* count) {{',
        "    if (count) *count = sizeof(kFuncTable) / sizeof(kFuncTable[0]);",
        "    return kFuncTable;",
        "}",
        "",
        f'extern "C" {exp_attr}void* svm_lookup_func(std::uint64_t rva) {{',
        "    constexpr std::size_t n = sizeof(kFuncTable) / sizeof(kFuncTable[0]);",
        "    const auto* end = kFuncTable + n;",
        "    const auto* it = std::lower_bound(kFuncTable, end, rva,",
        "        [](const SvmFuncTableEntry& e, std::uint64_t v) { return e.va < v; });",
        "    if (it != end && it->va == rva) return it->fn_ptr;",
        "    return nullptr;",
        "}",
    ])
    if coverage:
        lines.extend([
            "",
            f'extern "C" {exp_attr}bool svm_coverage_dump(const char* path) {{',
            "    return svm::coverage::write_guest_vas(path, kFuncTable, sizeof(kFuncTable) / sizeof(kFuncTable[0]));",
            "}",
            "namespace {",
            "struct CoverageAtExit {",
            "    CoverageAtExit() {",
            "        std::atexit([] {",
            '            const char* out = std::getenv("SVM_COVERAGE_OUT");',
            '            svm_coverage_dump(out && *out ? out : "svm_live_coverage.txt");',
            "        });",
            "    }",
            "} g_coverage_at_exit;",
            "}  // namespace",
        ])
    return "\n".join(lines) + "\n"


@dataclass
class Exports:
    dll: Path  # decomp_dll_exports.cpp
    static: Path | None  # decomp_static_exports.cpp (--static-lib)


def stage_exports(ctx: BuildContext, d: Dispatch, br: Bridges, ts: TextStats) -> Exports:
    args = ctx.args

    def emit(path: Path, dllexport: bool) -> Path:
        write_if_changed(path, exports_text(d.table_entries, br.n_plt, dllexport, args.complete, args.coverage,
                                            ts.codeptr_used))
        return path

    dll = emit(ctx.out_dir / "decomp_dll_exports.cpp", dllexport=(args.arch == "x86_64"))
    static = emit(ctx.out_dir / "decomp_static_exports.cpp", dllexport=False) if args.static_lib else None
    return Exports(dll, static)


def select_shards(shards: list[Path], limit: int) -> list[Path]:
    """--shard-limit: a prioritized, diverse slice for fast cross-architecture smoke builds (up to half the slots
    go to shards that use rare runtime features, the rest are spread evenly over the corpus)."""
    if limit <= 0 or len(shards) <= limit:
        return shards
    prio: list[Path] = []
    prio_set: set[Path] = set()
    needles = ("atomic_cmpxchg16b", "udiv128", "sdiv128", "_mm256_", "_mm_cvtph_ps", "returns_twice", "fs_rd",
               "cpuid", "rdtsc", "SVM_MUSTTAIL")
    for sp in shards:
        txt = sp.read_text("utf-8", errors="replace")
        if any(nd in txt for nd in needles) and len(prio) < (limit // 2):
            prio.append(sp)
            prio_set.add(sp)
    rem_slots = limit - len(prio)
    rest = [sp for sp in shards if sp not in prio_set]
    step = max(1, len(rest) // max(1, rem_slots))
    prio.extend(rest[i] for i in range(0, len(rest), step))
    return prio[:limit]


@dataclass
class Objects:
    shard_objs: list[Path]
    pic: Path
    exports: Path
    static_exports: Path
    bridge: Path
    rsp: Path
    n_shards: int
    units: int = 0
    compiled: int = 0  # units actually rebuilt (the rest were up to date)

    @property
    def dll_objs(self) -> list[Path]:
        return self.shard_objs + [self.pic, self.exports, self.bridge]


def compile_key(src: Path, flags: Iterable[str], pch_digest: str) -> str:
    """Content key of one object: the source text, the compiler flags and the PCH it includes."""
    h = hashlib.sha256(src.read_bytes())
    h.update("\0".join(flags).encode())
    h.update(pch_digest.encode())
    return h.hexdigest()


def stage_compile(ctx: BuildContext, de: DeobfResult, pic_cpp: Path, br: Bridges, ex: Exports) -> Objects:
    """Compiles each shard and generated unit. An object is rebuilt only when its content key (source, flags,
    PCH; written next to it as <obj>.key) changed, so a rerun on the same inputs compiles nothing."""
    args = ctx.args
    selected = select_shards(de.compile_shards, args.shard_limit)
    obj_dir = ctx.obj_dir
    jobs: list[tuple[Path, Path, bool]] = []
    shard_objs: list[Path] = []
    for idx, sp in enumerate(selected):
        obj = obj_dir / f"shard_{idx:04d}_{sp.parent.name}_{sp.stem}.obj"
        shard_objs.append(obj)
        jobs.append((sp, obj, True))
    o = Objects(shard_objs, obj_dir / "decomp_pic_canon.obj", obj_dir / "decomp_dll_exports.obj",
                obj_dir / "decomp_static_exports.obj",
                obj_dir / ("decomp_bridge_portable.obj" if ctx.portable_bridges else "decomp_bridge.obj"),
                ctx.out_dir / "decomp_objs.rsp", len(selected))
    jobs.append((pic_cpp, o.pic, True))
    jobs.append((ex.dll, o.exports, False))
    if ctx.portable_bridges:
        jobs.append((br.path, o.bridge, True))
    if ex.static is not None:
        jobs.append((ex.static, o.static_exports, False))

    o.units = len(jobs) + (not ctx.portable_bridges)
    pch_digest = hashlib.sha256(ctx.pch.read_bytes()).hexdigest() if ctx.pch.exists() else ""
    gen_flags = NO_COVERAGE_CFLAGS if args.coverage else ()

    def build(src: Path, obj: Path, use_pch: bool) -> bool:
        extra = () if use_pch else gen_flags
        key = compile_key(src, [*_CFLAGS, *extra, f"pch={use_pch}"], pch_digest if use_pch else "")
        key_path = obj.with_name(obj.name + ".key")
        if not args.rebuild and obj.exists() and key_path.exists() and key_path.read_text() == key:
            return False
        compile_one(src, obj, True, use_pch, ctx.pch, extra)
        key_path.write_text(key)
        return True

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(build, src, obj, use_pch) for src, obj, use_pch in jobs]
        done = 0
        for fut in as_completed(futs):
            o.compiled += fut.result()
            done += 1
            if done % 250 == 0 or done == len(jobs):
                print(f"[{args.arch}] compiled {done}/{len(jobs)} units ({time.time() - ctx.t0:.1f}s)", flush=True)

    if not ctx.portable_bridges:
        key = compile_key(br.path, [LLVM_CLANGXX, "-c"], "")
        key_path = o.bridge.with_name(o.bridge.name + ".key")
        if args.rebuild or not o.bridge.exists() or not key_path.exists() or key_path.read_text() != key:
            subprocess.run([LLVM_CLANGXX, "-c", _rel(br.path), "-o", _rel(o.bridge)], check=True, cwd=str(_root()))
            key_path.write_text(key)
            o.compiled += 1
    write_if_changed(o.rsp, "\n".join(_rel(p) for p in o.dll_objs) + "\n")
    return o


def stage_link(ctx: BuildContext, o: Objects, summary: str, small_direct: int) -> list[Path]:
    """lld-link DLL (hybrid builds) and the static fusion archive (--static-lib). Returns what it wrote."""
    args = ctx.args
    out: list[Path] = []
    dll_path = ctx.out_dir / "svm_decomp_core.dll"
    if args.complete and not args.static_lib:
        raise SystemExit("--complete builds the statically fused standalone exe: pass --static-lib")
    thinlto_linker_flags = [
        "-flto=thin",
        "-Xlinker",
        f"/lldltocache:{_rel(ctx.out_dir / 'thinlto_cache')}",
        "-Xlinker",
        f"/opt:lldltojobs={args.jobs}",
    ] if (args.thinlto and args.arch == "x86_64") else []
    link_cmd = [LLVM_CLANGXX, "-shared", "-fuse-ld=lld-link", *thinlto_linker_flags, f"@{_rel(o.rsp)}", "-o",
                _rel(dll_path)]
    if not args.complete:  # the standalone corpus is linked statically into the host executable only
        res = subprocess.run(link_cmd, capture_output=True, text=True, cwd=str(_root()))
        if res.returncode != 0:
            raise RuntimeError(f"Failed linking {dll_path}:\n{res.stderr or res.stdout}")
        if res.stderr and "duplicate symbol" in res.stderr.lower():
            raise RuntimeError(f"Unexpected duplicate symbol warning while linking {dll_path}:\n{res.stderr}")
        out.append(dll_path)

    print(f"Built {dll_path} in {time.time() - ctx.t0:.1f}s: {summary} (small_direct_only={small_direct}, "
          "5 PE exports).")
    if args.static_lib:
        def _win_path(p: Path) -> str:
            s = str(p.resolve())
            if s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
                return f"{s[5].upper()}:{s[6:]}"
            return _rel(p)

        static_objs = o.shard_objs + [o.pic, o.static_exports, o.bridge]
        static_rsp = BUILD_DIR / "decomp_static_objs.rsp"
        write_if_changed(static_rsp, "\n".join(f'"{_win_path(p)}"' for p in static_objs) + "\n")
        out.append(static_rsp)
        static_lib = BUILD_DIR / "svm_decomp_core_static.lib"
        import shutil

        llvm_lib = shutil.which(LLVM_LIB) or (LLVM_LIB if Path(LLVM_LIB).exists() else None)
        if llvm_lib:
            lib_res = subprocess.run(
                [str(llvm_lib), f"/OUT:{_rel(static_lib)}", f"@{_rel(static_rsp)}"],
                capture_output=True, text=True, cwd=str(_root()),
            )
            if lib_res.returncode != 0:
                print(f"[win-dll] WARN llvm-lib failed (static RSP still valid): {lib_res.stderr or lib_res.stdout}", flush=True)
            else:
                print(f"Built static fusion RSP {static_rsp} and {static_lib}", flush=True)
                out.append(static_lib)
        else:
            print(f"Built static fusion RSP {static_rsp}", flush=True)
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fuse the shard corpus into svm_decomp_core.dll / a static library")
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 8))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--static-lib", action="store_true", help="Also emit static-fused exports, rsp, and .lib")
    ap.add_argument("--opt-level", default="O3", choices=["O2", "O3"])
    ap.add_argument("--march", default="x86-64-v3")
    ap.add_argument("--arch", default="x86_64", choices=["x86_64", "arm64"])
    ap.add_argument("--portable-bridges", action="store_true", help="Emit pure C++20 tail-call bridges instead of x86 ASM")
    ap.add_argument("--compile-only", action="store_true", help="Compile objects and stop before linking DLL/.lib")
    ap.add_argument("--shard-limit", type=int, default=0, help="If >0, compile only a prioritized/representative subset of N shards")
    ap.add_argument("--thinlto", action="store_true", help="Enable -flto=thin across shards")
    ap.add_argument("--deobfuscate", dest="deobfuscate", action="store_true", help="Run deobfuscate_shard_cpp into <build>/decomp_deobf/")
    ap.add_argument("--no-deobfuscate", dest="deobfuscate", action="store_false", help="Compile raw shards without de-obfuscation")
    ap.add_argument("--deobf-verify", default="obj", choices=["obj", "diff", "none"],
                    help="evidence each de-obfuscated function needs to ship (sysvmatch.deobf_gate); 'none' ships "
                         "every de-obfuscated body unchecked and reports them all as unproven")
    ap.add_argument("--strict-abi", action="store_true",
                    help="--complete: fail when the ABI risk ledger (reports/complete_abi_risks.json) is not empty")
    ap.add_argument("--strict-deobf", action="store_true",
                    help="fail when any function's de-obfuscation failed its check or is unproven")
    ap.set_defaults(deobfuscate=True)
    ap.add_argument("--exclude-file", default="")
    ap.add_argument(
        "--allow-unproven-groups", action="store_true",
        help="Hybrid builds: admit rewrite groups from shards/overrides/ whose members lack parity evidence "
             "(development only; the build report marks them unverified).",
    )
    ap.add_argument(
        "--coverage", action="store_true",
        help="Instrument every lifted function with one coverage flag; the corpus writes the guest VAs that ran "
             "to $SVM_COVERAGE_OUT (default svm_live_coverage.txt) at exit. Merge runs with sysvmatch.coverage.",
    )
    ap.add_argument(
        "--complete", action="store_true",
        help="Standalone corpus into <work_dir>/build_complete/: include shards/complete_unverified* "
             "(lifted_unverified tier), admit every lifted function into the dispatch table (no .text patch "
             "gating), rewrite function-address constants to native pointers, and trap+report any guest call "
             "left without a C++ body instead of jumping into the (unmapped) original .text.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _init_paths(args.complete)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    # ARM64 builds write their own objects; a standalone one reuses the x86-64 build's de-obfuscated shards
    # when they exist (the passes and their checks run on the x86-64 build host).
    out_dir = (_root() / ("build_complete_arm64" if args.complete else "build_arm64")) if args.arch == "arm64" else BUILD_DIR
    ctx = BuildContext(
        args=args, out_dir=out_dir, obj_dir=out_dir / "decomp_objs", pch=out_dir / f"svm_runtime_{args.arch}.hpp.pch",
        # Extra runtime_hook_vas patch original .text, which a standalone build never maps: keep only dispatch hooks.
        runtime_hook_vas=frozenset(_NATIVE_HOOK_RVAS) if args.complete else _RUNTIME_HOOK_VAS,
        portable_bridges=bool(args.portable_bridges or args.arch == "arm64"),
        log=StageLog(out_dir / "build_manifest.json", _root()),
    )
    log = ctx.log

    global _CFLAGS
    _CFLAGS = build_cflags(args.opt_level, args.march, args.thinlto, arch=args.arch, coverage=args.coverage)

    excluded_vas: set[int] = set()
    if args.exclude_file:
        for raw_ln in Path(args.exclude_file).read_text("utf-8").splitlines():
            s = raw_ln.strip()
            if s and not s.startswith("#"):
                excluded_vas.add(int(s, 16))

    with log.stage("collect") as rec:
        col = stage_collect(ctx, excluded_vas)
        rec["counts"] = {"shards": len(col.shards), "pic_files": len(col.pic_dups),
                         "overrides_admitted": len(col.override_adm.files), "excluded_vas": len(col.excluded_vas)}

    ctx.obj_dir.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        for stale_obj in ctx.obj_dir.glob("*.obj"):
            stale_obj.unlink(missing_ok=True)
        if args.deobfuscate and args.arch == "x86_64" and DEOBF_DIR.exists():
            for stale_cpp in DEOBF_DIR.rglob("shard_*.cpp"):
                stale_cpp.unlink(missing_ok=True)
    ensure_win_pch(args.rebuild, pch_path=ctx.pch)

    with log.stage("scan") as rec:
        sc = scan_shards(col.shards)
        ps = collect_pic(col.pic_dups)
        rec["counts"] = {"defined": len(sc.defined), "pic_bodies": len(ps.bodies), "pic_aliases": len(ps.aliases),
                         "clobber_callers": len(sc.clobber_callers)}

    with log.stage("dispatch") as rec:
        d = stage_dispatch(ctx, sc, ps, col.excluded_vas)
        rec["counts"] = {"entries": len(d.table_entries), "abi_risks": len(d.complete_risks), **d.counts}

    with log.stage("supersede") as rec:
        sup = stage_supersede(ctx, col, d)
        rec["counts"] = {"superseded": len(sup.vas), "arity_defs": len(sup.def_nstk)}

    ts = TextStats()
    with log.stage("pic") as rec:
        pic_cpp, pic_text = stage_pic(ctx, ps, sup, ts)
        log.wrote(rec, pic_cpp)

    with log.stage("deobfuscate") as rec:
        de = stage_deobfuscate(ctx, col, sc, d, sup, pic_text, ts)
        rec["counts"] = {"ran": de.corpus_agg is not None, "compile_shards": len(de.compile_shards),
                         "bridge_callees": len(de.bridge_callees)}
        if de.corpus_agg is not None:
            rec["counts"].update({k: de.corpus_agg[k] for k in ("deobf_pass", "deobf_fail", "deobf_unproven")})
        log.wrote(rec, *de.compile_shards)

    overrides_report = col.override_adm.report()
    _T.reports_dir().mkdir(parents=True, exist_ok=True)
    (_T.reports_dir() / "overrides.json").write_text(json.dumps(overrides_report, indent=1) + "\n", encoding="utf-8")

    with log.stage("bridges") as rec:
        br = stage_bridges(ctx, sc, d, de)
        rec["counts"] = dict(br.counts)
        log.wrote(rec, br.path)
        dm = dispatch_manifest(ctx, col, d, de, br, sha256_file(_T.elf_path()))
        _dispatch.write_dispatch(ctx.out_dir / "dispatch.json", dm)
        rec["counts"]["dispatch_traps"] = sum(e.body == "trap" for e in dm.entries)
        log.wrote(rec, ctx.out_dir / "dispatch.json")
    print(
        f"[win-dll] ABI-filtered={d.counts['abi_mismatch_filtered']}, small_direct_only={d.counts['small_direct']}, "
        f"atomic_lock={d.counts['atomic_lock_kept']}, switch_only_kept={d.counts['switch_only_kept']}, "
        f"indirect_tail_kept={d.counts['indirect_tail_kept']}, direct_calls_fused={de.fused_callees:,}, "
        f"bridges: direct_intra_dll={br.counts['direct']}, plt_direct={br.counts['plt_direct']}, "
        f"hook_direct={br.counts['hook_direct']}, orig={br.counts['orig']}",
        flush=True,
    )

    if de.corpus_agg is not None:
        with log.stage("report") as rec:
            stage_report(ctx, col, d, sup, de, br, ts, overrides_report)
            rec["counts"] = {"arity_widened": ts.arity_widened, "code_ptrs": len(ts.codeptr_used)}

    with log.stage("exports") as rec:
        ex = stage_exports(ctx, d, br, ts)
        log.wrote(rec, ex.dll, *([ex.static] if ex.static else []))

    with log.stage("compile") as rec:
        o = stage_compile(ctx, de, pic_cpp, br, ex)
        rec["counts"] = {"units": o.units, "rebuilt": o.compiled}
        log.wrote(rec, o.rsp)

    summary = (f"{len(ps.bodies)} PIC stubs, {len(de.bridge_callees)} bridges, "
               f"{len(d.table_entries)} dispatch table entries")
    if args.compile_only or args.shard_limit > 0:
        print(f"Compiled ({args.arch}, portable_bridges={ctx.portable_bridges}) in {time.time() - ctx.t0:.1f}s: "
              f"{o.n_shards} shards, {summary}.", flush=True)
        return

    with log.stage("link") as rec:
        log.wrote(rec, *stage_link(ctx, o, f"{len(col.shards)} shards, {summary}", d.counts["small_direct"]))


if __name__ == "__main__":
    main()
