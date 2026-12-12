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
import json
import os
import re
import sqlite3
import struct
import subprocess
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RBP, X86_REG_RSP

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
        flags.extend([
            "--target=aarch64-pc-windows-msvc",
        ])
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


def _deobfuscate_shard_task(task: tuple[str, str, bool]) -> tuple[dict[str, int], list[int], list[int], list[dict], dict]:
    src_s, dst_s, rebuild = task
    src_p = Path(src_s)
    dst_p = Path(dst_s)
    assert _DEOBF_SYMS is not None
    sym_map, struct_layouts = _DEOBF_SYMS
    raw_txt = src_p.read_text("utf-8", errors="replace")
    if _DEOBF_SUPERSEDED_VAS and src_p.parent.name not in (COMPLETE_OVERRIDE_DIR, OVERRIDES_DIR):
        raw_txt, _n_dropped = strip_superseded_defs(raw_txt, _DEOBF_SUPERSEDED_VAS)
    n_widened = n_wskip = 0
    if _DEOBF_DEF_NSTK:
        raw_txt, n_widened, n_wskip = reconcile_call_arity(raw_txt, _DEOBF_DEF_NSTK)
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


def main() -> None:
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
    args = ap.parse_args()
    if args.complete and args.arch != "x86_64":
        raise SystemExit("--complete currently targets x86_64")
    _init_paths(args.complete)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    # Extra runtime_hook_vas patch original .text, which a standalone build never maps: keep only dispatch hooks.
    runtime_hook_vas = frozenset(_NATIVE_HOOK_RVAS) if args.complete else _RUNTIME_HOOK_VAS
    use_portable_bridges = bool(args.portable_bridges or args.arch == "arm64")
    out_build_dir = (_root() / "build_arm64") if args.arch == "arm64" else BUILD_DIR
    out_obj_dir = out_build_dir / "decomp_objs"
    out_pch_path = out_build_dir / f"svm_runtime_{args.arch}.hpp.pch"

    global _CFLAGS
    _CFLAGS = build_cflags(args.opt_level, args.march, args.thinlto, arch=args.arch, coverage=args.coverage)

    excluded_vas: set[int] = set()
    if args.exclude_file:
        for raw_ln in Path(args.exclude_file).read_text("utf-8").splitlines():
            s = raw_ln.strip()
            if s and not s.startswith("#"):
                excluded_vas.add(int(s, 16))

    t0 = time.time()
    shards, pic_dups = collect_shards(include_complete=args.complete)
    # Manifest-listed override bodies (re-lifts, rewrites) go first, so their definition wins; the bodies they
    # replace are stripped from the other shards below.
    override_adm = _overrides.admit_from_disk(shards_root(), _T.db_path(), complete=args.complete,
                                              allow_unproven_groups=args.allow_unproven_groups)
    # SVM_REWRITE lines are written out as explicit adapter definitions for the line-based passes below.
    protos = _overrides.manifest_protos(override_adm.admitted)
    expanded_dir = out_build_dir / "overrides_expanded" / OVERRIDES_DIR  # keeps the dir name the passes skip
    override_files: list[Path] = []
    for i, fp in enumerate(override_adm.files):
        txt = fp.read_text("utf-8", errors="replace")
        exp = _overrides.expand_rewrites(txt, protos)
        if exp != txt:
            expanded_dir.mkdir(parents=True, exist_ok=True)
            fp = expanded_dir / f"{i:03d}_{fp.name}"
            fp.write_text(exp, encoding="utf-8")
        override_files.append(fp)
    shards = override_files + shards
    for ob, why in override_adm.rejected:
        print(f"[win-dll] override 0x{ob.va:08x} ({ob.file.name}) not admitted: {why}", flush=True)
    # Absorbed functions of admitted rewrite groups leave the corpus; nothing outside the group may reach them.
    from sysvmatch.indexer import relative_relocs

    _overrides.enforce_closed_groups(override_adm, shards + pic_dups, relative_relocs(_T.get_target()))
    excluded_vas |= override_adm.absorbed
    if not shards:
        raise RuntimeError("No verified C++20 shards found")

    out_obj_dir.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        for stale_obj in out_obj_dir.glob("*.obj"):
            stale_obj.unlink(missing_ok=True)
        if args.deobfuscate and args.arch == "x86_64" and DEOBF_DIR.exists():
            for stale_cpp in DEOBF_DIR.rglob("shard_*.cpp"):
                stale_cpp.unlink(missing_ok=True)
    ensure_win_pch(args.rebuild, pch_path=out_pch_path)

    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    func_sizes = dict(conn.execute("SELECT va, size FROM functions").fetchall())
    conn.close()

    orig_img = _T.elf_path().read_bytes()  # original image bytes (read-only input)
    e_phoff = struct.unpack_from("<Q", orig_img, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", orig_img, 54)
    phdrs = [struct.unpack_from("<IIQQQQQQ", orig_img, e_phoff + i * e_phentsize) for i in range(e_phnum)]
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True

    defined: list[tuple[int, str, str, int]] = []
    seen_def_vas: set[int] = set()
    referenced_callees: set[int] = set()
    expected_ret_types: dict[int, set[str]] = {}
    shard_texts: list[tuple[list[str], list[tuple[int, int, dict[str, int]]]]] = []
    switch_count_by_va: dict[int, int] = {}
    has_good_indir_tail: set[int] = set()
    has_bad_indir_tail: set[int] = set()
    max_fwd_rsp_by_va: dict[int, int] = {}

    def_line_re = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+(svm_va_([0-9a-fA-F]{8}))\s*\(')
    call_va_re = re.compile(r"__svm_va_([0-9a-fA-F]{8})\(")
    fwd_rsp_re = re.compile(r"svm::rd<uint64_t>\(rsp \+ (\d+)ULL\)")
    musttail_re = re.compile(r"^(\s*)return\s+reinterpret_cast<([^(]+)\(\s*(?:SVM_SYSV_ABI\s+)?\*\)\(([^)]*)\)>\((.+?)\)\(([^;]*)\);\s*$")

    bridge_decl_sigs: dict[int, tuple[str, int]] = {}
    ext_decl_re = re.compile(
        r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+__svm_va_([0-9a-fA-F]{8})\s*\(([^)]*)\)',
        re.MULTILINE,
    )
    for sp in shards:
        txt = sp.read_text("utf-8", errors="replace")
        file_callee_ret: dict[int, str] = {}
        for exp_rt, hex_va in CALLEE_RE.findall(txt):
            cva = int(hex_va, 16)
            referenced_callees.add(cva)
            file_callee_ret[cva] = exp_rt
        for m_ex in ext_decl_re.finditer(txt):
            e_rt, e_va, e_args = m_ex.group(1), int(m_ex.group(2), 16), m_ex.group(3).strip()
            e_na = len([a for a in e_args.split(",") if a.strip()]) if (e_args and e_args != "void") else 0
            bridge_decl_sigs.setdefault(e_va, (e_rt, e_na))
        lines = txt.splitlines()
        nlines = len(lines)
        best_spans: list[tuple[int, int, dict[str, int]]] = []
        idx = 0
        while idx < nlines:
            ln = lines[idx]
            m_d = def_line_re.match(ln)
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
                defined.append((cur_va, ret_type, sym, n_args))
                lbl_map: dict[str, int] = {}
                for k in range(idx + 1, fn_end + 1):
                    lm = _LBL_LINE_RE.match(lines[k])
                    if lm:
                        lbl_map[lm.group(1)] = k
                best_spans.append((idx, fn_end, lbl_map))
                for k in range(idx + 1, fn_end + 1):
                    fln = lines[k]
                    if "switch (" in fln and "- svm::va(0)" in fln:
                        switch_count_by_va[cur_va] = switch_count_by_va.get(cur_va, 0) + 1
                    if "return reinterpret_cast<" in fln:
                        mmt = musttail_re.match(fln)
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
                    for m_c in call_va_re.finditer(fln):
                        cva = int(m_c.group(1), 16)
                        exp_rt = file_callee_ret.get(cva)
                        if not exp_rt:
                            continue
                        fst = fln.strip()
                        if fst.startswith("return ") or fst.startswith("if ("):
                            expected_ret_types.setdefault(cva, set()).add(exp_rt)
                        elif exp_rt == "svm::Ret128":
                            rdx_used = _reg_read_after_cfg(
                                lines, fn_end, k, lbl_map, "rdx", check_return=True, max_steps=400,
                            )
                            rax_used = _reg_read_after_cfg(
                                lines, fn_end, k, lbl_map, "rax", check_return=True, max_steps=400,
                            )
                            if rdx_used:
                                expected_ret_types.setdefault(cva, set()).add("svm::Ret128")
                            elif rax_used:
                                expected_ret_types.setdefault(cva, set()).add("uint64_t")
                            else:
                                expected_ret_types.setdefault(cva, set()).add("void")
                        elif exp_rt == "uint64_t":
                            rax_used = _reg_read_after_cfg(
                                lines, fn_end, k, lbl_map, "rax", check_return=True, max_steps=400,
                            )
                            expected_ret_types.setdefault(cva, set()).add("uint64_t" if rax_used else "void")
                        else:
                            expected_ret_types.setdefault(cva, set()).add(exp_rt)
                    if "__svm_va_" in fln or "reinterpret_cast<" in fln or f" {cur_va:08x}(" in fln or f"svm_va_{cur_va:08x}(" in fln:
                        for m_rsp in fwd_rsp_re.finditer(fln):
                            off_rsp = int(m_rsp.group(1))
                            if off_rsp > max_fwd_rsp_by_va.get(cur_va, 32):
                                max_fwd_rsp_by_va[cur_va] = off_rsp
            idx = fn_end + 1
        shard_texts.append((lines, best_spans))

    musttail_safe_vas = has_good_indir_tail - has_bad_indir_tail
    indir_tail_vas = has_good_indir_tail | has_bad_indir_tail

    # Extract canonical PIC stubs & aliases via brace-matching (skip ELF __attribute__((alias)) on COFF)
    pic_bodies: dict[str, str] = {}
    pic_ret: dict[str, str] = {}  # PIC body -> its return type (any lifted kind)
    pic_aliases: list[tuple[int, str]] = []
    pic_musttail_safe: set[str] = set()
    pic_atomic: set[str] = set()
    for pp in pic_dups:
        ptxt = pp.read_text("utf-8", errors="replace")
        for m in PIC_START_RE.finditer(ptxt):
            p_rt, psym = m.group(1), m.group(2)
            if psym not in pic_bodies:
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
                        pic_atomic.add(psym)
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
                            mmt = musttail_re.match(pln)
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
                        pic_musttail_safe.add(psym)
                        body = "\n".join(new_p_lines)
                    pic_bodies[psym] = body
                    pic_ret[psym] = p_rt
        for hex_va, target_sym in PIC_ALIAS_RE.findall(ptxt):
            va = int(hex_va, 16)
            pic_aliases.append((va, target_sym))

    # Filter out return-type ABI clobbers cleanly via intra-procedural CFG liveness
    ret128_callees = {cva for cva, rts in expected_ret_types.items() if "svm::Ret128" in rts or "svm::RetXmm2" in rts}
    xmm_callees = {cva for cva, rts in expected_ret_types.items() if "__m128" in rts}
    clobber_callers: set[int] = set()
    atomic_vas: set[int] = set()

    for lines, best_spans in shard_texts:
        for fn_start, fn_end, lbl_map in best_spans:
            m_d = def_line_re.match(lines[fn_start])
            if not m_d:
                continue
            cur_va = int(m_d.group(3), 16)
            for idx in range(fn_start + 1, fn_end + 1):
                ln = lines[idx]
                if "svm::atomic_" in ln:
                    atomic_vas.add(cur_va)
                if cur_va in clobber_callers:
                    continue
                is_indir = "reinterpret_cast<" in ln
                if ("__svm_va_" in ln or is_indir) and "rdx = 0ULL;" in ln:
                    m_c = call_va_re.search(ln)
                    if is_indir or (m_c and int(m_c.group(1), 16) in ret128_callees):
                        if _reg_read_after_cfg(lines, fn_end, idx, lbl_map, "rdx", check_return=False, max_steps=100):
                            clobber_callers.add(cur_va)
                            continue
                if ("__svm_va_" in ln or is_indir) and "rax =" in ln and "ymm[0] = svm::Ymm{};" in ln:
                    m_c = call_va_re.search(ln)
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
    del shard_texts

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

    abi_mismatch_filtered = 0
    small_direct_count = 0
    atomic_lock_kept = 0
    switch_only_kept = 0
    indirect_tail_kept = 0
    seen_vas: set[int] = set()
    table_entries: list[tuple[int, int, int, str]] = []
    def_sig_by_va: dict[int, tuple[str, str, int]] = {}
    # --complete: every lifted function is admitted (standalone never patches original .text); each gate the
    # hybrid build would have applied is recorded as an ABI risk for the verification backlog instead.
    complete_risks: dict[int, list[str]] = {}

    def gate(va: int, reason: str) -> bool:
        """True = reject (hybrid). In --complete, record the risk and admit."""
        if args.complete:
            complete_risks.setdefault(va, []).append(reason)
            return False
        return True

    for va, ret_type, sym, n_args in defined:
        if va in seen_vas:
            continue
        seen_vas.add(va)
        if va in excluded_vas or (va in runtime_hook_vas and not args.complete):
            continue
        if va in clobber_callers and gate(va, "clobber_caller"):
            continue
        if not abi_ret_compatible(va, ret_type):
            abi_mismatch_filtered += 1
            if gate(va, f"abi_ret:{abi_ret_by_va.get(va)}!={ret_type}"):
                continue
        exp_set = expected_ret_types.get(va)
        if not caller_ret_compatible(ret_type, exp_set) and gate(va, f"caller_ret:{sorted(exp_set or [])}!={ret_type}"):
            continue
        sz = func_sizes.get(va, 0)
        off = va_to_file_offset(phdrs, va)
        if sz < 1 or off is None or off + sz > len(orig_img):
            continue
        is_atom = va in atomic_vas
        is_mt = va in musttail_safe_vas
        sw_cnt = 0 if va in indir_tail_vas else switch_count_by_va.get(va, 0)
        def_n_stk = max(4, n_args - 14)
        max_fwd_rsp = max_fwd_rsp_by_va.get(va, 32)
        patch_ok = check_patch_safe(
            md, orig_img[off : off + sz], va, sz, ret_type,
            allow_atomic_lock=is_atom, switch_jmp_count=sw_cnt,
            allow_musttail_indirect=is_mt,
            n_stk=def_n_stk, max_fwd_rsp_off=max_fwd_rsp,
        )
        if patch_ok or args.complete:
            flags = 0 if (sz >= 5 and patch_ok and va not in complete_risks) else 1
            if flags:
                small_direct_count += 1
            if is_atom:
                atomic_lock_kept += 1
            if sw_cnt > 0:
                switch_only_kept += 1
            if is_mt:
                indirect_tail_kept += 1
            table_entries.append((va, sz, flags, sym))
            def_sig_by_va[va] = (sym, ret_type, n_args)

    for va, psym in pic_aliases:
        if va in seen_vas or psym not in pic_bodies:
            continue
        seen_vas.add(va)
        if va in excluded_vas or (va in runtime_hook_vas and not args.complete):
            continue
        if va in clobber_callers and gate(va, "clobber_caller"):
            continue
        p_rt = pic_ret.get(psym, "uint64_t")
        if not abi_ret_compatible(va, p_rt):
            abi_mismatch_filtered += 1
            if gate(va, f"abi_ret:{abi_ret_by_va.get(va)}!={p_rt}"):
                continue
        exp_set = expected_ret_types.get(va)
        if not caller_ret_compatible(p_rt, exp_set) and gate(va, f"caller_ret:{sorted(exp_set or [])}!={p_rt}"):
            continue
        sz = func_sizes.get(va, 0)
        off = va_to_file_offset(phdrs, va)
        if sz < 1 or off is None or off + sz > len(orig_img):
            continue
        is_p_atom = psym in pic_atomic
        is_p_mt = psym in pic_musttail_safe
        p_hdr = pic_bodies[psym].split("{", 1)[0]
        p0, p1 = p_hdr.find("("), p_hdr.rfind(")")
        p_slice = p_hdr[p0 + 1 : p1].strip() if (p0 != -1 and p1 > p0) else ""
        p_na = len([a for a in p_slice.split(",") if a.strip()]) if (p_slice and p_slice != "void") else 0
        p_patch_ok = check_patch_safe(
            md, orig_img[off : off + sz], va, sz, p_rt,
            allow_atomic_lock=is_p_atom,
            allow_musttail_indirect=is_p_mt,
            n_stk=max(4, p_na - 14),
        )
        if p_patch_ok or args.complete:
            flags = 0 if (sz >= 5 and p_patch_ok and va not in complete_risks) else 1
            if flags:
                small_direct_count += 1
            if is_p_atom:
                atomic_lock_kept += 1
            if is_p_mt:
                indirect_tail_kept += 1
            table_entries.append((va, sz, flags, psym))
            def_sig_by_va[va] = (psym, p_rt, p_na)

    table_entries.sort(key=lambda t: t[0])
    table_sym_by_va: dict[int, str] = {va: sym for va, _sz, _fl, sym in table_entries}
    if args.strict_abi and args.complete and complete_risks:
        risk_path = _T.reports_dir() / "complete_abi_risks.json"
        risk_path.parent.mkdir(parents=True, exist_ok=True)
        risk_path.write_text(json.dumps(
            {f"0x{va:08x}": rs for va, rs in sorted(complete_risks.items())}, indent=0) + "\n", encoding="utf-8")
        kinds: dict[str, int] = {}
        for rs in complete_risks.values():
            for r in rs:
                kinds[r.split(":", 1)[0]] = kinds.get(r.split(":", 1)[0], 0) + 1
        raise SystemExit(f"--strict-abi: {len(complete_risks)} functions in the ABI risk ledger ({kinds}); see {risk_path}")

    codeptr_vas: frozenset[int] = frozenset(table_sym_by_va) if args.complete else frozenset()
    codeptr_used: set[int] = set()
    # Admitted override bodies (and, in --complete, complete_overrides/) replace same-VA bodies elsewhere: the
    # stale copies are stripped during de-obfuscation, or into <build>/decomp_stripped/ without it.
    superseded_vas: frozenset[int] = override_adm.vas
    if args.complete:
        superseded_vas |= frozenset().union(*(
            shard_defined_vas(sp.read_text("utf-8", errors="replace")) for sp in shards if sp.parent.name == COMPLETE_OVERRIDE_DIR
        ))
    if superseded_vas:
        print(f"[win-dll] overrides: {len(superseded_vas)} bodies supersede earlier copies "
              f"({len(override_adm.unproven)} admitted without evidence)", flush=True)
    # --complete: callers lifted before their callee's stack arity was known get widened call sites.
    def_nstk: dict[int, int] = (
        {va: n - 14 for va, (_s, _r, n) in def_sig_by_va.items() if n - 14 > 4} if args.complete else {}
    )
    arity_widened = arity_skipped = 0

    # 1. Generate COFF-compatible canonical PIC file
    pic_text = "\n".join(sorted(pic_bodies.values())) + "\n"
    if def_nstk:
        pic_text, _pw, _ps = reconcile_call_arity(pic_text, def_nstk)
        arity_widened += _pw
        arity_skipped += _ps
    if codeptr_vas:
        pic_text, pic_fp = rewrite_code_ptrs(pic_text, codeptr_vas)
        codeptr_used |= pic_fp
    pic_cpp = out_build_dir / "decomp_pic_canon.cpp"
    pic_cpp.write_text(pic_text, encoding="utf-8")

    # 2. Optional equivalence-verified de-obfuscation rollout into <build>/decomp_deobf/ (fuses direct C++ callees too)
    compile_shards = shards
    bridge_callees = set(referenced_callees)
    fused_callees_count = 0
    if args.deobfuscate and args.arch == "x86_64" and args.shard_limit <= 0:
        t_deob = time.time()
        DEOBF_DIR.mkdir(parents=True, exist_ok=True)
        # Write direct callee map once for workers (excluding _RUNTIME_HOOK_VAS and mismatched sigs)
        DIRECT_CALLEE_MAP_PATH.write_text(
            json.dumps({str(k): list(v) for k, v in def_sig_by_va.items() if k not in runtime_hook_vas}),
            encoding="utf-8",
        )
        # Parameter summaries for direct callees only: a runtime hook may replace a body with code that reads more.
        from sysvmatch.deobfuscate import callee_summaries, typed_summaries

        summaries_path = out_build_dir / "callee_summaries.json"
        def built_text(sp: Path) -> str:  # as the workers see it: an override supersedes the stale definition
            txt = sp.read_text("utf-8", errors="replace")
            if superseded_vas and sp.parent.name not in (COMPLETE_OVERRIDE_DIR, OVERRIDES_DIR):
                txt = strip_superseded_defs(txt, frozenset(superseded_vas))[0]
            return txt

        texts = [built_text(sp) for sp in shards]
        summ = typed_summaries(texts, callee_summaries(texts, only=[k for k in def_sig_by_va if k not in runtime_hook_vas]))
        summaries_path.write_text(json.dumps({f"0x{k:x}": dict(sorted(v.items())) for k, v in sorted(summ.items())})
                                  + "\n", encoding="utf-8")
        deobf_paths = [DEOBF_DIR / sp.parent.name / sp.name for sp in shards]
        tasks = [(str(sp), str(dp), args.rebuild) for sp, dp in zip(shards, deobf_paths)]
        corpus_agg = {
            "shards_processed": len(shards),
            "functions_processed": 0,
            "dead_flags_removed": 0,
            "unused_locals_pruned": 0,
            "fallthrough_gotos_removed": 0,
            "dead_labels_removed": 0,
            "structured_ifs": 0,
            "structured_if_else": 0,
            "structured_loops": 0,
            "fused_conditions": 0,
            "stack_frames_elided": 0,
            "musttail_annotated": 0,
            "folded_identities": 0,
            "direct_callees_fused": 0,
            "lines_before": 0,
            "lines_after": 0,
        }
        bridge_callees = {int(hva, 16) for _rt, hva in CALLEE_RE.findall(pic_text)}
        deobf_workers = min(12, os.cpu_count() or 8)
        verdict_cache_path = out_build_dir / "deobf_verdicts.json"
        verdict_cache = json.loads(verdict_cache_path.read_text("utf-8")) if verdict_cache_path.exists() else {}
        all_verdicts: list[dict] = []
        with ProcessPoolExecutor(
            max_workers=deobf_workers, initializer=_init_deobf_worker,
            initargs=(str(DIRECT_CALLEE_MAP_PATH), sorted(codeptr_vas) or None, sorted(superseded_vas) or None,
                      def_nstk or None, args.deobf_verify, str(verdict_cache_path), str(summaries_path)),
        ) as dex:
            for st, rem_callees, used_fp, verdicts, cache_updates in dex.map(_deobfuscate_shard_task, tasks, chunksize=8):
                all_verdicts += verdicts
                verdict_cache.update(cache_updates)
                arity_widened += st.get("arity_widened", 0)
                arity_skipped += st.get("arity_skipped", 0)
                bridge_callees.update(rem_callees)
                codeptr_used.update(used_fp)
                for k in (
                    "functions_processed",
                    "dead_flags_removed",
                    "unused_locals_pruned",
                    "fallthrough_gotos_removed",
                    "dead_labels_removed",
                    "structured_ifs",
                    "structured_if_else",
                    "structured_loops",
                    "fused_conditions",
                    "stack_frames_elided",
                    "musttail_annotated",
                    "folded_identities",
                    "direct_callees_fused",
                    "lines_before",
                    "lines_after",
                ):
                    corpus_agg[k] += st[k]
        fused_callees_count = corpus_agg["direct_callees_fused"]
        compile_shards = deobf_paths
        if args.deobf_verify != "none":
            verdict_cache_path.write_text(json.dumps(verdict_cache, indent=0, sort_keys=True) + "\n", encoding="utf-8")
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
    elif args.deobfuscate and DEOBF_DIR.exists():
        deobf_paths = [DEOBF_DIR / sp.parent.name / sp.name for sp in shards]
        if all(dp.exists() for dp in deobf_paths):
            bridge_callees = {int(hva, 16) for _rt, hva in CALLEE_RE.findall(pic_text)}
            for dp in deobf_paths:
                bridge_callees.update(int(hva, 16) for _rt, hva in CALLEE_RE.findall(dp.read_text("utf-8", errors="replace")))
            compile_shards = deobf_paths
    if superseded_vas and compile_shards is shards:
        compile_shards = strip_superseded_into(shards, superseded_vas, out_build_dir / "decomp_stripped")
    overrides_report = override_adm.report()
    (_T.reports_dir()).mkdir(parents=True, exist_ok=True)
    (_T.reports_dir() / "overrides.json").write_text(json.dumps(overrides_report, indent=1) + "\n", encoding="utf-8")

    # 3. Generate minimal bridge file (pure C++20 SVM_MUSTTAIL thunks under --portable-bridges/--arch arm64, else x86_64 ASM)
    plt_map = load_plt_map()
    n_plt = max(1, (max(plt_map.values()) + 1) if plt_map else 1)
    bridge_s = out_build_dir / "decomp_bridge.S"
    bridge_cpp = out_build_dir / "decomp_bridge_portable.cpp"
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
    direct_bridges = 0
    plt_direct_bridges = 0
    hook_direct_bridges = 0
    orig_bridges = 0
    missing_guest_vas: list[int] = []
    for cva in sorted(bridge_callees):
        name = f"__svm_va_{cva:08x}"
        direct_sym = table_sym_by_va.get(cva)
        if use_portable_bridges:
            if direct_sym is not None and cva in def_sig_by_va:
                _, br_rt, br_na = def_sig_by_va[cva]
            else:
                br_rt, br_na = bridge_decl_sigs.get(cva, ("uint64_t", 18))
            br_nstk = max(4, br_na - 14)
            param_names = ["a0", "a1", "a2", "a3", "a4", "a5"] + [f"s{si}" for si in range(br_nstk)] + [f"x{xi}" for xi in range(8)]
            param_types = ["uint64_t"] * (6 + br_nstk) + ["__m128"] * 8
            sig_params = ", ".join(f"{pt} {pn}" for pt, pn in zip(param_types, param_names))
            fn_ptr_t = f"{br_rt} (SVM_SYSV_ABI *)({', '.join(param_types)})"
            call_args = ", ".join(param_names)
            void_all = " ".join(f"(void){pn};" for pn in param_names)
            if direct_sym is not None and cva not in runtime_hook_vas:
                direct_bridges += 1
                if direct_sym not in pbridge_fwd_seen:
                    pbridge_fwd_seen.add(direct_sym)
                    pbridge_decls.append(f'extern "C" SVM_SYSV_ABI {br_rt} {direct_sym}({", ".join(param_types)});')
                pbridge_defs.extend([
                    f'extern "C" SVM_SYSV_ABI {br_rt} {name}({sig_params}) {{',
                    f"    SVM_MUSTTAIL return {direct_sym}({call_args});",
                    "}",
                ])
            elif cva in _NATIVE_HOOK_IDX:
                hook_direct_bridges += 1
                hidx = _NATIVE_HOOK_IDX[cva]
                pbridge_defs.extend([
                    f'extern "C" SVM_SYSV_ABI {br_rt} {name}({sig_params}) {{',
                    f"    SVM_MUSTTAIL return reinterpret_cast<{fn_ptr_t}>(g_svm_hook_dispatch[{hidx}])({call_args});",
                    "}",
                ])
            elif cva in plt_map:
                plt_direct_bridges += 1
                pidx = plt_map[cva]
                pbridge_defs.extend([
                    f'extern "C" SVM_SYSV_ABI {br_rt} {name}({sig_params}) {{',
                    f"    SVM_MUSTTAIL return reinterpret_cast<{fn_ptr_t}>(g_svm_plt_dispatch[{pidx}])({call_args});",
                    "}",
                ])
            else:
                orig_bridges += 1
                if args.arch == "arm64":
                    pbridge_defs.extend([
                        f'extern "C" SVM_SYSV_ABI {br_rt} {name}({sig_params}) {{',
                        f"    {void_all}",
                        f"    svm_lift_fault(4u, 0x{cva:08x}ULL, 0);  // SVM_FAULT_MISSING_FN",
                        "}",
                    ])
                else:
                    target = IMAGE_BASE + cva
                    pbridge_defs.extend([
                        f'extern "C" SVM_SYSV_ABI {br_rt} {name}({sig_params}) {{',
                        f"    SVM_MUSTTAIL return reinterpret_cast<{fn_ptr_t}>(0x{target:x}ULL)({call_args});",
                        "}",
                    ])
        elif direct_sym is not None and cva not in runtime_hook_vas:
            direct_bridges += 1
            bridge_lines.extend([
                f"    .globl {name}",
                f"{name}:",
                f"    jmp {direct_sym}",
            ])
        elif cva in _NATIVE_HOOK_IDX:
            hook_direct_bridges += 1
            disp = _NATIVE_HOOK_IDX[cva] * 8
            bridge_lines.extend([
                f"    .globl {name}",
                f"{name}:",
                f"    jmp *g_svm_hook_dispatch+{disp}(%rip)",
            ])
        elif cva in plt_map:
            plt_direct_bridges += 1
            disp = plt_map[cva] * 8
            bridge_lines.extend([
                f"    .globl {name}",
                f"{name}:",
                f"    jmp *g_svm_plt_dispatch+{disp}(%rip)",
            ])
        else:
            orig_bridges += 1
            missing_guest_vas.append(cva)
            target = IMAGE_BASE + cva
            if args.complete:
                # No original .text in standalone: report which guest function has no C++20 body, then abort.
                bridge_lines.extend([
                    f"    .globl {name}",
                    f"{name}:",
                    f"    movl $0x{cva:x}, %edi",
                    "    jmp svm_missing_guest_fn",
                ])
            else:
                bridge_lines.extend([
                    f"    .globl {name}",
                    f"{name}:",
                    f"    movabs $0x{target:x}, %r11",
                    "    jmp *%r11",
                ])
    if use_portable_bridges:
        bridge_cpp.write_text("\n".join(pbridge_decls + [""] + pbridge_defs) + "\n", encoding="utf-8")
    else:
        bridge_s.write_text("\n".join(bridge_lines) + "\n", encoding="utf-8")
    print(
        f"[win-dll] ABI-filtered={abi_mismatch_filtered}, small_direct_only={small_direct_count}, "
        f"atomic_lock={atomic_lock_kept}, switch_only_kept={switch_only_kept}, "
        f"indirect_tail_kept={indirect_tail_kept}, direct_calls_fused={fused_callees_count:,}, "
        f"bridges: direct_intra_dll={direct_bridges}, plt_direct={plt_direct_bridges}, "
        f"hook_direct={hook_direct_bridges}, orig={orig_bridges}",
        flush=True,
    )

    if args.deobfuscate and args.arch == "x86_64" and args.shard_limit <= 0:
        lb = max(1, corpus_agg["lines_before"])
        corpus_agg["line_reduction_pct"] = round(100.0 * (corpus_agg["lines_before"] - corpus_agg["lines_after"]) / lb, 2)
        corpus_agg["switch_only_kept"] = switch_only_kept
        corpus_agg["indirect_tail_kept"] = indirect_tail_kept
        corpus_agg["remaining_direct_bridges"] = direct_bridges
        corpus_agg["plt_direct_bridges"] = plt_direct_bridges
        corpus_agg["hook_direct_bridges"] = hook_direct_bridges
        corpus_agg["orig_image_bridges"] = orig_bridges
        corpus_agg["dispatch_entries"] = len(table_entries)
        corpus_agg["overrides"] = overrides_report
        if args.complete:
            corpus_agg["complete_mode"] = True
            corpus_agg["complete_overrides"] = len(superseded_vas)
            corpus_agg["arity_widened_call_sites"] = arity_widened
            corpus_agg["arity_skipped_call_sites"] = arity_skipped
            corpus_agg["code_ptrs_rewritten"] = len(codeptr_used)
            corpus_agg["missing_guest_fns"] = [f"0x{v:08x}" for v in missing_guest_vas]
            risk_kinds: dict[str, int] = {}
            for rs in complete_risks.values():
                for r in rs:
                    k = r.split(":", 1)[0]
                    risk_kinds[k] = risk_kinds.get(k, 0) + 1
            corpus_agg["abi_risk_counts"] = risk_kinds
            risk_path = _T.reports_dir() / "complete_abi_risks.json"
            risk_path.write_text(json.dumps(
                {f"0x{va:08x}": rs for va, rs in sorted(complete_risks.items())}, indent=0) + "\n", encoding="utf-8")

        corpus_agg["elapsed_sec"] = round(time.time() - t_deob, 2)
        CORPUS_DEOBF_REPORT.parent.mkdir(parents=True, exist_ok=True)
        CORPUS_DEOBF_REPORT.write_text(json.dumps(corpus_agg, indent=2) + "\n", encoding="utf-8")
        print(f"[win-dll] De-obfuscation evidence ({corpus_agg['deobf_verify']}): {corpus_agg['deobf_pass']:,} pass, "
              f"{corpus_agg['deobf_fail']:,} fail, {corpus_agg['deobf_unproven']:,} unproven (raw bodies built)", flush=True)
        if args.strict_deobf and (corpus_agg["deobf_fail"] or corpus_agg["deobf_unproven"]):
            raise SystemExit(f"--strict-deobf: {corpus_agg['deobf_fail']} failed and {corpus_agg['deobf_unproven']} "
                             f"unproven de-obfuscated bodies (see {CORPUS_DEOBF_REPORT})")
        print(
            f"[win-dll] De-obfuscated {len(shards)} shards ({corpus_agg['functions_processed']:,} funcs) in "
            f"{corpus_agg['elapsed_sec']:.1f}s: dead_flags={corpus_agg['dead_flags_removed']:,}, "
            f"unused_locals={corpus_agg['unused_locals_pruned']:,}, struct_ifs={corpus_agg['structured_ifs']:,}, "
            f"if_else={corpus_agg['structured_if_else']:,}, loops={corpus_agg['structured_loops']:,}, "
            f"fused_conds={corpus_agg['fused_conditions']:,}, stk_elided={corpus_agg['stack_frames_elided']:,}, "
            f"musttail={corpus_agg['musttail_annotated']:,}, fused_calls={corpus_agg['direct_callees_fused']:,}, "
            f"lines_reduced={corpus_agg['line_reduction_pct']:.2f}% "
            f"({corpus_agg['lines_before']:,} -> {corpus_agg['lines_after']:,})",
            flush=True,
        )

    # 3b. Generate single-dispatch C API table (avoids PE32+ 65,535 export limit)
    unique_syms = sorted({sym for _va, _sz, _fl, sym in table_entries})
    def emit_exports_cpp(path: Path, dllexport: bool) -> None:
        exp_attr = "__declspec(dllexport) " if dllexport else ""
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
            *(["#define SVM_COVERAGE_IMPLEMENTATION", '#include "svm_coverage.hpp"'] if args.coverage else []),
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
        ]
        for s in unique_syms:
            lines.append(f"void {s}();")
        lines.extend([
            "}",
            "",
            "static const SvmFuncTableEntry kFuncTable[] = {",
        ])
        for va, sz, fl, sym in table_entries:
            lines.append(f"    {{0x{va:08x}ULL, {sz}u, {fl}u, reinterpret_cast<void*>(&{sym})}},")
        lines.extend([
            "};",
            "",
        ])
        if args.complete:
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
                'extern "C" void* g_svm_missing_guest_handler = nullptr;',
                'extern "C" [[noreturn]] __attribute__((sysv_abi)) void svm_missing_guest_fn(std::uint64_t rva) {',
                "    using Handler = void (*)(std::uint64_t);",
                "    if (g_svm_missing_guest_handler) reinterpret_cast<Handler>(g_svm_missing_guest_handler)(rva);",
                "    svm_lift_fault(4u, rva, 0);  // SVM_FAULT_MISSING_FN",
                "}",
                "",
            ])
        hook_init = (
            "        g_svm_hook_dispatch[i] = kNativeHookDefaults[i] ? kNativeHookDefaults[i]"
            " : reinterpret_cast<void*>(image_base + kNativeHookRvas[i]);"
            if args.complete else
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
        if args.coverage:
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
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    exp_cpp = out_build_dir / "decomp_dll_exports.cpp"
    emit_exports_cpp(exp_cpp, dllexport=(args.arch == "x86_64"))
    static_exp_cpp = out_build_dir / "decomp_static_exports.cpp"
    if args.static_lib:
        emit_exports_cpp(static_exp_cpp, dllexport=False)

    # Optional prioritized/diverse shard slice for fast cross-architecture smoke/corpus verification
    selected_shards = compile_shards
    if args.shard_limit > 0 and len(compile_shards) > args.shard_limit:
        prio: list[Path] = []
        prio_set: set[Path] = set()
        needles = ("atomic_cmpxchg16b", "udiv128", "sdiv128", "_mm256_", "_mm_cvtph_ps", "returns_twice", "fs_rd", "cpuid", "rdtsc", "SVM_MUSTTAIL")
        for sp in compile_shards:
            txt = sp.read_text("utf-8", errors="replace")
            if any(nd in txt for nd in needles) and len(prio) < (args.shard_limit // 2):
                prio.append(sp)
                prio_set.add(sp)
        rem_slots = args.shard_limit - len(prio)
        rest = [sp for sp in compile_shards if sp not in prio_set]
        step = max(1, len(rest) // max(1, rem_slots))
        prio.extend(rest[i] for i in range(0, len(rest), step))
        selected_shards = prio[: args.shard_limit]

    # 4. Compile all shards + generated files via LLVM Clang
    jobs: list[tuple[Path, Path, bool]] = []
    shard_objs: list[Path] = []
    for idx, sp in enumerate(selected_shards):
        obj = out_obj_dir / f"shard_{idx:04d}_{sp.parent.name}_{sp.stem}.obj"
        shard_objs.append(obj)
        jobs.append((sp, obj, True))

    pic_obj = out_obj_dir / "decomp_pic_canon.obj"
    exp_obj = out_obj_dir / "decomp_dll_exports.obj"
    static_exp_obj = out_obj_dir / "decomp_static_exports.obj"
    bridge_obj = out_obj_dir / ("decomp_bridge_portable.obj" if use_portable_bridges else "decomp_bridge.obj")
    jobs.append((pic_cpp, pic_obj, True))
    jobs.append((exp_cpp, exp_obj, False))
    if use_portable_bridges:
        jobs.append((bridge_cpp, bridge_obj, True))
    if args.static_lib:
        jobs.append((static_exp_cpp, static_exp_obj, False))
    objs = shard_objs + [pic_obj, exp_obj, bridge_obj]

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        gen_flags = NO_COVERAGE_CFLAGS if args.coverage else ()
        futs = [
            ex.submit(compile_one, src, obj, args.rebuild, use_pch, out_pch_path, () if use_pch else gen_flags)
            for src, obj, use_pch in jobs
        ]
        done = 0
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 250 == 0 or done == len(jobs):
                print(f"[{args.arch}] compiled {done}/{len(jobs)} units ({time.time() - t0:.1f}s)", flush=True)

    if not use_portable_bridges:
        subprocess.run(
            [LLVM_CLANGXX, "-c", _rel(bridge_s), "-o", _rel(bridge_obj)],
            check=True,
            cwd=str(_root()),
        )

    rsp_path = out_build_dir / "decomp_objs.rsp"
    rsp_path.write_text("\n".join(_rel(o) for o in objs) + "\n", encoding="utf-8")

    if args.compile_only or args.shard_limit > 0:
        print(
            f"Compiled ({args.arch}, portable_bridges={use_portable_bridges}) in {time.time() - t0:.1f}s: "
            f"{len(selected_shards)} shards, {len(pic_bodies)} PIC stubs, {len(bridge_callees)} bridges, "
            f"{len(table_entries)} dispatch table entries.",
            flush=True,
        )
        return

    dll_path = out_build_dir / "svm_decomp_core.dll"
    if args.complete and not args.static_lib:
        raise SystemExit("--complete builds the statically fused standalone exe: pass --static-lib")
    thinlto_linker_flags = [
        "-flto=thin",
        "-Xlinker",
        f"/lldltocache:{_rel(out_build_dir / 'thinlto_cache')}",
        "-Xlinker",
        f"/opt:lldltojobs={args.jobs}",
    ] if (args.thinlto and args.arch == "x86_64") else []
    link_cmd = [
        LLVM_CLANGXX,
        "-shared",
        "-fuse-ld=lld-link",
        *thinlto_linker_flags,
        f"@{_rel(rsp_path)}",
        "-o",
        _rel(dll_path),
    ]
    if not args.complete:  # the standalone corpus is linked statically into the host executable only
        res = subprocess.run(link_cmd, capture_output=True, text=True, cwd=str(_root()))
        if res.returncode != 0:
            raise RuntimeError(f"Failed linking {dll_path}:\n{res.stderr or res.stdout}")
        if res.stderr and "duplicate symbol" in res.stderr.lower():
            raise RuntimeError(f"Unexpected duplicate symbol warning while linking {dll_path}:\n{res.stderr}")

    print(
        f"Built {dll_path} in {time.time() - t0:.1f}s: "
        f"{len(shards)} shards, {len(pic_bodies)} PIC stubs, {len(bridge_callees)} bridges, "
        f"{len(table_entries)} dispatch table entries (small_direct_only={small_direct_count}, 5 PE exports)."
    )
    if args.static_lib:
        def _win_path(p: Path) -> str:
            s = str(p.resolve())
            if s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
                return f"{s[5].upper()}:{s[6:]}"
            return _rel(p)

        static_objs = shard_objs + [pic_obj, static_exp_obj, bridge_obj]
        static_rsp = BUILD_DIR / "decomp_static_objs.rsp"
        static_rsp.write_text(
            "\n".join(f'"{_win_path(o)}"' for o in static_objs) + "\n",
            encoding="utf-8",
        )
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
        else:
            print(f"Built static fusion RSP {static_rsp}", flush=True)


if __name__ == "__main__":
    main()
