"""x64match.support.abi (auto-extracted & refactored support layer)."""

from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import z3
from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_GS, X86_REG_RIP

from x64match.config import (
    DEFAULT_MXCSR_OR,
    RUNTIME_INCLUDE_DIR,
    get_active_config,
    get_chkstk_rvas as _cfg_chkstk_rvas,
    get_default_db,
    get_sandbox_layout,
)
from x64match.ledger import StagedLedger
from x64match.mutate import MutantSpec, generate_auto_mutants
from x64match.sandbox import (
    MOCK_SLOT_STRIDE,
    PeContext,
    RelocatedCoff,
    Win64Double,
    Win64Float,
    Win64Mock,
    Win64MockV2,
    Win64Sandbox,
    Win64Vec4f,
    check_norm_asm_match,
    compile_win64_obj,
    diff_win64_fast,
    is_writable_rva,
    parse_and_relocate_coff,
    pe_func_sha256,
    rva_to_off,
)
from x64match.sandbox.coff import _STUB_MEMCPY, _STUB_MEMSET
from x64match.sandbox.pe_image import get_pe_iat_map as _get_pe_iat_map, get_pe_tls_index_rva as _get_pe_tls_index_rva

Win64SandboxV4 = Win64Sandbox
Win64SandboxV3 = Win64Sandbox
Win64RosettaSandboxV2 = Win64Sandbox
Win64RosettaSandbox = Win64Sandbox
diff_win64_fast_v2 = diff_win64_fast
diff_win64_fast_v1 = diff_win64_fast
VERIFIED_STATUSES = ("diff_win64", "diff_win64_linked", "smt_bin_equiv")
def _is_writable_rva(pe_or_secs, rva: int) -> bool:
    secs = getattr(pe_or_secs, 'sections', pe_or_secs)
    return is_writable_rva(secs, rva)
_DAG_CALLER_SAVED_GPRS = frozenset({"rax", "rcx", "rdx", "r8", "r9", "r10", "r11"})

def get_default_exe() -> Path:
    cfg = get_active_config()
    if cfg is not None:
        return cfg.pe_path
    return Path("target.exe")

def _v9_header_path() -> Path:
    return RUNTIME_INCLUDE_DIR / "x64match" / "v9_common.hpp"

def _v7_header_path() -> Path:
    return RUNTIME_INCLUDE_DIR / "x64match" / "v7_common.hpp"

def get_chkstk_rvas(pe: Any = None) -> frozenset[int]:
    s = set(_cfg_chkstk_rvas())
    if pe is not None:
        s.update(getattr(pe, "chkstk_rvas", ()))
    return frozenset(s)

def get_image_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).image_base

def get_chkstk_vas(pe: Any = None) -> frozenset[int]:
    ib = get_image_base(pe)
    return frozenset(ib + r for r in get_chkstk_rvas(pe))

def get_heap_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).heap_base

def get_cov_va(pe: Any = None) -> int:
    return get_sandbox_layout(pe).cov_va

def get_mock_vtable_va(pe: Any = None) -> int:
    return get_sandbox_layout(pe).mock_vtable_va

def get_mock_stub_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).mock_base

def get_tls_ptrs_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).tls_ptrs_base

def get_tls_block0_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).tls_block0_base

def get_guest_stack_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).guest_stack_base

def get_guest_stack_size(pe: Any = None) -> int:
    return get_sandbox_layout(pe).guest_stack_size

def get_guest_rsp_init(pe: Any = None) -> int:
    return get_sandbox_layout(pe).guest_rsp_init

def get_guest_entry_rsp(pe: Any = None) -> int:
    return get_sandbox_layout(pe).guest_entry_rsp

def get_node_bases(pe: Any = None) -> tuple[int, int, int, int]:
    return get_sandbox_layout(pe).node_bases

def get_node_vas(pe: Any = None) -> tuple[int, int, int, int]:
    return get_sandbox_layout(pe).node_vas

def get_leaf_node_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).leaf_node_base

def get_leaf_node_va(pe: Any = None) -> int:
    return get_sandbox_layout(pe).leaf_node_va

def get_deep_heap_ptr_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).deep_heap_ptr_base

def get_ow_range_ptr_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).ow_range_ptr_base

def get_tls_rich_ptr_base(pe: Any = None) -> int:
    return get_sandbox_layout(pe).tls_rich_ptr_base

def is_known_sandbox_or_pe_va(va: int, pe: Any = None) -> bool:
    return get_sandbox_layout(pe).is_known_va(va)

def is_pe_va(va: int, pe: Any = None) -> bool:
    lay = get_sandbox_layout(pe)
    return lay.image_base <= va < lay.pe_end_va + 0x10000000

def _resolve_root_path(p: Path) -> Path:
    return Path(p).resolve()

_MD_DETAIL = Cs(CS_ARCH_X86, CS_MODE_64)
_MD_DETAIL.detail = True


# --- from inspect_fn.py:rva_to_off ---
def rva_to_off(sections: list[dict], rva: int) -> int | None:
    for s in sections:
        if s["vaddr"] <= rva < s["vaddr"] + max(s["vsize"], s["rsize"]):
            if rva - s["vaddr"] < s["rsize"]:
                return s["roff"] + (rva - s["vaddr"])
    return None


# --- from inspect_fn.py:read_rdata_hint ---
def read_rdata_hint(exe_bytes: bytes, sections: list[dict], rva: int) -> str | None:
    rdata = next(s for s in sections if s["name"] == ".rdata")
    if not (rdata["vaddr"] <= rva < rdata["vaddr"] + rdata["rsize"]):
        return None
    off = rdata["roff"] + (rva - rdata["vaddr"])
    chunk = exe_bytes[off : off + 64]
    nul = chunk.find(b"\x00")
    if 3 <= nul <= 60 and all(32 <= b < 127 for b in chunk[:nul]):
        return f'str="{chunk[:nul].decode("latin1")}"'
    if len(chunk) >= 16:
        f4 = struct.unpack_from("<4f", chunk, 0)
        u4 = struct.unpack_from("<4I", chunk, 0)
        f2 = struct.unpack_from("<2d", chunk, 0)
        return f"f32={tuple(round(x, 6) for x in f4)} u32={[hex(x) for x in u4]} f64=({round(f2[0], 6)}, {round(f2[1], 6)})"
    return None


# --- from phase5_adaptive_seeder.py:V5_COV_BYTES ---
V5_COV_BYTES = 256  # supports up to 128 conditional branches (2 byte slots per branch)


# --- from phase5_cfg_lifter.py:_CFG_COV_IF_RE ---
_CFG_COV_IF_RE = re.compile(r"^    if \((x64match::phase5_dag::cc_[a-z]+\(fl\))\) (goto bb_[0-9a-f]+;)$")


# --- from phase5_cfg_lifter.py:_VEX_SCALAR_UPPER_MERGE ---
_VEX_SCALAR_UPPER_MERGE: frozenset[str] = frozenset({
    "vcvtsi2ss", "vcvtsi2sd", "vcvtss2sd", "vcvtsd2ss",
    "vsqrtss", "vsqrtsd", "vrsqrtss", "vrcpss", "vroundss", "vroundsd",
})


# --- from phase5_cfg_lifter.py:_WRITE_ONLY_RAX_OPS ---
_WRITE_ONLY_RAX_OPS: frozenset[str] = frozenset({
    "mov", "movzx", "movsx", "movsxd", "lea", "pop", "movq", "vmovq", "movd", "vmovd",
})


# --- from phase5_cfg_lifter.py:_CFG_CS_DETAIL ---
_CFG_CS_DETAIL = Cs(CS_ARCH_X86, CS_MODE_64)
_CFG_CS_DETAIL.detail = True


# --- from phase5_cfg_lifter.py:_MASKMOV_MNEMS ---
_MASKMOV_MNEMS: dict[str, str] = {
    "vpmaskmovd": "epi32",
    "vpmaskmovq": "epi64",
    "vmaskmovps": "ps",
    "vmaskmovpd": "pd",
}


# --- from phase5_cfg_lifter.py:_WRITE_FULL_GPR_MNEMS ---
_WRITE_FULL_GPR_MNEMS = frozenset({
    "mov", "movabs", "movzx", "movsx", "movsxd", "lea",
    "popcnt", "tzcnt", "lzcnt", "bsr", "bsf", "bextr", "andn", "blsi", "blsr", "blsmsk",
})


# --- from phase5_cfg_v10_lifter.py:_PARITY_JCCS ---
_PARITY_JCCS = frozenset({"jp", "jnp", "jpe", "jpo"})


# --- from phase5_cfg_v10_lifter.py:_V10_JCC_TAIL_IF_RE ---
_V10_JCC_TAIL_IF_RE = re.compile(
    r"^    if \((x64match::phase5_dag::cc_[a-z]+\(fl\))\) (\{ return [^;]+; \})$"
)


# --- from phase5_cfg_v12_lifter.py:_VPINSR_EXTRACT_DEAD_HI_MNEMS ---
_VPINSR_EXTRACT_DEAD_HI_MNEMS: frozenset[str] = frozenset({
    "vpextrb", "pextrb", "vpextrw", "pextrw", "vpextrd", "pextrd", "vpextrq", "pextrq",
    "vmovd", "movd", "vmovq", "movq",
})


# --- from phase5_cfg_v13_lifter.py:_NEG_CC ---
_NEG_CC: dict[str, str] = {
    "o": "no", "no": "o",
    "b": "ae", "ae": "b",
    "e": "ne", "ne": "e",
    "be": "a", "a": "be",
    "s": "ns", "ns": "s",
    "p": "np", "np": "p",
    "l": "ge", "ge": "l",
    "le": "g", "g": "le",
}


# --- from phase5_cfg_v13_lifter.py:_FLAGS_PRESERVING_EXACT ---
_FLAGS_PRESERVING_EXACT: frozenset[str] = frozenset({
    "mov", "movabs", "movzx", "movsx", "movsxd", "movbe", "lea", "xchg", "bswap",
    "cbw", "cwde", "cdqe", "cwd", "cdq", "cqo",
    "push", "pop", "nop", "endbr64", "pause", "clwb",
    "prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2", "prefetchw",
    "mfence", "sfence", "lfence", "vzeroupper",
    "jmp", "ret", "int3", "ud2",
    "mulx", "rorx", "sarx", "shlx", "shrx",
    "insertps", "extractps",
})


# --- from phase5_cfg_v13_lifter.py:_FLAGS_CLOBBERING_SIMD ---
_FLAGS_CLOBBERING_SIMD: frozenset[str] = frozenset({
    "comisd", "comiss", "vcomisd", "vcomiss",
    "ucomisd", "ucomiss", "vucomisd", "vucomiss",
    "ptest", "vptest", "vtestpd", "vtestps",
})


# --- from phase5_cfg_v5_lifter.py:_V5_EXTRA_WRITE_ONLY_OP0 ---
_V5_EXTRA_WRITE_ONLY_OP0: frozenset[str] = frozenset({
    "cvttss2si", "cvtss2si", "cvttsd2si", "cvtsd2si",
    "vcvttss2si", "vcvtss2si", "vcvttsd2si", "vcvtsd2si",
    "shlx", "shrx", "sarx", "rorx",
    "andn", "bextr", "blsi", "blsr", "blsmsk", "lzcnt", "mulx",
})


# --- from phase5_cfg_v5_lifter.py:_CTYPE_MAP ---
_CTYPE_MAP = {
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "f32": "float",
    "f64": "double",
    "f128": "__m128",
}


# --- from phase5_cfg_v6_lifter.py:_FLAG_PRESERVING_MNEMS ---
_FLAG_PRESERVING_MNEMS: frozenset[str] = frozenset({
    "mov", "movzx", "movsx", "movsxd", "lea", "nop", "endbr64", "push", "pop", "xchg",
    "movaps", "movups", "movdqa", "movdqu", "movss", "movsd", "movq", "movd",
    "vmovaps", "vmovups", "vmovdqa", "vmovdqu", "vmovss", "vmovsd", "vmovq", "vmovd",
})


# --- from phase5_cfg_v9_lifter.py:_V9_FMA3_RE ---
_V9_FMA3_RE = re.compile(r"^v(fmadd|fmsub|fnmadd|fnmsub)(132|213|231)(ps|ss|pd|sd)$")


# --- from phase5_cfg_v9_lifter.py:_V9_SCALAR_SS_WRITES ---
_V9_SCALAR_SS_WRITES: frozenset[str] = frozenset({
    "movss", "vmovss", "addss", "vaddss", "subss", "vsubss",
    "mulss", "vmulss", "divss", "vdivss", "sqrtss", "vsqrtss",
    "rsqrtss", "vrsqrtss", "rcpss", "vrcpss", "minss", "vminss",
    "maxss", "vmaxss", "roundss", "vroundss", "cvtsi2ss", "vcvtsi2ss",
    "cvtsd2ss", "vcvtsd2ss",
})


# --- from phase5_cfg_v9_lifter.py:_V9_SCALAR_SD_WRITES ---
_V9_SCALAR_SD_WRITES: frozenset[str] = frozenset({
    "movsd", "vmovsd", "addsd", "vaddsd", "subsd", "vsubsd",
    "mulsd", "vmulsd", "divsd", "vdivsd", "sqrtsd", "vsqrtsd",
    "minsd", "vminsd", "maxsd", "vmaxsd", "roundsd", "vroundsd",
    "cvtsi2sd", "vcvtsi2sd", "cvtss2sd", "vcvtss2sd",
})


# --- from phase5_cfg_v9_lifter.py:_V9_VEC_REG_COPY_MNEMS ---
_V9_VEC_REG_COPY_MNEMS: frozenset[str] = frozenset({
    "movaps", "vmovaps", "movups", "vmovups", "movapd", "vmovapd",
    "movupd", "vmovupd", "movdqa", "vmovdqa", "movdqu", "vmovdqu",
})


# --- from phase5_cfg_v9_lifter.py:_V9_ZERO_IDIOM_MNEMS ---
_V9_ZERO_IDIOM_MNEMS: frozenset[str] = frozenset({
    "vxorps", "xorps", "vxorpd", "xorpd", "vpxor", "pxor",
})


# --- from phase5_cfg_v9_lifter.py:_V9_COMM_FP_REWRITES ---
_V9_COMM_FP_REWRITES: dict[str, tuple[tuple[str, str], ...]] = {
    "addps": (("_mm_add_ps(", "x64match::phase5_v9::add_ps("), ("_mm256_add_ps(", "x64match::phase5_v9::add256_ps(")),
    "vaddps": (("_mm_add_ps(", "x64match::phase5_v9::add_ps("), ("_mm256_add_ps(", "x64match::phase5_v9::add256_ps(")),
    "mulps": (("_mm_mul_ps(", "x64match::phase5_v9::mul_ps("), ("_mm256_mul_ps(", "x64match::phase5_v9::mul256_ps(")),
    "vmulps": (("_mm_mul_ps(", "x64match::phase5_v9::mul_ps("), ("_mm256_mul_ps(", "x64match::phase5_v9::mul256_ps(")),
    "addss": (("_mm_add_ss(", "x64match::phase5_v9::add_ss("),),
    "vaddss": (("_mm_add_ss(", "x64match::phase5_v9::add_ss("),),
    "mulss": (("_mm_mul_ss(", "x64match::phase5_v9::mul_ss("),),
    "vmulss": (("_mm_mul_ss(", "x64match::phase5_v9::mul_ss("),),
    "addpd": (("_mm_add_pd(", "x64match::phase5_v9::add_pd("), ("_mm256_add_pd(", "x64match::phase5_v9::add256_pd(")),
    "vaddpd": (("_mm_add_pd(", "x64match::phase5_v9::add_pd("), ("_mm256_add_pd(", "x64match::phase5_v9::add256_pd(")),
    "mulpd": (("_mm_mul_pd(", "x64match::phase5_v9::mul_pd("), ("_mm256_mul_pd(", "x64match::phase5_v9::mul256_pd(")),
    "vmulpd": (("_mm_mul_pd(", "x64match::phase5_v9::mul_pd("), ("_mm256_mul_pd(", "x64match::phase5_v9::mul256_pd(")),
    "addsd": (("_mm_add_sd(", "x64match::phase5_v9::add_sd("),),
    "vaddsd": (("_mm_add_sd(", "x64match::phase5_v9::add_sd("),),
    "mulsd": (("_mm_mul_sd(", "x64match::phase5_v9::mul_sd("),),
    "vmulsd": (("_mm_mul_sd(", "x64match::phase5_v9::mul_sd("),),
}


# --- from phase5_cfg_v9_lifter.py:_JTBL_ARM_TAG_RE ---
_JTBL_ARM_TAG_RE = re.compile(r"__JTBL_ARM_(\d+)__")


# --- from phase5_cfg_v9_lifter.py:_V9_MAX_FRAME_BYTES ---
_V9_MAX_FRAME_BYTES: int = 262144  # 256 KiB


# --- from phase5_dag_lifter.py:COV_BYTES ---
COV_BYTES = 64  # supports up to 32 branch instructions (2 byte slots per branch)


# --- from phase5_dag_lifter.py:SSE4A_MNEMS ---
SSE4A_MNEMS = frozenset({"extrq", "insertq", "movntsd", "movntss", "lzcnt"})


# --- from phase5_dag_lifter.py:GPR_TABLE ---
GPR_TABLE: dict[str, tuple[str, int, str, int | None]] = {}
for _idx, (_r64, _r32, _r16, _r8, _ai) in enumerate([
    ("rax", "eax", "ax", "al", None),
    ("rcx", "ecx", "cx", "cl", 0),
    ("rdx", "edx", "dx", "dl", 1),
    ("rbx", "ebx", "bx", "bl", None),
    ("rsp", "esp", "sp", "spl", None),
    ("rbp", "ebp", "bp", "bpl", None),
    ("rsi", "esi", "si", "sil", None),
    ("rdi", "edi", "di", "dil", None),
    ("r8", "r8d", "r8w", "r8b", 2),
    ("r9", "r9d", "r9w", "r9b", 3),
    ("r10", "r10d", "r10w", "r10b", None),
    ("r11", "r11d", "r11w", "r11b", None),
    ("r12", "r12d", "r12w", "r12b", None),
    ("r13", "r13d", "r13w", "r13b", None),
    ("r14", "r14d", "r14w", "r14b", None),
    ("r15", "r15d", "r15w", "r15b", None),
]):
    GPR_TABLE[_r64] = (_r64, 8, "full", _ai)
    GPR_TABLE[_r32] = (_r64, 4, "lo32", _ai)
    GPR_TABLE[_r16] = (_r64, 2, "lo16", _ai)
    GPR_TABLE[_r8] = (_r64, 1, "lo8", _ai)
for _hi8, _canon in (("ah", "rax"), ("ch", "rcx"), ("dh", "rdx"), ("bh", "rbx")):
    GPR_TABLE[_hi8] = (_canon, 1, "hi8", None)


# --- from phase5_dag_lifter.py:CALLER_SAVED_GPRS ---
CALLER_SAVED_GPRS = frozenset({"rax", "rcx", "rdx", "r8", "r9", "r10", "r11"})


# --- from phase5_dag_lifter.py:CALLEE_SAVED_GPRS ---
CALLEE_SAVED_GPRS = frozenset({"rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"})


# --- from phase5_dag_lifter.py:XMM_TABLE ---
XMM_TABLE: dict[str, int] = {f"xmm{i}": i for i in range(16)}


# --- from phase5_dag_lifter.py:YMM_TABLE ---
YMM_TABLE: dict[str, int] = {f"ymm{i}": i for i in range(16)}


# --- from phase5_dag_lifter.py:CC_CANON ---
CC_CANON: dict[str, str] = {
    "o": "o", "no": "no",
    "b": "b", "c": "b", "nae": "b",
    "ae": "ae", "nb": "ae", "nc": "ae",
    "e": "e", "z": "e",
    "ne": "ne", "nz": "ne",
    "be": "be", "na": "be",
    "a": "a", "nbe": "a",
    "s": "s", "ns": "ns",
    "p": "p", "pe": "p",
    "np": "np", "po": "np",
    "l": "l", "nge": "l",
    "ge": "ge", "nl": "ge",
    "le": "le", "ng": "le",
    "g": "g", "nle": "g",
}


# --- from phase5_dag_lifter.py:VCMP_MNEM_TO_KIND ---
VCMP_PRED_MAP: dict[str, int] = {
    "eq": 0, "lt": 1, "le": 2, "unord": 3, "neq": 4, "nlt": 5, "nle": 6, "ord": 7,
    "eq_uq": 8, "nge": 9, "ngt": 10, "false": 11, "neq_oq": 12, "ge": 13, "gt": 14, "true": 15,
    "eq_os": 16, "lt_oq": 17, "le_oq": 18, "unord_s": 19, "neq_us": 20, "nlt_uq": 21, "nle_uq": 22, "ord_s": 23,
    "eq_us": 24, "nge_uq": 25, "ngt_uq": 26, "false_os": 27, "neq_os": 28, "ge_oq": 29, "gt_oq": 30, "true_us": 31,
}
VCMP_MNEM_TO_KIND: dict[str, tuple[str, int]] = {}
for _p_name, _p_val in VCMP_PRED_MAP.items():
    for _suf in ("ps", "ss", "pd", "sd"):
        VCMP_MNEM_TO_KIND[f"vcmp{_p_name}{_suf}"] = (_suf, _p_val)
        VCMP_MNEM_TO_KIND[f"cmp{_p_name}{_suf}"] = (_suf, _p_val)


# --- from phase5_dag_lifter.py:UINT_TYPES ---
UINT_TYPES = {1: "uint8_t", 2: "uint16_t", 4: "uint32_t", 8: "uint64_t"}


# --- from phase5_dag_lifter.py:SINT_TYPES ---
SINT_TYPES = {1: "int8_t", 2: "int16_t", 4: "int32_t", 8: "int64_t"}


# --- from phase5_dag_lifter.py:SIMD_MOVE_MNEMS ---
SIMD_MOVE_MNEMS = {
    "movaps", "vmovaps", "movups", "vmovups", "movdqa", "vmovdqa", "movdqu", "vmovdqu",
    "movapd", "vmovapd", "movupd", "vmovupd", "movss", "vmovss", "movsd", "vmovsd",
    "movd", "vmovd", "movq", "vmovq", "vbroadcastss", "vbroadcastsd", "vpbroadcastd",
    "vpbroadcastq", "vpbroadcastb", "vpbroadcastw",
    "movlps", "vmovlps", "movhps", "vmovhps", "movlpd", "vmovlpd", "movhpd", "vmovhpd",
    "movlhps", "vmovlhps", "movhlps", "vmovhlps",
    "movsldup", "vmovsldup", "movshdup", "vmovshdup", "movddup", "vmovddup",
}


# --- from phase5_dag_lifter.py:SIMD_BINOP_PS_PD_MNEMS ---
SIMD_BINOP_PS_PD_MNEMS = {
    "addss", "vaddss", "addps", "vaddps", "addsd", "vaddsd", "addpd", "vaddpd",
    "subss", "vsubss", "subps", "vsubps", "subsd", "vsubsd", "subpd", "vsubpd",
    "mulss", "vmulss", "mulps", "vmulps", "mulsd", "vmulsd", "mulpd", "vmulpd",
    "divss", "vdivss", "divps", "vdivps", "divsd", "vdivsd", "divpd", "vdivpd",
    "minss", "vminss", "minps", "vminps", "minsd", "vminsd", "minpd", "vminpd",
    "maxss", "vmaxss", "maxps", "vmaxps", "maxsd", "vmaxsd", "maxpd", "vmaxpd",
    "haddps", "vhaddps", "hsubps", "vhsubps", "haddpd", "vhaddpd", "hsubpd", "vhsubpd",
    "addsubps", "vaddsubps", "addsubpd", "vaddsubpd",
    "xorps", "vxorps", "xorpd", "vxorpd", "pxor", "vpxor",
    "andps", "vandps", "andpd", "vandpd", "pand", "vpand",
    "andnps", "vandnps", "andnpd", "vandnpd", "pandn", "vpandn",
    "orps", "vorps", "orpd", "vorpd", "por", "vpor",
    "unpcklps", "vunpcklps", "unpckhps", "vunpckhps", "unpcklpd", "vunpcklpd", "unpckhpd", "vunpckhpd",
    "punpcklbw", "vpunpcklbw", "punpcklwd", "vpunpcklwd", "punpckldq", "vpunpckldq", "punpcklqdq", "vpunpcklqdq",
    "punpckhbw", "vpunpckhbw", "punpckhwd", "vpunpckhwd", "punpckhdq", "vpunpckhdq", "punpckhqdq", "vpunpckhqdq",
    "paddb", "vpaddb", "paddw", "vpaddw", "paddd", "vpaddd", "paddq", "vpaddq",
    "psubb", "vpsubb", "psubw", "vpsubw", "psubd", "vpsubd", "psubq", "vpsubq",
    "pmulld", "vpmulld", "pmuludq", "vpmuludq", "pmullw", "vpmullw",
    "pcmpeqb", "vpcmpeqb", "pcmpeqw", "vpcmpeqw", "pcmpeqd", "vpcmpeqd", "pcmpeqq", "vpcmpeqq",
    "pcmpgtb", "vpcmpgtb", "pcmpgtw", "vpcmpgtw", "pcmpgtd", "vpcmpgtd", "pcmpgtq", "vpcmpgtq",
    "pshufb", "vpshufb", "pslld", "vpslld", "psrld", "vpsrld", "psrad", "vpsrad",
    "psllq", "vpsllq", "psrlq", "vpsrlq",
}


# --- from phase5_dag_lifter.py:FMA_MNEMS ---
FMA_MNEMS = {
    f"v{op}{ord_}{suf}"
    for op in ("fmadd", "fmsub", "fnmadd", "fnmsub", "fmaddsub", "fmsubadd")
    for ord_ in ("132", "213", "231")
    for suf in ("ps", "ss", "pd", "sd")
} - {
    f"v{op}{ord_}{suf}"
    for op in ("fmaddsub", "fmsubadd")
    for ord_ in ("132", "213", "231")
    for suf in ("ss", "sd")
}


# --- from phase5_dag_lifter.py:DAG_V2_EXTRA_MNEMS ---
DAG_V2_EXTRA_MNEMS: frozenset[str] = frozenset({
    "vzeroupper",
    "vbroadcastf128", "vbroadcasti128",
    "vinsertf128", "vinserti128", "vextractf128", "vextracti128",
    "vperm2f128", "vperm2i128", "vpermq", "vpermpd", "vpermd", "vpermps",
    "vcvtps2ph", "vcvtph2ps",
    "movbe", "mulx", "shld", "shrd", "bzhi",
    "lock add", "lock sub", "lock inc", "lock dec", "lock and", "lock or", "lock xor", "lock xadd", "lock cmpxchg",
    "psignb", "vpsignb", "psignw", "vpsignw", "psignd", "vpsignd",
    "packsswb", "vpacksswb", "packssdw", "vpackssdw", "packuswb", "vpackuswb", "packusdw", "vpackusdw",
    "psllw", "vpsllw", "psrlw", "vpsrlw", "psraw", "vpsraw",
    "vpsllvd", "vpsrlvd", "vpsravd", "vpsllvq", "vpsrlvq",
    "pminsb", "vpminsb", "pminsw", "vpminsw", "pminsd", "vpminsd", "pminub", "vpminub", "pminuw", "vpminuw", "pminud", "vpminud",
    "pmaxsb", "vpmaxsb", "pmaxsw", "vpmaxsw", "pmaxsd", "vpmaxsd", "pmaxub", "vpmaxub", "pmaxuw", "vpmaxuw", "pmaxud", "vpmaxud",
    "pmovzxbq", "vpmovzxbq", "pmovzxwq", "vpmovzxwq", "pmovsxbq", "vpmovsxbq", "pmovsxwq", "vpmovsxwq",
})


# --- from phase5_dag_lifter.py:_SCALAR_COMPAT_F32_MNEMS ---
_SCALAR_COMPAT_F32_MNEMS: frozenset[str] = frozenset({
    "andps", "vandps", "andnps", "vandnps", "orps", "vorps", "xorps", "vxorps",
    "movaps", "vmovaps", "movups", "vmovups",
})


# --- from phase5_dag_lifter.py:_SCALAR_COMPAT_F64_MNEMS ---
_SCALAR_COMPAT_F64_MNEMS: frozenset[str] = frozenset({
    "andpd", "vandpd", "andnpd", "vandnpd", "orpd", "vorpd", "xorpd", "vxorpd",
    "movapd", "vmovapd", "movupd", "vmovupd",
})


# --- from phase5_dag_lifter.py:_SCALAR_FALSE_DEP_OP1_MNEMS ---
_SCALAR_FALSE_DEP_OP1_MNEMS: frozenset[str] = frozenset({
    "vcvtsi2ss", "vcvtsi2sd", "vsqrtss", "vsqrtsd", "vrsqrtss", "vrcpss", "vroundss", "vroundsd",
})


# --- from phase5_dag_lifter.py:_INT_KIND_TO_W ---
_INT_KIND_TO_W: dict[str, int] = {"u8": 1, "u16": 2, "u32": 4, "u64": 8}


# --- from phase5_dag_lifter.py:_W_TO_INT_KIND ---
_W_TO_INT_KIND: dict[int, str] = {1: "u8", 2: "u16", 4: "u32", 8: "u64"}


# --- from phase5_dag_lifter.py:_iat_sig ---
def _iat_sig(params: tuple[str, ...]) -> tuple[dict[int, str], list[int], list[int]]:
    sk: dict[int, str] = {}
    ri: list[int] = []
    rx: list[int] = []
    for i, pk in enumerate(params):
        sk[i] = pk
        if pk in ("f32", "f64", "f128", "v128"):
            rx.append(i)
        else:
            ri.append(i)
    return (sk, ri, rx)


# --- from phase5_dag_lifter.py:_resolve_iat_thunk ---
def _resolve_iat_thunk(pe: PeContext, rva: int) -> str | None:
    off = pe.rva_to_off(rva)
    if off is None or off + 7 > len(pe.exe):
        return None
    b = pe.exe[off : off + 7]
    if b[:2] == b"\xff\x25":
        disp = struct.unpack_from("<i", b, 2)[0]
        return _get_pe_iat_map(pe).get(rva + 6 + disp)
    if (b[0] & 0xF0) == 0x40 and b[1:3] == b"\xff\x25":
        disp = struct.unpack_from("<i", b, 3)[0]
        return _get_pe_iat_map(pe).get(rva + 7 + disp)
    return None


# --- from phase5_dag_lifter.py:_ARG_GPR_ORDER_4 ---
_ARG_GPR_ORDER_4 = ("rcx", "rdx", "r8", "r9")


# --- from phase5_dag_lifter.py:_WRITE_ONLY_OP0_2OP ---
_WRITE_ONLY_OP0_2OP = frozenset({
    "mov", "movabs", "movzx", "movsx", "movsxd", "lea", "pop",
    "bsf", "bsr", "tzcnt", "popcnt", "movbe", "bzhi",
    "movaps", "vmovaps", "movups", "vmovups", "movdqa", "vmovdqa", "movdqu", "vmovdqu",
    "movapd", "vmovapd", "movupd", "vmovupd", "movd", "vmovd", "movq", "vmovq",
    "movddup", "vmovddup", "movsldup", "vmovsldup", "movshdup", "vmovshdup",
    "vbroadcastss", "vbroadcastsd", "vbroadcastf128", "vbroadcasti128",
    "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq",
    "sqrtps", "vsqrtps", "sqrtpd", "vsqrtpd", "rsqrtps", "vrsqrtps", "rcpps", "vrcpps",
    "cvtdq2ps", "vcvtdq2ps", "cvtps2dq", "vcvtps2dq", "cvttps2dq", "vcvttps2dq",
    "cvtdq2pd", "vcvtdq2pd", "cvtpd2dq", "vcvtpd2dq", "cvttpd2dq", "vcvttpd2dq",
    "cvtps2pd", "vcvtps2pd", "cvtpd2ps", "vcvtpd2ps",
    "vcvtps2ph", "vcvtph2ps", "vpermq", "vpermpd",
    "pmovzxbw", "vpmovzxbw", "pmovzxbd", "vpmovzxbd", "pmovzxwd", "vpmovzxwd", "pmovzxdq", "vpmovzxdq", "pmovzxbq", "vpmovzxbq", "pmovzxwq", "vpmovzxwq",
    "pmovsxbw", "vpmovsxbw", "pmovsxbd", "vpmovsxbd", "pmovsxwd", "vpmovsxwd", "pmovsxdq", "vpmovsxdq", "pmovsxbq", "vpmovsxbq", "pmovsxwq", "vpmovsxwq",
    "movmskps", "vmovmskps", "movmskpd", "vmovmskpd", "pmovmskb", "vpmovmskb",
})


# --- from phase5_dag_lifter.py:_u64_lit ---
def _u64_lit(v: int) -> str:
    return f"0x{v & 0xFFFFFFFFFFFFFFFF:x}ULL"


# --- from phase5_dag_lifter.py:_sext64 ---
def _sext64(v: int, imm_bits: int = 64) -> int:
    mask = (1 << imm_bits) - 1
    v &= mask
    if v & (1 << (imm_bits - 1)):
        v -= 1 << imm_bits
    return v & 0xFFFFFFFFFFFFFFFF


# --- from phase5_dag_lifter.py:_pe_image_contains ---
def _pe_image_contains(pe: PeContext, rva: int) -> bool:
    if rva < 0:
        return False
    # Allow PE header base rva=0 (__ImageBase) or any mapped section byte
    if rva < 0x1000:
        return True
    for s in pe.sections:
        va = s["vaddr"]
        sz = max(s["vsize"], s["rsize"])
        if va <= rva < va + sz:
            return True
    return False


# --- from phase5_icall_lifter.py:MOCK_VTABLE_LEN_QWORDS ---
MOCK_VTABLE_LEN_QWORDS = 512  # 4096B


# --- from phase5_icall_lifter.py:ICALL_SLOT_BASE ---
ICALL_SLOT_BASE = 64          # 0..63 reserved for direct callees


# --- from phase5_icall_lifter.py:ICALL_VTBL_SLOTS ---
ICALL_VTBL_SLOTS = 184        # 64..247 -> +0x000..+0x5b8 (247 also serves as >=0x5c0 overflow)


# --- from phase5_icall_lifter.py:ICALL_OVERFLOW_SLOT ---
ICALL_OVERFLOW_SLOT = 247


# --- from phase5_icall_lifter.py:ICALL_FNPTR_SLOT_BASE ---
ICALL_FNPTR_SLOT_BASE = 248   # 248..255 -> direct call-reg / rip-global / entry fnptr mocks


# --- from phase5_icall_lifter.py:ICALL_MAX_SLOTS ---
ICALL_MAX_SLOTS = 256


# --- from phase5_icall_lifter.py:_stub_va ---
def _stub_va(slot: int) -> int:
    return get_mock_stub_base() + int(slot) * MOCK_SLOT_STRIDE


# --- from phase5_icall_lifter.py:_vtable_slot_for_disp ---
def _vtable_slot_for_disp(disp: int) -> int:
    if disp >= 0 and (disp & 7) == 0:
        idx = disp >> 3
        if idx < ICALL_VTBL_SLOTS:
            return ICALL_SLOT_BASE + idx
    return ICALL_OVERFLOW_SLOT


# --- from phase5_icall_lifter.py:_looks_like_jtbl_jmp ---
def _looks_like_jtbl_jmp(insns: list[Any], idx: int) -> bool:
    ins = insns[idx]
    if not ins.operands or ins.operands[0].type != X86_OP_REG:
        return False
    jreg = ins.operands[0].reg
    win = insns[max(0, idx - 6) : idx]
    has_add = any(w.mnemonic == "add" and len(w.operands) == 2 and w.operands[0].type == X86_OP_REG and w.operands[0].reg == jreg for w in win)
    has_movsxd = any(w.mnemonic == "movsxd" and len(w.operands) == 2 and w.operands[1].type == X86_OP_MEM and w.operands[1].mem.scale == 4 for w in win)
    return has_add and has_movsxd


# --- from phase5_icall_lifter.py:_MOCK_VTABLE_BYTES ---
_MOCK_VTABLE_BYTES: bytes | None = None


# --- from phase5_icall_lifter.py:_get_mock_vtable_bytes ---
def _get_mock_vtable_bytes() -> bytes:
    global _MOCK_VTABLE_BYTES
    if _MOCK_VTABLE_BYTES is None:
        buf = bytearray(MOCK_VTABLE_LEN_QWORDS * 8)
        for q in range(MOCK_VTABLE_LEN_QWORDS):
            sl = (ICALL_SLOT_BASE + q) if q < ICALL_VTBL_SLOTS else ICALL_OVERFLOW_SLOT
            struct.pack_into("<Q", buf, q * 8, _stub_va(sl))
        _MOCK_VTABLE_BYTES = bytes(buf)
    return _MOCK_VTABLE_BYTES


# --- from phase5_straightline.py:_JCC_MNEMS ---
_JCC_MNEMS = frozenset({
    "je", "jne", "jg", "jge", "jl", "jle", "ja", "jae", "jb", "jbe",
    "js", "jns", "jo", "jno", "jp", "jnp", "jcxz", "jecxz", "jrcxz",
})


# --- from phase5_straightline.py:_GPR_INFO ---
_GPR_INFO: dict[str, tuple[str, int, str]] = {}


# --- from phase5_straightline.py:_ARG_GPR_ORDER ---
_ARG_GPR_ORDER = ("rcx", "rdx", "r8", "r9")


# --- from phase5_straightline.py:_XMM_NAMES ---
_XMM_NAMES: dict[str, tuple[str, int]] = {}


# --- from phase5_straightline.py:_WRITE_ONLY_OP0 ---
_WRITE_ONLY_OP0 = frozenset({
    "mov", "movabs", "movzx", "movsx", "movsxd", "lea",
    "vmovaps", "vmovups", "vmovdqa", "vmovdqu", "movaps", "movups",
    "movdqa", "movdqu", "vmovq", "movq", "vmovd", "movd",
    "vmovss", "movss", "vmovsd", "movsd",
    "vbroadcastss", "vbroadcastsd", "vpbroadcastd", "vpbroadcastq",
    "sete", "setne", "setz", "setnz", "setb", "setae", "setbe", "seta",
    "setl", "setge", "setle", "setg", "setp", "setnp", "sets", "setns",
})


# --- from phase5_straightline.py:_ZERO_IDIOM_MNEMS ---
_ZERO_IDIOM_MNEMS = frozenset({"xor", "vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor"})


# --- from phase5_cfg_v5_lifter.py:_V5_WRITE_FULL_GPR_MNEMS ---
_V5_WRITE_FULL_GPR_MNEMS: frozenset[str] = _WRITE_FULL_GPR_MNEMS | _V5_EXTRA_WRITE_ONLY_OP0


# --- from phase5_cfg_v5_lifter.py:V5_SSE4A_EXCLUDES ---
V5_SSE4A_EXCLUDES: frozenset[str] = SSE4A_MNEMS - frozenset({"lzcnt"})


# --- from phase5_dag_lifter.py:CMOVCC_MAP ---
CMOVCC_MAP: dict[str, str] = {f"cmov{k}": v for k, v in CC_CANON.items()}


# --- from phase5_dag_lifter.py:JCC_MAP ---
JCC_MAP: dict[str, str] = {f"j{k}": v for k, v in CC_CANON.items()}


# --- from phase5_dag_lifter.py:SETCC_MAP ---
SETCC_MAP: dict[str, str] = {f"set{k}": v for k, v in CC_CANON.items()}


# --- from phase5_dag_lifter.py:SCALAR_F32_MNEMS ---
SCALAR_F32_MNEMS: frozenset[str] = frozenset({
    "movss", "vmovss", "addss", "vaddss", "subss", "vsubss", "mulss", "vmulss", "divss", "vdivss",
    "minss", "vminss", "maxss", "vmaxss", "sqrtss", "vsqrtss", "rsqrtss", "vrsqrtss", "rcpss", "vrcpss",
    "ucomiss", "vucomiss", "comiss", "vcomiss", "cmpss", "vcmpss", "roundss", "vroundss",
    "cvtss2sd", "vcvtss2sd", "cvtss2si", "vcvtss2si", "cvttss2si", "vcvttss2si",
} | {k for k, (suf, _) in VCMP_MNEM_TO_KIND.items() if suf == "ss"} | {m for m in FMA_MNEMS if m.endswith("ss")})


# --- from phase5_dag_lifter.py:SCALAR_F64_MNEMS ---
SCALAR_F64_MNEMS: frozenset[str] = frozenset({
    "movsd", "vmovsd", "addsd", "vaddsd", "subsd", "vsubsd", "mulsd", "vmulsd", "divsd", "vdivsd",
    "minsd", "vminsd", "maxsd", "vmaxsd", "sqrtsd", "vsqrtsd",
    "ucomisd", "vucomisd", "comisd", "vcomisd", "cmpsd", "vcmpsd", "roundsd", "vroundsd",
    "cvtsd2ss", "vcvtsd2ss", "cvtsd2si", "vcvtsd2si", "cvttsd2si", "vcvttsd2si",
} | {k for k, (suf, _) in VCMP_MNEM_TO_KIND.items() if suf == "sd"} | {m for m in FMA_MNEMS if m.endswith("sd")})


# --- from phase5_dag_lifter.py:_IAT_WIN64_SIGS ---
_IAT_WIN64_SIGS: dict[str, tuple[dict[int, str], list[int], list[int]]] = {
    "GetCurrentThreadId": _iat_sig(()),
    "GetCurrentProcessId": _iat_sig(()),
    "GetLastError": _iat_sig(()),
    "strlen": _iat_sig(("u64",)),
    "free": _iat_sig(("u64",)),
    "EnterCriticalSection": _iat_sig(("u64",)),
    "LeaveCriticalSection": _iat_sig(("u64",)),
    "TryEnterCriticalSection": _iat_sig(("u64",)),
    "AcquireSRWLockExclusive": _iat_sig(("u64",)),
    "AcquireSRWLockShared": _iat_sig(("u64",)),
    "ReleaseSRWLockExclusive": _iat_sig(("u64",)),
    "ReleaseSRWLockShared": _iat_sig(("u64",)),
    "TlsGetValue": _iat_sig(("u32",)),
    "CloseHandle": _iat_sig(("u64",)),
    "SetEvent": _iat_sig(("u64",)),
    "ResetEvent": _iat_sig(("u64",)),
    "QueryPerformanceCounter": _iat_sig(("u64",)),
    "XMemFree": _iat_sig(("u64",)),
    "Sleep": _iat_sig(("u32",)),
    "SetLastError": _iat_sig(("u32",)),
    "malloc": _iat_sig(("u64",)),
    "strcmp": _iat_sig(("u64", "u64")),
    "strcpy": _iat_sig(("u64", "u64")),
    "strcat": _iat_sig(("u64", "u64")),
    "strstr": _iat_sig(("u64", "u64")),
    "strchr": _iat_sig(("u64", "u32")),
    "strrchr": _iat_sig(("u64", "u32")),
    "calloc": _iat_sig(("u64", "u64")),
    "realloc": _iat_sig(("u64", "u64")),
    "TlsSetValue": _iat_sig(("u32", "u64")),
    "XMemAlloc": _iat_sig(("u64", "u64")),
    "WaitForSingleObject": _iat_sig(("u64", "u32")),
    "memcpy": _iat_sig(("u64", "u64", "u64")),
    "memmove": _iat_sig(("u64", "u64", "u64")),
    "memcmp": _iat_sig(("u64", "u64", "u64")),
    "strncmp": _iat_sig(("u64", "u64", "u64")),
    "strncpy": _iat_sig(("u64", "u64", "u64")),
    "memset": _iat_sig(("u64", "u32", "u64")),
    "qsort": _iat_sig(("u64", "u64", "u64", "u64")),
    "sinf": _iat_sig(("f32",)),
    "cosf": _iat_sig(("f32",)),
    "tanf": _iat_sig(("f32",)),
    "acosf": _iat_sig(("f32",)),
    "asinf": _iat_sig(("f32",)),
    "atanf": _iat_sig(("f32",)),
    "expf": _iat_sig(("f32",)),
    "exp2f": _iat_sig(("f32",)),
    "logf": _iat_sig(("f32",)),
    "log2f": _iat_sig(("f32",)),
    "log10f": _iat_sig(("f32",)),
    "sqrtf": _iat_sig(("f32",)),
    "floorf": _iat_sig(("f32",)),
    "ceilf": _iat_sig(("f32",)),
    "roundf": _iat_sig(("f32",)),
    "truncf": _iat_sig(("f32",)),
    "fabsf": _iat_sig(("f32",)),
    "fmodf": _iat_sig(("f32", "f32")),
    "powf": _iat_sig(("f32", "f32")),
    "atan2f": _iat_sig(("f32", "f32")),
    "hypotf": _iat_sig(("f32", "f32")),
    "copysignf": _iat_sig(("f32", "f32")),
    "sin": _iat_sig(("f64",)),
    "cos": _iat_sig(("f64",)),
    "tan": _iat_sig(("f64",)),
    "acos": _iat_sig(("f64",)),
    "asin": _iat_sig(("f64",)),
    "atan": _iat_sig(("f64",)),
    "exp": _iat_sig(("f64",)),
    "exp2": _iat_sig(("f64",)),
    "log": _iat_sig(("f64",)),
    "log2": _iat_sig(("f64",)),
    "log10": _iat_sig(("f64",)),
    "sqrt": _iat_sig(("f64",)),
    "floor": _iat_sig(("f64",)),
    "ceil": _iat_sig(("f64",)),
    "round": _iat_sig(("f64",)),
    "trunc": _iat_sig(("f64",)),
    "fabs": _iat_sig(("f64",)),
    "fmod": _iat_sig(("f64", "f64")),
    "pow": _iat_sig(("f64", "f64")),
    "atan2": _iat_sig(("f64", "f64")),
    "hypot": _iat_sig(("f64", "f64")),
    "copysign": _iat_sig(("f64", "f64")),
}


# --- from phase5_dag_lifter.py:_ARG_GPR_SET_4 ---
_ARG_GPR_SET_4 = frozenset(_ARG_GPR_ORDER_4)


# --- from phase5_straightline.py:_ARG_GPR_SET ---
_ARG_GPR_SET = frozenset(_ARG_GPR_ORDER)


# --- from phase5_cfg_lifter.py:_ALL_CTRL_MNEMS ---
_ALL_CTRL_MNEMS: frozenset[str] = frozenset({"call", "jmp", *JCC_MAP.keys()})


# --- from phase5_dag_lifter.py:DAG_SUPPORTED_MNEMS ---
DAG_SUPPORTED_MNEMS: frozenset[str] = frozenset({
    "nop", "endbr64", "ret", "jmp", "call",
    "mov", "movabs", "movzx", "movsx", "movsxd", "xchg", "lea", "push", "pop",
    "cbw", "cwde", "cdqe", "cwd", "cdq", "cqo",
    "cmp", "test", "add", "sub", "adc", "sbb", "inc", "dec", "neg", "not",
    "and", "or", "xor", "andn", "bextr", "blsi", "blsr", "blsmsk",
    "imul", "mul", "div", "idiv",
    "shl", "sal", "shr", "sar", "rol", "ror", "shlx", "shrx", "sarx", "rorx",
    "bt", "bts", "btr", "btc", "bsf", "bsr", "tzcnt", "popcnt", "bswap",
    "shufps", "vshufps", "shufpd", "vshufpd", "pshufd", "vpshufd",
    "pshufhw", "vpshufhw", "pshuflw", "vpshuflw",
    "vpermilps", "vpermilpd",
    "blendps", "vblendps", "blendpd", "vblendpd", "blendvps", "vblendvps",
    "blendvpd", "vblendvpd", "pblendw", "vpblendw", "pblendvb", "vpblendvb", "vpblendd",
    "insertps", "vinsertps", "extractps", "vextractps",
    "pextrb", "vpextrb", "pextrw", "vpextrw", "pextrd", "vpextrd", "pextrq", "vpextrq",
    "pinsrb", "vpinsrb", "pinsrw", "vpinsrw", "pinsrd", "vpinsrd", "pinsrq", "vpinsrq",
    "movmskps", "vmovmskps", "movmskpd", "vmovmskpd", "pmovmskb", "vpmovmskb",
    "dpps", "vdpps", "dppd", "vdppd",
    "pslldq", "vpslldq", "psrldq", "vpsrldq",
    "sqrtss", "vsqrtss", "sqrtps", "vsqrtps", "sqrtsd", "vsqrtsd", "sqrtpd", "vsqrtpd",
    "rsqrtss", "vrsqrtss", "rsqrtps", "vrsqrtps",
    "rcpss", "vrcpss", "rcpps", "vrcpps",
    "ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd",
    "vtestps", "vtestpd", "ptest", "vptest",
    "roundss", "vroundss", "roundps", "vroundps", "roundsd", "vroundsd", "roundpd", "vroundpd",
    "cmpss", "vcmpss", "cmpps", "vcmpps", "cmpsd", "vcmpsd", "cmppd", "vcmppd",
    "cvtsi2ss", "vcvtsi2ss", "cvtsi2sd", "vcvtsi2sd",
    "cvtss2si", "vcvtss2si", "cvttss2si", "vcvttss2si",
    "cvtsd2si", "vcvtsd2si", "cvttsd2si", "vcvttsd2si",
    "cvtss2sd", "vcvtss2sd", "cvtsd2ss", "vcvtsd2ss",
    "cvtdq2ps", "vcvtdq2ps", "cvtps2dq", "vcvtps2dq", "cvttps2dq", "vcvttps2dq",
    "cvtdq2pd", "vcvtdq2pd", "cvtpd2dq", "vcvtpd2dq", "cvttpd2dq", "vcvttpd2dq",
    "cvtps2pd", "vcvtps2pd", "cvtpd2ps", "vcvtpd2ps",
    "pmovzxbw", "vpmovzxbw", "pmovzxbd", "vpmovzxbd", "pmovzxwd", "vpmovzxwd", "pmovzxdq", "vpmovzxdq",
    "pmovsxbw", "vpmovsxbw", "pmovsxbd", "vpmovsxbd", "pmovsxwd", "vpmovsxwd", "pmovsxdq", "vpmovsxdq",
} | set(JCC_MAP) | set(SETCC_MAP) | set(CMOVCC_MAP) | set(VCMP_MNEM_TO_KIND) | SIMD_MOVE_MNEMS | SIMD_BINOP_PS_PD_MNEMS | FMA_MNEMS)


# --- from phase5_dag_lifter.py:DAG_V2_SUPPORTED_MNEMS ---
DAG_V2_SUPPORTED_MNEMS: frozenset[str] = DAG_SUPPORTED_MNEMS | DAG_V2_EXTRA_MNEMS


# --- from phase5_cfg_lifter.py:CFG_SUPPORTED_MNEMS ---
CFG_SUPPORTED_MNEMS: frozenset[str] = (
    DAG_V2_SUPPORTED_MNEMS
    | frozenset({"int3", "ud2", "pause"})
    | frozenset(_MASKMOV_MNEMS.keys())
)


# --- from phase5_cfg_v5_lifter.py:V5_SUPPORTED_MNEMS ---
V5_SUPPORTED_MNEMS: frozenset[str] = CFG_SUPPORTED_MNEMS | frozenset({"lzcnt", "xchg", "vpsadbw", "psadbw"})


# --- from phase5_cfg_v8_lifter.py:V8_SUPPORTED_MNEMS ---
V8_SUPPORTED_MNEMS: frozenset[str] = V5_SUPPORTED_MNEMS | frozenset({
    "pause", "prefetcht0", "prefetcht1", "prefetchnta",
    "lock btr", "lock bts", "lock btc",
})


# --- from phase5_cfg_v9_lifter.py:V9_SUPPORTED_MNEMS ---
V9_SUPPORTED_MNEMS: frozenset[str] = V8_SUPPORTED_MNEMS | frozenset({"vphaddd", "phaddd", "prefetchw", "clwb"})


__all__ = ['_is_writable_rva', '_DAG_CALLER_SAVED_GPRS', 'VCMP_PRED_MAP', 'annotations', 'Counter', 'defaultdict', 'deque', 'ProcessPoolExecutor', 'ThreadPoolExecutor', 'as_completed', 'dataclass', 'field', 'Path', 'Any', 'Callable', 'CS_ARCH_X86', 'CS_MODE_64', 'Cs', 'X86_OP_IMM', 'X86_OP_MEM', 'X86_OP_REG', 'X86_REG_GS', 'X86_REG_RIP', 'DEFAULT_MXCSR_OR', 'RUNTIME_INCLUDE_DIR', 'get_active_config', '_cfg_chkstk_rvas', 'get_default_db', 'get_sandbox_layout', 'StagedLedger', 'MutantSpec', 'generate_auto_mutants', 'MOCK_SLOT_STRIDE', 'PeContext', 'RelocatedCoff', 'Win64Double', 'Win64Float', 'Win64Mock', 'Win64MockV2', 'Win64Sandbox', 'Win64Vec4f', 'check_norm_asm_match', 'compile_win64_obj', 'diff_win64_fast', 'is_writable_rva', 'parse_and_relocate_coff', 'pe_func_sha256', 'rva_to_off', '_STUB_MEMCPY', '_STUB_MEMSET', '_get_pe_iat_map', '_get_pe_tls_index_rva', 'Win64SandboxV4', 'Win64SandboxV3', 'Win64RosettaSandboxV2', 'Win64RosettaSandbox', 'diff_win64_fast_v2', 'diff_win64_fast_v1', 'VERIFIED_STATUSES', 'get_default_exe', '_v9_header_path', '_v7_header_path', 'get_chkstk_rvas', 'get_image_base', 'get_chkstk_vas', 'get_heap_base', 'get_cov_va', 'get_mock_vtable_va', 'get_mock_stub_base', 'get_tls_ptrs_base', 'get_tls_block0_base', 'get_guest_stack_base', 'get_guest_stack_size', 'get_guest_rsp_init', 'get_guest_entry_rsp', 'get_node_bases', 'get_node_vas', 'get_leaf_node_base', 'get_leaf_node_va', 'get_deep_heap_ptr_base', 'get_ow_range_ptr_base', 'get_tls_rich_ptr_base', 'is_known_sandbox_or_pe_va', 'is_pe_va', '_resolve_root_path', '_MD_DETAIL', 'read_rdata_hint', 'V5_COV_BYTES', '_CFG_COV_IF_RE', '_VEX_SCALAR_UPPER_MERGE', '_WRITE_ONLY_RAX_OPS', '_CFG_CS_DETAIL', '_MASKMOV_MNEMS', '_WRITE_FULL_GPR_MNEMS', '_PARITY_JCCS', '_V10_JCC_TAIL_IF_RE', '_VPINSR_EXTRACT_DEAD_HI_MNEMS', '_NEG_CC', '_FLAGS_PRESERVING_EXACT', '_FLAGS_CLOBBERING_SIMD', '_V5_EXTRA_WRITE_ONLY_OP0', '_CTYPE_MAP', '_FLAG_PRESERVING_MNEMS', '_V9_FMA3_RE', '_V9_SCALAR_SS_WRITES', '_V9_SCALAR_SD_WRITES', '_V9_VEC_REG_COPY_MNEMS', '_V9_ZERO_IDIOM_MNEMS', '_V9_COMM_FP_REWRITES', '_JTBL_ARM_TAG_RE', '_V9_MAX_FRAME_BYTES', 'COV_BYTES', 'SSE4A_MNEMS', 'GPR_TABLE', 'CALLER_SAVED_GPRS', 'CALLEE_SAVED_GPRS', 'XMM_TABLE', 'YMM_TABLE', 'CC_CANON', 'VCMP_MNEM_TO_KIND', 'UINT_TYPES', 'SINT_TYPES', 'SIMD_MOVE_MNEMS', 'SIMD_BINOP_PS_PD_MNEMS', 'FMA_MNEMS', 'DAG_V2_EXTRA_MNEMS', '_SCALAR_COMPAT_F32_MNEMS', '_SCALAR_COMPAT_F64_MNEMS', '_SCALAR_FALSE_DEP_OP1_MNEMS', '_INT_KIND_TO_W', '_W_TO_INT_KIND', '_iat_sig', '_resolve_iat_thunk', '_ARG_GPR_ORDER_4', '_WRITE_ONLY_OP0_2OP', '_u64_lit', '_sext64', '_pe_image_contains', 'MOCK_VTABLE_LEN_QWORDS', 'ICALL_SLOT_BASE', 'ICALL_VTBL_SLOTS', 'ICALL_OVERFLOW_SLOT', 'ICALL_FNPTR_SLOT_BASE', 'ICALL_MAX_SLOTS', '_stub_va', '_vtable_slot_for_disp', '_looks_like_jtbl_jmp', '_MOCK_VTABLE_BYTES', '_get_mock_vtable_bytes', '_JCC_MNEMS', '_GPR_INFO', '_ARG_GPR_ORDER', '_XMM_NAMES', '_WRITE_ONLY_OP0', '_ZERO_IDIOM_MNEMS', '_V5_WRITE_FULL_GPR_MNEMS', 'V5_SSE4A_EXCLUDES', 'CMOVCC_MAP', 'JCC_MAP', 'SETCC_MAP', 'SCALAR_F32_MNEMS', 'SCALAR_F64_MNEMS', '_IAT_WIN64_SIGS', '_ARG_GPR_SET_4', '_ARG_GPR_SET', '_ALL_CTRL_MNEMS', 'DAG_SUPPORTED_MNEMS', 'DAG_V2_SUPPORTED_MNEMS', 'CFG_SUPPORTED_MNEMS', 'V5_SUPPORTED_MNEMS', 'V8_SUPPORTED_MNEMS', 'V9_SUPPORTED_MNEMS']
