"""x64match.lifter (extracted & binary-agnostic)."""


from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import math
import multiprocessing as mp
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

from x64match.support.abi import (
    _ARG_GPR_ORDER_4, _ARG_GPR_SET_4, CALLEE_SAVED_GPRS, CALLER_SAVED_GPRS, _CFG_COV_IF_RE, _FLAG_PRESERVING_MNEMS,
    FMA_MNEMS, get_chkstk_rvas, get_cov_va, get_image_base, GPR_TABLE, _IAT_WIN64_SIGS, ICALL_FNPTR_SLOT_BASE,
    _INT_KIND_TO_W, is_pe_va, JCC_MAP, _JTBL_ARM_TAG_RE, _looks_like_jtbl_jmp, _PARITY_JCCS, _resolve_iat_thunk,
    _resolve_root_path, _SCALAR_COMPAT_F32_MNEMS, _SCALAR_COMPAT_F64_MNEMS, _SCALAR_FALSE_DEP_OP1_MNEMS, _sext64,
    _u64_lit, UINT_TYPES, _V10_JCC_TAIL_IF_RE, _V5_EXTRA_WRITE_ONLY_OP0, V5_SSE4A_EXCLUDES, _V5_WRITE_FULL_GPR_MNEMS,
    V9_SUPPORTED_MNEMS, _vtable_slot_for_disp, _W_TO_INT_KIND, _WRITE_ONLY_OP0_2OP, _WRITE_ONLY_RAX_OPS, XMM_TABLE,
    YMM_TABLE,
)
from x64match.support.cfg_types import (
    BasicBlock, _BlockFlowState, _CfgPeProxy, _clone_flow_state, DagLiftedFunc, LiftError, _merge_ext_sigs,
    _merge_flow_states, _merge_w_dicts, _merge_xmm_w_dicts, _RetryEntryXmm, _RetryForceXmmCallee, _RetrySelfSig,
)
from x64match.support.seeding import (
    extract_v6_seeds,
)
from x64match.support.translators import (
    _build_v9_enriched_rec, check_v10_hygiene, _collect_v10_exclusions, _collect_v10_predirty_vas, _disasm_insns_v9,
    _extract_jtbl_disc_hint, _extract_v9_mutants, _filter_swisstable_dead_skip_empty_v13, _get_v9_worker_ctx,
    _is_flags_preserving_mnem, _pack_compatible_chunks, _prune_same_flags_dead_edges_v13, _render_v5_cpp,
    resolve_chunk_src_path, _rss_mb, _V13Translator,
)
from x64match.concolic import V23_COV_BYTES, materialize_v22_case, synthesize_v22_concolic_cases
from x64match.smt_prover import (
    _WORKER_STATE,
    _extra_callee_saved_xmm_reads_v11,
    _worker_init,
    _worker_prove_one,
    prove_chunk_smt_cfg,
)
_smt_v13_worker_init = _worker_init
_smt_v13_worker_prove_one = _worker_prove_one
prove_chunk_smt_cfg_v13 = prove_chunk_smt_cfg
_ws13 = _WORKER_STATE
_v10_looks_like_jtbl_jmp = _looks_like_jtbl_jmp
_DAG_CALLER_SAVED_GPRS = CALLER_SAVED_GPRS



"""Phase 5X V23 High-Yield Lifter & Verifier (`win64_v22`, `phase5_v22_concolic`, `win64_sandbox_v4`).

Strictly isolated from Wave 1-20 files (`v1..v13`, `win64_sandbox_v3.cpp`, `verify_win64_v3.py`,
`verify_smt_cfg_v12.py`). Extends `_V13Translator` and V13 CFG pruning with 7 targeted upgrades:
1. `inspect_callee_arity_v20`: fixes phantom `s4..s15` on `__chkstk`/`alloca`/`and rsp` callees
   and detects Win64 varargs (`formatf`/`snprintf`) callees for trailing clobbered arg omission.
2. 64-byte stack congruence (`alignas(64) uint8_t stk[...]`, `FRAME_LO % 64 == 8`) + `and reg, -16/-32/-64`
   on `stk_alias` pointers.
3. Narrow callee-saved copy propagation (`mov r32/r64, r32/r64` inheriting width `1/2`, narrow 8/16b
   writes on unread/non-entry/clobbered GPRs) + `k in ("u64", "u32")` call narrowing + narrow icall args.
4. `max(prev_l, wlen)` (capped 256) for `post_call_out_masks` and `icall_out_masks`.
5. V12 `stk_partial_upper_escape` regression fix (`ret`, `call`, `icall`).
6. Dynamic `alloca` (`sub rsp, rax`) with `rbp` frame pointer (`r_rsp`, `ALLOCA_RESERVE = 65536`).
7. `indirect_stack_mem_idx` (stack index with `scale == 1` & dynamic tainted base), `ret_stack_tainted`
   (pointer diff `sub` + tentative `none` return), and `mfence`/`sfence`/`lfence` CFG whitelist.
"""

materialize_v22_case = materialize_v22_case
synthesize_v23_concolic_cases = synthesize_v22_concolic_cases
materialize_v23_case = materialize_v22_case

materialize_v19_case = materialize_v22_case

materialize_v15_case = materialize_v22_case

V23_SSE4A_EXCLUDES: frozenset[str] = frozenset(V5_SSE4A_EXCLUDES) - {"insertq"}

V23_SSE4A_EXCLUDES: frozenset[str] = frozenset(V5_SSE4A_EXCLUDES) - {"insertq"}
V20_SUPPORTED_MNEMS: frozenset[str] = frozenset(V9_SUPPORTED_MNEMS) | {
    "mfence",
    "sfence",
    "lfence",
    "vzeroupper",
    "vmovntps",
    "movntps",
    "vmovntpd",
    "movntpd",
    "vmovntdq",
    "movntdq",
    "movnti",
    "vpmaddwd",
    "pmaddwd",
    "vpalignr",
    "palignr",
    "insertq",
    "lock cmpxchg16b",
    "cmpxchg16b",
    "pabsd",
    "vpabsd",
    "pabsw",
    "vpabsw",
    "pabsb",
    "vpabsb",
    "pmulhuw",
    "vpmulhuw",
    "phaddw",
    "vphaddw",
    "psubusw",
    "vpsubusw",
    "psubusb",
    "vpsubusb",
    "psubsb",
    "vpsubsb",
    "psubsw",
    "vpsubsw",
    "paddusb",
    "vpaddusb",
    "paddusw",
    "vpaddusw",
    "paddsb",
    "vpaddsb",
    "paddsw",
    "vpaddsw",
    "phsubd",
    "vphsubd",
    "pmuldq",
    "vpmuldq",
    "phminposuw",
    "vphminposuw",
    "aesimc",
    "vaesimc",
    "clzero",
    "cpuid",
    "xgetbv",
    "vstmxcsr",
    "vldmxcsr",
}

_ALLOCA_RESERVE_BYTES = 65536
_V9_MAX_FRAME_BYTES = 524288
_V20_MAX_ALLOCA_FRAME = 524288

_V23_IAT_WIN64_XMM_RET: frozenset[str] = frozenset({
    "acos", "acosf", "asin", "asinf", "atan", "atan2", "atan2f", "atanf",
    "cbrt", "cbrtf", "ceil", "ceilf", "copysign", "copysignf", "cos", "cosf",
    "erf", "erff", "exp", "exp2", "exp2f", "expf", "fabs", "fabsf",
    "floor", "floorf", "fmod", "fmodf", "frexp", "hypot", "hypotf",
    "ldexp", "ldexpf", "log", "log10", "log10f", "log2", "log2f", "logf",
    "modf", "modff", "nextafterf", "nexttowardf", "pow", "powf",
    "remainderf", "round", "roundf", "sin", "sinf", "sinh", "sinhf",
    "sqrt", "sqrtf", "tan", "tanf", "tanh", "tanhf", "trunc", "truncf",
    "atof", "strtod", "strtof",
})

_V23_IAT_WIN64_SIGS: dict[str, tuple[dict[int, str], list[int], list[int]]] = dict(_IAT_WIN64_SIGS)

_V23_IAT_WIN64_SIGS.update({
    "cbrtf": ({0: "f32"}, [], [0]),
    "erff": ({0: "f32"}, [], [0]),
    "sinhf": ({0: "f32"}, [], [0]),
    "tanhf": ({0: "f32"}, [], [0]),
    "cbrt": ({0: "f64"}, [], [0]),
    "erf": ({0: "f64"}, [], [0]),
    "sinh": ({0: "f64"}, [], [0]),
    "tanh": ({0: "f64"}, [], [0]),
    "remainderf": ({0: "f32", 1: "f32"}, [], [0, 1]),
    "nextafterf": ({0: "f32", 1: "f32"}, [], [0, 1]),
    "nexttowardf": ({0: "f32", 1: "f64"}, [], [0, 1]),
    "modff": ({0: "f32", 1: "u64"}, [1], [0]),
    "modf": ({0: "f64", 1: "u64"}, [1], [0]),
    "lroundf": ({0: "f32"}, [], [0]),
    "frexp": ({0: "f64", 1: "u64"}, [1], [0]),
    "ApuIsVirtualAddressValid": ({0: "u64", 1: "u32"}, [0, 1], []),
    "ReleaseSemaphore": ({0: "u64", 1: "u32", 2: "u64"}, [0, 1, 2], []),
    "AcpHalAllocateShapeContexts": ({0: "u64"}, [0], []),
    "AcpHalCreate": ({0: "u64"}, [0], []),
    "ApuMapVirtualAddress": ({0: "u64"}, [0], []),
    "frexpf": ({0: "f32", 1: "u64"}, [1], [0]),
    "ldexp": ({0: "f64", 1: "u32"}, [1], [0]),
    "ldexpf": ({0: "f32", 1: "u32"}, [1], [0]),
    "atof": ({0: "u64"}, [0], []),
    "strtod": ({0: "u64", 1: "u64"}, [0, 1], []),
    "strtof": ({0: "u64", 1: "u64"}, [0, 1], []),
    "XMemVirtualAlloc": ({0: "u64", 1: "u64", 2: "u32", 3: "u32", 4: "u32"}, [0, 1, 2, 3, 4], []),
    "XMemAllocatePhysicalPages": ({0: "u64", 1: "u64", 2: "u64"}, [0, 1, 2], []),
    "XMemMapPhysicalPages": ({0: "u64", 1: "u64", 2: "u64"}, [0, 1, 2], []),
    "XMemFreePhysicalPages": ({0: "u64", 1: "u64"}, [0, 1], []),
    "XMemGetWorkingSetStatistics": ({0: "u32", 1: "u64"}, [0, 1], []),
    "XMemIsToolsMemAvailable": ({}, [], []),
    "XMemMapPhysicalPagesScatter": ({0: "u64", 1: "u64", 2: "u64"}, [0, 1, 2], []),
    "XMemTransferMemory": ({0: "u32", 1: "u64"}, [0, 1], []),
    "XMemAllocDefault": ({0: "u64", 1: "u64"}, [0, 1], []),
    "WS2_32.dll!ord_151": ({0: "u64", 1: "u64"}, [0, 1], []),
    "WS2_32.dll!ord_18": ({0: "u32", 1: "u64", 2: "u64", 3: "u64", 4: "u64"}, [0, 1, 2, 3, 4], []),
    "WS2_32.dll!ord_111": ({}, [], []),
    "memchr": ({0: "u64", 1: "u32", 2: "u64"}, [0, 1, 2], []),
    "wcslen": ({0: "u64"}, [0], []),
    "SetThreadPriority": ({0: "u64", 1: "u32"}, [0, 1], []),
    "longjmp": ({0: "u64", 1: "u32"}, [0, 1], []),
    "_CxxThrowException": ({0: "u64", 1: "u64"}, [0, 1], []),
    "?_Xlength_error@std@@YAXPEBD@Z": ({0: "u64"}, [0], []),
    "?_Xbad_function_call@std@@YAXXZ": ({}, [], []),
    "?_Xout_of_range@std@@YAXPEBD@Z": ({0: "u64"}, [0], []),
    "?_Xinvalid_argument@std@@YAXPEBD@Z": ({0: "u64"}, [0], []),
    "?_Xruntime_error@std@@YAXPEBD@Z": ({0: "u64"}, [0], []),
    "?uncaught_exception@std@@YA_NXZ": ({}, [], []),
    "?_Random_device@std@@YAIXZ": ({}, [], []),
    "_Xtime_get_ticks": ({}, [], []),
    "?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z": ({0: "u8"}, [0], []),
})

check_v23_hygiene = check_v10_hygiene

check_v20_hygiene = check_v10_hygiene


def _ws_root(db_path: Path | None = None) -> Path:
    cfg = get_active_config()
    if cfg is not None:
        return cfg.db_path.parent.parent.resolve()
    if db_path is not None:
        return Path(db_path).resolve().parent.parent
    return Path.cwd().resolve()


def _build_root(db_path: Path | None = None) -> Path:
    cfg = get_active_config()
    if cfg is not None and cfg.build_dir is not None:
        return cfg.build_dir
    return _ws_root(db_path) / "build"
_orig_resolve_iat_thunk = _resolve_iat_thunk
_ORIG_V5_EXTRA_WRITE_ONLY_OP0 = _V5_EXTRA_WRITE_ONLY_OP0
_ORIG_SCALAR_FALSE_DEP_OP1_MNEMS = _SCALAR_FALSE_DEP_OP1_MNEMS
check_v20_hygiene = check_v10_hygiene


def _resolve_iat_thunk(pe: PeContext, rva: int) -> str | None:
    """V32-U3: Follow up to 4 unconditional direct jmp hops before checking IAT thunk."""
    cur = rva
    seen: set[int] = set()
    for _ in range(4):
        if cur in seen:
            break
        seen.add(cur)
        nm = _orig_resolve_iat_thunk(pe, cur)
        if nm is not None:
            return nm
        off = pe.rva_to_off(cur)
        if off is None or off + 5 > len(pe.exe):
            break
        op0 = pe.exe[off]
        if op0 == 0xE9:
            disp = struct.unpack_from("<i", pe.exe, off + 1)[0]
            cur = cur + 5 + disp
        elif op0 == 0xEB and off + 2 <= len(pe.exe):
            disp = struct.unpack_from("<b", pe.exe, off + 1)[0]
            cur = cur + 2 + disp
        else:
            break
    return None


_V5_EXTRA_WRITE_ONLY_OP0: frozenset[str] = _ORIG_V5_EXTRA_WRITE_ONLY_OP0 | frozenset({
    "pshufd", "pshuflw", "pshufhw", "roundps", "roundpd", "aeskeygenassist",
})
_SCALAR_FALSE_DEP_OP1_MNEMS: frozenset[str] = _ORIG_SCALAR_FALSE_DEP_OP1_MNEMS | frozenset({
    "vcvtss2sd", "vcvtsd2ss",
})

_V32_WRITE_ONLY_RAX_OPS: frozenset[str] = _WRITE_ONLY_RAX_OPS | frozenset({
    "movabs",
    "vmovmskpd", "vmovmskps", "vpmovmskb", "movmskpd", "movmskps", "pmovmskb",
    "vpextrb", "vpextrw", "vpextrd", "vpextrq", "pextrb", "pextrw", "pextrd", "pextrq",
    "vcvtss2si", "vcvttss2si", "vcvtsd2si", "vcvttsd2si",
    "cvtss2si", "cvttss2si", "cvtsd2si", "cvttsd2si",
})

_V32_CALLEE_SAVED_SENTINELS: dict[str, str] = {
    "r_rbx": "0x1111111122222222ULL",
    "r_rbp": "0x2222222233333333ULL",
    "r_rdi": "0x3333333344444444ULL",
    "r_rsi": "0x4444444455555555ULL",
    "r_r12": "0x5555555566666666ULL",
    "r_r13": "0x6666666677777777ULL",
    "r_r14": "0x7777777788888888ULL",
    "r_r15": "0x8888888899999999ULL",
}


def _emit_v23_chunk_cpp(
    chunk_path: Path,
    funcs_and_exts: list[tuple[DagLiftedFunc, dict[int, tuple[tuple[str, ...], bool]]]],
    *,
    cov_probe: bool = False,
) -> None:
    """Emit V14 chunk C++ with 64-byte stack alignment (`alignas(64)`) and dynamic `r_rsp` decls."""
    dfs = [df for df, _exts in funcs_and_exts]
    merged_ext = _merge_ext_sigs(dfs)
    assert merged_ext is not None, "Incompatible ext_callees in V14 chunk"
    body_blocks: list[str] = []
    for df in dfs:
        df_emit = dataclasses.replace(df, ret_kind="xmm0_bits") if df.ret_kind in ("f32", "f64") else df
        fn_cpp = _render_v5_cpp(df_emit, merged_ext, cov_probe=False)
        if "x64match::phase5_dag::div64_step(" in fn_cpp or "x64match::phase5_dag::idiv64_step(" in fn_cpp:
            fn_cpp = fn_cpp.replace("x64match::phase5_dag::div64_step(", "v23_div64_step(")
            fn_cpp = fn_cpp.replace("x64match::phase5_dag::idiv64_step(", "v23_idiv64_step(")
        for _cs_reg, _cs_val in _V32_CALLEE_SAVED_SENTINELS.items():
            fn_cpp = fn_cpp.replace(
                f"uint64_t {_cs_reg} = 0ULL; (void){_cs_reg};",
                f"uint64_t {_cs_reg} = {_cs_val}; (void){_cs_reg};",
            )
        for _cs_xi in range(6, 16):
            fn_cpp = fn_cpp.replace(
                f"__m128i x_{_cs_xi} = _mm_setzero_si128(); (void)x_{_cs_xi};",
                f"__m128i x_{_cs_xi} = _mm_set_epi64x(0x5A5AA5A55A5AA5A5LL, static_cast<long long>(0xA5A55A5AA5A55A5AULL)); (void)x_{_cs_xi};",
            )
        fn_cpp = re.sub(
            r"\b0x(14[0-9a-fA-F]{14})ULL\b",
            lambda _mh: f"((static_cast<uint64_t>(0x{_mh.group(1)[:8]}U) << 32) | 0x{_mh.group(1)[8:]}ULL)",
            fn_cpp,
        )
        fn_cpp = fn_cpp.replace("alignas(16) uint8_t stk[", "alignas(64) uint8_t stk[")
        pad_g = int(getattr(df, "_v20_pad_stk_guard", 0))
        if pad_g > 0:
            fn_cpp = re.sub(
                r"alignas\(64\) uint8_t stk\[(\d+)\]",
                lambda m_stk: f"alignas(64) uint8_t stk[{int(m_stk.group(1)) + pad_g}]",
                fn_cpp,
                count=1,
            )
        if getattr(df, "_v31_align_256", False):
            fn_cpp = fn_cpp.replace("alignas(64) uint8_t stk[", "alignas(256) uint8_t stk[", 1)
        elif getattr(df, "_v30_align128", False):
            fn_cpp = fn_cpp.replace("alignas(64) uint8_t stk[", "alignas(128) uint8_t stk[", 1)
        if getattr(df, "_v15_has_dynamic_alloca", False):
            fn_cpp = fn_cpp.replace(
                "    const uint64_t stk_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stk)); (void)stk_base;",
                "    const uint64_t stk_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stk)); (void)stk_base;\n"
                "    uint64_t r_rsp = (stk_base + static_cast<uint64_t>(static_cast<int64_t>(0LL) - FRAME_LO)); (void)r_rsp;",
                1,
            )
            if getattr(df, "stack_reloc", None) and "{ const uint64_t __alloca_sz =" in fn_cpp:
                fn_cpp = fn_cpp.replace(
                    "{ const uint64_t __alloca_sz =",
                    "{ x64match::phase5_dag::write_mem<uint64_t>(r_rsp - 8ULL, 0ULL); const uint64_t __alloca_sz =",
                )
        sw_indices = sorted({int(m_s) for m_s in re.findall(r"\bjtbl_idx_(\d+)\b", fn_cpp)})
        fn_lines = fn_cpp.splitlines()
        if sw_indices and fn_lines:
            decl_lines = [f"    uint32_t jtbl_idx_{si} = 0U; (void)jtbl_idx_{si};" for si in sw_indices]
            fn_lines = [fn_lines[0]] + decl_lines + fn_lines[1:]
        rec_arena = getattr(df, "_v23_rec_arena", None)
        wrapper_block: str | None = None
        if rec_arena is not None and fn_lines:
            max_depth_r, reserve_r, call_strides_r = rec_arena
            m_hdr = re.match(
                r'^extern "C" ((?:__m128|uint64_t)\s+(?:__vectorcall\s+)?)([A-Za-z0-9_]+)\(([^)]*)\)\s+noexcept\s*\{$',
                fn_lines[0],
            )
            assert m_hdr is not None, f"Unexpected rec header: {fn_lines[0]}"
            ret_pfx_r, sym_r, params_r = m_hdr.group(1), m_hdr.group(2), m_hdr.group(3).strip()
            rec_params_r = (
                "uint64_t _v23_stk_base, uint32_t _v23_depth"
                if (not params_r or params_r == "void")
                else f"{params_r}, uint64_t _v23_stk_base, uint32_t _v23_depth"
            )
            arg_names_r = [f"a{i}" for i in range(len(df.param_kinds))]
            zero_ret_r = "_mm_setzero_ps()" if ret_pfx_r.startswith("__m128") else "0ULL"
            fn_lines[0] = f"static {ret_pfx_r}{sym_r}_rec({rec_params_r}) noexcept {{"
            stk_sz_r = 0
            stk_line_idx = -1
            for li_r, ln_r in enumerate(fn_lines):
                m_stk_sz = re.match(r'^\s*alignas\(64\)\s+uint8_t\s+stk\[(\d+)\]\{\};$', ln_r)
                if m_stk_sz:
                    stk_sz_r = int(m_stk_sz.group(1))
                    stk_line_idx = li_r
                    break
            assert stk_line_idx >= 0 and stk_sz_r > 0, f"Missing stk decl in {sym_r}"
            new_fn_lines: list[str] = []
            depth_guard_inserted = False
            pat_self_call = re.compile(rf"\bc_ret_(\d+)\s*=\s*{re.escape(sym_r)}\(")
            for li_r, ln_r in enumerate(fn_lines):
                if li_r == stk_line_idx:
                    ln_r = "    const uint64_t stk_base = _v23_stk_base; (void)stk_base;"
                    new_fn_lines.append(ln_r)
                    continue
                if "reinterpret_cast<uintptr_t>(stk)" in ln_r:
                    continue
                if not depth_guard_inserted and li_r >= 1 and not ln_r.lstrip().startswith("(void)a") and "uint32_t jtbl_idx_" not in ln_r:
                    new_fn_lines.append(f"    if (_v23_depth >= {max_depth_r}U) return {zero_ret_r};")
                    depth_guard_inserted = True
                m_sc = pat_self_call.search(ln_r)
                if m_sc:
                    out_ln_parts: list[str] = []
                    pos_s = 0
                    while True:
                        m_sc2 = pat_self_call.search(ln_r, pos_s)
                        if m_sc2 is None:
                            out_ln_parts.append(ln_r[pos_s:])
                            break
                        cid_r = int(m_sc2.group(1))
                        open_p = m_sc2.end() - 1
                        depth_p = 0
                        close_p = -1
                        for pi_r in range(open_p, len(ln_r)):
                            ch_r = ln_r[pi_r]
                            if ch_r == "(":
                                depth_p += 1
                            elif ch_r == ")":
                                depth_p -= 1
                                if depth_p == 0:
                                    close_p = pi_r
                                    break
                        if close_p > open_p and cid_r in call_strides_r:
                            stride_r = call_strides_r[cid_r]
                            inner_args = ln_r[open_p + 1 : close_p].strip()
                            extra_args = f"_v23_stk_base - {stride_r}ULL, _v23_depth + 1U"
                            call_args_new = extra_args if not inner_args else f"{inner_args}, {extra_args}"
                            eq_pos = m_sc2.start()
                            prefix_c = ln_r[pos_s:eq_pos] + f"c_ret_{cid_r} = {sym_r}_rec({call_args_new})"
                            out_ln_parts.append(prefix_c)
                            pos_s = close_p + 1
                        else:
                            out_ln_parts.append(ln_r[pos_s : m_sc2.end()])
                            pos_s = m_sc2.end()
                    ln_r = "".join(out_ln_parts)
                new_fn_lines.append(ln_r)
            if not depth_guard_inserted:
                new_fn_lines.insert(1, f"    if (_v23_depth >= {max_depth_r}U) return {zero_ret_r};")
            fn_lines = new_fn_lines
            wrap_args = ", ".join(
                arg_names_r + [f"static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stk + {reserve_r}))", "0U"]
            )
            wrapper_block = "\n".join([
                f'extern "C" {ret_pfx_r}{sym_r}({params_r}) noexcept {{',
                f"    alignas(64) uint8_t stk[{reserve_r + stk_sz_r}]{{}};",
                f"    return {sym_r}_rec({wrap_args});",
                "}",
            ])
        arm_cov_base = 2 * df.branch_count
        max_br = min(V23_COV_BYTES // 2, df.branch_count)
        br_idx = 0
        out_lines: list[str] = []
        for ln in fn_lines:
            if cov_probe:
                m_if = _CFG_COV_IF_RE.match(ln) or _V10_JCC_TAIL_IF_RE.match(ln)
                if m_if and br_idx < max_br:
                    ln = (
                        f"    {{ const bool _bc = {m_if.group(1)}; "
                        f"*reinterpret_cast<volatile uint8_t*>(static_cast<uintptr_t>({get_cov_va()}ULL + {br_idx * 2}ULL + (_bc ? 1ULL : 0ULL))) = 1U; "
                        f"if (_bc) {m_if.group(2)} }}"
                    )
                    br_idx += 1
                elif "__JTBL_ARM_" in ln:
                    def _rep_arm(m_a: re.Match[str]) -> str:
                        slot = arm_cov_base + int(m_a.group(1))
                        if slot < V23_COV_BYTES:
                            return f"*reinterpret_cast<volatile uint8_t*>(static_cast<uintptr_t>({get_cov_va()}ULL + {slot}ULL)) = 1U;"
                        return ""
                    ln = _JTBL_ARM_TAG_RE.sub(_rep_arm, ln)
            elif "__JTBL_ARM_" in ln:
                ln = _JTBL_ARM_TAG_RE.sub("", ln)
            out_lines.append(ln)
        fn_cpp = "\n".join(out_lines)
        if (
            not getattr(df, "_v8_uninit_stk_relax", False)
            and not getattr(df, "stack_reloc", None)
            and not getattr(df, "_v15_has_dynamic_alloca", False)
        ):
            fn_cpp = re.sub(r"(alignas\((?:16|64)\)\s+uint8_t\s+stk\[\d+\])\{\};", r"\1;", fn_cpp)
        if wrapper_block is not None:
            fn_cpp = fn_cpp + "\n" + wrapper_block
        elif getattr(df, "_v30_dyn_rec_arena", False):
            m_hdr_d = re.match(
                r'^extern "C" ((?:__m128|uint64_t)\s+(?:__vectorcall\s+)?)([A-Za-z0-9_]+)\(([^)]*)\)\s+noexcept\s*\{',
                fn_cpp,
                re.MULTILINE,
            )
            assert m_hdr_d is not None, f"Unexpected dyn rec header for 0x{df.rva:08x}"
            ret_pfx_d, sym_d, params_d = m_hdr_d.group(1), m_hdr_d.group(2), m_hdr_d.group(3).strip()
            rec_params_d = (
                "uint64_t _v23_stk_base, uint64_t _v23_arena_lo, uint32_t _v23_depth"
                if (not params_d or params_d == "void")
                else f"{params_d}, uint64_t _v23_stk_base, uint64_t _v23_arena_lo, uint32_t _v23_depth"
            )
            arg_names_d = [f"a{i}" for i in range(len(df.param_kinds))]
            zero_ret_d = "_mm_setzero_ps()" if ret_pfx_d.startswith("__m128") else "0ULL"
            rec_hdr_d = (
                f"static {ret_pfx_d}{sym_d}_rec({rec_params_d}) noexcept {{\n"
                f"    if (_v23_depth >= 32U || _v23_stk_base < _v23_arena_lo) return {zero_ret_d};"
            )
            fn_cpp = fn_cpp[: m_hdr_d.start()] + rec_hdr_d + fn_cpp[m_hdr_d.end() :]
            m_stk_d = re.search(
                r'^    alignas\((?:64|128)\) uint8_t stk\[\d+\]\{\};\n    const uint64_t stk_base = static_cast<uint64_t>\(reinterpret_cast<uintptr_t>\(stk\)\); \(void\)stk_base;$',
                fn_cpp,
                re.MULTILINE,
            )
            assert m_stk_d is not None, f"stk decl not found in dyn rec {sym_d}"
            _r_rsp_fb = "" if getattr(df, "_v15_has_dynamic_alloca", False) else f"\n    uint64_t r_rsp = (stk_base + static_cast<uint64_t>(static_cast<int64_t>({-df.frame_bytes}LL) - FRAME_LO)); (void)r_rsp;"
            fn_cpp = fn_cpp[: m_stk_d.start()] + "    const uint64_t stk_base = _v23_stk_base; (void)stk_base;" + _r_rsp_fb + fn_cpp[m_stk_d.end() :]
            pat_sc_d = re.compile(rf"\b{re.escape(sym_d)}\(")
            out_d: list[str] = []
            pos_d = 0
            while True:
                m_sd = pat_sc_d.search(fn_cpp, pos_d)
                if not m_sd:
                    out_d.append(fn_cpp[pos_d:])
                    break
                out_d.append(fn_cpp[pos_d : m_sd.start()])
                open_pd = m_sd.end() - 1
                dep_d = 0
                close_pd = -1
                for kp_d in range(open_pd, len(fn_cpp)):
                    ch_d = fn_cpp[kp_d]
                    if ch_d == "(":
                        dep_d += 1
                    elif ch_d == ")":
                        dep_d -= 1
                        if dep_d == 0:
                            close_pd = kp_d
                            break
                assert close_pd > open_pd, f"Unbalanced call in dyn rec {sym_d}"
                inner_d = fn_cpp[open_pd + 1 : close_pd].strip()
                extra_d = "(r_rsp - 8ULL) + static_cast<uint64_t>(FRAME_LO), _v23_arena_lo, _v23_depth + 1U"
                new_inner_d = f"{inner_d}, {extra_d}" if inner_d else extra_d
                out_d.append(f"{sym_d}_rec({new_inner_d})")
                pos_d = close_pd + 1
            fn_cpp = "".join(out_d)
            pad_gd = int(getattr(df, "_v20_pad_stk_guard", 256))
            top_span_d = max(64, ((df.frame_bytes + pad_gd + 63) // 64) * 64)
            call_pfx_d = "" if not arg_names_d else (", ".join(arg_names_d) + ", ")
            align_d = 256 if getattr(df, "_v31_align_256", False) else (128 if getattr(df, "_v30_align128", False) else 64)
            fn_cpp = fn_cpp + "\n" + "\n".join([
                m_hdr_d.group(0),
                f"    alignas({align_d}) uint8_t arena[524288]{{}};",
                "    const uint64_t arena_lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arena));",
                f"    const uint64_t top_stk_base = arena_lo + sizeof(arena) - {top_span_d}ULL;",
                f"    return {sym_d}_rec({call_pfx_d}top_stk_base, arena_lo, 0U);",
                "}",
            ])
        body_blocks.append(fn_cpp)

    body_joined = "\n".join(body_blocks)
    ext_lines: list[str] = []
    for erva, (pks, rxmm) in sorted(merged_ext.items()):
        if f"w64_ext_{erva:08x}" not in body_joined:
            continue
        ret_t = "__m128" if rxmm else "uint64_t"
        ptypes = ", ".join(
            {
                "u64": "uint64_t",
                "u32": "uint32_t",
                "u16": "uint16_t",
                "u8": "uint8_t",
                "f32": "float",
                "f64": "double",
                "f128": "__m128",
            }[p]
            for p in pks
        ) if pks else "void"
        macro = "X64M_EXTERN_FUNC_VCALL" if ("f128" in pks) else "X64M_EXTERN_FUNC"
        ext_lines.append(f"{macro}({ret_t}, w64_ext_{erva:08x}, {erva:08x}, {ptypes});")

    div_helpers: list[str] = []
    if "v23_div64_step(" in body_joined or "v23_idiv64_step(" in body_joined:
        div_helpers = [
            "[[maybe_unused]] static inline uint64_t v23_div64_step(uint64_t lo, uint64_t hi, uint64_t divisor, uint64_t& rem_out) noexcept {",
            "    if (hi == 0) { rem_out = lo % divisor; return lo / divisor; }",
            "    uint64_t q = 0, r = hi % divisor;",
            "    for (int i = 63; i >= 0; --i) {",
            "        const uint64_t msb = r >> 63;",
            "        r = (r << 1) | ((lo >> i) & 1ULL);",
            "        if (msb || r >= divisor) { r -= divisor; q |= (1ULL << i); }",
            "    }",
            "    rem_out = r;",
            "    return q;",
            "}",
            "[[maybe_unused]] static inline uint64_t v23_idiv64_step(uint64_t lo, uint64_t hi, int64_t divisor, uint64_t& rem_out) noexcept {",
            "    const bool neg_n = static_cast<int64_t>(hi) < 0;",
            "    const bool neg_d = divisor < 0;",
            "    uint64_t alo = lo, ahi = hi;",
            "    if (neg_n) { alo = (~lo) + 1ULL; ahi = (~hi) + (alo == 0 ? 1ULL : 0ULL); }",
            "    const uint64_t ad = neg_d ? (0ULL - static_cast<uint64_t>(divisor)) : static_cast<uint64_t>(divisor);",
            "    uint64_t urem = 0;",
            "    uint64_t uq = v23_div64_step(alo, ahi, ad, urem);",
            "    rem_out = neg_n ? (0ULL - urem) : urem;",
            "    return (neg_n != neg_d) ? (0ULL - uq) : uq;",
            "}",
            "",
        ]
    if "v23_insertq_imm(" in body_joined or "v23_insertq_reg(" in body_joined:
        div_helpers.extend([
            "[[maybe_unused]] static inline __m128i v23_insertq_imm(__m128i dst, __m128i src, uint32_t len_imm, uint32_t idx_imm) noexcept {",
            "    uint64_t d_lo = static_cast<uint64_t>(_mm_cvtsi128_si64(dst));",
            "    const uint64_t d_hi = static_cast<uint64_t>(_mm_extract_epi64(dst, 1));",
            "    const uint64_t s_lo = static_cast<uint64_t>(_mm_cvtsi128_si64(src));",
            "    const uint32_t width = len_imm & 0x3FU;",
            "    const uint32_t sh = idx_imm & 0x3FU;",
            "    const uint64_t mask = (width == 0U) ? ~0ULL : ((1ULL << width) - 1ULL);",
            "    d_lo = (d_lo & ~(mask << sh)) | ((s_lo & mask) << sh);",
            "    return _mm_set_epi64x(static_cast<long long>(d_hi), static_cast<long long>(d_lo));",
            "}",
            "[[maybe_unused]] static inline __m128i v23_insertq_reg(__m128i dst, __m128i src) noexcept {",
            "    const uint64_t s_hi = static_cast<uint64_t>(_mm_extract_epi64(src, 1));",
            "    return v23_insertq_imm(dst, src, static_cast<uint32_t>(s_hi & 0x3FULL), static_cast<uint32_t>((s_hi >> 8) & 0x3FULL));",
            "}",
            "",
        ])
    if "v23_cmpxchg16b_flags(" in body_joined:
        div_helpers.extend([
            "[[maybe_unused]] static inline x64match::phase5_dag::Flags v23_cmpxchg16b_flags(",
            "    uint64_t addr, uint64_t rbx_v, uint64_t rcx_v, uint64_t& rax_io, uint64_t& rdx_io, x64match::phase5_dag::Flags fl_in",
            ") noexcept {",
            "    const uint64_t mem_lo = x64match::phase5_dag::read_mem<uint64_t>(addr);",
            "    const uint64_t mem_hi = x64match::phase5_dag::read_mem<uint64_t>(addr + 8ULL);",
            "    x64match::phase5_dag::Flags fl = fl_in;",
            "    if (mem_lo == rax_io && mem_hi == rdx_io) {",
            "        fl.zf = 1U;",
            "        x64match::phase5_dag::write_mem<uint64_t>(addr, rbx_v);",
            "        x64match::phase5_dag::write_mem<uint64_t>(addr + 8ULL, rcx_v);",
            "    } else {",
            "        fl.zf = 0U;",
            "        rax_io = mem_lo;",
            "        rdx_io = mem_hi;",
            "    }",
            "    return fl;",
            "}",
            "",
        ])
    hdr = [
        "#include <x64match/v9_common.hpp>",
        "#include <x64match/win64_abi.hpp>",
        "",
        *div_helpers,
        *ext_lines,
        "",
        *body_blocks,
        "",
    ]
    _out_txt = "\n".join(hdr)
    _need_x86 = ("_mm_clzero(" in _out_txt or "_xgetbv(" in _out_txt) and "#include <x86intrin.h>" not in _out_txt
    _need_cpuid = "__cpuidex(" in _out_txt and "#include <intrin.h>" not in _out_txt
    if _need_x86 or _need_cpuid:
        _extra_inc = ("\n#include <x86intrin.h>" if _need_x86 else "") + ("\n#include <intrin.h>" if _need_cpuid else "")
        _out_txt = _out_txt.replace("#include <x64match/win64_abi.hpp>", "#include <x64match/win64_abi.hpp>" + _extra_inc, 1)
    for _df_r in dfs:
        if getattr(_df_r, "_v23_rec_arena", None) is not None:
            _sym_r = _df_r.symbol
            _pos_w = _out_txt.find('\nextern "C" ' + f"uint64_t {_sym_r}(")
            if _pos_w < 0:
                _pos_w = _out_txt.find('\nextern "C" ' + f"__m128 {_sym_r}(")
            if _pos_w > 0:
                _hd, _tl = _out_txt[:_pos_w], _out_txt[_pos_w:]
                _pat_t = re.compile(rf"(?<!_rec)\b{re.escape(_sym_r)}\(([^;]*?)\);")
                _hd2 = _pat_t.sub(
                    lambda _mt: f"{_sym_r}_rec({('_v23_stk_base, _v23_depth + 1U' if not _mt.group(1).strip() else _mt.group(1).strip() + ', _v23_stk_base, _v23_depth + 1U')});",
                    _hd,
                )
                _out_txt = _hd2 + _tl
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_path.write_text(_out_txt, encoding="utf-8")

def inspect_callee_varargs_v20(pe: PeContext, rva: int, cache: dict[Any, Any]) -> int | None:
    """Detect Win64 varargs callees (`formatf`/`snprintf`) spilling `r8`/`r9` to home space `[0x18]`/`[0x20]`."""
    vcache: dict[int, int | None] = cache.setdefault("__v16_varargs__", {})
    if rva in vcache:
        return vcache[rva]
    iat_name = _resolve_iat_thunk(pe, rva)
    if iat_name is not None:
        vcache[rva] = None
        return None
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        vcache[rva] = None
        return None
    insns = pe.disasm(rva, min(sz, 160))
    rsp_off: int | None = 0
    reg_entry_rel: dict[str, int] = {}
    home_spills: set[int] = set()
    va_lea_rels: set[int] = set()
    last_rax_imm: int | None = None
    for ins in insns[:40]:
        m = ins.mnemonic
        ops = ins.operands
        if m in ("ret", "int3", "ud2", "jmp") or m in JCC_MAP:
            break
        if m == "push" and ops and ops[0].type == X86_OP_REG:
            if rsp_off is not None:
                rsp_off -= 8
            continue
        if m == "pop":
            break
        if m == "call":
            tgt = pe.rip_target(ins) if (ops and ops[0].type == X86_OP_IMM) else None
            if tgt in get_chkstk_rvas():
                continue
            break
        if m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG:
            rn0 = ins.reg_name(ops[0].reg)
            c0 = GPR_TABLE.get(rn0, ("",))[0]
            if c0 == "rax":
                last_rax_imm = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF if ops[1].type == X86_OP_IMM else None
            if ops[1].type == X86_OP_REG and ops[1].size == 8:
                c1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
                if c1 in reg_entry_rel:
                    reg_entry_rel[c0] = reg_entry_rel[c1]
                else:
                    reg_entry_rel.pop(c0, None)
            elif c0 != "rsp":
                reg_entry_rel.pop(c0, None)
        elif m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
            if ops[1].type == X86_OP_IMM and rsp_off is not None:
                d = int(ops[1].imm)
                rsp_off = (rsp_off - d) if m == "sub" else (rsp_off + d)
            elif m == "sub" and ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) == "rax" and last_rax_imm is not None and rsp_off is not None:
                rsp_off -= last_rax_imm
                last_rax_imm = None
            else:
                rsp_off = None
            continue
        elif m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM and ops[1].mem.index == 0 and rsp_off is not None:
            c0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            bname = ins.reg_name(ops[1].mem.base) if ops[1].mem.base else ""
            if bname == "rsp":
                er = int(ops[1].mem.disp) + rsp_off
                if er in (0x18, 0x20):
                    reg_entry_rel[c0] = er
                    va_lea_rels.add(er)
                else:
                    reg_entry_rel.pop(c0, None)
            else:
                reg_entry_rel.pop(c0, None)
        if m == "mov" and len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG and ops[1].size == 8 and ops[0].mem.index == 0:
            sc = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
            if sc in ("r8", "r9") and ops[0].mem.base != 0:
                bname = ins.reg_name(ops[0].mem.base)
                bc = GPR_TABLE.get(bname, ("",))[0]
                er: int | None = None
                if bc == "rsp" and rsp_off is not None:
                    er = int(ops[0].mem.disp) + rsp_off
                elif bc in reg_entry_rel:
                    er = reg_entry_rel[bc] + int(ops[0].mem.disp)
                if er == 0x18 and sc == "r8":
                    home_spills.add(2)
                elif er == 0x20 and sc == "r9":
                    home_spills.add(3)
    res: int | None = None
    if va_lea_rels and home_spills:
        if 2 in home_spills:
            res = 2
        elif 3 in home_spills:
            res = 3
    vcache[rva] = res
    return res


def inspect_callee_arity_v23_base(
    pe: PeContext,
    rva: int,
    cache: dict[Any, Any],
    _visiting: set[int] | None = None,
) -> tuple[dict[int, str], list[int], list[int]]:
    """V14 isolated Win64 callee ABI inspector fixing `__chkstk`/`alloca`/`and rsp` `s4..s15` phantoms."""
    bcache: dict[int, tuple[dict[int, str], list[int], list[int]]] = cache.setdefault("__v16_base__", {})
    if rva in bcache:
        return bcache[rva]
    visiting = _visiting if _visiting is not None else set()
    if rva in visiting:
        return ({}, [], [])
    iat_name = _resolve_iat_thunk(pe, rva)
    if iat_name is not None:
        fname = iat_name.split("!", 1)[1] if "!" in iat_name else iat_name
        sig = _V23_IAT_WIN64_SIGS.get(iat_name) or _V23_IAT_WIN64_SIGS.get(fname)
        if sig is not None:
            res = (dict(sig[0]), list(sig[1]), list(sig[2]))
            if _visiting is None:
                bcache[rva] = res
            return res
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        # V31-U2: Probe unindexed .text tail-target bytes (up to 256 B / int3 padding) for exact Win64 ABI arity
        _probe_sz = 0
        try:
            _ts = getattr(pe, "text_s", None)
            if _ts is not None and _ts["vaddr"] <= rva < (_ts["vaddr"] + _ts["vsize"]):
                _off = pe.rva_to_off(rva)
                _max_len = min(256, (_ts["vaddr"] + _ts["vsize"]) - rva, len(pe.exe) - _off)
                if _max_len >= 1 and pe.exe[_off] != 0xCC:
                    _probe_sz = _max_len
        except Exception:
            _probe_sz = 0
        if _probe_sz <= 0:
            res = ({0: "u64", 1: "u64", 2: "u64", 3: "u64"}, [0, 1, 2, 3], [])
            if _visiting is None:
                bcache[rva] = res
            return res
        sz = _probe_sz

    visiting.add(rva)
    try:
        insns = pe.disasm(rva, min(sz, 4096))
        by_rva = {ins.address - get_image_base(): ins for ins in insns}
        ordered = [ins.address - get_image_base() for ins in insns]
        idx_map = {ir: i for i, ir in enumerate(ordered)}
        end_rva = rva + min(sz, 4096)

        read_gpr_widths: dict[int, int] = {}
        read_xmm_kinds: dict[int, set[str]] = {}
        read_xmm_vpinsr_only: dict[int, set[str]] = {}

        def _note_gpr_slot(ai: int, w: int) -> None:
            cw = 1 if w <= 1 else (2 if w == 2 else (4 if w <= 4 else 8))
            if cw > read_gpr_widths.get(ai, 0):
                read_gpr_widths[ai] = cw

        queue: list[tuple[int, int | None, dict[str, int], set[int], dict[int, int], int | None]] = [
            (rva, 0, {}, set(), {}, None)
        ]
        block_in: dict[int, tuple[int | None, dict[str, int], set[int]]] = {}
        blocks_seen = 0

        def _reg_xmm_idx(rn: str) -> int | None:
            if rn in XMM_TABLE:
                return XMM_TABLE[rn]
            if rn in YMM_TABLE:
                return YMM_TABLE[rn]
            return None

        while queue and blocks_seen < 24:
            cur, rsp_off, wgpr, wxmm, xalias, last_rax_imm = queue.pop(0)
            if cur not in idx_map:
                continue
            if cur in block_in:
                prev_sp, prev_g, prev_x = block_in[cur]
                if prev_sp != rsp_off:
                    continue
                new_g = {k: min(prev_g[k], wgpr[k]) for k in prev_g if k in wgpr}
                new_x = prev_x & wxmm
                if new_g == prev_g and new_x == prev_x:
                    continue
                wgpr, wxmm = new_g, new_x
            block_in[cur] = (rsp_off, dict(wgpr), set(wxmm))
            blocks_seen += 1

            i = idx_map[cur]
            while i < len(ordered):
                ir = ordered[i]
                ins = by_rva[ir]
                m = ins.mnemonic
                ops = ins.operands
                nxt = ir + ins.size

                if m in ("int3", "ud2", "ret"):
                    break
                if m == "push" and ops and ops[0].type == X86_OP_REG:
                    if rsp_off is not None:
                        rsp_off -= 8
                    i += 1
                    continue
                if m == "pop" and ops and ops[0].type == X86_OP_REG:
                    rn = ins.reg_name(ops[0].reg)
                    if rn in GPR_TABLE:
                        wgpr[GPR_TABLE[rn][0]] = 8
                    if rsp_off is not None:
                        rsp_off += 8
                    i += 1
                    continue
                if m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    if ops[1].type == X86_OP_IMM:
                        if rsp_off is not None:
                            delta = int(ops[1].imm)
                            rsp_off = (rsp_off - delta) if m == "sub" else (rsp_off + delta)
                    elif (
                        m == "sub"
                        and ops[1].type == X86_OP_REG
                        and ins.reg_name(ops[1].reg) == "rax"
                        and last_rax_imm is not None
                    ):
                        if rsp_off is not None:
                            rsp_off -= last_rax_imm
                        last_rax_imm = None
                    else:
                        rsp_off = None
                        last_rax_imm = None
                    i += 1
                    continue
                if m == "and" and ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    rsp_off = None
                    i += 1
                    continue
                if m in ("lea", "mov") and ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    rsp_off = None
                    i += 1
                    continue

                if m == "jmp":
                    is_direct = bool(ops and ops[0].type == X86_OP_IMM)
                    tgt = pe.rip_target(ins) if is_direct else None
                    if tgt is not None and ir < tgt < end_rva and tgt in idx_map:
                        queue.append((tgt, rsp_off, dict(wgpr), set(wxmm), dict(xalias), last_rax_imm))
                    elif tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v23_base(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                            elif ai >= 4 and rsp_off == 0:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    elif (
                        (not is_direct)
                        and ops
                        and ops[0].type == X86_OP_MEM
                        and ops[0].mem.base == X86_REG_RIP
                        and ops[0].mem.index == 0
                    ):
                        iat_rva = ir + ins.size + int(ops[0].mem.disp)
                        iat_nm = _get_pe_iat_map(pe).get(iat_rva)
                        fname = (iat_nm.split("!", 1)[1] if "!" in iat_nm else iat_nm) if iat_nm else None
                        sig = (_V23_IAT_WIN64_SIGS.get(iat_nm) or _V23_IAT_WIN64_SIGS.get(fname)) if iat_nm else None
                        if sig is not None:
                            sub_sk, sub_ri, sub_rx = sig
                            for ai in sub_ri:
                                w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                                if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req and ai not in wxmm and ai not in read_xmm_kinds:
                                    _note_gpr_slot(ai, w_req)
                                elif ai >= 4 and rsp_off == 0:
                                    _note_gpr_slot(ai, w_req)
                            for xi in sub_rx:
                                if xi not in wxmm and (xi >= 4 or (xi not in read_gpr_widths and _ARG_GPR_ORDER_4[xi] not in wgpr)):
                                    read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                        elif len(visiting) == 1 and not wgpr and not read_gpr_widths and not read_xmm_kinds and not wxmm and rsp_off == 0:
                            for ai0 in range(4):
                                _note_gpr_slot(ai0, 8)
                    elif len(visiting) == 1 and not wgpr and not read_gpr_widths and not read_xmm_kinds and not wxmm and rsp_off == 0:
                        for ai0 in range(4):
                            _note_gpr_slot(ai0, 8)
                    break

                if m in JCC_MAP:
                    tgt = pe.rip_target(ins)
                    if tgt is not None and ir < tgt < end_rva and tgt in idx_map:
                        queue.append((tgt, rsp_off, dict(wgpr), set(wxmm), dict(xalias), last_rax_imm))
                    if nxt in idx_map:
                        queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias), last_rax_imm))
                    break

                if m == "call":
                    tgt = pe.rip_target(ins) if (ops and ops[0].type == X86_OP_IMM) else None
                    if tgt in get_chkstk_rvas():
                        i += 1
                        continue
                    last_rax_imm = None
                    if tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v23_base(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req and ai not in wxmm and ai not in read_xmm_kinds:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm and (xi >= 4 or (xi not in read_gpr_widths and _ARG_GPR_ORDER_4[xi] not in wgpr)):
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    for vg in _DAG_CALLER_SAVED_GPRS:
                        wgpr[vg] = 8
                    for vx in range(6):
                        wxmm.add(vx)
                        xalias.pop(vx, None)
                    i += 1
                    continue

                if m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG:
                    rn0_k = ins.reg_name(ops[0].reg)
                    if rn0_k in ("eax", "rax"):
                        if ops[1].type == X86_OP_IMM:
                            iv_k = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF
                            last_rax_imm = iv_k if 0 < iv_k <= 0x40000 else None
                        else:
                            last_rax_imm = None
                    elif rn0_k in ("ax", "al", "ah"):
                        last_rax_imm = None
                elif m not in ("cmp", "test", "bt", "push") and ops and ops[0].type == X86_OP_REG:
                    if GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax":
                        last_rax_imm = None

                is_zero = (
                    m in ("xor", "sub", "sbb", "pxor", "vpxor", "xorps", "vxorps", "xorpd", "vxorpd")
                    and (
                        (len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg)
                        or (len(ops) == 3 and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg)
                    )
                )
                is_allones = (
                    m in ("pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq", "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq")
                    and (
                        (len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg)
                        or (len(ops) == 3 and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg)
                    )
                )
                is_const_gen = is_zero or is_allones
                is_vex_wo = (
                    m.startswith("v")
                    and len(ops) >= 3
                    and ops[0].type == X86_OP_REG
                    and m not in FMA_MNEMS
                    and not m.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub"))
                )
                is_op0_wo = (
                    is_const_gen
                    or is_vex_wo
                    or m in _WRITE_ONLY_OP0_2OP
                    or m in _V5_EXTRA_WRITE_ONLY_OP0
                    or (m == "imul" and len(ops) == 3)
                    or m.startswith("set")
                    or (
                        m in ("movss", "vmovss", "movsd", "vmovsd")
                        and len(ops) == 2
                        and ops[0].type == X86_OP_REG
                        and ops[1].type == X86_OP_MEM
                    )
                )
                op1_xi = _reg_xmm_idx(ins.reg_name(ops[1].reg)) if (len(ops) >= 2 and ops[1].type == X86_OP_REG) else None
                vinsertps_dead_src1 = (
                    m == "vinsertps"
                    and len(ops) == 4
                    and ops[3].type == X86_OP_IMM
                    and (((int(ops[3].imm) & 0xF) | (1 << ((int(ops[3].imm) >> 4) & 3))) == 0xF)
                )
                op0_xi_fd = _reg_xmm_idx(ins.reg_name(ops[0].reg)) if (len(ops) >= 2 and ops[0].type == X86_OP_REG) else None
                _SSE_SCALAR_FD_2OP = {
                    "cvtsi2ss", "cvtsi2sd", "cvtss2sd", "cvtsd2ss",
                    "sqrtss", "sqrtsd", "rcpss", "rsqrtss", "roundss", "roundsd",
                }
                sse_2op_false_dep = (
                    m in _SSE_SCALAR_FD_2OP
                    and len(ops) >= 2
                    and op0_xi_fd is not None
                    and op0_xi_fd < 4
                    and (op0_xi_fd not in wxmm)
                    and (
                        op0_xi_fd in read_gpr_widths
                        or (
                            ops[1].type == X86_OP_REG
                            and ins.reg_name(ops[1].reg) in GPR_TABLE
                            and GPR_TABLE[ins.reg_name(ops[1].reg)][3] == op0_xi_fd
                        )
                    )
                )
                skip_op1_false_dep = (
                    (
                        m in _SCALAR_FALSE_DEP_OP1_MNEMS
                        and len(ops) >= 3
                        and ops[0].type == X86_OP_REG
                        and ops[1].type == X86_OP_REG
                        and op1_xi is not None
                        and (op1_xi not in wxmm)
                        and (
                            ops[0].reg == ops[1].reg
                            or m in ("vcvtsi2ss", "vcvtsi2sd")
                            or not (ops[2].type == X86_OP_REG and _reg_xmm_idx(ins.reg_name(ops[2].reg)) == op1_xi)
                        )
                    )
                    or vinsertps_dead_src1
                )

                if m in ("movaps", "vmovaps", "movups", "vmovups", "movdqa", "vmovdqa", "movdqu", "vmovdqu") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
                    d_xi = _reg_xmm_idx(ins.reg_name(ops[0].reg))
                    s_xi = _reg_xmm_idx(ins.reg_name(ops[1].reg))
                    _src_orig_xi = xalias.get(s_xi, s_xi if (s_xi is not None and s_xi < 4 and s_xi not in wxmm) else None)
                    if _src_orig_xi is not None and d_xi is not None:
                        xalias[d_xi] = _src_orig_xi
                        wxmm.add(d_xi)
                        i += 1
                        continue

                if not is_const_gen:
                    for oidx, op in enumerate(ops):
                        if oidx == 1 and skip_op1_false_dep:
                            continue
                        if oidx == 0 and sse_2op_false_dep:
                            continue
                        if op.type == X86_OP_MEM:
                            bname = ins.reg_name(op.mem.base) if op.mem.base else ""
                            iname = ins.reg_name(op.mem.index) if op.mem.index else ""
                            for rn in (bname, iname):
                                if rn in GPR_TABLE:
                                    p64, rw, mode, _ = GPR_TABLE[rn]
                                    req_w = 8 if (rw >= 4 or mode == "full") else (2 if mode == "hi8" else rw)
                                    if p64 in _ARG_GPR_SET_4 and wgpr.get(p64, 0) < req_w:
                                        _note_gpr_slot(_ARG_GPR_ORDER_4.index(p64), req_w)
                            if bname == "rsp" and not iname and rsp_off is not None:
                                entry_rel = op.mem.disp + rsp_off
                                if 0x28 <= entry_rel <= 0xC0 and (entry_rel - 0x28) % 8 == 0:
                                    base_slot = 4 + (entry_rel - 0x28) // 8
                                    n_sl = (op.size // 8) if op.size in (16, 32) else 1
                                    w_sl = op.size if op.size in (1, 2, 4, 8) else 8
                                    for ks_a in range(n_sl):
                                        if base_slot + ks_a < 24:
                                            _note_gpr_slot(base_slot + ks_a, w_sl)
                        elif op.type == X86_OP_REG:
                            if oidx == 0 and is_op0_wo:
                                continue
                            rn = ins.reg_name(op.reg)
                            if rn in GPR_TABLE:
                                p64, rw, _m, _ = GPR_TABLE[rn]
                                req_w = 2 if _m == "hi8" else rw
                                if p64 in _ARG_GPR_SET_4 and wgpr.get(p64, 0) < req_w:
                                    _note_gpr_slot(_ARG_GPR_ORDER_4.index(p64), req_w)
                            else:
                                xi = _reg_xmm_idx(rn)
                                if xi is not None:
                                    orig_xi = xalias.get(xi, xi if (xi < 4 and xi not in wxmm) else None)
                                    if orig_xi is not None:
                                        if (
                                            oidx == 1
                                            and m in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq")
                                            and len(ops) == 4
                                            and ops[3].type == X86_OP_IMM
                                            and int(ops[3].imm) == 0
                                        ):
                                            read_xmm_vpinsr_only.setdefault(orig_xi, set()).add("v128")
                                        elif m in ("movss", "vmovss", "ucomiss", "vucomiss", "comiss", "vcomiss") or m in _SCALAR_COMPAT_F32_MNEMS:
                                            read_xmm_kinds.setdefault(orig_xi, set()).add("f32")
                                        elif m in ("movsd", "vmovsd", "ucomisd", "vucomisd", "comisd", "vcomisd") or m in _SCALAR_COMPAT_F64_MNEMS:
                                            read_xmm_kinds.setdefault(orig_xi, set()).add("f64")
                                        elif m in FMA_MNEMS or m.endswith(("ss", "sd")):
                                            read_xmm_kinds.setdefault(orig_xi, set()).add("f64" if m.endswith("sd") else "f32")
                                        elif m in ("movq", "vmovq", "movd", "vmovd"):
                                            read_xmm_kinds.setdefault(orig_xi, set()).add("sc64" if m.endswith("q") else "sc32")
                                        else:
                                            read_xmm_kinds.setdefault(orig_xi, set()).add("v128")

                if is_op0_wo or (m in ("xor", "or", "and", "add", "sub", "adc", "sbb", "imul", "shl", "shr", "sar", "rol", "ror", "inc", "dec", "neg", "not")) and not (m == "imul" and len(ops) == 1) and ops and ops[0].type == X86_OP_REG:
                    rn0 = ins.reg_name(ops[0].reg)
                    if rn0 in GPR_TABLE:
                        p64, rw, mode, _ = GPR_TABLE[rn0]
                        if (m in _V5_WRITE_FULL_GPR_MNEMS or m.startswith(("cmov", "set"))) and mode != "hi8":
                            nw = 8
                        else:
                            nw = 8 if (rw >= 4 or mode == "full") else rw
                        wgpr[p64] = max(wgpr.get(p64, 0), nw)
                    else:
                        dxi = _reg_xmm_idx(rn0)
                        if dxi is not None:
                            wxmm.add(dxi)
                            xalias.pop(dxi, None)
                if m == "mulx" and len(ops) >= 2 and ops[1].type == X86_OP_REG:
                    rn1 = ins.reg_name(ops[1].reg)
                    if rn1 in GPR_TABLE:
                        p64, rw, mode, _ = GPR_TABLE[rn1]
                        nw = 8 if (rw >= 4 or mode == "full") else rw
                        wgpr[p64] = max(wgpr.get(p64, 0), nw)
                if m in ("mul", "div", "idiv") or (m == "imul" and len(ops) == 1):
                    w_md = ops[0].size if ops else 8
                    nw_md = 8 if w_md >= 4 else 2
                    wgpr["rax"] = max(wgpr.get("rax", 0), nw_md)
                    if w_md >= 2:
                        wgpr["rdx"] = max(wgpr.get("rdx", 0), nw_md)

                if nxt in block_in:
                    queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias), last_rax_imm))
                    break
                i += 1

        slot_kinds: dict[int, str] = {}
        read_int_list = sorted(read_gpr_widths)
        for ai in read_int_list:
            slot_kinds[ai] = _W_TO_INT_KIND.get(read_gpr_widths[ai], "u64")
        for xi, ks in read_xmm_vpinsr_only.items():
            if xi not in slot_kinds:
                read_xmm_kinds.setdefault(xi, set()).update(ks)
        read_xmms_out: list[int] = []
        for xi in sorted(read_xmm_kinds):
            ks = read_xmm_kinds[xi]
            if xi in slot_kinds:
                slot_kinds[xi] = "mixed"
            elif "f32" in ks and ks <= {"f32", "sc32"}:
                slot_kinds[xi] = "f32"
            elif "f64" in ks and ks <= {"f64", "sc64", "sc32"}:
                slot_kinds[xi] = "f64"
            else:
                slot_kinds[xi] = "v128"
            read_xmms_out.append(xi)
        res = (slot_kinds, read_int_list, read_xmms_out)
    finally:
        visiting.discard(rva)
    if _visiting is None:
        bcache[rva] = res
    return res


def _extra_callee_saved_xmm_reads_v33(
    pe_ctx: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
    depth: int = 0,
    seen: set[int] | None = None,
) -> set[int]:
    """V33: Detect xmm0..3 copied into callee-saved xmm6..15 or forwarded across calls/jumps using V23+ arity."""
    if seen is None:
        seen = set()
    if rva in seen or depth > 2:
        return set()
    seen.add(rva)
    sz = pe_ctx.fn_sizes.get(rva, 0)
    if sz <= 0:
        return set()
    written: set[int] = set()
    reads: set[int] = set()
    for ins in pe_ctx.disasm(rva, min(sz, 1024))[:100]:
        m, ops = ins.mnemonic, ins.operands
        if m in ("ret", "int3", "ud2"):
            break
        if (
            m in ("movaps", "vmovaps", "movups", "vmovups", "movdqa", "vmovdqa", "movdqu", "vmovdqu")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
        ):
            d, s = ins.reg_name(ops[0].reg), ins.reg_name(ops[1].reg)
            if s.startswith("xmm") and d.startswith("xmm") and s[3:].isdigit() and d[3:].isdigit():
                si, di = int(s[3:]), int(d[3:])
                if si < 4 and si not in written and di >= 6:
                    reads.add(si)
                written.add(di)
            continue
        if m in ("call", "jmp") and ops and ops[0].type == X86_OP_IMM:
            tgt = pe_ctx.rip_target(ins)
            if tgt is not None and tgt not in get_chkstk_rvas() and tgt != rva and not (rva <= tgt < rva + sz):
                _, _, sub_rx = inspect_callee_arity_v23_base(pe_ctx, tgt, arity_cache)
                sub_ext = _extra_callee_saved_xmm_reads_v33(pe_ctx, tgt, arity_cache, depth + 1, seen)
                for xi in (sub_ext | set(sub_rx)):
                    if xi < 4 and xi not in written:
                        reads.add(xi)
            if m == "jmp":
                break
            written.update(range(6))
            continue
        if ops and ops[0].type == X86_OP_REG:
            rn = ins.reg_name(ops[0].reg)
            if rn.startswith(("xmm", "ymm")) and rn[3:].isdigit():
                written.add(int(rn[3:]))
    return reads


def inspect_callee_arity_v23(
    pe_ctx: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
    *,
    include_extra_cs_xmm: bool = True,
) -> tuple[dict[int, str], list[int], list[int]]:
    """V14 isolated callee arity inspector with `__chkstk`-aware `s4..s15` and callee-saved XMM reads."""
    fcache_key = "__v16_full_ex__" if include_extra_cs_xmm else "__v16_full_noex__"
    fcache: dict[int, tuple[dict[int, str], list[int], list[int]]] = arity_cache.setdefault(fcache_key, {})
    if rva in fcache:
        return fcache[rva]

    slot_kinds_b, read_int_b, read_xmm_b = inspect_callee_arity_v23_base(pe_ctx, rva, arity_cache)
    iat_name = _resolve_iat_thunk(pe_ctx, rva)
    if iat_name is not None:
        res = (dict(slot_kinds_b), list(read_int_b), list(read_xmm_b))
        fcache[rva] = res
        return res

    sz = pe_ctx.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = (dict(slot_kinds_b), list(read_int_b), list(read_xmm_b))
        fcache[rva] = res
        return res

    extra_slots: dict[int, int] = {}
    insns = pe_ctx.disasm(rva, min(sz, 8192))
    has_and_rsp = any(
        i.mnemonic == "and" and i.operands and i.operands[0].type == X86_OP_REG and i.reg_name(i.operands[0].reg) == "rsp"
        for i in insns
    )
    rsp_off = 0
    rbp_off: int | None = None
    rsp_aligned = False
    last_eax_imm: int | None = None
    in_prologue = True
    for ins in insns:
        m = ins.mnemonic
        ops = ins.operands
        if in_prologue:
            if m in ("ret", "int3", "ud2", "jmp") or m.startswith("j"):
                in_prologue = False
            elif m == "call":
                if ops and ops[0].type == X86_OP_IMM and (int(ops[0].imm) - pe_ctx.image_base) in get_chkstk_rvas():
                    continue
                in_prologue = False
                last_eax_imm = None
            else:
                if m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
                    rn0 = ins.reg_name(ops[0].reg)
                    if rn0 in ("eax", "rax"):
                        imm_v = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF
                        last_eax_imm = imm_v if 0 < imm_v <= 0x40000 else None
                elif not (m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp"):
                    if ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in ("eax", "rax", "ax", "al"):
                        last_eax_imm = None
                if m == "push" and ops and ops[0].type == X86_OP_REG:
                    if not rsp_aligned:
                        rsp_off -= 8
                    continue
                if m == "pop" and ops and ops[0].type == X86_OP_REG:
                    if ins.reg_name(ops[0].reg) == "rbp":
                        rbp_off = None
                    if not rsp_aligned:
                        rsp_off += 8
                    continue
                if m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    if ops[1].type == X86_OP_IMM:
                        if not rsp_aligned:
                            d = int(ops[1].imm)
                            rsp_off = (rsp_off - d) if m == "sub" else (rsp_off + d)
                    elif (
                        m == "sub"
                        and ops[1].type == X86_OP_REG
                        and ins.reg_name(ops[1].reg) == "rax"
                        and last_eax_imm is not None
                    ):
                        if not rsp_aligned:
                            rsp_off -= last_eax_imm
                        last_eax_imm = None
                    else:
                        rsp_aligned = True
                    continue
                if not rsp_aligned and m == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
                    if ins.reg_name(ops[0].reg) == "rbp" and ins.reg_name(ops[1].reg) == "rsp":
                        rbp_off = rsp_off
                        continue
                if not rsp_aligned and m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rbp" and ops[1].type == X86_OP_MEM:
                    if ops[1].mem.base and ins.reg_name(ops[1].mem.base) == "rsp" and not ops[1].mem.index:
                        rbp_off = rsp_off + ops[1].mem.disp
                        continue
                if m == "and" and ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    rsp_aligned = True
                    continue
                if m == "lea" and ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    rsp_aligned = True
                    continue
        for op in ops:
            if op.type == X86_OP_MEM and op.mem.base and not op.mem.index:
                bname = ins.reg_name(op.mem.base)
                entry_rel: int | None = None
                if bname == "rbp" and rbp_off is not None:
                    er = op.mem.disp + rbp_off
                    if 0x28 <= er <= 0x80 and (er - 0x28) % 8 == 0:
                        entry_rel = er
                elif bname == "rsp" and not rsp_aligned and not has_and_rsp:
                    er = op.mem.disp + rsp_off
                    if 0x28 <= er <= 0x80 and (er - 0x28) % 8 == 0:
                        entry_rel = er
                if entry_rel is not None:
                    sl = 4 + (entry_rel - 0x28) // 8
                    w = op.size if op.size in (1, 2, 4, 8) else 8
                    if w > extra_slots.get(sl, 0):
                        extra_slots[sl] = w
        if m not in ("cmp", "test", "bt") and ops and ops[0].type == X86_OP_REG:
            if ins.reg_name(ops[0].reg) in ("rbp", "ebp", "bp", "bpl"):
                rbp_off = None

    slot_kinds = dict(slot_kinds_b)
    ri_set = set(read_int_b)
    w_map = {1: "u8", 2: "u16", 4: "u32", 8: "u64"}
    for sl, w in extra_slots.items():
        if sl not in ri_set:
            ri_set.add(sl)
            slot_kinds[sl] = w_map.get(w, "u64")
        elif sl >= 4:
            k_cur = slot_kinds.get(sl, "u64")
            if w > _INT_KIND_TO_W.get(k_cur, 8):
                slot_kinds[sl] = w_map.get(w, "u64")

    rx_set = set(read_xmm_b)
    if include_extra_cs_xmm:
        for xi in _extra_callee_saved_xmm_reads_v33(pe_ctx, rva, arity_cache):
            if xi < 4 and xi not in ri_set and xi not in rx_set:
                rx_set.add(xi)
                slot_kinds.setdefault(xi, "v128")

    res = (slot_kinds, sorted(ri_set), sorted(rx_set))
    fcache[rva] = res
    return res

def _prune_stack_align_dead_edges_v20(
    blocks: list[BasicBlock],
    trap_edges: list[int],
) -> list[int]:
    """L2: Mark `je`/`jne` branches on `lea r, [rsp/rbp+disp]; and r, -16/-32/-64` as mathematically dead (`ZF==0`)."""
    _L2_FLAG_PRESERVING = _FLAG_PRESERVING_MNEMS | {
        "vmovaps", "vmovups", "vmovdqa", "vmovdqu", "movaps", "movups", "movdqa", "movdqu",
        "vmovss", "vmovsd", "movss", "movsd", "vmovq", "vmovd", "movq", "movd",
        "vmovlps", "vmovhps", "vmovlpd", "vmovhpd", "vxorps", "vxorpd", "vpxor",
        "xorps", "xorpd", "pxor", "vpshufd", "pshufd", "vzeroupper",
    }
    pe_sorted = sorted(blocks, key=lambda b: b.start_rva)
    trap_set = set(int(x) for x in trap_edges)
    br_i = 0
    for bb in pe_sorted:
        if not bb.insns or bb.insns[-1].mnemonic not in JCC_MAP:
            continue
        ins_j = bb.insns[-1]
        jm = ins_j.mnemonic
        if jm in ("je", "jz", "jne", "jnz") and len(bb.succs) == 2 and len(bb.insns) >= 3:
            and_idx: int | None = None
            align_reg: str | None = None
            for ki in range(len(bb.insns) - 2, -1, -1):
                pk = bb.insns[ki]
                pm = pk.mnemonic
                if pm == "and" and len(pk.operands) == 2 and pk.operands[0].type == X86_OP_REG and pk.operands[1].type == X86_OP_IMM:
                    imm_u64 = int(pk.operands[1].imm) & 0xFFFFFFFFFFFFFFFF
                    if imm_u64 in (0xFFFFFFFFFFFFFFF0, 0xFFFFFFFFFFFFFFE0, 0xFFFFFFFFFFFFFFC0):
                        and_idx = ki
                        align_reg = GPR_TABLE.get(pk.reg_name(pk.operands[0].reg), ("",))[0]
                    break
                if pm not in _L2_FLAG_PRESERVING:
                    break
            if and_idx is not None and align_reg:
                defined_from_stack = False
                for li in range(and_idx - 1, max(-1, and_idx - 11), -1):
                    lk = bb.insns[li]
                    lops = lk.operands
                    if lk.mnemonic == "lea" and len(lops) == 2 and lops[0].type == X86_OP_REG and lops[1].type == X86_OP_MEM:
                        dst_c = GPR_TABLE.get(lk.reg_name(lops[0].reg), ("",))[0]
                        if dst_c == align_reg:
                            b_id = lops[1].mem.base
                            b_rn = lk.reg_name(b_id) if b_id else ""
                            b_c = GPR_TABLE.get(b_rn, ("",))[0] if b_rn else ""
                            if b_c in ("rsp", "rbp"):
                                defined_from_stack = True
                            break
                    elif lk.mnemonic not in ("cmp", "test", "push") and lops and lops[0].type == X86_OP_REG:
                        if GPR_TABLE.get(lk.reg_name(lops[0].reg), ("",))[0] == align_reg:
                            break
                if defined_from_stack:
                    # ZF is always 0: `je` taken (`br_i*2+1`) is dead; `jne` fallthrough (`br_i*2`) is dead
                    trap_set.add(br_i * 2 + (1 if jm in ("je", "jz") else 0))
        br_i += 1
    return sorted(trap_set)

def _filter_cmpxchg_retry_loops_v20(
    blocks: list[BasicBlock],
    loop_scc_groups: list[list[int]],
    trap_edges: list[int],
) -> tuple[list[list[int]], list[int], dict[int, int]]:
    """L1: Mark single-threaded dead CAS contention edges (`jne` retry OR `cmp expected, rax; je` forward success)."""
    pe_blocks = sorted(blocks, key=lambda b: b.start_rva)
    bb_by_start = {bb.start_rva: bb for bb in pe_blocks}
    preds_by_start: dict[int, list[BasicBlock]] = {bb.start_rva: [] for bb in pe_blocks}
    for bb in pe_blocks:
        for sr in bb.succs:
            if sr in preds_by_start:
                preds_by_start[sr].append(bb)

    def _canon_reg(ins_o: Any, op_o: Any) -> str:
        if op_o.type != X86_OP_REG:
            return ""
        rn = ins_o.reg_name(op_o.reg)
        return GPR_TABLE.get(rn, ("",))[0]

    def _same_slot_op(ins_a: Any, op_a: Any, ins_b: Any, op_b: Any) -> bool:
        if op_a.type != X86_OP_MEM or op_b.type != X86_OP_MEM:
            return False
        ba = _canon_reg_id(ins_a, op_a.mem.base)
        bb_n = _canon_reg_id(ins_b, op_b.mem.base)
        return ba == "rsp" and bb_n == "rsp" and op_a.mem.index == 0 and op_b.mem.index == 0 and int(op_a.mem.disp) == int(op_b.mem.disp)

    def _canon_reg_id(ins_o: Any, rid: int) -> str:
        if not rid:
            return ""
        return GPR_TABLE.get(ins_o.reg_name(rid), ("",))[0]

    def _scan_seq_for_expected(seq: list[Any], exp_c: str | None, exp_ins: Any, exp_op: Any) -> tuple[bool | None, bool]:
        saw_rax_init = False
        saw_exp_from_rax = False
        for pins in seq[:36]:
            pm = pins.mnemonic
            pops = pins.operands
            if pm in ("call", "ret", "int3", "ud2") or "cmpxchg" in pm:
                return None, False
            if pm == "xor" and len(pops) == 2 and pops[0].type == X86_OP_REG and pops[1].type == X86_OP_REG:
                if _canon_reg(pins, pops[0]) == "rax" and _canon_reg(pins, pops[1]) == "rax":
                    return False, False
            if pm == "mov" and len(pops) == 2:
                d_c = _canon_reg(pins, pops[0])
                s_c = _canon_reg(pins, pops[1])
                if d_c == "rax":
                    if pops[1].type == X86_OP_IMM:
                        return False, False
                    if exp_c and s_c == exp_c:
                        return True, False
                    if saw_exp_from_rax:
                        return True, False
                    if exp_op.type == X86_OP_MEM and pops[1].type == X86_OP_MEM and _same_slot_op(pins, pops[1], exp_ins, exp_op):
                        return True, False
                    if pops[1].type == X86_OP_MEM and exp_c:
                        saw_rax_init = True
                if exp_c and d_c == exp_c and s_c == "rax":
                    if saw_rax_init:
                        return True, False
                    saw_exp_from_rax = True
                if exp_op.type == X86_OP_MEM and pops[0].type == X86_OP_MEM and _same_slot_op(pins, pops[0], exp_ins, exp_op):
                    if s_c == "rax":
                        return True, False
                    return False, False
        return None, True

    def _rax_matches_expected(bb_cur: BasicBlock, cx_idx: int, exp_ins: Any, exp_op: Any) -> bool:
        # Walk backward in bb_cur and up to 3 predecessor hops via BFS to confirm rax received expected (not constant 0 spinlock)
        exp_c = _canon_reg(exp_ins, exp_op)
        prefix_rev = list(reversed(bb_cur.insns[:cx_idx]))
        res0, cont0 = _scan_seq_for_expected(prefix_rev, exp_c, exp_ins, exp_op)
        if res0 is not None:
            return res0
        if not cont0:
            return False
        queue: list[tuple[BasicBlock, list[Any], int]] = [(p, prefix_rev, 1) for p in preds_by_start.get(bb_cur.start_rva, [])]
        seen_pred_pairs: set[tuple[int, int]] = set()
        while queue:
            pbb, suffix, depth = queue.pop(0)
            if (pbb.start_rva, depth) in seen_pred_pairs:
                continue
            seen_pred_pairs.add((pbb.start_rva, depth))
            seq = (suffix + list(reversed(pbb.insns)))[:36]
            res, cont = _scan_seq_for_expected(seq, exp_c, exp_ins, exp_op)
            if res is True:
                return True
            if cont and depth < 3 and len(seq) < 36:
                for pp in preds_by_start.get(pbb.start_rva, []):
                    queue.append((pp, seq, depth + 1))
        return False

    jcc_rva_to_idx: dict[int, int] = {}
    br_to_block: dict[int, BasicBlock] = {}
    br_jcc_rva: dict[int, int] = {}
    cmpxchg_retry_brs: set[int] = set()
    trap_set = set(int(x) for x in trap_edges)
    cas_dead_edges: set[tuple[int, int]] = set()

    br_i = 0
    for bb in pe_blocks:
        if not bb.insns or bb.insns[-1].mnemonic not in JCC_MAP:
            continue
        ins_j = bb.insns[-1]
        r_j = ins_j.address - get_image_base()
        jcc_rva_to_idx[r_j] = br_i
        br_to_block[br_i] = bb
        br_jcc_rva[br_i] = r_j

        if len(bb.succs) == 2 and ins_j.mnemonic in ("jne", "jnz", "je", "jz"):
            cmp_ins: Any = None
            cmp_exp_op: Any = None
            cx_idx: int | None = None
            valid_seq = True
            set_flag_reg = ""
            set_flag_mn = ""
            in_set_test_gap = False
            for pi in range(len(bb.insns) - 2, -1, -1):
                prev = bb.insns[pi]
                pm = prev.mnemonic
                if "cmpxchg" in pm:
                    if not in_set_test_gap:
                        cx_idx = pi
                    break
                if in_set_test_gap:
                    if pm in ("setne", "setnz", "sete", "setz") and len(prev.operands) == 1 and prev.operands[0].type == X86_OP_REG:
                        if _canon_reg(prev, prev.operands[0]) == set_flag_reg:
                            set_flag_mn = pm
                            in_set_test_gap = False
                            continue
                    if pm in ("call", "ret", "int3", "ud2"):
                        valid_seq = False
                        break
                    # Ensure set_flag_reg is not written inside gap between setcc and test/cmp
                    if prev.operands and prev.operands[0].type == X86_OP_REG and pm not in ("cmp", "test", "bt"):
                        wc = _canon_reg(prev, prev.operands[0])
                        if wc == set_flag_reg:
                            valid_seq = False
                            break
                    if pm == "mulx" and len(prev.operands) >= 2 and prev.operands[1].type == X86_OP_REG:
                        if _canon_reg(prev, prev.operands[1]) == set_flag_reg:
                            valid_seq = False
                            break
                    continue
                if cmp_ins is None and not set_flag_reg:
                    if (
                        pm == "test"
                        and len(prev.operands) == 2
                        and prev.operands[0].type == X86_OP_REG
                        and prev.operands[1].type == X86_OP_REG
                        and _canon_reg(prev, prev.operands[0]) == _canon_reg(prev, prev.operands[1])
                        and _canon_reg(prev, prev.operands[0])
                    ):
                        set_flag_reg = _canon_reg(prev, prev.operands[0])
                        in_set_test_gap = True
                        continue
                    if (
                        pm == "cmp"
                        and len(prev.operands) == 2
                        and prev.operands[0].type == X86_OP_REG
                        and prev.operands[1].type == X86_OP_IMM
                        and int(prev.operands[1].imm) == 0
                        and _canon_reg(prev, prev.operands[0])
                    ):
                        set_flag_reg = _canon_reg(prev, prev.operands[0])
                        in_set_test_gap = True
                        continue
                if cmp_ins is None and pm == "cmp" and len(prev.operands) == 2:
                    op0, op1 = prev.operands[0], prev.operands[1]
                    if _canon_reg(prev, op1) == "rax" and op0.type in (X86_OP_REG, X86_OP_MEM):
                        cmp_ins = prev
                        cmp_exp_op = op0
                        continue
                    if _canon_reg(prev, op0) == "rax" and op1.type in (X86_OP_REG, X86_OP_MEM):
                        cmp_ins = prev
                        cmp_exp_op = op1
                        continue
                if pm not in _FLAG_PRESERVING_MNEMS and not (pm.startswith("set") and len(prev.operands) == 1):
                    valid_seq = False
                    break
            if in_set_test_gap:
                valid_seq = False
            if valid_seq and cx_idx is not None:
                is_retry_cas = False
                eff_jne_mode = (ins_j.mnemonic in ("jne", "jnz")) ^ (set_flag_mn in ("sete", "setz"))
                cx_ins_obj = bb.insns[cx_idx]
                cx_op0 = cx_ins_obj.operands[0] if cx_ins_obj.operands else None
                cx_rva_t = (
                    (cx_ins_obj.address - get_image_base()) + cx_ins_obj.size + int(cx_op0.mem.disp)
                    if (cx_op0 is not None and cx_op0.type == X86_OP_MEM and cx_op0.mem.base == X86_REG_RIP and cx_op0.mem.index == 0)
                    else None
                )
                cx_base_c = _canon_reg_id(cx_ins_obj, cx_op0.mem.base) if (cx_op0 is not None and cx_op0.type == X86_OP_MEM and cx_op0.mem.index == 0) else ""
                cx_disp_v = int(cx_op0.mem.disp) if (cx_op0 is not None and cx_op0.type == X86_OP_MEM) else 0
                cx_sz_v = int(cx_op0.size or 4) if cx_op0 is not None else 4
                if cmp_ins is None:
                    if eff_jne_mode:
                        if bb.succs[0] <= r_j:
                            is_retry_cas = True
                        else:
                            exp_reg = ""
                            for hi in range(cx_idx - 1, max(-1, cx_idx - 9), -1):
                                pins = bb.insns[hi]
                                pm_h = pins.mnemonic
                                pops_h = pins.operands
                                if pm_h in ("call", "ret", "int3", "ud2") or "cmpxchg" in pm_h:
                                    break
                                if pm_h == "xor" and len(pops_h) == 2 and pops_h[0].type == X86_OP_REG and pops_h[1].type == X86_OP_REG:
                                    if _canon_reg(pins, pops_h[0]) == "rax" and _canon_reg(pins, pops_h[1]) == "rax":
                                        break
                                if pm_h == "mov" and len(pops_h) == 2 and _canon_reg(pins, pops_h[0]) == "rax":
                                    if pops_h[1].type == X86_OP_IMM:
                                        break
                                    s_h = _canon_reg(pins, pops_h[1])
                                    if s_h and s_h != "rax":
                                        exp_reg = s_h
                                    break
                            tgt_bb = bb_by_start.get(bb.succs[0]) if exp_reg else None
                            reloads_exp = False
                            if tgt_bb is not None:
                                for ins_t in tgt_bb.insns:
                                    if ins_t.mnemonic == "mov" and len(ins_t.operands) == 2:
                                        if _canon_reg(ins_t, ins_t.operands[0]) == exp_reg and _canon_reg(ins_t, ins_t.operands[1]) == "rax":
                                            reloads_exp = True
                                            break
                            if reloads_exp and tgt_bb is not None:
                                seen_f: set[int] = set()
                                q_f: list[int] = [tgt_bb.start_rva]
                                while q_f:
                                    cf = q_f.pop()
                                    if cf in seen_f:
                                        continue
                                    seen_f.add(cf)
                                    for sr_f in bb_by_start[cf].succs:
                                        if sr_f == bb.start_rva:
                                            is_retry_cas = True
                                            break
                                        if sr_f in bb_by_start and sr_f not in seen_f:
                                            q_f.append(sr_f)
                                    if is_retry_cas:
                                        break
                    else:
                        tgt_rva_je = bb.succs[1]
                        reaches_retry = False
                        if tgt_rva_je == bb.start_rva:
                            reaches_retry = True
                        elif tgt_rva_je in bb_by_start:
                            seen_je: set[int] = set()
                            q_je: list[int] = [tgt_rva_je]
                            while q_je and len(seen_je) < 16:
                                cje = q_je.pop(0)
                                if cje in seen_je or cje not in bb_by_start:
                                    continue
                                bb_cje = bb_by_start[cje]
                                if any(ins_c.mnemonic in ("call", "ret", "pause", "dec") for ins_c in bb_cje.insns):
                                    continue
                                seen_je.add(cje)
                                for sr_je in bb_cje.succs:
                                    if sr_je == bb.start_rva:
                                        reaches_retry = True
                                        break
                                    if sr_je in bb_by_start and sr_je not in seen_je:
                                        q_je.append(sr_je)
                                if reaches_retry:
                                    break
                        if reaches_retry:
                            def _store_may_alias_cx(pins_s: Any, st_op: Any, rem_rev: list[Any]) -> bool:
                                st_sz = int(st_op.size or 4)
                                if cx_rva_t is not None:
                                    if st_op.mem.base == X86_REG_RIP and st_op.mem.index == 0:
                                        st_rva = (pins_s.address - get_image_base()) + pins_s.size + int(st_op.mem.disp)
                                        return not ((st_rva + st_sz) <= cx_rva_t or (cx_rva_t + cx_sz_v) <= st_rva)
                                    # Stack or heap/struct writes cannot alias global [rip + ...] CAS lock
                                    return False
                                st_base = _canon_reg_id(pins_s, st_op.mem.base) if st_op.mem.base != 0 else ""
                                if cx_base_c and cx_base_c != "rsp" and st_base == "rsp" and st_op.mem.index == 0:
                                    return False
                                if cx_base_c and st_base == cx_base_c and st_op.mem.index == 0:
                                    st_disp = int(st_op.mem.disp)
                                    if (st_disp + st_sz) <= cx_disp_v or (cx_disp_v + cx_sz_v) <= st_disp:
                                        return False
                                if cx_base_c and st_base and st_base != cx_base_c:
                                    for r_ins in rem_rev:
                                        rm_r = r_ins.mnemonic
                                        rops_r = r_ins.operands
                                        if rm_r in ("call", "ret", "int3", "ud2") or "cmpxchg" in rm_r:
                                            break
                                        if rops_r and rops_r[0].type == X86_OP_REG:
                                            rc_r = _canon_reg(r_ins, rops_r[0])
                                            if rc_r == cx_base_c:
                                                break
                                            if rc_r == st_base:
                                                if (
                                                    rm_r in ("mov", "movabs")
                                                    and len(rops_r) == 2
                                                    and rops_r[0].size == 8
                                                    and rops_r[1].type == X86_OP_MEM
                                                    and rops_r[1].mem.base != 0
                                                    and rops_r[1].mem.index == 0
                                                    and _canon_reg_id(r_ins, rops_r[1].mem.base) == cx_base_c
                                                ):
                                                    ld_disp = int(rops_r[1].mem.disp)
                                                    if (ld_disp + 8) <= cx_disp_v or (cx_disp_v + cx_sz_v) <= ld_disp:
                                                        return False
                                                break
                                return True

                            def _scan_rax_mem(ins_rev: list[Any], trk: str) -> tuple[bool | None, bool, str]:
                                for idx_m, pins_m in enumerate(ins_rev):
                                    pm_m = pins_m.mnemonic
                                    pops_m = pins_m.operands
                                    if pm_m in ("call", "ret", "int3", "ud2") or "cmpxchg" in pm_m:
                                        return None, False, trk
                                    if (
                                        pm_m != "lea"
                                        and pm_m not in ("cmp", "test", "bt", "prefetch", "prefetcht0", "prefetchnta")
                                        and pops_m
                                        and pops_m[0].type == X86_OP_MEM
                                    ):
                                        if _store_may_alias_cx(pins_m, pops_m[0], ins_rev[idx_m + 1 :]):
                                            return False, False, trk
                                    if (
                                        pm_m in ("xor", "sub")
                                        and len(pops_m) == 2
                                        and pops_m[0].type == X86_OP_REG
                                        and pops_m[1].type == X86_OP_REG
                                        and _canon_reg(pins_m, pops_m[0]) == trk
                                        and _canon_reg(pins_m, pops_m[1]) == trk
                                    ):
                                        return False, False, trk
                                    if (
                                        pm_m in ("mov", "movabs", "movzx", "movsx", "movsxd")
                                        and len(pops_m) == 2
                                        and _canon_reg(pins_m, pops_m[0]) == trk
                                    ):
                                        if pops_m[1].type == X86_OP_IMM:
                                            return False, False, trk
                                        if pops_m[1].type == X86_OP_MEM:
                                            return True, False, trk
                                        if pops_m[1].type == X86_OP_REG:
                                            nxt_r = _canon_reg(pins_m, pops_m[1])
                                            if nxt_r:
                                                trk = nxt_r
                                return None, True, trk

                            saw_mem_ld = False
                            aborted_m = False
                            rev0 = list(reversed(bb.insns[:cx_idx]))
                            r0_m, cont0_m, trk0 = _scan_rax_mem(rev0, "rax")
                            if r0_m is False:
                                aborted_m = True
                            elif r0_m is True:
                                saw_mem_ld = True
                            elif cont0_m:
                                q_m: list[tuple[BasicBlock, str, int, int]] = [
                                    (p, trk0, len(rev0), 1) for p in preds_by_start.get(bb.start_rva, [])
                                ]
                                seen_m_pairs: set[tuple[int, str, int]] = set()
                                while q_m and not aborted_m:
                                    pbb_m, trk_m, used_n, dep_m = q_m.pop(0)
                                    pk_m = (pbb_m.start_rva, trk_m, dep_m)
                                    if pk_m in seen_m_pairs:
                                        continue
                                    seen_m_pairs.add(pk_m)
                                    rem_n = max(0, 40 - used_n)
                                    if rem_n <= 0:
                                        continue
                                    p_rev = list(reversed(pbb_m.insns))[:rem_n]
                                    rm_m, cont_m, trk_nxt = _scan_rax_mem(p_rev, trk_m)
                                    if rm_m is False:
                                        aborted_m = True
                                        break
                                    if rm_m is True:
                                        saw_mem_ld = True
                                        continue
                                    if cont_m and dep_m < 3 and (used_n + len(p_rev)) < 40:
                                        for pp_m in preds_by_start.get(pbb_m.start_rva, []):
                                            q_m.append((pp_m, trk_nxt, used_n + len(p_rev), dep_m + 1))
                            if saw_mem_ld and not aborted_m:
                                is_retry_cas = True
                else:
                    if _rax_matches_expected(bb, cx_idx, cmp_ins, cmp_exp_op):
                        is_retry_cas = True
                if is_retry_cas:
                    cmpxchg_retry_brs.add(br_i)
                    if eff_jne_mode:
                        trap_set.add(br_i * 2 + 1)
                        cas_dead_edges.add((bb.start_rva, bb.succs[0]))
                    else:
                        trap_set.add(br_i * 2)
                        cas_dead_edges.add((bb.start_rva, bb.succs[1]))
        br_i += 1

    if cas_dead_edges and pe_blocks:
        entry_reach: set[int] = set()
        q_er: list[int] = [pe_blocks[0].start_rva]
        while q_er:
            ce = q_er.pop()
            if ce in entry_reach or ce not in bb_by_start:
                continue
            entry_reach.add(ce)
            for sr_e in bb_by_start[ce].succs:
                if (ce, sr_e) not in cas_dead_edges and sr_e in bb_by_start and sr_e not in entry_reach:
                    q_er.append(sr_e)
        for br_j, bb_j in br_to_block.items():
            if bb_j.start_rva not in entry_reach:
                cmpxchg_retry_brs.add(br_j)
                trap_set.add(br_j * 2)
                trap_set.add(br_j * 2 + 1)
                for sr_j in bb_j.succs:
                    cas_dead_edges.add((bb_j.start_rva, sr_j))

    def _has_cycle_in_starts(starts: set[int], dead_e: set[tuple[int, int]]) -> bool:
        for ks in starts:
            if ks not in bb_by_start:
                continue
            seen_r: set[int] = set()
            q_r: list[int] = [sr for sr in bb_by_start[ks].succs if (ks, sr) not in dead_e and sr in bb_by_start]
            while q_r:
                cu = q_r.pop()
                if cu == ks:
                    return True
                if cu in seen_r:
                    continue
                seen_r.add(cu)
                for sr in bb_by_start[cu].succs:
                    if (cu, sr) not in dead_e and sr in bb_by_start:
                        q_r.append(sr)
        return False

    # L1: Rebuild remaining non-CAS cycles inside filtered loop_scc_groups even when len(kept) == len(grp)
    filtered_groups: list[list[int]] = []
    for grp in loop_scc_groups:
        kept = [b for b in grp if b not in cmpxchg_retry_brs]
        if not kept:
            continue
        if len(kept) == len(grp) and not cas_dead_edges:
            filtered_groups.append(kept)
            continue
        kept_starts = {br_to_block[b].start_rva for b in kept if b in br_to_block}
        if _has_cycle_in_starts(kept_starts, cas_dead_edges):
            filtered_groups.append(kept)

    # L2: Eliminate loop-invariant pure-read spin-wait SCCs (zero upward-exposed written GPR/XMM/flags)
    _SPIN_FULL_FLAG_MNEMS = frozenset({
        "cmp", "test", "and", "or", "xor", "add", "sub",
        "ucomiss", "ucomisd", "comiss", "comisd", "vptest", "ptest", "vucomiss", "vucomisd",
    })
    _SPIN_NO_WRITE_OP0 = frozenset({
        "pause", "nop", "endbr64", "lfence", "mfence", "sfence", "jmp",
        "cmp", "test", "bt", "ucomiss", "ucomisd", "comiss", "comisd", "vucomiss", "vucomisd", "vptest", "ptest",
    })
    _SPIN_SAFE_MNEMS = _SPIN_NO_WRITE_OP0 | frozenset({
        "mov", "movzx", "movsx", "movsxd", "lea", "and", "or", "xor", "add", "sub",
        "shr", "shl", "sar", "ror", "rol", "not", "btr", "bts", "bsf", "bsr",
        "cdqe", "cwde", "cbw", "movd", "movq", "movss", "movsd", "movaps", "movups",
        "vmovd", "vmovq", "vmovss", "vmovsd", "vmovaps", "vmovups",
    }) | frozenset(JCC_MAP.keys())

    def _is_spin_insn_allowed(ins_s: Any) -> bool:
        m_s = ins_s.mnemonic
        if m_s in _SPIN_SAFE_MNEMS:
            return True
        if m_s.startswith("set") and len(ins_s.operands) == 1:
            return True
        if m_s.startswith("cmov") and len(ins_s.operands) == 2:
            return True
        return False

    def _spin_scc_for_grp(grp: list[int], dead_e: set[tuple[int, int]]) -> set[int]:
        g_starts = {br_to_block[b].start_rva for b in grp if b in br_to_block}
        if not g_starts:
            return set()
        fwd: set[int] = set()
        q_f2 = list(g_starts)
        while q_f2:
            cu = q_f2.pop()
            if cu in fwd or cu not in bb_by_start:
                continue
            fwd.add(cu)
            for sr in bb_by_start[cu].succs:
                if (cu, sr) not in dead_e and sr in bb_by_start and sr not in fwd:
                    q_f2.append(sr)
        rev: dict[int, list[int]] = {}
        for u_r, bb_u in bb_by_start.items():
            if u_r not in fwd:
                continue
            for v_r in bb_u.succs:
                if (u_r, v_r) not in dead_e and v_r in fwd:
                    rev.setdefault(v_r, []).append(u_r)
        bwd: set[int] = set()
        q_b2 = list(g_starts)
        while q_b2:
            cu = q_b2.pop()
            if cu in bwd or cu not in fwd:
                continue
            bwd.add(cu)
            for pr in rev.get(cu, ()):
                if pr not in bwd:
                    q_b2.append(pr)
        return fwd & bwd

    def _is_pure_spin_wait_grp(grp: list[int]) -> set[int] | None:
        scc_bbs = _spin_scc_for_grp(grp, cas_dead_edges)
        if not scc_bbs:
            return None
        tot_b = sum(sum(ins_sz.size for ins_sz in bb_by_start[s].insns) for s in scc_bbs)
        if tot_b <= 0 or tot_b > 128:
            return None
        has_mem_read = False
        all_w_g: set[str] = set()
        all_w_x: set[int] = set()
        any_w_f = False
        per_ins_rw: dict[int, list[tuple[dict[str, int], dict[str, int], set[int], set[int], bool, bool, bool]]] = {}

        def _is_failing_cmpxchg_in_bb(bb_cand: BasicBlock, idx_c: int) -> bool:
            if not bb_cand.insns or len(bb_cand.succs) != 2:
                return False
            term_m = bb_cand.insns[-1].mnemonic
            if term_m in ("je", "jz"):
                if bb_cand.succs[0] in scc_bbs:
                    return False
            elif term_m in ("jne", "jnz"):
                if bb_cand.succs[1] in scc_bbs:
                    return False
            else:
                return False
            for k_c in range(idx_c + 1, len(bb_cand.insns) - 1):
                if bb_cand.insns[k_c].mnemonic not in _FLAG_PRESERVING_MNEMS:
                    return False
            return True

        for s_rva in scc_bbs:
            bb_s = bb_by_start[s_rva]
            blk_rw = []
            for idx_s, ins_s in enumerate(bb_s.insns):
                m_s = ins_s.mnemonic
                ops_s = ins_s.operands
                is_fail_cx = ("cmpxchg" in m_s and _is_failing_cmpxchg_in_bb(bb_s, idx_s))
                if not is_fail_cx and not _is_spin_insn_allowed(ins_s):
                    return None
                if is_fail_cx:
                    if not ops_s or ops_s[0].type != X86_OP_MEM or ops_s[0].mem.segment != 0:
                        return None
                    has_mem_read = True
                    r_g_cx: dict[str, int] = {"rax": int(ops_s[0].size or 4)}
                    if ops_s[0].mem.base != 0 and ops_s[0].mem.base != X86_REG_RIP:
                        rnb_c = ins_s.reg_name(ops_s[0].mem.base)
                        if rnb_c in GPR_TABLE:
                            r_g_cx[GPR_TABLE[rnb_c][0]] = 8
                    if ops_s[0].mem.index != 0:
                        rni_c = ins_s.reg_name(ops_s[0].mem.index)
                        if rni_c in GPR_TABLE:
                            r_g_cx[GPR_TABLE[rni_c][0]] = 8
                    if len(ops_s) >= 2 and ops_s[1].type == X86_OP_REG:
                        rn1_c = ins_s.reg_name(ops_s[1].reg)
                        if rn1_c in GPR_TABLE:
                            cn1_c = GPR_TABLE[rn1_c][0]
                            r_g_cx[cn1_c] = max(r_g_cx.get(cn1_c, 0), int(ops_s[1].size or 4))
                    sz_cx = int(ops_s[0].size or 4)
                    w_g_cx = {"rax": 8 if sz_cx >= 4 else sz_cx}
                    all_w_g.update(w_g_cx.keys())
                    any_w_f = True
                    blk_rw.append((r_g_cx, w_g_cx, set(), set(), False, True, True))
                    continue
                if m_s != "lea":
                    for o_i, op_s in enumerate(ops_s):
                        if op_s.type == X86_OP_MEM:
                            if op_s.mem.segment != 0:
                                return None
                            if o_i == 0 and m_s not in _SPIN_NO_WRITE_OP0 and m_s not in JCC_MAP:
                                return None
                            has_mem_read = True
                elif ops_s and ops_s[0].type == X86_OP_MEM:
                    return None

                r_g: dict[str, int] = {}
                w_g: dict[str, int] = {}
                r_x: set[int] = set()
                w_x: set[int] = set()
                r_f = False
                w_f_any = False
                w_f_all = False

                is_zero_idiom = (
                    m_s in ("xor", "sub")
                    and len(ops_s) == 2
                    and ops_s[0].type == X86_OP_REG
                    and ops_s[1].type == X86_OP_REG
                    and ins_s.reg_name(ops_s[0].reg) == ins_s.reg_name(ops_s[1].reg)
                    and ops_s[0].size >= 4
                )
                if is_zero_idiom:
                    rn0 = ins_s.reg_name(ops_s[0].reg)
                    if rn0 not in GPR_TABLE:
                        return None
                    cn0 = GPR_TABLE[rn0][0]
                    if cn0 == "rsp":
                        return None
                    w_g[cn0] = 8
                    w_f_any = True
                    w_f_all = True
                else:
                    try:
                        regs_r, regs_w = ins_s.regs_access()
                    except Exception:
                        return None
                    for rid in regs_r:
                        rn = ins_s.reg_name(rid)
                        if rn == "rflags":
                            r_f = True
                        elif rn in GPR_TABLE:
                            cn, gw, md, _ = GPR_TABLE[rn]
                            rw_eff = 2 if md == "hi8" else gw
                            r_g[cn] = max(r_g.get(cn, 0), rw_eff)
                        elif rn in XMM_TABLE:
                            r_x.add(XMM_TABLE[rn])
                        elif rn in YMM_TABLE:
                            r_x.add(YMM_TABLE[rn])
                    for op_s in ops_s:
                        if op_s.type == X86_OP_MEM:
                            if op_s.mem.base != 0 and op_s.mem.base != X86_REG_RIP:
                                rnb = ins_s.reg_name(op_s.mem.base)
                                if rnb in GPR_TABLE:
                                    cnb = GPR_TABLE[rnb][0]
                                    r_g[cnb] = max(r_g.get(cnb, 0), 8)
                            if op_s.mem.index != 0:
                                rni = ins_s.reg_name(op_s.mem.index)
                                if rni in GPR_TABLE:
                                    cni = GPR_TABLE[rni][0]
                                    r_g[cni] = max(r_g.get(cni, 0), 8)
                    for rid in regs_w:
                        rn = ins_s.reg_name(rid)
                        if rn == "rflags":
                            w_f_any = True
                        elif rn in GPR_TABLE:
                            cn, gw, md, _ = GPR_TABLE[rn]
                            if cn == "rsp":
                                return None
                            ww_eff = 8 if gw >= 4 else (2 if md == "hi8" else gw)
                            if m_s.startswith("cmov"):
                                r_g[cn] = max(r_g.get(cn, 0), 8)
                            else:
                                w_g[cn] = max(w_g.get(cn, 0), ww_eff)
                        elif rn in XMM_TABLE:
                            if m_s.startswith("v") or m_s in ("movaps", "movups", "movd", "movq"):
                                w_x.add(XMM_TABLE[rn])
                            else:
                                all_w_x.add(XMM_TABLE[rn])
                                r_x.add(XMM_TABLE[rn])
                        elif rn in YMM_TABLE:
                            w_x.add(YMM_TABLE[rn])
                    w_f_all = w_f_any and (m_s in _SPIN_FULL_FLAG_MNEMS)

                all_w_g.update(w_g.keys())
                all_w_x.update(w_x)
                if w_f_any:
                    any_w_f = True
                blk_rw.append((r_g, w_g, r_x, w_x, r_f, w_f_any, w_f_all))
            per_ins_rw[s_rva] = blk_rw

        if not has_mem_read:
            return None

        live_in_g: dict[int, dict[str, int]] = {s: {} for s in scc_bbs}
        live_in_x: dict[int, set[int]] = {s: set() for s in scc_bbs}
        live_in_f: dict[int, bool] = {s: False for s in scc_bbs}
        changed_l = True
        while changed_l:
            changed_l = False
            for s_rva in scc_bbs:
                og: dict[str, int] = {}
                ox: set[int] = set()
                of = False
                for sr in bb_by_start[s_rva].succs:
                    if (s_rva, sr) not in cas_dead_edges and sr in scc_bbs:
                        for kg, vw in live_in_g[sr].items():
                            og[kg] = max(og.get(kg, 0), vw)
                        ox.update(live_in_x[sr])
                        if live_in_f[sr]:
                            of = True
                for r_g, w_g, r_x, w_x, r_f, _w_fa, w_fall in reversed(per_ins_rw[s_rva]):
                    for kg, ww in w_g.items():
                        if og.get(kg, 99) <= ww:
                            og.pop(kg, None)
                    for kg, rw in r_g.items():
                        og[kg] = max(og.get(kg, 0), rw)
                    ox.difference_update(w_x)
                    ox.update(r_x)
                    if w_fall:
                        of = False
                    if r_f:
                        of = True
                if og != live_in_g[s_rva] or ox != live_in_x[s_rva] or of != live_in_f[s_rva]:
                    live_in_g[s_rva] = og
                    live_in_x[s_rva] = ox
                    live_in_f[s_rva] = of
                    changed_l = True

        def _is_acyclic_without(h_skip: int) -> bool:
            color: dict[int, int] = {}
            for start_n in scc_bbs:
                if start_n == h_skip or start_n in color:
                    continue
                stack_c: list[tuple[int, int]] = [(start_n, 0)]
                color[start_n] = 1
                while stack_c:
                    u_c, i_c = stack_c[-1]
                    succs_c = [
                        sr for sr in bb_by_start[u_c].succs
                        if sr in scc_bbs and sr != h_skip and (u_c, sr) not in cas_dead_edges
                    ]
                    if i_c < len(succs_c):
                        stack_c[-1] = (u_c, i_c + 1)
                        v_c = succs_c[i_c]
                        cv = color.get(v_c, 0)
                        if cv == 1:
                            return False
                        if cv == 0:
                            color[v_c] = 1
                            stack_c.append((v_c, 0))
                    else:
                        color[u_c] = 2
                        stack_c.pop()
            return True

        for h_cand in sorted(scc_bbs):
            if (set(live_in_g[h_cand].keys()) & all_w_g) or (live_in_x[h_cand] & all_w_x) or (live_in_f[h_cand] and any_w_f):
                continue
            if _is_acyclic_without(h_cand):
                return scc_bbs
        return None

    _BACKOFF_EXTRA_MNEMS = frozenset({"shlx", "shrx", "sarx", "rorx", "inc", "dec"})

    def _is_backoff_spinlock_grp(grp: list[int]) -> set[int] | None:
        scc_bbs = _spin_scc_for_grp(grp, cas_dead_edges)
        if not scc_bbs:
            return None
        tot_b = sum(sum(ins_sz.size for ins_sz in bb_by_start[s].insns) for s in scc_bbs)
        if tot_b <= 0 or tot_b > 256:
            return None
        has_zero_cx = False
        cx_mem_key: tuple[str, int] | None = None
        for s_rva in scc_bbs:
            bb_s = bb_by_start[s_rva]
            for idx_s, ins_s in enumerate(bb_s.insns):
                m_s = ins_s.mnemonic
                ops_s = ins_s.operands
                if m_s in ("call", "ret", "int3", "ud2"):
                    return None
                if "cmpxchg" in m_s:
                    if not ops_s or ops_s[0].type != X86_OP_MEM or ops_s[0].mem.segment != 0:
                        return None
                    # Confirm expected rax is constant 0 (xor eax, eax / mov eax, 0) in same block
                    exp_zero = False
                    for hi_s in range(idx_s - 1, -1, -1):
                        pins_h = bb_s.insns[hi_s]
                        pm_h = pins_h.mnemonic
                        pops_h = pins_h.operands
                        if pm_h in ("xor", "sub") and len(pops_h) == 2 and pops_h[0].type == X86_OP_REG and pops_h[1].type == X86_OP_REG:
                            if _canon_reg(pins_h, pops_h[0]) == "rax" and _canon_reg(pins_h, pops_h[1]) == "rax":
                                exp_zero = True
                                break
                        if pm_h == "mov" and len(pops_h) == 2 and _canon_reg(pins_h, pops_h[0]) == "rax":
                            if pops_h[1].type == X86_OP_IMM and int(pops_h[1].imm) == 0:
                                exp_zero = True
                            break
                    if not exp_zero:
                        return None
                    has_zero_cx = True
                    if ops_s[0].mem.base == X86_REG_RIP and ops_s[0].mem.index == 0:
                        cx_mem_key = ("rip", (ins_s.address - get_image_base()) + ins_s.size + int(ops_s[0].mem.disp))
                    else:
                        cx_mem_key = (_canon_reg_id(ins_s, ops_s[0].mem.base), int(ops_s[0].mem.disp))
                    continue
                if not (_is_spin_insn_allowed(ins_s) or m_s in _BACKOFF_EXTRA_MNEMS):
                    return None
                if m_s not in ("lea", "cmp", "test", "bt", "prefetch", "prefetcht0", "prefetchnta") and m_s not in JCC_MAP:
                    if ops_s and ops_s[0].type == X86_OP_MEM:
                        if ops_s[0].mem.segment != 0 or _canon_reg_id(ins_s, ops_s[0].mem.base) != "rsp" or ops_s[0].mem.index != 0:
                            return None
        if not has_zero_cx:
            return None
        # Confirm at least one CAS exit edge leaves scc_bbs while retry edge stays in scc_bbs
        has_exit = False
        for b_idx_s in grp:
            bb_x = br_to_block.get(b_idx_s)
            if bb_x is None or len(bb_x.succs) != 2:
                continue
            if any("cmpxchg" in ix.mnemonic for ix in bb_x.insns):
                t_in_x = bb_x.succs[0] in scc_bbs
                f_in_x = bb_x.succs[1] in scc_bbs
                if t_in_x != f_in_x:
                    has_exit = True
                    break
        if not has_exit:
            return None
        return scc_bbs

    if filtered_groups:
        kept_groups_l2: list[list[int]] = []
        spin_removed_any = False
        backoff_dead_any = False
        for grp in filtered_groups:
            scc_sw = _is_pure_spin_wait_grp(grp)
            if scc_sw is not None:
                spin_removed_any = True
                for b in grp:
                    bb_sw = br_to_block.get(b)
                    if bb_sw is not None and len(bb_sw.succs) == 2:
                        t_in = bb_sw.succs[0] in scc_sw
                        f_in = bb_sw.succs[1] in scc_sw
                        if t_in and not f_in:
                            trap_set.add(b * 2 + 1)
                            cas_dead_edges.add((bb_sw.start_rva, bb_sw.succs[0]))
                        elif f_in and not t_in:
                            trap_set.add(b * 2)
                            cas_dead_edges.add((bb_sw.start_rva, bb_sw.succs[1]))
                continue
            scc_bk = _is_backoff_spinlock_grp(grp)
            if scc_bk is not None:
                spin_removed_any = True
                backoff_dead_any = True
                for b in grp:
                    bb_bk = br_to_block.get(b)
                    if bb_bk is not None and len(bb_bk.succs) == 2:
                        t_in = bb_bk.succs[0] in scc_bk
                        f_in = bb_bk.succs[1] in scc_bk
                        if t_in and not f_in:
                            trap_set.add(b * 2 + 1)
                            cas_dead_edges.add((bb_bk.start_rva, bb_bk.succs[0]))
                        elif f_in and not t_in:
                            trap_set.add(b * 2)
                            cas_dead_edges.add((bb_bk.start_rva, bb_bk.succs[1]))
                # Also prune direct fast-path `cmpxchg; cmp eax, 1; jcc <scc_bk>` contention entry edges
                for br_f, bb_f in br_to_block.items():
                    if bb_f.start_rva in scc_bk or len(bb_f.succs) != 2:
                        continue
                    if not any("cmpxchg" in ix.mnemonic for ix in bb_f.insns):
                        continue
                    def _reaches_scc_linear(sr_start: int) -> bool:
                        cur_l = sr_start
                        for _ in range(3):
                            if cur_l in scc_bk:
                                return True
                            bb_l = bb_by_start.get(cur_l)
                            if bb_l is None or len(bb_l.succs) != 1:
                                return False
                            if any(ix.mnemonic in ("call", "ret", "int3", "ud2") or "cmpxchg" in ix.mnemonic for ix in bb_l.insns):
                                return False
                            cur_l = bb_l.succs[0]
                        return cur_l in scc_bk

                    t_to = _reaches_scc_linear(bb_f.succs[0])
                    f_to = _reaches_scc_linear(bb_f.succs[1])
                    if t_to != f_to:
                        if t_to:
                            trap_set.add(br_f * 2 + 1)
                            cas_dead_edges.add((bb_f.start_rva, bb_f.succs[0]))
                        else:
                            trap_set.add(br_f * 2)
                            cas_dead_edges.add((bb_f.start_rva, bb_f.succs[1]))
                continue
            kept_groups_l2.append(grp)
        if backoff_dead_any and pe_blocks:
            entry_reach_bk: set[int] = set()
            q_eb: list[int] = [pe_blocks[0].start_rva]
            while q_eb:
                ceb = q_eb.pop()
                if ceb in entry_reach_bk or ceb not in bb_by_start:
                    continue
                entry_reach_bk.add(ceb)
                for sr_eb in bb_by_start[ceb].succs:
                    if (ceb, sr_eb) not in cas_dead_edges and sr_eb in bb_by_start and sr_eb not in entry_reach_bk:
                        q_eb.append(sr_eb)
            for br_j2, bb_j2 in br_to_block.items():
                if bb_j2.start_rva not in entry_reach_bk:
                    trap_set.add(br_j2 * 2)
                    trap_set.add(br_j2 * 2 + 1)
                    for sr_j2 in bb_j2.succs:
                        cas_dead_edges.add((bb_j2.start_rva, sr_j2))
        if spin_removed_any:
            filtered_groups = [
                g for g in kept_groups_l2
                if _has_cycle_in_starts({br_to_block[b].start_rva for b in g if b in br_to_block}, cas_dead_edges)
            ]

    # V23-L6b: 1-block & 2-block pure-read self-spin edge pruning (even inside cmpxchg SCCs)
    if filtered_groups:
        _SELF_SPIN_FORBIDDEN = frozenset({"call", "ret", "int3", "ud2", "rdtsc", "rdtscp", "rdrand", "rdseed"})
        self_spin_brs: set[int] = set()
        for br_i, bb_s in sorted(br_to_block.items()):
            if len(bb_s.succs) != 2:
                continue
            t_rva, f_rva = bb_s.succs[0], bb_s.succs[1]
            if (br_i * 2 + 1) in trap_set or (br_i * 2) in trap_set:
                continue
            t_self = (t_rva == bb_s.start_rva)
            f_self = (f_rva == bb_s.start_rva)
            cyc_blocks: list[BasicBlock] = []
            cyc_is_taken = False
            cyc_tgt = 0
            if t_self != f_self:
                cyc_tgt = bb_s.start_rva
                if (bb_s.start_rva, cyc_tgt) not in cas_dead_edges:
                    cyc_blocks = [bb_s]
                    cyc_is_taken = t_self
            elif not t_self and not f_self:
                t_ok = (
                    t_rva in bb_by_start
                    and t_rva != bb_s.start_rva
                    and len(bb_by_start[t_rva].succs) == 1
                    and bb_by_start[t_rva].succs[0] == bb_s.start_rva
                    and (bb_s.start_rva, t_rva) not in cas_dead_edges
                    and (t_rva, bb_s.start_rva) not in cas_dead_edges
                )
                f_ok = (
                    f_rva in bb_by_start
                    and f_rva != bb_s.start_rva
                    and len(bb_by_start[f_rva].succs) == 1
                    and bb_by_start[f_rva].succs[0] == bb_s.start_rva
                    and (bb_s.start_rva, f_rva) not in cas_dead_edges
                    and (f_rva, bb_s.start_rva) not in cas_dead_edges
                )
                if t_ok != f_ok:
                    cyc_is_taken = t_ok
                    cyc_tgt = t_rva if t_ok else f_rva
                    cyc_blocks = [bb_s, bb_by_start[cyc_tgt]]
            if not cyc_blocks:
                continue
            tot_sb = sum(ins_sz.size for b_c in cyc_blocks for ins_sz in b_c.insns)
            if tot_sb <= 0 or tot_sb > 128:
                continue
            valid_sb = True
            has_mem_read_sb = False
            all_w_g_sb: set[str] = set()
            all_w_x_sb: set[int] = set()
            any_w_f_sb = False
            blk_rws_sb: list[list[tuple[dict[str, int], dict[str, int], set[int], set[int], bool, bool, bool]]] = []
            for b_c in cyc_blocks:
                one_rw: list[tuple[dict[str, int], dict[str, int], set[int], set[int], bool, bool, bool]] = []
                for ins_s in b_c.insns:
                    m_s = ins_s.mnemonic
                    ops_s = ins_s.operands
                    if m_s in _SELF_SPIN_FORBIDDEN or "cmpxchg" in m_s or "xchg" in m_s or not _is_spin_insn_allowed(ins_s):
                        valid_sb = False
                        break
                    if m_s != "lea":
                        for o_i, op_s in enumerate(ops_s):
                            if op_s.type == X86_OP_MEM:
                                if op_s.mem.segment != 0:
                                    valid_sb = False
                                    break
                                if o_i == 0 and m_s not in _SPIN_NO_WRITE_OP0 and m_s not in JCC_MAP:
                                    valid_sb = False
                                    break
                                has_mem_read_sb = True
                    elif ops_s and ops_s[0].type == X86_OP_MEM:
                        valid_sb = False
                    if not valid_sb:
                        break
                    r_g: dict[str, int] = {}
                    w_g: dict[str, int] = {}
                    r_x: set[int] = set()
                    w_x: set[int] = set()
                    r_f = False
                    w_f_any = False
                    w_f_all = False
                    is_zero_idiom = (
                        m_s in ("xor", "sub")
                        and len(ops_s) == 2
                        and ops_s[0].type == X86_OP_REG
                        and ops_s[1].type == X86_OP_REG
                        and ins_s.reg_name(ops_s[0].reg) == ins_s.reg_name(ops_s[1].reg)
                        and ops_s[0].size >= 4
                    )
                    if is_zero_idiom:
                        rn0 = ins_s.reg_name(ops_s[0].reg)
                        if rn0 not in GPR_TABLE:
                            valid_sb = False
                            break
                        cn0 = GPR_TABLE[rn0][0]
                        if cn0 == "rsp":
                            valid_sb = False
                            break
                        w_g[cn0] = 8
                        w_f_any = True
                        w_f_all = True
                    else:
                        try:
                            regs_r, regs_w = ins_s.regs_access()
                        except Exception:
                            valid_sb = False
                            break
                        for rid in regs_r:
                            rn = ins_s.reg_name(rid)
                            if rn == "rflags":
                                r_f = True
                            elif rn in GPR_TABLE:
                                cn, gw, md, _ = GPR_TABLE[rn]
                                r_g[cn] = max(r_g.get(cn, 0), 2 if md == "hi8" else gw)
                            elif rn in XMM_TABLE:
                                r_x.add(XMM_TABLE[rn])
                            elif rn in YMM_TABLE:
                                r_x.add(YMM_TABLE[rn])
                        for op_s in ops_s:
                            if op_s.type == X86_OP_MEM:
                                if op_s.mem.base != 0 and op_s.mem.base != X86_REG_RIP:
                                    rnb = ins_s.reg_name(op_s.mem.base)
                                    if rnb in GPR_TABLE:
                                        cnb = GPR_TABLE[rnb][0]
                                        r_g[cnb] = max(r_g.get(cnb, 0), 8)
                                if op_s.mem.index != 0:
                                    rni = ins_s.reg_name(op_s.mem.index)
                                    if rni in GPR_TABLE:
                                        cni = GPR_TABLE[rni][0]
                                        r_g[cni] = max(r_g.get(cni, 0), 8)
                        for rid in regs_w:
                            rn = ins_s.reg_name(rid)
                            if rn == "rflags":
                                w_f_any = True
                            elif rn in GPR_TABLE:
                                cn, gw, md, _ = GPR_TABLE[rn]
                                if cn == "rsp":
                                    valid_sb = False
                                    break
                                ww_eff = 8 if gw >= 4 else (2 if md == "hi8" else gw)
                                if m_s.startswith("cmov"):
                                    r_g[cn] = max(r_g.get(cn, 0), 8)
                                else:
                                    w_g[cn] = max(w_g.get(cn, 0), ww_eff)
                            elif rn in XMM_TABLE:
                                if m_s.startswith("v") or m_s in ("movaps", "movups", "movd", "movq"):
                                    w_x.add(XMM_TABLE[rn])
                                else:
                                    all_w_x_sb.add(XMM_TABLE[rn])
                                    r_x.add(XMM_TABLE[rn])
                            elif rn in YMM_TABLE:
                                w_x.add(YMM_TABLE[rn])
                        if not valid_sb:
                            break
                        w_f_all = w_f_any and (m_s in _SPIN_FULL_FLAG_MNEMS)
                    all_w_g_sb.update(w_g.keys())
                    all_w_x_sb.update(w_x)
                    if w_f_any:
                        any_w_f_sb = True
                    one_rw.append((r_g, w_g, r_x, w_x, r_f, w_f_any, w_f_all))
                if not valid_sb:
                    break
                blk_rws_sb.append(one_rw)
            if not valid_sb or not has_mem_read_sb:
                continue
            og: dict[str, int] = {}
            ox: set[int] = set()
            of = False
            for _pass in range(2):
                for one_rw in reversed(blk_rws_sb):
                    for r_g, w_g, r_x, w_x, r_f, _w_fa, w_fall in reversed(one_rw):
                        for kg, ww in w_g.items():
                            if og.get(kg, 99) <= ww:
                                og.pop(kg, None)
                        for kg, rw in r_g.items():
                            og[kg] = max(og.get(kg, 0), rw)
                        ox.difference_update(w_x)
                        ox.update(r_x)
                        if w_fall:
                            of = False
                        if r_f:
                            of = True
            if (set(og.keys()) & all_w_g_sb) or (ox & all_w_x_sb) or (of and any_w_f_sb):
                continue
            trap_set.add(br_i * 2 + 1 if cyc_is_taken else br_i * 2)
            cas_dead_edges.add((bb_s.start_rva, cyc_tgt))
            self_spin_brs.add(br_i)

        if self_spin_brs:
            new_groups_sb: list[list[int]] = []
            for grp in filtered_groups:
                kept_g = [
                    b for b in grp
                    if b in br_to_block and any(
                        (br_to_block[b].start_rva, sr) not in cas_dead_edges
                        for si, sr in enumerate(br_to_block[b].succs)
                        if sr in bb_by_start and (
                            len(br_to_block[b].succs) != 2 or ((b * 2 + (1 if si == 0 else 0)) not in trap_set)
                        )
                    )
                ]
                final_g: list[int] = []
                for b in kept_g:
                    if b in self_spin_brs and not _has_cycle_in_starts({br_to_block[b].start_rva}, cas_dead_edges):
                        continue
                    final_g.append(b)
                if final_g and _has_cycle_in_starts({br_to_block[b].start_rva for b in final_g}, cas_dead_edges):
                    new_groups_sb.append(final_g)
            filtered_groups = new_groups_sb

    return filtered_groups, sorted(trap_set), jcc_rva_to_idx


def _mark_finite_ucomi_dead_jp_v23(
    pe: PeContext | _CfgPeProxy,
    blocks: list[BasicBlock],
    trap_edges: list[int],
    jcc_rva_to_idx: dict[int, int] | None = None,
) -> list[int]:
    """V23-L6d: Prune `jp`/`jnp` NaN branch when preceding `ucomi*` operands are provably finite."""
    pe_blocks = sorted(blocks, key=lambda b: b.start_rva)
    bb_by_start = {bb.start_rva: bb for bb in pe_blocks}
    preds_by_start: dict[int, list[BasicBlock]] = {bb.start_rva: [] for bb in pe_blocks}
    for bb in pe_blocks:
        for sr in bb.succs:
            if sr in preds_by_start:
                preds_by_start[sr].append(bb)

    ro_sections = [s for s in (getattr(pe, "sections", None) or ()) if (int(s.get("chars", 0)) & 0x80000000) == 0]

    def _read_rip_finite_bound(ins_o: Any, op_o: Any, nbytes: int) -> float | None:
        if op_o.type != X86_OP_MEM or op_o.mem.segment != 0 or op_o.mem.base != X86_REG_RIP or op_o.mem.index != 0:
            return None
        tgt_rva = (ins_o.address - get_image_base()) + ins_o.size + int(op_o.mem.disp)
        if ro_sections:
            in_ro = any(int(s["vaddr"]) <= tgt_rva and tgt_rva + nbytes <= int(s["vaddr"]) + int(s["vsize"]) for s in ro_sections)
            if not in_ro:
                return None
        try:
            raw = pe.read_bytes(tgt_rva, nbytes)
        except Exception:
            return None
        if len(raw) != nbytes:
            return None
        try:
            if nbytes == 4:
                vals = (struct.unpack("<f", raw)[0],)
            elif nbytes == 8:
                vals = (struct.unpack("<d", raw)[0],)
            elif nbytes == 16:
                vals = struct.unpack("<4f", raw)
            else:
                return None
        except Exception:
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        return max(abs(float(v)) for v in vals)

    def _op_xmm_idx(ins_o: Any, op_o: Any) -> int | None:
        if op_o.type != X86_OP_REG:
            return None
        rn = ins_o.reg_name(op_o.reg)
        return XMM_TABLE.get(rn) if rn in XMM_TABLE else YMM_TABLE.get(rn)

    def _written_xmms_of(ins_o: Any) -> set[int]:
        out: set[int] = set()
        if ins_o.mnemonic == "call":
            return set(range(6))
        try:
            _, regs_w = ins_o.regs_access()
            for rid in regs_w:
                rn = ins_o.reg_name(rid)
                if rn in XMM_TABLE:
                    out.add(XMM_TABLE[rn])
                elif rn in YMM_TABLE:
                    out.add(YMM_TABLE[rn])
        except Exception:
            if ins_o.operands and ins_o.operands[0].type == X86_OP_REG:
                xi = _op_xmm_idx(ins_o, ins_o.operands[0])
                if xi is not None:
                    out.add(xi)
        return out

    trap_set = set(int(x) for x in trap_edges)
    br_i = 0
    for bb in pe_blocks:
        if not bb.insns or bb.insns[-1].mnemonic not in JCC_MAP:
            continue
        ins_j = bb.insns[-1]
        r_j = ins_j.address - get_image_base()
        eff_br = jcc_rva_to_idx[r_j] if (jcc_rva_to_idx is not None and r_j in jcc_rva_to_idx) else br_i
        br_i += 1
        if len(bb.succs) != 2 or ins_j.mnemonic not in ("jp", "jpe", "jnp", "jpo"):
            continue
        if (eff_br * 2) in trap_set or (eff_br * 2 + 1) in trap_set:
            continue

        # Collect straightline unique-predecessor window up to 4 blocks / 64 insns
        chain: list[BasicBlock] = [bb]
        cur_bb = bb
        seen_ch: set[int] = {bb.start_rva}
        for _ in range(3):
            preds_c = preds_by_start.get(cur_bb.start_rva, [])
            if len(preds_c) != 1:
                break
            pbb = preds_c[0]
            if pbb.start_rva in seen_ch:
                break
            seen_ch.add(pbb.start_rva)
            if pbb.insns and pbb.insns[-1].mnemonic in ("je", "jz", "jne", "jnz", "jp", "jpe", "jnp", "jpo", "jmp"):
                chain.append(pbb)
                cur_bb = pbb
            elif pbb.insns and pbb.insns[-1].mnemonic not in JCC_MAP:
                chain.append(pbb)
                cur_bb = pbb
            else:
                break

        win_insns: list[Any] = []
        for c_i, ch_b in enumerate(reversed(chain)):
            part = ch_b.insns[:-1] if (c_i == len(chain) - 1 or (ch_b.insns and (ch_b.insns[-1].mnemonic in JCC_MAP or ch_b.insns[-1].mnemonic == "jmp"))) else ch_b.insns
            win_insns.extend(part)
        if len(win_insns) > 64:
            win_insns = win_insns[-64:]

        # Find last flag-writing instruction in win_insns
        ucomi_idx: int | None = None
        for wi in range(len(win_insns) - 1, -1, -1):
            iw = win_insns[wi]
            mw = iw.mnemonic
            if mw in ("ucomiss", "ucomisd", "vucomiss", "vucomisd"):
                ucomi_idx = wi
                break
            if mw in _FLAG_PRESERVING_MNEMS or mw.startswith("vmov") or mw in ("movss", "movsd", "movaps", "movups", "movdqa", "movdqu", "movd", "movq", "movshdup", "movsldup", "pshufd", "shufps"):
                continue
            try:
                _, rw_f = iw.regs_access()
                if any(iw.reg_name(rid) == "rflags" for rid in rw_f):
                    break
            except Exception:
                break
        if ucomi_idx is None:
            continue
        u_ins = win_insns[ucomi_idx]
        if len(u_ins.operands) != 2:
            continue

        finite_xmms: dict[int, float] = {}
        for ins_w in win_insns[:ucomi_idx]:
            mw = ins_w.mnemonic
            ops_w = ins_w.operands
            if mw in ("xorps", "xorpd", "pxor", "vxorps", "vxorpd", "vpxor") and len(ops_w) >= 2:
                d_x = _op_xmm_idx(ins_w, ops_w[0])
                s1 = _op_xmm_idx(ins_w, ops_w[1])
                s2 = _op_xmm_idx(ins_w, ops_w[-1])
                if d_x is not None and s1 is not None and s1 == s2:
                    finite_xmms[d_x] = 0.0
                    continue
            if mw in ("cvtsi2ss", "vcvtsi2ss", "cvtsi2sd", "vcvtsi2sd", "cvtdq2ps", "vcvtdq2ps") and ops_w and ops_w[0].type == X86_OP_REG:
                d_x = _op_xmm_idx(ins_w, ops_w[0])
                if d_x is not None:
                    is_i64 = ("si2" in mw and ops_w[-1].size == 8)
                    finite_xmms[d_x] = 9.3e18 if is_i64 else 2.2e9
                    continue
            if mw in ("movss", "vmovss", "movsd", "vmovsd", "movaps", "vmovaps", "movups", "vmovups", "movdqa", "vmovdqa", "movdqu", "vmovdqu", "vbroadcastss", "movshdup", "vmovshdup", "movsldup", "vmovsldup", "pshufd", "vpshufd", "shufps", "vshufps", "vpermilps") and ops_w and ops_w[0].type == X86_OP_REG:
                d_x = _op_xmm_idx(ins_w, ops_w[0])
                if d_x is not None:
                    src_op = ops_w[1] if len(ops_w) >= 2 else None
                    if len(ops_w) >= 3 and mw in ("vmovss", "vmovsd", "vshufps"):
                        b1 = finite_xmms.get(_op_xmm_idx(ins_w, ops_w[1])) if ops_w[1].type == X86_OP_REG else None
                        s2x = _op_xmm_idx(ins_w, ops_w[2])
                        b2 = finite_xmms.get(s2x) if s2x is not None else None
                        if b1 is not None and b2 is not None:
                            finite_xmms[d_x] = max(b1, b2)
                        else:
                            finite_xmms.pop(d_x, None)
                        continue
                    if src_op is not None and src_op.type == X86_OP_MEM:
                        nb = 4 if mw in ("movss", "vmovss", "vbroadcastss") else (8 if mw in ("movsd", "vmovsd") else 16)
                        if nb == 16 and mw in ("movdqa", "vmovdqa", "movdqu", "vmovdqu"):
                            finite_xmms.pop(d_x, None)
                            continue
                        bd = _read_rip_finite_bound(ins_w, src_op, nb)
                        if bd is not None:
                            finite_xmms[d_x] = bd
                        else:
                            finite_xmms.pop(d_x, None)
                        continue
                    if src_op is not None and src_op.type == X86_OP_REG:
                        s_x = _op_xmm_idx(ins_w, src_op)
                        if s_x is not None and s_x in finite_xmms:
                            finite_xmms[d_x] = finite_xmms[s_x]
                        else:
                            finite_xmms.pop(d_x, None)
                        continue
            base_w = mw[1:] if mw.startswith("v") else mw
            if base_w in ("mulss", "mulps", "mulsd", "mulpd", "addss", "addps", "addsd", "addpd", "subss", "subps", "subsd", "subpd") and ops_w and ops_w[0].type == X86_OP_REG:
                d_x = _op_xmm_idx(ins_w, ops_w[0])
                if d_x is not None and len(ops_w) >= 2:
                    is_v_w = mw.startswith("v")
                    op_a = ops_w[1] if is_v_w else ops_w[0]
                    op_b = ops_w[2] if (is_v_w and len(ops_w) >= 3) else ops_w[1]
                    ba = finite_xmms.get(_op_xmm_idx(ins_w, op_a)) if op_a.type == X86_OP_REG else None
                    if op_b.type == X86_OP_REG:
                        bb_v = finite_xmms.get(_op_xmm_idx(ins_w, op_b))
                    else:
                        nb_op = 4 if base_w.endswith("ss") else (8 if base_w.endswith("sd") else 16)
                        if base_w.endswith("pd"):
                            bb_v = None
                        else:
                            bb_v = _read_rip_finite_bound(ins_w, op_b, nb_op)
                    if ba is not None and bb_v is not None:
                        res_b = (ba * bb_v) if base_w.startswith("mul") else (ba + bb_v)
                        if math.isfinite(res_b) and res_b < 1e30:
                            finite_xmms[d_x] = res_b
                            continue
                    finite_xmms.pop(d_x, None)
                    continue
            for wx in _written_xmms_of(ins_w):
                finite_xmms.pop(wx, None)

        def _ucomi_op_finite(op_u: Any) -> bool:
            if op_u.type == X86_OP_REG:
                xi = _op_xmm_idx(u_ins, op_u)
                return xi is not None and xi in finite_xmms
            nb_u = 8 if "sd" in u_ins.mnemonic else 4
            return _read_rip_finite_bound(u_ins, op_u, nb_u) is not None

        if _ucomi_op_finite(u_ins.operands[0]) and _ucomi_op_finite(u_ins.operands[1]):
            if ins_j.mnemonic in ("jp", "jpe"):
                trap_set.add(eff_br * 2 + 1)
            else:
                trap_set.add(eff_br * 2)

    return sorted(trap_set)

def _mark_const_store_dead_jcc_v23(
    pe: PeContext | _CfgPeProxy,
    blocks: list[BasicBlock],
    trap_edges: list[int],
    jcc_rva_to_idx: dict[int, int] | None = None,
) -> list[int]:
    """V23-Y2: Sound call-free constant-store & GPR propagation for provably dead JCC branches."""
    pe_blocks = sorted(blocks, key=lambda b: b.start_rva)
    preds_by_start: dict[int, list[BasicBlock]] = {bb.start_rva: [] for bb in pe_blocks}
    for bb in pe_blocks:
        for sr in bb.succs:
            if sr in preds_by_start:
                preds_by_start[sr].append(bb)

    def _op_gpr_info(ins_o: Any, op_o: Any) -> tuple[str, int, str] | None:
        if op_o.type != X86_OP_REG:
            return None
        rn = ins_o.reg_name(op_o.reg)
        ent = GPR_TABLE.get(rn)
        if ent is None:
            return None
        return ent[0], ent[1], ent[2]

    def _op_xmm_idx_y2(ins_o: Any, op_o: Any) -> int | None:
        if op_o.type != X86_OP_REG:
            return None
        rn = ins_o.reg_name(op_o.reg)
        return XMM_TABLE.get(rn) if rn in XMM_TABLE else YMM_TABLE.get(rn)

    def _read_known_slot(
        store: dict[Any, int],
        prefix: tuple[Any, ...],
        off: int,
        w: int,
    ) -> int | None:
        direct = store.get((*prefix, off, w))
        if direct is not None:
            return direct & ((1 << (w * 8)) - 1)
        for k_s, v_s in store.items():
            if k_s[:-2] != prefix:
                continue
            s_off, s_w = int(k_s[-2]), int(k_s[-1])
            if s_off <= off and (off + w) <= (s_off + s_w):
                shift = (off - s_off) * 8
                return (v_s >> shift) & ((1 << (w * 8)) - 1)
        return None

    def _invalidate_overlap(
        store: dict[Any, int],
        prefix: tuple[Any, ...],
        off: int,
        w: int,
    ) -> None:
        to_del = [
            k_s for k_s in store
            if k_s[:-2] == prefix and int(k_s[-2]) < (off + w) and (int(k_s[-2]) + int(k_s[-1])) > off
        ]
        for k_s in to_del:
            del store[k_s]

    _WRITE_INSNS_GPR = frozenset({
        "mov", "movabs", "movzx", "movsx", "movsxd", "lea",
        "add", "sub", "adc", "sbb", "inc", "dec", "neg", "not",
        "and", "or", "xor", "shl", "sal", "shr", "sar", "rol", "ror",
        "imul", "bswap", "pop", "seto", "setno", "setb", "setae", "sete",
        "setne", "setbe", "seta", "sets", "setns", "setp", "setnp", "setl",
        "setge", "setle", "setg", "cmove", "cmovne", "cmovb", "cmovae",
        "cmovbe", "cmova", "cmovl", "cmovge", "cmovle", "cmovg", "cmovs", "cmovns",
        "tzcnt", "lzcnt", "popcnt", "bsf", "bsr",
    })

    _FLAG_SAFE_ONLY = frozenset({
        "nop", "endbr64", "mov", "movabs", "movzx", "movsx", "movsxd", "lea",
        "push", "pop", "vzeroupper", "cdq", "cqo", "cdqe", "cwde", "cbw",
        "seto", "setno", "setb", "setae", "sete", "setne", "setbe", "seta",
        "sets", "setns", "setp", "setnp", "setl", "setge", "setle", "setg",
        "cmove", "cmovne", "cmovb", "cmovae", "cmovbe", "cmova", "cmovl",
        "cmovge", "cmovle", "cmovg", "cmovs", "cmovns",
    })

    def _eval_jcc_cond(mn: str, f_op: str, lhs: int, rhs: int, w_bits: int) -> bool | None:
        mask = (1 << w_bits) - 1
        a = lhs & mask
        b = rhs & mask
        sign_bit = 1 << (w_bits - 1)
        if f_op == "cmp":
            diff = (a - b) & mask
            zf = (diff == 0)
            cf = (a < b)
            sf = bool(diff & sign_bit)
            of = bool(((a ^ b) & (a ^ diff)) & sign_bit)
        elif f_op == "test":
            res = (a & b) & mask
            zf = (res == 0)
            cf = False
            of = False
            sf = bool(res & sign_bit)
        else:
            return None
        if mn in ("je", "jz"):
            return zf
        if mn in ("jne", "jnz"):
            return not zf
        if mn in ("jb", "jc", "jnae"):
            return cf
        if mn in ("jae", "jnc", "jnb"):
            return not cf
        if mn in ("jbe", "jna"):
            return cf or zf
        if mn in ("ja", "jnbe"):
            return (not cf) and (not zf)
        if mn in ("jl", "jnge"):
            return sf != of
        if mn in ("jge", "jnl"):
            return sf == of
        if mn in ("jle", "jng"):
            return zf or (sf != of)
        if mn in ("jg", "jnle"):
            return (not zf) and (sf == of)
        if mn == "js":
            return sf
        if mn == "jns":
            return not sf
        return None

    trap_set = set(int(x) for x in trap_edges)
    br_i = 0
    for bb in pe_blocks:
        if not bb.insns or bb.insns[-1].mnemonic not in JCC_MAP:
            continue
        ins_j = bb.insns[-1]
        r_j = ins_j.address - get_image_base()
        eff_br = jcc_rva_to_idx[r_j] if (jcc_rva_to_idx is not None and r_j in jcc_rva_to_idx) else br_i
        br_i += 1
        if len(bb.succs) != 2:
            continue
        if (eff_br * 2) in trap_set or (eff_br * 2 + 1) in trap_set:
            continue

        # Straightline unique-predecessor single-succ chain up to 4 blocks
        chain: list[BasicBlock] = [bb]
        cur_bb = bb
        seen_ch: set[int] = {bb.start_rva}
        for _ in range(3):
            preds_c = preds_by_start.get(cur_bb.start_rva, [])
            if len(preds_c) != 1:
                break
            pbb = preds_c[0]
            if pbb.start_rva in seen_ch or len(pbb.succs) != 1:
                break
            seen_ch.add(pbb.start_rva)
            chain.append(pbb)
            cur_bb = pbb

        win_insns: list[Any] = []
        for c_i, ch_b in enumerate(reversed(chain)):
            last_m_c = ch_b.insns[-1].mnemonic if ch_b.insns else ""
            strip_last = (c_i == len(chain) - 1) or (last_m_c in JCC_MAP or last_m_c == "jmp")
            part = ch_b.insns[:-1] if strip_last else ch_b.insns
            win_insns.extend(part)
        if len(win_insns) > 512:
            win_insns = win_insns[-512:]

        known_rip: dict[tuple[int, int], int] = {}
        known_base: dict[tuple[str, int, int], int] = {}
        known_gpr: dict[str, int] = {}
        known_zero_xmm: set[int] = set()
        last_flags: tuple[str, int, int, int] | None = None

        def _purge_base(bcanon: str) -> None:
            for k_b in [k_b for k_b in known_base if k_b[0] == bcanon]:
                del known_base[k_b]

        def _eval_op_val(ins_e: Any, op_e: Any, w_b: int) -> int | None:
            mask_e = (1 << (w_b * 8)) - 1
            if op_e.type == X86_OP_IMM:
                return int(op_e.imm) & mask_e
            if op_e.type == X86_OP_REG:
                gi = _op_gpr_info(ins_e, op_e)
                if gi is None or gi[2] == "hi8":
                    return None
                v_g = known_gpr.get(gi[0])
                return (v_g & mask_e) if v_g is not None else None
            if op_e.type == X86_OP_MEM and op_e.mem.segment == 0 and op_e.mem.index == 0:
                if op_e.mem.base == X86_REG_RIP:
                    t_rva = (ins_e.address - get_image_base()) + ins_e.size + int(op_e.mem.disp)
                    return _read_known_slot(known_rip, (), t_rva, w_b)
                if op_e.mem.base != 0:
                    bi = _op_gpr_info(ins_e, type("_Op", (), {"type": X86_OP_REG, "reg": op_e.mem.base})())
                    if bi is not None and bi[0] != "rsp":
                        return _read_known_slot(known_base, (bi[0],), int(op_e.mem.disp), w_b)
            return None

        def _clear_all() -> None:
            known_rip.clear()
            known_base.clear()
            known_gpr.clear()
            known_zero_xmm.clear()

        for ins_w in win_insns:
            mw = ins_w.mnemonic
            ops_w = ins_w.operands

            if mw in ("call", "ret", "int3", "ud2", "syscall", "cpuid") or mw.startswith(("rep", "lock")):
                _clear_all()
                last_flags = None
                continue

            # Track zeroed XMMs
            if mw in ("xorps", "xorpd", "pxor", "vxorps", "vxorpd", "vpxor") and len(ops_w) >= 2:
                d_x = _op_xmm_idx_y2(ins_w, ops_w[0])
                s1_x = _op_xmm_idx_y2(ins_w, ops_w[1])
                s2_x = _op_xmm_idx_y2(ins_w, ops_w[-1])
                if d_x is not None:
                    if s1_x is not None and s1_x == s2_x:
                        known_zero_xmm.add(d_x)
                    else:
                        known_zero_xmm.discard(d_x)
                    if not mw.startswith("v"):
                        last_flags = None
                    continue

            # Memory stores
            if ops_w and ops_w[0].type == X86_OP_MEM:
                op0 = ops_w[0]
                w_m = op0.size if op0.size in (1, 2, 4, 8, 16, 32) else 0
                val_m: int | None = None
                if len(ops_w) >= 2:
                    if mw in ("mov", "movabs") and w_m in (1, 2, 4, 8):
                        val_m = _eval_op_val(ins_w, ops_w[1], w_m)
                    elif mw in ("vmovaps", "vmovups", "movaps", "movups", "vmovdqa", "vmovdqu", "movdqa", "movdqu") and w_m == 16 and ops_w[1].type == X86_OP_REG:
                        sx = _op_xmm_idx_y2(ins_w, ops_w[1])
                        if sx is not None and sx in known_zero_xmm:
                            val_m = 0
                if op0.mem.segment == 0 and op0.mem.base == X86_REG_RIP and op0.mem.index == 0 and w_m > 0:
                    w_rva = (ins_w.address - get_image_base()) + ins_w.size + int(op0.mem.disp)
                    _invalidate_overlap(known_rip, (), w_rva, w_m)
                    known_base.clear()
                    if val_m is not None:
                        known_rip[(w_rva, w_m)] = val_m
                elif op0.mem.segment == 0 and op0.mem.base != 0 and op0.mem.index == 0 and w_m > 0:
                    b_rn = ins_w.reg_name(op0.mem.base)
                    b_ent = GPR_TABLE.get(b_rn)
                    if b_ent is not None and b_ent[0] == "rsp":
                        pass
                    elif b_ent is not None:
                        bc = b_ent[0]
                        known_rip.clear()
                        for kb in [kb for kb in known_base if kb[0] != bc]:
                            del known_base[kb]
                        _invalidate_overlap(known_base, (bc,), int(op0.mem.disp), w_m)
                        if val_m is not None:
                            known_base[(bc, int(op0.mem.disp), w_m)] = val_m
                    else:
                        known_rip.clear()
                        known_base.clear()
                else:
                    known_rip.clear()
                    known_base.clear()
                if not (mw in _FLAG_SAFE_ONLY or mw.startswith(("vmov", "mov"))):
                    last_flags = None
                continue

            # cmp / test
            if mw in ("cmp", "test") and len(ops_w) == 2:
                w_c = ops_w[0].size
                if w_c in (1, 2, 4, 8):
                    v0 = _eval_op_val(ins_w, ops_w[0], w_c)
                    v1 = _eval_op_val(ins_w, ops_w[1], w_c)
                    if v0 is not None and v1 is not None:
                        last_flags = (mw, v0, v1, w_c * 8)
                    else:
                        last_flags = None
                else:
                    last_flags = None
                continue

            # GPR updates
            if mw == "xor" and len(ops_w) == 2 and ops_w[0].type == X86_OP_REG and ops_w[1].type == X86_OP_REG:
                g0 = _op_gpr_info(ins_w, ops_w[0])
                g1 = _op_gpr_info(ins_w, ops_w[1])
                if g0 is not None and g1 is not None and ins_w.reg_name(ops_w[0].reg) == ins_w.reg_name(ops_w[1].reg) and g0[1] in (4, 8):
                    if g0[0] != "rsp":
                        known_gpr[g0[0]] = 0
                        _purge_base(g0[0])
                    last_flags = None
                    continue

            if mw in ("mov", "movabs", "movzx", "movsx", "movsxd") and len(ops_w) == 2 and ops_w[0].type == X86_OP_REG:
                g0 = _op_gpr_info(ins_w, ops_w[0])
                if g0 is not None:
                    dc, dw, dkind = g0
                    if dc != "rsp":
                        _purge_base(dc)
                        src_w = ops_w[1].size if mw in ("movzx", "movsx", "movsxd") else dw
                        if dw in (4, 8) and src_w in (1, 2, 4, 8):
                            sv = _eval_op_val(ins_w, ops_w[1], src_w)
                            if sv is not None:
                                if mw in ("movsx", "movsxd"):
                                    sb_m = 1 << (src_w * 8 - 1)
                                    if sv & sb_m:
                                        sv = sv | (((1 << 64) - 1) ^ ((1 << (src_w * 8)) - 1))
                                if dw == 4:
                                    sv &= 0xFFFFFFFF
                                known_gpr[dc] = sv & 0xFFFFFFFFFFFFFFFF
                            else:
                                known_gpr.pop(dc, None)
                        else:
                            known_gpr.pop(dc, None)
                    continue

            # Conservative handling for any other instruction modifying GPR/XMM/flags
            if ops_w and ops_w[0].type == X86_OP_REG:
                g0 = _op_gpr_info(ins_w, ops_w[0])
                if g0 is not None:
                    known_gpr.pop(g0[0], None)
                    _purge_base(g0[0])
                else:
                    dx = _op_xmm_idx_y2(ins_w, ops_w[0])
                    if dx is not None:
                        known_zero_xmm.discard(dx)
            if mw in ("mul", "div", "idiv", "imul", "cdq", "cqo", "xchg"):
                if mw == "xchg" and len(ops_w) == 2 and ops_w[1].type == X86_OP_REG:
                    g1 = _op_gpr_info(ins_w, ops_w[1])
                    if g1 is not None:
                        known_gpr.pop(g1[0], None)
                        _purge_base(g1[0])
                elif mw != "xchg":
                    known_gpr.pop("rax", None)
                    known_gpr.pop("rdx", None)
                    _purge_base("rax")
                    _purge_base("rdx")
            if not (mw in _FLAG_SAFE_ONLY or mw.startswith("vmov")):
                last_flags = None

        if last_flags is not None:
            res_cond = _eval_jcc_cond(ins_j.mnemonic, last_flags[0], last_flags[1], last_flags[2], last_flags[3])
            if res_cond is not None:
                # always_taken=True -> fallthrough (0) dead; always_taken=False -> taken (1) dead
                trap_set.add(eff_br * 2 + (0 if res_cond else 1))

    return sorted(trap_set)

def _propagate_trap_blocks_v20(
    blocks: list[BasicBlock],
    trap_block_starts: set[int],
    trap_edges: list[int],
) -> list[int]:
    """L3: Propagate `dead_trap_rvas` backward through call-free blocks whose successors all enter trap blocks."""
    dead_traps: set[int] = set(trap_block_starts)
    pe_sorted = sorted(blocks, key=lambda b: b.start_rva)
    changed = True
    while changed:
        changed = False
        for bb in pe_sorted:
            if bb.start_rva in dead_traps:
                continue
            if not bb.insns or not bb.succs:
                continue
            last_m = bb.insns[-1].mnemonic
            if last_m == "ret" or (last_m == "jmp" and bb.insns[-1].operands and bb.insns[-1].operands[0].type != X86_OP_IMM):
                continue
            if any(ins.mnemonic == "call" for ins in bb.insns):
                continue
            if all(sr in dead_traps for sr in bb.succs):
                dead_traps.add(bb.start_rva)
                changed = True

    trap_set = set(int(x) for x in trap_edges)
    br_i = 0
    for bb in pe_sorted:
        if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
            if len(bb.succs) == 2:
                if bb.succs[0] in dead_traps:
                    trap_set.add(br_i * 2 + 1)
                if bb.succs[1] in dead_traps:
                    trap_set.add(br_i * 2)
            elif len(bb.succs) == 1 and bb.succs[0] in dead_traps:
                trap_set.add(br_i * 2)
            br_i += 1
    return sorted(trap_set)

def _resolve_lea_trva_backwards_v20(
    insns: list[Any],
    mov_idx: int,
    base_canon: str,
    pe_px: _CfgPeProxy,
) -> int | None:
    """Resolve `lea base_canon, [rip + trva]` reaching `mov_idx`, chasing reg-to-reg copies + prologue-hoisted tables."""
    cur_canon = base_canon
    lo_scan = max(-1, mov_idx - 160)
    for k in range(mov_idx - 1, lo_scan, -1):
        ins_k = insns[k]
        mk = ins_k.mnemonic
        kops = ins_k.operands
        if mk == "lea" and len(kops) == 2 and kops[0].type == X86_OP_REG and kops[1].type == X86_OP_MEM:
            dc = GPR_TABLE.get(ins_k.reg_name(kops[0].reg), ("",))[0]
            if dc == cur_canon and kops[1].mem.base == X86_REG_RIP and kops[1].mem.index == 0:
                trva = (ins_k.address + ins_k.size + int(kops[1].mem.disp)) - get_image_base()
                if trva > 0:
                    return trva
        if mk in ("mov", "movabs") and len(kops) == 2 and kops[0].type == X86_OP_REG and kops[1].type == X86_OP_REG:
            dc = GPR_TABLE.get(ins_k.reg_name(kops[0].reg), ("",))[0]
            sc = GPR_TABLE.get(ins_k.reg_name(kops[1].reg), ("",))[0]
            if dc == cur_canon and sc:
                cur_canon = sc
                continue
        if mk not in ("nop", "endbr64", "cmp", "test", "push", "pop", "vmovaps", "movaps", "vmovups", "movups") and mk not in JCC_MAP:
            if kops and kops[0].type == X86_OP_REG:
                dc = GPR_TABLE.get(ins_k.reg_name(kops[0].reg), ("",))[0]
                if dc == cur_canon:
                    break
        if mk == "call":
            tgt = pe_px.rip_target(ins_k) if kops and kops[0].type == X86_OP_IMM else None
            if tgt not in get_chkstk_rvas() and cur_canon in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
                break

    # Prologue/dominator fallback: unique `lea base_canon, [rip + trva]` in `insns[:mov_idx]`
    # with no other writes to `base_canon` before `mov_idx` (and no volatile clobbers in between).
    found_idx = -1
    found_trva: int | None = None
    other_write = False
    for k in range(mov_idx):
        ins_k = insns[k]
        mk = ins_k.mnemonic
        kops = ins_k.operands
        if mk == "lea" and len(kops) == 2 and kops[0].type == X86_OP_REG and kops[1].type == X86_OP_MEM:
            dc = GPR_TABLE.get(ins_k.reg_name(kops[0].reg), ("",))[0]
            if dc == base_canon:
                if kops[1].mem.base == X86_REG_RIP and kops[1].mem.index == 0:
                    trva = (ins_k.address + ins_k.size + int(kops[1].mem.disp)) - get_image_base()
                    if trva > 0:
                        try:
                            pe_px.rva_to_off(trva)
                            if found_trva is None:
                                found_trva = trva
                                found_idx = k
                            elif found_trva != trva:
                                other_write = True
                                break
                        except Exception:
                            other_write = True
                            break
                else:
                    other_write = True
                    break
                continue
        if mk not in ("nop", "endbr64", "cmp", "test", "push", "pop", "vmovaps", "movaps", "vmovups", "movups") and mk not in JCC_MAP:
            if kops and kops[0].type == X86_OP_REG:
                dc = GPR_TABLE.get(ins_k.reg_name(kops[0].reg), ("",))[0]
                if dc == base_canon:
                    other_write = True
                    break
    if found_trva is None or other_write:
        return None
    if base_canon in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
        for k in range(found_idx + 1, mov_idx):
            ik = insns[k]
            if ik.mnemonic == "call":
                tgt = pe_px.rip_target(ik) if ik.operands and ik.operands[0].type == X86_OP_IMM else None
                if tgt != next(iter(get_chkstk_rvas()), -1):
                    return None
    return found_trva



_V31_SORTED_RVAS_CACHE: dict[tuple[int, int], list[int]] = {}
_V31_GLOBAL_JT_CACHE: dict[str, set[int]] = {}


def _v31_next_func_rva(all_func_rvas: set[int], rva: int) -> int | None:
    import bisect as _bisect
    key = (id(all_func_rvas), len(all_func_rvas))
    sr = _V31_SORTED_RVAS_CACHE.get(key)
    if sr is None:
        sr = sorted(all_func_rvas)
        if len(_V31_SORTED_RVAS_CACHE) > 8:
            _V31_SORTED_RVAS_CACHE.clear()
        _V31_SORTED_RVAS_CACHE[key] = sr
    idx = _bisect.bisect_right(sr, rva)
    return sr[idx] if idx < len(sr) else None


def _v31_is_valid_unindexed_tail_target(pe_px: _CfgPeProxy, tgt: int, rva: int, end_rva: int) -> bool:
    if tgt == rva or (rva <= tgt < end_rva):
        return False
    ts = getattr(pe_px, "text_s", None)
    if ts is None:
        return False
    if not (ts["vaddr"] <= tgt < ts["vaddr"] + ts["vsize"]):
        return False
    try:
        off = pe_px.rva_to_off(tgt)
        if off is None or off < 0 or off >= len(pe_px.exe):
            return False
        if pe_px.exe[off] == 0xCC:
            return False
        ins_t = pe_px.disasm(tgt, min(16, (ts["vaddr"] + ts["vsize"]) - tgt))
        if not ins_t or ins_t[0].mnemonic in ("int3", "ud2", "hlt"):
            return False
        return True
    except Exception:
        return False


def _v31_global_jt_rvas(pe_px: _CfgPeProxy) -> set[int]:
    dbp = str(getattr(pe_px, "db_path", "") or "")
    if not dbp:
        return set()
    res = _V31_GLOBAL_JT_CACHE.get(dbp)
    if res is not None:
        return res
    try:
        con = sqlite3.connect(dbp)
        res = {int(r[0]) for r in con.execute("SELECT table_rva FROM jump_tables").fetchall()}
        con.close()
    except Exception:
        res = set()
    _V31_GLOBAL_JT_CACHE[dbp] = res
    return res


def _try_resolve_jtbl_at_jmp_v20(
    insns: list[Any],
    jmp_idx: int,
    pe_px: _CfgPeProxy,
    rva: int,
    end_rva: int,
    idx_by_rva: dict[int, int],
    db_jts: dict[int, int] | None,
) -> tuple[dict[str, Any] | None, tuple[int | None, int | None, int] | None]:
    """V20 jump-table resolver handling scheduled AVX/FMA bodies, hoisted table bases, and exact entry bounds."""
    jmp_ins = insns[jmp_idx]
    jops = jmp_ins.operands
    if not jops or jops[0].type != X86_OP_REG:
        return None, None
    tgt_canon = GPR_TABLE.get(jmp_ins.reg_name(jops[0].reg), ("",))[0]
    if not tgt_canon:
        return None, None

    # 1. Scan backward up to 160 insns for `add tgt_canon, base_canon`
    add_idx = -1
    base_canon = ""
    for k in range(jmp_idx - 1, max(-1, jmp_idx - 161), -1):
        ik = insns[k]
        mk = ik.mnemonic
        kops = ik.operands
        if mk in ("ret", "jmp", "call", "int3", "ud2") or mk in JCC_MAP:
            break
        if mk == "add" and len(kops) == 2 and kops[0].type == X86_OP_REG and kops[1].type == X86_OP_REG:
            c0 = GPR_TABLE.get(ik.reg_name(kops[0].reg), ("",))[0]
            c1 = GPR_TABLE.get(ik.reg_name(kops[1].reg), ("",))[0]
            if c0 == tgt_canon and c1:
                add_idx = k
                base_canon = c1
                break
        if kops and kops[0].type == X86_OP_REG:
            dc = GPR_TABLE.get(ik.reg_name(kops[0].reg), ("",))[0]
            if dc == tgt_canon:
                break
    if add_idx < 0:
        return None, None

    # 2. Scan backward up to 32 insns from add_idx for `movsxd tgt_canon, dword ptr [base_canon + idx_canon*4]`
    mov_idx = -1
    idx_canon = ""
    for k in range(add_idx - 1, max(-1, add_idx - 33), -1):
        ik = insns[k]
        mk = ik.mnemonic
        kops = ik.operands
        if mk in ("ret", "jmp", "call", "int3", "ud2") or mk in JCC_MAP:
            break
        if mk in ("movsxd", "movsx") and len(kops) == 2 and kops[0].type == X86_OP_REG and kops[1].type == X86_OP_MEM:
            dc = GPR_TABLE.get(ik.reg_name(kops[0].reg), ("",))[0]
            mem = kops[1].mem
            if dc == tgt_canon and mem.segment == 0 and mem.base != 0 and mem.index != 0 and mem.scale == 4 and mem.disp == 0:
                bc = GPR_TABLE.get(ik.reg_name(mem.base), ("",))[0]
                ic = GPR_TABLE.get(ik.reg_name(mem.index), ("",))[0]
                if bc == base_canon and ic:
                    mov_idx = k
                    idx_canon = ic
                    break
        if kops and kops[0].type == X86_OP_REG:
            dc = GPR_TABLE.get(ik.reg_name(kops[0].reg), ("",))[0]
            if dc in (tgt_canon, base_canon):
                break
    if mov_idx < 0:
        return None, None

    # 3. Resolve table_rva via `lea base_canon, [rip + disp]`
    trva = _resolve_lea_trva_backwards_v20(insns, mov_idx, base_canon, pe_px)
    if trva is None:
        return None, None
    try:
        toff = pe_px.rva_to_off(trva)
    except Exception:
        return None, None

    # 4. Determine exact entry count: `cmp idx, N ... ja/jae`, adjacent DB table gap, DB count, and mask cap
    tcnt_cands: list[int] = []
    and_cap: int | None = None
    _v31_skipped_default = False
    for k in range(mov_idx - 1, max(-1, mov_idx - 28), -1):
        ik = insns[k]
        if ik.mnemonic in ("call", "int3", "ud2"):
            break
        if ik.mnemonic in ("ret", "jmp"):
            # V31-U3a: Allow stepping past ONE small default-exit block preceded by `cmp reg, N; jbe/jb <dispatch>`
            if not _v31_skipped_default and (mov_idx - k) <= 10:
                _v31_skipped_default = True
                continue
            break
        if ik.mnemonic == "bextr" and len(ik.operands) == 3 and ik.operands[0].type == X86_OP_REG and ik.operands[2].type == X86_OP_REG:
            bc_reg = GPR_TABLE.get(ik.reg_name(ik.operands[0].reg), ("",))[0]
            ctl_reg = GPR_TABLE.get(ik.reg_name(ik.operands[2].reg), ("",))[0]
            if bc_reg == idx_canon and ctl_reg and and_cap is None:
                for kb in range(k - 1, max(-1, k - 25), -1):
                    ib = insns[kb]
                    if ib.mnemonic == "mov" and len(ib.operands) == 2 and ib.operands[0].type == X86_OP_REG and ib.operands[1].type == X86_OP_IMM:
                        if GPR_TABLE.get(ib.reg_name(ib.operands[0].reg), ("",))[0] == ctl_reg:
                            blen = (int(ib.operands[1].imm) >> 8) & 0xFF
                            if 1 <= blen <= 8:
                                and_cap = 1 << blen
                                if and_cap not in tcnt_cands:
                                    tcnt_cands.append(and_cap)
                            break
                    elif ib.operands and ib.operands[0].type == X86_OP_REG and GPR_TABLE.get(ib.reg_name(ib.operands[0].reg), ("",))[0] == ctl_reg:
                        break
        if ik.mnemonic == "and" and len(ik.operands) == 2 and ik.operands[0].type == X86_OP_REG and ik.operands[1].type == X86_OP_IMM:
            ac_reg = GPR_TABLE.get(ik.reg_name(ik.operands[0].reg), ("",))[0]
            mask_v = int(ik.operands[1].imm)
            if ac_reg == idx_canon and mask_v in (1, 3, 7, 15, 31, 63, 127, 255) and and_cap is None:
                and_cap = mask_v + 1
        if ik.mnemonic == "cmp" and len(ik.operands) == 2 and ik.operands[0].type == X86_OP_REG and ik.operands[1].type == X86_OP_IMM:
            found_j = None
            for kj in range(k + 1, min(mov_idx, k + 5)):
                ij = insns[kj]
                if ij.mnemonic in ("ja", "jae"):
                    if not _v31_skipped_default:
                        found_j = ij.mnemonic
                    break
                if ij.mnemonic in ("jbe", "jb"):
                    jt_r = pe_px.rip_target(ij)
                    mov_r_lo = insns[kj + 1].address - get_image_base() if (kj + 1) < len(insns) else 0
                    mov_r_hi = insns[mov_idx].address - get_image_base()
                    if jt_r is not None and mov_r_lo <= jt_r <= mov_r_hi:
                        found_j = ij.mnemonic
                    break
                if ij.mnemonic in ("call", "jmp", "ret") or ij.mnemonic in JCC_MAP:
                    break
            if found_j is not None:
                n_bound = int(ik.operands[1].imm)
                if 0 <= n_bound <= 1024:
                    tc = (n_bound + 1) if found_j in ("ja", "jbe") else n_bound
                    if tc >= 1:
                        tcnt_cands.append(tc)
                break

    later_trvas = [kt for kt in db_jts if kt > trva] if db_jts else []
    gap_tc: int | None = None
    if later_trvas:
        g_cand = (min(later_trvas) - trva) // 4
        if 2 <= g_cand <= 1024:
            gap_tc = g_cand
            if gap_tc not in tcnt_cands:
                tcnt_cands.append(gap_tc)
    tc_db: int | None = None
    if db_jts and trva in db_jts:
        tc_v = int(db_jts[trva])
        if 1 <= tc_v <= 1024:
            tc_db = tc_v
            if tc_db not in tcnt_cands:
                tcnt_cands.append(tc_db)

    tcnt = 0
    targets: list[int] = []
    for tc in tcnt_cands:
        if toff + tc * 4 > len(pe_px.exe):
            continue
        cur_t: list[int] = []
        ok_t = True
        for ci in range(tc):
            rel_off = struct.unpack_from("<i", pe_px.exe, toff + ci * 4)[0]
            target_rva = trva + rel_off
            if not (rva <= target_rva < end_rva) or target_rva not in idx_by_rva:
                ok_t = False
                break
            cur_t.append(target_rva)
        if ok_t and cur_t:
            tcnt = tc
            targets = cur_t
            break

    if not targets and ((db_jts and trva in db_jts) or and_cap is not None):
        caps = [c for c in (gap_tc, tc_db, and_cap, tcnt_cands[0] if tcnt_cands else None, 1024) if c is not None and c > 0]
        tc_cap = min(min(caps), (len(pe_px.exe) - toff) // 4)
        cur_t = []
        for ci in range(tc_cap):
            rel_off = struct.unpack_from("<i", pe_px.exe, toff + ci * 4)[0]
            target_rva = trva + rel_off
            if not (rva <= target_rva < end_rva) or target_rva not in idx_by_rva:
                break
            cur_t.append(target_rva)
        if len(cur_t) >= 2:
            tcnt = len(cur_t)
            targets = cur_t

    if not targets:
        # V31-U3b: Unbounded enum-switch greedy valid-target scan in .rdata (bounded by global DB jump tables)
        _g_jts = _v31_global_jt_rvas(pe_px)
        _greedy_t: list[int] = []
        _max_g = min(256, (len(pe_px.exe) - toff) // 4)
        for ci in range(_max_g):
            if ci > 0 and (trva + ci * 4) in _g_jts:
                break
            rel_off = struct.unpack_from("<i", pe_px.exe, toff + ci * 4)[0]
            target_rva = trva + rel_off
            if not (rva <= target_rva < end_rva) or target_rva not in idx_by_rva:
                break
            _greedy_t.append(target_rva)
        if len(_greedy_t) >= 2:
            tcnt = len(_greedy_t)
            targets = _greedy_t
    if not targets:
        return None, None

    site = {
        "jmp_rva": jmp_ins.address - get_image_base(),
        "mov_rva": insns[mov_idx].address - get_image_base(),
        "add_rva": insns[add_idx].address - get_image_base(),
        "trva": trva,
        "tcnt": tcnt,
        "idx_canon": idx_canon,
        "base_canon": base_canon,
        "tgt_canon": tgt_canon,
        "targets": targets,
    }
    hint = _extract_jtbl_disc_hint(insns, mov_idx, idx_canon)
    return site, hint

def _prune_const_stk_dead_edges_and_loops_v20(
    blocks: list[BasicBlock],
    entry_rva: int,
    loop_scc_groups: list[list[int]],
    trap_edges_list: list[int],
) -> tuple[list[list[int]], list[int]]:
    """Y6: Sound intra-block constant & stack-address dead-branch / unreachable-loop pruning."""
    _POPCNT_LUT_Y6 = tuple(bin(i).count("1") for i in range(256))
    _HI8_REGS = frozenset({"ah", "bh", "ch", "dh"})
    pe_sorted = sorted(blocks, key=lambda b: b.start_rva)
    bb_by_rva = {bb.start_rva: bb for bb in pe_sorted}
    br_idx_by_bstart: dict[int, int] = {}
    bb_by_br: dict[int, BasicBlock] = {}
    br_i = 0
    for bb in pe_sorted:
        if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
            br_idx_by_bstart[bb.start_rva] = br_i
            bb_by_br[br_i] = bb
            br_i += 1
    if not br_idx_by_bstart:
        return loop_scc_groups, trap_edges_list

    trap_set = set(int(x) for x in trap_edges_list)

    def _inv_stk_range(stk_v: dict[tuple[int, int], tuple[Any, ...]], off: int, w: int) -> None:
        end = off + w
        dead_ks = [k for k in stk_v if not (k[0] + k[1] <= off or end <= k[0])]
        for dk in dead_ks:
            del stk_v[dk]

    def _resolve_op(ins: Any, op: Any, reg_v: dict[str, tuple[Any, ...]], stk_v: dict[tuple[int, int], tuple[Any, ...]]) -> tuple[Any, ...] | None:
        bits = op.size * 8
        if bits not in (8, 16, 32, 64):
            return None
        if op.type == X86_OP_IMM:
            return ("const", int(op.imm) & ((1 << bits) - 1), bits)
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            if rn in _HI8_REGS:
                return None
            cn = GPR_TABLE.get(rn, ("",))[0]
            if not cn or cn not in reg_v:
                return None
            rv = reg_v[cn]
            if rv[0] == "sp" and bits == 64:
                return rv
            if rv[0] == "const" and rv[2] >= bits:
                return ("const", rv[1] & ((1 << bits) - 1), bits)
            return None
        if op.type == X86_OP_MEM:
            mem = op.mem
            if mem.segment == 0 and mem.index == 0 and mem.base not in (0, X86_REG_RIP):
                bcn = GPR_TABLE.get(ins.reg_name(mem.base), ("",))[0]
                bv = reg_v.get(bcn)
                if bv is not None and bv[0] == "sp":
                    sv = stk_v.get((bv[1] + int(mem.disp), op.size))
                    if sv is not None:
                        return sv
        return None

    def _eval_cmp_jcc(cc_nm: str, w: int, c0: int, c1: int) -> bool | None:
        mask = (1 << w) - 1
        a = c0 & mask
        b = c1 & mask
        res = (a - b) & mask
        sbit = 1 << (w - 1)
        zf = (res == 0)
        cf = (a < b)
        sf = bool(res & sbit)
        of = bool(((a ^ b) & (a ^ res)) & sbit)
        pf = ((_POPCNT_LUT_Y6[res & 0xFF] & 1) == 0)
        if cc_nm == "e": return zf
        if cc_nm == "ne": return not zf
        if cc_nm == "b": return cf
        if cc_nm == "ae": return not cf
        if cc_nm == "be": return cf or zf
        if cc_nm == "a": return (not cf) and (not zf)
        if cc_nm == "l": return sf != of
        if cc_nm == "ge": return sf == of
        if cc_nm == "le": return zf or (sf != of)
        if cc_nm == "g": return (not zf) and (sf == of)
        if cc_nm == "s": return sf
        if cc_nm == "ns": return not sf
        if cc_nm == "o": return of
        if cc_nm == "no": return not of
        if cc_nm == "p": return pf
        if cc_nm == "np": return not pf
        return None

    for bb in pe_sorted:
        if bb.start_rva not in br_idx_by_bstart:
            continue
        reg_v: dict[str, tuple[Any, ...]] = {"rsp": ("sp", 0)}
        stk_v: dict[tuple[int, int], tuple[Any, ...]] = {}
        flag_fact: tuple[Any, ...] | None = None
        insns = bb.insns
        for idx_i, ins in enumerate(insns[:-1]):
            m = ins.mnemonic
            ops = ins.operands
            if not _is_flags_preserving_mnem(m):
                flag_fact = None

            if m == "call":
                reg_v.clear()
                stk_v.clear()
                continue

            if m in ("push", "pop"):
                reg_v.pop("rsp", None)
                stk_v.clear()
                if m == "pop" and ops and ops[0].type == X86_OP_REG:
                    dcn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                    if dcn:
                        reg_v.pop(dcn, None)
                continue

            # Track CMP / TEST / OR-self right before flags consumers
            if m == "cmp" and len(ops) == 2:
                v0 = _resolve_op(ins, ops[0], reg_v, stk_v)
                v1 = _resolve_op(ins, ops[1], reg_v, stk_v)
                if v0 is not None and v1 is not None and v0[0] == "const" and v1[0] == "const":
                    flag_fact = ("cmp", min(ops[0].size, ops[1].size) * 8, v0[1], v1[1])
                elif v0 is not None and v0[0] == "sp" and ops[1].type == X86_OP_IMM and int(ops[1].imm) == 0:
                    flag_fact = ("nonnull",)
                continue

            if m == "test" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                v0 = _resolve_op(ins, ops[0], reg_v, stk_v)
                if v0 is not None:
                    if v0[0] == "sp":
                        flag_fact = ("nonnull",)
                    elif v0[0] == "const":
                        flag_fact = ("cmp", ops[0].size * 8, v0[1], 0)
                continue

            # Track data movement / constant / sp arithmetic
            if m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
                dcn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                mem = ops[1].mem
                if dcn:
                    if ops[0].size == 8 and mem.segment == 0 and mem.index == 0 and mem.base not in (0, X86_REG_RIP):
                        bcn = GPR_TABLE.get(ins.reg_name(mem.base), ("",))[0]
                        bv = reg_v.get(bcn)
                        if bv is not None and bv[0] == "sp":
                            reg_v[dcn] = ("sp", bv[1] + int(mem.disp))
                        else:
                            reg_v.pop(dcn, None)
                    else:
                        reg_v.pop(dcn, None)
                continue

            if m in ("xor", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg and ops[0].size in (4, 8):
                dcn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if dcn and dcn != "rsp":
                    reg_v[dcn] = ("const", 0, 64)
                    flag_fact = ("cmp", 32, 0, 0)
                else:
                    if dcn == "rsp":
                        reg_v.clear()
                continue

            if m in ("add", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM and ops[0].size == 8:
                dcn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if dcn and dcn in reg_v:
                    cur_v = reg_v[dcn]
                    simm = _sext64(ops[1].imm, 64)
                    if simm >= (1 << 63):
                        simm -= (1 << 64)
                    delta = simm if m == "add" else -simm
                    if cur_v[0] == "sp":
                        reg_v[dcn] = ("sp", cur_v[1] + delta)
                    elif cur_v[0] == "const" and cur_v[2] == 64:
                        reg_v[dcn] = ("const", (cur_v[1] + delta) & 0xFFFFFFFFFFFFFFFF, 64)
                    else:
                        reg_v.pop(dcn, None)
                    continue

            if m in ("mov", "movabs", "movzx") and len(ops) == 2:
                op0, op1 = ops[0], ops[1]
                if op0.type == X86_OP_REG:
                    rn0 = ins.reg_name(op0.reg)
                    dcn = GPR_TABLE.get(rn0, ("",))[0]
                    if not dcn or rn0 in _HI8_REGS:
                        if dcn:
                            reg_v.pop(dcn, None)
                        continue
                    v1 = _resolve_op(ins, op1, reg_v, stk_v)
                    if v1 is not None:
                        if v1[0] == "sp" and op0.size == 8:
                            reg_v[dcn] = v1
                        elif v1[0] == "const":
                            bits_eff = 64 if (op0.size >= 4 or m == "movzx") else op0.size * 8
                            reg_v[dcn] = ("const", v1[1], bits_eff)
                        else:
                            reg_v.pop(dcn, None)
                    else:
                        reg_v.pop(dcn, None)
                    continue
                if op0.type == X86_OP_MEM and m == "mov":
                    mem = op0.mem
                    if mem.segment == 0 and mem.index == 0 and mem.base not in (0, X86_REG_RIP):
                        bcn = GPR_TABLE.get(ins.reg_name(mem.base), ("",))[0]
                        bv = reg_v.get(bcn)
                        if bv is not None and bv[0] == "sp":
                            eoff = bv[1] + int(mem.disp)
                            _inv_stk_range(stk_v, eoff, op0.size)
                            v1 = _resolve_op(ins, op1, reg_v, stk_v)
                            if v1 is not None and (v1[0] == "const" or (v1[0] == "sp" and op0.size == 8)):
                                stk_v[(eoff, op0.size)] = v1
                            continue
                    stk_v.clear()
                    continue

            # Conservative invalidation for all other instructions
            if any(o.type == X86_OP_MEM for o in ops[:1]) or m.startswith(("stos", "movs", "cmps", "scas")):
                # Unknown memory write if op0 is MEM
                if ops and ops[0].type == X86_OP_MEM:
                    mem0 = ops[0].mem
                    if mem0.segment == 0 and mem0.index == 0 and mem0.base not in (0, X86_REG_RIP):
                        bcn0 = GPR_TABLE.get(ins.reg_name(mem0.base), ("",))[0]
                        bv0 = reg_v.get(bcn0)
                        if bv0 is not None and bv0[0] == "sp":
                            _inv_stk_range(stk_v, bv0[1] + int(mem0.disp), ops[0].size)
                        else:
                            stk_v.clear()
                    else:
                        stk_v.clear()
                else:
                    stk_v.clear()
            if ops and ops[0].type == X86_OP_REG:
                cn0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if cn0:
                    reg_v.pop(cn0, None)
            if m in ("mul", "imul", "div", "idiv", "cdq", "cqo") and len(ops) <= 1:
                reg_v.pop("rax", None)
                reg_v.pop("rdx", None)
            if m == "mulx" and len(ops) >= 2 and ops[1].type == X86_OP_REG:
                cn1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
                if cn1:
                    reg_v.pop(cn1, None)

        if flag_fact is None:
            continue
        ins_j = insns[-1]
        cc_j = JCC_MAP[ins_j.mnemonic]
        bidx = br_idx_by_bstart[bb.start_rva]
        taken_res: bool | None = None
        if flag_fact[0] == "nonnull":
            if cc_j == "e":
                taken_res = False
            elif cc_j == "ne":
                taken_res = True
        elif flag_fact[0] == "cmp":
            taken_res = _eval_cmp_jcc(cc_j, flag_fact[1], flag_fact[2], flag_fact[3])
        if taken_res is True:
            trap_set.add(bidx * 2)
        elif taken_res is False:
            trap_set.add(bidx * 2 + 1)

    # BFS reachability from entry traversing ONLY non-dead edges
    live_blocks: set[int] = {entry_rva}
    q_live: deque[int] = deque([entry_rva])
    while q_live:
        u = q_live.popleft()
        bb_u = bb_by_rva.get(u)
        if bb_u is None:
            continue
        if bb_u.start_rva in br_idx_by_bstart:
            bi_u = br_idx_by_bstart[bb_u.start_rva]
            if len(bb_u.succs) == 2:
                cand_succs = []
                if (bi_u * 2 + 1) not in trap_set:
                    cand_succs.append(bb_u.succs[0])
                if (bi_u * 2) not in trap_set:
                    cand_succs.append(bb_u.succs[1])
            elif len(bb_u.succs) == 1:
                cand_succs = [bb_u.succs[0]] if (bi_u * 2) not in trap_set else []
            else:
                cand_succs = []
        else:
            cand_succs = list(bb_u.succs)
        for v in cand_succs:
            if v in bb_by_rva and v not in live_blocks:
                live_blocks.add(v)
                q_live.append(v)

    for bb in pe_sorted:
        if bb.start_rva not in live_blocks and bb.start_rva in br_idx_by_bstart:
            bi_u = br_idx_by_bstart[bb.start_rva]
            trap_set.add(bi_u * 2)
            trap_set.add(bi_u * 2 + 1)

    filtered_lgs: list[list[int]] = []
    for grp in loop_scc_groups:
        if any((bi in bb_by_br and bb_by_br[bi].start_rva in live_blocks) for bi in grp):
            filtered_lgs.append(grp)
    return filtered_lgs, sorted(trap_set)


_NORETURN_TRAP_CACHE_V28: dict[int, bool] = {}


def _is_noreturn_trap_callee_v28(pe_px: _CfgPeProxy, tgt_rva: int) -> bool:
    cached = _NORETURN_TRAP_CACHE_V28.get(tgt_rva)
    if cached is not None:
        return cached
    sz_t = int(pe_px.fn_sizes.get(tgt_rva, 0))
    if sz_t <= 0 or sz_t > 256:
        _NORETURN_TRAP_CACHE_V28[tgt_rva] = False
        return False
    ins_t = _disasm_insns_v9(pe_px, tgt_rva, sz_t)
    mnems_t = [ix.mnemonic for ix in ins_t]
    is_nr = bool(mnems_t) and any(mt in ("int3", "ud2") for mt in mnems_t) and ("ret" not in mnems_t) and ("jmp" not in mnems_t)
    _NORETURN_TRAP_CACHE_V28[tgt_rva] = is_nr
    return is_nr


def build_v20_cfg(
    pe: PeContext | _CfgPeProxy,
    rva: int,
    sz: int,
    all_func_rvas: set[int],
    db_jts: dict[int, int] | None = None,
    *,
    allow_icall: bool = True,
    allow_self_recursion: bool = True,
    allow_jtbl: bool = True,
    max_jcc: int = 8192,
    max_backedges: int = 512,
) -> tuple[
    list[BasicBlock],
    list[list[int]],
    set[int],
    list[int],
    bool,
    dict[int, dict[str, Any]],
    dict[str, Any],
]:
    """V14 CFG builder: `build_v10_cfg` with `V20_SUPPORTED_MNEMS` (`mfence`/`sfence`/`lfence`) + V13 pruning."""
    pe_px = _CfgPeProxy(pe) if not isinstance(pe, _CfgPeProxy) else pe
    insns = _disasm_insns_v9(pe_px, rva, sz)
    if not insns:
        raise LiftError("empty_disasm")
    by_rva = {ins.address - get_image_base(): ins for ins in insns}
    ordered_rvas = [ins.address - get_image_base() for ins in insns]
    idx_by_rva = {ir: idx for idx, ir in enumerate(ordered_rvas)}
    if rva not in idx_by_rva:
        raise LiftError("missing_entry_insn")

    block_starts: set[int] = {rva}
    work = [rva]
    visited_starts: set[int] = set()
    end_rva = rva + sz

    jtbl_sites_by_jmp: dict[int, dict[str, Any]] = {}
    disc_hints_raw: list[tuple[int | None, int | None, int]] = []
    switch_disasm_ins_rvas: set[int] = set()
    trap_block_starts: set[int] = set()

    while work:
        cur = work.pop()
        if cur in visited_starts:
            continue
        if cur not in idx_by_rva:
            raise LiftError("bad_block_target")
        visited_starts.add(cur)
        i = idx_by_rva[cur]
        while True:
            if i >= len(ordered_rvas):
                raise LiftError("falls_off_end")
            ir = ordered_rvas[i]
            ins = by_rva[ir]
            m = ins.mnemonic
            if m in V23_SSE4A_EXCLUDES or m not in V20_SUPPORTED_MNEMS:
                raise LiftError(f"unsupported_mnem:{m}")
            for op in ins.operands:
                if op.type == X86_OP_REG and ins.reg_name(op.reg).startswith("zmm"):
                    raise LiftError("unsupported_zmm")
            nxt = ir + ins.size
            if m in ("ret", "int3", "ud2"):
                break
            if m == "call":
                ops = ins.operands
                if not ops:
                    raise LiftError("bad_call_no_ops")
                if ops[0].type == X86_OP_IMM:
                    tgt = pe_px.rip_target(ins)
                    if tgt == next(iter(get_chkstk_rvas()), -1):
                        i += 1
                        continue
                    if tgt is None or tgt not in all_func_rvas:
                        raise LiftError("bad_call_target")
                    if tgt == rva and not allow_self_recursion:
                        raise LiftError("direct_self_recursion")
                    if _is_noreturn_trap_callee_v28(pe_px, tgt):
                        trap_block_starts.add(cur)
                        break
                elif not allow_icall:
                    raise LiftError("bad_call_indirect")
                i += 1
                continue
            if m == "jmp":
                ops = ins.operands
                if not ops:
                    raise LiftError("bad_jmp_no_ops")
                if ops[0].type != X86_OP_IMM:
                    if allow_jtbl:
                        jsite, jhint = _try_resolve_jtbl_at_jmp_v20(insns, i, pe_px, rva, end_rva, idx_by_rva, db_jts)
                        if jsite is not None:
                            jtbl_sites_by_jmp[ir] = jsite
                            switch_disasm_ins_rvas.update((jsite["mov_rva"], jsite["add_rva"], jsite["jmp_rva"]))
                            if jhint is not None and jhint not in disc_hints_raw:
                                disc_hints_raw.append(jhint)
                            for trva in jsite["targets"]:
                                if trva != cur:
                                    block_starts.add(trva)
                                    work.append(trva)
                            break
                    if _looks_like_jtbl_jmp(insns, i):
                        raise LiftError("jump_table")
                    if not allow_icall:
                        raise LiftError("bad_jmp_indirect")
                    break
                tgt = pe_px.rip_target(ins)
                if tgt is None:
                    raise LiftError("bad_jmp_target")
                if rva < tgt < end_rva and tgt in idx_by_rva:
                    block_starts.add(tgt)
                    work.append(tgt)
                    break
                if tgt == rva:
                    if not allow_self_recursion:
                        raise LiftError("direct_self_recursion")
                    break
                if tgt not in all_func_rvas and not _v31_is_valid_unindexed_tail_target(pe_px, tgt, rva, end_rva):
                    raise LiftError("bad_tail_target")
                break
            if m in JCC_MAP:
                tgt = pe_px.rip_target(ins)
                if tgt is None:
                    raise LiftError("jcc_oob")
                if nxt >= end_rva or nxt not in idx_by_rva:
                    raise LiftError("jcc_fallthrough_oob")
                if rva <= tgt < end_rva and tgt in idx_by_rva:
                    block_starts.add(tgt)
                    block_starts.add(nxt)
                    work.append(tgt)
                    work.append(nxt)
                elif tgt != rva and (tgt in all_func_rvas or _v31_is_valid_unindexed_tail_target(pe_px, tgt, rva, end_rva)) and not (rva <= tgt < end_rva):
                    block_starts.add(nxt)
                    work.append(nxt)
                else:
                    raise LiftError("jcc_oob")
                break
            i += 1

    for jsite in jtbl_sites_by_jmp.values():
        if jsite["add_rva"] in block_starts or jsite["jmp_rva"] in block_starts:
            raise LiftError("jump_table_split")

    jcc_count = 0
    has_parity_jcc = False
    has_non_trap_exit = False
    trap_exit_rvas: set[int] = set()
    blocks_by_start: dict[int, BasicBlock] = {}

    for bstart in sorted(block_starts):
        bb = BasicBlock(bstart, [], [])
        i = idx_by_rva[bstart]
        while True:
            ir = ordered_rvas[i]
            if ir != bstart and ir in block_starts:
                bb.succs = [ir]
                break
            ins = by_rva[ir]
            bb.insns.append(ins)
            m = ins.mnemonic
            nxt = ir + ins.size
            if m in ("int3", "ud2"):
                trap_block_starts.add(bstart)
                trap_exit_rvas.add(bstart)
                break
            if m == "ret":
                has_non_trap_exit = True
                break
            if m == "jmp":
                ops = ins.operands
                if ops[0].type != X86_OP_IMM:
                    if ir in jtbl_sites_by_jmp:
                        seen_t: list[int] = []
                        seen_ts: set[int] = set()
                        for trva in jtbl_sites_by_jmp[ir]["targets"]:
                            if trva not in seen_ts:
                                seen_ts.add(trva)
                                seen_t.append(trva)
                        bb.succs = seen_t
                    else:
                        has_non_trap_exit = True
                    break
                tgt = pe_px.rip_target(ins)
                if rva < tgt < end_rva and tgt in block_starts:
                    bb.succs = [tgt]
                else:
                    has_non_trap_exit = True
                break
            if m in JCC_MAP:
                jcc_count += 1
                if jcc_count > max_jcc:
                    raise LiftError("too_many_jcc")
                if JCC_MAP[m] in _PARITY_JCCS:
                    has_parity_jcc = True
                tgt = pe_px.rip_target(ins)
                assert tgt is not None
                if rva <= tgt < end_rva and tgt in block_starts:
                    bb.succs = [tgt, nxt]
                else:
                    bb.succs = [nxt]
                    has_non_trap_exit = True
                break
            i += 1
        blocks_by_start[bstart] = bb

    # V23-L6e: Deterministic NULL-deref crash block trap pruning (single block or unique 1-succ fallthrough)
    _NULL_DEREF_SKIP_MNEMS = frozenset({
        "lea", "nop", "endbr64", "prefetch", "prefetcht0", "prefetcht1", "prefetcht2", "prefetchnta",
    })
    _CALLER_SAVED_GPRS_N = ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11")

    def _step_null_deref_ins(ins_n: Any, zero_g: set[str]) -> bool:
        m_n = ins_n.mnemonic
        ops_n = ins_n.operands
        if m_n not in _NULL_DEREF_SKIP_MNEMS and m_n not in JCC_MAP:
            for op_n in ops_n:
                if op_n.type == X86_OP_MEM and op_n.mem.segment == 0 and op_n.mem.index == 0 and op_n.mem.base != 0 and op_n.mem.base != X86_REG_RIP:
                    bn = GPR_TABLE.get(ins_n.reg_name(op_n.mem.base), ("",))[0]
                    if bn in zero_g and 0 <= int(op_n.mem.disp) < 0x10000:
                        return True
        if m_n in ("call", "syscall", "int", "int3", "ud2"):
            for r_cs in _CALLER_SAVED_GPRS_N:
                zero_g.discard(r_cs)
            return False
        if m_n in ("xor", "sub") and len(ops_n) == 2 and ops_n[0].type == X86_OP_REG and ops_n[1].type == X86_OP_REG:
            rn0 = ins_n.reg_name(ops_n[0].reg)
            rn1 = ins_n.reg_name(ops_n[1].reg)
            if rn0 == rn1 and rn0 in GPR_TABLE and GPR_TABLE[rn0][1] >= 4:
                cn0 = GPR_TABLE[rn0][0]
                if cn0 != "rsp":
                    zero_g.add(cn0)
                return False
        if m_n in ("mov", "movabs") and len(ops_n) == 2 and ops_n[0].type == X86_OP_REG and ops_n[1].type == X86_OP_IMM and int(ops_n[1].imm) == 0:
            rn0 = ins_n.reg_name(ops_n[0].reg)
            if rn0 in GPR_TABLE and GPR_TABLE[rn0][1] >= 4:
                cn0 = GPR_TABLE[rn0][0]
                if cn0 != "rsp":
                    zero_g.add(cn0)
                return False
        try:
            _, regs_w_n = ins_n.regs_access()
            for rid_n in regs_w_n:
                rn_n = ins_n.reg_name(rid_n)
                if rn_n in GPR_TABLE:
                    zero_g.discard(GPR_TABLE[rn_n][0])
        except Exception:
            if ops_n and ops_n[0].type == X86_OP_REG:
                rn0 = ins_n.reg_name(ops_n[0].reg)
                if rn0 in GPR_TABLE:
                    zero_g.discard(GPR_TABLE[rn0][0])
                else:
                    zero_g.clear()
            else:
                zero_g.clear()
        return False

    for bstart, bb in list(blocks_by_start.items()):
        if bstart in trap_block_starts or bstart == rva:
            continue
        zero_g: set[str] = set()
        hit_null_self = False
        for idx_n, ins_n in enumerate(bb.insns):
            if _step_null_deref_ins(ins_n, zero_g):
                bb.insns = bb.insns[: idx_n + 1]
                bb.succs = []
                trap_block_starts.add(bstart)
                trap_exit_rvas.add(bstart)
                hit_null_self = True
                break
        if hit_null_self:
            continue
        if zero_g and len(bb.succs) == 1 and (not bb.insns or bb.insns[-1].mnemonic not in ("ret", "call", "int3", "ud2")):
            cur_bb_n = bb
            seen_n: set[int] = {bstart}
            hit_next = False
            for _hop in range(2):
                nx_r = cur_bb_n.succs[0]
                if nx_r in seen_n or nx_r not in blocks_by_start:
                    break
                seen_n.add(nx_r)
                nx_bb = blocks_by_start[nx_r]
                for ins_n2 in nx_bb.insns:
                    if _step_null_deref_ins(ins_n2, zero_g):
                        hit_next = True
                        break
                    if not zero_g:
                        break
                if hit_next or not zero_g:
                    break
                if len(nx_bb.succs) != 1 or (nx_bb.insns and nx_bb.insns[-1].mnemonic in ("ret", "int3", "ud2")):
                    break
                cur_bb_n = nx_bb
            if hit_next:
                bb.succs = []
                trap_block_starts.add(bstart)
                trap_exit_rvas.add(bstart)

    # V31-U6: Single-block unconditional self-loop (`jmp self` / `call; jmp self`) is a panic/abort trap
    for bstart, bb in blocks_by_start.items():
        if bstart not in trap_block_starts and bb.succs == [bstart]:
            bb.succs = []
            trap_block_starts.add(bstart)
            trap_exit_rvas.add(bstart)

    if not has_non_trap_exit:
        raise LiftError("all_exits_trap")

    changed_traps = True
    while changed_traps:
        changed_traps = False
        for bstart, bb in blocks_by_start.items():
            if bstart not in trap_block_starts and len(bb.insns) == 1 and bb.insns[0].mnemonic == "jmp":
                if len(bb.succs) == 1 and bb.succs[0] in trap_block_starts:
                    trap_block_starts.add(bstart)
                    changed_traps = True

    visited_dfs: set[int] = set()
    active_dfs: set[int] = set()
    postorder: list[int] = []
    backedges: set[tuple[int, int]] = set()

    visited_dfs.add(rva)
    active_dfs.add(rva)
    dfs_stk: list[list[Any]] = [[rva, 0, blocks_by_start[rva].succs]]
    while dfs_stk:
        frm = dfs_stk[-1]
        u = frm[0]
        ci = frm[1]
        succs_u = frm[2]
        if ci < len(succs_u):
            frm[1] = ci + 1
            v = succs_u[ci]
            if v not in visited_dfs:
                visited_dfs.add(v)
                active_dfs.add(v)
                dfs_stk.append([v, 0, blocks_by_start[v].succs])
            elif v in active_dfs:
                backedges.add((u, v))
        else:
            dfs_stk.pop()
            active_dfs.remove(u)
            postorder.append(u)

    if len(backedges) > max_backedges:
        raise LiftError("too_many_backedges")

    rpo_blocks = [blocks_by_start[sr] for sr in reversed(postorder)]

    index_counter = [0]
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    scc_members: dict[int, set[int]] = {}

    indices[rva] = index_counter[0]
    lowlink[rva] = index_counter[0]
    index_counter[0] += 1
    stack.append(rva)
    on_stack.add(rva)
    tj_stk: list[list[Any]] = [[rva, 0, blocks_by_start[rva].succs, None]]
    while tj_stk:
        frm_t = tj_stk[-1]
        u = frm_t[0]
        wait_v = frm_t[3]
        if wait_v is not None:
            if lowlink[wait_v] < lowlink[u]:
                lowlink[u] = lowlink[wait_v]
            frm_t[3] = None
        ci = frm_t[1]
        succs_u = frm_t[2]
        if ci < len(succs_u):
            frm_t[1] = ci + 1
            v = succs_u[ci]
            if v not in indices:
                indices[v] = index_counter[0]
                lowlink[v] = index_counter[0]
                index_counter[0] += 1
                stack.append(v)
                on_stack.add(v)
                frm_t[3] = v
                tj_stk.append([v, 0, blocks_by_start[v].succs, None])
            elif v in on_stack:
                if indices[v] < lowlink[u]:
                    lowlink[u] = indices[v]
        else:
            tj_stk.pop()
            if lowlink[u] == indices[u]:
                sid = len(scc_members)
                members: set[int] = set()
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    members.add(w)
                    if w == u:
                        break
                scc_members[sid] = members

    pe_sorted_blocks = [blocks_by_start[sr] for sr in sorted(visited_dfs)]
    br_idx_by_bstart: dict[int, int] = {}
    trap_edges_set: set[int] = set()
    br_i = 0
    for bb in pe_sorted_blocks:
        if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
            br_idx_by_bstart[bb.start_rva] = br_i
            if len(bb.succs) == 2:
                if bb.succs[0] in trap_block_starts:
                    trap_edges_set.add(br_i * 2 + 1)
                if bb.succs[1] in trap_block_starts:
                    trap_edges_set.add(br_i * 2)
            elif len(bb.succs) == 1:
                if bb.succs[0] in trap_block_starts:
                    trap_edges_set.add(br_i * 2)
            br_i += 1

    loop_scc_groups: list[list[int]] = []
    for _sid, members in scc_members.items():
        has_cycle = (len(members) >= 2) or any(m in blocks_by_start[m].succs for m in members)
        if not has_cycle:
            continue
        grp = sorted(br_idx_by_bstart[m] for m in members if m in br_idx_by_bstart)
        if not grp:
            raise LiftError("loop_without_jcc")
        loop_scc_groups.append(grp)

    loop_scc_groups, trap_edges_list, _cmpxchg_map = _filter_cmpxchg_retry_loops_v20(
        rpo_blocks, loop_scc_groups, sorted(trap_edges_set)
    )
    trap_edges_list = _mark_finite_ucomi_dead_jp_v23(pe_px, rpo_blocks, trap_edges_list)
    trap_edges_list = _mark_const_store_dead_jcc_v23(pe_px, rpo_blocks, trap_edges_list)

    jtbl_meta: dict[str, Any] = {}
    reachable_jsites: dict[int, dict[str, Any]] = {
        jr: js for jr, js in sorted(jtbl_sites_by_jmp.items())
        if any(bb.insns and (bb.insns[-1].address - get_image_base()) == jr for bb in pe_sorted_blocks)
    }
    if reachable_jsites:
        arm_cov_base = 2 * br_i
        arm_slot_counter = 0
        arm_slot_to_target: dict[int, int] = {}
        sites_meta: list[dict[str, Any]] = []
        for si, (jr, js) in enumerate(sorted(reachable_jsites.items())):
            arm_base_idx = arm_slot_counter
            trva_to_arm: dict[int, int] = {}
            arm_by_idx: list[int] = []
            for trva in js["targets"]:
                if trva not in trva_to_arm:
                    trva_to_arm[trva] = arm_slot_counter
                    arm_slot_to_target[arm_slot_counter] = trva
                    arm_slot_counter += 1
                arm_by_idx.append(trva_to_arm[trva])
            js["site_idx"] = si
            js["arm_base_idx"] = arm_base_idx
            js["arm_by_idx"] = arm_by_idx
            sites_meta.append({
                "jmp_rva": int(js["jmp_rva"]),
                "mov_rva": int(js["mov_rva"]),
                "add_rva": int(js["add_rva"]),
                "idx_canon": str(js["idx_canon"]),
                "tcnt": int(js["tcnt"]),
                "arm_base_idx": int(arm_base_idx),
                "targets": [int(t) for t in js["targets"]],
                "arm_by_idx": [int(a) for a in arm_by_idx],
            })
        if arm_cov_base + arm_slot_counter > V23_COV_BYTES:
            raise LiftError("too_many_cov_slots")
        non_trap_arm_slots = sorted({
            arm_cov_base + a_off
            for a_off, trva in arm_slot_to_target.items()
            if trva not in trap_block_starts
        })
        jtbl_meta = {
            "sites": sites_meta,
            "arm_cov_base": int(arm_cov_base),
            "distinct_arms": int(arm_slot_counter),
            "max_tcnt": max(int(s["tcnt"]) for s in sites_meta),
            "disc_hints": [[a, m, int(b)] for a, m, b in disc_hints_raw],
            "non_trap_arm_slots": non_trap_arm_slots,
        }
        jtbl_sites_by_jmp = reachable_jsites
    else:
        if 2 * br_i > V23_COV_BYTES:
            raise LiftError("too_many_cov_slots")
        jtbl_sites_by_jmp = {}

    pruned_traps = _prune_same_flags_dead_edges_v13(rpo_blocks, rva, trap_edges_list)
    pruned_traps = _prune_stack_align_dead_edges_v20(rpo_blocks, pruned_traps)
    pruned_traps = _propagate_trap_blocks_v20(rpo_blocks, trap_block_starts, pruned_traps)
    loop_scc_groups, pruned_traps = _filter_swisstable_dead_skip_empty_v13(
        rpo_blocks, loop_scc_groups, pruned_traps
    )
    loop_scc_groups, pruned_traps = _prune_const_stk_dead_edges_and_loops_v20(
        rpo_blocks, rva, loop_scc_groups, pruned_traps
    )
    return rpo_blocks, loop_scc_groups, trap_exit_rvas, pruned_traps, has_parity_jcc, jtbl_sites_by_jmp, jtbl_meta

class _RetryFalseDepXmm(Exception):
    def __init__(self, xmm_slots: set[int]) -> None:
        super().__init__("retry_false_dep_xmm")
        self.xmm_slots = set(xmm_slots)

class _RetryForceDynamicSp(Exception):
    pass


class _RetryForceRetMode(Exception):
    def __init__(self, mode: str):
        self.mode = mode


def _detect_dynamic_alloca_v20(blocks: list[BasicBlock], pe: PeContext) -> tuple[bool, bool]:
    """Return `(has_rbp_fp, has_dyn_sp)` for dynamic SP / mid-function `sub rsp` / drift handling."""
    has_rbp_fp = False
    has_dyn_sp = False
    entry_rva_blk = blocks[0].start_rva if blocks else -1
    for bb in blocks:
        is_entry_blk = (bb.start_rva == entry_rva_blk)
        last_rax_imm: int | None = None
        for ins in bb.insns:
            m = ins.mnemonic
            ops = ins.operands
            if m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG:
                rn0 = ins.reg_name(ops[0].reg)
                c0 = GPR_TABLE.get(rn0, ("",))[0]
                if c0 == "rbp" and ops[1].type == X86_OP_REG and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rsp":
                    has_rbp_fp = True
                if rn0 in ("eax", "rax") and ops[1].type == X86_OP_IMM:
                    iv = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF
                    last_rax_imm = iv if 0 < iv <= 0x40000 else None
                elif rn0 in ("eax", "rax", "ax", "al"):
                    last_rax_imm = None
            elif m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
                c0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if c0 == "rbp" and ops[1].mem.base and GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0] == "rsp":
                    has_rbp_fp = True
            elif m == "call":
                tgt = pe.rip_target(ins) if (ops and ops[0].type == X86_OP_IMM) else None
                if tgt not in get_chkstk_rvas():
                    last_rax_imm = None
            elif (
                m == "and"
                and len(ops) == 2
                and ops[0].type == X86_OP_REG
                and ins.reg_name(ops[0].reg) == "rsp"
                and ops[1].type == X86_OP_IMM
            ):
                sv_a = int(ops[1].imm)
                if sv_a >= (1 << 63):
                    sv_a -= 1 << 64
                if sv_a not in (-16, -32, -64):
                    has_dyn_sp = True
            elif m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                if ops[1].type != X86_OP_IMM:
                    is_const_chk = (
                        is_entry_blk
                        and m == "sub"
                        and ops[1].type == X86_OP_REG
                        and ins.reg_name(ops[1].reg) == "rax"
                        and last_rax_imm is not None
                        and 0 < last_rax_imm <= _V9_MAX_FRAME_BYTES
                    )
                    if not is_const_chk:
                        has_dyn_sp = True
                    last_rax_imm = None
            elif m == "and" and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                if ops[1].type != X86_OP_IMM:
                    has_dyn_sp = True
            elif m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp" and ops[1].type == X86_OP_MEM:
                has_dyn_sp = True
            elif ops and ops[0].type == X86_OP_REG and m not in ("cmp", "test", "bt", "push"):
                if GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax":
                    last_rax_imm = None
    return has_rbp_fp, has_dyn_sp


_V23_SCALAR_XMM_MNEMS = frozenset({
    "addss", "subss", "mulss", "divss", "minss", "maxss", "comiss", "ucomiss", "cmpss", "movss",
    "cvtss2sd", "cvtsd2ss", "cvttss2si", "cvtss2si", "cvttsd2si", "cvtsd2si",
    "sqrtss", "sqrtsd", "rcpss", "rsqrtss", "roundss", "roundsd",
    "addsd", "subsd", "mulsd", "divsd", "minsd", "maxsd", "comisd", "ucomisd", "cmpsd", "movsd",
    "cmpeqss", "cmpltss", "cmpless", "cmpunordss", "cmpneqss", "cmpnltss", "cmpnless", "cmpordss",
    "cmpeqsd", "cmpltsd", "cmplesd", "cmpunordsd", "cmpneqsd", "cmpnltsd", "cmpnlesd", "cmpordsd",
    "cvtsi2ss", "cvtsi2sd",
})


def _is_v23_scalar_xmm_op(mnem: str) -> bool:
    bm = mnem[1:] if mnem.startswith("v") else mnem
    if bm in _V23_SCALAR_XMM_MNEMS:
        return True
    return ("fmadd" in bm or "fmsub" in bm or "fnmadd" in bm or "fnmsub" in bm) and bm.endswith(("ss", "sd"))


class _V23Translator(_V13Translator):
    """V14 translator implementing all 7 Wave 21 ABI, alignment, alloca, and lifter upgrades."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[Any, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
        *,
        forced_xmm_callees: set[int] | None = None,
        forced_xmm_icalls: set[int] | None = None,
        known_self_sig: tuple[list[str], bool] | None = None,
        known_entry_xmm: set[int] | None = None,
        jtbl_sites_by_jmp: dict[int, dict[str, Any]] | None = None,
        raw_fp_intrinsics: bool = True,
        false_dep_zero_xmms: set[int] | None = None,
        force_dynamic_sp: bool = False,
        canonical_sz: int | None = None,
        force_ret_mode: str | None = None,
    ):
        has_rbp_fp, has_dyn_sp = _detect_dynamic_alloca_v20(blocks, pe)
        self._canonical_sz: int = int(canonical_sz) if canonical_sz is not None else int(sz)
        self._force_ret_mode: str | None = force_ret_mode
        self._ret_unread_rax: bool = False
        self._ret_unread_xmm0: bool = False
        self._any_written_ymms: set[int] = set()
        self._any_written_xmms_all: set[int] = set()
        self._entry_block_xmm_reads: set[int] = set()
        self._has_align_256: bool = False
        self._has_rbp_fp: bool = has_rbp_fp
        self._force_dynamic_sp: bool = force_dynamic_sp
        self._has_dynamic_alloca: bool = has_rbp_fp and (has_dyn_sp or force_dynamic_sp)
        self._false_dep_zero_xmms: set[int] = set(false_dep_zero_xmms or ())
        self._cur_sp_dynamic: bool = False
        self._cur_dyn_delta: int = 0
        self._cur_dyn_slots: dict[int, tuple[int, int | None, bool]] = {}
        self._cur_stk_alias_max: dict[str, int] = {}
        self._had_tainted_rax_ret: bool = False
        self._escaped_calls_exact_keys: set[tuple[int, int, int]] = set()
        self._escaped_icalls_exact_keys: set[tuple[int, int, int]] = set()
        self._has_escaped_stack: bool = False
        self._escaped_globals: set[int] = set()
        self._non_tainted_global_writes: set[int] = set()
        self._escaped_mem_disps: set[int] = set()
        self._non_tainted_mem_disps: set[int] = set()
        self._ret_xmm_widths_seen: set[int] = set()
        self._pending_gpr_read_w: int = 8
        self._scalar_upper_xmms: set[int] = set()
        self._rax_used_callees: set[int] = set()
        self._rax_used_icalls: set[int] = set()
        self._prev_rax_call_rva: int | None = None
        self._prev_rax_icall_site: int | None = None
        self._aligned_simd_deref: bool = False
        self._has_pos_stk_lea: bool = False
        self._uninit_callee_spills: set[int] = set()
        self._cur_cs_def_w: dict[str, int] = {r: 0 for r in CALLEE_SAVED_GPRS}
        ever_def: set[str] = set()
        for bb_e in blocks:
            for ins_e in bb_e.insns:
                me = ins_e.mnemonic
                oe = ins_e.operands
                if me == "call":
                    ever_def.add("rax")
                elif me == "mulx" and len(oe) >= 2 and oe[1].type == X86_OP_REG:
                    ce = GPR_TABLE.get(ins_e.reg_name(oe[1].reg), ("",))[0]
                    if ce:
                        ever_def.add(ce)
                elif me in ("mul", "div", "idiv") or (me == "imul" and len(oe) == 1):
                    ever_def.update(("rax", "rdx"))
                elif me not in ("nop", "endbr64", "ret", "jmp", "cmp", "test", "bt", "push") and not me.startswith("j"):
                    if oe and oe[0].type == X86_OP_REG:
                        ce = GPR_TABLE.get(ins_e.reg_name(oe[0].reg), ("",))[0]
                        if ce:
                            ever_def.add(ce)
        self._ever_defined_gprs: set[str] = ever_def
        ever_def_nc: set[str] = set()
        ever_xmm: set[int] = set()
        _cmp_xmm = frozenset({
            "comiss", "vcomiss", "ucomiss", "vucomiss", "comisd", "vcomisd",
            "ucomisd", "vucomisd", "ptest", "vptest", "vtestps", "vtestpd",
        })
        for bb_e in blocks:
            for ins_e in bb_e.insns:
                me = ins_e.mnemonic
                oe = ins_e.operands
                if me == "mulx" and len(oe) >= 2 and oe[1].type == X86_OP_REG:
                    ce = GPR_TABLE.get(ins_e.reg_name(oe[1].reg), ("",))[0]
                    if ce:
                        ever_def_nc.add(ce)
                elif me in ("mul", "div", "idiv") or (me == "imul" and len(oe) == 1):
                    ever_def_nc.update(("rax", "rdx"))
                elif me not in ("nop", "endbr64", "ret", "jmp", "call", "cmp", "test", "bt", "push") and not me.startswith("j"):
                    if oe and oe[0].type == X86_OP_REG:
                        rn0 = ins_e.reg_name(oe[0].reg)
                        ce = GPR_TABLE.get(rn0, ("",))[0]
                        if ce:
                            ever_def_nc.add(ce)
                        elif me not in _cmp_xmm:
                            xi0 = XMM_TABLE.get(rn0, YMM_TABLE.get(rn0))
                            if xi0 is not None:
                                ever_xmm.add(xi0)
        if forced_xmm_callees or forced_xmm_icalls:
            ever_xmm.add(0)
        self._ever_defined_gprs_nc: set[str] = ever_def_nc
        self._ever_defined_xmms: set[int] = ever_xmm
        _, r_int_pre, _ = inspect_callee_arity_v23_base(pe, rva, arity_cache)
        self._prescan_gpr_args: set[int] = {ai for ai in r_int_pre if ai < 4}
        self._cur_block_start_rva: int = blocks[0].start_rva if blocks else rva
        self._blk_clobbered_arg_gprs: set[str] = set()
        self._blk_gpr_copy: dict[str, str] = {}
        self._active_escaped_mem_slots: set[tuple[str, int]] = set()
        self._uninit_callee_xmm_used: bool = False
        self._uninit_upper_xmms: set[int] = set()
        self._keep_uninit_upper_on_write: int | None = None
        super().__init__(
            pe, rva, sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas,
            forced_xmm_callees=forced_xmm_callees,
            forced_xmm_icalls=forced_xmm_icalls,
            known_self_sig=known_self_sig,
            known_entry_xmm=known_entry_xmm,
            jtbl_sites_by_jmp=jtbl_sites_by_jmp,
            raw_fp_intrinsics=raw_fp_intrinsics,
        )

    def _note_stk_access(self, off: int, width: int) -> None:
        if off < -_V9_MAX_FRAME_BYTES or off + width > 0x240:
            raise LiftError("stk_out_of_range")
        self.min_stk_off = off if self.min_stk_off is None else min(self.min_stk_off, off)
        end = off + width
        self.max_stk_end = end if self.max_stk_end is None else max(self.max_stk_end, end)

    def _reset_codegen_state(self) -> None:
        super()._reset_codegen_state()
        self._cur_sp_dynamic = False
        self._cur_dyn_delta = 0
        self._cur_dyn_slots = {}
        self._cur_stk_alias_max = {}
        self._had_tainted_rax_ret = False
        self._has_escaped_stack = False
        self._escaped_globals = set()
        self._non_tainted_global_writes = set()
        self._escaped_mem_disps = set()
        self._non_tainted_mem_disps = set()
        self._active_escaped_mem_slots = set()
        self._blk_clobbered_arg_gprs = set()
        self._blk_gpr_copy = {}
        self._uninit_callee_xmm_used = False
        self._uninit_upper_xmms = set()
        self._keep_uninit_upper_on_write = None
        self._ret_xmm_widths_seen = set()
        self._pending_gpr_read_w = 8
        self._scalar_upper_xmms = set()
        self._prev_rax_call_rva = None
        self._prev_rax_icall_site = None
        self._has_pos_stk_lea = False
        self._uninit_callee_spills = set()
        self._cur_cs_def_w = {r: 0 for r in CALLEE_SAVED_GPRS}
        self._cur_xmm0_ret_w = 0
        self._self_call_sp_offs = {}

    def _post_call_ret_vote_v11(self, ins: Any, *, is_tail: bool) -> str:
        """D1 override: recognize vpcmpeq* self-init as zero-dep and prevent `xor eax, eax` from voting rax."""
        if is_tail:
            return "unused"
        bb_by_rva = getattr(self, "_bb_by_rva_o1", None)
        if bb_by_rva is None:
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            loc: dict[int, tuple[Any, int]] = {}
            for b in self.blocks:
                for idx, bi in enumerate(b.insns):
                    loc[bi.address] = (b, idx)
            self._bb_by_rva_o1 = bb_by_rva
            self._ins_loc_o1 = loc
        cur_bb, pos_i = self._ins_loc_o1[ins.address]
        bfs_q: deque[tuple[int, int, bool, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False, False)])
        visited_succs: set[tuple[int, bool, bool]] = set()
        steps = 0
        while bfs_q and steps < 256:
            b_start, s_idx, rax_ov, xmm0_ov = bfs_q.popleft()
            bb_cur = bb_by_rva.get(b_start)
            if bb_cur is None:
                continue
            stop_b = False
            for nxt in bb_cur.insns[s_idx:]:
                steps += 1
                if steps > 256:
                    stop_b = True
                    break
                nm, nops = nxt.mnemonic, nxt.operands
                if nm == "call":
                    if (not xmm0_ov) and nops and nops[0].type == X86_OP_IMM:
                        tgt_c = int(nops[0].imm) - get_image_base()
                        if tgt_c == self.rva:
                            if self._known_self_sig is not None and self._known_self_sig[0] and self._known_self_sig[0][0] in ("f32", "f64", "f128"):
                                return "xmm0"
                        else:
                            _sk_c, _ri_c, rx_c = inspect_callee_arity_v23(self.pe, tgt_c, self.arity_cache)
                            if 0 in rx_c:
                                return "xmm0"
                    stop_b = True
                    break
                if nm == "ret":
                    stop_b = True
                    break
                if nm == "jmp":
                    stop_b = not bool(bb_cur.succs)
                    break
                x0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                if x0:
                    is_z = (
                        nm in (
                            "vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor",
                            "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq",
                            "pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq",
                        )
                        and (
                            (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                            or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                        )
                    )
                    is_wo0 = (
                        is_z
                        or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                        or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                    )
                    ignore_false_op1 = (
                        (
                            nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                            and len(nops) >= 3
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                        )
                        or (
                            nm == "vinsertps"
                            and len(nops) == 4
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and nops[3].type == X86_OP_IMM
                            and (((nops[3].imm & 0xF) | (1 << ((nops[3].imm >> 4) & 3))) == 0xF)
                            and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                        )
                    )
                    eff_x0 = [oi for oi in x0 if not (ignore_false_op1 and oi == 1)]
                    reads_x0 = (not is_z) and (any(oi > 0 for oi in eff_x0) or (0 in eff_x0 and not is_wo0))
                    if reads_x0 and (not xmm0_ov):
                        return "xmm0"
                    if 0 in x0 and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                        xmm0_ov = True
                        if rax_ov:
                            stop_b = True
                            break
                r0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"]
                rm = any(
                    o.type == X86_OP_MEM
                    and (
                        GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax"
                        or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax"
                    )
                    for o in nops
                )
                is_zg = nm in ("xor", "sub", "sbb") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg
                if rm or (r0 and (not is_zg) and (any(oi > 0 for oi in r0) or (0 in r0 and nm not in _V32_WRITE_ONLY_RAX_OPS and not nm.startswith("set")))):
                    if not rax_ov:
                        return "rax"
                if 0 in r0:
                    rax_ov = True
                    if xmm0_ov:
                        stop_b = True
                        break
            if not stop_b:
                for sr in bb_cur.succs:
                    if sr in bb_by_rva and (sr, rax_ov, xmm0_ov) not in visited_succs:
                        visited_succs.add((sr, rax_ov, xmm0_ov))
                        bfs_q.append((sr, 0, rax_ov, xmm0_ov))
        return "unused"

    def _mark_gpr_write(self, canon: str) -> None:
        super()._mark_gpr_write(canon)
        self._blk_clobbered_arg_gprs.discard(canon)
        if canon == "rax":
            self._prev_rax_call_rva = None
            self._prev_rax_icall_site = None

    def _mark_gpr_read(self, ins: Any, canon: str, arg_idx: int | None, *, allow_uninit_save: bool = False) -> None:
        st = self._cur_st
        assert st is not None
        if canon == "rax":
            if self._prev_rax_call_rva is not None:
                self._rax_used_callees.add(self._prev_rax_call_rva)
                if self._last_call_clobber_xmm0 == self._prev_rax_call_rva:
                    self._last_call_clobber_xmm0 = None
            if self._prev_rax_icall_site is not None:
                self._rax_used_icalls.add(self._prev_rax_icall_site)
                if self._last_icall_clobber_xmm0 == self._prev_rax_icall_site:
                    self._last_icall_clobber_xmm0 = None
        if canon not in st.defined_gprs and canon != "rsp":
            req_w = self._pending_gpr_read_w
            cur_w = self._cur_gpr_w.get(canon, 0)
            allow_narrow = req_w in (1, 2) and cur_w in (1, 2) and cur_w >= req_w
            allow_branchless_and = (ins.mnemonic == "and" and req_w == 1 and canon in self._ever_defined_gprs and (arg_idx is None or canon in st.clobbered_gprs))
            allow_corr_clobber = (
                canon in st.clobbered_gprs
                and canon in self._ever_defined_gprs_nc
                and canon not in st.stk_alias
                and canon not in st.tainted_regs
            )
            allow_call_arg_clobber = (
                canon in st.clobbered_gprs
                and ins.mnemonic == "call"
                and canon in ("rdx", "r8", "r9")
                and canon not in st.stk_alias
                and canon not in st.tainted_regs
            )
            allow_callee_saved_uninit = (
                canon not in st.clobbered_gprs
                and arg_idx is None
                and canon in CALLEE_SAVED_GPRS
                and canon in self._ever_defined_gprs
            )
            allow_volatile_rax_or = (
                canon == "rax"
                and arg_idx is None
                and ins.mnemonic == "or"
                and canon not in st.clobbered_gprs
                and canon in self._ever_defined_gprs
            )
            if allow_narrow or allow_branchless_and or allow_corr_clobber or allow_call_arg_clobber or allow_callee_saved_uninit or allow_volatile_rax_or:
                self.used_gprs.add(canon)
                if allow_corr_clobber or allow_call_arg_clobber or allow_callee_saved_uninit or allow_volatile_rax_or:
                    self._used_uninit_stk_relax = True
                return
        super()._mark_gpr_read(ins, canon, arg_idx, allow_uninit_save=allow_uninit_save)

    def _mark_xmm_read(
        self,
        ins: Any,
        xi: int,
        *,
        allow_uninit_save: bool = False,
        read_kind: str | None = None,
    ) -> None:
        st_x = self._cur_st
        if (
            not allow_uninit_save
            and st_x is not None
            and getattr(self, "_cur_block_start_rva", None) == self.rva
            and xi < 4
            and xi not in st_x.defined_xmms
        ):
            self._entry_block_xmm_reads.add(xi)
        if st_x is not None and xi >= 6 and (xi not in st_x.defined_xmms):
            is_true_spill = False
            if allow_uninit_save and ins is not None:
                m_x = ins.mnemonic
                ops_x = ins.operands
                if (
                    m_x in ("vmovaps", "movaps", "vmovups", "movups", "vmovapd", "movapd", "vmovupd", "movupd", "vmovdqa", "movdqa", "vmovdqu", "movdqu")
                    and len(ops_x) == 2
                    and ops_x[0].type == X86_OP_MEM
                    and ops_x[0].mem.base != 0
                    and ops_x[0].mem.index == 0
                    and GPR_TABLE.get(ins.reg_name(ops_x[0].mem.base), ("",))[0] in ("rsp", "rbp")
                ):
                    is_true_spill = True
            is_self_zero = False
            if not is_true_spill and ins is not None:
                m_z = ins.mnemonic
                ops_z = ins.operands
                if m_z in (
                    "vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor",
                    "vsubps", "vsubpd", "subps", "subpd",
                    "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq",
                    "pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq",
                ):
                    if len(ops_z) == 2 and ops_z[0].type == X86_OP_REG and ops_z[1].type == X86_OP_REG:
                        is_self_zero = (XMM_TABLE.get(ins.reg_name(ops_z[0].reg)) == xi and XMM_TABLE.get(ins.reg_name(ops_z[1].reg)) == xi)
                    elif len(ops_z) == 3 and ops_z[1].type == X86_OP_REG and ops_z[2].type == X86_OP_REG:
                        is_self_zero = (XMM_TABLE.get(ins.reg_name(ops_z[1].reg)) == xi and XMM_TABLE.get(ins.reg_name(ops_z[2].reg)) == xi)
            if not is_true_spill and not is_self_zero:
                self._uninit_callee_xmm_used = True
        if xi in self._uninit_upper_xmms:
            m_r = ins.mnemonic if ins is not None else ""
            ops_r = ins.operands if ins is not None else []
            is_scalar_rk = read_kind in ("32", "64", "f32", "f64")
            is_scalar_op = _is_v23_scalar_xmm_op(m_r)
            if not (is_scalar_rk or is_scalar_op):
                self._uninit_callee_xmm_used = True
            elif is_scalar_op and len(ops_r) >= 2 and ops_r[0].type == X86_OP_REG:
                di_r = XMM_TABLE.get(ins.reg_name(ops_r[0].reg))
                if di_r is not None:
                    up_op_r = ops_r[1] if m_r.startswith("v") else ops_r[0]
                    if up_op_r.type == X86_OP_REG and XMM_TABLE.get(ins.reg_name(up_op_r.reg)) == xi:
                        self._keep_uninit_upper_on_write = di_r
        try:
            super()._mark_xmm_read(ins, xi, allow_uninit_save=allow_uninit_save, read_kind=read_kind)
        except LiftError as exc:
            msg = str(exc)
            if (
                (
                    msg.startswith("read_clobbered_xmm:")
                    and (xi in self._ever_defined_xmms or (xi < 4 and xi in self.entry_xmm_slots))
                )
                or (msg.startswith("read_uninit_xmm:") and xi >= 4 and xi in self._ever_defined_xmms)
            ):
                self.used_xmms.add(xi)
                self._used_uninit_stk_relax = True
                return
            raise

    def _mark_xmm_write(self, xi: int, *, preserve_arg_alias: bool = False) -> None:
        self._any_written_xmms_all.add(xi)
        super()._mark_xmm_write(xi, preserve_arg_alias=preserve_arg_alias)
        if self._keep_uninit_upper_on_write == xi:
            self._uninit_upper_xmms.add(xi)
            self._keep_uninit_upper_on_write = None
        else:
            self._uninit_upper_xmms.discard(xi)

    def _vpinsr_upper_lanes_dead(self, ins: Any, di: int, vw: int) -> bool:
        """V29 override: callee-saved XMMs >= 6 survive `call`, BFS cap 512."""
        from collections import deque
        from tools.phase5_cfg_v11_lifter import _SCALAR_FALSE_DEP_OP1_MNEMS, _VPINSR_EXTRACT_DEAD_HI_MNEMS, _WRITE_ONLY_OP0_2OP, _V5_EXTRA_WRITE_ONLY_OP0
        cur_bb = next((b for b in self.blocks if any(x.address == ins.address for x in b.insns)), None)
        if cur_bb is None:
            return False
        bb_by_rva = {b.start_rva: b for b in self.blocks}
        pos_i = [x.address for x in cur_bb.insns].index(ins.address)
        bfs_q: deque[tuple[BasicBlock, int]] = deque([(cur_bb, pos_i + 1)])
        visited_starts: set[tuple[int, int]] = {(cur_bb.start_rva, pos_i + 1)}
        pe_px = _CfgPeProxy(self.pe)
        while bfs_q:
            bb, s_idx = bfs_q.popleft()
            path_dead = False
            for nxt in bb.insns[s_idx:]:
                nm, nops = nxt.mnemonic, nxt.operands
                if nm in ("ret", "int3", "ud2"):
                    if nm != "ret" or di != 0:
                        path_dead = True
                        break
                    return False
                if nm == "call":
                    if nops and nops[0].type == X86_OP_IMM and pe_px.rip_target(nxt) in get_chkstk_rvas():
                        continue
                    if di < 6:
                        path_dead = True
                        break
                    continue
                if nm == "jmp":
                    break
                is_zero = (
                    nm in ("xorps", "vxorps", "xorpd", "vxorpd", "pxor", "vpxor")
                    and (
                        (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                        or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                    )
                )
                is_allones = (
                    nm in ("pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq", "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq")
                    and (
                        (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                        or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                    )
                )
                op0_is_di = (
                    bool(nops)
                    and nops[0].type == X86_OP_REG
                    and XMM_TABLE.get(nxt.reg_name(nops[0].reg), YMM_TABLE.get(nxt.reg_name(nops[0].reg))) == di
                )
                if op0_is_di and (is_zero or is_allones):
                    path_dead = True
                    break
                vinsertps_dead_src1 = (
                    nm == "vinsertps"
                    and len(nops) == 4
                    and nops[3].type == X86_OP_IMM
                    and (((int(nops[3].imm) & 0xF) | (1 << ((int(nops[3].imm) >> 4) & 3))) == 0xF)
                )
                op1_false_dep = (
                    nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                    and len(nops) >= 3
                    and nops[0].type == X86_OP_REG
                    and nops[1].type == X86_OP_REG
                    and not (
                        nops[2].type == X86_OP_REG
                        and XMM_TABLE.get(nxt.reg_name(nops[2].reg), YMM_TABLE.get(nxt.reg_name(nops[2].reg))) == di
                    )
                )
                reads_di_full = False
                for oi, o in enumerate(nops):
                    if oi == 0:
                        continue
                    if oi == 1 and (vinsertps_dead_src1 or op1_false_dep):
                        continue
                    if o.type == X86_OP_REG:
                        rn = nxt.reg_name(o.reg)
                        if XMM_TABLE.get(rn, YMM_TABLE.get(rn)) == di:
                            if nm in _VPINSR_EXTRACT_DEAD_HI_MNEMS and oi == 1:
                                ex_w = {"b": 1, "w": 2, "d": 4, "q": 8}.get(nm[-1], 8)
                                imm_idx = int(nops[2].imm) if len(nops) >= 3 and nops[2].type == X86_OP_IMM else 0
                                if imm_idx != 0 or ex_w > vw:
                                    reads_di_full = True
                            else:
                                reads_di_full = True
                if reads_di_full:
                    return False
                if op0_is_di:
                    writes_full = (
                        vinsertps_dead_src1
                        or (nm in ("movd", "vmovd", "movq", "vmovq"))
                        or (nm in ("movss", "vmovss", "movsd", "vmovsd") and len(nops) == 2 and nops[1].type == X86_OP_MEM)
                        or (nm in _WRITE_ONLY_OP0_2OP or nm in _V5_EXTRA_WRITE_ONLY_OP0)
                        or (nm.startswith("v") and len(nops) >= 3 and nm not in FMA_MNEMS and not nm.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")))
                    )
                    if writes_full:
                        path_dead = True
                        break
                    return False
            if path_dead:
                continue
            if bb.insns:
                last_ins = bb.insns[-1]
                lm = last_ins.mnemonic
                if lm == "jmp" and not bb.succs:
                    return False
                if lm in JCC_MAP:
                    jt = pe_px.rip_target(last_ins)
                    if jt is not None and jt not in bb_by_rva:
                        return False
            if not bb.succs:
                return False
            for srva in bb.succs:
                if srva not in bb_by_rva:
                    return False
                if (srva, 0) not in visited_starts:
                    visited_starts.add((srva, 0))
                    if len(visited_starts) > 512:
                        return False
                    bfs_q.append((bb_by_rva[srva], 0))
        return True

    def _translate_simd(self, ins: Any) -> list[str]:
        m = ins.mnemonic
        ops = ins.operands
        st = self._cur_st
        assert st is not None
        if (
            m in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq")
            and len(ops) == 4
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ops[3].type == X86_OP_IMM
            and int(ops[3].imm) == 0
        ):
            di = XMM_TABLE.get(ins.reg_name(ops[0].reg))
            si = XMM_TABLE.get(ins.reg_name(ops[1].reg))
            if di is not None and si is not None and si not in st.defined_xmms:
                if si < 4:
                    self._scalar_upper_xmms.add(si)
                w_map = {
                    "vpinsrb": (1, "_mm_insert_epi8", "uint8_t", "int"),
                    "vpinsrw": (2, "_mm_insert_epi16", "uint16_t", "int"),
                    "vpinsrd": (4, "_mm_insert_epi32", "uint32_t", "int"),
                    "vpinsrq": (8, "_mm_insert_epi64", "uint64_t", "long long"),
                }
                vw, fn_i, ut_i, ct_i = w_map[m]
                if si in st.clobbered_xmms or (si == 0 and di != si) or si in self._false_dep_zero_xmms:
                    if di == si or (si != 0 and 1 <= si < 6) or (si in self._false_dep_zero_xmms) or self._vpinsr_upper_lanes_dead(ins, di, vw):
                        v_e, _, _ = self._read_op_int(ins, ops[2], vw)
                        self._mark_xmm_write(di)
                        if di == 0:
                            self._last_call_clobber_xmm0 = None
                            self._last_icall_clobber_xmm0 = None
                        return [self._write_xmm_stmt(di, f"{fn_i}(_mm_setzero_si128(), static_cast<{ct_i}>(static_cast<{ut_i}>({v_e})), 0)", is_vex=True)]
        if m in ("aesimc", "vaesimc") and len(ops) >= 2 and ops[0].type == X86_OP_REG:
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            a = self._read_op_xmm(ins, ops[1], "128")
            self._mark_xmm_write(di)
            self._cur_xmm_w[di] = 3
            if di == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            return [self._write_xmm_stmt(di, f"_mm_aesimc_si128({a})", is_vex=m.startswith("v"))]
        if (
            m in ("sqrtsd", "vsqrtsd")
            and len(ops) >= 2
            and ops[0].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) in XMM_TABLE
        ):
            is_vex = m.startswith("v")
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            src_op = ops[2] if (is_vex and len(ops) >= 3) else ops[1]
            upper_op = ops[1] if is_vex else ops[0]
            eb = self._read_op_xmm(ins, src_op, "64")
            ea = self._read_op_xmm(ins, upper_op, "128", read_kind="v128")
            self._mark_xmm_write(di)
            self._cur_xmm_w[di] = 2
            if di == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            return [
                self._write_xmm_stmt(
                    di,
                    f"x64match::phase5_dag::from_pd(_mm_sqrt_sd(x64match::phase5_dag::as_pd({ea}), x64match::phase5_dag::as_pd({eb})))",
                    is_vex=is_vex,
                )
            ]
        if m in ("pabsd", "vpabsd", "phminposuw", "vphminposuw"):
            is_v = m.startswith("v")
            fn_u = "_mm_abs_epi32" if "absd" in m else "_mm_minpos_epu16"
            if len(ops) >= 2 and ops[0].size == 32 and "absd" in m:
                di = YMM_TABLE[ins.reg_name(ops[0].reg)]
                a = self._read_op_ymm(ins, ops[1], "256")
                self._mark_xmm_write(di)
                self._cur_xmm_w[di] = 3
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                    self._last_icall_clobber_xmm0 = None
                return [self._write_ymm_stmt(di, f"_mm256_abs_epi32({a})")]
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            a = self._read_op_xmm(ins, ops[1], "128")
            self._mark_xmm_write(di)
            self._cur_xmm_w[di] = 3
            if di == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            return [self._write_xmm_stmt(di, f"{fn_u}({a})", is_vex=is_v)]
        if m in ("phsubd", "vphsubd", "pmuldq", "vpmuldq"):
            is_v = m.startswith("v")
            base_i = "hsub_epi32" if "phsubd" in m else "mul_epi32"
            if len(ops) == 3 and ops[0].size == 32:
                di = YMM_TABLE[ins.reg_name(ops[0].reg)]
                a = self._read_op_ymm(ins, ops[1], "256")
                b = self._read_op_ymm(ins, ops[2], "256")
                self._mark_xmm_write(di)
                self._cur_xmm_w[di] = 3
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                    self._last_icall_clobber_xmm0 = None
                return [self._write_ymm_stmt(di, f"_mm256_{base_i}({a}, {b})")]
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            a = self._read_op_xmm(ins, ops[1] if is_v else ops[0], "128")
            b = self._read_op_xmm(ins, ops[2] if is_v else ops[1], "128")
            self._mark_xmm_write(di)
            self._cur_xmm_w[di] = 3
            if di == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            return [self._write_xmm_stmt(di, f"_mm_{base_i}({a}, {b})", is_vex=is_v)]
        if m in ("pabsw", "vpabsw", "pabsb", "vpabsb"):
            is_v = m.startswith("v")
            sfx = "epi16" if "absw" in m else "epi8"
            if len(ops) >= 2 and ops[0].size == 32:
                di = YMM_TABLE[ins.reg_name(ops[0].reg)]
                a = self._read_op_ymm(ins, ops[1], "256")
                self._mark_xmm_write(di)
                self._cur_xmm_w[di] = 3
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                    self._last_icall_clobber_xmm0 = None
                return [self._write_ymm_stmt(di, f"_mm256_abs_{sfx}({a})")]
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            a = self._read_op_xmm(ins, ops[1], "128")
            self._mark_xmm_write(di)
            self._cur_xmm_w[di] = 3
            if di == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            return [self._write_xmm_stmt(di, f"_mm_abs_{sfx}({a})", is_vex=is_v)]
        if m in (
            "pmulhuw", "vpmulhuw", "phaddw", "vphaddw",
            "psubusw", "vpsubusw", "psubusb", "vpsubusb",
            "psubsb", "vpsubsb", "psubsw", "vpsubsw",
            "paddusb", "vpaddusb", "paddusw", "vpaddusw",
            "paddsb", "vpaddsb", "paddsw", "vpaddsw",
        ):
            is_v = m.startswith("v")
            _m_core = m[1:] if is_v else m
            _sat_map = {
                "pmulhuw": "mulhi_epu16", "phaddw": "hadd_epi16",
                "psubusw": "subs_epu16", "psubusb": "subs_epu8",
                "psubsb": "subs_epi8", "psubsw": "subs_epi16",
                "paddusb": "adds_epu8", "paddusw": "adds_epu16",
                "paddsb": "adds_epi8", "paddsw": "adds_epi16",
            }
            base_i = _sat_map[_m_core]
            if len(ops) == 3 and ops[0].size == 32:
                di = YMM_TABLE[ins.reg_name(ops[0].reg)]
                a = self._read_op_ymm(ins, ops[1], "256")
                b = self._read_op_ymm(ins, ops[2], "256")
                self._mark_xmm_write(di)
                self._cur_xmm_w[di] = 3
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                    self._last_icall_clobber_xmm0 = None
                return [self._write_ymm_stmt(di, f"_mm256_{base_i}({a}, {b})")]
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            a = self._read_op_xmm(ins, ops[1] if is_v else ops[0], "128")
            b = self._read_op_xmm(ins, ops[2] if is_v else ops[1], "128")
            self._mark_xmm_write(di)
            self._cur_xmm_w[di] = 3
            if di == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            return [self._write_xmm_stmt(di, f"_mm_{base_i}({a}, {b})", is_vex=is_v)]
        return super()._translate_simd(ins)

    def _write_ymm_stmt(self, di: int, rhs_256: str) -> str:
        self._any_written_ymms.add(di)
        self._any_written_xmms_all.add(di)
        return super()._write_ymm_stmt(di, rhs_256)

    def _read_op_ymm(self, ins: Any, op: Any, load_kind: str = "256") -> str:
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            if rn in YMM_TABLE:
                yi = YMM_TABLE[rn]
                if yi not in self._cur_st.defined_xmms and yi < 4:
                    if yi in self._cur_st.clobbered_xmms or yi in self._any_written_ymms:
                        self.used_xmms.add(yi)
                        self.used_ymms.add(yi)
                        return f"y_{yi}"
        return super()._read_op_ymm(ins, op, load_kind)

    def _gpr_read_expr(self, ins: Any, reg_name: str, *, allow_uninit_save: bool = False) -> tuple[str, int, str, int | None]:
        if reg_name not in GPR_TABLE:
            raise LiftError(f"unknown_gpr:{reg_name}")
        _canon, width, kind, _ai = GPR_TABLE[reg_name]
        req_w = 2 if kind == "hi8" else width
        prev_w = self._pending_gpr_read_w
        self._pending_gpr_read_w = req_w
        try:
            return super()._gpr_read_expr(ins, reg_name, allow_uninit_save=allow_uninit_save)
        finally:
            self._pending_gpr_read_w = prev_w

    def _write_op_int(self, ins: Any, op: Any, width: int, rhs_expr: str, *, res_tainted: bool = False) -> str:
        st = self._cur_st
        assert st is not None
        if op.type == X86_OP_MEM:
            addr, is_stk, stk_off = self._eval_mem(ins, op, width, is_write=True)
            b_c_w = GPR_TABLE.get(ins.reg_name(op.mem.base), ("",))[0] if op.mem.base not in (0, X86_REG_RIP) else ""
            i_c_w = GPR_TABLE.get(ins.reg_name(op.mem.index), ("",))[0] if op.mem.index != 0 else ""
            is_sure_stk = is_stk and (
                stk_off is not None
                or b_c_w == "rsp"
                or b_c_w in st.stk_alias
                or i_c_w in st.stk_alias
                or self._has_dynamic_alloca
            )
            if is_stk and stk_off is not None and stk_off < 0:
                if (
                    ins.mnemonic == "mov"
                    and len(ins.operands) >= 2
                    and ins.operands[1].type == X86_OP_REG
                ):
                    src_cn = GPR_TABLE.get(ins.reg_name(ins.operands[1].reg), ("",))[0]
                    if src_cn in CALLEE_SAVED_GPRS and self._cur_cs_def_w.get(src_cn, 0) < width:
                        self._uninit_callee_spills.add(stk_off)
            if res_tainted:
                if is_sure_stk:
                    self._write_stk_defined(stk_off, width, res_tainted)
                    return f"x64match::phase5_dag::write_mem<{UINT_TYPES[width]}>({addr}, static_cast<{UINT_TYPES[width]}>({rhs_expr}));"
                if width == 8 and op.mem.base == X86_REG_RIP and op.mem.index == 0:
                    self._has_escaped_stack = True
                    self._used_uninit_stk_relax = True
                    self._escaped_globals.add((ins.address - get_image_base()) + ins.size + int(op.mem.disp))
                    return f"x64match::phase5_dag::write_mem<uint64_t>({addr}, static_cast<uint64_t>({rhs_expr}));"
                if width == 8:
                    b_c = GPR_TABLE.get(ins.reg_name(op.mem.base), ("",))[0] if op.mem.base != 0 else ""
                    canon_b = self._blk_gpr_copy.get(b_c, b_c) if (b_c and op.mem.index == 0) else ""
                    self._has_escaped_stack = True
                    self._used_uninit_stk_relax = True
                    slot_k = (canon_b, int(op.mem.disp)) if canon_b else ("", int(op.mem.disp))
                    self._escaped_mem_disps.add(slot_k)
                    if b_c and op.mem.index == 0:
                        self._active_escaped_mem_slots.add(slot_k)
                        self._active_escaped_mem_slots.add((b_c, int(op.mem.disp)))
                    return f"x64match::phase5_dag::write_mem<uint64_t>({addr}, static_cast<uint64_t>({rhs_expr}));"
                raise LiftError("stack_addr_escapes_to_mem")
            if width == 8 and op.mem.base == X86_REG_RIP and op.mem.index == 0:
                self._non_tainted_global_writes.add((ins.address - get_image_base()) + ins.size + int(op.mem.disp))
            elif width == 8:
                b_c = GPR_TABLE.get(ins.reg_name(op.mem.base), ("",))[0] if op.mem.base != 0 else ""
                i_c = GPR_TABLE.get(ins.reg_name(op.mem.index), ("",))[0] if op.mem.index != 0 else ""
                if b_c != "rsp" and b_c not in st.stk_alias and i_c not in st.stk_alias and b_c and op.mem.index == 0:
                    disp_nt = int(op.mem.disp)
                    canon_b = self._blk_gpr_copy.get(b_c, b_c)
                    for _b_nt in (b_c, canon_b):
                        slot_k = (_b_nt, disp_nt)
                        self._non_tainted_mem_disps.add(slot_k)
                        self._active_escaped_mem_slots.discard(slot_k)
            if is_stk:
                self._write_stk_defined(stk_off, width, res_tainted)
            return f"x64match::phase5_dag::write_mem<{UINT_TYPES[width]}>({addr}, static_cast<{UINT_TYPES[width]}>({rhs_expr}));"
        return super()._write_op_int(ins, op, width, rhs_expr, res_tainted=res_tainted)

    def _eval_mem(
        self,
        ins: Any,
        op: Any,
        access_w: int,
        *,
        is_write: bool = False,
        is_lea: bool = False,
    ) -> tuple[str, bool, int | None]:
        st = self._cur_st
        assert st is not None
        if not self._cur_sp_dynamic:
            st.stk_alias["rsp"] = st.sp_off
        mem = op.mem
        if mem.segment == 0 and mem.base == 0 and mem.index == 0:
            abs_addr = int(mem.disp) & 0xFFFFFFFFFFFFFFFF
            if is_pe_va(abs_addr):
                raise LiftError("abs_mem_image_va")
            return _u64_lit(abs_addr), False, None
        if mem.segment == 0 and mem.base != X86_REG_RIP:
            base_name = ins.reg_name(mem.base) if mem.base != 0 else None
            idx_name = ins.reg_name(mem.index) if mem.index != 0 else None
            bcanon = GPR_TABLE.get(base_name, ("",))[0] if base_name is not None else ""
            icanon = GPR_TABLE.get(idx_name, ("",))[0] if idx_name is not None else ""
            disp = int(mem.disp)

            # 0. Caller stack argument address (`lea reg, [rsp + 0x28..]`) OR one-past-the-end local array (`soff == 0`)
            if is_lea and base_name is not None and bcanon in st.stk_alias and idx_name is None:
                soff_pos = st.stk_alias[bcanon] + disp
                if soff_pos == 0:
                    self.used_gprs.add("rsp")
                    return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>(0LL) - FRAME_LO))", True, 0
                if soff_pos >= 0x28:
                    rem_p = (soff_pos - 0x28) % 8
                    idx_p = 4 + (soff_pos - 0x28) // 8
                    if idx_p >= 64:
                        raise LiftError("stack_arg_deep")
                    arg_b_p = 0x28 + (idx_p - 4) * 8
                    self.entry_stk_slots.add(arg_b_p)
                    self._note_stk_access(arg_b_p, 8)
                    self._write_stk_defined(arg_b_p, 8, False)
                    base_ptr_e = f"static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&a{idx_p}))"
                    if rem_p != 0:
                        base_ptr_e = f"({base_ptr_e} + {rem_p}ULL)"
                    return base_ptr_e, False, None

            # 1. Dynamic-SP mode (`sub rsp, rax` active): `[rsp + ...]` translates via runtime `r_rsp`
            if self._cur_sp_dynamic and bcanon == "rsp":
                self.used_gprs.add("rsp")
                self._used_uninit_stk_relax = True
                self._has_indexed_stk = True
                if idx_name is None:
                    addr_s = f"(r_rsp + static_cast<uint64_t>(static_cast<int64_t>({disp}LL)))"
                    return addr_s, True, None
                idx_expr, _, i_c, _ = self._gpr_read_expr(ins, idx_name)
                if i_c in st.tainted_regs:
                    raise LiftError("stack_tainted_index")
                term = f"(static_cast<uint64_t>({idx_expr}) * {mem.scale}ULL)"
                addr_s = f"(r_rsp + ({term}) + static_cast<uint64_t>(static_cast<int64_t>({disp}LL)))"
                return addr_s, True, None

            # 2. Dynamic alloca pointer base (`bcanon in st.tainted_regs`, `not in st.stk_alias`, when `_has_dynamic_alloca`)
            if (
                self._has_dynamic_alloca
                and base_name is not None
                and bcanon not in st.stk_alias
                and bcanon in st.tainted_regs
                and (not idx_name or icanon not in st.tainted_regs)
            ):
                b_expr, _, _, _ = self._gpr_read_expr(ins, base_name)
                self._used_uninit_stk_relax = True
                self._has_indexed_stk = True
                parts = [f"static_cast<uint64_t>({b_expr})"]
                if idx_name is not None:
                    idx_expr, _, _, _ = self._gpr_read_expr(ins, idx_name)
                    parts.append(f"(static_cast<uint64_t>({idx_expr}) * {mem.scale}ULL)")
                if disp != 0:
                    parts.append(_u64_lit(disp))
                expr_s = parts[0] if len(parts) == 1 else ("(" + " + ".join(parts) + ")")
                return expr_s, True, None

            # 3. Commuted SIB stack index (`[non_stk_idx + stk_ptr*1 + disp]` or `[stk_ptr*1 + disp]`)
            if idx_name is not None and mem.scale == 1 and bcanon not in st.stk_alias and bcanon not in st.tainted_regs:
                if icanon in st.stk_alias:
                    base_stk = st.stk_alias[icanon]
                    off0 = base_stk + disp
                    if base_name is None:
                        if off0 >= 0x28 and not is_write:
                            w_chk = 1 if is_lea else access_w
                            rem = (off0 - 0x28) % 8
                            idx_s = 4 + (off0 - 0x28) // 8
                            n_sl = (rem + w_chk + 7) // 8
                            if idx_s >= 64 or idx_s + n_sl > 64:
                                raise LiftError("stack_arg_deep")
                            for ks_s in range(n_sl):
                                arg_b = 0x28 + (idx_s + ks_s - 4) * 8
                                self.entry_stk_slots.add(arg_b)
                                self._note_stk_access(arg_b, 8)
                                self._write_stk_defined(arg_b, 8, False)
                            self.used_gprs.add("rsp")
                            return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({off0}LL) - FRAME_LO))", True, off0
                        elif off0 >= 0x28:
                            raise LiftError("stack_arg_deep")
                        if -_V9_MAX_FRAME_BYTES <= off0 < 0x240:
                            self.used_gprs.add("rsp")
                            if is_write:
                                self._ever_stk_written.update(range(off0, off0 + access_w))
                                self._note_stk_access(off0, access_w)
                            elif is_lea:
                                self._note_stk_access(off0, max(1, access_w))
                            else:
                                self._note_stk_access(off0, access_w)
                                if off0 < 0x28 and not self._is_stk_defined(off0, access_w):
                                    self._used_uninit_stk_relax = True
                            return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({off0}LL) - FRAME_LO))", True, off0
                    elif -_V9_MAX_FRAME_BYTES <= off0 < 0:
                        b_expr, _, _, _ = self._gpr_read_expr(ins, base_name)
                        self._has_indexed_stk = True
                        self._used_uninit_stk_relax = True
                        self.used_gprs.add("rsp")
                        return (
                            f"(stk_base + static_cast<uint64_t>((static_cast<int64_t>({off0}LL) - FRAME_LO) "
                            f"+ static_cast<int64_t>(static_cast<uint64_t>({b_expr}))))",
                            True,
                            None,
                        )
                elif icanon in st.tainted_regs and base_name is not None:
                    i_expr, _, _, _ = self._gpr_read_expr(ins, idx_name)
                    b_expr, _, _, _ = self._gpr_read_expr(ins, base_name)
                    self._has_indexed_stk = True
                    self._used_uninit_stk_relax = True
                    self.used_gprs.add("rsp")
                    parts = [f"static_cast<uint64_t>({i_expr})", f"static_cast<uint64_t>({b_expr})"]
                    if disp != 0:
                        parts.append(_u64_lit(disp))
                    return "(" + " + ".join(parts) + ")", True, None
                elif icanon in st.tainted_regs and False:
                    i_expr, _, _, _ = self._gpr_read_expr(ins, idx_name)
                    b_expr, _, _, _ = self._gpr_read_expr(ins, base_name)
                    self._has_indexed_stk = True
                    self._used_uninit_stk_relax = True
                    parts = [f"static_cast<uint64_t>({i_expr})", f"static_cast<uint64_t>({b_expr})"]
                    if disp != 0:
                        parts.append(_u64_lit(disp))
                    return "(" + " + ".join(parts) + ")", True, None

            # 4. Multi-slot 16B/32B stack arguments [0x28..0x88) for idx < 16
            if base_name is not None and bcanon in st.stk_alias and idx_name is None and not is_write:
                soff_m = st.stk_alias[bcanon] + disp
                if soff_m >= 0x28:
                    w_chk = 1 if is_lea else access_w
                    rem = (soff_m - 0x28) % 8
                    idx_s = 4 + (soff_m - 0x28) // 8
                    n_sl = (rem + w_chk + 7) // 8
                    if idx_s >= 64 or idx_s + n_sl > 64:
                        raise LiftError("stack_arg_deep")
                    for ks_s in range(n_sl):
                        arg_b = 0x28 + (idx_s + ks_s - 4) * 8
                        self.entry_stk_slots.add(arg_b)
                        self._note_stk_access(arg_b, 8)
                        self._write_stk_defined(arg_b, 8, False)
                    self.used_gprs.add("rsp")
                    return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff_m}LL) - FRAME_LO))", True, soff_m

        addr_expr_s, is_stk_s, soff_s = super()._eval_mem(ins, op, access_w, is_write=is_write, is_lea=is_lea)
        if (
            not is_stk_s
            and not is_lea
            and op.type == X86_OP_MEM
            and op.mem.segment == 0
            and op.mem.base not in (0, X86_REG_RIP)
            and op.mem.index == 0
        ):
            _bn = ins.reg_name(op.mem.base)
            _bc = GPR_TABLE.get(_bn, ("",))[0] if _bn else ""
            _ai_d = st.arg_alias.get(_bc) if _bc else None
            if _ai_d is not None and _ai_d in self.deref_args:
                mn_s = ins.mnemonic
                if access_w >= 16 and (
                    mn_s in ("movaps", "vmovaps", "movdqa", "vmovdqa", "movapd", "vmovapd")
                    or mn_s.startswith("vcmp")
                    or mn_s.startswith("cmpps")
                    or mn_s.startswith("cmppd")
                ):
                    self._aligned_simd_deref = True
        return addr_expr_s, is_stk_s, soff_s

    def _collect_call_stk_arg(
        self, idx: int, stk_off: int, is_icall: bool, site_i: int, st: _BlockFlowState, w_arg: int = 8
    ) -> tuple[str, int | None]:
        """Support dynamic-SP outgoing stack args (`idx >= 4`) cleanly via `r_rsp` + `_cur_dyn_slots`."""
        if self._cur_sp_dynamic:
            chk_w = min(8, max(1, w_arg))
            disp_r = stk_off - st.sp_off
            slot_key = self._cur_dyn_delta + disp_r
            slot_info = self._cur_dyn_slots.get(slot_key)
            self._used_uninit_stk_relax = True
            self._has_indexed_stk = True
            e_off: int | None = None
            if slot_info is not None:
                _sw, s_alias_off, s_taint = slot_info
                is_exact_dyn = False
                if s_alias_off is not None:
                    e_off = s_alias_off
                    is_exact_dyn = True
                elif w_arg == 8 and s_taint:
                    e_off = max(-_V9_MAX_FRAME_BYTES, min(self._min_sp_off, -_ALLOCA_RESERVE_BYTES))
            else:
                is_exact_dyn = False
            if e_off is not None:
                if is_icall:
                    self._escaped_icalls.append((site_i, idx, e_off))
                    if is_exact_dyn:
                        self._escaped_icalls_exact_keys.add((site_i, idx, e_off))
                elif (self._cur_call_rva, idx, e_off) not in self._escaped_calls:
                    self._escaped_calls.append((self._cur_call_rva, idx, e_off))
                    if is_exact_dyn:
                        self._escaped_calls_exact_keys.add((self._cur_call_rva, idx, e_off))
            ut = UINT_TYPES.get(chk_w, "uint64_t")
            return f"x64match::phase5_dag::read_mem<{ut}>((r_rsp + {disp_r}ULL))", e_off
        try:
            expr_par, e_off_par = super()._collect_call_stk_arg(idx, stk_off, is_icall, site_i, st, w_arg=w_arg)
            if w_arg < 8:
                e_off_par = None
            if e_off_par is not None:
                if is_icall:
                    self._escaped_icalls_exact_keys.add((site_i, idx, e_off_par))
                else:
                    self._escaped_calls_exact_keys.add((self._cur_call_rva, idx, e_off_par))
            return expr_par, e_off_par
        except LiftError as exc_stk:
            if str(exc_stk) == "stack_addr_escapes_to_mem" and w_arg == 8:
                self._has_escaped_stack = True
                self._used_uninit_stk_relax = True
                e_off = max(-_V9_MAX_FRAME_BYTES, min(self._min_sp_off, -64))
                if is_icall:
                    self._escaped_icalls.append((site_i, idx, e_off))
                elif (self._cur_call_rva, idx, e_off) not in self._escaped_calls:
                    self._escaped_calls.append((self._cur_call_rva, idx, e_off))
                return (
                    f"x64match::phase5_dag::read_mem<uint64_t>((stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO)))",
                    e_off,
                )
            if str(exc_stk) == "read_uninit_stack_arg_to_call" and stk_off < 0:
                chk_w = min(8, max(1, w_arg))
                self._note_stk_access(stk_off, chk_w)
                self._used_uninit_stk_relax = True
                e_off_r: int | None = None
                if stk_off in st.stk_slot_alias:
                    e_off_r = st.stk_slot_alias[stk_off]
                elif w_arg == 8 and any((stk_off + k) in st.tainted_stk for k in range(chk_w)):
                    if self._min_sp_off < 0:
                        e_off_r = max(-_V9_MAX_FRAME_BYTES, self._min_sp_off)
                    else:
                        self._has_escaped_stack = True
                        e_off_r = max(-_V9_MAX_FRAME_BYTES, min(self._min_sp_off, -64))
                if e_off_r is not None:
                    if is_icall:
                        self._escaped_icalls.append((site_i, idx, e_off_r))
                        self._escaped_icalls_exact_keys.add((site_i, idx, e_off_r))
                    elif (self._cur_call_rva, idx, e_off_r) not in self._escaped_calls:
                        self._escaped_calls.append((self._cur_call_rva, idx, e_off_r))
                        self._escaped_calls_exact_keys.add((self._cur_call_rva, idx, e_off_r))
                ut_r = UINT_TYPES.get(chk_w, "uint64_t")
                return (
                    f"x64match::phase5_dag::read_mem<{ut_r}>((stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO)))",
                    e_off_r,
                )
            raise

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        is_self = (tgt_rva == self.rva)
        va_start: int | None = None
        if is_self:
            if self._known_self_sig is not None:
                pks_s, ret_x_s = self._known_self_sig
                slot_kinds = {i: k for i, k in enumerate(pks_s)}
                r_int = [i for i, k in enumerate(pks_s) if k not in ("f32", "f64", "f128")]
                r_xmm = [i for i, k in enumerate(pks_s) if k in ("f32", "f64", "f128")]
                forced_ret_xmm: bool | None = ret_x_s
            else:
                slot_kinds, r_int, r_xmm = inspect_callee_arity_v23(self.pe, tgt_rva, self.arity_cache)
                forced_ret_xmm = None
        else:
            forced_ret_xmm = None
            slot_kinds, r_int, r_xmm = inspect_callee_arity_v23(self.pe, tgt_rva, self.arity_cache)
            va_start = inspect_callee_varargs_v20(self.pe, tgt_rva, self.arity_cache)
            iat_nm_dir = _resolve_iat_thunk(self.pe, tgt_rva)
            if iat_nm_dir is not None:
                fname_dir = iat_nm_dir.split("!", 1)[1] if "!" in iat_nm_dir else iat_nm_dir
                if fname_dir in _V23_IAT_WIN64_XMM_RET:
                    forced_ret_xmm = True

        if any(k == "mixed" for k in slot_kinds.values()):
            raise LiftError("callee_mixed_slot")
        if any(x >= 4 for x in r_xmm):
            raise LiftError("callee_v128_or_mixed")
        if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
            raise LiftError("callee_mixed_slot")
        max_s = max(r_int + r_xmm) if (r_int or r_xmm) else -1
        if max_s >= 64:
            raise LiftError("stack_arg_deep")

        prev_call_rva = getattr(self, "_cur_call_rva", tgt_rva)
        self._cur_call_rva = tgt_rva
        try:
            call_args: list[str] = []
            pk_list: list[str] = []
            escaped_offsets_here: list[int] = []
            int_wmask = 0
            xmm_mask = 0
            _w_to_code = {1: 1, 2: 2, 4: 3, 8: 4}
            _x_to_code = {"f32": 1, "f64": 2, "f128": 3}
            for idx in range(max_s + 1):
                k = slot_kinds.get(idx, "u64")
                if is_self and k not in ("f32", "f64", "f128", "v128"):
                    k = "u64"
                if idx < 4 and idx in r_xmm:
                    xk = "f128" if k == "v128" else (k if k in ("f32", "f64", "f128") else "f64")
                    self._mark_xmm_read(ins, idx, read_kind=("v128" if xk == "f128" else xk))
                    pk_list.append(xk)
                    xmm_mask |= _x_to_code.get(xk, 3) << (idx * 2)
                    xv = self._xmm_var(idx)
                    if xk == "f32":
                        call_args.append(f"x64match::phase5_dag::xmm_to_f32({xv})")
                    elif xk == "f64":
                        call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({xv}))")
                    else:
                        call_args.append(f"x64match::phase5_dag::as_ps({xv})")
                elif idx < 4:
                    rn = _ARG_GPR_ORDER_4[idx]
                    if (
                        (not is_self)
                        and rn not in st.defined_gprs
                        and rn in st.clobbered_gprs
                        and (idx not in r_int or (va_start is not None and idx >= va_start and not is_tail))
                    ):
                        pk_list.append("u64")
                        call_args.append("0ULL")
                        continue
                    if (not is_self) and rn in self._blk_clobbered_arg_gprs:
                        w_arg_cb = _INT_KIND_TO_W.get(k, 8)
                        if idx in r_int:
                            int_wmask |= _w_to_code.get(w_arg_cb, 4) << (idx * 3)
                        pk_list.append(_W_TO_INT_KIND.get(w_arg_cb, "u64"))
                        call_args.append("0ULL")
                        continue
                    if (not is_self) and (idx not in r_int) and (rn in st.tainted_regs):
                        pk_list.append("u64")
                        call_args.append("0ULL")
                        continue
                    w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                    prev_prw = self._pending_gpr_read_w
                    self._pending_gpr_read_w = w_arg
                    try:
                        self._mark_gpr_read(ins, rn, idx)
                    finally:
                        self._pending_gpr_read_w = prev_prw
                    cw_caller = self._cur_gpr_w.get(rn)
                    if (not is_self) and k in ("u64", "u32") and cw_caller in (1, 2) and cw_caller < w_arg:
                        w_arg = cw_caller
                    slo_caller = self._cur_stk_lo.get(rn)
                    if (not is_self) and k in ("u64", "u32") and slo_caller in (1, 2) and slo_caller < w_arg:
                        w_arg = slo_caller
                    if rn in self._cur_stk_lo and w_arg > self._cur_stk_lo[rn]:
                        raise LiftError("stk_partial_upper_escape")
                    if is_self or idx in r_int:
                        int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                    pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                    e_off_r: int | None = None
                    is_exact_r = False
                    if rn in st.stk_alias:
                        e_off_r = st.stk_alias[rn]
                        is_exact_r = True
                    elif w_arg == 8 and rn in st.tainted_regs and rn in self._cur_stk_alias_max:
                        e_off_r = self._cur_stk_alias_max[rn]
                        is_exact_r = True
                        self._has_escaped_stack = True
                        self._used_uninit_stk_relax = True
                    elif w_arg == 8 and rn in st.tainted_regs:
                        self._has_escaped_stack = True
                        self._used_uninit_stk_relax = True
                        if self._has_dynamic_alloca:
                            e_off_r = max(-_V9_MAX_FRAME_BYTES, min(self._min_sp_off, -_ALLOCA_RESERVE_BYTES))
                        elif self._min_sp_off < 0:
                            e_off_r = max(-262144, self._min_sp_off)
                        else:
                            e_off_r = -64
                    if e_off_r is not None:
                        if is_exact_r:
                            self._escaped_calls_exact_keys.add((self._cur_call_rva, idx, e_off_r))
                        if (self._cur_call_rva, idx, e_off_r) not in self._escaped_calls:
                            self._escaped_calls.append((self._cur_call_rva, idx, e_off_r))
                        escaped_offsets_here.append(e_off_r)
                        if w_arg != 8:
                            if is_self or idx in r_int:
                                int_wmask = (int_wmask & ~(7 << (idx * 3))) | (4 << (idx * 3))
                            pk_list[-1] = "u64"
                            w_arg = 8
                    call_args.append(f"r_{rn}" if w_arg == 8 else f"static_cast<{UINT_TYPES[w_arg]}>(r_{rn})")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (idx - 4) * 8
                    w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                    expr_s, e_off = self._collect_call_stk_arg(idx, stk_off, False, -1, st, w_arg=w_arg)
                    if idx < 8 and (is_self or idx in r_int):
                        int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                    pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                        if w_arg != 8:
                            if idx < 8 and (is_self or idx in r_int):
                                int_wmask = (int_wmask & ~(7 << (idx * 3))) | (4 << (idx * 3))
                            pk_list[-1] = "u64"
                            w_arg = 8
                    call_args.append(expr_s if w_arg == 8 else f"static_cast<{UINT_TYPES[w_arg]}>({expr_s})")
        finally:
            self._cur_call_rva = prev_call_rva

        call_ret_vote = self._post_call_ret_vote_v11(ins, is_tail=is_tail)
        if forced_ret_xmm is not None:
            ret_is_xmm = forced_ret_xmm
        elif not is_tail:
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees) or (call_ret_vote == "xmm0")
        else:
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees)

        if not is_self:
            ni_cur = 0xCB000000 | int_wmask
            nx_cur = 0xCAFE0000 | xmm_mask
            if tgt_rva in self.ext_arg_masks:
                p_ni, p_nx = self.ext_arg_masks[tgt_rva]
                m_i = 0
                for a_k in range(8):
                    wa = (p_ni >> (a_k * 3)) & 7
                    wb = (ni_cur >> (a_k * 3)) & 7
                    m_i |= min(wa, wb) << (a_k * 3)
                m_x = 0
                for x_k in range(4):
                    xa = (p_nx >> (x_k * 2)) & 3
                    xb = (nx_cur >> (x_k * 2)) & 3
                    if xa and xb:
                        m_x |= min(xa, xb) << (x_k * 2)
                self.ext_arg_masks[tgt_rva] = (0xCB000000 | m_i, 0xCAFE0000 | m_x)
            else:
                self.ext_arg_masks[tgt_rva] = (ni_cur, nx_cur)

        if is_self:
            fn_name = f"w64_sub_{self.rva:08x}"
            self._self_calls.append((tuple(pk_list), ret_is_xmm, is_tail))
            if not is_tail:
                self._has_non_tail_self_call = True
                self._self_call_sp_offs[self._call_counter + 1] = (-st.sp_off) + 8
        else:
            fn_name = f"w64_ext_{tgt_rva:08x}"
            if not is_tail:
                self._ext_ret_state[tgt_rva] = "xmm0" if ret_is_xmm else self._ext_ret_state.get(tgt_rva, "rax")
            if tgt_rva in self._emitted_callee_ret_xmm and self._emitted_callee_ret_xmm[tgt_rva] != ret_is_xmm:
                if ret_is_xmm:
                    self.forced_xmm_callees.add(tgt_rva)
                    raise _RetryForceXmmCallee()
                ret_is_xmm = self._emitted_callee_ret_xmm[tgt_rva]
            self._emitted_callee_ret_xmm[tgt_rva] = ret_is_xmm
            self._ext_ret_votes[tgt_rva] = ret_is_xmm
            if tgt_rva in self.ext_callees:
                prev_pks, _ = self.ext_callees[tgt_rva]
                n_s = max(len(prev_pks), len(pk_list))
                merged_p: list[str] = []
                for k in range(n_s):
                    pa = prev_pks[k] if k < len(prev_pks) else None
                    pb = pk_list[k] if k < len(pk_list) else None
                    if pa is not None and pb is not None and pa != pb:
                        if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                            merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                        else:
                            raise LiftError("callee_param_conflict")
                    else:
                        merged_p.append(pa or pb or "u64")
                self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
            else:
                self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            if self._force_ret_mode == "void":
                self._has_uninit_rax_ret = True
                self._ret_kinds_seen.add("none")
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
                return [f"(void){fn_name}({', '.join(call_args)});", "return __DAG_RET_NONE__;"], False
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
                if not is_self:
                    self._tail_direct_rax_callees.add(tgt_rva)
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            return [f"return {fn_name}({', '.join(call_args)});"], ret_is_xmm

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            self._cur_rax_unread = False
            self._cur_rax_from_unused_call = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = {fn_name}({', '.join(call_args)}); {w_ret} }}"], True
        self._mark_gpr_write("rax")
        self._prev_rax_call_rva = tgt_rva if not is_self else None
        self._last_call_clobber_xmm0 = tgt_rva if (not is_self and tgt_rva not in self._rax_used_callees) else None
        self._last_icall_clobber_xmm0 = None
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_rax_from_unused_call = (call_ret_vote != "rax")
        self._cur_xmm0_unread = False
        self._cur_xmm_unread.discard(0)
        return [f"{{ const uint64_t {cname} = {fn_name}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def _emit_icall_or_tail_v8(self, ins: Any, *, is_tail: bool) -> list[str]:
        """Support narrow (`u8`/`u16`) icall args (`cw in (1, 2)` or `_cur_stk_lo in (1, 2)`)."""
        st = self._cur_st
        assert st is not None
        ops = ins.operands
        if not ops:
            raise LiftError("bad_icall_no_ops")

        ir_site = ins.address - get_image_base()
        op0 = ops[0]
        tgt_e, tgt_c, _ = self._read_op_int(ins, op0, 8)
        if tgt_c in st.tainted_regs:
            raise LiftError("icall_tainted_target")

        iat_map = _get_pe_iat_map(self.pe)
        iat_sig: tuple[dict[int, str], list[int], list[int]] | None = None
        iat_ret_xmm = False
        ic_hint: dict[str, Any] = {"kind": "reg"}
        if op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RIP and op0.mem.index == 0:
            iat_rva = ir_site + ins.size + int(op0.mem.disp)
            sl_g = self._alloc_icall_global_slot(iat_rva)
            ic_hint = {"kind": "global", "slot": sl_g}
            iat_name = iat_map.get(iat_rva)
            if iat_name is not None:
                fname = iat_name.split("!", 1)[1] if "!" in iat_name else iat_name
                iat_sig = _V23_IAT_WIN64_SIGS.get(iat_name) or _V23_IAT_WIN64_SIGS.get(fname)
                if fname in _V23_IAT_WIN64_XMM_RET:
                    iat_ret_xmm = True
        elif op0.type == X86_OP_MEM:
            ic_hint = {
                "kind": "vtable",
                "slot": _vtable_slot_for_disp(int(op0.mem.disp)) if op0.mem.index == 0 else ICALL_FNPTR_SLOT_BASE,
            }
        elif op0.type == X86_OP_REG:
            self._icall_has_reg_call = True
            rc_t = GPR_TABLE.get(ins.reg_name(op0.reg), ("",))[0]
            if rc_t in self._reg_mem_origin:
                ic_hint["origin"] = self._reg_mem_origin[rc_t]
            if rc_t in st.arg_alias:
                ai_orig = st.arg_alias[rc_t]
                ic_hint["entry_arg"] = ai_orig
                self._icall_fnptr_args.add(ai_orig)

        site_i = len(self._icall_sites)
        ic_id = self._call_counter
        tgt_var = f"ic_tgt_{ic_id}"
        fn_t = f"ic_fn_{ic_id}" 
        c_types: list[str] = []
        c_exprs: list[str] = []
        c_widths: list[int] = []
        escaped_offsets_here: list[int] = []
        uses_vec = False

        def _handle_reg_esc(rn_e: str, slot_e: int, w_s: int) -> None:
            e_off_r: int | None = None
            is_exact_ic = False
            if rn_e in st.stk_alias:
                e_off_r = st.stk_alias[rn_e]
                is_exact_ic = True
            elif w_s == 8 and rn_e in st.tainted_regs and rn_e in self._cur_stk_alias_max:
                e_off_r = self._cur_stk_alias_max[rn_e]
                is_exact_ic = True
                self._has_escaped_stack = True
                self._used_uninit_stk_relax = True
            elif w_s == 8 and rn_e in st.tainted_regs:
                if self._has_dynamic_alloca:
                    e_off_r = max(-_V9_MAX_FRAME_BYTES, min(self._min_sp_off, -_ALLOCA_RESERVE_BYTES))
                elif self._min_sp_off < 0:
                    e_off_r = max(-262144, self._min_sp_off)
                else:
                    self._has_escaped_stack = True
                    self._used_uninit_stk_relax = True
                    e_off_r = -64
            if e_off_r is not None:
                if is_exact_ic:
                    self._escaped_icalls_exact_keys.add((site_i, slot_e, e_off_r))
                self._escaped_icalls.append((site_i, slot_e, e_off_r))
                escaped_offsets_here.append(e_off_r)

        def _narrow_icall_gpr(rn_n: str) -> int:
            cw = self._cur_gpr_w.get(rn_n, 8)
            slo = self._cur_stk_lo.get(rn_n)
            w_out = 8
            if cw in (1, 2):
                w_out = cw
            if slo in (1, 2) and slo < w_out:
                w_out = slo
            if rn_n in self._cur_stk_lo and w_out > self._cur_stk_lo[rn_n]:
                raise LiftError("stk_partial_upper_escape")
            return w_out

        if iat_sig is not None:
            _sk_i, ri_i, rx_i = iat_sig
            max_i = max(ri_i + rx_i) if (ri_i or rx_i) else -1
            for s in range(max_i + 1):
                if s < 4 and s in rx_i and (s in st.defined_xmms or s not in st.clobbered_xmms):
                    self._mark_xmm_read(ins, s, read_kind="copy")
                    uses_vec = True
                    c_types.append("__m128")
                    c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                    c_widths.append(16)
                elif s < 4:
                    rn = _ARG_GPR_ORDER_4[s]
                    if rn in self._blk_clobbered_arg_gprs:
                        c_types.append("uint64_t")
                        c_exprs.append("0ULL")
                        c_widths.append(8)
                    elif s in ri_i or (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                        self._mark_gpr_read(ins, rn, s)
                        w_s = _narrow_icall_gpr(rn)
                        _handle_reg_esc(rn, s, w_s)
                        if w_s in (1, 2):
                            c_types.append(UINT_TYPES[w_s])
                            c_exprs.append(f"static_cast<{UINT_TYPES[w_s]}>(r_{rn})")
                            c_widths.append(w_s)
                        else:
                            c_types.append("uint64_t")
                            c_exprs.append(f"r_{rn}")
                            c_widths.append(8)
                    else:
                        if rn not in st.tainted_regs and rn not in self._cur_stk_lo and rn not in st.stk_alias:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                            c_types.append("uint64_t")
                            c_exprs.append(f"r_{rn}")
                            c_widths.append(8)
                        else:
                            c_types.append("uint64_t")
                            c_exprs.append("0ULL")
                            c_widths.append(0)
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)
                    c_widths.append(8)
        else:
            cur_bb_ic = next((b for b in self.blocks if any(x.address == ins.address for x in b.insns)), None)
            blk_last_arg_kind: dict[int, str] = {}
            blk_stk_written: set[int] = set()
            if cur_bb_ic is not None:
                pos_ic = [x.address for x in cur_bb_ic.insns].index(ins.address)
                for prev_ins in reversed(cur_bb_ic.insns[:pos_ic]):
                    pm, p_ops = prev_ins.mnemonic, prev_ins.operands
                    if pm in ("call", "jmp") or pm in JCC_MAP:
                        break
                    if p_ops and p_ops[0].type == X86_OP_MEM and not self._cur_sp_dynamic:
                        pb = prev_ins.reg_name(p_ops[0].mem.base) if p_ops[0].mem.base else ""
                        if pb == "rsp" and p_ops[0].mem.index == 0:
                            blk_stk_written.add(st.sp_off + int(p_ops[0].mem.disp))
                    if not p_ops or p_ops[0].type != X86_OP_REG:
                        continue
                    prn = prev_ins.reg_name(p_ops[0].reg)
                    p_canon = GPR_TABLE.get(prn, ("",))[0]
                    if p_canon in _ARG_GPR_ORDER_4 and pm not in ("cmp", "test", "bt"):
                        pslot = _ARG_GPR_ORDER_4.index(p_canon)
                        blk_last_arg_kind.setdefault(pslot, "gpr")
                    else:
                        pxi = XMM_TABLE.get(prn, YMM_TABLE.get(prn))
                        if pxi is not None and 0 <= pxi < 4 and pm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd"):
                            blk_last_arg_kind.setdefault(pxi, "xmm")
            is_vtable_mem_icall = (op0.type == X86_OP_MEM and op0.mem.base != X86_REG_RIP)
            slot_mode: list[str] = []
            max_active = -1
            reg_esc_offs: list[int] = []
            for s in range(4):
                rn = _ARG_GPR_ORDER_4[s]
                prefer_gpr = (rn in st.defined_gprs) and (
                    (s == 0 and is_vtable_mem_icall) or (blk_last_arg_kind.get(s) == "gpr")
                )
                if (not prefer_gpr) and (
                    ((s in st.defined_xmms) and ((s in self._cur_xmm_unread) or (s >= 1 and rn not in st.defined_gprs)))
                    or (s in self._known_entry_xmm and rn not in st.defined_gprs and s not in st.clobbered_xmms)
                ):
                    slot_mode.append("xmm")
                    max_active = s
                elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs and s not in self._known_entry_xmm):
                    slot_mode.append("gpr")
                    max_active = s
                    if rn in st.stk_alias:
                        reg_esc_offs.append(st.stk_alias[rn])
                else:
                    slot_mode.append("pad")
            stk_slots_list: list[tuple[int, int]] = []
            all_esc_bases = set(reg_esc_offs) | {v for k, v in st.stk_alias.items() if k != "rsp"}
            for s in range(4, 12):
                if self._cur_sp_dynamic:
                    disp_r = (0x28 if is_tail else 0x20) + (s - 4) * 8
                    if (self._cur_dyn_delta + disp_r) in self._cur_dyn_slots:
                        stk_slots_list.append((s, st.sp_off + disp_r))
                    else:
                        break
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    if (max_active >= 3 or stk_off in blk_stk_written) and (not is_tail or stk_off < 0) and stk_off < self.min_spill_entry_rel and not any(e <= stk_off < e + 64 for e in all_esc_bases) and self._is_stk_defined(stk_off, 8):
                        stk_slots_list.append((s, stk_off))
                    else:
                        break
            max_total = max(max_active, stk_slots_list[-1][0] if stk_slots_list else -1)
            for s in range(max_total + 1):
                if s < 4:
                    md = slot_mode[s]
                    if md == "xmm":
                        self._mark_xmm_read(ins, s, read_kind="copy")
                        uses_vec = True
                        c_types.append("__m128")
                        c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                        c_widths.append(16)
                    elif md == "gpr":
                        rn = _ARG_GPR_ORDER_4[s]
                        if rn in self._blk_clobbered_arg_gprs:
                            c_types.append("uint64_t")
                            c_exprs.append("0ULL")
                            c_widths.append(8)
                            continue
                        if rn not in st.defined_gprs and rn not in st.clobbered_gprs:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                        else:
                            self._mark_gpr_read(ins, rn, s)
                        w_s = _narrow_icall_gpr(rn)
                        _handle_reg_esc(rn, s, w_s)
                        if w_s in (1, 2):
                            c_types.append(UINT_TYPES[w_s])
                            c_exprs.append(f"static_cast<{UINT_TYPES[w_s]}>(r_{rn})")
                            c_widths.append(w_s)
                        else:
                            c_types.append("uint64_t")
                            c_exprs.append(f"r_{rn}")
                            c_widths.append(8)
                    else:
                        rn = _ARG_GPR_ORDER_4[s]
                        if s not in self._known_entry_xmm and rn not in self._blk_clobbered_arg_gprs and rn not in st.clobbered_gprs and rn not in st.tainted_regs and rn not in self._cur_stk_lo and rn not in st.stk_alias:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                            c_types.append("uint64_t")
                            c_exprs.append(f"r_{rn}")
                            c_widths.append(8)
                        else:
                            c_types.append("uint64_t")
                            c_exprs.append("0ULL")
                            c_widths.append(0)
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)
                    c_widths.append(8)

        ic_vote = self._post_call_ret_vote_v11(ins, is_tail=is_tail)
        ret_is_xmm = iat_ret_xmm or (ir_site in self.forced_xmm_icalls) or (ic_vote == "xmm0")
        ret_cpp = "__m128" if ret_is_xmm else "uint64_t"
        vcall_attr = "__vectorcall " if (uses_vec or ret_is_xmm) else ""
        sig_args_s = ", ".join(c_types) if c_types else "void"
        call_args_s = ", ".join(c_exprs)

        ic_ni_raw = 0
        ic_nx_raw = 0
        site_int_w: dict[int, int] = {}
        site_xmm_w: dict[int, int] = {}
        for s_idx, ct_s in enumerate(c_types):
            if ct_s == "__m128" and s_idx < 4:
                xw = self._cur_xmm_w.get(s_idx, 3)
                site_xmm_w[s_idx] = xw
                ic_nx_raw |= (3 if xw == 0 else xw) << (s_idx * 2)
            elif s_idx < 8:
                iw = 4
                cw_s = c_widths[s_idx] if s_idx < len(c_widths) else 8
                if cw_s == 0:
                    iw = 0
                elif cw_s == 1:
                    iw = 1
                elif cw_s == 2:
                    iw = 2
                elif cw_s == 4:
                    iw = 3
                site_int_w[s_idx] = iw
                ic_ni_raw |= iw << (s_idx * 3)
        self._icall_sites.append({
            "hint": ic_hint,
            "ni": 0xCB000000 | ic_ni_raw,
            "nx": 0xCAFE0000 | ic_nx_raw,
            "int_w": site_int_w,
            "xmm_w": site_xmm_w,
        })
        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
                self._tail_icall_rax_sites.add(ir_site)
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = {ret_cpp}({vcall_attr}*)({sig_args_s}); "
                f"return reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); }}"
            ]

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._last_call_clobber_xmm0 = None
        cname = f"c_ret_{self._call_counter}"
        self._call_counter += 1
        if ret_is_xmm:
            self._last_icall_clobber_xmm0 = None
            self._cur_rax_unread = False
            self._cur_rax_from_unused_call = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = __m128({vcall_attr}*)({sig_args_s}); "
                f"const __m128 {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); {w_ret} }}"
            ]
        self._mark_gpr_write("rax")
        self._prev_rax_icall_site = ir_site if iat_sig is None else None
        self._last_icall_clobber_xmm0 = ir_site if (iat_sig is None and ir_site not in self._rax_used_icalls) else None
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_rax_from_unused_call = (iat_sig is None and ic_vote != "rax")
        self._cur_xmm0_unread = False
        self._cur_xmm_unread.discard(0)
        return [
            f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = uint64_t({vcall_attr}*)({sig_args_s}); "
            f"const uint64_t {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); r_rax = {cname}; }}"
        ]

    def _translate_insn(self, ins: Any) -> list[str]:
        self._keep_uninit_upper_on_write = None
        st_pre = self._cur_st
        pre_sam = dict(self._cur_stk_alias_max)
        pre_stk_alias = dict(st_pre.stk_alias) if st_pre is not None else {}
        res = self._translate_insn_core(ins)
        _mc_cp = ins.mnemonic
        _ops_cp = ins.operands
        if _mc_cp == "call":
            _vol_cp = {"rax", "rcx", "rdx", "r8", "r9", "r10", "r11"}
            self._blk_gpr_copy = {k: v for k, v in self._blk_gpr_copy.items() if k not in _vol_cp and v not in _vol_cp}
        elif (
            _mc_cp == "mov"
            and len(_ops_cp) == 2
            and _ops_cp[0].type == X86_OP_REG
            and _ops_cp[1].type == X86_OP_REG
            and _ops_cp[0].size == 8
        ):
            _dc_cp = GPR_TABLE.get(ins.reg_name(_ops_cp[0].reg), ("",))[0]
            _sc_cp = GPR_TABLE.get(ins.reg_name(_ops_cp[1].reg), ("",))[0]
            if _dc_cp:
                self._blk_gpr_copy = {k: v for k, v in self._blk_gpr_copy.items() if k != _dc_cp and v != _dc_cp}
                if _sc_cp and _dc_cp != _sc_cp:
                    self._blk_gpr_copy[_dc_cp] = self._blk_gpr_copy.get(_sc_cp, _sc_cp)
        else:
            _mod_cp: set[str] = set()
            if _ops_cp and _ops_cp[0].type == X86_OP_REG and _mc_cp not in ("cmp", "test", "bt", "push", "nop", "endbr64", "ret", "jmp") and _mc_cp not in JCC_MAP:
                _c0_cp = GPR_TABLE.get(ins.reg_name(_ops_cp[0].reg), ("",))[0]
                if _c0_cp:
                    _mod_cp.add(_c0_cp)
            if _mc_cp == "xchg":
                for _ox_cp in _ops_cp:
                    if _ox_cp.type == X86_OP_REG:
                        _cx_cp = GPR_TABLE.get(ins.reg_name(_ox_cp.reg), ("",))[0]
                        if _cx_cp:
                            _mod_cp.add(_cx_cp)
            if _mc_cp in ("mul", "imul", "div", "idiv", "cdq", "cqo", "rdtsc", "cpuid", "xgetbv"):
                _mod_cp.update(("rax", "rdx"))
                if _mc_cp == "cpuid":
                    _mod_cp.update(("rbx", "rcx"))
            if _mc_cp.startswith(("movs", "stos", "lods", "cmps", "scas", "rep")):
                _mod_cp.update(("rcx", "rsi", "rdi"))
            if _mod_cp:
                self._blk_gpr_copy = {k: v for k, v in self._blk_gpr_copy.items() if k not in _mod_cp and v not in _mod_cp}
        st = self._cur_st
        if st is not None:
            for _rn_am, _off_am in st.stk_alias.items():
                if _rn_am != "rsp":
                    if _off_am < 0:
                        self._cur_stk_alias_max[_rn_am] = _off_am
                    else:
                        self._cur_stk_alias_max.pop(_rn_am, None)
            m_i = ins.mnemonic
            ops_i = ins.operands
            if ops_i and ops_i[0].type == X86_OP_REG:
                rn0_i = ins.reg_name(ops_i[0].reg)
                if rn0_i in GPR_TABLE:
                    dc_i = GPR_TABLE[rn0_i][0]
                    if dc_i != "rsp" and dc_i not in st.stk_alias and dc_i in st.tainted_regs:
                        if m_i in ("mov", "movabs") and len(ops_i) == 2 and ops_i[0].size == 8 and ops_i[1].type == X86_OP_REG:
                            rn1_i = ins.reg_name(ops_i[1].reg)
                            sc_i = GPR_TABLE.get(rn1_i, ("",))[0]
                            src_o = pre_stk_alias.get(sc_i, pre_sam.get(sc_i)) if sc_i else None
                            if src_o is not None and src_o < 0:
                                self._cur_stk_alias_max[dc_i] = src_o
                            else:
                                self._cur_stk_alias_max.pop(dc_i, None)
                        elif m_i.startswith("cmov") and len(ops_i) == 2 and ops_i[0].size == 8 and ops_i[1].type == X86_OP_REG:
                            rn1_i = ins.reg_name(ops_i[1].reg)
                            sc_i = GPR_TABLE.get(rn1_i, ("",))[0]
                            o_d = pre_stk_alias.get(dc_i, pre_sam.get(dc_i))
                            o_s = pre_stk_alias.get(sc_i, pre_sam.get(sc_i)) if sc_i else None
                            cands_cm = [o for o in (o_d, o_s) if o is not None and o < 0]
                            if cands_cm:
                                self._cur_stk_alias_max[dc_i] = max(cands_cm)
                            else:
                                self._cur_stk_alias_max.pop(dc_i, None)
                        elif m_i == "lea" and len(ops_i) == 2 and ops_i[0].size == 8 and ops_i[1].type == X86_OP_MEM:
                            mem_i = ops_i[1].mem
                            if mem_i.index == 0 and mem_i.base != 0 and mem_i.base != X86_REG_RIP:
                                rnb_i = ins.reg_name(mem_i.base)
                                bc_i = GPR_TABLE.get(rnb_i, ("",))[0]
                                b_o = pre_stk_alias.get(bc_i, pre_sam.get(bc_i)) if bc_i else None
                                if b_o is not None:
                                    cand_o = b_o + int(mem_i.disp)
                                    if -_V9_MAX_FRAME_BYTES <= cand_o < 0:
                                        self._cur_stk_alias_max[dc_i] = cand_o
                                    else:
                                        self._cur_stk_alias_max.pop(dc_i, None)
                                else:
                                    self._cur_stk_alias_max.pop(dc_i, None)
                            else:
                                self._cur_stk_alias_max.pop(dc_i, None)
                        elif m_i in ("add", "sub") and len(ops_i) == 2 and ops_i[0].size == 8 and ops_i[1].type == X86_OP_IMM:
                            d_o = pre_stk_alias.get(dc_i, pre_sam.get(dc_i))
                            if d_o is not None:
                                s_imm_i = _sext64(ops_i[1].imm, 64)
                                if s_imm_i >= (1 << 63):
                                    s_imm_i -= (1 << 64)
                                cand_o = d_o + (s_imm_i if m_i == "add" else -s_imm_i)
                                if -_V9_MAX_FRAME_BYTES <= cand_o < 0:
                                    self._cur_stk_alias_max[dc_i] = cand_o
                                else:
                                    self._cur_stk_alias_max.pop(dc_i, None)
                            else:
                                self._cur_stk_alias_max.pop(dc_i, None)
                        elif m_i == "and" and len(ops_i) == 2 and ops_i[0].size == 8 and ops_i[1].type == X86_OP_IMM:
                            d_o = pre_stk_alias.get(dc_i, pre_sam.get(dc_i))
                            s_imm_i = int(ops_i[1].imm)
                            if s_imm_i >= (1 << 63):
                                s_imm_i -= (1 << 64)
                            if d_o is not None and s_imm_i in (-16, -32, -64):
                                cand_o = d_o - ((56 + d_o) & ((-s_imm_i) - 1))
                                if -_V9_MAX_FRAME_BYTES <= cand_o < 0:
                                    self._cur_stk_alias_max[dc_i] = cand_o
                                else:
                                    self._cur_stk_alias_max.pop(dc_i, None)
                            else:
                                self._cur_stk_alias_max.pop(dc_i, None)
                        elif m_i not in ("cmp", "test", "bt", "push", "nop", "endbr64", "ret", "jmp", "call") and m_i not in JCC_MAP:
                            self._cur_stk_alias_max.pop(dc_i, None)
            if m_i == "xchg" and len(ops_i) == 2 and ops_i[1].type == X86_OP_REG:
                rn1_x = ins.reg_name(ops_i[1].reg)
                if rn1_x in GPR_TABLE:
                    c1_x = GPR_TABLE[rn1_x][0]
                    if c1_x != "rsp" and c1_x not in st.stk_alias:
                        self._cur_stk_alias_max.pop(c1_x, None)
            for _rn_cl in list(self._cur_stk_alias_max.keys()):
                if _rn_cl not in st.tainted_regs and _rn_cl not in st.stk_alias:
                    self._cur_stk_alias_max.pop(_rn_cl, None)
            if (0 not in st.defined_xmms) or (not self._cur_xmm0_unread):
                self._cur_xmm0_ret_w = 0
            else:
                _no_xmm_w = {
                    "ret", "jmp", "nop", "endbr64",
                    "ucomiss", "vucomiss", "comiss", "vcomiss",
                    "ucomisd", "vucomisd", "comisd", "vcomisd",
                    "ptest", "vptest", "vtestps", "vtestpd",
                }
                writes_xmm0 = False
                if m_i == "call" and not (ops_i and ops_i[0].type == X86_OP_IMM and self.pe.rip_target(ins) in get_chkstk_rvas()):
                    writes_xmm0 = True
                elif (
                    m_i not in _no_xmm_w
                    and m_i not in JCC_MAP
                    and ops_i
                    and ops_i[0].type == X86_OP_REG
                    and ins.reg_name(ops_i[0].reg) in ("xmm0", "ymm0")
                ):
                    writes_xmm0 = True
                if writes_xmm0 or self._cur_xmm0_ret_w == 0:
                    self._cur_xmm0_ret_w = self._cur_xmm_w.get(0, 3)
            if ops_i and ops_i[0].type == X86_OP_REG:
                rn0_cs = ins.reg_name(ops_i[0].reg)
                dst_cn, w_cs, kind_cs, _ = GPR_TABLE.get(rn0_cs, ("", 0, "", None))
                if dst_cn in CALLEE_SAVED_GPRS:
                    if m_i == "pop":
                        self._cur_cs_def_w[dst_cn] = 0
                    elif (
                        m_i in ("mov", "movzx", "movsx", "movsxd", "lea", "movabs", "popcnt", "lzcnt", "tzcnt", "bsf", "bsr")
                        or m_i.startswith("set")
                        or (m_i in ("xor", "sub") and len(ops_i) == 2 and ops_i[1].type == X86_OP_REG and ops_i[0].reg == ops_i[1].reg)
                    ):
                        if w_cs >= 4:
                            self._cur_cs_def_w[dst_cn] = 8
                        elif w_cs == 2:
                            self._cur_cs_def_w[dst_cn] = max(self._cur_cs_def_w.get(dst_cn, 0), 2)
                        elif w_cs == 1:
                            self._cur_cs_def_w[dst_cn] = max(self._cur_cs_def_w.get(dst_cn, 0), 2 if kind_cs == "hi8" else 1)
                    elif m_i == "and" and len(ops_i) == 2 and ops_i[1].type == X86_OP_IMM and w_cs >= 4:
                        cur_prev_w = self._cur_cs_def_w.get(dst_cn, 0)
                        if (int(ops_i[1].imm) & 0xFFFFFFFFFFFFFFFF) <= ((1 << (cur_prev_w * 8)) - 1):
                            self._cur_cs_def_w[dst_cn] = 8
        ir_jtbl = ins.address - get_image_base()
        if ir_jtbl in getattr(self, "_jtbl_by_add", ()):
            if st is not None:
                st.clobbered_gprs.add(str(self._jtbl_by_add[ir_jtbl]["tgt_canon"]))
        elif ir_jtbl in getattr(self, "_jtbl_sites_by_jmp", ()):
            tgt_c = str(self._jtbl_sites_by_jmp[ir_jtbl]["tgt_canon"])
            res = [
                re.sub(
                    r"(goto bb_([0-9a-fA-F]{8});)",
                    rf"r_{tgt_c} = x64match::phase5_dag::rva_va(0x\2u); \1",
                    ln,
                )
                for ln in res
            ]
        return res

    def _compute_prologue_spill_offsets(self) -> list[int]:
        if not self.blocks:
            return []
        sp_sim = 0
        bp_off: int | None = None
        cs_gprs = {"rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"}
        cs_xmms = {f"xmm{i}" for i in range(6, 16)}
        spills: list[int] = []
        _VEC_SAVE = frozenset({"movaps", "movups", "movapd", "movupd", "movdqa", "movdqu", "vmovaps", "vmovups", "vmovapd", "vmovupd", "vmovdqa", "vmovdqu"})
        for ins in self.blocks[0].insns:
            m = ins.mnemonic
            ops = ins.operands
            if m in ("call", "jmp", "ret") or m in JCC_MAP:
                break
            if m == "push" and len(ops) == 1 and ops[0].type == X86_OP_REG:
                sp_sim -= 8
                cn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if cn in cs_gprs:
                    spills.append(sp_sim)
            elif m == "and" and len(ops) >= 1 and ops[0].type == X86_OP_REG and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp":
                break
            elif m == "sub" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
                cn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if cn == "rsp":
                    sp_sim -= _sext64(ops[1].imm, 64)
                elif cn:
                    cs_gprs.discard(cn)
            elif m == "add" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
                cn = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if cn == "rsp":
                    sp_sim += _sext64(ops[1].imm, 64)
                elif cn:
                    cs_gprs.discard(cn)
            elif m in ("mov", "lea") and len(ops) == 2 and ops[0].type == X86_OP_REG and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rbp":
                if m == "mov" and ops[1].type == X86_OP_REG and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rsp":
                    bp_off = sp_sim
                elif m == "lea" and ops[1].type == X86_OP_MEM and ops[1].mem.index == 0 and ops[1].mem.base != 0:
                    bcn = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
                    if bcn == "rsp":
                        bp_off = sp_sim + int(ops[1].mem.disp)
                    elif bcn == "rbp" and bp_off is not None:
                        bp_off = bp_off + int(ops[1].mem.disp)
                    else:
                        bp_off = None
                else:
                    bp_off = None
                cs_gprs.discard("rbp")
            elif ops and ops[0].type == X86_OP_MEM and ops[0].mem.index == 0 and ops[0].mem.base != 0 and len(ops) >= 2 and ops[1].type == X86_OP_REG:
                bcn = GPR_TABLE.get(ins.reg_name(ops[0].mem.base), ("",))[0]
                base_rel = sp_sim if bcn == "rsp" else (bp_off if (bcn == "rbp" and bp_off is not None) else None)
                if base_rel is not None:
                    src_rn = ins.reg_name(ops[1].reg)
                    src_cn = GPR_TABLE.get(src_rn, ("",))[0]
                    if (m == "mov" and src_cn in cs_gprs) or (m in _VEC_SAVE and src_rn in cs_xmms):
                        off_s = base_rel + int(ops[0].mem.disp)
                        if off_s < 0:
                            spills.append(off_s)
            elif ops and ops[0].type == X86_OP_REG:
                rn0 = ins.reg_name(ops[0].reg)
                cn0 = GPR_TABLE.get(rn0, ("",))[0]
                if cn0:
                    cs_gprs.discard(cn0)
                cs_xmms.discard(rn0)
        return spills

    def _translate_insn_core(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        if ins.mnemonic == "mul" and len(ins.operands) == 1 and ins.operands[0].size in (4, 8):
            w_m = ins.operands[0].size
            self._mark_gpr_read(ins, "rax", None)
            self._mark_gpr_write("rax")
            self._mark_gpr_write("rdx")
            self._mark_flags_write()
            e0_m, _, _ = self._read_op_int(ins, ins.operands[0], w_m)
            self._update_unread_flags(ins)
            if w_m == 8:
                return [f"{{ uint64_t hi = 0; r_rax = x64match::phase5_dag::mul64_step(r_rax, static_cast<uint64_t>({e0_m}), hi); r_rdx = hi; fl.cf = static_cast<uint8_t>(hi != 0); fl.of = fl.cf; }}"]
            return [f"{{ const uint64_t prod = static_cast<uint64_t>(static_cast<uint32_t>(r_rax)) * static_cast<uint64_t>({e0_m}); r_rax = x64match::phase5_dag::write_lo32(prod); r_rdx = x64match::phase5_dag::write_lo32(prod >> 32); fl.cf = static_cast<uint8_t>((prod >> 32) != 0); fl.of = fl.cf; }}"]
        m = ins.mnemonic
        ops = ins.operands

        pre_defined = set(st.defined_gprs)
        pre_clobbered = set(st.clobbered_gprs)
        pre_gpr_w = dict(self._cur_gpr_w)
        pre_stk_alias = dict(st.stk_alias)
        pre_tainted = set(st.tainted_regs)
        pre_sp = st.sp_off

        # --- Upgrade 5 & 7: V12 `stk_partial_upper_escape` fix + `ret_stack_tainted` tentative `none` on `ret` ---
        if (
            m == "jmp"
            and len(ops) == 1
            and ops[0].type == X86_OP_IMM
            and self._cur_block_start_rva in self.trap_exit_rvas
            and self.pe.rip_target(ins) == self._cur_block_start_rva
        ):
            return ["__builtin_trap();"]

        if m == "clzero":
            ea_cz, _, _, _ = self._gpr_read_expr(ins, "rax")
            return [f"_mm_clzero(reinterpret_cast<void*>(static_cast<uint64_t>({ea_cz})));"]
        if m == "cpuid":
            ea_cp, _, _, _ = self._gpr_read_expr(ins, "eax")
            ec_cp, _, _, _ = self._gpr_read_expr(ins, "ecx")
            for _rn_cp in ("rax", "rbx", "rcx", "rdx"):
                self._mark_gpr_write(_rn_cp)
            return [
                "{ int _cp[4]{}; "
                f"__cpuidex(_cp, static_cast<int>(static_cast<uint32_t>({ea_cp})), static_cast<int>(static_cast<uint32_t>({ec_cp}))); "
                "r_rax = static_cast<uint64_t>(static_cast<uint32_t>(_cp[0])); "
                "r_rbx = static_cast<uint64_t>(static_cast<uint32_t>(_cp[1])); "
                "r_rcx = static_cast<uint64_t>(static_cast<uint32_t>(_cp[2])); "
                "r_rdx = static_cast<uint64_t>(static_cast<uint32_t>(_cp[3])); }"
            ]
        if m == "xgetbv":
            ec_xg, _, _, _ = self._gpr_read_expr(ins, "ecx")
            for _rn_xg in ("rax", "rdx"):
                self._mark_gpr_write(_rn_xg)
            return [
                f"{{ const uint64_t _xv = _xgetbv(static_cast<unsigned int>({ec_xg})); "
                "r_rax = static_cast<uint64_t>(static_cast<uint32_t>(_xv)); "
                "r_rdx = static_cast<uint64_t>(static_cast<uint32_t>(_xv >> 32)); }"
            ]
        if m == "vstmxcsr" and len(ops) == 1 and ops[0].type == X86_OP_MEM:
            addr_mx, is_stk_mx, soff_mx = self._eval_mem(ins, ops[0], 4, is_write=True)
            if is_stk_mx and soff_mx is not None:
                self._write_stk_defined(soff_mx, 4, False)
            return [f"x64match::phase5_dag::write_mem<uint32_t>({addr_mx}, static_cast<uint32_t>(_mm_getcsr()));"]
        if m == "vldmxcsr" and len(ops) == 1 and ops[0].type == X86_OP_MEM:
            addr_mx, _, _ = self._eval_mem(ins, ops[0], 4, is_write=False)
            return [f"_mm_setcsr(x64match::phase5_dag::read_mem<uint32_t>({addr_mx}));"]

        if (
            m == "add"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ins.reg_name(ops[1].reg) == "rsp"
        ):
            dname = ins.reg_name(ops[0].reg)
            dcanon, _, _, _ = GPR_TABLE[dname]
            if dcanon != "rsp" and "rsp" in st.stk_alias and not self._cur_sp_dynamic:
                sp_off = st.stk_alias["rsp"]
                d_e, _, _, _ = self._gpr_read_expr(ins, dname)
                self._has_indexed_stk = True
                self._note_stk_access(sp_off, 64)
                self._mark_gpr_write(dcanon)
                self._mark_flags_write()
                self._update_unread_flags(ins)
                st.tainted_regs.add(dcanon)
                st.stk_alias.pop(dcanon, None)
                st.arg_alias.pop(dcanon, None)
                self._cur_gpr_w[dcanon] = 8
                self._cur_stk_lo.pop(dcanon, None)
                stk_e = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({sp_off}LL) - FRAME_LO))"
                return [f"fl = x64match::phase5_dag::add_flags<uint64_t>(static_cast<uint64_t>({d_e}), {stk_e}, r_{dcanon});"]

        if m == "ret":
            if self._cur_sp_dynamic or st.sp_off != 0:
                raise LiftError("unbalanced_sp_at_exit")
            self._min_sp_off = min(self._min_sp_off, st.sp_off)
            if "rax" in st.tainted_regs or "rax" in st.stk_alias:
                use_xmm0_t = (
                    (0 in st.defined_xmms)
                    and not (
                        (0 in st.defined_xmms)
                        and (self._cur_xmm0_unread is False)
                    )
                )
                if (0 in st.defined_xmms) and self._cur_xmm0_unread and not self._cur_rax_unread:
                    self._ret_kinds_seen.add("xmm0")
                    _rw0_1 = self._cur_xmm0_ret_w if (self._cur_xmm0_unread and self._cur_xmm0_ret_w > 0) else self._cur_xmm_w.get(0, 3)
                    self._ret_xmm_widths_seen.add(_rw0_1)
                    self._mark_xmm_read(ins, 0, read_kind=("f32" if _rw0_1 == 1 else ("f64" if _rw0_1 == 2 else "v128")))
                    return ["return __DAG_RET_XMM0__;"]
                self._has_uninit_rax_ret = True
                self._had_tainted_rax_ret = True
                self._ret_kinds_seen.add("none")
                return ["return __DAG_RET_NONE__;"]

            if self._force_ret_mode == "void":
                self._has_uninit_rax_ret = True
                self._ret_kinds_seen.add("none")
                return ["return __DAG_RET_NONE__;"]
            if self._cur_rax_unread and "rax" in st.defined_gprs and not self._cur_rax_from_unused_call:
                self._ret_unread_rax = True
            if self._cur_xmm0_unread and 0 in st.defined_xmms:
                self._ret_unread_xmm0 = True
            xmm0_is_clobber_ret = (self._last_call_clobber_xmm0 is not None) or (self._last_icall_clobber_xmm0 is not None)
            if self._force_ret_mode == "xmm0":
                use_xmm0 = True
            elif self._force_ret_mode == "rax":
                use_xmm0 = False
            elif self._cur_rax_from_unused_call and self._any_xmm0_written and self._last_ret_reg_written == "xmm0" and (0 in st.defined_xmms):
                use_xmm0 = True
            elif xmm0_is_clobber_ret and not self._any_xmm0_written:
                use_xmm0 = False
            else:
                use_xmm0 = (0 in st.defined_xmms) and (
                    ("rax" not in st.defined_gprs)
                    or (self._cur_xmm0_unread and not self._cur_rax_unread)
                    or (self._cur_rax_from_unused_call and self._cur_xmm0_unread)
                    or (self._cur_xmm0_unread and self._cur_rax_unread and self._last_ret_reg_written == "xmm0" and not xmm0_is_clobber_ret)
                )
            if use_xmm0:
                self._ret_kinds_seen.add("xmm0")
                _rw0_2 = self._cur_xmm0_ret_w if (self._cur_xmm0_unread and self._cur_xmm0_ret_w > 0) else self._cur_xmm_w.get(0, 3)
                self._ret_xmm_widths_seen.add(_rw0_2)
                self._mark_xmm_read(ins, 0, read_kind=("f32" if _rw0_2 == 1 else ("f64" if _rw0_2 == 2 else "v128")))
                return ["return __DAG_RET_XMM0__;"]
            if "rax" not in st.defined_gprs:
                self._has_uninit_rax_ret = True
                self._ret_kinds_seen.add("none")
                return ["return __DAG_RET_NONE__;"]
            slo_rax = self._cur_stk_lo.get("rax")
            if slo_rax in (1, 2):
                self._non_tail_rax_ret = True
                self._ret_widths_seen.add(slo_rax)
                self._cur_stk_lo.pop("rax", None)
                self._ret_kinds_seen.add("rax")
                self._mark_gpr_read(ins, "rax", None)
                return ["return r_rax;"]
            if "rax" in self._cur_stk_lo and self._cur_gpr_w.get("rax", 8) > self._cur_stk_lo["rax"]:
                raise LiftError("stk_partial_upper_escape")
            self._non_tail_rax_ret = True
            rw_ret = self._cur_gpr_w.get("rax", 8)
            self._ret_widths_seen.add(rw_ret)
            self._ret_kinds_seen.add("rax")
            prev_prw = self._pending_gpr_read_w
            self._pending_gpr_read_w = rw_ret if rw_ret in (1, 2) else 8
            try:
                self._mark_gpr_read(ins, "rax", None)
            finally:
                self._pending_gpr_read_w = prev_prw
            return ["return r_rax;"]

        # --- Upgrade 6: Dynamic `alloca` (`sub rsp, rax`, `and rsp`, `mov/lea rsp`, `[rsp+...]`) ---
        if (
            self._cur_sp_dynamic
            and m in ("sub", "add")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) == "rsp"
            and ops[1].type == X86_OP_IMM
        ):
            d = int(ops[1].imm)
            self._mark_flags_write()
            self._update_unread_flags(ins)
            if m == "sub":
                self._cur_dyn_delta -= d
                return [
                    f"{{ fl = x64match::phase5_dag::sub_flags<uint64_t>(r_rsp, {d}ULL, r_rsp); "
                    f"if (r_rsp < stk_base) __builtin_trap(); }}"
                ]
            self._cur_dyn_delta += d
            return [f"fl = x64match::phase5_dag::add_flags<uint64_t>(r_rsp, {d}ULL, r_rsp);"]

        if (
            m in ("sub", "and")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) == "rsp"
            and self._has_dynamic_alloca
        ):
            is_static_imm_sub = (m == "sub" and ops[1].type == X86_OP_IMM and not self._cur_sp_dynamic)
            is_static_chk = (
                m == "sub"
                and ops[1].type == X86_OP_REG
                and ins.reg_name(ops[1].reg) == "rax"
                and not self._cur_sp_dynamic
                and not self._force_dynamic_sp
                and self._cur_block_start_rva == self.rva
                and self._blk_const_rax is not None
                and 0 < self._blk_const_rax <= _V9_MAX_FRAME_BYTES
            )
            if not is_static_imm_sub and not is_static_chk:
                if m == "sub":
                    if ops[1].type == X86_OP_REG:
                        e1, _, c1, _ = self._gpr_read_expr(ins, ins.reg_name(ops[1].reg))
                        expr_d = f"static_cast<uint64_t>({e1})"
                    elif ops[1].type == X86_OP_MEM:
                        a1, _, _ = self._eval_mem(ins, ops[1], 8)
                        expr_d = f"x64match::phase5_dag::read_mem<uint64_t>({a1})"
                    else:
                        expr_d = _u64_lit(ops[1].imm)
                    self._cur_sp_dynamic = True
                    self._cur_dyn_delta = 0
                    self._cur_dyn_slots = {}
                    st.stk_alias.pop("rsp", None)
                    self._mark_flags_write()
                    self._update_unread_flags(ins)
                    return [
                        f"{{ const uint64_t __alloca_sz = {expr_d}; "
                        f"fl = x64match::phase5_dag::sub_flags<uint64_t>(r_rsp, __alloca_sz, r_rsp); "
                        f"if (r_rsp < stk_base) __builtin_trap(); }}"
                    ]
                else:
                    if ops[1].type == X86_OP_IMM:
                        s_imm = int(ops[1].imm)
                        if s_imm >= (1 << 63):
                            s_imm -= (1 << 64)
                        if s_imm == -256:
                            self._has_align_256 = True
                        mask_s = f"static_cast<uint64_t>({s_imm}LL)"
                    elif ops[1].type == X86_OP_REG:
                        e1, _, _, _ = self._gpr_read_expr(ins, ins.reg_name(ops[1].reg))
                        mask_s = f"static_cast<uint64_t>({e1})"
                    else:
                        a1, _, _ = self._eval_mem(ins, ops[1], 8)
                        mask_s = f"x64match::phase5_dag::read_mem<uint64_t>({a1})"
                    self._cur_sp_dynamic = True
                    self._cur_dyn_delta = 0
                    self._cur_dyn_slots = {}
                    st.stk_alias.pop("rsp", None)
                    self._mark_flags_write()
                    self._update_unread_flags(ins)
                    return [
                        f"{{ fl = x64match::phase5_dag::logic_flags<uint64_t>(r_rsp & ({mask_s})); "
                        f"r_rsp &= ({mask_s}); if (r_rsp < stk_base) __builtin_trap(); }}"
                    ]

        if (
            (self._has_dynamic_alloca or self._has_rbp_fp)
            and m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_MEM
            and ops[0].size == 8
            and ops[1].type == X86_OP_REG
            and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rsp"
        ):
            rsp_expr_w = (
                "r_rsp"
                if self._cur_sp_dynamic
                else f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({st.sp_off}LL) - FRAME_LO))"
            )
            addr_rsp_w, is_s_rsp, soff_rsp = self._eval_mem(ins, ops[0], 8, is_write=True)
            self.used_gprs.add("rsp")
            if is_s_rsp and soff_rsp is not None:
                self._write_stk_defined(soff_rsp, 8, True)
            self._update_unread_flags(ins)
            return [f"x64match::phase5_dag::write_mem<uint64_t>({addr_rsp_w}, {rsp_expr_w});"]

        if (
            (self._has_dynamic_alloca or self._has_rbp_fp)
            and m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
            and ops[1].type == X86_OP_MEM
        ):
            addr_rsp_r, _, _ = self._eval_mem(ins, ops[1], 8)
            self.used_gprs.add("rsp")
            self._cur_sp_dynamic = True
            self._cur_dyn_delta = 0
            self._cur_dyn_slots = {}
            st.stk_alias.pop("rsp", None)
            self._update_unread_flags(ins)
            return [f"r_rsp = x64match::phase5_dag::read_mem<uint64_t>({addr_rsp_r});"]

        if (
            self._cur_sp_dynamic
            and m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_REG
            and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rsp"
        ):
            dc = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
            if dc == "rsp":
                return []
            self.used_gprs.add("rsp")
            self._used_uninit_stk_relax = True
            self._has_indexed_stk = True
            st.stk_alias.pop(dc, None)
            st.arg_alias.pop(dc, None)
            st.tainted_regs.add(dc)
            self._mark_gpr_write(dc)
            self._cur_gpr_w[dc] = 8
            self._cur_stk_lo.pop(dc, None)
            if dc == "rax":
                self._blk_const_rax = None
                self._cur_rax_unread = False
            self._update_unread_flags(ins)
            return [f"r_{dc} = r_rsp;"]

        if (
            self._cur_sp_dynamic
            and (
                (m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8
                 and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
                 and ops[1].type == X86_OP_REG and ops[1].size == 8)
                or (m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8
                    and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
                    and ops[1].type == X86_OP_MEM and ops[1].mem.segment == 0
                    and ops[1].mem.base not in (0, X86_REG_RIP) and ops[1].mem.index == 0)
            )
        ):
            if m in ("mov", "movabs"):
                sc_rsp = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
                disp_rsp = 0
            else:
                sc_rsp = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
                disp_rsp = int(ops[1].mem.disp)
            if sc_rsp == "rsp":
                return []
            if sc_rsp in st.stk_alias:
                new_sp = st.stk_alias[sc_rsp] + disp_rsp
                if new_sp < -_V9_MAX_FRAME_BYTES or new_sp > 0x240:
                    raise LiftError("stk_out_of_range")
                st.sp_off = new_sp
                st.stk_alias["rsp"] = new_sp
                st.tainted_regs.discard("rsp")
                self._cur_sp_dynamic = False
                self._cur_dyn_delta = 0
                self._cur_dyn_slots = {}
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                return [f"r_rsp = (stk_base + static_cast<uint64_t>(static_cast<int64_t>({new_sp}LL) - FRAME_LO));"]
            elif m in ("mov", "movabs") and ops[1].type == X86_OP_REG and sc_rsp in st.tainted_regs:
                self._cur_sp_dynamic = True
                st.stk_alias.pop("rsp", None)
                self._cur_dyn_delta = 0
                self._cur_dyn_slots = {}
                self._update_unread_flags(ins)
                return [f"{{ r_rsp = r_{sc_rsp}; if (r_rsp < stk_base) __builtin_trap(); }}"]

        if self._cur_sp_dynamic and m == "push":
            op0 = ops[0]
            if op0.size != 8 and op0.type != X86_OP_IMM:
                raise LiftError("push_non64")
            val_e, _, _ = self._read_op_int(ins, op0, 8, allow_uninit_save=True)
            self._cur_dyn_delta -= 8
            self._used_uninit_stk_relax = True
            return [
                f"{{ r_rsp -= 8ULL; if (r_rsp < stk_base) __builtin_trap(); "
                f"x64match::phase5_dag::write_mem<uint64_t>(r_rsp, {val_e}); }}"
            ]

        if self._cur_sp_dynamic and m == "pop":
            op0 = ops[0]
            if op0.size != 8:
                raise LiftError("pop_non64")
            stmt = self._write_op_int(ins, op0, 8, "x64match::phase5_dag::read_mem<uint64_t>(r_rsp)", res_tainted=False)
            if op0.type == X86_OP_REG and GPR_TABLE[ins.reg_name(op0.reg)][0] == "rsp":
                raise LiftError("pop_rsp")
            self._cur_dyn_delta += 8
            return [f"{{ {stmt} r_rsp += 8ULL; }}"]

        # --- L6: Non-temporal stores (`vmovnt*`/`movnt*`/`movnti`) ---
        if m in ("vmovntps", "movntps", "vmovntpd", "movntpd", "vmovntdq", "movntdq") and len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG:
            rn1 = ins.reg_name(ops[1].reg)
            is_y_nt = rn1 in YMM_TABLE
            w_m = 32 if is_y_nt else 16
            addr, is_s, soff = self._eval_mem(ins, ops[0], w_m, is_write=True)
            if is_s:
                self._write_stk_defined(soff, w_m, False)
            e1 = self._read_op_ymm(ins, ops[1], "256") if is_y_nt else self._read_op_xmm(ins, ops[1], "128", allow_uninit_save=True)
            self._update_unread_flags(ins)
            self._update_xmm_unread(ins)
            store_fn = "ymm_store256" if is_y_nt else "xmm_store128"
            return [f"x64match::phase5_dag::{store_fn}({addr}, {e1});"]

        if m == "movnti" and len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG:
            w_nti = ops[1].size if ops[1].size in (4, 8) else 4
            e1_nti, c1_nti, _ = self._read_op_int(ins, ops[1], w_nti)
            t1_nti = c1_nti is not None and c1_nti in st.tainted_regs
            st_nti = self._write_op_int(ins, ops[0], w_nti, e1_nti, res_tainted=t1_nti)
            self._update_unread_flags(ins)
            return [st_nti]

        # --- V23-L4: vpmaddwd/pmaddwd, vpalignr/palignr, insertq, [lock] cmpxchg16b ---
        if m in ("vpmaddwd", "pmaddwd") and len(ops) in (2, 3) and ops[0].type == X86_OP_REG:
            rn0_l4 = ins.reg_name(ops[0].reg)
            is_y_l4 = rn0_l4 in YMM_TABLE
            di_l4 = YMM_TABLE[rn0_l4] if is_y_l4 else XMM_TABLE.get(rn0_l4)
            if di_l4 is None:
                raise LiftError(f"bad_vec_dst:{rn0_l4}")
            op_a_l4 = ops[1] if m == "vpmaddwd" else ops[0]
            op_b_l4 = ops[2] if m == "vpmaddwd" else ops[1]
            if is_y_l4:
                ea_l4 = self._read_op_ymm(ins, op_a_l4, "256")
                eb_l4 = self._read_op_ymm(ins, op_b_l4, "256")
                st_l4 = self._write_ymm_stmt(di_l4, f"_mm256_madd_epi16({ea_l4}, {eb_l4})")
            else:
                ea_l4 = self._read_op_xmm(ins, op_a_l4, "128", read_kind="v128")
                eb_l4 = self._read_op_xmm(ins, op_b_l4, "128", read_kind="v128")
                st_l4 = self._write_xmm_stmt(di_l4, f"_mm_madd_epi16({ea_l4}, {eb_l4})", is_vex=(m == "vpmaddwd"))
            self._cur_xmm_w[di_l4] = 3
            if di_l4 == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            self._update_unread_flags(ins)
            self._update_xmm_unread(ins)
            return [st_l4]

        if m in ("vpalignr", "palignr") and len(ops) in (3, 4) and ops[0].type == X86_OP_REG and ops[-1].type == X86_OP_IMM:
            rn0_l4 = ins.reg_name(ops[0].reg)
            is_y_l4 = rn0_l4 in YMM_TABLE
            di_l4 = YMM_TABLE[rn0_l4] if is_y_l4 else XMM_TABLE.get(rn0_l4)
            if di_l4 is None:
                raise LiftError(f"bad_vec_dst:{rn0_l4}")
            imm_l4 = int(ops[-1].imm) & 0xFF
            op_a_l4 = ops[1] if m == "vpalignr" else ops[0]
            op_b_l4 = ops[2] if m == "vpalignr" else ops[1]
            if is_y_l4:
                ea_l4 = self._read_op_ymm(ins, op_a_l4, "256")
                eb_l4 = self._read_op_ymm(ins, op_b_l4, "256")
                st_l4 = self._write_ymm_stmt(di_l4, f"_mm256_alignr_epi8({ea_l4}, {eb_l4}, {imm_l4})")
            else:
                ea_l4 = self._read_op_xmm(ins, op_a_l4, "128", read_kind="v128")
                eb_l4 = self._read_op_xmm(ins, op_b_l4, "128", read_kind="v128")
                st_l4 = self._write_xmm_stmt(di_l4, f"_mm_alignr_epi8({ea_l4}, {eb_l4}, {imm_l4})", is_vex=(m == "vpalignr"))
            self._cur_xmm_w[di_l4] = 3
            if di_l4 == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            self._update_unread_flags(ins)
            self._update_xmm_unread(ins)
            return [st_l4]

        if m == "insertq" and len(ops) in (2, 4) and ops[0].type == X86_OP_REG:
            rn0_l4 = ins.reg_name(ops[0].reg)
            di_l4 = XMM_TABLE.get(rn0_l4)
            if di_l4 is None:
                raise LiftError(f"bad_insertq_dst:{rn0_l4}")
            ea_l4 = self._read_op_xmm(ins, ops[0], "128", read_kind="v128")
            eb_l4 = self._read_op_xmm(ins, ops[1], "128", read_kind="v128")
            if len(ops) == 4 and ops[2].type == X86_OP_IMM and ops[3].type == X86_OP_IMM:
                len_l4 = int(ops[2].imm) & 0xFF
                idx_l4 = int(ops[3].imm) & 0xFF
                rhs_l4 = f"v23_insertq_imm({ea_l4}, {eb_l4}, {len_l4}U, {idx_l4}U)"
            elif len(ops) == 2:
                rhs_l4 = f"v23_insertq_reg({ea_l4}, {eb_l4})"
            else:
                raise LiftError("bad_insertq_ops")
            st_l4 = self._write_xmm_stmt(di_l4, rhs_l4, is_vex=False)
            self._cur_xmm_w[di_l4] = 3
            if di_l4 == 0:
                self._last_call_clobber_xmm0 = None
                self._last_icall_clobber_xmm0 = None
            self._update_unread_flags(ins)
            self._update_xmm_unread(ins)
            return [st_l4]

        if m in ("lock cmpxchg16b", "cmpxchg16b") and len(ops) == 1 and ops[0].type == X86_OP_MEM:
            addr_cx, is_stk_cx, soff_cx = self._eval_mem(ins, ops[0], 16, is_write=True)
            e_rax, _, _, _ = self._gpr_read_expr(ins, "rax")
            e_rdx, _, _, _ = self._gpr_read_expr(ins, "rdx")
            e_rbx, _, _, _ = self._gpr_read_expr(ins, "rbx")
            e_rcx, _, _, _ = self._gpr_read_expr(ins, "rcx")
            if (not is_stk_cx) and ("rbx" in st.tainted_regs or "rcx" in st.tainted_regs):
                raise LiftError("stack_addr_escapes_to_mem")
            if is_stk_cx:
                self._write_stk_defined(soff_cx, 16, ("rbx" in st.tainted_regs or "rcx" in st.tainted_regs))
            self._mark_flags_write()
            self._mark_gpr_write("rax")
            self._mark_gpr_write("rdx")
            for r_cx in ("rax", "rdx"):
                st.stk_alias.pop(r_cx, None)
                st.arg_alias.pop(r_cx, None)
                st.tainted_regs.discard(r_cx)
                self._cur_gpr_w[r_cx] = 8
                self._cur_stk_lo.pop(r_cx, None)
            self._blk_const_rax = None
            self._cur_rax_unread = True
            self._cur_rax_from_unused_call = False
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            return [f"fl = v23_cmpxchg16b_flags({addr_cx}, {e_rbx}, {e_rcx}, r_rax, r_rdx, fl);"]

        # --- L3 + V23-L6a: AVX/SSE scalar false-dependency elimination & live-entry upper XMM preservation ---
        base_m_l3 = m[1:] if m.startswith("v") else m
        if (
            base_m_l3 in ("cvtsi2ss", "cvtsi2sd", "cvtss2sd", "cvtsd2ss", "sqrtss", "sqrtsd", "rcpss", "rsqrtss", "roundss", "roundsd")
            and len(ops) >= 2
            and ops[0].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) in XMM_TABLE
        ):
            is_vex_l3 = m.startswith("v")
            upper_op_l3 = ops[1] if is_vex_l3 else ops[0]
            if upper_op_l3.type == X86_OP_REG and ins.reg_name(upper_op_l3.reg) in XMM_TABLE:
                u_xi = XMM_TABLE[ins.reg_name(upper_op_l3.reg)]
                u_uninit_callee = (u_xi >= 6 and (u_xi not in st.defined_xmms)) or (u_xi in self._uninit_upper_xmms)
                if u_xi < 4 and u_xi not in st.defined_xmms:
                    self._scalar_upper_xmms.add(u_xi)
                u_is_false_dep_l3 = (u_xi not in st.defined_xmms) and (
                    (u_xi in st.clobbered_xmms)
                    or (u_xi >= 4)
                    or (
                        u_xi < 4
                        and u_xi not in self._known_entry_xmm
                        and (u_xi in self.entry_gpr_slots or u_xi in self._prescan_gpr_args or u_xi in self._false_dep_zero_xmms)
                    )
                )
                u_is_live_l3 = (u_xi in st.defined_xmms) or (
                    u_xi < 4
                    and u_xi not in st.clobbered_xmms
                    and (u_xi in self._known_entry_xmm or u_xi in self.entry_xmm_slots)
                    and u_xi not in self.entry_gpr_slots
                    and u_xi not in self._prescan_gpr_args
                    and u_xi not in self._false_dep_zero_xmms
                )
                if u_is_false_dep_l3 or u_is_live_l3 or base_m_l3 in ("cvtsi2ss", "cvtsi2sd"):
                    di_l3 = XMM_TABLE[ins.reg_name(ops[0].reg)]
                    if u_is_live_l3 and not u_is_false_dep_l3:
                        rk_u_l3 = "v128" if u_xi in st.defined_xmms else "copy"
                        ea_l3 = self._read_op_xmm(ins, upper_op_l3, "128", read_kind=rk_u_l3)
                    else:
                        ea_l3 = "_mm_setzero_si128()"
                    out_l3: list[str]
                    if base_m_l3 in ("cvtsi2ss", "cvtsi2sd"):
                        is_sd_l3 = base_m_l3.endswith("sd")
                        int_op_l3 = ops[2] if is_vex_l3 else ops[1]
                        iw_l3 = int_op_l3.size
                        if iw_l3 not in (4, 8):
                            raise LiftError("cvt_int_width")
                        ei_l3, _, _ = self._read_op_int(ins, int_op_l3, iw_l3)
                        self._update_xmm_unread(ins)
                        st_i_l3 = "int64_t" if iw_l3 == 8 else "int32_t"
                        ct_l3 = "long long" if iw_l3 == 8 else "int"
                        if is_sd_l3:
                            fn_c_l3 = "_mm_cvtsi64_sd" if iw_l3 == 8 else "_mm_cvtsi32_sd"
                            stmt_l3 = self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::from_pd({fn_c_l3}(x64match::phase5_dag::as_pd({ea_l3}), static_cast<{ct_l3}>(static_cast<{st_i_l3}>({ei_l3}))))", is_vex=is_vex_l3)
                            self._cur_xmm_w[di_l3] = 2
                        else:
                            fn_c_l3 = "_mm_cvtsi64_ss" if iw_l3 == 8 else "_mm_cvtsi32_ss"
                            stmt_l3 = self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::from_ps({fn_c_l3}(x64match::phase5_dag::as_ps({ea_l3}), static_cast<{ct_l3}>(static_cast<{st_i_l3}>({ei_l3}))))", is_vex=is_vex_l3)
                            self._cur_xmm_w[di_l3] = 1
                        out_l3 = [stmt_l3]
                    elif base_m_l3 in ("cvtss2sd", "cvtsd2ss"):
                        is_to_sd = base_m_l3 == "cvtss2sd"
                        src_op_l3 = ops[2] if is_vex_l3 else ops[1]
                        eb_l3 = self._read_op_xmm(ins, src_op_l3, "32" if is_to_sd else "64")
                        self._update_xmm_unread(ins)
                        if is_to_sd:
                            out_l3 = [self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::from_pd(_mm_cvtss_sd(x64match::phase5_dag::as_pd({ea_l3}), x64match::phase5_dag::as_ps({eb_l3})))", is_vex=is_vex_l3)]
                            self._cur_xmm_w[di_l3] = 2
                        else:
                            out_l3 = [self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::from_ps(_mm_cvtsd_ss(x64match::phase5_dag::as_ps({ea_l3}), x64match::phase5_dag::as_pd({eb_l3})))", is_vex=is_vex_l3)]
                            self._cur_xmm_w[di_l3] = 1
                    elif base_m_l3 in ("roundss", "roundsd"):
                        is_pd_l3 = base_m_l3.endswith("sd")
                        suf_l3 = "sd" if is_pd_l3 else "ss"
                        lk_l3 = "64" if is_pd_l3 else "32"
                        imm_l3 = ops[-1].imm & 0xFF
                        src_op_l3 = ops[2] if is_vex_l3 else ops[1]
                        eb_l3 = self._read_op_xmm(ins, src_op_l3, lk_l3)
                        self._update_xmm_unread(ins)
                        to_t_l3, fr_t_l3 = ("as_pd", "from_pd") if is_pd_l3 else ("as_ps", "from_ps")
                        out_l3 = [self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::{fr_t_l3}(_mm_round_{suf_l3}(x64match::phase5_dag::{to_t_l3}({ea_l3}), x64match::phase5_dag::{to_t_l3}({eb_l3}), {imm_l3}))", is_vex=is_vex_l3)]
                        self._cur_xmm_w[di_l3] = 2 if is_pd_l3 else 1
                    else:
                        suf_l3 = base_m_l3[-2:]
                        op_nm_l3 = base_m_l3[:-2]
                        is_pd_l3 = suf_l3 == "sd"
                        lk_l3 = "64" if is_pd_l3 else "32"
                        src_op_l3 = ops[2] if is_vex_l3 else ops[1]
                        eb_l3 = self._read_op_xmm(ins, src_op_l3, lk_l3)
                        self._update_xmm_unread(ins)
                        to_t_l3, fr_t_l3 = ("as_pd", "from_pd") if is_pd_l3 else ("as_ps", "from_ps")
                        mv_fn_l3 = "_mm_move_sd" if is_pd_l3 else "_mm_move_ss"
                        if op_nm_l3 == "sqrt" and is_pd_l3:
                            out_l3 = [self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::from_pd(_mm_sqrt_sd(x64match::phase5_dag::as_pd({ea_l3}), x64match::phase5_dag::as_pd({eb_l3})))", is_vex=is_vex_l3)]
                        else:
                            out_l3 = [self._write_xmm_stmt(di_l3, f"x64match::phase5_dag::{fr_t_l3}({mv_fn_l3}(x64match::phase5_dag::{to_t_l3}({ea_l3}), _mm_{op_nm_l3}_{suf_l3}(x64match::phase5_dag::{to_t_l3}({eb_l3}))))", is_vex=is_vex_l3)]
                        self._cur_xmm_w[di_l3] = 2 if is_pd_l3 else 1
                    if u_uninit_callee:
                        self._uninit_upper_xmms.add(di_l3)
                    else:
                        self._uninit_upper_xmms.discard(di_l3)
                    if di_l3 == 0:
                        self._last_call_clobber_xmm0 = None
                        self._last_icall_clobber_xmm0 = None
                    self._update_unread_flags(ins)
                    return out_l3

        # Track dynamic-SP stack slot writes (`mov/vmov* [rsp + disp], ...`) before super
        dyn_write_track: tuple[int, int, int | None, bool] | None = None
        if (
            self._cur_sp_dynamic
            and ops
            and ops[0].type == X86_OP_MEM
            and ops[0].mem.segment == 0
            and ops[0].mem.base != 0
            and ops[0].mem.index == 0
            and GPR_TABLE.get(ins.reg_name(ops[0].mem.base), ("",))[0] == "rsp"
            and m in ("mov", "movabs", "vmovq", "movq")
        ):
            s_alias_v: int | None = None
            is_t_v = False
            if len(ops) >= 2 and ops[1].type == X86_OP_REG:
                sc1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
                if sc1 in st.stk_alias:
                    s_alias_v = st.stk_alias[sc1]
                    is_t_v = True
                elif sc1 in st.tainted_regs:
                    is_t_v = True
            dyn_write_track = (self._cur_dyn_delta + int(ops[0].mem.disp), ops[0].size, s_alias_v, is_t_v)

        if (
            m == "sub"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
            and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rax"
            and not self._cur_sp_dynamic
            and not self._has_dynamic_alloca
            and self._blk_const_rax is not None
            and 262144 < self._blk_const_rax <= _V9_MAX_FRAME_BYTES
        ):
            delta_big = self._blk_const_rax
            st.sp_off -= delta_big
            st.stk_alias["rsp"] = st.sp_off
            st.tainted_regs.discard("rsp")
            st.defined_gprs.add("rsp")
            self._blk_const_rax = None
            self._min_sp_off = min(self._min_sp_off, st.sp_off)
            self._note_stk_access(st.sp_off, 8)
            return []

        _pre_stk_w30 = dict(st.stk_alias)
        _lea_cand_w30 = None
        if (
            m == "lea"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_MEM
            and ops[1].mem.segment == 0
            and ops[1].mem.base not in (0, X86_REG_RIP)
            and ops[1].mem.index == 0
        ):
            _bc_w30 = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
            if _bc_w30 in _pre_stk_w30:
                _dc_w30 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                _co_w30 = _pre_stk_w30[_bc_w30] + int(ops[1].mem.disp)
                if -_V9_MAX_FRAME_BYTES <= _co_w30 < -262144:
                    _lea_cand_w30 = (_dc_w30, _co_w30)
        _add_cand_w30 = None
        if m in ("add", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8 and ops[1].type == X86_OP_IMM:
            _dc_w30 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if _dc_w30 != "rsp" and _dc_w30 in _pre_stk_w30:
                _si_w30 = _sext64(ops[1].imm, 64)
                if _si_w30 >= (1 << 63):
                    _si_w30 -= (1 << 64)
                _co_w30 = _pre_stk_w30[_dc_w30] + (_si_w30 if m == "add" else -_si_w30)
                if -_V9_MAX_FRAME_BYTES <= _co_w30 < -262144:
                    _add_cand_w30 = (_dc_w30, _co_w30)

        stmts = super()._translate_insn(ins)

        if _lea_cand_w30 is not None:
            st.stk_alias[_lea_cand_w30[0]] = _lea_cand_w30[1]
            st.tainted_regs.add(_lea_cand_w30[0])
            self._cur_gpr_w[_lea_cand_w30[0]] = 8
        if _add_cand_w30 is not None:
            st.stk_alias[_add_cand_w30[0]] = _add_cand_w30[1]
            st.tainted_regs.add(_add_cand_w30[0])
            self._cur_gpr_w[_add_cand_w30[0]] = 8

        if m == "call" and not (ops and ops[0].type == X86_OP_IMM and self.pe.rip_target(ins) in get_chkstk_rvas()):
            self._blk_clobbered_arg_gprs.update(("rcx", "rdx", "r8", "r9"))
            self._uninit_upper_xmms.difference_update(range(6))

        if m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG:
            dc_lea = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if dc_lea and dc_lea != "rsp" and 0 < st.stk_alias.get(dc_lea, -1) < 0x28:
                self._has_pos_stk_lea = True

        if dyn_write_track is not None:
            dk, dw_s, d_al, d_t = dyn_write_track
            self._cur_dyn_slots[dk] = (dw_s, d_al, d_t)

        if (
            m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_MEM
            and ops[1].mem.base == X86_REG_RIP
            and ops[1].mem.index == 0
        ):
            tgt_g = (ins.address - get_image_base()) + ins.size + int(ops[1].mem.disp)
            if tgt_g in self._escaped_globals:
                dc_g = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if dc_g and dc_g != "rsp":
                    st.tainted_regs.add(dc_g)

        if (
            m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_MEM
            and ops[1].mem.base != 0
            and ops[1].mem.base != X86_REG_RIP
            and ops[1].mem.index == 0
        ):
            b_rm = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
            if (b_rm, int(ops[1].mem.disp)) in self._active_escaped_mem_slots:
                dc_rm = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                if dc_rm and dc_rm != "rsp":
                    st.tainted_regs.add(dc_rm)

        if m == "push" and not self._cur_sp_dynamic:
            st.stk_alias["rsp"] = st.sp_off

        # Keep `r_rsp` synced across static prologue/epilogue SP transitions when `_has_dynamic_alloca` is set
        if self._has_dynamic_alloca and not self._cur_sp_dynamic and st.sp_off != pre_sp:
            stmts = list(stmts) + [
                f"r_rsp = (stk_base + static_cast<uint64_t>(static_cast<int64_t>({st.sp_off}LL) - FRAME_LO));"
            ]

        # --- Upgrade 2: `and dst, -16/-32/-64` on `stk_alias` keeps aligned stack alias + taint ---
        if (
            m == "and"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_IMM
        ):
            dc = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if dc and dc != "rsp":
                s_imm = int(ops[1].imm)
                if s_imm >= (1 << 63):
                    s_imm -= (1 << 64)
                if s_imm == -256:
                    self._has_align_256 = True
                if dc not in pre_stk_alias and dc in pre_tainted and s_imm in (-16, -32, -64, -128, -256):
                    st.tainted_regs.add(dc)
            if dc and dc != "rsp" and dc in pre_stk_alias:
                s_imm = int(ops[1].imm)
                if s_imm >= (1 << 63):
                    s_imm -= (1 << 64)
                if s_imm in (-16, -32, -64, -128, -256):
                    align = -s_imm
                    old_off = pre_stk_alias[dc]
                    new_off = old_off - ((56 + old_off) & (align - 1))
                    if -_V9_MAX_FRAME_BYTES <= new_off < 0x240:
                        st.stk_alias[dc] = new_off
                        st.tainted_regs.add(dc)
                        self._cur_gpr_w[dc] = 8
                        self._cur_stk_lo.pop(dc, None)
                        self._note_stk_access(new_off, 1)

        # --- Widen `add`/`sub reg, imm` on `stk_alias` to `-_V9_MAX_FRAME_BYTES` ---
        if (
            m in ("add", "sub")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_IMM
        ):
            dc = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if dc and dc != "rsp" and dc in pre_stk_alias:
                s_imm = _sext64(ops[1].imm, 64)
                if s_imm >= (1 << 63):
                    s_imm -= (1 << 64)
                cand_off = pre_stk_alias[dc] + (s_imm if m == "add" else -s_imm)
                if -_V9_MAX_FRAME_BYTES <= cand_off < 0x240:
                    st.stk_alias[dc] = cand_off

        # --- Upgrade 7: `sub dst, src` of two stack pointers produces a scalar integer (clear taint) ---
        if (
            m == "sub"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].size == 8
        ):
            c0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            c1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
            if c0 and c1 and c0 != "rsp" and (c0 in pre_stk_alias or c0 in pre_tainted) and (c1 in pre_stk_alias or c1 in pre_tainted):
                st.stk_alias.pop(c0, None)
                st.tainted_regs.discard(c0)

        # --- Upgrade 3: Narrow 8/16b writes on non-defined/non-entry GPRs & narrow reg-to-reg copies ---
        if m not in ("nop", "endbr64", "ret", "jmp", "call", "cmp", "test", "bt", "push") and m not in JCC_MAP:
            if ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                dc, dw, dmode, _ = GPR_TABLE[ins.reg_name(ops[0].reg)]
                if dc != "rsp":
                    if dw in (1, 2) or (m.startswith("set") and dw == 1):
                        slot_e = _ARG_GPR_ORDER_4.index(dc) if dc in _ARG_GPR_SET_4 else -1
                        if (
                            dc not in pre_defined
                            and (slot_e < 0 or dc in pre_clobbered or slot_e not in self.entry_gpr_slots)
                        ):
                            self._cur_gpr_w[dc] = 2 if (dw == 2 or dmode == "hi8") else 1
                    elif m in ("mov", "movabs") and len(ops) == 2 and dw in (4, 8) and ops[1].type == X86_OP_REG:
                        rn1 = ins.reg_name(ops[1].reg)
                        if rn1 in GPR_TABLE:
                            sc_m = GPR_TABLE[rn1][0]
                            pw_s = pre_gpr_w.get(sc_m)
                            if pw_s in (1, 2):
                                self._cur_gpr_w[dc] = pw_s

        # L5: Propagate st.arg_alias for 8-byte stack argument loads (k >= 4)
        if (
            m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_MEM
            and ops[1].mem.segment == 0
            and ops[1].mem.base not in (0, X86_REG_RIP)
            and ops[1].mem.index == 0
            and not self._cur_sp_dynamic
        ):
            dc_s = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            bc_s = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
            if dc_s and dc_s != "rsp" and bc_s and bc_s in pre_stk_alias:
                soff_s = pre_stk_alias[bc_s] + int(ops[1].mem.disp)
                if soff_s >= 0x28 and ((soff_s - 0x28) % 8) == 0:
                    st.arg_alias[dc_s] = 4 + (soff_s - 0x28) // 8

        return stmts

    def translate_v23_func(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        """Fixed-point V14 CFG+Switch translation supporting dynamic `alloca`, 64B alignment, & out_masks."""
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        def _merge_slo_dicts(dicts: list[dict[str, int]]) -> dict[str, int]:
            out_s: dict[str, int] = {}
            for d in dicts:
                for k_s, v_s in d.items():
                    out_s[k_s] = min(out_s[k_s], v_s) if k_s in out_s else v_s
            return out_s

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        edge_gpr_w: dict[tuple[int, int], dict[str, int]] = {
            (-1, self.rva): {"rcx": 8, "rdx": 8, "r8": 8, "r9": 8, "rsp": 8}
        }
        edge_stk_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_stk_lo: dict[tuple[int, int], dict[str, int]] = {(-1, self.rva): {}}
        edge_xmm_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_rl: dict[tuple[int, int], tuple[bool, bool, tuple[int, ...], bool, int | None, int | None, int, dict[str, int], frozenset[int]]] = {
            (-1, self.rva): (False, False, (), False, None, None, 0, {r: 0 for r in CALLEE_SAVED_GPRS}, frozenset())
        }
        edge_dyn: dict[tuple[int, int], tuple[bool, int, dict[int, tuple[int, int | None, bool]]]] = {
            (-1, self.rva): (False, 0, {})
        }
        edge_stk_alias_max: dict[tuple[int, int], dict[str, int]] = {(-1, self.rva): {}}

        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}
        final_merged_in_w: dict[int, Any] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        sam_hist: dict[tuple[int, str], int] = {}
        sam_widened: set[tuple[int, str]] = set()
        converged = False
        for it in range(32):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            cur_merged_in_w: dict[int, Any] = {}
            changed = False

            for bb in self.blocks:
                self._cur_block_start_rva = bb.start_rva
                in_keys: list[tuple[int, int]] = []
                if bb.start_rva == self.rva:
                    in_keys.append((-1, self.rva))
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_keys.append((p, bb.start_rva))
                if not in_keys:
                    raise LiftError("unreachable_block_in_rpo")

                in_list = [edge_states[k] for k in in_keys]
                in_dyn_list = [edge_dyn[k] for k in in_keys]
                merged_dyn = any(d[0] for d in in_dyn_list)
                if merged_dyn:
                    norm_in = [_clone_flow_state(s) for s in in_list]
                    sp_ref = norm_in[0].sp_off
                    for ns in norm_in:
                        ns.sp_off = sp_ref
                    merged = _merge_flow_states(norm_in)
                    dyn_only = [d for d in in_dyn_list if d[0]]
                    if all(d[1] == dyn_only[0][1] for d in dyn_only):
                        m_ddelta = dyn_only[0][1]
                        c_slots = set(dyn_only[0][2].keys())
                        for d_item in dyn_only[1:]:
                            c_slots &= set(d_item[2].keys())
                        m_dslots = {sk: dyn_only[0][2][sk] for sk in c_slots if all(d_item[2][sk] == dyn_only[0][2][sk] for d_item in dyn_only[1:])}
                    else:
                        m_ddelta = 0
                        m_dslots = {}
                else:
                    try:
                        merged = _merge_flow_states(in_list)
                        m_ddelta = 0
                        m_dslots = {}
                    except LiftError as exc:
                        if str(exc) != "mismatched_sp_off":
                            raise
                        if self._has_dynamic_alloca:
                            merged_dyn = True
                            norm_in = [_clone_flow_state(s) for s in in_list]
                            sp_ref = norm_in[0].sp_off
                            for ns in norm_in:
                                ns.sp_off = sp_ref
                            merged = _merge_flow_states(norm_in)
                            m_ddelta = 0
                            m_dslots = {}
                        elif self._has_rbp_fp and not self._force_dynamic_sp:
                            raise _RetryForceDynamicSp() from exc
                        else:
                            raise LiftError("cfg_sp_drift") from exc

                merged_gw = _merge_w_dicts([edge_gpr_w[k] for k in in_keys])
                merged_sw = _merge_w_dicts([edge_stk_w[k] for k in in_keys])
                merged_slo = _merge_slo_dicts([edge_stk_lo[k] for k in in_keys])
                merged_xw = _merge_xmm_w_dicts([edge_xmm_w[k] for k in in_keys])
                in_rl_list = [edge_rl[k] for k in in_keys]
                merged_rax_unr = any(r[0] for r in in_rl_list)
                merged_xmm0_unr = any(r[1] for r in in_rl_list)
                merged_xunr = {x for r in in_rl_list for x in r[2]}
                merged_rax_unused = all(r[3] for r in in_rl_list)
                merged_cd = _merge_clobber_id_v16([r[4] for r in in_rl_list], allow_keep=merged_xmm0_unr)
                merged_ci = _merge_clobber_id_v16([r[5] for r in in_rl_list], allow_keep=merged_xmm0_unr)
                _live_xw0 = [r[6] for r in in_rl_list if r[1] and r[6] > 0]
                if not _live_xw0:
                    merged_xmm0_ret_w = 0
                elif 3 in _live_xw0 or len(set(_live_xw0)) > 1:
                    merged_xmm0_ret_w = 3
                else:
                    merged_xmm0_ret_w = _live_xw0[0]
                merged_cs_def_w = {
                    r_cs: min(r_in[7].get(r_cs, 0) for r_in in in_rl_list)
                    for r_cs in CALLEE_SAVED_GPRS
                }
                merged_uninit_upper_xmms = {x for r_in in in_rl_list for x in r_in[8]}
                valid_sam_regs = merged.tainted_regs | set(merged.stk_alias.keys())
                merged_sam: dict[str, int] = {}
                for r_sam in valid_sam_regs:
                    if r_sam == "rsp":
                        continue
                    offs_in: list[int] = []
                    ok_sam = True
                    saw_tainted_in = False
                    for k_in in in_keys:
                        es_in = edge_states[k_in]
                        if r_sam in es_in.stk_alias or r_sam in es_in.tainted_regs:
                            saw_tainted_in = True
                            o_in = es_in.stk_alias.get(r_sam, edge_stk_alias_max[k_in].get(r_sam))
                            if o_in is None or o_in >= 0:
                                ok_sam = False
                                break
                            offs_in.append(o_in)
                    if ok_sam and saw_tainted_in and offs_in:
                        merged_sam[r_sam] = max(offs_in)
                for r_al, o_al in merged.stk_alias.items():
                    if r_al != "rsp" and o_al < 0:
                        merged_sam[r_al] = o_al
                for r_sm in list(merged_sam.keys()):
                    hk = (bb.start_rva, r_sm)
                    if hk in sam_widened:
                        merged_sam.pop(r_sm, None)
                    elif hk in sam_hist and sam_hist[hk] != merged_sam[r_sm]:
                        sam_widened.add(hk)
                        merged_sam.pop(r_sm, None)
                    else:
                        sam_hist[hk] = merged_sam[r_sm]

                sig_cur = (
                    merged.sp_off,
                    merged_dyn,
                    m_ddelta,
                    tuple(sorted(m_dslots.items())),
                    tuple(sorted(merged.stk_alias.items())),
                    tuple(sorted(merged.arg_alias.items())),
                    tuple(sorted(merged.tainted_regs)),
                    tuple(sorted(merged.tainted_stk)),
                    tuple(sorted(merged.defined_gprs)),
                    tuple(sorted(merged.defined_xmms)),
                    tuple(sorted(merged.defined_stk)),
                    merged.flags_def,
                    tuple(sorted(merged.clobbered_gprs)),
                    tuple(sorted(merged.clobbered_xmms)),
                    tuple(sorted(merged_gw.items())),
                    tuple(sorted(merged_sw.items())),
                    tuple(sorted(merged_slo.items())),
                    tuple(sorted(merged_xw.items())),
                    merged_rax_unr,
                    merged_xmm0_unr,
                    tuple(sorted(merged_xunr)),
                    merged_rax_unused,
                    merged_cd,
                    merged_ci,
                    merged_xmm0_ret_w,
                    tuple(sorted(merged_cs_def_w.items())),
                    tuple(sorted(merged_sam.items())),
                    tuple(sorted(merged_uninit_upper_xmms)),
                )
                cur_merged_sig[bb.start_rva] = sig_cur
                cur_merged_in[bb.start_rva] = merged
                cur_merged_in_w[bb.start_rva] = (
                    merged_gw,
                    merged_sw,
                    merged_slo,
                    merged_xw,
                    merged_rax_unr,
                    merged_xmm0_unr,
                    merged_xunr,
                    merged_rax_unused,
                    merged_cd,
                    merged_ci,
                    merged_xmm0_ret_w,
                    merged_cs_def_w,
                    merged_dyn,
                    m_ddelta,
                    m_dslots,
                    merged_sam,
                    merged_uninit_upper_xmms,
                )
                if prev_merged_sig.get(bb.start_rva) != sig_cur:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                self._cur_gpr_w = dict(merged_gw)
                self._cur_stk_w = dict(merged_sw)
                self._cur_stk_lo = dict(merged_slo)
                self._cur_xmm_w = dict(merged_xw)
                self._cur_rax_unread = merged_rax_unr
                self._cur_xmm0_unread = merged_xmm0_unr
                self._cur_xmm_unread = set(merged_xunr)
                self._cur_rax_from_unused_call = merged_rax_unused
                self._blk_const_rax = None
                self._blk_clobbered_arg_gprs = set()
                self._blk_gpr_copy = {}
                self._uninit_upper_xmms = set(merged_uninit_upper_xmms)
                self._last_call_clobber_xmm0 = merged_cd
                self._last_icall_clobber_xmm0 = merged_ci
                self._cur_xmm0_ret_w = merged_xmm0_ret_w
                self._cur_cs_def_w = dict(merged_cs_def_w)
                self._cur_sp_dynamic = merged_dyn
                self._cur_dyn_delta = m_ddelta
                self._cur_dyn_slots = dict(m_dslots)
                self._cur_stk_alias_max = dict(merged_sam)
                for ins in bb.insns:
                    _ = self._translate_insn(ins)

                if bb.succs:
                    new_rl = (
                        bool(self._cur_rax_unread),
                        bool(self._cur_xmm0_unread),
                        tuple(sorted(self._cur_xmm_unread)),
                        bool(self._cur_rax_from_unused_call),
                        self._last_call_clobber_xmm0,
                        self._last_icall_clobber_xmm0,
                        int(self._cur_xmm0_ret_w),
                        dict(self._cur_cs_def_w),
                        frozenset(self._uninit_upper_xmms),
                    )
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        new_es = _clone_flow_state(self._cur_st)
                        if (
                            old_es is None
                            or edge_dyn.get((bb.start_rva, srva)) != (self._cur_sp_dynamic, self._cur_dyn_delta, self._cur_dyn_slots)
                            or edge_gpr_w.get((bb.start_rva, srva)) != self._cur_gpr_w
                            or edge_stk_w.get((bb.start_rva, srva)) != self._cur_stk_w
                            or edge_stk_lo.get((bb.start_rva, srva)) != self._cur_stk_lo
                            or edge_xmm_w.get((bb.start_rva, srva)) != self._cur_xmm_w
                            or edge_rl.get((bb.start_rva, srva)) != new_rl
                            or edge_stk_alias_max.get((bb.start_rva, srva)) != self._cur_stk_alias_max
                        ):
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                        edge_gpr_w[(bb.start_rva, srva)] = dict(self._cur_gpr_w)
                        edge_stk_w[(bb.start_rva, srva)] = dict(self._cur_stk_w)
                        edge_stk_lo[(bb.start_rva, srva)] = dict(self._cur_stk_lo)
                        edge_xmm_w[(bb.start_rva, srva)] = dict(self._cur_xmm_w)
                        edge_rl[(bb.start_rva, srva)] = new_rl
                        edge_dyn[(bb.start_rva, srva)] = (
                            self._cur_sp_dynamic,
                            self._cur_dyn_delta,
                            dict(self._cur_dyn_slots),
                        )
                        edge_stk_alias_max[(bb.start_rva, srva)] = dict(self._cur_stk_alias_max)
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_sp_dynamic or self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            final_merged_in_w = cur_merged_in_w
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        for bb in sorted(self.blocks, key=lambda b: b.start_rva):
            self._cur_block_start_rva = bb.start_rva
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            (
                gw_bb,
                sw_bb,
                slo_bb,
                xw_bb,
                rax_unr_bb,
                xmm_unr_bb,
                xunr_bb,
                rax_unused_bb,
                cd_bb,
                ci_bb,
                x0retw_bb,
                cs_def_w_bb,
                dyn_bb,
                dd_bb,
                ds_bb,
                sam_bb,
                uux_bb,
            ) = final_merged_in_w[bb.start_rva]
            self._cur_gpr_w = dict(gw_bb)
            self._cur_stk_w = dict(sw_bb)
            self._cur_stk_lo = dict(slo_bb)
            self._cur_xmm_w = dict(xw_bb)
            self._cur_rax_unread = rax_unr_bb
            self._cur_xmm0_unread = xmm_unr_bb
            self._cur_xmm_unread = set(xunr_bb)
            self._cur_rax_from_unused_call = rax_unused_bb
            self._blk_const_rax = None
            self._blk_clobbered_arg_gprs = set()
            self._blk_gpr_copy = {}
            self._uninit_upper_xmms = set(uux_bb)
            self._last_call_clobber_xmm0 = cd_bb
            self._last_icall_clobber_xmm0 = ci_bb
            self._cur_xmm0_ret_w = x0retw_bb
            self._cur_cs_def_w = dict(cs_def_w_bb)
            self._cur_sp_dynamic = dyn_bb
            self._cur_dyn_delta = dd_bb
            self._cur_dyn_slots = dict(ds_bb)
            self._cur_stk_alias_max = dict(sam_bb)
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            self._block_stmts.append((bb.start_rva, stmts))
            if not bb.succs and bb.start_rva not in self.trap_exit_rvas:
                if self._cur_sp_dynamic or self._cur_st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_exit")

        self.deref_args = pass1_deref
        self.cmp_arg_imms = pass1_cmp_arg
        self.cmp_mem_imms = pass1_cmp_mem
        self.cmp_other_imms = pass1_cmp_other

        mixed_slots = set(self.entry_gpr_slots) & set(self.entry_xmm_slots)
        if mixed_slots:
            fd_cands = (mixed_slots & self._scalar_upper_xmms) - self._false_dep_zero_xmms
            if fd_cands:
                raise _RetryFalseDepXmm(fd_cands)
            if not (self._hard_entry_gpr_slots & set(self.entry_xmm_slots)) and not (mixed_slots <= self._known_entry_xmm):
                raise _RetryEntryXmm(set(self.entry_xmm_slots))
            # V31-U8: Dead-path correlated-branch uninit XMM discard (W40-MAN2 proven pattern)
            dead_xmm_cands = {
                s for s in mixed_slots
                if s in self._hard_entry_gpr_slots
                and s in self._any_written_xmms_all
                and s not in self._entry_block_xmm_reads
            }
            if dead_xmm_cands:
                self.entry_xmm_slots -= dead_xmm_cands
                for s in dead_xmm_cands:
                    self.entry_xmm_kinds.pop(s, None)
                mixed_slots = set(self.entry_gpr_slots) & set(self.entry_xmm_slots)
            if mixed_slots:
                raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    _ak_self, _, _ = inspect_callee_arity_v23_base(self.pe, self.rva, self.arity_cache)
                    _sk_self = _ak_self.get(xi)
                    resolved_entry_xmm[xi] = _sk_self if _sk_self in ("f32", "f64") else "f128"

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            if not self._non_tail_rax_ret:
                new_d = self._tail_direct_rax_callees - self.forced_xmm_callees
                new_i = self._tail_icall_rax_sites - self.forced_xmm_icalls
                if new_d or new_i:
                    self.forced_xmm_callees.update(new_d)
                    self.forced_xmm_icalls.update(new_i)
                    raise _RetryForceXmmCallee()

        if self._had_tainted_rax_ret and "rax" in self._ret_kinds_seen:
            if self._force_ret_mode is None:
                raise _RetryForceRetMode("void")
            raise LiftError("ret_stack_tainted")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        if max_slot >= 64:
            raise LiftError("stack_arg_deep")
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        if (
            "rax" in self._ret_kinds_seen
            and "xmm0" in self._ret_kinds_seen
            and not self._non_tail_rax_ret
            and self._known_self_sig is None
            and any((not crx) and is_t for _p, crx, is_t in self._self_calls)
        ):
            raise _RetrySelfSig(param_kinds, True)

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            if self._force_ret_mode is None:
                if not self._ret_unread_rax and not self._ret_unread_xmm0:
                    raise _RetryForceRetMode("void")
                if self._ret_unread_xmm0 and not self._ret_unread_rax:
                    self.forced_xmm_callees.update(self._tail_direct_rax_callees)
                    self.forced_xmm_icalls.update(self._tail_icall_rax_sites)
                    raise _RetryForceRetMode("xmm0")
                if self._ret_unread_rax and not self._ret_unread_xmm0:
                    raise _RetryForceRetMode("rax")
            raise LiftError("mixed_ret_rax_xmm0")
        if "xmm0" in self._ret_kinds_seen:
            nz_xw = self._ret_xmm_widths_seen - {0}
            if 3 not in self._ret_xmm_widths_seen and nz_xw == {1}:
                ret_kind = "f32"
            elif 3 not in self._ret_xmm_widths_seen and nz_xw == {2}:
                ret_kind = "f64"
            else:
                ret_kind = "xmm0_bits"
        elif self._ret_kinds_seen == {"none"} or (self._has_uninit_rax_ret and not self._has_non_tail_self_call):
            ret_kind = "void"
        elif self._ret_widths_seen:
            min_rw = min(self._ret_widths_seen)
            ret_kind = "u8" if min_rw == 1 else ("u16" if min_rw == 2 else "u64")
        else:
            ret_kind = "u64"
        if ret_kind in ("xmm0_bits", "f32", "f64"):
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        if self._self_calls:
            want_rx = ret_kind in ("xmm0_bits", "f32", "f64")
            if self._known_self_sig is None:
                need_retry = any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls)
                if need_retry:
                    raise _RetrySelfSig(param_kinds, want_rx)
            else:
                if any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls):
                    raise LiftError("self_rec_sig_mismatch")
            if ret_kind == "u64" and any(
                js.get("idx_canon") == "rax" or js.get("tgt_canon") == "rax"
                for js in self._jtbl_sites_by_jmp.values()
            ):
                if (not self._ret_unread_rax or self._has_uninit_rax_ret) and self._force_ret_mode is None:
                    raise _RetryForceRetMode("void")
                raise LiftError("self_recursive_jtbl_rax_ret")

        if self._has_indexed_stk and self._min_sp_off < 0:
            self._note_stk_access(self._min_sp_off, -self._min_sp_off)

        prologue_spills = self._compute_prologue_spill_offsets()
        all_saved_spills = sorted(set(prologue_spills) | {s for s in self._uninit_callee_spills if s < 0})

        min_saved_spill = min([s for s in ([self.min_spill_entry_rel] + list(prologue_spills)) if s < 0], default=0)

        def _eff_snap_hi_v20(max_off_v: int) -> int:
            above_all = [s for s in ([self.min_spill_entry_rel] + all_saved_spills) if max_off_v < s < 0]
            if above_all:
                return min(above_all)
            if self.min_spill_entry_rel < 0 and max_off_v < self.min_spill_entry_rel:
                return self.min_spill_entry_rel
            return self.min_spill_entry_rel if (self.min_spill_entry_rel < 0 and max_off_v == 0) else 0

        all_esc = list(self._escaped_calls) + [(self.rva, ai, e) for _si, ai, e in self._escaped_icalls]
        neg_esc_pre = [e for _cr, _ai, e in all_esc if e < 0]
        max_e_off_pre = max(neg_esc_pre) if neg_esc_pre else 0
        snap_frame_hi_pre = _eff_snap_hi_v20(max_e_off_pre) if neg_esc_pre else 0
        if neg_esc_pre and min_saved_spill < 0:
            snap_frame_hi_pre = min(snap_frame_hi_pre, min_saved_spill) if snap_frame_hi_pre < 0 else min_saved_spill
        neg_esc_pre_below = [e for e in neg_esc_pre if e < snap_frame_hi_pre]
        req_snap_pre = min(2048, max(1, snap_frame_hi_pre - max(neg_esc_pre_below))) if neg_esc_pre_below else 0
        for _cr, _ai, e_off in all_esc:
            if e_off < 0:
                hi_lim = min(0, max(e_off + req_snap_pre, min(e_off + 1536, snap_frame_hi_pre if snap_frame_hi_pre < 0 else 0)))
                if hi_lim > e_off:
                    self._note_stk_access(e_off, hi_lim - e_off)

        # --- Upgrade 2 & 6: 64-byte congruence (`frame_lo % 64 == 8`) + `ALLOCA_RESERVE` ---
        _needs_align128 = self._has_dynamic_alloca and any(
            ins_a.mnemonic == "and"
            and len(ins_a.operands) == 2
            and ins_a.operands[0].type == X86_OP_REG
            and ins_a.reg_name(ins_a.operands[0].reg) == "rsp"
            and ins_a.operands[1].type == X86_OP_IMM
            and ((int(ins_a.operands[1].imm) - (1 << 64)) if int(ins_a.operands[1].imm) >= (1 << 63) else int(ins_a.operands[1].imm)) == -128
            for bb_a in self.blocks
            for ins_a in bb_a.insns
        )
        _stk_align = 256 if self._has_align_256 else (128 if _needs_align128 else 64)
        if self._has_dynamic_alloca:
            static_min = self.min_stk_off if self.min_stk_off is not None else 0
            frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
            static_span = max(0, frame_hi - min(static_min, -128))
            _const_alloca_sum = 0
            for _bb_c in self.blocks:
                _l_rax = None
                for _ins_c in _bb_c.insns:
                    _mc, _oc = _ins_c.mnemonic, _ins_c.operands
                    if _mc in ("mov", "movabs") and len(_oc) == 2 and _oc[0].type == X86_OP_REG and _ins_c.reg_name(_oc[0].reg) in ("eax", "rax"):
                        _l_rax = (int(_oc[1].imm) & 0xFFFFFFFFFFFFFFFF) if _oc[1].type == X86_OP_IMM else None
                    elif _mc == "sub" and len(_oc) == 2 and _oc[0].type == X86_OP_REG and _ins_c.reg_name(_oc[0].reg) == "rsp" and _oc[1].type == X86_OP_REG and _ins_c.reg_name(_oc[1].reg) == "rax" and _l_rax is not None and 0 < _l_rax <= 0x40000:
                        _const_alloca_sum += _l_rax
                        _l_rax = None
            _req_res = max(_ALLOCA_RESERVE_BYTES, _const_alloca_sum + 65536) if _const_alloca_sum > 0 else _ALLOCA_RESERVE_BYTES
            reserve = min(_req_res, max(16384, _V20_MAX_ALLOCA_FRAME - static_span - _stk_align))
            target_lo = min(static_min, -128) - reserve
            frame_lo = (((target_lo - 8) // _stk_align) * _stk_align) + 8
        elif self.min_stk_off is not None:
            frame_lo = (((self.min_stk_off - 8) // 64) * 64) + 8
            frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        else:
            frame_lo = 0
            frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0

        frame_bytes = max(0, frame_hi - frame_lo)
        if frame_bytes > 524288:
            raise LiftError("frame_too_large")

        stack_reloc: tuple[int, int] | None = None
        reloc_mem = False
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        snap_frame_hi = 0
        if (self._escaped_globals - self._non_tainted_global_writes) or (self._escaped_mem_disps - self._non_tainted_mem_disps):
            self._has_escaped_stack = True
            reloc_mem = True
        if any(0 < e < 0x28 for _cr, _ai, e in all_esc):
            raise LiftError("escaped_caller_stack_arg_ptr")
        all_esc = [x for x in all_esc if x[2] < 0]
        if (all_esc or self._has_escaped_stack) and self._has_pos_stk_lea:
            raise LiftError("escaped_caller_stack_arg_ptr")
        if not all_esc and self._has_escaped_stack:
            snap_frame_hi = self.min_spill_entry_rel if self.min_spill_entry_rel < 0 else (min(prologue_spills) if prologue_spills else 0)
            orig_local_hi_delta = 8 - snap_frame_hi
            span_hi = self.min_stk_off if self.min_stk_off is not None else frame_lo
            max_snap_bytes = min(2048, max(256, snap_frame_hi - span_hi))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
        if all_esc:
            if any(e >= 0 for _cr, _ai, e in all_esc):
                raise LiftError("escaped_caller_stack_arg_ptr")
            min_e_off = min(e for _cr, _ai, e in all_esc)
            if self._has_dynamic_alloca:
                min_e_off = min(min_e_off, frame_lo + 64)
            max_e_off = max(e for _cr, _ai, e in all_esc)
            if min_e_off < -524288:
                raise LiftError("stack_escape_frame_too_large")
            neg_esc_snap = [e for _cr, _ai, e in all_esc if e < 0]
            max_e_off_snap = max(neg_esc_snap) if neg_esc_snap else max_e_off
            snap_frame_hi = _eff_snap_hi_v20(max_e_off_snap)
            above_saved = [s for s in ([self.min_spill_entry_rel] + all_saved_spills) if max_e_off_snap < s < 0]
            if above_saved:
                snap_frame_hi = min(snap_frame_hi, min(above_saved)) if snap_frame_hi < 0 else min(above_saved)
            if max_e_off_snap < min_saved_spill < 0:
                snap_frame_hi = min(snap_frame_hi, min_saved_spill) if snap_frame_hi < 0 else min_saved_spill
            orig_local_hi_delta = 8 - snap_frame_hi
            neg_esc_below = [e for e in neg_esc_snap if e < snap_frame_hi]
            max_snap_bytes = (
                min(2048, max(1, snap_frame_hi - max(neg_esc_below)))
                if neg_esc_below
                else (min(2048, max(16, snap_frame_hi - min_e_off)) if neg_esc_snap else 256)
            )
            if max_snap_bytes < 8:
                max_snap_bytes = 8
            elif max_snap_bytes > 8:
                max_snap_bytes = (max_snap_bytes // 8) * 8
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                if cr == self.rva or e_off >= 0:
                    continue
                above_safe = [s for s in ([snap_frame_hi, min_saved_spill] + all_saved_spills) if e_off < s < 0]
                safe_hi = min(above_safe) if above_safe else snap_frame_hi
                wlen = min(1536, max(1, safe_hi - e_off))
                if (cr, ai, e_off) not in self._escaped_calls_exact_keys:
                    wlen = min(wlen, max_snap_bytes)
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        iat_map = _get_pe_iat_map(self.pe)
        for site in self._icall_sites:
            h = site["hint"]
            if h["kind"] == "reg":
                origin = h.get("origin")
                if isinstance(origin, str) and origin.startswith("rip:"):
                    gr = int(origin.split(":", 1)[1], 16)
                    if gr in iat_map or (0 <= gr < 0x10000000):
                        h["slot"] = self._alloc_icall_global_slot(gr)
                elif isinstance(origin, str):
                    m_mem = re.match(r"^mem:[a-z0-9]+\+0x([0-9a-f]+)$", origin)
                    if m_mem:
                        disp = int(m_mem.group(1), 16)
                        if 0 <= disp < 4096 and (disp & 7) == 0:
                            h["slot"] = _vtable_slot_for_disp(disp)
                            h["extra_slots"] = [ICALL_FNPTR_SLOT_BASE]
                if "slot" not in h:
                    h["slot"] = (
                        (ICALL_FNPTR_SLOT_BASE + (int(h["entry_arg"]) % 8))
                        if "entry_arg" in h
                        else ICALL_FNPTR_SLOT_BASE
                    )
            elif "slot" not in h:
                h["slot"] = ICALL_FNPTR_SLOT_BASE

        icall_out_masks: dict[int, tuple[int, int]] = {}
        snap_hi_ic = snap_frame_hi if all_esc else _eff_snap_hi_v20(0)
        max_snap_ic = max_snap_bytes if all_esc else 256
        slot_esc_args: set[tuple[int, int]] = set()
        for site_i, ai, e_off in self._escaped_icalls:
            if e_off >= 0:
                continue
            h_site = self._icall_sites[site_i]["hint"]
            above_safe_ic = [s for s in ([snap_hi_ic, min_saved_spill] + all_saved_spills) if e_off < s < 0]
            safe_hi_ic = min(above_safe_ic) if above_safe_ic else snap_hi_ic
            wlen = min(1536, max(1, safe_hi_ic - e_off))
            if (site_i, ai, e_off) not in self._escaped_icalls_exact_keys:
                wlen = min(wlen, max_snap_ic)
            for slot in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                prev_m, prev_l = icall_out_masks.get(slot, (0, wlen))
                icall_out_masks[slot] = (prev_m | (1 << ai), min(prev_l, wlen))
                slot_esc_args.add((slot, int(ai)))

        # L6: Pre-register all RIP-relative 8-byte IAT loads/calls/jmps across blocks
        pre_iat_slots: set[int] = set()
        for bb_iat in self.blocks:
            for ins_iat in bb_iat.insns:
                if ins_iat.mnemonic not in ("mov", "call", "jmp"):
                    continue
                for op_iat in ins_iat.operands:
                    if (
                        op_iat.type == X86_OP_MEM
                        and op_iat.mem.base == X86_REG_RIP
                        and op_iat.mem.index == 0
                        and op_iat.size == 8
                    ):
                        gr_iat = (ins_iat.address - get_image_base()) + ins_iat.size + int(op_iat.mem.disp)
                        if gr_iat in iat_map:
                            try:
                                sl_iat = self._alloc_icall_global_slot(gr_iat)
                                self._icall_globals.add(gr_iat)
                                pre_iat_slots.add(sl_iat)
                            except LiftError:
                                pass

        slot_iw: dict[int, dict[int, list[int]]] = {}
        slot_xw: dict[int, dict[int, list[int]]] = {}
        slot_site_cnt: dict[int, int] = {}
        all_ic_slots: set[int] = set(pre_iat_slots)
        for site in self._icall_sites:
            h_site = site["hint"]
            site_iw = site.get("int_w", {})
            site_xw = site.get("xmm_w", {})
            for sl in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                all_ic_slots.add(sl)
                slot_site_cnt[sl] = slot_site_cnt.get(sl, 0) + 1
                iw_map = slot_iw.setdefault(sl, {})
                for s_idx, w_val in site_iw.items():
                    iw_map.setdefault(int(s_idx), []).append(int(w_val))
                xw_map = slot_xw.setdefault(sl, {})
                for s_idx, w_val in site_xw.items():
                    xw_map.setdefault(int(s_idx), []).append(int(w_val))

        slot_arities: dict[int, tuple[int, int]] = {}
        for sl in sorted(all_ic_slots):
            scnt = slot_site_cnt.get(sl, 1)
            ni_final = 0xCB000000
            for s_idx, vals in slot_iw.get(sl, {}).items():
                if len(vals) == scnt:
                    wcode = min(vals)
                    if (sl, s_idx) in slot_esc_args and wcode < 4:
                        continue
                    ni_final |= wcode << (s_idx * 3)
            nx_final = 0xCAFE0000
            for s_idx, vals in slot_xw.get(sl, {}).items():
                if len(vals) == scnt:
                    nz_v = [v for v in vals if v > 0]
                    if len(nz_v) == scnt:
                        nx_final |= min(nz_v) << (s_idx * 2)
            slot_arities[sl] = (ni_final, nx_final)

        # L4: Register PE-code LEA callback targets (>= 5B or CC/90 padded so PatchTextJump is safe) when _icall_sites non-empty
        def _can_patch_text_rva_l4(rva_c: int) -> bool:
            sz_c = self.pe.fn_sizes.get(rva_c, 0)
            if sz_c >= 5:
                return True
            if sz_c <= 0:
                return False
            try:
                tl = self.pe.read_bytes(rva_c + sz_c, 5 - sz_c)
                return len(tl) == (5 - sz_c) and all(b in (0xCC, 0x90) for b in tl)
            except Exception:
                return False

        if self._icall_sites:
            lea_added = 0
            for bb_l4 in self.blocks:
                for ins_l4 in bb_l4.insns:
                    if ins_l4.mnemonic == "lea" and len(ins_l4.operands) == 2:
                        op1_l4 = ins_l4.operands[1]
                        if op1_l4.type == X86_OP_MEM and op1_l4.mem.base == X86_REG_RIP and op1_l4.mem.index == 0:
                            gr_l4 = (ins_l4.address - get_image_base()) + ins_l4.size + int(op1_l4.mem.disp)
                            if (
                                gr_l4 != self.rva
                                and _can_patch_text_rva_l4(gr_l4)
                                and gr_l4 not in self.ext_callees
                                and (len(self.ext_callees) + len(all_ic_slots)) < 230
                                and lea_added < 24
                            ):
                                _sk4, r_int4, r_xmm4 = inspect_callee_arity_v23(self.pe, gr_l4, self.arity_cache)
                                pks4 = tuple("u64" for _ in range(min(4, max(r_int4, default=-1) + 1))) if r_int4 else ()
                                self.ext_callees[gr_l4] = (pks4, bool(0 in r_xmm4 and not r_int4))
                                if gr_l4 not in self.ext_arg_masks:
                                    ni4 = 0xCB000000
                                    for ai4 in sorted(r_int4):
                                        if 0 <= ai4 < 8:
                                            ni4 |= 4 << (ai4 * 3)
                                    nx4 = 0xCAFE0000
                                    for xi4 in sorted(r_xmm4):
                                        if 0 <= xi4 < 4:
                                            nx4 |= 1 << (xi4 * 2)
                                    self.ext_arg_masks[gr_l4] = (ni4, nx4)
                                lea_added += 1

        self._icall_meta = {
            "slot_arities": {str(sl): [int(v[0]), int(v[1])] for sl, v in sorted(slot_arities.items())},
            "icall_out_masks": {str(sl): [int(m), int(w)] for sl, (m, w) in sorted(icall_out_masks.items())},
            "icall_globals": sorted(self._icall_globals),
            "icall_global_slots": [[int(gr), int(sl)] for gr, sl in sorted(self._icall_global_slots.items())],
            "icall_fnptr_args": sorted(self._icall_fnptr_args),
            "has_reg_call": bool(self._icall_has_reg_call),
            "has_icall": bool(self._icall_sites),
            "site_count": len(self._icall_sites),
        }

        df = DagLiftedFunc(
            rva=self.rva,
            size=self._canonical_sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(set(self.used_xmms) | set(self.used_ymms)),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        setattr(df, "_v8_uninit_stk_relax", bool(self._used_uninit_stk_relax))
        setattr(df, "_v15_has_dynamic_alloca", bool(self._has_dynamic_alloca))
        setattr(df, "_v30_align128", bool(_needs_align128))
        setattr(df, "_v31_align_256", bool(self._has_align_256))
        setattr(
            df,
            "_v20_pad_stk_guard",
            256 if ((self._has_escaped_stack or bool(all_esc)) and 0 < frame_bytes <= 524032) else 0,
        )
        setattr(df, "_v20_aligned_simd_deref", bool(self._aligned_simd_deref))
        setattr(df, "_v27_reloc_mem", bool(reloc_mem))
        return df, self.loop_scc_groups

def _merge_clobber_id_v16(cands: list[int | None], allow_keep: bool) -> int | None:
    if not allow_keep:
        return None
    non_none = [c for c in cands if c is not None]
    if non_none and all(c == non_none[0] for c in non_none):
        return non_none[0]
    return None


def lift_v23_func(
    pe: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
    all_func_rvas: set[int],
    db_jts: dict[int, int] | None = None,
    *,
    mode: str = "auto",
    allow_jtbl: bool = True,
    max_jcc: int = 8192,
    max_backedges: int = 512,
    raw_fp_intrinsics: bool = True,
) -> tuple[
    DagLiftedFunc,
    list[list[int]],
    list[int],
    bool,
    dict[str, Any],
    list[list[int]],
    dict[str, Any],
    dict[str, Any],
]:
    """Lift a PE function using V14 translator and V14 CFG builder/pruning."""
    pe_px = _CfgPeProxy(pe) if not isinstance(pe, _CfgPeProxy) else pe
    sz = pe_px.fn_sizes[rva]
    eff_sz = sz
    allow_icall = mode in ("auto", "icall")
    try:
        blocks, loop_scc_groups, trap_exit_rvas, trap_edges, has_parity_jcc, jtbl_sites, jtbl_meta = build_v20_cfg(
            pe_px, rva, eff_sz, all_func_rvas, db_jts=db_jts,
            allow_icall=allow_icall,
            allow_self_recursion=True,
            allow_jtbl=allow_jtbl,
            max_jcc=max_jcc,
            max_backedges=max_backedges,
        )
    except LiftError as _e_cfg:
        _next_rva = _v31_next_func_rva(all_func_rvas, rva)
        if (
            str(_e_cfg) in ("jcc_oob", "jump_table", "bad_tail_target", "jcc_fallthrough_oob", "falls_off_end", "bad_block_target")
            and _next_rva is not None
            and (rva + sz) < _next_rva <= (rva + sz + 4096)
        ):
            eff_sz = _next_rva - rva
            blocks, loop_scc_groups, trap_exit_rvas, trap_edges, has_parity_jcc, jtbl_sites, jtbl_meta = build_v20_cfg(
                pe_px, rva, eff_sz, all_func_rvas, db_jts=db_jts,
                allow_icall=allow_icall,
                allow_self_recursion=True,
                allow_jtbl=allow_jtbl,
                max_jcc=max_jcc,
                max_backedges=max_backedges,
            )
        else:
            raise
    forced_xmm: set[int] = set()
    forced_icalls: set[int] = set()
    known_self: tuple[list[str], bool] | None = None
    known_entry_xmm: set[int] = set()
    false_dep_zero_xmms: set[int] = set()
    force_dynamic_sp = False
    force_ret_mode: str | None = None
    for _attempt in range(14):
        tr = _V23Translator(
            pe_px, rva, eff_sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas,
            forced_xmm_callees=forced_xmm,
            forced_xmm_icalls=forced_icalls,
            known_self_sig=known_self,
            known_entry_xmm=known_entry_xmm,
            jtbl_sites_by_jmp=jtbl_sites,
            raw_fp_intrinsics=raw_fp_intrinsics,
            false_dep_zero_xmms=false_dep_zero_xmms,
            force_dynamic_sp=force_dynamic_sp,
            canonical_sz=sz,
            force_ret_mode=force_ret_mode,
        )
        try:
            df, lgs = tr.translate_v23_func()
            if df.stack_reloc:
                self_call_pat = f"w64_sub_{rva:08x}("
                if any(self_call_pat in st for _brva, stmts in (df.block_stmts or ()) for st in stmts):
                    has_tail_s = any(is_t for _, _, is_t in tr._self_calls)
                    has_dyn_s = bool(getattr(df, "_v15_has_dynamic_alloca", False))
                    pad_g_s = int(getattr(df, "_v20_pad_stk_guard", 0))
                    base_fb_s = df.frame_bytes + pad_g_s
                    max_stride_s = max(tr._self_call_sp_offs.values()) if tr._self_call_sp_offs else 0
                    if (not has_dyn_s) and tr._self_call_sp_offs and 0 < max_stride_s <= 65536 and (base_fb_s + max_stride_s) <= 131072:
                        max_depth_s = min(32, max(4, (131072 - base_fb_s) // max_stride_s))
                        reserve_s = ((max_depth_s * max_stride_s + 63) // 64) * 64
                        setattr(df, "_v23_rec_arena", (max_depth_s, reserve_s, dict(tr._self_call_sp_offs)))
                    elif (not has_tail_s) and base_fb_s <= 262144:
                        setattr(df, "_v30_dyn_rec_arena", True)
                    else:
                        raise LiftError("self_recursive_stack_reloc")
            if mode == "icall" and not tr._icall_sites:
                raise LiftError("no_icall_reached")
            written_globs = [[int(gr), int(gw)] for gr, gw in sorted(tr.written_globals.items())][:16]
            jcc_rva_to_idx: dict[int, int] = {}
            br_i = 0
            for bb in sorted(blocks, key=lambda b: b.start_rva):
                for bi_ins in bb.insns:
                    if bi_ins.mnemonic in JCC_MAP:
                        jcc_rva_to_idx[bi_ins.address - get_image_base()] = br_i
                        br_i += 1
            seeds = extract_v6_seeds(pe_px, rva, eff_sz, df, blocks, lgs, jcc_rva_to_idx=jcc_rva_to_idx)
            pe_sorted_g = sorted(blocks, key=lambda b: b.start_rva)
            bb_idx_g = {bb.start_rva: bi for bi, bb in enumerate(pe_sorted_g)}
            bb_succs_g = [[bb_idx_g[s] for s in bb.succs if s in bb_idx_g] for bb in pe_sorted_g]
            edge_to_bb_g: list[list[int]] = []
            br_to_bb_g: list[int] = []
            for bi, bb in enumerate(pe_sorted_g):
                if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
                    br_to_bb_g.append(bi)
                    t_idx = bb_idx_g.get(bb.succs[0], -1) if len(bb.succs) >= 1 else -1
                    f_idx = bb_idx_g.get(bb.succs[1], -1) if len(bb.succs) >= 2 else -1
                    edge_to_bb_g.append([f_idx, t_idx])
            ic_meta = dict(tr._icall_meta)
            setattr(df, "_v9_jcc_rva_to_idx", jcc_rva_to_idx)
            setattr(df, "_v9_jtbl_meta", jtbl_meta)
            setattr(df, "_v20_cfg_graph", {
                "bb_succs": bb_succs_g,
                "edge_to_bb": edge_to_bb_g,
                "br_to_bb": br_to_bb_g,
            })
            return df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta, jtbl_meta
        except _RetryForceXmmCallee:
            forced_xmm |= tr.forced_xmm_callees
            forced_icalls |= tr.forced_xmm_icalls
        except _RetrySelfSig as rsig:
            known_self = (rsig.param_kinds, rsig.ret_is_xmm)
        except _RetryEntryXmm as rxmm:
            known_entry_xmm |= rxmm.xmm_slots
        except _RetryFalseDepXmm as rfd:
            false_dep_zero_xmms |= rfd.xmm_slots
        except _RetryForceDynamicSp:
            force_dynamic_sp = True
        except _RetryForceRetMode as rrm:
            force_ret_mode = rrm.mode
            forced_xmm |= tr.forced_xmm_callees
            forced_icalls |= tr.forced_xmm_icalls
    raise LiftError("callee_ret_kind_conflict")


def _extract_v23_mutants(
    src_txt: str,
    rec: dict[str, Any],
    *,
    max_mutants: int = 2,
    pe: PeContext | None = None,
    arity_cache: dict[Any, Any] | None = None,
) -> list[tuple[str, str]]:
    """Extract non-equivalent mutants with V9/V11 parity plus `r_rsp` & `inspect_callee_arity_v20` filters."""

    sym = str(rec["symbol"])
    m_rec = re.search(
        rf'static [^\n]*\b{re.escape(sym)}_rec\([^\n]+\)\s*noexcept\s*\{{.*?\n\}}',
        src_txt,
        flags=re.DOTALL,
    )
    m_fn = m_rec or re.search(
        rf'extern "C" [^\n]*\b{re.escape(sym)}\([^\n]+\)\s*noexcept\s*\{{.*?\n\}}',
        src_txt,
        flags=re.DOTALL,
    )
    if m_fn is not None:
        fn_s, fn_e = m_fn.start(), m_fn.end()
        fn_only = src_txt[fn_s:fn_e]
        if m_rec is not None:
            fn_tmp = 'extern "C" ' + fn_only[len("static "):]
            rec_tmp = {**rec, "symbol": f"{sym}_rec"}
            raw_muts = _extract_v9_mutants(fn_tmp, rec_tmp, max_mutants=max_mutants + 4)
            muts = [
                (
                    mn,
                    src_txt[:fn_s] + ("static " + mbody[len('extern "C" '):] if mbody.startswith('extern "C" ') else mbody) + src_txt[fn_e:],
                )
                for mn, mbody in raw_muts
            ]
        else:
            muts = [
                (mn, src_txt[:fn_s] + mbody + src_txt[fn_e:])
                for mn, mbody in _extract_v9_mutants(fn_only, rec, max_mutants=max_mutants + 4)
            ]
    else:
        muts = _extract_v9_mutants(src_txt, rec, max_mutants=max_mutants + 4)
    src_lines: list[str] | None = None
    filtered: list[tuple[str, str]] = []
    for m_name, m_txt in muts:
        if src_lines is None:
            src_lines = src_txt.splitlines()
        m_lines = m_txt.splitlines()
        if len(src_lines) == len(m_lines):
            diffs = [li for li, (a, b) in enumerate(zip(src_lines, m_lines)) if a != b]
            if len(diffs) == 1:
                li = diffs[0]
                sl = src_lines[li]
                ml = m_lines[li]
                if "r_rsp" in sl or "_v23_depth" in sl or "_v23_stk_base" in sl:
                    continue
                if ("plus_to_minus" in m_name or "minus_to_plus" in m_name) and "read_mem<" in sl and "lock_cmpxchg_flags" not in sl and "v23_cmpxchg16b_flags" not in sl:
                    skip_cas = False
                    for nxt in src_lines[li + 1 : li + 7]:
                        if "write_mem<" in nxt or re.search(r"\breturn\b", nxt):
                            break
                        if "x64match::phase5_dag::lock_cmpxchg_flags<" in nxt or "v23_cmpxchg16b_flags(" in nxt:
                            skip_cas = True
                            break
                    if skip_cas:
                        continue
                if m_name == "call_arg_flip" and pe is not None:
                    m_ext = re.search(r"w64_ext_([0-9a-f]+)\(\(", ml) or re.search(r"w64_ext_([0-9a-f]+)\(", sl)
                    if m_ext:
                        callee_rva = int(m_ext.group(1), 16)
                        try:
                            if callee_rva in pe.fn_sizes:
                                ac = arity_cache if arity_cache is not None else {}
                                _, read_int_slots, read_xmm_slots = inspect_callee_arity_v23(pe, callee_rva, ac)
                                if 0 not in read_int_slots and 0 not in read_xmm_slots:
                                    continue
                        except Exception:
                            pass
        filtered.append((m_name, m_txt))
        if len(filtered) >= max_mutants:
            break
    # V25 Fix D: When cov_jcc_hits metadata exists for larger functions, prioritize live-executed JCC branch flips.
    cov_hits = rec.get("cov_jcc_hits")
    if cov_hits and m_fn is not None and len(fn_only) > 2500:
        cov_set = set(int(x) for x in cov_hits)
        jcc_lines = []
        flip_map = {
            "cc_e": "cc_ne", "cc_ne": "cc_e",
            "cc_z": "cc_nz", "cc_nz": "cc_z",
            "cc_l": "cc_ge", "cc_ge": "cc_l",
            "cc_le": "cc_g", "cc_g": "cc_le",
            "cc_b": "cc_ae", "cc_ae": "cc_b",
            "cc_be": "cc_a", "cc_a": "cc_be",
            "cc_s": "cc_ns", "cc_ns": "cc_s",
            "cc_p": "cc_np", "cc_np": "cc_p",
        }
        fn_lines_arr = fn_only.splitlines()
        br_idx = 0
        for li_f, ln_f in enumerate(fn_lines_arr):
            m_if = _CFG_COV_IF_RE.match(ln_f) or _V10_JCC_TAIL_IF_RE.match(ln_f)
            if m_if:
                m_cc = re.search(r"x64match::phase5_dag::(cc_[a-z]+)\(fl\)", ln_f)
                if m_cc and m_cc.group(1) in flip_map:
                    th = (br_idx * 2) in cov_set
                    fh = (br_idx * 2 + 1) in cov_set
                    if th or fh:
                        jcc_lines.append((2 if (th and fh) else 1, br_idx, li_f, ln_f))
                br_idx += 1
        two_way = [x for x in jcc_lines if x[0] == 2]
        pool_j = two_way if len(two_way) >= max_mutants else jcc_lines
        if pool_j:
            live_muts = []
            step_j = max(1, len(pool_j) // max(1, max_mutants))
            for _prio, bi_j, li_f, ln_f in pool_j[::step_j][:max_mutants]:
                m_cc = re.search(r"x64match::phase5_dag::(cc_[a-z]+)\(fl\)", ln_f)
                cc = m_cc.group(1)
                new_ln = ln_f.replace(f"::{cc}(fl)", f"::{flip_map[cc]}(fl)", 1)
                new_fn_lines = list(fn_lines_arr)
                new_fn_lines[li_f] = new_ln
                live_muts.append((f"v25_cov_jcc_{bi_j}", src_txt[:fn_s] + "\n".join(new_fn_lines) + src_txt[fn_e:]))
            if len(live_muts) < max_mutants:
                for mn_f, mt_f in filtered:
                    if len(live_muts) >= max_mutants:
                        break
                    live_muts.append((mn_f, mt_f))
            return live_muts
    return filtered


def _harden_specs_with_mutants_v23(
    df: DagLiftedFunc,
    fm: dict[str, Any],
    specs: list[dict[str, Any]],
    pe: PeContext,
    arity_cache: dict[Any, Any],
    sb_ref: list[Win64SandboxV4],
    coff: Any,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Spend up to 3.0s testing diversified V14 candidates when any extracted mutant survives."""
    assert materialize_v15_case is not None
    rva = df.rva
    sym = df.symbol
    rk = fm["ret_kind"]
    size = int(fm["size"])
    stk_reloc = tuple(fm["stack_reloc"]) if fm.get("stack_reloc") else None
    reloc_mem = bool(fm.get("reloc_mem"))
    jm = fm.get("jtbl_meta") or {}
    max_sel = 22 if jm.get("non_trap_arm_slots") else 18
    if len(specs) >= max_sel:
        return specs

    ms_cpp = cache_dir / f"ms_{rva:08x}.cpp"
    ms_obj = cache_dir / f"ms_{rva:08x}.obj"
    created_paths: list[Path] = [ms_cpp, ms_obj]

    def _restart_sb_for(target_coff: Any) -> Win64SandboxV4:
        try:
            sb_ref[0].__exit__(None, None, None)
        except Exception:
            pass
        sb_new = Win64SandboxV4()
        sb_new.__enter__()
        sb_new.load_coff(target_coff)
        sb_ref[0] = sb_new
        return sb_new

    try:
        _emit_v23_chunk_cpp(ms_cpp, [(df, df.ext_callees)], cov_probe=False)
        src_txt = ms_cpp.read_text(encoding="utf-8")
        muts = _extract_v23_mutants(src_txt, fm, max_mutants=2, pe=pe, arity_cache=arity_cache)
        if not muts:
            return specs

        base_cases = [materialize_v22_case(fm, pe, sp) for sp in specs]
        survived_mut_coffs: list[Any] = []
        for mi, (_m_name, mut_txt) in enumerate(muts):
            m_cpp = cache_dir / f"ms_{rva:08x}_m{mi}.cpp"
            m_obj = cache_dir / f"ms_{rva:08x}_m{mi}.obj"
            created_paths.extend([m_cpp, m_obj])
            m_cpp.write_text(mut_txt, encoding="utf-8")
            try:
                compile_win64_obj(m_cpp, out_obj=m_obj)
                m_coff = parse_and_relocate_coff(m_obj, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
            except Exception:
                continue
            sb = sb_ref[0]
            try:
                sb.load_coff(m_coff)
                if sys.platform == "darwin":
                    sb.set_predirty(_collect_v10_predirty_vas(fm, pe))
                diff_win64_fast_v2(
                    sb, m_coff, rva, sym, base_cases,
                    ret_kind=rk, max_ulp=0, timeout_ms=1000, stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                )
                survived_mut_coffs.append(m_coff)
            except Exception as exc:
                if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in str(exc):
                    _restart_sb_for(coff)
        sb = sb_ref[0]
        sb.load_coff(coff)
        if not survived_mut_coffs:
            return specs

        cand_specs: list[dict[str, Any]] = []
        seen_k = {json.dumps(sp, sort_keys=True) for sp in specs}
        div_patches = [
            {"v10_asym_heap": 5, "hz": 0, "nzg": 1, "dp": 1},
            {"v20_hash_asym": 1, "hz": 0, "nzg": 1, "dp": 1},
            {"v20_hash_asym": 2, "hz": 0, "nzg": 1, "dp": 1},
            {"v10_asym_heap": 5, "v16_hash_mask": 2, "hz": 0, "nzg": 1, "dp": 1},
            {"v10_asym_heap": 4, "hz": 0, "nzg": 1, "dp": 1, "dv": 1},
            {"v10_asym_heap": 1, "hz": 0, "nzg": 1, "dp": 1, "hd": 1},
            {"v10_asym_heap": 2, "hz": 0, "nzg": 1, "dp": 1, "hd": 2},
            {"v10_asym_heap": 3, "hz": 0, "nzg": 1, "dp": 1, "rpool": 1},
            {"v11_mk_loop": 1, "hz": 0, "nzg": 1, "dp": 1, "dv": 0},
            {"v11_mk_loop": 2, "hz": 0, "nzg": 1, "v11_deep_heap": 1, "dv": 1},
            {"v11_tls_rich": 1, "v11_deep_heap": 1, "hz": 0, "nzg": 1, "hd": 2},
            {"v13_vtable_rich": 1, "v11_deep_heap": 1, "hz": 0, "nzg": 1, "hd": 2},
            {"rpool": 2, "hd": 2, "hz": 0, "nzg": 1, "dp": 1, "owm_mode": 1},
            {"rpool": 1, "hd": 1, "hz": 0, "nzg": 1, "dv": 0, "owm_mode": 2},
        ]
        if specs:
            for pt in div_patches:
                for base_s in (specs[-1], specs[0]):
                    cp_d = copy.deepcopy(base_s)
                    if "v11_mk_loop" in pt:
                        cp_d.pop("v10_mk_allheap", None)
                    cp_d.update(pt)
                    kj_d = json.dumps(cp_d, sort_keys=True)
                    if kj_d not in seen_k:
                        seen_k.add(kj_d)
                        cand_specs.append(cp_d)
        pks_h = list(fm.get("param_kinds") or [])
        deref_h = {int(d[0]) if isinstance(d, (list, tuple)) else int(d) for d in (fm.get("deref_args") or [])}
        inherit_keys = (
            "nzg", "v15_repair_pages", "v14_repair_pages", "v13_repair_pages",
            "v15_ptr_span", "v15_rdata_fp", "v10_mk_allheap", "v11_deep_heap",
            "v15_dyn_mocks", "v15_small_idx", "v15_owm_split", "v15_wait_owm", "v15_ptr_eq",
            "v16_hash_mask", "v16_rw_mode", "v16_wait_owm", "v16_lea_fn_mocks",
            "v19_owm_ptr", "v19_empty80", "v13_vtable_rich", "v13_sw", "v20_tree", "v20_bss_fp", "v20_loop_owm", "v20_hash_asym",
        )
        if specs:
            base0 = specs[0]
            for ai, pk in enumerate(pks_h):
                if ai not in deref_h and pk in ("u64", "u32", "u16", "u8"):
                    for aval in (2, 3, 5, 0, 7):
                        sp_ao = copy.deepcopy(base0)
                        ao_d = dict(sp_ao.get("v9_ao") or sp_ao.get("v8_ao") or {})
                        ao_d[str(ai)] = aval
                        sp_ao["v9_ao"] = ao_d
                        sp_ao.pop("v8_ao", None)
                        k_j = json.dumps(sp_ao, sort_keys=True)
                        if k_j not in seen_k:
                            seen_k.add(k_j)
                            cand_specs.append(sp_ao)
        for sp_mid in specs[:12]:
            for pt_mid in (
                {"v10_asym_heap": 5},
                {"v20_hash_asym": 1},
                {"v20_hash_asym": 2},
                {"hd": 3},
                {"hd": 7},
                {"v10_asym_heap": 1},
                {"v10_asym_heap": 4},
                {"v15_rdata_fp": 1},
                {"v15_rdata_fp": 2},
            ):
                sp_m = copy.deepcopy(sp_mid)
                sp_m.update(pt_mid)
                k_m = json.dumps(sp_m, sort_keys=True)
                if k_m not in seen_k:
                    seen_k.add(k_m)
                    cand_specs.append(sp_m)
        for sp0 in specs[:4]:
            for hd_i in (2, 4, 8):
                for md_p in ([2, 2, 2, 2], [3, 3, 3, 3], [0, 1, 2, 3], [3, 0, 1, 2]):
                    sp_new = copy.deepcopy(sp0)
                    sp_new["hd"] = hd_i
                    sp_new["md"] = list(md_p)
                    sp_new["fp_alt"] = hd_i + (md_p[0] & 3)
                    k_j = json.dumps(sp_new, sort_keys=True)
                    if k_j not in seen_k:
                        seen_k.add(k_j)
                        cand_specs.append(sp_new)
        t_start = time.monotonic()
        rng = random.Random(rva ^ 0x51A7BEEF)
        base_inh = {k: copy.deepcopy(specs[0][k]) for k in inherit_keys if specs and k in specs[0]}
        for dv_i in (0, 1, 2, 3, 4, 5):
            for cl_i in (4, 8, 12, 16):
                sp_r = {"cl": cl_i, "sc": 2 + (dv_i % 3), "md": [rng.randint(0, 3) for _ in range(4)], "dv": dv_i, "hd": 1 + (dv_i & 3)}
                sp_r.update(copy.deepcopy(base_inh))
                k_j = json.dumps(sp_r, sort_keys=True)
                if k_j not in seen_k:
                    seen_k.add(k_j)
                    cand_specs.append(sp_r)

        selected = list(specs)
        for sp_cand in cand_specs[:80]:
            if not survived_mut_coffs or len(selected) >= max_sel or (time.monotonic() - t_start) >= 5.0:
                break
            c_case = materialize_v22_case(fm, pe, sp_cand)
            sb = sb_ref[0]
            try:
                sb.load_coff(coff)
                if sys.platform == "darwin":
                    sb.set_predirty(_collect_v10_predirty_vas(fm, pe))
                diff_win64_fast_v2(
                    sb, coff, rva, sym, [c_case],
                    ret_kind=rk, max_ulp=0, timeout_ms=(1500 if size > 1024 else 800), stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                )
            except Exception as exc:
                if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in str(exc):
                    _restart_sb_for(coff)
                continue

            still_surviving: list[Any] = []
            killed_any = False
            for m_coff in survived_mut_coffs:
                sb = sb_ref[0]
                try:
                    sb.load_coff(m_coff)
                    if sys.platform == "darwin":
                        sb.set_predirty(_collect_v10_predirty_vas(fm, pe))
                    diff_win64_fast_v2(
                        sb, m_coff, rva, sym, [c_case],
                        ret_kind=rk, max_ulp=0, timeout_ms=800, stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                    )
                    still_surviving.append(m_coff)
                except Exception as exc:
                    if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in str(exc):
                        _restart_sb_for(coff)
                    killed_any = True
            if killed_any:
                selected.append(sp_cand)
                survived_mut_coffs = still_surviving
        return selected
    finally:
        for p in created_paths:
            p.unlink(missing_ok=True)
        try:
            sb_ref[0].load_coff(coff)
        except Exception:
            _restart_sb_for(coff)


def _compile_v23_clean_and_cov_group(
    grp: list[DagLiftedFunc],
    cache_dir: Path,
    stem: str,
    err_counter: dict[str, int],
) -> list[tuple[list[DagLiftedFunc], Path, Path]]:
    if not grp:
        return []
    clean_cpp = cache_dir / f"{stem}_clean.cpp"
    cov_cpp = cache_dir / f"{stem}_cov.cpp"
    clean_obj = cache_dir / f"{stem}_clean.obj"
    cov_obj = cache_dir / f"{stem}_cov.obj"
    try:
        _emit_v23_chunk_cpp(clean_cpp, [(df, df.ext_callees) for df in grp], cov_probe=False)
        compile_win64_obj(clean_cpp, out_obj=clean_obj)
        _ = parse_and_relocate_coff(clean_obj)
        _emit_v23_chunk_cpp(cov_cpp, [(df, df.ext_callees) for df in grp], cov_probe=True)
        compile_win64_obj(cov_cpp, out_obj=cov_obj)
        _ = parse_and_relocate_coff(cov_obj)
        return [(grp, clean_obj, cov_obj)]
    except Exception as exc:
        if len(grp) == 1:
            msg = f"compile_err:{str(exc).splitlines()[-1][:60]}"
            err_counter[msg] = err_counter.get(msg, 0) + 1
            return []
        mid = len(grp) // 2
        return (
            _compile_v23_clean_and_cov_group(grp[:mid], cache_dir, f"{stem}a", err_counter)
            + _compile_v23_clean_and_cov_group(grp[mid:], cache_dir, f"{stem}b", err_counter)
        )

def _build_smt_v13_batch_worker(
    batch_id: int,
    recs_with_exts: list[dict[str, Any]],
    *,
    db_path_str: str,
    mode: str,
    allow_jtbl: bool,
    budget_s: float,
    cache_dir_str: str,
) -> dict[str, Any]:
    import z3
    z3.set_param("memory_high_watermark_mb", 1024)

    pe, all_rvas, db_jts_by_rva = _get_v9_worker_ctx(db_path_str, allow_jtbl)
    arity_cache: dict[Any, Any] = {}
    lifted: list[DagLiftedFunc] = []
    rec_by_rva: dict[int, dict[str, Any]] = {}
    lift_failed: dict[str, int] = {}

    for row in recs_with_exts:
        rva = int(row["rva"])
        try:
            df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta, jtbl_meta = lift_v23_func(
                pe, rva, arity_cache, all_rvas, db_jts=db_jts_by_rva.get(rva),
                mode=mode, allow_jtbl=allow_jtbl,
            )
            lifted.append(df)
            fm = _build_v23_enriched_rec(
                df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta, jtbl_meta
            )
            rec_by_rva[df.rva] = {
                "rva": fm["rva"],
                "size": df.size,
                "symbol": df.symbol,
                "ret_kind": df.ret_kind,
                "param_kinds": list(df.param_kinds),
                "ext_callees": [f"0x{k:08x}" for k in sorted(df.ext_callees)],
                "branch_count": df.branch_count,
                "has_icall": bool(ic_meta.get("has_icall")),
            }
        except Exception as exc:
            lift_failed[str(exc)] = lift_failed.get(str(exc), 0) + 1

    if not lifted:
        gc.collect()
        return {"proven": [], "lift_failed": lift_failed, "smt_failed": {}, "maxrss_mb": _rss_mb()}

    df_map = {df.rva: df for df in lifted}
    sub_groups = _pack_compatible_chunks(lifted, max_fns=min(24, max(8, len(lifted))))
    cache_dir = Path(cache_dir_str)
    cache_dir.mkdir(parents=True, exist_ok=True)
    proven_recs: list[dict[str, Any]] = []
    smt_failed: dict[str, int] = {}

    try:
        for gi, grp in enumerate(sub_groups):
            cpp_p = cache_dir / f"smt_b{batch_id:04d}_{gi:02d}.cpp"
            try:
                _emit_v23_chunk_cpp(cpp_p, [(df, df.ext_callees) for df in grp], cov_probe=False)
                metas = [rec_by_rva[df.rva] for df in grp]
                res = prove_chunk_smt_cfg_v13(cpp_p, metas, db_path=Path(db_path_str), workers=1, budget_s=budget_s)
            except Exception as exc:
                k_e = f"smt_exc:{str(exc).splitlines()[-1][:50]}"
                smt_failed[k_e] = smt_failed.get(k_e, 0) + len(grp)
                continue
            for df in grp:
                ok, msg, dt = res.get(df.rva, (False, "missing_res", 0.0))
                if ok:
                    fm = dict(rec_by_rva[df.rva])
                    fm["smt_msg"] = msg
                    fm["smt_s"] = round(dt, 3)
                    proven_recs.append({"meta": fm, "df": df_map[df.rva]})
                else:
                    k_f = msg.split("@", 1)[0].split("(", 1)[0][:45]
                    smt_failed[k_f] = smt_failed.get(k_f, 0) + 1
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        gc.collect()

    return {"proven": proven_recs, "lift_failed": lift_failed, "smt_failed": smt_failed, "maxrss_mb": _rss_mb()}

def _compile_smt_v13_chunk_pair(chunk: dict[str, Any], obj_dir_str: str, db_path: Path | None = None, manifest_path: Path | None = None) -> tuple[dict[str, Any], str, str, str, str]:
    src_p = resolve_chunk_src_path(chunk["src_path"], manifest_path=manifest_path, db_path=db_path)
    cid = chunk["chunk_id"]
    obj_clean = Path(obj_dir_str) / f"chunk_{cid}.obj"
    obj_dbg = Path(obj_dir_str) / f"chunk_{cid}.dbg.obj"
    _, src_sha, flags_str = compile_win64_obj(src_p, out_obj=obj_clean)
    compile_win64_obj(src_p, out_obj=obj_dbg, extra_flags=["-gdwarf-4"])
    coff_clean = parse_and_relocate_coff(obj_clean)
    coff_dbg = parse_and_relocate_coff(obj_dbg)
    for rec in chunk["funcs"]:
        sym = str(rec["symbol"])
        if coff_clean.get_func_bytes(sym)[1] != coff_dbg.get_func_bytes(sym)[1]:
            raise AssertionError(f"DWARF vs clean .text mismatch on {sym}!")
    return chunk, src_sha, flags_str, str(obj_clean), str(obj_dbg)

def _verify_smt_v13_slice_worker(
    src_path_rel: str,
    src_sha: str,
    flags_str: str,
    obj_clean_str: str,
    obj_dbg_str: str,
    funcs_slice: list[dict[str, Any]],
    db_path_str: str,
    budget_s: float,
) -> list[dict[str, Any]]:
    db_path = Path(db_path_str)
    _smt_v13_worker_init(obj_clean_str, obj_dbg_str, db_path_str)
    coff = _ws13["coff"]
    passed: list[dict[str, Any]] = []
    for rec in funcs_slice:
        rva = int(rec["rva"], 16)
        size = int(rec["size"])
        sym = str(rec["symbol"])
        rk = str(rec.get("ret_kind", "u64"))
        eff_budget = max(budget_s, 12.0 if size > 2048 else budget_s)
        _, ok, msg, _dt = _smt_v13_worker_prove_one((rva, size, sym, rk, eff_budget))
        if not ok:
            raise AssertionError(f"SMT v13 verification failed on {sym} ({hex(rva)}): {msg}")
        nm, _, _ = check_norm_asm_match(rva, coff, sym, db_path)
        passed.append({
            "rva": rva, "tier": "smt_bin_equiv", "symbol": sym,
            "src_path": src_path_rel, "src_sha256": src_sha,
            "pe_sha256": pe_func_sha256(rva, db_path),
            "compiler_flags": flags_str, "norm_asm_match": bool(nm), "cases_run": 1,
        })
    gc.collect()
    return passed


def _build_v23_enriched_rec(
    df: DagLiftedFunc,
    lgs: list[list[int]],
    trap_edges: list[int],
    has_parity_jcc: bool,
    seeds: dict[str, Any],
    written_globs: list[list[int]],
    ic_meta: dict[str, Any],
    jtbl_meta: dict[str, Any],
) -> dict[str, Any]:
    fm = _build_v9_enriched_rec(df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta, jtbl_meta)
    cg = getattr(df, "_v20_cfg_graph", None)
    if cg is not None:
        fm["v20_cfg_graph"] = cg
    if getattr(df, "_v20_aligned_simd_deref", False):
        fm["aligned_simd_deref"] = True
    if getattr(df, "_v27_reloc_mem", False):
        fm["reloc_mem"] = True
    return fm


def _build_diff_v23_batch_worker(
    batch_id: int,
    recs_with_exts: list[dict[str, Any]],
    *,
    db_path_str: str,
    mode: str,
    allow_jtbl: bool,
    max_probes: int,
    max_solves: int,
    wall_cap_s: float,
    mutant_seed: bool,
    cache_dir_str: str,
) -> dict[str, Any]:
    import z3
    assert synthesize_v22_concolic_cases is not None, "phase5_v22_concolic required for diff_v22 build"
    z3.set_param("memory_high_watermark_mb", 1024)

    pe, all_rvas, db_jts_by_rva = _get_v9_worker_ctx(db_path_str, allow_jtbl)
    arity_cache: dict[Any, Any] = {}
    lifted: list[DagLiftedFunc] = []
    rec_by_rva: dict[int, dict[str, Any]] = {}
    jcc_by_rva: dict[int, dict[int, int]] = {}
    lgs_by_rva: dict[int, list[list[int]]] = {}
    lift_failed: dict[str, int] = {}

    for row in recs_with_exts:
        rva = int(row["rva"])
        try:
            df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta, jtbl_meta = lift_v23_func(
                pe, rva, arity_cache, all_rvas, db_jts=db_jts_by_rva.get(rva),
                mode=mode, allow_jtbl=allow_jtbl,
            )
            lifted.append(df)
            rec_by_rva[df.rva] = _build_v23_enriched_rec(
                df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta, jtbl_meta
            )
            jcc_by_rva[df.rva] = dict(getattr(df, "_v9_jcc_rva_to_idx", {}))
            lgs_by_rva[df.rva] = lgs
        except Exception as exc:
            lift_failed[str(exc)] = lift_failed.get(str(exc), 0) + 1

    if not lifted:
        gc.collect()
        return {"proven": [], "lift_failed": lift_failed, "smt_failed": {}, "maxrss_mb": _rss_mb()}

    df_map = {df.rva: df for df in lifted}
    sub_groups = _pack_compatible_chunks(lifted, max_fns=min(24, max(8, len(lifted))))
    cache_dir = Path(cache_dir_str)
    cache_dir.mkdir(parents=True, exist_ok=True)
    proven_recs: list[dict[str, Any]] = []
    diff_failed: dict[str, int] = {}

    try:
        for gi, grp in enumerate(sub_groups):
            compiled_subs = _compile_v23_clean_and_cov_group(grp, cache_dir, f"b{batch_id:04d}_{gi:02d}", diff_failed)
            for sub_grp, clean_obj, cov_obj in compiled_subs:
                coff = parse_and_relocate_coff(clean_obj, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
                cov_coff = parse_and_relocate_coff(cov_obj, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
                def _make_sb() -> Win64Sandbox:
                    return Win64Sandbox(pe.exe_path, chkstk_rvas=list(pe.chkstk_rvas))
                sb_ref = [_make_sb()]
                sb_ref[0].__enter__()
                try:
                    for df in sub_grp:
                        fm = rec_by_rva[df.rva]
                        t_f0 = time.monotonic()
                        df_use = df
                        fm_use = fm
                        coff_use = coff
                        swapped_coff = False
                        try:
                            specs, cov_edges, fail_reason = synthesize_v22_concolic_cases(
                                sb_ref, _make_sb, coff, cov_coff, fm, pe,
                                lgs_by_rva[df.rva], jcc_by_rva[df.rva],
                                max_stage1_probes=max_probes,
                                max_solves=max_solves,
                                wall_cap_s=wall_cap_s,
                            )
                        except Exception as exc:
                            fail_reason = f"SYN_EXC:{str(exc)[:100]}"
                            specs = []
                            cov_edges = set()
                        if (
                            fail_reason is not None
                            and (
                                fail_reason.startswith("diff_mismatch:")
                                or fail_reason.startswith("fault")
                                or fail_reason == "no_valid_cases"
                            )
                            and fm_use.get("post_call_out_masks")
                        ):
                            try:
                                fm_nm = dict(fm_use)
                                fm_nm["post_call_out_masks"] = {}
                                specs_nm, cov_edges_nm, fail_reason_nm = synthesize_v22_concolic_cases(
                                    sb_ref, _make_sb, coff_use, cov_coff, fm_nm, pe,
                                    lgs_by_rva[df.rva], jcc_by_rva[df.rva],
                                    max_stage1_probes=max_probes,
                                    max_solves=max_solves,
                                    wall_cap_s=wall_cap_s,
                                )
                                if fail_reason_nm is None:
                                    fm_use = fm_nm
                                    specs = specs_nm
                                    cov_edges = cov_edges_nm
                                    fail_reason = None
                            except Exception:
                                pass
                        if (
                            fail_reason is not None
                            and fail_reason.startswith("diff_mismatch:")
                            and not fm_use.get("reloc_mem")
                        ):
                            try:
                                fm_rm = dict(fm_use)
                                fm_rm["reloc_mem"] = True
                                specs_rm, cov_edges_rm, fail_reason_rm = synthesize_v22_concolic_cases(
                                    sb_ref, _make_sb, coff_use, cov_coff, fm_rm, pe,
                                    lgs_by_rva[df.rva], jcc_by_rva[df.rva],
                                    max_stage1_probes=max_probes,
                                    max_solves=max_solves,
                                    wall_cap_s=wall_cap_s,
                                )
                                if fail_reason_rm is None:
                                    fm_use = fm_rm
                                    specs = specs_rm
                                    cov_edges = cov_edges_rm
                                    fail_reason = None
                            except Exception:
                                pass
                        if (
                            fail_reason is not None
                            and fail_reason.startswith("diff_mismatch:")
                            and any(
                                isinstance(v, (list, tuple)) and len(v) >= 2 and int(v[1]) != 0xCAFE0000
                                for v in ((fm_use.get("icall_meta") or {}).get("slot_arities") or {}).values()
                            )
                        ):
                            try:
                                import copy
                                fm_nx = copy.deepcopy(fm_use)
                                for _k_nx, _v_nx in (fm_nx["icall_meta"]["slot_arities"]).items():
                                    if isinstance(_v_nx, list) and len(_v_nx) >= 2:
                                        _v_nx[1] = 0xCAFE0000
                                specs_nx, cov_edges_nx, fail_reason_nx = synthesize_v22_concolic_cases(
                                    sb_ref, _make_sb, coff_use, cov_coff, fm_nx, pe,
                                    lgs_by_rva[df.rva], jcc_by_rva[df.rva],
                                    max_stage1_probes=max_probes,
                                    max_solves=max_solves,
                                    wall_cap_s=wall_cap_s,
                                )
                                if fail_reason_nx is None:
                                    fm_use = fm_nx
                                    specs = specs_nx
                                    cov_edges = cov_edges_nx
                                    fail_reason = None
                            except Exception:
                                pass
                        if (
                            fail_reason is not None
                            and fail_reason.startswith("diff_mismatch:")
                            and fm_use.get("has_fp")
                        ):
                            try:
                                fb_dir = cache_dir / f"fb_{df.rva:08x}"
                                fb_dir.mkdir(parents=True, exist_ok=True)
                                df_fb, lgs_fb, te_fb, hp_fb, seeds_fb, wg_fb, ic_fb, jt_fb = lift_v23_func(
                                    pe, df.rva, arity_cache, all_rvas, db_jts=db_jts_by_rva.get(df.rva),
                                    mode=mode, allow_jtbl=allow_jtbl, raw_fp_intrinsics=False,
                                )
                                fb_errs: dict[str, int] = {}
                                fb_subs = _compile_v23_clean_and_cov_group([df_fb], fb_dir, f"fb_{df.rva:08x}", fb_errs)
                                if fb_subs:
                                    _sg_fb, clean_fb, cov_fb = fb_subs[0]
                                    coff_fb = parse_and_relocate_coff(clean_fb, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
                                    cov_coff_fb = parse_and_relocate_coff(cov_fb, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
                                    fm_fb = _build_v23_enriched_rec(
                                        df_fb, lgs_fb, te_fb, hp_fb, seeds_fb, wg_fb, ic_fb, jt_fb
                                    )
                                    jcc_fb = dict(getattr(df_fb, "_v9_jcc_rva_to_idx", {}))
                                    specs_fb, cov_edges_fb, fail_reason_fb = synthesize_v22_concolic_cases(
                                        sb_ref, _make_sb, coff_fb, cov_coff_fb, fm_fb, pe,
                                        lgs_fb, jcc_fb,
                                        max_stage1_probes=max_probes,
                                        max_solves=max_solves,
                                        wall_cap_s=wall_cap_s,
                                    )
                                    swapped_coff = True
                                    if fail_reason_fb is None:
                                        df_use = df_fb
                                        fm_use = fm_fb
                                        specs = specs_fb
                                        cov_edges = cov_edges_fb
                                        fail_reason = None
                                        coff_use = coff_fb
                                    else:
                                        fail_reason = fail_reason_fb
                            except Exception:
                                pass
                        if fail_reason is None:
                            fm_use.pop("v20_cfg_graph", None)
                            fm_use["cov_edges_count"] = len(cov_edges)
                            fm_use["cov_jcc_hits"] = sorted(int(e) for e in cov_edges if int(e) < 2 * df_use.branch_count)
                            if mutant_seed:
                                specs = _harden_specs_with_mutants_v23(
                                    df_use, fm_use, specs, pe, arity_cache, sb_ref, coff_use, cache_dir
                                )
                                swapped_coff = True
                            fm_use["v9_cases"] = specs
                            fm_use["synth_s"] = round(time.monotonic() - t_f0, 3)
                            proven_recs.append({"meta": fm_use, "df": df_use})
                        else:
                            k_f = fail_reason.split(":", 1)[0]
                            diff_failed[k_f] = diff_failed.get(k_f, 0) + 1
                        if swapped_coff:
                            try:
                                sb_ref[0].load_coff(coff)
                            except Exception:
                                pass
                finally:
                    try:
                        sb_ref[0].__exit__(None, None, None)
                    except Exception:
                        pass
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        gc.collect()

    return {"proven": proven_recs, "lift_failed": lift_failed, "smt_failed": diff_failed, "maxrss_mb": _rss_mb()}

def _emit_shard_bundle(
    proven_all: list[dict[str, Any]],
    *,
    phase_name: str,
    tier: str,
    args: argparse.Namespace,
    out_dir: Path,
    manifest_path: Path,
) -> Path:
    df_list = [x["df"] for x in proven_all]
    meta_by_rva = {int(x["meta"]["rva"], 16): x["meta"] for x in proven_all}
    if out_dir.exists():
        for old_p in out_dir.glob("chunk_*.cpp"):
            old_p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = _pack_compatible_chunks(df_list, max_fns=args.chunk_max_fns, max_bytes=args.chunk_max_bytes)
    pw = 3 if len(groups) >= 100 else 2
    chunks_meta: list[dict[str, Any]] = []
    for gi, grp in enumerate(groups):
        cid = f"{gi:0{pw}d}"
        cpp_p = out_dir / f"chunk_{cid}.cpp"
        _emit_v23_chunk_cpp(cpp_p, [(df, df.ext_callees) for df in grp], cov_probe=False)
        chunks_meta.append({
            "chunk_id": cid,
            "src_path": str(cpp_p.relative_to(_ws_root(getattr(args, "db", None)))) if cpp_p.is_relative_to(_ws_root(getattr(args, "db", None))) else str(cpp_p),
            "function_count": len(grp),
            "total_bytes": sum(df.size for df in grp),
            "funcs": [meta_by_rva[df.rva] for df in grp],
        })
    tot_f = sum(c["function_count"] for c in chunks_meta)
    tot_b = sum(c["total_bytes"] for c in chunks_meta)
    manifest = {
        "phase": phase_name,
        "tier": tier,
        "engine": args.engine,
        "size_range": [args.min_size, args.max_size],
        "rva_range": [f"0x{args.rva_min:08x}", f"0x{args.rva_max:08x}"],
        "mode": args.mode,
        "jtbl_mode": args.jtbl_mode,
        "function_count": tot_f,
        "total_bytes": tot_b,
        "chunks": chunks_meta,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path

def cmd_build(args: argparse.Namespace) -> list[Path]:
    t0 = time.time()
    db_path = _resolve_root_path(args.db or get_default_db())
    manifest_path = _resolve_root_path(args.manifest)
    out_dir = _resolve_root_path(args.out_dir)
    cache_dir = _resolve_root_path(args.cache_dir or (_build_root(db_path) / f"cache_{manifest_path.stem}"))

    excl = _collect_v10_exclusions(db_path, list(args.exclude_manifests or []), manifest_path)
    if getattr(args, "exclude_rvas", ""):
        for _tok_r in str(args.exclude_rvas).split(","):
            _tok_r = _tok_r.strip()
            if _tok_r:
                excl.add(int(_tok_r, 16) if _tok_r.lower().startswith("0x") else int(_tok_r))
    jtbl_clause = {
        "none": "AND NOT EXISTS (SELECT 1 FROM jump_tables jt WHERE jt.func_id = functions.id)",
        "only": "AND EXISTS (SELECT 1 FROM jump_tables jt WHERE jt.func_id = functions.id)",
        "all": "",
    }[args.jtbl_mode]
    with sqlite3.connect(db_path) as con:
        rows = con.execute(
            f"""
            SELECT rva, size
            FROM functions
            WHERE status = 'unstarted'
              AND status != 'out_of_scope'
              {jtbl_clause}
              AND size BETWEEN ? AND ?
              AND rva BETWEEN ? AND ?
            ORDER BY rva
            """,
            (args.min_size, args.max_size, args.rva_min, args.rva_max),
        ).fetchall()

    incl_set = None
    if getattr(args, "include_rvas_file", None):
        incl_set = {
            int(tok.strip(), 0)
            for tok in _resolve_root_path(args.include_rvas_file).read_text(encoding="utf-8").splitlines()
            if tok.strip()
        }
    cands = [{"rva": r, "size": s} for r, s in rows if r not in excl and (incl_set is None or r in incl_set)]
    if args.limit and len(cands) > args.limit:
        cands = cands[:args.limit]
    del excl, rows
    gc.collect()
    total_bytes_cand = sum(c["size"] for c in cands)
    print(
        f"[V23:{args.engine} build] {manifest_path.name}: {len(cands):,} candidate fns ({total_bytes_cand:,} B), "
        f"jtbl={args.jtbl_mode}, size=[{args.min_size}..{args.max_size}], workers={args.workers}",
        flush=True,
    )

    batches = [cands[i : i + args.batch_size] for i in range(0, len(cands), args.batch_size)]
    allow_jtbl = (args.jtbl_mode != "none")
    proven_all: list[dict[str, Any]] = []
    lift_errs: Counter[str] = Counter()
    eng_errs: Counter[str] = Counter()
    done_b = 0
    peak_rss = 0.0

    if batches:
        import threading

        ctx = mp.get_context("spawn")
        n_w = max(1, min(args.workers, len(batches)))
        recycle_every = max(2, 64 // max(1, args.batch_size))
        rss_recycle_mb = 1200.0
        log_every = max(1, min(12, len(batches) // 10 or 1))
        lock = threading.Lock()
        stop_ev = threading.Event()
        next_idx = [0]

        def _slot_loop() -> None:
            nonlocal done_b, peak_rss
            ex: ProcessPoolExecutor | None = None
            tasks_in_proc = 0
            try:
                while not stop_ev.is_set():
                    with lock:
                        if next_idx[0] >= len(batches):
                            break
                        bid = next_idx[0]
                        next_idx[0] += 1
                    b = batches[bid]
                    cdir = str(cache_dir / f"b_{bid:04d}")
                    if ex is None:
                        ex = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
                        tasks_in_proc = 0
                    if args.engine == "smt_v13":
                        fut = ex.submit(
                            _build_smt_v13_batch_worker,
                            bid, b, db_path_str=str(db_path), mode=args.mode,
                            allow_jtbl=allow_jtbl, budget_s=args.wall_cap, cache_dir_str=cdir,
                        )
                    else:
                        fut = ex.submit(
                            _build_diff_v23_batch_worker,
                            bid, b, db_path_str=str(db_path), mode=args.mode,
                            allow_jtbl=allow_jtbl, max_probes=args.max_probes,
                            max_solves=args.max_solves, wall_cap_s=args.wall_cap,
                            mutant_seed=bool(args.mutant_seed), cache_dir_str=cdir,
                        )
                    res = fut.result()
                    tasks_in_proc += 1
                    rss_mb = float(res.get("maxrss_mb", 0.0))
                    with lock:
                        done_b += 1
                        peak_rss = max(peak_rss, rss_mb)
                        proven_all.extend(res["proven"])
                        lift_errs.update(res["lift_failed"])
                        eng_errs.update(res["smt_failed"])
                        if done_b % log_every == 0 or done_b == len(batches):
                            p_b = sum(int(x["meta"]["size"]) for x in proven_all)
                            print(
                                f"  batch {done_b}/{len(batches)}: {len(proven_all):,} proven ({p_b:,} B) "
                                f"peak_worker_rss={peak_rss:.0f} MB in {time.time() - t0:.1f}s",
                                flush=True,
                            )
                    if tasks_in_proc >= recycle_every or rss_mb >= rss_recycle_mb:
                        ex.shutdown(wait=True)
                        ex = None
                        tasks_in_proc = 0
            except BaseException:
                stop_ev.set()
                raise
            finally:
                if ex is not None:
                    ex.shutdown(wait=True)

        with ThreadPoolExecutor(max_workers=n_w) as tex:
            slot_futs = [tex.submit(_slot_loop) for _ in range(n_w)]
            for sf in slot_futs:
                sf.result()
        gc.collect()

    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"  top lift_errs: {lift_errs.most_common(12)}", flush=True)
    print(f"  top {args.engine}_errs: {eng_errs.most_common(12)}", flush=True)

    proven_all.sort(key=lambda x: int(x["meta"]["rva"], 16))
    tier = "smt_bin_equiv" if args.engine == "smt_v13" else "diff_win64"
    phase_name = "phase5_smt_v13" if args.engine == "smt_v13" else "phase5_v23_diff_v22"

    tot_prov_b = sum(int(x["meta"]["size"]) for x in proven_all)
    emitted: list[Path] = []
    if args.auto_shard and ((args.shard_max_fns > 0 and len(proven_all) > args.shard_max_fns) or (args.shard_max_bytes > 0 and tot_prov_b > args.shard_max_bytes)):
        shards: list[list[dict[str, Any]]] = []
        cur_s: list[dict[str, Any]] = []
        cur_b = 0
        for item in proven_all:
            sz_i = int(item["meta"]["size"])
            if cur_s and (len(cur_s) >= args.shard_max_fns or (args.shard_max_bytes > 0 and cur_b + sz_i > args.shard_max_bytes)):
                shards.append(cur_s)
                cur_s = []
                cur_b = 0
            cur_s.append(item)
            cur_b += sz_i
        if cur_s:
            shards.append(cur_s)
        m_stem = manifest_path.stem.replace("_manifest", "")
        for si, sh_items in enumerate(shards):
            sfx = chr(ord("a") + si) if si < 26 else f"s{si:02d}"
            sh_out = out_dir.parent / f"{out_dir.name}_{sfx}"
            sh_man = manifest_path.parent / f"{m_stem}_{sfx}_manifest.json"
            _emit_shard_bundle(sh_items, phase_name=phase_name, tier=tier, args=args, out_dir=sh_out, manifest_path=sh_man)
            emitted.append(sh_man)
            sh_b = sum(int(x["meta"]["size"]) for x in sh_items)
            print(f"  [shard {sfx}] {len(sh_items):,} fns, {sh_b:,} B -> {sh_man}", flush=True)
    else:
        _emit_shard_bundle(proven_all, phase_name=phase_name, tier=tier, args=args, out_dir=out_dir, manifest_path=manifest_path)
        emitted.append(manifest_path)
        tot_b = sum(int(x["meta"]["size"]) for x in proven_all)
        print(f"[V23:{args.engine} DONE] {len(proven_all):,} fns, {tot_b:,} B in {time.time() - t0:.1f}s -> {manifest_path}", flush=True)
    return emitted


def _verify_v23_chunk_worker(chunk: dict[str, Any], db_path_str: str, obj_dir_str: str) -> dict[str, Any]:
    assert materialize_v15_case is not None
    db_path = Path(db_path_str)
    pe = _get_v9_worker_ctx(db_path_str, False)[0]
    src_p = resolve_chunk_src_path(chunk["src_path"], db_path=Path(db_path_str))
    cid = chunk["chunk_id"]
    obj_p = Path(obj_dir_str) / f"chunk_{cid}.obj"
    _, src_sha, flags_str = compile_win64_obj(src_p, out_obj=obj_p)
    coff = parse_and_relocate_coff(obj_p, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
    sb = Win64SandboxV4(pe.exe_path, chkstk_rvas=list(pe.chkstk_rvas))
    sb.__enter__()
    passed: list[dict[str, Any]] = []
    try:
        sb.load_coff(coff)
        for rec in chunk["funcs"]:
            rva = int(rec["rva"], 16)
            sym = rec["symbol"]
            rk = rec["ret_kind"]
            stk_reloc = tuple(rec["stack_reloc"]) if rec.get("stack_reloc") else None
            reloc_mem = bool(rec.get("reloc_mem"))
            specs = rec.get("v9_cases") or [{"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hd": 1}]
            cases = [materialize_v22_case(rec, pe, sp) for sp in specs]
            if sys.platform == "darwin":
                sb.set_predirty(_collect_v10_predirty_vas(rec, pe))
            try:
                n_run = diff_win64_fast_v2(
                    sb, coff, rva, sym, cases, ret_kind=rk, max_ulp=0, timeout_ms=2500, stack_reloc=stk_reloc, reloc_mem=reloc_mem
                )
            except Exception as exc:
                if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in str(exc):
                    try:
                        sb.__exit__(None, None, None)
                    except Exception:
                        pass
                    sb = Win64SandboxV4(pe.exe_path, chkstk_rvas=list(pe.chkstk_rvas))
                    sb.__enter__()
                    sb.load_coff(coff)
                    if sys.platform == "darwin":
                        sb.set_predirty(_collect_v10_predirty_vas(rec, pe))
                    n_run = diff_win64_fast_v2(
                        sb, coff, rva, sym, cases, ret_kind=rk, max_ulp=0, timeout_ms=2500, stack_reloc=stk_reloc, reloc_mem=reloc_mem
                    )
                else:
                    raise
            nm, _, _ = check_norm_asm_match(rva, coff, sym, db_path)
            passed.append({
                "rva": rva, "tier": "diff_win64", "symbol": sym,
                "src_path": chunk["src_path"], "src_sha256": src_sha,
                "pe_sha256": pe_func_sha256(rva, db_path),
                "compiler_flags": flags_str, "norm_asm_match": bool(nm), "cases_run": n_run,
            })
    finally:
        try:
            sb.__exit__(None, None, None)
        except Exception:
            pass
        gc.collect()
    return {"chunk_id": cid, "passed": passed}


def _mutate_v23_chunk_worker(
    sp_rel: str,
    rlist: list[dict[str, Any]],
    db_path_str: str,
    mut_dir_str: str,
    tier: str,
    budget_s: float,
    max_mutants: int = 2,
) -> dict[str, Any]:
    assert materialize_v15_case is not None
    db_path = Path(db_path_str)
    pe = _get_v9_worker_ctx(db_path_str, False)[0]
    src_p = resolve_chunk_src_path(sp_rel, db_path=Path(db_path_str))
    src_txt = src_p.read_text(encoding="utf-8")
    mut_dir = Path(mut_dir_str)
    mut_dir.mkdir(parents=True, exist_ok=True)
    clean_obj = mut_dir / "clean.obj"
    arity_cache: dict[Any, Any] = {}
    sb: Win64SandboxV4 | None = None
    compiled = killed = timed_out = 0
    survived: list[dict[str, Any]] = []
    try:
        compile_win64_obj(src_p, out_obj=clean_obj)
        clean_coff = parse_and_relocate_coff(clean_obj, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
        if tier != "smt_bin_equiv":
            sb = Win64SandboxV4(pe.exe_path, chkstk_rvas=list(pe.chkstk_rvas))
            sb.__enter__()
        for rec in rlist:
            rva = int(rec["rva"], 16)
            sym = str(rec["symbol"])
            rk = str(rec.get("ret_kind", "u64"))
            clean_bytes = clean_coff.get_func_bytes(sym)[1]
            stk_reloc = tuple(rec["stack_reloc"]) if rec.get("stack_reloc") else None
            reloc_mem = bool(rec.get("reloc_mem"))
            muts = _extract_v23_mutants(src_txt, rec, max_mutants=max_mutants, pe=pe, arity_cache=arity_cache)
            if not muts:
                continue
            cases = []
            if tier != "smt_bin_equiv":
                specs = rec.get("v9_cases") or [{"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hd": 1}]
                cases = [materialize_v22_case(rec, pe, sp) for sp in specs]
            for mi, (m_name, mut_txt) in enumerate(muts):
                m_cpp = mut_dir / f"m_{rva:08x}_{mi}.cpp"
                m_obj = mut_dir / f"m_{rva:08x}_{mi}.obj"
                m_cpp.write_text(mut_txt, encoding="utf-8")
                try:
                    compile_win64_obj(m_cpp, out_obj=m_obj)
                    coff_m = parse_and_relocate_coff(m_obj, base_va=get_sandbox_layout(pe).coff_base, image_base=pe.image_base)
                    if coff_m.get_func_bytes(sym)[1] == clean_bytes:
                        continue
                    compiled += 1
                    if tier == "smt_bin_equiv":
                        r_m = prove_chunk_smt_cfg_v13(m_cpp, [rec], db_path=db_path, workers=1, budget_s=budget_s)
                        ok_m = r_m.get(rva, (False,))[0]
                        if not ok_m:
                            killed += 1
                        else:
                            survived.append({"rva": rec["rva"], "mutant": m_name, "size": rec["size"]})
                        continue
                    try:
                        sb.load_coff(coff_m)
                        if sys.platform == "darwin":
                            sb.set_predirty(_collect_v10_predirty_vas(rec, pe))
                        diff_win64_fast_v2(
                            sb, coff_m, rva, sym, cases,
                            ret_kind=rk, max_ulp=0, timeout_ms=2500, stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                        )
                        survived.append({"rva": rec["rva"], "mutant": m_name, "size": rec["size"]})
                    except Exception as exc:
                        msg = str(exc)
                        if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in msg:
                            try:
                                sb.__exit__(None, None, None)
                            except Exception:
                                pass
                            sb = Win64SandboxV4(pe.exe_path, chkstk_rvas=list(pe.chkstk_rvas))
                            sb.__enter__()
                            killed += 1
                        elif "timeout" in msg and "orig=ok" in msg:
                            timed_out += 1
                            killed += 1
                        else:
                            killed += 1
                except RuntimeError:
                    continue
                finally:
                    m_cpp.unlink(missing_ok=True)
                    m_obj.unlink(missing_ok=True)
    finally:
        clean_obj.unlink(missing_ok=True)
        if sb is not None:
            try:
                sb.__exit__(None, None, None)
            except Exception:
                pass
        gc.collect()
    return {"compiled": compiled, "killed": killed, "timed_out": timed_out, "survived": survived}

def cmd_verify(
    *,
    workers: int = 8,
    ledger: StagedLedger | None = None,
    manifest_path: Path,
    obj_dir: Path | None = None,
    meta_path: Path | None = None,
    db_path: Path | None = None,
    budget_s: float = 8.0,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    manifest_path = _resolve_root_path(manifest_path)
    db_path = _resolve_root_path(db_path or get_default_db())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    check_v20_hygiene(manifest, manifest_path=manifest_path, db_path=db_path)

    stem = manifest_path.stem.replace("_manifest", "")
    obj_dir = _resolve_root_path(obj_dir or (_build_root(db_path) / f"obj_{stem}"))
    meta_path = _resolve_root_path(meta_path or (_build_root(db_path) / f"{stem}_meta.json"))
    obj_dir.mkdir(parents=True, exist_ok=True)

    tier = manifest.get("tier", "diff_win64")
    chunks = manifest["chunks"]
    ctx = mp.get_context("spawn")
    all_passed: list[dict[str, Any]] = []
    if tier == "smt_bin_equiv" and chunks:
        n_comp = max(1, min(workers, len(chunks)))
        with ThreadPoolExecutor(max_workers=n_comp) as tex:
            compiled_chunks = list(tex.map(lambda ch: _compile_smt_v13_chunk_pair(ch, str(obj_dir), db_path=db_path, manifest_path=manifest_path), chunks))
        slice_tasks: list[tuple[str, str, str, str, str, list[dict[str, Any]]]] = []
        for ch, src_sha, flags_str, obj_clean_s, obj_dbg_s in compiled_chunks:
            funcs_l = ch["funcs"]
            for si in range(0, len(funcs_l), 6):
                slice_tasks.append((ch["src_path"], src_sha, flags_str, obj_clean_s, obj_dbg_s, funcs_l[si : si + 6]))
        try:
            n_w = max(1, workers)
            for w_off in range(0, len(slice_tasks), n_w):
                wave = slice_tasks[w_off : w_off + n_w]
                with ProcessPoolExecutor(max_workers=max(1, min(n_w, len(wave))), mp_context=ctx) as ex:
                    futs = [
                        ex.submit(
                            _verify_smt_v13_slice_worker,
                            sp_rel, src_sha, flags_str, obj_clean_s, obj_dbg_s,
                            f_sl, str(db_path), budget_s,
                        )
                        for sp_rel, src_sha, flags_str, obj_clean_s, obj_dbg_s, f_sl in wave
                    ]
                    for fut in as_completed(futs):
                        all_passed.extend(fut.result())
        finally:
            for _ch, _ss, _fs, _oc, obj_dbg_s in compiled_chunks:
                Path(obj_dbg_s).unlink(missing_ok=True)
    elif chunks:
        n_w = max(1, min(workers, len(chunks)))
        with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
            futs = {
                ex.submit(_verify_v23_chunk_worker, ch, str(db_path), str(obj_dir)): ch["chunk_id"]
                for ch in chunks
            }
            for fut in as_completed(futs):
                all_passed.extend(fut.result()["passed"])

    all_passed.sort(key=lambda r: r["rva"])
    exp = sum(c["function_count"] for c in chunks)
    assert len(all_passed) == exp, f"V14 verified {len(all_passed)} != expected {exp}"

    if ledger is not None:
        for row in all_passed:
            ledger.add(
                rva=row["rva"],
                tier=row["tier"],
                symbol=row["symbol"],
                src_path=resolve_chunk_src_path(row["src_path"], manifest_path=manifest_path, db_path=db_path),
                src_sha256=row["src_sha256"],
                pe_sha256=row["pe_sha256"],
                compiler_flags=row["compiler_flags"],
                norm_asm_match=row["norm_asm_match"],
                cases_run=row["cases_run"],
            )

    total_bytes = sum(c["total_bytes"] for c in chunks)
    norm_hits = sum(1 for r in all_passed if r["norm_asm_match"])
    meta = {
        "phase": manifest.get("phase", "phase5_v23_lifter"),
        "verified": len(all_passed),
        "bytes": total_bytes,
        "verified_count": len(all_passed),
        "target_count": exp,
        "verified_bytes": total_bytes,
        "norm_asm": norm_hits,
        "norm_asm_match": norm_hits,
        "tier": tier,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(f"[V23:{tier} verify] {meta['verified']:,} fns ({meta['bytes']:,} B), norm_asm={meta['norm_asm']:,} in {time.time() - t0:.2f}s", flush=True)
    return meta

def cmd_mutate(
    *,
    sample: int = 50,
    seed: int = 20001,
    min_kill: float | None = None,
    workers: int = 8,
    manifest_path: Path,
    db_path: Path | None = None,
    budget_s: float = 6.0,
    verbose: bool = True,
    max_mutants: int = 2,
) -> dict[str, Any]:
    t0 = time.time()
    manifest_path = _resolve_root_path(manifest_path)
    db_path = _resolve_root_path(db_path or get_default_db())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tier = manifest.get("tier", "diff_win64")
    if min_kill is None:
        min_kill = 1.0 if tier == "smt_bin_equiv" else 0.85

    all_recs = [(ch["src_path"], rec) for ch in manifest["chunks"] for rec in ch["funcs"]]
    if 0 < sample < len(all_recs):
        chosen = random.Random(seed).sample(all_recs, sample)
    else:
        chosen = all_recs

    by_chunk: dict[str, list[dict[str, Any]]] = {}
    for sp_rel, rec in chosen:
        by_chunk.setdefault(sp_rel, []).append(rec)

    stem = manifest_path.stem.replace("_manifest", "")
    mut_base = _build_root(db_path) / f"mut_{stem}_{os.getpid()}"
    ctx = mp.get_context("spawn")
    compiled = killed = timed_out = 0
    survived: list[dict[str, Any]] = []
    try:
        items = list(by_chunk.items())
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(items) or 1)), mp_context=ctx) as ex:
            futs = [
                ex.submit(_mutate_v23_chunk_worker, sp_rel, rlist, str(db_path), str(mut_base / f"w{wi}"), tier, budget_s, max_mutants)
                for wi, (sp_rel, rlist) in enumerate(items)
            ]
            for fut in as_completed(futs):
                r = fut.result()
                compiled += r["compiled"]
                killed += r["killed"]
                timed_out += r["timed_out"]
                survived.extend(r["survived"])
    finally:
        shutil.rmtree(mut_base, ignore_errors=True)

    kill_rate = (killed / compiled) if compiled else 0.0
    if verbose:
        print(f"[V23:{tier} mutate] {killed}/{compiled} killed ({kill_rate * 100:.1f}%) across {len(chosen)} fns in {time.time() - t0:.2f}s", flush=True)
        if survived:
            print(f"  survived sample: {survived[:8]}", flush=True)
    if kill_rate < min_kill:
        raise AssertionError(f"Mutation kill rate {kill_rate * 100:.1f}% < min_kill {min_kill * 100:.1f}%")
    return {"sampled_fns": len(chosen), "compiled_mutants": compiled, "killed_mutants": killed, "timed_out_mutants": timed_out, "kill_rate": kill_rate, "survived": survived}

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5X V23 Lifter & Verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--engine", choices=("diff_v22", "diff_v34", "smt_v13"), default="diff_v22")
    pb.add_argument("--min-size", type=int, default=128)
    pb.add_argument("--max-size", type=int, default=16384)
    pb.add_argument("--rva-min", type=lambda s: int(s, 0), default=0)
    pb.add_argument("--rva-max", type=lambda s: int(s, 0), default=0x7FFFFFFF)
    pb.add_argument("--limit", type=int, default=0)
    pb.add_argument("--exclude-rvas", type=str, default="", help="Comma-separated hex RVAs to exclude")
    pb.add_argument("--batch-size", type=int, default=8)
    pb.add_argument("--chunk-max-fns", type=int, default=24)
    pb.add_argument("--chunk-max-bytes", type=int, default=40000)
    pb.add_argument("--auto-shard", action="store_true")
    pb.add_argument("--shard-max-fns", type=int, default=2500)
    pb.add_argument("--shard-max-bytes", type=int, default=1048576)
    pb.add_argument("--mode", choices=("auto", "direct", "icall"), default="auto")
    pb.add_argument("--jtbl-mode", choices=("none", "only", "all"), default="all")
    pb.add_argument("--workers", type=int, default=15)
    pb.add_argument("--max-probes", type=int, default=24)
    pb.add_argument("--max-solves", type=int, default=160)
    pb.add_argument("--wall-cap", type=float, default=12.0)
    pb.add_argument("--mutant-seed", action="store_true")
    pb.add_argument("--db", type=Path, default=None)
    pb.add_argument("--out-dir", type=Path, required=True)
    pb.add_argument("--manifest", type=Path, required=True)
    pb.add_argument("--cache-dir", type=Path, default=None)
    pb.add_argument("--exclude-manifests", type=Path, nargs="*", default=[])
    pb.add_argument("--include-rvas-file", type=Path, default=None)

    pv = sub.add_parser("verify")
    pv.add_argument("--manifest", type=Path, required=True)
    pv.add_argument("--db", type=Path, default=None)
    pv.add_argument("--workers", type=int, default=15)
    pv.add_argument("--budget-s", type=float, default=20.0)

    pm = sub.add_parser("mutate")
    pm.add_argument("--manifest", type=Path, required=True)
    pm.add_argument("--db", type=Path, default=None)
    pm.add_argument("--sample", type=int, default=50)
    pm.add_argument("--seed", type=int, default=20001)
    pm.add_argument("--min-kill", type=float, default=None)
    pm.add_argument("--workers", type=int, default=15)
    pm.add_argument("--budget-s", type=float, default=15.0)
    pm.add_argument("--max-mutants", type=int, default=2)

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "verify":
        cmd_verify(workers=args.workers, manifest_path=args.manifest, db_path=args.db, budget_s=args.budget_s)
    elif args.cmd == "mutate":
        cmd_mutate(sample=args.sample, seed=args.seed, min_kill=args.min_kill, workers=args.workers, manifest_path=args.manifest, db_path=args.db, budget_s=args.budget_s, max_mutants=args.max_mutants)


if __name__ == "__main__":
    main()
