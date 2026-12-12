"""x64match.smt_prover (extracted & binary-agnostic)."""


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

from x64match.support.abi import (
    _ARG_GPR_ORDER_4, _ARG_GPR_SET_4, CALLER_SAVED_GPRS, FMA_MNEMS, get_chkstk_rvas, get_guest_entry_rsp,
    get_image_base, GPR_TABLE, _IAT_WIN64_SIGS, _INT_KIND_TO_W, is_pe_va, JCC_MAP, _resolve_iat_thunk,
    _SCALAR_COMPAT_F32_MNEMS, _SCALAR_COMPAT_F64_MNEMS, SCALAR_F32_MNEMS, SCALAR_F64_MNEMS,
    _SCALAR_FALSE_DEP_OP1_MNEMS, _V5_EXTRA_WRITE_ONLY_OP0, _V5_WRITE_FULL_GPR_MNEMS, _W_TO_INT_KIND,
    _WRITE_ONLY_OP0_2OP, XMM_TABLE, YMM_TABLE,
)
_DAG_CALLER_SAVED_GPRS = CALLER_SAVED_GPRS



"""Phase 5Q V13.1 DWARF-Guided Binary-vs-Binary Cutpoint SMT Equivalence Verifier (`tier = "smt_bin_equiv"`).

V13.1 Sound Upgrades over V12: lazy esc_epochs + zero_ranges, short-diamond If-merging, PE+COFF jump tables,
Houdini lin_pairs (1-op & 2-op)/aff_pairs/c_aff32_pairs/spill-vs-reg weakening, unrolled-loop retry, BFS bisection, concrete IEEE-754 vcmp + exact BV shifts.

Proves equivalence directly between raw x86-64 machine code in `target PE` and
the Win64-MSVC `-O2` compiled COFF object (`parse_and_relocate_coff`).

Architecture & Soundness Guarantees:
1. Bit-identical `.text` check: compiles BOTH clean `.obj` (`-O2 ...`) and
   debug `.obj` (`-O2 ... -gdwarf-4`) and asserts every function's relocated
   machine bytes match bit-for-bit before proving. DWARF labels/locations are
   strictly untrusted hints (with leading `nop` padding skipped so cutpoints
   align with Clang's loop headers).
2. Minimal initial cutpoints (`{entry} U {dom/Tarjan loop headers}`) + post-call
   cutpoints + adaptive midpoint DWARF bisection on `too_many_segment_paths`.
3. Canonical Block-Map EUF-Memory (`MemSort`: `mld_N`, `mst_N`) with `QF_UFBV`
   fast path + exact `QF_AUFBV` byte-`Array` DAG lowering fallback (`_to_array`)
   before reporting any overlap/memory/target mismatch.
4. Totality check at every cutpoint (`Not(Or(paths))` MUST be `UNSAT`; `unknown`
   or empty path sets ALWAYS fail).
5. Escaped-stack tracking with isomorphic pointer delta (`stk_delta`) +
   escaped-struct qword pointer equivalence + 512B escaped-buffer havoc across
   opaque calls + Houdini inductive weakening to fixed point.
6. Indirect calls checked via `otgt == ctgt`, memory equivalence, and all 4
   Win64 volatile arg slots (`rcx..r9`, `xmm0..xmm3`); bounded jump tables
   branched via PE/COFF read-only memory.
"""

def inspect_callee_arity_v11_base(
    pe: PeContext,
    rva: int,
    cache: dict[Any, Any],
    _visiting: set[int] | None = None,
) -> tuple[dict[int, str], list[int], list[int]]:
    """Isolated V11 Win64 callee ABI inspector (zero collision with V2 int keys, `sbb` zero-idiom, IAT tail-jumps)."""
    bcache: dict[int, tuple[dict[int, str], list[int], list[int]]] = cache.setdefault("__v11_base__", {})
    if rva in bcache:
        return bcache[rva]
    visiting = _visiting if _visiting is not None else set()
    if rva in visiting:
        return ({}, [], [])
    iat_name = _resolve_iat_thunk(pe, rva)
    if iat_name is not None:
        fname = iat_name.split("!", 1)[1] if "!" in iat_name else iat_name
        sig = _IAT_WIN64_SIGS.get(fname)
        if sig is not None:
            res = (dict(sig[0]), list(sig[1]), list(sig[2]))
            if _visiting is None:
                bcache[rva] = res
            return res
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = ({0: "u64", 1: "u64", 2: "u64", 3: "u64"}, [0, 1, 2, 3], [])
        if _visiting is None:
            bcache[rva] = res
        return res

    visiting.add(rva)
    try:
        insns = pe.disasm(rva, min(sz, 1024))
        by_rva = {ins.address - get_image_base(): ins for ins in insns}
        ordered = [ins.address - get_image_base() for ins in insns]
        idx_map = {ir: i for i, ir in enumerate(ordered)}
        end_rva = rva + min(sz, 1024)

        read_gpr_widths: dict[int, int] = {}
        read_xmm_kinds: dict[int, set[str]] = {}
        read_xmm_vpinsr_only: dict[int, set[str]] = {}

        def _note_gpr_slot(ai: int, w: int) -> None:
            cw = 1 if w <= 1 else (2 if w == 2 else (4 if w <= 4 else 8))
            if cw > read_gpr_widths.get(ai, 0):
                read_gpr_widths[ai] = cw

        queue: list[tuple[int, int, dict[str, int], set[int], dict[int, int]]] = [(rva, 0, {}, set(), {})]
        block_in: dict[int, tuple[int, dict[str, int], set[int]]] = {}
        blocks_seen = 0

        def _reg_xmm_idx(rn: str) -> int | None:
            if rn in XMM_TABLE:
                return XMM_TABLE[rn]
            if rn in YMM_TABLE:
                return YMM_TABLE[rn]
            return None

        while queue and blocks_seen < 24:
            cur, rsp_off, wgpr, wxmm, xalias = queue.pop(0)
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
                    rsp_off -= 8
                    i += 1
                    continue
                if m == "pop" and ops and ops[0].type == X86_OP_REG:
                    rn = ins.reg_name(ops[0].reg)
                    if rn in GPR_TABLE:
                        wgpr[GPR_TABLE[rn][0]] = 8
                    rsp_off += 8
                    i += 1
                    continue
                if m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                    if ops[1].type == X86_OP_IMM:
                        delta = int(ops[1].imm)
                        rsp_off = (rsp_off - delta) if m == "sub" else (rsp_off + delta)
                    i += 1
                    continue

                if m == "jmp":
                    is_direct = bool(ops and ops[0].type == X86_OP_IMM)
                    tgt = pe.rip_target(ins) if is_direct else None
                    if tgt is not None and ir < tgt < end_rva and tgt in idx_map:
                        queue.append((tgt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
                    elif tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v11_base(pe, tgt, cache, visiting)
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
                        sig = _IAT_WIN64_SIGS.get(fname) if fname else None
                        if sig is not None:
                            sub_sk, sub_ri, sub_rx = sig
                            for ai in sub_ri:
                                w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                                if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req and ai not in wxmm and ai not in read_xmm_kinds:
                                    _note_gpr_slot(ai, w_req)
                                elif ai >= 4 and rsp_off == 0:
                                    _note_gpr_slot(ai, w_req)
                            for xi in sub_rx:
                                if xi not in wxmm:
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
                        queue.append((tgt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
                    if nxt in idx_map:
                        queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
                    break

                if m == "call":
                    tgt = pe.rip_target(ins) if (ops and ops[0].type == X86_OP_IMM) else None
                    if tgt in get_chkstk_rvas():
                        i += 1
                        continue
                    if tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v11_base(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    for vg in _DAG_CALLER_SAVED_GPRS:
                        wgpr[vg] = 8
                    for vx in range(6):
                        wxmm.add(vx)
                        xalias.pop(vx, None)
                    i += 1
                    continue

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
                    if s_xi is not None and s_xi < 4 and s_xi not in wxmm and d_xi is not None:
                        xalias[d_xi] = s_xi
                        wxmm.add(d_xi)
                        i += 1
                        continue

                if not is_const_gen:
                    for oidx, op in enumerate(ops):
                        if oidx == 1 and skip_op1_false_dep:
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
                            if bname == "rsp" and not iname:
                                entry_rel = op.mem.disp + rsp_off
                                if 0x28 <= entry_rel <= 0x40 and (entry_rel - 0x28) % 8 == 0:
                                    _note_gpr_slot(4 + (entry_rel - 0x28) // 8, op.size if op.size in (1, 2, 4, 8) else 8)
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
                                        else:
                                            if m in SCALAR_F32_MNEMS:
                                                k_x = "f32"
                                            elif m in SCALAR_F64_MNEMS:
                                                k_x = "f64"
                                            elif m in _SCALAR_COMPAT_F32_MNEMS:
                                                k_x = "sc32"
                                            elif m in _SCALAR_COMPAT_F64_MNEMS:
                                                k_x = "sc64"
                                            else:
                                                k_x = "v128"
                                            read_xmm_kinds.setdefault(orig_xi, set()).add(k_x)

                if m == "mulx" and wgpr.get("rdx", 0) < (ops[0].size if ops else 8):
                    _note_gpr_slot(1, ops[0].size if ops else 8)
                if m in ("div", "idiv") and ops and ops[0].size >= 2 and wgpr.get("rdx", 0) < ops[0].size:
                    _note_gpr_slot(1, ops[0].size)

                _NO_WRITE_OP0 = frozenset({
                    "cmp", "test", "bt", "div", "idiv", "mul",
                    "ucomiss", "vucomiss", "comiss", "vcomiss",
                    "ucomisd", "vucomisd", "comisd", "vcomisd",
                    "ptest", "vptest", "vtestps", "vtestpd",
                })
                if m not in _NO_WRITE_OP0 and not (m == "imul" and len(ops) == 1) and ops and ops[0].type == X86_OP_REG:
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
                    queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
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

def _extra_callee_saved_xmm_reads_v11(
    pe_ctx: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
    depth: int = 0,
    seen: set[int] | None = None,
) -> set[int]:
    """Detect xmm0..3 copied into callee-saved xmm6..15 or forwarded across calls/jumps."""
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
                _, _, sub_rx = inspect_callee_arity_v11_base(pe_ctx, tgt, arity_cache)
                sub_ext = _extra_callee_saved_xmm_reads_v11(pe_ctx, tgt, arity_cache, depth + 1, seen)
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

def inspect_callee_arity_v11(
    pe_ctx: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
    *,
    include_extra_cs_xmm: bool = True,
) -> tuple[dict[int, str], list[int], list[int]]:
    """V11 isolated callee arity inspector: clean V11 base + `__chkstk`-aware `s4..s15` + callee-saved XMM reads."""
    fcache_key = "__v11_full_ex__" if include_extra_cs_xmm else "__v11_full_noex__"
    fcache: dict[int, tuple[dict[int, str], list[int], list[int]]] = arity_cache.setdefault(fcache_key, {})
    if rva in fcache:
        return fcache[rva]

    slot_kinds_b, read_int_b, read_xmm_b = inspect_callee_arity_v11_base(pe_ctx, rva, arity_cache)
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
                    if ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in ("eax", "rax", "al", "ax"):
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
        for xi in _extra_callee_saved_xmm_reads_v11(pe_ctx, rva, arity_cache):
            if xi < 4 and xi not in ri_set and xi not in rx_set:
                rx_set.add(xi)
                slot_kinds.setdefault(xi, "v128")
    res = (slot_kinds, sorted(ri_set), sorted(rx_set))
    fcache[rva] = res
    return res

def _find_llvm_dwarfdump() -> Path:
    cands = (
        (
            os.environ.get("X64MATCH_DWARFDUMP"),
            os.environ.get("LLVM_DWARFDUMP"),
            "/opt/homebrew/opt/llvm/bin/llvm-dwarfdump",
            shutil.which("llvm-dwarfdump"),
            "/usr/bin/llvm-dwarfdump",
        )
        if sys.platform == "darwin"
        else (
            os.environ.get("X64MATCH_DWARFDUMP"),
            os.environ.get("LLVM_DWARFDUMP"),
            shutil.which("llvm-dwarfdump"),
            "/usr/bin/llvm-dwarfdump",
        )
    )
    for cand in cands:
        if cand and Path(cand).exists():
            return Path(cand)
    return Path("llvm-dwarfdump")

LLVM_DWARFDUMP = _find_llvm_dwarfdump()

ALL_GPRS = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]

CALLER_SAVED_GPRS = ["rax", "rcx", "rdx", "r8", "r9", "r10", "r11"]

CALLEE_SAVED_GPRS = ["rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"]

RSP0 = get_guest_entry_rsp()

STK_LO = RSP0 - 0x400000

STK_HI = RSP0 + 0x200

REG_INFO: dict[str, tuple[str, int, int]] = {}

for _r in ALL_GPRS:
    REG_INFO[_r] = (_r, 64, 0)

for _r32, _r64 in [("eax", "rax"), ("ecx", "rcx"), ("edx", "rdx"), ("ebx", "rbx"), ("esp", "rsp"), ("ebp", "rbp"), ("esi", "rsi"), ("edi", "rdi")]:
    REG_INFO[_r32] = (_r64, 32, 0)
    REG_INFO[_r32[1:]] = (_r64, 16, 0)

for _b8, _r64 in [("al", "rax"), ("cl", "rcx"), ("dl", "rdx"), ("bl", "rbx"), ("spl", "rsp"), ("bpl", "rbp"), ("sil", "rsi"), ("dil", "rdi")]:
    REG_INFO[_b8] = (_r64, 8, 0)

for _h8, _r64 in [("ah", "rax"), ("ch", "rcx"), ("dh", "rdx"), ("bh", "rbx")]:
    REG_INFO[_h8] = (_r64, 8, 8)

for _n in range(8, 16):
    REG_INFO[f"r{_n}d"] = (f"r{_n}", 32, 0)
    REG_INFO[f"r{_n}w"] = (f"r{_n}", 16, 0)
    REG_INFO[f"r{_n}b"] = (f"r{_n}", 8, 0)

for _i in range(16):
    REG_INFO[f"xmm{_i}"] = (f"ymm{_i}", 128, 0)
    REG_INFO[f"ymm{_i}"] = (f"ymm{_i}", 256, 0)

DWARF_REG_MAP: dict[str, str] = {
    "RAX": "rax", "RDX": "rdx", "RCX": "rcx", "RBX": "rbx",
    "RSI": "rsi", "RDI": "rdi", "RBP": "rbp", "RSP": "rsp",
    "R8": "r8", "R9": "r9", "R10": "r10", "R11": "r11",
    "R12": "r12", "R13": "r13", "R14": "r14", "R15": "r15",
}

for _i in range(16):
    DWARF_REG_MAP[f"XMM{_i}"] = f"xmm{_i}"
    DWARF_REG_MAP[f"YMM{_i}"] = f"ymm{_i}"

MemSort = z3.DeclareSort("MemSort")

_MEM_LD = {nb: z3.Function(f"mld_{nb}", MemSort, z3.BitVecSort(64), z3.BitVecSort(nb * 8)) for nb in (1, 2, 4, 8, 16, 32)}

_MEM_ST = {nb: z3.Function(f"mst_{nb}", MemSort, z3.BitVecSort(64), z3.BitVecSort(nb * 8), MemSort) for nb in (1, 2, 4, 8, 16, 32)}

_ZERO_BV64 = z3.BitVecVal(0, 64)

_ARRAY_SORT = z3.ArraySort(z3.BitVecSort(64), z3.BitVecSort(8))

_UF_CACHE: dict[Any, Any] = {}

_WORKER_STATE: dict[str, Any] = {}

def bv(v: int, w: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v & ((1 << w) - 1), w)

def z3_or(lst: list[Any]) -> Any:
    return lst[0] if len(lst) == 1 else z3.Or(*lst)

def z3_and(lst: list[Any]) -> Any:
    return lst[0] if len(lst) == 1 else z3.And(*lst)

def get_uf(name: str, arg_bits: tuple[int, ...], ret_bits: int) -> Any:
    k = (name, arg_bits, ret_bits)
    if k not in _UF_CACHE:
        _UF_CACHE[k] = z3.Function(
            f"uf_{name}_{'_'.join(map(str, arg_bits))}_{ret_bits}",
            *[z3.BitVecSort(b) for b in arg_bits],
            z3.BitVecSort(ret_bits),
        )
    return _UF_CACHE[k]

def get_bf(name: str, arg_bits: tuple[int, ...]) -> Any:
    k = ("b", name, arg_bits)
    if k not in _UF_CACHE:
        _UF_CACHE[k] = z3.Function(
            f"bf_{name}_{'_'.join(map(str, arg_bits))}",
            *[z3.BitVecSort(b) for b in arg_bits],
            z3.BoolSort(),
        )
    return _UF_CACHE[k]

def _ast_contains(root: Any, target: Any) -> bool:
    """Return True iff `target` appears as a sub-expression of `root`."""
    if root.eq(target):
        return True
    seen: set[int] = set()
    keep: list[Any] = [root]
    st = [root]
    while st:
        cur = st.pop()
        if cur.eq(target):
            return True
        cid = cur.get_id()
        if cid in seen:
            continue
        seen.add(cid)
        if z3.is_app(cur):
            for i in range(cur.num_args()):
                ch = cur.arg(i)
                keep.append(ch)
                st.append(ch)
    return False

def split_add_const(expr: Any) -> tuple[Any, int]:
    """Decompose 64-bit additive tree into (symbolic_base, 64-bit constant offset)."""
    if expr.size() != 64:
        return expr, 0
    if z3.is_bv_value(expr):
        return _ZERO_BV64, expr.as_long()
    terms: list[Any] = []
    const_sum = 0
    stack = [expr]
    while stack:
        cur = stack.pop()
        if z3.is_bv_value(cur):
            const_sum = (const_sum + cur.as_long()) & ((1 << 64) - 1)
        elif z3.is_app(cur) and cur.decl().kind() == z3.Z3_OP_BADD:
            for a in cur.children():
                stack.append(a)
        else:
            terms.append(cur)
    if not terms:
        return _ZERO_BV64, const_sum
    if const_sum == 0 and len(terms) == 1:
        return terms[0], 0
    if len(terms) == 1:
        return terms[0], const_sum
    terms.sort(key=lambda t: t.get_id())
    base = terms[0]
    for t in terms[1:]:
        base = base + t
    return z3.simplify(base), const_sum

def canonical_mem_from_blocks(base_mem: Any, blocks: list[tuple[Any, dict[int, Any]]]) -> Any:
    m = base_mem
    for base, bmap in blocks:
        offs = sorted(bmap.keys())
        i = 0
        n = len(offs)
        while i < n:
            o0 = offs[i]
            for sz in (8, 4, 2, 1):
                if i + sz <= n and all(offs[i + k] == ((o0 + k) & ((1 << 64) - 1)) for k in range(sz)):
                    val = bmap[o0] if sz == 1 else z3.Concat(*[bmap[offs[i + k]] for k in range(sz - 1, -1, -1)])
                    ea = bv(o0, 64) if base.eq(_ZERO_BV64) else z3.simplify(base + bv(o0, 64))
                    m = _MEM_ST[sz](m, ea, z3.simplify(val))
                    i += sz
                    break
    return m

def _euf_expr_to_array(expr: Any, memo: dict[int, Any]) -> Any:
    """Exact memoized DAG lowering from `MemSort` (`mld_N`, `mst_N`) to byte `ArraySort` (`QF_AUFBV`)."""
    eid = expr.get_id()
    if eid in memo:
        return memo[eid]
    if not z3.is_app(expr):
        memo[eid] = expr
        return expr
    decl = expr.decl()
    name = decl.name()
    nargs = expr.num_args()
    if nargs == 0:
        if expr.sort() == MemSort:
            res = z3.Const(name, _ARRAY_SORT)
        else:
            res = expr
        memo[eid] = res
        return res
    new_args = [_euf_expr_to_array(expr.arg(i), memo) for i in range(nargs)]
    if name.startswith("mst_"):
        nb = int(name[4:])
        arr, addr, val = new_args
        for k in range(nb):
            arr = z3.Store(arr, addr + bv(k, 64), z3.Extract(k * 8 + 7, k * 8, val))
        memo[eid] = arr
        return arr
    if name.startswith("mld_"):
        nb = int(name[4:])
        arr, addr = new_args
        bs = [z3.Select(arr, addr + bv(k, 64)) for k in range(nb)]
        res = bs[0] if nb == 1 else z3.Concat(*reversed(bs))
        memo[eid] = res
        return res
    kind = decl.kind()
    if kind == z3.Z3_OP_UNINTERPRETED:
        # Rebuild UF if any argument was lowered from MemSort, else apply original decl cleanly
        res = decl(*new_args)
    elif kind == z3.Z3_OP_ITE:
        res = z3.If(new_args[0], new_args[1], new_args[2])
    elif kind == z3.Z3_OP_AND:
        res = z3_and(new_args) if new_args else z3.BoolVal(True)
    elif kind == z3.Z3_OP_OR:
        res = z3_or(new_args) if new_args else z3.BoolVal(False)
    elif kind == z3.Z3_OP_NOT:
        res = z3.Not(new_args[0])
    elif kind == z3.Z3_OP_EQ:
        res = (new_args[0] == new_args[1])
    else:
        res = decl(*new_args)
    memo[eid] = res
    return res

def lower_list_to_array(conds: list[Any], memo: dict[int, Any] | None = None) -> list[Any]:
    if memo is None:
        memo = {}
    return [_euf_expr_to_array(c, memo) for c in conds]

def read_rom_bytes(va: int, nb: int, coff_ro: dict[int, int], pe_ctx: PeContext) -> bytes | None:
    if va in coff_ro and all((va + k) in coff_ro for k in range(nb)):
        return bytes(coff_ro[va + k] for k in range(nb))
    if pe_ctx.image_base <= va < pe_ctx.image_base + 0x10000000:
        rva = va - pe_ctx.image_base
        for s in pe_ctx.sections:
            if s["vaddr"] <= rva and (rva + nb) <= s["vaddr"] + s["rsize"] and (s["chars"] & 0x80000000) == 0:
                return pe_ctx.read_bytes(rva, nb)
    return None

def find_coff_stubs(coff_clean: Any) -> dict[int, str]:
    stubs: dict[int, str] = {}
    for sec in coff_clean.sections:
        if sec.perm != "RX":
            continue
        raw = bytes(sec.data)
        for pat, name in ((_STUB_MEMSET, "memset"), (_STUB_MEMCPY, "memcpy")):
            idx = 0
            while True:
                p = raw.find(pat, idx)
                if p < 0:
                    break
                stubs[sec.va + p] = name
                idx = p + len(pat)
    for nm, va in coff_clean.symbols.items():
        if nm in ("memset", "memcpy", "__memset", "__memcpy"):
            stubs[va] = nm
    return stubs

def _scan_jtbl_targets(
    insns: dict[int, Any],
    coff_ro: dict[int, int],
    pe_ctx: PeContext,
    *,
    is_cand: bool,
    db_jts: list[tuple[int, int]] | None = None,
) -> dict[int, list[int]]:
    """Collect indirect jump -> switch arm target VAs for CFG loop analysis (untrusted hints only)."""
    import struct
    sorted_vas = sorted(insns.keys())
    va_to_idx = {va: i for i, va in enumerate(sorted_vas)}
    out: dict[int, list[int]] = {}
    known_tbs: list[tuple[int, int]] = []
    if (not is_cand) and db_jts:
        for tr, tc in db_jts:
            known_tbs.append((pe_ctx.image_base + int(tr), min(256, max(2, int(tc)))))
    for jva in sorted_vas:
        ins = insns[jva]
        if ins.mnemonic != "jmp" or not ins.operands or ins.operands[0].type == X86_OP_IMM:
            continue
        idx = va_to_idx[jva]
        cand_tbs: list[tuple[int, int]] = []
        for k in range(max(0, idx - 12), idx):
            pk = insns[sorted_vas[k]]
            if pk.mnemonic == "lea" and len(pk.operands) == 2 and pk.operands[1].type == X86_OP_MEM:
                mm = pk.operands[1].mem
                if mm.base == X86_REG_RIP and mm.index == 0:
                    tva = pk.address + pk.size + int(mm.disp)
                    cand_tbs.append((tva, 256))
        if not cand_tbs and known_tbs:
            cand_tbs.extend(known_tbs)
        arms: list[int] = []
        for tva, max_n in cand_tbs:
            # Try signed int32 relative to table_va (Clang / MSVC PIC table), then u32 RVA (PE), then u64 VA
            mode_arms: list[int] = []
            for mode_sz in (4, 8):
                tmp: list[int] = []
                for ei in range(max_n):
                    raw = read_rom_bytes(tva + ei * mode_sz, mode_sz, coff_ro, pe_ctx)
                    if raw is None:
                        break
                    if mode_sz == 4:
                        rel_i = struct.unpack("<i", raw)[0]
                        cand_t = (tva + rel_i) & ((1 << 64) - 1)
                        if cand_t not in insns and not is_cand:
                            u32_i = struct.unpack("<I", raw)[0]
                            cand_t2 = pe_ctx.image_base + u32_i
                            if cand_t2 in insns:
                                cand_t = cand_t2
                    else:
                        cand_t = struct.unpack("<Q", raw)[0]
                    if cand_t not in insns:
                        break
                    if cand_t not in tmp:
                        tmp.append(cand_t)
                if len(tmp) >= 2:
                    mode_arms = tmp
                    break
            if len(mode_arms) >= 2:
                arms = mode_arms
                break
        if arms:
            out[jva] = arms
    return out

def _analyze_cfg_cuts(
    insns: dict[int, Any],
    entry_va: int,
    jtbl_targets: dict[int, list[int]] | None = None,
) -> tuple[set[int], list[int], int]:
    leaders = {entry_va}
    jcc_count = 0
    for va, ins in insns.items():
        m = ins.mnemonic
        nxt = va + ins.size
        if m == "jmp" or m.startswith("j"):
            if m != "jmp":
                jcc_count += 1
            if ins.operands and ins.operands[0].type == X86_OP_IMM:
                tgt = ins.operands[0].imm
                if tgt in insns:
                    leaders.add(tgt)
            if m != "jmp" and nxt in insns:
                leaders.add(nxt)
    if jtbl_targets:
        for tgts in jtbl_targets.values():
            for t in tgts:
                if t in insns:
                    leaders.add(t)
    sorted_l = sorted(leaders)
    bb_insns: dict[int, list[Any]] = {}
    bb_succs: dict[int, list[int]] = {}
    bb_preds: dict[int, set[int]] = defaultdict(set)
    for idx, lva in enumerate(sorted_l):
        end_va = sorted_l[idx + 1] if idx + 1 < len(sorted_l) else (1 << 63)
        cur = lva
        lst = []
        while cur in insns and cur < end_va:
            ins = insns[cur]
            lst.append(ins)
            cur += ins.size
            if ins.mnemonic in ("jmp", "ret", "int3", "ud2") or ins.mnemonic.startswith("j"):
                break
        if not lst:
            continue
        bb_insns[lva] = lst
        last = lst[-1]
        m = last.mnemonic
        succs: list[int] = []
        if m == "jmp":
            if last.operands and last.operands[0].type == X86_OP_IMM and last.operands[0].imm in leaders:
                succs.append(last.operands[0].imm)
            elif jtbl_targets and last.address in jtbl_targets:
                for t in jtbl_targets[last.address]:
                    if t in leaders:
                        succs.append(t)
        elif m.startswith("j"):
            if last.operands and last.operands[0].type == X86_OP_IMM and last.operands[0].imm in leaders:
                succs.append(last.operands[0].imm)
            if (last.address + last.size) in leaders:
                succs.append(last.address + last.size)
        elif m not in ("ret", "int3", "ud2"):
            if (last.address + last.size) in leaders:
                succs.append(last.address + last.size)
        bb_succs[lva] = succs
        for s in succs:
            bb_preds[s].add(lva)
    reach: set[int] = set()
    st = [entry_va]
    while st:
        u = st.pop()
        if u in reach or u not in bb_insns:
            continue
        reach.add(u)
        st.extend(bb_succs.get(u, []))
    dom = {u: (set([entry_va]) if u == entry_va else set(reach)) for u in reach}
    changed = True
    while changed:
        changed = False
        for u in reach:
            if u == entry_va:
                continue
            ps = [p for p in bb_preds[u] if p in reach]
            if not ps:
                continue
            nd = set.intersection(*(dom[p] for p in ps)) | {u}
            if nd != dom[u]:
                dom[u] = nd
                changed = True
    headers: set[int] = set()
    for u in reach:
        for v in bb_succs.get(u, []):
            if v in dom.get(u, set()):
                headers.add(v)
    # Iterative Tarjan SCC detection (handles arbitrarily deep CFGs without RecursionError)
    index: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    stack: list[int] = []
    on_st: set[int] = set()
    idx_c = 0
    if entry_va in reach:
        call_st: list[tuple[int, int]] = [(entry_va, 0)]
        index[entry_va] = lowlink[entry_va] = idx_c
        idx_c += 1
        stack.append(entry_va)
        on_st.add(entry_va)
        while call_st:
            u, si = call_st[-1]
            succs_u = [v for v in bb_succs.get(u, []) if v in reach]
            if si < len(succs_u):
                v = succs_u[si]
                call_st[-1] = (u, si + 1)
                if v not in index:
                    index[v] = lowlink[v] = idx_c
                    idx_c += 1
                    stack.append(v)
                    on_st.add(v)
                    call_st.append((v, 0))
                elif v in on_st:
                    if index[v] < lowlink[u]:
                        lowlink[u] = index[v]
            else:
                call_st.pop()
                if call_st:
                    p = call_st[-1][0]
                    if lowlink[u] < lowlink[p]:
                        lowlink[p] = lowlink[u]
                if lowlink[u] == index[u]:
                    scc = []
                    while True:
                        w = stack.pop()
                        on_st.remove(w)
                        scc.append(w)
                        if w == u:
                            break
                    if len(scc) > 1 or (u in bb_succs.get(u, [])):
                        if not any(w in headers for w in scc):
                            headers.add(min(scc))
    joins = sorted(u for u in reach if len(bb_preds[u] & reach) >= 2)
    return headers, joins, jcc_count

def find_loop_headers_exact(
    insns: dict[int, Any],
    entry_va: int,
    jtbl_targets: dict[int, list[int]] | None = None,
) -> set[int]:
    return _analyze_cfg_cuts(insns, entry_va, jtbl_targets)[0]

def parse_dwarf_hints(obj_dbg: Path) -> dict[str, dict[str, Any]]:
    p = subprocess.run(
        [str(LLVM_DWARFDUMP), "--debug-info", str(obj_dbg)],
        capture_output=True,
        text=True,
        check=True,
    )
    funcs: dict[str, dict[str, Any]] = {}
    cur_fn: dict[str, Any] | None = None
    cur_tag: str | None = None
    cur_attrs: dict[str, Any] = {}

    def flush_tag() -> None:
        nonlocal cur_fn
        if cur_tag == "DW_TAG_subprogram":
            ln = cur_attrs.get("DW_AT_linkage_name") or cur_attrs.get("DW_AT_name")
            if ln and "DW_AT_low_pc" in cur_attrs:
                cur_fn = {
                    "low_pc": int(cur_attrs["DW_AT_low_pc"], 16),
                    "labels": {},
                    "vars": {},
                    "stk_fbreg": None,
                }
                funcs[ln] = cur_fn
                if cur_attrs.get("DW_AT_name"):
                    funcs[cur_attrs["DW_AT_name"]] = cur_fn
            else:
                cur_fn = None
        elif cur_tag == "DW_TAG_label" and cur_fn is not None:
            nm = cur_attrs.get("DW_AT_name")
            lp = cur_attrs.get("DW_AT_low_pc")
            if nm and lp:
                cur_fn["labels"][nm] = int(lp, 16) - cur_fn["low_pc"]
        elif cur_tag in ("DW_TAG_variable", "DW_TAG_formal_parameter") and cur_fn is not None:
            nm = cur_attrs.get("DW_AT_name")
            if nm == "stk":
                for _, _, loc_s in cur_attrs.get("locs", []):
                    m = re.search(r"DW_OP_fbreg ([+-]?\d+)", loc_s)
                    if m:
                        cur_fn["stk_fbreg"] = int(m.group(1))
            elif nm and cur_attrs.get("locs"):
                cur_fn["vars"][nm] = cur_attrs["locs"]

    in_loc = False
    for line in p.stdout.splitlines():
        m_tag = re.match(r"^0x[0-9a-f]+:\s+(DW_TAG_\w+)", line)
        if m_tag:
            flush_tag()
            cur_tag = m_tag.group(1)
            cur_attrs = {}
            in_loc = False
            continue
        if cur_tag is None:
            continue
        if in_loc:
            m_rng = re.match(r"^\s+\[0x([0-9a-f]+),\s*0x([0-9a-f]+)\):\s*(.+)$", line)
            if m_rng:
                base = cur_fn["low_pc"] if cur_fn else 0
                cur_attrs.setdefault("locs", []).append(
                    (int(m_rng.group(1), 16) - base, int(m_rng.group(2), 16) - base, m_rng.group(3).strip())
                )
                continue
            in_loc = False
        m_at = re.match(r"^\s+(DW_AT_\w+)\s+\((.+)\)\s*$", line)
        if m_at:
            at, val = m_at.group(1), m_at.group(2).strip()
            if at in ("DW_AT_name", "DW_AT_linkage_name"):
                ms = re.search(r'"([^"]+)"', val)
                if ms:
                    cur_attrs[at] = ms.group(1)
            elif at == "DW_AT_low_pc":
                mh = re.search(r"0x[0-9a-f]+", val)
                if mh:
                    cur_attrs[at] = mh.group(0)
            elif at == "DW_AT_location":
                if val.startswith("0x"):
                    in_loc = True
                else:
                    cur_attrs.setdefault("locs", []).append((0, 1 << 30, val))
    flush_tag()
    return funcs

def parse_dwarf_expr_to_loc(loc_str: str, cand_rsp: int) -> tuple[str, Any, int] | None:
    m_c = re.match(r"^DW_OP_constu 0x([0-9a-f]+), DW_OP_stack_value$", loc_str)
    if m_c:
        return ("const", int(m_c.group(1), 16), 64)
    m_c2 = re.match(r"^DW_OP_lit(\d+), DW_OP_stack_value$", loc_str)
    if m_c2:
        return ("const", int(m_c2.group(1)), 64)
    m_r = re.match(r"^DW_OP_reg\d+ ([A-Z0-9]+)$", loc_str)
    if m_r and m_r.group(1) in DWARF_REG_MAP:
        rn = DWARF_REG_MAP[m_r.group(1)]
        if rn.startswith(("xmm", "ymm")):
            return ("xmm", int(rn[3:]), 128)
        return ("gpr", rn, 64)
    m_s = re.match(r"^DW_OP_reg\d+ ([A-Z0-9]+), DW_OP_piece 0x([0-9a-f]+)$", loc_str)
    if m_s and m_s.group(1) in DWARF_REG_MAP:
        rn = DWARF_REG_MAP[m_s.group(1)]
        nb = int(m_s.group(2), 16)
        if rn.startswith(("xmm", "ymm")):
            return ("xmm", int(rn[3:]), min(128, nb * 8))
        return ("gpr", rn, nb * 8)
    m_b = re.match(r"^DW_OP_breg7 RSP([+-]\d+)$", loc_str)
    if m_b:
        return ("stk8", cand_rsp + int(m_b.group(1)), 64)
    m_f = re.match(r"^DW_OP_fbreg ([+-]?\d+)$", loc_str)
    if m_f:
        return ("stk8", RSP0 + 8 + int(m_f.group(1)), 64)
    return None

class SymState:
    __slots__ = (
        "regs", "ymm", "gs", "base_mem", "blocks", "stk", "stk_words",
        "stk_writes", "cs_stk_slots", "esc_epochs", "zero_ranges", "mem_reads", "clobbered_regs",
        "written_xmms", "xmm0_unread", "last_arg_kind", "_mem_log",
        "zf", "cf", "sf", "of", "pf",
    )

    def __init__(
        self,
        regs: dict[str, Any],
        ymm: dict[str, Any],
        gs: Any,
        base_mem: Any,
        blocks: list[tuple[Any, dict[int, Any]]] | None = None,
        stk: dict[int, Any] | None = None,
        stk_words: dict[tuple[int, int], Any] | None = None,
        stk_w: set[int] | None = None,
        cs_stk: set[int] | None = None,
        mem_reads: list[tuple[Any, int, Any]] | None = None,
        clobbered_regs: set[str] | None = None,
        written_xmms: set[int] | None = None,
        last_arg_kind: dict[int, str] | None = None,
        esc_epochs: list[tuple[int, int, str, frozenset[int]]] | None = None,
        zero_ranges: list[tuple[int, int]] | None = None,
    ) -> None:
        self.regs = dict(regs)
        self.ymm = dict(ymm)
        self.gs = gs
        self.base_mem = base_mem
        self.blocks = [(b, dict(bm)) for b, bm in blocks] if blocks else []
        self.stk = dict(stk) if stk is not None else {}
        self.stk_words = dict(stk_words) if stk_words is not None else {}
        self.stk_writes = set(stk_w) if stk_w is not None else set()
        self.cs_stk_slots = set(cs_stk) if cs_stk is not None else set()
        self.esc_epochs = list(esc_epochs) if esc_epochs else []
        self.zero_ranges = list(zero_ranges) if zero_ranges else []
        self.mem_reads = list(mem_reads) if mem_reads is not None else []
        self.clobbered_regs = set(clobbered_regs) if clobbered_regs is not None else set()
        self.written_xmms = set(written_xmms) if written_xmms is not None else set()
        self.last_arg_kind = dict(last_arg_kind) if last_arg_kind is not None else {}
        self._mem_log: list[tuple[Any, Any, int]] | None = None
        self.xmm0_unread: bool = False
        self.zf: Any = z3.Bool("uf_zf")
        self.cf: Any = z3.Bool("uf_cf")
        self.sf: Any = z3.Bool("uf_sf")
        self.of: Any = z3.Bool("uf_of")
        self.pf: Any = z3.Bool("uf_pf")

    def clone(self) -> SymState:
        s = SymState(
            self.regs, self.ymm, self.gs, self.base_mem, self.blocks,
            self.stk, self.stk_words, self.stk_writes, self.cs_stk_slots, self.mem_reads,
            self.clobbered_regs, self.written_xmms, self.last_arg_kind, self.esc_epochs, self.zero_ranges,
        )
        s.zf, s.cf, s.sf, s.of, s.pf = self.zf, self.cf, self.sf, self.of, self.pf
        s.xmm0_unread = self.xmm0_unread
        return s

    def trim_zero_ranges(self, lo: int, hi: int, prot_offs: frozenset[int] = frozenset()) -> None:
        if not self.zero_ranges:
            return
        for po in prot_offs:
            pa = lo + po
            if pa not in self.stk and any(zlo <= pa < zhi for zlo, zhi in self.zero_ranges):
                self.stk[pa] = bv(0, 8)
        new_zr: list[tuple[int, int]] = []
        for zlo, zhi in self.zero_ranges:
            if zhi <= lo or zlo >= hi:
                new_zr.append((zlo, zhi))
            else:
                if zlo < lo:
                    new_zr.append((zlo, lo))
                if hi < zhi:
                    new_zr.append((hi, zhi))
        self.zero_ranges = new_zr

    def in_esc_epoch(self, a: int) -> bool:
        for lo, hi, _tag, prot_offs in reversed(self.esc_epochs):
            if lo <= a < hi and (a - lo) not in prot_offs:
                return True
        return False

    def has_writes(self) -> bool:
        return bool(self.blocks)

    def canon_mem(self) -> Any:
        return canonical_mem_from_blocks(self.base_mem, self.blocks)

    def rreg(self, n: str) -> Any:
        base, bits, sh = REG_INFO[n]
        if base.startswith("ymm"):
            if base == "ymm0":
                self.xmm0_unread = False
            return self.ymm[base] if bits == 256 else z3.Extract(127, 0, self.ymm[base])
        v = self.regs[base]
        return v if bits == 64 else z3.Extract(sh + bits - 1, sh, v)

    def wreg(self, n: str, val: Any, *, preserve_ymm_hi: bool = False) -> None:
        base, bits, sh = REG_INFO[n]
        if base.startswith("ymm"):
            xi = int(base[3:])
            self.clobbered_regs.discard(f"xmm{xi}")
            self.written_xmms.add(xi)
            if xi < 4:
                self.last_arg_kind[xi] = "xmm"
            if xi == 0:
                self.xmm0_unread = True
        else:
            self.clobbered_regs.discard(base)
            if base in ("rcx", "rdx", "r8", "r9"):
                self.last_arg_kind[("rcx", "rdx", "r8", "r9").index(base)] = "gpr" 
        if val.size() < bits:
            val = z3.ZeroExt(bits - val.size(), val)
        elif val.size() > bits:
            val = z3.Extract(bits - 1, 0, val)
        if base.startswith("ymm"):
            if bits == 256:
                self.ymm[base] = val
            elif preserve_ymm_hi:
                self.ymm[base] = z3.Concat(z3.Extract(255, 128, self.ymm[base]), val)
            else:
                self.ymm[base] = z3.ZeroExt(128, val)
            return
        if bits == 64:
            self.regs[base] = val
        elif bits == 32:
            self.regs[base] = z3.ZeroExt(32, val)
        elif bits == 16:
            self.regs[base] = z3.Concat(z3.Extract(63, 16, self.regs[base]), val)
        elif bits == 8 and sh == 0:
            self.regs[base] = z3.Concat(z3.Extract(63, 8, self.regs[base]), val)
        else:
            self.regs[base] = z3.Concat(z3.Extract(63, 16, self.regs[base]), val, z3.Extract(7, 0, self.regs[base]))

    def invalidate_stk_words(self, a0: int, nb: int) -> None:
        if not self.stk_words:
            return
        to_del = [k for k in self.stk_words if not (a0 + nb <= k[0] or k[0] + k[1] <= a0)]
        for k in to_del:
            del self.stk_words[k]

    def write_stk(self, a0: int, val: Any, nb: int, *, record_write: bool = True) -> None:
        self.invalidate_stk_words(a0, nb)
        sv = z3.simplify(val)
        if sv.size() < nb * 8:
            sv = z3.ZeroExt(nb * 8 - sv.size(), sv)
        elif sv.size() > nb * 8:
            sv = z3.Extract(nb * 8 - 1, 0, sv)
        self.stk_words[(a0, nb)] = sv
        for k in range(nb):
            self.stk[a0 + k] = z3.simplify(z3.Extract(k * 8 + 7, k * 8, sv))
            if record_write:
                self.stk_writes.add(a0 + k)

    def read_stk(self, a0: int, nb: int) -> Any:
        exact = self.stk_words.get((a0, nb))
        if exact is not None:
            return exact
        bs: list[Any] = []
        for k in range(nb):
            addr = a0 + k
            v = self.stk.get(addr)
            if v is None and self.zero_ranges:
                for zlo, zhi in reversed(self.zero_ranges):
                    if zlo <= addr < zhi:
                        v = bv(0, 8)
                        break
            if v is None and self.esc_epochs:
                for lo, hi, tag, prot_offs in reversed(self.esc_epochs):
                    if lo <= addr < hi and (addr - lo) not in prot_offs:
                        v = z3.BitVec(f"{tag}_{addr - lo}", 8)
                        break
            if v is None:
                v = z3.BitVec(f"in_sarg_{addr - RSP0:x}", 8) if addr >= RSP0 + 0x28 else z3.BitVec(f"usk_{addr:x}", 8)
            bs.append(v)
        return bs[0] if nb == 1 else z3.Concat(*reversed(bs))

    def rmem(self, ea: Any, nb: int, coff_ro: dict[int, int], pe_ctx: PeContext) -> Any:
        ea_s = z3.simplify(ea)
        if nb == 8 and ea_s.eq(z3.simplify(self.gs + bv(0x58, 64))):
            return z3.BitVec("in_teb_tls_ptr", 64)
        if z3.is_bv_value(ea_s):
            a0 = ea_s.as_long()
            if STK_LO <= a0 and a0 + nb <= STK_HI:
                return self.read_stk(a0, nb)
            rom = read_rom_bytes(a0, nb, coff_ro, pe_ctx)
            if rom is not None:
                return bv(int.from_bytes(rom, "little"), nb * 8)
        base, off = split_add_const(ea_s)
        res_bytes: list[Any] = [None] * nb
        stop_idx = -1
        for bi in range(len(self.blocks) - 1, -1, -1):
            bb, bmap = self.blocks[bi]
            if bb.eq(base):
                for k in range(nb):
                    if res_bytes[k] is None:
                        ok = (off + k) & ((1 << 64) - 1)
                        if ok in bmap:
                            res_bytes[k] = bmap[ok]
                if all(b is not None for b in res_bytes):
                    break
            else:
                stop_idx = bi
                break
        if all(b is not None for b in res_bytes):
            return res_bytes[0] if nb == 1 else z3.simplify(z3.Concat(*reversed(res_bytes)))
        cm = canonical_mem_from_blocks(self.base_mem, self.blocks[: stop_idx + 1]) if stop_idx >= 0 else self.base_mem
        if all(b is None for b in res_bytes):
            val = _MEM_LD[nb](cm, ea_s)
            if not self.blocks and nb in (1, 2, 4, 8, 16):
                self.mem_reads.append((ea_s, nb, val))
            return val
        for k in range(nb):
            if res_bytes[k] is None:
                res_bytes[k] = _MEM_LD[1](cm, z3.simplify(ea_s + bv(k, 64)))
        return z3.simplify(z3.Concat(*reversed(res_bytes)))

    def wmem(self, ea: Any, val: Any, nb: int) -> None:
        if val.size() < nb * 8:
            val = z3.ZeroExt(nb * 8 - val.size(), val)
        elif val.size() > nb * 8:
            val = z3.Extract(nb * 8 - 1, 0, val)
        ea_s = z3.simplify(ea)
        if z3.is_bv_value(ea_s):
            a0 = ea_s.as_long()
            if STK_LO <= a0 and a0 + nb <= STK_HI:
                self.write_stk(a0, val, nb, record_write=True)
                return
        if self._mem_log is not None:
            self._mem_log.append((ea_s, z3.simplify(val), nb))
        base, off = split_add_const(ea_s)
        if self.blocks and self.blocks[-1][0].eq(base):
            bmap = self.blocks[-1][1]
        else:
            bmap = {}
            self.blocks.append((base, bmap))
        for k in range(nb):
            bmap[(off + k) & ((1 << 64) - 1)] = z3.simplify(z3.Extract(k * 8 + 7, k * 8, val))

def eval_ea(st: SymState, ins: Any, op: Any) -> Any:
    m = op.mem
    ea = _ZERO_BV64
    if m.segment:
        sn = ins.reg_name(m.segment)
        if sn == "gs":
            ea = st.gs
        elif sn == "fs":
            ea = z3.BitVec("in_fs", 64)
    if m.base:
        bn = ins.reg_name(m.base)
        ea = ea + (bv(ins.address + ins.size, 64) if bn == "rip" else st.rreg(bn))
    if m.index:
        ea = ea + st.rreg(ins.reg_name(m.index)) * bv(m.scale, 64)
    if m.disp:
        ea = ea + bv(m.disp, 64)
    return z3.simplify(ea)

def rop(st: SymState, ins: Any, op: Any, coff_ro: dict[int, int], pe_ctx: PeContext) -> Any:
    if op.type == X86_OP_REG:
        return st.rreg(ins.reg_name(op.reg))
    if op.type == X86_OP_IMM:
        return bv(op.imm, op.size * 8)
    return st.rmem(eval_ea(st, ins, op), op.size, coff_ro, pe_ctx)

def wop(st: SymState, ins: Any, op: Any, val: Any, *, preserve_ymm_hi: bool = False) -> None:
    if op.type == X86_OP_REG:
        st.wreg(ins.reg_name(op.reg), val, preserve_ymm_hi=preserve_ymm_hi)
    else:
        st.wmem(eval_ea(st, ins, op), val, op.size)

def set_sub_fl(st: SymState, a: Any, b: Any, res: Any) -> None:
    w = a.size()
    st.zf = res == bv(0, w)
    st.cf = z3.ULT(a, b)
    st.sf = z3.Extract(w - 1, w - 1, res) == bv(1, 1)
    st.of = z3.And(
        z3.Extract(w - 1, w - 1, a) != z3.Extract(w - 1, w - 1, b),
        z3.Extract(w - 1, w - 1, res) != z3.Extract(w - 1, w - 1, a),
    )

def set_add_fl(st: SymState, a: Any, b: Any, res: Any) -> None:
    w = a.size()
    st.zf = res == bv(0, w)
    st.cf = z3.ULT(res, a)
    st.sf = z3.Extract(w - 1, w - 1, res) == bv(1, 1)
    st.of = z3.And(
        z3.Extract(w - 1, w - 1, a) == z3.Extract(w - 1, w - 1, b),
        z3.Extract(w - 1, w - 1, res) != z3.Extract(w - 1, w - 1, a),
    )

def set_log_fl(st: SymState, res: Any) -> None:
    w = res.size()
    st.zf = res == bv(0, w)
    st.cf = z3.BoolVal(False)
    st.of = z3.BoolVal(False)
    st.sf = z3.Extract(w - 1, w - 1, res) == bv(1, 1)

def cond_z3(st: SymState, cc: str) -> Any:
    return {
        "e": st.zf, "z": st.zf, "ne": z3.Not(st.zf), "nz": z3.Not(st.zf),
        "b": st.cf, "c": st.cf, "nae": st.cf, "ae": z3.Not(st.cf), "nc": z3.Not(st.cf), "nb": z3.Not(st.cf),
        "be": z3.Or(st.cf, st.zf), "na": z3.Or(st.cf, st.zf),
        "a": z3.And(z3.Not(st.cf), z3.Not(st.zf)), "nbe": z3.And(z3.Not(st.cf), z3.Not(st.zf)),
        "s": st.sf, "ns": z3.Not(st.sf), "o": st.of, "no": z3.Not(st.of),
        "l": (st.sf != st.of), "nge": (st.sf != st.of),
        "ge": (st.sf == st.of), "nl": (st.sf == st.of),
        "le": z3.Or(st.zf, st.sf != st.of), "ng": z3.Or(st.zf, st.sf != st.of),
        "g": z3.And(z3.Not(st.zf), st.sf == st.of), "nle": z3.And(z3.Not(st.zf), st.sf == st.of),
        "p": st.pf, "pe": st.pf, "np": z3.Not(st.pf), "po": z3.Not(st.pf),
    }[cc]

def canon_vex_euf(m: str) -> str:
    return m.replace("_oq", "").replace("_os", "").replace("_uq", "").replace("_us", "")

def is_generic_vex_euf(m: str) -> bool:
    return m.startswith((
        "vadd", "vsub", "vmul", "vdiv", "vsqrt", "vrsqrt", "vrcp", "vmin", "vmax",
        "vcvt", "vcmp", "vround", "vhadd", "vhsub", "vdp", "vpmul", "vpadd", "vpsub",
        "vpmin", "vpmax", "vpavg", "vpsll", "vpsrl", "vpsra", "vpsign", "vpack",
        "vpunpck", "vpmov", "vphadd", "vphsub", "vperm", "vpshufb",
        "addss", "addsd", "subss", "subsd", "mulss", "mulsd", "divss", "divsd",
        "minss", "minsd", "maxss", "maxsd", "sqrtss", "sqrtsd", "cvtss", "cvtsd",
    ))

def _unpck_lanes(a: Any, b: Any, elem_bits: int, high: bool) -> Any:
    lanes = a.size() // elem_bits
    half = lanes // 2
    out = []
    # For 256-bit vpunpck* / vunpck*, interleaves within each 128-bit lane!
    if a.size() == 256:
        per128 = 128 // elem_bits
        h128 = per128 // 2
        for blk in (0, per128):
            base = blk + (h128 if high else 0)
            for i in range(h128):
                out.append(z3.Extract((base + i) * elem_bits + elem_bits - 1, (base + i) * elem_bits, a))
                out.append(z3.Extract((base + i) * elem_bits + elem_bits - 1, (base + i) * elem_bits, b))
    else:
        base = half if high else 0
        for i in range(half):
            out.append(z3.Extract((base + i) * elem_bits + elem_bits - 1, (base + i) * elem_bits, a))
            out.append(z3.Extract((base + i) * elem_bits + elem_bits - 1, (base + i) * elem_bits, b))
    return z3.Concat(*reversed(out))

_VEC_SHIFT_OPS: dict[str, tuple[str, int]] = {
    "vpsllw": ("sll", 16), "psllw": ("sll", 16),
    "vpslld": ("sll", 32), "pslld": ("sll", 32),
    "vpsllq": ("sll", 64), "psllq": ("sll", 64),
    "vpsrlw": ("srl", 16), "psrlw": ("srl", 16),
    "vpsrld": ("srl", 32), "psrld": ("srl", 32),
    "vpsrlq": ("srl", 64), "psrlq": ("srl", 64),
    "vpsraw": ("sra", 16), "psraw": ("sra", 16),
    "vpsrad": ("sra", 32), "psrad": ("sra", 32),
    "vpsraq": ("sra", 64), "psraq": ("sra", 64),
}

_AVX_VCMP_IMM: dict[int, str] = {
    0x00: "eq", 0x01: "lt", 0x02: "le", 0x03: "unord",
    0x04: "neq", 0x05: "nlt", 0x06: "nle", 0x07: "ord",
    0x08: "eq_uq", 0x09: "nge", 0x0A: "ngt", 0x0B: "false",
    0x0C: "neq_oq", 0x0D: "ge", 0x0E: "gt", 0x0F: "true",
    0x10: "eq_os", 0x11: "lt_oq", 0x12: "le_oq", 0x13: "unord_s",
    0x14: "neq_us", 0x15: "nlt_uq", 0x16: "nle_uq", 0x17: "ord_s",
    0x18: "eq_us", 0x19: "nge_uq", 0x1A: "ngt_uq", 0x1B: "false_os",
    0x1C: "neq_os", 0x1D: "ge_oq", 0x1E: "gt_oq", 0x1F: "true_us",
}

def _eval_fp_cmp_lane(pred: str, u_a: int, u_b: int, w: int) -> bool | None:
    fmt = "<f" if w == 32 else "<d"
    fa = struct.unpack(fmt, u_a.to_bytes(w // 8, "little"))[0]
    fb = struct.unpack(fmt, u_b.to_bytes(w // 8, "little"))[0]
    un = math.isnan(fa) or math.isnan(fb)
    if pred in ("eq", "eq_oq", "eq_os"):
        return (not un) and (fa == fb)
    if pred in ("lt", "lt_oq", "lt_os"):
        return (not un) and (fa < fb)
    if pred in ("le", "le_oq", "le_os"):
        return (not un) and (fa <= fb)
    if pred in ("ge", "ge_oq", "ge_os"):
        return (not un) and (fa >= fb)
    if pred in ("gt", "gt_oq", "gt_os"):
        return (not un) and (fa > fb)
    if pred in ("neq_oq", "neq_os"):
        return (not un) and (fa != fb)
    if pred in ("ord", "ord_q", "ord_s"):
        return not un
    if pred in ("false", "false_oq", "false_os"):
        return False
    if pred in ("unord", "unord_q", "unord_s"):
        return un
    if pred in ("neq", "neq_uq", "neq_us"):
        return un or (fa != fb)
    if pred in ("nlt", "nlt_uq", "nlt_us"):
        return un or (not (fa < fb))
    if pred in ("nle", "nle_uq", "nle_us"):
        return un or (not (fa <= fb))
    if pred in ("nge", "nge_uq", "nge_us"):
        return un or (not (fa >= fb))
    if pred in ("ngt", "ngt_uq", "ngt_us"):
        return un or (not (fa > fb))
    if pred in ("eq_uq", "eq_us"):
        return un or (fa == fb)
    if pred in ("true", "true_uq", "true_us"):
        return True
    return None

def _try_eval_fp_cmp_or_vec_shift(
    m: str, ins: Any, st: SymState, coff_ro: dict[int, int], pe_ctx: PeContext,
) -> bool:
    ops = ins.operands
    sh = _VEC_SHIFT_OPS.get(m)
    if sh is not None:
        kind, w = sh
        if m.startswith("v") and len(ops) == 3:
            src = rop(st, ins, ops[1], coff_ro, pe_ctx)
            cnt_op = ops[2]
            pres_hi = False
        elif (not m.startswith("v")) and len(ops) == 2:
            src = rop(st, ins, ops[0], coff_ro, pe_ctx)
            cnt_op = ops[1]
            pres_hi = True
        else:
            return False
        if cnt_op.type == X86_OP_IMM:
            cnt = int(cnt_op.imm) & 0xFF
        else:
            cv = z3.simplify(rop(st, ins, cnt_op, coff_ro, pe_ctx))
            if not z3.is_bv_value(cv):
                return False
            cnt = cv.as_long() & 0xFFFFFFFFFFFFFFFF
        nl = src.size() // w
        lanes = []
        for i in range(nl):
            ln = z3.Extract(i * w + w - 1, i * w, src)
            if kind == "sll":
                lanes.append(bv(0, w) if cnt >= w else z3.simplify(ln << bv(cnt, w)))
            elif kind == "srl":
                lanes.append(bv(0, w) if cnt >= w else z3.simplify(z3.LShR(ln, bv(cnt, w))))
            else:
                lanes.append(z3.simplify(ln >> bv(min(cnt, w - 1), w)))
        wop(st, ins, ops[0], z3.Concat(*reversed(lanes)), preserve_ymm_hi=pres_hi)
        return True

    if m.startswith("vcmp") or (m.startswith("cmp") and len(ops) >= 2 and ops[0].size in (16, 32) and m.endswith(("ps", "pd", "ss", "sd"))):
        sfx = m[-2:]
        if sfx not in ("ps", "pd", "ss", "sd"):
            return False
        w = 32 if sfx in ("ps", "ss") else 64
        is_scalar = sfx in ("ss", "sd")
        core = m[1:] if m.startswith("v") else m
        mid = core[3:-2]
        if mid == "":
            if not ops or ops[-1].type != X86_OP_IMM:
                return False
            pred = _AVX_VCMP_IMM.get(int(ops[-1].imm) & 0x1F)
            if pred is None:
                return False
        else:
            pred = mid
        if m.startswith("v"):
            need_n = 4 if mid == "" else 3
            if len(ops) != need_n:
                return False
            a = rop(st, ins, ops[1], coff_ro, pe_ctx)
            b = rop(st, ins, ops[2], coff_ro, pe_ctx)
            pres_hi = False
        else:
            need_n = 3 if mid == "" else 2
            if len(ops) != need_n:
                return False
            a = rop(st, ins, ops[0], coff_ro, pe_ctx)
            b = rop(st, ins, ops[1], coff_ro, pe_ctx)
            pres_hi = True
        if is_scalar and ops[0].size == 16 and a.size() >= w and b.size() >= w:
            l0 = z3.simplify(z3.Extract(w - 1, 0, a))
            r0 = z3.simplify(z3.Extract(w - 1, 0, b))
            if not (z3.is_bv_value(l0) and z3.is_bv_value(r0)):
                return False
            ok = _eval_fp_cmp_lane(pred, l0.as_long(), r0.as_long(), w)
            if ok is None:
                return False
            res0 = bv((1 << w) - 1, w) if ok else bv(0, w)
            hi = z3.Extract(a.size() - 1, w, a)
            wop(st, ins, ops[0], z3.Concat(hi, res0), preserve_ymm_hi=pres_hi)
            return True
        if not is_scalar and a.size() == b.size():
            sa = z3.simplify(a)
            sb = z3.simplify(b)
            if not (z3.is_bv_value(sa) and z3.is_bv_value(sb)):
                return False
            va, vb = sa.as_long(), sb.as_long()
            mask_w = (1 << w) - 1
            nl = a.size() // w
            out_i = 0
            for i in range(nl):
                ok = _eval_fp_cmp_lane(pred, (va >> (i * w)) & mask_w, (vb >> (i * w)) & mask_w, w)
                if ok is None:
                    return False
                if ok:
                    out_i |= (mask_w << (i * w))
            wop(st, ins, ops[0], bv(out_i, a.size()), preserve_ymm_hi=pres_hi)
            return True
    return False

def _exec_straightline_insn(ins: Any, st: SymState, coff_ro: dict[int, int], pe_ctx: PeContext) -> bool:
    m = ins.mnemonic
    ops = ins.operands
    is_sse_legacy = m in ("movaps", "movups", "movapd", "movupd", "movdqu", "movdqa", "movd", "movq", "xorps", "xorpd", "pxor")
    if m in (
        "mov", "movabs", "vmovups", "vmovaps", "vmovupd", "vmovapd", "vmovdqu", "vmovdqa",
        "vmovd", "vmovq", "movaps", "movups", "movapd", "movupd", "movdqu", "movdqa",
        "movnti", "vmovntps", "vmovntpd", "vmovntdq", "movntps", "movntpd", "movntdq",
    ):
        val = rop(st, ins, ops[1], coff_ro, pe_ctx)
        dw = ops[0].size * 8
        if val.size() < dw:
            val = z3.ZeroExt(dw - val.size(), val)
        elif val.size() > dw:
            val = z3.Extract(dw - 1, 0, val)
        wop(st, ins, ops[0], val, preserve_ymm_hi=is_sse_legacy)
    elif m == "movbe":
        val = rop(st, ins, ops[1], coff_ro, pe_ctx)
        nb = val.size() // 8
        bsw = z3.Concat(*[z3.Extract(i * 8 + 7, i * 8, val) for i in range(nb)])
        wop(st, ins, ops[0], bsw)
    elif m in ("vmovss", "vmovsd"):
        w = 32 if m == "vmovss" else 64
        if len(ops) == 3:
            a = rop(st, ins, ops[1], coff_ro, pe_ctx)
            b = rop(st, ins, ops[2], coff_ro, pe_ctx)
            wop(st, ins, ops[0], z3.Concat(z3.Extract(127, w, a), z3.Extract(w - 1, 0, b)))
        elif ops[0].type == X86_OP_MEM:
            wop(st, ins, ops[0], z3.Extract(w - 1, 0, rop(st, ins, ops[1], coff_ro, pe_ctx)))
        else:
            wop(st, ins, ops[0], z3.ZeroExt(128 - w, z3.Extract(w - 1, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))))
    elif m in ("movss", "movsd") and len(ops) == 2:
        w = 32 if m == "movss" else 64
        if ops[0].type == X86_OP_MEM:
            wop(st, ins, ops[0], z3.Extract(w - 1, 0, rop(st, ins, ops[1], coff_ro, pe_ctx)))
        elif ops[1].type == X86_OP_MEM:
            wop(st, ins, ops[0], z3.ZeroExt(128 - w, rop(st, ins, ops[1], coff_ro, pe_ctx)), preserve_ymm_hi=True)
        else:
            a = rop(st, ins, ops[0], coff_ro, pe_ctx)
            b = rop(st, ins, ops[1], coff_ro, pe_ctx)
            wop(st, ins, ops[0], z3.Concat(z3.Extract(127, w, a), z3.Extract(w - 1, 0, b)), preserve_ymm_hi=True)
    elif m in ("vmovlps", "vmovlpd"):
        if len(ops) == 2:
            wop(st, ins, ops[0], z3.Extract(63, 0, rop(st, ins, ops[1], coff_ro, pe_ctx)))
        else:
            wop(st, ins, ops[0], z3.Concat(z3.Extract(127, 64, rop(st, ins, ops[1], coff_ro, pe_ctx)), rop(st, ins, ops[2], coff_ro, pe_ctx)))
    elif m in ("vmovhps", "vmovhpd"):
        if len(ops) == 2:
            wop(st, ins, ops[0], z3.Extract(127, 64, rop(st, ins, ops[1], coff_ro, pe_ctx)))
        else:
            wop(st, ins, ops[0], z3.Concat(rop(st, ins, ops[2], coff_ro, pe_ctx), z3.Extract(63, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))))
    elif m == "vmovlhps":
        a, b = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
        wop(st, ins, ops[0], z3.Concat(z3.Extract(63, 0, b), z3.Extract(63, 0, a)))
    elif m == "vmovhlps":
        a, b = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
        wop(st, ins, ops[0], z3.Concat(z3.Extract(127, 64, a), z3.Extract(127, 64, b)))
    elif m == "vmovddup":
        s = rop(st, ins, ops[1], coff_ro, pe_ctx)
        lo = z3.Extract(63, 0, s)
        wop(st, ins, ops[0], z3.Concat(lo, lo) if ops[0].size == 16 else z3.Concat(z3.Extract(191, 128, s), z3.Extract(191, 128, s), lo, lo))
    elif m == "vmovshdup":
        s = rop(st, ins, ops[1], coff_ro, pe_ctx)
        nl = s.size() // 64
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.Concat(z3.Extract(i * 64 + 63, i * 64 + 32, s), z3.Extract(i * 64 + 63, i * 64 + 32, s)) for i in range(nl)])))
    elif m == "vmovsldup":
        s = rop(st, ins, ops[1], coff_ro, pe_ctx)
        nl = s.size() // 64
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.Concat(z3.Extract(i * 64 + 31, i * 64, s), z3.Extract(i * 64 + 31, i * 64, s)) for i in range(nl)])))
    elif m in ("vbroadcastss", "vpbroadcastd"):
        s = z3.Extract(31, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))
        wop(st, ins, ops[0], z3.Concat(*([s] * (ops[0].size // 4))))
    elif m in ("vbroadcastsd", "vpbroadcastq"):
        s = z3.Extract(63, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))
        wop(st, ins, ops[0], z3.Concat(*([s] * (ops[0].size // 8))))
    elif m in ("vbroadcasti128", "vbroadcastf128"):
        s = rop(st, ins, ops[1], coff_ro, pe_ctx)
        wop(st, ins, ops[0], z3.Concat(s, s))
    elif m == "vpbroadcastb":
        s = z3.Extract(7, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))
        wop(st, ins, ops[0], z3.Concat(*([s] * ops[0].size)))
    elif m == "vpbroadcastw":
        s = z3.Extract(15, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))
        wop(st, ins, ops[0], z3.Concat(*([s] * (ops[0].size // 2))))
    elif m in ("vxorps", "vxorpd", "vpxor"):
        a, b = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
        wop(st, ins, ops[0], bv(0, a.size()) if a.eq(b) else (a ^ b))
    elif m in ("xorps", "xorpd", "pxor"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        wop(st, ins, ops[0], bv(0, a.size()) if a.eq(b) else (a ^ b), preserve_ymm_hi=True)
    elif m in ("vandps", "vandpd", "vpand"):
        wop(st, ins, ops[0], rop(st, ins, ops[1], coff_ro, pe_ctx) & rop(st, ins, ops[2], coff_ro, pe_ctx))
    elif m in ("vandnps", "vandnpd", "vpandn"):
        wop(st, ins, ops[0], (~rop(st, ins, ops[1], coff_ro, pe_ctx)) & rop(st, ins, ops[2], coff_ro, pe_ctx))
    elif m in ("vorps", "vorpd", "vpor"):
        wop(st, ins, ops[0], rop(st, ins, ops[1], coff_ro, pe_ctx) | rop(st, ins, ops[2], coff_ro, pe_ctx))
    elif m in ("vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq"):
        w = {"b": 8, "w": 16, "d": 32, "q": 64}[m[-1]]
        a, b = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
        nl = a.size() // w
        if a.eq(b):
            wop(st, ins, ops[0], bv((1 << a.size()) - 1, a.size()))
        else:
            wop(st, ins, ops[0], z3.Concat(*reversed([z3.If(z3.Extract(i * w + w - 1, i * w, a) == z3.Extract(i * w + w - 1, i * w, b), bv((1 << w) - 1, w), bv(0, w)) for i in range(nl)])))
    elif m in ("vpcmpgtb", "vpcmpgtw", "vpcmpgtd", "vpcmpgtq"):
        w = {"b": 8, "w": 16, "d": 32, "q": 64}[m[-1]]
        a, b = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
        nl = a.size() // w
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.If(z3.Extract(i * w + w - 1, i * w, a) > z3.Extract(i * w + w - 1, i * w, b), bv((1 << w) - 1, w), bv(0, w)) for i in range(nl)])))
    elif m == "vpshufd":
        src, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), ops[2].imm
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.Extract(((imm >> (2 * i)) & 3) * 32 + 31, ((imm >> (2 * i)) & 3) * 32, src) for i in range(4)])))
    elif m == "vpshuflw":
        src, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), ops[2].imm
        lo = z3.Concat(*reversed([z3.Extract(((imm >> (2 * i)) & 3) * 16 + 15, ((imm >> (2 * i)) & 3) * 16, src) for i in range(4)]))
        wop(st, ins, ops[0], z3.Concat(z3.Extract(127, 64, src), lo))
    elif m == "vpshufhw":
        src, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), ops[2].imm
        hi = z3.Concat(*reversed([z3.Extract(64 + ((imm >> (2 * i)) & 3) * 16 + 15, 64 + ((imm >> (2 * i)) & 3) * 16, src) for i in range(4)]))
        wop(st, ins, ops[0], z3.Concat(hi, z3.Extract(63, 0, src)))
    elif m == "vshufps":
        a, b, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), ops[3].imm
        if a.size() == 128:
            l0 = z3.Extract((imm & 3) * 32 + 31, (imm & 3) * 32, a)
            l1 = z3.Extract(((imm >> 2) & 3) * 32 + 31, ((imm >> 2) & 3) * 32, a)
            l2 = z3.Extract(((imm >> 4) & 3) * 32 + 31, ((imm >> 4) & 3) * 32, b)
            l3 = z3.Extract(((imm >> 6) & 3) * 32 + 31, ((imm >> 6) & 3) * 32, b)
            wop(st, ins, ops[0], z3.Concat(l3, l2, l1, l0))
        else:
            parts = []
            for half in (0, 128):
                parts.extend([
                    z3.Extract(half + (imm & 3) * 32 + 31, half + (imm & 3) * 32, a),
                    z3.Extract(half + ((imm >> 2) & 3) * 32 + 31, half + ((imm >> 2) & 3) * 32, a),
                    z3.Extract(half + ((imm >> 4) & 3) * 32 + 31, half + ((imm >> 4) & 3) * 32, b),
                    z3.Extract(half + ((imm >> 6) & 3) * 32 + 31, half + ((imm >> 6) & 3) * 32, b),
                ])
            wop(st, ins, ops[0], z3.Concat(*reversed(parts)))
    elif m == "vshufpd":
        a, b, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), ops[3].imm
        l0 = z3.Extract((imm & 1) * 64 + 63, (imm & 1) * 64, a)
        l1 = z3.Extract(((imm >> 1) & 1) * 64 + 63, ((imm >> 1) & 1) * 64, b)
        wop(st, ins, ops[0], z3.Concat(l1, l0))
    elif m in ("vunpcklps", "vunpckhps"):
        wop(st, ins, ops[0], _unpck_lanes(rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), 32, m.endswith("hps")))
    elif m in ("vunpcklpd", "vunpckhpd", "vpunpcklqdq", "vpunpckhqdq"):
        wop(st, ins, ops[0], _unpck_lanes(rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), 64, "h" in m[3:]))
    elif m in ("vpermilps", "vpermilpd") and ops[-1].type == X86_OP_IMM:
        src, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), ops[2].imm
        if m == "vpermilpd":
            wop(st, ins, ops[0], z3.Concat(z3.Extract(((imm >> 1) & 1) * 64 + 63, ((imm >> 1) & 1) * 64, src), z3.Extract((imm & 1) * 64 + 63, (imm & 1) * 64, src)))
        else:
            wop(st, ins, ops[0], z3.Concat(*reversed([z3.Extract(((imm >> (2 * i)) & 3) * 32 + 31, ((imm >> (2 * i)) & 3) * 32, src) for i in range(4)])))
    elif m in ("vextracti128", "vextractf128"):
        src, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), ops[2].imm & 1
        wop(st, ins, ops[0], z3.Extract(imm * 128 + 127, imm * 128, src))
    elif m in ("vinserti128", "vinsertf128"):
        a, b, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), ops[3].imm & 1
        wop(st, ins, ops[0], z3.Concat(b, z3.Extract(127, 0, a)) if imm else z3.Concat(z3.Extract(255, 128, a), b))
    elif m in ("vblendps", "vpblendd"):
        a, b, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), ops[3].imm
        nl = a.size() // 32
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.Extract(i * 32 + 31, i * 32, b if ((imm >> i) & 1) else a) for i in range(nl)])))
    elif m == "vblendpd":
        a, b, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), ops[3].imm
        nl = a.size() // 64
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.Extract(i * 64 + 63, i * 64, b if ((imm >> i) & 1) else a) for i in range(nl)])))
    elif m in ("vblendvps", "vblendvpd"):
        w = 32 if m == "vblendvps" else 64
        a, b, mask = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), rop(st, ins, ops[3], coff_ro, pe_ctx)
        nl = a.size() // w
        wop(st, ins, ops[0], z3.Concat(*reversed([z3.If(z3.Extract(i * w + w - 1, i * w + w - 1, mask) == bv(1, 1), z3.Extract(i * w + w - 1, i * w, b), z3.Extract(i * w + w - 1, i * w, a)) for i in range(nl)])))
    elif m in ("vpextrb", "vpextrw", "vpextrd", "vpextrq"):
        w = {"b": 8, "w": 16, "d": 32, "q": 64}[m[-1]]
        a = rop(st, ins, ops[1], coff_ro, pe_ctx)
        idx = ops[2].imm & ((128 // w) - 1)
        wop(st, ins, ops[0], z3.Extract(idx * w + w - 1, idx * w, a))
    elif m in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq"):
        w = {"b": 8, "w": 16, "d": 32, "q": 64}[m[-1]]
        a = rop(st, ins, ops[1], coff_ro, pe_ctx)
        v = z3.Extract(w - 1, 0, rop(st, ins, ops[2], coff_ro, pe_ctx))
        nl = 128 // w
        idx = ops[3].imm & (nl - 1)
        lanes = [z3.Extract(i * w + w - 1, i * w, a) for i in range(nl)]
        lanes[idx] = v
        wop(st, ins, ops[0], z3.Concat(*reversed(lanes)))
    elif m == "vinsertps":
        a, b, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx), ops[3].imm
        src_l = z3.Extract(((imm >> 6) & 3) * 32 + 31, ((imm >> 6) & 3) * 32, b) if b.size() == 128 else z3.Extract(31, 0, b)
        lanes = [z3.Extract(i * 32 + 31, i * 32, a) for i in range(4)]
        lanes[(imm >> 4) & 3] = src_l
        for i in range(4):
            if (imm >> i) & 1:
                lanes[i] = bv(0, 32)
        wop(st, ins, ops[0], z3.Concat(*reversed(lanes)))
    elif m == "vextractps":
        a, imm = rop(st, ins, ops[1], coff_ro, pe_ctx), ops[2].imm & 3
        wop(st, ins, ops[0], z3.Extract(imm * 32 + 31, imm * 32, a))
    elif m in ("vmovmskps", "vmovmskpd"):
        w = 32 if m.endswith("ps") else 64
        src = rop(st, ins, ops[1], coff_ro, pe_ctx)
        nl = src.size() // w
        wop(st, ins, ops[0], z3.ZeroExt(ops[0].size * 8 - nl, z3.Concat(*reversed([z3.Extract(i * w + w - 1, i * w + w - 1, src) for i in range(nl)]))))
    elif m == "vpmovmskb":
        src = rop(st, ins, ops[1], coff_ro, pe_ctx)
        nl = src.size() // 8
        wop(st, ins, ops[0], z3.ZeroExt(ops[0].size * 8 - nl, z3.Concat(*reversed([z3.Extract(i * 8 + 7, i * 8 + 7, src) for i in range(nl)]))))
    elif m in ("vptest", "vtestps", "vtestpd"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if m == "vptest":
            st.zf = (a & b) == bv(0, a.size())
            st.cf = ((~a) & b) == bv(0, a.size())
        else:
            w = 32 if m == "vtestps" else 64
            nl = a.size() // w
            sa = z3.Concat(*[z3.Extract(i * w + w - 1, i * w + w - 1, a) for i in range(nl)])
            sb = z3.Concat(*[z3.Extract(i * w + w - 1, i * w + w - 1, b) for i in range(nl)])
            st.zf = (sa & sb) == bv(0, nl)
            st.cf = ((~sa) & sb) == bv(0, nl)
        st.of = st.sf = st.pf = z3.BoolVal(False)
    elif m in ("vucomiss", "vucomisd", "vcomiss", "vcomisd", "ucomiss", "ucomisd", "comiss", "comisd"):
        w = 32 if m.endswith("ss") else 64
        a = z3.Extract(w - 1, 0, rop(st, ins, ops[0], coff_ro, pe_ctx))
        b = z3.Extract(w - 1, 0, rop(st, ins, ops[1], coff_ro, pe_ctx))
        st.zf = get_bf(f"ucmp{w}_zf", (w, w))(a, b)
        st.cf = get_bf(f"ucmp{w}_cf", (w, w))(a, b)
        st.pf = get_bf(f"ucmp{w}_pf", (w, w))(a, b)
        st.of = st.sf = z3.BoolVal(False)
    elif m in ("vmaskmovps", "vmaskmovpd", "vpmaskmovd", "vpmaskmovq"):
        w = 32 if m in ("vmaskmovps", "vpmaskmovd") else 64
        if ops[0].type == X86_OP_MEM:
            ea = eval_ea(st, ins, ops[0])
            mask = rop(st, ins, ops[1], coff_ro, pe_ctx)
            val = rop(st, ins, ops[2], coff_ro, pe_ctx)
            nl = val.size() // w
            for i in range(nl):
                lane_ea = z3.simplify(ea + bv(i * (w // 8), 64))
                old_v = st.rmem(lane_ea, w // 8, coff_ro, pe_ctx)
                new_v = z3.Extract(i * w + w - 1, i * w, val)
                bit = z3.Extract(i * w + w - 1, i * w + w - 1, mask) == bv(1, 1)
                st.wmem(lane_ea, z3.If(bit, new_v, old_v), w // 8)
        else:
            mask = rop(st, ins, ops[1], coff_ro, pe_ctx)
            ea = eval_ea(st, ins, ops[2])
            nl = mask.size() // w
            lanes = []
            for i in range(nl):
                lane_ea = z3.simplify(ea + bv(i * (w // 8), 64))
                bit = z3.Extract(i * w + w - 1, i * w + w - 1, mask) == bv(1, 1)
                lanes.append(z3.If(bit, st.rmem(lane_ea, w // 8, coff_ro, pe_ctx), bv(0, w)))
            wop(st, ins, ops[0], z3.Concat(*reversed(lanes)))
    elif m.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")):
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        b = rop(st, ins, ops[1], coff_ro, pe_ctx)
        c = rop(st, ins, ops[2], coff_ro, pe_ctx)
        m1, m2, add = (a, c, b) if "132" in m else ((a, b, c) if "213" in m else (b, c, a))
        if str(m1) > str(m2):
            m1, m2 = m2, m1
        base_op = m.replace("132", "").replace("213", "").replace("231", "")
        if m.endswith(("ss", "sd")):
            w = 32 if m.endswith("ss") else 64
            wop(st, ins, ops[0], z3.Concat(z3.Extract(127, w, a), get_uf(base_op, (w, w, w), w)(z3.Extract(w - 1, 0, m1), z3.Extract(w - 1, 0, m2), z3.Extract(w - 1, 0, add))))
        else:
            wop(st, ins, ops[0], get_uf(base_op, (m1.size(), m2.size(), add.size()), ops[0].size * 8)(m1, m2, add))
    elif _try_eval_fp_cmp_or_vec_shift(m, ins, st, coff_ro, pe_ctx):
        pass
    elif is_generic_vex_euf(m):
        cm = canon_vex_euf(m)
        _UNARY_MERGE_SCALAR = (
            "vcvtsi2ss", "vcvtsi2sd", "vcvtss2sd", "vcvtsd2ss",
            "vsqrtss", "vsqrtsd", "vrcpss", "vrsqrtss",
        )
        if not cm.startswith("v"):
            # legacy SSE arithmetic like addss
            cm = "v" + cm
            a0 = rop(st, ins, ops[0], coff_ro, pe_ctx)
            a1 = rop(st, ins, ops[1], coff_ro, pe_ctx)
            w = 32 if cm.endswith("ss") else 64
            if cm in _UNARY_MERGE_SCALAR:
                sw = 32 if cm in ("vcvtss2sd", "vsqrtss", "vrcpss", "vrsqrtss") else (64 if cm in ("vcvtsd2ss", "vsqrtsd") else a1.size())
                x1 = z3.Extract(sw - 1, 0, a1) if a1.size() > sw else a1
                res = z3.Concat(z3.Extract(127, w, a0), get_uf(cm, (x1.size(),), w)(x1))
            else:
                x0, x1 = z3.Extract(w - 1, 0, a0), z3.Extract(w - 1, 0, a1)
                if cm in ("vaddss", "vaddsd", "vmulss", "vmulsd") and str(x0) > str(x1):
                    x0, x1 = x1, x0
                res = z3.Concat(z3.Extract(127, w, a0), get_uf(cm, (w, w), w)(x0, x1))
            wop(st, ins, ops[0], res, preserve_ymm_hi=True)
        else:
            args = [rop(st, ins, op, coff_ro, pe_ctx) for op in ops[1:]]
            if cm in _UNARY_MERGE_SCALAR and len(args) == 2 and ops[0].size == 16 and args[0].size() == 128:
                w = 32 if cm.endswith("ss") else 64
                sw = 32 if cm in ("vcvtss2sd", "vsqrtss", "vrcpss", "vrsqrtss") else (64 if cm in ("vcvtsd2ss", "vsqrtsd") else args[1].size())
                x1 = z3.Extract(sw - 1, 0, args[1]) if args[1].size() > sw else args[1]
                wop(st, ins, ops[0], z3.Concat(z3.Extract(127, w, args[0]), get_uf(cm, (x1.size(),), w)(x1)))
            elif cm in ("vroundss", "vroundsd") and len(args) == 3 and ops[0].size == 16 and args[0].size() == 128:
                w = 32 if cm.endswith("ss") else 64
                x1 = z3.Extract(w - 1, 0, args[1]) if args[1].size() > w else args[1]
                wop(st, ins, ops[0], z3.Concat(z3.Extract(127, w, args[0]), get_uf(cm, (w, args[2].size()), w)(x1, args[2])))
            elif cm.endswith(("ss", "sd")) and len(args) == 2 and ops[0].size == 16 and args[0].size() == 128:
                w = 32 if cm.endswith("ss") else 64
                x0, x1 = z3.Extract(w - 1, 0, args[0]), z3.Extract(w - 1, 0, args[1])
                if cm in ("vaddss", "vaddsd", "vmulss", "vmulsd") and str(x0) > str(x1):
                    x0, x1 = x1, x0
                wop(st, ins, ops[0], z3.Concat(z3.Extract(127, w, args[0]), get_uf(cm, (w, w), w)(x0, x1)))
            elif cm == "vcmpps" or (cm.startswith("vcmp") and len(args) == 3):
                # vcmp<cc>ps / vcmpps ymm0, ymm1, ymm2, imm
                wop(st, ins, ops[0], get_uf(cm, tuple(a.size() for a in args), ops[0].size * 8)(*args))
            else:
                if len(args) == 2 and cm in (
                    "vaddps", "vaddpd", "vmulps", "vmulpd",
                    "vpaddb", "vpaddw", "vpaddd", "vpaddq", "vpmulld", "vpmullw",
                ) and str(args[0]) > str(args[1]):
                    args = [args[1], args[0]]
                wop(st, ins, ops[0], get_uf(cm, tuple(a.size() for a in args), ops[0].size * 8)(*args))
    elif m == "mulx":
        w = ops[0].size * 8
        a = st.rreg("edx" if w == 32 else "rdx")
        b = rop(st, ins, ops[2], coff_ro, pe_ctx)
        prod = z3.ZeroExt(w, a) * z3.ZeroExt(w, b)
        wop(st, ins, ops[1], z3.Extract(w - 1, 0, prod))
        wop(st, ins, ops[0], z3.Extract(2 * w - 1, w, prod))
    elif m == "bzhi":
        src = rop(st, ins, ops[1], coff_ro, pe_ctx)
        idx = rop(st, ins, ops[2], coff_ro, pe_ctx)
        w = src.size()
        n = z3.ZeroExt(w - 8, z3.Extract(7, 0, idx))
        mask = z3.If(z3.UGE(n, bv(w, w)), bv((1 << w) - 1, w), (bv(1, w) << n) - bv(1, w))
        res = src & mask
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, w)
        st.cf = z3.UGE(n, bv(w, w))
        st.sf = z3.Extract(w - 1, w - 1, res) == bv(1, 1)
        st.of = z3.BoolVal(False)
    elif m == "bextr":
        src, ctrl = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
        w = src.size()
        start_b = z3.ZeroExt(w - 8, z3.Extract(7, 0, ctrl))
        len_b = z3.ZeroExt(w - 8, z3.Extract(15, 8, ctrl))
        shifted = z3.If(z3.UGE(start_b, bv(w, w)), bv(0, w), z3.LShR(src, start_b))
        mask = z3.If(z3.UGE(len_b, bv(w, w)), bv((1 << w) - 1, w), (bv(1, w) << len_b) - bv(1, w))
        res = shifted & mask
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, w)
        st.cf = st.of = z3.BoolVal(False)
    elif m == "andn":
        res = (~rop(st, ins, ops[1], coff_ro, pe_ctx)) & rop(st, ins, ops[2], coff_ro, pe_ctx)
        wop(st, ins, ops[0], res)
        set_log_fl(st, res)
    elif m == "blsr":
        a = rop(st, ins, ops[1], coff_ro, pe_ctx)
        res = a & (a - bv(1, a.size()))
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, a.size())
        st.cf = a == bv(0, a.size())
        st.sf = z3.Extract(a.size() - 1, a.size() - 1, res) == bv(1, 1)
        st.of = z3.BoolVal(False)
    elif m == "blsi":
        a = rop(st, ins, ops[1], coff_ro, pe_ctx)
        res = a & (-a)
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, a.size())
        st.cf = a != bv(0, a.size())
        st.sf = z3.Extract(a.size() - 1, a.size() - 1, res) == bv(1, 1)
        st.of = z3.BoolVal(False)
    elif m in ("tzcnt", "lzcnt", "popcnt", "bsf", "bsr"):
        a = z3.simplify(rop(st, ins, ops[1], coff_ro, pe_ctx))
        w = a.size()
        if m == "tzcnt":
            res = bv(w, w)
            for _bi in range(w - 1, -1, -1):
                _eb = z3.simplify(z3.Extract(_bi, _bi, a))
                if z3.is_bv_value(_eb):
                    if _eb.as_long() == 1:
                        res = bv(_bi, w)
                else:
                    res = z3.If(_eb == bv(1, 1), bv(_bi, w), res)
        elif m == "bsf":
            res = rop(st, ins, ops[0], coff_ro, pe_ctx)
            for _bi in range(w - 1, -1, -1):
                _eb = z3.simplify(z3.Extract(_bi, _bi, a))
                if z3.is_bv_value(_eb):
                    if _eb.as_long() == 1:
                        res = bv(_bi, w)
                else:
                    res = z3.If(_eb == bv(1, 1), bv(_bi, w), res)
        elif m == "lzcnt":
            res = bv(w, w)
            for _bi in range(w):
                _eb = z3.simplify(z3.Extract(_bi, _bi, a))
                if z3.is_bv_value(_eb):
                    if _eb.as_long() == 1:
                        res = bv(w - 1 - _bi, w)
                else:
                    res = z3.If(_eb == bv(1, 1), bv(w - 1 - _bi, w), res)
        elif m == "bsr":
            res = rop(st, ins, ops[0], coff_ro, pe_ctx)
            for _bi in range(w):
                _eb = z3.simplify(z3.Extract(_bi, _bi, a))
                if z3.is_bv_value(_eb):
                    if _eb.as_long() == 1:
                        res = bv(_bi, w)
                else:
                    res = z3.If(_eb == bv(1, 1), bv(_bi, w), res)
        else:
            res = bv(0, w)
            for _bi in range(w):
                _eb = z3.simplify(z3.Extract(_bi, _bi, a))
                if not (z3.is_bv_value(_eb) and _eb.as_long() == 0):
                    res = res + z3.ZeroExt(w - 1, _eb)
        res = z3.simplify(res)
        wop(st, ins, ops[0], res)
        st.zf = (res == bv(0, w)) if m in ("tzcnt", "lzcnt", "popcnt") else (a == bv(0, w))
        st.cf = (a == bv(0, w)) if m in ("tzcnt", "lzcnt") else z3.BoolVal(False)
    elif m == "movzx":
        wop(st, ins, ops[0], z3.ZeroExt(ops[0].size * 8 - ops[1].size * 8, rop(st, ins, ops[1], coff_ro, pe_ctx)))
    elif m in ("movsx", "movsxd"):
        wop(st, ins, ops[0], z3.SignExt(ops[0].size * 8 - ops[1].size * 8, rop(st, ins, ops[1], coff_ro, pe_ctx)))
    elif m == "lea":
        wop(st, ins, ops[0], eval_ea(st, ins, ops[1]))
    elif m == "push":
        sp = z3.simplify(st.rreg("rsp") - bv(8, 64))
        st.wreg("rsp", sp)
        st.wmem(sp, rop(st, ins, ops[0], coff_ro, pe_ctx), 8)
    elif m == "pop":
        sp = st.rreg("rsp")
        wop(st, ins, ops[0], st.rmem(sp, 8, coff_ro, pe_ctx))
        st.wreg("rsp", z3.simplify(sp + bv(8, 64)))
    elif m == "bt":
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        w = a.size()
        st.cf = (z3.LShR(a, z3.ZeroExt(w - b.size(), b) & bv(w - 1, w)) & bv(1, w)) != bv(0, w)
    elif m in ("bts", "btr", "btc", "lock bts", "lock btr", "lock btc"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        w = a.size()
        sh = z3.ZeroExt(w - b.size(), b) & bv(w - 1, w)
        bit = bv(1, w) << sh
        st.cf = (a & bit) != bv(0, w)
        wop(st, ins, ops[0], (a | bit) if m.endswith("bts") else ((a & (~bit)) if m.endswith("btr") else (a ^ bit)))
    elif m in ("add", "lock add"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        res = a + b
        wop(st, ins, ops[0], res)
        set_add_fl(st, a, b, res)
    elif m in ("sub", "lock sub"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        res = a - b
        wop(st, ins, ops[0], res)
        set_sub_fl(st, a, b, res)
    elif m == "adc":
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        c = z3.If(st.cf, bv(1, a.size()), bv(0, a.size()))
        res = a + b + c
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, a.size())
        st.sf = z3.Extract(a.size() - 1, a.size() - 1, res) == bv(1, 1)
    elif m == "sbb":
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        c = z3.If(st.cf, bv(1, a.size()), bv(0, a.size()))
        res = a - b - c
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, a.size())
        st.sf = z3.Extract(a.size() - 1, a.size() - 1, res) == bv(1, 1)
    elif m == "cmp":
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        set_sub_fl(st, a, b, a - b)
    elif m == "test":
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        set_log_fl(st, a & b)
    elif m in ("xor", "lock xor"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        res = bv(0, a.size()) if a.eq(b) else (a ^ b)
        wop(st, ins, ops[0], res)
        set_log_fl(st, res)
    elif m in ("and", "lock and"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        res = a & b
        wop(st, ins, ops[0], res)
        set_log_fl(st, res)
    elif m in ("or", "lock or"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        if b.size() < a.size():
            b = z3.SignExt(a.size() - b.size(), b)
        res = a | b
        wop(st, ins, ops[0], res)
        set_log_fl(st, res)
    elif m == "not":
        wop(st, ins, ops[0], ~rop(st, ins, ops[0], coff_ro, pe_ctx))
    elif m == "neg":
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        res = -a
        wop(st, ins, ops[0], res)
        set_sub_fl(st, bv(0, a.size()), a, res)
        st.cf = a != bv(0, a.size())
    elif m in ("inc", "lock inc"):
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        res = a + bv(1, a.size())
        wop(st, ins, ops[0], res)
        old_cf = st.cf
        set_add_fl(st, a, bv(1, a.size()), res)
        st.cf = old_cf
    elif m in ("dec", "lock dec"):
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        res = a - bv(1, a.size())
        wop(st, ins, ops[0], res)
        old_cf = st.cf
        set_sub_fl(st, a, bv(1, a.size()), res)
        st.cf = old_cf
    elif m in ("shl", "sal", "shr", "sar"):
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        w = a.size()
        mask = 63 if w == 64 else 31
        c_raw = bv(1, 8) if len(ops) == 1 else rop(st, ins, ops[1], coff_ro, pe_ctx)
        cnt = z3.ZeroExt(w - c_raw.size(), c_raw) & bv(mask, w)
        res = (a << cnt) if m in ("shl", "sal") else (z3.LShR(a, cnt) if m == "shr" else (a >> cnt))
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, w)
        st.sf = z3.Extract(w - 1, w - 1, res) == bv(1, 1)
    elif m in ("shlx", "shrx", "sarx"):
        a = rop(st, ins, ops[1], coff_ro, pe_ctx)
        w = a.size()
        mask = 63 if w == 64 else 31
        cnt = rop(st, ins, ops[2], coff_ro, pe_ctx) & bv(mask, w)
        res = (a << cnt) if m == "shlx" else (z3.LShR(a, cnt) if m == "shrx" else (a >> cnt))
        wop(st, ins, ops[0], res)
    elif m in ("shld", "shrd"):
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        b = rop(st, ins, ops[1], coff_ro, pe_ctx)
        w = a.size()
        mask = 63 if w == 64 else 31
        c_raw = rop(st, ins, ops[2], coff_ro, pe_ctx)
        cnt = z3.ZeroExt(w - c_raw.size(), c_raw) & bv(mask, w)
        res = z3.If(cnt == bv(0, w), a, (a << cnt) | z3.LShR(b, bv(w, w) - cnt) if m == "shld" else (z3.LShR(a, cnt) | (b << (bv(w, w) - cnt))))
        wop(st, ins, ops[0], res)
        st.zf = res == bv(0, w)
        st.sf = z3.Extract(w - 1, w - 1, res) == bv(1, 1)
    elif m in ("rol", "ror", "rorx"):
        if m == "rorx":
            a = rop(st, ins, ops[1], coff_ro, pe_ctx)
            w = a.size()
            cnt = bv(ops[2].imm & (w - 1), w)
            wop(st, ins, ops[0], z3.LShR(a, cnt) | (a << (bv(w, w) - cnt)))
        else:
            a = rop(st, ins, ops[0], coff_ro, pe_ctx)
            w = a.size()
            mask = 63 if w == 64 else 31
            c_raw = bv(1, 8) if len(ops) == 1 else rop(st, ins, ops[1], coff_ro, pe_ctx)
            cnt = z3.ZeroExt(w - c_raw.size(), c_raw) & bv(mask, w)
            res = ((a << cnt) | z3.LShR(a, bv(w, w) - cnt)) if m == "rol" else (z3.LShR(a, cnt) | (a << (bv(w, w) - cnt)))
            wop(st, ins, ops[0], res)
    elif m == "imul":
        if len(ops) == 2:
            a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
            if b.size() < a.size():
                b = z3.SignExt(a.size() - b.size(), b)
            wop(st, ins, ops[0], a * b)
        elif len(ops) == 3:
            a, b = rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[2], coff_ro, pe_ctx)
            if b.size() < a.size():
                b = z3.SignExt(a.size() - b.size(), b)
            wop(st, ins, ops[0], a * b)
        else:
            a = rop(st, ins, ops[0], coff_ro, pe_ctx)
            w = a.size()
            if w == 8:
                prod = z3.SignExt(8, st.rreg("al")) * z3.SignExt(8, a)
                st.wreg("ax", prod)
            elif w == 16:
                prod = z3.SignExt(16, st.rreg("ax")) * z3.SignExt(16, a)
                st.wreg("ax", z3.Extract(15, 0, prod))
                st.wreg("dx", z3.Extract(31, 16, prod))
            else:
                acc = st.rreg({32: "eax", 64: "rax"}[w])
                prod = z3.SignExt(w, acc) * z3.SignExt(w, a)
                st.wreg({32: "eax", 64: "rax"}[w], z3.Extract(w - 1, 0, prod))
                st.wreg({32: "edx", 64: "rdx"}[w], z3.Extract(2 * w - 1, w, prod))
    elif m == "mul":
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        w = a.size()
        if w == 8:
            prod = z3.ZeroExt(8, st.rreg("al")) * z3.ZeroExt(8, a)
            st.wreg("ax", prod)
        elif w == 16:
            prod = z3.ZeroExt(16, st.rreg("ax")) * z3.ZeroExt(16, a)
            st.wreg("ax", z3.Extract(15, 0, prod))
            st.wreg("dx", z3.Extract(31, 16, prod))
        else:
            acc = st.rreg({32: "eax", 64: "rax"}[w])
            prod = z3.ZeroExt(w, acc) * z3.ZeroExt(w, a)
            st.wreg({32: "eax", 64: "rax"}[w], z3.Extract(w - 1, 0, prod))
            st.wreg({32: "edx", 64: "rdx"}[w], z3.Extract(2 * w - 1, w, prod))
    elif m in ("div", "idiv"):
        d = rop(st, ins, ops[0], coff_ro, pe_ctx)
        w = d.size()
        if w == 8:
            num = z3.simplify(st.rreg("ax"))
            den = z3.ZeroExt(8, d) if m == "div" else z3.SignExt(8, d)
            q = z3.UDiv(num, den) if m == "div" else (num / den)
            r = z3.URem(num, den) if m == "div" else z3.SRem(num, den)
            st.wreg("ax", z3.Concat(z3.Extract(7, 0, r), z3.Extract(7, 0, q)))
        elif w == 16:
            hi = z3.simplify(st.rreg("dx"))
            lo = z3.simplify(st.rreg("ax"))
            if m == "div" and z3.is_bv_value(hi) and hi.as_long() == 0:
                st.wreg("ax", z3.UDiv(lo, d))
                st.wreg("dx", z3.URem(lo, d))
            else:
                num = z3.Concat(hi, lo)
                den = z3.ZeroExt(16, d) if m == "div" else z3.SignExt(16, d)
                q = z3.UDiv(num, den) if m == "div" else (num / den)
                r = z3.URem(num, den) if m == "div" else z3.SRem(num, den)
                st.wreg("ax", z3.Extract(15, 0, q))
                st.wreg("dx", z3.Extract(15, 0, r))
        else:
            hi = z3.simplify(st.rreg({32: "edx", 64: "rdx"}[w]))
            lo = z3.simplify(st.rreg({32: "eax", 64: "rax"}[w]))
            if m == "div" and z3.is_bv_value(hi) and hi.as_long() == 0:
                st.wreg({32: "eax", 64: "rax"}[w], z3.UDiv(lo, d))
                st.wreg({32: "edx", 64: "rdx"}[w], z3.URem(lo, d))
            else:
                num = z3.Concat(hi, lo)
                den = z3.ZeroExt(w, d) if m == "div" else z3.SignExt(w, d)
                q = z3.UDiv(num, den) if m == "div" else (num / den)
                r = z3.URem(num, den) if m == "div" else z3.SRem(num, den)
                st.wreg({32: "eax", 64: "rax"}[w], z3.Extract(w - 1, 0, q))
                st.wreg({32: "edx", 64: "rdx"}[w], z3.Extract(w - 1, 0, r))
    elif m == "bswap":
        a = rop(st, ins, ops[0], coff_ro, pe_ctx)
        nb = a.size() // 8
        wop(st, ins, ops[0], z3.Concat(*[z3.Extract(i * 8 + 7, i * 8, a) for i in range(nb)]))
    elif m == "cbw":
        st.wreg("ax", z3.SignExt(8, st.rreg("al")))
    elif m == "cwde":
        st.wreg("eax", z3.SignExt(16, st.rreg("ax")))
    elif m == "cdqe":
        st.wreg("rax", z3.SignExt(32, st.rreg("eax")))
    elif m == "cdq":
        st.wreg("edx", z3.If(z3.Extract(31, 31, st.rreg("eax")) == bv(1, 1), bv(0xFFFFFFFF, 32), bv(0, 32)))
    elif m == "cqo":
        st.wreg("rdx", z3.If(z3.Extract(63, 63, st.rreg("rax")) == bv(1, 1), bv(0xFFFFFFFFFFFFFFFF, 64), bv(0, 64)))
    elif m.startswith("cmov"):
        wop(st, ins, ops[0], z3.If(cond_z3(st, m[4:]), rop(st, ins, ops[1], coff_ro, pe_ctx), rop(st, ins, ops[0], coff_ro, pe_ctx)))
    elif m.startswith("set"):
        wop(st, ins, ops[0], z3.If(cond_z3(st, m[3:]), bv(1, 8), bv(0, 8)))
    elif m in ("xchg", "lock xchg"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        wop(st, ins, ops[0], b)
        wop(st, ins, ops[1], a)
    elif m in ("xadd", "lock xadd"):
        a, b = rop(st, ins, ops[0], coff_ro, pe_ctx), rop(st, ins, ops[1], coff_ro, pe_ctx)
        res = a + b
        wop(st, ins, ops[0], res)
        wop(st, ins, ops[1], a)
        set_add_fl(st, a, b, res)
    else:
        return False
    return True

def _collect_mld_nodes(expr: Any) -> list[Any]:
    out: list[Any] = []
    seen: set[int] = set()
    st = [expr]
    while st:
        cur = st.pop()
        cid = cur.get_id()
        if cid in seen:
            continue
        seen.add(cid)
        if z3.is_app(cur):
            nm = cur.decl().name()
            if nm in ("mld_4", "mld_8"):
                out.append(cur)
            for i in range(cur.num_args()):
                st.append(cur.arg(i))
    return out

def _trace_short_arms(
    insns: dict[int, Any],
    stop_ips: set[int],
    nxt: int,
    tgt: int,
    head_ip: int,
) -> tuple[list[Any], list[Any], int] | None:
    """Detect 1-sided skip (F -> tgt) or 2-sided short diamond (T/F -> common join_ip)."""
    _NO_MERGE = {"call", "ret", "int3", "ud2", "cmpxchg", "lock cmpxchg"}

    def _walk_arms(start_ip: int, max_n: int) -> list[tuple[list[Any], int]]:
        paths: list[tuple[list[Any], int]] = []
        cur = start_ip
        acc: list[Any] = []
        visited = {head_ip}
        for _ in range(max_n):
            if cur in visited or cur in stop_ips or cur not in insns:
                break
            visited.add(cur)
            ik = insns[cur]
            mk = ik.mnemonic
            if mk in _NO_MERGE:
                break
            if mk == "jmp":
                if len(acc) == 0 or not ik.operands or ik.operands[0].type != X86_OP_IMM:
                    break
                paths.append((list(acc), ik.operands[0].imm))
                break
            if mk.startswith("j"):
                break
            acc.append(ik)
            na = cur + ik.size
            paths.append((list(acc), na))
            cur = na
        return paths

    f_paths = _walk_arms(nxt, 4)
    for arm_f, end_f in f_paths:
        if end_f == tgt and tgt not in stop_ips and tgt in insns:
            return [], arm_f, tgt
    t_paths = _walk_arms(tgt, 3)
    best: tuple[int, list[Any], list[Any], int] | None = None
    for arm_f, end_f in f_paths:
        if len(arm_f) > 3 or end_f in stop_ips or end_f not in insns or end_f == head_ip:
            continue
        f_vas = {x.address for x in arm_f}
        for arm_t, end_t in t_paths:
            if end_t == end_f:
                t_vas = {x.address for x in arm_t}
                if not (f_vas & t_vas):
                    cand = (len(arm_f) + len(arm_t), arm_t, arm_f, end_f)
                    if best is None or cand[0] < best[0]:
                        best = cand
    if best is not None:
        return best[1], best[2], best[3]
    return None

def _try_diamond_if_merge(
    st: SymState,
    c: Any,
    arm_t: list[Any],
    arm_f: list[Any],
    coff_ro: dict[int, int],
    pe_ctx: PeContext,
) -> SymState | None:
    st_t = st.clone()
    st_f = st.clone()
    t_log: list[tuple[Any, Any, int]] = []
    f_log: list[tuple[Any, Any, int]] = []
    st_t._mem_log = t_log
    st_f._mem_log = f_log
    try:
        for ik in arm_t:
            if ik.mnemonic not in ("nop", "pause", "vzeroupper", "mfence", "lfence", "sfence", "prefetcht0", "prefetcht1", "prefetchnta", "endbr64"):
                if not _exec_straightline_insn(ik, st_t, coff_ro, pe_ctx):
                    return None
        for ik in arm_f:
            if ik.mnemonic not in ("nop", "pause", "vzeroupper", "mfence", "lfence", "sfence", "prefetcht0", "prefetcht1", "prefetchnta", "endbr64"):
                if not _exec_straightline_insn(ik, st_f, coff_ro, pe_ctx):
                    return None
    finally:
        st_t._mem_log = None
        st_f._mem_log = None
    rt = z3.simplify(st_t.rreg("rsp"))
    rf = z3.simplify(st_f.rreg("rsp"))
    if not (z3.is_bv_value(rt) and z3.is_bv_value(rf) and rt.as_long() == rf.as_long()):
        return None
    if st_t.esc_epochs != st.esc_epochs or st_f.esc_epochs != st.esc_epochs:
        return None
    # Check heap writes across arms: allow 0 heap writes or single conditional heap store
    heap_action: tuple[str, Any, Any, Any, int] | None = None
    if not t_log and not f_log:
        pass
    elif len(t_log) == 1 and not f_log:
        ea_w, vt_w, nb_w = t_log[0]
        if nb_w not in (1, 2, 4, 8, 16) or vt_w.size() != nb_w * 8:
            return None
        heap_action = ("one_t", ea_w, vt_w, None, nb_w)
    elif len(f_log) == 1 and not t_log:
        ea_w, vf_w, nb_w = f_log[0]
        if nb_w not in (1, 2, 4, 8, 16) or vf_w.size() != nb_w * 8:
            return None
        heap_action = ("one_f", ea_w, None, vf_w, nb_w)
    elif len(t_log) == 1 and len(f_log) == 1 and t_log[0][0].eq(f_log[0][0]) and t_log[0][2] == f_log[0][2]:
        ea_w, vt_w, nb_w = t_log[0]
        vf_w = f_log[0][1]
        if nb_w not in (1, 2, 4, 8, 16) or vt_w.size() != nb_w * 8 or vf_w.size() != nb_w * 8:
            return None
        heap_action = ("both", ea_w, vt_w, vf_w, nb_w)
    else:
        return None

    all_stk_a = set(st_t.stk.keys()) | set(st_f.stk.keys())
    diff_a: list[int] = []
    for a in sorted(all_stk_a):
        bt = st_t.read_stk(a, 1)
        bf = st_f.read_stk(a, 1)
        if not bt.eq(bf):
            diff_a.append(a)
            if len(diff_a) > 32:
                return None

    merged = st.clone()
    for r in ALL_GPRS:
        if r == "rsp":
            merged.regs["rsp"] = rt
            continue
        vt = z3.simplify(st_t.regs[r])
        vf = z3.simplify(st_f.regs[r])
        merged.regs[r] = vt if vt.eq(vf) else z3.simplify(z3.If(c, vt, vf))
    for i in range(16):
        yn = f"ymm{i}"
        vt = z3.simplify(st_t.ymm[yn])
        vf = z3.simplify(st_f.ymm[yn])
        merged.ymm[yn] = vt if vt.eq(vf) else z3.simplify(z3.If(c, vt, vf))
    for fnm in ("zf", "cf", "sf", "of", "pf"):
        ft = getattr(st_t, fnm)
        ff = getattr(st_f, fnm)
        setattr(merged, fnm, ft if ft.eq(ff) else z3.simplify(z3.If(c, ft, ff)))
    for a in sorted(all_stk_a):
        bt = st_t.read_stk(a, 1)
        bf = st_f.read_stk(a, 1)
        if bt.eq(bf):
            merged.stk[a] = bt
            merged.invalidate_stk_words(a, 1)
        else:
            merged.invalidate_stk_words(a, 1)
            merged.stk[a] = z3.simplify(z3.If(c, bt, bf))
    merged.stk_writes = st_t.stk_writes | st_f.stk_writes
    merged.clobbered_regs = st_t.clobbered_regs & st_f.clobbered_regs
    merged.written_xmms = st_t.written_xmms | st_f.written_xmms
    merged.xmm0_unread = st_t.xmm0_unread or st_f.xmm0_unread
    merged.last_arg_kind = {
        k: v for k, v in st_t.last_arg_kind.items()
        if st_f.last_arg_kind.get(k) == v
    }
    if heap_action is not None:
        kind_h, ea_w, vt_w, vf_w, nb_w = heap_action
        if kind_h == "one_t":
            old_v = merged.rmem(ea_w, nb_w, coff_ro, pe_ctx)
            merged.wmem(ea_w, z3.simplify(z3.If(c, vt_w, old_v)), nb_w)
        elif kind_h == "one_f":
            old_v = merged.rmem(ea_w, nb_w, coff_ro, pe_ctx)
            merged.wmem(ea_w, z3.simplify(z3.If(c, old_v, vf_w)), nb_w)
        else:
            merged.wmem(ea_w, z3.simplify(z3.If(c, vt_w, vf_w)), nb_w)
    return merged

def _conjuncts_list(expr: Any) -> list[Any]:
    out: list[Any] = []
    st = [expr]
    while st:
        cur = st.pop()
        if z3.is_true(cur):
            continue
        if z3.is_app(cur) and cur.decl().kind() == z3.Z3_OP_AND:
            for ch in reversed(cur.children()):
                st.append(ch)
        else:
            out.append(cur)
    return out

def _try_merge_wl_states(
    pc1: Any,
    st1: SymState,
    pc2: Any,
    st2: SymState,
) -> tuple[Any, SymState] | None:
    """Merge two disjoint worklist states arriving at identical (ip, rstack) with _factor_or."""
    rt1 = z3.simplify(st1.rreg("rsp"))
    rt2 = z3.simplify(st2.rreg("rsp"))
    if not (z3.is_bv_value(rt1) and z3.is_bv_value(rt2) and rt1.as_long() == rt2.as_long()):
        return None
    if st1.esc_epochs != st2.esc_epochs or st1.zero_ranges != st2.zero_ranges or not st1.base_mem.eq(st2.base_mem):
        return None

    # Disjointness guard (mandatory soundness precondition for If(cond_m, st1, st2))
    sd = z3.SolverFor("QF_UFBV")
    sd.set("timeout", 40)
    sd.add(pc1, pc2)
    if sd.check() != z3.unsat:
        return None

    # Compare stack bytes (bound <= 32 differing bytes)
    all_stk_a = set(st1.stk.keys()) | set(st2.stk.keys())
    diff_stk = 0
    for a in all_stk_a:
        v1 = st1.stk.get(a)
        v2 = st2.stk.get(a)
        if v1 is v2 or (v1 is not None and v2 is not None and v1.eq(v2)):
            continue
        if not st1.read_stk(a, 1).eq(st2.read_stk(a, 1)):
            diff_stk += 1
            if diff_stk > 32:
                return None

    # Compare heap blocks: identical, or single-base <= 8 byte diffs
    same_blocks = (
        len(st1.blocks) == len(st2.blocks)
        and all(
            b1.eq(b2) and set(m1.keys()) == set(m2.keys()) and all(m1[k].eq(m2[k]) for k in m1)
            for (b1, m1), (b2, m2) in zip(st1.blocks, st2.blocks)
        )
    )
    if not same_blocks:
        if len(st1.blocks) > 1 or len(st2.blocks) > 1:
            return None
        if st1.blocks and st2.blocks and not st1.blocks[0][0].eq(st2.blocks[0][0]):
            return None
        bm1 = st1.blocks[0][1] if st1.blocks else {}
        bm2 = st2.blocks[0][1] if st2.blocks else {}
        all_bk = set(bm1.keys()) | set(bm2.keys())
        diff_bk = [k for k in all_bk if k not in bm1 or k not in bm2 or not bm1[k].eq(bm2[k])]
        if len(diff_bk) > 8:
            return None

    # _factor_or: peel shared prefix conjuncts and collapse complementary remainders
    l1 = _conjuncts_list(pc1)
    l2 = _conjuncts_list(pc2)
    m1 = {e.get_id(): e for e in l1}
    m2 = {e.get_id(): e for e in l2}
    common = [e for eid, e in m1.items() if eid in m2]
    rem1 = [e for eid, e in m1.items() if eid not in m2]
    rem2 = [e for eid, e in m2.items() if eid not in m1]
    r1 = z3_and(rem1) if rem1 else z3.BoolVal(True)
    if not rem1 or not rem2:
        pc_m = z3_and(common) if common else z3.BoolVal(True)
    else:
        r2 = z3_and(rem2)
        sc = z3.SolverFor("QF_UFBV")
        sc.set("timeout", 40)
        sc.add(z3.Not(z3.Or(r1, r2)))
        if sc.check() == z3.unsat:
            pc_m = z3_and(common) if common else z3.BoolVal(True)
        else:
            rem_or = z3.simplify(z3.Or(r1, r2))
            pc_m = z3_and(common + [rem_or]) if common else rem_or
    cond_m = z3.simplify(r1)

    merged = st1.clone()
    for r in ALL_GPRS:
        if r == "rsp":
            merged.regs["rsp"] = rt1
            continue
        vt = z3.simplify(st1.regs[r])
        vf = z3.simplify(st2.regs[r])
        merged.regs[r] = vt if vt.eq(vf) else z3.simplify(z3.If(cond_m, vt, vf))
    for i in range(16):
        yn = f"ymm{i}"
        vt = z3.simplify(st1.ymm[yn])
        vf = z3.simplify(st2.ymm[yn])
        merged.ymm[yn] = vt if vt.eq(vf) else z3.simplify(z3.If(cond_m, vt, vf))
    for fnm in ("zf", "cf", "sf", "of", "pf"):
        ft = getattr(st1, fnm)
        ff = getattr(st2, fnm)
        setattr(merged, fnm, ft if ft.eq(ff) else z3.simplify(z3.If(cond_m, ft, ff)))
    for a in sorted(all_stk_a):
        bt = st1.read_stk(a, 1)
        bf = st2.read_stk(a, 1)
        merged.invalidate_stk_words(a, 1)
        merged.stk[a] = bt if bt.eq(bf) else z3.simplify(z3.If(cond_m, bt, bf))
    merged.stk_writes = st1.stk_writes | st2.stk_writes
    merged.clobbered_regs = st1.clobbered_regs & st2.clobbered_regs
    merged.written_xmms = st1.written_xmms | st2.written_xmms
    merged.xmm0_unread = st1.xmm0_unread or st2.xmm0_unread
    merged.last_arg_kind = {
        k: v for k, v in st1.last_arg_kind.items()
        if st2.last_arg_kind.get(k) == v
    }
    if not same_blocks and (st1.blocks or st2.blocks):
        base = st1.blocks[0][0] if st1.blocks else st2.blocks[0][0]
        bm1 = st1.blocks[0][1] if st1.blocks else {}
        bm2 = st2.blocks[0][1] if st2.blocks else {}
        new_bmap: dict[int, Any] = {}
        for k in sorted(set(bm1.keys()) | set(bm2.keys())):
            if k in bm1 and k in bm2:
                new_bmap[k] = bm1[k] if bm1[k].eq(bm2[k]) else z3.simplify(z3.If(cond_m, bm1[k], bm2[k]))
            elif k in bm1:
                ea_k = bv(k, 64) if base.eq(_ZERO_BV64) else z3.simplify(base + bv(k, 64))
                old2 = _MEM_LD[1](st2.base_mem, ea_k)
                new_bmap[k] = z3.simplify(z3.If(cond_m, bm1[k], old2))
            else:
                ea_k = bv(k, 64) if base.eq(_ZERO_BV64) else z3.simplify(base + bv(k, 64))
                old1 = _MEM_LD[1](st1.base_mem, ea_k)
                new_bmap[k] = z3.simplify(z3.If(cond_m, old1, bm2[k]))
        merged.blocks = [(base, new_bmap)]
    return pc_m, merged

def step_segment(
    insns: dict[int, Any],
    start_va: int,
    init_st: SymState,
    stop_ips: set[int],
    coff_ro: dict[int, int],
    pe_ctx: PeContext,
    deadline: float,
    *,
    is_cand: bool = False,
    coff_all_insns: dict[int, Any] | None = None,
    coff_stubs: dict[int, str] | None = None,
    max_paths: int = 64,
    max_steps: int = 900,
    seen_labels: set[int] | None = None,
) -> list[tuple[Any, str, Any, SymState]]:
    wl: list[tuple[int, Any, SymState, int, list[int]]] = [(start_va, z3.BoolVal(True), init_st.clone(), 0, [])]
    outs: list[tuple[Any, str, Any, SymState]] = []
    eff_max_paths = max_paths
    merge_count = 0
    bad_merge_pairs: set[tuple[int, int]] = set()
    while wl:
        if time.time() > deadline:
            raise RuntimeError("deadline")
        # Merge disjoint converging paths at identical (ip, tuple(rstack)) in BFS worklist
        did_wl_merge = True
        while did_wl_merge and merge_count < 96 and len(wl) >= 2:
            did_wl_merge = False
            by_ip: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
            for wi, item in enumerate(wl):
                by_ip[(item[0], tuple(item[4]))].append(wi)
            for _k_ip, idxs_w in by_ip.items():
                if _k_ip[0] in stop_ips or len(idxs_w) < 2:
                    continue
                for a_pos in range(len(idxs_w)):
                    i1 = idxs_w[a_pos]
                    s1_obj = wl[i1][2]
                    for b_pos in range(a_pos + 1, len(idxs_w)):
                        i2 = idxs_w[b_pos]
                        s2_obj = wl[i2][2]
                        pk = (min(id(s1_obj), id(s2_obj)), max(id(s1_obj), id(s2_obj)))
                        if pk in bad_merge_pairs:
                            continue
                        res_m = _try_merge_wl_states(wl[i1][1], s1_obj, wl[i2][1], s2_obj)
                        if res_m is not None:
                            pc_m, st_m = res_m
                            s_m = max(wl[i1][3], wl[i2][3])
                            ip_m, rs_m = wl[i1][0], wl[i1][4]
                            wl.pop(i2)
                            wl.pop(i1)
                            wl.append((ip_m, pc_m, st_m, s_m, rs_m))
                            merge_count += 1
                            did_wl_merge = True
                            break
                        bad_merge_pairs.add(pk)
                    if did_wl_merge:
                        break
                if did_wl_merge:
                    break
        if len(outs) + len(wl) > eff_max_paths:
            raise RuntimeError("too_many_segment_paths")
        _bidx = min(range(len(wl)), key=lambda _idx: (wl[_idx][3], wl[_idx][0]))
        ip, pc, st, steps, rstack = wl.pop(_bidx)
        while steps < max_steps:
            if time.time() > deadline:
                raise RuntimeError("deadline")
            if steps > 0 and not rstack:
                if seen_labels is not None:
                    seen_labels.add(ip)
                if ip in stop_ips:
                    outs.append((pc, "cut", ip, st))
                    break
            cur_map = coff_all_insns if (rstack and coff_all_insns is not None) else insns
            if ip not in cur_map:
                raise RuntimeError(f"oob_ip:{hex(ip)}")
            ins = cur_map[ip]
            m = ins.mnemonic
            ops = ins.operands
            nxt = ip + ins.size
            steps += 1

            if m in ("nop", "pause", "vzeroupper", "mfence", "lfence", "sfence", "prefetcht0", "prefetcht1", "prefetchnta", "endbr64"):
                ip = nxt
                continue
            if m in ("int3", "ud2"):
                outs.append((pc, "trap", ip, st))
                break
            if m == "ret":
                if rstack:
                    ip = rstack.pop()
                    st.wreg("rsp", z3.simplify(st.rreg("rsp") + bv(8, 64)))
                    continue
                outs.append((pc, "ret", ip, st))
                break
            if m == "call":
                tgt = rop(st, ins, ops[0], coff_ro, pe_ctx)
                if not is_cand and z3.is_bv_value(tgt) and (tgt.as_long() - pe_ctx.image_base) in get_chkstk_rvas():
                    ip = nxt
                    continue
                if is_cand and z3.is_bv_value(tgt):
                    ta = tgt.as_long()
                    sname = (coff_stubs or {}).get(ta, "")
                    if sname in ("memset", "memcpy", "__memset", "__memcpy"):
                        dst_s = z3.simplify(st.rreg("rcx"))
                        len_s = z3.simplify(st.rreg("r8"))
                        if z3.is_bv_value(dst_s) and z3.is_bv_value(len_s) and STK_LO <= dst_s.as_long() < STK_HI:
                            d0 = dst_s.as_long()
                            n0 = len_s.as_long()
                            if "memset" in sname and n0 <= 0x400000:
                                val_b = z3.simplify(z3.Extract(7, 0, st.rreg("rdx")))
                                is_zero = z3.is_bv_value(val_b) and val_b.as_long() == 0
                                if is_zero or n0 <= 65536:
                                    is_zero_init = is_zero and steps < 80
                                    st.invalidate_stk_words(d0, n0)
                                    if n0 <= 4096 or not is_zero:
                                        for k in range(n0):
                                            st.stk[d0 + k] = val_b
                                            if not is_zero_init:
                                                st.stk_writes.add(d0 + k)
                                    else:
                                        for ak in [a for a in st.stk if d0 <= a < d0 + n0]:
                                            del st.stk[ak]
                                        if is_zero_init:
                                            st.stk_writes = {a for a in st.stk_writes if not (d0 <= a < d0 + n0)}
                                        else:
                                            st.stk_writes.update(range(d0, min(d0 + n0, d0 + 65536)))
                                        st.zero_ranges.append((d0, d0 + n0))
                                    st.wreg("rax", dst_s)
                                    ip = nxt
                                    continue
                            elif "memcpy" in sname and n0 <= 65536:
                                src_s = z3.simplify(st.rreg("rdx"))
                                st.invalidate_stk_words(d0, n0)
                                for k in range(n0):
                                    st.stk[d0 + k] = z3.simplify(st.rmem(src_s + bv(k, 64), 1, coff_ro, pe_ctx))
                                    st.stk_writes.add(d0 + k)
                                st.wreg("rax", dst_s)
                                ip = nxt
                                continue
                    if coff_all_insns and ta in coff_all_insns and ta not in insns and len(rstack) < 4:
                        sp = z3.simplify(st.rreg("rsp") - bv(8, 64))
                        st.wreg("rsp", sp)
                        rstack.append(nxt)
                        ip = ta
                        continue
                outs.append((pc, "call", (tgt, nxt), st))
                break
            if m == "jmp":
                if ops[0].type == X86_OP_IMM:
                    tgt = ops[0].imm
                    if not rstack and tgt not in insns:
                        outs.append((pc, "tailcall", bv(tgt, 64), st))
                        break
                    ip = tgt
                    continue
                tgt_expr = z3.simplify(rop(st, ins, ops[0], coff_ro, pe_ctx))
                if not rstack and z3.is_bv_value(tgt_expr):
                    cva = tgt_expr.as_long()
                    if cva in insns:
                        ip = cva
                        continue
                # S3: Bounded jump-table resolution (PE & COFF ROM tables + exact residual totality guard)
                resolved_jt = False
                if not rstack:
                    for ld_node in _collect_mld_nodes(tgt_expr):
                        nb_jt = 4 if ld_node.decl().name() == "mld_4" else 8
                        ea_arg = z3.simplify(ld_node.arg(1))
                        _, table_va = split_add_const(ea_arg)
                        if table_va < 0x1000 or read_rom_bytes(table_va, nb_jt, coff_ro, pe_ctx) is None:
                            continue
                        s_jt = z3.SolverFor("QF_UFBV")
                        s_jt.set("timeout", 120)
                        s_jt.add(pc)
                        arms: list[tuple[int, int]] = []
                        for j_i in range(256):
                            raw_j = read_rom_bytes(table_va + j_i * nb_jt, nb_jt, coff_ro, pe_ctx)
                            if raw_j is None:
                                break
                            val_j = bv(int.from_bytes(raw_j, "little"), nb_jt * 8)
                            arm_e = z3.simplify(z3.substitute(tgt_expr, (ld_node, val_j)))
                            if not z3.is_bv_value(arm_e):
                                break
                            arm_va = arm_e.as_long()
                            if arm_va not in insns:
                                break
                            s_jt.push()
                            s_jt.add(ea_arg == bv(table_va + j_i * nb_jt, 64))
                            chk_j = s_jt.check()
                            s_jt.pop()
                            if chk_j == z3.unsat:
                                break
                            arms.append((j_i, arm_va))
                        if len(arms) >= 2:
                            grouped: dict[int, list[int]] = defaultdict(list)
                            for j_i, arm_va in arms:
                                grouped[arm_va].append(j_i)
                            eff_max_paths = min(384, max(eff_max_paths, len(outs) + len(wl) + len(grouped) + 24))
                            for arm_va, idxs_a in grouped.items():
                                c_arm = z3_or([ea_arg == bv(table_va + j_i * nb_jt, 64) for j_i in idxs_a])
                                wl.append((arm_va, z3.And(pc, c_arm), st.clone(), steps, list(rstack)))
                            c_oob = z3_and([ea_arg != bv(table_va + j_i * nb_jt, 64) for j_i, _ in arms])
                            outs.append((z3.And(pc, c_oob), "tailcall", tgt_expr, st.clone()))
                            resolved_jt = True
                            break
                if resolved_jt:
                    break
                outs.append((pc, "tailcall", tgt_expr, st))
                break
            if m.startswith("j"):
                tgt = ops[0].imm
                c = z3.simplify(cond_z3(st, m[1:]))
                if z3.is_true(c):
                    ip = tgt
                    continue
                if z3.is_false(c):
                    ip = nxt
                    continue
                if not rstack and merge_count < 48 and tgt in insns and nxt in insns and tgt != nxt and tgt not in stop_ips and nxt not in stop_ips:
                    diam = _trace_short_arms(insns, stop_ips, nxt, tgt, ip)
                    if diam is not None:
                        arm_t, arm_f, join_ip = diam
                        merged_st = _try_diamond_if_merge(st, c, arm_t, arm_f, coff_ro, pe_ctx)
                        if merged_st is not None:
                            st = merged_st
                            ip = join_ip
                            steps += max(len(arm_t), len(arm_f))
                            merge_count += 1
                            continue
                st2 = st.clone()
                if not rstack and tgt not in insns:
                    outs.append((z3.And(pc, c), "tailcall", bv(tgt, 64), st2))
                else:
                    wl.append((tgt, z3.And(pc, c), st2, steps, list(rstack)))
                if not rstack:
                    wl.append((nxt, z3.And(pc, z3.Not(c)), st, steps, []))
                    break
                pc = z3.And(pc, z3.Not(c))
                ip = nxt
                continue

            # Straight-line insns (extracted into _exec_straightline_insn for S2 diamond merge)
            if _exec_straightline_insn(ins, st, coff_ro, pe_ctx):
                pass
            elif m in ("cmpxchg", "lock cmpxchg"):
                w = ops[0].size * 8
                acc_name = {8: "al", 16: "ax", 32: "eax", 64: "rax"}[w]
                ea = eval_ea(st, ins, ops[0])
                cur = st.rmem(ea, ops[0].size, coff_ro, pe_ctx)
                acc = st.rreg(acc_name)
                src = rop(st, ins, ops[1], coff_ro, pe_ctx)
                eq = cur == acc
                st_ne = st.clone()
                st_ne.zf = z3.BoolVal(False)
                st_ne.wreg(acc_name, cur)
                wl.append((nxt, z3.And(pc, z3.Not(eq)), st_ne, steps, list(rstack)))
                pc = z3.And(pc, eq)
                st.zf = z3.BoolVal(True)
                st.wmem(ea, src, ops[0].size)
            else:
                raise RuntimeError(f"unsupported_mnem:{m}")
            ip = nxt
        else:
            raise RuntimeError("max_steps")
    return outs

def prove_func_smt_cfg(
    rva: int,
    size: int,
    symbol: str,
    ret_kind: str,
    coff_clean: Any,
    fn_hint: dict[str, Any],
    pe_ctx: PeContext,
    arity_cache: dict[int, Any],
    coff_all_insns: dict[int, Any],
    coff_stubs: dict[int, str],
    md: Cs,
    *,
    budget_s: float = 5.0,
    db_jts: list[tuple[int, int]] | None = None,
) -> tuple[bool, str, float]:
    """Prove binary-vs-binary equivalence between `target PE` `[rva, rva+size)` and `coff_clean` `symbol`."""
    t0 = time.time()
    deadline = t0 + budget_s
    o_base = pe_ctx.image_base + rva
    o_bytes = pe_ctx.read_bytes(rva, size)
    c_base, c_bytes = coff_clean.get_func_bytes(symbol)
    o_insns = {i.address: i for i in md.disasm(o_bytes, o_base)}
    c_insns = {i.address: i for i in md.disasm(c_bytes, c_base)}
    coff_ro = {sec.va + idx: b for sec in coff_clean.sections if sec.perm == "R" for idx, b in enumerate(sec.data)}

    # Fix #2: DWARF label mapping skipping any leading `nop` alignment padding
    dwarf_o_to_c: dict[int, int] = {}
    dwarf_c_to_o: dict[int, int] = {}
    for lnm, off in fn_hint.get("labels", {}).items():
        if lnm.startswith("bb_"):
            try:
                ova = pe_ctx.image_base + int(lnm[3:], 16)
                cva = c_base + off
                steps_nop = 0
                while cva in c_insns and c_insns[cva].mnemonic == "nop" and steps_nop < 8:
                    cva += c_insns[cva].size
                    steps_nop += 1
                if ova in o_insns and cva in c_insns:
                    dwarf_o_to_c[ova] = cva
                    dwarf_c_to_o[cva] = ova
            except ValueError:
                pass

    o_jtbls = _scan_jtbl_targets(o_insns, coff_ro, pe_ctx, is_cand=False, db_jts=db_jts)
    c_jtbls = _scan_jtbl_targets(c_insns, coff_ro, pe_ctx, is_cand=True, db_jts=None)
    o_loops = find_loop_headers_exact(o_insns, o_base, o_jtbls)
    c_loops = find_loop_headers_exact(c_insns, c_base, c_jtbls)
    matched_c_loops = {dwarf_o_to_c[ova] for ova in o_loops if ova in dwarf_o_to_c}
    active_o_stops = set(o_loops)
    active_c_stops = set(c_loops) | matched_c_loops
    o_loop_test_masks: list[tuple[int, int]] = []
    for _lva in sorted(o_loops):
        _cva = _lva
        for _ in range(4):
            _ins_m = o_insns.get(_cva)
            if _ins_m is None or _ins_m.mnemonic.startswith(("j", "call", "ret")):
                break
            if _ins_m.mnemonic == "test" and len(_ins_m.operands) == 2 and _ins_m.operands[0].type == X86_OP_REG and _ins_m.operands[1].type == X86_OP_IMM:
                _bw_t = _ins_m.operands[0].size * 8
                _imm_t = int(_ins_m.operands[1].imm) & ((1 << _bw_t) - 1)
                if _bw_t in (8, 16, 32, 64) and _imm_t != 0 and (_bw_t, _imm_t) not in o_loop_test_masks:
                    o_loop_test_masks.append((_bw_t, _imm_t))
            _cva += _ins_m.size
    o_loop_test_masks = o_loop_test_masks[:4]

    init_gprs = {r: (bv(RSP0, 64) if r == "rsp" else z3.BitVec(f"in_{r}", 64)) for r in ALL_GPRS}
    init_ymms = {f"ymm{i}": z3.BitVec(f"in_ymm{i}", 256) for i in range(16)}
    init_gs = z3.BitVec("in_gs", 64)
    init_mem = z3.Const("in_mem", MemSort)
    cut_rel: dict[tuple[int, int], dict[str, Any]] = {}
    verified_cuts: set[tuple[int, int]] = set()
    stk_delta: list[int | None] = [None]

    def is_unsat(conds: list[Any], t_ms: int = 800, *, array_fallback: bool = True) -> bool:
        rem_ms = max(400, int((deadline - time.time()) * 1000))
        s = z3.SolverFor("QF_UFBV")
        _hi = budget_s >= 18.0
        _uf_ms = max(t_ms, 1500 if _hi else 1200) if array_fallback else t_ms
        s.set("timeout", min(_uf_ms, rem_ms))
        s.add(*conds)
        r = s.check()
        if r == z3.unsat:
            return True
        if not array_fallback:
            return False
        # Fix #3 + #30b: exact QF_AUFBV Array lowering re-check with parallel-CI timeout headroom
        rem_ms = max(500, int((deadline - time.time()) * 1000))
        s_a = z3.SolverFor("QF_AUFBV")
        s_a.set("timeout", min(max(t_ms, 12000 if _hi else 4000), rem_ms))
        s_a.add(*lower_list_to_array(conds))
        return s_a.check() == z3.unsat

    def check_overlap(conds: list[Any], t_ms: int = 800) -> z3.CheckSatResult:
        rem_ms = max(500, int((deadline - time.time()) * 1000))
        s = z3.SolverFor("QF_UFBV")
        _hi = budget_s >= 18.0
        s.set("timeout", min(max(t_ms, 1800 if _hi else 1500), rem_ms))
        s.add(*conds)
        ov = s.check()
        if ov == z3.unsat:
            return z3.unsat
        # Confirm via Array lowering before declaring SAT/unknown
        rem_ms = max(500, int((deadline - time.time()) * 1000))
        s_a = z3.SolverFor("QF_AUFBV")
        s_a.set("timeout", min(max(t_ms, 10000 if _hi else 4000), rem_ms))
        s_a.add(*lower_list_to_array(conds))
        return s_a.check()

    def check_mem_eq(pre_in: list[Any], pc_both: Any, so: SymState, sc: SymState) -> bool:
        if not so.blocks and not sc.blocks:
            return True
        if so.canon_mem().eq(sc.canon_mem()):
            return True
        if len(so.blocks) == len(sc.blocks):
            ok = True
            for (bo, bmo), (bc, bmc) in zip(so.blocks, sc.blocks):
                if not (bo.eq(bc) or is_unsat(pre_in + [pc_both, bo != bc], t_ms=400)):
                    ok = False
                    break
                if set(bmo.keys()) != set(bmc.keys()):
                    ok = False
                    break
                for off, vo in bmo.items():
                    vc = bmc[off]
                    if not (vo.eq(vc) or is_unsat(pre_in + [pc_both, vo != vc], t_ms=400)):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return True
        # Full QF_AUFBV Array equivalence across lowered block writes (handles stores whose base or value loaded MemSort!)
        if not so.base_mem.eq(sc.base_mem):
            return False
        memo: dict[int, Any] = {}
        pre_arr = lower_list_to_array(pre_in + [pc_both], memo)
        arr0 = _euf_expr_to_array(so.base_mem, memo)
        ao_m = arr0
        ac_m = arr0
        addrs = []
        for base, bmap in so.blocks:
            base_a = _euf_expr_to_array(base, memo)
            for off, v in sorted(bmap.items()):
                ak = bv(off, 64) if base.eq(_ZERO_BV64) else z3.simplify(base_a + bv(off, 64))
                addrs.append(ak)
                ao_m = z3.Store(ao_m, ak, _euf_expr_to_array(v, memo))
        for base, bmap in sc.blocks:
            base_a = _euf_expr_to_array(base, memo)
            for off, v in sorted(bmap.items()):
                ak = bv(off, 64) if base.eq(_ZERO_BV64) else z3.simplify(base_a + bv(off, 64))
                addrs.append(ak)
                ac_m = z3.Store(ac_m, ak, _euf_expr_to_array(v, memo))
        seen_a: set[int] = set()
        uniq_a = []
        for ak in addrs:
            if ak.get_id() not in seen_a:
                seen_a.add(ak.get_id())
                uniq_a.append(ak)
        s = z3.SolverFor("QF_AUFBV")
        s.set("timeout", min(8000, max(500, int((deadline - time.time()) * 1000))))
        s.add(*pre_arr)
        for ak in uniq_a:
            s.push()
            s.add(z3.Select(ao_m, ak) != z3.Select(ac_m, ak))
            res = s.check()
            s.pop()
            if res != z3.unsat:
                return False
        return True

    def get_cs_prot(st: SymState) -> set[int]:
        prot = set(st.cs_stk_slots)
        for (a_w, nb_w), val_w in st.stk_words.items():
            if nb_w == 8 and any(val_w.eq(init_gprs[cs]) for cs in CALLEE_SAVED_GPRS):
                for k in range(8):
                    prot.add(a_w + k)
            elif nb_w == 16 and any(val_w.eq(z3.simplify(z3.Extract(127, 0, init_ymms[f"ymm{i}"]))) for i in range(6, 16)):
                for k in range(16):
                    prot.add(a_w + k)
        for off in list(st.stk_writes):
            if (off % 8) == 0 and all((off + k) in st.stk for k in range(8)):
                q = z3.simplify(st.read_stk(off, 8))
                if any(q.eq(init_gprs[cs]) for cs in CALLEE_SAVED_GPRS):
                    for k in range(8):
                        prot.add(off + k)
            if (off % 16) == 0 and all((off + k) in st.stk for k in range(16)):
                q = z3.simplify(st.read_stk(off, 16))
                if any(q.eq(z3.simplify(z3.Extract(127, 0, init_ymms[f"ymm{i}"]))) for i in range(6, 16)):
                    for k in range(16):
                        prot.add(off + k)
        return prot

    def _check_stk_buf(
        pre_in: list[Any],
        pc_both: Any,
        ost: SymState,
        cst: SymState,
        ov_i: int,
        cv_i: int,
        d: int,
        o_prot: set[int],
        c_prot: set[int],
        err_tag: str,
    ) -> tuple[bool, str, list[tuple[int, int]]]:
        found: list[tuple[int, int]] = []
        bfs_q: list[tuple[int, int, int]] = [(ov_i, cv_i, d)]
        bfs_seen: set[tuple[int, int]] = {(ov_i, cv_i)}
        while bfs_q:
            b_ov, b_cv, b_d = bfs_q.pop(0)
            upper_o = min([ov for ov, _ in bfs_seen if ov > b_ov], default=RSP0)
            skip_bytes: set[int] = set()
            cand_k_set = {
                a_o - b_ov
                for a_o in ost.stk_writes
                if b_ov <= a_o < upper_o and a_o not in o_prot
                and (a_o + b_d) < RSP0 and (a_o + b_d) not in c_prot
                and ((a_o + b_d) in cst.stk_writes or cst.in_esc_epoch(a_o + b_d))
            }
            for a_c in cst.stk_writes:
                a_o = a_c - b_d
                if b_ov <= a_o < upper_o and a_c < RSP0 and a_o not in o_prot and a_c not in c_prot and ost.in_esc_epoch(a_o):
                    cand_k_set.add(a_o - b_ov)
            cand_ks = sorted(cand_k_set)
            kq_cands = sorted({(k & ~3) for k in cand_ks if b_ov + (k & ~3) + 8 <= upper_o})
            for kq in kq_cands:
                if any((kq + bi) in skip_bytes for bi in range(8)):
                    continue
                if (
                    all(((b_ov + kq + bi) in ost.stk_writes or ost.in_esc_epoch(b_ov + kq + bi)) and (b_ov + kq + bi) not in o_prot for bi in range(8))
                    and all(((b_cv + kq + bi) in cst.stk_writes or cst.in_esc_epoch(b_cv + kq + bi)) and (b_cv + kq + bi) not in c_prot for bi in range(8))
                ):
                    oq = z3.simplify(ost.read_stk(b_ov + kq, 8))
                    cq = z3.simplify(cst.read_stk(b_cv + kq, 8))
                    if z3.is_bv_value(oq) and z3.is_bv_value(cq):
                        oqi, cqi = oq.as_long(), cq.as_long()
                        if STK_LO <= oqi < RSP0 and STK_LO <= cqi < RSP0 and abs((cqi - oqi) - b_d) <= 0x200:
                            for bi in range(8):
                                skip_bytes.add(kq + bi)
                            if (oqi, cqi) not in bfs_seen:
                                if len(bfs_seen) >= 8:
                                    return False, f"{err_tag}_depth", []
                                bfs_seen.add((oqi, cqi))
                                bfs_q.append((oqi, cqi, cqi - oqi))
            for k in cand_ks:
                if k in skip_bytes:
                    continue
                ob = ost.read_stk(b_ov + k, 1)
                cb = cst.read_stk(b_cv + k, 1)
                if not (ob.eq(cb) or is_unsat(pre_in + [pc_both, ob != cb], t_ms=400)):
                    return False, err_tag, []
            found.append((b_ov, b_cv))
        return True, "ok", found

    def check_call_args_and_mem(
        pre_in: list[Any], pc_both: Any, ost: SymState, cst: SymState, otgt: Any, ctgt: Any
    ) -> tuple[bool, str, list[tuple[int, int]]]:
        if not (otgt.eq(ctgt) or is_unsat(pre_in + [pc_both, otgt != ctgt], t_ms=700)):
            return False, "call_tgt_mismatch", []
        if not check_mem_eq(pre_in, pc_both, ost, cst):
            return False, "call_mem_mismatch", []
        escaped: list[tuple[int, int]] = []
        prot_cache: list[tuple[set[int], set[int]] | None] = [None]

        def _get_prots() -> tuple[set[int], set[int]]:
            if prot_cache[0] is None:
                prot_cache[0] = (get_cs_prot(ost), get_cs_prot(cst))
            return prot_cache[0]

        def _match_arg_or_stk_ptr(
            cond_ctx: list[Any],
            oa_expr: Any,
            ca_expr: Any,
            oa_full_expr: Any,
            ca_full_expr: Any,
            wb: int,
            err_mismatch: str,
            err_stk: str,
            depth: int = 0,
        ) -> tuple[bool, str]:
            if oa_expr.eq(ca_expr) or is_unsat(cond_ctx + [oa_expr != ca_expr], t_ms=700):
                return True, "ok"
            if wb != 64:
                return False, err_mismatch
            oa_s = z3.simplify(oa_full_expr)
            ca_s = z3.simplify(ca_full_expr)
            if z3.is_bv_value(oa_s) and z3.is_bv_value(ca_s):
                ov_i, cv_i = oa_s.as_long(), ca_s.as_long()
                if STK_LO <= ov_i < STK_HI and STK_LO <= cv_i < STK_HI:
                    d = cv_i - ov_i
                    if stk_delta[0] is None:
                        stk_delta[0] = d
                    if stk_delta[0] == d:
                        o_p, c_p = _get_prots()
                        ok_sb, msg_sb, sb_found = _check_stk_buf(
                            cond_ctx, z3.BoolVal(True), ost, cst, ov_i, cv_i, d, o_p, c_p, err_stk
                        )
                        if not ok_sb:
                            return False, msg_sb
                        escaped.extend(sb_found)
                        return True, "ok"
            def _split_ite_arms(arms_list: list[tuple[Any, Any, Any]]) -> tuple[bool, str]:
                any_arm_feasible = False
                for arm_c, arm_o, arm_ca in arms_list:
                    arm_ctx = cond_ctx + [arm_c]
                    if is_unsat(arm_ctx, t_ms=200, array_fallback=False):
                        continue
                    any_arm_feasible = True
                    ok_a, msg_a = _match_arg_or_stk_ptr(
                        arm_ctx, arm_o, arm_ca, arm_o, arm_ca, 64, err_mismatch, err_stk, depth + 1
                    )
                    if not ok_a:
                        return False, msg_a
                if any_arm_feasible:
                    return True, "ok"
                return False, err_mismatch

            if (
                depth < 3
                and z3.is_app(oa_s)
                and z3.is_app(ca_s)
                and oa_s.decl().kind() == z3.Z3_OP_ITE
                and ca_s.decl().kind() == z3.Z3_OP_ITE
            ):
                oc, ot, oe = oa_s.arg(0), oa_s.arg(1), oa_s.arg(2)
                cc, ct, ce = ca_s.arg(0), ca_s.arg(1), ca_s.arg(2)
                arms: list[tuple[Any, Any, Any]] | None = None
                if oc.eq(cc) or is_unsat(cond_ctx + [oc != cc], t_ms=400):
                    arms = [(oc, ot, ct), (z3.Not(oc), oe, ce)]
                elif is_unsat(cond_ctx + [oc != z3.Not(cc)], t_ms=400):
                    arms = [(oc, ot, ce), (z3.Not(oc), oe, ct)]
                if arms is not None:
                    return _split_ite_arms(arms)
            elif depth < 3 and z3.is_app(ca_s) and ca_s.decl().kind() == z3.Z3_OP_ITE:
                cc, ct, ce = ca_s.arg(0), ca_s.arg(1), ca_s.arg(2)
                return _split_ite_arms([(cc, oa_s, ct), (z3.Not(cc), oa_s, ce)])
            elif depth < 3 and z3.is_app(oa_s) and oa_s.decl().kind() == z3.Z3_OP_ITE:
                oc, ot, oe = oa_s.arg(0), oa_s.arg(1), oa_s.arg(2)
                return _split_ite_arms([(oc, ot, ca_s), (z3.Not(oc), oe, ca_s)])
            return False, err_mismatch

        base_ctx = pre_in + [pc_both]
        if z3.is_bv_value(otgt) and (otgt.as_long() - pe_ctx.image_base) in pe_ctx.fn_sizes:
            crva = otgt.as_long() - pe_ctx.image_base
            slot_kinds, read_int, read_xmm = inspect_callee_arity_v11(pe_ctx, crva, arity_cache, include_extra_cs_xmm=True)
            for slot in read_int:
                sk = slot_kinds.get(slot, "u64")
                wb = {"u8": 8, "u16": 16, "u32": 32, "f32": 32, "f64": 64}.get(sk, 64)
                nb_s = wb // 8
                if slot < 4:
                    rn = ("rcx", "rdx", "r8", "r9")[slot]
                    oa_full = ost.rreg(rn)
                    ca_full = cst.rreg(rn)
                else:
                    rn = f"s{slot}"
                    _o_rsp_s = z3.simplify(ost.rreg("rsp"))
                    _c_rsp_s = z3.simplify(cst.rreg("rsp"))
                    if not (z3.is_bv_value(_o_rsp_s) and z3.is_bv_value(_c_rsp_s)):
                        return False, "sym_rsp_call_arg", []
                    o_sa = _o_rsp_s.as_long() + 0x20 + 8 * (slot - 4)
                    c_sa = _c_rsp_s.as_long() + 0x20 + 8 * (slot - 4)
                    o_prot, c_prot = _get_prots()
                    if o_sa >= RSP0 or o_sa in o_prot:
                        continue
                    act_nb = 0
                    for cand_nb in (nb_s, 4, 2, 1):
                        if cand_nb <= nb_s and all((o_sa + k) in ost.stk and (o_sa + k) not in o_prot for k in range(cand_nb)):
                            act_nb = cand_nb
                            break
                    if act_nb == 0:
                        continue
                    if not all(((c_sa + k) in cst.stk or cst.in_esc_epoch(c_sa + k)) for k in range(act_nb)):
                        return False, f"call_arg_{rn}_uninit->0x{crva:x}", []
                    wb = act_nb * 8
                    oa_full = ost.read_stk(o_sa, act_nb)
                    ca_full = cst.read_stk(c_sa, act_nb)
                oa = z3.Extract(wb - 1, 0, oa_full) if oa_full.size() > wb else oa_full
                ca = z3.Extract(wb - 1, 0, ca_full) if ca_full.size() > wb else ca_full
                ok_m, msg_m = _match_arg_or_stk_ptr(
                    base_ctx, oa, ca, oa_full, ca_full, wb,
                    f"call_arg_{rn}_mismatch->0x{crva:x}",
                    f"call_stk_buf_mismatch->0x{crva:x}",
                )
                if not ok_m:
                    return False, msg_m, []
            for slot in read_xmm:
                if slot >= 4:
                    continue
                xn = f"xmm{slot}"
                xsk = slot_kinds.get(slot, "v128")
                xwb = {"f32": 32, "f64": 64}.get(xsk, 128)
                ox = ost.rreg(xn)
                cx = cst.rreg(xn)
                if xwb < 128:
                    ox = z3.Extract(xwb - 1, 0, ox)
                    cx = z3.Extract(xwb - 1, 0, cx)
                if not (ox.eq(cx) or is_unsat(pre_in + [pc_both, ox != cx], t_ms=700)):
                    return False, f"call_arg_{xn}_mismatch->0x{crva:x}", []
        else:
            # Indirect call (symbolic target): verify all 4 Win64 arg slots with escaped-stack support
            # and Win64 ABI single-type slot exclusivity (non-varargs slot i is EITHER GPR or XMM).
            gpr_slots_used: set[int] = set()
            for idx_s, rn in enumerate(("rcx", "rdx", "r8", "r9")):
                if rn in ost.clobbered_regs:
                    continue
                oa, ca = ost.rreg(rn), cst.rreg(rn)
                if idx_s in ost.written_xmms and oa.eq(init_gprs[rn]) and not (idx_s == 0 and _ast_contains(otgt, init_gprs["rcx"])):
                    continue
                if not oa.eq(init_gprs[rn]):
                    gpr_slots_used.add(idx_s)
                elif idx_s == 0 and (
                    _ast_contains(otgt, init_gprs["rcx"])
                    or any(_ast_contains(ea, init_gprs["rcx"]) for ea, _, _ in ost.mem_reads)
                ):
                    gpr_slots_used.add(0)
                ok_ic, msg_ic = _match_arg_or_stk_ptr(
                    base_ctx, oa, ca, oa, ca, 64,
                    f"icall_arg_{rn}_mismatch",
                    "icall_stk_buf_mismatch",
                )
                if not ok_ic:
                    return False, msg_ic, []
            _o_rsp_ic = z3.simplify(ost.rreg("rsp"))
            _c_rsp_ic = z3.simplify(cst.rreg("rsp"))
            if not (z3.is_bv_value(_o_rsp_ic) and z3.is_bv_value(_c_rsp_ic)):
                return False, "sym_rsp_icall", []
            rsp_o_ic = _o_rsp_ic.as_long()
            rsp_c_ic = _c_rsp_ic.as_long()
            for k_sa in range(6):
                o_sa = rsp_o_ic + 0x20 + 8 * k_sa
                c_sa = rsp_c_ic + 0x20 + 8 * k_sa
                if all((o_sa + b) in ost.stk_writes for b in range(8)) and all((c_sa + b) in cst.stk_writes for b in range(8)):
                    oq = z3.simplify(ost.read_stk(o_sa, 8))
                    cq = z3.simplify(cst.read_stk(c_sa, 8))
                    if z3.is_bv_value(oq) and z3.is_bv_value(cq):
                        ov_i, cv_i = oq.as_long(), cq.as_long()
                        if STK_LO <= ov_i < RSP0 and STK_LO <= cv_i < RSP0:
                            d = cv_i - ov_i
                            if stk_delta[0] is None:
                                stk_delta[0] = d
                            if stk_delta[0] == d:
                                o_prot_ic, c_prot_ic = _get_prots()
                                ok_sb, msg_sb, sb_found = _check_stk_buf(
                                    pre_in, pc_both, ost, cst, ov_i, cv_i, d, o_prot_ic, c_prot_ic, "icall_stk_buf_mismatch"
                                )
                                if not ok_sb:
                                    return False, msg_sb, []
                                escaped.extend(sb_found)
            for i in range(4):
                xn = f"xmm{i}"
                if xn in ost.clobbered_regs:
                    continue
                oa, ca = ost.rreg(xn), cst.rreg(xn)
                if i in gpr_slots_used and ost.last_arg_kind.get(i) != "xmm":
                    continue
                if not (oa.eq(ca) or is_unsat(pre_in + [pc_both, oa != ca], t_ms=700)):
                    return False, f"icall_arg_{xn}_mismatch", []
        return True, "ok", escaped

    def _collect_locs(st: SymState, side: str) -> list[tuple[tuple[Any, ...], Any]]:
        locs: list[tuple[tuple[Any, ...], Any]] = [((side, "gpr", r), z3.simplify(st.rreg(r))) for r in ALL_GPRS if r != "rsp"]
        locs += [((side, "xmm", i), z3.simplify(st.rreg(f"xmm{i}"))) for i in range(16)]
        done4: set[int] = set()
        done8: set[int] = set()
        done16: set[int] = set()
        # Exact full-word stack spills first (`stk_words`, avoids Z3 Concat(Extract) loss on expressions like rcx+0xc0!)
        for (a, nb), val in sorted(st.stk_words.items()):
            if nb in (4, 8, 16) and all((a + k) in st.stk_writes for k in range(nb)):
                locs.append(((side, f"stk{nb}", a), val))
                if nb == 4:
                    done4.add(a)
                elif nb == 8:
                    done8.add(a)
                else:
                    done16.add(a)
        for off in sorted(st.stk_writes):
            a4 = off & ~3
            if a4 not in done4 and all(((a4 + k) in st.stk or st.in_esc_epoch(a4 + k)) for k in range(4)):
                done4.add(a4)
                locs.append(((side, "stk4", a4), z3.simplify(st.read_stk(a4, 4))))
            a8 = off & ~7
            if a8 not in done8 and all(((a8 + k) in st.stk or st.in_esc_epoch(a8 + k)) for k in range(8)):
                done8.add(a8)
                locs.append(((side, "stk8", a8), z3.simplify(st.read_stk(a8, 8))))
            a16 = off & ~15
            if a16 not in done16 and all(((a16 + k) in st.stk or st.in_esc_epoch(a16 + k)) for k in range(16)):
                done16.add(a16)
                locs.append(((side, "stk16", a16), z3.simplify(st.read_stk(a16, 16))))
        for lo_e, hi_e, _tag_e, _prot_e in st.esc_epochs:
            hi8 = min(hi_e, lo_e + 512)
            for a8 in range((lo_e + 7) & ~7, hi8 - 7, 8):
                if a8 not in done8 and all(((a8 + k) in st.stk or st.in_esc_epoch(a8 + k)) for k in range(8)):
                    done8.add(a8)
                    locs.append(((side, "stk8", a8), z3.simplify(st.read_stk(a8, 8))))
            hi4 = min(hi_e, lo_e + 128)
            for a4 in range((lo_e + 3) & ~3, hi4 - 3, 4):
                if a4 not in done4 and all(((a4 + k) in st.stk or st.in_esc_epoch(a4 + k)) for k in range(4)):
                    done4.add(a4)
                    locs.append(((side, "stk4", a4), z3.simplify(st.read_stk(a4, 4))))
        return locs

    def _read_loc(st: SymState, loc: tuple[Any, ...]) -> Any:
        _, kind, key = loc
        if kind == "gpr":
            return z3.simplify(st.rreg(key))
        if kind == "xmm":
            return z3.simplify(st.rreg(f"xmm{key}"))
        if kind == "stk4":
            return z3.simplify(st.read_stk(key, 4)) if all(((key + k) in st.stk or st.in_esc_epoch(key + k)) for k in range(4)) else None
        if kind == "stk8":
            return z3.simplify(st.read_stk(key, 8)) if all(((key + k) in st.stk or st.in_esc_epoch(key + k)) for k in range(8)) else None
        if kind == "stk16":
            return z3.simplify(st.read_stk(key, 16)) if all(((key + k) in st.stk or st.in_esc_epoch(key + k)) for k in range(16)) else None
        if kind == "stk1":
            return z3.simplify(st.read_stk(key, 1)) if (key in st.stk or st.in_esc_epoch(key)) else None
        return None

    def extract_rel(o_ip: int, c_ip: int, so: SymState, sc: SymState, pre_in: list[Any], pc_both: Any) -> dict[str, Any]:
        olocs = _collect_locs(so, "o")
        clocs = _collect_locs(sc, "c")
        _o_rsp_e = z3.simplify(so.rreg("rsp"))
        _c_rsp_e = z3.simplify(sc.rreg("rsp"))
        if not (z3.is_bv_value(_o_rsp_e) and z3.is_bv_value(_c_rsp_e)):
            raise RuntimeError("sym_rsp_at_cut")
        rsp_o = _o_rsp_e.as_long()
        rsp_c = _c_rsp_e.as_long()
        rel: dict[str, Any] = {
            "consts": [], "sub_consts": [], "init_cs": [], "eq_pairs": [], "aff_pairs": [],
            "lin_pairs": [], "c_aff32_pairs": [],
            "lo32_pairs": [], "lo8_pairs": [], "z32": [], "z16": [], "nonzero": [], "mask_preds": [], "aff32_pairs": [], "mem_eq": [], "rsp_o": rsp_o, "rsp_c": rsp_c,
            "o_clob": set(so.clobbered_regs),
            "o_cs_stk": set(get_cs_prot(so)),
            "c_cs_stk": set(get_cs_prot(sc)),
            "esc_pairs": [],
            "o_stk_dirty": set(),
            "c_stk_dirty": set(),
        }
        _keep_asts: list[Any] = []
        _teb_tls = z3.BitVec("in_teb_tls_ptr", 64)
        _keep_asts.append(_teb_tls)
        init_map = {init_gprs[r].get_id(): ("gpr", r) for r in CALLEE_SAVED_GPRS}
        init_map[_teb_tls.get_id()] = ("teb_tls", 0)
        for i in range(6, 16):
            ix = z3.simplify(z3.Extract(127, 0, init_ymms[f"ymm{i}"]))
            _keep_asts.append(ix)
            init_map[ix.get_id()] = ("xmm", i)
        for s_off in range(0x28, 0x180, 8):
            sa8 = z3.simplify(z3.Concat(*[z3.BitVec(f"in_sarg_{s_off + k:x}", 8) for k in range(7, -1, -1)]))
            _keep_asts.append(sa8)
            init_map[sa8.get_id()] = ("sarg8", s_off)
            sa4 = z3.simplify(z3.Concat(*[z3.BitVec(f"in_sarg_{s_off + k:x}", 8) for k in range(3, -1, -1)]))
            _keep_asts.append(sa4)
            init_map[sa4.get_id()] = ("sarg4", s_off)
            sa4z = z3.simplify(z3.ZeroExt(32, sa4))
            _keep_asts.append(sa4z)
            init_map[sa4z.get_id()] = ("sarg4z", s_off)
            sa4x = z3.simplify(z3.ZeroExt(96, sa4))
            _keep_asts.append(sa4x)
            init_map[sa4x.get_id()] = ("sarg4x", s_off)
            sa8x = z3.simplify(z3.ZeroExt(64, sa8))
            _keep_asts.append(sa8x)
            init_map[sa8x.get_id()] = ("sarg8x", s_off)
            sa1 = z3.BitVec(f"in_sarg_{s_off:x}", 8)
            sa1z = z3.simplify(z3.ZeroExt(56, sa1))
            _keep_asts.append(sa1z)
            init_map[sa1z.get_id()] = ("sarg1z", s_off)
            sa2 = z3.simplify(z3.Concat(z3.BitVec(f"in_sarg_{s_off + 1:x}", 8), sa1))
            sa2z = z3.simplify(z3.ZeroExt(48, sa2))
            _keep_asts.append(sa2z)
            init_map[sa2z.get_id()] = ("sarg2z", s_off)
        by_ast: dict[tuple[int, int], list[tuple[Any, ...]]] = defaultdict(list)
        by_lo32: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        by_lo8: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        by_base: dict[int, list[tuple[tuple[Any, ...], int]]] = defaultdict(list)
        for loc, expr in olocs + clocs:
            _keep_asts.append(expr)
            if z3.is_bv_value(expr):
                cval = expr.as_long()
                rel["consts"].append((loc, expr.size(), cval))
                if o_ip in o_loops and loc[1] in ("gpr", "xmm"):
                    by_ast[(expr.size(), expr.get_id())].append(loc)
                    if expr.size() == 64 and loc[1] == "gpr":
                        if (cval >> 32) == 0:
                            rel["z32"].append(loc)
                        by_base[_ZERO_BV64.get_id()].append((loc, cval))
                continue
            eid = expr.get_id()
            if eid in init_map:
                rel["init_cs"].append((loc, init_map[eid]))
            by_ast[(expr.size(), eid)].append(loc)
            if expr.size() == 64:
                base, off = split_add_const(expr)
                _keep_asts.append(base)
                by_base[base.get_id()].append((loc, off))
                hi = z3.simplify(z3.Extract(63, 32, expr))
                if z3.is_bv_value(hi) and hi.as_long() == 0:
                    rel["z32"].append(loc)
                hi48 = z3.simplify(z3.Extract(63, 16, expr))
                if z3.is_bv_value(hi48) and hi48.as_long() == 0:
                    rel["z16"].append(loc)
                if loc[1] == "gpr":
                    for nb_c in (32, 16, 8):
                        sub_c = z3.simplify(z3.Extract(nb_c - 1, 0, expr))
                        if z3.is_bv_value(sub_c):
                            rel["sub_consts"].append((loc, nb_c, sub_c.as_long()))
                            break
                lo = z3.simplify(z3.Extract(31, 0, expr))
                if not z3.is_bv_value(lo):
                    _keep_asts.append(lo)
                    by_lo32[lo.get_id()].append(loc)
                if loc[1] == "gpr":
                    lo8 = z3.simplify(z3.Extract(7, 0, expr))
                    if not z3.is_bv_value(lo8):
                        _keep_asts.append(lo8)
                        by_lo8[lo8.get_id()].append(loc)
            elif expr.size() == 32:
                by_lo32[expr.get_id()].append(loc)
            elif expr.size() == 128:
                lo32x = z3.simplify(z3.Extract(31, 0, expr))
                if not z3.is_bv_value(lo32x):
                    _keep_asts.append(lo32x)
                    by_lo32[lo32x.get_id()].append(loc)
            if loc[1] == "gpr" and expr.size() == 64 and o_ip in o_loops:
                if is_unsat(pre_in + [pc_both, expr == bv(0, 64)], t_ms=80, array_fallback=False):
                    rel["nonzero"].append((loc, 64))
                elif is_unsat(pre_in + [pc_both, z3.Extract(31, 0, expr) == bv(0, 32)], t_ms=80, array_fallback=False):
                    rel["nonzero"].append((loc, 32))
        paired_64: set[tuple[Any, Any]] = set()
        seen_eq: set[tuple[Any, Any, int]] = set()
        for (bits, _), grp in by_ast.items():
            for ol in [l for l in grp if l[0] == "o"]:
                for cl in [l for l in grp if l[0] == "c"]:
                    if (ol, cl, bits) not in seen_eq:
                        seen_eq.add((ol, cl, bits))
                        rel["eq_pairs"].append((ol, cl, bits))
                        if bits == 64:
                            paired_64.add((ol, cl))
        for _, grp in by_base.items():
            og = [(l, o) for l, o in grp if l[0] == "o"]
            cg = [(l, o) for l, o in grp if l[0] == "c"]
            for ol, oo in og:
                for cl, co in cg:
                    d = (oo - co) & ((1 << 64) - 1)
                    if d != 0 and (ol, cl) not in paired_64:
                        rel["aff_pairs"].append((ol, cl, d))
                        paired_64.add((ol, cl))
        paired_128: set[tuple[Any, Any]] = {(ol, cl) for ol, cl, b in rel["eq_pairs"] if b == 128}
        paired_32: set[tuple[Any, Any]] = {(ol, cl) for ol, cl, b in rel["eq_pairs"] if b == 32}
        paired_lo32: set[tuple[Any, Any]] = set()
        for _, grp in by_lo32.items():
            for ol in [l for l in grp if l[0] == "o"]:
                for cl in [l for l in grp if l[0] == "c"]:
                    if (ol, cl) not in paired_64 and (ol, cl) not in paired_128 and (ol, cl) not in paired_32:
                        rel["lo32_pairs"].append((ol, cl))
                        paired_lo32.add((ol, cl))
        for _, grp in by_lo8.items():
            for ol in [l for l in grp if l[0] == "o"]:
                for cl in [l for l in grp if l[0] == "c"]:
                    if (ol, cl) not in paired_64 and (ol, cl) not in paired_lo32:
                        rel["lo8_pairs"].append((ol, cl))
        for side_st, other_locs in ((so, clocs), (sc, olocs)):
            if side_st.has_writes():
                continue
            for ea, nb, mval in side_st.mem_reads:
                ea_locs = [l for l, e in (olocs if side_st is so else clocs) if e.size() == 64 and e.eq(ea)]
                if not ea_locs:
                    continue
                ptr_loc = ea_locs[0]
                for oloc, oexpr in other_locs:
                    if nb == 4 and oexpr.size() == 64:
                        if z3.simplify(z3.Extract(31, 0, oexpr)).eq(mval):
                            rel["mem_eq"].append((ptr_loc, nb, oloc, 32))
                            break
                    elif oexpr.size() == nb * 8 and oexpr.eq(mval):
                        rel["mem_eq"].append((ptr_loc, nb, oloc, nb * 8))
                        break
        # DWARF DW_AT_location hints
        pc_off = c_ip - c_base
        for vname, loc_list in fn_hint.get("vars", {}).items():
            if vname.startswith("r_") and vname[2:] in ALL_GPRS and vname[2:] != "rsp":
                o_loc: tuple[Any, ...] = ("o", "gpr", vname[2:])
            elif vname.startswith(("x_", "y_")) and vname[2:].isdigit():
                o_loc = ("o", "xmm", int(vname[2:]))
            else:
                continue
            ov = _read_loc(so, o_loc)
            if ov is None:
                continue
            for lo_p, hi_p, lstr in loc_list:
                if lo_p <= pc_off < hi_p:
                    parsed = parse_dwarf_expr_to_loc(lstr, rsp_c)
                    if not parsed:
                        continue
                    pk, pv, pb = parsed
                    if pk == "const":
                        if is_unsat(pre_in + [pc_both, ov != bv(pv, ov.size())], t_ms=150, array_fallback=False):
                            rel["consts"].append((o_loc, ov.size(), pv))
                    elif pk in ("gpr", "xmm", "stk8"):
                        c_loc: tuple[Any, ...] = ("c", pk, pv)
                        cv = _read_loc(sc, c_loc)
                        if cv is None:
                            continue
                        if pb == 64 and ov.size() == 64 and cv.size() == 64 and (o_loc, c_loc, 64) not in seen_eq:
                            if is_unsat(pre_in + [pc_both, ov != cv], t_ms=150, array_fallback=False):
                                seen_eq.add((o_loc, c_loc, 64))
                                rel["eq_pairs"].append((o_loc, c_loc, 64))
                                paired_64.add((o_loc, c_loc))
                        elif pb == 128 and ov.size() == 128 and cv.size() == 128 and (o_loc, c_loc, 128) not in seen_eq:
                            if is_unsat(pre_in + [pc_both, ov != cv], t_ms=150, array_fallback=False):
                                seen_eq.add((o_loc, c_loc, 128))
                                rel["eq_pairs"].append((o_loc, c_loc, 128))
                                paired_128.add((o_loc, c_loc))
                        elif pb == 32 and ov.size() == 64 and cv.size() == 64 and (o_loc, c_loc) not in paired_64:
                            if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, ov) != z3.Extract(31, 0, cv)], t_ms=150, array_fallback=False):
                                rel["lo32_pairs"].append((o_loc, c_loc))
        # Bounded SAT model filter for fast semantic matching across GPRs, XMMs, and 32-bit affine offsets
        _sm = z3.SolverFor("QF_UFBV")
        _sm.set("timeout", 200 if budget_s >= 18.0 else 150)
        _sm.add(*pre_in, pc_both)
        _mdl = _sm.model() if _sm.check() == z3.sat else None
        def _meval(expr: Any) -> int | None:
            if _mdl is None:
                return None
            ev = _mdl.eval(expr, model_completion=True)
            return ev.as_long() if z3.is_bv_value(ev) else None
        paired_lo8 = set(rel.get("lo8_pairs", []))
        for rn in ALL_GPRS:
            if rn == "rsp":
                continue
            ol = ("o", "gpr", rn)
            cl = ("c", "gpr", rn)
            if (ol, cl) in paired_64 or (ol, cl, 64) in seen_eq:
                continue
            ov = _read_loc(so, ol)
            cv = _read_loc(sc, cl)
            if ov is None or cv is None or ov.size() != 64 or cv.size() != 64:
                continue
            mo, mc = _meval(ov), _meval(cv)
            if mo is None or mc is None or mo == mc:
                if is_unsat(pre_in + [pc_both, ov != cv], t_ms=100, array_fallback=False):
                    seen_eq.add((ol, cl, 64))
                    rel["eq_pairs"].append((ol, cl, 64))
                    paired_64.add((ol, cl))
                    continue
            if (ol, cl) not in paired_lo32 and (mo is None or mc is None or (mo & 0xFFFFFFFF) == (mc & 0xFFFFFFFF)):
                if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, ov) != z3.Extract(31, 0, cv)], t_ms=100, array_fallback=False):
                    rel["lo32_pairs"].append((ol, cl))
                    paired_lo32.add((ol, cl))
                    continue
            if (ol, cl) not in paired_lo32 and (ol, cl) not in paired_lo8 and (mo is None or mc is None or (mo & 0xFF) == (mc & 0xFF)):
                if is_unsat(pre_in + [pc_both, z3.Extract(7, 0, ov) != z3.Extract(7, 0, cv)], t_ms=80, array_fallback=False):
                    rel["lo8_pairs"].append((ol, cl))
                    paired_lo8.add((ol, cl))
        for xi in range(16):
            ol = ("o", "xmm", xi)
            cl = ("c", "xmm", xi)
            if (ol, cl) in paired_128 or (ol, cl, 128) in seen_eq:
                continue
            ov = _read_loc(so, ol)
            cv = _read_loc(sc, cl)
            if ov is None or cv is None or ov.size() != 128 or cv.size() != 128:
                continue
            mo, mc = _meval(ov), _meval(cv)
            if mo is None or mc is None or mo == mc:
                if is_unsat(pre_in + [pc_both, ov != cv], t_ms=100, array_fallback=False):
                    seen_eq.add((ol, cl, 128))
                    rel["eq_pairs"].append((ol, cl, 128))
                    paired_128.add((ol, cl))
        matched_o = {ol for ol, _, _ in rel["eq_pairs"]} | {ol for ol, _ in rel["lo32_pairs"]} | {ol for ol, _ in rel["lo8_pairs"]}
        matched_c = {cl for _, cl, _ in rel["eq_pairs"]} | {cl for _, cl in rel["lo32_pairs"]} | {cl for _, cl in rel["lo8_pairs"]}
        unm_o = [(("o", "gpr", rn), _read_loc(so, ("o", "gpr", rn))) for rn in ALL_GPRS if rn != "rsp" and ("o", "gpr", rn) not in matched_o]
        unm_c = [(("c", "gpr", rn), _read_loc(sc, ("c", "gpr", rn))) for rn in ALL_GPRS if rn != "rsp" and ("c", "gpr", rn) not in matched_c]
        unm_o = [(l, v, _meval(v)) for l, v in unm_o if v is not None and not z3.is_bv_value(v)]
        unm_c = [(l, v, _meval(v)) for l, v in unm_c if v is not None and not z3.is_bv_value(v)]
        _z3_budget = 28
        for ol, ov, mo in unm_o:
            if _z3_budget <= 0:
                break
            for cl, cv, mc in unm_c:
                if _z3_budget <= 0:
                    break
                if mo is not None and mc is not None and (mo & 0xFF) != (mc & 0xFF):
                    continue
                if mo is None or mc is None or mo == mc:
                    _z3_budget -= 1
                    if is_unsat(pre_in + [pc_both, ov != cv], t_ms=70, array_fallback=False):
                        seen_eq.add((ol, cl, 64))
                        rel["eq_pairs"].append((ol, cl, 64))
                        paired_64.add((ol, cl))
                        break
                if mo is None or mc is None or (mo & 0xFFFFFFFF) == (mc & 0xFFFFFFFF):
                    _z3_budget -= 1
                    if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, ov) != z3.Extract(31, 0, cv)], t_ms=70, array_fallback=False):
                        rel["lo32_pairs"].append((ol, cl))
                        paired_lo32.add((ol, cl))
                        break
                if mo is None or mc is None or (mo & 0xFF) == (mc & 0xFF):
                    _z3_budget -= 1
                    if is_unsat(pre_in + [pc_both, z3.Extract(7, 0, ov) != z3.Extract(7, 0, cv)], t_ms=60, array_fallback=False):
                        rel["lo8_pairs"].append((ol, cl))
                        paired_lo8.add((ol, cl))
                        break
        # Fix 1 + V13.1 Fixes B/C: Do NOT exclude lo8_pairs here; separate per-cl budgets (no starvation!); 64-bit semantic aff_pairs before 32-bit; fix continue in c_aff32_pairs; 1-op & 2-op lin_pairs
        matched_c2 = {cl for _, cl, _ in rel["eq_pairs"]} | {cl for _, cl in rel["lo32_pairs"]} | {cl for _, cl, _ in rel["aff_pairs"]}
        o_gprs_raw = [(("o", "gpr", rn), _read_loc(so, ("o", "gpr", rn))) for rn in ALL_GPRS if rn != "rsp"]
        o_gprs_sym = [(l, v, _meval(v)) for l, v in o_gprs_raw if v is not None and not z3.is_bv_value(v)]
        o_stk_raw: list[tuple[tuple[Any, ...], Any]] = []
        for ol_s, ev_s in olocs:
            if len(o_stk_raw) >= 16:
                break
            if ol_s[1] in ("stk4", "stk8") and not z3.is_bv_value(ev_s):
                o_stk_raw.append((ol_s, ev_s))
        o_stk_sym = [(l, v, _meval(v)) for l, v in o_stk_raw if v is not None]
        all_o_sym = o_gprs_sym + o_stk_sym
        unm_c2_raw = [(("c", "gpr", rn), _read_loc(sc, ("c", "gpr", rn))) for rn in ALL_GPRS if rn != "rsp" and ("c", "gpr", rn) not in matched_c2]
        unm_c2 = [(l, v, _meval(v)) for l, v in unm_c2_raw if v is not None and not z3.is_bv_value(v)]

        # Pass 1: Semantic 64-bit eq_pairs & aff_pairs (vo == vc + d64, full 64-bit first so pointer offsets aren't truncated to 32-bit!)
        _aff64_b = 48
        for cl, cv, mc in unm_c2:
            if _aff64_b <= 0:
                break
            if mc is None or cl in matched_c2 or cv.size() != 64:
                continue
            cands64: list[tuple[int, tuple[Any, ...], Any, int]] = []
            for ol, ov, mo in o_gprs_sym:
                if mo is None or ov.size() != 64:
                    continue
                d64 = (mo - mc) & 0xFFFFFFFFFFFFFFFF
                d_s = d64 if d64 < (1 << 63) else d64 - (1 << 64)
                if abs(d_s) <= 0x10000000:
                    cands64.append((abs(d_s), ol, ov, d64))
            cands64.sort(key=lambda t: t[0])
            per_cl64 = 6
            for _absd, ol, ov, d64 in cands64:
                if per_cl64 <= 0 or _aff64_b <= 0:
                    break
                per_cl64 -= 1
                _aff64_b -= 1
                if d64 == 0:
                    if is_unsat(pre_in + [pc_both, ov != cv], t_ms=60, array_fallback=False):
                        if (ol, cl, 64) not in seen_eq:
                            seen_eq.add((ol, cl, 64))
                            rel["eq_pairs"].append((ol, cl, 64))
                        paired_64.add((ol, cl))
                        matched_c2.add(cl)
                        break
                elif is_unsat(pre_in + [pc_both, ov != cv + bv(d64, 64)], t_ms=60, array_fallback=False):
                    rel["aff_pairs"].append((ol, cl, d64))
                    paired_64.add((ol, cl))
                    matched_c2.add(cl)
                    break

        # Pass 2: Orig GPR vs Cand GPR 32-bit lo32 / aff32_pairs (per-cl budget = 8, total = 64)
        _a32_gpr_b = 64
        for cl, cv, mc in unm_c2:
            if _a32_gpr_b <= 0:
                break
            if mc is None or cl in matched_c2:
                continue
            cands32: list[tuple[int, tuple[Any, ...], Any, int]] = []
            for ol, ov, mo in o_gprs_sym:
                if mo is None:
                    continue
                d32 = (mc - mo) & 0xFFFFFFFF
                d_abs = d32 if d32 < 0x80000000 else 0x100000000 - d32
                if d32 == 0 or d32 <= 0x1000000 or d32 >= 0xFF000000:
                    cands32.append((d_abs, ol, ov, d32))
            cands32.sort(key=lambda t: t[0])
            per_cl32 = 8
            for _dabs, ol, ov, d32 in cands32:
                if per_cl32 <= 0 or _a32_gpr_b <= 0:
                    break
                if d32 == 0:
                    if (ol, cl) in paired_lo32 or (ol, cl) in paired_64:
                        continue
                    per_cl32 -= 1
                    _a32_gpr_b -= 1
                    if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv) != z3.Extract(31, 0, ov)], t_ms=60, array_fallback=False):
                        rel["lo32_pairs"].append((ol, cl))
                        paired_lo32.add((ol, cl))
                        matched_c2.add(cl)
                        break
                else:
                    per_cl32 -= 1
                    _a32_gpr_b -= 1
                    if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv) != z3.Extract(31, 0, ov) + bv(d32, 32)], t_ms=60, array_fallback=False):
                        rel["aff32_pairs"].append((ol, cl, d32))
                        matched_c2.add(cl)
                        break

        # Pass 3: Orig stack spills (stk4/stk8) vs remaining unmatched Cand GPR (per-cl budget = 4, total = 24)
        _a32_stk_b = 24
        for cl, cv, mc in unm_c2:
            if _a32_stk_b <= 0:
                break
            if mc is None or cl in matched_c2:
                continue
            per_cl_s = 4
            for ol, ov, mo in o_stk_sym:
                if per_cl_s <= 0 or _a32_stk_b <= 0 or mo is None:
                    continue
                if ov.size() == 64 and (mc & 0xFFFFFFFFFFFFFFFF) == (mo & 0xFFFFFFFFFFFFFFFF):
                    per_cl_s -= 1
                    _a32_stk_b -= 1
                    if is_unsat(pre_in + [pc_both, cv != ov], t_ms=60, array_fallback=False):
                        seen_eq.add((ol, cl, 64))
                        rel["eq_pairs"].append((ol, cl, 64))
                        paired_64.add((ol, cl))
                        matched_c2.add(cl)
                        break
                d32 = (mc - mo) & 0xFFFFFFFF
                if d32 == 0:
                    per_cl_s -= 1
                    _a32_stk_b -= 1
                    if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv) != z3.Extract(31, 0, ov)], t_ms=60, array_fallback=False):
                        rel["lo32_pairs"].append((ol, cl))
                        paired_lo32.add((ol, cl))
                        matched_c2.add(cl)
                        break
                elif d32 <= 0x1000000 or d32 >= 0xFF000000:
                    per_cl_s -= 1
                    _a32_stk_b -= 1
                    if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv) != z3.Extract(31, 0, ov) + bv(d32, 32)], t_ms=60, array_fallback=False):
                        rel["aff32_pairs"].append((ol, cl, d32))
                        matched_c2.add(cl)
                        break

        # Pass 4: Candidate-side 32-bit affine ties (build matched_c_gprs AFTER passes 1..3, continue NOT break!)
        _ca32_b = 24
        matched_c_gprs = [(("c", "gpr", rn), _read_loc(sc, ("c", "gpr", rn))) for rn in ALL_GPRS if rn != "rsp" and ("c", "gpr", rn) in matched_c2]
        matched_c_gprs_m = [(l, v, _meval(v)) for l, v in matched_c_gprs if v is not None and not z3.is_bv_value(v)]
        for cl, cv, mc in unm_c2:
            if _ca32_b <= 0:
                break
            if mc is None or cl in matched_c2:
                continue
            ca_cands: list[tuple[int, tuple[Any, ...], Any, int]] = []
            for cl_b, cbv, mcb in matched_c_gprs_m:
                if mcb is None:
                    continue
                d32 = (mc - mcb) & 0xFFFFFFFF
                d_abs = d32 if d32 < 0x80000000 else 0x100000000 - d32
                if d32 != 0 and (d32 <= 0x1000000 or d32 >= 0xFF000000):
                    ca_cands.append((d_abs, cl_b, cbv, d32))
            ca_cands.sort(key=lambda t: t[0])
            per_cl_ca = 4
            for _dabs, cl_b, cbv, d32 in ca_cands:
                if per_cl_ca <= 0 or _ca32_b <= 0:
                    break
                per_cl_ca -= 1
                _ca32_b -= 1
                if is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv) != z3.Extract(31, 0, cbv) + bv(d32, 32)], t_ms=60, array_fallback=False):
                    rel["c_aff32_pairs"].append((cl_b, cl, d32))
                    matched_c2.add(cl)
                    break

        # Pass 5: Scaled linear relations at loop cutpoints: BOTH 1-op (ol_b=None: k*o_idx + d64) and 2-op (o_base + k*o_idx + d64)
        if o_ip in o_loops:
            _lin_b = 32
            o_gpr64 = [(ol, ov, mo) for ol, ov, mo in o_gprs_sym if ov.size() == 64 and mo is not None]
            all_o64 = [(ol, ov, mo) for ol, ov, mo in all_o_sym if ov.size() == 64 and mo is not None]
            for cl, cv, mc in unm_c2:
                if _lin_b <= 0:
                    break
                if mc is None or cl in matched_c2 or cv.size() != 64:
                    continue
                lin_cands: list[tuple[tuple[int, int, int], tuple[Any, ...] | None, Any | None, tuple[Any, ...], Any, int, bool, int]] = []
                # 1-op linear (c = k * o_idx + d64, including global table ptrs 0x140..0x158)
                for ol_i, oi_v, mo_i in o_gpr64:
                    for is_z32 in (False, True):
                        m_idx = (mo_i & 0xFFFFFFFF) if is_z32 else mo_i
                        for k_lin in (1, 2, 4, 8, 12, 16, 24, 32, -1, -2, -4, -8):
                            if (not is_z32) and k_lin == 1:
                                continue
                            d64 = (mc - k_lin * m_idx) & 0xFFFFFFFFFFFFFFFF
                            d_s = d64 if d64 < (1 << 63) else d64 - (1 << 64)
                            if abs(d_s) <= 0x4000 or (is_pe_va(d64)):
                                prio = (0, 0 if d64 == 0 else (1 if abs(d_s) <= 0x4000 else 2), abs(d_s) if abs(d_s) <= 0x4000 else 0)
                                lin_cands.append((prio, None, None, ol_i, oi_v, k_lin, is_z32, d64))
                # 2-op linear (c = o_base + k * o_idx + d64)
                for ol_b, ob_v, mo_b in o_gpr64:
                    for ol_i, oi_v, mo_i in all_o64:
                        if ol_i == ol_b:
                            continue
                        for is_z32 in (False, True):
                            m_idx = (mo_i & 0xFFFFFFFF) if is_z32 else mo_i
                            for k_lin in (1, 2, 4, 8, 12, 16, 24, 32, -1, -2, -4, -8):
                                d64 = (mc - (mo_b + k_lin * m_idx)) & 0xFFFFFFFFFFFFFFFF
                                d_s = d64 if d64 < (1 << 63) else d64 - (1 << 64)
                                if abs(d_s) > 0x4000 or (not is_z32 and k_lin == 1 and d64 == 0):
                                    continue
                                prio = (1, 0 if d64 == 0 else 1, abs(d_s))
                                lin_cands.append((prio, ol_b, ob_v, ol_i, oi_v, k_lin, is_z32, d64))
                lin_cands.sort(key=lambda t: t[0])
                per_cl_lin = 8
                for _, ol_b, ob_v, ol_i, oi_v, k_lin, is_z32, d64 in lin_cands:
                    if per_cl_lin <= 0 or _lin_b <= 0:
                        break
                    per_cl_lin -= 1
                    _lin_b -= 1
                    idx_e = z3.ZeroExt(32, z3.Extract(31, 0, oi_v)) if is_z32 else oi_v
                    base_e = _ZERO_BV64 if ol_b is None else ob_v
                    rhs = base_e + bv(k_lin, 64) * idx_e + bv(d64, 64)
                    if is_unsat(pre_in + [pc_both, cv != rhs], t_ms=70, array_fallback=False):
                        rel["lin_pairs"].append((ol_b, ol_i, cl, k_lin, is_z32, d64))
                        matched_c2.add(cl)
                        break
        _cur_va = o_ip
        for _step_m in range(4):
            _mi = o_insns.get(_cur_va)
            if _mi is None:
                break
            if _mi.mnemonic == "test" and len(_mi.operands) == 2 and _mi.operands[0].type == X86_OP_REG and _mi.operands[1].type == X86_OP_IMM:
                _rn_m = _mi.reg_name(_mi.operands[0].reg)
                _rc_m = GPR_TABLE.get(_rn_m, ("",))[0]
                _bw_m = _mi.operands[0].size * 8
                _imm_m = int(_mi.operands[1].imm) & ((1 << _bw_m) - 1)
                if _rc_m and _rc_m != "rsp" and _bw_m in (8, 16, 32, 64) and _imm_m != 0:
                    _ov_m = _read_loc(so, ("o", "gpr", _rc_m))
                    if _ov_m is not None:
                        _ov_s = z3.Extract(_bw_m - 1, 0, _ov_m) if _bw_m < 64 else _ov_m
                        if is_unsat(pre_in + [pc_both, (_ov_s & bv(_imm_m, _bw_m)) == bv(0, _bw_m)], t_ms=80, array_fallback=False):
                            rel["mask_preds"].append((("o", "gpr", _rc_m), _bw_m, _imm_m, True))
                        elif is_unsat(pre_in + [pc_both, (_ov_s & bv(_imm_m, _bw_m)) != bv(0, _bw_m)], t_ms=80, array_fallback=False):
                            rel["mask_preds"].append((("o", "gpr", _rc_m), _bw_m, _imm_m, False))
                break
            if _mi.mnemonic.startswith(("j", "call", "ret")):
                break
            _cur_va += _mi.size
        if o_ip in o_loops and o_loop_test_masks:
            _seen_mp = set(rel["mask_preds"])
            _mp_b = 12
            for _bw_m, _imm_m in o_loop_test_masks:
                if _mp_b <= 0:
                    break
                for ol_m, ov_m, mo_m in all_o_sym:
                    if _mp_b <= 0 or ol_m[1] != "gpr":
                        continue
                    _ov_s = z3.Extract(_bw_m - 1, 0, ov_m) if _bw_m < 64 else ov_m
                    if mo_m is not None:
                        _bit_nz = (mo_m & _imm_m) != 0
                        _mp_b -= 1
                        if _bit_nz and (_ol_k := (ol_m, _bw_m, _imm_m, True)) not in _seen_mp:
                            if is_unsat(pre_in + [pc_both, (_ov_s & bv(_imm_m, _bw_m)) == bv(0, _bw_m)], t_ms=50, array_fallback=False):
                                rel["mask_preds"].append(_ol_k)
                                _seen_mp.add(_ol_k)
                        elif (not _bit_nz) and (_ol_k := (ol_m, _bw_m, _imm_m, False)) not in _seen_mp:
                            if is_unsat(pre_in + [pc_both, (_ov_s & bv(_imm_m, _bw_m)) != bv(0, _bw_m)], t_ms=50, array_fallback=False):
                                rel["mask_preds"].append(_ol_k)
                                _seen_mp.add(_ol_k)
        # Fix #29: Preserve single-byte written stack slots (stk1) and track unmatched written bytes across cuts
        cov_o: set[int] = set()
        cov_c: set[int] = set()

        def _mark_cov(loc_t: tuple[Any, ...], lo32_only: bool = False) -> None:
            sd, kd, ky = loc_t
            if not kd.startswith("stk"):
                return
            nb_c = 4 if lo32_only else int(kd[3:])
            tgt_s = cov_o if sd == "o" else cov_c
            for kk in range(nb_c):
                tgt_s.add(ky + kk)

        for loc_t, _, _ in rel["consts"]:
            _mark_cov(loc_t)
        for loc_t, _ in rel["init_cs"]:
            _mark_cov(loc_t)
        for ol_t, cl_t, _ in rel["eq_pairs"]:
            _mark_cov(ol_t)
            _mark_cov(cl_t)
        for ol_t, cl_t, _ in rel["aff_pairs"]:
            _mark_cov(ol_t)
            _mark_cov(cl_t)
        for ol_t, cl_t in rel["lo32_pairs"]:
            _mark_cov(ol_t, True)
            _mark_cov(cl_t, True)
        o_wr = {a for a in so.stk_writes if a < RSP0} - rel["o_cs_stk"]
        c_wr = {a for a in sc.stk_writes if a < RSP0} - rel["c_cs_stk"]
        by_ast1: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for ao in sorted(o_wr - cov_o):
            if ao in so.stk:
                v1 = z3.simplify(so.stk[ao])
                _keep_asts.append(v1)
                if z3.is_bv_value(v1):
                    rel["consts"].append((("o", "stk1", ao), 8, v1.as_long()))
                    cov_o.add(ao)
                else:
                    by_ast1[v1.get_id()].append(("o", "stk1", ao))
        for ac in sorted(c_wr - cov_c):
            if ac in sc.stk:
                v1 = z3.simplify(sc.stk[ac])
                _keep_asts.append(v1)
                if z3.is_bv_value(v1):
                    rel["consts"].append((("c", "stk1", ac), 8, v1.as_long()))
                    cov_c.add(ac)
                else:
                    by_ast1[v1.get_id()].append(("c", "stk1", ac))
        for grp1 in by_ast1.values():
            ols1 = [l for l in grp1 if l[0] == "o"]
            cls1 = [l for l in grp1 if l[0] == "c"]
            for ol1 in ols1:
                for cl1 in cls1:
                    if (ol1, cl1, 8) not in seen_eq:
                        seen_eq.add((ol1, cl1, 8))
                        rel["eq_pairs"].append((ol1, cl1, 8))
                        cov_o.add(ol1[2])
                        cov_c.add(cl1[2])
        if (o_wr - cov_o) or (c_wr - cov_c):
            e_deltas: set[int] = {rsp_c - rsp_o}
            for ol_t, cl_t, _ in rel["eq_pairs"]:
                if ol_t[1].startswith("stk") and cl_t[1].startswith("stk"):
                    e_deltas.add(cl_t[2] - ol_t[2])
            for _, _, d_af in rel["aff_pairs"]:
                d_s = d_af if d_af < (1 << 63) else d_af - (1 << 64)
                if -0x40000 < d_s < 0x40000:
                    e_deltas.add(-d_s)
            for nb_e, kd_e in ((8, "stk8"), (4, "stk4"), (1, "stk1")):
                if time.time() > deadline:
                    break
                cand_pairs: set[tuple[int, int]] = set()
                for ao in sorted(o_wr - cov_o):
                    a0 = ao & ~(nb_e - 1)
                    if all((a0 + k) in so.stk for k in range(nb_e)):
                        for d_e in e_deltas:
                            c0 = a0 + d_e
                            if all((c0 + k) in sc.stk for k in range(nb_e)):
                                cand_pairs.add((a0, c0))
                for ac in sorted(c_wr - cov_c):
                    c0 = ac & ~(nb_e - 1)
                    if all((c0 + k) in sc.stk for k in range(nb_e)):
                        for d_e in e_deltas:
                            a0 = c0 - d_e
                            if all((a0 + k) in so.stk for k in range(nb_e)):
                                cand_pairs.add((a0, c0))
                for a0, c0 in sorted(cand_pairs):
                    if time.time() > deadline:
                        break
                    if all((a0 + k) in cov_o for k in range(nb_e)) and all((c0 + k) in cov_c for k in range(nb_e)):
                        continue
                    vo_e = z3.simplify(so.read_stk(a0, nb_e))
                    vc_e = z3.simplify(sc.read_stk(c0, nb_e))
                    if vo_e.eq(vc_e) or is_unsat(pre_in + [pc_both, vo_e != vc_e], t_ms=100, array_fallback=False):
                        ol_e = ("o", kd_e, a0)
                        cl_e = ("c", kd_e, c0)
                        if (ol_e, cl_e, nb_e * 8) not in seen_eq:
                            seen_eq.add((ol_e, cl_e, nb_e * 8))
                            rel["eq_pairs"].append((ol_e, cl_e, nb_e * 8))
                        for k in range(nb_e):
                            cov_o.add(a0 + k)
                            cov_c.add(c0 + k)
        rel["o_stk_dirty"] = o_wr - cov_o
        rel["c_stk_dirty"] = c_wr - cov_c
        c_ep_by_tag = {t: (lo, hi, pr) for lo, hi, t, pr in sc.esc_epochs}
        for o_lo, o_hi, o_tag, o_pr in so.esc_epochs:
            if o_tag in c_ep_by_tag:
                c_lo, c_hi, c_pr = c_ep_by_tag[o_tag]
                if (o_hi - o_lo) == (c_hi - c_lo):
                    rel["esc_pairs"].append((o_lo, o_hi, c_lo, c_hi, o_pr | c_pr))
        return rel

    def instantiate_cut(o_ip: int, c_ip: int, rel: dict[str, Any], tag: str) -> tuple[tuple[SymState, SymState], list[Any]]:
        if (o_ip, c_ip) == (o_base, c_base):
            return (
                SymState(init_gprs, init_ymms, init_gs, init_mem),
                SymState(init_gprs, init_ymms, init_gs, init_mem),
            ), []
        loc_val: dict[tuple[Any, ...], Any] = {}
        pre: list[Any] = []
        z32_set = set(rel["z32"])
        z16_set = set(rel.get("z16", []))
        for loc, bits, val in rel["consts"]:
            loc_val[loc] = bv(val, bits)
        for loc, (ck, cv) in rel["init_cs"]:
            if ck == "gpr":
                loc_val[loc] = init_gprs[cv]
            elif ck == "teb_tls":
                loc_val[loc] = z3.BitVec("in_teb_tls_ptr", 64)
            elif ck == "xmm":
                loc_val[loc] = z3.Extract(127, 0, init_ymms[f"ymm{cv}"])
            elif ck == "sarg8":
                loc_val[loc] = z3.simplify(z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(7, -1, -1)]))
            elif ck == "sarg4":
                loc_val[loc] = z3.simplify(z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(3, -1, -1)]))
            elif ck == "sarg4z":
                loc_val[loc] = z3.simplify(z3.ZeroExt(32, z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(3, -1, -1)])))
            elif ck == "sarg4x":
                loc_val[loc] = z3.simplify(z3.ZeroExt(96, z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(3, -1, -1)])))
            elif ck == "sarg8x":
                loc_val[loc] = z3.simplify(z3.ZeroExt(64, z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(7, -1, -1)])))
            elif ck == "sarg1z":
                loc_val[loc] = z3.simplify(z3.ZeroExt(56, z3.BitVec(f"in_sarg_{cv:x}", 8)))
            elif ck == "sarg2z":
                loc_val[loc] = z3.simplify(z3.ZeroExt(48, z3.Concat(z3.BitVec(f"in_sarg_{cv + 1:x}", 8), z3.BitVec(f"in_sarg_{cv:x}", 8))))
        for ol, cl, bits in rel["eq_pairs"]:
            if ol in loc_val and cl not in loc_val and loc_val[ol].size() == bits:
                loc_val[cl] = loc_val[ol]
            elif cl in loc_val and ol not in loc_val and loc_val[cl].size() == bits:
                loc_val[ol] = loc_val[cl]
            elif ol not in loc_val and cl not in loc_val:
                sv = (
                    z3.ZeroExt(48, z3.BitVec(f"sh16_{tag}_{len(loc_val)}", 16))
                    if (bits == 64 and (ol in z16_set or cl in z16_set))
                    else z3.ZeroExt(32, z3.BitVec(f"sh32_{tag}_{len(loc_val)}", 32))
                    if (bits == 64 and (ol in z32_set or cl in z32_set))
                    else z3.BitVec(f"sh{bits}_{tag}_{len(loc_val)}", bits)
                )
                loc_val[ol] = sv
                loc_val[cl] = sv
        for ol, cl, d in rel["aff_pairs"]:
            if cl in loc_val and ol not in loc_val and loc_val[cl].size() == 64:
                loc_val[ol] = z3.simplify(loc_val[cl] + bv(d, 64))
            elif ol in loc_val and cl not in loc_val and loc_val[ol].size() == 64:
                loc_val[cl] = z3.simplify(loc_val[ol] - bv(d, 64))
            elif ol not in loc_val and cl not in loc_val:
                sv = z3.BitVec(f"af64_{tag}_{len(loc_val)}", 64)
                loc_val[cl] = sv
                loc_val[ol] = z3.simplify(sv + bv(d, 64))
        for ol_b, ol_i, cl, k_lin, is_z32, d64 in rel.get("lin_pairs", []):
            if cl not in loc_val and (ol_b is None or (ol_b in loc_val and loc_val[ol_b].size() == 64)) and ol_i in loc_val and loc_val[ol_i].size() >= 32:
                vi = loc_val[ol_i]
                idx_e = z3.ZeroExt(32, z3.Extract(31, 0, vi)) if is_z32 else vi
                if idx_e.size() == 64:
                    base_e = _ZERO_BV64 if ol_b is None else loc_val[ol_b]
                    loc_val[cl] = z3.simplify(base_e + bv(k_lin, 64) * idx_e + bv(d64, 64))
        lo_only_locs: set[tuple[Any, ...]] = set()
        def _mk_lo32(loc_k: tuple[Any, ...], lo_v: Any, pfx: str) -> Any:
            knd = loc_k[1]
            if knd == "stk4":
                return lo_v
            if knd in ("gpr", "stk8"):
                return z3.ZeroExt(32, lo_v) if (loc_k in z32_set or loc_k in z16_set) else z3.Concat(z3.BitVec(f"{pfx}hi_{tag}_{len(loc_val)}", 32), lo_v)
            if knd in ("xmm", "stk16"):
                return z3.Concat(z3.BitVec(f"{pfx}xhi_{tag}_{len(loc_val)}", 96), lo_v)
            return None
        for ol, cl in rel["lo32_pairs"]:
            if ol not in loc_val and cl not in loc_val:
                lo = z3.BitVec(f"lo32_{tag}_{len(loc_val)}", 32)
                ov_m, cv_m = _mk_lo32(ol, lo, "o"), _mk_lo32(cl, lo, "c")
                if ov_m is not None and cv_m is not None:
                    loc_val[ol] = ov_m
                    loc_val[cl] = cv_m
                    if ol[1].startswith("stk"):
                        lo_only_locs.add(ol)
                    if cl[1].startswith("stk"):
                        lo_only_locs.add(cl)
            elif ol in loc_val and cl not in loc_val and cl[1] == "stk4" and loc_val[ol].size() >= 32:
                loc_val[cl] = z3.Extract(31, 0, loc_val[ol])
                lo_only_locs.add(cl)
            elif cl in loc_val and ol not in loc_val and ol[1] == "stk4" and loc_val[cl].size() >= 32:
                loc_val[ol] = z3.Extract(31, 0, loc_val[cl])
                lo_only_locs.add(ol)
        for loc, nb_c, val in rel.get("sub_consts", []):
            if loc not in loc_val:
                if loc in z32_set and nb_c < 32:
                    loc_val[loc] = z3.ZeroExt(32, z3.Concat(z3.BitVec(f"shi_{tag}_{len(loc_val)}", 32 - nb_c), bv(val, nb_c)))
                else:
                    loc_val[loc] = z3.Concat(z3.BitVec(f"shi_{tag}_{len(loc_val)}", 64 - nb_c), bv(val, nb_c))
            elif loc_val[loc].size() == 64:
                pre.append(z3.Extract(nb_c - 1, 0, loc_val[loc]) == bv(val, nb_c))
        og: dict[str, Any] = {}
        cg: dict[str, Any] = {}
        for r in ALL_GPRS:
            if r == "rsp":
                og[r] = bv(rel["rsp_o"], 64)
                cg[r] = bv(rel["rsp_c"], 64)
                continue
            ol = ("o", "gpr", r)
            cl = ("c", "gpr", r)
            og[r] = loc_val[ol] if (ol in loc_val and loc_val[ol].size() == 64) else (z3.ZeroExt(48, z3.BitVec(f"o16_{tag}_{r}", 16)) if ol in z16_set else (z3.ZeroExt(32, z3.BitVec(f"o32_{tag}_{r}", 32)) if ol in z32_set else z3.BitVec(f"o_{tag}_{r}", 64)))
            cg[r] = loc_val[cl] if (cl in loc_val and loc_val[cl].size() == 64) else (z3.ZeroExt(48, z3.BitVec(f"c16_{tag}_{r}", 16)) if cl in z16_set else (z3.ZeroExt(32, z3.BitVec(f"c32_{tag}_{r}", 32)) if cl in z32_set else z3.BitVec(f"c_{tag}_{r}", 64)))
        oy: dict[str, Any] = {}
        cy: dict[str, Any] = {}
        for i in range(16):
            ol = ("o", "xmm", i)
            cl = ("c", "xmm", i)
            oy[f"ymm{i}"] = z3.ZeroExt(128, loc_val[ol]) if (ol in loc_val and loc_val[ol].size() == 128) else z3.BitVec(f"oy_{tag}_{i}", 256)
            cy[f"ymm{i}"] = z3.ZeroExt(128, loc_val[cl]) if (cl in loc_val and loc_val[cl].size() == 128) else z3.BitVec(f"cy_{tag}_{i}", 256)
        mem_f = z3.Const(f"mem_{tag}", MemSort)
        so = SymState(og, oy, init_gs, mem_f)
        sc = SymState(cg, cy, init_gs, mem_f)
        init_cs_locs = {loc for loc, _ in rel["init_cs"]}
        const_locs = {loc for loc, _, _ in rel["consts"]}
        for pass_tier in (0, 1, 2, 3):
            for kind_pass, nb_p in (("stk16", 16), ("stk8", 8), ("stk4", 4), ("stk1", 1)):
                for loc, val in loc_val.items():
                    tier = 0 if loc in init_cs_locs else (3 if loc in lo_only_locs else (2 if loc in const_locs else 1))
                    if tier != pass_tier:
                        continue
                    side, kind, key = loc
                    if kind != kind_pass or val.size() != nb_p * 8:
                        continue
                    st_s = so if side == "o" else sc
                    if not any((key + k) in st_s.stk for k in range(nb_p)):
                        st_s.write_stk(key, val, nb_p, record_write=True)
                    if loc in init_cs_locs:
                        for k in range(nb_p):
                            st_s.cs_stk_slots.add(key + k)
        for a_o in sorted(rel.get("o_stk_dirty", ())):
            if a_o not in so.stk:
                so.stk[a_o] = z3.BitVec(f"ostk_{tag}_{a_o:x}", 8)
                so.stk_writes.add(a_o)
        for a_c in sorted(rel.get("c_stk_dirty", ())):
            if a_c not in sc.stk:
                sc.stk[a_c] = z3.BitVec(f"cstk_{tag}_{a_c:x}", 8)
                sc.stk_writes.add(a_c)
        so.cs_stk_slots |= set(rel.get("o_cs_stk", ()))
        sc.cs_stk_slots |= set(rel.get("c_cs_stk", ()))
        for eidx, (o_lo, o_hi, c_lo, c_hi, prot_offs) in enumerate(rel.get("esc_pairs", [])):
            etag = f"cutesc_{tag}_{eidx}"
            so.esc_epochs.append((o_lo, o_hi, etag, prot_offs))
            sc.esc_epochs.append((c_lo, c_hi, etag, prot_offs))
        for ol, cl, _ in rel["eq_pairs"]:
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() == vc.size() and not vo.eq(vc):
                pre.append(vo == vc)
        for ol, cl, d in rel["aff_pairs"]:
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() == 64 and vc.size() == 64 and not vo.eq(z3.simplify(vc + bv(d, 64))):
                pre.append(vo == vc + bv(d, 64))
        for ol, cl in rel["lo32_pairs"]:
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() >= 32 and vc.size() >= 32:
                if not z3.simplify(z3.Extract(31, 0, vo)).eq(z3.simplify(z3.Extract(31, 0, vc))):
                    pre.append(z3.Extract(31, 0, vo) == z3.Extract(31, 0, vc))
        for ol, cl in rel.get("lo8_pairs", []):
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() >= 8 and vc.size() >= 8:
                if not z3.simplify(z3.Extract(7, 0, vo)).eq(z3.simplify(z3.Extract(7, 0, vc))):
                    pre.append(z3.Extract(7, 0, vo) == z3.Extract(7, 0, vc))
        for loc_z16 in rel.get("z16", []):
            v_z16 = _read_loc(so if loc_z16[0] == "o" else sc, loc_z16)
            if v_z16 is not None and v_z16.size() == 64:
                hi48 = z3.simplify(z3.Extract(63, 16, v_z16))
                if not (z3.is_bv_value(hi48) and hi48.as_long() == 0):
                    pre.append(hi48 == bv(0, 48))
        for loc, bits in rel.get("nonzero", []):
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() >= bits:
                pre.append((z3.Extract(bits - 1, 0, v) if v.size() > bits else v) != bv(0, bits))
        for loc, bits, mask_i, want_nz in rel.get("mask_preds", []):
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() >= bits:
                vv = z3.Extract(bits - 1, 0, v) if v.size() > bits else v
                pre.append(((vv & bv(mask_i, bits)) != bv(0, bits)) if want_nz else ((vv & bv(mask_i, bits)) == bv(0, bits)))
        for ol, cl, d32 in rel.get("aff32_pairs", []):
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() >= 32 and vc.size() >= 32:
                pre.append(z3.Extract(31, 0, vc) == z3.Extract(31, 0, vo) + bv(d32, 32))
        for ol_b, ol_i, cl, k_lin, is_z32, d64 in rel.get("lin_pairs", []):
            vb = _ZERO_BV64 if ol_b is None else _read_loc(so, ol_b)
            vi = _read_loc(so, ol_i)
            vc = _read_loc(sc, cl)
            if vb is not None and vi is not None and vc is not None and vb.size() == 64 and vi.size() >= 32 and vc.size() == 64:
                idx_e = z3.ZeroExt(32, z3.Extract(31, 0, vi)) if is_z32 else vi
                if idx_e.size() == 64:
                    rhs = z3.simplify(vb + bv(k_lin, 64) * idx_e + bv(d64, 64))
                    if not vc.eq(rhs):
                        pre.append(vc == rhs)
        for cl_b, cl, d32 in rel.get("c_aff32_pairs", []):
            vb = _read_loc(sc, cl_b)
            vc = _read_loc(sc, cl)
            if vb is not None and vc is not None and vb.size() >= 32 and vc.size() >= 32:
                rhs32 = z3.simplify(z3.Extract(31, 0, vb) + bv(d32, 32))
                lhs32 = z3.simplify(z3.Extract(31, 0, vc))
                if not lhs32.eq(rhs32):
                    pre.append(lhs32 == rhs32)
        for ptr_loc, nb, val_loc, vbits in rel["mem_eq"]:
            pe_v = _read_loc(so if ptr_loc[0] == "o" else sc, ptr_loc)
            vv = _read_loc(so if val_loc[0] == "o" else sc, val_loc)
            if pe_v is not None and vv is not None and pe_v.size() == 64 and vv.size() >= vbits:
                mread = _MEM_LD[nb](mem_f, pe_v)
                if mread.size() == vbits:
                    pre.append(mread == (z3.Extract(vbits - 1, 0, vv) if vv.size() > vbits else vv))
        so.clobbered_regs = set(rel.get("o_clob", ()))
        so.written_xmms = set()
        so.last_arg_kind = {}
        so.xmm0_unread = False
        return (so, sc), pre

    def check_or_weaken_rel(target_key: tuple[int, int], pc_both: Any, pre_in: list[Any], so: SymState, sc: SymState) -> tuple[bool, str]:
        rel = cut_rel[target_key]
        _o_rsp_w = z3.simplify(so.rreg("rsp"))
        _c_rsp_w = z3.simplify(sc.rreg("rsp"))
        if not (z3.is_bv_value(_o_rsp_w) and z3.is_bv_value(_c_rsp_w)):
            return False, "rsp_mismatch"
        if _o_rsp_w.as_long() != rel["rsp_o"] or _c_rsp_w.as_long() != rel["rsp_c"]:
            return False, "rsp_mismatch"
        if not check_mem_eq(pre_in, pc_both, so, sc):
            return False, "mem_mismatch_at_cut"
        changed = False
        prev_clob = rel.get("o_clob", set())
        new_clob = prev_clob & so.clobbered_regs
        if new_clob != prev_clob:
            rel["o_clob"] = new_clob
            changed = True
        prev_ocs = rel.get("o_cs_stk", set())
        new_ocs = prev_ocs & get_cs_prot(so)
        if new_ocs != prev_ocs:
            rel["o_cs_stk"] = new_ocs
            changed = True
        prev_ccs = rel.get("c_cs_stk", set())
        new_ccs = prev_ccs & get_cs_prot(sc)
        if new_ccs != prev_ccs:
            rel["c_cs_stk"] = new_ccs
            changed = True
        prev_ep = rel.get("esc_pairs", [])
        if prev_ep:
            c_by_tag_w: dict[str, tuple[int, int, frozenset[int]]] = {t: (lo, hi, pr) for lo, hi, t, pr in sc.esc_epochs}
            new_ep = []
            for o_lo, o_hi, c_lo, c_hi, pr0 in prev_ep:
                matched_ep = None
                for eo_lo, eo_hi, eo_t, eo_pr in so.esc_epochs:
                    if eo_t in c_by_tag_w:
                        ec_lo, ec_hi, ec_pr = c_by_tag_w[eo_t]
                        if eo_lo <= o_lo and o_hi <= eo_hi and ec_lo <= c_lo and c_hi <= ec_hi and (ec_lo - eo_lo) == (c_lo - o_lo):
                            pr1 = pr0 | eo_pr | ec_pr
                            if pr1 != pr0:
                                changed = True
                            matched_ep = (o_lo, o_hi, c_lo, c_hi, pr1)
                            break
                if matched_ep is not None:
                    new_ep.append(matched_ep)
                else:
                    changed = True
            rel["esc_pairs"] = new_ep
        dropped_c_locs: set[tuple[Any, ...]] = set()
        new_eq = []
        demoted_lo32: list[tuple[Any, Any]] = []
        demoted_lo8: list[tuple[Any, Any]] = []
        for ol, cl, bits in rel["eq_pairs"]:
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() == vc.size() and (vo.eq(vc) or is_unsat(pre_in + [pc_both, vo != vc], t_ms=350)):
                new_eq.append((ol, cl, bits))
            else:
                changed = True
                if vo is not None and vc is not None and bits == 64 and vo.size() == 64 and vc.size() == 64:
                    if z3.simplify(z3.Extract(31, 0, vo)).eq(z3.simplify(z3.Extract(31, 0, vc))) or is_unsat(pre_in + [pc_both, z3.Extract(31, 0, vo) != z3.Extract(31, 0, vc)], t_ms=250):
                        demoted_lo32.append((ol, cl))
                    elif z3.simplify(z3.Extract(7, 0, vo)).eq(z3.simplify(z3.Extract(7, 0, vc))) or is_unsat(pre_in + [pc_both, z3.Extract(7, 0, vo) != z3.Extract(7, 0, vc)], t_ms=250):
                        demoted_lo8.append((ol, cl))
        for _ol_e, _cl_e, _b_e in rel["eq_pairs"]:
            if (_ol_e, _cl_e, _b_e) not in new_eq and (_ol_e, _cl_e) not in demoted_lo32:
                dropped_c_locs.add(_cl_e)
        rel["eq_pairs"] = new_eq
        new_aff = []
        for ol, cl, d in rel["aff_pairs"]:
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() == 64 and vc.size() == 64 and (vo.eq(z3.simplify(vc + bv(d, 64))) or is_unsat(pre_in + [pc_both, vo != vc + bv(d, 64)], t_ms=350)):
                new_aff.append((ol, cl, d))
            else:
                dropped_c_locs.add(cl)
                changed = True
        rel["aff_pairs"] = new_aff
        new_lo = []
        for ol, cl in rel["lo32_pairs"]:
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() >= 32 and vc.size() >= 32 and (z3.simplify(z3.Extract(31, 0, vo)).eq(z3.simplify(z3.Extract(31, 0, vc))) or is_unsat(pre_in + [pc_both, z3.Extract(31, 0, vo) != z3.Extract(31, 0, vc)], t_ms=350)):
                new_lo.append((ol, cl))
            else:
                dropped_c_locs.add(cl)
                changed = True
        for _dl in demoted_lo32:
            if _dl not in new_lo:
                new_lo.append(_dl)
        rel["lo32_pairs"] = new_lo
        new_lo8 = []
        for ol, cl in rel.get("lo8_pairs", []):
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() >= 8 and vc.size() >= 8 and (z3.simplify(z3.Extract(7, 0, vo)).eq(z3.simplify(z3.Extract(7, 0, vc))) or is_unsat(pre_in + [pc_both, z3.Extract(7, 0, vo) != z3.Extract(7, 0, vc)], t_ms=350)):
                new_lo8.append((ol, cl))
            else:
                changed = True
        for _dl8 in demoted_lo8:
            if _dl8 not in new_lo8:
                new_lo8.append(_dl8)
        rel["lo8_pairs"] = new_lo8
        new_c = []
        for loc, bits, val in rel["consts"]:
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() == bits and (v.eq(bv(val, bits)) or is_unsat(pre_in + [pc_both, v != bv(val, bits)], t_ms=250)):
                new_c.append((loc, bits, val))
            else:
                if loc[0] == "c":
                    dropped_c_locs.add(loc)
                changed = True
        rel["consts"] = new_c
        new_sc = []
        for loc, nb_c, val in rel.get("sub_consts", []):
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() == 64 and (z3.simplify(z3.Extract(nb_c - 1, 0, v)).eq(bv(val, nb_c)) or is_unsat(pre_in + [pc_both, z3.Extract(nb_c - 1, 0, v) != bv(val, nb_c)], t_ms=250)):
                new_sc.append((loc, nb_c, val))
            else:
                changed = True
        rel["sub_consts"] = new_sc
        new_ic = []
        for loc, (ck, cv) in rel["init_cs"]:
            if ck == "gpr":
                tgt_v = init_gprs[cv]
            elif ck == "teb_tls":
                tgt_v = z3.BitVec("in_teb_tls_ptr", 64)
            elif ck == "xmm":
                tgt_v = z3.Extract(127, 0, init_ymms[f"ymm{cv}"])
            elif ck == "sarg8":
                tgt_v = z3.simplify(z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(7, -1, -1)]))
            elif ck == "sarg4":
                tgt_v = z3.simplify(z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(3, -1, -1)]))
            elif ck == "sarg4z":
                tgt_v = z3.simplify(z3.ZeroExt(32, z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(3, -1, -1)])))
            elif ck == "sarg4x":
                tgt_v = z3.simplify(z3.ZeroExt(96, z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(3, -1, -1)])))
            elif ck == "sarg8x":
                tgt_v = z3.simplify(z3.ZeroExt(64, z3.Concat(*[z3.BitVec(f"in_sarg_{cv + k:x}", 8) for k in range(7, -1, -1)])))
            elif ck == "sarg1z":
                tgt_v = z3.simplify(z3.ZeroExt(56, z3.BitVec(f"in_sarg_{cv:x}", 8)))
            else:
                tgt_v = z3.simplify(z3.ZeroExt(48, z3.Concat(z3.BitVec(f"in_sarg_{cv + 1:x}", 8), z3.BitVec(f"in_sarg_{cv:x}", 8))))
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() == tgt_v.size() and (v.eq(tgt_v) or is_unsat(pre_in + [pc_both, v != tgt_v], t_ms=250)):
                new_ic.append((loc, (ck, cv)))
            else:
                changed = True
        rel["init_cs"] = new_ic
        new_z = []
        for loc in rel["z32"]:
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() == 64 and (z3.simplify(z3.Extract(63, 32, v)).eq(bv(0, 32)) or is_unsat(pre_in + [pc_both, z3.Extract(63, 32, v) != bv(0, 32)], t_ms=250)):
                new_z.append(loc)
            else:
                changed = True
        rel["z32"] = new_z
        new_z16 = []
        for loc in rel.get("z16", []):
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() == 64 and (z3.simplify(z3.Extract(63, 16, v)).eq(bv(0, 48)) or is_unsat(pre_in + [pc_both, z3.Extract(63, 16, v) != bv(0, 48)], t_ms=250)):
                new_z16.append(loc)
            else:
                changed = True
        rel["z16"] = new_z16
        new_mp = []
        for loc, bits, mask_i, want_nz in rel.get("mask_preds", []):
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() >= bits:
                vv = z3.Extract(bits - 1, 0, v) if v.size() > bits else v
                bad_c = ((vv & bv(mask_i, bits)) == bv(0, bits)) if want_nz else ((vv & bv(mask_i, bits)) != bv(0, bits))
                if is_unsat(pre_in + [pc_both, bad_c], t_ms=150, array_fallback=False):
                    new_mp.append((loc, bits, mask_i, want_nz))
                    continue
            changed = True
        rel["mask_preds"] = new_mp
        new_a32 = []
        for ol, cl, d32 in rel.get("aff32_pairs", []):
            vo = _read_loc(so, ol)
            vc = _read_loc(sc, cl)
            if vo is not None and vc is not None and vo.size() >= 32 and vc.size() >= 32 and is_unsat(pre_in + [pc_both, z3.Extract(31, 0, vc) != z3.Extract(31, 0, vo) + bv(d32, 32)], t_ms=200, array_fallback=False):
                new_a32.append((ol, cl, d32))
            else:
                changed = True
        _kept_a32 = {x[1] for x in new_a32}
        for _ol_a, _cl_a, _ in rel.get("aff32_pairs", []):
            if _cl_a not in _kept_a32:
                dropped_c_locs.add(_cl_a)
        rel["aff32_pairs"] = new_a32
        new_lin = []
        for ol_b, ol_i, cl, k_lin, is_z32, d64 in rel.get("lin_pairs", []):
            vb = _ZERO_BV64 if ol_b is None else _read_loc(so, ol_b)
            vi = _read_loc(so, ol_i)
            vc = _read_loc(sc, cl)
            if vb is not None and vi is not None and vc is not None and vb.size() == 64 and vi.size() >= 32 and vc.size() == 64:
                idx_e = z3.ZeroExt(32, z3.Extract(31, 0, vi)) if is_z32 else vi
                if idx_e.size() == 64:
                    rhs = z3.simplify(vb + bv(k_lin, 64) * idx_e + bv(d64, 64))
                    if vc.eq(rhs) or is_unsat(pre_in + [pc_both, vc != rhs], t_ms=250):
                        new_lin.append((ol_b, ol_i, cl, k_lin, is_z32, d64))
                        continue
            dropped_c_locs.add(cl)
            changed = True
        rel["lin_pairs"] = new_lin
        new_ca32 = []
        for cl_b, cl, d32 in rel.get("c_aff32_pairs", []):
            vb = _read_loc(sc, cl_b)
            vc = _read_loc(sc, cl)
            if vb is not None and vc is not None and vb.size() >= 32 and vc.size() >= 32 and is_unsat(pre_in + [pc_both, z3.Extract(31, 0, vc) != z3.Extract(31, 0, vb) + bv(d32, 32)], t_ms=200, array_fallback=False):
                new_ca32.append((cl_b, cl, d32))
            else:
                dropped_c_locs.add(cl)
                changed = True
        rel["c_aff32_pairs"] = new_ca32
        # S4 Houdini weakened relation discovery: find lin_pairs / aff_pairs / aff32_pairs / c_aff32_pairs valid on BOTH first entry and current state
        if dropped_c_locs and target_key in cut_first_entry:
            active_c = {cl for _, cl, _ in rel["eq_pairs"]} | {cl for _, cl, _ in rel["aff_pairs"]} | {cl for _, cl in rel["lo32_pairs"]} | {cl for _, cl, _ in rel["aff32_pairs"]} | {cl for _, _, cl, _, _, _ in rel["lin_pairs"]} | {cl for _, cl, _ in rel["c_aff32_pairs"]}
            need_c = [cl for cl in sorted(dropped_c_locs) if cl[1] == "gpr" and cl not in active_c]
            tried_set = tried_weak_rels.setdefault(target_key, set())
            if need_c and len(tried_set) < 96:
                pre_0, pc_0, so_0, sc_0 = cut_first_entry[target_key]
                sm0 = z3.SolverFor("QF_UFBV")
                sm0.set("timeout", 120)
                sm0.add(*pre_0, pc_0)
                mdl0 = sm0.model() if sm0.check() == z3.sat else None
                sm1 = z3.SolverFor("QF_UFBV")
                sm1.set("timeout", 120)
                sm1.add(*pre_in, pc_both)
                mdl1 = sm1.model() if sm1.check() == z3.sat else None
                if mdl0 is not None and mdl1 is not None:
                    def _m2(mdl: Any, expr: Any) -> int | None:
                        ev = mdl.eval(expr, model_completion=True)
                        return ev.as_long() if z3.is_bv_value(ev) else None
                    o_cands_w: list[tuple[tuple[Any, ...], Any, int, Any, int]] = []
                    for rn_w in ALL_GPRS:
                        if rn_w == "rsp":
                            continue
                        ol_w = ("o", "gpr", rn_w)
                        v0_w = _read_loc(so_0, ol_w)
                        v1_w = _read_loc(so, ol_w)
                        if v0_w is not None and v1_w is not None and v0_w.size() == 64 and v1_w.size() == 64:
                            m0_w, m1_w = _m2(mdl0, v0_w), _m2(mdl1, v1_w)
                            if m0_w is not None and m1_w is not None:
                                o_cands_w.append((ol_w, v0_w, m0_w, v1_w, m1_w))
                    stk_added_w = 0
                    for (sa_w, snb_w), _ in sorted(so_0.stk_words.items()):
                        if stk_added_w >= 12 or snb_w not in (4, 8):
                            break
                        ol_sw = ("o", f"stk{snb_w}", sa_w)
                        v0_sw = _read_loc(so_0, ol_sw)
                        v1_sw = _read_loc(so, ol_sw)
                        if v0_sw is not None and v1_sw is not None:
                            m0_sw, m1_sw = _m2(mdl0, v0_sw), _m2(mdl1, v1_sw)
                            if m0_sw is not None and m1_sw is not None:
                                o_cands_w.append((ol_sw, v0_sw, m0_sw, v1_sw, m1_sw))
                                stk_added_w += 1
                    c_matched_w: list[tuple[tuple[Any, ...], Any, int, Any, int]] = []
                    for cl_mw in sorted(active_c):
                        if cl_mw[1] == "gpr":
                            v0_m = _read_loc(sc_0, cl_mw)
                            v1_m = _read_loc(sc, cl_mw)
                            if v0_m is not None and v1_m is not None and v0_m.size() == 64 and v1_m.size() == 64:
                                m0_m, m1_m = _m2(mdl0, v0_m), _m2(mdl1, v1_m)
                                if m0_m is not None and m1_m is not None:
                                    c_matched_w.append((cl_mw, v0_m, m0_m, v1_m, m1_m))
                    wkn_z3_b = 32
                    for cl_w in need_c:
                        if wkn_z3_b <= 0 or len(tried_set) >= 96:
                            break
                        cv0 = _read_loc(sc_0, cl_w)
                        cv1 = _read_loc(sc, cl_w)
                        if cv0 is None or cv1 is None or cv0.size() != 64 or cv1.size() != 64:
                            continue
                        mc0, mc1 = _m2(mdl0, cv0), _m2(mdl1, cv1)
                        if mc0 is None or mc1 is None:
                            continue
                        found_w = False
                        # 1a) Try 1-op lin_pairs: c = k * o_idx + d64 (e.g. scaled idx or g_tbl + k*idx)
                        for ol_i, i0, mi0, i1, mi1 in o_cands_w:
                            if ol_i[1] != "gpr" or found_w or wkn_z3_b <= 0:
                                continue
                            for is_z32 in (False, True):
                                xi0 = (mi0 & 0xFFFFFFFF) if is_z32 else mi0
                                xi1 = (mi1 & 0xFFFFFFFF) if is_z32 else mi1
                                for k_lin in (1, 2, 4, 8, 12, 16, 24, 32, -1, -2, -4, -8):
                                    if (not is_z32) and k_lin == 1:
                                        continue
                                    d0 = (mc0 - k_lin * xi0) & 0xFFFFFFFFFFFFFFFF
                                    d1 = (mc1 - k_lin * xi1) & 0xFFFFFFFFFFFFFFFF
                                    if d0 != d1:
                                        continue
                                    d_s = d0 if d0 < (1 << 63) else d0 - (1 << 64)
                                    if abs(d_s) > 0x4000 and not (is_pe_va(d0)):
                                        continue
                                    tt = ("lin1", ol_i, cl_w, k_lin, is_z32, d0)
                                    if tt in tried_set:
                                        continue
                                    tried_set.add(tt)
                                    wkn_z3_b -= 1
                                    ie0 = z3.ZeroExt(32, z3.Extract(31, 0, i0)) if is_z32 else i0
                                    ie1 = z3.ZeroExt(32, z3.Extract(31, 0, i1)) if is_z32 else i1
                                    if is_unsat(pre_0 + [pc_0, cv0 != bv(k_lin, 64) * ie0 + bv(d0, 64)], t_ms=100, array_fallback=False) and is_unsat(pre_in + [pc_both, cv1 != bv(k_lin, 64) * ie1 + bv(d0, 64)], t_ms=100, array_fallback=False):
                                        rel["lin_pairs"].append((None, ol_i, cl_w, k_lin, is_z32, d0))
                                        changed = True
                                        found_w = True
                                        break
                                if found_w or wkn_z3_b <= 0:
                                    break
                        # 1b) Try 2-op lin_pairs: c = o_base + k * o_idx + d64
                        for ol_b, b0, mb0, b1, mb1 in o_cands_w:
                            if ol_b[1] != "gpr" or found_w or wkn_z3_b <= 0:
                                continue
                            for ol_i, i0, mi0, i1, mi1 in o_cands_w:
                                if ol_i == ol_b or found_w or wkn_z3_b <= 0:
                                    continue
                                for is_z32 in (False, True):
                                    if not is_z32 and i0.size() != 64:
                                        continue
                                    xi0 = (mi0 & 0xFFFFFFFF) if is_z32 else mi0
                                    xi1 = (mi1 & 0xFFFFFFFF) if is_z32 else mi1
                                    for k_lin in (1, 2, 4, 8, 12, 16, 24, 32, -1, -2, -4, -8):
                                        d0 = (mc0 - (mb0 + k_lin * xi0)) & 0xFFFFFFFFFFFFFFFF
                                        d1 = (mc1 - (mb1 + k_lin * xi1)) & 0xFFFFFFFFFFFFFFFF
                                        if d0 != d1:
                                            continue
                                        d_s = d0 if d0 < (1 << 63) else d0 - (1 << 64)
                                        if abs(d_s) > 0x4000:
                                            continue
                                        tt = ("lin", ol_b, ol_i, cl_w, k_lin, is_z32, d0)
                                        if tt in tried_set:
                                            continue
                                        tried_set.add(tt)
                                        wkn_z3_b -= 1
                                        ie0 = z3.ZeroExt(32, z3.Extract(31, 0, i0)) if is_z32 else i0
                                        ie1 = z3.ZeroExt(32, z3.Extract(31, 0, i1)) if is_z32 else i1
                                        if is_unsat(pre_0 + [pc_0, cv0 != b0 + bv(k_lin, 64) * ie0 + bv(d0, 64)], t_ms=100, array_fallback=False) and is_unsat(pre_in + [pc_both, cv1 != b1 + bv(k_lin, 64) * ie1 + bv(d0, 64)], t_ms=100, array_fallback=False):
                                            rel["lin_pairs"].append((ol_b, ol_i, cl_w, k_lin, is_z32, d0))
                                            changed = True
                                            found_w = True
                                            break
                                    if found_w or wkn_z3_b <= 0:
                                        break
                        # 1c) Try semantic 64-bit aff_pairs (vo == vc + d64) before 32-bit aff32
                        if not found_w and wkn_z3_b > 0:
                            for ol_w, v0_w, m0_w, v1_w, m1_w in o_cands_w:
                                if v0_w.size() != 64 or v1_w.size() != 64 or wkn_z3_b <= 0:
                                    continue
                                d64_0 = (m0_w - mc0) & 0xFFFFFFFFFFFFFFFF
                                d64_1 = (m1_w - mc1) & 0xFFFFFFFFFFFFFFFF
                                if d64_0 == 0 or d64_0 != d64_1:
                                    continue
                                d_s = d64_0 if d64_0 < (1 << 63) else d64_0 - (1 << 64)
                                if abs(d_s) > 0x10000000:
                                    continue
                                tt = ("a64", ol_w, cl_w, d64_0)
                                if tt in tried_set:
                                    continue
                                tried_set.add(tt)
                                wkn_z3_b -= 1
                                if is_unsat(pre_0 + [pc_0, v0_w != cv0 + bv(d64_0, 64)], t_ms=100, array_fallback=False) and is_unsat(pre_in + [pc_both, v1_w != cv1 + bv(d64_0, 64)], t_ms=100, array_fallback=False):
                                    rel["aff_pairs"].append((ol_w, cl_w, d64_0))
                                    changed = True
                                    found_w = True
                                    break
                        # 2) Try aff32_pairs (including 32-bit equality to stack spills)
                        if not found_w and wkn_z3_b > 0:
                            for ol_w, v0_w, m0_w, v1_w, m1_w in o_cands_w:
                                d32_0 = (mc0 - m0_w) & 0xFFFFFFFF
                                d32_1 = (mc1 - m1_w) & 0xFFFFFFFF
                                if d32_0 != d32_1 or not (d32_0 <= 0x1000000 or d32_0 >= 0xFF000000):
                                    continue
                                tt = ("a32", ol_w, cl_w, d32_0)
                                if tt in tried_set:
                                    continue
                                tried_set.add(tt)
                                wkn_z3_b -= 1
                                if is_unsat(pre_0 + [pc_0, z3.Extract(31, 0, cv0) != z3.Extract(31, 0, v0_w) + bv(d32_0, 32)], t_ms=100, array_fallback=False) and is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv1) != z3.Extract(31, 0, v1_w) + bv(d32_0, 32)], t_ms=100, array_fallback=False):
                                    if d32_0 == 0:
                                        rel["lo32_pairs"].append((ol_w, cl_w))
                                    else:
                                        rel["aff32_pairs"].append((ol_w, cl_w, d32_0))
                                    changed = True
                                    found_w = True
                                    break
                        # 3) Try c_aff32_pairs against matched c GPRs
                        if not found_w and wkn_z3_b > 0:
                            for cl_bw, bv0_w, mb0_w, bv1_w, mb1_w in c_matched_w:
                                d32_0 = (mc0 - mb0_w) & 0xFFFFFFFF
                                d32_1 = (mc1 - mb1_w) & 0xFFFFFFFF
                                if d32_0 == 0 or d32_0 != d32_1 or not (d32_0 <= 0x1000000 or d32_0 >= 0xFF000000):
                                    continue
                                tt = ("ca32", cl_bw, cl_w, d32_0)
                                if tt in tried_set:
                                    continue
                                tried_set.add(tt)
                                wkn_z3_b -= 1
                                if is_unsat(pre_0 + [pc_0, z3.Extract(31, 0, cv0) != z3.Extract(31, 0, bv0_w) + bv(d32_0, 32)], t_ms=100, array_fallback=False) and is_unsat(pre_in + [pc_both, z3.Extract(31, 0, cv1) != z3.Extract(31, 0, bv1_w) + bv(d32_0, 32)], t_ms=100, array_fallback=False):
                                    rel["c_aff32_pairs"].append((cl_bw, cl_w, d32_0))
                                    changed = True
                                    found_w = True
                                    break
        new_nz = []
        for loc, bits in rel.get("nonzero", []):
            v = _read_loc(so if loc[0] == "o" else sc, loc)
            if v is not None and v.size() >= bits:
                vv = z3.Extract(bits - 1, 0, v) if v.size() > bits else v
                if is_unsat(pre_in + [pc_both, vv == bv(0, bits)], t_ms=150, array_fallback=False):
                    new_nz.append((loc, bits))
                    continue
            changed = True
        rel["nonzero"] = new_nz
        new_meq = []
        for ptr_loc, nb, val_loc, vbits in rel["mem_eq"]:
            st_p = so if ptr_loc[0] == "o" else sc
            pe_v = _read_loc(st_p, ptr_loc)
            vv = _read_loc(so if val_loc[0] == "o" else sc, val_loc)
            if pe_v is not None and vv is not None and pe_v.size() == 64 and vv.size() >= vbits:
                mread = st_p.rmem(pe_v, nb, coff_ro, pe_ctx)
                vv_s = z3.Extract(vbits - 1, 0, vv) if vv.size() > vbits else vv
                if mread.size() == vv_s.size() and (mread.eq(vv_s) or is_unsat(pre_in + [pc_both, mread != vv_s], t_ms=300)):
                    new_meq.append((ptr_loc, nb, val_loc, vbits))
                    continue
            changed = True
        rel["mem_eq"] = new_meq
        # Fix #29: Detect stack bytes written with unequal values on subsequent paths to a cut
        cov_ow: set[int] = set()
        cov_cw: set[int] = set()
        stk_deltas: set[int] = {rel["rsp_c"] - rel["rsp_o"]}

        def _mc_w(loc_t: tuple[Any, ...], lo32_only: bool = False) -> None:
            sd, kd, ky = loc_t
            if not kd.startswith("stk"):
                return
            nb_c = 4 if lo32_only else int(kd[3:])
            tgt_s = cov_ow if sd == "o" else cov_cw
            for kk in range(nb_c):
                tgt_s.add(ky + kk)

        for loc_t, _, _ in rel["consts"]:
            _mc_w(loc_t)
        for loc_t, _ in rel["init_cs"]:
            _mc_w(loc_t)
        for ol_t, cl_t, _ in rel["eq_pairs"]:
            _mc_w(ol_t)
            _mc_w(cl_t)
            if ol_t[1].startswith("stk") and cl_t[1].startswith("stk"):
                stk_deltas.add(cl_t[2] - ol_t[2])
        for ol_t, cl_t, d_af in rel["aff_pairs"]:
            _mc_w(ol_t)
            _mc_w(cl_t)
            d_s = d_af if d_af < (1 << 63) else d_af - (1 << 64)
            if -0x40000 < d_s < 0x40000:
                stk_deltas.add(-d_s)
        for ol_t, cl_t in rel["lo32_pairs"]:
            _mc_w(ol_t, True)
            _mc_w(cl_t, True)
        o_prot_w = get_cs_prot(so)
        c_prot_w = get_cs_prot(sc)
        _c_by_id: dict[int, list[int]] = defaultdict(list)
        _keep_w: list[Any] = []
        for ac in sc.stk_writes:
            if ac < RSP0 and ac not in c_prot_w and ac in sc.stk:
                vc_s = z3.simplify(sc.stk[ac])
                if not z3.is_bv_value(vc_s):
                    _keep_w.append(vc_s)
                    _c_by_id[vc_s.get_id()].append(ac)
        _d_votes: dict[int, int] = defaultdict(int)
        for ao in so.stk_writes:
            if ao < RSP0 and ao not in o_prot_w and ao in so.stk:
                vo_s = z3.simplify(so.stk[ao])
                if not z3.is_bv_value(vo_s):
                    _keep_w.append(vo_s)
                    for ac in _c_by_id.get(vo_s.get_id(), ()):
                        _d_votes[ac - ao] += 1
        if _d_votes:
            best_v = max(_d_votes.values())
            for d_cand, cnt in _d_votes.items():
                if cnt == best_v:
                    stk_deltas.add(d_cand)
        prev_od = set(rel.get("o_stk_dirty", ()))
        prev_cd = set(rel.get("c_stk_dirty", ()))
        new_od = set(prev_od)
        new_cd = set(prev_cd)
        for a_o in sorted(a for a in so.stk_writes if a < RSP0 and a not in o_prot_w and a not in cov_ow and a not in new_od):
            if a_o not in so.stk and not so.in_esc_epoch(a_o):
                continue
            vo = z3.simplify(so.read_stk(a_o, 1))
            matched_c = False
            for d_st in stk_deltas:
                ac = a_o + d_st
                if (ac in sc.stk or sc.in_esc_epoch(ac)) and ac < RSP0 and ac not in c_prot_w:
                    vc = z3.simplify(sc.read_stk(ac, 1))
                    if vo.eq(vc) or is_unsat(pre_in + [pc_both, vo != vc], t_ms=80, array_fallback=False):
                        matched_c = True
                        break
            if not matched_c:
                new_od.add(a_o)
                for d_st in stk_deltas:
                    ac = a_o + d_st
                    if ac in sc.stk_writes and ac < RSP0 and ac not in c_prot_w and ac not in cov_cw:
                        new_cd.add(ac)
        for ac in sorted(a for a in sc.stk_writes if a < RSP0 and a not in c_prot_w and a not in cov_cw and a not in new_cd):
            if ac not in sc.stk and not sc.in_esc_epoch(ac):
                continue
            vc = z3.simplify(sc.read_stk(ac, 1))
            matched_o = False
            for d_st in stk_deltas:
                a_o = ac - d_st
                if (a_o in so.stk or so.in_esc_epoch(a_o)) and a_o < RSP0 and a_o not in o_prot_w:
                    vo = z3.simplify(so.read_stk(a_o, 1))
                    if vo.eq(vc) or is_unsat(pre_in + [pc_both, vo != vc], t_ms=80, array_fallback=False):
                        matched_o = True
                        break
            if not matched_o:
                new_cd.add(ac)
                for d_st in stk_deltas:
                    a_o = ac - d_st
                    if a_o in so.stk_writes and a_o < RSP0 and a_o not in o_prot_w and a_o not in cov_ow:
                        new_od.add(a_o)
        if new_od != prev_od:
            rel["o_stk_dirty"] = new_od
            changed = True
        if new_cd != prev_cd:
            rel["c_stk_dirty"] = new_cd
            changed = True
        return True, ("weakened" if changed else "ok")

    cut_rel[(o_base, c_base)] = {}
    cut_first_entry: dict[tuple[int, int], tuple[list[Any], Any, SymState, SymState]] = {}
    tried_weak_rels: dict[tuple[int, int], set[tuple[Any, ...]]] = {}
    queue: list[tuple[int, int]] = [(o_base, c_base)]
    tag_n = iters = checked_pairs = call_seq = unroll_retries = 0
    observed_side_effect = False

    def _bfs_forward_cut_cands(start_va: int) -> list[int]:
        q_b = [start_va]
        seen_b: set[int] = set()
        found_c: list[int] = []
        while q_b and len(seen_b) < 128:
            cur_b = q_b.pop(0)
            if cur_b in seen_b or cur_b not in o_insns:
                continue
            seen_b.add(cur_b)
            if cur_b != start_va and cur_b in dwarf_o_to_c and cur_b not in active_o_stops and dwarf_o_to_c[cur_b] not in active_c_stops:
                found_c.append(cur_b)
            v = cur_b
            while v in o_insns:
                ik = o_insns[v]
                mk = ik.mnemonic
                if mk == "jmp":
                    if ik.operands and ik.operands[0].type == X86_OP_IMM and ik.operands[0].imm in o_insns:
                        q_b.append(ik.operands[0].imm)
                    elif v in o_jtbls:
                        q_b.extend(o_jtbls[v])
                    break
                if mk.startswith("j"):
                    if ik.operands and ik.operands[0].type == X86_OP_IMM and ik.operands[0].imm in o_insns:
                        q_b.append(ik.operands[0].imm)
                    q_b.append(v + ik.size)
                    break
                if mk in ("ret", "int3", "ud2"):
                    break
                v += ik.size
                if v != start_va and v in dwarf_o_to_c and v not in seen_b:
                    q_b.append(v)
                    break
        return found_c

    while queue and iters < 600:
        if time.time() > deadline:
            return False, f"deadline@{hex(queue[0][0])}", time.time() - t0
        iters += 1
        key = queue.pop(0)
        if key in verified_cuts:
            continue
        o_ip, c_ip = key
        tag_n += 1
        (so0, sc0), pre = instantiate_cut(o_ip, c_ip, cut_rel[key], f"c{tag_n}")
        if pre and is_unsat(pre, t_ms=400, array_fallback=False):
            return False, f"unsat_cut_pre@{hex(o_ip)}", time.time() - t0
        cut_pairs_before = checked_pairs
        o_stops = active_o_stops | {k[0] for k in cut_rel if k != (o_base, c_base)}
        c_stops = active_c_stops | {k[1] for k in cut_rel if k != (o_base, c_base)}
        seen_o: set[int] = set()
        seen_c: set[int] = set()
        try:
            o_outs = step_segment(o_insns, o_ip, so0, o_stops, coff_ro, pe_ctx, deadline, is_cand=False, seen_labels=seen_o)
            c_outs = step_segment(c_insns, c_ip, sc0, c_stops, coff_ro, pe_ctx, deadline, is_cand=True, coff_all_insns=coff_all_insns, coff_stubs=coff_stubs, seen_labels=seen_c)
        except RuntimeError as ex:
            if "too_many_segment_paths" in str(ex):
                cands = [ova for ova in sorted(seen_o) if ova in dwarf_o_to_c and ova not in active_o_stops and dwarf_o_to_c[ova] not in active_c_stops]
                if not cands:
                    cands = [dwarf_c_to_o[cva] for cva in sorted(seen_c) if cva in dwarf_c_to_o and dwarf_c_to_o[cva] not in active_o_stops and cva not in active_c_stops]
                if not cands:
                    cands = _bfs_forward_cut_cands(o_ip)
                if cands:
                    mid = cands[len(cands) // 2]
                    active_o_stops.add(mid)
                    active_c_stops.add(dwarf_o_to_c[mid])
                    queue.insert(0, key)
                    continue
            return False, f"EXC:{ex}", time.time() - t0

        if not o_outs or not c_outs:
            return False, f"empty_outs@{hex(o_ip)}", time.time() - t0
        if not is_unsat(pre + [z3.Not(z3_or([p for p, _, _, _ in o_outs]))], t_ms=1000):
            return False, f"orig_not_total@{hex(o_ip)}", time.time() - t0
        if not is_unsat(pre + [z3.Not(z3_or([p for p, _, _, _ in c_outs]))], t_ms=1000):
            return False, f"cand_not_total@{hex(c_ip)}", time.time() - t0

        s_ov = z3.SolverFor("QF_UFBV")
        s_ov.set("timeout", 2000 if budget_s >= 18.0 else 1500)
        if pre:
            s_ov.add(*pre)
        pair_work: list[tuple[Any, str, Any, SymState, Any, str, Any, SymState, int, int]] = []
        for opc, ok, oi, ost in o_outs:
            s_ov.push()
            s_ov.add(opc)
            if s_ov.check() == z3.unsat:
                s_ov.pop()
                continue
            for cpc, ck, ci, cst in c_outs:
                if time.time() > deadline:
                    s_ov.pop()
                    return False, f"deadline_ov@{hex(o_ip)}", time.time() - t0
                s_ov.push()
                s_ov.add(cpc)
                ov = s_ov.check()
                s_ov.pop()
                if ov == z3.unsat:
                    continue
                if ov != z3.sat:
                    ov2 = check_overlap(pre + [opc, cpc], t_ms=2000)
                    if ov2 == z3.unsat:
                        continue
                    if ov2 != z3.sat:
                        s_ov.pop()
                        return False, f"overlap_unknown@{hex(o_ip)}", time.time() - t0
                elif ok != ck:
                    # Quick Array feasibility check before spending peel/mismatch work on false EUF overlap
                    if check_overlap(pre + [opc, cpc], t_ms=1500) == z3.unsat:
                        continue
                pair_work.append((opc, ok, oi, ost, cpc, ck, ci, cst, 0, 0))
            s_ov.pop()

        self_weakened = False
        _restarted_unroll = False
        while pair_work:
            if time.time() > deadline:
                return False, f"deadline_pair@{hex(o_ip)}", time.time() - t0
            opc, okind, oinfo, ost, cpc, ckind, cinfo, cst, peels, cdepth = pair_work.pop(0)
            pc_both = z3.And(opc, cpc)
            if peels > 0:
                ov = check_overlap(pre + [pc_both], t_ms=1800)
                if ov == z3.unsat:
                    continue
                if ov != z3.sat:
                    return False, f"peel_unknown@{hex(o_ip)}", time.time() - t0

            if okind != ckind and peels < 8:
                try:
                    if okind == "cut":
                        sub_o = step_segment(o_insns, oinfo, ost, o_stops, coff_ro, pe_ctx, deadline, is_cand=False, max_paths=16)
                        for sopc, sok, soi, sost in sub_o:
                            pair_work.append((z3.And(opc, sopc), sok, soi, sost, cpc, ckind, cinfo, cst, peels + 1, cdepth))
                        continue
                    if ckind == "cut":
                        sub_c = step_segment(c_insns, cinfo, cst, c_stops, coff_ro, pe_ctx, deadline, is_cand=True, coff_all_insns=coff_all_insns, coff_stubs=coff_stubs, max_paths=16)
                        for scpc, sck, sci, scst in sub_c:
                            pair_work.append((opc, okind, oinfo, ost, z3.And(cpc, scpc), sck, sci, scst, peels + 1, cdepth))
                        continue
                except RuntimeError as ex:
                    return False, f"EXC:{ex}", time.time() - t0

            if okind == "cut" and ckind == "cut" and peels < 8:
                exp_c = dwarf_o_to_c.get(oinfo)
                try:
                    if exp_c is not None and cinfo != exp_c and (oinfo, cinfo) not in cut_rel and cinfo not in matched_c_loops:
                        _do_peel = True
                        if cinfo in c_loops and c_ip != exp_c and check_mem_eq(pre, pc_both, ost, cst):
                            sub_c = step_segment(c_insns, cinfo, cst, c_stops, coff_ro, pe_ctx, deadline, is_cand=True, coff_all_insns=coff_all_insns, coff_stubs=coff_stubs, max_paths=16)
                            if any(len(scst.blocks) != len(cst.blocks) or sck == "call" for _, sck, _, scst in sub_c):
                                _do_peel = False
                            else:
                                for scpc, sck, sci, scst in sub_c:
                                    pair_work.append((opc, okind, oinfo, ost, z3.And(cpc, scpc), sck, sci, scst, peels + 1, cdepth))
                                continue
                        if _do_peel:
                            sub_c = step_segment(c_insns, cinfo, cst, c_stops, coff_ro, pe_ctx, deadline, is_cand=True, coff_all_insns=coff_all_insns, coff_stubs=coff_stubs, max_paths=16)
                            for scpc, sck, sci, scst in sub_c:
                                pair_work.append((opc, okind, oinfo, ost, z3.And(cpc, scpc), sck, sci, scst, peels + 1, cdepth))
                            continue
                    exp_o = dwarf_c_to_o.get(cinfo)
                    if exp_o is not None and oinfo != exp_o and (oinfo, cinfo) not in cut_rel and oinfo not in o_loops:
                        sub_o = step_segment(o_insns, oinfo, ost, o_stops, coff_ro, pe_ctx, deadline, is_cand=False, max_paths=16)
                        for sopc, sok, soi, sost in sub_o:
                            pair_work.append((z3.And(opc, sopc), sok, soi, sost, cpc, ckind, cinfo, cst, peels + 1, cdepth))
                        continue
                except RuntimeError as ex:
                    return False, f"EXC:{ex}", time.time() - t0

            checked_pairs += 1
            if okind == "tailcall" and ckind == "call":
                observed_side_effect = True
                otgt = oinfo
                ctgt, cnxt = cinfo
                ok_c, msg_c, _ = check_call_args_and_mem(pre, pc_both, ost, cst, otgt, ctgt)
                if not ok_c:
                    return False, f"tc_{msg_c}@{hex(o_ip)}", time.time() - t0
                call_seq += 1
                hav_rax = z3.BitVec(f"tcret_{tag_n}_{call_seq}_rax", 64)
                hav_xmm0 = z3.BitVec(f"tcret_{tag_n}_{call_seq}_y0", 256)
                cst2 = cst.clone()
                cst2.wreg("rax", hav_rax)
                cst2.ymm["ymm0"] = hav_xmm0
                cst2.blocks = []
                try:
                    tail_outs = step_segment(c_insns, cnxt, cst2, set(), coff_ro, pe_ctx, deadline, is_cand=True, coff_all_insns=coff_all_insns, coff_stubs=coff_stubs, max_paths=4)
                except RuntimeError as ex:
                    return False, f"EXC:{ex}", time.time() - t0
                if len(tail_outs) != 1 or tail_outs[0][1] != "ret" or tail_outs[0][3].has_writes():
                    return False, f"tc_cand_not_ret@{hex(o_ip)}", time.time() - t0
                cst_end = tail_outs[0][3]
                if ret_kind in ("u8", "u16", "u32", "u64"):
                    wb = {"u8": 8, "u16": 16, "u32": 32, "u64": 64}[ret_kind]
                    if not is_unsat(pre + [pc_both, z3.Extract(wb - 1, 0, cst_end.rreg("rax")) != z3.Extract(wb - 1, 0, hav_rax)], t_ms=600):
                        return False, f"tc_ret_mismatch@{hex(o_ip)}", time.time() - t0
                elif ret_kind == "xmm0_bits":
                    if not is_unsat(pre + [pc_both, cst_end.rreg("xmm0") != z3.Extract(127, 0, hav_xmm0)], t_ms=600):
                        return False, f"tc_ret_xmm0_mismatch@{hex(o_ip)}", time.time() - t0
                elif ret_kind == "f32":
                    if not is_unsat(pre + [pc_both, z3.Extract(31, 0, cst_end.rreg("xmm0")) != z3.Extract(31, 0, hav_xmm0)], t_ms=600):
                        return False, f"tc_ret_xmm0_mismatch@{hex(o_ip)}", time.time() - t0
                elif ret_kind == "f64":
                    if not is_unsat(pre + [pc_both, z3.Extract(63, 0, cst_end.rreg("xmm0")) != z3.Extract(63, 0, hav_xmm0)], t_ms=600):
                        return False, f"tc_ret_xmm0_mismatch@{hex(o_ip)}", time.time() - t0
                for cs_r in CALLEE_SAVED_GPRS:
                    if not is_unsat(pre + [pc_both, ost.rreg(cs_r) != cst_end.rreg(cs_r)], t_ms=500):
                        return False, f"tc_cs_{cs_r}_mismatch@{hex(o_ip)}", time.time() - t0
                continue

            if okind != ckind:
                # S4: Constant unrolled loop retry when binary has loop cutpoint that Clang completely unrolled
                if unroll_retries < 2:
                    drop_o = oinfo if (okind == "cut" and ckind in ("ret", "call", "tailcall") and oinfo in active_o_stops and oinfo != o_base) else None
                    drop_c = cinfo if (ckind == "cut" and okind in ("ret", "call", "tailcall") and cinfo in active_c_stops and cinfo != c_base) else None
                    if drop_o is not None or drop_c is not None:
                        unroll_retries += 1
                        if drop_o is not None:
                            active_o_stops.discard(drop_o)
                            if drop_o in dwarf_o_to_c:
                                active_c_stops.discard(dwarf_o_to_c[drop_o])
                        if drop_c is not None:
                            active_c_stops.discard(drop_c)
                            if drop_c in dwarf_c_to_o:
                                active_o_stops.discard(dwarf_c_to_o[drop_c])
                        cut_rel.clear()
                        cut_rel[(o_base, c_base)] = {}
                        cut_first_entry.clear()
                        tried_weak_rels.clear()
                        verified_cuts.clear()
                        queue[:] = [(o_base, c_base)]
                        pair_work.clear()
                        checked_pairs = 0
                        self_weakened = True
                        _restarted_unroll = True
                        break
                return False, f"kind_mismatch({okind}!={ckind})@{hex(o_ip)}", time.time() - t0

            if okind == "ret":
                if ret_kind == "void" and ost.xmm0_unread:
                    return False, f"void_drops_xmm0_ret@{hex(o_ip)}", time.time() - t0
                if ost.has_writes():
                    observed_side_effect = True
                rc = {
                    "u8": ost.rreg("al") != cst.rreg("al"),
                    "u16": ost.rreg("ax") != cst.rreg("ax"),
                    "u32": ost.rreg("eax") != cst.rreg("eax"),
                    "u64": ost.rreg("rax") != cst.rreg("rax"),
                    "f32": z3.Extract(31, 0, ost.rreg("xmm0")) != z3.Extract(31, 0, cst.rreg("xmm0")),
                    "f64": z3.Extract(63, 0, ost.rreg("xmm0")) != z3.Extract(63, 0, cst.rreg("xmm0")),
                    "xmm0_bits": ost.rreg("xmm0") != cst.rreg("xmm0"),
                }.get(ret_kind)
                if rc is not None and not is_unsat(pre + [pc_both, rc], t_ms=700):
                    return False, f"ret_val_mismatch@{hex(o_ip)}", time.time() - t0
                for cs_r in CALLEE_SAVED_GPRS:
                    if not (ost.rreg(cs_r).eq(cst.rreg(cs_r)) or is_unsat(pre + [pc_both, ost.rreg(cs_r) != cst.rreg(cs_r)], t_ms=500)):
                        return False, f"cs_reg_{cs_r}_mismatch@{hex(o_ip)}", time.time() - t0
                if not check_mem_eq(pre, pc_both, ost, cst):
                    return False, f"ret_mem_mismatch@{hex(o_ip)}", time.time() - t0

            elif okind == "call":
                observed_side_effect = True
                otgt, onxt = oinfo
                ctgt, cnxt = cinfo
                ok_c, msg_c, escaped_stk_args = check_call_args_and_mem(pre, pc_both, ost, cst, otgt, ctgt)
                if not ok_c:
                    return False, f"{msg_c}@{hex(o_ip)}", time.time() - t0
                call_seq += 1
                _ctag = f"{tag_n}_c{call_seq}"
                hav_g = {r: z3.BitVec(f"callret_{_ctag}_{r}", 64) for r in CALLER_SAVED_GPRS}
                hav_y = {f"ymm{i}": z3.BitVec(f"cally_{_ctag}_{i}", 256) for i in range(6)}
                hav_m = z3.Const(f"callmem_{_ctag}", MemSort)
                ost2 = ost.clone()
                cst2 = cst.clone()
                for r, v in hav_g.items():
                    ost2.wreg(r, v)
                    cst2.wreg(r, v)
                for y, v in hav_y.items():
                    ost2.ymm[y] = v
                    cst2.ymm[y] = v
                ost2.clobbered_regs = {"rcx", "rdx", "r8", "r9", "r10", "r11", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5"}
                ost2.written_xmms = set()
                ost2.last_arg_kind = {}
                ost2.xmm0_unread = False
                ost2.base_mem = hav_m
                cst2.base_mem = hav_m
                ost2.blocks = []
                cst2.blocks = []
                ost2.mem_reads = []
                cst2.mem_reads = []
                o_prot = get_cs_prot(ost2)
                c_prot = get_cs_prot(cst2)
                # S1 Lazy Symbolic Escape Epochs: arbitrary-size frames (0x4000+ B) at O(1) cost
                for ov_i, cv_i in escaped_stk_args:
                    if ov_i < RSP0 and cv_i < RSP0:
                        span = min(RSP0 - ov_i, RSP0 - cv_i)
                    else:
                        span = min(512, STK_HI - max(ov_i, cv_i))
                    if span <= 0:
                        continue
                    prot_offs = frozenset(
                        {a - ov_i for a in o_prot if ov_i <= a < ov_i + span}
                        | {a - cv_i for a in c_prot if cv_i <= a < cv_i + span}
                    )
                    ost2.invalidate_stk_words(ov_i, span)
                    cst2.invalidate_stk_words(cv_i, span)
                    ost2.trim_zero_ranges(ov_i, ov_i + span, prot_offs)
                    cst2.trim_zero_ranges(cv_i, cv_i + span, prot_offs)
                    for a_o in list(ost2.stk.keys()):
                        if ov_i <= a_o < ov_i + span and (a_o - ov_i) not in prot_offs:
                            del ost2.stk[a_o]
                    for a_c in list(cst2.stk.keys()):
                        if cv_i <= a_c < cv_i + span and (a_c - cv_i) not in prot_offs:
                            del cst2.stk[a_c]
                    ost2.stk_writes = {
                        a for a in ost2.stk_writes
                        if not (ov_i <= a < ov_i + span and (a - ov_i) not in prot_offs)
                    }
                    cst2.stk_writes = {
                        a for a in cst2.stk_writes
                        if not (cv_i <= a < cv_i + span and (a - cv_i) not in prot_offs)
                    }
                    ep_tag = f"stkret_{_ctag}_{ov_i:x}"
                    ost2.esc_epochs.append((ov_i, ov_i + span, ep_tag, prot_offs))
                    cst2.esc_epochs.append((cv_i, cv_i + span, ep_tag, prot_offs))
                nxt_key = (onxt, cnxt)
                _inlined_call = False
                if (
                    nxt_key not in cut_rel
                    and onxt not in o_stops
                    and cnxt not in c_stops
                    and cdepth < 4
                    and len(pair_work) < 12
                ):
                    try:
                        _so_post = step_segment(o_insns, onxt, ost2, o_stops, coff_ro, pe_ctx, deadline, is_cand=False, max_paths=8)
                        _sc_post = step_segment(c_insns, cnxt, cst2, c_stops, coff_ro, pe_ctx, deadline, is_cand=True, coff_all_insns=coff_all_insns, coff_stubs=coff_stubs, max_paths=8)
                        if _so_post and _sc_post and len(_so_post) * len(_sc_post) <= 16:
                            _inlined_call = True
                            for sopc, sok, soi, sost in _so_post:
                                for scpc, sck, sci, scst in _sc_post:
                                    pair_work.append((z3.And(opc, sopc), sok, soi, sost, z3.And(cpc, scpc), sck, sci, scst, 1, cdepth + 1))
                    except RuntimeError:
                        _inlined_call = False
                if _inlined_call:
                    continue
                if nxt_key not in cut_rel:
                    if not (z3.is_bv_value(z3.simplify(ost2.rreg("rsp"))) and z3.is_bv_value(z3.simplify(cst2.rreg("rsp")))):
                        return False, f"sym_rsp_at_cut@{hex(onxt)}", time.time() - t0
                    cut_first_entry[nxt_key] = (list(pre), pc_both, ost2.clone(), cst2.clone())
                    tried_weak_rels[nxt_key] = set()
                    cut_rel[nxt_key] = extract_rel(onxt, cnxt, ost2, cst2, pre, pc_both)
                    queue.append(nxt_key)
                else:
                    ok_w, st_w = check_or_weaken_rel(nxt_key, pc_both, pre, ost2, cst2)
                    if not ok_w:
                        return False, f"postcall_{st_w}@{hex(onxt)}", time.time() - t0
                    if st_w == "weakened":
                        if nxt_key == key:
                            self_weakened = True
                        verified_cuts.discard(nxt_key)
                        if nxt_key not in queue:
                            queue.append(nxt_key)

            elif okind == "cut":
                nxt_key = (oinfo, cinfo)
                if nxt_key not in cut_rel:
                    if not (z3.is_bv_value(z3.simplify(ost.rreg("rsp"))) and z3.is_bv_value(z3.simplify(cst.rreg("rsp")))):
                        return False, f"sym_rsp_at_cut@{hex(oinfo)}", time.time() - t0
                    if not check_mem_eq(pre, pc_both, ost, cst):
                        return False, f"cut_mem_mismatch@{hex(oinfo)}", time.time() - t0
                    cut_first_entry[nxt_key] = (list(pre), pc_both, ost.clone(), cst.clone())
                    tried_weak_rels[nxt_key] = set()
                    cut_rel[nxt_key] = extract_rel(oinfo, cinfo, ost, cst, pre, pc_both)
                    queue.append(nxt_key)
                else:
                    ok_w, st_w = check_or_weaken_rel(nxt_key, pc_both, pre, ost, cst)
                    if not ok_w:
                        return False, f"cut_{st_w}@{hex(oinfo)}", time.time() - t0
                    if st_w == "weakened":
                        if nxt_key == key:
                            self_weakened = True
                        verified_cuts.discard(nxt_key)
                        if nxt_key not in queue:
                            queue.append(nxt_key)
            elif okind == "tailcall":
                observed_side_effect = True
                otgt = oinfo
                ctgt = cinfo
                if not is_unsat(pre + [pc_both, ost.rreg("rsp") != bv(RSP0, 64)], t_ms=400):
                    return False, f"tc_orig_rsp_mismatch@{hex(o_ip)}", time.time() - t0
                if not is_unsat(pre + [pc_both, cst.rreg("rsp") != bv(RSP0, 64)], t_ms=400):
                    return False, f"tc_cand_rsp_mismatch@{hex(o_ip)}", time.time() - t0
                if any(RSP0 <= a < RSP0 + 8 for a in (ost.stk_writes | cst.stk_writes)):
                    return False, f"tc_retaddr_clobbered@{hex(o_ip)}", time.time() - t0
                ok_c, msg_c, _ = check_call_args_and_mem(pre, pc_both, ost, cst, otgt, ctgt)
                if not ok_c:
                    return False, f"tc_{msg_c}@{hex(o_ip)}", time.time() - t0
                for cs_r in CALLEE_SAVED_GPRS:
                    if not (ost.rreg(cs_r).eq(cst.rreg(cs_r)) or is_unsat(pre + [pc_both, ost.rreg(cs_r) != cst.rreg(cs_r)], t_ms=500)):
                        return False, f"tc_cs_{cs_r}_mismatch@{hex(o_ip)}", time.time() - t0
                tc_stk_addrs = sorted(a for a in (ost.stk_writes | cst.stk_writes) if a >= RSP0 + 0x28)
                for a_s in tc_stk_addrs:
                    ob = ost.read_stk(a_s, 1)
                    cb = cst.read_stk(a_s, 1)
                    if not (ob.eq(cb) or is_unsat(pre + [pc_both, ob != cb], t_ms=300, array_fallback=False)):
                        return False, f"tc_stk_arg_mismatch@{hex(o_ip)}+{hex(a_s - RSP0)}", time.time() - t0

            elif okind == "trap":
                pass
            else:
                return False, f"unhandled_kind:{okind}", time.time() - t0
        if _restarted_unroll:
            continue
        if checked_pairs == cut_pairs_before:
            return False, f"zero_pairs_at_cut@{hex(o_ip)}", time.time() - t0
        if not self_weakened:
            verified_cuts.add(key)

    if len(verified_cuts) != len(cut_rel):
        return False, "did_not_converge", time.time() - t0
    if checked_pairs == 0:
        return False, "zero_checked_pairs", time.time() - t0
    if ret_kind == "void" and not observed_side_effect:
        return False, "void_no_observable_effects", time.time() - t0
    return True, f"PROVEN ({len(cut_rel)} cuts, {checked_pairs} pairs)", time.time() - t0

def _worker_init(obj_clean_str: str, obj_dbg_str: str, db_path_str: str) -> None:
    z3.set_param("memory_high_watermark_mb", 1024)
    pe = PeContext(Path(db_path_str))
    if get_active_config() is None:
        from x64match.config import TargetConfig, set_active_config
        set_active_config(TargetConfig(pe_path=pe.exe_path, db_path=pe.db_path, chkstk_rvas=list(pe.chkstk_rvas), namespace=pe.namespace, mxcsr_or=pe.mxcsr_or, mxcsr_clear=pe.mxcsr_clear))
    _lay = get_sandbox_layout(pe)
    coff_clean = parse_and_relocate_coff(Path(obj_clean_str), base_va=_lay.coff_base, image_base=_lay.image_base)
    all_hints = parse_dwarf_hints(Path(obj_dbg_str))
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    coff_all_insns = {
        ci.address: ci
        for sec in coff_clean.sections
        if sec.perm == "RX"
        for ci in md.disasm(bytes(sec.data), sec.va)
    }
    coff_stubs = find_coff_stubs(coff_clean)
    db_jts: dict[int, list[tuple[int, int]]] = {}
    with sqlite3.connect(db_path_str) as _con_jt:
        for _fr, _tr, _tc in _con_jt.execute(
            "SELECT f.rva, jt.table_rva, jt.target_count FROM jump_tables jt JOIN functions f ON f.id = jt.func_id"
        ):
            db_jts.setdefault(int(_fr), []).append((int(_tr), int(_tc)))
    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "pe": pe,
        "coff": coff_clean,
        "hints": all_hints,
        "insns": coff_all_insns,
        "stubs": coff_stubs,
        "md": md,
        "ac": {},
        "db_jts": db_jts,
    })

def _worker_prove_one(task: tuple[int, int, str, str, float]) -> tuple[int, bool, str, float]:
    rva, size, sym, ret_kind, budget_s = task
    ws = _WORKER_STATE
    hint = ws["hints"].get(sym, {"labels": {}, "vars": {}, "stk_fbreg": None})
    try:
        ok, msg, dt = prove_func_smt_cfg(
            rva, size, sym, ret_kind,
            ws["coff"], hint, ws["pe"], ws["ac"], ws["insns"], ws["stubs"], ws["md"],
            budget_s=budget_s,
            db_jts=ws.get("db_jts", {}).get(rva),
        )
    except Exception as exc:
        ok, msg, dt = False, f"EXC:{exc}", 0.0
    return rva, ok, msg, dt

def prove_chunk_smt_cfg(
    cpp_path: Path,
    funcs: list[dict[str, Any]],
    *,
    db_path: Path = get_default_db(),
    workers: int = 8,
    budget_s: float = 5.0,
) -> dict[int, tuple[bool, str, float]]:
    """Compile `cpp_path` clean + `-gdwarf-4`, assert bit-identical `.text`, and prove all `funcs`."""
    if not funcs:
        return {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        obj_clean = td_p / "clean.obj"
        obj_dbg = td_p / "dbg.obj"
        compile_win64_obj(cpp_path, out_obj=obj_clean)
        compile_win64_obj(cpp_path, out_obj=obj_dbg, extra_flags=["-gdwarf-4"])
        _pe_tmp = PeContext(db_path)
        _lay = get_sandbox_layout(_pe_tmp)
        coff_clean = parse_and_relocate_coff(obj_clean, base_va=_lay.coff_base, image_base=_lay.image_base)
        coff_dbg = parse_and_relocate_coff(obj_dbg, base_va=_lay.coff_base, image_base=_lay.image_base)
        bad_dw: set[str] = set()
        for f in funcs:
            sym = f["symbol"]
            if coff_clean.get_func_bytes(sym)[1] != coff_dbg.get_func_bytes(sym)[1]:
                bad_dw.add(sym)

        tasks = [
            (
                int(f["rva"], 16) if isinstance(f["rva"], str) else int(f["rva"]),
                int(f["size"]),
                str(f["symbol"]),
                str(f.get("ret_kind", "u64")),
                max(budget_s, 8.0 if int(f["size"]) > 2048 else budget_s),
            )
            for f in funcs
            if f["symbol"] not in bad_dw
        ]
        results: dict[int, tuple[bool, str, float]] = {
            (int(f["rva"], 16) if isinstance(f["rva"], str) else int(f["rva"])): (False, "dwarf_text_mismatch", 0.0)
            for f in funcs
            if f["symbol"] in bad_dw
        }
        main_file = getattr(sys.modules.get("__main__"), "__file__", "")
        if workers <= 1 or len(tasks) <= 2 or main_file in ("", "<stdin>", "-"):
            _worker_init(str(obj_clean), str(obj_dbg), str(db_path))
            for t in tasks:
                rva, ok, msg, dt = _worker_prove_one(t)
                results[rva] = (ok, msg, dt)
        else:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                initializer=_worker_init,
                initargs=(str(obj_clean), str(obj_dbg), str(db_path)),
            ) as ex:
                futs = [ex.submit(_worker_prove_one, t) for t in tasks]
                for fut in as_completed(futs):
                    rva, ok, msg, dt = fut.result()
                    results[rva] = (ok, msg, dt)
        return results
