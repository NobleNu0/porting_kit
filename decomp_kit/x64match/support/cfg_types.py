"""x64match.support.cfg_types (auto-extracted & refactored support layer)."""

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

from x64match.support.abi import *


# --- from phase5_cfg_lifter.py:_CfgPeProxy ---
class _CfgPeProxy:
    """Read-only PeContext wrapper extending `rip_target` to ALL `JCC_MAP` mnemonics."""

    def __init__(self, pe: PeContext):
        self._pe = pe

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pe, name)

    def rip_target(self, ins: Any) -> int | None:
        for op in ins.operands:
            if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP:
                tgt = ins.address + ins.size + op.mem.disp - self._pe.image_base
                if 0 < tgt < 0x10000000:
                    return int(tgt)
            elif op.type == X86_OP_IMM and ins.mnemonic in _ALL_CTRL_MNEMS:
                tgt = int(op.imm) - self._pe.image_base
                if 0 < tgt < 0x10000000:
                    return int(tgt)
        return None


# --- from phase5_cfg_lifter.py:inspect_callee_arity_v3 ---
def inspect_callee_arity_v3(
    pe: PeContext,
    rva: int,
    cache: dict[int, tuple[dict[int, str], list[int], list[int]]],
    _visiting: set[int] | None = None,
) -> tuple[dict[int, str], list[int], list[int]]:
    """CFG-aware Win64 callee ABI inspector with full-GPR invalidation on partial write-only moves."""
    if rva in cache:
        return cache[rva]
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
                cache[rva] = res
            return res
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = ({0: "u64", 1: "u64", 2: "u64", 3: "u64"}, [0, 1, 2, 3], [])
        if _visiting is None:
            cache[rva] = res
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
                        p64 = GPR_TABLE[rn][0]
                        wgpr[p64] = 8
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
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v3(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                            elif ai >= 4 and rsp_off == 0:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    elif not is_direct and len(visiting) == 1 and not wgpr and not read_gpr_widths and rsp_off == 0:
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
                    if tgt == next(iter(get_chkstk_rvas()), -1):
                        i += 1
                        continue
                    if tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v3(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    for vg in CALLER_SAVED_GPRS:
                        wgpr[vg] = 8
                    for vx in range(6):
                        wxmm.add(vx)
                        xalias.pop(vx, None)
                    i += 1
                    continue

                is_zero = (
                    m in ("xor", "sub", "pxor", "vpxor", "xorps", "vxorps", "xorpd", "vxorpd")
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
                    or m.startswith("set")
                    or (
                        m in ("movss", "vmovss", "movsd", "vmovsd")
                        and len(ops) == 2
                        and ops[0].type == X86_OP_REG
                        and ops[1].type == X86_OP_MEM
                    )
                )
                skip_op1_false_dep = (
                    m in _SCALAR_FALSE_DEP_OP1_MNEMS
                    and len(ops) >= 3
                    and ops[0].type == X86_OP_REG
                    and ops[1].type == X86_OP_REG
                    and ops[0].reg == ops[1].reg
                    and (_reg_xmm_idx(ins.reg_name(ops[1].reg)) not in wxmm)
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
                if m in ("div", "idiv") and wgpr.get("rdx", 0) < (ops[0].size if ops else 8):
                    _note_gpr_slot(1, ops[0].size if ops else 8)

                _NO_WRITE_OP0 = frozenset({
                    "cmp", "test", "bt",
                    "ucomiss", "vucomiss", "comiss", "vcomiss",
                    "ucomisd", "vucomisd", "comisd", "vcomisd",
                    "ptest", "vptest", "vtestps", "vtestpd",
                })
                if m not in _NO_WRITE_OP0 and ops and ops[0].type == X86_OP_REG:
                    rn0 = ins.reg_name(ops[0].reg)
                    if rn0 in GPR_TABLE:
                        p64, rw, mode, _ = GPR_TABLE[rn0]
                        if (m in _WRITE_FULL_GPR_MNEMS or m.startswith(("cmov", "set"))) and mode != "hi8":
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

                if nxt in block_in:
                    queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
                    break
                i += 1

        slot_kinds: dict[int, str] = {}
        read_int_list = sorted(read_gpr_widths)
        for ai in read_int_list:
            slot_kinds[ai] = _W_TO_INT_KIND.get(read_gpr_widths[ai], "u64")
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
        cache[rva] = res
    return res


# --- from phase5_cfg_lifter.py:_callee_returns_xmm0 ---
def _callee_returns_xmm0(pe: PeContext, tgt_rva: int, cache: dict[int, bool]) -> bool:
    if tgt_rva in cache:
        return cache[tgt_rva]
    sz = pe.fn_sizes.get(tgt_rva, 0)
    off = pe.rva_to_off(tgt_rva)
    if off is None or sz <= 0:
        cache[tgt_rva] = False
        return False
    last_ret_reg: str | None = None
    non_xmm_cmp = frozenset({
        "ucomiss", "vucomiss", "comiss", "vcomiss",
        "ucomisd", "vucomisd", "comisd", "vcomisd",
        "ptest", "vptest", "vtestps", "vtestpd",
    })
    for idx, ins in enumerate(_CFG_CS_DETAIL.disasm(pe.exe[off : off + min(sz, 256)], get_image_base() + tgt_rva)):
        if idx >= 64:
            break
        nm = ins.mnemonic
        if nm in ("ret", "jmp"):
            break
        if nm == "call":
            last_ret_reg = None
            continue
        ops = ins.operands
        if ops and ops[0].type == X86_OP_REG:
            rn = ins.reg_name(ops[0].reg)
            if rn in ("xmm0", "ymm0") and nm not in non_xmm_cmp:
                last_ret_reg = "xmm0"
            elif GPR_TABLE.get(rn, ("",))[0] == "rax" and nm not in ("cmp", "test"):
                last_ret_reg = "rax"
    res = (last_ret_reg == "xmm0")
    cache[tgt_rva] = res
    return res


# --- from phase5_cfg_v10_lifter.py:inspect_callee_arity_v10 ---
def inspect_callee_arity_v10(
    pe: PeContext,
    rva: int,
    cache: dict[Any, Any],
) -> tuple[dict[int, str], list[int], list[int]]:
    """Combine `inspect_callee_arity_v5` (`0..3` + XMM) with the `__chkstk`-aware stack-slot inspector (`s4..s15`)."""
    v10_key = ("v10", rva)
    if v10_key in cache:
        return cache[v10_key]
    sk5, ri5, rx5 = inspect_callee_arity_v5(pe, rva, cache)
    iat_name = _resolve_iat_thunk(pe, rva)
    if iat_name is not None:
        res = (dict(sk5), list(ri5), list(rx5))
        cache[v10_key] = res
        return res
    # Stack slots come from the `__chkstk`/`alloca`-aware base inspector (no phantom `s4..s15` reads).
    sk3, ri3, _rx3 = inspect_callee_arity_v15_base(pe, rva, cache)
    slot_kinds = dict(sk5)
    ri_set = set(ri5)
    for ai in ri3:
        if 4 <= ai < 16:
            ri_set.add(ai)
            k3 = sk3.get(ai, "u64")
            k5 = slot_kinds.get(ai)
            if k5 is None or _INT_KIND_TO_W.get(k3, 8) > _INT_KIND_TO_W.get(k5, 8):
                slot_kinds[ai] = k3
    res = (slot_kinds, sorted(ri_set), list(rx5))
    cache[v10_key] = res
    return res


# --- from phase5_cfg_v15_lifter.py:inspect_callee_arity_v15_base ---
def inspect_callee_arity_v15_base(
    pe: PeContext,
    rva: int,
    cache: dict[Any, Any],
    _visiting: set[int] | None = None,
) -> tuple[dict[int, str], list[int], list[int]]:
    """V14 isolated Win64 callee ABI inspector fixing `__chkstk`/`alloca`/`and rsp` `s4..s15` phantoms."""
    bcache: dict[int, tuple[dict[int, str], list[int], list[int]]] = cache.setdefault("__v15_base__", {})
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
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v15_base(pe, tgt, cache, visiting)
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
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v15_base(pe, tgt, cache, visiting)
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
                    if s_xi is not None and s_xi < 4 and s_xi not in wxmm and d_xi is not None:
                        xalias[d_xi] = s_xi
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
                                if 0x28 <= entry_rel <= 0x80 and (entry_rel - 0x28) % 8 == 0:
                                    base_slot = 4 + (entry_rel - 0x28) // 8
                                    n_sl = (op.size // 8) if op.size in (16, 32) else 1
                                    w_sl = op.size if op.size in (1, 2, 4, 8) else 8
                                    for ks_a in range(n_sl):
                                        if base_slot + ks_a < 16:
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


# --- from phase5_cfg_v15_lifter.py:inspect_callee_arity_v15 ---
def inspect_callee_arity_v15(
    pe_ctx: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
    *,
    include_extra_cs_xmm: bool = True,
) -> tuple[dict[int, str], list[int], list[int]]:
    """V14 isolated callee arity inspector with `__chkstk`-aware `s4..s15` and callee-saved XMM reads."""
    fcache_key = "__v15_full_ex__" if include_extra_cs_xmm else "__v15_full_noex__"
    fcache: dict[int, tuple[dict[int, str], list[int], list[int]]] = arity_cache.setdefault(fcache_key, {})
    if rva in fcache:
        return fcache[rva]

    slot_kinds_b, read_int_b, read_xmm_b = inspect_callee_arity_v15_base(pe_ctx, rva, arity_cache)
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
        for xi in _extra_callee_saved_xmm_reads_v11(pe_ctx, rva, arity_cache):
            if xi < 4 and xi not in ri_set and xi not in rx_set:
                rx_set.add(xi)
                slot_kinds.setdefault(xi, "v128")

    res = (slot_kinds, sorted(ri_set), sorted(rx_set))
    fcache[rva] = res
    return res


# --- from phase5_cfg_v5_lifter.py:inspect_callee_arity_v5 ---
def inspect_callee_arity_v5(
    pe: PeContext,
    rva: int,
    cache: dict[int, tuple[dict[int, str], list[int], list[int]]],
    _visiting: set[int] | None = None,
) -> tuple[dict[int, str], list[int], list[int]]:
    """Win64 callee ABI inspector fixing BMI/cvt write-only op0, 32-bit zero-ext, and scalar false deps."""
    if rva in cache:
        return cache[rva]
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
                cache[rva] = res
            return res
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = ({0: "u64", 1: "u64", 2: "u64", 3: "u64"}, [0, 1, 2, 3], [])
        if _visiting is None:
            cache[rva] = res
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
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v5(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                            elif ai >= 4 and rsp_off == 0:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    elif not is_direct and len(visiting) == 1 and not wgpr and not read_gpr_widths and rsp_off == 0:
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
                    if tgt == next(iter(get_chkstk_rvas()), -1):
                        i += 1
                        continue
                    if tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v5(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    for vg in CALLER_SAVED_GPRS:
                        wgpr[vg] = 8
                    for vx in range(6):
                        wxmm.add(vx)
                        xalias.pop(vx, None)
                    i += 1
                    continue

                is_zero = (
                    m in ("xor", "sub", "pxor", "vpxor", "xorps", "vxorps", "xorpd", "vxorpd")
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
                skip_op1_false_dep = (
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
                if m in ("div", "idiv") and wgpr.get("rdx", 0) < (ops[0].size if ops else 8):
                    _note_gpr_slot(1, ops[0].size if ops else 8)

                _NO_WRITE_OP0 = frozenset({
                    "cmp", "test", "bt",
                    "ucomiss", "vucomiss", "comiss", "vcomiss",
                    "ucomisd", "vucomisd", "comisd", "vcomisd",
                    "ptest", "vptest", "vtestps", "vtestpd",
                })
                if m not in _NO_WRITE_OP0 and ops and ops[0].type == X86_OP_REG:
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

                if nxt in block_in:
                    queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
                    break
                i += 1

        slot_kinds: dict[int, str] = {}
        read_int_list = sorted(read_gpr_widths)
        for ai in read_int_list:
            slot_kinds[ai] = _W_TO_INT_KIND.get(read_gpr_widths[ai], "u64")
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
        cache[rva] = res
    return res


# --- from phase5_cfg_v5_lifter.py:_RetryForceXmmCallee ---
class _RetryForceXmmCallee(Exception):
    pass


# --- from phase5_cfg_v5_lifter.py:_merge_w_dicts ---
def _merge_w_dicts(w_dicts: list[dict[Any, int]]) -> dict[Any, int]:
    if not w_dicts:
        return {}
    if len(w_dicts) == 1:
        return dict(w_dicts[0])
    out: dict[Any, int] = {}
    common_keys = set(w_dicts[0].keys())
    for wd in w_dicts[1:]:
        common_keys &= wd.keys()
    for k in common_keys:
        out[k] = min(wd[k] for wd in w_dicts)
    return out


# --- from phase5_cfg_v5_lifter.py:_peek_stk_off ---
def _peek_stk_off(st: _BlockFlowState, ins: Any, op: Any) -> int | None:
    if op.type != X86_OP_MEM or op.mem.segment != 0 or op.mem.index != 0 or op.mem.base == 0:
        return None
    bn = ins.reg_name(op.mem.base)
    ent = GPR_TABLE.get(bn)
    if ent is None or ent[0] not in st.stk_alias:
        return None
    return st.stk_alias[ent[0]] + int(op.mem.disp)


# --- from phase5_cfg_v8_lifter.py:_RetrySelfSig ---
class _RetrySelfSig(Exception):
    def __init__(self, param_kinds: list[str], ret_is_xmm: bool):
        super().__init__("retry_self_sig")
        self.param_kinds = list(param_kinds)
        self.ret_is_xmm = bool(ret_is_xmm)


# --- from phase5_cfg_v8_lifter.py:_RetryEntryXmm ---
class _RetryEntryXmm(Exception):
    def __init__(self, xmm_slots: set[int]):
        super().__init__("retry_entry_xmm")
        self.xmm_slots = set(xmm_slots)


# --- from phase5_cfg_v8_lifter.py:inspect_callee_arity_v8 ---
def inspect_callee_arity_v8(
    pe: PeContext,
    rva: int,
    cache: dict[Any, Any],
) -> tuple[dict[int, str], list[int], list[int]]:
    """Combine `inspect_callee_arity_v5` (clean `0..3` + XMM) with `_inspect_callee_arity_v3` (`s4..s15`)."""
    v8_key = ("v8", rva)
    if v8_key in cache:
        return cache[v8_key]
    sk5, ri5, rx5 = inspect_callee_arity_v5(pe, rva, cache)
    iat_name = _resolve_iat_thunk(pe, rva)
    if iat_name is not None:
        res = (dict(sk5), list(ri5), list(rx5))
        cache[v8_key] = res
        return res
    sk3, ri3, _rx3 = _inspect_callee_arity_v3(pe, rva, cache)
    slot_kinds = dict(sk5)
    ri_set = set(ri5)
    for ai in ri3:
        if 4 <= ai < 16:
            ri_set.add(ai)
            k3 = sk3.get(ai, "u64")
            k5 = slot_kinds.get(ai)
            if k5 is None:
                slot_kinds[ai] = k3
            elif _INT_KIND_TO_W.get(k3, 8) > _INT_KIND_TO_W.get(k5, 8):
                slot_kinds[ai] = k3
    res = (slot_kinds, sorted(ri_set), list(rx5))
    cache[v8_key] = res
    return res


# --- from phase5_cfg_v9_lifter.py:_join_xmm_w ---
def _join_xmm_w(vals: list[int]) -> int:
    """Monotone height-2 diamond join (0 < {1, 2} < 3) for XMM width tracking."""
    nz = {v for v in vals if v != 0}
    if not nz:
        return 0
    if len(nz) == 1:
        return next(iter(nz))
    return 3


# --- from phase5_cfg_v9_lifter.py:_merge_xmm_w_dicts ---
def _merge_xmm_w_dicts(w_dicts: list[dict[int, int]]) -> dict[int, int]:
    """Conservative monotone join for XMM arg widths (0=zero, 1=f32, 2=f64, 3=f128)."""
    if not w_dicts:
        return {}
    if len(w_dicts) == 1:
        return dict(w_dicts[0])
    out: dict[int, int] = {}
    all_keys: set[int] = set()
    for wd in w_dicts:
        all_keys.update(wd.keys())
    for k in all_keys:
        out[k] = _join_xmm_w([wd.get(k, 3) for wd in w_dicts])
    return out


# --- from phase5_dag_lifter.py:inspect_callee_arity_v2 ---
def inspect_callee_arity_v2(
    pe: PeContext,
    rva: int,
    cache: dict[int, tuple[dict[int, str], list[int], list[int]]],
    _visiting: set[int] | None = None,
) -> tuple[dict[int, str], list[int], list[int]]:
    """CFG-aware Win64 callee ABI inspector returning (slot_kinds, read_int_slots, read_xmm_slots)."""
    if rva in cache:
        return cache[rva]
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
                cache[rva] = res
            return res
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = ({0: "u64", 1: "u64", 2: "u64", 3: "u64"}, [0, 1, 2, 3], [])
        if _visiting is None:
            cache[rva] = res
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

        def _note_gpr_slot(ai: int, w: int) -> None:
            cw = 1 if w <= 1 else (2 if w == 2 else (4 if w <= 4 else 8))
            if cw > read_gpr_widths.get(ai, 0):
                read_gpr_widths[ai] = cw

        # Queue of (start_rva, rsp_off, written_gpr_w, written_xmm, xmm_alias)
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
                # Re-merge: intersect defined regs; re-walk only if intersection shrank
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
                        p64 = GPR_TABLE[rn][0]
                        wgpr[p64] = 8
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
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v2(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                            elif ai >= 4 and rsp_off == 0:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    elif not is_direct and len(visiting) == 1 and not wgpr and not read_gpr_widths and rsp_off == 0:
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
                    if tgt == next(iter(get_chkstk_rvas()), -1):
                        i += 1
                        continue
                    if tgt is not None and not (rva <= tgt < rva + sz) and len(visiting) <= 3:
                        sub_sk, sub_ri, sub_rx = inspect_callee_arity_v2(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            w_req = _INT_KIND_TO_W.get(sub_sk.get(ai, "u64"), 8)
                            if ai < 4 and wgpr.get(_ARG_GPR_ORDER_4[ai], 0) < w_req:
                                _note_gpr_slot(ai, w_req)
                        for xi in sub_rx:
                            if xi not in wxmm:
                                read_xmm_kinds.setdefault(xi, set()).add(sub_sk.get(xi, "v128"))
                    # Win64 volatile registers are clobbered after a call!
                    for vg in CALLER_SAVED_GPRS:
                        wgpr[vg] = 8
                    for vx in range(6):
                        wxmm.add(vx)
                        xalias.pop(vx, None)
                    i += 1
                    continue

                is_zero = (
                    m in ("xor", "sub", "pxor", "vpxor", "xorps", "vxorps", "xorpd", "vxorpd")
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
                    or m.startswith("set")
                    or (
                        m in ("movss", "vmovss", "movsd", "vmovsd")
                        and len(ops) == 2
                        and ops[0].type == X86_OP_REG
                        and ops[1].type == X86_OP_MEM
                    )
                )
                skip_op1_false_dep = (
                    m in _SCALAR_FALSE_DEP_OP1_MNEMS
                    and len(ops) >= 3
                    and ops[0].type == X86_OP_REG
                    and ops[1].type == X86_OP_REG
                    and ops[0].reg == ops[1].reg
                    and (_reg_xmm_idx(ins.reg_name(ops[1].reg)) not in wxmm)
                )

                # Track simple XMM reg copy `movaps/vmovaps/movups/vmovups xmmD, xmmS` before recording read kind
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

                # Implicit rdx read on mulx / div / idiv
                if m == "mulx" and wgpr.get("rdx", 0) < (ops[0].size if ops else 8):
                    _note_gpr_slot(1, ops[0].size if ops else 8)
                if m in ("div", "idiv") and wgpr.get("rdx", 0) < (ops[0].size if ops else 8):
                    _note_gpr_slot(1, ops[0].size if ops else 8)

                # Mark overwritten op0 (and mulx op1) — skip compare/test instructions that do not overwrite op0
                _NO_WRITE_OP0 = frozenset({
                    "cmp", "test", "bt",
                    "ucomiss", "vucomiss", "comiss", "vcomiss",
                    "ucomisd", "vucomisd", "comisd", "vcomisd",
                    "ptest", "vptest", "vtestps", "vtestpd",
                })
                if m not in _NO_WRITE_OP0 and ops and ops[0].type == X86_OP_REG:
                    rn0 = ins.reg_name(ops[0].reg)
                    if rn0 in GPR_TABLE:
                        p64, rw, mode, _ = GPR_TABLE[rn0]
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

                if nxt in block_in:
                    queue.append((nxt, rsp_off, dict(wgpr), set(wxmm), dict(xalias)))
                    break
                i += 1

        slot_kinds: dict[int, str] = {}
        read_int_list = sorted(read_gpr_widths)
        for ai in read_int_list:
            slot_kinds[ai] = _W_TO_INT_KIND.get(read_gpr_widths[ai], "u64")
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
        cache[rva] = res
    return res


# --- from phase5_dag_lifter.py:BasicBlock ---
@dataclass
class BasicBlock:
    start_rva: int
    insns: list[Any] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)
    tail_target_rva: int | None = None
    ends_ret: bool = False


# --- from phase5_dag_lifter.py:DagLiftedFunc ---
@dataclass
class DagLiftedFunc:
    rva: int
    size: int
    symbol: str
    ret_kind: str  # 'u64' | 'xmm0_bits'
    param_kinds: list[str]  # length 0..8, elements 'u64' | 'f32' | 'f64' | 'f128'
    used_gprs: list[str]
    used_xmms: list[int]
    uses_flags: bool
    frame_lo: int
    frame_bytes: int
    deref_args: dict[int, tuple[int, int]]
    read_globals: dict[int, tuple[int, bool]]
    # crva -> (param_kinds_tuple, ret_is_xmm)
    ext_callees: dict[int, tuple[tuple[str, ...], bool]]
    referenced_labels: set[int]
    entry_stack_arg_offs: list[tuple[int, int]]  # (param_idx, stk_off)
    block_stmts: list[tuple[int, list[str]]]
    branch_count: int = 0
    cmp_arg_imms: list[tuple[int, int]] = field(default_factory=list)
    cmp_mem_imms: list[tuple[int, int, int, int]] = field(default_factory=list)
    cmp_other_imms: list[int] = field(default_factory=list)
    used_ymms: list[int] = field(default_factory=list)
    stack_reloc: tuple[int, int] | None = None
    post_call_out_masks: dict[int, tuple[int, int]] = field(default_factory=dict)
    ext_arg_masks: dict[int, tuple[int, int]] = field(default_factory=dict)
    v2: bool = False


# --- from phase5_dag_lifter.py:_BlockFlowState ---
@dataclass
class _BlockFlowState:
    sp_off: int
    stk_alias: dict[str, int]
    arg_alias: dict[str, int]
    tainted_regs: set[str]
    tainted_stk: set[int]
    defined_gprs: set[str]
    defined_xmms: set[int]
    defined_stk: set[int]
    flags_def: bool
    stk_slot_alias: dict[int, int] = field(default_factory=dict)
    xmm_arg_alias: dict[int, int] = field(default_factory=dict)
    arg_slot_alias: dict[int, int] = field(default_factory=dict)
    clobbered_gprs: set[str] = field(default_factory=set)
    clobbered_xmms: set[int] = field(default_factory=set)


# --- from phase5_dag_lifter.py:_merge_flow_states ---
def _merge_flow_states(states: list[_BlockFlowState]) -> _BlockFlowState:
    sp0 = states[0].sp_off
    for st in states[1:]:
        if st.sp_off != sp0:
            raise LiftError("mismatched_sp_off")
    aliases = {
        k: v for k, v in states[0].stk_alias.items()
        if all(st.stk_alias.get(k) == v for st in states[1:])
    }
    arg_al = {
        k: v for k, v in states[0].arg_alias.items()
        if all(st.arg_alias.get(k) == v for st in states[1:])
    }
    slot_al = {
        k: v for k, v in states[0].stk_slot_alias.items()
        if all(st.stk_slot_alias.get(k) == v for st in states[1:])
    }
    xmm_al = {
        k: v for k, v in states[0].xmm_arg_alias.items()
        if all(st.xmm_arg_alias.get(k) == v for st in states[1:])
    }
    arg_slot_al = {
        k: v for k, v in states[0].arg_slot_alias.items()
        if all(st.arg_slot_alias.get(k) == v for st in states[1:])
    }
    taint_r: set[str] = set()
    taint_s: set[int] = set()
    clob_g: set[str] = set()
    clob_x: set[int] = set()
    def_g = set(states[0].defined_gprs)
    def_x = set(states[0].defined_xmms)
    def_s = set(states[0].defined_stk)
    fl_def = all(st.flags_def for st in states)
    for st in states:
        taint_r |= st.tainted_regs
        taint_s |= st.tainted_stk
        clob_g |= st.clobbered_gprs
        clob_x |= st.clobbered_xmms
        def_g &= st.defined_gprs
        def_x &= st.defined_xmms
        def_s &= st.defined_stk
    aliases["rsp"] = sp0
    return _BlockFlowState(
        sp0, aliases, arg_al, taint_r, taint_s, def_g, def_x, def_s, fl_def,
        slot_al, xmm_al, arg_slot_al, clob_g, clob_x,
    )


# --- from phase5_dag_lifter.py:_merge_ext_sigs ---
def _merge_ext_sigs(dfs: list[DagLiftedFunc]) -> dict[int, tuple[tuple[str, ...], bool]] | None:
    ext: dict[int, tuple[tuple[str, ...], bool]] = {}
    for df in dfs:
        for cr, (pks, rx) in df.ext_callees.items():
            if cr not in ext:
                ext[cr] = (pks, rx)
            else:
                opks, orx = ext[cr]
                if orx != rx:
                    return None
                n_s = max(len(opks), len(pks))
                merged_p: list[str] = []
                for k in range(n_s):
                    a = opks[k] if k < len(opks) else None
                    b = pks[k] if k < len(pks) else None
                    if a is not None and b is not None and a != b:
                        if a in _INT_KIND_TO_W and b in _INT_KIND_TO_W:
                            merged_p.append(a if _INT_KIND_TO_W[a] >= _INT_KIND_TO_W[b] else b)
                        else:
                            return None
                    else:
                        merged_p.append(a or b or "u64")
                ext[cr] = (tuple(merged_p), rx)
    return ext


# --- from phase5_loop_lifter.py:_state_sig ---
def _state_sig(st: _BlockFlowState) -> tuple[Any, ...]:
    return (
        st.sp_off,
        tuple(sorted(st.stk_alias.items())),
        tuple(sorted(st.arg_alias.items())),
        frozenset(st.tainted_regs),
        frozenset(st.tainted_stk),
        frozenset(st.defined_gprs),
        frozenset(st.defined_xmms),
        frozenset(st.defined_stk),
        st.flags_def,
        tuple(sorted(st.stk_slot_alias.items())),
        tuple(sorted(st.xmm_arg_alias.items())),
        tuple(sorted(st.arg_slot_alias.items())),
        frozenset(st.clobbered_gprs),
        frozenset(st.clobbered_xmms),
    )


# --- from phase5_loop_lifter.py:_clone_flow_state ---
def _clone_flow_state(st: _BlockFlowState) -> _BlockFlowState:
    return _BlockFlowState(
        st.sp_off,
        dict(st.stk_alias),
        dict(st.arg_alias),
        set(st.tainted_regs),
        set(st.tainted_stk),
        set(st.defined_gprs),
        set(st.defined_xmms),
        set(st.defined_stk),
        st.flags_def,
        dict(st.stk_slot_alias),
        dict(st.xmm_arg_alias),
        dict(st.arg_slot_alias),
        set(st.clobbered_gprs),
        set(st.clobbered_xmms),
    )


# --- from phase5_straightline.py:inspect_callee_arity ---
def inspect_callee_arity(
    pe: PeContext,
    rva: int,
    cache: dict[int, tuple[int, int, list[int], list[int]]],
    _visiting: set[int] | None = None,
) -> tuple[int, int, list[int], list[int]]:
    """Inspect a direct callee's entry reads to estimate (min_int_args, min_xmm_args, read_int_list, read_xmm_list)."""
    if rva in cache:
        return cache[rva]
    visiting = _visiting if _visiting is not None else set()
    if rva in visiting:
        return (0, 0, [], [])
    sz = pe.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = (4, 0, [0, 1, 2, 3], [])
        if _visiting is None:
            cache[rva] = res
        return res

    visiting.add(rva)
    try:
        insns = pe.disasm(rva, min(sz, 512))
        written_gpr_w: dict[str, int] = {}
        read_gprs: set[int] = set()
        written_xmm: set[str] = set()
        read_xmms: set[int] = set()
        rsp_off = 0
        seen_jcc = False
        for ins in insns:
            m = ins.mnemonic
            if m == "push" and ins.operands and ins.operands[0].type == X86_OP_REG:
                rsp_off -= 8
                continue
            if m == "sub" and len(ins.operands) == 2 and ins.operands[0].type == X86_OP_REG:
                rn = ins.reg_name(ins.operands[0].reg)
                if rn == "rsp" and ins.operands[1].type == X86_OP_IMM:
                    rsp_off -= int(ins.operands[1].imm)
                    continue
            if m == "ret" and not seen_jcc:
                break
            if m in ("call", "jmp"):
                is_direct = bool(ins.operands and ins.operands[0].type == X86_OP_IMM)
                tgt = pe.rip_target(ins) if is_direct else None
                if m == "call" and tgt == next(iter(get_chkstk_rvas()), -1):
                    continue
                if tgt is not None and not (rva <= tgt < rva + sz):
                    if len(visiting) <= 3:
                        sub_ni, sub_nx, sub_ri, sub_rx = inspect_callee_arity(pe, tgt, cache, visiting)
                        for ai in sub_ri:
                            if ai >= 4 or written_gpr_w.get(_ARG_GPR_ORDER[ai], 0) < 8:
                                read_gprs.add(ai)
                        for xi in sub_rx:
                            if f"xmm{xi}" not in written_xmm:
                                read_xmms.add(xi)
                elif m == "jmp" and not is_direct and len(visiting) == 1 and len(written_gpr_w) == 0 and len(read_gprs) == 0 and rsp_off == 0 and not seen_jcc:
                    # Pure top-level IAT tail thunk `jmp [rip+...]`: conservatively preserve up to 4 int args
                    read_gprs.update((0, 1, 2, 3))
                break
            if m in _JCC_MNEMS:
                seen_jcc = True
                continue

            ops = ins.operands
            is_zero_idiom = (
                m in _ZERO_IDIOM_MNEMS
                and (
                    (len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg)
                    or (len(ops) == 3 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg)
                )
            )
            if not is_zero_idiom:
                for oidx, op in enumerate(ops):
                    if op.type == X86_OP_MEM:
                        bname = ins.reg_name(op.mem.base) if op.mem.base else ""
                        iname = ins.reg_name(op.mem.index) if op.mem.index else ""
                        for rn in (bname, iname):
                            if rn in _GPR_INFO:
                                p64, rw, mode = _GPR_INFO[rn]
                                req_w = 8 if (rw >= 4 or mode == "full") else rw
                                if p64 in _ARG_GPR_SET and written_gpr_w.get(p64, 0) < req_w:
                                    read_gprs.add(_ARG_GPR_ORDER.index(p64))
                        if bname == "rsp" and not iname:
                            entry_rel = op.mem.disp + rsp_off
                            if 0x28 <= entry_rel <= 0x40 and (entry_rel - 0x28) % 8 == 0:
                                read_gprs.add(4 + (entry_rel - 0x28) // 8)
                    elif op.type == X86_OP_REG:
                        rn = ins.reg_name(op.reg)
                        is_write_only = (oidx == 0 and (m in _WRITE_ONLY_OP0 or m.startswith("set")))
                        if not is_write_only:
                            if rn in _GPR_INFO:
                                p64, rw, _ = _GPR_INFO[rn]
                                if p64 in _ARG_GPR_SET and written_gpr_w.get(p64, 0) < rw:
                                    read_gprs.add(_ARG_GPR_ORDER.index(p64))
                            elif rn in _XMM_NAMES:
                                xr = _XMM_NAMES[rn][0]
                                xi = int(xr[3:])
                                if xi < 4 and xr not in written_xmm:
                                    read_xmms.add(xi)

            # Mark overwritten regs (operand 0)
            if ops and ops[0].type == X86_OP_REG:
                rn = ins.reg_name(ops[0].reg)
                if rn in _GPR_INFO:
                    p64, width, mode = _GPR_INFO[rn]
                    nw = 8 if (width >= 4 or mode == "full") else width
                    written_gpr_w[p64] = max(written_gpr_w.get(p64, 0), nw)
                elif rn in _XMM_NAMES:
                    written_xmm.add(_XMM_NAMES[rn][0])

        ni = (max(read_gprs) + 1) if read_gprs else 0
        nx = (max(read_xmms) + 1) if read_xmms else 0
        res = (ni, nx, sorted(read_gprs), sorted(read_xmms))
    finally:
        visiting.discard(rva)
    if _visiting is None:
        cache[rva] = res
    return res


# --- from phase5_straightline.py:LiftError ---
class LiftError(Exception):
    pass


# --- from verify_smt_cfg_v10.py:_extra_callee_saved_xmm_reads ---
def _extra_callee_saved_xmm_reads(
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
                _, _, sub_rx = inspect_callee_arity_v2(pe_ctx, tgt, arity_cache)
                sub_ext = _extra_callee_saved_xmm_reads(pe_ctx, tgt, arity_cache, depth + 1, seen)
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


# --- from verify_smt_cfg_v12.py:inspect_callee_arity_v11_base ---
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


# --- from verify_smt_cfg_v12.py:_extra_callee_saved_xmm_reads_v11 ---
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


# --- from verify_smt_cfg_v12.py:inspect_callee_arity_v11 ---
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


# --- from verify_smt_cfg_v8.py:_inspect_callee_arity_v3 ---
def _inspect_callee_arity_v3(
    pe_ctx: PeContext,
    rva: int,
    arity_cache: dict[Any, Any],
) -> tuple[dict[int, str], list[int], list[int]]:
    """Extend `inspect_callee_arity_v2` with `rbp`-frame and `[rsp+disp]` (`s4+`) detection."""
    v3_key = ("v3", rva)
    if v3_key in arity_cache:
        return arity_cache[v3_key]
    slot_kinds_v2, read_int_v2, read_xmm_v2 = inspect_callee_arity_v2(pe_ctx, rva, arity_cache)
    sz = pe_ctx.fn_sizes.get(rva, 0)
    if sz <= 0:
        res = (dict(slot_kinds_v2), list(read_int_v2), list(read_xmm_v2))
        arity_cache[v3_key] = res
        return res

    extra_slots: dict[int, int] = {}
    insns = pe_ctx.disasm(rva, min(sz, 1024))
    rsp_off = 0
    rbp_off: int | None = None
    rsp_aligned = False
    for ins in insns[:80]:
        m = ins.mnemonic
        ops = ins.operands
        if m in ("ret", "int3", "ud2", "jmp"):
            break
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
        if m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp" and ops[1].type == X86_OP_IMM:
            if not rsp_aligned:
                d = int(ops[1].imm)
                rsp_off = (rsp_off - d) if m == "sub" else (rsp_off + d)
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
                elif bname == "rsp" and not rsp_aligned:
                    er = op.mem.disp + rsp_off
                    if 0x48 <= er <= 0x80 and (er - 0x28) % 8 == 0:
                        entry_rel = er
                if entry_rel is not None:
                    sl = 4 + (entry_rel - 0x28) // 8
                    w = op.size if op.size in (1, 2, 4, 8) else 8
                    if w > extra_slots.get(sl, 0):
                        extra_slots[sl] = w
        if m not in ("cmp", "test", "bt") and ops and ops[0].type == X86_OP_REG:
            if ins.reg_name(ops[0].reg) in ("rbp", "ebp", "bp", "bpl"):
                rbp_off = None

    slot_kinds = dict(slot_kinds_v2)
    ri_set = set(read_int_v2)
    w_map = {1: "u8", 2: "u16", 4: "u32", 8: "u64"}
    for sl, w in extra_slots.items():
        if sl not in ri_set:
            ri_set.add(sl)
            slot_kinds[sl] = w_map.get(w, "u64")
    res = (slot_kinds, sorted(ri_set), list(read_xmm_v2))
    arity_cache[v3_key] = res
    return res


__all__ = ['annotations', 'Counter', 'defaultdict', 'deque', 'ProcessPoolExecutor', 'ThreadPoolExecutor', 'as_completed', 'dataclass', 'field', 'Path', 'Any', 'Callable', 'CS_ARCH_X86', 'CS_MODE_64', 'Cs', 'X86_OP_IMM', 'X86_OP_MEM', 'X86_OP_REG', 'X86_REG_GS', 'X86_REG_RIP', 'DEFAULT_MXCSR_OR', 'RUNTIME_INCLUDE_DIR', 'get_active_config', '_cfg_chkstk_rvas', 'get_default_db', 'get_sandbox_layout', 'StagedLedger', 'MutantSpec', 'generate_auto_mutants', 'MOCK_SLOT_STRIDE', 'PeContext', 'RelocatedCoff', 'Win64Double', 'Win64Float', 'Win64Mock', 'Win64MockV2', 'Win64Sandbox', 'Win64Vec4f', 'check_norm_asm_match', 'compile_win64_obj', 'diff_win64_fast', 'is_writable_rva', 'parse_and_relocate_coff', 'pe_func_sha256', 'rva_to_off', '_STUB_MEMCPY', '_STUB_MEMSET', '_get_pe_iat_map', '_get_pe_tls_index_rva', 'Win64SandboxV4', 'Win64SandboxV3', 'Win64RosettaSandboxV2', 'Win64RosettaSandbox', 'diff_win64_fast_v2', 'diff_win64_fast_v1', 'VERIFIED_STATUSES', '_CfgPeProxy', 'inspect_callee_arity_v3', '_callee_returns_xmm0', 'inspect_callee_arity_v10', 'inspect_callee_arity_v15_base', 'inspect_callee_arity_v15', 'inspect_callee_arity_v5', '_RetryForceXmmCallee', '_merge_w_dicts', '_peek_stk_off', '_RetrySelfSig', '_RetryEntryXmm', 'inspect_callee_arity_v8', '_join_xmm_w', '_merge_xmm_w_dicts', 'inspect_callee_arity_v2', 'BasicBlock', 'DagLiftedFunc', '_BlockFlowState', '_merge_flow_states', '_merge_ext_sigs', '_state_sig', '_clone_flow_state', 'inspect_callee_arity', 'LiftError', '_extra_callee_saved_xmm_reads', 'inspect_callee_arity_v11_base', '_extra_callee_saved_xmm_reads_v11', 'inspect_callee_arity_v11', '_inspect_callee_arity_v3']
