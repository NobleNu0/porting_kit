"""x64match.support.seeding (auto-extracted & refactored support layer)."""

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
from x64match.support.cfg_types import *


# --- from phase5_adaptive_seeder.py:_V5_SEED_CS ---
_V5_SEED_CS = Cs(CS_ARCH_X86, CS_MODE_64)
_V5_SEED_CS.detail = True


# --- from phase5_adaptive_seeder.py:_VOLATILE_CANON_GPRS ---
_VOLATILE_CANON_GPRS: frozenset[str] = frozenset({"rax", "rcx", "rdx", "r8", "r9", "r10", "r11"})


# --- from phase5_adaptive_seeder.py:_GPR_LOAD_MNEMS ---
_GPR_LOAD_MNEMS: frozenset[str] = frozenset({"mov", "movzx", "movsx", "movsxd"})


# --- from phase5_adaptive_seeder.py:_FP_MEM_MNEMS ---
_FP_MEM_MNEMS: frozenset[str] = frozenset({
    "movss", "vmovss", "movsd", "vmovsd",
    "ucomiss", "vucomiss", "comiss", "vcomiss",
    "ucomisd", "vucomisd", "comisd", "vcomisd",
    "addss", "vaddss", "subss", "vsubss", "mulss", "vmulss", "divss", "vdivss",
    "minss", "vminss", "maxss", "vmaxss",
    "addsd", "vaddsd", "subsd", "vsubsd", "mulsd", "vmulsd", "divsd", "vdivsd",
})


# --- from phase5_adaptive_seeder.py:_HANDLE_MASK_CONSTS ---
_HANDLE_MASK_CONSTS: frozenset[int] = frozenset({0x1FFFF, 0xFFFF, 0x7FE0000, 0xFFFE0000, 0x3FFFF, 0x7FFFF})


# --- from phase5_adaptive_seeder.py:_NODE_PRE ---
_NODE_PRE = 0x200


# --- from phase5_adaptive_seeder.py:_ARG_SLOT_BASE ---
_ARG_SLOT_BASE = get_heap_base() + 0x100000


# --- from phase5_adaptive_seeder.py:_ARG_SLOT_STRIDE ---
_ARG_SLOT_STRIDE = 0x100000


# --- from phase5_adaptive_seeder.py:_ARG_MAX_POS ---
_ARG_MAX_POS = 0xC0000


# --- from phase5_adaptive_seeder.py:_SIGNED_JCCS ---
_SIGNED_JCCS: frozenset[str] = frozenset({"js", "jns", "jl", "jle", "jg", "jge"})


# --- from phase5_adaptive_seeder.py:_FP_UCOMI_MNEMS ---
_FP_UCOMI_MNEMS: frozenset[str] = frozenset({
    "ucomiss", "vucomiss", "comiss", "vcomiss",
    "ucomisd", "vucomisd", "comisd", "vcomisd",
})


# --- from phase5_adaptive_seeder.py:_HD_F32 ---
_HD_F32: tuple[int, ...] = (
    0x3F253751, 0x3FB31965, 0x40172943, 0x3E954127,
    0x3F6D532B, 0x404B311D, 0x3ED72563, 0x3F914739,
)


# --- from phase5_adaptive_seeder.py:_HD_F32_NEG ---
_HD_F32_NEG: tuple[int, ...] = (
    0x3FA71D3B, 0x3EE3594D, 0x4029351F, 0x3F412B73,
    0x3F896157, 0x405D136B, 0x3EB54921, 0x3FD32745,
)


# --- from phase5_adaptive_seeder.py:_reg_canon_gpr ---
def _reg_canon_gpr(ins: Any, reg_id: int) -> str | None:
    if not reg_id:
        return None
    rn = ins.reg_name(reg_id)
    ent = GPR_TABLE.get(rn)
    return ent[0] if ent else None


# --- from phase5_adaptive_seeder.py:_reg_width ---
def _reg_width(ins: Any, reg_id: int) -> int:
    if not reg_id:
        return 8
    rn = ins.reg_name(reg_id)
    ent = GPR_TABLE.get(rn)
    return int(ent[1]) if ent else 8


# --- from phase5_adaptive_seeder.py:_mask_val ---
def _mask_val(val: int, width: int) -> int:
    w = max(1, min(8, int(width)))
    return int(val) & ((1 << (w * 8)) - 1)


# --- from phase5_adaptive_seeder.py:_cmp_vals_for_imm ---
def _cmp_vals_for_imm(imm: int, width: int, *, is_test: bool) -> list[int]:
    m = (1 << (max(1, min(8, width)) * 8)) - 1
    u = imm & m
    vals = [0, u, (~u) & m] if is_test else [u, (u - 1) & m, (u + 1) & m]
    out: list[int] = []
    for v in vals:
        if v not in out:
            out.append(v)
    return out


# --- from phase5_adaptive_seeder.py:_append_seed_vals ---
def _append_seed_vals(store: dict[Any, list[int]], key: Any, vals: list[int], width: int, max_vals: int = 5) -> None:
    m = (1 << (max(1, min(8, width)) * 8)) - 1
    cur = store.setdefault(key, [])
    for v in vals:
        mv = int(v) & m
        if mv not in cur and len(cur) < max_vals:
            cur.append(mv)


# --- from phase5_adaptive_seeder.py:_extract_hint_from_origin ---
def _extract_hint_from_origin(
    orig: tuple[Any, ...],
    vals: list[int],
    w: int,
    *,
    deref_hint_set: set[int] | None = None,
) -> dict[str, Any] | None:
    otag = orig[0]
    if otag == "arg":
        ai = int(orig[1])
        vs = ([0, 1] if (deref_hint_set and ai in deref_hint_set) else vals)
        return {"k": "arg", "ai": ai, "w": int(w), "vs": list(vs[:6])}
    if otag == "arg_field":
        _o, ai, fdisp, fw = orig
        ew = max(1, min(int(fw), int(w)))
        return {"k": "mem", "ai": int(ai), "d": int(fdisp), "w": ew, "vs": [_mask_val(v, ew) for v in vals[:6]]}
    if otag == "node":
        _o, ai, disp = orig
        return {"k": "mem", "ai": int(ai), "d": int(disp), "w": int(w), "vs": [_mask_val(v, w) for v in vals[:6]]}
    if otag in ("node2", "node_field"):
        fdisp = int(orig[1])
        ew = int(orig[2]) if otag == "node_field" else int(w)
        return {"k": "node", "d": fdisp, "w": ew, "vs": [_mask_val(v, ew) for v in vals[:6]]}
    if otag == "global":
        _o, grva, gw = orig
        ew = max(1, min(int(gw), int(w)))
        return {"k": "glob", "r": int(grva), "w": ew, "vs": [_mask_val(v, ew) for v in vals[:6]]}
    if otag == "call_ret":
        return {"k": "call", "r": int(orig[1]), "ix": 0, "vs": [int(v) for v in vals[:6]]}
    if otag == "call_field":
        _o, crva, fdisp, fw = orig
        return {"k": "node", "d": int(fdisp), "w": int(fw), "vs": [_mask_val(v, fw) for v in vals[:6]]}
    if otag in ("tls_field", "tls_ptr"):
        fdisp = int(orig[1])
        ew = int(orig[2]) if otag == "tls_field" else int(w)
        return {"k": "tls", "d": fdisp, "w": ew, "vs": [_mask_val(v, ew) for v in vals[:6]]}
    return None


# --- from phase5_adaptive_seeder.py:extract_v5_seeds ---
def extract_v5_seeds(
    pe: PeContext,
    rva: int,
    sz: int,
    df: DagLiftedFunc,
    *,
    jcc_rva_to_idx: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Rich static seed & layout extractor fixing field-load tracking, TLS, bt/cmp hints, and call-ret derefs."""
    off = pe.rva_to_off(rva)
    if off is None:
        return {}
    code = pe.exe[off : off + sz]
    insns = list(_V5_SEED_CS.disasm(code, get_image_base() + rva))
    if not insns:
        return {}

    end_r = rva + sz
    starts: set[int] = {rva}
    for i, ins in enumerate(insns):
        m = ins.mnemonic
        if m == "jmp" or m in JCC_MAP:
            ops = ins.operands
            if ops and ops[0].type == X86_OP_IMM:
                t = int(ops[0].imm) - get_image_base()
                if rva <= t < end_r:
                    starts.add(t)
            if m in JCC_MAP and i + 1 < len(insns):
                starts.add(insns[i + 1].address - get_image_base())
        elif m == "ret" and i + 1 < len(insns):
            starts.add(insns[i + 1].address - get_image_base())

    sorted_starts = sorted(starts)
    bb_insns: dict[int, list[Any]] = {}
    bb_succs: dict[int, list[int]] = {}
    for bi, bs in enumerate(sorted_starts):
        next_bs = sorted_starts[bi + 1] if bi + 1 < len(sorted_starts) else end_r
        lst = [ins for ins in insns if bs <= (ins.address - get_image_base()) < next_bs]
        bb_insns[bs] = lst
        succs: list[int] = []
        if lst:
            last = lst[-1]
            lm = last.mnemonic
            if lm == "jmp":
                if last.operands and last.operands[0].type == X86_OP_IMM:
                    t = int(last.operands[0].imm) - get_image_base()
                    if t in starts:
                        succs.append(t)
            elif lm in JCC_MAP:
                if last.operands and last.operands[0].type == X86_OP_IMM:
                    t = int(last.operands[0].imm) - get_image_base()
                    if t in starts:
                        succs.append(t)
                if bi + 1 < len(sorted_starts):
                    succs.append(sorted_starts[bi + 1])
            elif lm not in ("ret", "int3", "ud2"):
                if bi + 1 < len(sorted_starts):
                    succs.append(sorted_starts[bi + 1])
        bb_succs[bs] = succs

    deref_set = set(df.deref_args.keys())
    ptr_offs_set: set[tuple[int, int]] = set()
    node_ptr_offs_set: set[int] = set()
    scalar_offs_map: dict[tuple[int, int], int] = {}
    node_scalar_offs_map: dict[int, int] = {}
    float_offs_map: dict[tuple[int, int], int] = {}
    node_float_offs_map: dict[int, int] = {}
    all_arg_fields: dict[tuple[int, int], int] = {}
    all_node_fields: dict[int, int] = {}
    node_self_link_offs: set[int] = set()
    written_arg_offs: dict[tuple[int, int], int] = {}
    written_node_offs: dict[int, int] = {}
    eq_arg_cmps: list[list[Any]] = []
    call_ptr_rets: set[int] = set()
    ptr_globals: set[int] = set()

    tls_fields_map: dict[int, int] = {}
    tls_ptr_offs_set: set[int] = set()
    tls_cmps: dict[tuple[int, int], list[int]] = {}

    arg_cmps: dict[int, tuple[int, list[int]]] = {}
    mem_cmps: dict[tuple[int, int, int], list[int]] = {}
    node_cmps: dict[tuple[int, int], list[int]] = {}
    global_cmps: dict[tuple[int, int], list[int]] = {}
    call_flips: dict[int, tuple[bool, list[Any]]] = {}
    fp_consts: list[float] = []
    all_imms: list[int] = []
    br_hints: dict[str, dict[str, Any]] = {}
    has_handle_mask = False
    has_vpcmpeqb = False
    seq_br_idx = 0

    def _add_imm(v: int) -> None:
        uv = int(v) & 0xFFFFFFFFFFFFFFFF
        if uv not in all_imms and len(all_imms) < 36:
            all_imms.append(uv)

    def _deref_base_with_disp(bo: tuple[Any, ...] | None, disp: int) -> tuple[str, int, int] | None:
        """Resolve memory base origin + displacement into ('arg', ai, d) or ('node', 0, d) or None."""
        if bo is None:
            return None
        tag = bo[0]
        if tag == "arg":
            return ("arg", bo[1], disp)
        if tag == "arg_off":
            return ("arg", bo[1], bo[2] + disp)
        if tag == "node":
            ptr_offs_set.add((bo[1], bo[2]))
            return ("node", 0, disp)
        if tag == "node_off":
            ptr_offs_set.add((bo[1], bo[2]))
            return ("node", 0, bo[3] + disp)
        if tag == "node2":
            node_ptr_offs_set.add(bo[1])
            return ("node", 0, disp)
        if tag == "node2_off":
            node_ptr_offs_set.add(bo[1])
            return ("node", 0, bo[2] + disp)
        if tag == "call_ret":
            call_ptr_rets.add(bo[1])
            return ("node", 0, disp)
        if tag == "call_off":
            call_ptr_rets.add(bo[1])
            return ("node", 0, bo[2] + disp)
        if tag == "global" and bo[2] == 8:
            ptr_globals.add(bo[1])
            return ("node", 0, disp)
        if tag == "glob_off":
            ptr_globals.add(bo[1])
            return ("node", 0, bo[2] + disp)
        if tag == "tls_ptr":
            tls_ptr_offs_set.add(bo[1])
            return ("node", 0, disp)
        return None

    def _record_field_width(loc: tuple[str, Any, int] | None, w: int) -> None:
        if loc is None:
            return
        bw = max(1, min(8, int(w)))
        if loc[0] == "arg":
            key = (int(loc[1]), int(loc[2]))
            if abs(key[1]) <= _ARG_MAX_POS and len(all_arg_fields) < 48:
                all_arg_fields.setdefault(key, bw)
        else:
            d = int(loc[2])
            if -0x200 <= d <= 0x1D00 and len(all_node_fields) < 32:
                all_node_fields.setdefault(d, bw)

    def _record_origin_cmp(orig: tuple[Any, ...], w: int, cvals: list[int]) -> dict[str, Any] | None:
        otag = orig[0]
        if otag == "arg":
            ai = orig[1]
            prev_w, prev_vs = arg_cmps.get(ai, (w, []))
            merged_vs = list(prev_vs)
            for v in cvals:
                if v not in merged_vs and len(merged_vs) < 8:
                    merged_vs.append(v)
            arg_cmps[ai] = (max(prev_w, w), merged_vs)
        elif otag == "arg_field":
            _o, ai, fdisp, fw = orig
            ew = max(1, min(fw, w))
            _append_seed_vals(mem_cmps, (ai, fdisp, ew), cvals, ew, max_vals=6)
            scalar_offs_map.setdefault((ai, fdisp), ew)
        elif otag == "node":
            _o, ai, disp = orig
            _append_seed_vals(mem_cmps, (ai, disp, w), cvals, w, max_vals=6)
            scalar_offs_map.setdefault((ai, disp), w)
        elif otag in ("node2", "node_field"):
            fdisp = orig[1]
            ew = orig[2] if otag == "node_field" else w
            _append_seed_vals(node_cmps, (fdisp, ew), cvals, ew, max_vals=6)
            node_scalar_offs_map.setdefault(fdisp, ew)
        elif otag == "global":
            _o, grva, gw = orig
            _append_seed_vals(global_cmps, (grva, gw), cvals, gw, max_vals=6)
        elif otag == "call_ret":
            _o, crva = orig
            cur_cf = call_flips.get(crva, (False, []))
            vals_l = list(cur_cf[1])
            for v in cvals:
                if v not in vals_l and len(vals_l) < 6:
                    vals_l.append(v)
            call_flips[crva] = (False, vals_l)
        elif otag == "call_field":
            _o, crva, fdisp, fw = orig
            call_ptr_rets.add(crva)
            _append_seed_vals(node_cmps, (fdisp, fw), cvals, fw, max_vals=6)
            node_scalar_offs_map.setdefault(fdisp, fw)
        elif otag in ("tls_field", "tls_ptr"):
            fdisp = orig[1]
            ew = orig[2] if otag == "tls_field" else w
            tls_fields_map.setdefault(fdisp, ew)
            _append_seed_vals(tls_cmps, (fdisp, ew), cvals, ew, max_vals=6)
        return _extract_hint_from_origin(orig, cvals, w, deref_hint_set=deref_set)

    init_regs: dict[str, tuple[Any, ...]] = {
        "rcx": ("arg", 0),
        "rdx": ("arg", 1),
        "r8": ("arg", 2),
        "r9": ("arg", 3),
    }
    in_states: dict[int, dict[str, tuple[Any, ...]]] = {rva: dict(init_regs)}
    in_stk: dict[int, dict[int, tuple[Any, ...]]] = {rva: {}}
    in_xmm: dict[int, dict[int, tuple[Any, ...]]] = {rva: {}}
    in_flag_src: dict[int, dict[str, Any] | None] = {rva: None}
    q: deque[tuple[int, int]] = deque([(rva, 0)])
    visits: dict[int, int] = {}

    while q:
        bs, sp_rel = q.popleft()
        vc = visits.get(bs, 0)
        if vc >= 2:
            continue
        visits[bs] = vc + 1
        regs = dict(in_states.get(bs, {}))
        stk = dict(in_stk.get(bs, {}))
        xmm_orig = dict(in_xmm.get(bs, {}))
        last_flag_src = in_flag_src.get(bs)
        cur_sp = sp_rel
        lst = bb_insns.get(bs, [])

        for idx_i, ins in enumerate(lst):
            m = ins.mnemonic
            ops = ins.operands
            ir = ins.address - get_image_base()

            if m == "push":
                cur_sp -= 8
                if ops and ops[0].type == X86_OP_REG:
                    cg = _reg_canon_gpr(ins, ops[0].reg)
                    if cg and cg in regs:
                        stk[cur_sp] = regs[cg]
                continue
            if m == "pop":
                if ops and ops[0].type == X86_OP_REG:
                    cg = _reg_canon_gpr(ins, ops[0].reg)
                    if cg:
                        if cur_sp in stk:
                            regs[cg] = stk[cur_sp]
                        else:
                            regs.pop(cg, None)
                cur_sp += 8
                continue
            if m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and _reg_canon_gpr(ins, ops[0].reg) == "rsp" and ops[1].type == X86_OP_IMM:
                imm_v = int(ops[1].imm)
                cur_sp += (-imm_v if m == "sub" else imm_v)
                continue

            if m in JCC_MAP:
                bi_idx = jcc_rva_to_idx[ir] if (jcc_rva_to_idx is not None and ir in jcc_rva_to_idx) else seq_br_idx
                seq_br_idx += 1
                if last_flag_src is not None and str(bi_idx) not in br_hints:
                    hint = dict(last_flag_src)
                    if m in _SIGNED_JCCS and "vs" in hint and hint.get("ix", 0) == 0:
                        w_h = max(1, min(8, int(hint.get("w", 4))))
                        vs_h = list(hint["vs"])
                        for sv in (1 << (w_h * 8 - 1), (1 << (w_h * 8)) - 1):
                            if sv not in vs_h and len(vs_h) < 8:
                                vs_h.append(sv)
                        hint["vs"] = vs_h
                    br_hints[str(bi_idx)] = hint
                continue

            # Detect handle masks (`and reg, 0x1ffff`, `cmp reg, 0x1ffff`)
            if m in ("and", "cmp") and len(ops) == 2 and ops[1].type == X86_OP_IMM:
                uimm = int(ops[1].imm) & 0xFFFFFFFF
                if uimm in _HANDLE_MASK_CONSTS:
                    has_handle_mask = True

            if m in ("vpcmpeqb", "pcmpeqb"):
                has_vpcmpeqb = True

            # Record pointer dereferences from non-LEA memory operands + written field offsets
            if m != "lea":
                for op_i, op in enumerate(ops):
                    if op.type == X86_OP_MEM and op.mem.base:
                        bg = _reg_canon_gpr(ins, op.mem.base)
                        if bg and bg not in ("rsp", "rbp", "rip") and bg in regs:
                            bo_m = regs[bg]
                            if bo_m[0] == "tls_base":
                                td = int(op.mem.disp)
                                if 0 <= td <= 0xF000 and len(tls_fields_map) < 20:
                                    tls_fields_map.setdefault(td, max(1, min(8, int(op.size or 8))))
                            else:
                                loc = _deref_base_with_disp(bo_m, int(op.mem.disp))
                                _record_field_width(loc, int(op.size or 8))
                                if (
                                    op_i == 0
                                    and loc is not None
                                    and m not in (
                                        "cmp", "test", "bt", "prefetch", "prefetcht0", "prefetchnta",
                                        "ucomiss", "vucomiss", "comiss", "vcomiss",
                                        "ucomisd", "vucomisd", "comisd", "vcomisd",
                                    )
                                ):
                                    ww_op = max(1, min(16, int(op.size or 8)))
                                    if loc[0] == "arg":
                                        wk_a = (int(loc[1]), int(loc[2]))
                                        if abs(wk_a[1]) <= _ARG_MAX_POS and len(written_arg_offs) < 64:
                                            written_arg_offs[wk_a] = max(written_arg_offs.get(wk_a, 0), ww_op)
                                    else:
                                        wk_n = int(loc[2])
                                        if -0x200 <= wk_n <= 0x1D00 and len(written_node_offs) < 48:
                                            written_node_offs[wk_n] = max(written_node_offs.get(wk_n, 0), ww_op)

            # FP mem reads & rip FP constants & ucomi* branch hints
            if (
                m in ("movaps", "vmovaps", "movups", "vmovups", "movapd", "vmovapd", "movupd", "vmovupd")
                and len(ops) == 2
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_MEM
                and ops[1].mem.base
            ):
                dst_xn = ins.reg_name(ops[0].reg)
                if dst_xn.startswith("xmm"):
                    bg_vf = _reg_canon_gpr(ins, ops[1].mem.base)
                    bo_vf = regs.get(bg_vf) if bg_vf else None
                    loc_vf = _deref_base_with_disp(bo_vf, int(ops[1].mem.disp))
                    if loc_vf is not None:
                        used_as_fp = False
                        for nx in lst[idx_i + 1 : idx_i + 8]:
                            nm_x = nx.mnemonic
                            nops_x = nx.operands
                            if nm_x in ("call", "ret", "jmp") or nm_x in JCC_MAP:
                                break
                            if (
                                nm_x.endswith(("ps", "pd"))
                                and not any(t in nm_x for t in ("mov", "xor", "and", "or"))
                                and any(
                                    op_x.type == X86_OP_REG
                                    and nx.reg_name(op_x.reg) == dst_xn
                                    and (oi_x > 0 or ("fm" in nm_x) or ("fnm" in nm_x) or ("ucomi" in nm_x) or ("comi" in nm_x))
                                    for oi_x, op_x in enumerate(nops_x)
                                )
                            ):
                                used_as_fp = True
                                break
                            if (
                                nops_x
                                and nops_x[0].type == X86_OP_REG
                                and nx.reg_name(nops_x[0].reg) == dst_xn
                                and any(t in nm_x for t in ("mov", "xor"))
                            ):
                                break
                        if used_as_fp:
                            if loc_vf[0] == "arg":
                                float_offs_map.setdefault((loc_vf[1], loc_vf[2]), 16)
                            else:
                                node_float_offs_map.setdefault(loc_vf[2], 16)

            if m in _FP_MEM_MNEMS:
                rip_fv: float | None = None
                for op in ops:
                    if op.type == X86_OP_MEM:
                        bw = max(4, min(8, int(op.size or 4)))
                        if ins.reg_name(op.mem.base) == "rip":
                            grva = (ins.address + ins.size + op.mem.disp) - get_image_base()
                            raw = pe.read_bytes(grva, bw)
                            if len(raw) == bw:
                                fv = struct.unpack("<d" if bw == 8 else "<f", raw)[0]
                                if fv == fv and abs(fv) < 1e7:
                                    rip_fv = float(fv)
                                    for cval in (fv, round(fv + 0.5, 4), round(fv - 0.5, 4)):
                                        if cval not in fp_consts and len(fp_consts) < 10:
                                            fp_consts.append(cval)
                        elif op.mem.base:
                            bg = _reg_canon_gpr(ins, op.mem.base)
                            bo = regs.get(bg) if bg else None
                            loc = _deref_base_with_disp(bo, int(op.mem.disp))
                            if loc is not None:
                                if loc[0] == "arg":
                                    float_offs_map[(loc[1], loc[2])] = bw
                                else:
                                    node_float_offs_map[loc[2]] = bw
                if m in _FP_UCOMI_MNEMS and len(ops) == 2:
                    call_xi: int | None = None
                    for uo in ops:
                        if uo.type == X86_OP_REG:
                            urn = ins.reg_name(uo.reg)
                            if urn.startswith("xmm") and urn[3:].isdigit():
                                ux = int(urn[3:])
                                if ux in xmm_orig:
                                    call_xi = ux
                                    break
                    if call_xi is not None and xmm_orig[call_xi][0] == "call_ret":
                        cr_u = int(xmm_orig[call_xi][1])
                        fvs = [rip_fv, rip_fv + 0.5, rip_fv - 0.5, 0.0] if rip_fv is not None else [0.0, 1.0, -1.0]
                        last_flag_src = {"k": "call", "r": cr_u, "ix": 1, "vs": fvs}
                    elif rip_fv is not None:
                        last_flag_src = {"k": "fp", "vs": [rip_fv, rip_fv + 0.5, rip_fv - 0.5, 0.0, -rip_fv]}

            # Track comparisons / tests / bt & immediates + branch hints
            if m in ("cmp", "test", "bt") and len(ops) == 2:
                op0, op1 = ops[0], ops[1]
                w = max(1, min(8, int(op0.size or 4)))
                is_t = (m == "test")
                cvals: list[int] = []
                if m == "bt":
                    if op1.type == X86_OP_IMM:
                        bit_k = int(op1.imm) & 63
                        cvals = [0, 1 << bit_k]
                        _add_imm(1 << bit_k)
                    else:
                        cvals = [0, 1, 0xFF, _mask_val(-1, w)]
                elif op1.type == X86_OP_IMM:
                    imm_masked = _mask_val(int(op1.imm), w)
                    _add_imm(imm_masked)
                    if not is_t:
                        _add_imm(_mask_val(imm_masked - 1, w))
                        _add_imm(_mask_val(imm_masked + 1, w))
                    cvals = _cmp_vals_for_imm(int(op1.imm), w, is_test=is_t)
                elif is_t and op0.type == X86_OP_REG and op1.type == X86_OP_REG and _reg_canon_gpr(ins, op0.reg) == _reg_canon_gpr(ins, op1.reg):
                    cvals = [0, 1]
                else:
                    cvals = [0, 1, 2, 5, _mask_val(-1, w)]

                hint_cand: dict[str, Any] | None = None
                if cvals:
                    for side_op in (op0, op1):
                        if side_op.type == X86_OP_REG:
                            rg = _reg_canon_gpr(ins, side_op.reg)
                            orig = regs.get(rg) if rg else None
                            if orig is not None:
                                h0 = _record_origin_cmp(orig, w, cvals)
                                if hint_cand is None and h0 is not None:
                                    hint_cand = h0
                        elif side_op.type == X86_OP_MEM:
                            if side_op.mem.base and ins.reg_name(side_op.mem.base) == "rip":
                                grva = (ins.address + ins.size + side_op.mem.disp) - get_image_base()
                                _append_seed_vals(global_cmps, (grva, w), cvals, w, max_vals=6)
                                if hint_cand is None:
                                    hint_cand = {"k": "glob", "r": grva, "w": w, "vs": cvals[:6]}
                            elif side_op.mem.base:
                                bg = _reg_canon_gpr(ins, side_op.mem.base)
                                bo_m = regs.get(bg) if bg else None
                                if bo_m is not None and bo_m[0] == "tls_base":
                                    td = int(side_op.mem.disp)
                                    if 0 <= td <= 0xF000:
                                        tls_fields_map.setdefault(td, w)
                                        _append_seed_vals(tls_cmps, (td, w), cvals, w, max_vals=6)
                                        if hint_cand is None:
                                            hint_cand = {"k": "tls", "d": td, "w": w, "vs": cvals[:6]}
                                else:
                                    loc = _deref_base_with_disp(bo_m, int(side_op.mem.disp))
                                    if loc is not None:
                                        if loc[0] == "arg":
                                            _append_seed_vals(mem_cmps, (loc[1], loc[2], w), cvals, w, max_vals=6)
                                            scalar_offs_map.setdefault((loc[1], loc[2]), w)
                                            if hint_cand is None:
                                                hint_cand = {"k": "mem", "ai": loc[1], "d": loc[2], "w": w, "vs": cvals[:6]}
                                        else:
                                            _append_seed_vals(node_cmps, (loc[2], w), cvals, w, max_vals=6)
                                            node_scalar_offs_map.setdefault(loc[2], w)
                                            if hint_cand is None:
                                                hint_cand = {"k": "node", "d": loc[2], "w": w, "vs": cvals[:6]}
                if m == "cmp" and op1.type != X86_OP_IMM:
                    def _cmp_side_origin(sop: Any) -> tuple[Any, ...] | None:
                        if sop.type == X86_OP_REG:
                            rg_s = _reg_canon_gpr(ins, sop.reg)
                            return regs.get(rg_s) if rg_s else None
                        if sop.type == X86_OP_MEM and sop.mem.base:
                            if ins.reg_name(sop.mem.base) == "rip":
                                g_s = (ins.address + ins.size + int(sop.mem.disp)) - get_image_base()
                                return ("global", g_s, w)
                            bg_s = _reg_canon_gpr(ins, sop.mem.base)
                            bo_s = regs.get(bg_s) if bg_s else None
                            loc_s = _deref_base_with_disp(bo_s, int(sop.mem.disp))
                            if loc_s is not None:
                                return ("arg_field", loc_s[1], loc_s[2], w) if loc_s[0] == "arg" else ("node_field", loc_s[2], w)
                        return None

                    ro0 = _cmp_side_origin(op0)
                    ro1 = _cmp_side_origin(op1)
                    for sa, sb in ((ro0, ro1), (ro1, ro0)):
                        if sa is not None and sa[0] == "arg" and sb is not None and sb[0] != "arg":
                            ai_eq = int(sa[1])
                            eq_ent: list[Any] | None = None
                            if sb[0] == "global":
                                gr_eq, gw_eq = int(sb[1]), int(sb[2])
                                if gw_eq == 8 or w == 8:
                                    ptr_globals.add(gr_eq)
                                eq_ent = ["glob", gr_eq, w, ai_eq]
                                if hint_cand is None:
                                    hint_cand = {"k": "glob", "r": gr_eq, "w": w, "vs": cvals[:6]}
                            elif sb[0] in ("node", "arg_field"):
                                a2_eq, d2_eq = int(sb[1]), int(sb[2])
                                if sb[0] == "node" or w == 8:
                                    ptr_offs_set.add((a2_eq, d2_eq))
                                eq_ent = ["mem", a2_eq, d2_eq, w, ai_eq]
                                if hint_cand is None:
                                    hint_cand = {"k": "mem", "ai": a2_eq, "d": d2_eq, "w": w, "vs": cvals[:6]}
                            elif sb[0] in ("node2", "node_field"):
                                fd_eq = int(sb[1])
                                if sb[0] == "node2" or w == 8:
                                    node_ptr_offs_set.add(fd_eq)
                                eq_ent = ["node", fd_eq, w, ai_eq]
                                if hint_cand is None:
                                    hint_cand = {"k": "node", "d": fd_eq, "w": w, "vs": cvals[:6]}
                            elif sb[0] == "call_ret":
                                cr_eq = int(sb[1])
                                call_ptr_rets.add(cr_eq)
                                eq_ent = ["call", cr_eq, w, ai_eq]
                                if hint_cand is None:
                                    hint_cand = {"k": "call", "r": cr_eq, "ix": 0, "vs": cvals[:6]}
                            if eq_ent is not None:
                                if hint_cand is not None:
                                    hint_cand["eq_arg"] = ai_eq
                                if eq_ent not in eq_arg_cmps and len(eq_arg_cmps) < 8:
                                    eq_arg_cmps.append(eq_ent)
                                break
                if hint_cand is not None:
                    last_flag_src = hint_cand

            elif m in ("and", "or", "sub", "add", "dec", "inc", "andn") and ops:
                op0 = ops[0]
                w_a = max(1, min(8, int(op0.size or 4)))
                cvals_a = [0, 1, 2, _mask_val(-1, w_a)]
                if m == "and" and len(ops) == 2 and ops[1].type == X86_OP_IMM:
                    u_a = _mask_val(int(ops[1].imm), w_a)
                    cvals_a = [0, u_a, 1, _mask_val(-1, w_a)]
                if op0.type == X86_OP_REG:
                    rg_a = _reg_canon_gpr(ins, op0.reg)
                    orig_a = regs.get(rg_a) if rg_a else None
                    if orig_a is not None:
                        ha = _extract_hint_from_origin(orig_a, cvals_a, w_a, deref_hint_set=deref_set)
                        if ha is not None:
                            last_flag_src = ha
                elif op0.type == X86_OP_MEM and op0.mem.base:
                    bg_a = _reg_canon_gpr(ins, op0.mem.base)
                    bo_a = regs.get(bg_a) if bg_a else None
                    loc_a = _deref_base_with_disp(bo_a, int(op0.mem.disp))
                    if loc_a is not None:
                        last_flag_src = (
                            {"k": "mem", "ai": loc_a[1], "d": loc_a[2], "w": w_a, "vs": cvals_a}
                            if loc_a[0] == "arg"
                            else {"k": "node", "d": loc_a[2], "w": w_a, "vs": cvals_a}
                        )

            # Dataflow propagation on calls, loads, lea, add/sub
            if m == "call":
                tgt_rva = (int(ops[0].imm) - get_image_base()) if (ops and ops[0].type == X86_OP_IMM) else None
                for vr in _VOLATILE_CANON_GPRS:
                    regs.pop(vr, None)
                xmm_orig.clear()
                last_flag_src = None
                if tgt_rva is not None and tgt_rva != next(iter(get_chkstk_rvas()), -1):
                    regs["rax"] = ("call_ret", tgt_rva)
                    xmm_orig[0] = ("call_ret", tgt_rva)
                    for look_k in range(1, 6):
                        if idx_i + look_k >= len(lst):
                            break
                        nx = lst[idx_i + look_k]
                        nm = nx.mnemonic
                        nops = nx.operands
                        if nm in ("call", "jmp", "ret"):
                            break
                        if nm in ("test", "cmp") and len(nops) == 2 and nops[0].type == X86_OP_REG:
                            nrg = _reg_canon_gpr(nx, nops[0].reg)
                            if nrg == "rax":
                                nw = _reg_width(nx, nops[0].reg)
                                if nops[1].type == X86_OP_IMM:
                                    fvs = _cmp_vals_for_imm(int(nops[1].imm), nw, is_test=(nm == "test"))
                                elif nm == "test" and nops[1].type == X86_OP_REG and _reg_canon_gpr(nx, nops[1].reg) == "rax":
                                    fvs = [0, 1]
                                else:
                                    fvs = []
                                if fvs:
                                    cur_cf = call_flips.get(tgt_rva, (False, []))
                                    vl = list(cur_cf[1])
                                    for v in fvs:
                                        if v not in vl and len(vl) < 6:
                                            vl.append(v)
                                    call_flips[tgt_rva] = (False, vl)
                            elif nx.reg_name(nops[0].reg) == "xmm0" and nops[1].type == X86_OP_MEM and nx.reg_name(nops[1].mem.base) == "rip":
                                cgva = (nx.address + nx.size + nops[1].mem.disp) - get_image_base()
                                raw = pe.read_bytes(cgva, 4)
                                if len(raw) == 4:
                                    fv = struct.unpack("<f", raw)[0]
                                    if fv == fv and abs(fv) < 1e7:
                                        call_flips[tgt_rva] = (True, [0.0, fv, fv + 0.5, fv - 0.5])
                        if nm in _FP_UCOMI_MNEMS and len(nops) == 2 and nx.reg_name(nops[0].reg) == "xmm0":
                            if nops[1].type == X86_OP_MEM and nx.reg_name(nops[1].mem.base) == "rip":
                                cgva = (nx.address + nx.size + nops[1].mem.disp) - get_image_base()
                                raw = pe.read_bytes(cgva, 4)
                                if len(raw) == 4:
                                    fv = struct.unpack("<f", raw)[0]
                                    if fv == fv and abs(fv) < 1e7:
                                        call_flips[tgt_rva] = (True, [0.0, fv, fv + 0.5, fv - 0.5])
                            elif nops[1].type == X86_OP_REG:
                                call_flips.setdefault(tgt_rva, (True, [0.0, 1.0, -1.0]))
                continue

            if m in _GPR_LOAD_MNEMS and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dst_g = _reg_canon_gpr(ins, ops[0].reg)
                if not dst_g or dst_g == "rsp":
                    continue
                op1 = ops[1]
                if op1.type == X86_OP_REG:
                    src_g = _reg_canon_gpr(ins, op1.reg)
                    if src_g and src_g in regs:
                        regs[dst_g] = regs[src_g]
                    else:
                        regs.pop(dst_g, None)
                elif op1.type == X86_OP_MEM:
                    lw = max(1, min(8, int(op1.size or 8)))
                    base_n = ins.reg_name(op1.mem.base) if op1.mem.base else ""
                    if op1.mem.segment == X86_REG_GS and op1.mem.base == 0 and op1.mem.index == 0 and op1.mem.disp == 0x58:
                        regs[dst_g] = ("tls_arr",)
                    elif base_n == "rsp":
                        rel = cur_sp + int(op1.mem.disp)
                        if rel >= 0x28 and (rel - 0x28) % 8 == 0:
                            regs[dst_g] = ("arg", 4 + (rel - 0x28) // 8)
                        elif rel in stk:
                            regs[dst_g] = stk[rel]
                        else:
                            regs.pop(dst_g, None)
                    elif base_n == "rip":
                        grva = (ins.address + ins.size + int(op1.mem.disp)) - get_image_base()
                        regs[dst_g] = ("global", grva, lw)
                    elif op1.mem.base:
                        bg = _reg_canon_gpr(ins, op1.mem.base)
                        bo = regs.get(bg) if bg else None
                        if bo is not None and bo[0] == "tls_arr":
                            regs[dst_g] = ("tls_base",)
                        elif bo is not None and bo[0] == "tls_base":
                            td = int(op1.mem.disp)
                            if 0 <= td <= 0xF000:
                                tls_fields_map.setdefault(td, lw)
                                if m == "mov" and lw == 8:
                                    tls_ptr_offs_set.add(td)
                                    regs[dst_g] = ("tls_ptr", td)
                                else:
                                    regs[dst_g] = ("tls_field", td, lw)
                            else:
                                regs.pop(dst_g, None)
                        else:
                            loc = _deref_base_with_disp(bo, int(op1.mem.disp))
                            if loc is not None:
                                if loc[0] == "arg":
                                    ai, eff_d = loc[1], loc[2]
                                    if m == "mov" and lw == 8:
                                        regs[dst_g] = ("node", ai, eff_d)
                                    else:
                                        scalar_offs_map.setdefault((ai, eff_d), lw)
                                        regs[dst_g] = ("arg_field", ai, eff_d, lw)
                                else:
                                    eff_d = loc[2]
                                    if m == "mov" and lw == 8:
                                        regs[dst_g] = ("node2", eff_d)
                                        is_next_self = (
                                            dst_g == bg
                                            and bo is not None
                                            and (
                                                (bo[0] == "node2" and bo[1] == eff_d)
                                                or (bo[0] == "node" and bo[2] == eff_d)
                                                or any(
                                                    nx.mnemonic in ("test", "cmp")
                                                    and len(nx.operands) == 2
                                                    and any(
                                                        so.type == X86_OP_REG and _reg_canon_gpr(nx, so.reg) == dst_g
                                                        for so in nx.operands
                                                    )
                                                    for nx in lst[idx_i + 1 : idx_i + 3]
                                                )
                                            )
                                        )
                                        if is_next_self:
                                            node_self_link_offs.add(eff_d)
                                    else:
                                        node_scalar_offs_map.setdefault(eff_d, lw)
                                        if bo is not None and bo[0] == "call_ret":
                                            regs[dst_g] = ("call_field", bo[1], eff_d, lw)
                                        else:
                                            regs[dst_g] = ("node_field", eff_d, lw)
                            else:
                                regs.pop(dst_g, None)
                    else:
                        regs.pop(dst_g, None)
                else:
                    regs.pop(dst_g, None)
            elif m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
                dst_g = _reg_canon_gpr(ins, ops[0].reg)
                if dst_g and dst_g != "rsp":
                    op1 = ops[1]
                    if op1.mem.base and op1.mem.index == 0:
                        bg = _reg_canon_gpr(ins, op1.mem.base)
                        bo = regs.get(bg) if bg else None
                        d_lea = int(op1.mem.disp)
                        if bo is not None:
                            if d_lea == 0:
                                regs[dst_g] = bo
                                continue
                            if bo[0] == "arg":
                                regs[dst_g] = ("arg_off", bo[1], d_lea)
                                continue
                            if bo[0] == "arg_off":
                                regs[dst_g] = ("arg_off", bo[1], bo[2] + d_lea)
                                continue
                            if bo[0] == "node":
                                regs[dst_g] = ("node_off", bo[1], bo[2], d_lea)
                                continue
                            if bo[0] == "node_off":
                                regs[dst_g] = ("node_off", bo[1], bo[2], bo[3] + d_lea)
                                continue
                            if bo[0] == "node2":
                                regs[dst_g] = ("node2_off", bo[1], d_lea)
                                continue
                            if bo[0] == "node2_off":
                                regs[dst_g] = ("node2_off", bo[1], bo[2] + d_lea)
                                continue
                            if bo[0] == "call_ret":
                                regs[dst_g] = ("call_off", bo[1], d_lea)
                                continue
                            if bo[0] == "call_off":
                                regs[dst_g] = ("call_off", bo[1], bo[2] + d_lea)
                                continue
                            if bo[0] == "global" and bo[2] == 8:
                                regs[dst_g] = ("glob_off", bo[1], d_lea)
                                continue
                            if bo[0] == "glob_off":
                                regs[dst_g] = ("glob_off", bo[1], bo[2] + d_lea)
                                continue
                    regs.pop(dst_g, None)
            elif m == "add" and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dst_g = _reg_canon_gpr(ins, ops[0].reg)
                if ops[1].type == X86_OP_IMM:
                    bo = regs.get(dst_g) if dst_g else None
                    d_add = int(ops[1].imm)
                    if bo is not None:
                        if bo[0] == "arg":
                            regs[dst_g] = ("arg_off", bo[1], d_add)
                            continue
                        if bo[0] == "arg_off":
                            regs[dst_g] = ("arg_off", bo[1], bo[2] + d_add)
                            continue
                        if bo[0] == "node":
                            regs[dst_g] = ("node_off", bo[1], bo[2], d_add)
                            continue
                        if bo[0] == "node_off":
                            regs[dst_g] = ("node_off", bo[1], bo[2], bo[3] + d_add)
                            continue
                        if bo[0] == "node2":
                            regs[dst_g] = ("node2_off", bo[1], d_add)
                            continue
                        if bo[0] == "node2_off":
                            regs[dst_g] = ("node2_off", bo[1], bo[2] + d_add)
                            continue
                        if bo[0] == "call_ret":
                            regs[dst_g] = ("call_off", bo[1], d_add)
                            continue
                        if bo[0] == "call_off":
                            regs[dst_g] = ("call_off", bo[1], bo[2] + d_add)
                            continue
                        if bo[0] == "global" and bo[2] == 8:
                            regs[dst_g] = ("glob_off", bo[1], d_add)
                            continue
                        if bo[0] == "glob_off":
                            regs[dst_g] = ("glob_off", bo[1], bo[2] + d_add)
                            continue
                elif ops[1].type == X86_OP_MEM and int(ops[1].size or 0) == 8 and ops[1].mem.base:
                    bg_a8 = _reg_canon_gpr(ins, ops[1].mem.base)
                    bo_a8 = regs.get(bg_a8) if bg_a8 else None
                    loc_a8 = _deref_base_with_disp(bo_a8, int(ops[1].mem.disp))
                    if loc_a8 is not None:
                        if loc_a8[0] == "arg":
                            ptr_offs_set.add((loc_a8[1], loc_a8[2]))
                        else:
                            node_ptr_offs_set.add(loc_a8[2])
                if dst_g:
                    regs.pop(dst_g, None)
            elif m == "mov" and len(ops) == 2 and ops[0].type == X86_OP_MEM and ins.reg_name(ops[0].mem.base) == "rsp":
                rel = cur_sp + int(ops[0].mem.disp)
                if ops[1].type == X86_OP_REG:
                    sg = _reg_canon_gpr(ins, ops[1].reg)
                    if sg and sg in regs:
                        stk[rel] = regs[sg]
                    else:
                        stk.pop(rel, None)
                else:
                    stk.pop(rel, None)
            elif ops and ops[0].type == X86_OP_REG and m not in ("cmp", "test", "bt"):
                dst_g = _reg_canon_gpr(ins, ops[0].reg)
                if dst_g:
                    regs.pop(dst_g, None)

        for srva in bb_succs.get(bs, []):
            if srva not in in_states:
                in_states[srva] = dict(regs)
                in_stk[srva] = dict(stk)
                in_xmm[srva] = dict(xmm_orig)
                in_flag_src[srva] = last_flag_src
            if visits.get(srva, 0) < 2 and len(visits) < 240:
                q.append((srva, cur_sp))

    eff_deref_set = set(deref_set)
    for (ai_f, _d_f) in all_arg_fields:
        if 0 <= ai_f < len(df.param_kinds) and df.param_kinds[ai_f] == "u64":
            eff_deref_set.add(ai_f)
    for (ai_p, _d_p) in ptr_offs_set:
        if 0 <= ai_p < len(df.param_kinds) and df.param_kinds[ai_p] == "u64":
            eff_deref_set.add(ai_p)

    clean_scalar_offs = [
        [ai, disp, w]
        for (ai, disp), w in sorted(scalar_offs_map.items())
        if ai in eff_deref_set and (ai, disp) not in ptr_offs_set and (ai, disp) not in float_offs_map and -0x2000 <= disp <= _ARG_MAX_POS
    ][:48]

    def _vec16_overlaps_arg(ai: int, disp: int) -> bool:
        for pa, pd in ptr_offs_set:
            if pa == ai and pd < disp + 16 and disp < pd + 8:
                return True
        for (sa, sd), sw in scalar_offs_map.items():
            if sa == ai and sd < disp + 16 and disp < sd + max(1, sw):
                return True
        for ca, cd, cw in mem_cmps:
            if ca == ai and cd < disp + 16 and disp < cd + max(1, cw):
                return True
        return False

    def _vec16_overlaps_node(disp: int) -> bool:
        for pd in node_ptr_offs_set:
            if pd < disp + 16 and disp < pd + 8:
                return True
        for sd, sw in node_scalar_offs_map.items():
            if sd < disp + 16 and disp < sd + max(1, sw):
                return True
        for cd, cw in node_cmps:
            if cd < disp + 16 and disp < cd + max(1, cw):
                return True
        return False

    clean_float_offs = [
        [ai, disp, w]
        for (ai, disp), w in sorted(float_offs_map.items())
        if ai in eff_deref_set
        and (ai, disp) not in ptr_offs_set
        and -0x2000 <= disp <= _ARG_MAX_POS
        and (w != 16 or not _vec16_overlaps_arg(ai, disp))
    ][:24]

    clean_ptr_offs = [
        [ai, disp]
        for ai, disp in sorted(ptr_offs_set)
        if ai in eff_deref_set and -0x2000 <= disp <= _ARG_MAX_POS
    ][:24]

    clean_node_scalar = [
        [fd, w]
        for fd, w in sorted(node_scalar_offs_map.items())
        if fd not in node_ptr_offs_set and fd not in node_float_offs_map and -0x180 <= fd <= 0x1D00
    ][:40]

    clean_node_float = [
        [fd, w]
        for fd, w in sorted(node_float_offs_map.items())
        if fd not in node_ptr_offs_set
        and -0x180 <= fd <= 0x1D00
        and (w != 16 or not _vec16_overlaps_node(fd))
    ][:16]

    clean_node_ptr = sorted(fd for fd in node_ptr_offs_set if -0x180 <= fd <= 0x1D00)[:16]

    clean_mem_cmps: list[list[Any]] = []
    for (ai, d, w), vs in sorted(mem_cmps.items()):
        if -0x2000 <= d <= _ARG_MAX_POS:
            clean_mem_cmps.append([ai, d, w, ([0] if (ai, d) in ptr_offs_set else vs)])
            if len(clean_mem_cmps) >= 36:
                break

    clean_node_cmps: list[list[Any]] = []
    for (fd, w), vs in sorted(node_cmps.items()):
        if -0x180 <= fd <= 0x1D00:
            clean_node_cmps.append([fd, w, ([0] if fd in node_ptr_offs_set else vs)])
            if len(clean_node_cmps) >= 24:
                break

    clean_tls_fields = [
        [td, tw]
        for td, tw in sorted(tls_fields_map.items())
        if td not in tls_ptr_offs_set and 0 <= td <= 0xF000
    ][:16]

    clean_written_arg_offs = [
        [ai, d, w]
        for (ai, d), w in sorted(written_arg_offs.items())
        if ai in eff_deref_set and -0x2000 <= d <= _ARG_MAX_POS
    ][:48]

    clean_written_node_offs = [
        [d, w]
        for d, w in sorted(written_node_offs.items())
        if -0x180 <= d <= 0x1D00
    ][:32]

    return {
        "ptr_offs": clean_ptr_offs,
        "scalar_offs": clean_scalar_offs,
        "float_offs": clean_float_offs,
        "node_ptr_offs": clean_node_ptr,
        "node_scalar_offs": clean_node_scalar,
        "node_float_offs": clean_node_float,
        "node_self_links": sorted(d for d in node_self_link_offs if -0x180 <= d <= 0x1D00)[:8],
        "written_arg_offs": clean_written_arg_offs,
        "written_node_offs": clean_written_node_offs,
        "eq_arg_cmps": eq_arg_cmps[:8],
        "arg_cmps": [[ai, w, vs] for ai, (w, vs) in sorted(arg_cmps.items())][:8],
        "mem_cmps": clean_mem_cmps,
        "node_cmps": clean_node_cmps,
        "global_cmps": [[gr, w, vs] for (gr, w), vs in sorted(global_cmps.items())][:16],
        "call_flips": [[cr, 1 if ix else 0, vs] for cr, (ix, vs) in sorted(call_flips.items())][:16],
        "fp_consts": fp_consts[:10],
        "call_ptr_rets": sorted(call_ptr_rets)[:16],
        "ptr_globals": sorted(ptr_globals)[:16],
        "all_imms": all_imms[:32],
        "all_arg_fields": [[ai, d, w] for (ai, d), w in sorted(all_arg_fields.items()) if -0x2000 <= d <= _ARG_MAX_POS][:48],
        "all_node_fields": [[d, w] for d, w in sorted(all_node_fields.items())][:32],
        "tls_fields": clean_tls_fields,
        "tls_ptr_offs": sorted(tls_ptr_offs_set)[:12],
        "tls_cmps": [[td, tw, ([0] if td in tls_ptr_offs_set else vs)] for (td, tw), vs in sorted(tls_cmps.items())][:12],
        "br_hints": br_hints,
        "has_handle_mask": 1 if has_handle_mask else 0,
        "has_vpcmpeqb": 1 if has_vpcmpeqb else 0,
    }


# --- from phase5_adaptive_seeder.py:_pack_overlaid_windows ---
def _pack_overlaid_windows(
    slot_base: int,
    pre_pad: int,
    mn: int,
    mx: int,
    max_end: int,
    extra_offs: list[int],
    filler: Callable[[int, int], bytearray],
) -> tuple[int, list[tuple[int, bytes]]]:
    """Emit either one contiguous buffer (<=16 KiB) or compact merged sparse windows for large structs."""
    arg_ptr = slot_base + pre_pad
    tot_len = ((pre_pad + max_end + 63) // 64) * 64
    if tot_len <= 0x4000:
        raw = filler(-pre_pad, -pre_pad + tot_len)
        return arg_ptr, [(slot_base, bytes(raw))]

    # Sparse windows centered on 0, [mn..mn+0x200], [mx-0x100..mx+0x180], and all seed/override offsets
    intervals: list[tuple[int, int]] = [
        (max(-pre_pad, -0x200), min(max_end, 0x600)),
        (max(-pre_pad, ((mn - 0x40) // 16) * 16), min(max_end, ((mn + 0x200) // 16) * 16)),
        (max(-pre_pad, ((mx - 0x100) // 16) * 16), min(max_end, ((mx + 0x200) // 16) * 16)),
    ]
    for off in extra_offs:
        if -pre_pad <= off <= _ARG_MAX_POS:
            lo = max(-pre_pad, ((off - 0x80) // 16) * 16)
            hi = min(max_end, ((off + 0x100) // 16) * 16)
            if hi > lo:
                intervals.append((lo, hi))
    intervals.sort()
    merged: list[tuple[int, int]] = []
    for lo, hi in intervals:
        if hi <= lo:
            continue
        if not merged or lo > merged[-1][1] + 0x100:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        if len(merged) >= 24:
            break
    writes: list[tuple[int, bytes]] = []
    for lo, hi in merged:
        writes.append((arg_ptr + lo, bytes(filler(lo, hi))))
    return arg_ptr, writes


# --- from phase5_adaptive_seeder.py:_effective_deref_args ---
def _effective_deref_args(rec: dict[str, Any]) -> dict[int, tuple[int, int]]:
    pks: list[str] = rec["param_kinds"]
    eff = {int(a): (int(mn), int(mx)) for a, mn, mx in rec["deref_args"]}
    seeds: dict[str, Any] = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    acc: dict[int, list[int]] = {}
    for ai, d, w in seeds.get("all_arg_fields", []):
        acc.setdefault(int(ai), []).extend([int(d), int(d) + int(w)])
    for ai, d in seeds.get("ptr_offs", []):
        acc.setdefault(int(ai), []).extend([int(d), int(d) + 8])
    for ai, d, w in seeds.get("scalar_offs", []):
        acc.setdefault(int(ai), []).extend([int(d), int(d) + int(w)])
    for ai, d, w, _vs in seeds.get("mem_cmps", []):
        acc.setdefault(int(ai), []).extend([int(d), int(d) + int(w)])
    for ai, bounds in acc.items():
        if 0 <= ai < len(pks) and pks[ai] == "u64" and ai not in eff:
            lo = max(-0x20000, min(bounds))
            hi = min(_ARG_MAX_POS, max(bounds))
            eff[ai] = (lo, max(lo + 8, hi))
    return eff


# --- from phase5_adaptive_seeder.py:materialize_v5_case ---
def materialize_v5_case(
    rec: dict[str, Any],
    pe: PeContext,
    genome: dict[str, Any],
    *,
    is_icall: bool = False,
) -> dict[str, Any]:
    """Deterministically turn a compact CaseGenome dict into (args, temp_writes, mocks) for win64_sandbox."""
    pks: list[str] = rec["param_kinds"]
    deref_args = _effective_deref_args(rec)
    read_globals = {int(gr): (int(gw), bool(gd)) for gr, gw, gd in rec["read_globals"]}
    written_globals = [(int(gr), int(gw)) for gr, gw in rec.get("written_globals", [])]
    callees = [int(c) for c in rec["ext_callees"]]
    ext_arities = rec.get("ext_arities", {})
    post_call_out_masks = rec.get("post_call_out_masks", {})
    tls_idx_rva = _get_pe_tls_index_rva(pe)
    seeds: dict[str, Any] = rec.get("v5_seeds") or rec.get("v4_seeds") or {}

    ptr_offs: dict[int, set[int]] = {}
    for ai, d in seeds.get("ptr_offs", []):
        ptr_offs.setdefault(int(ai), set()).add(int(d))
    scalar_offs: dict[int, list[tuple[int, int]]] = {}
    for ai, d, w in seeds.get("scalar_offs", []):
        scalar_offs.setdefault(int(ai), []).append((int(d), int(w)))
    float_offs: dict[int, list[tuple[int, int]]] = {}
    for ai, d, w in seeds.get("float_offs", []):
        float_offs.setdefault(int(ai), []).append((int(d), int(w)))
    mem_cmps_by_ai: dict[int, list[int]] = {}
    for a, d, _w, _vs in seeds.get("mem_cmps", []):
        mem_cmps_by_ai.setdefault(int(a), []).append(int(d))
    arg_fields_by_ai: dict[int, list[int]] = {}
    for a, d, _w in seeds.get("all_arg_fields", []):
        arg_fields_by_ai.setdefault(int(a), []).append(int(d))

    node_ptr_offs: list[int] = [int(d) for d in seeds.get("node_ptr_offs", [])]
    node_scalar_offs: list[tuple[int, int]] = [(int(d), int(w)) for d, w in seeds.get("node_scalar_offs", [])]
    node_float_offs: list[tuple[int, int]] = [(int(d), int(w)) for d, w in seeds.get("node_float_offs", [])]
    node_self_links: set[int] = set(int(d) for d in seeds.get("node_self_links", []))
    written_arg_offs: dict[int, list[tuple[int, int]]] = {}
    for ai_w, d_w, w_w in seeds.get("written_arg_offs", []):
        written_arg_offs.setdefault(int(ai_w), []).append((int(d_w), int(w_w)))
    written_node_offs: list[tuple[int, int]] = [(int(d_w), int(w_w)) for d_w, w_w in seeds.get("written_node_offs", [])]
    call_ptr_rets: set[int] = set(int(c) for c in seeds.get("call_ptr_rets", []))
    ptr_globals: set[int] = set(int(g) for g in seeds.get("ptr_globals", []))
    tls_ptr_offs: list[int] = [int(d) for d in seeds.get("tls_ptr_offs", [])]
    tls_fields: list[tuple[int, int]] = [(int(d), int(w)) for d, w in seeds.get("tls_fields", [])]
    has_handle_mask = bool(seeds.get("has_handle_mask", 0))

    chain_len = int(genome.get("cl", 2))
    scalar_cnt = int(genome.get("sc", 2))
    hz = bool(genome.get("hz", 1 if has_handle_mask else 0))
    dv = bool(genome.get("dv", 0))
    hd = int(genome.get("hd", 0))
    tag_mode = bool(genome.get("tag", 0))
    nzg = bool(genome.get("nzg", 0))
    pm = bool(genome.get("pm", 0))
    fp_ov = genome.get("fp")
    nd_set = set(int(x) for x in genome.get("nd", []))
    arg_ov = {int(k): int(v) for k, v in genome.get("ao", {}).items()}
    arg_mem_ov: dict[tuple[int, int], tuple[int, Any]] = {}
    for k, wv in genome.get("mo", {}).items():
        s_ai, s_d = k.split(":")
        arg_mem_ov[(int(s_ai), int(s_d))] = (int(wv[0]), wv[1])
    node_mem_ov: dict[int, tuple[int, Any, int]] = {}
    for k, wv in genome.get("no", {}).items():
        node_mem_ov[int(k)] = (int(wv[0]), wv[1], int(wv[2]) if len(wv) > 2 else 0)
    global_ov = {int(k): (int(wv[0]), wv[1]) for k, wv in genome.get("go", {}).items()}
    tls_ov = {int(k): (int(wv[0]), wv[1]) for k, wv in genome.get("to", {}).items()}
    callee_ov = {int(k): (bool(v[0]), list(v[1])) for k, v in genome.get("co", {}).items()}

    if hd == 2:
        non_deref_arg_val = _HD_F32[scalar_cnt & 7] & 0xFFFFFFFF
    elif hd == 1:
        non_deref_arg_val = (28 + (scalar_cnt & 7)) & 0xFFFFFFFF
    else:
        non_deref_arg_val = (max(0, scalar_cnt - 2) if dv else scalar_cnt) & 0xFFFFFFFF

    # Precompute concrete arg buffer VAs so symbolic "ARG0"/"LEAF" values work in nodes/globals/mocks.
    deref_meta: dict[int, tuple[int, int, list[int], int, int, int, int]] = {}
    arg_ptr_by_ai: dict[int, int] = {}
    for ai, (mn, mx) in deref_args.items():
        safe_mn = max(-0x20000, mn)
        safe_mx = min(_ARG_MAX_POS, mx)
        extra_ds = [d for d in ptr_offs.get(ai, set())]
        extra_ds.extend(d for d, _ in scalar_offs.get(ai, []))
        extra_ds.extend(d for d, _ in float_offs.get(ai, []))
        extra_ds.extend(d for d, _ in written_arg_offs.get(ai, []))
        extra_ds.extend(mem_cmps_by_ai.get(ai, []))
        extra_ds.extend(arg_fields_by_ai.get(ai, []))
        extra_ds.extend(d for (b_ai, d) in arg_mem_ov if b_ai == ai)
        bounded_ds = [d for d in extra_ds if -0x20000 <= d <= _ARG_MAX_POS]
        max_seed_d = max(bounded_ds) if bounded_ds else 0
        pre_pad = min(0x20000, ((max(0x400, (-safe_mn + 0x80) if safe_mn < 0 else 0x400) + 15) // 16) * 16)
        max_end = max(0x400, min(_ARG_MAX_POS + 0x100, max(safe_mx, max_seed_d) + 0x80))
        slot_base = _ARG_SLOT_BASE + (ai & 7) * _ARG_SLOT_STRIDE
        arg_ptr = slot_base + pre_pad
        deref_meta[ai] = (safe_mn, safe_mx, bounded_ds, pre_pad, max_end, slot_base, arg_ptr)
        arg_ptr_by_ai[ai] = arg_ptr

    def _resolve_val(v: Any) -> int:
        if isinstance(v, str):
            if v == "LEAF":
                return get_leaf_node_va()
            if v == "NODE0":
                return get_node_vas()[0]
            if v == "NODE1":
                return get_node_vas()[1]
            if v.startswith("ARG") and v[3:].isdigit():
                ai_ref = int(v[3:])
                if ai_ref in arg_ptr_by_ai:
                    return 0 if ai_ref in nd_set else arg_ptr_by_ai[ai_ref]
                return int(arg_ov.get(ai_ref, non_deref_arg_val))
        return int(v)

    peers = {0: [0, 0, 0, 0], 1: [0, 0, 0, 0], 2: [get_node_vas()[1], 0, 0, 0], 4: [get_node_vas()[1], get_node_vas()[2], get_node_vas()[3], 0]}.get(
        chain_len, [get_node_vas()[1], get_node_vas()[2], get_node_vas()[3], 0]
    )
    ptr_ring = (get_node_vas()[0], get_node_vas()[1], get_leaf_node_va(), get_node_vas()[2], get_node_vas()[3])

    tw: list[tuple[int, bytes]] = []
    node_ptr_set = set(node_ptr_offs)
    node_scalar_set = {fd for fd, _sw in node_scalar_offs}
    node_float_set = {fd for fd, _fw in node_float_offs}
    pure_write_node_offs = [
        (fd, ww) for fd, ww in written_node_offs
        if fd not in node_ptr_set and fd not in node_scalar_set and fd not in node_float_set
    ]
    max_node_d = max(
        [0]
        + [abs(d) for d in node_ptr_offs]
        + [abs(d) for d, _ in node_scalar_offs]
        + [abs(d) for d, _ in node_float_offs]
        + [abs(d) for d, _ in written_node_offs]
        + [abs(d) for d in node_self_links]
        + [abs(d) for d in node_mem_ov]
        + [abs(int(d)) for d, _w in seeds.get("all_node_fields", [])]
        + [abs(int(fd)) for fd, _w, _vs in seeds.get("node_cmps", [])]
    )
    node_sz = 0x2000 if (tag_mode or max_node_d > 0xD00) else (0x1000 if max_node_d > 0x500 else 0x800)

    def _fill_node_buf(ni_b: int, peer: int, is_nonfinal: bool, *, is_leaf: bool = False) -> bytearray:
        bn = bytearray(node_sz)
        if tag_mode:
            pat = b"\x00\x01\x80\xff\xfe\x02\x80\xff"
            bn[:] = (pat * ((node_sz + len(pat) - 1) // len(pat)))[:node_sz]
        elif not hz:
            fill_ptr = get_leaf_node_va() if (peer == 0 and node_self_links and not is_leaf) else peer
            for o in range(0, node_sz - 15, 16):
                rel = o - _NODE_PRE
                slot_i = o >> 4
                if fill_ptr != 0:
                    p_here = ptr_ring[(slot_i + ni_b + (0 if rel >= 0 else 2)) % 5] if (hd >= 1 and is_nonfinal and not is_leaf) else fill_ptr
                    struct.pack_into("<Q", bn, o, p_here)
                if is_nonfinal or hd >= 1:
                    if hd >= 1:
                        tbl = _HD_F32 if rel >= 0 else _HD_F32_NEG
                        w1 = tbl[(slot_i + ni_b) & 7]
                        w2 = tbl[(slot_i * 3 + ni_b + 1) & 7]
                        struct.pack_into("<II", bn, o + 8, w1, w2)
                    else:
                        w1 = (((scalar_cnt + 1 + ni_b + (slot_i & 0xF)) & 0x3F) if dv else scalar_cnt) & 0xFFFFFFFF
                        struct.pack_into("<II", bn, o + 8, w1, 0)
        else:
            if peer != 0:
                struct.pack_into("<I", bn, _NODE_PRE + 8, 16)
                for ppos in (0x20, 0x28):
                    if ppos not in node_scalar_set:
                        struct.pack_into("<Q", bn, _NODE_PRE + ppos, peer)
        if dv or nzg:
            for fd, ww in pure_write_node_offs:
                pos = _NODE_PRE + fd
                wbytes = min(16, ww)
                if 0 <= pos <= node_sz - wbytes:
                    bn[pos : pos + wbytes] = bytes([0x5A] * wbytes)
        for fd, sw in node_scalar_offs:
            pos = _NODE_PRE + fd
            if 0 <= pos <= node_sz - sw:
                if is_leaf:
                    sv = ((abs(fd) * 37 + 91 + scalar_cnt * 7) & 0x3F) | 1
                elif is_nonfinal:
                    if hz:
                        sv = 1 if scalar_cnt > 0 else 0
                    elif hd == 2:
                        sv = _HD_F32[(abs(fd) + ni_b + scalar_cnt) & 7]
                    elif hd == 1:
                        if sw == 1:
                            sv = ((abs(fd) * 37 + ni_b * 13 + scalar_cnt * 7 + 35) & 0x7F) | 0x35
                        else:
                            sv = ((abs(fd) * 19 + ni_b * 7 + scalar_cnt * 5) & 0x1F) | 0x05
                    elif dv:
                        sv = ((abs(fd) * 37 + ni_b * 13 + scalar_cnt * 7 + 3) & 0x3F) | 1
                    else:
                        sv = scalar_cnt
                else:
                    sv = 0
                if tag_mode and sv > 15:
                    sv = (sv & 0xF) | 1
                bn[pos : pos + sw] = _mask_val(sv, sw).to_bytes(sw, "little")
        fval = float(fp_ov) if fp_ov is not None else (0.625 + ni_b * 0.5)
        for fd, fw in node_float_offs:
            if fw == 16 and hz:
                continue
            pos = _NODE_PRE + fd
            if 0 <= pos <= node_sz - fw:
                fval_d = fval + (((abs(fd) * 17 + ni_b * 5 + 3) % 19) * 0.125)
                if fw == 16:
                    struct.pack_into("<4f", bn, pos, fval_d, -0.75 + ni_b * 0.5, fval_d * 0.5 + 1.25, 1.0)
                else:
                    struct.pack_into("<d" if fw == 8 else "<f", bn, pos, fval_d)
        for fd in node_ptr_offs:
            pos = _NODE_PRE + fd
            if 0 <= pos <= node_sz - 8:
                if is_leaf:
                    pval = 0 if fd in node_self_links else get_leaf_node_va()
                elif node_self_links and fd not in node_self_links:
                    pval = peer if peer != 0 else get_leaf_node_va()
                else:
                    pval = peer
                struct.pack_into("<Q", bn, pos, pval)
        if not is_leaf:
            for fd, (nw, nv_raw, mode) in node_mem_ov.items():
                rv = _resolve_val(nv_raw)
                if mode == 1:
                    if ni_b >= 2:
                        continue
                    wval = rv if ni_b == 1 else (get_leaf_node_va() if fd in node_ptr_set else (rv ^ 1))
                elif mode == 2:
                    if ni_b >= 2:
                        continue
                    wval = rv if ni_b == 0 else (get_leaf_node_va() if fd in node_ptr_set else (rv ^ 1))
                else:
                    if fd in node_ptr_set and not is_nonfinal and (not node_self_links or fd in node_self_links):
                        continue
                    wval = rv
                pos = _NODE_PRE + fd
                if 0 <= pos <= node_sz - nw:
                    masked = _mask_val(wval, nw)
                    if (
                        nw == 4
                        and (fd & 7) == 4
                        and (fd - 4) in node_ptr_set
                        and (masked & 0xFF000000) != 0
                        and (masked & 0x00FFFFFF) == 1
                        and pos >= 4
                    ):
                        lo32 = int.from_bytes(bn[pos - 4 : pos], "little")
                        hi32 = int.from_bytes(bn[pos : pos + 4], "little")
                        if hi32 == 1 and 0x70000000 <= lo32 < 0x71000000:
                            masked &= 0x00FFFFFF
                    bn[pos : pos + nw] = masked.to_bytes(nw, "little")
        return bn

    for ni_b, nb in enumerate(get_node_bases()):
        peer = peers[ni_b]
        is_nonfinal = ni_b < max(1, chain_len - 1)
        tw.append((nb, bytes(_fill_node_buf(ni_b, peer, is_nonfinal, is_leaf=False))))

    if chain_len > 0 and (node_ptr_offs or node_self_links or not hz):
        tw.append((get_leaf_node_base(), bytes(_fill_node_buf(4, 0, False, is_leaf=True))))

    head_ptr = 0 if chain_len == 0 else get_node_vas()[0]
    args: list[Any] = []
    for ai, pk in enumerate(pks):
        if pk == "f32":
            args.append(Win64Float(float(fp_ov) if fp_ov is not None else (1.25 + ai * 0.5)))
        elif pk == "f64":
            args.append(Win64Double(float(fp_ov) if fp_ov is not None else (1.25 + ai * 0.5)))
        elif pk == "f128":
            sf = float(fp_ov) if fp_ov is not None else 1.25
            args.append(Win64Vec4f((sf, -0.75, 2.375, 0.125)))
        elif ai in arg_ov:
            args.append(arg_ov[ai])
        elif ai in nd_set:
            args.append(0)
        elif ai in deref_meta:
            safe_mn, safe_mx, bounded_ds, pre_pad, max_end, slot_base, arg_ptr = deref_meta[ai]
            ai_sc = scalar_offs.get(ai, [])
            ai_fl = float_offs.get(ai, [])
            ai_ptrs = ptr_offs.get(ai, set())
            ai_read_ds = ai_ptrs | {d for d, _ in ai_sc} | {d for d, _ in ai_fl} | set(mem_cmps_by_ai.get(ai, []))
            ai_pure_wr = [(d, ww) for d, ww in written_arg_offs.get(ai, []) if d not in ai_read_ds]
            ai_fval = float(fp_ov) if fp_ov is not None else (1.375 + ai * 0.25)

            def _fill_win(rel_lo: int, rel_hi: int) -> bytearray:
                wlen = rel_hi - rel_lo
                buf = bytearray(wlen)
                if not hz:
                    first16 = ((rel_lo + 15) // 16) * 16
                    for o in range(first16, rel_hi - 15, 16):
                        b_off = o - rel_lo
                        slot_i = o >> 4
                        if head_ptr:
                            p_here = ptr_ring[(slot_i + ai + (0 if o >= 0 else 2)) % 5] if hd >= 1 else head_ptr
                            struct.pack_into("<Q", buf, b_off, p_here)
                        if hd >= 1:
                            tbl = _HD_F32 if o >= 0 else _HD_F32_NEG
                            struct.pack_into("<II", buf, b_off + 8, tbl[(slot_i + ai) & 7], tbl[(slot_i * 3 + ai + 1) & 7])
                        else:
                            w1 = (((scalar_cnt + 1 + (slot_i & 0xF)) & 0x3F) if dv else scalar_cnt) & 0xFFFFFFFF
                            struct.pack_into("<II", buf, b_off + 8, w1, 0)
                if dv or nzg:
                    for d, ww in ai_pure_wr:
                        b_off = d - rel_lo
                        wbytes = min(16, ww)
                        if 0 <= b_off <= wlen - wbytes:
                            buf[b_off : b_off + wbytes] = bytes([0x5A] * wbytes)
                for d, sw in ai_sc:
                    b_off = d - rel_lo
                    if 0 <= b_off <= wlen - sw:
                        if hz:
                            sv = scalar_cnt & 0x3
                        elif hd == 2:
                            sv = _HD_F32[(abs(d) + ai + scalar_cnt) & 7]
                        elif hd == 1:
                            if sw == 1:
                                sv = ((abs(d) * 37 + ai * 13 + scalar_cnt * 7 + 35) & 0x7F) | 0x35
                            else:
                                sv = ((abs(d) * 19 + ai * 7 + scalar_cnt * 5) & 0x1F) | 0x05
                        elif dv:
                            sv = ((abs(d) * 37 + ai * 13 + scalar_cnt * 7 + 3) & 0x3F) | 1
                        else:
                            sv = scalar_cnt
                        if tag_mode and sv > 15:
                            sv = (sv & 0xF) | 1
                        buf[b_off : b_off + sw] = _mask_val(sv, sw).to_bytes(sw, "little")
                for d, fw in ai_fl:
                    if fw == 16 and hz:
                        continue
                    b_off = d - rel_lo
                    if 0 <= b_off <= wlen - fw:
                        fval_d = ai_fval + (((abs(d) * 17 + ai * 5 + 3) % 19) * 0.125)
                        if fw == 16:
                            struct.pack_into(
                                "<4f",
                                buf,
                                b_off,
                                fval_d + (ai == 0) * 1.5,
                                -0.5 + (ai == 1) * 1.75 + ((abs(d) >> 4) % 5) * 0.25,
                                0.25 + (ai == 2) * 2.0,
                                1.0,
                            )
                        else:
                            struct.pack_into("<d" if fw == 8 else "<f", buf, b_off, fval_d)
                for d in ai_ptrs:
                    b_off = d - rel_lo
                    if 0 <= b_off <= wlen - 8:
                        struct.pack_into("<Q", buf, b_off, head_ptr)
                for (b_ai, d), (mw, mv_raw) in arg_mem_ov.items():
                    if b_ai == ai:
                        b_off = d - rel_lo
                        if 0 <= b_off <= wlen - mw:
                            buf[b_off : b_off + mw] = _mask_val(_resolve_val(mv_raw), mw).to_bytes(mw, "little")
                return buf

            _ap_chk, w_list = _pack_overlaid_windows(slot_base, pre_pad, safe_mn, safe_mx, max_end, bounded_ds, _fill_win)
            tw.extend(w_list)
            args.append(arg_ptr)
        else:
            args.append(non_deref_arg_val)

    def _safe_global(gr: int, gw: int) -> bool:
        return tls_idx_rva is None or (gr + gw <= tls_idx_rva - 7 or gr >= tls_idx_rva + 8)

    if nzg:
        for gr, gw in written_globals:
            if not _safe_global(gr, gw):
                continue
            if gr in ptr_globals or (gr in read_globals and read_globals[gr][0] == 8):
                continue
            tw.append((get_image_base() + gr, bytes([0x5A] * max(1, min(16, gw)))))

    for gr, (gw, _) in sorted(read_globals.items()):
        if not _safe_global(gr, gw):
            continue
        if gr in global_ov:
            ow, ov = global_ov[gr]
            tw.append((get_image_base() + gr, _mask_val(_resolve_val(ov), ow).to_bytes(ow, "little")))
        elif gw == 8 or gr in ptr_globals:
            tw.append((get_image_base() + gr, struct.pack("<Q", head_ptr)))
        elif hd == 2:
            tw.append((get_image_base() + gr, _mask_val(_HD_F32[gr & 7], gw).to_bytes(gw, "little")))
        elif hd == 1:
            tw.append((get_image_base() + gr, _mask_val(max(2, scalar_cnt) | 0x15, gw).to_bytes(gw, "little")))
        else:
            tw.append((get_image_base() + gr, _mask_val(scalar_cnt, gw).to_bytes(gw, "little")))
    for gr, (ow, ov) in sorted(global_ov.items()):
        if gr not in read_globals and _safe_global(gr, ow):
            tw.append((get_image_base() + gr, _mask_val(_resolve_val(ov), ow).to_bytes(ow, "little")))

    # Thread-local storage (gs:[0x58] -> TLS slot 0 block at 0x180002000)
    for td in tls_ptr_offs:
        if 0 <= td <= 0xF000 - 8 and td not in tls_ov:
            tw.append((_get_tls_block0_base() + td, struct.pack("<Q", head_ptr)))
    for td, tw_w in tls_fields:
        if 0 <= td <= 0xF000 - tw_w and td not in tls_ov:
            tw.append((_get_tls_block0_base() + td, _mask_val(scalar_cnt, tw_w).to_bytes(tw_w, "little")))
    for td, (tw_w, tw_v) in sorted(tls_ov.items()):
        if 0 <= td <= 0xF000 - tw_w:
            tw.append((_get_tls_block0_base() + td, _mask_val(_resolve_val(tw_v), tw_w).to_bytes(tw_w, "little")))

    def_rseq = [int(x) for x in genome.get("md", [1, 0, 1, 0])]
    def_x = struct.pack("<4f", float(fp_ov) if fp_ov is not None else 1.25, -0.5, 0.75, 2.5)
    mks: list[Win64Mock] = []
    slot_cap = 64 if is_icall else 256
    for mi, cr in enumerate(callees):
        ni_c, nx_c = ext_arities.get(str(cr), [4, 0])
        owm, owl = post_call_out_masks.get(str(cr), [0, 0])
        rseq = def_rseq
        xseq = def_x
        if cr in callee_ov:
            ix_f, ov_vals = callee_ov[cr]
            if ix_f:
                fv = float(ov_vals[0]) if ov_vals else 0.0
                xseq = struct.pack("<4f", fv, 0.25, -0.5, 1.0)
            else:
                rseq = [_resolve_val(v) & 0xFFFFFFFFFFFFFFFF for v in ov_vals] if ov_vals else [0]
        elif pm or (cr in call_ptr_rets):
            rseq = [get_node_vas()[0], get_node_vas()[1], get_node_vas()[2], 0] if chain_len > 0 else [0, 0, 0, 0]
        mks.append(Win64Mock(
            target_va=get_image_base() + cr,
            slot_idx=mi % slot_cap,
            ret_rax=rseq,
            ret_xmm0=xseq,
            n_int_args=int(ni_c),
            n_xmm_args=int(nx_c),
            out_write_mask=int(owm),
            out_write_len=int(owl),
        ))
    return {"args": args, "temp_writes": tw, "mocks": mks}


# --- from phase5_adaptive_seeder.py:_clone_genome ---
def _clone_genome(parent: dict[str, Any]) -> dict[str, Any]:
    g = {
        "cl": parent.get("cl", 2),
        "sc": parent.get("sc", 2),
        "md": list(parent.get("md", [1, 0, 1, 0])),
    }
    for fk in ("fp", "nzg", "hz", "pm", "dv", "tag", "hd"):
        if fk in parent:
            g[fk] = parent[fk]
    for dk in ("nd",):
        if dk in parent:
            g[dk] = list(parent[dk])
    for mk in ("ao", "mo", "no", "go", "co", "to"):
        if mk in parent:
            g[mk] = {k: (list(v) if isinstance(v, list) else v) for k, v in parent[mk].items()}
    return g


# --- from phase5_icall_v2_lifter.py:_IMD_PRESETS ---
_IMD_PRESETS: tuple[list[int], ...] = (
    [1, 0, 1, 0],
    [0, 0, 0, 0],
    [get_node_vas()[0], get_node_vas()[1], get_node_vas()[2], 0],
    [2, 1, 0, 0],
    [_stub_va(ICALL_FNPTR_SLOT_BASE)] * 4,
)


# --- from phase5_icall_v2_lifter.py:materialize_icall_v2_case ---
def materialize_icall_v2_case(
    rec: dict[str, Any],
    pe: PeContext,
    genome: dict[str, Any],
) -> dict[str, Any]:
    """Turn a CaseGenome into sandbox (args, temp_writes, mocks) with vtable/fnptr/IAT overlays."""
    c_item = materialize_v5_case(rec, pe, genome, is_icall=True)
    args: list[int] = list(c_item["args"])
    tw: list[tuple[int, bytes]] = list(c_item["temp_writes"])
    mks: list[Win64Mock] = list(c_item["mocks"])

    ic_meta = rec.get("icall_meta") or {}
    slot_arities: dict[int, tuple[int, int]] = {
        int(k): (int(v[0]), int(v[1])) for k, v in ic_meta.get("slot_arities", {}).items()
    }
    icall_out_masks: dict[int, tuple[int, int]] = {
        int(k): (int(v[0]), int(v[1])) for k, v in ic_meta.get("icall_out_masks", {}).items()
    }
    icall_global_slots: list[tuple[int, int]] = (
        [(int(gr), int(sl)) for gr, sl in ic_meta["icall_global_slots"]]
        if ic_meta.get("icall_global_slots")
        else [(int(gr), ICALL_FNPTR_SLOT_BASE + (idx % 8)) for idx, gr in enumerate(ic_meta.get("icall_globals", []))]
    )
    icall_fnptr_args: list[int] = [int(a) for a in ic_meta.get("icall_fnptr_args", [])]
    has_reg_call = bool(ic_meta.get("has_reg_call", False))

    seeds: dict[str, Any] = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    deref_args = _effective_deref_args(rec)
    pks: list[str] = rec["param_kinds"]
    nd_set = set(int(x) for x in genome.get("nd", []))
    mo_keys = set(genome.get("mo", {}).keys())
    no_keys = {int(k) for k in genome.get("no", {}).keys()}
    go_keys = {int(k) for k in genome.get("go", {}).keys()}
    ao_keys = {int(k) for k in genome.get("ao", {}).keys()}
    arg_ov = {int(k): int(v) for k, v in genome.get("ao", {}).items()}

    ptr_offs_by_ai: dict[int, set[int]] = {}
    for ai_p, d_p in seeds.get("ptr_offs", []):
        ptr_offs_by_ai.setdefault(int(ai_p), set()).add(int(d_p))
    blocked_offs_by_ai: dict[int, set[int]] = {}
    for key_s in ("scalar_offs", "float_offs"):
        for ai_b, d_b, _w_b in seeds.get(key_s, []):
            blocked_offs_by_ai.setdefault(int(ai_b), set()).add(int(d_b))
    for ai_m, d_m, _w_m, _vs in seeds.get("mem_cmps", []):
        blocked_offs_by_ai.setdefault(int(ai_m), set()).add(int(d_m))

    node_ptr_offs: list[int] = [int(d) for d in seeds.get("node_ptr_offs", [])]
    node_blocked: set[int] = (
        {int(d) for d, _w in seeds.get("node_scalar_offs", [])}
        | {int(d) for d, _w in seeds.get("node_float_offs", [])}
        | {int(d) for d, _w, _vs in seeds.get("node_cmps", [])}
    )

    vm = int(genome.get("vm", 0))
    imd_idx = int(genome.get("imd", 0)) % len(_IMD_PRESETS)
    ic_ov = {int(k): (bool(v[0]), list(v[1])) for k, v in genome.get("ic_ov", {}).items()}

    # 1. Populate get_mock_vtable_va() (4096 B vtable stub pointer array)
    tw.append((get_mock_vtable_va(), _get_mock_vtable_bytes()))

    # 2. Populate vptrs / fnptrs on active deref arg buffers & node buffers
    fnptr_va = _stub_va(ICALL_FNPTR_SLOT_BASE)
    for ai in sorted(deref_args):
        if ai >= len(args) or ai in nd_set or pks[ai] != "u64":
            continue
        ava = args[ai]
        if ava < get_heap_base():
            continue
        blk = blocked_offs_by_ai.get(ai, set())
        if f"{ai}:0" not in mo_keys:
            if vm in (0, 1) and 0 not in blk:
                tw.append((ava, struct.pack("<Q", get_mock_vtable_va())))
            elif vm == 2:
                tw.append((ava, struct.pack("<Q", get_mock_vtable_va())))
        if vm == 1 and has_reg_call:
            cand_offs = set(ptr_offs_by_ai.get(ai, set())) | {8, 16, 24, 32, 40, 48}
            for d in sorted(cand_offs):
                if d > 0 and d <= 0x200 and d not in blk and f"{ai}:{d}" not in mo_keys:
                    tw.append((ava + d, struct.pack("<Q", fnptr_va)))

    for nva in (*get_node_vas(), get_leaf_node_va()):
        if 0 not in no_keys and 0 not in node_blocked:
            if vm in (0, 1):
                if (0 not in node_ptr_offs) or (nva == get_leaf_node_va()):
                    tw.append((nva, struct.pack("<Q", get_mock_vtable_va())))
            elif vm == 2:
                tw.append((nva, struct.pack("<Q", get_mock_vtable_va())))
        if vm == 1 and has_reg_call:
            for d in node_ptr_offs:
                if d != 0 and -0x200 <= d <= 0x200 and d not in node_blocked and d not in no_keys:
                    tw.append((nva + d, struct.pack("<Q", fnptr_va)))

    # 3. Patch indirect writable & IAT globals with stub addresses
    for gr, sl_g in icall_global_slots:
        if gr not in go_keys:
            tw.append((get_image_base() + gr, struct.pack("<Q", _stub_va(sl_g))))

    # 4. Patch non-deref entry function-pointer args unless explicitly overridden
    for ai in icall_fnptr_args:
        if ai < len(args) and ai not in ao_keys and ai not in deref_args:
            args[ai] = _stub_va(ICALL_FNPTR_SLOT_BASE + (ai % 8))

    # Respect explicit scalar non-deref arg overrides if already resolved
    for ai, val_ov in arg_ov.items():
        if ai < len(args):
            args[ai] = val_ov & 0xFFFFFFFFFFFFFFFF

    # 5. Append patch_text=False indirect call mock stubs (slots 64..255)
    ic_slots = set(slot_arities.keys())
    for _gr, sl_g in icall_global_slots:
        ic_slots.add(sl_g)
    if has_reg_call:
        ic_slots.update(range(ICALL_FNPTR_SLOT_BASE, ICALL_MAX_SLOTS))

    def_rvals = list(_IMD_PRESETS[imd_idx])
    fp_ov = genome.get("fp")
    def_x = struct.pack("<4f", float(fp_ov) if fp_ov is not None else 1.25, -0.5, 0.75, 2.5)
    pm = bool(genome.get("pm", 0))

    for sl in sorted(ic_slots):
        rvals_i = list(def_rvals)
        xseq_i = def_x
        if sl in ic_ov:
            ix_f, ov_vals = ic_ov[sl]
            if ix_f:
                fv = float(ov_vals[0]) if ov_vals else 0.0
                xseq_i = struct.pack("<4f", fv, 0.25, -0.5, 1.0)
            else:
                rvals_i = [int(v) & 0xFFFFFFFFFFFFFFFF for v in ov_vals] if ov_vals else [0]
        elif pm and imd_idx == 0:
            rvals_i = [get_node_vas()[0], get_node_vas()[1], get_node_vas()[2], 0]
        ni_i, nx_i = slot_arities.get(sl, (0xCB000000, 0xCAFE0000))
        owm_i, owl_i = icall_out_masks.get(sl, (0, 0))
        mks.append(Win64Mock(
            target_va=_stub_va(sl),
            slot_idx=sl,
            patch_text=False,
            ret_rax=rvals_i,
            ret_xmm0=xseq_i,
            n_int_args=int(ni_i),
            n_xmm_args=int(nx_i),
            out_write_mask=int(owm_i),
            out_write_len=int(owl_i),
        ))

    return {"args": args, "temp_writes": tw, "mocks": mks}


# --- from phase5_v6_seeder.py:_VOLATILE_GPRS ---
_VOLATILE_GPRS: frozenset[str] = frozenset({"rax", "rcx", "rdx", "r8", "r9", "r10", "r11"})


# --- from phase5_v6_seeder.py:_clone_v6_genome ---
def _clone_v6_genome(parent: dict[str, Any]) -> dict[str, Any]:
    g = _clone_genome(parent)
    for fk in ("owm_off", "owm_mode", "dp", "bpt", "rpool", "arr_m"):
        if fk in parent:
            g[fk] = parent[fk]
    return g


# --- from phase5_v6_seeder.py:extract_v6_seeds ---
def extract_v6_seeds(
    pe: PeContext,
    rva: int,
    sz: int,
    df: DagLiftedFunc,
    blocks: list[BasicBlock],
    loop_groups: list[list[int]],
    *,
    jcc_rva_to_idx: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Run v5 seed extraction and augment with .bss tables, atomic cmpxchg, array-match loops & call flags."""
    seeds = extract_v5_seeds(pe, rva, sz, df, jcc_rva_to_idx=jcc_rva_to_idx)
    tls_idx_rva = _get_pe_tls_index_rva(pe)

    bss_tables: list[list[int]] = []
    seen_bss: set[tuple[int, int, int]] = set()
    arr_loop_matches: list[list[int]] = []
    seen_arr_m: set[tuple[int, int, int, int]] = set()
    loop_br_set = {int(b) for grp in loop_groups for b in grp}
    loop_callees: set[int] = set()

    extra_imms: list[int] = list(seeds.get("all_imms", []))
    call_flips_map: dict[int, tuple[int, list[Any]]] = {
        int(cr): (int(ix), list(vs)) for cr, ix, vs in seeds.get("call_flips", [])
    }
    br_hints: dict[str, dict[str, Any]] = dict(seeds.get("br_hints", {}))
    mem_cmps_map: dict[tuple[int, int, int], list[int]] = {
        (int(ai), int(d), int(w)): list(vs) for ai, d, w, vs in seeds.get("mem_cmps", [])
    }
    node_cmps_map: dict[tuple[int, int], list[int]] = {
        (int(d), int(w)): list(vs) for d, w, vs in seeds.get("node_cmps", [])
    }
    scalar_offs_map: dict[tuple[int, int], int] = {
        (int(ai), int(d)): int(w) for ai, d, w in seeds.get("scalar_offs", [])
    }
    node_scalar_map: dict[int, int] = {
        int(d): int(w) for d, w in seeds.get("node_scalar_offs", [])
    }

    jcc_map = dict(jcc_rva_to_idx or {})
    seq_br_i = 0
    callee_saved_arg: dict[str, int] = {}

    for b_idx, bb in enumerate(sorted(blocks, key=lambda b: b.start_rva)):
        reg_bss: dict[str, int] = {}
        reg_stride: dict[str, int] = {}
        reg_call_src: dict[str, int] = {}
        reg_and_mask: dict[str, tuple[int, int | None]] = {}  # reg -> (mask, call_rva)
        reg_imm: dict[str, int] = {}
        reg_arg: dict[str, int] = dict(callee_saved_arg) if b_idx > 0 else {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        last_bt_bit: int | None = None
        last_flag_call_rva: int | None = None
        block_last_call: int | None = None
        last_cas_hint: dict[str, Any] | None = None
        loop_step_strides: list[int] = []

        in_loop_blk = False
        if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
            bi_last = jcc_map.get(bb.insns[-1].address - get_image_base(), seq_br_i)
            in_loop_blk = bi_last in loop_br_set

        def _drop_reg_state(rg: str | None) -> None:
            if not rg:
                return
            reg_and_mask.pop(rg, None)
            reg_call_src.pop(rg, None)
            reg_bss.pop(rg, None)
            reg_stride.pop(rg, None)
            reg_imm.pop(rg, None)
            reg_arg.pop(rg, None)
            callee_saved_arg.pop(rg, None)

        for ins in bb.insns:
            m = ins.mnemonic
            ops = ins.operands
            ir = ins.address - get_image_base()

            if m == "call":
                tgt_rva = (int(ops[0].imm) - get_image_base()) if (ops and ops[0].type == X86_OP_IMM) else None
                for vr in _VOLATILE_GPRS:
                    reg_bss.pop(vr, None)
                    reg_stride.pop(vr, None)
                    reg_call_src.pop(vr, None)
                    reg_and_mask.pop(vr, None)
                    reg_imm.pop(vr, None)
                    reg_arg.pop(vr, None)
                if tgt_rva is not None and tgt_rva != next(iter(get_chkstk_rvas()), -1):
                    reg_call_src["rax"] = tgt_rva
                    block_last_call = tgt_rva
                    last_flag_call_rva = tgt_rva
                    if in_loop_blk:
                        loop_callees.add(tgt_rva)
                last_bt_bit = None
                last_cas_hint = None
                continue

            # Track strided .bss tables & loop step strides from `lea`
            if m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
                dst = _reg_canon_gpr(ins, ops[0].reg)
                bn = ins.reg_name(ops[1].mem.base) if ops[1].mem.base else ""
                if dst and bn == "rip":
                    cand_rva = (ins.address + ins.size + int(ops[1].mem.disp)) - get_image_base()
                    if _is_writable_rva(pe, cand_rva) and (tls_idx_rva is None or abs(cand_rva - tls_idx_rva) >= 16):
                        reg_bss[dst] = cand_rva
                    else:
                        reg_bss.pop(dst, None)
                elif dst:
                    reg_bss.pop(dst, None)
                if in_loop_blk and ops[1].mem.base and not ops[1].mem.index and bn not in ("rip", "rsp", "rbp"):
                    ld = int(ops[1].mem.disp)
                    if 0x10 <= ld <= 0x200 and ld not in loop_step_strides:
                        loop_step_strides.append(ld)
                if dst:
                    reg_and_mask.pop(dst, None)
                    reg_call_src.pop(dst, None)
                    reg_stride.pop(dst, None)
                    reg_imm.pop(dst, None)
                    reg_arg.pop(dst, None)
                    callee_saved_arg.pop(dst, None)
                continue

            if in_loop_blk and m == "add" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
                ad = int(ops[1].imm)
                if 0x10 <= ad <= 0x200 and ad not in loop_step_strides:
                    loop_step_strides.append(ad)

            if m == "imul" and len(ops) >= 2 and ops[0].type == X86_OP_REG and ops[-1].type == X86_OP_IMM:
                dst = _reg_canon_gpr(ins, ops[0].reg)
                st_v = abs(int(ops[-1].imm))
                if dst and 8 <= st_v <= 0x400:
                    reg_stride[dst] = st_v
                elif dst:
                    reg_stride.pop(dst, None)
                if dst:
                    reg_and_mask.pop(dst, None)
                    reg_call_src.pop(dst, None)
                    reg_bss.pop(dst, None)
                    reg_imm.pop(dst, None)
                    reg_arg.pop(dst, None)
                    callee_saved_arg.pop(dst, None)
            elif m == "shl" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
                dst = _reg_canon_gpr(ins, ops[0].reg)
                sh_v = int(ops[1].imm)
                if dst and 3 <= sh_v <= 10:
                    reg_stride[dst] = 1 << sh_v
                elif dst:
                    reg_stride.pop(dst, None)
                if dst:
                    reg_and_mask.pop(dst, None)
                    reg_call_src.pop(dst, None)
                    reg_bss.pop(dst, None)
                    reg_imm.pop(dst, None)
                    reg_arg.pop(dst, None)
                    callee_saved_arg.pop(dst, None)

            # Record pointer loads from strided .bss tables
            for op in ops:
                if op.type == X86_OP_MEM and op.mem.base:
                    bg = _reg_canon_gpr(ins, op.mem.base)
                    ig = _reg_canon_gpr(ins, op.mem.index) if op.mem.index else None
                    bss_r: int | None = None
                    if bg and bg in reg_bss:
                        bss_r = reg_bss[bg]
                    elif ig and ig in reg_bss:
                        bss_r = reg_bss[ig]
                        ig = bg
                    if bss_r is not None and ig is not None and int(op.size or 0) == 8:
                        sc = int(op.mem.scale or 1)
                        eff_st = sc if 8 <= sc <= 0x400 else reg_stride.get(ig, 0)
                        disp = int(op.mem.disp)
                        if 8 <= eff_st <= 0x400 and 0 <= disp <= 0x200:
                            key_b = (bss_r, eff_st, disp)
                            if key_b not in seen_bss and len(bss_tables) < 4:
                                seen_bss.add(key_b)
                                bss_tables.append([bss_r, eff_st, disp])

            # Track `[lock] cmpxchg [mem], reg` target value from `eax`/`rax`
            if "cmpxchg" in m and len(ops) == 2 and ops[0].type == X86_OP_MEM and "rax" in reg_imm:
                cw = max(1, min(8, int(ops[0].size or 4)))
                c_mask = (1 << (cw * 8)) - 1
                cas_val = reg_imm["rax"] & c_mask
                for vv in (cas_val, cas_val ^ 1):
                    if vv not in extra_imms and len(extra_imms) < 48:
                        extra_imms.append(vv)
                bg_c = _reg_canon_gpr(ins, ops[0].mem.base) if ops[0].mem.base else None
                disp_c = int(ops[0].mem.disp)
                has_idx_c = bool(ops[0].mem.index)
                if bg_c and bg_c in reg_arg:
                    ai_c = reg_arg[bg_c]
                    d_targets = [disp_c, disp_c + cw] if has_idx_c else [disp_c]
                    for dt_c in d_targets:
                        scalar_offs_map.setdefault((ai_c, dt_c), cw)
                        vs_mc = mem_cmps_map.setdefault((ai_c, dt_c, cw), [])
                        for vv in (cas_val, 0):
                            if vv not in vs_mc and len(vs_mc) < 6:
                                vs_mc.append(vv)
                    last_cas_hint = {"k": "mem", "ai": ai_c, "d": disp_c + cw if has_idx_c else disp_c, "w": cw, "vs": [0, cas_val, cas_val ^ 1]}
                elif -0x100 <= disp_c <= 0x1000:
                    d_targets = [disp_c, disp_c + cw] if has_idx_c else [disp_c]
                    for dt_c in d_targets:
                        node_scalar_map.setdefault(dt_c, cw)
                        vs_nc = node_cmps_map.setdefault((dt_c, cw), [])
                        for vv in (cas_val, 0):
                            if vv not in vs_nc and len(vs_nc) < 6:
                                vs_nc.append(vv)
                    last_cas_hint = {"k": "node", "d": disp_c + cw if has_idx_c else disp_c, "w": cw, "vs": [0, cas_val, cas_val ^ 1]}

            # Track strided loop search matches `cmp [base + idx + disp], imm`
            if in_loop_blk and m == "cmp" and len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[0].mem.base and ops[0].mem.index and ops[1].type == X86_OP_IMM:
                mw = max(1, min(8, int(ops[0].size or 4)))
                mdisp = int(ops[0].mem.disp)
                mimm = int(ops[1].imm) & ((1 << (mw * 8)) - 1)
                if mimm not in extra_imms and len(extra_imms) < 48:
                    extra_imms.append(mimm)
                if -0x200 <= mdisp <= 0x1800 and loop_step_strides:
                    for st_v in loop_step_strides:
                        ak = (mdisp, st_v, mw, mimm)
                        if ak not in seen_arr_m and len(arr_loop_matches) < 4:
                            seen_arr_m.add(ak)
                            arr_loop_matches.append([mdisp, st_v, mw, mimm])

            # Bit-test & masked comparison tracking (`bt reg, imm`, `and reg, mask` + `cmp reg, imm`)
            if m == "bt" and len(ops) == 2 and ops[1].type == X86_OP_IMM:
                bit_i = int(ops[1].imm) & 63
                bit_mask = 1 << bit_i
                last_bt_bit = bit_mask
                if bit_mask not in extra_imms and len(extra_imms) < 48:
                    extra_imms.append(bit_mask)
                if ops[0].type == X86_OP_REG:
                    rg = _reg_canon_gpr(ins, ops[0].reg)
                    cr_src = reg_call_src.get(rg) if rg else None
                    if cr_src is not None:
                        ix_c, vs_c = call_flips_map.get(cr_src, (0, [0]))
                        if ix_c == 0:
                            for v_add in (bit_mask, bit_mask | 1, (vs_c[-1] | bit_mask) if vs_c else bit_mask):
                                if v_add not in vs_c and len(vs_c) < 10:
                                    vs_c.append(v_add)
                            call_flips_map[cr_src] = (0, vs_c)
                            reg_call_src["_last_bt"] = cr_src  # anchor next jcc
                continue

            if m == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dg = _reg_canon_gpr(ins, ops[0].reg)
                if dg:
                    reg_and_mask.pop(dg, None)
                    if ops[1].type == X86_OP_IMM:
                        reg_imm[dg] = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF
                        reg_call_src.pop(dg, None)
                        reg_bss.pop(dg, None)
                        reg_stride.pop(dg, None)
                        reg_arg.pop(dg, None)
                        callee_saved_arg.pop(dg, None)
                    elif ops[1].type == X86_OP_REG:
                        sg = _reg_canon_gpr(ins, ops[1].reg)
                        if sg and sg in reg_call_src:
                            reg_call_src[dg] = reg_call_src[sg]
                        else:
                            reg_call_src.pop(dg, None)
                        if sg and sg in reg_bss:
                            reg_bss[dg] = reg_bss[sg]
                        else:
                            reg_bss.pop(dg, None)
                        if sg and sg in reg_stride:
                            reg_stride[dg] = reg_stride[sg]
                        else:
                            reg_stride.pop(dg, None)
                        if sg and sg in reg_imm:
                            reg_imm[dg] = reg_imm[sg]
                        else:
                            reg_imm.pop(dg, None)
                        if sg and sg in reg_arg:
                            reg_arg[dg] = reg_arg[sg]
                            if dg not in _VOLATILE_GPRS:
                                callee_saved_arg[dg] = reg_arg[sg]
                        else:
                            reg_arg.pop(dg, None)
                            callee_saved_arg.pop(dg, None)
                    else:
                        reg_call_src.pop(dg, None)
                        reg_bss.pop(dg, None)
                        reg_stride.pop(dg, None)
                        reg_imm.pop(dg, None)
                        reg_arg.pop(dg, None)
                        callee_saved_arg.pop(dg, None)
            elif m == "xor" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
                dg = _reg_canon_gpr(ins, ops[0].reg)
                sg = _reg_canon_gpr(ins, ops[1].reg)
                if dg and sg and dg == sg:
                    _drop_reg_state(dg)
                    reg_imm[dg] = 0
                elif dg:
                    _drop_reg_state(dg)
                last_flag_call_rva = None
            elif m.startswith("set") and ops and ops[0].type == X86_OP_REG:
                dg = _reg_canon_gpr(ins, ops[0].reg)
                if dg:
                    saved_flag_call = last_flag_call_rva
                    _drop_reg_state(dg)
                    if saved_flag_call is not None:
                        reg_call_src[dg] = saved_flag_call
            elif m in ("and", "or") and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dg = _reg_canon_gpr(ins, ops[0].reg)
                if dg:
                    reg_bss.pop(dg, None)
                    reg_stride.pop(dg, None)
                    reg_imm.pop(dg, None)
                    reg_arg.pop(dg, None)
                    callee_saved_arg.pop(dg, None)
                    if m == "and" and ops[1].type == X86_OP_IMM:
                        u_mask = int(ops[1].imm) & 0xFFFFFFFF
                        reg_and_mask[dg] = (u_mask, reg_call_src.get(dg))
                        if u_mask not in extra_imms and len(extra_imms) < 48:
                            extra_imms.append(u_mask)
                        if dg in reg_call_src:
                            last_flag_call_rva = reg_call_src[dg]
                        reg_call_src.pop(dg, None)
                    elif ops[1].type == X86_OP_REG:
                        sg = _reg_canon_gpr(ins, ops[1].reg)
                        reg_and_mask.pop(dg, None)
                        if sg and sg in reg_call_src and dg not in reg_call_src:
                            reg_call_src[dg] = reg_call_src[sg]
                        if dg in reg_call_src:
                            last_flag_call_rva = reg_call_src[dg]
                    else:
                        reg_and_mask.pop(dg, None)
                        reg_call_src.pop(dg, None)
                        last_flag_call_rva = None
            elif ops and ops[0].type == X86_OP_REG and m not in ("cmp", "test", "bt", "and", "or", "mov", "lea", "imul", "shl", "push"):
                dg = _reg_canon_gpr(ins, ops[0].reg)
                _drop_reg_state(dg)
                if m not in ("nop", "pop", "endbr64", "xchg"):
                    last_flag_call_rva = None

            if m == "test" and len(ops) == 2:
                cr_t: int | None = None
                for op_t in ops:
                    if op_t.type == X86_OP_REG:
                        rg_t = _reg_canon_gpr(ins, op_t.reg)
                        if rg_t and rg_t in reg_call_src:
                            cr_t = reg_call_src[rg_t]
                            break
                last_flag_call_rva = cr_t

            if m == "cmp" and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dg = _reg_canon_gpr(ins, ops[0].reg)
                if dg and dg in reg_call_src:
                    last_flag_call_rva = reg_call_src[dg]
                else:
                    last_flag_call_rva = None
                if ops[1].type == X86_OP_IMM:
                    c_imm = int(ops[1].imm) & 0xFFFFFFFF
                    if dg and dg in reg_and_mask:
                        u_mask, cr_src = reg_and_mask[dg]
                        comb_hi = (c_imm & u_mask)
                        comb_lo = (c_imm - 1) & u_mask if c_imm > 0 else 0
                        for vv in (comb_hi, comb_lo, c_imm):
                            if vv not in extra_imms and len(extra_imms) < 48:
                                extra_imms.append(vv)
                        if cr_src is not None:
                            ix_c, vs_c = call_flips_map.get(cr_src, (0, [0]))
                            if ix_c == 0:
                                base_b = last_bt_bit or 0
                                for vv in (comb_hi, comb_lo, comb_hi | base_b, comb_hi | 0x200):
                                    if vv not in vs_c and len(vs_c) < 10:
                                        vs_c.append(vv)
                                call_flips_map[cr_src] = (0, vs_c)

            if m in JCC_MAP:
                bi_idx = jcc_map.get(ir, seq_br_i)
                seq_br_i += 1
                h_cur = br_hints.get(str(bi_idx))
                if last_bt_bit is not None:
                    if h_cur is not None and h_cur.get("k") == "call" and int(h_cur.get("ix", 0)) == 0:
                        vs_h = list(h_cur.get("vs", []))
                        for vv in (last_bt_bit, (vs_h[0] if vs_h else 0) | last_bt_bit):
                            if vv not in vs_h and len(vs_h) < 10:
                                vs_h.append(vv)
                        h_cur["vs"] = vs_h
                    elif h_cur is None and "_last_bt" in reg_call_src:
                        cr_bt = reg_call_src["_last_bt"]
                        br_hints[str(bi_idx)] = {"k": "call", "r": cr_bt, "ix": 0, "vs": [0, last_bt_bit, last_bt_bit | 1]}
                elif h_cur is None and last_cas_hint is not None:
                    br_hints[str(bi_idx)] = last_cas_hint
                elif h_cur is None and last_flag_call_rva is not None:
                    br_hints[str(bi_idx)] = {"k": "call", "r": last_flag_call_rva, "ix": 0, "vs": [0, 1, 2, 0xFFFFFFFF]}
                elif h_cur is None and block_last_call is not None and block_last_call not in set(int(c) for c in seeds.get("call_ptr_rets", [])):
                    br_hints[str(bi_idx)] = {"k": "call", "r": block_last_call, "ix": 0, "vs": [0, 1]}
                last_bt_bit = None
                last_cas_hint = None

    call_ptr_rets_s = set(int(c) for c in seeds.get("call_ptr_rets", []))
    for cr_ext in sorted(int(c) for c in df.ext_callees):
        if cr_ext == next(iter(get_chkstk_rvas()), -1) or cr_ext in call_ptr_rets_s:
            continue
        if cr_ext not in call_flips_map and len(call_flips_map) < 24:
            call_flips_map[cr_ext] = (0, [0, 1])

    seeds["all_imms"] = extra_imms[:48]
    seeds["call_flips"] = [[cr, ix, vs] for cr, (ix, vs) in sorted(call_flips_map.items())][:24]
    seeds["mem_cmps"] = [[ai, d, w, vs] for (ai, d, w), vs in sorted(mem_cmps_map.items())][:24]
    seeds["node_cmps"] = [[d, w, vs] for (d, w), vs in sorted(node_cmps_map.items())][:24]
    seeds["scalar_offs"] = [[ai, d, w] for (ai, d), w in sorted(scalar_offs_map.items())][:32]
    seeds["node_scalar_offs"] = [[d, w] for d, w in sorted(node_scalar_map.items())][:24]
    seeds["br_hints"] = br_hints
    seeds["bss_ptr_tables"] = bss_tables
    seeds["arr_loop_matches"] = arr_loop_matches
    seeds["loop_callees"] = sorted(loop_callees)[:12]
    return seeds


# --- from phase5_v6_seeder.py:materialize_v6_case ---
def materialize_v6_case(
    rec: dict[str, Any],
    pe: PeContext,
    genome: dict[str, Any],
    *,
    is_icall: bool = False,
) -> dict[str, Any]:
    """Materialize a CaseGenome with v6 toggles (`owm_off`, `dp`, `bpt`, node modes 3..6)."""
    # Strip node-specific overrides (mode >= 3) before calling v5 materializer so v5 won't broadcast them
    node_idx_ov: list[tuple[int, int, Any, int]] = []
    no_raw = genome.get("no")
    if no_raw:
        clean_no: dict[str, list[Any]] = {}
        has_idx_mode = False
        for k, wv in no_raw.items():
            mode_k = int(wv[2]) if len(wv) > 2 else 0
            if mode_k >= 3:
                has_idx_mode = True
                node_idx_ov.append((int(k), int(wv[0]), wv[1], (mode_k - 3) & 3))
            else:
                clean_no[k] = wv
        if has_idx_mode:
            g_base = _clone_v6_genome(genome)
            g_base["no"] = clean_no
        else:
            g_base = genome
    else:
        g_base = genome

    c_item = materialize_v5_case(rec, pe, g_base, is_icall=is_icall)

    # 1. `owm_mode`: 0=legacy bytes, 1=OUT_PTR, 2=OUT_SMALL, 3=OUT_MIXED, 4=OUT_ZERO, 5=OUT_F32, 6=owm_off
    owm_raw = genome.get("owm_mode")
    owm_mode = int(owm_raw) if owm_raw is not None else (6 if genome.get("owm_off") else 0)
    if owm_mode == 6:
        for mk in c_item["mocks"]:
            mk.out_write_mask = 0
            mk.out_write_len = 0
    elif 1 <= owm_mode <= 5:
        for mk in c_item["mocks"]:
            if mk.out_write_mask != 0:
                mk.out_write_mask = (mk.out_write_mask & 0xFF) | (owm_mode << 8)

    seeds: dict[str, Any] = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    deref_args = _effective_deref_args(rec)
    tw: list[tuple[int, bytes]] = list(c_item["temp_writes"])
    args: list[Any] = c_item["args"]

    def _resolve_sym(v: Any) -> int:
        if isinstance(v, str):
            if v == "LEAF":
                return get_leaf_node_va()
            if v == "NODE0":
                return get_node_vas()[0]
            if v == "NODE1":
                return get_node_vas()[1]
            if v.startswith("ARG") and v[3:].isdigit():
                ai_r = int(v[3:])
                if ai_r < len(args):
                    return int(args[ai_r])
        return int(v)

    # 2. `dp`: distribute multi-pointer fields per arg onto distinct get_node_vas()[0..3]
    if genome.get("dp"):
        mo_explicit = {(int(k.split(":")[0]), int(k.split(":")[1])) for k in genome.get("mo", {})}
        ptr_by_ai: dict[int, list[int]] = {}
        for ai, d in seeds.get("ptr_offs", []):
            ptr_by_ai.setdefault(int(ai), []).append(int(d))
        for ai, ds_list in ptr_by_ai.items():
            uniq_ds = sorted(set(ds_list))
            if len(uniq_ds) < 2 or ai not in deref_args or ai >= len(args):
                continue
            arg_va = int(args[ai])
            if arg_va == 0:
                continue
            for idx_p, d_p in enumerate(uniq_ds):
                if (ai, d_p) in mo_explicit:
                    continue
                target_va = arg_va + d_p
                pval = get_node_vas()[idx_p] if idx_p < 4 else get_leaf_node_va()
                for ti in range(len(tw) - 1, -1, -1):
                    w_va, w_bs = tw[ti]
                    if w_va <= target_va and target_va + 8 <= w_va + len(w_bs):
                        buf = bytearray(w_bs)
                        struct.pack_into("<Q", buf, target_va - w_va, pval)
                        tw[ti] = (w_va, bytes(buf))
                        break

    # 3. `rpool`: populate NODE0 as valid fwPool header & zero NODE1 flag array
    rpool_m = int(genome.get("rpool", 0) or 0)
    if rpool_m > 0:
        pool_cap = 0x10 if rpool_m == 1 else 0x80
        for ti, (w_va, w_bs) in enumerate(tw):
            if w_va == get_node_bases()[0] and len(w_bs) >= _NODE_PRE + 0x34:
                buf = bytearray(w_bs)
                p0 = _NODE_PRE
                struct.pack_into("<Q", buf, p0 + 0x00, get_node_vas()[2])
                struct.pack_into("<I", buf, p0 + 0x08, pool_cap)
                struct.pack_into("<I", buf, p0 + 0x10, 2)
                struct.pack_into("<Q", buf, p0 + 0x18, get_node_vas()[3])
                struct.pack_into("<Q", buf, p0 + 0x20, 0)
                struct.pack_into("<Q", buf, p0 + 0x28, get_node_vas()[1])
                struct.pack_into("<I", buf, p0 + 0x30, 0)
                tw[ti] = (w_va, bytes(buf))
            elif w_va == get_node_bases()[1]:
                tw[ti] = (w_va, bytes(len(w_bs)))

    # 4. `arr_m`: seed strided loop comparison fields so iter 0 misses & iter 1 hits
    arr_mode = int(genome.get("arr_m", 0) or 0)
    if arr_mode > 0:
        arr_matches = seeds.get("arr_loop_matches", [])
        if arr_matches:
            target_bases = {get_node_bases()[1], get_node_bases()[2]}
            for ti, (w_va, w_bs) in enumerate(tw):
                if w_va in target_bases:
                    buf = bytearray(w_bs)
                    for disp, stride, width, imm in arr_matches:
                        if width not in (1, 2, 4, 8):
                            continue
                        miss_v = _mask_val(int(imm) ^ 1, width).to_bytes(width, "little")
                        hit_v = _mask_val(int(imm), width).to_bytes(width, "little")
                        offs = (
                            [(disp - stride, miss_v), (disp, hit_v), (disp + stride, hit_v)]
                            if arr_mode == 1
                            else [(disp, miss_v), (disp + stride, hit_v), (disp + 2 * stride, hit_v)]
                        )
                        for rel_d, val_bs in offs:
                            pos = _NODE_PRE + int(rel_d)
                            if 0 <= pos <= len(buf) - width:
                                buf[pos : pos + width] = val_bs
                    tw[ti] = (w_va, bytes(buf))

    # 5. Apply node-index-specific overrides (`mode = 3..6` -> node `0..3`)
    for fd, nw, nv_raw, ni_t in node_idx_ov:
        nb_t = get_node_bases()[ni_t]
        rv = _resolve_sym(nv_raw)
        wbytes = _mask_val(rv, nw).to_bytes(nw, "little")
        for ti, (w_va, w_bs) in enumerate(tw):
            if w_va == nb_t:
                pos = _NODE_PRE + fd
                if 0 <= pos <= len(w_bs) - nw:
                    buf = bytearray(w_bs)
                    buf[pos : pos + nw] = wbytes
                    tw[ti] = (w_va, bytes(buf))
                break

    # 6. `bpt` / `rpool`: seed strided .bss pointer tables (indices 0..7) & ptr_globals
    tls_idx_rva = _get_pe_tls_index_rva(pe)
    go_rvas = {int(k) for k in genome.get("go", {})}
    pre_tw: list[tuple[int, bytes]] = []
    if genome.get("bpt") or rpool_m > 0:
        bss_tables = seeds.get("bss_ptr_tables", [])
        for bss_rva, stride, off in bss_tables:
            for k_i in range(8):
                gr = int(bss_rva) + k_i * int(stride) + int(off)
                if gr in go_rvas:
                    continue
                if tls_idx_rva is not None and not (gr + 8 <= tls_idx_rva - 7 or gr >= tls_idx_rva + 8):
                    continue
                p_tgt = get_node_vas()[0] if rpool_m > 0 else get_node_vas()[k_i & 3]
                pre_tw.append((get_image_base() + gr, struct.pack("<Q", p_tgt)))
    if rpool_m > 0:
        for gr in seeds.get("ptr_globals", []):
            gr_i = int(gr)
            if gr_i in go_rvas:
                continue
            if tls_idx_rva is not None and not (gr_i + 8 <= tls_idx_rva - 7 or gr_i >= tls_idx_rva + 8):
                continue
            pre_tw.append((get_image_base() + gr_i, struct.pack("<Q", get_node_vas()[0])))
    if pre_tw:
        tw = pre_tw + tw

    c_item["temp_writes"] = tw
    return c_item


__all__ = ['annotations', 'Counter', 'defaultdict', 'deque', 'ProcessPoolExecutor', 'ThreadPoolExecutor', 'as_completed', 'dataclass', 'field', 'Path', 'Any', 'Callable', 'CS_ARCH_X86', 'CS_MODE_64', 'Cs', 'X86_OP_IMM', 'X86_OP_MEM', 'X86_OP_REG', 'X86_REG_GS', 'X86_REG_RIP', 'DEFAULT_MXCSR_OR', 'RUNTIME_INCLUDE_DIR', 'get_active_config', '_cfg_chkstk_rvas', 'get_default_db', 'get_sandbox_layout', 'StagedLedger', 'MutantSpec', 'generate_auto_mutants', 'MOCK_SLOT_STRIDE', 'PeContext', 'RelocatedCoff', 'Win64Double', 'Win64Float', 'Win64Mock', 'Win64MockV2', 'Win64Sandbox', 'Win64Vec4f', 'check_norm_asm_match', 'compile_win64_obj', 'diff_win64_fast', 'is_writable_rva', 'parse_and_relocate_coff', 'pe_func_sha256', 'rva_to_off', '_STUB_MEMCPY', '_STUB_MEMSET', '_get_pe_iat_map', '_get_pe_tls_index_rva', 'Win64SandboxV4', 'Win64SandboxV3', 'Win64RosettaSandboxV2', 'Win64RosettaSandbox', 'diff_win64_fast_v2', 'diff_win64_fast_v1', 'VERIFIED_STATUSES', '_V5_SEED_CS', '_VOLATILE_CANON_GPRS', '_GPR_LOAD_MNEMS', '_FP_MEM_MNEMS', '_HANDLE_MASK_CONSTS', '_NODE_PRE', '_ARG_SLOT_BASE', '_ARG_SLOT_STRIDE', '_ARG_MAX_POS', '_SIGNED_JCCS', '_FP_UCOMI_MNEMS', '_HD_F32', '_HD_F32_NEG', '_reg_canon_gpr', '_reg_width', '_mask_val', '_cmp_vals_for_imm', '_append_seed_vals', '_extract_hint_from_origin', 'extract_v5_seeds', '_pack_overlaid_windows', '_effective_deref_args', 'materialize_v5_case', '_clone_genome', '_IMD_PRESETS', 'materialize_icall_v2_case', '_VOLATILE_GPRS', '_clone_v6_genome', 'extract_v6_seeds', 'materialize_v6_case']
