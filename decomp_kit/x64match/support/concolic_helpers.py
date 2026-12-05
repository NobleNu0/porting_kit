"""x64match.support.concolic_helpers (auto-extracted & refactored support layer)."""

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
from x64match.support.seeding import *


# --- from phase5_v10_concolic.py:_shift_v10_heap ---
def _shift_v10_heap(v: int, off: int) -> int:
    return get_heap_base() + 0x10000 + ((v - get_heap_base() + off) % 0xEF0000)


# --- from phase5_v10_concolic.py:_rebuild_mock ---
def _rebuild_mock(
    mk: Win64Mock,
    *,
    ret_rax: int | list[int],
    ret_xmm0: Any = None,
    out_write_seq: list[bytes] | None = None,
) -> Win64Mock:
    rxmm = mk.ret_xmm0 if ret_xmm0 is None else ret_xmm0
    if out_write_seq is not None or isinstance(mk, Win64MockV2):
        ow_seq = out_write_seq if out_write_seq is not None else getattr(mk, "out_write_seq", [])
        return Win64MockV2(
            target_va=mk.target_va,
            ret_rax=ret_rax,
            ret_xmm0=rxmm,
            patch_text=mk.patch_text,
            slot_idx=mk.slot_idx,
            n_int_args=mk.n_int_args,
            check_xmm0=mk.check_xmm0,
            n_xmm_args=mk.n_xmm_args,
            out_write_mask=mk.out_write_mask,
            out_write_len=mk.out_write_len,
            out_write_seq=ow_seq,
        )
    return Win64Mock(
        target_va=mk.target_va,
        ret_rax=ret_rax,
        ret_xmm0=rxmm,
        patch_text=mk.patch_text,
        slot_idx=mk.slot_idx,
        n_int_args=mk.n_int_args,
        check_xmm0=mk.check_xmm0,
        n_xmm_args=mk.n_xmm_args,
        out_write_mask=mk.out_write_mask,
        out_write_len=mk.out_write_len,
    )


# --- from phase5_v10_concolic.py:_apply_v10_mk_overrides ---
def _apply_v10_mk_overrides(mks: list[Win64Mock], mk_ov: dict[str, Any]) -> list[Win64Mock]:
    out_mks: list[Win64Mock] = []
    for mi, mk in enumerate(mks):
        key = _mock_key(mi, mk)
        ov = mk_ov.get(key)
        if not isinstance(ov, dict):
            out_mks.append(mk)
            continue
        r_list = (
            [int(v) & 0xFFFFFFFFFFFFFFFF for v in ov["r"]]
            if "r" in ov
            else (list(mk.ret_rax) if isinstance(mk.ret_rax, list) else [int(mk.ret_rax)])
        )
        if "x" in ov:
            x_list = [bytes.fromhex(str(h)).ljust(16, b"\x00")[:16] for h in ov["x"]]
        else:
            x_list = list(mk.ret_xmm0) if isinstance(mk.ret_xmm0, list) else [bytes(mk.ret_xmm0)]
        ow_list = (
            [bytes.fromhex(str(h)) if h else b"" for h in ov["ow"]]
            if "ow" in ov
            else None
        )
        out_mks.append(_rebuild_mock(mk, ret_rax=r_list, ret_xmm0=x_list, out_write_seq=ow_list))
    return out_mks


# --- from phase5_v10_concolic.py:_apply_v10_asym_heap ---
def _apply_v10_asym_heap(tw: list[tuple[int, bytes]], mode: int, arg_ptrs: set[int] | None = None) -> list[tuple[int, bytes]]:
    out_tw: list[tuple[int, bytes]] = []
    ptrs = arg_ptrs or set()
    for va, data in tw:
        if mode == 4 and get_heap_base() <= va < get_heap_base() + 0x1000000 and len(data) >= 512:
            buf = bytearray(max(len(data), 4096))
            buf[:len(data)] = data
            split = va + 0x200
            for ap in ptrs:
                if va <= ap < va + len(buf):
                    split = ap
                    break
            rel_split = split - va
            for off in range(0, rel_split - 7, 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if not (is_known_sandbox_or_pe_va(q)):
                    struct.pack_into("<Q", buf, off, 0)
            for off in range(rel_split, len(buf) - 7, 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if is_known_sandbox_or_pe_va(q):
                    continue
                for sub in (0, 4):
                    f = 1.5 + (((va + off + sub) * 37) % 509) * 0.25
                    struct.pack_into("<f", buf, off + sub, f)
            out_tw.append((va, bytes(buf)))
        elif get_heap_base() <= va < get_heap_base() + 0x1000000 and len(data) >= 8:
            buf = bytearray(data)
            for off in range(0, len(buf) - 7, 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if q != 0:
                    continue
                if mode == 1:
                    for sub in (0, 4):
                        f = -0.375 - (((va + off + sub) * 37) % 997) * 0.03125
                        struct.pack_into("<f", buf, off + sub, f)
                elif mode == 2:
                    for sub in (0, 4):
                        w = ((((va + off + sub) * 0x9E3779B1) ^ 0xA55A1357) & 0x7F7F7F7F) | 0x01030507
                        struct.pack_into("<I", buf, off + sub, w)
                elif mode == 3:
                    for bi in range(8):
                        buf[off + bi] = 1 + (((va + off + bi) * 13 + (bi * 3)) % 7)
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    return out_tw


# --- from phase5_v10_concolic.py:_starter_genomes_v10 ---
def _starter_genomes_v10(rec: dict[str, Any]) -> list[dict[str, Any]]:
    base = _starter_genomes(rec)
    jm = rec.get("jtbl_meta") or {}
    v10_front: list[dict[str, Any]] = [
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "hd": 1, "nzg": 1, "dp": 1, "v10_mk_allheap": 1},
        {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "hd": 2, "nzg": 1, "dp": 1, "bpt": 1, "v10_mk_allheap": 1},
    ]
    seen = {repr(g) for g in v10_front}
    merged = list(v10_front)
    for g in base:
        rg = repr(g)
        if rg not in seen:
            seen.add(rg)
            merged.append(g)
    cap = 20 if jm.get("sites") else 16
    return merged[:cap]


# --- from phase5_v10_concolic.py:_extra_polish_candidates ---
def _extra_polish_candidates(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    base_a = selected[0] if selected else None
    rich = [sp for sp in selected if any(k in sp for k in ("v9_mk", "v9_tw", "v9_ao"))]
    base_b = rich[0] if rich else (selected[-1] if selected else None)
    if base_b is not None:
        c0 = copy.deepcopy(base_b)
        c0.update({"v10_asym_heap": 4, "hz": 0, "nzg": 1, "dp": 1})
        cands.append(c0)
    if base_a is not None:
        c0b = copy.deepcopy(base_a)
        c0b.update({"v10_asym_heap": 4, "hz": 0, "nzg": 1, "dp": 1})
        cands.append(c0b)
    if base_b is not None:
        c1 = copy.deepcopy(base_b)
        c1.update({"v10_asym_heap": 1, "hz": 0, "nzg": 1, "dp": 1})
        cands.append(c1)
    if base_a is not None:
        c2 = copy.deepcopy(base_a)
        c2.update({"v10_asym_heap": 2, "hz": 0, "nzg": 1, "dp": 1})
        cands.append(c2)
    if base_b is not None:
        c3 = copy.deepcopy(base_b)
        c3.update({"v10_asym_heap": 3, "hz": 0, "nzg": 1, "dp": 1, "hd": 2})
        cands.append(c3)
    if base_a is not None:
        c4 = copy.deepcopy(base_a)
        c4.update({"v10_asym_heap": 3, "hz": 0, "nzg": 1, "dp": 1, "bpt": 1})
        cands.append(c4)
    if base_b is not None:
        c5 = copy.deepcopy(base_b)
        c5.update({"hd": 2, "hz": 0, "nzg": 1, "dp": 1, "bpt": 1, "v10_mk_allheap": 1})
        cands.append(c5)
    cands.extend(
        [
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "hd": 2, "dp": 1, "bpt": 1, "v10_asym_heap": 2, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "nzg": 1, "hd": 2, "dp": 1, "rpool": 1, "v10_asym_heap": 1, "v10_mk_allheap": 1},
            {"cl": 3, "sc": 2, "md": [0, 1, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "hd": 1, "dp": 1, "v10_asym_heap": 3, "v9_mk_disjoint": 1},
        ]
    )
    return cands


# --- from phase5_v12_concolic.py:_LEAF_NODE_BASE_VA ---


# --- from phase5_v12_concolic.py:_pe_has_swisstable ---
def _pe_has_swisstable(pe: PeContext | None, rec: dict[str, Any]) -> bool:
    if pe is None:
        return False
    try:
        rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
        ms = {i.mnemonic for i in pe.disasm(rva)}
        return ("vpbroadcastb" in ms) or ("vpcmpeqb" in ms and "vpmovmskb" in ms)
    except Exception:
        return False


# --- from phase5_v12_concolic.py:_build_v11_tls_rich_block ---
def _build_v11_tls_rich_block() -> bytes:
    """Build deterministic 512-byte TLS block populated with valid mapped heap pointers."""
    buf = bytearray(512)
    for off in range(0, 512, 8):
        ptr = get_tls_rich_ptr_base() + ((off // 8) * 0x100)
        struct.pack_into("<Q", buf, off, ptr)
    return bytes(buf)


# --- from phase5_v12_concolic.py:_stack_fault_zero_target ---
def _stack_fault_zero_target(s_fva: z3.BitVecRef) -> tuple[bool, int | None]:
    """Detect stack-anchored faulting addresses and compute zeroed-index in-frame VA."""
    stk_lo = get_guest_stack_base()
    stk_hi = get_guest_stack_base() + get_guest_stack_size()
    stk_leaves: list[int] = []
    sym_vars: list[z3.ExprRef] = []
    seen: set[int] = set()
    stack: list[z3.ExprRef] = [s_fva]
    nodes_visited = 0
    while stack and nodes_visited < 512:
        n = stack.pop()
        nid = n.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        nodes_visited += 1
        if z3.is_bv_value(n):
            if n.size() == 64:
                val = n.as_long()
                if stk_lo <= val < stk_hi:
                    stk_leaves.append(val)
        elif z3.is_const(n) and z3.is_bv(n):
            sym_vars.append(n)
        else:
            for ch in n.children():
                stack.append(ch)
    if not stk_leaves:
        return False, None
    lo_stk = max(stk_leaves)
    try:
        subs = [(v, z3.BitVecVal(0, v.size())) for v in sym_vars]
        zero_eval = z3.simplify(z3.substitute(s_fva, subs) if subs else s_fva)
        if z3.is_bv_value(zero_eval):
            zv = zero_eval.as_long()
            if lo_stk <= zv < get_guest_rsp_init():
                return True, zv
    except Exception:
        pass
    return True, None


# --- from phase5_v12_concolic.py:_apply_v11_deep_heap ---
def _apply_v11_deep_heap(
    tw: list[tuple[int, bytes]],
    mode: int = 1,
    skip_offs: set[int] | None = None,
    skip_vas: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Populate slots in [+0x00..+0x400) with chained heap ptrs + small loop counts and seed 2-level targets."""
    out_tw: list[tuple[int, bytes]] = []
    target_ptrs: set[int] = set()
    existing_vas = {int(va) for va, _ in tw}
    sk_o = skip_offs or set()
    sk_v = skip_vas or set()
    for va, data in tw:
        if (
            get_heap_base() <= va < get_heap_base() + 0x1000000
            and va != get_leaf_node_base()
            and not (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
            and len(data) >= 64
        ):
            buf = bytearray(data)
            lim = min(len(buf), 0x400) - 7
            for idx_q, off in enumerate(range(0, lim, 8)):
                if (off & ~7) in sk_o or ((va + off) & ~7) in sk_v:
                    continue
                q = struct.unpack_from("<Q", buf, off)[0]
                if mode >= 2:
                    if is_known_sandbox_or_pe_va(q):
                        continue
                elif q != 0:
                    continue
                if (idx_q & 1) == 0:
                    ptr = get_deep_heap_ptr_base() + (((off // 8) & 0x3F) * 0x200)
                    struct.pack_into("<Q", buf, off, ptr)
                    target_ptrs.add(ptr)
                else:
                    cnt = 2 + (idx_q % 3)  # small loop count: 2, 3, or 4
                    struct.pack_into("<II", buf, off, cnt, 1)
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))

    if target_ptrs:
        t_buf = bytearray(64)
        for ti, toff in enumerate(range(0, 64, 8)):
            if (ti & 1) == 0:
                struct.pack_into("<Q", t_buf, toff, get_leaf_node_base())
            else:
                struct.pack_into("<II", t_buf, toff, 2, 1)
        t_bytes = bytes(t_buf)
        for tptr in sorted(target_ptrs):
            if tptr not in existing_vas:
                out_tw.append((tptr, t_bytes))
    return out_tw


# --- from phase5_v12_concolic.py:_extract_v11_deep_skip ---
def _extract_v11_deep_skip(
    rec: dict[str, Any],
    args: list[Any],
) -> tuple[set[int], set[int]]:
    """Collect aligned offsets and field VAs for scalar/float/cmp fields so `_apply_v11_deep_heap` never clobbers them."""
    seeds = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    skip_offs: set[int] = set()
    skip_vas: set[int] = set()

    def _note_arg_field(ai: int, d: int) -> None:
        skip_offs.add(int(d) & ~7)
        if 0 <= ai < len(args) and isinstance(args[ai], int) and get_heap_base() <= args[ai] < get_heap_base() + 0x1000000:
            skip_vas.add((int(args[ai]) + int(d)) & ~7)

    for item in seeds.get("scalar_offs") or []:
        _note_arg_field(int(item[0]), int(item[1]))
    for item in seeds.get("float_offs") or []:
        _note_arg_field(int(item[0]), int(item[1]))
    for item in seeds.get("mem_cmps") or []:
        _note_arg_field(int(item[0]), int(item[1]))
    for key_n in ("node_scalar_offs", "node_float_offs", "node_cmps"):
        for item in seeds.get(key_n) or []:
            d = int(item[0])
            skip_offs.add(d & ~7)
            for nv_off in (0x10200, 0x14200, 0x18200, 0x1C200):
                skip_vas.add((get_heap_base() + nv_off + d) & ~7)
    return skip_offs, skip_vas


# --- from phase5_v12_concolic.py:_rec_has_tls ---
def _rec_has_tls(rec: dict[str, Any]) -> bool:
    seeds = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    return bool(seeds.get("tls_fields") or seeds.get("tls_ptr_offs") or seeds.get("tls_cmps"))


# --- from phase5_v12_concolic.py:_extra_polish_candidates_v11 ---
def _extra_polish_candidates_v11(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cands = _extra_polish_candidates(selected)
    base_a = selected[0] if selected else None
    rich = [sp for sp in selected if any(k in sp for k in ("v9_mk", "v9_tw", "v9_ao"))]
    base_b = rich[0] if rich else (selected[-1] if selected else None)
    extra_v11: list[dict[str, Any]] = []
    for b in (base_b, base_a):
        if b is None:
            continue
        for patch in (
            {"v11_mk_loop": 1, "hz": 0, "nzg": 1, "dp": 1},
            {"v11_mk_loop": 2, "hz": 0, "nzg": 1, "v11_deep_heap": 1},
            {"v11_tls_rich": 1, "v11_deep_heap": 1, "hz": 0, "nzg": 1},
            {"v11_ow_range": 1, "hz": 0, "nzg": 1},
            {"v11_close_ptrs": 1, "hz": 0},
            {"v11_all_ptr_args": 1, "hz": 0, "dp": 1},
            {"v11_fp_profile": 2, "hz": 0},
        ):
            cp = copy.deepcopy(b)
            if "v11_mk_loop" in patch:
                cp.pop("v10_mk_allheap", None)
            cp.update(patch)
            extra_v11.append(cp)
    extra_v11.extend([
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v11_mk_loop": 1, "v11_deep_heap": 1, "v11_ow_range": 1},
        {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "nzg": 1, "v11_mk_loop": 2, "v11_tls_rich": 1, "v11_close_ptrs": 1},
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "rpool": 1, "v11_deep_heap": 1, "v11_all_ptr_args": 1, "v11_fp_profile": 2},
    ])
    return extra_v11 + cands


# --- from phase5_v8_concolic.py:HEAP_SIZE ---
HEAP_SIZE: int = 0x01000000


# --- from phase5_v8_concolic.py:_CS ---
_CS = Cs(CS_ARCH_X86, CS_MODE_64)
_CS.detail = True


# --- from phase5_v8_concolic.py:_SENTINEL_GPRS ---
_SENTINEL_GPRS: dict[str, int] = {
    "rbx": 0x1111111122222222,
    "rbp": 0x2222222233333333,
    "rdi": 0x3333333344444444,
    "rsi": 0x4444444455555555,
    "r12": 0x5555555566666666,
    "r13": 0x6666666677777777,
    "r14": 0x7777777788888888,
    "r15": 0x8888888899999999,
}


# --- from phase5_v8_concolic.py:_ARG_GPR_4 ---
_ARG_GPR_4 = ("rcx", "rdx", "r8", "r9")


# --- from phase5_v8_concolic.py:_CANON_JCC ---
_CANON_JCC = {
    "jz": "je", "jnz": "jne", "jc": "jb", "jnae": "jb", "jnc": "jae", "jnb": "jae",
    "jna": "jbe", "jnbe": "ja", "jnge": "jl", "jng": "jle", "jnle": "jg", "jnl": "jge",
    "jpe": "jp", "jpo": "jnp",
}


# --- from phase5_v8_concolic.py:_SHIFT_OP ---
_SHIFT_OP = frozenset({"shl", "sal", "shr", "sar", "rol", "ror"})


# --- from phase5_v8_concolic.py:_POPCNT_LUT ---
_POPCNT_LUT = bytes(bin(i).count("1") for i in range(256))


# --- from phase5_v8_concolic.py:_u64 ---
def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


# --- from phase5_v8_concolic.py:_u128 ---
def _u128(x: int) -> int:
    return x & ((1 << 128) - 1)


# --- from phase5_v8_concolic.py:_u256 ---
def _u256(x: int) -> int:
    return x & ((1 << 256) - 1)


# --- from phase5_v8_concolic.py:_f32_ftz ---
def _f32_ftz(val_bits: int) -> float:
    f = struct.unpack("<f", (val_bits & 0xFFFFFFFF).to_bytes(4, "little"))[0]
    if not math.isnan(f) and abs(f) < 1.1754943508222875e-38:
        return math.copysign(0.0, f)
    return f


# --- from phase5_v8_concolic.py:_pack_f32_ftz ---
def _pack_f32_ftz(f: float) -> int:
    if not math.isnan(f) and abs(f) < 1.1754943508222875e-38:
        f = math.copysign(0.0, f)
    try:
        return int.from_bytes(struct.pack("<f", f), "little")
    except OverflowError:
        return 0xFF800000 if f < 0 else 0x7F800000


# --- from phase5_v8_concolic.py:_sext ---
def _sext(val: int, src_bits: int, dst_bits: int = 64) -> int:
    mask_src = (1 << src_bits) - 1
    v = val & mask_src
    if v & (1 << (src_bits - 1)):
        v -= 1 << src_bits
    return v & ((1 << dst_bits) - 1)


# --- from phase5_v8_concolic.py:_norm_cc ---
def _norm_cc(mnem: str) -> str:
    return _CANON_JCC.get(mnem, mnem)


# --- from phase5_v8_concolic.py:_mock_key ---
def _mock_key(mi: int, mk: Win64Mock) -> str:
    if getattr(mk, "patch_text", True):
        return f"va:0x{int(mk.target_va):x}"
    slot = mk.slot_idx if mk.slot_idx is not None else mi
    return f"slot:{int(slot)}"


# --- from phase5_v8_concolic.py:_is_icall_rec ---
def _is_icall_rec(rec: dict[str, Any]) -> bool:
    im = rec.get("icall_meta") or {}
    return bool(im.get("has_icall") or im.get("slot_arities") or im.get("site_count"))


# --- from phase5_v8_concolic.py:_disasm_at ---
def _disasm_at(pe: PeContext, va: int) -> Any | None:
    rva = va - get_image_base()
    off = pe.rva_to_off(rva)
    if off is None:
        return None
    code = pe.exe[off : off + 16]
    if not code:
        return None
    insns = list(_CS.disasm(code, va, count=1))
    return insns[0] if insns else None


# --- from phase5_v8_concolic.py:_bv_msb ---
def _bv_msb(x: z3.BitVecRef) -> z3.BitVecRef:
    w = x.size()
    return z3.Extract(w - 1, w - 1, x)


# --- from phase5_v8_concolic.py:_bv_parity8 ---
def _bv_parity8(byte_bv: z3.BitVecRef) -> z3.BoolRef:
    p = z3.Extract(0, 0, byte_bv)
    for bit in range(1, 8):
        p = p ^ z3.Extract(bit, bit, byte_bv)
    return p == z3.BitVecVal(0, 1)


# --- from phase5_v8_concolic.py:_collect_var_names ---
def _collect_var_names(exprs: list[z3.ExprRef]) -> set[str]:
    """Iterative O(AST nodes) collection of uninterpreted BitVec symbol names."""
    out: set[str] = set()
    seen: set[int] = set()
    stack: list[z3.ExprRef] = list(exprs)
    while stack:
        e = stack.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        n = e.num_args()
        if n == 0:
            if e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                out.add(e.decl().name())
        else:
            for i in range(n):
                stack.append(e.arg(i))
    return out


# --- from phase5_v9_concolic.py:GUEST_RET_SENTINEL ---
GUEST_RET_SENTINEL: int = 0xDEAD0000DEAD0000


# --- from phase5_v9_concolic.py:_out_ptrs_m1() ---
def _out_ptrs_m1() -> tuple[int, ...]:
    hb = get_heap_base()
    return (hb + 0x18200, hb + 0x1C200, hb + 0x14200, hb + 0x1E200)


# --- from phase5_v9_concolic.py:_OUT_FLOATS_M5 ---
_OUT_FLOATS_M5: tuple[int, ...] = (0x3F800000, 0xBF000000, 0x40000000, 0x3E800000)


# --- from phase5_v9_concolic.py:_clear_sb_coff_tags ---
def _clear_sb_coff_tags(sb: Any) -> None:
    for attr in ("_loaded_v6_tag", "_loaded_v5_role", "_loaded_v8_tag", "_loaded_v9_tag"):
        if hasattr(sb, attr):
            try:
                delattr(sb, attr)
            except Exception:
                setattr(sb, attr, None)


# --- from phase5_v9_concolic.py:_V9_PE_MEM_CACHE ---
_V9_PE_MEM_CACHE: tuple[int, list[tuple[int, int, memoryview, bool]], bytes] | None = None


# --- from phase5_v9_concolic.py:_get_pe_mem_meta ---
def _get_pe_mem_meta(pe: PeContext) -> tuple[list[tuple[int, int, memoryview, bool]], bytes]:
    global _V9_PE_MEM_CACHE
    pid = id(pe)
    if _V9_PE_MEM_CACHE is not None and _V9_PE_MEM_CACHE[0] == pid:
        return _V9_PE_MEM_CACHE[1], _V9_PE_MEM_CACHE[2]
    mv = memoryview(pe.exe)
    secs: list[tuple[int, int, memoryview, bool]] = []
    for s in pe.sections:
        va = get_image_base() + int(s["vaddr"])
        vsz = max(int(s["vsize"]), int(s["rsize"]))
        vsz_pg = (vsz + 0xFFF) & ~0xFFF
        roff = int(s["roff"])
        rsz = int(s["rsize"])
        raw = mv[roff : roff + rsz] if rsz > 0 else memoryview(b"")
        is_w = (int(s["chars"]) & 0x80000000) != 0 and s["name"] != ".text"
        secs.append((va, va + vsz_pg, raw, is_w))
    tls_bytes = b""
    try:
        pe_off = struct.unpack_from("<I", pe.exe, 0x3C)[0]
        magic = struct.unpack_from("<H", pe.exe, pe_off + 24)[0]
        dd_off = pe_off + 24 + (112 if magic == 0x20B else 96)
        tls_rva, tls_sz = struct.unpack_from("<II", pe.exe, dd_off + 9 * 8)
        if tls_rva and tls_sz >= 16:
            toff = pe.rva_to_off(tls_rva)
            if toff is not None:
                st_va, en_va = struct.unpack_from("<QQ", pe.exe, toff)
                if en_va > st_va >= get_image_base():
                    raw_off = pe.rva_to_off(st_va - get_image_base())
                    if raw_off is not None:
                        tlen = min(0x10000, int(en_va - st_va))
                        tls_bytes = bytes(pe.exe[raw_off : raw_off + tlen])
    except Exception:
        tls_bytes = b""
    _V9_PE_MEM_CACHE = (pid, secs, tls_bytes)
    return secs, tls_bytes


# --- from phase5_v9_concolic.py:_f64_ftz ---
def _f64_ftz(val_bits: int) -> float:
    f = struct.unpack("<d", (val_bits & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"))[0]
    if not math.isnan(f) and abs(f) < 2.2250738585072014e-308:
        return math.copysign(0.0, f)
    return f


# --- from phase5_v9_concolic.py:_pack_f64_ftz ---
def _pack_f64_ftz(f: float) -> int:
    if not math.isnan(f) and abs(f) < 2.2250738585072014e-308:
        f = math.copysign(0.0, f)
    try:
        return int.from_bytes(struct.pack("<d", f), "little")
    except OverflowError:
        return 0xFFF0000000000000 if f < 0 else 0x7FF0000000000000


# --- from phase5_v9_concolic.py:_cmp_float_cc ---
def _cmp_float_cc(f1: float, f2: float, pred: int) -> bool:
    u = math.isnan(f1) or math.isnan(f2)
    p = pred & 0x1F
    if p in (0, 8, 16, 24):
        return (not u) and f1 == f2
    if p in (1, 9, 17, 25):
        return (not u) and f1 < f2
    if p in (2, 10, 18, 26):
        return (not u) and f1 <= f2
    if p in (3, 11, 19, 27):
        return u
    if p in (4, 12, 20, 28):
        return u or f1 != f2
    if p in (5, 13, 21, 29):
        return u or (not (f1 < f2))
    if p in (6, 14, 22, 30):
        return u or (not (f1 <= f2))
    if p in (7, 15, 23, 31):
        return not u
    return False


# --- from phase5_v9_concolic.py:materialize_v9_case ---
def materialize_v9_case(
    rec: dict[str, Any],
    pe: PeContext,
    case_spec: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically materialize a base v6/icall_v2 genome plus V9 owm_mode and Z3 patches."""
    if _is_icall_rec(rec):
        c_item = materialize_icall_v2_case(rec, pe, case_spec)
    else:
        c_item = materialize_v6_case(rec, pe, case_spec, is_icall=False)

    args = list(c_item["args"])
    tw = list(c_item["temp_writes"])
    mks: list[Win64Mock] = list(c_item["mocks"])
    used_icall_slots: set[int] = {
        int(mk.slot_idx)
        for mk in mks
        if (not mk.patch_text) and mk.slot_idx is not None
    }
    if _is_icall_rec(rec):
        used_icall_slots.update(range(248, 256))
    used_direct_slots: set[int] = set()
    free_slots = [s for s in range(256) if s not in used_icall_slots]
    free_i = 0
    dedup_mks: list[Win64Mock] = []
    for mk in mks:
        if mk.patch_text:
            sl = int(mk.slot_idx) if mk.slot_idx is not None else -1
            if sl < 0 or sl >= 256 or sl in used_icall_slots or sl in used_direct_slots:
                while free_i < len(free_slots) and free_slots[free_i] in used_direct_slots:
                    free_i += 1
                if free_i < len(free_slots):
                    sl = free_slots[free_i]
                    free_i += 1
            used_direct_slots.add(sl)
            if sl != mk.slot_idx:
                if isinstance(mk, Win64MockV2):
                    mk = Win64MockV2(
                        target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                        patch_text=mk.patch_text, slot_idx=sl, n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                        out_write_mask=mk.out_write_mask, out_write_len=mk.out_write_len,
                        out_write_seq=mk.out_write_seq,
                    )
                else:
                    mk = Win64Mock(
                        target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                        patch_text=mk.patch_text, slot_idx=sl, n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                        out_write_mask=mk.out_write_mask, out_write_len=mk.out_write_len,
                    )
        dedup_mks.append(mk)
    mks = dedup_mks
    xo = dict(c_item.get("xmm_override") or {})
    pks: list[str] = rec.get("param_kinds") or []

    # Apply owm_mode (0..6) uniformly across BOTH direct and icall mocks!
    owm_raw = case_spec.get("owm_mode")
    owm_mode = int(owm_raw) if owm_raw is not None else (6 if case_spec.get("owm_off") else 0)
    if owm_mode == 6:
        for mk in mks:
            mk.out_write_mask = 0
            mk.out_write_len = 0
    elif 1 <= owm_mode <= 5:
        for mk in mks:
            if (int(mk.out_write_mask or 0) & 0xFF) != 0:
                mk.out_write_mask = (int(mk.out_write_mask) & 0xFF) | ((owm_mode & 0x7) << 8)

    ao_ov = case_spec.get("v9_ao") or case_spec.get("v8_ao")
    if isinstance(ao_ov, dict):
        xo_ov_pre = case_spec.get("v9_xo") or case_spec.get("v8_xo") or {}
        for sk, val in ao_ov.items():
            ai = int(sk)
            if 0 <= ai < len(args):
                ival = int(val) & 0xFFFFFFFFFFFFFFFF
                pk = pks[ai] if ai < len(pks) else "u64"
                if pk == "f32" and ai < 4 and str(ai) not in xo_ov_pre:
                    xo[ai] = (ival & 0xFFFFFFFF).to_bytes(4, "little") + b"\x00" * 12
                elif pk == "f64" and ai < 4 and str(ai) not in xo_ov_pre:
                    xo[ai] = ival.to_bytes(8, "little") + b"\x00" * 8
                else:
                    args[ai] = ival

    xo_ov = case_spec.get("v9_xo") or case_spec.get("v8_xo")
    if isinstance(xo_ov, dict):
        for sk, hx in xo_ov.items():
            xi = int(sk)
            if 0 <= xi < 4:
                xb = bytes.fromhex(str(hx))
                if len(xb) < 16:
                    xb = xb + b"\x00" * (16 - len(xb))
                xo[xi] = xb[:16]

    tw_ov = case_spec.get("v9_tw") or case_spec.get("v8_tw")
    if isinstance(tw_ov, list):
        for entry in tw_ov:
            va = int(entry[0])
            bs = bytes.fromhex(str(entry[1]))
            if bs:
                tw.append((va, bs))

    mk_ov = case_spec.get("v9_mk") or case_spec.get("v8_mk")
    if isinstance(mk_ov, dict):
        new_mks: list[Win64Mock] = []
        for mi, mk in enumerate(mks):
            key = _mock_key(mi, mk)
            ov = mk_ov.get(key)
            if not isinstance(ov, dict):
                new_mks.append(mk)
                continue
            r_list = [int(v) & 0xFFFFFFFFFFFFFFFF for v in ov["r"]] if "r" in ov else (
                list(mk.ret_rax) if isinstance(mk.ret_rax, list) else [int(mk.ret_rax)]
            )
            if "x" in ov:
                x_list = [bytes.fromhex(str(h)).ljust(16, b"\x00")[:16] for h in ov["x"]]
            else:
                x_list = list(mk.ret_xmm0) if isinstance(mk.ret_xmm0, list) else [bytes(mk.ret_xmm0)]
            if "ow" in ov:
                ow_list = [bytes.fromhex(str(h)) if h else b"" for h in ov["ow"]]
                new_mks.append(
                    Win64MockV2(
                        target_va=mk.target_va,
                        ret_rax=r_list,
                        ret_xmm0=x_list,
                        patch_text=mk.patch_text,
                        slot_idx=mk.slot_idx,
                        n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0,
                        n_xmm_args=mk.n_xmm_args,
                        out_write_mask=mk.out_write_mask,
                        out_write_len=mk.out_write_len,
                        out_write_seq=ow_list,
                    )
                )
            else:
                new_mks.append(
                    Win64Mock(
                        target_va=mk.target_va,
                        ret_rax=r_list,
                        ret_xmm0=x_list,
                        patch_text=mk.patch_text,
                        slot_idx=mk.slot_idx,
                        n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0,
                        n_xmm_args=mk.n_xmm_args,
                        out_write_mask=mk.out_write_mask,
                        out_write_len=mk.out_write_len,
                    )
                )
        mks = new_mks

    if case_spec.get("v9_mk_disjoint"):
        def _shift_heap_va(v: int, off: int) -> int:
            return get_heap_base() + 0x10000 + ((v - get_heap_base() + off) % 0xEF0000)

        def _with_ret_rax(mk: Win64Mock, ret_rax: int | list[int]) -> Win64Mock:
            if isinstance(mk, Win64MockV2):
                return Win64MockV2(
                    target_va=mk.target_va,
                    ret_rax=ret_rax,
                    ret_xmm0=mk.ret_xmm0,
                    patch_text=mk.patch_text,
                    slot_idx=mk.slot_idx,
                    n_int_args=mk.n_int_args,
                    check_xmm0=mk.check_xmm0,
                    n_xmm_args=mk.n_xmm_args,
                    out_write_mask=mk.out_write_mask,
                    out_write_len=mk.out_write_len,
                    out_write_seq=mk.out_write_seq,
                )
            return Win64Mock(
                target_va=mk.target_va,
                ret_rax=ret_rax,
                ret_xmm0=mk.ret_xmm0,
                patch_text=mk.patch_text,
                slot_idx=mk.slot_idx,
                n_int_args=mk.n_int_args,
                check_xmm0=mk.check_xmm0,
                n_xmm_args=mk.n_xmm_args,
                out_write_mask=mk.out_write_mask,
                out_write_len=mk.out_write_len,
            )

        disjoint_mks: list[Win64Mock] = []
        for mi, mk in enumerate(mks):
            if not mk.patch_text:
                disjoint_mks.append(mk)
                continue
            r_vals = list(mk.ret_rax) if isinstance(mk.ret_rax, list) else [int(mk.ret_rax)]
            heap_vals = [v for v in r_vals if get_heap_base() <= v < get_heap_base() + 0x1000000]
            if not heap_vals:
                disjoint_mks.append(mk)
                continue
            mock_off = (mi % 16) * 0x40000
            if len(heap_vals) == len(r_vals) and len(set(heap_vals)) == 1 and len(r_vals) < 8:
                base_h = heap_vals[0]
                new_r: int | list[int] = [
                    _shift_heap_va(base_h, mock_off + ci * 0x4000) for ci in range(8)
                ]
            elif isinstance(mk.ret_rax, list):
                seen_h: dict[int, int] = {}
                new_r = []
                for v in r_vals:
                    if get_heap_base() <= v < get_heap_base() + 0x1000000:
                        cnt = seen_h.get(v, 0)
                        seen_h[v] = cnt + 1
                        new_r.append(_shift_heap_va(v, mock_off + cnt * 0x4000))
                    else:
                        new_r.append(v)
            else:
                new_r = _shift_heap_va(r_vals[0], mock_off)
            disjoint_mks.append(_with_ret_rax(mk, new_r))
        mks = disjoint_mks

    out: dict[str, Any] = {"args": args, "temp_writes": tw, "mocks": mks}
    if xo:
        out["xmm_override"] = xo
    return out


# --- from phase5_v9_concolic.py:PathEvent ---
@dataclass
class PathEvent:
    step_i: int
    br_idx: int
    taken: bool
    cond_z3: z3.BoolRef | None


# --- from phase5_v9_concolic.py:SwitchEvent ---
@dataclass
class SwitchEvent:
    step_i: int
    jmp_rva: int
    arm_base_idx: int
    tcnt: int
    idx_c: int
    idx_s: z3.BitVecRef | None
    chosen_arm: int
    arm_by_idx: list[int]


# --- from phase5_v9_concolic.py:_starter_genomes ---
def _starter_genomes(rec: dict[str, Any]) -> list[dict[str, Any]]:
    deref = _effective_deref_args(rec)
    seeds = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    has_hm = 1 if seeds.get("has_handle_mask") else 0
    has_bpt = bool(seeds.get("bss_ptr_tables"))
    has_arr = bool(seeds.get("arr_loop_matches"))
    has_owm = bool(rec.get("post_call_out_masks")) or bool((rec.get("icall_meta") or {}).get("icall_out_masks"))
    ptr_set = {(int(ai), int(d)) for ai, d in seeds.get("ptr_offs", [])}
    jm = rec.get("jtbl_meta") or {}
    sw_starters: list[dict[str, Any]] = []
    if jm.get("sites"):
        disc_hints = jm.get("disc_hints") or []
        max_tcnt = int(jm.get("max_tcnt", 8))
        biases = sorted({int(b) for _, _, b in disc_hints} | {0})
        seen_sv: set[int] = set()
        for b in biases[:2]:
            for k_sw in range(min(max_tcnt, 8)):
                sv = (b + k_sw) & 0xFFFFFFFF
                if sv not in seen_sv:
                    seen_sv.add(sv)
                    g_sw: dict[str, Any] = {"cl": 2, "sc": sv, "md": [sv, 0, sv, 0], "dv": 1, "hz": 0}
                    ao_sw = {str(int(ha)): sv for ha, hm, _ in disc_hints if ha is not None and hm is None}
                    if ao_sw:
                        g_sw["ao"] = ao_sw
                    mo_sw = {f"{int(ha)}:{int(hm)}": [4, sv] for ha, hm, _ in disc_hints if ha is not None and hm is not None}
                    if mo_sw:
                        g_sw["mo"] = mo_sw
                    sw_starters.append(g_sw)

    out: list[dict[str, Any]] = [
        {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": has_hm, "hd": 1},
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 0, "hz": has_hm, "hd": 2},
    ]
    if sw_starters:
        out.extend(sw_starters[:4])
    if has_owm:
        out.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": has_hm, "hd": 1, "owm_mode": 1})
        out.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "owm_mode": 2})
    if has_hm or has_bpt:
        out.append({"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "bpt": 1, "rpool": 1})
        out.append({"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "hd": 1, "bpt": 1, "rpool": 2})
        if has_hm:
            out.append({"cl": 4, "sc": 0x1FFFF, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "bpt": 1})
    out.extend([
        {"cl": 0, "sc": 0, "md": [0, 0, 0, 0], "dv": 1, "hz": 0, "nzg": 1},
        {"cl": 2, "sc": 0, "md": [0, 0, 0, 0], "dv": 0, "hz": 0},
    ])
    if has_arr:
        out.append({"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "hd": 1, "arr_m": 1})
    if deref:
        out.append({"cl": 1, "sc": 0, "md": [0, 0, 0, 0], "nd": [min(deref)]})
    mem_cmps = seeds.get("mem_cmps") or []
    if mem_cmps:
        splash_mo = {
            f"{int(ai)}:{int(d)}": [int(w), int(vs[0])]
            for ai, d, w, vs in mem_cmps[:8]
            if vs and (int(ai), int(d)) not in ptr_set
        }
        if splash_mo:
            out.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": has_hm, "mo": splash_mo})
        for ai, d, w, vs in mem_cmps[:2]:
            if vs:
                out.append({"cl": 2, "sc": 1, "md": [0, 0, 0, 0], "mo": {f"{int(ai)}:{int(d)}": [int(w), int(vs[-1])]}})
    node_cmps = seeds.get("node_cmps") or []
    if node_cmps:
        ns = {str(int(fd)): [int(w), int(vs[0]), 0] for fd, w, vs in node_cmps[:6] if vs}
        if ns:
            out.append({"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": has_hm, "no": ns})
    for ai, _w, vs in (seeds.get("arg_cmps") or [])[:2]:
        if int(ai) not in deref and vs:
            out.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "ao": {str(int(ai)): int(vs[0])}})
    for gr, w, vs in (seeds.get("global_cmps") or [])[:2]:
        if vs:
            out.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "go": {str(int(gr)): [int(w), int(vs[0])]}})
    for cr, ix_f, vs in (seeds.get("call_flips") or [])[:2]:
        if vs:
            out.append({"cl": 2, "sc": 1, "md": [0, 0, 0, 0], "dv": 1, "co": {str(int(cr)): [int(ix_f), [int(vs[0])]]}})
    if len(sw_starters) > 4:
        out.extend(sw_starters[4:])
    return out[:14]


# --- from phase5_v9_concolic.py:_compute_v9_cov_target ---
def _compute_v9_cov_target(
    covered_slots: set[int],
    n_br: int,
    trap_set: set[int],
    loop_groups: list[list[int]],
    arm_cov_base: int,
    n_unique_non_trap_arms: int,
    non_trap_arm_slots: set[int],
) -> tuple[bool, bool, set[int], int, set[int], int]:
    """V9 coverage gate over JCC edges AND switch arms."""
    hit_loops = sum(
        1
        for grp in loop_groups
        if any(((b * 2) in covered_slots and (b * 2 + 1) in covered_slots) for b in grp)
    )
    req_loops = len(loop_groups) if len(loop_groups) <= 1 else max(1, (len(loop_groups) + 1) // 2)
    missing_loop = hit_loops < req_loops

    br_slots = {s for s in covered_slots if s < arm_cov_base}
    non_trap_cov = br_slots - trap_set
    tot_non_trap = max(0, 2 * n_br - len(trap_set))
    pct = 100 if n_br <= 2 else (80 if n_br <= 6 else (72 if n_br <= 12 else (65 if n_br <= 24 else 55)))
    req_edges = (tot_non_trap * pct + 99) // 100

    if n_unique_non_trap_arms > 0:
        cov_arms = {s for s in covered_slots if s >= arm_cov_base and s in non_trap_arm_slots}
        if n_unique_non_trap_arms <= 4:
            req_arms = n_unique_non_trap_arms
        elif n_unique_non_trap_arms <= 16:
            req_arms = max(3, (n_unique_non_trap_arms * 50 + 99) // 100)
        else:
            req_arms = min(12, max(4, (n_unique_non_trap_arms * 35 + 99) // 100))
    else:
        cov_arms = set()
        req_arms = 0

    done = (not missing_loop) and (len(non_trap_cov) >= req_edges) and (len(cov_arms) >= req_arms)
    return done, missing_loop, non_trap_cov, req_edges, cov_arms, req_arms


# --- from phase5_v9_concolic.py:_select_v9_cases ---
def _select_v9_cases(
    verified: list[tuple[dict[str, Any], set[int], tuple[bool, bool, Any], dict[str, Any]]],
    covered_edges: set[int],
    rk: str,
    n_br: int,
    trap_set: set[int],
    loop_groups: list[list[int]],
    non_trap_arm_slots: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Compact verified case pool to <= 12 cases preserving loops, switch arms, edges, effects, and return diversity."""
    selected_idx: list[int] = []
    used_idx: set[int] = set()
    max_keep = 16 if non_trap_arm_slots else 12
    uncovered = set(covered_edges - trap_set)
    uncovered_arms = (set(covered_edges) & non_trap_arm_slots) if non_trap_arm_slots else set()

    def _pin(i: int) -> None:
        if i not in used_idx:
            used_idx.add(i)
            selected_idx.append(i)
            uncovered.difference_update(verified[i][1])
            uncovered_arms.difference_update(verified[i][1])

    for grp in loop_groups:
        if len(selected_idx) >= max_keep:
            break
        both = [i for i, (_g, es, _o, _c) in enumerate(verified) if any(((b * 2) in es and (b * 2 + 1) in es) for b in grp)]
        if both:
            _pin(max(both, key=lambda i: (len(verified[i][1] & uncovered), len(verified[i][1]))))

    if not any(verified[i][2][0] for i in selected_idx):
        wc = [i for i, (_g, _es, o, _c) in enumerate(verified) if i not in used_idx and o[0]]
        if wc:
            _pin(max(wc, key=lambda i: len(verified[i][1])))
    if not any(verified[i][2][1] for i in selected_idx):
        cc = [i for i, (_g, _es, o, _c) in enumerate(verified) if i not in used_idx and o[1]]
        if cc:
            _pin(max(cc, key=lambda i: len(verified[i][1])))

    if rk != "void":
        seen_r = {verified[i][2][2] for i in selected_idx}
        for i, (_g, _es, o, _c) in enumerate(verified):
            if len(seen_r) >= 2 or len(selected_idx) >= max_keep:
                break
            if i not in used_idx and o[2] not in seen_r:
                _pin(i)
                seen_r.add(o[2])

    # Prioritize distinct switch arms before general greedy cover
    while uncovered_arms and len(selected_idx) < max_keep:
        best_i = max(
            (i for i in range(len(verified)) if i not in used_idx),
            key=lambda i: (len(verified[i][1] & uncovered_arms), len(verified[i][1] & uncovered)),
            default=-1,
        )
        if best_i == -1 or not (verified[best_i][1] & uncovered_arms):
            break
        _pin(best_i)

    while uncovered and len(selected_idx) < max_keep:
        best_i = max(
            (i for i in range(len(verified)) if i not in used_idx),
            key=lambda i: (len(verified[i][1] & uncovered), len(verified[i][1])),
            default=-1,
        )
        if best_i == -1 or not (verified[best_i][1] & uncovered):
            break
        _pin(best_i)

    for hd_t in (1, 2):
        if len(selected_idx) < max_keep and not any(int(verified[i][0].get("hd", 0)) == hd_t for i in selected_idx):
            cands_h = [i for i in range(len(verified)) if i not in used_idx and int(verified[i][0].get("hd", 0)) == hd_t]
            if cands_h:
                _pin(max(cands_h, key=lambda i: (len(verified[i][1]), 1 if verified[i][2][0] else 0, 1 if verified[i][2][1] else 0)))
    if len(selected_idx) < max_keep and not any(int(verified[i][0].get("rpool", 0) or 0) > 0 for i in selected_idx):
        cands_rp = [i for i in range(len(verified)) if i not in used_idx and int(verified[i][0].get("rpool", 0) or 0) > 0]
        if cands_rp:
            _pin(max(cands_rp, key=lambda i: (len(verified[i][1]), 1 if verified[i][2][0] else 0, 1 if verified[i][2][1] else 0)))

    min_keep = min(3, len(verified)) if (n_br == 0 and not non_trap_arm_slots) else min(5, len(verified))
    for i in range(len(verified)):
        if len(selected_idx) >= min_keep:
            break
        if i not in used_idx:
            _pin(i)

    selected_idx.sort()
    return [verified[i][0] for i in selected_idx]


# --- from phase5_v12_concolic.py:_V11_TLS_RICH_BYTES ---
_V11_TLS_RICH_BYTES = _build_v11_tls_rich_block()

__all__ = ['annotations', 'Counter', 'defaultdict', 'deque', 'ProcessPoolExecutor', 'ThreadPoolExecutor', 'as_completed', 'dataclass', 'field', 'Path', 'Any', 'Callable', 'CS_ARCH_X86', 'CS_MODE_64', 'Cs', 'X86_OP_IMM', 'X86_OP_MEM', 'X86_OP_REG', 'X86_REG_GS', 'X86_REG_RIP', 'DEFAULT_MXCSR_OR', 'RUNTIME_INCLUDE_DIR', 'get_active_config', '_cfg_chkstk_rvas', 'get_default_db', 'get_sandbox_layout', 'StagedLedger', 'MutantSpec', 'generate_auto_mutants', 'MOCK_SLOT_STRIDE', 'PeContext', 'RelocatedCoff', 'Win64Double', 'Win64Float', 'Win64Mock', 'Win64MockV2', 'Win64Sandbox', 'Win64Vec4f', 'check_norm_asm_match', 'compile_win64_obj', 'diff_win64_fast', 'is_writable_rva', 'parse_and_relocate_coff', 'pe_func_sha256', 'rva_to_off', '_STUB_MEMCPY', '_STUB_MEMSET', '_get_pe_iat_map', '_get_pe_tls_index_rva', 'Win64SandboxV4', 'Win64SandboxV3', 'Win64RosettaSandboxV2', 'Win64RosettaSandbox', 'diff_win64_fast_v2', 'diff_win64_fast_v1', 'VERIFIED_STATUSES', '_shift_v10_heap', '_rebuild_mock', '_apply_v10_mk_overrides', '_apply_v10_asym_heap', '_starter_genomes_v10', '_extra_polish_candidates', '_pe_has_swisstable', '_build_v11_tls_rich_block', '_stack_fault_zero_target', '_apply_v11_deep_heap', '_extract_v11_deep_skip', '_rec_has_tls', '_extra_polish_candidates_v11', 'HEAP_SIZE', '_CS', '_SENTINEL_GPRS', '_ARG_GPR_4', '_CANON_JCC', '_SHIFT_OP', '_POPCNT_LUT', '_u64', '_u128', '_u256', '_f32_ftz', '_pack_f32_ftz', '_sext', '_norm_cc', '_mock_key', '_is_icall_rec', '_disasm_at', '_bv_msb', '_bv_parity8', '_collect_var_names', 'GUEST_RET_SENTINEL', '_out_ptrs_m1', '_OUT_FLOATS_M5', '_clear_sb_coff_tags', '_V9_PE_MEM_CACHE', '_get_pe_mem_meta', '_f64_ftz', '_pack_f64_ftz', '_cmp_float_cc', 'materialize_v9_case', 'PathEvent', 'SwitchEvent', '_starter_genomes', '_compute_v9_cov_target', '_select_v9_cases', '_V11_TLS_RICH_BYTES']
