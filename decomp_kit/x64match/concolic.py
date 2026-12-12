"""x64match.concolic (extracted & binary-agnostic)."""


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
    get_tls_init_callee_rvas as _cfg_tls_init_callee_rvas,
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
    get_chkstk_vas, get_cov_va, get_deep_heap_ptr_base, get_guest_entry_rsp, get_guest_rsp_init,
    get_guest_stack_base, get_guest_stack_size, get_heap_base, get_image_base, get_leaf_node_base,
    get_mock_stub_base, get_ow_range_ptr_base, get_tls_block0_base, get_tls_ptrs_base, GPR_TABLE, ICALL_SLOT_BASE,
    ICALL_VTBL_SLOTS, is_known_sandbox_or_pe_va, _is_writable_rva, JCC_MAP, VCMP_MNEM_TO_KIND, XMM_TABLE, YMM_TABLE,
)
from x64match.support.cfg_types import (
    inspect_callee_arity_v15,
)
from x64match.support.concolic_helpers import (
    _apply_v10_asym_heap, _apply_v10_mk_overrides, _apply_v11_deep_heap, _ARG_GPR_4, _bv_msb, _bv_parity8,
    _clear_sb_coff_tags, _cmp_float_cc, _collect_var_names, _compute_v9_cov_target, _disasm_at,
    _extra_polish_candidates_v11, _extract_v11_deep_skip, _f32_ftz, _f64_ftz, _get_pe_mem_meta, GUEST_RET_SENTINEL,
    HEAP_SIZE, materialize_v9_case, _mock_key, _norm_cc, _OUT_FLOATS_M5, _out_ptrs_m1, _pack_f32_ftz, _pack_f64_ftz,
    PathEvent, _pe_has_swisstable, _POPCNT_LUT, _rebuild_mock, _rec_has_tls, _select_v9_cases, _SENTINEL_GPRS, _sext,
    _SHIFT_OP, _shift_v10_heap, _stack_fault_zero_target, _starter_genomes, _starter_genomes_v10, SwitchEvent, _u128,
    _u256, _u64, _V11_TLS_RICH_BYTES,
)
from x64match.support.seeding import (
    _effective_deref_args,
)
_v15_arity = inspect_callee_arity_v15



"""Phase 5X V22 Concolic Executor (win64_v22): Embedded 0x80 Empty-Hash, OutWrite Ow-Seq Repair, Fault-Range & Vtable Globals, CFG-Dist Priority, Non-FP XMM0 Zeroing (win64_v19).

Strictly isolated in `win64_v14` — zero Wave 1-21 files modified.
Implements 6 Wave 21 concolic/seeding upgrades:
1. Bounds-safe `_apply_v19_fp_profile` (no struct.error on non-multiple-of-4 buffers) + 4 KiB (`0x1000`, `& ~0xFFF`) repair backing pages.
2. Prioritized small-count `owm_mode=2/3` starters before `owm_mode=0` + early `[0,0,0,0]` (`dv=0`) starter.
3. Pointer-span hints (`_extract_v19_ptr_span_hints` + `v15_ptr_span` genomes) for C++ `[begin, end)` spans.
4. `.rdata` float extraction (`_extract_v19_rdata_floats` + diverse `v15_rdata_fp`) + `<30ms`-capped `xmm_prov` concrete SIMD/float flipper.
5. `div_zero` / `fault_alu0` repair fix (check `dm == 0` before pinning divisor `== 0`, solve `max_step = max(0, steps - 1)`).
6. Expanded `.bss` `lea` + `mov` pointer global seeding (`_extract_v19_bss_ptr_globals`), dual `__chkstk` RVAs, fences, and dynamic `alloca` (`sub rsp, reg`) tracing/repair.
"""

def _effective_deref_args_v22(rec: dict[str, Any]) -> dict[int, tuple[int, int]]:
    """V22-C4a: Filter false-positive heuristic deref args (e.g. `lea rax, [r8-1]`) compared to small ints."""
    eff = dict(_effective_deref_args(rec))
    exact_deref = {int(a) for a, _mn, _mx in (rec.get("deref_args") or ())}
    small_cmp_args = {
        int(ai) for ai, imm in (rec.get("cmp_arg_imms") or ()) if 0 <= int(imm) <= 0x100000
    }
    for ai in list(eff):
        lo, hi = eff[ai]
        if ai not in exact_deref and (ai in small_cmp_args or (lo < 0 and hi <= 8)):
            eff.pop(ai, None)
    return eff

_VTABLE_RICH_VA: int = get_heap_base() + 0xC80000

_VTABLE_RICH_OBJ_VA: int = get_heap_base() + 0xC90000

V23_COV_BYTES: int = 16384
# The V22 synthesizer clears and ignores the same coverage map the V23 builder instruments.
V22_COV_BYTES: int = V23_COV_BYTES

_REPAIR_PTR_PAGE_BASE: int = get_heap_base() + 0xD80000

_EMB_HASH_CACHE: dict[tuple[str, int, int], list[tuple[int, int, bool]]] = {}

_BSS_VT_CACHE: dict[tuple[str, int, int], list[int]] = {}

_FP_RET_CACHE: dict[tuple[str, int, int], tuple[frozenset[int], bool]] = {}

_BSS_FP_CACHE: dict[tuple[str, int, int], list[tuple[int, int]]] = {}

_SWISS_DEEP_PTR_BASE: int = get_heap_base() + 0xE20000

_SWISS_ARR_BASE: int = get_heap_base() + 0xEC0000

_REPAIR_PAGE_BASE: int = get_heap_base() + 0xB00000

_LEA_GLOB_PTR_BASE: int = get_heap_base() + 0xF00000

_LEA_GLOB_LEAF_VA: int = get_heap_base() + 0xF80000

_LEA_GLOB_CACHE: dict[tuple[str, int, int], tuple[list[int], list[int]]] = {}

_PTR_SPAN_CACHE: dict[tuple[str, int, int], list[tuple[Any, ...]]] = {}

_V15_DYN_ARITY_CACHE: dict[Any, Any] = {}

_WAIT_OWM_CACHE: dict[tuple[str, int, int], list[tuple[int, int]]] = {}

_PTR_EQ_CACHE: dict[tuple[str, int, int], list[tuple[int, int, int]]] = {}

_RDATA_FP_CACHE: dict[tuple[str, int, int], tuple[list[float], list[float]]] = {}

_RDATA_INF_CACHE: dict[tuple[str, int, int], bool] = {}

_F16C_CACHE: dict[tuple[str, int, int], bool] = {}

_SWISS_STRIDE_CACHE: dict[tuple[str, int], list[int]] = {}

_TREE_ISNIL_CACHE: dict[tuple[str, int, int], bool] = {}

_LOOP_OWM_CACHE: dict[tuple[str, int, int], list[tuple[int, int, int]]] = {}

_SWISS_HAS_CACHE: dict[tuple[str, int, int], bool] = {}

_CMPXCHG_CACHE_V22: dict[tuple[str, int], tuple[bool, list[int]]] = {}

_GUARDED_CB_CACHE: dict[tuple[str, int, int], list[int]] = {}

def _pe_has_swisstable_v22(pe: PeContext | None, rec: dict[str, Any]) -> bool:
    if pe is None:
        return False
    rva = int(rec['rva'], 16) if isinstance(rec['rva'], str) else int(rec['rva'])
    sz = int(rec.get('size') or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    cached = _SWISS_HAS_CACHE.get(ck)
    if cached is not None:
        return cached
    res = _pe_has_swisstable(pe, rec)
    if not res:
        try:
            insns = pe.disasm(rva, sz) if sz > 0 else pe.disasm(rva)
        except Exception:
            insns = []
        if insns:
            mnems = {ins.mnemonic for ins in insns}
            if "vpsignb" in mnems and ("vpmovmskb" in mnems or "pmovmskb" in mnems):
                res = True
            else:
                has_cmp_jo = False
                has_stride_imul = False
                for idx_s, ins_s in enumerate(insns):
                    m_s = ins_s.mnemonic
                    ops_s = ins_s.operands
                    if not has_cmp_jo and m_s == "cmp" and idx_s + 1 < len(insns):
                        if any(o.type == X86_OP_MEM and o.size == 1 for o in ops_s) and insns[idx_s + 1].mnemonic in ("jo", "jno"):
                            has_cmp_jo = True
                    if not has_stride_imul and m_s == "imul" and len(ops_s) == 3 and ops_s[2].type == X86_OP_IMM:
                        iv = int(ops_s[2].imm)
                        if 0x90 <= iv <= 16384 and (iv & 0xF) == 0:
                            has_stride_imul = True
                    if has_cmp_jo and has_stride_imul:
                        res = True
                        break
    _SWISS_HAS_CACHE[ck] = res
    return res

_TREE_BASE_VA: int = get_heap_base() + 0xD20000

_VCMP_MNEM_EXTRA_V19: dict[str, tuple[str, int]] = dict(VCMP_MNEM_TO_KIND)

for _pn_e, _pv_e in (
    ("eq", 0), ("lt", 1), ("le", 2), ("unord", 3), ("neq", 4), ("nlt", 5), ("nle", 6), ("ord", 7),
    ("eq_uq", 8), ("nge", 9), ("ngt", 10), ("false", 11), ("neq_oq", 12), ("ge", 13), ("gt", 14), ("true", 15),
    ("eq_os", 16), ("lt_oq", 17), ("le_oq", 18), ("unord_s", 19), ("neq_us", 20), ("nlt_uq", 21), ("nle_uq", 22), ("ord_s", 23),
    ("eq_us", 24), ("nge_uq", 25), ("ngt_uq", 26), ("false_os", 27), ("neq_os", 28), ("ge_oq", 29), ("gt_oq", 30), ("true_us", 31),
):
    for _sf_e in ("ps", "ss", "pd", "sd"):
        _VCMP_MNEM_EXTRA_V19.setdefault(f"vcmp{_pn_e}{_sf_e}", (_sf_e, _pv_e))
        _VCMP_MNEM_EXTRA_V19.setdefault(f"cmp{_pn_e}{_sf_e}", (_sf_e, _pv_e))

def _live_u64_arg_mask_v19(ni: int) -> int:
    if (ni & 0xFF000000) == 0xCB000000:
        return sum((1 << a) for a in range(8) if ((ni >> (a * 3)) & 7) == 4)
    if (ni & 0xFFFF0000) == 0xCAFE0000:
        return ni & 0xFF
    return 0xFF if ni >= 8 else ((1 << max(0, ni)) - 1)

def _can_patch_text_rva(pe: PeContext | None, rva_c: int) -> bool:
    if pe is None or rva_c <= 0:
        return False
    sz_c = pe.fn_sizes.get(int(rva_c), 0)
    if sz_c >= 5:
        return True
    if sz_c <= 0:
        return False
    try:
        tl = pe.read_bytes(int(rva_c) + sz_c, 5 - sz_c)
        return len(tl) == (5 - sz_c) and all(b in (0xCC, 0x90) for b in tl)
    except Exception:
        return False

_CS_V19 = Cs(CS_ARCH_X86, CS_MODE_64)

_CS_V19.detail = True

_REG_ID_TO_NAME_V19: dict[int, str] = {0: ""}

_INSN_CACHE_V19: dict[tuple[int, int, int], Any] = {}

_Z3_TRUE = z3.BoolVal(True)

_Z3_FALSE = z3.BoolVal(False)

_Z3_BV_CACHE: dict[tuple[int, int], z3.BitVecRef] = {}

_Z3_BV_SORTS: dict[int, z3.BitVecSortRef] = {
    b: z3.BitVecSort(b) for b in (8, 16, 32, 64, 128)
}

_NON_MEM_FAULT_REASONS_V22: frozenset[str] = frozenset({
    "fault_call", "fault_jmp", "fault_ret", "fault_alloca",
    "fault_push", "fault_pop", "fault_lea",
})

_NON_VEC_FAULT_REASONS_V22: frozenset[str] = _NON_MEM_FAULT_REASONS_V22 | frozenset({
    "fault_read", "fault_write", "fault_alu0", "fault_alu1",
    "fault_cmov", "fault_cmpxchg", "fault_cmpxchg16b", "fault_xadd",
    "fault_lock_alu", "fault_bt", "fault_div", "fault_imul",
    "fault_mulx", "fault_bmi", "fault_setcc", "fault_sh",
    "fault_movbe_r", "fault_movbe_w", "fault_u", "fault_w",
})

def _is_mem_fault_v22(reason: str | None) -> bool:
    return bool(reason) and reason.startswith("fault_") and (reason not in _NON_MEM_FAULT_REASONS_V22)

def _is_vec_fault_v22(reason: str | None) -> bool:
    return bool(reason) and reason.startswith("fault_") and (reason not in _NON_VEC_FAULT_REASONS_V22)

def _bv_val_v22(v: int, bits: int) -> z3.BitVecRef:
    m = (1 << bits) - 1
    vm = v & m
    key = (vm, bits)
    r = _Z3_BV_CACHE.get(key)
    if r is None:
        r = z3.BitVecVal(vm, bits)
        if len(_Z3_BV_CACHE) < 4096:
            _Z3_BV_CACHE[key] = r
    return r

class _FastMem:
    __slots__ = ("base", "index", "scale", "disp", "segment")

    def __init__(self, base: int, index: int, scale: int, disp: int, segment: int) -> None:
        self.base = base
        self.index = index
        self.scale = scale
        self.disp = disp
        self.segment = segment

class _FastOp:
    __slots__ = ("type", "size", "reg", "imm", "mem")

    def __init__(self, typ: int, sz: int, reg: int, imm: int, mem: _FastMem | None) -> None:
        self.type = typ
        self.size = sz
        self.reg = reg
        self.imm = imm
        self.mem = mem

class _FastInsn:
    __slots__ = ("address", "size", "mnemonic", "op_str", "operands")

    def __init__(self, address: int, size: int, mnemonic: str, op_str: str, operands: tuple[_FastOp, ...]) -> None:
        self.address = address
        self.size = size
        self.mnemonic = mnemonic
        self.op_str = op_str
        self.operands = operands

    @staticmethod
    def reg_name(rid: int) -> str:
        rn = _REG_ID_TO_NAME_V19.get(rid)
        if rn is None:
            rn = _CS_V19.reg_name(rid) or ""
            _REG_ID_TO_NAME_V19[rid] = rn
        return rn

def _disasm_at_cached_v19(pe: PeContext, va: int) -> _FastInsn | None:
    ck = (pe.image_base, id(pe.exe), va)
    cached = _INSN_CACHE_V19.get(ck)
    if cached is not None or ck in _INSN_CACHE_V19:
        return cached
    rva = va - get_image_base()
    off = pe.rva_to_off(rva)
    if off is None:
        if len(_INSN_CACHE_V19) > 65536:
            _INSN_CACHE_V19.clear()
        _INSN_CACHE_V19[ck] = None
        return None
    code = pe.exe[off : off + 16]
    if not code:
        _INSN_CACHE_V19[ck] = None
        return None
    insns = list(_CS_V19.disasm(code, va, count=1))
    if not insns:
        _INSN_CACHE_V19[ck] = None
        return None
    cs_i = insns[0]
    fops: list[_FastOp] = []
    for o in cs_i.operands:
        fm: _FastMem | None = None
        if o.type == X86_OP_MEM:
            m = o.mem
            for rid in (m.base, m.index, m.segment):
                if rid and rid not in _REG_ID_TO_NAME_V19:
                    _REG_ID_TO_NAME_V19[rid] = cs_i.reg_name(rid) or ""
            fm = _FastMem(m.base, m.index, m.scale, m.disp, m.segment)
        elif o.type == X86_OP_REG:
            rid = o.reg
            if rid and rid not in _REG_ID_TO_NAME_V19:
                _REG_ID_TO_NAME_V19[rid] = cs_i.reg_name(rid) or ""
        fops.append(_FastOp(o.type, o.size, getattr(o, "reg", 0), getattr(o, "imm", 0), fm))
    fi = _FastInsn(cs_i.address, cs_i.size, cs_i.mnemonic, cs_i.op_str, tuple(fops))
    if len(_INSN_CACHE_V19) > 65536:
        _INSN_CACHE_V19.clear()
    _INSN_CACHE_V19[ck] = fi
    return fi

@dataclass(slots=True)
class _FlagStateV22:
    cf: int = 0
    zf: int = 0
    sf: int = 0
    of: int = 0
    pf: int = 0
    s_cf: z3.BoolRef | None = None
    s_zf: z3.BoolRef | None = None
    s_sf: z3.BoolRef | None = None
    s_of: z3.BoolRef | None = None
    s_pf: z3.BoolRef | None = None
    cmp_kind: str = ""
    cmp_lhs: z3.BitVecRef | None = None
    cmp_rhs: z3.BitVecRef | None = None
    lazy_sym: Any = None

def _bv_f_key_v15(x: z3.BitVecRef, is_f64: bool) -> tuple[z3.BitVecRef, z3.BoolRef]:
    w = 64 if is_f64 else 32
    exp_hi = 62 if is_f64 else 30
    exp_lo = 52 if is_f64 else 23
    exp_all1 = 0x7FF if is_f64 else 0xFF
    sign_bit = _bv_val_v22(1 << (w - 1), w)
    exp = z3.Extract(exp_hi, exp_lo, x)
    frac = z3.Extract(exp_lo - 1, 0, x)
    ew = exp_hi - exp_lo + 1
    is_neg = z3.Extract(w - 1, w - 1, x) == _bv_val_v22(1, 1)
    is_nan = z3.And(exp == _bv_val_v22(exp_all1, ew), frac != _bv_val_v22(0, exp_lo))
    valid = z3.Not(is_nan)
    is_zero = exp == _bv_val_v22(0, ew)
    key = z3.If(is_zero, sign_bit, z3.If(is_neg, ~x, x ^ sign_bit))
    return key, valid

def _bv_cmp_float_pred_v16(a: z3.BitVecRef, b: z3.BitVecRef, pred: int, is_f64: bool) -> z3.BoolRef | None:
    ka, va = _bv_f_key_v15(a, is_f64)
    kb, vb = _bv_f_key_v15(b, is_f64)
    bv = z3.And(va, vb)
    p = pred & 0xF
    if p == 0:
        return z3.And(bv, ka == kb)
    if p == 1:
        return z3.And(bv, z3.ULT(ka, kb))
    if p == 2:
        return z3.And(bv, z3.ULE(ka, kb))
    if p == 3:
        return z3.Or(z3.Not(va), z3.Not(vb))
    if p == 4:
        return z3.Or(z3.Not(bv), ka != kb)
    if p == 5:
        return z3.Or(z3.Not(bv), z3.UGE(ka, kb))
    if p == 6:
        return z3.Or(z3.Not(bv), z3.UGT(ka, kb))
    if p == 7:
        return bv
    if p == 8:
        return z3.Or(z3.Not(bv), ka == kb)
    if p == 9:
        return z3.Or(z3.Not(bv), z3.ULT(ka, kb))
    if p == 10:
        return z3.Or(z3.Not(bv), z3.ULE(ka, kb))
    if p == 11:
        return _Z3_FALSE
    if p == 12:
        return z3.And(bv, ka != kb)
    if p == 13:
        return z3.And(bv, z3.UGE(ka, kb))
    if p == 14:
        return z3.And(bv, z3.UGT(ka, kb))
    if p == 15:
        return _Z3_TRUE
    return None

def _clone_case_spec_v19(spec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in spec.items():
        if k in ("v9_ao", "v9_xo", "v8_ao", "v8_xo") and isinstance(v, dict):
            out[k] = dict(v)
        elif k in ("v9_tw", "v8_tw", "v15_repair_pages", "v13_repair_pages", "nd") and isinstance(v, list):
            out[k] = [list(x) if isinstance(x, list) else x for x in v]
        elif k in ("v9_mk", "v8_mk") and isinstance(v, dict):
            out[k] = {
                mk_k: {fk: (list(fv) if isinstance(fv, list) else fv) for fk, fv in mk_v.items()}
                for mk_k, mk_v in v.items()
            }
        elif k in ("ao", "mo", "no", "go", "co", "to") and isinstance(v, dict):
            out[k] = {sk: (list(sv) if isinstance(sv, list) else sv) for sk, sv in v.items()}
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out

_clone_case_spec = _clone_case_spec_v19

@dataclass
class ConcolicTraceV22Result:
    ok: bool
    stopped_reason: str
    events: list[PathEvent] = field(default_factory=list)
    switches: list[SwitchEvent] = field(default_factory=list)
    pinned: list[tuple[int, z3.BoolRef]] = field(default_factory=list)
    fault: tuple[int, int, z3.BitVecRef | None] | None = None
    ret_rax_c: int = 0
    ret_rax_s: z3.BitVecRef | None = None
    ret_xmm0_c: int = 0
    ret_xmm0_s: z3.BitVecRef | None = None
    init_vals: dict[str, int] = field(default_factory=dict)
    sym_vars: dict[str, z3.BitVecRef] = field(default_factory=dict)
    steps: int = 0
    float_sym_vars: set[str] = field(default_factory=set)
    xmm_br_provs: list[tuple[int, int, bool, list[tuple[Any, ...]]]] = field(default_factory=list)
    unmocked_call_slot_ea: int | None = None
    unmocked_call_base_ea: int | None = None
    ow_base_bytes: dict[tuple[str, int], bytes] = field(default_factory=dict)
    last_zero_stk_read: tuple[str, int, int] | None = None
    last_zero_out_read: tuple[str, int, int, int] | None = None
    fp_read_slots: list[tuple[int, int, int]] = field(default_factory=list)
    int_read_slots: list[tuple[int, int, int]] = field(default_factory=list)
    swiss_ctrl_probes: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    swiss_key_probes: list[tuple[int, int, int, int]] = field(default_factory=list)
    mock_call_counts: dict[str, int] = field(default_factory=dict)
    fault_base_slot_ea: int | None = None

def trace_pe_concolic_v22(
    pe: PeContext,
    rva: int,
    size: int,
    rec: dict[str, Any],
    c_item: dict[str, Any],
    jcc_rva_to_idx: dict[int, int],
    *,
    max_steps: int | None = None,
    enable_sym: bool = True,
    early_loop_break: int | None = None,
    track_xmm_prov: bool = False,
    covered_edges: set[int] | None = None,
    track_read_slots: bool = False,
) -> ConcolicTraceV22Result:
    """Execute one Win64 concrete path on PE bytes with lazy QF_BV taint, vector float/shuffle, owm_mode, and switch events."""
    if max_steps is None:
        max_steps = (8000 if size > 2048 else 6000) if enable_sym else 15000
    max_events = 10000 if not enable_sym else 3200

    secs, tls_bytes = _get_pe_mem_meta(pe)
    deref_args = _effective_deref_args_v22(rec)

    jtbl_meta = rec.get("jtbl_meta") or {}
    jtbl_sites_list = jtbl_meta.get("sites") or []
    jtbl_by_mov: dict[int, dict[str, Any]] = {}
    jtbl_by_jmp: dict[int, dict[str, Any]] = {}
    for st_entry in jtbl_sites_list:
        jtbl_by_mov[int(st_entry["mov_rva"])] = st_entry
        jtbl_by_jmp[int(st_entry["jmp_rva"])] = st_entry
    jtbl_idx_latch: dict[int, tuple[int, z3.BitVecRef | None]] = {}

    stk_reloc = rec.get("stack_reloc")
    snap_local_hi = (get_guest_rsp_init() - int(stk_reloc[0])) if stk_reloc else (get_guest_rsp_init() - 8)

    init_overlay_c: dict[int, int] = {}
    written_c: dict[int, int] = {}
    written_s: dict[int, z3.BitVecRef | None] = {}
    written_s_chunks: dict[int, tuple[int, z3.BitVecRef]] = {}
    written_s_owner: dict[int, int] = {}
    written_ow_meta: dict[int, tuple[str, int, int]] = {}
    stk_ctor_calls: dict[int, tuple[str, int]] = {}
    recent_zero_stk_reads: deque[tuple[int, int]] = deque(maxlen=4)
    ow_base_bytes: dict[tuple[str, int], bytes] = {}
    init_vals: dict[str, int] = {}
    sym_vars: dict[str, z3.BitVecRef] = {}
    sym_mem_vars: dict[int, z3.BitVecRef] = {}
    pinned: list[tuple[int, z3.BoolRef]] = []
    pinned_seen: set[int] = set()
    cur_step = -1

    def _mk_bv(name: str, bits: int) -> z3.BitVecRef:
        sort = _Z3_BV_SORTS.get(bits)
        sv = z3.Const(name, sort) if sort is not None else z3.BitVec(name, bits)
        sym_vars[name] = sv
        return sv

    if early_loop_break is None:
        early_loop_break = 24 if enable_sym else 256
    float_sym_vars: set[str] = set()

    def _note_float_sym(expr: z3.BitVecRef | None) -> None:
        if not enable_sym or expr is None:
            return
        seen_n: set[int] = set()
        stk_n: list[z3.ExprRef] = [expr]
        vis = 0
        while stk_n and vis < 256:
            nd = stk_n.pop()
            nid = nd.get_id()
            if nid in seen_n:
                continue
            seen_n.add(nid)
            vis += 1
            if z3.is_const(nd) and z3.is_bv(nd):
                nm = nd.decl().name()
                if nm in sym_vars:
                    float_sym_vars.add(nm)
            else:
                for ch in nd.children():
                    stk_n.append(ch)

    xmm_br_provs: list[tuple[int, int, bool, list[tuple[Any, ...]]]] = []
    seen_xmm_prov_br: set[tuple[int, bool]] = set()
    gpr_load_info: dict[str, tuple[int, int]] = {}
    fp_read_slots: list[tuple[int, int, int]] = []
    int_read_slots: list[tuple[int, int, int]] = []
    seen_fp_slot_vas: set[int] = set()
    seen_int_slot_vas: set[int] = set()
    cur_insn_is_fp: bool = False
    swiss_ctrl_probes: list[tuple[int, int, int, int, int]] = []
    seen_sw_ctrl: set[tuple[int, int, int]] = set()
    swiss_key_probes: list[tuple[int, int, int, int]] = []
    seen_sw_key: set[tuple[int, int, int, int]] = set()
    xmm_load_ea: dict[int, int] = {}
    mock_call_counts: dict[str, int] = {}
    call_out_args: list[tuple[str, int, int, int]] = []
    fp_blend_sym_ops = 0
    fp_minmax_sym_ops = 0

    def _is_writable_guest_va(va_chk: int) -> bool:
        if _STK_LO_LIMIT <= va_chk < _STK_HI_LIMIT:
            return False
        if get_heap_base() <= va_chk < get_heap_base() + HEAP_SIZE:
            return True
        for s_lo, s_hi, _s_raw, is_w in secs:
            if is_w and s_lo <= va_chk < s_hi:
                return True
        return False

    def _is_patchable_slot_ea(va_chk: int) -> bool:
        if _STK_LO_LIMIT <= va_chk < _STK_HI_LIMIT:
            return False
        if get_heap_base() <= va_chk < get_heap_base() + HEAP_SIZE:
            return True
        for s_lo, s_hi, _s_raw, is_w in secs:
            if is_w and s_lo <= va_chk < s_hi:
                return True
        return False

    def _note_read_slot(va_s: int, nb_s: int, val_s: int) -> None:
        if nb_s not in (1, 2, 4, 8, 16) or (_STK_LO_LIMIT <= va_s < _STK_HI_LIMIT):
            return
        ok_r, is_mut, _, _ = _va_region_info(va_s)
        if not (ok_r and is_mut):
            return
        if cur_insn_is_fp or nb_s == 16:
            if va_s not in seen_fp_slot_vas and len(fp_read_slots) < 64:
                seen_fp_slot_vas.add(va_s)
                fp_read_slots.append((va_s, nb_s, val_s & ((1 << (min(8, nb_s) * 8)) - 1)))
        else:
            if va_s not in seen_int_slot_vas and len(int_read_slots) < 64:
                seen_int_slot_vas.add(va_s)
                int_read_slots.append((va_s, nb_s, val_s & ((1 << (nb_s * 8)) - 1)))

    def _make_trace_res(**kw: Any) -> ConcolicTraceV22Result:
        lzsr: tuple[str, int, int] | None = None
        if (
            not kw.get("ok", False)
            and _is_mem_fault_v22(kw.get("stopped_reason"))
            and (flt_k := kw.get("fault")) is not None
            and flt_k[2] is None
            and isinstance(flt_k[1], int)
            and 0 <= flt_k[1] < 0x10000
            and recent_zero_stk_reads
            and stk_ctor_calls
        ):
            step_cur = int(kw.get("steps", 0))
            for st_r, r_va in reversed(recent_zero_stk_reads):
                if step_cur - st_r > 8:
                    continue
                best_base: int | None = None
                best_info: tuple[str, int] | None = None
                for p_va_c, info_c in stk_ctor_calls.items():
                    off_c = r_va - p_va_c
                    if 0 <= off_c <= 2040 and (off_c % 8) == 0:
                        if best_base is None or p_va_c > best_base:
                            best_base = p_va_c
                            best_info = info_c
                if best_info is not None:
                    lzsr = (best_info[0], best_info[1], r_va - best_base)
                    break
        lzor: tuple[str, int, int, int] | None = None
        if (
            not kw.get("ok", False)
            and _is_mem_fault_v22(kw.get("stopped_reason"))
            and (flt_o := kw.get("fault")) is not None
            and isinstance(flt_o[1], int)
            and 0 <= flt_o[1] < 0x10000
            and call_out_args
            and (f_ins_o := _disasm_at(pe, int(flt_o[0]))) is not None
            and (mem_o := next((op_o.mem for op_o in f_ins_o.operands if op_o.type == X86_OP_MEM and op_o.mem.base != 0 and op_o.mem.base != X86_REG_RIP), None)) is not None
        ):
            b_gn_o = GPR_TABLE.get(f_ins_o.reg_name(mem_o.base), ("",))[0]
            if b_gn_o in gpr_load_info and gprs_c.get(b_gn_o, -1) == 0:
                load_ea_o = int(gpr_load_info[b_gn_o][0])
                for _mk_o, _ord_o, _ai_o, _ava_o in reversed(call_out_args):
                    _off_o = load_ea_o - _ava_o
                    _in_stk_o = (get_guest_stack_base() + 0x1000 <= _ava_o < snap_local_hi)
                    if _off_o >= 0 and (_off_o <= 4096 or (_in_stk_o and _ord_o <= 1 and _off_o <= 16384)):
                        lzor = (_mk_o, _ord_o, _ai_o, _off_o)
                        break
        return ConcolicTraceV22Result(
            sym_vars=sym_vars,
            float_sym_vars=float_sym_vars,
            xmm_br_provs=xmm_br_provs,
            ow_base_bytes=ow_base_bytes,
            last_zero_stk_read=lzsr,
            last_zero_out_read=lzor,
            fp_read_slots=fp_read_slots,
            int_read_slots=int_read_slots,
            swiss_ctrl_probes=swiss_ctrl_probes,
            swiss_key_probes=swiss_key_probes,
            mock_call_counts=mock_call_counts,
            fault_base_slot_ea=(
                int(gpr_load_info[GPR_TABLE[f_ins_fb.reg_name(mem_fb.base)][0]][0])
                if (
                    not kw.get("ok", False)
                    and _is_mem_fault_v22(kw.get("stopped_reason"))
                    and (flt_fb := kw.get("fault")) is not None
                    and isinstance(flt_fb[1], int)
                    and (f_ins_fb := _disasm_at(pe, int(flt_fb[0]))) is not None
                    and (mem_fb := next((op_fb.mem for op_fb in f_ins_fb.operands if op_fb.type == X86_OP_MEM and op_fb.mem.base != 0 and op_fb.mem.base != X86_REG_RIP), None)) is not None
                    and GPR_TABLE.get(f_ins_fb.reg_name(mem_fb.base), ("",))[0] in gpr_load_info
                    and _is_patchable_slot_ea(int(gpr_load_info[GPR_TABLE[f_ins_fb.reg_name(mem_fb.base)][0]][0]))
                    and int(gpr_load_info[GPR_TABLE[f_ins_fb.reg_name(mem_fb.base)][0]][0]) not in written_c
                )
                else None
            ),
            **kw,
        )

    def _pin_expr(s_expr: z3.BitVecRef | None, c_val: int) -> None:
        if not enable_sym or s_expr is None:
            return
        eid = s_expr.get_id()
        if eid not in pinned_seen:
            pinned_seen.add(eid)
            pinned.append((cur_step, s_expr == z3.BitVecVal(c_val & ((1 << s_expr.size()) - 1), s_expr.size())))

    for i in range(8):
        init_overlay_c[get_tls_ptrs_base() + i] = (get_tls_block0_base() >> (8 * i)) & 0xFF
    for i, b in enumerate(tls_bytes):
        init_overlay_c[get_tls_block0_base() + i] = b
    for tw_va, tw_bs in c_item.get("temp_writes") or []:
        tva = int(tw_va)
        for i, bv in enumerate(tw_bs):
            init_overlay_c[tva + i] = bv

    # O(1) entry RSP return sentinel (unread guest stack defaults cleanly to 0 in _va_region_info)
    for i in range(8):
        written_c[get_guest_entry_rsp() + i] = (GUEST_RET_SENTINEL >> (8 * i)) & 0xFF

    gprs_c: dict[str, int] = {g: 0 for g in (
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    )}
    gprs_c.update(_SENTINEL_GPRS)
    gprs_c["rsp"] = get_guest_entry_rsp()
    gprs_s: dict[str, z3.BitVecRef | None] = {g: None for g in gprs_c}

    xmms_c: list[int] = [0] * 16
    xmms_s: list[z3.BitVecRef | None] = [None] * 16
    xmms_prov: list[list[tuple[Any, ...]]] = [[] for _ in range(16)]
    gprs_prov: dict[str, list[tuple[Any, ...]]] = {}
    flags_xmm_prov: list[tuple[Any, ...]] = []

    def _merge_prov(*lists: list[list[tuple[Any, ...]]]) -> list[tuple[Any, ...]]:
        if not track_xmm_prov:
            return []
        out_p: list[tuple[Any, ...]] = []
        seen_p: set[Any] = set()
        for lst in lists:
            for item_p in lst:
                k_p = item_p[0] if isinstance(item_p[0], int) else item_p
                if k_p not in seen_p:
                    seen_p.add(k_p)
                    out_p.append(item_p)
                    if len(out_p) >= 8:
                        return out_p
        return out_p

    def _prov_from_mem(va_p: int, total_b: int, unit_b: int) -> list[tuple[Any, ...]]:
        if not track_xmm_prov:
            return []
        if get_guest_entry_rsp() + 0x28 <= va_p < get_guest_entry_rsp() + 0x28 + 12 * 8:
            off_s = va_p - (get_guest_entry_rsp() + 0x28)
            if (off_s % 8) in (0, 4):
                a_idx = 4 + (off_s // 8)
                return [("sarg", a_idx, min(16, max(unit_b, total_b)))]
        if not (get_heap_base() <= va_p < get_heap_base() + HEAP_SIZE):
            return []
        if unit_b == 1:
            return [(va_p, 1)]
        if unit_b == 2:
            return [(va_p + k * 2, 2) for k in range(min(8, max(1, total_b // 2)))]
        ub = 8 if unit_b >= 8 else 4
        cnt = min(4, max(1, total_b // ub))
        return [(va_p + k * ub, ub) for k in range(cnt)]

    def _prov_of_op(ins_x: Any, op_x: Any, total_b: int, unit_b: int) -> list[tuple[Any, ...]]:
        if not track_xmm_prov:
            return []
        if op_x.type == X86_OP_REG:
            rn_x = ins_x.reg_name(op_x.reg)
            ix = XMM_TABLE.get(rn_x)
            if ix is None:
                ix = YMM_TABLE.get(rn_x)
            if ix is not None:
                return xmms_prov[ix]
            if rn_x in GPR_TABLE:
                return gprs_prov.get(GPR_TABLE[rn_x][0], [])
            return []
        if op_x.type == X86_OP_MEM and op_x.mem.segment == 0:
            ea_x = _compute_mem_ea(ins_x, op_x.mem)
            if ea_x is not None:
                return _prov_from_mem(ea_x[0], total_b, unit_b)
        return []

    args_in = c_item.get("args") or []
    xmm_ov = c_item.get("xmm_override") or {}
    pks = rec.get("param_kinds") or []
    for ai, a in enumerate(args_in):
        if isinstance(a, Win64Float):
            v128 = int.from_bytes(struct.pack("<f", a.val) + b"\x00" * 12, "little")
            if ai < 4:
                xmms_c[ai] = v128
                if track_xmm_prov:
                    xmms_prov[ai] = [("xarg", ai, 4)]
                vn = f"x|{ai}"
                init_vals[vn] = v128
                xmms_s[ai] = _mk_bv(vn, 128) if enable_sym else None
        elif isinstance(a, Win64Double):
            v128 = int.from_bytes(struct.pack("<d", a.val) + b"\x00" * 8, "little")
            if ai < 4:
                xmms_c[ai] = v128
                if track_xmm_prov:
                    xmms_prov[ai] = [("xarg", ai, 8)]
                vn = f"x|{ai}"
                init_vals[vn] = v128
                xmms_s[ai] = _mk_bv(vn, 128) if enable_sym else None
        elif isinstance(a, Win64Vec4f):
            v128 = int.from_bytes(struct.pack("<4f", *a.vals), "little")
            if ai < 4:
                xmms_c[ai] = v128
                if track_xmm_prov:
                    xmms_prov[ai] = [("xarg", ai, 16)]
                vn = f"x|{ai}"
                init_vals[vn] = v128
                xmms_s[ai] = _mk_bv(vn, 128) if enable_sym else None
        else:
            v64 = int(a) & 0xFFFFFFFFFFFFFFFF
            is_ptr_val = (ai in deref_args) or (get_heap_base() <= v64 < get_heap_base() + HEAP_SIZE)
            if ai < 4:
                pk = pks[ai] if ai < len(pks) else "u64"
                gprs_c[_ARG_GPR_4[ai]] = v64
                if pk in ("f32", "f64", "f128"):
                    xmms_c[ai] = v64
                    if track_xmm_prov:
                        xmms_prov[ai] = [("xarg", ai, 8 if pk == "f64" else (16 if pk == "f128" else 4))]
                    vn = f"x|{ai}"
                    init_vals[vn] = v64
                    if enable_sym:
                        xmms_s[ai] = _mk_bv(vn, 128)
                elif enable_sym and not is_ptr_val:
                    vn = f"a|{ai}"
                    init_vals[vn] = v64
                    gprs_s[_ARG_GPR_4[ai]] = _mk_bv(vn, 64)
            else:
                stk_va = get_guest_entry_rsp() + 0x28 + (ai - 4) * 8
                for bi in range(8):
                    written_ow_meta.pop(stk_va + bi, None)
                    written_c[stk_va + bi] = (v64 >> (8 * bi)) & 0xFF
                if enable_sym and not is_ptr_val:
                    vn = f"a|{ai}"
                    init_vals[vn] = v64
                    sv = _mk_bv(vn, 64)
                    written_s_chunks[stk_va] = (8, sv)
                    for bi in range(8):
                        written_s_owner[stk_va + bi] = stk_va

    for xi, xb in xmm_ov.items():
        if 0 <= xi < 4:
            if isinstance(xb, (bytes, bytearray)):
                v128 = int.from_bytes(bytes(xb).ljust(16, b"\x00")[:16], "little")
            elif isinstance(xb, Win64Float):
                v128 = int.from_bytes(struct.pack("<f", xb.val) + b"\x00" * 12, "little")
            elif isinstance(xb, Win64Double):
                v128 = int.from_bytes(struct.pack("<d", xb.val) + b"\x00" * 8, "little")
            elif isinstance(xb, Win64Vec4f):
                v128 = int.from_bytes(struct.pack("<4f", *xb.vals), "little")
            else:
                v128 = int(xb) & ((1 << 128) - 1)
            xmms_c[xi] = v128
            if track_xmm_prov:
                ub_ov = 8 if isinstance(xb, Win64Double) else (16 if isinstance(xb, (bytes, bytearray, Win64Vec4f)) else 4)
                xmms_prov[xi] = [("xarg", xi, ub_ov)]
            vn = f"x|{xi}"
            init_vals[vn] = v128
            xmms_s[xi] = _mk_bv(vn, 128) if enable_sym else None

    mock_by_va: dict[int, tuple[int, str, Win64Mock]] = {}
    for mi, mk in enumerate(c_item.get("mocks") or []):
        slot = mk.slot_idx if mk.slot_idx is not None else mi
        key = _mock_key(mi, mk)
        if getattr(mk, "patch_text", True):
            mock_by_va[int(mk.target_va)] = (mi, key, mk)
        else:
            mock_by_va[get_mock_stub_base() + int(slot) * MOCK_SLOT_STRIDE] = (mi, key, mk)
            mock_by_va[int(mk.target_va)] = (mi, key, mk)
    mock_ordinals: dict[str, int] = {}

    def _va_region_info(va: int) -> tuple[bool, bool, int, int]:
        """Return (mapped_readable, symbolic_mutable, default_byte, region_hi)."""
        if get_guest_stack_base() + 0x1000 <= va < get_guest_stack_base() + get_guest_stack_size() - 0x1000:
            return True, False, 0, get_guest_stack_base() + get_guest_stack_size() - 0x1000
        if get_heap_base() <= va < get_heap_base() + HEAP_SIZE:
            is_mut = va >= (get_heap_base() + 0x10000)
            return True, is_mut, 0, get_heap_base() + HEAP_SIZE
        if get_tls_ptrs_base() <= va < get_tls_ptrs_base() + 0x1000:
            return True, False, 0, get_tls_ptrs_base() + 0x1000
        if get_tls_block0_base() <= va < get_tls_block0_base() + 0x10000:
            return True, True, 0, get_tls_block0_base() + 0x10000
        for s_lo, s_hi, s_raw, is_w in secs:
            if s_lo <= va < s_hi:
                off = va - s_lo
                db = s_raw[off] if off < len(s_raw) else 0
                return True, is_w, db, s_hi
        return False, False, 0, 0

    _STK_LO_LIMIT = get_guest_stack_base() + 0x1000
    _STK_HI_LIMIT = get_guest_stack_base() + get_guest_stack_size() - 0x1000

    def _invalidate_sym_chunk_range(va_s: int, nbytes_s: int) -> None:
        if not written_s_owner:
            return
        bases: set[int] = set()
        for i_inv in range(nbytes_s):
            b_inv = written_s_owner.get(va_s + i_inv)
            if b_inv is not None:
                bases.add(b_inv)
        for base_va in bases:
            c_len, s_chunk = written_s_chunks.pop(base_va)
            for j_inv in range(c_len):
                bva = base_va + j_inv
                written_s_owner.pop(bva, None)
                if va_s <= bva < va_s + nbytes_s:
                    written_s.pop(bva, None)
                else:
                    written_s[bva] = z3.Extract(j_inv * 8 + 7, j_inv * 8, s_chunk)

    def _read_byte(va: int) -> tuple[bool, int, z3.BitVecRef | None]:
        if va in written_c:
            sb = written_s.get(va)
            if sb is None and enable_sym:
                base_va = written_s_owner.get(va)
                if base_va is not None:
                    _clen_r, s_ch_r = written_s_chunks[base_va]
                    bi_r = va - base_va
                    sb = z3.Extract(bi_r * 8 + 7, bi_r * 8, s_ch_r)
                    written_s[va] = sb
                elif va in written_ow_meta:
                    mk_k_o, ord_o, bi_o = written_ow_meta[va]
                    vn_o = f"ow|{mk_k_o}|{ord_o}|{bi_o}"
                    init_vals[vn_o] = written_c[va]
                    sb = _mk_bv(vn_o, 8)
                    written_s[va] = sb
            return True, written_c[va], sb
        ok_m, is_mut, def_b, _rhi = _va_region_info(va)
        if va in init_overlay_c:
            cb = init_overlay_c[va]
            if not ok_m:
                ok_m = True
        else:
            if not ok_m:
                return False, 0, None
            cb = def_b
        if not enable_sym or not is_mut:
            return True, cb, None
        sv = sym_mem_vars.get(va)
        if sv is None:
            vn = f"m|{va:x}"
            init_vals[vn] = cb
            sv = _mk_bv(vn, 8)
            sym_mem_vars[va] = sv
        return True, cb, sv

    def _read_mem(
        va: int, nbytes: int, sym_addr: z3.BitVecRef | None, rip_va: int, *, pin_ea: bool = True
    ) -> tuple[bool, int, z3.BitVecRef | None]:
        if nbytes > 1 and enable_sym and va in written_s_owner:
            base_va = written_s_owner[va]
            ch_len, s_chunk = written_s_chunks[base_va]
            if base_va + ch_len >= va + nbytes:
                c_val = 0
                for i in range(nbytes):
                    c_val |= (written_c[va + i] & 0xFF) << (8 * i)
                if pin_ea:
                    _pin_expr(sym_addr, va)
                off_b = va - base_va
                if track_read_slots:
                    _note_read_slot(va, nbytes, c_val)
                if off_b == 0 and ch_len == nbytes:
                    return True, c_val, s_chunk
                return True, c_val, z3.Extract((off_b + nbytes) * 8 - 1, off_b * 8, s_chunk)
        if nbytes > 1 and get_image_base() <= va < get_guest_stack_base() and va not in written_c and va not in init_overlay_c:
            for s_lo, s_hi, s_raw, is_w in secs:
                if (not is_w) and s_lo <= va and va + nbytes <= s_hi:
                    if not any((va + i in written_c or va + i in init_overlay_c) for i in range(1, nbytes)):
                        off_r = va - s_lo
                        raw_len = len(s_raw)
                        if off_r + nbytes <= raw_len:
                            c_val = int.from_bytes(s_raw[off_r : off_r + nbytes], "little")
                        elif off_r < raw_len:
                            c_val = int.from_bytes(
                                bytes(s_raw[off_r:]) + b"\x00" * (nbytes - (raw_len - off_r)),
                                "little",
                            )
                        else:
                            c_val = 0
                        if pin_ea:
                            _pin_expr(sym_addr, va)
                        return True, c_val, None
                    break
        if _STK_LO_LIMIT <= va and va + nbytes <= _STK_HI_LIMIT:
            has_sym_stk = False
            if enable_sym and (written_s or written_s_owner or written_ow_meta):
                for i in range(nbytes):
                    bva = va + i
                    if (bva in written_s) or (bva in written_s_owner) or (bva in written_ow_meta):
                        has_sym_stk = True
                        break
            if not has_sym_stk:
                c_val = 0
                for i in range(nbytes):
                    bva = va + i
                    cb = written_c.get(bva, init_overlay_c.get(bva, 0))
                    c_val |= (cb & 0xFF) << (8 * i)
                if pin_ea:
                    _pin_expr(sym_addr, va)
                if nbytes == 8 and c_val == 0 and va < snap_local_hi:
                    recent_zero_stk_reads.append((cur_step, va))
                return True, c_val, None
        c_val = 0
        s_bytes: list[z3.BitVecRef | None] = []
        any_sym = False
        for i in range(nbytes):
            ok_b, cb, sb = _read_byte(va + i)
            if not ok_b:
                return False, va + i, sym_addr
            c_val |= (cb & 0xFF) << (8 * i)
            if sb is not None:
                any_sym = True
            s_bytes.append(sb)
        if pin_ea:
            _pin_expr(sym_addr, va)
        if track_read_slots:
            _note_read_slot(va, nbytes, c_val)
        if not any_sym:
            if nbytes == 8 and c_val == 0 and _STK_LO_LIMIT <= va < snap_local_hi:
                recent_zero_stk_reads.append((cur_step, va))
            return True, c_val, None
        parts = []
        for i in range(nbytes - 1, -1, -1):
            sb = s_bytes[i]
            if sb is None:
                parts.append(_bv_val_v22((c_val >> (8 * i)) & 0xFF, 8))
            else:
                parts.append(sb)
        s_expr = parts[0] if len(parts) == 1 else z3.Concat(*parts)
        return True, c_val, s_expr

    def _write_mem(va: int, nbytes: int, c_val: int, s_val: z3.BitVecRef | None, sym_addr: z3.BitVecRef | None) -> bool:
        ok_m0, _mut0, _db0, rhi0 = _va_region_info(va)
        if not ok_m0:
            return False
        if va + nbytes > rhi0:
            for i in range(1, nbytes):
                if not _va_region_info(va + i)[0]:
                    return False
        _pin_expr(sym_addr, va)
        s_n = _bv_of(c_val, s_val, nbytes * 8) if (s_val is not None and enable_sym) else None
        if written_s_owner:
            _invalidate_sym_chunk_range(va, nbytes)
        for i in range(nbytes):
            bva = va + i
            if written_ow_meta:
                written_ow_meta.pop(bva, None)
            written_c[bva] = (c_val >> (8 * i)) & 0xFF
            if written_s:
                written_s.pop(bva, None)
        if s_n is not None:
            if nbytes > 1:
                written_s_chunks[va] = (nbytes, s_n)
                for i in range(nbytes):
                    written_s_owner[va + i] = va
            else:
                written_s[va] = s_n
        return True

    def _bv_of(cv: int, sv: z3.BitVecRef | None, bits: int) -> z3.BitVecRef:
        if sv is None:
            return _bv_val_v22(cv, bits)
        w = sv.size()
        if w > bits:
            return z3.Extract(bits - 1, 0, sv)
        if w < bits:
            hi_c = (cv >> w) & ((1 << (bits - w)) - 1)
            return z3.Concat(_bv_val_v22(hi_c, bits - w), sv)
        return sv

    def _read_gpr(rn: str) -> tuple[int, z3.BitVecRef | None, int]:
        canon, w, skind, _ = GPR_TABLE[rn]
        cv = gprs_c[canon]
        sv = gprs_s[canon]
        bits = w * 8
        if skind == "full":
            return cv, sv, 64
        if skind == "hi8":
            return (cv >> 8) & 0xFF, (z3.Extract(15, 8, sv) if sv is not None else None), 8
        mask = (1 << bits) - 1
        return cv & mask, (z3.Extract(bits - 1, 0, sv) if sv is not None else None), bits

    def _write_gpr(rn: str, cv: int, sv: z3.BitVecRef | None) -> None:
        canon, w, skind, _ = GPR_TABLE[rn]
        if track_xmm_prov:
            gprs_prov.pop(canon, None)
        gpr_load_info.pop(canon, None)
        bits = w * 8
        c_mask = (1 << bits) - 1
        cv_n = cv & c_mask
        s_n = _bv_of(cv_n, sv, bits) if (enable_sym and sv is not None) else None
        if skind == "full":
            gprs_c[canon] = cv_n
            gprs_s[canon] = s_n
        elif skind == "lo32":
            gprs_c[canon] = cv_n
            gprs_s[canon] = z3.ZeroExt(32, s_n) if s_n is not None else None
        elif skind == "hi8":
            old_c = gprs_c[canon]
            gprs_c[canon] = (old_c & ~0xFF00) | (cv_n << 8)
            old_s = gprs_s[canon]
            if old_s is None and s_n is None:
                gprs_s[canon] = None
            else:
                oc = old_s if old_s is not None else z3.BitVecVal(old_c, 64)
                nb = s_n if s_n is not None else z3.BitVecVal(cv_n, 8)
                gprs_s[canon] = z3.Concat(z3.Extract(63, 16, oc), nb, z3.Extract(7, 0, oc))
        else:
            old_c = gprs_c[canon]
            gprs_c[canon] = (old_c & ~c_mask) | cv_n
            old_s = gprs_s[canon]
            if old_s is None and s_n is None:
                gprs_s[canon] = None
            else:
                oc = old_s if old_s is not None else z3.BitVecVal(old_c, 64)
                nl = s_n if s_n is not None else z3.BitVecVal(cv_n, bits)
                gprs_s[canon] = z3.Concat(z3.Extract(63, bits, oc), nl)

    def _compute_mem_ea(ins: Any, mem: Any) -> tuple[int, z3.BitVecRef | None] | None:
        if mem.segment == X86_REG_GS:
            if mem.disp == 0x58 and not mem.base and not mem.index:
                return get_tls_ptrs_base(), None
            return None
        if mem.base == X86_REG_RIP:
            return ins.address + ins.size + mem.disp, None
        c_ea = mem.disp
        s_parts: list[z3.BitVecRef] = []
        if mem.base:
            bc, bs, _ = _read_gpr(ins.reg_name(mem.base))
            c_ea += bc
            if bs is not None:
                s_parts.append(bs)
        if mem.index:
            ic, isym, _ = _read_gpr(ins.reg_name(mem.index))
            c_ea += ic * mem.scale
            if isym is not None:
                term = isym if mem.scale == 1 else (isym * z3.BitVecVal(mem.scale, 64))
                s_parts.append(term)
        c_ea = _u64(c_ea)
        if not s_parts or not enable_sym:
            return c_ea, None
        conc_bias = mem.disp
        if mem.base and gprs_s[GPR_TABLE[ins.reg_name(mem.base)][0]] is None:
            conc_bias += _read_gpr(ins.reg_name(mem.base))[0]
        if mem.index and gprs_s[GPR_TABLE[ins.reg_name(mem.index)][0]] is None:
            conc_bias += _read_gpr(ins.reg_name(mem.index))[0] * mem.scale
        s_ea = s_parts[0]
        for t in s_parts[1:]:
            s_ea = s_ea + t
        if conc_bias & 0xFFFFFFFFFFFFFFFF:
            s_ea = s_ea + z3.BitVecVal(conc_bias & 0xFFFFFFFFFFFFFFFF, 64)
        return c_ea, s_ea

    def _read_xmm_reg(ins: Any, reg_id: int) -> tuple[int, z3.BitVecRef | None]:
        rn = ins.reg_name(reg_id)
        idx = XMM_TABLE[rn] if rn in XMM_TABLE else YMM_TABLE[rn]
        return xmms_c[idx], xmms_s[idx]

    def _write_xmm_reg(ins: Any, reg_id: int, cv: int, sv: z3.BitVecRef | None, *, preserve_hi128: bool = False) -> None:
        rn = ins.reg_name(reg_id)
        if rn in YMM_TABLE:
            idx = YMM_TABLE[rn]
            xmm_load_ea.pop(idx, None)
            xmms_c[idx] = _u256(cv)
            xmms_s[idx] = _bv_of(_u256(cv), sv, min(256, max(128, sv.size()))) if (enable_sym and sv is not None) else None
        else:
            idx = XMM_TABLE[rn]
            xmm_load_ea.pop(idx, None)
            if preserve_hi128:
                xmms_c[idx] = (xmms_c[idx] & ~((1 << 128) - 1)) | _u128(cv)
            else:
                xmms_c[idx] = _u128(cv)
            xmms_s[idx] = _bv_of(_u128(cv), sv, 128) if (enable_sym and sv is not None) else None

    def _read_op_gpr_or_mem(
        ins: Any, op: Any, rip_va: int, *, pin_ea: bool = True
    ) -> tuple[bool, int, z3.BitVecRef | None, int]:
        bits = op.size * 8
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            cv, sv, b = _read_gpr(rn)
            return True, cv, sv, b
        if op.type == X86_OP_IMM:
            return True, op.imm & ((1 << bits) - 1), None, bits
        if op.type == X86_OP_MEM:
            if op.mem.segment == X86_REG_GS and op.mem.disp == 0x58 and not op.mem.base and not op.mem.index:
                return True, get_tls_ptrs_base(), None, bits
            ea_res = _compute_mem_ea(ins, op.mem)
            if ea_res is None:
                return False, 0, None, bits
            ea, s_ea = ea_res
            ok_r, cv, sv = _read_mem(ea, op.size, s_ea, rip_va, pin_ea=pin_ea)
            if not ok_r:
                return False, cv, s_ea, bits
            return True, cv, sv, bits
        return False, 0, None, bits

    def _write_op_gpr_or_mem(ins: Any, op: Any, cv: int, sv: z3.BitVecRef | None) -> tuple[bool, int, z3.BitVecRef | None]:
        if op.type == X86_OP_REG:
            _write_gpr(ins.reg_name(op.reg), cv, sv)
            return True, 0, None
        if op.type == X86_OP_MEM:
            ea_res = _compute_mem_ea(ins, op.mem)
            if ea_res is None:
                return False, 0, None
            ea, s_ea = ea_res
            if not _write_mem(ea, op.size, cv, sv, s_ea):
                return False, ea, s_ea
            return True, 0, None
        return False, 0, None

    def _read_vec_op(ins: Any, op: Any, rlen: int, rip_va: int) -> tuple[bool, int, z3.BitVecRef | None]:
        if op.type == X86_OP_REG:
            cv, sv = _read_xmm_reg(ins, op.reg)
            return True, cv, sv
        ea_res = _compute_mem_ea(ins, op.mem)
        if ea_res is None:
            return False, 0, None
        ok_r, cv, sv = _read_mem(ea_res[0], rlen, ea_res[1], rip_va)
        if not ok_r:
            return False, cv, ea_res[1]
        return True, cv, sv

    flags = _FlagStateV22()
    has_parity_jcc = bool(rec.get("has_parity_jcc"))

    def _clear_sym_flags() -> None:
        flags.cmp_kind = ""
        flags.cmp_lhs = flags.cmp_rhs = None
        flags.s_cf = flags.s_of = flags.s_zf = flags.s_sf = flags.s_pf = None
        flags.lazy_sym = None
        if track_xmm_prov:
            flags_xmm_prov.clear()

    def _materialize_lazy_flags(
        *,
        need_cf: bool = False,
        need_zf: bool = False,
        need_sf: bool = False,
        need_of: bool = False,
        need_pf: bool = False,
    ) -> None:
        ls = flags.lazy_sym
        if ls is None or not enable_sym:
            return
        kind = ls[0]
        if kind == "logic":
            _, bits, s_b, set_cf = ls
            if set_cf and need_cf and flags.s_cf is None:
                flags.s_cf = _Z3_FALSE
            if need_of and flags.s_of is None:
                flags.s_of = _Z3_FALSE
            if need_zf and flags.s_zf is None:
                flags.s_zf = s_b == _bv_val_v22(0, bits)
            if need_sf and flags.s_sf is None:
                flags.s_sf = _bv_msb(s_b) == _bv_val_v22(1, 1)
            if need_pf and flags.s_pf is None:
                flags.s_pf = _bv_parity8(z3.Extract(7, 0, s_b))
            return
        if kind == "sub":
            _, bits, a, b, s_a, s_b, write_cf = ls
            la = _bv_of(a, s_a, bits)
            rb = _bv_of(b, s_b, bits)
            if need_cf and write_cf and flags.s_cf is None:
                flags.s_cf = z3.ULT(la, rb)
            if need_zf and flags.s_zf is None:
                flags.s_zf = la == rb
            if need_sf or need_of or need_pf:
                res_bv = la - rb
                if need_sf and flags.s_sf is None:
                    flags.s_sf = _bv_msb(res_bv) == _bv_val_v22(1, 1)
                if need_of and flags.s_of is None:
                    flags.s_of = z3.Extract(bits - 1, bits - 1, (la ^ rb) & (la ^ res_bv)) == _bv_val_v22(1, 1)
                if need_pf and flags.s_pf is None:
                    flags.s_pf = _bv_parity8(z3.Extract(7, 0, res_bv))
            return
        if kind == "add":
            _, bits, a, b, s_a, s_b, write_cf = ls
            la = _bv_of(a, s_a, bits)
            rb = _bv_of(b, s_b, bits)
            res_bv = la + rb
            if need_cf and write_cf and flags.s_cf is None:
                flags.s_cf = z3.ULT(res_bv, la)
            if need_zf and flags.s_zf is None:
                flags.s_zf = res_bv == _bv_val_v22(0, bits)
            if need_sf and flags.s_sf is None:
                flags.s_sf = _bv_msb(res_bv) == _bv_val_v22(1, 1)
            if need_of and flags.s_of is None:
                flags.s_of = z3.Extract(bits - 1, bits - 1, ~(la ^ rb) & (la ^ res_bv)) == _bv_val_v22(1, 1)
            if need_pf and flags.s_pf is None:
                flags.s_pf = _bv_parity8(z3.Extract(7, 0, res_bv))

    def _set_logic_flags(bits: int, c_res: int, s_res: z3.BitVecRef | None, *, set_cf: bool = True) -> None:
        if track_xmm_prov:
            flags_xmm_prov.clear()
        mask = (1 << bits) - 1
        r = c_res & mask
        lsb = r & 0xFF
        p = 1 if (_POPCNT_LUT[lsb] & 1) == 0 else 0
        flags.cf = 0
        flags.of = 0
        flags.zf = 1 if r == 0 else 0
        flags.sf = 1 if (r >> (bits - 1)) & 1 else 0
        flags.pf = p
        flags.cmp_kind = ""
        flags.cmp_lhs = None
        flags.cmp_rhs = None
        flags.s_cf = flags.s_of = flags.s_zf = flags.s_sf = flags.s_pf = None
        if s_res is not None and enable_sym:
            s_b = z3.Extract(bits - 1, 0, s_res) if s_res.size() != bits else s_res
            flags.lazy_sym = ("logic", bits, s_b, set_cf)
        else:
            flags.lazy_sym = None

    def _set_sub_flags(
        bits: int, a_c: int, b_c: int, s_a: z3.BitVecRef | None, s_b: z3.BitVecRef | None, c_res: int,
        *, preserve_cf: bool = False,
    ) -> None:
        if track_xmm_prov:
            flags_xmm_prov.clear()
        mask = (1 << bits) - 1
        a = a_c & mask
        b = b_c & mask
        r = c_res & mask
        flags.zf = 1 if r == 0 else 0
        flags.cf = 1 if a < b else 0
        sbit = 1 << (bits - 1)
        flags.sf = 1 if (r & sbit) else 0
        flags.of = 1 if (((a ^ b) & (a ^ r)) & sbit) else 0
        flags.pf = 1 if (_POPCNT_LUT[r & 0xFF] & 1) == 0 else 0
        flags.cmp_kind = ""
        flags.cmp_lhs = flags.cmp_rhs = None
        flags.s_of = flags.s_zf = flags.s_sf = flags.s_pf = None
        if not preserve_cf:
            flags.s_cf = None
        if enable_sym and (s_a is not None or s_b is not None):
            flags.lazy_sym = ("sub", bits, a, b, s_a, s_b, not preserve_cf)
        else:
            flags.lazy_sym = None

    def _set_add_flags(
        bits: int, a_c: int, b_c: int, s_a: z3.BitVecRef | None, s_b: z3.BitVecRef | None, c_res: int,
        *, preserve_cf: bool = False,
    ) -> None:
        if track_xmm_prov:
            flags_xmm_prov.clear()
        mask = (1 << bits) - 1
        a = a_c & mask
        b = b_c & mask
        r = c_res & mask
        sbit = 1 << (bits - 1)
        flags.zf = 1 if r == 0 else 0
        flags.cf = 1 if (a + b) > mask else 0
        flags.sf = 1 if (r & sbit) else 0
        flags.of = 1 if ((~(a ^ b) & (a ^ r)) & sbit) else 0
        flags.pf = 1 if (_POPCNT_LUT[r & 0xFF] & 1) == 0 else 0
        flags.cmp_kind = ""
        flags.cmp_lhs = flags.cmp_rhs = None
        flags.s_of = flags.s_zf = flags.s_sf = flags.s_pf = None
        if not preserve_cf:
            flags.s_cf = None
        if enable_sym and (s_a is not None or s_b is not None):
            flags.lazy_sym = ("add", bits, a, b, s_a, s_b, not preserve_cf)
        else:
            flags.lazy_sym = None

    def _eval_cc(cc_raw: str, *, need_sym: bool = True) -> tuple[bool, z3.BoolRef | None]:
        cc = _norm_cc(cc_raw)
        if cc == "je":
            taken = bool(flags.zf)
        elif cc == "jne":
            taken = not bool(flags.zf)
        elif cc == "jb":
            taken = bool(flags.cf)
        elif cc == "jae":
            taken = not bool(flags.cf)
        elif cc == "jbe":
            taken = bool(flags.cf or flags.zf)
        elif cc == "ja":
            taken = not bool(flags.cf or flags.zf)
        elif cc == "jl":
            taken = bool(flags.sf != flags.of)
        elif cc == "jge":
            taken = bool(flags.sf == flags.of)
        elif cc == "jle":
            taken = bool(flags.zf or (flags.sf != flags.of))
        elif cc == "jg":
            taken = bool((not flags.zf) and (flags.sf == flags.of))
        elif cc == "js":
            taken = bool(flags.sf)
        elif cc == "jns":
            taken = not bool(flags.sf)
        elif cc == "jo":
            taken = bool(flags.of)
        elif cc == "jno":
            taken = not bool(flags.of)
        elif cc == "jp":
            taken = bool(flags.pf)
        elif cc == "jnp":
            taken = not bool(flags.pf)
        else:
            return False, None

        if (not enable_sym) or (not need_sym):
            return taken, None

        ls = flags.lazy_sym
        if ls is not None and ls[0] == "sub":
            _, bits_l, a_l, b_l, sa_l, sb_l, write_cf_l = ls
            if write_cf_l and cc in ("je", "jne", "jb", "jae", "jbe", "ja", "jl", "jge", "jle", "jg"):
                la = _bv_of(a_l, sa_l, bits_l)
                rb = _bv_of(b_l, sb_l, bits_l)
                if cc == "je":
                    return taken, la == rb
                if cc == "jne":
                    return taken, la != rb
                if cc == "jb":
                    return taken, z3.ULT(la, rb)
                if cc == "jae":
                    return taken, z3.UGE(la, rb)
                if cc == "jbe":
                    return taken, z3.ULE(la, rb)
                if cc == "ja":
                    return taken, z3.UGT(la, rb)
                if cc == "jl":
                    return taken, la < rb
                if cc == "jge":
                    return taken, la >= rb
                if cc == "jle":
                    return taken, la <= rb
                return taken, la > rb

        if ls is not None:
            _materialize_lazy_flags(
                need_cf=(cc in ("jb", "jae", "jbe", "ja")),
                need_zf=(cc in ("je", "jne", "jbe", "ja", "jle", "jg")),
                need_sf=(cc in ("jl", "jge", "jle", "jg", "js", "jns")),
                need_of=(cc in ("jl", "jge", "jle", "jg", "jo", "jno")),
                need_pf=(cc in ("jp", "jnp")),
            )

        if flags.cmp_kind == "sub" and flags.cmp_lhs is not None and flags.cmp_rhs is not None:
            a, b = flags.cmp_lhs, flags.cmp_rhs
            if cc == "je":
                return taken, a == b
            if cc == "jne":
                return taken, a != b
            if cc == "jb":
                return taken, z3.ULT(a, b)
            if cc == "jae":
                return taken, z3.UGE(a, b)
            if cc == "jbe":
                return taken, z3.ULE(a, b)
            if cc == "ja":
                return taken, z3.UGT(a, b)
            if cc == "jl":
                return taken, a < b
            if cc == "jge":
                return taken, a >= b
            if cc == "jle":
                return taken, a <= b
            if cc == "jg":
                return taken, a > b
            if cc == "js":
                return taken, flags.s_sf
            if cc == "jns":
                return taken, (z3.Not(flags.s_sf) if flags.s_sf is not None else None)
            if cc == "jo":
                return taken, flags.s_of
            if cc == "jno":
                return taken, (z3.Not(flags.s_of) if flags.s_of is not None else None)
            if cc == "jp":
                return taken, flags.s_pf
            if cc == "jnp":
                return taken, (z3.Not(flags.s_pf) if flags.s_pf is not None else None)
            return taken, None

        if flags.cmp_kind in ("f32", "f64") and flags.cmp_lhs is not None and flags.cmp_rhs is not None:
            is64 = flags.cmp_kind == "f64"
            ka, va = _bv_f_key_v15(flags.cmp_lhs, is64)
            kb, vb = _bv_f_key_v15(flags.cmp_rhs, is64)
            both_valid = z3.And(va, vb)
            if cc == "je":
                return taken, z3.Or(z3.Not(both_valid), ka == kb)
            if cc == "jne":
                return taken, z3.And(both_valid, ka != kb)
            if cc == "jb":
                return taken, z3.Or(z3.Not(both_valid), z3.ULT(ka, kb))
            if cc == "jae":
                return taken, z3.And(both_valid, z3.UGE(ka, kb))
            if cc == "jbe":
                return taken, z3.Or(z3.Not(both_valid), z3.ULE(ka, kb))
            if cc == "ja":
                return taken, z3.And(both_valid, z3.UGT(ka, kb))
            if cc == "jp":
                return taken, z3.Or(z3.Not(va), z3.Not(vb))
            if cc == "jnp":
                return taken, both_valid
            return taken, None

        if flags.s_zf is None and flags.s_cf is None and flags.s_sf is None and flags.s_of is None:
            return taken, None

        def _b_zf() -> z3.BoolRef:
            return flags.s_zf if flags.s_zf is not None else (_Z3_TRUE if flags.zf else _Z3_FALSE)
        def _b_cf() -> z3.BoolRef:
            return flags.s_cf if flags.s_cf is not None else (_Z3_TRUE if flags.cf else _Z3_FALSE)
        def _b_sf() -> z3.BoolRef:
            return flags.s_sf if flags.s_sf is not None else (_Z3_TRUE if flags.sf else _Z3_FALSE)
        def _b_of() -> z3.BoolRef:
            return flags.s_of if flags.s_of is not None else (_Z3_TRUE if flags.of else _Z3_FALSE)
        def _b_pf() -> z3.BoolRef:
            return flags.s_pf if flags.s_pf is not None else (_Z3_TRUE if flags.pf else _Z3_FALSE)

        if cc == "je":
            return taken, _b_zf()
        if cc == "jne":
            return taken, z3.Not(_b_zf())
        if cc == "jb":
            return taken, _b_cf()
        if cc == "jae":
            return taken, z3.Not(_b_cf())
        if cc == "jbe":
            return taken, z3.Or(_b_cf(), _b_zf())
        if cc == "ja":
            return taken, z3.And(z3.Not(_b_cf()), z3.Not(_b_zf()))
        if cc == "jl":
            return taken, _b_sf() != _b_of()
        if cc == "jge":
            return taken, _b_sf() == _b_of()
        if cc == "jle":
            return taken, z3.Or(_b_zf(), _b_sf() != _b_of())
        if cc == "jg":
            return taken, z3.And(z3.Not(_b_zf()), _b_sf() == _b_of())
        if cc == "js":
            return taken, _b_sf()
        if cc == "jns":
            return taken, z3.Not(_b_sf())
        if cc == "jo":
            return taken, _b_of()
        if cc == "jno":
            return taken, z3.Not(_b_of())
        if cc == "jp":
            return taken, _b_pf()
        if cc == "jnp":
            return taken, z3.Not(_b_pf())
        return taken, None

    def _apply_mock_call(mk_mi: int, mk_key: str, mk: Win64Mock, *, is_tail: bool = False) -> None:
        ord_k = mock_ordinals.get(mk_key, 0)
        mock_ordinals[mk_key] = ord_k + 1
        mock_call_counts[mk_key] = mock_call_counts.get(mk_key, 0) + 1
        rseq = mk.ret_rax if isinstance(mk.ret_rax, list) else [int(mk.ret_rax)]
        xseq = mk.ret_xmm0 if isinstance(mk.ret_xmm0, list) else [bytes(mk.ret_xmm0)]
        r_c = int(rseq[min(ord_k, len(rseq) - 1)]) & 0xFFFFFFFFFFFFFFFF
        xb = xseq[min(ord_k, len(xseq) - 1)] or bytes(16)
        x_c = int.from_bytes(xb.ljust(16, b"\x00")[:16], "little")

        # Exact win64_sandbox_v2.cpp:217-330 out_write_mask / owm_mode / out_write_seq parity!
        for _ai_ca in range(4):
            _ava_ca = gprs_c[_ARG_GPR_4[_ai_ca]]
            if _ava_ca:
                _in_stk_ca = (get_guest_stack_base() + 0x1000 <= _ava_ca < snap_local_hi)
                if _in_stk_ca or _is_writable_guest_va(_ava_ca):
                    call_out_args.append((mk_key, ord_k, _ai_ca, _ava_ca))
        if len(call_out_args) > 256:
            del call_out_args[:64]
        ow_mask_full = int(getattr(mk, "out_write_mask", 0) or 0)
        ow_mask = ow_mask_full & 0xFF
        ow_len = max(0, int(getattr(mk, "out_write_len", 0) or 0))
        ow_seq = getattr(mk, "out_write_seq", ()) or ()
        if ow_mask and (ow_len > 0 or ow_seq):
            for ai_w in range(8):
                if not (ow_mask & (1 << ai_w)):
                    continue
                if ai_w < 4:
                    p_va = gprs_c[_ARG_GPR_4[ai_w]]
                    p_s = gprs_s[_ARG_GPR_4[ai_w]]
                else:
                    ok_s, p_va, p_s = _read_mem(gprs_c["rsp"] + (0x28 if is_tail else 0x20) + (ai_w - 4) * 8, 8, None, 0)
                    if not ok_s:
                        continue
                _pin_expr(p_s, p_va)
                in_stk = (get_guest_stack_base() + 0x1000 <= p_va < snap_local_hi)
                if in_stk:
                    stk_ctor_calls[p_va] = (mk_key, ord_k)
                region_end = 0
                if in_stk:
                    region_end = snap_local_hi
                elif ow_seq:
                    ok_pt, is_mut, _db, rhi = _va_region_info(p_va)
                    if ok_pt and is_mut:
                        region_end = rhi
                if region_end <= p_va:
                    continue
                avail = region_end - p_va
                wdata: bytes = b""
                if ow_seq:
                    pay = ow_seq[min(ord_k, len(ow_seq) - 1)]
                    if pay and avail > 0:
                        wdata = bytes(pay[:avail])
                elif ow_len > 0 and in_stk:
                    wlen = min(ow_len, avail)
                    owm_mode = (ow_mask_full >> 8) & 0x7
                    buf = bytearray(wlen)
                    if owm_mode == 1:
                        off = 0
                        q = 0
                        while off + 8 <= wlen:
                            struct.pack_into("<Q", buf, off, _out_ptrs_m1()[(ord_k + q) & 3])
                            off += 8
                            q += 1
                        for k_t in range(off, wlen):
                            buf[k_t] = 0x01
                    elif owm_mode == 2:
                        off = 0
                        q = 0
                        while off + 4 <= wlen:
                            struct.pack_into("<I", buf, off, ((ord_k + q) % 3) + 1)
                            off += 4
                            q += 1
                        for k_t in range(off, wlen):
                            buf[k_t] = 0x01
                    elif owm_mode == 3:
                        if wlen >= 16:
                            off = 0
                            while off < wlen:
                                if off + 16 <= wlen:
                                    struct.pack_into("<IIQ", buf, off, 1 + (ord_k & 1), 2, (get_heap_base() + 0x18200))
                                    off += 16
                                elif off + 4 <= wlen:
                                    struct.pack_into("<I", buf, off, 2)
                                    off += 4
                                else:
                                    buf[off] = 0x01
                                    off += 1
                        elif wlen == 8:
                            struct.pack_into("<Q", buf, 0, (get_heap_base() + 0x18200))
                        else:
                            off = 0
                            while off + 4 <= wlen:
                                struct.pack_into("<I", buf, off, 2)
                                off += 4
                            for k_t in range(off, wlen):
                                buf[k_t] = 0x01
                    elif owm_mode == 4:
                        pass
                    elif owm_mode == 5:
                        off = 0
                        q = 0
                        while off + 4 <= wlen:
                            struct.pack_into("<I", buf, off, _OUT_FLOATS_M5[(ord_k + q) & 3])
                            off += 4
                            q += 1
                        for k_t in range(off, wlen):
                            buf[k_t] = 0x01
                    else:
                        for k_t in range(wlen):
                            v = ((ord_k + 1) * 0x29 + k_t * 0x13 + 0x5A) & 0xFF
                            buf[k_t] = 0x5A if v == 0 else v
                    wdata = bytes(buf)
                if wdata:
                    ow_base_bytes[(mk_key, ord_k)] = wdata
                    if written_s_owner:
                        _invalidate_sym_chunk_range(p_va, len(wdata))
                for bi, b_val in enumerate(wdata):
                    written_c[p_va + bi] = b_val
                    written_s[p_va + bi] = None
                    if enable_sym:
                        written_ow_meta[p_va + bi] = (mk_key, ord_k, bi)
                    else:
                        written_ow_meta.pop(p_va + bi, None)

        gprs_c["rax"] = r_c
        xmms_c[0] = x_c
        if enable_sym:
            vn_r = f"cr|{mk_key}|{ord_k}"
            init_vals[vn_r] = r_c
            gprs_s["rax"] = _mk_bv(vn_r, 64)
            vn_x = f"cx|{mk_key}|{ord_k}"
            init_vals[vn_x] = x_c
            xmms_s[0] = _mk_bv(vn_x, 128)
        else:
            gprs_s["rax"] = None
            xmms_s[0] = None

        for cg in ("rcx", "rdx", "r8", "r9", "r10", "r11"):
            if cg != "rax":
                gprs_s[cg] = None
            gpr_load_info.pop(cg, None)
        gpr_load_info.pop("rax", None)
        for cx in range(1, 6):
            xmms_s[cx] = None
        _clear_sym_flags()
        if track_xmm_prov:
            xmms_prov[0] = [("mxmm", mk_key, ord_k)]
            for cx in range(1, 6):
                xmms_prov[cx] = []
            for cg in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
                gprs_prov.pop(cg, None)

    func_lo = get_image_base() + rva
    func_hi = func_lo + size
    rip = func_lo
    events: list[PathEvent] = []
    switches: list[SwitchEvent] = []
    br_sym_counts: dict[int, int] = {}
    br_hit_counts: dict[int, int] = {}
    backedge_brs: set[int] = set()
    sym_ever_brs: set[int] = set()
    last_new_br_step = 0
    sym_ev_count = 0
    psign_sym_ops = 0

    for step_i in range(max_steps):
        cur_step = step_i
        if (
            enable_sym
            and early_loop_break > 0
            and (step_i - last_new_br_step) >= 350
            and br_hit_counts
        ):
            hot_const_backedge = any(
                br_hit_counts.get(b_k, 0) >= early_loop_break
                for b_k in backedge_brs
                if b_k not in sym_ever_brs
            )
            max_br_hits = max(br_hit_counts.values())
            if (not hot_const_backedge and max_br_hits >= early_loop_break) or max_br_hits >= max(early_loop_break, 600):
                return _make_trace_res(
                    ok=False, stopped_reason="step_limit", events=events, switches=switches,
                    pinned=pinned, init_vals=init_vals, steps=step_i,
                )
        if len(events) >= max_events:
            return _make_trace_res(
                ok=False, stopped_reason="step_limit", events=events, switches=switches,
                pinned=pinned, init_vals=init_vals, steps=step_i,
            )
        if rip == GUEST_RET_SENTINEL:
            return _make_trace_res(
                ok=True, stopped_reason="ret", events=events, switches=switches, pinned=pinned,
                ret_rax_c=gprs_c["rax"], ret_rax_s=gprs_s["rax"],
                ret_xmm0_c=xmms_c[0], ret_xmm0_s=xmms_s[0],
                init_vals=init_vals, steps=step_i,
            )
        if rip in mock_by_va:
            mi, mk_key, mk = mock_by_va[rip]
            _apply_mock_call(mi, mk_key, mk, is_tail=True)
            return _make_trace_res(
                ok=True, stopped_reason="tail_mock", events=events, switches=switches, pinned=pinned,
                ret_rax_c=gprs_c["rax"], ret_rax_s=gprs_s["rax"],
                ret_xmm0_c=xmms_c[0], ret_xmm0_s=xmms_s[0],
                init_vals=init_vals, steps=step_i + 1,
            )
        if not (func_lo <= rip < func_hi):
            return _make_trace_res(
                ok=True, stopped_reason="tail_ext", events=events, switches=switches, pinned=pinned,
                ret_rax_c=gprs_c["rax"], ret_rax_s=gprs_s["rax"],
                ret_xmm0_c=xmms_c[0], ret_xmm0_s=xmms_s[0],
                init_vals=init_vals, steps=step_i,
            )

        ins = _disasm_at_cached_v19(pe, rip)
        if ins is None:
            return _make_trace_res(
                ok=False, stopped_reason="bad_decode", events=events, switches=switches,
                pinned=pinned, init_vals=init_vals, steps=step_i,
            )

        mn = ins.mnemonic
        ops = ins.operands
        if track_read_slots:
            cur_insn_is_fp = mn.endswith(("ss", "sd", "ps", "pd")) or ("cvt" in mn) or ("comi" in mn) or ("round" in mn)
        next_rip = ins.address + ins.size
        ins_rva = ins.address - get_image_base()

        # Latch switch index BEFORE movsxd overwrites tgt_reg (handles rIdx == rTgt cleanly)
        if ins_rva in jtbl_by_mov:
            js = jtbl_by_mov[ins_rva]
            ic_v, is_v, _ = _read_gpr(str(js["idx_canon"]))
            jtbl_idx_latch[int(js["jmp_rva"])] = (ic_v & 0xFFFFFFFF, is_v)

        if mn in ("nop", "endbr64", "pause", "prefetcht0", "prefetcht1", "prefetchnta", "prefetchw", "clwb", "mfence", "sfence", "lfence"):
            rip = next_rip
            continue

        if mn == "vzeroupper":
            for xi_z in range(16):
                xmms_c[xi_z] = _u128(xmms_c[xi_z])
                if xmms_s[xi_z] is not None and xmms_s[xi_z].size() > 128:
                    xmms_s[xi_z] = z3.Extract(127, 0, xmms_s[xi_z])
            rip = next_rip
            continue

        if mn in ("int3", "ud2"):
            return _make_trace_res(
                ok=False, stopped_reason="trap", events=events, switches=switches,
                pinned=pinned, init_vals=init_vals, steps=step_i,
            )

        if mn == "ret":
            ok_r, ret_target, s_ret = _read_mem(gprs_c["rsp"], 8, None, rip)
            if not ok_r:
                return _make_trace_res(
                    ok=False, stopped_reason="fault_ret", events=events, switches=switches, pinned=pinned,
                    fault=(rip, ret_target, None), init_vals=init_vals, steps=step_i,
                )
            _pin_expr(s_ret, ret_target)
            gprs_c["rsp"] = _u64(gprs_c["rsp"] + 8)
            rip = ret_target
            continue

        if mn == "jmp":
            op0 = ops[0]
            if op0.type == X86_OP_IMM:
                rip = op0.imm
            else:
                ok_j, tgt_va, s_tgt, _ = _read_op_gpr_or_mem(ins, op0, rip)
                if not ok_j:
                    return _make_trace_res(
                        ok=False, stopped_reason="fault_jmp", events=events, switches=switches, pinned=pinned,
                        fault=(rip, tgt_va, s_tgt), init_vals=init_vals, steps=step_i,
                    )
                if ins_rva in jtbl_by_jmp:
                    js = jtbl_by_jmp[ins_rva]
                    l_c, l_s = jtbl_idx_latch.get(ins_rva, (0, None))
                    tcnt = int(js["tcnt"])
                    tgt_rva_j = tgt_va - get_image_base()
                    chosen_arm = -1
                    arm_by_idx = list(js["arm_by_idx"])
                    targets_j = list(js["targets"])
                    if 0 <= l_c < len(targets_j):
                        chosen_arm = l_c
                    elif tgt_rva_j in targets_j:
                        chosen_arm = targets_j.index(tgt_rva_j)
                    if enable_sym and l_s is not None and len(switches) < 64:
                        switches.append(
                            SwitchEvent(
                                step_i=step_i,
                                jmp_rva=ins_rva,
                                arm_base_idx=int(js["arm_base_idx"]),
                                tcnt=tcnt,
                                idx_c=l_c,
                                idx_s=l_s,
                                chosen_arm=chosen_arm,
                                arm_by_idx=arm_by_idx,
                            )
                        )
                    _pin_expr(l_s, l_c)
                    rip = tgt_va
                    continue
                if tgt_va not in mock_by_va and not (func_lo <= tgt_va < func_hi):
                    uc_slot_j: int | None = None
                    uc_base_j: int | None = None
                    if op0.type == X86_OP_MEM:
                        _ej = _compute_mem_ea(ins, op0.mem)
                        if _ej is not None and op0.mem.segment == 0:
                            uc_slot_j = _ej[0]
                        if op0.mem.base != 0:
                            _bcj = GPR_TABLE.get(ins.reg_name(op0.mem.base), ("",))[0]
                            _bij = gpr_load_info.get(_bcj)
                            if _bij is not None:
                                uc_base_j = _bij[0]
                    elif op0.type == X86_OP_REG:
                        _rcj = GPR_TABLE.get(ins.reg_name(op0.reg), ("",))[0]
                        _sij = gpr_load_info.get(_rcj)
                        if _sij is not None:
                            uc_slot_j = _sij[0]
                    if s_tgt is not None or uc_slot_j is not None or uc_base_j is not None:
                        return _make_trace_res(
                            ok=False, stopped_reason="unmocked_call", events=events, switches=switches, pinned=pinned,
                            fault=(rip, tgt_va, s_tgt), init_vals=init_vals, steps=step_i,
                            unmocked_call_slot_ea=uc_slot_j, unmocked_call_base_ea=uc_base_j,
                        )
                _pin_expr(s_tgt, tgt_va)
                rip = tgt_va
            continue

        if mn in JCC_MAP:
            br_idx = jcc_rva_to_idx.get(ins_rva, -1)
            if br_idx >= 0:
                if br_idx not in br_hit_counts:
                    last_new_br_step = step_i
                br_hit_counts[br_idx] = br_hit_counts.get(br_idx, 0) + 1
                if ops and ops[0].type == X86_OP_IMM and ops[0].imm < rip:
                    backedge_brs.add(br_idx)
            cnt_b = br_sym_counts.get(br_idx, 0)
            is_frontier = (covered_edges is None) or (br_idx < 0) or ((2 * br_idx) not in covered_edges) or ((2 * br_idx + 1) not in covered_edges)
            need_sym_cc = enable_sym and ((cnt_b < 4 and sym_ev_count < 512) if is_frontier else (cnt_b < 2 and sym_ev_count < 320))
            taken, cond_z3 = _eval_cc(mn, need_sym=need_sym_cc)
            if cond_z3 is not None:
                br_sym_counts[br_idx] = cnt_b + 1
                sym_ev_count += 1
                if br_idx >= 0:
                    sym_ever_brs.add(br_idx)
            if track_xmm_prov and br_idx >= 0 and flags_xmm_prov and (cond_z3 is None):
                prov_k = (br_idx, taken)
                if prov_k not in seen_xmm_prov_br:
                    seen_xmm_prov_br.add(prov_k)
                    xmm_br_provs.append((step_i, br_idx, taken, list(flags_xmm_prov)))
            events.append(PathEvent(step_i=step_i, br_idx=br_idx, taken=taken, cond_z3=cond_z3))
            rip = ops[0].imm if (taken and ops and ops[0].type == X86_OP_IMM) else next_rip
            continue

        if mn == "call":
            op0 = ops[0]
            s_tgt: z3.BitVecRef | None = None
            uc_slot_c: int | None = None
            uc_base_c: int | None = None
            if op0.type == X86_OP_IMM:
                tgt_va = op0.imm
            else:
                if op0.type == X86_OP_MEM:
                    _ec = _compute_mem_ea(ins, op0.mem)
                    if _ec is not None and op0.mem.segment == 0:
                        uc_slot_c = _ec[0]
                    if op0.mem.base != 0:
                        _bcc = GPR_TABLE.get(ins.reg_name(op0.mem.base), ("",))[0]
                        _bic = gpr_load_info.get(_bcc)
                        if _bic is not None:
                            uc_base_c = _bic[0]
                elif op0.type == X86_OP_REG:
                    _rcc = GPR_TABLE.get(ins.reg_name(op0.reg), ("",))[0]
                    _sic = gpr_load_info.get(_rcc)
                    if _sic is not None:
                        uc_slot_c = _sic[0]
                ok_c, tgt_va, s_tgt, _ = _read_op_gpr_or_mem(ins, op0, rip)
                if not ok_c:
                    return _make_trace_res(
                        ok=False, stopped_reason="fault_call", events=events, switches=switches, pinned=pinned,
                        fault=(rip, tgt_va, s_tgt), init_vals=init_vals, steps=step_i,
                        unmocked_call_slot_ea=uc_slot_c, unmocked_call_base_ea=uc_base_c,
                    )
            if tgt_va in get_chkstk_vas():
                # __chkstk probes stack without clobbering any GPR/flags
                rip = next_rip
                continue
            if tgt_va in mock_by_va:
                _pin_expr(s_tgt, tgt_va)
                mi, mk_key, mk = mock_by_va[tgt_va]
                _apply_mock_call(mi, mk_key, mk)
                rip = next_rip
                continue
            if tgt_va == func_lo:
                _pin_expr(s_tgt, tgt_va)
                gprs_c["rsp"] = _u64(gprs_c["rsp"] - 8)
                _write_mem(gprs_c["rsp"], 8, next_rip, None, None)
                rip = tgt_va
                continue
            tgt_rva_ret = tgt_va - get_image_base()
            if tgt_rva_ret > 0 and pe.fn_sizes.get(tgt_rva_ret, 0) == 1:
                try:
                    if pe.read_bytes(tgt_rva_ret, 1) == b"\xc3":
                        _pin_expr(s_tgt, tgt_va)
                        rip = next_rip
                        continue
                except Exception:
                    pass
            return _make_trace_res(
                ok=False, stopped_reason="unmocked_call", events=events, switches=switches, pinned=pinned,
                fault=(rip, tgt_va, s_tgt), init_vals=init_vals, steps=step_i,
                unmocked_call_slot_ea=uc_slot_c, unmocked_call_base_ea=uc_base_c,
            )

        # Stack push/pop
        if mn == "push" and len(ops) == 1:
            ok_p, pv, ps, pb = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok_p:
                return _make_trace_res(ok=False, stopped_reason="fault_push", events=events, switches=switches, pinned=pinned, fault=(rip, pv, ps), init_vals=init_vals, steps=step_i)
            nb = max(2, pb // 8)
            gprs_c["rsp"] = _u64(gprs_c["rsp"] - nb)
            _write_mem(gprs_c["rsp"], nb, pv, ps, None)
            rip = next_rip
            continue

        if mn == "pop" and len(ops) == 1:
            nb = max(2, ops[0].size)
            ok_p, pv, ps = _read_mem(gprs_c["rsp"], nb, None, rip)
            if not ok_p:
                return _make_trace_res(ok=False, stopped_reason="fault_pop", events=events, switches=switches, pinned=pinned, fault=(rip, pv, ps), init_vals=init_vals, steps=step_i)
            gprs_c["rsp"] = _u64(gprs_c["rsp"] + nb)
            _write_op_gpr_or_mem(ins, ops[0], pv, ps)
            rip = next_rip
            continue

        # Data movement & conversions
        if mn in ("mov", "movabs", "movzx", "movsx", "movsxd", "movnti") and len(ops) == 2:
            ok_s, sv_c, sv_s, sb = _read_op_gpr_or_mem(
                ins, ops[1], rip, pin_ea=(ins_rva not in jtbl_by_mov)
            )
            if not ok_s:
                return _make_trace_res(ok=False, stopped_reason="fault_read", events=events, switches=switches, pinned=pinned, fault=(rip, sv_c, sv_s), init_vals=init_vals, steps=step_i)
            db = ops[0].size * 8
            if mn in ("movsx", "movsxd"):
                rc = _sext(sv_c, sb, db)
                rs = z3.SignExt(db - sb, _bv_of(sv_c, sv_s, sb)) if (sv_s is not None and enable_sym and db > sb) else sv_s
            elif mn == "movzx":
                rc = sv_c & ((1 << sb) - 1)
                rs = z3.ZeroExt(db - sb, _bv_of(sv_c, sv_s, sb)) if (sv_s is not None and enable_sym and db > sb) else sv_s
            else:
                rc, rs = sv_c, sv_s
            src_gp_p = (
                list(gprs_prov.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0], ()))
                if (track_xmm_prov and ops[1].type == X86_OP_REG)
                else []
            )
            src_li: tuple[int, int] | None = None
            if ops[1].type == X86_OP_MEM and ops[1].mem.segment == 0:
                _em_l = _compute_mem_ea(ins, ops[1].mem)
                if _em_l is not None:
                    src_li = (_em_l[0], int(ops[1].size))
            elif ops[1].type == X86_OP_REG and mn in ("mov", "movabs", "movzx", "movsx", "movsxd"):
                src_li = gpr_load_info.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0])
            ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            if not ok_w:
                return _make_trace_res(ok=False, stopped_reason="fault_write", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            if ops[0].type == X86_OP_REG:
                dst_gc = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                if track_xmm_prov and src_gp_p:
                    gprs_prov[dst_gc] = src_gp_p
                if src_li is not None:
                    gpr_load_info[dst_gc] = src_li
            rip = next_rip
            continue

        if mn == "lea" and len(ops) == 2 and ops[1].type == X86_OP_MEM:
            ea_res = _compute_mem_ea(ins, ops[1].mem)
            if ea_res is None:
                return _make_trace_res(ok=False, stopped_reason="fault_lea", events=events, switches=switches, pinned=pinned, fault=(rip, 0, None), init_vals=init_vals, steps=step_i)
            ea, s_ea = ea_res
            _write_op_gpr_or_mem(ins, ops[0], ea, s_ea)
            rip = next_rip
            continue

        if mn in ("cdqe", "cwde", "cdq", "cqo", "cbw", "cwd"):
            if mn == "cdqe":
                ac, as_, _ = _read_gpr("eax")
                _write_gpr("rax", _sext(ac, 32, 64), z3.SignExt(32, _bv_of(ac, as_, 32)) if (as_ is not None and enable_sym) else None)
            elif mn == "cwde":
                ac, as_, _ = _read_gpr("ax")
                _write_gpr("eax", _sext(ac, 16, 32), z3.SignExt(16, _bv_of(ac, as_, 16)) if (as_ is not None and enable_sym) else None)
            elif mn == "cbw":
                ac, as_, _ = _read_gpr("al")
                _write_gpr("ax", _sext(ac, 8, 16), z3.SignExt(8, _bv_of(ac, as_, 8)) if (as_ is not None and enable_sym) else None)
            elif mn == "cwd":
                ac, _, _ = _read_gpr("ax")
                _write_gpr("dx", 0xFFFF if (ac & 0x8000) else 0, None)
            elif mn == "cdq":
                ac, as_, _ = _read_gpr("eax")
                dc = 0xFFFFFFFF if (ac & 0x80000000) else 0
                ds = z3.If(z3.Extract(31, 31, _bv_of(ac, as_, 32)) == 1, z3.BitVecVal(0xFFFFFFFF, 32), z3.BitVecVal(0, 32)) if (as_ is not None and enable_sym) else None
                _write_gpr("edx", dc, ds)
            else:
                ac, as_, _ = _read_gpr("rax")
                dc = 0xFFFFFFFFFFFFFFFF if (ac & (1 << 63)) else 0
                ds = z3.If(z3.Extract(63, 63, _bv_of(ac, as_, 64)) == 1, z3.BitVecVal(0xFFFFFFFFFFFFFFFF, 64), z3.BitVecVal(0, 64)) if (as_ is not None and enable_sym) else None
                _write_gpr("rdx", dc, ds)
            rip = next_rip
            continue

        if mn.startswith("set") and len(ops) == 1:
            set_xp = list(flags_xmm_prov) if track_xmm_prov else []
            t_cc, c_cc = _eval_cc("j" + mn[3:])
            cv_set = 1 if t_cc else 0
            sv_set = z3.If(c_cc, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)) if (c_cc is not None and enable_sym) else None
            ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], cv_set, sv_set)
            if not ok_w:
                return _make_trace_res(ok=False, stopped_reason="fault_setcc", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            if track_xmm_prov and ops[0].type == X86_OP_REG and set_xp:
                gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = set_xp
            rip = next_rip
            continue

        if mn.startswith("cmov") and len(ops) == 2:
            t_cc, c_cc = _eval_cc("j" + mn[4:])
            ok_1, v1_c, v1_s, b1 = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok_1:
                return _make_trace_res(ok=False, stopped_reason="fault_cmov", events=events, switches=switches, pinned=pinned, fault=(rip, v1_c, v1_s), init_vals=init_vals, steps=step_i)
            _, v0_c, v0_s, _ = _read_op_gpr_or_mem(ins, ops[0], rip)
            out_c = v1_c if t_cc else v0_c
            if c_cc is not None and enable_sym:
                out_s = z3.If(c_cc, _bv_of(v1_c, v1_s, b1), _bv_of(v0_c, v0_s, b1))
            else:
                out_s = v1_s if t_cc else v0_s
            _write_op_gpr_or_mem(ins, ops[0], out_c, out_s)
            rip = next_rip
            continue

        # Core integer ALU
        if mn in ("cmp", "sub", "sbb", "add", "adc", "and", "or", "xor", "test") and len(ops) == 2:
            if mn == "xor" and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                bits = ops[0].size * 8
                _write_op_gpr_or_mem(ins, ops[0], 0, None)
                _set_logic_flags(bits, 0, None)
                rip = next_rip
                continue
            ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok0:
                return _make_trace_res(ok=False, stopped_reason="fault_alu0", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
            ok1, b_c, b_s, sb = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_alu1", events=events, switches=switches, pinned=pinned, fault=(rip, b_c, b_s), init_vals=init_vals, steps=step_i)
            if ops[1].type == X86_OP_IMM and sb < bits:
                b_c = _sext(b_c, sb, bits)
                if b_s is not None:
                    b_s = z3.SignExt(bits - sb, _bv_of(b_c, b_s, sb))
            mask = (1 << bits) - 1
            a_m, b_m = a_c & mask, b_c & mask
            has_sym = enable_sym and (a_s is not None or b_s is not None)
            la = _bv_of(a_m, a_s, bits) if has_sym else None
            rb = _bv_of(b_m, b_s, bits) if has_sym else None
            alu_xp: list[tuple[Any, ...]] = []
            if track_xmm_prov and mn in ("sub", "sbb", "add", "adc", "and", "or", "xor"):
                pa_u = gprs_prov.get(GPR_TABLE[ins.reg_name(ops[0].reg)][0], []) if ops[0].type == X86_OP_REG else []
                pb_u = gprs_prov.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0], []) if ops[1].type == X86_OP_REG else []
                alu_xp = _merge_prov(pa_u, pb_u)
            if swiss_ctrl_probes and mn in ("cmp", "sub", "xor") and a_m != b_m and bits in (8, 16, 32, 64) and len(swiss_key_probes) < 32:
                _w_kp = bits // 8
                _ea0_kp: int | None = None
                _ea1_kp: int | None = None
                if ops[0].type == X86_OP_MEM and ops[0].mem.segment == 0:
                    _er0 = _compute_mem_ea(ins, ops[0].mem)
                    if _er0 is not None and _is_writable_guest_va(int(_er0[0])):
                        _ea0_kp = int(_er0[0])
                elif ops[0].type == X86_OP_REG:
                    _li0 = gpr_load_info.get(GPR_TABLE[ins.reg_name(ops[0].reg)][0])
                    if _li0 is not None and _li0[1] == _w_kp and _is_writable_guest_va(int(_li0[0])):
                        _ea0_kp = int(_li0[0])
                if ops[1].type == X86_OP_MEM and ops[1].mem.segment == 0:
                    _er1 = _compute_mem_ea(ins, ops[1].mem)
                    if _er1 is not None and _is_writable_guest_va(int(_er1[0])):
                        _ea1_kp = int(_er1[0])
                elif ops[1].type == X86_OP_REG:
                    _li1 = gpr_load_info.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0])
                    if _li1 is not None and _li1[1] == _w_kp and _is_writable_guest_va(int(_li1[0])):
                        _ea1_kp = int(_li1[0])
                if _ea0_kp is not None and _ea1_kp is None and _ea0_kp not in written_c:
                    _kk_p = (rip, _ea0_kp, _w_kp, int(b_m))
                    if _kk_p not in seen_sw_key:
                        seen_sw_key.add(_kk_p)
                        swiss_key_probes.append(_kk_p)
                elif _ea1_kp is not None and _ea0_kp is None and _ea1_kp not in written_c:
                    _kk_p = (rip, _ea1_kp, _w_kp, int(a_m))
                    if _kk_p not in seen_sw_key:
                        seen_sw_key.add(_kk_p)
                        swiss_key_probes.append(_kk_p)
            if mn in ("cmp", "sub"):
                rc = (a_m - b_m) & mask
                _set_sub_flags(bits, a_m, b_m, a_s, b_s, rc)
                if mn == "cmp" and track_xmm_prov:
                    pa_c = gprs_prov.get(GPR_TABLE[ins.reg_name(ops[0].reg)][0], []) if ops[0].type == X86_OP_REG else []
                    pb_c = gprs_prov.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0], []) if ops[1].type == X86_OP_REG else []
                    flags_xmm_prov[:] = _merge_prov(pa_c, pb_c)
                if mn == "sub":
                    if ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp" and ops[1].type != X86_OP_IMM:
                        new_rsp = (a_m - b_m) & 0xFFFFFFFFFFFFFFFF
                        if (b_s is not None and b_m > 49152) or (b_s is None and b_m > 262144) or new_rsp < (get_guest_stack_base() + 0x2000):
                            return _make_trace_res(
                                ok=False, stopped_reason="fault_alloca", events=events, switches=switches,
                                pinned=pinned, fault=(rip, b_m, b_s), init_vals=init_vals, steps=step_i,
                            )
                        if b_s is not None:
                            _pin_expr(b_s, b_m)
                        _write_gpr("rsp", rc, None)
                        ok_w, fva, fsa = True, 0, None
                    else:
                        rs = (la - rb) if (la is not None and rb is not None) else None
                        ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                    if not ok_w:
                        return _make_trace_res(ok=False, stopped_reason="fault_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            elif mn == "sbb":
                cin = flags.cf
                rc = (a_m - b_m - cin) & mask
                rs = (la - rb - _bv_of(cin, None, bits)) if (la is not None and rb is not None) else None
                _set_sub_flags(bits, a_m, b_m + cin, a_s, None, rc)
                ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                if not ok_w:
                    return _make_trace_res(ok=False, stopped_reason="fault_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            elif mn in ("add", "adc"):
                cin = flags.cf if mn == "adc" else 0
                rc = (a_m + b_m + cin) & mask
                rs = (la + rb + z3.BitVecVal(cin, bits)) if (la is not None and rb is not None and cin) else ((la + rb) if (la is not None and rb is not None) else None)
                _set_add_flags(bits, a_m, b_m + cin, a_s, (b_s if not cin else None), rc)
                ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                if not ok_w:
                    return _make_trace_res(ok=False, stopped_reason="fault_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            elif mn == "test":
                rc = a_m & b_m
                rs = (la & rb) if (la is not None and rb is not None) else None
                _set_logic_flags(bits, rc, rs)
                if track_xmm_prov:
                    pa_t = gprs_prov.get(GPR_TABLE[ins.reg_name(ops[0].reg)][0], []) if ops[0].type == X86_OP_REG else []
                    pb_t = gprs_prov.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0], []) if ops[1].type == X86_OP_REG else []
                    flags_xmm_prov[:] = _merge_prov(pa_t, pb_t)
            else:
                if mn == "and":
                    rc = a_m & b_m
                    rs = (la & rb) if (la is not None and rb is not None) else None
                elif mn == "or":
                    rc = a_m | b_m
                    rs = (la | rb) if (la is not None and rb is not None) else None
                else:
                    rc = a_m ^ b_m
                    rs = (la ^ rb) if (la is not None and rb is not None) else None
                _set_logic_flags(bits, rc, rs)
                ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                if not ok_w:
                    return _make_trace_res(ok=False, stopped_reason="fault_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            if track_xmm_prov and alu_xp and mn not in ("cmp", "test"):
                if ops[0].type == X86_OP_REG:
                    gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = alu_xp
                flags_xmm_prov[:] = alu_xp
            rip = next_rip
            continue

        if mn in ("inc", "dec", "neg", "not", "lock inc", "lock dec") and len(ops) == 1:
            if mn.startswith("lock "):
                mn = mn[5:]
            un_xp = (
                list(gprs_prov.get(GPR_TABLE[ins.reg_name(ops[0].reg)][0], []))
                if (track_xmm_prov and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE)
                else []
            )
            ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok0:
                return _make_trace_res(ok=False, stopped_reason="fault_u", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            if mn == "not":
                rc = (~a_c) & mask
                rs = (~_bv_of(a_c, a_s, bits)) if (a_s is not None and enable_sym) else None
            elif mn == "neg":
                rc = (-a_c) & mask
                rs = (-_bv_of(a_c, a_s, bits)) if (a_s is not None and enable_sym) else None
                _set_sub_flags(bits, 0, a_c, None, a_s, rc, preserve_cf=True)
                flags.cf = 0 if (a_c & mask) == 0 else 1
                flags.s_cf = (a_s != z3.BitVecVal(0, bits)) if (a_s is not None and enable_sym) else None
            elif mn == "inc":
                _materialize_lazy_flags(need_cf=True)
                old_cf, old_scf = flags.cf, flags.s_cf
                rc = (a_c + 1) & mask
                rs = (_bv_of(a_c, a_s, bits) + z3.BitVecVal(1, bits)) if (a_s is not None and enable_sym) else None
                _set_add_flags(bits, a_c, 1, a_s, None, rc, preserve_cf=True)
                flags.cf, flags.s_cf = old_cf, old_scf
            else:
                _materialize_lazy_flags(need_cf=True)
                old_cf, old_scf = flags.cf, flags.s_cf
                rc = (a_c - 1) & mask
                rs = (_bv_of(a_c, a_s, bits) - z3.BitVecVal(1, bits)) if (a_s is not None and enable_sym) else None
                _set_sub_flags(bits, a_c, 1, a_s, None, rc, preserve_cf=True)
                flags.cf, flags.s_cf = old_cf, old_scf
            ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            if not ok_w:
                return _make_trace_res(ok=False, stopped_reason="fault_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            if track_xmm_prov and un_xp and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = un_xp
                if mn != "not":
                    flags_xmm_prov[:] = un_xp
            rip = next_rip
            continue

        if mn in _SHIFT_OP and len(ops) >= 1:
            ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok0:
                return _make_trace_res(ok=False, stopped_reason="fault_sh", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
            if len(ops) == 1:
                cnt_c, cnt_s, cnt_bits = 1, None, 8
            else:
                ok_c, cnt_c, cnt_s, cnt_bits = _read_op_gpr_or_mem(ins, ops[1], rip)
                if not ok_c:
                    return _make_trace_res(ok=False, stopped_reason="fault_sh", events=events, switches=switches, pinned=pinned, fault=(rip, cnt_c, cnt_s), init_vals=init_vals, steps=step_i)
            smask = 63 if bits == 64 else 31
            sh = cnt_c & smask
            sym_var_sh = bool(enable_sym and cnt_s is not None and mn in ("shl", "sal", "shr", "sar"))
            if cnt_s is not None and not sym_var_sh:
                _pin_expr(cnt_s, cnt_c)
            sh_bv: z3.BitVecRef | None = None
            if sym_var_sh and cnt_s is not None:
                lb_s = _bv_of(cnt_c, cnt_s, cnt_bits)
                lb_r = z3.ZeroExt(bits - cnt_bits, lb_s) if cnt_bits < bits else (z3.Extract(bits - 1, 0, lb_s) if cnt_bits > bits else lb_s)
                sh_bv = lb_r & z3.BitVecVal(smask, bits)
                pinned.append((step_i, (sh_bv == z3.BitVecVal(0, bits)) if sh == 0 else (sh_bv != z3.BitVecVal(0, bits))))
            mask = (1 << bits) - 1
            a_m = a_c & mask
            if sh == 0:
                rip = next_rip
                continue
            la = _bv_of(a_m, a_s, bits) if (enable_sym and (a_s is not None or sh_bv is not None)) else None
            if mn in ("shl", "sal"):
                rc = (a_m << sh) & mask
                rs = ((la << sh_bv) if sh_bv is not None else (la << sh)) if la is not None else None
                last_bit = (a_m >> (bits - sh)) & 1 if sh <= bits else 0
                _set_logic_flags(bits, rc, rs, set_cf=False)
                flags.cf = last_bit
                if rs is not None and sh_bv is None:
                    flags.s_cf = (z3.Extract(bits - sh, bits - sh, la) == 1) if sh <= bits else z3.BoolVal(False)
            elif mn == "shr":
                rc = a_m >> sh
                rs = (z3.LShR(la, sh_bv) if sh_bv is not None else z3.LShR(la, sh)) if la is not None else None
                last_bit = (a_m >> (sh - 1)) & 1 if sh <= bits else 0
                _set_logic_flags(bits, rc, rs, set_cf=False)
                flags.cf = last_bit
                if rs is not None and sh_bv is None:
                    flags.s_cf = (z3.Extract(sh - 1, sh - 1, la) == 1) if sh <= bits else z3.BoolVal(False)
            elif mn == "sar":
                sv_s = a_m - (1 << bits) if (a_m & (1 << (bits - 1))) else a_m
                rc = (sv_s >> sh) & mask
                rs = ((la >> sh_bv) if sh_bv is not None else (la >> sh)) if la is not None else None
                _set_logic_flags(bits, rc, rs, set_cf=False)
                flags.cf = (a_m >> (sh - 1)) & 1 if sh <= bits else ((a_m >> (bits - 1)) & 1)
                flags.s_cf = (z3.Extract(sh - 1, sh - 1, la) == 1) if (rs is not None and sh <= bits and sh_bv is None) else None
            elif mn == "rol":
                rsh = sh & (bits - 1)
                rc = ((a_m << rsh) | (a_m >> (bits - rsh))) & mask if rsh else a_m
                rs = z3.RotateLeft(la, rsh) if (la is not None and rsh) else la
                if rsh:
                    _materialize_lazy_flags(need_zf=True, need_sf=True, need_pf=has_parity_jcc)
                    flags.cmp_kind = ""
                    flags.cmp_lhs = flags.cmp_rhs = None
                    flags.s_cf = flags.s_of = None
                    flags.lazy_sym = None
            else:
                rsh = sh & (bits - 1)
                rc = ((a_m >> rsh) | (a_m << (bits - rsh))) & mask if rsh else a_m
                rs = z3.RotateRight(la, rsh) if (la is not None and rsh) else la
                if rsh:
                    _materialize_lazy_flags(need_zf=True, need_sf=True, need_pf=has_parity_jcc)
                    flags.cmp_kind = ""
                    flags.cmp_lhs = flags.cmp_rhs = None
                    flags.s_cf = flags.s_of = None
                    flags.lazy_sym = None
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            rip = next_rip
            continue

        if mn == "lock cmpxchg" and len(ops) == 2:
            ok0, dst_c, dst_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            ok1, src_c, src_s, _ = _read_op_gpr_or_mem(ins, ops[1], rip)
            acc_rn = {1: "al", 2: "ax", 4: "eax", 8: "rax"}[bits // 8]
            acc_c, acc_s, _ = _read_gpr(acc_rn)
            if not ok0 or not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_cmpxchg", events=events, switches=switches, pinned=pinned, fault=(rip, dst_c, dst_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            eq = (acc_c & mask) == (dst_c & mask)
            _set_sub_flags(bits, acc_c, dst_c, acc_s, dst_s, (acc_c - dst_c) & mask)
            if eq:
                _write_op_gpr_or_mem(ins, ops[0], src_c, src_s)
            else:
                _write_gpr(acc_rn, dst_c, dst_s)
            rip = next_rip
            continue

        if mn in ("lock cmpxchg16b", "cmpxchg16b") and len(ops) == 1 and ops[0].type == X86_OP_MEM:
            ea_res = _compute_mem_ea(ins, ops[0].mem)
            if ea_res is None:
                return _make_trace_res(ok=False, stopped_reason="fault_cmpxchg16b", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
            ea, s_ea = ea_res
            ok_r, mem_c, mem_s = _read_mem(ea, 16, s_ea, rip)
            if not ok_r:
                return _make_trace_res(ok=False, stopped_reason="fault_cmpxchg16b", events=events, switches=switches, pinned=pinned, fault=(rip, mem_c, s_ea), init_vals=init_vals, steps=step_i)
            lo_c = mem_c & 0xFFFFFFFFFFFFFFFF
            hi_c = (mem_c >> 64) & 0xFFFFFFFFFFFFFFFF
            rax_c, rax_s, _ = _read_gpr("rax")
            rdx_c, rdx_s, _ = _read_gpr("rdx")
            rbx_c, rbx_s, _ = _read_gpr("rbx")
            rcx_c, rcx_s, _ = _read_gpr("rcx")
            eq_16 = (lo_c == rax_c and hi_c == rdx_c)
            if enable_sym and flags.lazy_sym is not None:
                _materialize_lazy_flags(need_cf=True, need_sf=True, need_of=True, need_pf=has_parity_jcc)
            flags.cmp_kind = ""
            flags.cmp_lhs = flags.cmp_rhs = None
            flags.lazy_sym = None
            flags.zf = 1 if eq_16 else 0
            if enable_sym and (mem_s is not None or rax_s is not None or rdx_s is not None):
                m_bv = _bv_of(mem_c, mem_s, 128)
                flags.s_zf = z3.And(
                    z3.Extract(63, 0, m_bv) == _bv_of(rax_c, rax_s, 64),
                    z3.Extract(127, 64, m_bv) == _bv_of(rdx_c, rdx_s, 64),
                )
            else:
                flags.s_zf = None
            if eq_16:
                des_c = ((rcx_c & 0xFFFFFFFFFFFFFFFF) << 64) | (rbx_c & 0xFFFFFFFFFFFFFFFF)
                des_s = None
                if enable_sym and (rbx_s is not None or rcx_s is not None):
                    des_s = z3.Concat(_bv_of(rcx_c, rcx_s, 64), _bv_of(rbx_c, rbx_s, 64))
                if not _write_mem(ea, 16, des_c, des_s, s_ea):
                    return _make_trace_res(ok=False, stopped_reason="fault_cmpxchg16b", events=events, switches=switches, pinned=pinned, fault=(rip, ea, s_ea), init_vals=init_vals, steps=step_i)
            else:
                lo_s = z3.Extract(63, 0, mem_s) if (enable_sym and mem_s is not None) else None
                hi_s = z3.Extract(127, 64, mem_s) if (enable_sym and mem_s is not None) else None
                _write_gpr("rax", lo_c, lo_s)
                _write_gpr("rdx", hi_c, hi_s)
            rip = next_rip
            continue

        if mn == "lock xadd" and len(ops) == 2:
            ok0, dst_c, dst_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            ok1, src_c, src_s, _ = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok0 or not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_xadd", events=events, switches=switches, pinned=pinned, fault=(rip, dst_c, dst_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            rc = (dst_c + src_c) & mask
            la = _bv_of(dst_c, dst_s, bits) if (enable_sym and (dst_s is not None or src_s is not None)) else None
            rb = _bv_of(src_c, src_s, bits) if (enable_sym and (dst_s is not None or src_s is not None)) else None
            rs = (la + rb) if (la is not None and rb is not None) else None
            _set_add_flags(bits, dst_c, src_c, dst_s, src_s, rc)
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            _write_op_gpr_or_mem(ins, ops[1], dst_c, dst_s)
            rip = next_rip
            continue

        if mn in ("lock add", "lock sub", "lock or", "lock and", "lock xor") and len(ops) == 2:
            mn = mn[5:]
            ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok0:
                return _make_trace_res(ok=False, stopped_reason="fault_lock_alu", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
            ok1, b_c, b_s, sb = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_lock_alu", events=events, switches=switches, pinned=pinned, fault=(rip, b_c, b_s), init_vals=init_vals, steps=step_i)
            if ops[1].type == X86_OP_IMM and sb < bits:
                b_c = _sext(b_c, sb, bits)
            mask = (1 << bits) - 1
            a_m, b_m = a_c & mask, b_c & mask
            has_sym = enable_sym and (a_s is not None or b_s is not None)
            la = _bv_of(a_m, a_s, bits) if has_sym else None
            rb = _bv_of(b_m, b_s, bits) if has_sym else None
            if mn == "add":
                rc = (a_m + b_m) & mask
                rs = (la + rb) if (la is not None and rb is not None) else None
                _set_add_flags(bits, a_m, b_m, a_s, b_s, rc)
            elif mn == "sub":
                rc = (a_m - b_m) & mask
                rs = (la - rb) if (la is not None and rb is not None) else None
                _set_sub_flags(bits, a_m, b_m, a_s, b_s, rc)
            elif mn == "and":
                rc = a_m & b_m
                rs = (la & rb) if (la is not None and rb is not None) else None
                _set_logic_flags(bits, rc, rs)
            elif mn == "or":
                rc = a_m | b_m
                rs = (la | rb) if (la is not None and rb is not None) else None
                _set_logic_flags(bits, rc, rs)
            else:
                rc = a_m ^ b_m
                rs = (la ^ rb) if (la is not None and rb is not None) else None
                _set_logic_flags(bits, rc, rs)
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            rip = next_rip
            continue

        if mn == "imul":
            if len(ops) == 1:
                ok0, b_c, b_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
                if ok0:
                    acc_c, _, _ = _read_gpr("rax" if bits == 64 else ("eax" if bits == 32 else ("ax" if bits == 16 else "al")))
                    sa = _sext(acc_c, bits, bits)
                    if sa & (1 << (bits - 1)):
                        sa -= (1 << bits)
                    sb = _sext(b_c, bits, bits)
                    if sb & (1 << (bits - 1)):
                        sb -= (1 << bits)
                    full = sa * sb
                    mask = (1 << bits) - 1
                    lo_c, hi_c = full & mask, (full >> bits) & mask
                    if bits == 8:
                        _write_gpr("ax", full & 0xFFFF, None)
                    elif bits == 16:
                        _write_gpr("ax", lo_c, None)
                        _write_gpr("dx", hi_c, None)
                    elif bits == 32:
                        _write_gpr("eax", lo_c, None)
                        _write_gpr("edx", hi_c, None)
                    else:
                        _write_gpr("rax", lo_c, None)
                        _write_gpr("rdx", hi_c, None)
                    flags.cf = flags.of = 0 if (-(1 << (bits - 1)) <= full < (1 << (bits - 1))) else 1
                    _clear_sym_flags()
                    rip = next_rip
                    continue
            elif len(ops) in (2, 3):
                if len(ops) == 2:
                    ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
                    ok1, b_c, b_s, s2 = _read_op_gpr_or_mem(ins, ops[1], rip)
                else:
                    ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[1], rip)
                    ok1, b_c, b_s, s2 = _read_op_gpr_or_mem(ins, ops[2], rip)
                if not ok0:
                    return _make_trace_res(ok=False, stopped_reason="fault_imul", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
                if not ok1:
                    return _make_trace_res(ok=False, stopped_reason="fault_imul", events=events, switches=switches, pinned=pinned, fault=(rip, b_c, b_s), init_vals=init_vals, steps=step_i)
                if len(ops) == 3 and ops[2].type == X86_OP_IMM and s2 < bits:
                    b_c = _sext(b_c, s2, bits)
                    if b_s is not None:
                        b_s = z3.SignExt(bits - s2, _bv_of(b_c, b_s, s2))
                sa = a_c - (1 << bits) if (a_c & (1 << (bits - 1))) else a_c
                sb = b_c - (1 << bits) if (b_c & (1 << (bits - 1))) else b_c
                full = sa * sb
                mask = (1 << bits) - 1
                rc = full & mask
                ov_c = 0 if (-(1 << (bits - 1)) <= full < (1 << (bits - 1))) else 1
                flags.cf = flags.of = ov_c
                _clear_sym_flags()
                if enable_sym and (a_s is not None or b_s is not None):
                    la = z3.SignExt(bits, _bv_of(a_c, a_s, bits))
                    rb = z3.SignExt(bits, _bv_of(b_c, b_s, bits))
                    full_s = la * rb
                    rs = z3.Extract(bits - 1, 0, full_s)
                    ov_s = z3.SignExt(bits, rs) != full_s
                    flags.s_cf = flags.s_of = ov_s
                else:
                    rs = None
                _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                rip = next_rip
                continue

        if mn == "mul" and len(ops) == 1:
            ok0, b_c, _, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if ok0:
                acc_c, _, _ = _read_gpr("rax" if bits == 64 else ("eax" if bits == 32 else ("ax" if bits == 16 else "al")))
                full = (acc_c & ((1 << bits) - 1)) * (b_c & ((1 << bits) - 1))
                mask = (1 << bits) - 1
                lo_c, hi_c = full & mask, (full >> bits) & mask
                if bits == 8:
                    _write_gpr("ax", full & 0xFFFF, None)
                elif bits == 16:
                    _write_gpr("ax", lo_c, None)
                    _write_gpr("dx", hi_c, None)
                elif bits == 32:
                    _write_gpr("eax", lo_c, None)
                    _write_gpr("edx", hi_c, None)
                else:
                    _write_gpr("rax", lo_c, None)
                    _write_gpr("rdx", hi_c, None)
                flags.cf = flags.of = 1 if hi_c != 0 else 0
                _clear_sym_flags()
                rip = next_rip
                continue

        if mn == "mulx" and len(ops) == 3:
            bits = ops[0].size * 8
            dx_rn = "rdx" if bits == 64 else "edx"
            dx_c, dx_s, _ = _read_gpr(dx_rn)
            ok2, s_c, s_s, _ = _read_op_gpr_or_mem(ins, ops[2], rip)
            if not ok2:
                return _make_trace_res(ok=False, stopped_reason="fault_mulx", events=events, switches=switches, pinned=pinned, fault=(rip, s_c, s_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            full = (dx_c & mask) * (s_c & mask)
            lo_c, hi_c = full & mask, (full >> bits) & mask
            if enable_sym and (dx_s is not None or s_s is not None):
                la = z3.ZeroExt(bits, _bv_of(dx_c, dx_s, bits))
                rb = z3.ZeroExt(bits, _bv_of(s_c, s_s, bits))
                full_s = la * rb
                lo_s = z3.Extract(bits - 1, 0, full_s)
                hi_s = z3.Extract(2 * bits - 1, bits, full_s)
            else:
                lo_s = hi_s = None
            _write_op_gpr_or_mem(ins, ops[1], lo_c, lo_s)
            _write_op_gpr_or_mem(ins, ops[0], hi_c, hi_s)
            rip = next_rip
            continue

        if mn in ("div", "idiv") and len(ops) == 1:
            ok0, d_c, d_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok0:
                return _make_trace_res(ok=False, stopped_reason="fault_div", events=events, switches=switches, pinned=pinned, fault=(rip, d_c, d_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            dm = d_c & mask
            if dm == 0:
                return _make_trace_res(
                    ok=False, stopped_reason="div_zero", events=events, switches=switches,
                    pinned=pinned, fault=(rip, 0, d_s), init_vals=init_vals, steps=step_i,
                )
            if d_s is not None:
                _pin_expr(d_s, d_c)
            ax_rn = "rax" if bits == 64 else ("eax" if bits == 32 else ("ax" if bits == 16 else "al"))
            dx_rn = "rdx" if bits == 64 else ("edx" if bits == 32 else ("dx" if bits == 16 else "ah"))
            lo_c, lo_s, _ = _read_gpr(ax_rn)
            hi_c, hi_s, _ = _read_gpr(dx_rn)
            if bits == 8:
                ax_c, _, _ = _read_gpr("ax")
                dividend = ax_c & 0xFFFF
            else:
                dividend = ((hi_c & mask) << bits) | (lo_c & mask)
            if mn == "div":
                qc = (dividend // dm) & mask
                rc = (dividend % dm) & mask
                if bits in (16, 32, 64) and lo_s is not None and hi_c == 0 and enable_sym:
                    if hi_s is not None:
                        _pin_expr(hi_s, 0)
                    bv_lo = _bv_of(lo_c, lo_s, bits)
                    bv_d = _bv_of(dm, None, bits)
                    qs = z3.UDiv(bv_lo, bv_d)
                    rs = z3.URem(bv_lo, bv_d)
                else:
                    qs = rs = None
            else:
                wb = 2 * bits if bits > 8 else 16
                s_div = dividend - (1 << wb) if (dividend & (1 << (wb - 1))) else dividend
                s_d = dm - (1 << bits) if (dm & (1 << (bits - 1))) else dm
                q_sgn = int(s_div / s_d)
                r_sgn = s_div - q_sgn * s_d
                qc, rc = q_sgn & mask, r_sgn & mask
                exp_hi = mask if (lo_c & (1 << (bits - 1))) else 0
                if bits in (16, 32, 64) and lo_s is not None and hi_c == exp_hi and s_d != 0 and s_d != -1 and enable_sym:
                    bv_lo = _bv_of(lo_c, lo_s, bits)
                    bv_d = _bv_of(dm, None, bits)
                    if hi_s is not None:
                        sign_hi = z3.If(z3.Extract(bits - 1, bits - 1, bv_lo) == 1, z3.BitVecVal(mask, bits), z3.BitVecVal(0, bits))
                        pinned.append((step_i, _bv_of(hi_c, hi_s, bits) == sign_hi))
                    qs = bv_lo / bv_d
                    rs = z3.SRem(bv_lo, bv_d)
                else:
                    qs = rs = None
            if bits == 8:
                _write_gpr("ax", ((rc & 0xFF) << 8) | (qc & 0xFF), None)
            else:
                _write_gpr(ax_rn, qc, qs)
                _write_gpr(dx_rn, rc, rs)
            _clear_sym_flags()
            rip = next_rip
            continue

        if mn in ("shlx", "shrx", "sarx", "rorx", "andn", "bzhi") and len(ops) == 3:
            ok1, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason=f"fault_{mn}", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
            ok2, b_c, b_s, b_bits = _read_op_gpr_or_mem(ins, ops[2], rip)
            if not ok2:
                return _make_trace_res(ok=False, stopped_reason=f"fault_{mn}", events=events, switches=switches, pinned=pinned, fault=(rip, b_c, b_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            a_m = a_c & mask
            if mn == "andn":
                rc = (~a_m) & (b_c & mask)
                rs = ((~_bv_of(a_m, a_s, bits)) & _bv_of(b_c & mask, b_s, bits)) if (enable_sym and (a_s is not None or b_s is not None)) else None
                _set_logic_flags(bits, rc, rs)
            elif mn == "bzhi":
                idx_n = b_c & 0xFF
                rc = a_m & (((1 << idx_n) - 1) if idx_n < bits else mask)
                rs = None
                _clear_sym_flags()
                flags.cf = 1 if idx_n >= bits else 0
                flags.zf = 1 if rc == 0 else 0
                flags.sf = (rc >> (bits - 1)) & 1
                flags.of = 0
                flags.pf = 1 if (_POPCNT_LUT[rc & 0xFF] & 1) == 0 else 0
                if enable_sym and (a_s is not None or b_s is not None):
                    la = _bv_of(a_m, a_s, bits)
                    lb8 = z3.Extract(7, 0, _bv_of(b_c, b_s, b_bits))
                    lb_ext = z3.ZeroExt(bits - 8, lb8)
                    m_sym = z3.If(
                        z3.UGE(lb_ext, z3.BitVecVal(bits, bits)),
                        z3.BitVecVal(mask, bits),
                        (z3.BitVecVal(1, bits) << lb_ext) - z3.BitVecVal(1, bits),
                    )
                    rs = la & m_sym
                    flags.lazy_sym = None
                    flags.cmp_kind = ""
                    flags.cmp_lhs = flags.cmp_rhs = None
                    flags.s_cf = z3.UGE(lb_ext, z3.BitVecVal(bits, bits))
                    flags.s_zf = (rs == z3.BitVecVal(0, bits))
                    flags.s_sf = (_bv_msb(rs) == z3.BitVecVal(1, 1))
                    flags.s_of = z3.BoolVal(False)
                    flags.s_pf = _bv_parity8(z3.Extract(7, 0, rs)) if has_parity_jcc else None
            else:
                sh = b_c & (63 if bits == 64 else 31)
                if mn == "rorx":
                    if b_s is not None:
                        _pin_expr(b_s, b_c)
                    la = _bv_of(a_m, a_s, bits) if (a_s is not None and enable_sym) else None
                    rsh = sh & (bits - 1)
                    rc = ((a_m >> rsh) | (a_m << (bits - rsh))) & mask if rsh else a_m
                    rs = z3.RotateRight(la, rsh) if (la is not None and rsh) else la
                else:
                    has_s_sh = enable_sym and (a_s is not None or b_s is not None)
                    la = _bv_of(a_m, a_s, bits) if has_s_sh else None
                    sh_bv = None
                    if has_s_sh and b_s is not None:
                        lb_s = _bv_of(b_c, b_s, b_bits)
                        lb_r = z3.ZeroExt(bits - b_bits, lb_s) if b_bits < bits else (z3.Extract(bits - 1, 0, lb_s) if b_bits > bits else lb_s)
                        sh_bv = lb_r & z3.BitVecVal(63 if bits == 64 else 31, bits)
                    if mn == "shlx":
                        rc = (a_m << sh) & mask
                        rs = ((la << sh_bv) if sh_bv is not None else (la << sh)) if la is not None else None
                    elif mn == "shrx":
                        rc = a_m >> sh
                        rs = (z3.LShR(la, sh_bv) if sh_bv is not None else z3.LShR(la, sh)) if la is not None else None
                    else:
                        sa = a_m - (1 << bits) if (a_m & (1 << (bits - 1))) else a_m
                        rc = (sa >> sh) & mask
                        rs = ((la >> sh_bv) if sh_bv is not None else (la >> sh)) if la is not None else None
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            rip = next_rip
            continue

        if mn == "bswap" and len(ops) == 1:
            cv, sv, bits = _read_gpr(ins.reg_name(ops[0].reg))
            nb = bits // 8
            rc = int.from_bytes((cv & ((1 << bits) - 1)).to_bytes(nb, "little")[::-1], "little")
            rs = z3.Concat(*[z3.Extract(i * 8 + 7, i * 8, sv) for i in range(nb)]) if (sv is not None and enable_sym) else None
            _write_gpr(ins.reg_name(ops[0].reg), rc, rs)
            rip = next_rip
            continue

        if mn in ("bt", "bts", "btr", "btc", "lock bts", "lock btr", "lock btc") and len(ops) == 2:
            base_mn = mn.replace("lock ", "")
            ok0, a_c, a_s, bits = _read_op_gpr_or_mem(ins, ops[0], rip)
            if not ok0:
                return _make_trace_res(ok=False, stopped_reason="fault_bt", events=events, switches=switches, pinned=pinned, fault=(rip, a_c, a_s), init_vals=init_vals, steps=step_i)
            ok1, b_c, b_s, b_bits = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_bt", events=events, switches=switches, pinned=pinned, fault=(rip, b_c, b_s), init_vals=init_vals, steps=step_i)
            bit_i = b_c & (bits - 1)
            flags.cf = (a_c >> bit_i) & 1
            _clear_sym_flags()
            if enable_sym and (a_s is not None or b_s is not None):
                la = _bv_of(a_c, a_s, bits)
                if b_s is not None:
                    lb = _bv_of(b_c, b_s, b_bits)
                    lb_r = z3.ZeroExt(bits - b_bits, lb) if b_bits < bits else (z3.Extract(bits - 1, 0, lb) if b_bits > bits else lb)
                    sh_s = lb_r & z3.BitVecVal(bits - 1, bits)
                    flags.s_cf = z3.Extract(0, 0, z3.LShR(la, sh_s)) == z3.BitVecVal(1, 1)
                    bm = z3.BitVecVal(1, bits) << sh_s
                else:
                    flags.s_cf = z3.Extract(bit_i, bit_i, la) == z3.BitVecVal(1, 1)
                    bm = z3.BitVecVal(1 << bit_i, bits)
                if base_mn != "bt":
                    if base_mn == "bts":
                        _write_op_gpr_or_mem(ins, ops[0], a_c | (1 << bit_i), la | bm)
                    elif base_mn == "btr":
                        _write_op_gpr_or_mem(ins, ops[0], a_c & ~(1 << bit_i), la & ~bm)
                    elif base_mn == "btc":
                        _write_op_gpr_or_mem(ins, ops[0], a_c ^ (1 << bit_i), la ^ bm)
            elif base_mn != "bt":
                nc = (a_c | (1 << bit_i)) if base_mn == "bts" else ((a_c & ~(1 << bit_i)) if base_mn == "btr" else (a_c ^ (1 << bit_i)))
                _write_op_gpr_or_mem(ins, ops[0], nc, None)
            rip = next_rip
            continue

        if mn in ("tzcnt", "bsf", "lzcnt", "bsr", "blsr", "blsi", "blsmsk", "popcnt") and len(ops) == 2:
            ok1, v_c, v_s, bits = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_bmi", events=events, switches=switches, pinned=pinned, fault=(rip, v_c, v_s), init_vals=init_vals, steps=step_i)
            mask = (1 << bits) - 1
            v_m = v_c & mask
            if mn == "blsr":
                rc = (v_m & (v_m - 1)) & mask
                rs = (_bv_of(v_m, v_s, bits) & (_bv_of(v_m, v_s, bits) - 1)) if (v_s is not None and enable_sym) else None
                _set_logic_flags(bits, rc, rs, set_cf=False)
                flags.cf = 1 if v_m == 0 else 0
                if v_s is not None and enable_sym:
                    flags.s_cf = _bv_of(v_m, v_s, bits) == 0
                _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                rip = next_rip
                continue
            elif mn == "blsi":
                rc = (v_m & (-v_m)) & mask
                rs = (_bv_of(v_m, v_s, bits) & (-_bv_of(v_m, v_s, bits))) if (v_s is not None and enable_sym) else None
                _set_logic_flags(bits, rc, rs, set_cf=False)
                flags.cf = 1 if v_m != 0 else 0
                flags.s_cf = (_bv_of(v_m, v_s, bits) != 0) if (v_s is not None and enable_sym) else None
                _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                rip = next_rip
                continue
            elif mn == "blsmsk":
                rc = (v_m ^ (v_m - 1)) & mask
                rs = (_bv_of(v_m, v_s, bits) ^ (_bv_of(v_m, v_s, bits) - 1)) if (v_s is not None and enable_sym) else None
                _set_logic_flags(bits, rc, rs, set_cf=False)
                flags.cf = 1 if v_m == 0 else 0
                flags.s_cf = (_bv_of(v_m, v_s, bits) == 0) if (v_s is not None and enable_sym) else None
                _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                rip = next_rip
                continue
            elif mn in ("tzcnt", "bsf"):
                rc = ((v_m & -v_m).bit_length() - 1) if v_m else bits
                rs = None
                if v_s is not None and enable_sym:
                    lb = _bv_of(v_m, v_s, bits)
                    max_b = min(bits, 32)
                    rs = z3.BitVecVal(bits, bits)
                    for bit_k in range(max_b - 1, -1, -1):
                        rs = z3.If(z3.Extract(bit_k, bit_k, lb) == z3.BitVecVal(1, 1), z3.BitVecVal(bit_k, bits), rs)
                _write_op_gpr_or_mem(ins, ops[0], rc, rs)
                _clear_sym_flags()
                flags.cf = 1 if (mn == "tzcnt" and v_m == 0) else 0
                flags.zf = 1 if (v_m == 0 or (mn == "tzcnt" and rc == 0)) else 0
                if v_s is not None and enable_sym:
                    if mn == "bsf":
                        flags.s_zf = _bv_of(v_m, v_s, bits) == 0
                    else:
                        flags.s_cf = _bv_of(v_m, v_s, bits) == 0
                rip = next_rip
                continue
            elif mn in ("lzcnt", "bsr"):
                _clear_sym_flags()
                if mn == "lzcnt":
                    rc = (bits - v_m.bit_length()) if v_m else bits
                    flags.cf = 1 if v_m == 0 else 0
                    flags.zf = 1 if rc == 0 else 0
                    if v_s is not None and enable_sym:
                        flags.s_cf = _bv_of(v_m, v_s, bits) == 0
                else:
                    rc = (v_m.bit_length() - 1) if v_m else 0
                    flags.zf = 1 if v_m == 0 else 0
                    if v_s is not None and enable_sym:
                        flags.s_zf = _bv_of(v_m, v_s, bits) == 0
                _write_op_gpr_or_mem(ins, ops[0], rc, None)
                rip = next_rip
                continue
            elif mn == "popcnt":
                rc = bin(v_m).count("1")
                _clear_sym_flags()
                flags.zf = 1 if v_m == 0 else 0
                flags.cf = flags.of = flags.sf = flags.pf = 0
                if v_s is not None and enable_sym:
                    flags.s_zf = _bv_of(v_m, v_s, bits) == 0
                _write_op_gpr_or_mem(ins, ops[0], rc, None)
                rip = next_rip
                continue

        if mn == "bextr" and len(ops) == 3:
            ok1, src_c, src_s, bits = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_bmi", events=events, switches=switches, pinned=pinned, fault=(rip, src_c, src_s), init_vals=init_vals, steps=step_i)
            ok2, ctrl_c, ctrl_s, _ = _read_op_gpr_or_mem(ins, ops[2], rip)
            if not ok2:
                return _make_trace_res(ok=False, stopped_reason="fault_bmi", events=events, switches=switches, pinned=pinned, fault=(rip, ctrl_c, ctrl_s), init_vals=init_vals, steps=step_i)
            _pin_expr(ctrl_s, ctrl_c)
            start = ctrl_c & 0xFF
            length = (ctrl_c >> 8) & 0xFF
            nlen = min(length, bits)
            mask = (1 << bits) - 1
            if start >= bits or nlen == 0:
                rc = 0
                rs = z3.BitVecVal(0, bits) if (src_s is not None and enable_sym) else None
            else:
                lmask = (1 << nlen) - 1
                rc = ((src_c & mask) >> start) & lmask
                if src_s is not None and enable_sym:
                    la = _bv_of(src_c & mask, src_s, bits)
                    rs = z3.LShR(la, z3.BitVecVal(start, bits)) & z3.BitVecVal(lmask, bits)
                else:
                    rs = None
            _set_logic_flags(bits, rc, rs)
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            rip = next_rip
            continue

        if mn == "xchg" and len(ops) == 2:
            ok0, a_c, a_s, _ = _read_op_gpr_or_mem(ins, ops[0], rip)
            ok1, b_c, b_s, _ = _read_op_gpr_or_mem(ins, ops[1], rip)
            if ok0 and ok1:
                _write_op_gpr_or_mem(ins, ops[0], b_c, b_s)
                _write_op_gpr_or_mem(ins, ops[1], a_c, a_s)
                rip = next_rip
                continue

        if mn == "movbe" and len(ops) == 2:
            ok1, sv_c, sv_s, bits = _read_op_gpr_or_mem(ins, ops[1], rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_movbe_r", events=events, switches=switches, pinned=pinned, fault=(rip, sv_c, sv_s), init_vals=init_vals, steps=step_i)
            nb = max(1, bits // 8)
            mask = (1 << bits) - 1
            rc = int.from_bytes((sv_c & mask).to_bytes(nb, "little")[::-1], "little")
            rs = None
            if sv_s is not None and enable_sym:
                bv_v = _bv_of(sv_c & mask, sv_s, bits)
                parts = [z3.Extract(k * 8 + 7, k * 8, bv_v) for k in range(nb)]
                rs = parts[0] if len(parts) == 1 else z3.Concat(*parts)
            ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            if not ok_w:
                return _make_trace_res(ok=False, stopped_reason="fault_movbe_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            rip = next_rip
            continue

        if mn in ("vmovmskps", "movmskps", "vmovmskpd", "movmskpd") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
            lw = 64 if mn.endswith("pd") else 32
            nlanes = (max(16, ops[1].size) * 8) // lw
            cv, sv = _read_xmm_reg(ins, ops[1].reg)
            rc = 0
            for lane in range(nlanes):
                if (cv >> (lane * lw + lw - 1)) & 1:
                    rc |= 1 << lane
            bits = ops[0].size * 8
            rs = None
            if sv is not None and enable_sym:
                need_b = nlanes * lw
                sv_vec = _bv_of(cv, sv, need_b)
                sbits = [z3.Extract(lane * lw + lw - 1, lane * lw + lw - 1, sv_vec) for lane in range(nlanes - 1, -1, -1)]
                packed_s = sbits[0] if len(sbits) == 1 else z3.Concat(*sbits)
                rs = z3.ZeroExt(bits - nlanes, packed_s) if bits > nlanes else packed_s
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            if track_xmm_prov:
                _sxi = XMM_TABLE[ins.reg_name(ops[1].reg)] if ins.reg_name(ops[1].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[1].reg)]
                if xmms_prov[_sxi]:
                    gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = list(xmms_prov[_sxi])
            rip = next_rip
            continue

        if mn in ("vextractps", "extractps", "vpextrb", "pextrb", "vpextrw", "pextrw", "vpextrd", "pextrd", "vpextrq", "pextrq") and len(ops) == 3 and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_IMM:
            lw_bytes = 1 if mn.endswith("b") else (2 if mn.endswith("w") else (8 if mn.endswith("q") else 4))
            nlanes = 16 // lw_bytes
            lane = (int(ops[2].imm) & 0xFF) % nlanes
            lw_bits = lw_bytes * 8
            cv, sv = _read_xmm_reg(ins, ops[1].reg)
            rc = (cv >> (lane * lw_bits)) & ((1 << lw_bits) - 1)
            rs = z3.Extract(lane * lw_bits + lw_bits - 1, lane * lw_bits, _bv_of(cv, sv, 128)) if (sv is not None and enable_sym) else None
            ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            if not ok_w:
                return _make_trace_res(ok=False, stopped_reason="fault_pextr", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
            if track_xmm_prov and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                _sxi_px = XMM_TABLE[ins.reg_name(ops[1].reg)] if ins.reg_name(ops[1].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[1].reg)]
                if xmms_prov[_sxi_px]:
                    gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = list(xmms_prov[_sxi_px])
            rip = next_rip
            continue

        if mn in ("vmovlps", "movlps", "vmovhps", "movhps", "vmovlpd", "movlpd", "vmovhpd", "movhpd") and len(ops) in (2, 3):
            is_hi = "hp" in mn
            if len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG:
                ea_res = _compute_mem_ea(ins, ops[0].mem)
                cv, sv = _read_xmm_reg(ins, ops[1].reg)
                val_c = ((cv >> 64) if is_hi else cv) & 0xFFFFFFFFFFFFFFFF
                val_s = (
                    z3.Extract(127, 64, _bv_of(cv, sv, 128)) if is_hi else z3.Extract(63, 0, _bv_of(cv, sv, 128))
                ) if (sv is not None and enable_sym) else None
                if ea_res is None or not _write_mem(ea_res[0], 8, val_c, val_s, ea_res[1]):
                    return _make_trace_res(
                        ok=False, stopped_reason="fault_vmovlps_w", events=events, switches=switches, pinned=pinned,
                        fault=(rip, ea_res[0], ea_res[1]) if ea_res else None, init_vals=init_vals, steps=step_i,
                    )
                rip = next_rip
                continue
            elif ops[0].type == X86_OP_REG and ops[-1].type == X86_OP_MEM:
                ea_res = _compute_mem_ea(ins, ops[-1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_vmovlps_r", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, mc, ms = _read_mem(ea_res[0], 8, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_vmovlps_r", events=events, switches=switches, pinned=pinned, fault=(rip, mc, ea_res[1]), init_vals=init_vals, steps=step_i)
                base_cv, base_sv = _read_xmm_reg(ins, ops[1].reg if len(ops) == 3 else ops[0].reg)
                if is_hi:
                    new_c = (base_cv & 0xFFFFFFFFFFFFFFFF) | ((mc & 0xFFFFFFFFFFFFFFFF) << 64)
                    new_s = (
                        z3.Concat(_bv_of(mc, ms, 64), z3.Extract(63, 0, _bv_of(base_cv, base_sv, 128)))
                        if (enable_sym and (ms is not None or base_sv is not None))
                        else None
                    )
                else:
                    new_c = (base_cv & 0xFFFFFFFFFFFFFFFF0000000000000000) | (mc & 0xFFFFFFFFFFFFFFFF)
                    new_s = (
                        z3.Concat(z3.Extract(127, 64, _bv_of(base_cv, base_sv, 128)), _bv_of(mc, ms, 64))
                        if (enable_sym and (ms is not None or base_sv is not None))
                        else None
                    )
                _write_xmm_reg(ins, ops[0].reg, new_c, new_s, preserve_hi128=(not mn.startswith("v")))
                if track_xmm_prov:
                    rn_dl = ins.reg_name(ops[0].reg)
                    d_lp = XMM_TABLE[rn_dl] if rn_dl in XMM_TABLE else YMM_TABLE[rn_dl]
                    op_blp = ops[1] if len(ops) == 3 else ops[0]
                    xmms_prov[d_lp] = _merge_prov(_prov_of_op(ins, op_blp, 16, 4), _prov_from_mem(ea_res[0], 8, 4))
                rip = next_rip
                continue

        if mn in ("vcvttss2si", "cvttss2si", "vcvtss2si", "cvtss2si", "vcvttsd2si", "cvttsd2si", "vcvtsd2si", "cvtsd2si") and len(ops) == 2 and ops[0].type == X86_OP_REG:
            is_sd = "sd2si" in mn
            is_trunc = "cvtt" in mn
            ub = 8 if is_sd else 4
            src_xp: list[tuple[Any, ...]] = []
            if ops[1].type == X86_OP_REG:
                fv_c, _ = _read_xmm_reg(ins, ops[1].reg)
                if track_xmm_prov:
                    rnx = ins.reg_name(ops[1].reg)
                    xi_c = XMM_TABLE.get(rnx, YMM_TABLE.get(rnx))
                    if xi_c is not None:
                        src_xp = list(xmms_prov[xi_c])
            else:
                ea_res = _compute_mem_ea(ins, ops[1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_cvt2si", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, fv_c, _ = _read_mem(ea_res[0], ub, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_cvt2si", events=events, switches=switches, pinned=pinned, fault=(rip, fv_c, ea_res[1]), init_vals=init_vals, steps=step_i)
                if track_xmm_prov:
                    src_xp = _prov_from_mem(ea_res[0], ub, ub)
            bits = ops[0].size * 8
            fval = _f64_ftz(fv_c) if is_sd else _f32_ftz(fv_c)
            indef = -(1 << (bits - 1))
            max_i = (1 << (bits - 1)) - 1
            if math.isnan(fval) or math.isinf(fval):
                iv = indef
            else:
                iv = int(fval) if is_trunc else int(round(fval))
                if iv < indef or iv > max_i:
                    iv = indef
            _write_op_gpr_or_mem(ins, ops[0], iv & ((1 << bits) - 1), None)
            if track_xmm_prov and src_xp:
                gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = src_xp
            rip = next_rip
            continue

        if mn in ("cvtsi2ss", "vcvtsi2ss", "cvtsi2sd", "vcvtsi2sd") and len(ops) >= 2 and ops[0].type == X86_OP_REG:
            is_sd = mn.endswith("sd")
            is_vex = mn.startswith("v")
            src_op = ops[2] if is_vex else ops[1]
            src_csi_p: list[tuple[Any, ...]] = []
            if track_xmm_prov:
                if src_op.type == X86_OP_MEM and src_op.mem.segment == 0:
                    _ecsi = _compute_mem_ea(ins, src_op.mem)
                    if _ecsi is not None:
                        src_csi_p = _prov_from_mem(_ecsi[0], int(src_op.size), int(src_op.size))
                elif src_op.type == X86_OP_REG:
                    _rcsi = GPR_TABLE.get(ins.reg_name(src_op.reg), ("",))[0]
                    if _rcsi in gprs_prov:
                        src_csi_p = list(gprs_prov[_rcsi])
                    elif _rcsi in gpr_load_info:
                        _lva, _lw = gpr_load_info[_rcsi]
                        src_csi_p = _prov_from_mem(_lva, _lw, _lw)
            ok_s, sv_c, _, sb = _read_op_gpr_or_mem(ins, src_op, rip)
            if not ok_s:
                return _make_trace_res(ok=False, stopped_reason="fault_cvtsi", events=events, switches=switches, pinned=pinned, fault=(rip, sv_c, None), init_vals=init_vals, steps=step_i)
            sval = sv_c - (1 << sb) if (sv_c & (1 << (sb - 1))) else sv_c
            up_cv, up_sv = _read_xmm_reg(ins, ops[1].reg if is_vex else ops[0].reg)
            if is_sd:
                lo_bits = _pack_f64_ftz(float(sval))
                rc = (up_cv & 0xFFFFFFFFFFFFFFFF0000000000000000) | lo_bits
                rs = (
                    z3.Concat(z3.Extract(127, 64, up_sv), z3.BitVecVal(lo_bits, 64))
                    if (enable_sym and up_sv is not None)
                    else None
                )
            else:
                lo_bits = _pack_f32_ftz(float(sval))
                rc = (up_cv & 0xFFFFFFFFFFFFFFFFFFFFFFFF00000000) | lo_bits
                rs = (
                    z3.Concat(z3.Extract(127, 32, up_sv), z3.BitVecVal(lo_bits, 32))
                    if (enable_sym and up_sv is not None)
                    else None
                )
            _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=(not is_vex))
            if track_xmm_prov and src_csi_p:
                d_idx_c = XMM_TABLE[ins.reg_name(ops[0].reg)] if ins.reg_name(ops[0].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[0].reg)]
                xmms_prov[d_idx_c] = _merge_prov(xmms_prov[d_idx_c], src_csi_p) if not is_vex else list(src_csi_p)
            rip = next_rip
            continue

        if mn in ("cvtss2sd", "vcvtss2sd", "cvtsd2ss", "vcvtsd2ss") and len(ops) >= 2 and ops[0].type == X86_OP_REG:
            is_vex = mn.startswith("v")
            is_ss2sd = "ss2sd" in mn
            up_cv, _ = _read_xmm_reg(ins, ops[1].reg if is_vex else ops[0].reg)
            ok_r, sc_v, _ = _read_vec_op(ins, ops[2] if is_vex else ops[1], 4 if is_ss2sd else 8, rip)
            if not ok_r:
                return _make_trace_res(ok=False, stopped_reason="fault_cvtss2sd", events=events, switches=switches, pinned=pinned, fault=(rip, sc_v, None), init_vals=init_vals, steps=step_i)
            if is_ss2sd:
                lo = _pack_f64_ftz(_f32_ftz(sc_v))
                rc = (up_cv & ~0xFFFFFFFFFFFFFFFF) | lo
            else:
                lo = _pack_f32_ftz(_f64_ftz(sc_v))
                rc = (up_cv & ~0xFFFFFFFF) | lo
            _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=(not is_vex))
            rip = next_rip
            continue

        if mn == "vcvtph2ps" and len(ops) == 2 and ops[0].type == X86_OP_REG:
            src_b = max(8, ops[0].size // 2)
            ok_r, cv_s, _ = _read_vec_op(ins, ops[1], src_b, rip)
            if not ok_r:
                return _make_trace_res(
                    ok=False, stopped_reason="fault_cvtph2ps", events=events, switches=switches,
                    pinned=pinned, fault=(rip, cv_s, None), init_vals=init_vals, steps=step_i,
                )
            n_lanes = ops[0].size // 4
            rc = 0
            for li in range(n_lanes):
                u16 = (cv_s >> (li * 16)) & 0xFFFF
                fv = struct.unpack("<e", struct.pack("<H", u16))[0]
                if math.isnan(fv):
                    lv = 0x7FC00000 | ((u16 & 0x8000) << 16)
                else:
                    lv = _pack_f32_ftz(fv)
                rc |= (lv & 0xFFFFFFFF) << (li * 32)
            _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=False)
            if track_xmm_prov:
                rn_dq = ins.reg_name(ops[0].reg)
                d_idx = XMM_TABLE[rn_dq] if rn_dq in XMM_TABLE else YMM_TABLE[rn_dq]
                xmms_prov[d_idx] = _prov_of_op(ins, ops[1], src_b, 2)
            rip = next_rip
            continue

        if mn == "vcvtps2ph" and len(ops) == 3 and ops[1].type == X86_OP_REG:
            cv_s, _ = _read_xmm_reg(ins, ops[1].reg)
            n_lanes = max(4, ops[1].size // 4)
            rc = 0
            for li in range(n_lanes):
                u32 = (cv_s >> (li * 32)) & 0xFFFFFFFF
                fv = _f32_ftz(u32)
                if math.isnan(fv):
                    u16 = 0x7E00
                elif fv >= 65504.0:
                    u16 = 0x7C00
                elif fv <= -65504.0:
                    u16 = 0xFC00
                else:
                    try:
                        u16 = struct.unpack("<H", struct.pack("<e", fv))[0]
                    except OverflowError:
                        u16 = 0xFC00 if fv < 0.0 else 0x7C00
                rc |= (u16 & 0xFFFF) << (li * 16)
            if ops[0].type == X86_OP_REG:
                _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=False)
                if track_xmm_prov:
                    rn_dq = ins.reg_name(ops[0].reg)
                    d_idx = XMM_TABLE[rn_dq] if rn_dq in XMM_TABLE else YMM_TABLE[rn_dq]
                    xmms_prov[d_idx] = _prov_of_op(ins, ops[1], ops[1].size, 4)
            else:
                ea_res = _compute_mem_ea(ins, ops[0].mem)
                if ea_res is None or not _write_mem(ea_res[0], n_lanes * 2, rc, None, ea_res[1]):
                    return _make_trace_res(
                        ok=False, stopped_reason="fault_cvtps2ph", events=events, switches=switches,
                        pinned=pinned, fault=(rip, ea_res[0], ea_res[1]) if ea_res else None, init_vals=init_vals, steps=step_i,
                    )
            rip = next_rip
            continue

        if mn in ("movdqa", "movdqu", "vmovdqa", "vmovdqu", "movaps", "movups", "vmovaps", "vmovups", "movapd", "movupd", "vmovapd", "vmovupd", "movntps", "vmovntps", "movntpd", "vmovntpd", "movntdq", "vmovntdq") and len(ops) == 2:
            sz_v = ops[0].size
            if ops[0].type == X86_OP_REG and sz_v in (16, 32):
                if ops[1].type == X86_OP_REG:
                    cv, sv = _read_xmm_reg(ins, ops[1].reg)
                else:
                    ea_res = _compute_mem_ea(ins, ops[1].mem)
                    if ea_res is None:
                        return _make_trace_res(ok=False, stopped_reason="fault_vmov", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                    ok_r, cv, sv = _read_mem(ea_res[0], sz_v, ea_res[1], rip)
                    if not ok_r:
                        return _make_trace_res(ok=False, stopped_reason="fault_vmov_r", events=events, switches=switches, pinned=pinned, fault=(rip, cv, ea_res[1]), init_vals=init_vals, steps=step_i)
                _write_xmm_reg(ins, ops[0].reg, cv, sv, preserve_hi128=(not mn.startswith("v") and sz_v == 16))
                if ops[1].type == X86_OP_MEM and sz_v == 16 and _is_writable_guest_va(int(ea_res[0])):
                    _d_xl = XMM_TABLE.get(ins.reg_name(ops[0].reg), YMM_TABLE.get(ins.reg_name(ops[0].reg)))
                    if _d_xl is not None:
                        xmm_load_ea[_d_xl] = int(ea_res[0])
                if track_xmm_prov:
                    d_idx = XMM_TABLE[ins.reg_name(ops[0].reg)] if ins.reg_name(ops[0].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[0].reg)]
                    if ops[1].type == X86_OP_REG:
                        s_idx = XMM_TABLE[ins.reg_name(ops[1].reg)] if ins.reg_name(ops[1].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[1].reg)]
                        xmms_prov[d_idx] = list(xmms_prov[s_idx])
                    else:
                        xmms_prov[d_idx] = _prov_from_mem(ea_res[0], sz_v, 4)
                rip = next_rip
                continue
            elif ops[0].type == X86_OP_MEM and sz_v in (16, 32) and ops[1].type == X86_OP_REG:
                ea_res = _compute_mem_ea(ins, ops[0].mem)
                cv, sv = _read_xmm_reg(ins, ops[1].reg)
                if ea_res is None or not _write_mem(ea_res[0], sz_v, cv, sv, ea_res[1]):
                    return _make_trace_res(
                        ok=False, stopped_reason="fault_vmov_w", events=events, switches=switches, pinned=pinned,
                        fault=(rip, ea_res[0], ea_res[1]) if ea_res else None, init_vals=init_vals, steps=step_i,
                    )
                rip = next_rip
                continue

        if mn in ("vbroadcastss", "vbroadcastsd") and len(ops) == 2:
            unit_b = 4 if mn == "vbroadcastss" else 8
            sz_d = ops[0].size
            if ops[1].type == X86_OP_REG:
                cv1, sv1 = _read_xmm_reg(ins, ops[1].reg)
            else:
                ea_res = _compute_mem_ea(ins, ops[1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_bcastf", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, cv1, sv1 = _read_mem(ea_res[0], unit_b, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_bcastf", events=events, switches=switches, pinned=pinned, fault=(rip, cv1, ea_res[1]), init_vals=init_vals, steps=step_i)
            umask = (1 << (unit_b * 8)) - 1
            lane_c = cv1 & umask
            cnt = sz_d // unit_b
            full_c = sum((lane_c << (i * unit_b * 8)) for i in range(cnt))
            if sv1 is not None and enable_sym:
                lb = _bv_of(lane_c, sv1, unit_b * 8)
                full_s = z3.Concat(*([lb] * cnt))
            else:
                full_s = None
            _write_xmm_reg(ins, ops[0].reg, full_c, full_s)
            if track_xmm_prov:
                d_idx = XMM_TABLE[ins.reg_name(ops[0].reg)] if ins.reg_name(ops[0].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[0].reg)]
                if ops[1].type == X86_OP_REG:
                    s_idx = XMM_TABLE[ins.reg_name(ops[1].reg)] if ins.reg_name(ops[1].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[1].reg)]
                    xmms_prov[d_idx] = list(xmms_prov[s_idx])
                else:
                    xmms_prov[d_idx] = _prov_from_mem(ea_res[0], unit_b, unit_b)
            rip = next_rip
            continue

        if mn in ("pxor", "vpxor", "xorps", "vxorps", "xorpd", "vxorpd") and len(ops) >= 2:
            if len(ops) == 3 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg:
                _write_xmm_reg(ins, ops[0].reg, 0, None)
                if track_xmm_prov:
                    d_idx = XMM_TABLE[ins.reg_name(ops[0].reg)] if ins.reg_name(ops[0].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[0].reg)]
                    xmms_prov[d_idx] = []
                rip = next_rip
                continue
            if len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                _write_xmm_reg(ins, ops[0].reg, 0, None)
                if track_xmm_prov:
                    d_idx = XMM_TABLE[ins.reg_name(ops[0].reg)] if ins.reg_name(ops[0].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[0].reg)]
                    xmms_prov[d_idx] = []
                rip = next_rip
                continue

        if mn in ("vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq") and len(ops) == 2:
            unit_b = {"vpbroadcastb": 1, "vpbroadcastw": 2, "vpbroadcastd": 4, "vpbroadcastq": 8}[mn]
            sz_d = ops[0].size
            if ops[1].type == X86_OP_REG:
                rn1 = ins.reg_name(ops[1].reg)
                if rn1 in XMM_TABLE or rn1 in YMM_TABLE:
                    cv1, sv1 = _read_xmm_reg(ins, ops[1].reg)
                else:
                    cv1, sv1, _ = _read_gpr(rn1)
            else:
                ea_res = _compute_mem_ea(ins, ops[1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_bcast", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, cv1, sv1 = _read_mem(ea_res[0], unit_b, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_bcast", events=events, switches=switches, pinned=pinned, fault=(rip, cv1, ea_res[1]), init_vals=init_vals, steps=step_i)
            umask = (1 << (unit_b * 8)) - 1
            lane_c = cv1 & umask
            cnt = sz_d // unit_b
            full_c = sum((lane_c << (i * unit_b * 8)) for i in range(cnt))
            if sv1 is not None and enable_sym:
                lb = _bv_of(lane_c, sv1, unit_b * 8)
                full_s = z3.Concat(*([lb] * cnt)) if cnt > 1 else lb
            else:
                full_s = None
            _write_xmm_reg(ins, ops[0].reg, full_c, full_s)
            if track_xmm_prov:
                rn_db = ins.reg_name(ops[0].reg)
                d_bc = XMM_TABLE[rn_db] if rn_db in XMM_TABLE else YMM_TABLE[rn_db]
                xmms_prov[d_bc] = list(_prov_of_op(ins, ops[1], unit_b, unit_b))
            rip = next_rip
            continue

        # Symbolic-preserving lane shuffles / unpacks / inserts / extracts
        if mn in ("shufps", "vshufps", "vpermilps", "unpcklps", "vunpcklps", "unpckhps", "vunpckhps", "movlhps", "vmovlhps", "movhlps", "vmovhlps", "pshufd", "vpshufd", "movsldup", "vmovsldup", "movshdup", "vmovshdup", "movddup", "vmovddup", "unpcklpd", "vunpcklpd", "unpckhpd", "vunpckhpd"):
            sz_d = ops[0].size
            is_vex = mn.startswith("v")
            nb = sz_d * 8
            if mn in ("movsldup", "vmovsldup", "movshdup", "vmovshdup", "movddup", "vmovddup", "pshufd", "vpshufd") or (mn in ("vpermilps",) and ops[2].type == X86_OP_IMM):
                ok1, c1, s1 = _read_vec_op(ins, ops[1], sz_d, rip)
                if not ok1:
                    return _make_trace_res(ok=False, stopped_reason="fault_shuf", events=events, switches=switches, pinned=pinned, fault=(rip, c1, s1), init_vals=init_vals, steps=step_i)
                n32 = nb // 32
                has_s = enable_sym and (s1 is not None)
                sv1 = _bv_of(c1, s1, nb) if has_s else None
                rc = 0
                s_lanes: list[z3.BitVecRef] = []
                if mn in ("movsldup", "vmovsldup", "movshdup", "vmovshdup"):
                    odd = 1 if "shdup" in mn else 0
                    for li in range(n32):
                        si = (li & ~1) | odd
                        rc |= ((c1 >> (si * 32)) & 0xFFFFFFFF) << (li * 32)
                        if sv1 is not None:
                            s_lanes.append(z3.Extract(si * 32 + 31, si * 32, sv1))
                elif mn in ("movddup", "vmovddup"):
                    for b128 in range(nb // 128):
                        rc |= ((c1 >> (b128 * 128)) & 0xFFFFFFFFFFFFFFFF) << (b128 * 128)
                        rc |= ((c1 >> (b128 * 128)) & 0xFFFFFFFFFFFFFFFF) << (b128 * 128 + 64)
                        if sv1 is not None:
                            s64 = z3.Extract(b128 * 128 + 63, b128 * 128, sv1)
                            s_lanes.extend([s64, s64])
                else:
                    imm = int(ops[2].imm) & 0xFF
                    for li in range(n32):
                        si = (li & ~3) | ((imm >> ((li & 3) * 2)) & 3)
                        rc |= ((c1 >> (si * 32)) & 0xFFFFFFFF) << (li * 32)
                        if sv1 is not None:
                            s_lanes.append(z3.Extract(si * 32 + 31, si * 32, sv1))
                rs = z3.Concat(*reversed(s_lanes)) if (sv1 is not None and s_lanes) else None
                _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_dp = ins.reg_name(ops[0].reg)
                    idx_dp = XMM_TABLE[rn_dp] if rn_dp in XMM_TABLE else YMM_TABLE[rn_dp]
                    ps_prm: list[list[tuple[Any, ...]]] = []
                    for op_prm in ops[1:]:
                        if op_prm.type == X86_OP_REG:
                            rnp = ins.reg_name(op_prm.reg)
                            iprm = XMM_TABLE.get(rnp, YMM_TABLE.get(rnp))
                            if iprm is not None:
                                ps_prm.append(xmms_prov[iprm])
                        elif op_prm.type == X86_OP_MEM:
                            eap = _compute_mem_ea(ins, op_prm.mem)
                            if eap is not None:
                                ps_prm.append(_prov_from_mem(eap[0], sz_d, 4))
                    xmms_prov[idx_dp] = _merge_prov(*ps_prm)
                rip = next_rip
                continue
            elif mn in ("shufps", "vshufps", "unpcklps", "vunpcklps", "unpckhps", "vunpckhps", "movlhps", "vmovlhps", "movhlps", "vmovhlps", "unpcklpd", "vunpcklpd", "unpckhpd", "vunpckhpd"):
                op_a = ops[1] if is_vex else ops[0]
                op_b = ops[2] if is_vex else ops[1]
                ok1, c1, s1 = _read_vec_op(ins, op_a, sz_d, rip)
                if not ok1:
                    return _make_trace_res(ok=False, stopped_reason="fault_shuf", events=events, switches=switches, pinned=pinned, fault=(rip, c1, s1), init_vals=init_vals, steps=step_i)
                ok2, c2, s2 = _read_vec_op(ins, op_b, sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_shuf", events=events, switches=switches, pinned=pinned, fault=(rip, c2, s2), init_vals=init_vals, steps=step_i)
                has_s = enable_sym and (s1 is not None or s2 is not None)
                sv1 = _bv_of(c1, s1, nb) if has_s else None
                sv2 = _bv_of(c2, s2, nb) if has_s else None
                rc = 0
                s_lanes = []
                n128 = nb // 128
                if mn in ("shufps", "vshufps"):
                    imm = int(ops[-1].imm) & 0xFF
                    for b128 in range(n128):
                        bo = b128 * 4
                        for k_i in range(4):
                            sel = (imm >> (k_i * 2)) & 3
                            src_c, src_s = (c1, sv1) if k_i < 2 else (c2, sv2)
                            si = bo + sel
                            li = bo + k_i
                            rc |= ((src_c >> (si * 32)) & 0xFFFFFFFF) << (li * 32)
                            if has_s:
                                s_lanes.append(z3.Extract(si * 32 + 31, si * 32, src_s))  # type: ignore[arg-type]
                elif mn in ("movlhps", "vmovlhps"):
                    for li, (src_c, src_s, si) in enumerate(((c1, sv1, 0), (c1, sv1, 1), (c2, sv2, 0), (c2, sv2, 1))):
                        rc |= ((src_c >> (si * 32)) & 0xFFFFFFFF) << (li * 32)
                        if has_s:
                            s_lanes.append(z3.Extract(si * 32 + 31, si * 32, src_s))  # type: ignore[arg-type]
                elif mn in ("movhlps", "vmovhlps"):
                    for li, (src_c, src_s, si) in enumerate(((c2, sv2, 2), (c2, sv2, 3), (c1, sv1, 2), (c1, sv1, 3))):
                        rc |= ((src_c >> (si * 32)) & 0xFFFFFFFF) << (li * 32)
                        if has_s:
                            s_lanes.append(z3.Extract(si * 32 + 31, si * 32, src_s))  # type: ignore[arg-type]
                elif mn in ("unpcklpd", "vunpcklpd", "unpckhpd", "vunpckhpd"):
                    hi = 1 if "hp" in mn else 0
                    for b128 in range(n128):
                        bo = b128 * 2
                        for li_k, (src_c, src_s, si) in enumerate(((c1, sv1, bo + hi), (c2, sv2, bo + hi))):
                            rc |= ((src_c >> (si * 64)) & 0xFFFFFFFFFFFFFFFF) << ((bo + li_k) * 64)
                            if has_s:
                                s_lanes.append(z3.Extract(si * 64 + 63, si * 64, src_s))  # type: ignore[arg-type]
                else:
                    hi = 2 if "hp" in mn else 0
                    for b128 in range(n128):
                        bo = b128 * 4
                        pairs_l = ((c1, sv1, bo + hi), (c2, sv2, bo + hi), (c1, sv1, bo + hi + 1), (c2, sv2, bo + hi + 1))
                        for li_k, (src_c, src_s, si) in enumerate(pairs_l):
                            rc |= ((src_c >> (si * 32)) & 0xFFFFFFFF) << ((bo + li_k) * 32)
                            if has_s:
                                s_lanes.append(z3.Extract(si * 32 + 31, si * 32, src_s))  # type: ignore[arg-type]
                rs = z3.Concat(*reversed(s_lanes)) if (has_s and s_lanes) else None
                _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_ds = ins.reg_name(ops[0].reg)
                    idx_ds = XMM_TABLE[rn_ds] if rn_ds in XMM_TABLE else YMM_TABLE[rn_ds]
                    ps_sh: list[list[tuple[Any, ...]]] = []
                    for op_sh in (op_a, op_b):
                        if op_sh.type == X86_OP_REG:
                            rns = ins.reg_name(op_sh.reg)
                            ish = XMM_TABLE.get(rns, YMM_TABLE.get(rns))
                            if ish is not None:
                                ps_sh.append(xmms_prov[ish])
                        elif op_sh.type == X86_OP_MEM:
                            eas = _compute_mem_ea(ins, op_sh.mem)
                            if eas is not None:
                                ps_sh.append(_prov_from_mem(eas[0], sz_d, 8 if "pd" in mn else 4))
                    xmms_prov[idx_ds] = _merge_prov(*ps_sh)
                rip = next_rip
                continue

        if mn in ("vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd") and len(ops) == 3:
            is64 = mn.endswith(("q", "pd"))
            lw_b = 8 if is64 else 4
            lw = lw_b * 8
            if ops[0].type == X86_OP_REG and ops[2].type == X86_OP_MEM:
                sz_d = ops[0].size
                nlanes = max(1, sz_d // lw_b)
                mc, ms = _read_xmm_reg(ins, ops[1].reg)
                if ms is not None:
                    _pin_expr(ms, mc)
                ea_res = _compute_mem_ea(ins, ops[2].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_vmov_r", events=events, switches=switches, pinned=pinned, fault=(rip, 0, None), init_vals=init_vals, steps=step_i)
                rc = 0
                s_lanes = []
                any_s = False
                for li in range(nlanes):
                    active = ((mc >> (li * lw + lw - 1)) & 1) != 0
                    if active:
                        s_ea_l = (ea_res[1] + li * lw_b) if ea_res[1] is not None else None
                        ok_r, lv_c, lv_s = _read_mem(ea_res[0] + li * lw_b, lw_b, s_ea_l, rip)
                        if not ok_r:
                            return _make_trace_res(ok=False, stopped_reason="fault_vmov_r", events=events, switches=switches, pinned=pinned, fault=(rip, lv_c, s_ea_l), init_vals=init_vals, steps=step_i)
                        lv_m = lv_c & ((1 << lw) - 1)
                        rc |= lv_m << (li * lw)
                        if lv_s is not None and enable_sym:
                            any_s = True
                            s_lanes.append(_bv_of(lv_m, lv_s, lw))
                        elif enable_sym:
                            s_lanes.append(z3.BitVecVal(lv_m, lw))
                    else:
                        if enable_sym:
                            s_lanes.append(z3.BitVecVal(0, lw))
                rs = z3.Concat(*reversed(s_lanes)) if (enable_sym and any_s and s_lanes) else None
                _write_xmm_reg(ins, ops[0].reg, rc, rs)
                if track_xmm_prov:
                    rn_dm = ins.reg_name(ops[0].reg)
                    d_mm = XMM_TABLE[rn_dm] if rn_dm in XMM_TABLE else YMM_TABLE[rn_dm]
                    xmms_prov[d_mm] = list(_prov_of_op(ins, ops[2], sz_d, lw_b))
                rip = next_rip
                continue
            elif ops[0].type == X86_OP_MEM and ops[2].type == X86_OP_REG:
                sz_s = ops[2].size
                nlanes = max(1, sz_s // lw_b)
                mc, ms = _read_xmm_reg(ins, ops[1].reg)
                if ms is not None:
                    _pin_expr(ms, mc)
                vc, vs = _read_xmm_reg(ins, ops[2].reg)
                ea_res = _compute_mem_ea(ins, ops[0].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_vmov_w", events=events, switches=switches, pinned=pinned, fault=(rip, 0, None), init_vals=init_vals, steps=step_i)
                vs_bv = _bv_of(vc, vs, sz_s * 8) if (enable_sym and vs is not None) else None
                for li in range(nlanes):
                    if ((mc >> (li * lw + lw - 1)) & 1) != 0:
                        s_ea_l = (ea_res[1] + li * lw_b) if ea_res[1] is not None else None
                        lv_m = (vc >> (li * lw)) & ((1 << lw) - 1)
                        lv_s = z3.Extract((li + 1) * lw - 1, li * lw, vs_bv) if vs_bv is not None else None
                        if not _write_mem(ea_res[0] + li * lw_b, lw_b, lv_m, lv_s, s_ea_l):
                            return _make_trace_res(ok=False, stopped_reason="fault_vmov_w", events=events, switches=switches, pinned=pinned, fault=(rip, ea_res[0] + li * lw_b, s_ea_l), init_vals=init_vals, steps=step_i)
                rip = next_rip
                continue

        if mn in ("insertps", "vinsertps") and len(ops) >= 3:
            is_vex = mn.startswith("v")
            ok1, c1, s1 = _read_vec_op(ins, ops[1] if is_vex else ops[0], 16, rip)
            op_b = ops[2] if is_vex else ops[1]
            ok2, c2, s2 = _read_vec_op(ins, op_b, 4 if op_b.type == X86_OP_MEM else 16, rip)
            if not ok1:
                return _make_trace_res(ok=False, stopped_reason="fault_insps", events=events, switches=switches, pinned=pinned, fault=(rip, c1, s1), init_vals=init_vals, steps=step_i)
            if not ok2:
                return _make_trace_res(ok=False, stopped_reason="fault_insps", events=events, switches=switches, pinned=pinned, fault=(rip, c2, s2), init_vals=init_vals, steps=step_i)
            imm = int(ops[-1].imm) & 0xFF
            count_s = 0 if op_b.type == X86_OP_MEM else ((imm >> 6) & 3)
            count_d = (imm >> 4) & 3
            zmask = imm & 0xF
            ins_c = (c2 >> (count_s * 32)) & 0xFFFFFFFF
            has_s = enable_sym and (s1 is not None or s2 is not None)
            sv1 = _bv_of(c1, s1, 128) if has_s else None
            sv2 = _bv_of(c2, s2, 128 if op_b.type == X86_OP_REG else 32) if has_s else None
            rc = 0
            s_lanes = []
            for li in range(4):
                if (zmask >> li) & 1:
                    val_c = 0
                    val_s = z3.BitVecVal(0, 32) if has_s else None
                elif li == count_d:
                    val_c = ins_c
                    val_s = z3.Extract(count_s * 32 + 31, count_s * 32, sv2) if (has_s and sv2 is not None) else None
                else:
                    val_c = (c1 >> (li * 32)) & 0xFFFFFFFF
                    val_s = z3.Extract(li * 32 + 31, li * 32, sv1) if (has_s and sv1 is not None) else None
                rc |= val_c << (li * 32)
                if has_s:
                    s_lanes.append(val_s)  # type: ignore[arg-type]
            rs = z3.Concat(*reversed(s_lanes)) if (has_s and s_lanes) else None
            _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=(not is_vex))
            if track_xmm_prov:
                rn_di = ins.reg_name(ops[0].reg)
                d_in = XMM_TABLE[rn_di] if rn_di in XMM_TABLE else YMM_TABLE[rn_di]
                op_a_in = ops[1] if is_vex else ops[0]
                xmms_prov[d_in] = _merge_prov(
                    _prov_of_op(ins, op_a_in, 16, 4),
                    _prov_of_op(ins, op_b, 4 if op_b.type == X86_OP_MEM else 16, 4),
                )
            rip = next_rip
            continue

        if mn in ("vinsertf128", "vinserti128", "vextractf128", "vextracti128", "vperm2f128", "vperm2i128"):
            if mn in ("vextractf128", "vextracti128"):
                c1, s1 = _read_xmm_reg(ins, ops[1].reg)
                imm = int(ops[2].imm) & 1
                rc = (c1 >> (imm * 128)) & ((1 << 128) - 1)
                rs = z3.Extract(imm * 128 + 127, imm * 128, _bv_of(c1, s1, 256)) if (enable_sym and s1 is not None) else None
                if ops[0].type == X86_OP_REG:
                    _write_xmm_reg(ins, ops[0].reg, rc, rs)
                    if track_xmm_prov:
                        rn_de = ins.reg_name(ops[0].reg)
                        d_ef = XMM_TABLE[rn_de] if rn_de in XMM_TABLE else YMM_TABLE[rn_de]
                        xmms_prov[d_ef] = list(_prov_of_op(ins, ops[1], 32, 4))
                else:
                    ea_res = _compute_mem_ea(ins, ops[0].mem)
                    if ea_res is None or not _write_mem(ea_res[0], 16, rc, rs, ea_res[1]):
                        return _make_trace_res(ok=False, stopped_reason="fault_vmov_w", events=events, switches=switches, pinned=pinned, fault=(rip, ea_res[0], ea_res[1]) if ea_res else None, init_vals=init_vals, steps=step_i)
                rip = next_rip
                continue
            elif mn in ("vinsertf128", "vinserti128"):
                c1, s1 = _read_xmm_reg(ins, ops[1].reg)
                ok2, c2, s2 = _read_vec_op(ins, ops[2], 16, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_vins", events=events, switches=switches, pinned=pinned, fault=(rip, c2, s2), init_vals=init_vals, steps=step_i)
                imm = int(ops[3].imm) & 1
                m128 = (1 << 128) - 1
                rc = (c1 & m128) | ((c2 & m128) << 128) if imm == 1 else (c1 & (m128 << 128)) | (c2 & m128)
                rs = None
                if enable_sym and (s1 is not None or s2 is not None):
                    sv1 = _bv_of(c1, s1, 256)
                    sv2 = _bv_of(c2, s2, 128)
                    rs = z3.Concat(sv2, z3.Extract(127, 0, sv1)) if imm == 1 else z3.Concat(z3.Extract(255, 128, sv1), sv2)
                _write_xmm_reg(ins, ops[0].reg, rc, rs)
                if track_xmm_prov:
                    rn_dn = ins.reg_name(ops[0].reg)
                    d_nf = XMM_TABLE[rn_dn] if rn_dn in XMM_TABLE else YMM_TABLE[rn_dn]
                    xmms_prov[d_nf] = _merge_prov(_prov_of_op(ins, ops[1], 32, 4), _prov_of_op(ins, ops[2], 16, 4))
                rip = next_rip
                continue
            else:
                c1, s1 = _read_xmm_reg(ins, ops[1].reg)
                ok2, c2, s2 = _read_vec_op(ins, ops[2], 32, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_vperm", events=events, switches=switches, pinned=pinned, fault=(rip, c2, s2), init_vals=init_vals, steps=step_i)
                imm = int(ops[3].imm) & 0xFF
                m128 = (1 << 128) - 1
                has_s = enable_sym and (s1 is not None or s2 is not None)
                sv1 = _bv_of(c1, s1, 256) if has_s else None
                sv2 = _bv_of(c2, s2, 256) if has_s else None
                halves_c: list[int] = []
                halves_s: list[z3.BitVecRef] = []
                for h_i in range(2):
                    ctrl = (imm >> (h_i * 4)) & 0xF
                    if ctrl & 8:
                        halves_c.append(0)
                        if has_s:
                            halves_s.append(z3.BitVecVal(0, 128))
                    else:
                        sc, ss = (c1, sv1) if (ctrl & 2) == 0 else (c2, sv2)
                        lo_hi = ctrl & 1
                        halves_c.append((sc >> (lo_hi * 128)) & m128)
                        if has_s:
                            halves_s.append(z3.Extract(lo_hi * 128 + 127, lo_hi * 128, ss))  # type: ignore[arg-type]
                rc = halves_c[0] | (halves_c[1] << 128)
                rs = z3.Concat(halves_s[1], halves_s[0]) if has_s else None
                _write_xmm_reg(ins, ops[0].reg, rc, rs)
                if track_xmm_prov:
                    rn_dp2 = ins.reg_name(ops[0].reg)
                    d_p2 = XMM_TABLE[rn_dp2] if rn_dp2 in XMM_TABLE else YMM_TABLE[rn_dp2]
                    xmms_prov[d_p2] = _merge_prov(_prov_of_op(ins, ops[1], 32, 4), _prov_of_op(ins, ops[2], 32, 4))
                rip = next_rip
                continue

        if mn in (
            "vpcmpeqb", "pcmpeqb", "vpcmpeqw", "pcmpeqw", "vpcmpeqd", "pcmpeqd", "vpcmpeqq", "pcmpeqq",
            "vpcmpgtb", "pcmpgtb", "vpcmpgtw", "pcmpgtw", "vpcmpgtd", "pcmpgtd", "vpcmpgtq", "pcmpgtq",
            "vpsignb", "psignb",
            "vpand", "pand", "vpor", "por", "vpandn", "pandn",
            "vpxor", "pxor", "vxorps", "xorps", "vxorpd", "xorpd",
            "vandps", "andps", "vandpd", "andpd", "vorps", "orps", "vorpd", "orpd",
            "vandnps", "andnps", "vandnpd", "andnpd", "vphaddd", "phaddd",
            "vpackssdw", "packssdw", "vpackusdw", "packusdw", "vpacksswb", "packsswb", "vpackuswb", "packuswb",
        ):
            sz_v = ops[0].size
            if len(ops) == 3:
                cv1, sv1 = _read_xmm_reg(ins, ops[1].reg)
                op2 = ops[2]
            else:
                cv1, sv1 = _read_xmm_reg(ins, ops[0].reg)
                op2 = ops[1]
            if op2.type == X86_OP_REG:
                cv2, sv2 = _read_xmm_reg(ins, op2.reg)
            else:
                ea_res = _compute_mem_ea(ins, op2.mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_simd", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, cv2, sv2 = _read_mem(ea_res[0], sz_v, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_simd", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, ea_res[1]), init_vals=init_vals, steps=step_i)
            nb = sz_v * 8
            has_s = enable_sym and (sv1 is not None or sv2 is not None)
            s1 = _bv_of(cv1, sv1, nb) if has_s else None
            s2 = _bv_of(cv2, sv2, nb) if has_s else None
            bmn = mn[1:] if mn.startswith("v") else mn
            pres_hi = (not mn.startswith("v") and sz_v == 16)
            if bmn in ("pand", "andps", "andpd"):
                _write_xmm_reg(ins, ops[0].reg, cv1 & cv2, (s1 & s2) if has_s else None, preserve_hi128=pres_hi)
            elif bmn in ("por", "orps", "orpd"):
                _write_xmm_reg(ins, ops[0].reg, cv1 | cv2, (s1 | s2) if has_s else None, preserve_hi128=pres_hi)
            elif bmn in ("pandn", "andnps", "andnpd"):
                _write_xmm_reg(ins, ops[0].reg, (~cv1) & cv2, (~s1 & s2) if has_s else None, preserve_hi128=pres_hi)
            elif bmn in ("pxor", "xorps", "xorpd"):
                _write_xmm_reg(ins, ops[0].reg, cv1 ^ cv2, (s1 ^ s2) if has_s else None, preserve_hi128=pres_hi)
            if bmn in ("pand", "andps", "andpd", "por", "orps", "orpd", "pandn", "andnps", "andnpd", "pxor", "xorps", "xorpd") and track_xmm_prov:
                is_vx_lg = mn.startswith("v")
                op_p1 = ops[1] if (is_vx_lg and len(ops) >= 3) else ops[0]
                op_p2 = ops[2] if (is_vx_lg and len(ops) >= 3) else ops[1]
                rn_dlg = ins.reg_name(ops[0].reg)
                d_lg = XMM_TABLE[rn_dlg] if rn_dlg in XMM_TABLE else YMM_TABLE[rn_dlg]
                if bmn in ("pxor", "xorps", "xorpd") and op_p1.type == X86_OP_REG and op_p2.type == X86_OP_REG and op_p1.reg == op_p2.reg:
                    xmms_prov[d_lg] = []
                else:
                    rn1_lg = ins.reg_name(op_p1.reg) if op_p1.type == X86_OP_REG else ""
                    p1_lg = xmms_prov[XMM_TABLE[rn1_lg] if rn1_lg in XMM_TABLE else YMM_TABLE[rn1_lg]] if rn1_lg else []
                    if op_p2.type == X86_OP_REG:
                        rn2_lg = ins.reg_name(op_p2.reg)
                        p2_lg = xmms_prov[XMM_TABLE[rn2_lg] if rn2_lg in XMM_TABLE else YMM_TABLE[rn2_lg]]
                    elif op_p2.type == X86_OP_MEM:
                        ea_lg = _compute_mem_ea(ins, op_p2.mem)
                        p2_lg = _prov_from_mem(ea_lg[0], sz_v, 4) if ea_lg is not None else []
                    else:
                        p2_lg = []
                    xmms_prov[d_lg] = _merge_prov(p1_lg, p2_lg)
            if bmn == "phaddd":
                rc = 0
                for b128 in range(sz_v // 16):
                    bo = b128 * 4
                    vals_c = [((cv1 >> ((bo + 0) * 32)) + (cv1 >> ((bo + 1) * 32))) & 0xFFFFFFFF,
                              ((cv1 >> ((bo + 2) * 32)) + (cv1 >> ((bo + 3) * 32))) & 0xFFFFFFFF,
                              ((cv2 >> ((bo + 0) * 32)) + (cv2 >> ((bo + 1) * 32))) & 0xFFFFFFFF,
                              ((cv2 >> ((bo + 2) * 32)) + (cv2 >> ((bo + 3) * 32))) & 0xFFFFFFFF]
                    for li_h, vh in enumerate(vals_c):
                        rc |= vh << ((bo + li_h) * 32)
                _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=pres_hi)
            elif bmn in (
                "pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq",
                "pcmpgtb", "pcmpgtw", "pcmpgtd", "pcmpgtq",
            ):
                lw_b = {"b": 1, "w": 2, "d": 4, "q": 8}[bmn[-1]]
                lw = lw_b * 8
                n_lanes_c = sz_v // lw_b
                all_ones = (1 << lw) - 1
                sign_bit_c = 1 << (lw - 1)
                is_eq_c = bmn.startswith("pcmpeq")
                rc = 0
                parts = []
                for li_c in range(n_lanes_c):
                    sh_c = li_c * lw
                    u1_c = (cv1 >> sh_c) & all_ones
                    u2_c = (cv2 >> sh_c) & all_ones
                    if is_eq_c:
                        hit_c = (u1_c == u2_c)
                    else:
                        su1_c = (u1_c - (1 << lw)) if (u1_c & sign_bit_c) else u1_c
                        su2_c = (u2_c - (1 << lw)) if (u2_c & sign_bit_c) else u2_c
                        hit_c = (su1_c > su2_c)
                    if hit_c:
                        rc |= all_ones << sh_c
                    if has_s and s1 is not None and s2 is not None:
                        e1 = z3.Extract(sh_c + lw - 1, sh_c, s1)
                        e2 = z3.Extract(sh_c + lw - 1, sh_c, s2)
                        cond_c = (e1 == e2) if is_eq_c else (e1 > e2)
                        parts.append(z3.If(cond_c, z3.BitVecVal(all_ones, lw), z3.BitVecVal(0, lw)))
                rs = z3.Concat(*reversed(parts)) if (has_s and parts) else None
                if bmn == "pcmpeqb" and sz_v == 16 and len(swiss_ctrl_probes) < 32:
                    _op_c1 = ops[1] if len(ops) == 3 else ops[0]
                    _xi_c1 = XMM_TABLE.get(ins.reg_name(_op_c1.reg)) if _op_c1.type == X86_OP_REG else None
                    _xi_c2 = XMM_TABLE.get(ins.reg_name(op2.reg)) if op2.type == X86_OP_REG else None
                    _ctrl_ea_sw: int | None = None
                    _ctrl_v_sw: int = 0
                    _h2_b_sw: int = -1
                    _b0_1 = cv1 & 0xFF
                    _b0_2 = cv2 & 0xFF
                    if _b0_1 < 0x80 and cv1 == _b0_1 * 0x01010101010101010101010101010101:
                        _cand_ea = int(ea_res[0]) if op2.type == X86_OP_MEM else xmm_load_ea.get(_xi_c2 if _xi_c2 is not None else -1)
                        if _cand_ea is not None and _is_writable_guest_va(_cand_ea):
                            _ctrl_ea_sw, _ctrl_v_sw, _h2_b_sw = _cand_ea, cv2, _b0_1
                    elif _b0_2 < 0x80 and cv2 == _b0_2 * 0x01010101010101010101010101010101:
                        _cand_ea = xmm_load_ea.get(_xi_c1 if _xi_c1 is not None else -1)
                        if _cand_ea is not None and _is_writable_guest_va(_cand_ea):
                            _ctrl_ea_sw, _ctrl_v_sw, _h2_b_sw = _cand_ea, cv1, _b0_2
                    if _ctrl_ea_sw is not None and _h2_b_sw >= 0 and _ctrl_ea_sw not in written_c:
                        _sk_c = (rip, _ctrl_ea_sw, _h2_b_sw)
                        if _sk_c not in seen_sw_ctrl:
                            seen_sw_ctrl.add(_sk_c)
                            _mm_sw = 0
                            _em_sw = 0
                            for _k_sw in range(16):
                                if ((rc >> (8 * _k_sw)) & 0xFF) == 0xFF:
                                    _mm_sw |= 1 << _k_sw
                                if ((_ctrl_v_sw >> (8 * _k_sw)) & 0xFF) == 0x80:
                                    _em_sw |= 1 << _k_sw
                            swiss_ctrl_probes.append((rip, _ctrl_ea_sw, _h2_b_sw, _mm_sw, _em_sw))
                _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=pres_hi)
            elif bmn == "psignb":
                rc = 0
                parts = []
                do_psign_sym = has_s and sz_v == 16 and psign_sym_ops < 64
                if do_psign_sym:
                    psign_sym_ops += 1
                for bi in range(sz_v):
                    b1 = (cv1 >> (bi * 8)) & 0xFF
                    b2 = (cv2 >> (bi * 8)) & 0xFF
                    if b2 == 0:
                        rb = 0
                    elif b2 & 0x80:
                        rb = (-b1) & 0xFF
                    else:
                        rb = b1
                    rc |= rb << (bi * 8)
                    if do_psign_sym:
                        e1 = z3.Extract(bi * 8 + 7, bi * 8, s1)
                        if sv2 is None:
                            parts.append(z3.BitVecVal(0, 8) if b2 == 0 else (-e1 if (b2 & 0x80) else e1))
                        elif sv1 is sv2:
                            parts.append(z3.If(z3.Extract(7, 7, e1) == 1, -e1, e1))
                        else:
                            e2 = z3.Extract(bi * 8 + 7, bi * 8, s2)
                            parts.append(z3.If(e2 == 0, z3.BitVecVal(0, 8), z3.If(z3.Extract(7, 7, e2) == 1, -e1, e1)))
                rs = z3.Concat(*reversed(parts)) if (do_psign_sym and parts) else None
                if sz_v == 16 and len(swiss_ctrl_probes) < 32:
                    _op_ps1 = ops[1] if len(ops) == 3 else ops[0]
                    if _op_ps1.type == X86_OP_REG and op2.type == X86_OP_REG and _op_ps1.reg == op2.reg:
                        _xi_ps = XMM_TABLE.get(ins.reg_name(_op_ps1.reg))
                        _ctrl_ea_ps = xmm_load_ea.get(_xi_ps if _xi_ps is not None else -1)
                        if _ctrl_ea_ps is not None and _is_writable_guest_va(_ctrl_ea_ps) and _ctrl_ea_ps not in written_c:
                            _sk_ps = (rip, _ctrl_ea_ps, -1)
                            if _sk_ps not in seen_sw_ctrl:
                                seen_sw_ctrl.add(_sk_ps)
                                _em_ps = 0
                                for _k_ps in range(16):
                                    if (cv1 >> (8 * _k_ps)) & 0x80:
                                        _em_ps |= 1 << _k_ps
                                swiss_ctrl_probes.append((rip, _ctrl_ea_ps, -1, 0, _em_ps))
                _write_xmm_reg(ins, ops[0].reg, rc, rs)
            elif bmn in ("packssdw", "packusdw", "packsswb", "packuswb"):
                rc = 0
                is_wb = bmn.endswith("wb")
                is_us = "us" in bmn
                parts_pk: list[z3.BitVecRef] = []
                for b128 in range(max(1, sz_v // 16)):
                    sh128 = b128 * 128
                    if is_wb:
                        for ki in range(16):
                            v16 = ((cv1 if ki < 8 else cv2) >> (sh128 + (ki & 7) * 16)) & 0xFFFF
                            sv16 = v16 - 0x10000 if (v16 & 0x8000) else v16
                            if is_us:
                                out_b = 0 if sv16 < 0 else (255 if sv16 > 255 else sv16)
                            else:
                                out_b = (-128 if sv16 < -128 else (127 if sv16 > 127 else sv16)) & 0xFF
                            rc |= out_b << (sh128 + ki * 8)
                            if has_s:
                                e_pk = z3.Extract(sh128 + (ki & 7) * 16 + 15, sh128 + (ki & 7) * 16, s1 if ki < 8 else s2)
                                lo_pk = 0 if is_us else -128
                                hi_pk = 255 if is_us else 127
                                parts_pk.append(z3.If(e_pk < z3.BitVecVal(lo_pk, 16), z3.BitVecVal(lo_pk & 0xFF, 8), z3.If(e_pk > z3.BitVecVal(hi_pk, 16), z3.BitVecVal(hi_pk & 0xFF, 8), z3.Extract(7, 0, e_pk))))
                    else:
                        for ki in range(8):
                            v32 = ((cv1 if ki < 4 else cv2) >> (sh128 + (ki & 3) * 32)) & 0xFFFFFFFF
                            sv32 = v32 - 0x100000000 if (v32 & 0x80000000) else v32
                            if is_us:
                                out_w = 0 if sv32 < 0 else (65535 if sv32 > 65535 else sv32)
                            else:
                                out_w = (-32768 if sv32 < -32768 else (32767 if sv32 > 32767 else sv32)) & 0xFFFF
                            rc |= out_w << (sh128 + ki * 16)
                            if has_s:
                                e_pk = z3.Extract(sh128 + (ki & 3) * 32 + 31, sh128 + (ki & 3) * 32, s1 if ki < 4 else s2)
                                lo_pk = 0 if is_us else -32768
                                hi_pk = 65535 if is_us else 32767
                                parts_pk.append(z3.If(e_pk < z3.BitVecVal(lo_pk, 32), z3.BitVecVal(lo_pk & 0xFFFF, 16), z3.If(e_pk > z3.BitVecVal(hi_pk, 32), z3.BitVecVal(hi_pk & 0xFFFF, 16), z3.Extract(15, 0, e_pk))))
                rs_pk = z3.Concat(*reversed(parts_pk)) if (has_s and parts_pk) else None
                _write_xmm_reg(ins, ops[0].reg, rc, rs_pk, preserve_hi128=pres_hi)
            if track_xmm_prov and bmn in (
                "phaddd", "pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq",
                "pcmpgtb", "pcmpgtw", "pcmpgtd", "pcmpgtq",
                "psignb", "packssdw", "packusdw", "packsswb", "packuswb",
            ):
                is_vx_p = mn.startswith("v")
                op_q1 = ops[1] if (is_vx_p and len(ops) >= 3) else ops[0]
                op_q2 = ops[2] if (is_vx_p and len(ops) >= 3) else ops[1]
                rn_dq = ins.reg_name(ops[0].reg)
                d_qp = XMM_TABLE[rn_dq] if rn_dq in XMM_TABLE else YMM_TABLE[rn_dq]
                if bmn.startswith("pcmpeq") and op_q1.type == X86_OP_REG and op_q2.type == X86_OP_REG and op_q1.reg == op_q2.reg:
                    xmms_prov[d_qp] = []
                else:
                    xmms_prov[d_qp] = _merge_prov(_prov_of_op(ins, op_q1, sz_v, 4), _prov_of_op(ins, op_q2, sz_v, 4))
            rip = next_rip
            continue

        if mn in ("vpmovmskb", "pmovmskb") and len(ops) == 2 and ops[1].type == X86_OP_REG:
            sz_s = max(16, ops[1].size)
            cv, sv = _read_xmm_reg(ins, ops[1].reg)
            rc = 0
            for bi in range(sz_s):
                if (cv >> (bi * 8 + 7)) & 1:
                    rc |= 1 << bi
            db = ops[0].size * 8
            rs = None
            if sv is not None and enable_sym:
                sv_n = _bv_of(cv, sv, sz_s * 8)
                bits_msb = [z3.Extract(bi * 8 + 7, bi * 8 + 7, sv_n) for bi in range(sz_s - 1, -1, -1)]
                rs = z3.Concat(z3.BitVecVal(0, db - sz_s), *bits_msb) if db > sz_s else z3.Concat(*bits_msb[:db])
            _write_op_gpr_or_mem(ins, ops[0], rc, rs)
            if track_xmm_prov and ops[0].type == X86_OP_REG:
                _sxi = XMM_TABLE[ins.reg_name(ops[1].reg)] if ins.reg_name(ops[1].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[1].reg)]
                if xmms_prov[_sxi]:
                    gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = list(xmms_prov[_sxi])
            rip = next_rip
            continue

        if mn in ("vptest", "ptest", "vtestps", "vtestpd") and len(ops) == 2:
            sz_v = max(16, ops[0].size)
            cv1, sv1 = _read_xmm_reg(ins, ops[0].reg)
            if ops[1].type == X86_OP_REG:
                cv2, sv2 = _read_xmm_reg(ins, ops[1].reg)
            else:
                ea_res = _compute_mem_ea(ins, ops[1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_ptest", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, cv2, sv2 = _read_mem(ea_res[0], sz_v, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_ptest", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, ea_res[1]), init_vals=init_vals, steps=step_i)
            nb = sz_v * 8
            _clear_sym_flags()
            if mn in ("vptest", "ptest"):
                and_c = cv1 & cv2
                andn_c = (~cv1) & cv2
                flags.zf = 1 if and_c == 0 else 0
                flags.cf = 1 if andn_c == 0 else 0
                flags.sf = flags.of = flags.pf = 0
                if enable_sym and (sv1 is not None or sv2 is not None):
                    s1 = _bv_of(cv1, sv1, nb)
                    s2 = _bv_of(cv2, sv2, nb)
                    flags.s_zf = (s1 & s2) == z3.BitVecVal(0, nb)
                    flags.s_cf = (~s1 & s2) == z3.BitVecVal(0, nb)
            else:
                lw = 64 if mn == "vtestpd" else 32
                nlanes = nb // lw
                s_mask_1 = 0
                s_mask_2 = 0
                for li in range(nlanes):
                    bit_pos = li * lw + lw - 1
                    s_mask_1 |= ((cv1 >> bit_pos) & 1) << li
                    s_mask_2 |= ((cv2 >> bit_pos) & 1) << li
                flags.zf = 1 if (s_mask_1 & s_mask_2) == 0 else 0
                flags.cf = 1 if ((~s_mask_1) & s_mask_2) == 0 else 0
                flags.sf = flags.of = flags.pf = 0
                if enable_sym and (sv1 is not None or sv2 is not None):
                    _note_float_sym(sv1)
                    _note_float_sym(sv2)
                    s1 = _bv_of(cv1, sv1, nb)
                    s2 = _bv_of(cv2, sv2, nb)
                    flags.s_zf = z3.And(*[(z3.Extract(li * lw + lw - 1, li * lw + lw - 1, s1 & s2) == 0) for li in range(nlanes)])
                    flags.s_cf = z3.And(*[(z3.Extract(li * lw + lw - 1, li * lw + lw - 1, (~s1) & s2) == 0) for li in range(nlanes)])
            if track_xmm_prov:
                rn0_pt = ins.reg_name(ops[0].reg)
                idx0_pt = XMM_TABLE[rn0_pt] if rn0_pt in XMM_TABLE else YMM_TABLE[rn0_pt]
                p2_pt: list[tuple[int, int]] = []
                if ops[1].type == X86_OP_REG:
                    rn1_pt = ins.reg_name(ops[1].reg)
                    idx1_pt = XMM_TABLE[rn1_pt] if rn1_pt in XMM_TABLE else YMM_TABLE[rn1_pt]
                    p2_pt = xmms_prov[idx1_pt]
                else:
                    ea_pt = _compute_mem_ea(ins, ops[1].mem)
                    if ea_pt is not None:
                        p2_pt = _prov_from_mem(ea_pt[0], sz_v, 8 if mn == "vtestpd" else 4)
                flags_xmm_prov[:] = _merge_prov(xmms_prov[idx0_pt], p2_pt)
            rip = next_rip
            continue

        if mn in ("movd", "vmovd", "movq", "vmovq") and len(ops) == 2:
            is_q = mn.endswith("q")
            nb = 8 if is_q else 4
            if ops[0].type == X86_OP_REG and (ins.reg_name(ops[0].reg) in XMM_TABLE):
                ok_r, cv, sv, _ = _read_op_gpr_or_mem(ins, ops[1], rip) if ops[1].type != X86_OP_REG or (ins.reg_name(ops[1].reg) in GPR_TABLE) else (True, *_read_xmm_reg(ins, ops[1].reg), 128)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_vmovdq", events=events, switches=switches, pinned=pinned, fault=(rip, cv, sv), init_vals=init_vals, steps=step_i)
                mask_n = (1 << (nb * 8)) - 1
                src_p_dq: list[tuple[Any, ...]] = []
                if track_xmm_prov:
                    if ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in GPR_TABLE:
                        src_p_dq = list(gprs_prov.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0], []))
                    elif ops[1].type == X86_OP_MEM and ops[1].mem.segment == 0:
                        ea_dq = _compute_mem_ea(ins, ops[1].mem)
                        if ea_dq is not None:
                            src_p_dq = _prov_from_mem(ea_dq[0], nb, nb)
                _write_xmm_reg(ins, ops[0].reg, cv & mask_n, z3.ZeroExt(128 - nb * 8, _bv_of(cv, sv, nb * 8)) if (sv is not None and enable_sym) else None)
                if track_xmm_prov and src_p_dq:
                    xmms_prov[XMM_TABLE[ins.reg_name(ops[0].reg)]] = src_p_dq
                rip = next_rip
                continue
            elif ops[1].type == X86_OP_REG and (ins.reg_name(ops[1].reg) in XMM_TABLE):
                cv, sv = _read_xmm_reg(ins, ops[1].reg)
                mask_n = (1 << (nb * 8)) - 1
                sv_lo = z3.Extract(nb * 8 - 1, 0, sv) if (sv is not None and enable_sym) else None
                ok_w, fva, fsa = _write_op_gpr_or_mem(ins, ops[0], cv & mask_n, sv_lo)
                if not ok_w:
                    return _make_trace_res(ok=False, stopped_reason="fault_vmovdq_w", events=events, switches=switches, pinned=pinned, fault=(rip, fva, fsa), init_vals=init_vals, steps=step_i)
                if track_xmm_prov and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                    _sxi_dq = XMM_TABLE[ins.reg_name(ops[1].reg)]
                    if xmms_prov[_sxi_dq]:
                        gprs_prov[GPR_TABLE[ins.reg_name(ops[0].reg)][0]] = list(xmms_prov[_sxi_dq])
                rip = next_rip
                continue

        if mn in ("movss", "vmovss", "movsd", "vmovsd") and len(ops) in (2, 3):
            is64 = mn.endswith("sd")
            nb = 8 if is64 else 4
            if len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
                ea_res = _compute_mem_ea(ins, ops[1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_movs", events=events, switches=switches, pinned=pinned, fault=(rip, 0, None), init_vals=init_vals, steps=step_i)
                ok_r, cv, sv = _read_mem(ea_res[0], nb, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_movs", events=events, switches=switches, pinned=pinned, fault=(rip, cv, ea_res[1]), init_vals=init_vals, steps=step_i)
                _write_xmm_reg(ins, ops[0].reg, cv, z3.ZeroExt(128 - nb * 8, sv) if (sv is not None and enable_sym) else None)
                if track_xmm_prov:
                    d_idx = XMM_TABLE[ins.reg_name(ops[0].reg)] if ins.reg_name(ops[0].reg) in XMM_TABLE else YMM_TABLE[ins.reg_name(ops[0].reg)]
                    xmms_prov[d_idx] = _prov_from_mem(ea_res[0], nb, nb)
                rip = next_rip
                continue
            elif len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG:
                ea_res = _compute_mem_ea(ins, ops[0].mem)
                cv, sv = _read_xmm_reg(ins, ops[1].reg)
                if ea_res is None or not _write_mem(ea_res[0], nb, cv & ((1 << (nb * 8)) - 1), z3.Extract(nb * 8 - 1, 0, sv) if (sv is not None and enable_sym) else None, ea_res[1]):
                    return _make_trace_res(
                        ok=False, stopped_reason="fault_movs_w", events=events, switches=switches, pinned=pinned,
                        fault=(rip, ea_res[0], ea_res[1]) if ea_res else None, init_vals=init_vals, steps=step_i,
                    )
                rip = next_rip
                continue
            elif ops[0].type == X86_OP_REG:
                s_src = ops[-1]
                cv1, sv1 = _read_xmm_reg(ins, ops[1].reg if len(ops) == 3 else ops[0].reg)
                cv2, sv2 = _read_xmm_reg(ins, s_src.reg)
                bits = nb * 8
                mask_n = (1 << bits) - 1
                is_vex = mn.startswith("v")
                hi_c = 0 if is_vex else (cv1 & ~mask_n)
                rc = hi_c | (cv2 & mask_n)
                if is_vex:
                    rc = (cv1 & ~mask_n) | (cv2 & mask_n) if len(ops) == 3 else (cv2 & mask_n)
                if enable_sym and (sv2 is not None or sv1 is not None):
                    lo_s = z3.Extract(bits - 1, 0, sv2 if sv2 is not None else z3.BitVecVal(cv2, 128))
                    if is_vex and len(ops) == 2:
                        rs = z3.ZeroExt(128 - bits, lo_s)
                    else:
                        hi_s = z3.Extract(127, bits, sv1 if sv1 is not None else z3.BitVecVal(cv1, 128))
                        rs = z3.Concat(hi_s, lo_s)
                else:
                    rs = None
                _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_dmr = ins.reg_name(ops[0].reg)
                    d_mr = XMM_TABLE[rn_dmr] if rn_dmr in XMM_TABLE else YMM_TABLE[rn_dmr]
                    ps_mr = [_prov_of_op(ins, ops[1], 16, nb)]
                    if len(ops) == 3:
                        ps_mr.append(_prov_of_op(ins, ops[2], 16, nb))
                    xmms_prov[d_mr] = _merge_prov(*ps_mr)
                rip = next_rip
                continue

        if mn in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd") and len(ops) == 2:
            is64 = mn.endswith("sd")
            nb = 8 if is64 else 4
            bits = nb * 8
            cv1, sv1 = _read_xmm_reg(ins, ops[0].reg)
            if ops[1].type == X86_OP_REG:
                cv2, sv2 = _read_xmm_reg(ins, ops[1].reg)
            else:
                ea_res = _compute_mem_ea(ins, ops[1].mem)
                if ea_res is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_ucomi", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok_r, cv2, sv2 = _read_mem(ea_res[0], nb, ea_res[1], rip)
                if not ok_r:
                    return _make_trace_res(ok=False, stopped_reason="fault_ucomi", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, ea_res[1]), init_vals=init_vals, steps=step_i)
            f1 = _f64_ftz(cv1) if is64 else _f32_ftz(cv1)
            f2 = _f64_ftz(cv2) if is64 else _f32_ftz(cv2)
            if math.isnan(f1) or math.isnan(f2):
                flags.zf, flags.pf, flags.cf = 1, 1, 1
            elif f1 > f2:
                flags.zf, flags.pf, flags.cf = 0, 0, 0
            elif f1 < f2:
                flags.zf, flags.pf, flags.cf = 0, 0, 1
            else:
                flags.zf, flags.pf, flags.cf = 1, 0, 0
            flags.sf = flags.of = 0
            _clear_sym_flags()
            if enable_sym and (sv1 is not None or sv2 is not None):
                _note_float_sym(sv1)
                _note_float_sym(sv2)
                flags.cmp_kind = "f64" if is64 else "f32"
                flags.cmp_lhs = _bv_of(cv1, sv1, bits)
                flags.cmp_rhs = _bv_of(cv2, sv2, bits)
            if track_xmm_prov:
                rn0_uc = ins.reg_name(ops[0].reg)
                idx0_uc = XMM_TABLE[rn0_uc] if rn0_uc in XMM_TABLE else YMM_TABLE[rn0_uc]
                p2_uc: list[tuple[int, int]] = []
                if ops[1].type == X86_OP_REG:
                    rn1_uc = ins.reg_name(ops[1].reg)
                    idx1_uc = XMM_TABLE[rn1_uc] if rn1_uc in XMM_TABLE else YMM_TABLE[rn1_uc]
                    p2_uc = xmms_prov[idx1_uc]
                else:
                    ea_uc = _compute_mem_ea(ins, ops[1].mem)
                    if ea_uc is not None:
                        p2_uc = _prov_from_mem(ea_uc[0], nb, nb)
                flags_xmm_prov[:] = _merge_prov(xmms_prov[idx0_uc], p2_uc)
            rip = next_rip
            continue

        # Vector/scalar float compares (concrete + Z3 symbolic lane mask propagation!)
        if mn in _VCMP_MNEM_EXTRA_V19 or mn.lstrip("v") in ("cmpps", "cmpss", "cmppd", "cmpsd"):
            is_vex = mn.startswith("v")
            if mn in _VCMP_MNEM_EXTRA_V19:
                suf, pred = _VCMP_MNEM_EXTRA_V19[mn]
            else:
                suf = mn[-2:]
                pred = int(ops[-1].imm) & 0x1F
            op_a = ops[1] if is_vex else ops[0]
            op_b = ops[2] if is_vex else ops[1]
            is64 = suf in ("pd", "sd")
            is_sc = suf in ("ss", "sd")
            sz_d = ops[0].size
            lw_b = 8 if is64 else 4
            lw = lw_b * 8
            c1, s1 = _read_xmm_reg(ins, op_a.reg)
            ok2, c2, s2 = _read_vec_op(ins, op_b, lw_b if is_sc else sz_d, rip)
            if not ok2:
                return _make_trace_res(ok=False, stopped_reason="fault_vcmp", events=events, switches=switches, pinned=pinned, fault=(rip, c2, s2), init_vals=init_vals, steps=step_i)
            nlanes = 1 if is_sc else (sz_d // lw_b)
            rc = (c1 & ~((1 << lw) - 1)) if is_sc else 0
            has_s = enable_sym and (s1 is not None or s2 is not None)
            if has_s:
                _note_float_sym(s1)
                _note_float_sym(s2)
            sv1 = _bv_of(c1, s1, sz_d * 8) if has_s else None
            sv2 = _bv_of(c2, s2, lw if is_sc else sz_d * 8) if has_s else None
            s_lanes: list[z3.BitVecRef] = []
            can_sym = has_s
            for li in range(nlanes):
                sh = li * lw
                f1 = _f64_ftz(c1 >> sh) if is64 else _f32_ftz(c1 >> sh)
                f2 = _f64_ftz(c2 >> sh) if is64 else _f32_ftz(c2 >> sh)
                hit = _cmp_float_cc(f1, f2, pred)
                if hit:
                    rc |= ((1 << lw) - 1) << sh
                if can_sym and sv1 is not None and sv2 is not None:
                    p_sym = _bv_cmp_float_pred_v16(
                        z3.Extract(sh + lw - 1, sh, sv1),
                        z3.Extract(sh + lw - 1, sh, sv2),
                        pred,
                        is64,
                    )
                    if p_sym is None:
                        can_sym = False
                    else:
                        s_lanes.append(z3.If(p_sym, z3.BitVecVal((1 << lw) - 1, lw), z3.BitVecVal(0, lw)))
            if is_sc and can_sym and s_lanes and sv1 is not None:
                rs: z3.BitVecRef | None = z3.Concat(z3.Extract(127, lw, _bv_of(c1, s1, 128)), s_lanes[0])
            elif (not is_sc) and can_sym and len(s_lanes) == nlanes:
                rs = s_lanes[0] if len(s_lanes) == 1 else z3.Concat(*reversed(s_lanes))
            else:
                rs = None
            _write_xmm_reg(ins, ops[0].reg, rc, rs, preserve_hi128=(not is_vex))
            if track_xmm_prov:
                rn_d = ins.reg_name(ops[0].reg)
                rn_a = ins.reg_name(op_a.reg)
                idx_d = XMM_TABLE[rn_d] if rn_d in XMM_TABLE else YMM_TABLE[rn_d]
                idx_a = XMM_TABLE[rn_a] if rn_a in XMM_TABLE else YMM_TABLE[rn_a]
                p_b: list[tuple[int, int]] = []
                if op_b.type == X86_OP_REG:
                    rn_b = ins.reg_name(op_b.reg)
                    idx_b = XMM_TABLE[rn_b] if rn_b in XMM_TABLE else YMM_TABLE[rn_b]
                    p_b = xmms_prov[idx_b]
                else:
                    ea_vc = _compute_mem_ea(ins, op_b.mem)
                    if ea_vc is not None:
                        p_b = _prov_from_mem(ea_vc[0], lw_b if is_sc else sz_d, lw_b)
                xmms_prov[idx_d] = _merge_prov(xmms_prov[idx_a], p_b)
            rip = next_rip
            continue

        # FTZ-faithful scalar & packed float arithmetic + unary + FMA
        bmn = mn[1:] if mn.startswith("v") else mn
        if bmn in (
            "addss", "subss", "mulss", "divss", "minss", "maxss",
            "addps", "subps", "mulps", "divps", "minps", "maxps",
            "addsd", "subsd", "mulsd", "divsd", "minsd", "maxsd",
            "addpd", "subpd", "mulpd", "divpd", "minpd", "maxpd",
            "sqrtss", "sqrtps", "sqrtsd", "sqrtpd",
            "rsqrtss", "rsqrtps", "rcpss", "rcpps",
            "roundss", "roundsd", "roundps", "roundpd",
            "blendvps", "blendvpd", "blendps", "blendpd", "pblendd", "dpps",
            "haddps", "hsubps", "haddpd", "hsubpd",
        ) or mn.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")):
            is_vex = mn.startswith("v")
            sz_d = ops[0].size
            if mn.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")) and len(ops) == 3:
                cv0, _ = _read_xmm_reg(ins, ops[0].reg)
                cv1, _ = _read_xmm_reg(ins, ops[1].reg)
                is_pd = mn.endswith(("pd", "sd"))
                is_sc = mn.endswith(("ss", "sd"))
                lw_b = 8 if is_pd else 4
                ok2, cv2, s2 = _read_vec_op(ins, ops[2], lw_b if is_sc else sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_fma", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                n_lanes = 1 if is_sc else (sz_d // lw_b)
                rc = (cv0 & ~((1 << (lw_b * 8)) - 1)) if is_sc else 0
                is_neg = mn.startswith(("vfnmadd", "vfnmsub"))
                is_sub = "sub" in mn
                for li in range(n_lanes):
                    sh = li * (lw_b * 8)
                    _un = _f64_ftz if is_pd else _f32_ftz
                    _pk = _pack_f64_ftz if is_pd else _pack_f32_ftz
                    if "132" in mn:
                        fa, fb, fc = _un(cv0 >> sh), _un(cv2 >> sh), _un(cv1 >> sh)
                    elif "213" in mn:
                        fa, fb, fc = _un(cv0 >> sh), _un(cv1 >> sh), _un(cv2 >> sh)
                    else:
                        fa, fb, fc = _un(cv1 >> sh), _un(cv2 >> sh), _un(cv0 >> sh)
                    prod = -(fa * fb) if is_neg else (fa * fb)
                    res_f = (prod - fc) if is_sub else (prod + fc)
                    rc |= _pk(res_f) << sh
                _write_xmm_reg(ins, ops[0].reg, rc, None)
                if track_xmm_prov:
                    rn_0 = ins.reg_name(ops[0].reg)
                    rn_1 = ins.reg_name(ops[1].reg)
                    idx_0 = XMM_TABLE[rn_0] if rn_0 in XMM_TABLE else YMM_TABLE[rn_0]
                    idx_1 = XMM_TABLE[rn_1] if rn_1 in XMM_TABLE else YMM_TABLE[rn_1]
                    p2_fm: list[tuple[int, int]] = []
                    if ops[2].type == X86_OP_REG:
                        rn_2 = ins.reg_name(ops[2].reg)
                        p2_fm = xmms_prov[XMM_TABLE[rn_2] if rn_2 in XMM_TABLE else YMM_TABLE[rn_2]]
                    else:
                        ea_fm = _compute_mem_ea(ins, ops[2].mem)
                        if ea_fm is not None:
                            p2_fm = _prov_from_mem(ea_fm[0], lw_b if is_sc else sz_d, lw_b)
                    xmms_prov[idx_0] = _merge_prov(xmms_prov[idx_0], xmms_prov[idx_1], p2_fm)
                rip = next_rip
                continue
            elif bmn in ("sqrtss", "sqrtps", "sqrtsd", "sqrtpd", "rsqrtss", "rsqrtps", "rcpss", "rcpps"):
                is_pd = bmn.endswith(("pd", "sd"))
                is_sc = bmn.endswith(("ss", "sd"))
                lw_b = 8 if is_pd else 4
                src_op = ops[2] if (is_vex and is_sc) else ops[1]
                ok2, cv2, s2 = _read_vec_op(ins, src_op, lw_b if is_sc else sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_fop", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                cv_u = _read_xmm_reg(ins, ops[1].reg if (is_vex and is_sc) else ops[0].reg)[0] if is_sc else 0
                n_lanes = 1 if is_sc else (sz_d // lw_b)
                rc = (cv_u & ~((1 << (lw_b * 8)) - 1)) if is_sc else 0
                _un = _f64_ftz if is_pd else _f32_ftz
                _pk = _pack_f64_ftz if is_pd else _pack_f32_ftz
                for li in range(n_lanes):
                    sh = li * (lw_b * 8)
                    fv = _un(cv2 >> sh)
                    if bmn.startswith("rsqrt"):
                        rf = (1.0 / math.sqrt(fv)) if fv > 0.0 else (float("inf") if fv == 0.0 else float("nan"))
                    elif bmn.startswith("rcp"):
                        rf = (1.0 / fv) if fv != 0.0 else (math.copysign(float("inf"), fv))
                    else:
                        rf = math.sqrt(fv) if fv >= 0.0 else float("nan")
                    rc |= _pk(rf) << sh
                _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_dsq = ins.reg_name(ops[0].reg)
                    idx_dsq = XMM_TABLE[rn_dsq] if rn_dsq in XMM_TABLE else YMM_TABLE[rn_dsq]
                    ps_sq: list[list[tuple[Any, ...]]] = []
                    if is_sc:
                        rn_usq = ins.reg_name(ops[1].reg if is_vex else ops[0].reg)
                        ps_sq.append(xmms_prov[XMM_TABLE[rn_usq] if rn_usq in XMM_TABLE else YMM_TABLE[rn_usq]])
                    if src_op.type == X86_OP_REG:
                        rn_ssq = ins.reg_name(src_op.reg)
                        ps_sq.append(xmms_prov[XMM_TABLE[rn_ssq] if rn_ssq in XMM_TABLE else YMM_TABLE[rn_ssq]])
                    elif src_op.type == X86_OP_MEM:
                        ea_sq = _compute_mem_ea(ins, src_op.mem)
                        if ea_sq is not None:
                            ps_sq.append(_prov_from_mem(ea_sq[0], lw_b if is_sc else sz_d, lw_b))
                    xmms_prov[idx_dsq] = _merge_prov(*ps_sq)
                rip = next_rip
                continue
            elif bmn in ("roundss", "roundsd", "roundps", "roundpd"):
                is_pd = bmn.endswith(("pd", "sd"))
                is_sc = bmn.endswith(("ss", "sd"))
                lw_b = 8 if is_pd else 4
                src_op = ops[2] if (is_vex and is_sc) else ops[1]
                ok2, cv2, s2 = _read_vec_op(ins, src_op, lw_b if is_sc else sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_fop", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                cv_u = _read_xmm_reg(ins, ops[1].reg if (is_vex and is_sc) else ops[0].reg)[0] if is_sc else 0
                n_lanes = 1 if is_sc else (sz_d // lw_b)
                rc = (cv_u & ~((1 << (lw_b * 8)) - 1)) if is_sc else 0
                rm_r = int(ops[-1].imm) & 3
                _un = _f64_ftz if is_pd else _f32_ftz
                _pk = _pack_f64_ftz if is_pd else _pack_f32_ftz
                for li in range(n_lanes):
                    sh = li * (lw_b * 8)
                    fv = _un(cv2 >> sh)
                    if math.isnan(fv) or math.isinf(fv):
                        rf = fv
                    elif rm_r == 1:
                        rf = float(math.floor(fv))
                    elif rm_r == 2:
                        rf = float(math.ceil(fv))
                    elif rm_r == 3:
                        rf = float(math.trunc(fv))
                    else:
                        rf = float(round(fv))
                    rc |= _pk(rf) << sh
                _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_dr = ins.reg_name(ops[0].reg)
                    idx_dr = XMM_TABLE[rn_dr] if rn_dr in XMM_TABLE else YMM_TABLE[rn_dr]
                    ps_rd: list[list[tuple[Any, ...]]] = []
                    if is_sc:
                        rn_ur = ins.reg_name(ops[1].reg if is_vex else ops[0].reg)
                        ps_rd.append(xmms_prov[XMM_TABLE[rn_ur] if rn_ur in XMM_TABLE else YMM_TABLE[rn_ur]])
                    if src_op.type == X86_OP_REG:
                        rn_sr = ins.reg_name(src_op.reg)
                        ps_rd.append(xmms_prov[XMM_TABLE[rn_sr] if rn_sr in XMM_TABLE else YMM_TABLE[rn_sr]])
                    elif src_op.type == X86_OP_MEM:
                        ea_rd = _compute_mem_ea(ins, src_op.mem)
                        if ea_rd is not None:
                            ps_rd.append(_prov_from_mem(ea_rd[0], lw_b if is_sc else sz_d, lw_b))
                    xmms_prov[idx_dr] = _merge_prov(*ps_rd)
                rip = next_rip
                continue
            elif bmn in ("blendps", "blendpd", "pblendd"):
                lw_b = 8 if bmn == "blendpd" else 4
                lw = lw_b * 8
                mask_l = (1 << lw) - 1
                cv1, sv1 = _read_xmm_reg(ins, ops[1].reg if (is_vex and len(ops) >= 3) else ops[0].reg)
                op_src2 = ops[2] if (is_vex and len(ops) >= 3) else ops[1]
                ok2, cv2, sv2 = _read_vec_op(ins, op_src2, sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_blend", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, sv2), init_vals=init_vals, steps=step_i)
                imm_bl = int(ops[-1].imm) & 0xFF
                rc = 0
                n_bl = sz_d // lw_b
                has_s_bl = enable_sym and (sv1 is not None or sv2 is not None)
                s_bl_lanes: list[z3.BitVecRef] = []
                sv1_b = _bv_of(cv1, sv1, sz_d * 8) if has_s_bl else None
                sv2_b = _bv_of(cv2, sv2, sz_d * 8) if has_s_bl else None
                for li in range(n_bl):
                    sh = li * lw
                    use_2 = bool((imm_bl >> li) & 1)
                    lv = ((cv2 if use_2 else cv1) >> sh) & mask_l
                    rc |= lv << sh
                    if has_s_bl:
                        ssrc = sv2_b if use_2 else sv1_b
                        s_bl_lanes.append(z3.Extract(sh + lw - 1, sh, ssrc))  # type: ignore[arg-type]
                rs_bl = z3.Concat(*reversed(s_bl_lanes)) if (has_s_bl and s_bl_lanes) else None
                _write_xmm_reg(ins, ops[0].reg, rc, rs_bl, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_d = ins.reg_name(ops[0].reg)
                    idx_d = XMM_TABLE[rn_d] if rn_d in XMM_TABLE else YMM_TABLE[rn_d]
                    rn_1 = ins.reg_name(ops[1].reg if (is_vex and len(ops) >= 3) else ops[0].reg)
                    idx_1 = XMM_TABLE[rn_1] if rn_1 in XMM_TABLE else YMM_TABLE[rn_1]
                    p2_bl: list[tuple[int, int]] = []
                    if op_src2.type == X86_OP_REG:
                        rn_2 = ins.reg_name(op_src2.reg)
                        p2_bl = xmms_prov[XMM_TABLE[rn_2] if rn_2 in XMM_TABLE else YMM_TABLE[rn_2]]
                    xmms_prov[idx_d] = _merge_prov(xmms_prov[idx_1], p2_bl)
                rip = next_rip
                continue
            elif bmn in ("blendvps", "blendvpd"):
                op_a = ops[1] if is_vex else ops[0]
                op_b = ops[2] if is_vex else ops[1]
                cv1, s1 = _read_xmm_reg(ins, op_a.reg)
                ok2, cv2, s2 = _read_vec_op(ins, op_b, sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_blendv", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                cv_m, s_m = _read_xmm_reg(ins, ops[3].reg) if is_vex else (xmms_c[0], xmms_s[0])
                lw_b = 8 if bmn.endswith("pd") else 4
                lw = lw_b * 8
                mask_l = (1 << lw) - 1
                rc = 0
                has_s_bv = enable_sym and (s1 is not None or s2 is not None or s_m is not None) and fp_blend_sym_ops < 128
                s_bv_lanes: list[z3.BitVecRef] = []
                if has_s_bv:
                    fp_blend_sym_ops += 1
                    _note_float_sym(s1)
                    _note_float_sym(s2)
                    sv1_bv = _bv_of(cv1, s1, sz_d * 8)
                    sv2_bv = _bv_of(cv2, s2, sz_d * 8)
                    svm_bv = _bv_of(cv_m, s_m, sz_d * 8)
                for li in range(sz_d // lw_b):
                    sh = li * lw
                    lv = ((cv2 if ((cv_m >> (sh + lw - 1)) & 1) else cv1) >> sh) & mask_l
                    rc |= lv << sh
                    if has_s_bv:
                        mbit_bv = z3.Extract(sh + lw - 1, sh + lw - 1, svm_bv) == _bv_val_v22(1, 1)
                        s_bv_lanes.append(
                            z3.If(
                                mbit_bv,
                                z3.Extract(sh + lw - 1, sh, sv2_bv),
                                z3.Extract(sh + lw - 1, sh, sv1_bv),
                            )
                        )
                rs_bv = (
                    (s_bv_lanes[0] if len(s_bv_lanes) == 1 else z3.Concat(*reversed(s_bv_lanes)))
                    if (has_s_bv and s_bv_lanes)
                    else None
                )
                _write_xmm_reg(ins, ops[0].reg, rc, rs_bv, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_dbv = ins.reg_name(ops[0].reg)
                    d_bv = XMM_TABLE[rn_dbv] if rn_dbv in XMM_TABLE else YMM_TABLE[rn_dbv]
                    p_msk = _prov_of_op(ins, ops[3], sz_d, lw_b) if is_vex else xmms_prov[0]
                    xmms_prov[d_bv] = _merge_prov(_prov_of_op(ins, op_a, sz_d, lw_b), _prov_of_op(ins, op_b, sz_d, lw_b), p_msk)
                rip = next_rip
                continue
            elif bmn == "dpps":
                cv1, _ = _read_xmm_reg(ins, ops[1].reg if is_vex else ops[0].reg)
                ok2, cv2, s2 = _read_vec_op(ins, ops[2] if is_vex else ops[1], sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_dpps", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                imm = int(ops[-1].imm) & 0xFF
                rc = 0
                for b128 in range(sz_d // 16):
                    acc = 0.0
                    for k_i in range(4):
                        if (imm >> (4 + k_i)) & 1:
                            sh = (b128 * 4 + k_i) * 32
                            acc += _f32_ftz(cv1 >> sh) * _f32_ftz(cv2 >> sh)
                    pk_a = _pack_f32_ftz(acc)
                    for k_i in range(4):
                        if (imm >> k_i) & 1:
                            sh = (b128 * 4 + k_i) * 32
                            rc |= pk_a << sh
                _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_dd = ins.reg_name(ops[0].reg)
                    idx_dd = XMM_TABLE[rn_dd] if rn_dd in XMM_TABLE else YMM_TABLE[rn_dd]
                    op1_dd = ops[1] if is_vex else ops[0]
                    op2_dd = ops[2] if is_vex else ops[1]
                    rn1_dd = ins.reg_name(op1_dd.reg)
                    p1_dd = xmms_prov[XMM_TABLE[rn1_dd] if rn1_dd in XMM_TABLE else YMM_TABLE[rn1_dd]]
                    if op2_dd.type == X86_OP_REG:
                        rn2_dd = ins.reg_name(op2_dd.reg)
                        p2_dd = xmms_prov[XMM_TABLE[rn2_dd] if rn2_dd in XMM_TABLE else YMM_TABLE[rn2_dd]]
                    elif op2_dd.type == X86_OP_MEM:
                        ea_dd = _compute_mem_ea(ins, op2_dd.mem)
                        p2_dd = _prov_from_mem(ea_dd[0], sz_d, 4) if ea_dd is not None else []
                    else:
                        p2_dd = []
                    xmms_prov[idx_dd] = _merge_prov(p1_dd, p2_dd)
                rip = next_rip
                continue
            elif bmn in ("haddps", "hsubps", "haddpd", "hsubpd"):
                is_pd = bmn.endswith("pd")
                is_sub = "sub" in bmn
                cv1, _ = _read_xmm_reg(ins, ops[1].reg if (is_vex and len(ops) >= 3) else ops[0].reg)
                op_last = ops[2] if (is_vex and len(ops) >= 3) else ops[1]
                ok2, cv2, s2 = _read_vec_op(ins, op_last, sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_fop", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                _un = _f64_ftz if is_pd else _f32_ftz
                _pk = _pack_f64_ftz if is_pd else _pack_f32_ftz
                rc = 0
                if is_pd:
                    for b128 in range(sz_d // 16):
                        sh_l = b128 * 128
                        a0, a1 = _un(cv1 >> sh_l), _un(cv1 >> (sh_l + 64))
                        b0, b1 = _un(cv2 >> sh_l), _un(cv2 >> (sh_l + 64))
                        r0 = (a0 - a1) if is_sub else (a0 + a1)
                        r1 = (b0 - b1) if is_sub else (b0 + b1)
                        rc |= (_pk(r0) << sh_l) | (_pk(r1) << (sh_l + 64))
                else:
                    for b128 in range(sz_d // 16):
                        sh_l = b128 * 128
                        a0 = _un(cv1 >> sh_l)
                        a1 = _un(cv1 >> (sh_l + 32))
                        a2 = _un(cv1 >> (sh_l + 64))
                        a3 = _un(cv1 >> (sh_l + 96))
                        b0 = _un(cv2 >> sh_l)
                        b1 = _un(cv2 >> (sh_l + 32))
                        b2 = _un(cv2 >> (sh_l + 64))
                        b3 = _un(cv2 >> (sh_l + 96))
                        r0 = (a0 - a1) if is_sub else (a0 + a1)
                        r1 = (a2 - a3) if is_sub else (a2 + a3)
                        r2 = (b0 - b1) if is_sub else (b0 + b1)
                        r3 = (b2 - b3) if is_sub else (b2 + b3)
                        rc |= (
                            (_pk(r0) << sh_l)
                            | (_pk(r1) << (sh_l + 32))
                            | (_pk(r2) << (sh_l + 64))
                            | (_pk(r3) << (sh_l + 96))
                        )
                _write_xmm_reg(ins, ops[0].reg, rc, None, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_d = ins.reg_name(ops[0].reg)
                    idx_d = XMM_TABLE[rn_d] if rn_d in XMM_TABLE else YMM_TABLE[rn_d]
                    rn_1 = ins.reg_name(ops[1].reg if (is_vex and len(ops) >= 3) else ops[0].reg)
                    idx_1 = XMM_TABLE[rn_1] if rn_1 in XMM_TABLE else YMM_TABLE[rn_1]
                    p2_h: list[tuple[int, int]] = []
                    if op_last.type == X86_OP_REG:
                        rn_2 = ins.reg_name(op_last.reg)
                        p2_h = xmms_prov[XMM_TABLE[rn_2] if rn_2 in XMM_TABLE else YMM_TABLE[rn_2]]
                    xmms_prov[idx_d] = _merge_prov(xmms_prov[idx_1], p2_h)
                rip = next_rip
                continue
            else:
                is_pd = bmn.endswith(("pd", "sd"))
                is_sc = bmn.endswith(("ss", "sd"))
                lw_b = 8 if is_pd else 4
                lw_mm = lw_b * 8
                cv1, s1 = _read_xmm_reg(ins, ops[1].reg if len(ops) >= 3 else ops[0].reg)
                op_last = ops[2] if len(ops) >= 3 else ops[1]
                ok2, cv2, s2 = _read_vec_op(ins, op_last, lw_b if is_sc else sz_d, rip)
                if not ok2:
                    return _make_trace_res(ok=False, stopped_reason="fault_fop", events=events, switches=switches, pinned=pinned, fault=(rip, cv2, s2), init_vals=init_vals, steps=step_i)
                n_lanes = 1 if is_sc else (sz_d // lw_b)
                rc = (cv1 & ~((1 << lw_mm) - 1)) if is_sc else 0
                _un = _f64_ftz if is_pd else _f32_ftz
                _pk = _pack_f64_ftz if is_pd else _pack_f32_ftz
                stem = bmn[:-2]
                has_s_mm = (
                    stem in ("min", "max")
                    and enable_sym
                    and (s1 is not None or s2 is not None)
                    and fp_minmax_sym_ops < 128
                )
                s_mm_lanes: list[z3.BitVecRef] = []
                can_s_mm = has_s_mm
                if has_s_mm:
                    fp_minmax_sym_ops += 1
                    _note_float_sym(s1)
                    _note_float_sym(s2)
                    sv1_mm = _bv_of(cv1, s1, sz_d * 8)
                    sv2_mm = _bv_of(cv2, s2, lw_mm if is_sc else (sz_d * 8))
                    pred_mm = 1 if stem == "min" else 14
                for li in range(n_lanes):
                    sh = li * lw_mm
                    f1, f2 = _un(cv1 >> sh), _un(cv2 >> sh)
                    if stem == "add":
                        lv = _pk(f1 + f2)
                    elif stem == "sub":
                        lv = _pk(f1 - f2)
                    elif stem == "mul":
                        lv = _pk(f1 * f2)
                    elif stem == "div":
                        if f2 != 0.0:
                            lv = _pk(f1 / f2)
                        elif is_pd:
                            lv = 0xFFF8000000000000 if f1 == 0.0 else (0xFFF0000000000000 if (math.copysign(1.0, f1) * math.copysign(1.0, f2)) < 0 else 0x7FF0000000000000)
                        else:
                            lv = 0xFFC00000 if f1 == 0.0 else (0xFF800000 if (math.copysign(1.0, f1) * math.copysign(1.0, f2)) < 0 else 0x7F800000)
                    elif stem == "min":
                        lv = ((cv1 >> sh) if f1 < f2 else (cv2 >> sh)) & ((1 << lw_mm) - 1)
                    else:
                        lv = ((cv1 >> sh) if f1 > f2 else (cv2 >> sh)) & ((1 << lw_mm) - 1)
                    rc |= lv << sh
                    if can_s_mm:
                        l1_mm = z3.Extract(sh + lw_mm - 1, sh, sv1_mm)
                        l2_mm = z3.Extract(sh + lw_mm - 1, sh, sv2_mm)
                        p_mm = _bv_cmp_float_pred_v16(l1_mm, l2_mm, pred_mm, is_pd)
                        if p_mm is None:
                            can_s_mm = False
                        else:
                            s_mm_lanes.append(z3.If(p_mm, l1_mm, l2_mm))
                if is_sc and can_s_mm and s_mm_lanes:
                    rs_mm: z3.BitVecRef | None = z3.Concat(z3.Extract(127, lw_mm, _bv_of(cv1, s1, 128)), s_mm_lanes[0])
                elif (not is_sc) and can_s_mm and len(s_mm_lanes) == n_lanes:
                    rs_mm = s_mm_lanes[0] if len(s_mm_lanes) == 1 else z3.Concat(*reversed(s_mm_lanes))
                else:
                    rs_mm = None
                _write_xmm_reg(ins, ops[0].reg, rc, rs_mm, preserve_hi128=(not is_vex))
                if track_xmm_prov:
                    rn_d = ins.reg_name(ops[0].reg)
                    idx_d = XMM_TABLE[rn_d] if rn_d in XMM_TABLE else YMM_TABLE[rn_d]
                    rn_1 = ins.reg_name(ops[1].reg if len(ops) >= 3 else ops[0].reg)
                    idx_1 = XMM_TABLE[rn_1] if rn_1 in XMM_TABLE else YMM_TABLE[rn_1]
                    p2_fa: list[tuple[int, int]] = []
                    if op_last.type == X86_OP_REG:
                        rn_2 = ins.reg_name(op_last.reg)
                        p2_fa = xmms_prov[XMM_TABLE[rn_2] if rn_2 in XMM_TABLE else YMM_TABLE[rn_2]]
                    else:
                        ea_fa = _compute_mem_ea(ins, op_last.mem)
                        if ea_fa is not None:
                            p2_fa = _prov_from_mem(ea_fa[0], lw_b if is_sc else sz_d, lw_b)
                    xmms_prov[idx_d] = _merge_prov(xmms_prov[idx_1], p2_fa)
                rip = next_rip
                continue

        # C7: Packed float<->int conversions (concrete + xmms_prov)
        if bmn in (
            "cvtdq2ps", "cvttps2dq", "cvtps2dq",
            "cvtdq2pd", "cvttpd2dq", "cvtpd2dq",
            "cvtps2pd", "cvtpd2ps",
        ) and len(ops) == 2 and ops[0].type == X86_OP_REG:
            is_vex_c = mn.startswith("v")
            sz_dc = ops[0].size
            if bmn in ("cvtdq2ps", "cvttps2dq", "cvtps2dq"):
                rlen_c = sz_dc
                prov_uc = 4
            elif bmn in ("cvtdq2pd", "cvtps2pd"):
                rlen_c = max(8, sz_dc // 2)
                prov_uc = 4
            else:
                rlen_c = 32 if ops[1].size == 32 else 16
                prov_uc = 8
            ok2_c, cv2_c, s2_c = _read_vec_op(ins, ops[1], rlen_c, rip)
            if not ok2_c:
                return _make_trace_res(
                    ok=False, stopped_reason="fault_cvt", events=events, switches=switches,
                    pinned=pinned, fault=(rip, cv2_c, s2_c), init_vals=init_vals, steps=step_i,
                )
            rc_c = 0
            if bmn == "cvtdq2ps":
                for li_c in range(sz_dc // 4):
                    u32 = (cv2_c >> (li_c * 32)) & 0xFFFFFFFF
                    si32 = (u32 - 0x100000000) if (u32 & 0x80000000) else u32
                    rc_c |= _pack_f32_ftz(float(si32)) << (li_c * 32)
            elif bmn in ("cvttps2dq", "cvtps2dq"):
                is_tr = "tt" in bmn
                for li_c in range(sz_dc // 4):
                    fv_c = _f32_ftz(cv2_c >> (li_c * 32))
                    if (not math.isfinite(fv_c)) or fv_c < -2147483648.0 or fv_c >= 2147483648.0:
                        ov_c = 0x80000000
                    else:
                        ov_c = (int(fv_c) if is_tr else int(round(fv_c))) & 0xFFFFFFFF
                    rc_c |= ov_c << (li_c * 32)
            elif bmn == "cvtdq2pd":
                for li_c in range(sz_dc // 8):
                    u32 = (cv2_c >> (li_c * 32)) & 0xFFFFFFFF
                    si32 = (u32 - 0x100000000) if (u32 & 0x80000000) else u32
                    rc_c |= _pack_f64_ftz(float(si32)) << (li_c * 64)
            elif bmn == "cvtps2pd":
                for li_c in range(sz_dc // 8):
                    fv_c = _f32_ftz(cv2_c >> (li_c * 32))
                    rc_c |= _pack_f64_ftz(fv_c) << (li_c * 64)
            elif bmn in ("cvttpd2dq", "cvtpd2dq"):
                is_tr = "tt" in bmn
                for li_c in range(rlen_c // 8):
                    fv_c = _f64_ftz(cv2_c >> (li_c * 64))
                    if (not math.isfinite(fv_c)) or fv_c < -2147483648.0 or fv_c >= 2147483648.0:
                        ov_c = 0x80000000
                    else:
                        ov_c = (int(fv_c) if is_tr else int(round(fv_c))) & 0xFFFFFFFF
                    rc_c |= ov_c << (li_c * 32)
            else:  # cvtpd2ps
                for li_c in range(rlen_c // 8):
                    fv_c = _f64_ftz(cv2_c >> (li_c * 64))
                    rc_c |= _pack_f32_ftz(fv_c) << (li_c * 32)
            _write_xmm_reg(ins, ops[0].reg, rc_c, None, preserve_hi128=(not is_vex_c))
            if track_xmm_prov:
                rn_dc = ins.reg_name(ops[0].reg)
                d_cvt = XMM_TABLE[rn_dc] if rn_dc in XMM_TABLE else YMM_TABLE[rn_dc]
                xmms_prov[d_cvt] = list(_prov_of_op(ins, ops[1], rlen_c, prov_uc))
            rip = next_rip
            continue

        # C7: vshufpd / shufpd (concrete + sym + xmms_prov)
        if mn in ("vshufpd", "shufpd") and len(ops) >= 3 and ops[0].type == X86_OP_REG:
            is_vex_sp = mn.startswith("v")
            sz_dsp = ops[0].size
            op_a_sp = ops[1] if is_vex_sp else ops[0]
            op_b_sp = ops[2] if is_vex_sp else ops[1]
            ok1_sp, c1_sp, s1_sp = _read_vec_op(ins, op_a_sp, sz_dsp, rip)
            if not ok1_sp:
                return _make_trace_res(ok=False, stopped_reason="fault_shuf", events=events, switches=switches, pinned=pinned, fault=(rip, c1_sp, s1_sp), init_vals=init_vals, steps=step_i)
            ok2_sp, c2_sp, s2_sp = _read_vec_op(ins, op_b_sp, sz_dsp, rip)
            if not ok2_sp:
                return _make_trace_res(ok=False, stopped_reason="fault_shuf", events=events, switches=switches, pinned=pinned, fault=(rip, c2_sp, s2_sp), init_vals=init_vals, steps=step_i)
            imm_sp = int(ops[-1].imm) & 0xFF
            has_s_sp = enable_sym and (s1_sp is not None or s2_sp is not None)
            sv1_sp = _bv_of(c1_sp, s1_sp, sz_dsp * 8) if has_s_sp else None
            sv2_sp = _bv_of(c2_sp, s2_sp, sz_dsp * 8) if has_s_sp else None
            rc_sp = 0
            s_lanes_sp: list[z3.BitVecRef] = []
            for b128_sp in range(max(1, sz_dsp // 16)):
                bo_sp = b128_sp * 2
                sel0 = (imm_sp >> (b128_sp * 2)) & 1
                sel1 = (imm_sp >> (b128_sp * 2 + 1)) & 1
                si0 = bo_sp + sel0
                si1 = bo_sp + sel1
                rc_sp |= ((c1_sp >> (si0 * 64)) & 0xFFFFFFFFFFFFFFFF) << (bo_sp * 64)
                rc_sp |= ((c2_sp >> (si1 * 64)) & 0xFFFFFFFFFFFFFFFF) << ((bo_sp + 1) * 64)
                if has_s_sp and sv1_sp is not None and sv2_sp is not None:
                    s_lanes_sp.append(z3.Extract(si0 * 64 + 63, si0 * 64, sv1_sp))
                    s_lanes_sp.append(z3.Extract(si1 * 64 + 63, si1 * 64, sv2_sp))
            rs_sp = z3.Concat(*reversed(s_lanes_sp)) if (has_s_sp and s_lanes_sp) else None
            _write_xmm_reg(ins, ops[0].reg, rc_sp, rs_sp, preserve_hi128=(not is_vex_sp))
            if track_xmm_prov:
                rn_dsp = ins.reg_name(ops[0].reg)
                d_sp = XMM_TABLE[rn_dsp] if rn_dsp in XMM_TABLE else YMM_TABLE[rn_dsp]
                xmms_prov[d_sp] = _merge_prov(_prov_of_op(ins, op_a_sp, sz_dsp, 8), _prov_of_op(ins, op_b_sp, sz_dsp, 8))
            rip = next_rip
            continue

        # C7: vpinsr* / pinsr* (concrete + sym + xmms_prov)
        if bmn in ("pinsrb", "pinsrw", "pinsrd", "pinsrq") and len(ops) >= 3 and ops[0].type == X86_OP_REG:
            is_vex_pi = mn.startswith("v")
            lw_b_pi = {"pinsrb": 1, "pinsrw": 2, "pinsrd": 4, "pinsrq": 8}[bmn]
            lw_pi = lw_b_pi * 8
            n_lanes_pi = 16 // lw_b_pi
            op_v_pi = ops[1] if is_vex_pi else ops[0]
            op_s_pi = ops[2] if is_vex_pi else ops[1]
            idx_pi = int(ops[-1].imm) & (n_lanes_pi - 1)
            c1_pi, s1_pi = _read_xmm_reg(ins, op_v_pi.reg)
            if op_s_pi.type == X86_OP_REG:
                c2_pi, s2_pi, _ = _read_gpr(ins.reg_name(op_s_pi.reg))
            elif op_s_pi.type == X86_OP_MEM:
                ea_pi = _compute_mem_ea(ins, op_s_pi.mem)
                if ea_pi is None:
                    return _make_trace_res(ok=False, stopped_reason="fault_pinsr", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                ok2_pi, c2_pi, s2_pi = _read_mem(ea_pi[0], lw_b_pi, ea_pi[1], rip)
                if not ok2_pi:
                    return _make_trace_res(ok=False, stopped_reason="fault_pinsr", events=events, switches=switches, pinned=pinned, fault=(rip, c2_pi, ea_pi[1]), init_vals=init_vals, steps=step_i)
            else:
                c2_pi, s2_pi = 0, None
            lmask_pi = (1 << lw_pi) - 1
            val_pi = c2_pi & lmask_pi
            rc_pi = (c1_pi & ((1 << 128) - 1) & ~(lmask_pi << (idx_pi * lw_pi))) | (val_pi << (idx_pi * lw_pi))
            has_s_pi = enable_sym and (s1_pi is not None or s2_pi is not None)
            rs_pi = None
            if has_s_pi:
                sv1_pi = _bv_of(c1_pi, s1_pi, 128)
                sv2_pi = _bv_of(val_pi, s2_pi, lw_pi)
                lanes_pi = [
                    (sv2_pi if li_p == idx_pi else z3.Extract(li_p * lw_pi + lw_pi - 1, li_p * lw_pi, sv1_pi))
                    for li_p in range(n_lanes_pi)
                ]
                rs_pi = z3.Concat(*reversed(lanes_pi))
            _write_xmm_reg(ins, ops[0].reg, rc_pi, rs_pi, preserve_hi128=(not is_vex_pi))
            if track_xmm_prov:
                rn_dpi = ins.reg_name(ops[0].reg)
                d_pi = XMM_TABLE[rn_dpi] if rn_dpi in XMM_TABLE else YMM_TABLE[rn_dpi]
                xmms_prov[d_pi] = _merge_prov(_prov_of_op(ins, op_v_pi, 16, lw_b_pi), _prov_of_op(ins, op_s_pi, lw_b_pi, lw_b_pi))
            rip = next_rip
            continue

        # C7: vpmovsx* / vpmovzx* (concrete + sym + xmms_prov)
        if bmn in (
            "pmovsxbw", "pmovsxbd", "pmovsxbq", "pmovsxwd", "pmovsxwq", "pmovsxdq",
            "pmovzxbw", "pmovzxbd", "pmovzxbq", "pmovzxwd", "pmovzxwq", "pmovzxdq",
        ) and len(ops) == 2 and ops[0].type == X86_OP_REG:
            is_vex_px = mn.startswith("v")
            is_sx_px = "sx" in bmn
            sz_d_px = ops[0].size
            _wmap_px = {"b": 1, "w": 2, "d": 4, "q": 8}
            sw_b_px = _wmap_px[bmn[-2]]
            dw_b_px = _wmap_px[bmn[-1]]
            sw_bits_px = sw_b_px * 8
            dw_bits_px = dw_b_px * 8
            n_lanes_px = sz_d_px // dw_b_px
            mem_sz_px = n_lanes_px * sw_b_px
            ok2_px, c2_px, s2_px = _read_vec_op(ins, ops[1], mem_sz_px, rip)
            if not ok2_px:
                return _make_trace_res(ok=False, stopped_reason="fault_pmovx", events=events, switches=switches, pinned=pinned, fault=(rip, c2_px, s2_px), init_vals=init_vals, steps=step_i)
            smask_px = (1 << sw_bits_px) - 1
            ext_hi_px = ((1 << dw_bits_px) - 1) ^ smask_px
            rc_px = 0
            for li_x in range(n_lanes_px):
                uv_x = (c2_px >> (li_x * sw_bits_px)) & smask_px
                if is_sx_px and (uv_x & (1 << (sw_bits_px - 1))):
                    uv_x |= ext_hi_px
                rc_px |= uv_x << (li_x * dw_bits_px)
            rs_px = None
            if enable_sym and s2_px is not None:
                sv2_px = _bv_of(c2_px, s2_px, mem_sz_px * 8)
                lanes_px = [
                    (z3.SignExt if is_sx_px else z3.ZeroExt)(
                        dw_bits_px - sw_bits_px,
                        z3.Extract(li_x * sw_bits_px + sw_bits_px - 1, li_x * sw_bits_px, sv2_px),
                    )
                    for li_x in range(n_lanes_px)
                ]
                rs_px = z3.Concat(*reversed(lanes_px))
            _write_xmm_reg(ins, ops[0].reg, rc_px, rs_px, preserve_hi128=(not is_vex_px))
            if track_xmm_prov:
                rn_dpx = ins.reg_name(ops[0].reg)
                d_px = XMM_TABLE[rn_dpx] if rn_dpx in XMM_TABLE else YMM_TABLE[rn_dpx]
                xmms_prov[d_px] = list(_prov_of_op(ins, ops[1], mem_sz_px, sw_b_px))
            rip = next_rip
            continue

        # C7: Packed integer shifts (concrete + imm sym + xmms_prov)
        if bmn in ("psraw", "psrad", "psrlw", "psrld", "psrlq", "psllw", "pslld", "psllq") and len(ops) in (2, 3) and ops[0].type == X86_OP_REG:
            is_vex_sh = mn.startswith("v")
            sz_d_sh = ops[0].size
            lw_b_sh = {"w": 2, "d": 4, "q": 8}[bmn[-1]]
            lw_sh = lw_b_sh * 8
            lmask_sh = (1 << lw_sh) - 1
            n_lanes_sh = sz_d_sh // lw_b_sh
            op_v_sh = ops[1] if (is_vex_sh and len(ops) == 3) else ops[0]
            op_c_sh = ops[-1]
            c1_sh, s1_sh = _read_xmm_reg(ins, op_v_sh.reg)
            if op_c_sh.type == X86_OP_IMM:
                cnt_sh = int(op_c_sh.imm) & 0xFF
            else:
                okc_sh, c2_sh, s2_sh = _read_vec_op(ins, op_c_sh, 16, rip)
                if not okc_sh:
                    return _make_trace_res(ok=False, stopped_reason="fault_pshift", events=events, switches=switches, pinned=pinned, fault=(rip, c2_sh, s2_sh), init_vals=init_vals, steps=step_i)
                cnt_sh = c2_sh & 0xFFFFFFFFFFFFFFFF
            rc_sh = 0
            s_lanes_sh: list[z3.BitVecRef] = []
            use_sym_sh = enable_sym and (s1_sh is not None) and (op_c_sh.type == X86_OP_IMM)
            sv1_sh = _bv_of(c1_sh, s1_sh, sz_d_sh * 8) if use_sym_sh else None
            is_ar_sh = bmn.startswith("psra")
            is_rl_sh = bmn.startswith("psrl")
            for li_s in range(n_lanes_sh):
                uv_s = (c1_sh >> (li_s * lw_sh)) & lmask_sh
                if cnt_sh >= lw_sh:
                    out_l_s = lmask_sh if (is_ar_sh and (uv_s & (1 << (lw_sh - 1)))) else 0
                elif is_ar_sh:
                    su_s = (uv_s - (1 << lw_sh)) if (uv_s & (1 << (lw_sh - 1))) else uv_s
                    out_l_s = (su_s >> cnt_sh) & lmask_sh
                elif is_rl_sh:
                    out_l_s = uv_s >> cnt_sh
                else:
                    out_l_s = (uv_s << cnt_sh) & lmask_sh
                rc_sh |= out_l_s << (li_s * lw_sh)
                if sv1_sh is not None:
                    el_s = z3.Extract(li_s * lw_sh + lw_sh - 1, li_s * lw_sh, sv1_sh)
                    if cnt_sh >= lw_sh:
                        if is_ar_sh:
                            s_lanes_sh.append(z3.If(z3.Extract(lw_sh - 1, lw_sh - 1, el_s) == 1, z3.BitVecVal(lmask_sh, lw_sh), z3.BitVecVal(0, lw_sh)))
                        else:
                            s_lanes_sh.append(z3.BitVecVal(0, lw_sh))
                    elif is_ar_sh:
                        s_lanes_sh.append(el_s >> cnt_sh)
                    elif is_rl_sh:
                        s_lanes_sh.append(z3.LShR(el_s, cnt_sh))
                    else:
                        s_lanes_sh.append(el_s << cnt_sh)
            rs_sh = z3.Concat(*reversed(s_lanes_sh)) if (sv1_sh is not None and s_lanes_sh) else None
            _write_xmm_reg(ins, ops[0].reg, rc_sh, rs_sh, preserve_hi128=(not is_vex_sh))
            if track_xmm_prov:
                rn_dsh = ins.reg_name(ops[0].reg)
                d_sh = XMM_TABLE[rn_dsh] if rn_dsh in XMM_TABLE else YMM_TABLE[rn_dsh]
                xmms_prov[d_sh] = _merge_prov(
                    _prov_of_op(ins, op_v_sh, sz_d_sh, lw_b_sh),
                    *([_prov_of_op(ins, op_c_sh, 8, 8)] if op_c_sh.type != X86_OP_IMM else []),
                )
            rip = next_rip
            continue

        # C7: Packed integer unpacks (concrete + sym + xmms_prov)
        if bmn in (
            "punpcklbw", "punpckhbw", "punpcklwd", "punpckhwd",
            "punpckldq", "punpckhdq", "punpcklqdq", "punpckhqdq",
        ) and len(ops) in (2, 3) and ops[0].type == X86_OP_REG:
            is_vex_up = mn.startswith("v")
            sz_d_up = ops[0].size
            is_hi_up = "punpckh" in bmn
            lw_b_up = {"bw": 1, "wd": 2, "dq": 4, "qdq": 8}[bmn[7:]]
            lw_up = lw_b_up * 8
            lmask_up = (1 << lw_up) - 1
            lanes_per_128 = 16 // lw_b_up
            per_half_up = lanes_per_128 // 2
            op_a_up = ops[1] if (is_vex_up and len(ops) == 3) else ops[0]
            op_b_up = ops[-1]
            c1_up, s1_up = _read_xmm_reg(ins, op_a_up.reg)
            ok2_up, c2_up, s2_up = _read_vec_op(ins, op_b_up, sz_d_up, rip)
            if not ok2_up:
                return _make_trace_res(ok=False, stopped_reason="fault_punpck", events=events, switches=switches, pinned=pinned, fault=(rip, c2_up, s2_up), init_vals=init_vals, steps=step_i)
            has_s_up = enable_sym and (s1_up is not None or s2_up is not None)
            sv1_up = _bv_of(c1_up, s1_up, sz_d_up * 8) if has_s_up else None
            sv2_up = _bv_of(c2_up, s2_up, sz_d_up * 8) if has_s_up else None
            rc_up = 0
            s_lanes_up: list[z3.BitVecRef] = []
            for b128_u in range(max(1, sz_d_up // 16)):
                base_u = b128_u * lanes_per_128
                src_base_u = base_u + (per_half_up if is_hi_up else 0)
                for k_u in range(per_half_up):
                    si_u2 = src_base_u + k_u
                    di_u = base_u + 2 * k_u
                    rc_up |= ((c1_up >> (si_u2 * lw_up)) & lmask_up) << (di_u * lw_up)
                    rc_up |= ((c2_up >> (si_u2 * lw_up)) & lmask_up) << ((di_u + 1) * lw_up)
                    if has_s_up and sv1_up is not None and sv2_up is not None:
                        s_lanes_up.append(z3.Extract(si_u2 * lw_up + lw_up - 1, si_u2 * lw_up, sv1_up))
                        s_lanes_up.append(z3.Extract(si_u2 * lw_up + lw_up - 1, si_u2 * lw_up, sv2_up))
            rs_up = z3.Concat(*reversed(s_lanes_up)) if (has_s_up and s_lanes_up) else None
            _write_xmm_reg(ins, ops[0].reg, rc_up, rs_up, preserve_hi128=(not is_vex_up))
            if track_xmm_prov:
                rn_dup = ins.reg_name(ops[0].reg)
                d_up = XMM_TABLE[rn_dup] if rn_dup in XMM_TABLE else YMM_TABLE[rn_dup]
                xmms_prov[d_up] = _merge_prov(_prov_of_op(ins, op_a_up, sz_d_up, lw_b_up), _prov_of_op(ins, op_b_up, sz_d_up, lw_b_up))
            rip = next_rip
            continue

        # C7: Packed integer ALU (padd/psub/pmull/pmin/pmax: concrete + sym + xmms_prov)
        if bmn in (
            "paddb", "paddw", "paddd", "paddq",
            "psubb", "psubw", "psubd", "psubq",
            "pmullw", "pmulld",
            "pminsb", "pmaxsb", "pminsw", "pmaxsw", "pminsd", "pmaxsd",
            "pminub", "pmaxub", "pminuw", "pmaxuw", "pminud", "pmaxud",
        ) and len(ops) in (2, 3) and ops[0].type == X86_OP_REG:
            is_vex_pa = mn.startswith("v")
            sz_d_pa = ops[0].size
            lw_b_pa = {"b": 1, "w": 2, "d": 4, "q": 8}[bmn[-1]]
            lw_pa = lw_b_pa * 8
            lmask_pa = (1 << lw_pa) - 1
            sbit_pa = 1 << (lw_pa - 1)
            n_lanes_pa = sz_d_pa // lw_b_pa
            op_a_pa = ops[1] if (is_vex_pa and len(ops) == 3) else ops[0]
            op_b_pa = ops[-1]
            c1_pa, s1_pa = _read_xmm_reg(ins, op_a_pa.reg)
            ok2_pa, c2_pa, s2_pa = _read_vec_op(ins, op_b_pa, sz_d_pa, rip)
            if not ok2_pa:
                return _make_trace_res(ok=False, stopped_reason="fault_palu", events=events, switches=switches, pinned=pinned, fault=(rip, c2_pa, s2_pa), init_vals=init_vals, steps=step_i)
            has_s_pa = enable_sym and (s1_pa is not None or s2_pa is not None)
            sv1_pa = _bv_of(c1_pa, s1_pa, sz_d_pa * 8) if has_s_pa else None
            sv2_pa = _bv_of(c2_pa, s2_pa, sz_d_pa * 8) if has_s_pa else None
            rc_pa = 0
            s_lanes_pa: list[z3.BitVecRef] = []
            for li_a in range(n_lanes_pa):
                u1_a = (c1_pa >> (li_a * lw_pa)) & lmask_pa
                u2_a = (c2_pa >> (li_a * lw_pa)) & lmask_pa
                if bmn.startswith("padd"):
                    ov_a = (u1_a + u2_a) & lmask_pa
                elif bmn.startswith("psub"):
                    ov_a = (u1_a - u2_a) & lmask_pa
                elif bmn.startswith("pmul"):
                    ov_a = (u1_a * u2_a) & lmask_pa
                elif "pminu" in bmn:
                    ov_a = u1_a if u1_a < u2_a else u2_a
                elif "pmaxu" in bmn:
                    ov_a = u1_a if u1_a > u2_a else u2_a
                else:
                    su1_a = (u1_a - (1 << lw_pa)) if (u1_a & sbit_pa) else u1_a
                    su2_a = (u2_a - (1 << lw_pa)) if (u2_a & sbit_pa) else u2_a
                    if "pmins" in bmn:
                        ov_a = u1_a if su1_a < su2_a else u2_a
                    else:
                        ov_a = u1_a if su1_a > su2_a else u2_a
                rc_pa |= ov_a << (li_a * lw_pa)
                if has_s_pa and sv1_pa is not None and sv2_pa is not None:
                    e1_a = z3.Extract(li_a * lw_pa + lw_pa - 1, li_a * lw_pa, sv1_pa)
                    e2_a = z3.Extract(li_a * lw_pa + lw_pa - 1, li_a * lw_pa, sv2_pa)
                    if bmn.startswith("padd"):
                        s_lanes_pa.append(e1_a + e2_a)
                    elif bmn.startswith("psub"):
                        s_lanes_pa.append(e1_a - e2_a)
                    elif bmn.startswith("pmul"):
                        s_lanes_pa.append(e1_a * e2_a)
                    elif "pminu" in bmn:
                        s_lanes_pa.append(z3.If(z3.ULT(e1_a, e2_a), e1_a, e2_a))
                    elif "pmaxu" in bmn:
                        s_lanes_pa.append(z3.If(z3.UGT(e1_a, e2_a), e1_a, e2_a))
                    elif "pmins" in bmn:
                        s_lanes_pa.append(z3.If(e1_a < e2_a, e1_a, e2_a))
                    else:
                        s_lanes_pa.append(z3.If(e1_a > e2_a, e1_a, e2_a))
            rs_pa = z3.Concat(*reversed(s_lanes_pa)) if (has_s_pa and s_lanes_pa) else None
            _write_xmm_reg(ins, ops[0].reg, rc_pa, rs_pa, preserve_hi128=(not is_vex_pa))
            if track_xmm_prov:
                rn_dpa = ins.reg_name(ops[0].reg)
                d_pa = XMM_TABLE[rn_dpa] if rn_dpa in XMM_TABLE else YMM_TABLE[rn_dpa]
                if bmn.startswith("psub") and op_a_pa.type == X86_OP_REG and op_b_pa.type == X86_OP_REG and op_a_pa.reg == op_b_pa.reg:
                    xmms_prov[d_pa] = []
                else:
                    xmms_prov[d_pa] = _merge_prov(_prov_of_op(ins, op_a_pa, sz_d_pa, lw_b_pa), _prov_of_op(ins, op_b_pa, sz_d_pa, lw_b_pa))
            rip = next_rip
            continue

        if mn in ("vpmaddwd", "pmaddwd") and len(ops) in (2, 3) and ops[0].type == X86_OP_REG:
            is_vex_m = mn.startswith("v")
            sz_m = ops[0].size
            nb_m = sz_m * 8
            cv1_m, sv1_m = _read_xmm_reg(ins, ops[1].reg if is_vex_m else ops[0].reg)
            ok2_m, cv2_m, sv2_m = _read_vec_op(ins, ops[2] if is_vex_m else ops[1], sz_m, rip)
            if not ok2_m:
                return _make_trace_res(ok=False, stopped_reason="fault_palu", events=events, switches=switches, pinned=pinned, fault=(rip, cv2_m, sv2_m), init_vals=init_vals, steps=step_i)
            rc_m = 0
            n32_m = sz_m // 4
            for di_m in range(n32_m):
                a0_m = (cv1_m >> (di_m * 32)) & 0xFFFF
                a1_m = (cv1_m >> (di_m * 32 + 16)) & 0xFFFF
                b0_m = (cv2_m >> (di_m * 32)) & 0xFFFF
                b1_m = (cv2_m >> (di_m * 32 + 16)) & 0xFFFF
                if a0_m & 0x8000: a0_m -= 0x10000
                if a1_m & 0x8000: a1_m -= 0x10000
                if b0_m & 0x8000: b0_m -= 0x10000
                if b1_m & 0x8000: b1_m -= 0x10000
                d_val_m = (a0_m * b0_m + a1_m * b1_m) & 0xFFFFFFFF
                rc_m |= (d_val_m << (di_m * 32))
            rs_m = None
            if enable_sym and (sv1_m is not None or sv2_m is not None):
                s1_m = _bv_of(cv1_m, sv1_m, nb_m)
                s2_m = _bv_of(cv2_m, sv2_m, nb_m)
                lanes_m = []
                for di_m in range(n32_m):
                    sa0 = z3.SignExt(16, z3.Extract(di_m * 32 + 15, di_m * 32, s1_m))
                    sa1 = z3.SignExt(16, z3.Extract(di_m * 32 + 31, di_m * 32 + 16, s1_m))
                    sb0 = z3.SignExt(16, z3.Extract(di_m * 32 + 15, di_m * 32, s2_m))
                    sb1 = z3.SignExt(16, z3.Extract(di_m * 32 + 31, di_m * 32 + 16, s2_m))
                    lanes_m.append((sa0 * sb0) + (sa1 * sb1))
                rs_m = z3.Concat(*reversed(lanes_m))
            _write_xmm_reg(ins, ops[0].reg, rc_m, rs_m, preserve_hi128=(not is_vex_m))
            rip = next_rip
            continue

        if mn in ("vpalignr", "palignr") and len(ops) in (3, 4) and ops[0].type == X86_OP_REG and ops[-1].type == X86_OP_IMM:
            is_vex_a = mn.startswith("v")
            sz_a = ops[0].size
            nb_a = sz_a * 8
            imm_a = int(ops[-1].imm) & 0xFF
            cv1_a, sv1_a = _read_xmm_reg(ins, ops[1].reg if is_vex_a else ops[0].reg)
            ok2_a, cv2_a, sv2_a = _read_vec_op(ins, ops[2] if is_vex_a else ops[1], sz_a, rip)
            if not ok2_a:
                return _make_trace_res(ok=False, stopped_reason="fault_shuf", events=events, switches=switches, pinned=pinned, fault=(rip, cv2_a, sv2_a), init_vals=init_vals, steps=step_i)
            n_lanes_a = 2 if sz_a == 32 else 1
            rc_a = 0
            mask128 = (1 << 128) - 1
            for li_a in range(n_lanes_a):
                sh_b = li_a * 128
                c1_l = (cv1_a >> sh_b) & mask128
                c2_l = (cv2_a >> sh_b) & mask128
                if imm_a < 32:
                    comb_l = (c1_l << 128) | c2_l
                    lane_v = (comb_l >> (imm_a * 8)) & mask128
                else:
                    lane_v = 0
                rc_a |= (lane_v << sh_b)
            rs_a = None
            if enable_sym and (sv1_a is not None or sv2_a is not None):
                s1_a = _bv_of(cv1_a, sv1_a, nb_a)
                s2_a = _bv_of(cv2_a, sv2_a, nb_a)
                slanes_a = []
                for li_a in range(n_lanes_a):
                    if imm_a >= 32:
                        slanes_a.append(_bv_val_v22(0, 128))
                    else:
                        lo_b = li_a * 128
                        comb_s = z3.Concat(z3.Extract(lo_b + 127, lo_b, s1_a), z3.Extract(lo_b + 127, lo_b, s2_a))
                        slanes_a.append(z3.Extract(imm_a * 8 + 127, imm_a * 8, comb_s))
                rs_a = slanes_a[0] if len(slanes_a) == 1 else z3.Concat(*reversed(slanes_a))
            _write_xmm_reg(ins, ops[0].reg, rc_a, rs_a, preserve_hi128=(not is_vex_a))
            rip = next_rip
            continue

        if mn == "insertq" and len(ops) in (2, 4) and ops[0].type == X86_OP_REG:
            cv1_q, sv1_q = _read_xmm_reg(ins, ops[0].reg)
            cv2_q, sv2_q = _read_xmm_reg(ins, ops[1].reg)
            if len(ops) == 4 and ops[2].type == X86_OP_IMM and ops[3].type == X86_OP_IMM:
                len_q = int(ops[2].imm) & 0x3F
                idx_q = int(ops[3].imm) & 0x3F
            else:
                s_hi_q = (cv2_q >> 64) & 0xFFFFFFFFFFFFFFFF
                len_q = s_hi_q & 0x3F
                idx_q = (s_hi_q >> 8) & 0x3F
            d_lo_q = cv1_q & 0xFFFFFFFFFFFFFFFF
            d_hi_q = (cv1_q >> 64) & 0xFFFFFFFFFFFFFFFF
            s_lo_q = cv2_q & 0xFFFFFFFFFFFFFFFF
            mask_q = 0xFFFFFFFFFFFFFFFF if len_q == 0 else ((1 << len_q) - 1)
            new_lo_q = (d_lo_q & (~((mask_q << idx_q) & 0xFFFFFFFFFFFFFFFF))) | (((s_lo_q & mask_q) << idx_q) & 0xFFFFFFFFFFFFFFFF)
            rc_q = (d_hi_q << 64) | new_lo_q
            rs_q = None
            if enable_sym and (sv1_q is not None or sv2_q is not None) and len(ops) == 4:
                s1_q = _bv_of(cv1_q, sv1_q, 128)
                s2_q = _bv_of(cv2_q, sv2_q, 128)
                s_dhi = z3.Extract(127, 64, s1_q)
                s_dlo = z3.Extract(63, 0, s1_q)
                s_slo = z3.Extract(63, 0, s2_q)
                m_sh = (mask_q << idx_q) & 0xFFFFFFFFFFFFFFFF
                new_slo = (s_dlo & _bv_val_v22((~m_sh) & 0xFFFFFFFFFFFFFFFF, 64)) | (((s_slo & _bv_val_v22(mask_q, 64)) << idx_q))
                rs_q = z3.Concat(s_dhi, new_slo)
            _write_xmm_reg(ins, ops[0].reg, rc_q, rs_q, preserve_hi128=True)
            rip = next_rip
            continue

        # Generic non-halting SIMD-with-memory fallback: validate mem operands, clear sym taint, keep stepping
        if ops and ops[0].type == X86_OP_REG and mn.startswith(
            ("v", "mov", "p", "cvt", "ucomi", "comi", "shuf", "unpck", "add", "sub", "mul", "div", "min", "max", "sqrt", "rsqrt", "rcp", "and", "or", "xor")
        ):
            rn0 = ins.reg_name(ops[0].reg)
            if (rn0 in XMM_TABLE or rn0 in YMM_TABLE) and ("ucomi" not in mn and "comi" not in mn and "ptest" not in mn and "vtest" not in mn):
                for op_k in ops[1:]:
                    if op_k.type == X86_OP_MEM:
                        ea_res = _compute_mem_ea(ins, op_k.mem)
                        if ea_res is None:
                            return _make_trace_res(ok=False, stopped_reason="fault_simd_fb", events=events, switches=switches, pinned=pinned, init_vals=init_vals, steps=step_i)
                        ok_r, fva, _ = _read_mem(ea_res[0], max(1, op_k.size), ea_res[1], rip)
                        if not ok_r:
                            return _make_trace_res(ok=False, stopped_reason="fault_simd_fb", events=events, switches=switches, pinned=pinned, fault=(rip, fva, ea_res[1]), init_vals=init_vals, steps=step_i)
                fb_provs: list[list[tuple[Any, ...]]] = []
                if track_xmm_prov:
                    if not mn.startswith("v"):
                        fb_provs.append(xmms_prov[XMM_TABLE[rn0] if rn0 in XMM_TABLE else YMM_TABLE[rn0]])
                    for op_k in ops[1:]:
                        if op_k.type == X86_OP_REG:
                            rnk = ins.reg_name(op_k.reg)
                            if rnk in XMM_TABLE or rnk in YMM_TABLE:
                                fb_provs.append(xmms_prov[XMM_TABLE[rnk] if rnk in XMM_TABLE else YMM_TABLE[rnk]])
                            elif rnk in GPR_TABLE:
                                fb_provs.append(gprs_prov.get(GPR_TABLE[rnk][0], []))
                        elif op_k.type == X86_OP_MEM and op_k.mem.segment == 0:
                            ea_fb = _compute_mem_ea(ins, op_k.mem)
                            if ea_fb is not None:
                                fb_provs.append(_prov_from_mem(ea_fb[0], max(1, op_k.size), min(8, max(1, op_k.size))))
                _write_xmm_reg(ins, ops[0].reg, 0, None, preserve_hi128=(not mn.startswith("v")))
                if track_xmm_prov:
                    d_fb = XMM_TABLE[rn0] if rn0 in XMM_TABLE else YMM_TABLE[rn0]
                    xmms_prov[d_fb] = _merge_prov(*fb_provs) if fb_provs else []
                rip = next_rip
                continue

        return _make_trace_res(
            ok=False, stopped_reason=f"unmodeled:{mn}", events=events, switches=switches,
            pinned=pinned, init_vals=init_vals, steps=step_i,
        )

    return _make_trace_res(
        ok=False, stopped_reason="step_limit", events=events, switches=switches,
        pinned=pinned, init_vals=init_vals, steps=max_steps,
    )

def _gen_owm_baseline_bytes_v19(ow_mask_full: int, ow_len: int, ord_k: int) -> bytes:
    """Generate deterministic baseline `out_write` bytes matching `win64_sandbox_v4.cpp` modes `0..5`."""
    wlen = max(1, min(2048, int(ow_len)))
    owm_mode = (int(ow_mask_full) >> 8) & 0x7
    buf = bytearray(wlen)
    if owm_mode == 1:
        off = 0
        q = 0
        while off + 8 <= wlen:
            struct.pack_into("<Q", buf, off, _out_ptrs_m1()[(ord_k + q) & 3])
            off += 8
            q += 1
        for k_t in range(off, wlen):
            buf[k_t] = 0x01
    elif owm_mode == 2:
        off = 0
        q = 0
        while off + 4 <= wlen:
            struct.pack_into("<I", buf, off, ((ord_k + q) % 3) + 1)
            off += 4
            q += 1
        for k_t in range(off, wlen):
            buf[k_t] = 0x01
    elif owm_mode == 3:
        if wlen >= 16:
            off = 0
            while off < wlen:
                if off + 16 <= wlen:
                    struct.pack_into("<IIQ", buf, off, 1 + (ord_k & 1), 2, (get_heap_base() + 0x18200))
                    off += 16
                elif off + 4 <= wlen:
                    struct.pack_into("<I", buf, off, 2)
                    off += 4
                else:
                    buf[off] = 0x01
                    off += 1
        elif wlen == 8:
            struct.pack_into("<Q", buf, 0, (get_heap_base() + 0x18200))
        else:
            off = 0
            while off + 4 <= wlen:
                struct.pack_into("<I", buf, off, 2)
                off += 4
            for k_t in range(off, wlen):
                buf[k_t] = 0x01
    elif owm_mode == 4:
        pass
    elif owm_mode == 5:
        off = 0
        q = 0
        while off + 4 <= wlen:
            struct.pack_into("<I", buf, off, _OUT_FLOATS_M5[(ord_k + q) & 3])
            off += 4
            q += 1
        for k_t in range(off, wlen):
            buf[k_t] = 0x01
    else:
        for k_t in range(wlen):
            v = ((ord_k + 1) * 0x29 + k_t * 0x13 + 0x5A) & 0xFF
            buf[k_t] = 0x5A if v == 0 else v
    return bytes(buf)

def _model_to_case_spec(
    model: z3.ModelRef,
    init_vals: dict[str, int],
    parent_spec: dict[str, Any],
    c_item: dict[str, Any],
    ow_base_bytes: dict[tuple[str, int], bytes] | None = None,
) -> dict[str, Any] | None:
    """Convert minimal Z3 model changes relative to `init_vals` into a sparse overlay spec."""
    changed_ao: dict[str, int] = {}
    changed_xo: dict[str, str] = {}
    mem_bytes: dict[int, int] = {}
    mk_cr: dict[str, dict[int, int]] = {}
    mk_cx: dict[str, dict[int, bytes]] = {}
    mk_ow: dict[str, dict[tuple[int, int], int]] = {}

    for decl in model.decls():
        vn = decl.name()
        if vn not in init_vals:
            continue
        mv = model[decl]
        if not isinstance(mv, z3.BitVecNumRef):
            continue
        iv = mv.as_long()
        if init_vals[vn] == iv:
            continue
        if vn.startswith("a|"):
            changed_ao[vn.split("|", 1)[1]] = iv
        elif vn.startswith("x|"):
            changed_xo[vn.split("|", 1)[1]] = (iv & ((1 << 128) - 1)).to_bytes(16, "little").hex()
        elif vn.startswith("m|"):
            va = int(vn.split("|", 1)[1], 16)
            if get_cov_va() <= va < get_cov_va() + V22_COV_BYTES:
                continue
            mem_bytes[va] = iv & 0xFF
        elif vn.startswith("cr|"):
            _, mk_k, ord_s = vn.split("|", 2)
            mk_cr.setdefault(mk_k, {})[int(ord_s)] = iv & 0xFFFFFFFFFFFFFFFF
        elif vn.startswith("cx|"):
            _, mk_k, ord_s = vn.split("|", 2)
            mk_cx.setdefault(mk_k, {})[int(ord_s)] = (iv & ((1 << 128) - 1)).to_bytes(16, "little")
        elif vn.startswith("ow|"):
            _, mk_k, ord_s, off_s = vn.split("|", 3)
            mk_ow.setdefault(mk_k, {})[(int(ord_s), int(off_s))] = iv & 0xFF

    if not (changed_ao or changed_xo or mem_bytes or mk_cr or mk_cx or mk_ow):
        return None

    spec = _clone_case_spec_v19(parent_spec)
    if changed_ao:
        ao = dict(spec.get("v9_ao") or spec.get("v8_ao") or {})
        ao.update(changed_ao)
        spec["v9_ao"] = ao
        spec.pop("v8_ao", None)
    if changed_xo:
        xo = dict(spec.get("v9_xo") or spec.get("v8_xo") or {})
        xo.update(changed_xo)
        spec["v9_xo"] = xo
        spec.pop("v8_xo", None)
    if mem_bytes:
        tw = list(spec.get("v9_tw") or spec.get("v8_tw") or [])
        sorted_vas = sorted(mem_bytes)
        run_va = sorted_vas[0]
        run_bs = bytearray([mem_bytes[run_va]])
        for va in sorted_vas[1:]:
            if va == run_va + len(run_bs):
                run_bs.append(mem_bytes[va])
            else:
                tw.append([int(run_va), bytes(run_bs).hex()])
                run_va = va
                run_bs = bytearray([mem_bytes[va]])
        tw.append([int(run_va), bytes(run_bs).hex()])
        spec["v9_tw"] = tw
        spec.pop("v8_tw", None)

    if mk_cr or mk_cx or mk_ow:
        prev_ov_src = spec.get("v9_mk") or spec.get("v8_mk") or {}
        mk_ov = {k: dict(v) for k, v in prev_ov_src.items()}
        mock_map = {_mock_key(mi, mk): mk for mi, mk in enumerate(c_item.get("mocks") or [])}
        for mk_k in set(mk_cr) | set(mk_cx) | set(mk_ow):
            mk = mock_map.get(mk_k)
            if mk is None:
                continue
            cur = dict(mk_ov.get(mk_k) or {})
            base_r = list(cur["r"]) if "r" in cur else (list(mk.ret_rax) if isinstance(mk.ret_rax, list) else [int(mk.ret_rax)])
            base_x = [bytes.fromhex(h).ljust(16, b"\x00")[:16] for h in cur["x"]] if "x" in cur else (
                [bytes(x).ljust(16, b"\x00")[:16] for x in (mk.ret_xmm0 if isinstance(mk.ret_xmm0, list) else [mk.ret_xmm0])]
            )
            max_ord = max(
                len(base_r) - 1,
                len(base_x) - 1,
                max(mk_cr.get(mk_k, {}), default=0),
                max(mk_cx.get(mk_k, {}), default=0),
                max((ok_o for ok_o, _ in mk_ow.get(mk_k, {})), default=0),
            )
            r_seq = [int(base_r[min(i, len(base_r) - 1)]) for i in range(max_ord + 1)]
            for ok_i, val in mk_cr.get(mk_k, {}).items():
                r_seq[ok_i] = val
            x_seq = [base_x[min(i, len(base_x) - 1)] for i in range(max_ord + 1)]
            for ok_i, bs in mk_cx.get(mk_k, {}).items():
                x_seq[ok_i] = bs
            cur["r"] = r_seq
            cur["x"] = [b.hex() for b in x_seq]
            if mk_k in mk_ow:
                ow_len = max(1, min(2048, int(getattr(mk, "out_write_len", 0) or 16)))
                ow_mask_full_m = int(getattr(mk, "out_write_mask", 0) or 0)
                if parent_spec.get("v19_owm_ptr") and (ow_mask_full_m & 0xFF) != 0 and ((ow_mask_full_m >> 8) & 0x7) == 0:
                    ow_mask_full_m = (ow_mask_full_m & 0xFF) | (1 << 8)
                prev_ow = [bytes.fromhex(h) if h else b"" for h in cur.get("ow", [])]
                ow_seq: list[str] = []
                for oi in range(max_ord + 1):
                    if oi < len(prev_ow) and prev_ow[oi]:
                        base_b = prev_ow[oi]
                    elif ow_base_bytes is not None and (mk_k, oi) in ow_base_bytes and ow_base_bytes[(mk_k, oi)]:
                        base_b = ow_base_bytes[(mk_k, oi)]
                    else:
                        base_b = _gen_owm_baseline_bytes_v19(ow_mask_full_m, ow_len, oi)
                    max_off_o = max((off_i + 1 for ok_i, off_i in mk_ow[mk_k] if ok_i == oi), default=0)
                    eff_len = min(2048, max(ow_len, len(base_b), max_off_o))
                    buf = bytearray(base_b.ljust(eff_len, b"\x00")[:eff_len])
                    for bi_i in range(eff_len):
                        vn_i = f"ow|{mk_k}|{oi}|{bi_i}"
                        if vn_i in init_vals:
                            buf[bi_i] = int(init_vals[vn_i]) & 0xFF
                    for (ok_i, off_i), bval in mk_ow[mk_k].items():
                        if ok_i == oi and 0 <= off_i < len(buf):
                            buf[off_i] = bval
                    ow_seq.append(bytes(buf).hex())
                cur["ow"] = ow_seq
            mk_ov[mk_k] = cur
        spec["v9_mk"] = mk_ov
        spec.pop("v8_mk", None)

    return spec

def _solve_constraints_v22(
    prefix_c: list[z3.BoolRef],
    target_c: list[z3.BoolRef],
    tr: ConcolicTraceV22Result,
    parent_spec: dict[str, Any],
    c_item: dict[str, Any],
    *,
    prefer_small: bool = True,
    soft_max: int | None = None,
    timeout_ms: int = 80,
    max_step: int | None = None,
) -> dict[str, Any] | None:
    if not target_c:
        return None
    pinned_c = [
        c for st_p, c in tr.pinned
        if max_step is None or st_p < max_step
    ]
    base_c: list[z3.BoolRef] = [*pinned_c, *prefix_c, *target_c]

    target_vns = _collect_var_names(target_c)
    active_vns = _collect_var_names(base_c)
    cr_non_stk_c: list[z3.BoolRef] = []
    for vn in active_vns:
        if vn.startswith(("cr|", "m|")):
            v_cr = tr.sym_vars.get(vn)
            if v_cr is not None and v_cr.size() == 64:
                cr_non_stk_c.append(
                    z3.Or(
                        z3.ULT(v_cr, z3.BitVecVal(get_guest_stack_base(), 64)),
                        z3.UGE(v_cr, z3.BitVecVal(get_guest_stack_base() + get_guest_stack_size(), 64)),
                    )
                )
    other_pins: list[z3.BoolRef] = [
        v_expr == z3.BitVecVal(tr.init_vals[vn], v_expr.size())
        for vn in (active_vns - target_vns)
        if (v_expr := tr.sym_vars.get(vn)) is not None and vn in tr.init_vals
    ]

    fixed_target_vns: set[str] = set()
    for c in target_c:
        if c.decl().kind() == z3.Z3_OP_EQ and c.num_args() == 2:
            a0, a1 = c.arg(0), c.arg(1)
            if a0.decl().kind() == z3.Z3_OP_UNINTERPRETED and a1.decl().kind() == z3.Z3_OP_BNUM:
                fixed_target_vns.add(a0.decl().name())
            elif a1.decl().kind() == z3.Z3_OP_UNINTERPRETED and a0.decl().kind() == z3.Z3_OP_BNUM:
                fixed_target_vns.add(a1.decl().name())

    float_vns = set(getattr(tr, "float_sym_vars", ()))
    small_c: list[z3.BoolRef] = []
    if prefer_small or soft_max is not None:
        sm_lo = int(soft_max) if soft_max is not None else 8
        sm_one = int(soft_max) if soft_max is not None else 16
        mem_vns: list[tuple[int, str]] = []
        other_vns: list[str] = []
        for vn in target_vns:
            if vn in fixed_target_vns or vn in float_vns:
                continue
            if vn.startswith("m|") and vn in tr.sym_vars:
                try:
                    va_m = int(vn[2:], 16)
                    if any(f"m|{((va_m & ~3) + k):x}" in float_vns for k in range(4)):
                        continue
                    mem_vns.append((va_m, vn))
                    continue
                except ValueError:
                    pass
            other_vns.append(vn)
        mem_vns.sort(key=lambda item: item[0])
        runs: list[list[tuple[int, str]]] = []
        for va_m, vn_m in mem_vns:
            if runs and va_m == runs[-1][-1][0] + 1:
                runs[-1].append((va_m, vn_m))
            else:
                runs.append([(va_m, vn_m)])
        for run in runs:
            if len(run) >= 2:
                v_lo = tr.sym_vars[run[0][1]]
                small_c.append(z3.ULT(v_lo, z3.BitVecVal(min(sm_lo, (1 << v_lo.size()) - 1), v_lo.size())))
                for _, hi_vn in run[1:]:
                    v_hi = tr.sym_vars[hi_vn]
                    small_c.append(v_hi == z3.BitVecVal(0, v_hi.size()))
            else:
                v_one = tr.sym_vars[run[0][1]]
                small_c.append(z3.ULT(v_one, z3.BitVecVal(min(sm_one, (1 << v_one.size()) - 1), v_one.size())))
        for vn in other_vns:
            v_expr = tr.sym_vars.get(vn)
            if v_expr is not None and v_expr.size() in (8, 16, 32, 64):
                small_c.append(z3.ULT(v_expr, z3.BitVecVal(min(sm_one, (1 << v_expr.size()) - 1), v_expr.size())))

    norm_float_c: list[z3.BoolRef] = []
    finite_float_c: list[z3.BoolRef] = []
    f_rel = target_vns & float_vns
    if f_rel:
        seen_bases: set[int] = set()
        for vn in f_rel:
            if vn in fixed_target_vns:
                continue
            if vn.startswith("m|"):
                try:
                    base4 = int(vn[2:], 16) & ~3
                except ValueError:
                    continue
                if base4 in seen_bases:
                    continue
                seen_bases.add(base4)
                bs = [tr.sym_vars.get(f"m|{(base4 + k):x}") for k in range(4)]
                if all(b is not None for b in bs):
                    w32 = z3.Concat(bs[3], bs[2], bs[1], bs[0])  # type: ignore[arg-type]
                    exp32 = z3.Extract(30, 23, w32)
                    frac32 = z3.Extract(22, 0, w32)
                    norm_float_c.append(z3.Or(w32 == z3.BitVecVal(0, 32), z3.And(z3.UGE(exp32, 0x60), z3.ULE(exp32, 0xA0))))
                    finite_float_c.append(z3.And(exp32 != z3.BitVecVal(0xFF, 8), z3.Or(exp32 != z3.BitVecVal(0, 8), frac32 == z3.BitVecVal(0, 23))))
            elif vn in tr.sym_vars:
                v_f = tr.sym_vars[vn]
                if v_f.size() >= 32:
                    lo32 = z3.Extract(31, 0, v_f) if v_f.size() > 32 else v_f
                    exp32 = z3.Extract(30, 23, lo32)
                    frac32 = z3.Extract(22, 0, lo32)
                    norm_float_c.append(z3.Or(lo32 == z3.BitVecVal(0, 32), z3.And(z3.UGE(exp32, 0x60), z3.ULE(exp32, 0xA0))))
                    finite_float_c.append(z3.And(exp32 != z3.BitVecVal(0xFF, 8), z3.Or(exp32 != z3.BitVecVal(0, 8), frac32 == z3.BitVecVal(0, 23))))

    def _try_solve_list(cs: list[z3.BoolRef], extra_c: list[z3.BoolRef] | None = None) -> tuple[dict[str, Any] | None, Any]:
        s = z3.SolverFor("QF_BV")
        s.set("timeout", timeout_ms)
        s.add(cs)
        if cr_non_stk_c:
            s.add(cr_non_stk_c)
        if extra_c:
            s.add(extra_c)
        try:
            chk = s.check()
            if chk == z3.sat:
                return _model_to_case_spec(s.model(), tr.init_vals, parent_spec, c_item, ow_base_bytes=tr.ow_base_bytes), chk
            return None, chk
        except z3.Z3Exception:
            return None, z3.unknown

    def _solve_preferred(cs: list[z3.BoolRef], use_pins: bool) -> tuple[dict[str, Any] | None, Any]:
        pins = other_pins if use_pins else []
        if norm_float_c:
            res, _ = _try_solve_list(cs, pins + small_c + norm_float_c)
            if res is not None:
                return res, z3.sat
        if finite_float_c:
            res, _ = _try_solve_list(cs, pins + small_c + finite_float_c)
            if res is not None:
                return res, z3.sat
        if (prefer_small or soft_max is not None) and (pins or small_c):
            res, _ = _try_solve_list(cs, pins + small_c)
            if res is not None:
                return res, z3.sat
        if norm_float_c:
            res, _ = _try_solve_list(cs, norm_float_c)
            if res is not None:
                return res, z3.sat
        if finite_float_c:
            res, _ = _try_solve_list(cs, finite_float_c)
            if res is not None:
                return res, z3.sat
        if pins:
            res, _ = _try_solve_list(cs, pins)
            if res is not None:
                return res, z3.sat
        return _try_solve_list(cs)

    res1, chk1 = _solve_preferred(base_c, use_pins=True)
    if res1 is not None:
        return res1
    if chk1 != z3.unsat:
        return None

    # Pass 2 (Y1 PIN_BLK): drop runtime pinned constraints only when Pass 1 was truly unsat
    chk2 = z3.unsat
    if pinned_c:
        res2, chk2 = _solve_preferred([*prefix_c, *target_c], use_pins=True)
        if res2 is not None:
            return res2
        if chk2 != z3.unsat:
            return None

    # Pass 3 (Y1 PFX_UNSAT): iteratively peel conflicting prefix constraints via Z3 unsat_core
    if prefix_c and chk2 == z3.unsat:
        kept_pfx = list(prefix_c)
        fallback_sat_model: Any = None
        for _peel in range(4):
            if not kept_pfx:
                break
            try:
                sc = z3.SolverFor("QF_BV")
                sc.set("timeout", max(40, timeout_ms // 2))
                sc.add(target_c)
                if cr_non_stk_c:
                    sc.add(cr_non_stk_c)
                tag_to_idx: dict[str, int] = {}
                for pi, pc in enumerate(kept_pfx):
                    tag = f"__pfx_{pi}"
                    tag_to_idx[tag] = pi
                    sc.assert_and_track(pc, z3.Bool(tag))
                chk = sc.check()
                if chk == z3.sat:
                    fallback_sat_model = sc.model()
                    break
                if chk == z3.unsat:
                    core_tags = {str(x) for x in sc.unsat_core()}
                    drop_idxs = {tag_to_idx[t] for t in core_tags if t in tag_to_idx}
                    if not drop_idxs:
                        break
                    kept_pfx = [pc for pi, pc in enumerate(kept_pfx) if pi not in drop_idxs]
                else:
                    break
            except z3.Z3Exception:
                break
        if len(kept_pfx) < len(prefix_c):
            res3, _ = _solve_preferred([*kept_pfx, *target_c], use_pins=True)
            if res3 is not None:
                return res3
            if fallback_sat_model is not None:
                return _model_to_case_spec(fallback_sat_model, tr.init_vals, parent_spec, c_item, ow_base_bytes=tr.ow_base_bytes)
        for keep_tail in (4, 1, 0):
            if keep_tail >= len(prefix_c):
                continue
            tail_pfx = prefix_c[-keep_tail:] if keep_tail > 0 else []
            if prefer_small or soft_max is not None:
                res3b, chk3b = _try_solve_list([*tail_pfx, *target_c], small_c)
                if res3b is not None:
                    return res3b
                if chk3b == z3.unknown:
                    break
            res3c, chk3c = _try_solve_list([*tail_pfx, *target_c])
            if res3c is not None:
                return res3c
            if chk3c == z3.unknown:
                break
    return None

def _extract_cmpxchg_globals(pe: PeContext | None, rva: int) -> tuple[bool, list[int]]:
    """Detect `lock cmpxchg` / `cmpxchg` and writable `.data`/`.bss` RIP-relative globals."""
    if pe is None:
        return False, []
    ck = (str(pe.db_path), int(rva))
    if ck in _CMPXCHG_CACHE_V22:
        return _CMPXCHG_CACHE_V22[ck]
    try:
        insns = pe.disasm(rva)
    except Exception:
        _CMPXCHG_CACHE_V22[ck] = (False, [])
        return False, []
    has_cx = any("cmpxchg" in i.mnemonic for i in insns)
    if not has_cx:
        _CMPXCHG_CACHE_V22[ck] = (False, [])
        return False, []
    secs, _ = _get_pe_mem_meta(pe)
    rw_vas: list[int] = []
    seen_v: set[int] = set()
    for i in insns:
        if i.mnemonic == "lea":
            continue
        for op in i.operands:
            if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP and op.mem.index == 0:
                tva = i.address + i.size + int(op.mem.disp)
                for s_lo, s_hi, _raw, is_w in secs:
                    if is_w and s_lo <= tva < s_hi:
                        if tva not in seen_v:
                            seen_v.add(tva)
                            rw_vas.append(tva)
                        break
    res_cx = (True, rw_vas)
    _CMPXCHG_CACHE_V22[ck] = res_cx
    return res_cx

def _extract_swisstable_strides(pe: PeContext | None, rec: dict[str, Any]) -> list[int]:
    """Extract candidate byte strides between SwissTable groups (`imul r, r, IMM`, `lea r,[r+r*k]; shl r, s`, `shl`)."""
    default_strides = [0x10, 0x90, 0x110, 0x210, 0x410]
    if pe is None:
        return default_strides
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    ck = (str(pe.db_path), rva)
    if ck in _SWISS_STRIDE_CACHE:
        return _SWISS_STRIDE_CACHE[ck]
    try:
        insns = pe.disasm(rva)
    except Exception:
        _SWISS_STRIDE_CACHE[ck] = default_strides
        return default_strides
    found: list[int] = []
    seen: set[int] = set()

    def _add_s(val: int) -> None:
        if 16 <= val <= 16384 and (val & 0xF) == 0 and val not in seen:
            seen.add(val)
            found.append(val)

    for idx, i in enumerate(insns):
        m = i.mnemonic
        ops = i.operands
        if m == "imul" and len(ops) == 3 and ops[2].type == X86_OP_IMM:
            win_ms = {x.mnemonic for x in insns[max(0, idx - 6): min(len(insns), idx + 10)]}
            if win_ms & {"vpcmpeqb", "pcmpeqb", "vpmovmskb", "pmovmskb", "vmovdqa", "movdqa", "jno", "jo", "vpsignb"}:
                _add_s(int(ops[2].imm))
        elif m == "add" and len(ops) == 2 and ops[1].type == X86_OP_IMM:
            imm_a = int(ops[1].imm)
            if 0x90 <= imm_a <= 16384 and (imm_a & 0xF) == 0:
                win_ms = {x.mnemonic for x in insns[max(0, idx - 6): min(len(insns), idx + 6)]}
                if win_ms & {"vmovdqa", "vmovdqu", "movdqa", "vpbroadcastb", "vpsignb", "jo", "jno"}:
                    _add_s(imm_a)
        elif m == "lea" and len(ops) == 2 and ops[1].type == X86_OP_MEM:
            mem = ops[1].mem
            if mem.base != 0 and mem.index != 0 and mem.disp == 0 and mem.scale in (1, 2, 4, 8):
                dst_rn = i.reg_name(ops[0].reg) if ops[0].type == X86_OP_REG else ""
                base_rn = i.reg_name(mem.base)
                idx_rn = i.reg_name(mem.index)
                if dst_rn and (base_rn == idx_rn or mem.scale > 1):
                    factor = (1 + mem.scale) if base_rn == idx_rn else 1
                    if idx + 1 < len(insns):
                        nx = insns[idx + 1]
                        if nx.mnemonic == "shl" and len(nx.operands) == 2 and nx.operands[0].type == X86_OP_REG and nx.operands[1].type == X86_OP_IMM:
                            if nx.reg_name(nx.operands[0].reg) == dst_rn:
                                _add_s(factor << int(nx.operands[1].imm))
        elif m == "shl" and len(ops) == 2 and ops[1].type == X86_OP_IMM:
            sh = int(ops[1].imm)
            if 4 <= sh <= 12:
                win_ms = {x.mnemonic for x in insns[max(0, idx - 3): min(len(insns), idx + 6)]}
                if win_ms & {"vpcmpeqb", "pcmpeqb", "vpmovmskb", "pmovmskb", "vpsignb"}:
                    _add_s(1 << sh)

    for s in default_strides:
        _add_s(s)
    _SWISS_STRIDE_CACHE[ck] = found
    return found

def _apply_v13_swisstable_profile(
    tw: list[tuple[int, bytes]],
    mode: int,
    strides: list[int],
    skip_offs: set[int] | None = None,
    skip_vas: set[int] | None = None,
) -> tuple[list[tuple[int, bytes]], list[int]]:
    """Populate SwissTable group arrays & table descriptors at true per-group strides across disjoint backing slots."""
    sk_o = skip_offs or set()
    sk_v = skip_vas or set()
    st = strides[0] if strides else 0x90
    st = max(16, min(16384, (st + 15) & ~15))
    need_len = min(0x10000, max(0x8000, 4 * st + 32)) if st > 4096 else min(0x8000, max(0x2000, 16 * st + 32))

    arr_va = _SWISS_ARR_BASE
    arr_buf = bytearray(need_len)
    hit_empty = bytes([0x00, 0x00, 0x37, 0x37, 0x06, 0x06, 0x27, 0x27, 0x05, 0x05, 0x11, 0x22, 0x33, 0x44, 0x55, 0x80])
    all_empty_grp = bytes([0x80] * 16)
    sparse_tail_grp = bytes([0x80] * 14 + [0x00, 0x80])
    full_grp = bytes([((i % 7) + 1) for i in range(16)])
    slot_stride = max(4, (st - 16) // 16) if st >= 80 else 4
    slot_keys = (99, 0, 99, 1, 99, 2, 99, 3, 99, 4, 11, 12, 13, 14, 15, 16)
    n_grps = max(1, need_len // st)
    for gi in range(n_grps):
        off = gi * st
        if off >= need_len:
            break
        if off + 16 <= need_len:
            if mode == 4:
                arr_buf[off : off + 16] = all_empty_grp
            elif mode == 5:
                arr_buf[off : off + 16] = sparse_tail_grp if gi == 0 else all_empty_grp
            elif mode >= 2 and gi == 0:
                arr_buf[off : off + 16] = full_grp
            else:
                arr_buf[off : off + 16] = hit_empty
        for s_i, kv in enumerate(slot_keys):
            pos_k = off + 16 + s_i * slot_stride
            if pos_k + 4 <= need_len:
                struct.pack_into("<I", arr_buf, pos_k, kv)

    out_tw: list[tuple[int, bytes]] = []
    seen_vas: set[int] = set()
    emb_grp = all_empty_grp if mode == 4 else (sparse_tail_grp if mode == 5 else hit_empty)
    for va, data in tw:
        if (
            get_heap_base() <= va < get_heap_base() + 0x1000000
            and va != get_leaf_node_base()
            and not (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
            and not (_SWISS_ARR_BASE <= va < _SWISS_ARR_BASE + 0x80000)
            and not (_SWISS_DEEP_PTR_BASE <= va < _SWISS_DEEP_PTR_BASE + 0x80000)
            and va != _VTABLE_RICH_VA
            and len(data) >= 16
        ):
            buf = bytearray(data)
            if len(buf) < need_len:
                buf.extend(b"\x00" * (need_len - len(buf)))
            if mode in (1, 2):
                struct.pack_into("<II", buf, 0, 4, 1)
                struct.pack_into("<Q", buf, 8, arr_va)
            elif mode == 3:
                struct.pack_into("<Q", buf, 0, arr_va)
                struct.pack_into("<II", buf, 8, 4, 1)
            elif mode == 4:
                struct.pack_into("<II", buf, 0, 1, 0)
                struct.pack_into("<Q", buf, 8, arr_va)
            elif mode == 5:
                struct.pack_into("<II", buf, 0, 1, 1)
                struct.pack_into("<Q", buf, 8, arr_va)
            for gi in range(1, n_grps):
                off = gi * st
                if off + 16 > len(buf):
                    break
                if ((off & ~7) not in sk_o) and (((off + 8) & ~7) not in sk_o):
                    if struct.unpack_from("<QQ", buf, off) == (0, 0):
                        buf[off : off + 16] = emb_grp
            out_tw.append((va, bytes(buf)))
            seen_vas.add(va)
        elif _SWISS_DEEP_PTR_BASE <= va < _SWISS_DEEP_PTR_BASE + 0x80000:
            buf = bytearray(arr_buf)
            buf[:min(len(data), len(buf))] = data[:min(len(data), len(buf))]
            out_tw.append((va, bytes(buf)))
            seen_vas.add(va)
        else:
            out_tw.append((va, data))
            seen_vas.add(va)
    if arr_va not in seen_vas:
        out_tw.append((arr_va, bytes(arr_buf)))
    return out_tw, strides

def _apply_v13_vtable_rich(
    tw: list[tuple[int, bytes]],
    mks: list[Win64Mock],
    mode: int,
    skip_offs: set[int] | None = None,
    arg_ptrs: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Populate a valid 256-entry vtable at `_VTABLE_RICH_VA` pointing to sandbox icall mock stubs."""
    ic_mks = [
        (
            int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi),
            get_mock_stub_base() + int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi) * MOCK_SLOT_STRIDE,
            int(getattr(mk, "out_write_mask", 0) or 0) & 0xFF,
            int(getattr(mk, "out_write_len", 0) or 0),
        )
        for mi, mk in enumerate(mks)
        if not getattr(mk, "patch_text", True)
    ]
    if not ic_mks:
        return tw
    slot_to_va = {sl: va_s for sl, va_s, _m, _l in ic_mks}
    safe_item = min(ic_mks, key=lambda x: (0 if x[0] == 248 else 1, 0 if x[2] == 0 else 1, x[3], x[0]))
    safe_stub_va = safe_item[1]
    vt_buf = bytearray(0x800)
    for si in range(256):
        want_slot = (ICALL_SLOT_BASE + si) if si < ICALL_VTBL_SLOTS else (ICALL_SLOT_BASE + ICALL_VTBL_SLOTS - 1)
        struct.pack_into("<Q", vt_buf, si * 8, slot_to_va.get(want_slot, safe_stub_va))
    sk_o = skip_offs or set()
    ap_vt = arg_ptrs or set()
    out_tw: list[tuple[int, bytes]] = [(_VTABLE_RICH_VA, bytes(vt_buf))]
    for va, data in tw:
        if (
            get_heap_base() <= va < get_heap_base() + 0x1000000
            and va != get_leaf_node_base()
            and va != _VTABLE_RICH_VA
            and not (_SWISS_ARR_BASE <= va < _SWISS_ARR_BASE + 0x80000)
            and len(data) >= 16
        ):
            buf = bytearray(data)
            base_offs = sorted({0} | {a - va for a in ap_vt if va <= a < va + len(buf) - 15})
            for bo in base_offs:
                q0 = struct.unpack_from("<Q", buf, bo)[0]
                keep0 = (
                    (q0 == _VTABLE_RICH_VA)
                    or (get_image_base() <= q0 < get_image_base() + 0x10000000)
                    or (get_mock_stub_base() <= q0 < get_mock_stub_base() + 0x100000)
                    or (bo > 0 and mode == 1 and (get_heap_base() <= q0 < get_heap_base() + 0x1000000))
                )
                if 0 not in sk_o and not keep0:
                    struct.pack_into("<Q", buf, bo, _VTABLE_RICH_VA)
                if mode >= 2 and bo + 16 <= len(buf) and 8 not in sk_o:
                    q8 = struct.unpack_from("<Q", buf, bo + 8)[0]
                    keep8 = (
                        (q8 == _VTABLE_RICH_VA)
                        or (get_image_base() <= q8 < get_image_base() + 0x10000000)
                        or (get_mock_stub_base() <= q8 < get_mock_stub_base() + 0x100000)
                    )
                    if not keep8:
                        struct.pack_into("<Q", buf, bo + 8, _VTABLE_RICH_VA)
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    return out_tw

def _build_repair_page_bytes() -> bytes:
    """Build 4 KiB (`0x1000`) repair backing page with 3-hop deep pointers on even qwords and small/leaf pointers cleanly balanced."""
    buf = bytearray(0x1000)
    for idx_q, off in enumerate(range(0, 0x1000, 8)):
        if (idx_q & 1) == 0:
            struct.pack_into("<Q", buf, off, get_deep_heap_ptr_base() + ((idx_q & 0xF) * 0x200))
        else:
            struct.pack_into("<II", buf, off, 2 if ((idx_q >> 1) & 1) == 0 else 1, 1)
    return bytes(buf)

def _build_repair_ptr_page_bytes() -> bytes:
    """Build 4 KiB (`0x1000`) repair page filled with aligned deep-heap pointers at every 8-byte slot."""
    buf = bytearray(0x1000)
    for idx_q, off in enumerate(range(0, 0x1000, 8)):
        struct.pack_into("<Q", buf, off, get_deep_heap_ptr_base() + ((idx_q & 0xF) * 0x200))
    return bytes(buf)

_V19_REPAIR_PTR_PAGE_BYTES = _build_repair_ptr_page_bytes()

_V19_REPAIR_PAGE_BYTES = _build_repair_page_bytes()

def _extract_v19_bss_ptr_globals(pe: PeContext | None, rec: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Scan writable `.bss` globals accessed via `lea` (zero qword slots) AND zero `mov reg64, [rip+disp]`."""
    if pe is None:
        return [], []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _LEA_GLOB_CACHE:
        return _LEA_GLOB_CACHE[ck]
    lea_tables: list[int] = []
    mov_ptrs: list[int] = []
    seen_lea: set[int] = set()
    seen_mov: set[int] = set()
    try:
        insns = pe.disasm(rva, sz)
    except Exception:
        insns = []
    for ins in insns:
        ops = ins.operands
        if len(ops) != 2 or ops[1].type != X86_OP_MEM:
            continue
        mem = ops[1].mem
        if mem.base != X86_REG_RIP or mem.index != 0:
            continue
        tgt_rva = (ins.address - get_image_base()) + ins.size + mem.disp
        if tgt_rva <= 0 or not _is_writable_rva(pe, tgt_rva):
            continue
        if ins.mnemonic == "lea":
            if tgt_rva in seen_lea:
                continue
            try:
                bs = pe.read_bytes(tgt_rva, 128)
            except Exception:
                continue
            has_zero_q = any(
                struct.unpack_from("<Q", bs, q_off)[0] == 0
                for q_off in range(0, len(bs) - 7, 8)
            )
            if has_zero_q:
                seen_lea.add(tgt_rva)
                lea_tables.append(tgt_rva)
        elif ins.mnemonic == "mov" and ops[0].type == X86_OP_REG and ops[0].size == 8:
            if tgt_rva in seen_mov:
                continue
            try:
                bs8 = pe.read_bytes(tgt_rva, 8)
            except Exception:
                continue
            if len(bs8) == 8 and struct.unpack_from("<Q", bs8, 0)[0] == 0:
                seen_mov.add(tgt_rva)
                mov_ptrs.append(tgt_rva)
        if len(lea_tables) >= 12 and len(mov_ptrs) >= 12:
            break
    # Also prioritize any `lea reg, [rip + disp]` followed within 12 insns by indexed pointer table read `[reg + idx*8]`
    for idx_i, ins in enumerate(insns):
        ops = ins.operands
        if ins.mnemonic == "lea" and len(ops) == 2 and ops[1].type == X86_OP_MEM:
            mem = ops[1].mem
            if mem.base == X86_REG_RIP and mem.index == 0 and ops[0].type == X86_OP_REG:
                tgt_rva = (ins.address - get_image_base()) + ins.size + mem.disp
                if tgt_rva > 0 and _is_writable_rva(pe, tgt_rva) and tgt_rva not in seen_lea:
                    reg_b = ins.reg_name(ops[0].reg)
                    for nx in insns[idx_i + 1 : idx_i + 14]:
                        for op_n in nx.operands:
                            if op_n.type == X86_OP_MEM and op_n.mem.scale == 8 and op_n.mem.base != 0:
                                if nx.reg_name(op_n.mem.base) == reg_b:
                                    seen_lea.add(tgt_rva)
                                    lea_tables.insert(0, tgt_rva)
                                    break
                        if tgt_rva in seen_lea:
                            break
    res = (lea_tables[:16], mov_ptrs[:16])
    _LEA_GLOB_CACHE[ck] = res
    return res

def _extract_v19_bss_vtable_globals(pe: PeContext | None, rec: dict[str, Any]) -> list[int]:
    """Detect writable `.bss` globals loaded just before `[reg] -> call [rax+off]` indirect calls."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _BSS_VT_CACHE:
        return _BSS_VT_CACHE[ck]
    out: list[int] = []
    seen: set[int] = set()
    try:
        insns = pe.disasm(rva, sz)
    except Exception:
        insns = []
    for idx_i, ins in enumerate(insns):
        if ins.mnemonic == "mov" and len(ins.operands) == 2 and ins.operands[0].type == X86_OP_REG and ins.operands[1].type == X86_OP_MEM:
            mem = ins.operands[1].mem
            if mem.base == X86_REG_RIP and mem.index == 0 and ins.operands[0].size == 8:
                gr = (ins.address - get_image_base()) + ins.size + mem.disp
                if gr <= 0 or not _is_writable_rva(pe, gr) or gr in seen:
                    continue
                for nx in insns[idx_i + 1 : idx_i + 18]:
                    if nx.mnemonic == "call" and len(nx.operands) == 1 and nx.operands[0].type == X86_OP_MEM:
                        seen.add(gr)
                        out.append(gr)
                        break
                    if nx.mnemonic in ("call", "ret", "jmp") and nx.operands and nx.operands[0].type == X86_OP_IMM:
                        break
    _BSS_VT_CACHE[ck] = out[:8]
    return _BSS_VT_CACHE[ck]

def _extract_v19_embedded_hash_descs(pe: PeContext | None, rec: dict[str, Any]) -> list[tuple[int, int, bool]]:
    """Extract `(cnt_off, ptr_off, is_word_cnt)` embedded hash-map descriptor offsets for `v19_empty80`."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _EMB_HASH_CACHE:
        return _EMB_HASH_CACHE[ck]
    descs: list[tuple[int, int, bool]] = []
    seen: set[tuple[int, int]] = set()
    has_cmp_jno = False
    try:
        insns = pe.disasm(rva, sz)
    except Exception:
        insns = []
    for idx_i, ins in enumerate(insns):
        if ins.mnemonic in ("jno", "jo") and idx_i > 0:
            prev = insns[idx_i - 1]
            if prev.mnemonic == "cmp" and len(prev.operands) == 2 and any(
                o.type == X86_OP_MEM and o.size == 1 for o in prev.operands
            ):
                has_cmp_jno = True
                tbl_regs: set[str] = set()
                for w_k in insns[max(0, idx_i - 4) : idx_i]:
                    if w_k.mnemonic == "add" and len(w_k.operands) == 2 and all(o.type == X86_OP_REG for o in w_k.operands):
                        for o_a in w_k.operands:
                            c_a = GPR_TABLE.get(w_k.reg_name(o_a.reg), ("",))[0]
                            if c_a:
                                tbl_regs.add(c_a)
                if not tbl_regs:
                    for o_c in prev.operands:
                        if o_c.type == X86_OP_MEM:
                            for rid in (o_c.mem.base, o_c.mem.index):
                                if rid and rid != X86_REG_RIP:
                                    c_m = GPR_TABLE.get(prev.reg_name(rid), ("",))[0]
                                    if c_m:
                                        tbl_regs.add(c_m)
                w_lo = max(0, idx_i - 20)
                w_hi = min(len(insns), idx_i + 4)
                cnt_cands: list[tuple[str, int, bool]] = []
                ptr_cands: list[tuple[str, int]] = []
                for w_ins in insns[w_lo:w_hi]:
                    if w_ins.mnemonic in ("mov", "movzx") and len(w_ins.operands) == 2 and w_ins.operands[1].type == X86_OP_MEM and w_ins.operands[0].type == X86_OP_REG:
                        m = w_ins.operands[1].mem
                        if m.base != 0 and m.base != X86_REG_RIP and m.index == 0 and 0 <= m.disp < 0x1000:
                            rn_b = GPR_TABLE.get(w_ins.reg_name(m.base), ("",))[0]
                            if not rn_b:
                                continue
                            if w_ins.operands[1].size == 8:
                                dst_p = GPR_TABLE.get(w_ins.reg_name(w_ins.operands[0].reg), ("",))[0]
                                if (not tbl_regs) or (dst_p in tbl_regs):
                                    ptr_cands.append((rn_b, int(m.disp)))
                            elif w_ins.operands[1].size in (2, 4):
                                cnt_cands.append((rn_b, int(m.disp), w_ins.operands[1].size == 2))
                for rb_c, c_off, is_w in cnt_cands:
                    for rb_p, p_off in ptr_cands:
                        if rb_c == rb_p and abs(p_off - c_off) in (4, 8) and (c_off, p_off) not in seen:
                            seen.add((c_off, p_off))
                            descs.append((c_off, p_off, is_w))
    if has_cmp_jno and not descs:
        descs.extend([(0, 8, False), (8, 0, False)])
    _EMB_HASH_CACHE[ck] = descs[:6]
    return _EMB_HASH_CACHE[ck]

def _extract_v19_bss_float_globals(pe: PeContext | None, rec: dict[str, Any]) -> list[tuple[int, int]]:
    """Extract writable `.data`/`.bss` scalar/vector float globals (`(rva, 4|8|16)`) for C5."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _BSS_FP_CACHE:
        return _BSS_FP_CACHE[ck]
    _F32_MNEMS = {
        "vmovss", "movss", "vmulss", "vaddss", "vsubss", "vdivss", "vminss", "vmaxss",
        "vcomiss", "vucomiss", "comiss", "ucomiss", "vbroadcastss",
    }
    _F64_MNEMS = {
        "vmovsd", "movsd", "vmulsd", "vaddsd", "vsubsd", "vdivsd", "vminsd", "vmaxsd",
        "vcomisd", "vucomisd", "comisd", "ucomisd", "vbroadcastsd",
    }
    _V16_MNEMS = {
        "vmovaps", "movaps", "vmovups", "movups", "vmovapd", "movapd", "vmovupd", "movupd",
        "vmovdqa", "movdqa", "vmovdqu", "movdqu",
        "vaddps", "vsubps", "vmulps", "vdivps", "vminps", "vmaxps", "addps", "subps", "mulps", "divps",
        "vaddpd", "vsubpd", "vmulpd", "vdivpd", "vminpd", "vmaxpd", "addpd", "subpd", "mulpd", "divpd",
    }
    out: list[tuple[int, int]] = []
    seen: set[int] = set()
    try:
        insns = pe.disasm(rva, sz)
    except Exception:
        insns = []
    for ins in insns:
        mn = ins.mnemonic
        if mn in _F32_MNEMS:
            sz_fp = 4
        elif mn in _F64_MNEMS:
            sz_fp = 8
        elif mn in _V16_MNEMS or (mn in _VCMP_MNEM_EXTRA_V19):
            sz_fp = 16
        else:
            continue
        ops = ins.operands
        if len(ops) < 2:
            continue
        if ops[0].type == X86_OP_MEM and ops[-1].type == X86_OP_REG:
            continue
        for op in ops:
            if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP and op.mem.index == 0:
                gr = (ins.address - get_image_base()) + ins.size + op.mem.disp
                if gr <= 0 or gr in seen or not _is_writable_rva(pe, gr):
                    continue
                if mn in _VCMP_MNEM_EXTRA_V19:
                    suf_v, _ = _VCMP_MNEM_EXTRA_V19[mn]
                    sz_fp = 4 if suf_v == "ss" else (8 if suf_v == "sd" else 16)
                try:
                    raw_fp = pe.read_bytes(gr, sz_fp)
                except Exception:
                    continue
                if len(raw_fp) == sz_fp and all(b == 0 for b in raw_fp):
                    seen.add(gr)
                    out.append((gr, sz_fp))
                    if len(out) >= 16:
                        _BSS_FP_CACHE[ck] = out
                        return out
    _BSS_FP_CACHE[ck] = out
    return out

def _extract_v19_fp_ret_callees(pe: PeContext | None, rec: dict[str, Any]) -> tuple[frozenset[int], bool]:
    """Return `(direct_callee_rvas_returning_xmm0, icall_uses_xmm0)` so non-FP calls default to zero `ret_xmm0`."""
    if pe is None:
        return frozenset(), True
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _FP_RET_CACHE:
        return _FP_RET_CACHE[ck]
    fp_direct: set[int] = set()
    fp_icall = False
    try:
        insns = pe.disasm(rva, sz)
    except Exception:
        insns = []
    _INT_CVT_TO_XMM0 = {"vcvtsi2ss", "vcvtsi2sd", "cvtsi2ss", "cvtsi2sd"}
    _SELF_XOR_MNEMS = {"vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor"}
    _PURE_WR_XMM0 = {"vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor", "vmovss", "vmovsd", "movss", "movsd", "vmovaps", "vmovups", "movaps", "movups", "vmovdqa", "vmovdqu", "movdqa", "movdqu", "vmovd", "vmovq", "movd", "movq"}
    _PARTIAL_INSERT_XMM0 = {"vpinsrw", "pinsrw", "vpinsrb", "pinsrb", "vpinsrd", "pinsrd", "vpinsrq", "pinsrq"}

    def _callee_definitely_no_xmm0(cal_rva: int) -> bool:
        cal_sz = int(pe.fn_sizes.get(cal_rva, 0) or 0)
        if cal_sz <= 0:
            return False
        try:
            c_insns = pe.disasm(cal_rva, min(cal_sz, 256))
        except Exception:
            return False
        if not c_insns or len(c_insns) > 40:
            return False
        saw_ret = False
        for ci in c_insns:
            cm = ci.mnemonic
            if cm in ("call", "jmp"):
                return False
            cops = ci.operands
            if cops and cops[0].type == X86_OP_REG and ci.reg_name(cops[0].reg) in ("xmm0", "ymm0"):
                return False
            if cm == "ret":
                saw_ret = True
                break
        return saw_ret

    for idx_i, ins in enumerate(insns):
        if ins.mnemonic != "call":
            continue
        ops = ins.operands
        if not ops:
            continue
        is_direct = ops[0].type == X86_OP_IMM
        tgt_rva = (int(ops[0].imm) - get_image_base()) if is_direct else 0
        uses_xmm0_ret = False
        for nx in insns[idx_i + 1 : idx_i + 18]:
            m_nx = nx.mnemonic
            if m_nx in ("call", "ret", "int3", "ud2"):
                break
            if m_nx == "jmp":
                break
            ops_nx = nx.operands
            if m_nx in _INT_CVT_TO_XMM0 and ops_nx and ops_nx[0].type == X86_OP_REG and nx.reg_name(ops_nx[0].reg) == "xmm0":
                break
            if m_nx in _SELF_XOR_MNEMS and len(ops_nx) >= 2 and ops_nx[0].type == X86_OP_REG and nx.reg_name(ops_nx[0].reg) in ("xmm0", "ymm0"):
                if all(o.type == X86_OP_REG and nx.reg_name(o.reg) in ("xmm0", "ymm0") for o in ops_nx[1:]):
                    break
            if m_nx in _PURE_WR_XMM0 and len(ops_nx) >= 2 and ops_nx[0].type == X86_OP_REG and nx.reg_name(ops_nx[0].reg) == "xmm0":
                if len(ops_nx) == 3 and ops_nx[2].type == X86_OP_REG and nx.reg_name(ops_nx[2].reg) != "xmm0":
                    break
                rhs_regs = [nx.reg_name(o.reg) for o in ops_nx[1:] if o.type == X86_OP_REG]
                if "xmm0" not in rhs_regs:
                    break
            if m_nx in _PARTIAL_INSERT_XMM0 and len(ops_nx) >= 3 and ops_nx[0].type == X86_OP_REG and nx.reg_name(ops_nx[0].reg) in ("xmm0", "ymm0"):
                if not (ops_nx[2].type == X86_OP_REG and nx.reg_name(ops_nx[2].reg) in ("xmm0", "ymm0")):
                    if is_direct and tgt_rva > 0 and _callee_definitely_no_xmm0(tgt_rva):
                        break
            reads_xmm0 = False
            for oi, op_n in enumerate(ops_nx):
                if op_n.type == X86_OP_REG and nx.reg_name(op_n.reg) in ("xmm0", "ymm0"):
                    if oi == 0 and m_nx.startswith(("vmov", "mov")) and m_nx not in ("vmovmskp", "movmskps", "movmskpd"):
                        continue
                    reads_xmm0 = True
                    break
            if reads_xmm0:
                if is_direct and tgt_rva > 0 and _callee_definitely_no_xmm0(tgt_rva):
                    break
                uses_xmm0_ret = True
                break
        if uses_xmm0_ret:
            if is_direct and tgt_rva > 0:
                fp_direct.add(tgt_rva)
            else:
                fp_icall = True
    res = (frozenset(fp_direct), fp_icall)
    _FP_RET_CACHE[ck] = res
    return res

def _extract_v19_ptr_span_hints(pe: PeContext | None, rec: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Detect `(begin, end)` arg pairs and struct-field span pairs via `sub` / `sar` / `cmp` analysis."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _PTR_SPAN_CACHE:
        return _PTR_SPAN_CACHE[ck]
    arg_canon = {"rcx": ("arg", 0), "ecx": ("arg", 0), "rdx": ("arg", 1), "edx": ("arg", 1), "r8": ("arg", 2), "r8d": ("arg", 2), "r9": ("arg", 3), "r9d": ("arg", 3)}
    try:
        insns = pe.disasm(rva, min(sz, 4800))
    except Exception:
        insns = []
    reg_alias: dict[str, tuple[Any, ...]] = dict(arg_canon)
    hints: list[tuple[Any, ...]] = []
    seen_h: set[tuple[Any, ...]] = set()
    for idx, ins in enumerate(insns[:360]):
        mn = ins.mnemonic
        ops = ins.operands
        if mn in ("mov", "lea") and len(ops) == 2 and ops[0].type == X86_OP_REG:
            rn0 = ins.reg_name(ops[0].reg)
            canon0 = GPR_TABLE[rn0][0] if rn0 in GPR_TABLE else rn0
            if mn == "mov" and ops[1].type == X86_OP_REG:
                rn1 = ins.reg_name(ops[1].reg)
                canon1 = GPR_TABLE[rn1][0] if rn1 in GPR_TABLE else rn1
                if canon1 in reg_alias:
                    reg_alias[canon0] = reg_alias[canon1]
                else:
                    reg_alias.pop(canon0, None)
            elif mn == "lea" and ops[1].type == X86_OP_MEM and ops[1].mem.base and not ops[1].mem.index:
                rb = ins.reg_name(ops[1].mem.base)
                canon_b = GPR_TABLE[rb][0] if rb in GPR_TABLE else rb
                al_b = reg_alias.get(canon_b)
                if al_b is not None and al_b[0] == "arg" and abs(ops[1].mem.disp) <= 0x100:
                    reg_alias[canon0] = al_b
                else:
                    reg_alias.pop(canon0, None)
            elif mn == "mov" and ops[1].type == X86_OP_MEM and ops[1].mem.base and not ops[1].mem.index and ops[1].size == 8:
                rb = ins.reg_name(ops[1].mem.base)
                canon_b = GPR_TABLE[rb][0] if rb in GPR_TABLE else rb
                al_b = reg_alias.get(canon_b)
                disp = int(ops[1].mem.disp)
                if al_b is not None and al_b[0] == "arg" and 0 <= disp <= 0x200:
                    reg_alias[canon0] = ("fld", int(al_b[1]), disp)
                else:
                    reg_alias.pop(canon0, None)
            elif ops[1].type == X86_OP_MEM:
                reg_alias.pop(canon0, None)
        elif mn == "sub" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
            rn_d = ins.reg_name(ops[0].reg)
            rn_s = ins.reg_name(ops[1].reg)
            cd = GPR_TABLE[rn_d][0] if rn_d in GPR_TABLE else rn_d
            cs = GPR_TABLE[rn_s][0] if rn_s in GPR_TABLE else rn_s
            al_end = reg_alias.get(cd)
            al_beg = reg_alias.get(cs)
            if al_beg is not None and al_end is not None:
                stride = 16
                thresh = 44
                saw_shift = False
                saw_mul = False
                for j in range(idx + 1, min(len(insns), idx + 20)):
                    nj = insns[j]
                    jops = nj.operands
                    if nj.mnemonic in ("mulx", "imul"):
                        saw_mul = True
                        continue
                    if (
                        (not saw_mul)
                        and nj.mnemonic in ("sar", "shr")
                        and len(jops) == 2
                        and jops[0].type == X86_OP_REG
                        and jops[1].type == X86_OP_IMM
                    ):
                        jrn0 = nj.reg_name(jops[0].reg)
                        jcanon0 = GPR_TABLE[jrn0][0] if jrn0 in GPR_TABLE else jrn0
                        if jcanon0 == cd:
                            sh = int(jops[1].imm)
                            if 1 <= sh <= 8:
                                stride = 1 << sh
                                saw_shift = True
                    elif nj.mnemonic == "cmp" and len(jops) == 2 and jops[1].type == X86_OP_IMM:
                        cimm = int(jops[1].imm)
                        if 2 <= cimm < 64:
                            thresh = min(64, max(44, cimm + 3))
                        elif (not saw_shift) and 64 <= cimm <= 0x2000:
                            elem_k = 0
                            for k_ins in insns[idx : min(len(insns), idx + 36)]:
                                kops = k_ins.operands
                                if (
                                    k_ins.mnemonic == "lea"
                                    and len(kops) == 2
                                    and kops[1].type == X86_OP_MEM
                                    and kops[1].mem.base
                                    and not kops[1].mem.index
                                    and int(kops[1].mem.disp) < 0
                                ):
                                    kimm = -int(kops[1].mem.disp)
                                    if 4 <= kimm <= 128 and (kimm % 4) == 0 and ((cimm % kimm) == 0 or ((cimm - 1) % kimm) == 0):
                                        elem_k = kimm
                                        break
                            if elem_k == 0:
                                for k_ins in insns[idx : min(len(insns), idx + 36)]:
                                    kops = k_ins.operands
                                    if k_ins.mnemonic in ("add", "sub") and len(kops) == 2 and kops[0].type == X86_OP_REG and kops[1].type == X86_OP_IMM:
                                        krn0 = k_ins.reg_name(kops[0].reg)
                                        kcanon0 = GPR_TABLE[krn0][0] if krn0 in GPR_TABLE else krn0
                                        if kcanon0 == "rsp":
                                            continue
                                        kimm = int(kops[1].imm)
                                        if 4 <= kimm <= 128 and (kimm % 4) == 0 and (cimm % kimm) == 0 and 8 <= (cimm // kimm) <= 96:
                                            elem_k = kimm
                                            break
                            if elem_k == 0 and (cimm % 33) == 0 and 4 <= (cimm // 33) <= 128 and ((cimm // 33) % 4) == 0:
                                elem_k = cimm // 33
                            if elem_k == 0 and (cimm % 32) == 0 and 4 <= (cimm // 32) <= 128 and ((cimm // 32) % 4) == 0:
                                elem_k = cimm // 32
                            if elem_k == 0 and ((cimm - 1) % 32) == 0 and 4 <= ((cimm - 1) // 32) <= 128 and (((cimm - 1) // 32) % 4) == 0:
                                elem_k = (cimm - 1) // 32
                            if elem_k == 0:
                                for cand_k in (64, 48, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4):
                                    if (cimm % cand_k) == 0 and 8 <= (cimm // cand_k) <= 96:
                                        elem_k = cand_k
                                        break
                            if elem_k > 0:
                                stride = elem_k
                                thresh = min(64, max(44, (cimm // elem_k) + 10))
                            else:
                                stride = 1
                                thresh = min(0x1800, cimm + 0x40)
                        break
                if al_beg[0] == "arg" and al_end[0] == "arg" and al_beg[1] != al_end[1]:
                    k = ("arg", int(al_beg[1]), int(al_end[1]))
                    if k not in seen_h:
                        seen_h.add(k)
                        hints.append(("arg", int(al_beg[1]), int(al_end[1]), stride, thresh))
                elif al_beg[0] == "fld" and al_end[0] == "fld" and al_beg[1] == al_end[1] and al_beg[2] != al_end[2]:
                    k = ("fld", int(al_beg[1]), int(al_beg[2]), int(al_end[2]))
                    if k not in seen_h:
                        seen_h.add(k)
                        hints.append(("fld", int(al_beg[1]), int(al_beg[2]), int(al_end[2]), stride, thresh))
    _PTR_SPAN_CACHE[ck] = hints
    return hints

def _extract_v19_rdata_floats(pe: PeContext | None, rva: int, sz: int) -> tuple[list[float], list[float]]:
    """Extract finite f32 and f64 `.rdata` constants referenced by RIP-relative SIMD/scalar float insns."""
    if pe is None:
        return [], []
    ck = (str(pe.db_path), rva, sz)
    if ck in _RDATA_FP_CACHE:
        return _RDATA_FP_CACHE[ck]
    f32_vals: list[float] = []
    f64_vals: list[float] = []
    seen32: set[int] = set()
    seen64: set[int] = set()
    try:
        insns = pe.disasm(rva, min(sz, 3200))
    except Exception:
        insns = []
    _BCAST_FP_LOAD_MNEMS = ("vpbroadcastd", "vpbroadcastq", "vbroadcastss", "vbroadcastsd")
    for ins in insns:
        mn = ins.mnemonic
        if not (mn.endswith(("ss", "sd", "ps", "pd")) or mn in _BCAST_FP_LOAD_MNEMS):
            continue
        for op in ins.operands:
            if op.type != X86_OP_MEM or op.mem.base != X86_REG_RIP or op.mem.index != 0:
                continue
            tgt_rva = (ins.address - get_image_base()) + ins.size + op.mem.disp
            if tgt_rva <= 0 or _is_writable_rva(pe, tgt_rva):
                continue
            try:
                is_bcast = mn in _BCAST_FP_LOAD_MNEMS
                is_pd = mn.endswith(("sd", "pd", "q"))
                is_vec = mn.endswith(("ps", "pd"))
                nread = (8 if is_pd else 4) if is_bcast else (16 if (is_vec or op.size >= 16) else (8 if is_pd else 4))
                bs = pe.read_bytes(tgt_rva, nread)
            except Exception:
                continue
            if is_pd:
                for off in range(0, len(bs) - 7, 8):
                    bits = struct.unpack_from("<Q", bs, off)[0]
                    if bits in seen64:
                        continue
                    seen64.add(bits)
                    val = struct.unpack_from("<d", bs, off)[0]
                    if math.isfinite(val) and (val == 0.0 or 1e-5 <= abs(val) <= 1e7):
                        f64_vals.append(val)
                        if len(f64_vals) >= 16:
                            break
            else:
                for off in range(0, len(bs) - 3, 4):
                    bits = struct.unpack_from("<I", bs, off)[0]
                    if bits in seen32:
                        continue
                    seen32.add(bits)
                    val = struct.unpack_from("<f", bs, off)[0]
                    if math.isfinite(val) and (val == 0.0 or 1e-5 <= abs(val) <= 1e7):
                        f32_vals.append(val)
                        if len(f32_vals) >= 20:
                            break
    res = (f32_vals[:20], f64_vals[:16])
    _RDATA_FP_CACHE[ck] = res
    return res

def _has_rdata_inf_const_v19(pe: PeContext | None, rva: int, sz: int) -> bool:
    if pe is None:
        return False
    ck = (str(pe.db_path), rva, sz)
    cached = _RDATA_INF_CACHE.get(ck)
    if cached is not None:
        return cached
    found = False
    try:
        insns = pe.disasm(rva, min(sz, 4096))
    except Exception:
        insns = []
    _INT_FP_LOAD_MNEMS = frozenset({
        "vpbroadcastd", "vpbroadcastq", "vbroadcastss", "vbroadcastsd",
        "vmovd", "vmovq", "movd", "movq", "vmovdqa", "vmovdqu", "movdqa", "movdqu",
    })
    for ins in insns:
        mn = ins.mnemonic
        if not (mn.endswith(("ss", "sd", "ps", "pd")) or mn in _INT_FP_LOAD_MNEMS):
            continue
        is_pd = mn.endswith(("sd", "pd", "q"))
        is_vec = mn.endswith(("ps", "pd", "dqa", "dqu"))
        is_bcast = mn.startswith(("vbroadcast", "vpbroadcast"))
        for op in ins.operands:
            if op.type != X86_OP_MEM or op.mem.base != X86_REG_RIP or op.mem.index != 0:
                continue
            tgt_rva = (ins.address - get_image_base()) + ins.size + op.mem.disp
            if tgt_rva <= 0 or _is_writable_rva(pe, tgt_rva):
                continue
            try:
                nread = (8 if is_pd else 4) if is_bcast else (16 if (is_vec or op.size >= 16) else (8 if is_pd else 4))
                bs = pe.read_bytes(tgt_rva, nread)
            except Exception:
                continue
            if is_pd:
                for off in range(0, len(bs) - 7, 8):
                    if struct.unpack_from("<Q", bs, off)[0] == 0x7FF0000000000000:
                        found = True
                        break
            else:
                for off in range(0, len(bs) - 3, 4):
                    if struct.unpack_from("<I", bs, off)[0] == 0x7F800000:
                        found = True
                        break
            if found:
                break
        if found:
            break
    _RDATA_INF_CACHE[ck] = found
    return found

def _has_f16c_v19(pe: PeContext | None, rva: int, sz: int) -> bool:
    if pe is None:
        return False
    ck = (str(pe.db_path), rva, sz)
    cached = _F16C_CACHE.get(ck)
    if cached is not None:
        return cached
    try:
        insns = pe.disasm(rva, min(sz, 16000))
    except Exception:
        insns = []
    found = any(ins.mnemonic in ("vcvtph2ps", "vcvtps2ph") for ins in insns)
    _F16C_CACHE[ck] = found
    return found

def _apply_v19_fp_profile(
    tw: list[tuple[int, bytes]],
    mode: int,
    arg_ptrs: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Bounds-safe float profile modes 1-5 across heap buffers and deep nodes."""
    ap = arg_ptrs or set()
    alt_vals = (-8.0, 12.0, -4.0, 16.0)
    vals_45 = (0.5, 1.0, 0.25, 1.5) if mode == 4 else (12.0, 16.0, 20.0, 24.0)
    out_tw: list[tuple[int, bytes]] = []
    for va, data in tw:
        is_special_node = (
            va == get_leaf_node_base()
            or va == _LEA_GLOB_LEAF_VA
            or (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
        )
        is_excluded = (
            va == _VTABLE_RICH_VA
            or (_SWISS_DEEP_PTR_BASE <= va < _SWISS_DEEP_PTR_BASE + 0x80000)
            or (_SWISS_ARR_BASE <= va < _SWISS_ARR_BASE + 0x80000)
            or (_REPAIR_PAGE_BASE <= va < _REPAIR_PAGE_BASE + 0x100000)
            or (_LEA_GLOB_PTR_BASE <= va < _LEA_GLOB_PTR_BASE + 0x40000)
        )
        if mode in (1, 2, 3):
            if (
                get_heap_base() <= va < get_heap_base() + 0x1000000
                and not is_special_node
                and not is_excluded
                and len(data) >= 16
            ):
                buf = bytearray(data)
                lim = min(len(buf), 0x400)
                for off in range(0, max(0, lim - 7), 8):
                    q = struct.unpack_from("<Q", buf, off)[0]
                    if is_known_sandbox_or_pe_va(q):
                        continue
                    for sub in (0, 4):
                        if off + sub + 4 > len(buf):
                            continue
                        if mode == 1:
                            fv = 0.0
                        elif mode == 2:
                            fv = 16.0 + (((off + sub) // 4) % 8) * 2.0
                        else:
                            fv = alt_vals[((off + sub) // 4) & 3]
                        struct.pack_into("<f", buf, off + sub, fv)
                out_tw.append((va, bytes(buf)))
            else:
                out_tw.append((va, data))
        elif mode == 5 and is_special_node:
            buf = bytearray(data)
            if len(buf) < 0x200:
                buf.extend(b"\x00" * (0x200 - len(buf)))
            lim = min(len(buf), 0x200)
            for off in range(0x10, max(0x10, lim - 3), 4):
                if 0x28 <= off < 0x30:
                    continue
                struct.pack_into("<f", buf, off, vals_45[(off // 4) & 3])
            out_tw.append((va, bytes(buf)))
        elif (
            not is_special_node
            and not is_excluded
            and ((va in ap) or (get_heap_base() + 0x100000 <= va < get_heap_base() + 0x900000))
            and len(data) >= 16
        ):
            buf = bytearray(data)
            lim = min(len(buf), 0x400)
            for off in range(0, max(0, lim - 7), 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if is_known_sandbox_or_pe_va(q):
                    continue
                for sub in (0, 4):
                    if off + sub + 4 <= len(buf):
                        struct.pack_into("<f", buf, off + sub, vals_45[((off + sub) // 4) & 3])
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    return out_tw

def _apply_v19_rdata_fp_profile(
    tw: list[tuple[int, bytes]],
    mode: int,
    f32_vals: list[float],
    f64_vals: list[float],
    arg_ptrs: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Populate distinct non-collinear per-buffer float vectors derived from `.rdata` constants."""
    ap = arg_ptrs or set()
    cands32: list[float] = []
    for v in f32_vals[:8]:
        cands32.extend((v, v + 1.0, v - 1.0, -v, v * 0.5))
    cands32.extend((0.0, 1.0, -1.0, 0.5, -0.5, 2.5, -3.25, 12.0, -16.0, 0.01, -0.25, 8.0))
    cands32 = [x for x in cands32 if math.isfinite(x) and abs(x) <= 1e7]
    if not cands32:
        cands32 = [0.5, -1.0, 2.5, -4.0]
    cands64: list[float] = []
    for v in f64_vals[:6]:
        cands64.extend((v, v + 1.0, v - 1.0, -v))
    cands64.extend((0.0, 1.0, -1.5, 4.0, -8.0))
    cands64 = [x for x in cands64 if math.isfinite(x) and abs(x) <= 1e7]

    out_tw: list[tuple[int, bytes]] = []
    buf_ord = 0
    n32 = len(cands32)
    n64 = len(cands64)
    for va, data in tw:
        is_special = (
            va == get_leaf_node_base()
            or va == _LEA_GLOB_LEAF_VA
            or (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
        )
        is_excluded = (
            va == _VTABLE_RICH_VA
            or (_SWISS_DEEP_PTR_BASE <= va < _SWISS_DEEP_PTR_BASE + 0x80000)
            or (_SWISS_ARR_BASE <= va < _SWISS_ARR_BASE + 0x80000)
            or (_REPAIR_PAGE_BASE <= va < _REPAIR_PAGE_BASE + 0x100000)
            or (_LEA_GLOB_PTR_BASE <= va < _LEA_GLOB_PTR_BASE + 0x40000)
        )
        if not is_special and not is_excluded and ((va in ap) or (get_heap_base() + 0x100000 <= va < get_heap_base() + 0x900000)) and len(data) >= 16:
            buf = bytearray(data)
            lim = min(len(buf), 0x800)
            shift = (buf_ord * 5 + mode * 3) % max(1, n32)
            sign_flip = -1.0 if ((mode == 2 and (buf_ord & 1) == 1) or mode == 4) else 1.0
            if mode == 3 and n64 > 0:
                for off in range(0, max(0, lim - 7), 8):
                    idx_v = (shift + (off // 8)) % n64
                    fv = cands64[idx_v] * (sign_flip if (off & 8) else 1.0)
                    struct.pack_into("<d", buf, off, fv)
            else:
                for off in range(0, max(0, lim - 3), 4):
                    if mode in (1, 2):
                        qb = off & ~7
                        if qb + 8 <= len(buf):
                            q = struct.unpack_from("<Q", buf, qb)[0]
                            if is_known_sandbox_or_pe_va(q):
                                continue
                    lane = off // 4
                    idx_v = (shift + lane + (buf_ord * (1 + (lane & 3)))) % n32
                    fv = cands32[idx_v] * (sign_flip if ((lane + buf_ord) & 1) else 1.0)
                    if mode == 4 and (lane & 3) == 3:
                        fv = -abs(fv) - 0.5
                    struct.pack_into("<f", buf, off, fv)
            buf_ord += 1
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    return out_tw

def _apply_v19_small_idx_profile(
    tw: list[tuple[int, bytes]],
    mode: int,
    arg_ptrs: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Overwrite non-pointer 32-bit heap slots with small valid indices to avoid scaled array OOB faults."""
    ap = arg_ptrs or set()
    vals = (0, 1, 2, 1) if mode == 1 else (3, 1, 2, 0)
    out_tw: list[tuple[int, bytes]] = []
    for va, data in tw:
        is_excluded = (
            va == _VTABLE_RICH_VA
            or va == get_leaf_node_base()
            or va == _LEA_GLOB_LEAF_VA
            or (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
            or (_SWISS_DEEP_PTR_BASE <= va < _SWISS_DEEP_PTR_BASE + 0x80000)
            or (_SWISS_ARR_BASE <= va < _SWISS_ARR_BASE + 0x80000)
            or (_REPAIR_PAGE_BASE <= va < _REPAIR_PAGE_BASE + 0x100000)
            or (_LEA_GLOB_PTR_BASE <= va < _LEA_GLOB_PTR_BASE + 0x40000)
        )
        if not is_excluded and ((va in ap) or (get_heap_base() + 0x100000 <= va < get_heap_base() + 0x900000)) and len(data) >= 16:
            buf = bytearray(data)
            lim = min(len(buf), 0x400)
            for off in range(0, max(0, lim - 7), 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if is_known_sandbox_or_pe_va(q):
                    continue
                for sub in (0, 4):
                    if off + sub + 4 <= len(buf):
                        struct.pack_into("<I", buf, off + sub, vals[((off + sub) // 4) & 3])
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    return out_tw

def _extract_v19_wait_loop_mocks(pe: PeContext | None, rec: dict[str, Any]) -> list[tuple[int, int, int, bool]]:
    """Detect spin/wait loops and RWLock loops -> `(tgt_rva, exit_val, byte_w, is_rwlock)`."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = ("v16", str(pe.db_path), rva, sz)
    if ck in _WAIT_OWM_CACHE:
        return _WAIT_OWM_CACHE[ck]  # type: ignore[return-value]
    try:
        insns = pe.disasm(rva, min(sz, 16000))
    except Exception:
        insns = []
    addr_to_i = {ins.address: idx for idx, ins in enumerate(insns)}
    out: list[tuple[int, int, int, bool]] = []
    seen_tgt: set[int] = set()
    _jcc_wait = ("je", "jz", "jne", "jnz", "jge", "jg", "jle", "jl", "jae", "ja", "jbe", "jb")
    for idx, ins in enumerate(insns):
        if ins.mnemonic != "call" or not ins.operands or ins.operands[0].type != X86_OP_IMM:
            continue
        tgt_rva = int(ins.operands[0].imm) - get_image_base()
        if tgt_rva <= 0 or tgt_rva in seen_tgt:
            continue
        is_r6180 = (tgt_rva == 0x6180)
        max_back = 0x180 if is_r6180 else 0x140
        jmp_back_i = -1
        loop_top_i = -1
        for k in range(idx + 1, min(len(insns), idx + 12)):
            jk = insns[k]
            if (jk.mnemonic == "jmp" or (is_r6180 and jk.mnemonic in _jcc_wait)) and jk.operands and jk.operands[0].type == X86_OP_IMM:
                dst = int(jk.operands[0].imm)
                if 0 < ins.address - dst <= max_back and dst in addr_to_i:
                    jmp_back_i = k
                    loop_top_i = addr_to_i[dst]
                    break
        if loop_top_i < 0:
            continue
        loop_end_va = insns[jmp_back_i].address + insns[jmp_back_i].size
        found_val: int | None = None
        byte_w = 8 if is_r6180 else 4
        for j in range(loop_top_i, idx):
            nj = insns[j]
            jops = nj.operands
            if nj.mnemonic in ("cmp", "test") and len(jops) == 2:
                jcc_ins = None
                for off_j in (1, 2, 3):
                    if j + off_j < idx and insns[j + off_j].mnemonic in _jcc_wait:
                        jcc_ins = insns[j + off_j]
                        break
                if jcc_ins is None or not jcc_ins.operands or jcc_ins.operands[0].type != X86_OP_IMM:
                    continue
                exit_va = int(jcc_ins.operands[0].imm)
                if not (exit_va >= loop_end_va or exit_va < insns[loop_top_i].address):
                    continue
                op_w = int(getattr(jops[0], "size", 4) or 4)
                jmn = jcc_ins.mnemonic
                if nj.mnemonic == "cmp":
                    if jops[1].type == X86_OP_IMM:
                        cimm = int(jops[1].imm) & 0xFFFFFFFFFFFFFFFF
                        if jmn in ("je", "jz") and 0 <= cimm <= 0xFFFFFFFF:
                            found_val, byte_w = cimm, (8 if op_w == 8 else 4)
                            break
                        if jmn in ("jne", "jnz") and cimm == 0:
                            found_val, byte_w = 1, (8 if op_w == 8 else 4)
                            break
                        if jmn in ("jge", "jae"):
                            found_val, byte_w = cimm, (8 if op_w == 8 else 4)
                            break
                        if jmn in ("jg", "ja"):
                            found_val, byte_w = (cimm + 1) & 0xFFFFFFFFFFFFFFFF, (8 if op_w == 8 else 4)
                            break
                        if jmn in ("jle", "jl", "jbe", "jb"):
                            found_val, byte_w = 0, (8 if op_w == 8 else 4)
                            break
                    elif jops[1].type == X86_OP_REG and jmn in ("jge", "jg", "jae", "ja", "jle", "jl", "jbe", "jb", "je", "jz"):
                        # Resolve constant loaded into rhs_reg before loop (e.g. RWLock `cmp rax, r13; jge` -> 0x100000000)
                        rhs_c = GPR_TABLE.get(nj.reg_name(jops[1].reg), ("",))[0]
                        est_val: int | None = None
                        for bk in range(idx - 1, max(-1, loop_top_i - 40), -1):
                            bi = insns[bk]
                            bops = bi.operands
                            if not bops or bops[0].type != X86_OP_REG:
                                continue
                            bc = GPR_TABLE.get(bi.reg_name(bops[0].reg), ("",))[0]
                            if bc != rhs_c:
                                continue
                            if bi.mnemonic in ("mov", "movabs") and len(bops) == 2 and bops[1].type == X86_OP_IMM:
                                est_val = int(bops[1].imm) & 0xFFFFFFFFFFFFFFFF
                                break
                            if bi.mnemonic in ("xor", "sub") and len(bops) == 2 and bops[1].type == X86_OP_REG:
                                if GPR_TABLE.get(bi.reg_name(bops[1].reg), ("",))[0] == rhs_c:
                                    est_val = 0
                                    break
                        if est_val is not None:
                            found_val = (est_val + 1) if jmn in ("jg", "ja") else (0 if jmn in ("jle", "jl", "jbe", "jb") else est_val)
                            byte_w = 8 if op_w == 8 else 4
                            break
                        if is_r6180 and op_w == 8:
                            found_val, byte_w = (0 if jmn in ("jle", "jl", "jbe", "jb") else 0x100000000), 8
                            break
                elif nj.mnemonic == "test":
                    if jops[1].type == X86_OP_IMM:
                        cimm = int(jops[1].imm) & 0xFFFFFFFFFFFFFFFF
                        if jmn in ("je", "jz"):
                            found_val, byte_w = 0, (8 if op_w == 8 else 4)
                            break
                        if jmn in ("jne", "jnz") and 0 < cimm <= 0xFFFFFFFF:
                            found_val, byte_w = cimm, (8 if op_w == 8 else 4)
                            break
                    elif jops[0].type == X86_OP_REG and jops[1].type == X86_OP_REG:
                        if jmn in ("je", "jz"):
                            found_val, byte_w = 0, (8 if op_w == 8 else 4)
                            break
                        found_val, byte_w = 1, (8 if op_w == 8 else 4)
                        break
        if found_val is None and is_r6180:
            found_val, byte_w = 0x100000000, 8
        if found_val is not None:
            seen_tgt.add(tgt_rva)
            out.append((tgt_rva, int(found_val), int(byte_w), bool(is_r6180)))
            if len(out) >= 4:
                break
    _WAIT_OWM_CACHE[ck] = out  # type: ignore[assignment]
    return out

_HASH_PROBE_CACHE: dict[tuple[str, int, int], bool] = {}

def _has_hash_probe_loop(pe: PeContext | None, rec: dict[str, Any]) -> bool:
    """Detect `(idx + 1) & mask` reg-reg hash-probe loops that spin infinitely when mask == 0."""
    if pe is None:
        return False
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _HASH_PROBE_CACHE:
        return _HASH_PROBE_CACHE[ck]
    res = False
    try:
        insns = pe.disasm(rva, min(sz, 16000))
    except Exception:
        insns = []
    for idx, ins in enumerate(insns):
        mn = ins.mnemonic
        if mn.startswith("j") and ins.operands and ins.operands[0].type == X86_OP_IMM:
            dst = int(ins.operands[0].imm)
            if 0 < ins.address - dst <= 0x180:
                for j in range(max(0, idx - 25), idx):
                    ji = insns[j]
                    if ji.mnemonic == "and" and len(ji.operands) == 2 and ji.operands[0].type == X86_OP_REG and ji.operands[1].type == X86_OP_REG:
                        res = True
                        break
        if res:
            break
    _HASH_PROBE_CACHE[ck] = res
    return res

def _apply_v19_hash_mask_profile(
    tw: list[tuple[int, bytes]],
    args: list[Any],
    pks: list[str],
    deref: dict[int, tuple[int, int]],
    mode: int,
    rec: dict[str, Any],
    ic_glob_excl: set[int] | None = None,
    pe: PeContext | None = None,
    skip_arg_idxs: set[int] | None = None,
) -> tuple[list[tuple[int, bytes]], list[Any]]:
    """Populate hash-table capacity/mask (`(8, 1)`/`(7, 7)`) and ptr-aligned SwissTable EMPTY control groups."""
    is_swiss_hm = _pe_has_swisstable_v22(pe, rec) if pe is not None else False
    mask_v = 1 if (mode == 3 and is_swiss_hm) else ((7 if mode == 1 else 3) if is_swiss_hm else (8 if mode == 1 else 7))
    strides_hm = _extract_swisstable_strides(pe, rec) if (is_swiss_hm and pe is not None) else []
    st_sw = max(16, min(16384, ((strides_hm[0] if strides_hm else 0x190) + 15) & ~15))
    skip_ai = skip_arg_idxs or set()
    new_args = list(args)
    for ai, a in enumerate(new_args):
        if ai in skip_ai:
            continue
        pk = pks[ai] if ai < len(pks) else "u64"
        if pk in ("u64", "u32") and ai not in deref and isinstance(a, int) and not (is_known_sandbox_or_pe_va(a)):
            new_args[ai] = mask_v
    ap = {int(a) for a in new_args if isinstance(a, int) and get_heap_base() <= a < get_heap_base() + 0x1000000}

    def _is_hm_excl(v_x: int) -> bool:
        return (
            v_x == _VTABLE_RICH_VA
            or v_x == get_leaf_node_base()
            or v_x == _LEA_GLOB_LEAF_VA
            or (get_deep_heap_ptr_base() <= v_x < get_deep_heap_ptr_base() + 0x20000)
            or (_SWISS_DEEP_PTR_BASE <= v_x < _SWISS_DEEP_PTR_BASE + 0x80000)
            or (_SWISS_ARR_BASE <= v_x < _SWISS_ARR_BASE + 0x80000)
            or (_REPAIR_PAGE_BASE <= v_x < _REPAIR_PAGE_BASE + 0x100000)
            or (_LEA_GLOB_PTR_BASE <= v_x < _LEA_GLOB_PTR_BASE + 0x40000)
        )

    ptr_targets: set[int] = set()
    if is_swiss_hm:
        for va_s, data_s in tw:
            if not _is_hm_excl(va_s) and len(data_s) >= 16 and any(va_s <= a < va_s + len(data_s) for a in ap):
                lim_s = min(len(data_s), 0x1000)
                for off_s in range(0, max(0, lim_s - 7), 8):
                    q_s = struct.unpack_from("<Q", data_s, off_s)[0]
                    if get_heap_base() <= q_s < get_heap_base() + 0x900000:
                        ptr_targets.add(q_s)

    out_tw: list[tuple[int, bytes]] = []
    _sw_ctrl = bytes([0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x80])
    _sw_all_empty = bytes([0x80] * 16)
    _sw_full = bytes(range(16))
    n_grps_hm = 4 if st_sw > 4096 else 10
    hm_cap_len = 0x20000 if st_sw > 4096 else 0x10000
    for va, data in tw:
        is_excluded = _is_hm_excl(va)
        is_arg_buf = any(va <= a < va + len(data) for a in ap)
        if not is_excluded and is_arg_buf and len(data) >= 16:
            buf = bytearray(data)
            lim = min(len(buf), 0x800)
            for off in range(0, max(0, lim - 7), 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if is_known_sandbox_or_pe_va(q):
                    continue
                if mode == 1:
                    struct.pack_into("<II", buf, off, 8, 1)
                elif mode == 3:
                    struct.pack_into("<II", buf, off, 1, 0)
                else:
                    struct.pack_into("<II", buf, off, 7, 7)
            out_tw.append((va, bytes(buf)))
        elif not is_excluded and (get_heap_base() <= va < get_heap_base() + 0x900000) and len(data) >= 16:
            buf = bytearray(data)
            lim = min(len(buf), 0x800)
            for off in range(0, max(0, lim - 7), 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if is_known_sandbox_or_pe_va(q):
                    continue
                if mode == 1 and (off % 0x100) == 0:
                    struct.pack_into("<Q", buf, off, 1)
                else:
                    buf[off : off + 8] = bytes(8)
            if is_swiss_hm:
                base_offs_hm = sorted({0} | {q_t - va for q_t in ptr_targets if va <= q_t < va + max(len(buf), 0x1000)})
                need_len_hm = max(len(buf), min(hm_cap_len, max(base_offs_hm) + n_grps_hm * st_sw + 16))
                if len(buf) < need_len_hm:
                    buf.extend(bytes(need_len_hm - len(buf)))
                slot_stride = max(4, (st_sw - 16) // 16) if st_sw >= 80 else 4
                for b_off in base_offs_hm:
                    is_tgt_bo = (va + b_off) in ptr_targets
                    for gi in range(n_grps_hm):
                        g_off = b_off + gi * st_sw
                        if g_off + 16 > len(buf):
                            break
                        if mode == 3:
                            grp_ctl = _sw_all_empty
                        elif mode == 2 and gi == 0:
                            grp_ctl = _sw_full
                        else:
                            grp_ctl = _sw_ctrl
                        q0 = struct.unpack_from("<Q", buf, g_off)[0]
                        q8 = struct.unpack_from("<Q", buf, g_off + 8)[0]
                        has_img_p = (get_image_base() <= q0 < get_image_base() + 0x10000000) or (get_image_base() <= q8 < get_image_base() + 0x10000000)
                        has_any_p = (is_known_sandbox_or_pe_va(q0)) or (is_known_sandbox_or_pe_va(q8))
                        if (not has_img_p) if (is_tgt_bo or gi >= 1) else (not has_any_p):
                            buf[g_off : g_off + 16] = grp_ctl
                        for si_k in range(16):
                            pk_off = g_off + 16 + si_k * slot_stride
                            if pk_off + 4 <= len(buf):
                                q_k = struct.unpack_from("<Q", buf, pk_off & ~7)[0] if ((pk_off & ~7) + 8 <= len(buf)) else 0
                                if not (is_known_sandbox_or_pe_va(q_k)):
                                    struct.pack_into("<I", buf, pk_off, si_k + 1)
            out_tw.append((va, bytes(buf)))
        elif is_swiss_hm and (va == _LEA_GLOB_LEAF_VA or (_LEA_GLOB_PTR_BASE + 0x18000 <= va < _LEA_GLOB_PTR_BASE + 0x20000)) and len(data) >= 16:
            buf = bytearray(data)
            need_len_gl = max(len(buf), min(hm_cap_len, n_grps_hm * st_sw + 16))
            if len(buf) < need_len_gl:
                buf.extend(bytes(need_len_gl - len(buf)))
            for gi in range(n_grps_hm):
                g_off = gi * st_sw
                if g_off + 16 > len(buf):
                    break
                if mode == 3:
                    buf[g_off : g_off + 16] = _sw_all_empty
                elif mode == 2 and gi == 0:
                    buf[g_off : g_off + 16] = _sw_full
                else:
                    buf[g_off : g_off + 16] = _sw_ctrl
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    if is_swiss_hm and ptr_targets:
        out_tw = [
            (va_o, d_o)
            for va_o, d_o in out_tw
            if not (len(d_o) <= 16 and any(q_t <= va_o < q_t + 16 for q_t in ptr_targets))
        ]
    excl_g = ic_glob_excl or set()
    for rg in (rec.get("read_globals") or []):
        gr = int(rg[0])
        if gr in excl_g:
            continue
        gw = int(rg[1]) if len(rg) > 1 else 4
        is_d = bool(rg[2]) if len(rg) > 2 else False
        if not is_d and gw in (1, 2, 4, 8):
            gva = get_image_base() + gr
            if all(v != gva for v, _ in out_tw):
                out_tw.append((gva, struct.pack("<I" if gw <= 4 else "<Q", mask_v)))
    return out_tw, new_args

def _apply_v19_lock_heap_profile(
    tw: list[tuple[int, bytes]],
    mode: int,
    arg_ptrs: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Seed RWLock contention values (`0x10000`, `0x1000000`, `0x100000000`) into non-pointer heap struct fields."""
    lvals = {1: 0, 2: 0x10000, 3: 0x1000000, 4: 0x100000000}
    lv = lvals.get(mode, 0x10000)
    pay = struct.pack("<Q", lv)
    ap = arg_ptrs or set()
    out_tw: list[tuple[int, bytes]] = []
    for va, data in tw:
        is_excluded = (
            va == _VTABLE_RICH_VA
            or va == get_leaf_node_base()
            or va == _LEA_GLOB_LEAF_VA
            or (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
            or (_SWISS_DEEP_PTR_BASE <= va < _SWISS_DEEP_PTR_BASE + 0x80000)
            or (_SWISS_ARR_BASE <= va < _SWISS_ARR_BASE + 0x80000)
            or (_REPAIR_PAGE_BASE <= va < _REPAIR_PAGE_BASE + 0x100000)
            or (_LEA_GLOB_PTR_BASE <= va < _LEA_GLOB_PTR_BASE + 0x40000)
        )
        is_arg_buf = any(va <= a < va + len(data) for a in ap)
        if (not is_excluded) and (is_arg_buf or (get_heap_base() <= va < get_heap_base() + 0x900000)) and len(data) >= 16:
            buf = bytearray(data)
            lim = min(len(buf), 0x800)
            for off in range(0, max(0, lim - 7), 8):
                q = struct.unpack_from("<Q", buf, off)[0]
                if is_known_sandbox_or_pe_va(q):
                    continue
                buf[off:off + 8] = pay
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    return out_tw

_RWLOCK_SITE_CACHE: dict[tuple[str, int, int], tuple[list[tuple[int, int]], list[int], list[tuple[int, int]], list[int]]] = {}

_LEA_FN_CACHE: dict[tuple[str, int, int], list[int]] = {}

_CALL_RET_DEREF_CACHE: dict[tuple[str, int, int], bool] = {}

def _extract_v19_rwlock_sites(
    pe: PeContext | None,
    rec: dict[str, Any],
) -> tuple[list[tuple[int, int]], list[int], list[tuple[int, int]], list[int]]:
    """Extract `(glob_locks, glob_semas, heap_locks, heap_semas)` from `lock cmpxchg` sites."""
    if pe is None:
        return [], [], [], []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _RWLOCK_SITE_CACHE:
        return _RWLOCK_SITE_CACHE[ck]
    glob_locks: list[tuple[int, int]] = []
    glob_semas: list[int] = []
    heap_locks: list[tuple[int, int]] = []
    heap_semas: list[int] = []
    seen_gl: set[int] = set()
    seen_gs: set[int] = set()
    seen_hl: set[int] = set()
    seen_hs: set[int] = set()
    try:
        insns = pe.disasm(rva, min(sz, 24000))
    except Exception:
        insns = []
    for idx, ins in enumerate(insns):
        if ins.mnemonic != "lock cmpxchg":
            continue
        ops = ins.operands
        if len(ops) < 2 or ops[0].type != X86_OP_MEM:
            continue
        op0 = ops[0]
        m = op0.mem
        w = int(getattr(op0, "size", 4) or 4)
        magic_val = 0x01FF0000
        for bk in range(idx - 1, max(-1, idx - 13), -1):
            bi = insns[bk]
            if bi.mnemonic != "lea" or len(bi.operands) < 2 or bi.operands[1].type != X86_OP_MEM:
                continue
            disp_l = int(bi.operands[1].mem.disp)
            if disp_l == 0x10000:
                magic_val = 0x01FF0000
                break
            if disp_l == 0x100:
                magic_val = 0x01FFFF00
                break
        if m.base == X86_REG_RIP and m.index == 0:
            gva = int(ins.address) + int(ins.size) + int(m.disp)
            if w == 4 and gva not in seen_gl:
                seen_gl.add(gva)
                glob_locks.append((gva, magic_val))
            elif w == 8 and gva not in seen_gs:
                seen_gs.add(gva)
                glob_semas.append(gva)
        elif m.base != 0:
            base_c = GPR_TABLE.get(ins.reg_name(m.base), ("",))[0]
            off: int | None = None
            if m.disp > 0 and m.index == 0 and base_c != "rsp":
                off = int(m.disp)
            elif m.disp == 0 and m.index == 0 and base_c and base_c != "rsp":
                for bk in range(idx - 1, max(-1, idx - 80), -1):
                    bi = insns[bk]
                    bops = bi.operands
                    if (
                        bi.mnemonic == "lea"
                        and len(bops) == 2
                        and bops[0].type == X86_OP_REG
                        and bops[1].type == X86_OP_MEM
                        and bops[1].mem.base != 0
                        and bops[1].mem.index == 0
                        and bops[1].mem.base != X86_REG_RIP
                    ):
                        dc = GPR_TABLE.get(bi.reg_name(bops[0].reg), ("",))[0]
                        sc = GPR_TABLE.get(bi.reg_name(bops[1].mem.base), ("",))[0]
                        if dc == base_c and sc != "rsp" and 0 <= int(bops[1].mem.disp) <= 0x10000:
                            off = int(bops[1].mem.disp)
                            break
            if off is None and m.disp == 0 and m.index == 0 and base_c and base_c != "rsp":
                off = 0
            if off is not None and 0 <= off <= 0x10000:
                if w == 4 and off not in seen_hl:
                    seen_hl.add(off)
                    heap_locks.append((off, magic_val))
                elif w == 8 and off not in seen_hs:
                    seen_hs.add(off)
                    heap_semas.append(off)
    res_rw = (glob_locks, glob_semas, heap_locks, heap_semas)
    _RWLOCK_SITE_CACHE[ck] = res_rw
    return res_rw

def _apply_v19_rwlock_profile(
    tw: list[tuple[int, bytes]],
    mode: int,
    pe: PeContext | None,
    rec: dict[str, Any],
    arg_ptrs: set[int] | None = None,
    ic_glob_excl: set[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Precision patch ONLY extracted lock32/sema64 fields on RWLock globals and arg structs (up to +0x10000)."""
    glob_locks, glob_semas, heap_locks, heap_semas = _extract_v19_rwlock_sites(pe, rec)
    sema_v = {1: 0, 2: 0x100, 3: 0x100000080, 4: 0x100000000, 5: 0x180, 6: 0x100000080}.get(mode, 0x100)
    ap = arg_ptrs or set()
    excl_g = ic_glob_excl or set()

    def _is_protected_ptr(qv: int) -> bool:
        return (
            (_SWISS_ARR_BASE <= qv < _SWISS_ARR_BASE + 0x80000)
            or (qv == _VTABLE_RICH_VA)
            or (get_mock_stub_base() <= qv < get_mock_stub_base() + 0x100000)
            or (get_image_base() <= qv < get_image_base() + 0x10000000)
        )

    def _lock_val(mag_l: int) -> int:
        if mode == 1:
            return 0
        if mode in (5, 6):
            return 0x10000
        return mag_l

    out_tw: list[tuple[int, bytes]] = []
    stamped_wide: set[tuple[int, int]] = set()
    for va, data in tw:
        matched_aps = [a for a in ap if va <= a < va + max(len(data), 0x400)]
        is_lea_g = (_LEA_GLOB_PTR_BASE <= va < _LEA_GLOB_PTR_BASE + 0x20000)
        is_deep_h = (get_deep_heap_ptr_base() <= va < get_deep_heap_ptr_base() + 0x20000)
        if (heap_locks or heap_semas) and (matched_aps or is_lea_g or is_deep_h):
            buf = bytearray(data)
            if matched_aps:
                all_rw_offs = [o for o, _ in heap_locks if o < 0x2000] + [o for o in heap_semas if o < 0x2000]
                if all_rw_offs:
                    max_need = max(((a - va) + off_rw + 8) for a in matched_aps for off_rw in all_rw_offs)
                    if len(buf) < max_need <= 0x2000:
                        target_len = min(0x2000, ((max_need + 63) // 64) * 64)
                        buf.extend(bytes(target_len - len(buf)))
            base_specs: list[tuple[int, int]] = [(a - va, max(len(buf), 0x10000)) for a in matched_aps]
            if is_lea_g:
                base_specs.append((0, len(buf)))
            if is_deep_h:
                for dh_off in range(0, len(buf), 0x200):
                    base_specs.append((dh_off, 0x200))
            for base_off, max_sub in base_specs:
                for off_l, mag_l in heap_locks:
                    if off_l >= max_sub:
                        continue
                    p_off = base_off + off_l
                    if 0 <= p_off and p_off + 4 <= len(buf):
                        q_off = p_off & ~7
                        if 0 <= q_off and q_off + 8 <= len(buf):
                            q_cur = struct.unpack_from("<Q", buf, q_off)[0]
                            if _is_protected_ptr(q_cur):
                                continue
                        struct.pack_into("<I", buf, p_off, _lock_val(mag_l))
                    elif p_off >= len(buf) and off_l < 0x10000:
                        stamped_wide.add((va + p_off, 4))
                for off_s in heap_semas:
                    if off_s >= max_sub:
                        continue
                    p_off = base_off + off_s
                    if 0 <= p_off and p_off + 8 <= len(buf):
                        q_off = p_off & ~7
                        if 0 <= q_off and q_off + 8 <= len(buf):
                            q_cur = struct.unpack_from("<Q", buf, q_off)[0]
                            if _is_protected_ptr(q_cur):
                                continue
                        struct.pack_into("<Q", buf, p_off, sema_v)
                    elif p_off >= len(buf) and off_s < 0x10000:
                        stamped_wide.add((va + p_off, 8))
            out_tw.append((va, bytes(buf)))
        else:
            out_tw.append((va, data))
    for a_w in ap:
        for off_l, mag_l in heap_locks:
            if off_l >= 0x2000 or (a_w + off_l, 4) in stamped_wide:
                out_tw.append((a_w + off_l, struct.pack("<I", _lock_val(mag_l))))
        for off_s in heap_semas:
            if off_s >= 0x2000 or (a_w + off_s, 8) in stamped_wide:
                out_tw.append((a_w + off_s, struct.pack("<Q", sema_v)))
    for gva, mag_l in glob_locks:
        if (gva - get_image_base()) not in excl_g:
            out_tw.append((gva, struct.pack("<I", _lock_val(mag_l))))
    for sva in glob_semas:
        if (sva - get_image_base()) not in excl_g:
            out_tw.append((sva, struct.pack("<Q", sema_v)))
    return out_tw

def _extract_v19_lea_fn_rvas(pe: PeContext | None, rec: dict[str, Any]) -> list[int]:
    """Collect distinct RIP-relative LEA targets pointing to valid PE functions."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _LEA_FN_CACHE:
        return _LEA_FN_CACHE[ck]
    out: list[int] = []
    seen: set[int] = set()
    try:
        insns = pe.disasm(rva, min(sz, 32000))
    except Exception:
        insns = []
    for ins in insns:
        ops = ins.operands
        if (
            ins.mnemonic == "lea"
            and len(ops) == 2
            and ops[1].type == X86_OP_MEM
            and ops[1].mem.base == X86_REG_RIP
            and ops[1].mem.index == 0
        ):
            tgt_rva = int(ins.address) + int(ins.size) + int(ops[1].mem.disp) - get_image_base()
            if tgt_rva > 0 and tgt_rva != rva and _can_patch_text_rva(pe, tgt_rva) and tgt_rva not in seen:
                seen.add(tgt_rva)
                out.append(tgt_rva)
                if len(out) >= 48:
                    break
    _LEA_FN_CACHE[ck] = out
    return out

def _has_msvc_tree_isnil_v19(pe: PeContext | None, rec: dict[str, Any]) -> bool:
    """Detect MSVC std::_Tree `_Isnil` probe (`cmp byte ptr [reg + 0x19], 0`)."""
    if pe is None:
        return False
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _TREE_ISNIL_CACHE:
        return _TREE_ISNIL_CACHE[ck]
    found = False
    try:
        insns = pe.disasm(rva, min(sz, 16000))
    except Exception:
        insns = []
    for ins in insns:
        if ins.mnemonic in ("cmp", "test") and len(ins.operands) == 2:
            op0 = ins.operands[0]
            if (
                op0.type == X86_OP_MEM
                and op0.size == 1
                and op0.mem.base != 0
                and op0.mem.base != X86_REG_RIP
                and op0.mem.index == 0
                and int(op0.mem.disp) == 0x19
            ):
                found = True
                break
    _TREE_ISNIL_CACHE[ck] = found
    return found

def _extract_v19_loop_owm_hints(pe: PeContext | None, rec: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Detect `(callee_rva, arg_idx, field_off)` where a loop reads `[reg+off]`, passes `reg` to `callee`, then compares `[reg+off]` against saved value."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _LOOP_OWM_CACHE:
        return _LOOP_OWM_CACHE[ck]
    out: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    try:
        insns = pe.disasm(rva, min(sz, 16000))
    except Exception:
        insns = []
    _ARG_REGS_LIST = ("rcx", "rdx", "r8", "r9")
    for idx, ins in enumerate(insns):
        if ins.mnemonic != "call" or not ins.operands or ins.operands[0].type != X86_OP_IMM:
            continue
        cr = int(ins.operands[0].imm) - get_image_base()
        if cr <= 0 or cr == rva or cr not in pe.fn_sizes:
            continue
        saved_reg_map: dict[str, tuple[str, int]] = {}
        arg_pass_reg: dict[int, set[str]] = {}
        win_lo = max(0, idx - 18)
        for bi in insns[win_lo:idx]:
            bm = bi.mnemonic
            bops = bi.operands
            if bm in ("mov", "movzx", "movsxd") and len(bops) == 2 and bops[0].type == X86_OP_REG:
                dc = GPR_TABLE.get(bi.reg_name(bops[0].reg), ("",))[0]
                if bops[1].type == X86_OP_REG:
                    sc = GPR_TABLE.get(bi.reg_name(bops[1].reg), ("",))[0]
                    for ai_r, ar_n in enumerate(_ARG_REGS_LIST):
                        if dc == ar_n and sc:
                            arg_pass_reg.setdefault(ai_r, set()).update({dc, sc})
                elif bops[1].type == X86_OP_MEM and bops[1].mem.base != 0 and bops[1].mem.index == 0 and bops[1].mem.base != X86_REG_RIP:
                    bc = GPR_TABLE.get(bi.reg_name(bops[1].mem.base), ("",))[0]
                    disp = int(bops[1].mem.disp)
                    if bc and bc != "rsp" and 0 <= disp < 1024 and dc:
                        saved_reg_map[dc] = (bc, disp)
            elif bm == "lea" and len(bops) == 2 and bops[0].type == X86_OP_REG and bops[1].type == X86_OP_MEM and bops[1].mem.index == 0:
                dc = GPR_TABLE.get(bi.reg_name(bops[0].reg), ("",))[0]
                bc = GPR_TABLE.get(bi.reg_name(bops[1].mem.base), ("",))[0]
                if bops[1].mem.disp == 0:
                    for ai_r, ar_n in enumerate(_ARG_REGS_LIST):
                        if dc == ar_n and bc:
                            arg_pass_reg.setdefault(ai_r, set()).update({dc, bc})
        for fi in insns[idx + 1 : min(len(insns), idx + 14)]:
            if fi.mnemonic in ("call", "ret", "int3", "ud2"):
                break
            fops = fi.operands
            for fo in fops:
                if fo.type == X86_OP_MEM and fo.mem.base != 0 and fo.mem.index == 0 and fo.mem.base != X86_REG_RIP:
                    fc = GPR_TABLE.get(fi.reg_name(fo.mem.base), ("",))[0]
                    fdisp = int(fo.mem.disp)
                    if 0 <= fdisp < 1024:
                        matched_bases = [(sc, b, d) for sc, (b, d) in saved_reg_map.items() if d == fdisp]
                        for _sc, b_reg, d_val in matched_bases:
                            for ai_r, rset in arg_pass_reg.items():
                                if b_reg in rset or fc in rset or (b_reg in _ARG_REGS_LIST and _ARG_REGS_LIST.index(b_reg) == ai_r):
                                    t_k = (cr, ai_r, d_val)
                                    if t_k not in seen:
                                        seen.add(t_k)
                                        out.append(t_k)
                                        if len(out) >= 8:
                                            _LOOP_OWM_CACHE[ck] = out
                                            return out
    _LOOP_OWM_CACHE[ck] = out
    return out

def _has_call_ret_deref(pe: PeContext | None, rec: dict[str, Any]) -> bool:
    """Return True if a call's RAX return value is dereferenced shortly afterward."""
    if pe is None:
        return False
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _CALL_RET_DEREF_CACHE:
        return _CALL_RET_DEREF_CACHE[ck]
    found = False
    try:
        insns = pe.disasm(rva, min(sz, 24000))
    except Exception:
        insns = []
    for idx, ins in enumerate(insns):
        if ins.mnemonic != "call":
            continue
        tracked: set[str] = {"rax"}
        for j in range(idx + 1, min(len(insns), idx + 11)):
            ji = insns[j]
            jm = ji.mnemonic
            if jm in ("ret", "jmp", "call"):
                break
            jops = ji.operands
            for op_d in jops:
                if op_d.type == X86_OP_MEM:
                    bc = GPR_TABLE.get(ji.reg_name(op_d.mem.base), ("",))[0] if op_d.mem.base != 0 else ""
                    ic_m = GPR_TABLE.get(ji.reg_name(op_d.mem.index), ("",))[0] if op_d.mem.index != 0 else ""
                    if bc in tracked or ic_m in tracked:
                        found = True
                        break
            if found:
                break
            if jm == "mov" and len(jops) == 2 and jops[0].type == X86_OP_REG and jops[1].type == X86_OP_REG:
                c0 = GPR_TABLE.get(ji.reg_name(jops[0].reg), ("",))[0]
                c1 = GPR_TABLE.get(ji.reg_name(jops[1].reg), ("",))[0]
                if c1 in tracked and c0 and c0 != "rsp":
                    tracked.add(c0)
                elif c0 in tracked and c1 not in tracked:
                    tracked.discard(c0)
            elif jm == "xor" and len(jops) == 2 and jops[0].type == X86_OP_REG and jops[1].type == X86_OP_REG:
                c0 = GPR_TABLE.get(ji.reg_name(jops[0].reg), ("",))[0]
                if c0 in tracked:
                    tracked.discard(c0)
        if found:
            break
    _CALL_RET_DEREF_CACHE[ck] = found
    return found

def _extract_v19_ptr_eq_hints(pe: PeContext | None, rec: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Detect `lea rX, [argA + disp]; cmp rX, argB` pointer-equality pairs -> `(src_ai, dst_ai, delta)`."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    if ck in _PTR_EQ_CACHE:
        return _PTR_EQ_CACHE[ck]
    arg_alias: dict[str, tuple[int, int]] = {
        "rcx": (0, 0), "ecx": (0, 0),
        "rdx": (1, 0), "edx": (1, 0),
        "r8": (2, 0), "r8d": (2, 0),
        "r9": (3, 0), "r9d": (3, 0),
    }
    try:
        insns = pe.disasm(rva, min(sz, 2400))
    except Exception:
        insns = []
    out: list[tuple[int, int, int]] = []
    seen_k: set[tuple[int, int, int]] = set()
    for ins in insns[:120]:
        mn = ins.mnemonic
        ops = ins.operands
        if mn == "cmp" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].size == 8:
            c0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            c1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
            al0 = arg_alias.get(c0)
            al1 = arg_alias.get(c1)
            if al0 is not None and al1 is not None and al0[0] != al1[0]:
                if al0[1] >= al1[1]:
                    cand = (al0[0], al1[0], al0[1] - al1[1])
                else:
                    cand = (al1[0], al0[0], al1[1] - al0[1])
                if cand[2] > 0 and cand not in seen_k:
                    seen_k.add(cand)
                    out.append(cand)
                    if len(out) >= 4:
                        break
        elif mn in ("mov", "movabs", "lea", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG:
            c0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if not c0 or c0 == "rsp":
                continue
            if mn == "mov" and ops[1].type == X86_OP_REG:
                c1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
                if c1 in arg_alias:
                    arg_alias[c0] = arg_alias[c1]
                else:
                    arg_alias.pop(c0, None)
            elif mn == "lea" and ops[1].type == X86_OP_MEM and ops[1].mem.base and not ops[1].mem.index:
                cb = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
                disp = int(ops[1].mem.disp)
                if cb in arg_alias and 0 <= disp <= 0x4000:
                    arg_alias[c0] = (arg_alias[cb][0], arg_alias[cb][1] + disp)
                else:
                    arg_alias.pop(c0, None)
            elif mn == "add" and ops[1].type == X86_OP_IMM and ops[0].size == 8:
                imm = int(ops[1].imm)
                if c0 in arg_alias and 0 <= imm <= 0x4000:
                    arg_alias[c0] = (arg_alias[c0][0], arg_alias[c0][1] + imm)
                else:
                    arg_alias.pop(c0, None)
            else:
                arg_alias.pop(c0, None)
        elif mn not in ("nop", "endbr64", "cmp", "test", "bt", "push") and ops and ops[0].type == X86_OP_REG:
            c0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if c0:
                arg_alias.pop(c0, None)
    _PTR_EQ_CACHE[ck] = out
    return out

def _v19_nonstk_zero_target(s_fva: z3.BitVecRef, pe: PeContext | None) -> int | None:
    """Resolve mapped `.data`/`.bss`/heap base VA when symbolic index offsets cause `fault_alu1`/`fault_movs`."""
    sym_vars: list[z3.ExprRef] = []
    seen: set[int] = set()
    stack: list[z3.ExprRef] = [s_fva]
    visited = 0
    while stack and visited < 512:
        n = stack.pop()
        nid = n.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        visited += 1
        if z3.is_const(n) and z3.is_bv(n) and not z3.is_bv_value(n):
            sym_vars.append(n)
        elif not z3.is_bv_value(n):
            for ch in n.children():
                stack.append(ch)
    if not sym_vars:
        return None
    try:
        subs = [(v, z3.BitVecVal(0, v.size())) for v in sym_vars]
        zero_eval = z3.simplify(z3.substitute(s_fva, subs))
        if z3.is_bv_value(zero_eval):
            zv = int(zero_eval.as_long())
            if get_heap_base() <= zv < get_heap_base() + HEAP_SIZE:
                return zv
            if pe is not None and get_image_base() <= zv < get_image_base() + 0x20000000:
                ranges, _ = _get_pe_mem_meta(pe)
                if any(lo <= zv < hi for lo, hi in ranges):
                    return zv
    except Exception:
        pass
    return None

def _extract_v22_guarded_cb_offs(pe: PeContext | None, rec: dict[str, Any]) -> list[int]:
    """Detect null-guarded callback pointer offsets `[reg + disp]` (`test r64, r64; jz ...; call r64`)."""
    if pe is None:
        return []
    rva = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz = int(rec.get("size") or pe.fn_sizes.get(rva, 0))
    ck = (str(pe.db_path), rva, sz)
    cached = _GUARDED_CB_CACHE.get(ck)
    if cached is not None:
        return cached
    try:
        insns = pe.disasm(rva, min(sz, 32000))
    except Exception:
        insns = []
    offs: set[int] = set()
    n_ins = len(insns)
    for idx in range(n_ins):
        ins = insns[idx]
        if ins.mnemonic != "mov" or len(ins.operands) != 2:
            continue
        op0, op1 = ins.operands[0], ins.operands[1]
        if op0.type != X86_OP_REG or op1.type != X86_OP_MEM or op1.mem.index != 0 or op1.mem.base == 0:
            continue
        if int(op0.size) != 8 or int(op1.size) != 8:
            continue
        br_reg = ins.reg_name(op1.mem.base)
        if br_reg in ("rip", "rsp"):
            continue
        disp = int(op1.mem.disp)
        if not (0 <= disp <= 0x200 and (disp % 8) == 0):
            continue
        rn0 = ins.reg_name(op0.reg)
        canon0 = GPR_TABLE[rn0][0] if rn0 in GPR_TABLE else rn0
        test_idx = -1
        for j in range(idx + 1, min(n_ins, idx + 9)):
            ji = insns[j]
            if ji.mnemonic == "test" and len(ji.operands) == 2 and ji.operands[0].type == X86_OP_REG and ji.operands[1].type == X86_OP_REG:
                jr0 = ji.reg_name(ji.operands[0].reg)
                jr1 = ji.reg_name(ji.operands[1].reg)
                if GPR_TABLE.get(jr0, (jr0,))[0] == canon0 and GPR_TABLE.get(jr1, (jr1,))[0] == canon0:
                    test_idx = j
                    break
            if ji.mnemonic == "mov" and len(ji.operands) >= 1 and ji.operands[0].type == X86_OP_REG:
                jrn0 = ji.reg_name(ji.operands[0].reg)
                if GPR_TABLE.get(jrn0, (jrn0,))[0] == canon0:
                    break
        if test_idx < 0 or test_idx + 1 >= n_ins:
            continue
        jcc_i = insns[test_idx + 1]
        if jcc_i.mnemonic not in ("je", "jz"):
            continue
        for k in range(test_idx + 2, min(n_ins, test_idx + 14)):
            ki = insns[k]
            if ki.mnemonic == "call" and len(ki.operands) == 1 and ki.operands[0].type == X86_OP_REG:
                krn = ki.reg_name(ki.operands[0].reg)
                if GPR_TABLE.get(krn, (krn,))[0] == canon0:
                    offs.add(disp)
                    break
    res_cb = sorted(offs, key=lambda d: (0 if d == 0x60 else 1, d))
    _GUARDED_CB_CACHE[ck] = res_cb
    return res_cb

def materialize_v22_case(
    rec: dict[str, Any],
    pe: PeContext,
    case_spec: dict[str, Any],
) -> dict[str, Any]:
    """Materialize V13 case spec preserving Z3 `v9_tw`/`v9_ao`/`v9_mk` overlays on top of V13 profiles."""
    use_allheap = bool(case_spec.get("v10_mk_allheap"))
    distinct_mk_heap = bool(case_spec.get("v22_distinct_mk_heap"))
    no_ow = bool(case_spec.get("v22_no_ow"))
    asym_mode = int(case_spec.get("v10_asym_heap") or 0)
    mk_loop = int(case_spec.get("v11_mk_loop") or 0)
    tls_rich = bool(case_spec.get("v11_tls_rich"))
    deep_heap = int(case_spec.get("v11_deep_heap") or 0)
    ow_range = int(case_spec.get("v11_ow_range") or 0)
    close_ptrs = int(case_spec.get("v11_close_ptrs") or 0)
    all_ptr_args = bool(case_spec.get("v11_all_ptr_args"))
    fp_profile = int(case_spec.get("v11_fp_profile") or 0)
    fp_edge = int(case_spec.get("v22_fp_edge") or 0)
    rdata_fp = int(case_spec.get("v15_rdata_fp") or 0)
    ptr_span = int(case_spec.get("v15_ptr_span") or 0)
    swiss_mode = int(case_spec.get("v13_sw") or case_spec.get("v12_swisstable") or 0)
    spin_low = int(case_spec.get("v13_spin_low") or 0)
    vtable_rich = int(case_spec.get("v13_vtable_rich") or 0)
    rep_pages = list(case_spec.get("v15_repair_pages") or case_spec.get("v14_repair_pages") or case_spec.get("v13_repair_pages") or [])
    dyn_mocks = [int(x) for x in (case_spec.get("v15_dyn_mocks") or [])]
    small_idx = int(case_spec.get("v15_small_idx") or 0)
    owm_split = int(case_spec.get("v15_owm_split") or 0)
    owm_cap = int(case_spec.get("v16_owm_cap") or 0)
    wait_hints_m = _extract_v19_wait_loop_mocks(pe, rec)
    raw_wait_owm = case_spec.get("v16_wait_owm") if "v16_wait_owm" in case_spec else case_spec.get("v15_wait_owm")
    wait_owm = 1 if (raw_wait_owm is None and wait_hints_m) else int(raw_wait_owm or 0)
    rw_mode = int(case_spec.get("v16_rw_mode") or 0)
    lock_heap = int(case_spec.get("v16_lock_heap") or 0)
    hash_mask = int(case_spec.get("v16_hash_mask") or 0)
    empty80_mode = int(case_spec.get("v19_empty80") or 0)
    owm_ptr = bool(case_spec.get("v19_owm_ptr"))
    zero_nonfp_xmm = bool(case_spec.get("v19_zero_nonfp_xmm", True))
    bss_fp_mode = int(case_spec.get("v20_bss_fp") or 0)
    tree_mode = int(case_spec.get("v20_tree") or 0)
    loop_owm_mode = int(case_spec.get("v20_loop_owm") or 0)
    hash_asym_mode = int(case_spec.get("v20_hash_asym") or 0)
    sort_mode = int(case_spec.get("v20_sort_mode") or 0)
    zero_cb_mode = int(case_spec.get("v20_zero_cb") or 0)
    sort_ranges: list[tuple[int, int, int]] = []
    raw_deref_m = _effective_deref_args(rec)
    deref_eff_m = _effective_deref_args_v22(rec)
    dropped_deref_ais = sorted(set(raw_deref_m.keys()) - set(deref_eff_m.keys()))
    has_stack_deref_k4 = any(k_d >= 4 for k_d in deref_eff_m)
    need_align_simd = bool(rec.get("aligned_simd_deref")) or has_stack_deref_k4
    if (vtable_rich <= 0) and (case_spec.get("v13_vtable_rich") is None):
        if rec.get("icall_meta") and _extract_v19_bss_vtable_globals(pe, rec):
            vtable_rich = 1
    explicit_tw_vas: set[int] = set()
    for _tw_key in ("v9_tw", "v8_tw"):
        _tw_raw = case_spec.get(_tw_key)
        if isinstance(_tw_raw, dict):
            for _k_tw in _tw_raw:
                explicit_tw_vas.add(int(_k_tw, 0) if isinstance(_k_tw, str) else int(_k_tw))
        elif isinstance(_tw_raw, list):
            for _ent_tw in _tw_raw:
                if isinstance(_ent_tw, (list, tuple)) and _ent_tw:
                    _k_tw = _ent_tw[0]
                    explicit_tw_vas.add(int(_k_tw, 0) if isinstance(_k_tw, str) else int(_k_tw))
    lea_fn_mocks = bool(case_spec.get("v16_lea_fn_mocks"))
    if lea_fn_mocks:
        seen_dm_r = set(dyn_mocks)
        for lr_fn in _extract_v19_lea_fn_rvas(pe, rec):
            if lr_fn not in seen_dm_r:
                dyn_mocks.append(lr_fn)
                seen_dm_r.add(lr_fn)
    ptr_eq = int(case_spec.get("v15_ptr_eq") or 0)
    nzg_flag = bool(case_spec.get("nzg"))
    bss_lea_globs, bss_mov_globs = (
        _extract_v19_bss_ptr_globals(pe, rec)
        if (nzg_flag or deep_heap > 0 or fp_profile > 0 or rdata_fp > 0)
        else ([], [])
    )
    ic_glob_excl = {int(g) for g in ((rec.get("icall_meta") or {}).get("icall_globals") or ())}
    if ic_glob_excl:
        bss_lea_globs = [g for g in bss_lea_globs if int(g) not in ic_glob_excl]
        bss_mov_globs = [g for g in bss_mov_globs if int(g) not in ic_glob_excl]

    if (
        (not use_allheap)
        and (asym_mode <= 0)
        and (mk_loop <= 0)
        and (not tls_rich)
        and (deep_heap <= 0)
        and (ow_range <= 0)
        and (close_ptrs <= 0)
        and (not all_ptr_args)
        and (fp_profile <= 0)
        and (rdata_fp <= 0)
        and (ptr_span <= 0)
        and (swiss_mode <= 0)
        and (spin_low <= 0)
        and (vtable_rich <= 0)
        and (not rep_pages)
        and (not dyn_mocks)
        and (not lea_fn_mocks)
        and (small_idx <= 0)
        and (owm_split <= 0)
        and (owm_cap <= 0)
        and (wait_owm <= 0)
        and (rw_mode <= 0)
        and (lock_heap <= 0)
        and (hash_mask <= 0)
        and (empty80_mode <= 0)
        and (not owm_ptr)
        and (not rec.get("has_fp"))
        and (ptr_eq <= 0)
        and (not bss_lea_globs)
        and (not bss_mov_globs)
        and (bss_fp_mode <= 0)
        and (tree_mode <= 0)
        and (loop_owm_mode <= 0)
        and (hash_asym_mode <= 0)
        and (sort_mode <= 0)
        and (zero_cb_mode <= 0)
        and not (bool(rec.get("stack_reloc")) and bool(rec.get("post_call_out_masks")) and int(case_spec.get("owm_mode") or 0) == 0)
        and (not need_align_simd)
        and (not dropped_deref_ais)
    ):
        return materialize_v9_case(rec, pe, case_spec)

    base_spec = dict(case_spec)
    mod_ao = base_spec.pop("v9_ao", None) or base_spec.pop("v8_ao", None)
    mod_mks = base_spec.pop("v9_mk", None) or base_spec.pop("v8_mk", None)
    tw_ov = case_spec.get("v9_tw") or case_spec.get("v8_tw")
    if isinstance(tw_ov, list) and tw_ov:
        base_spec.pop("v9_tw", None)
        base_spec.pop("v8_tw", None)
    if mod_mks is not None:
        base_spec["v9_mk"] = mod_mks
    if mod_ao is not None:
        base_spec["v9_ao"] = mod_ao
    if bool(rec.get("stack_reloc")) and bool(rec.get("post_call_out_masks")) and int(base_spec.get("owm_mode") or 0) == 0 and (not owm_ptr):
        base_spec["owm_mode"] = 4
    ao_ov = mod_ao
    mk_ov = mod_mks

    c_item = materialize_v9_case(rec, pe, base_spec)
    args = list(c_item["args"])
    if dropped_deref_ais:
        for ai_dr in dropped_deref_ais:
            if isinstance(ao_ov, dict) and str(ai_dr) in ao_ov:
                continue
            if ai_dr < len(args):
                cmp_cands_dr = [
                    int(imm) for a_c, imm in (rec.get("cmp_arg_imms") or ())
                    if int(a_c) == ai_dr and 0 <= int(imm) <= 0x100000
                ]
                if cmp_cands_dr:
                    cl_idx = int(case_spec.get("cl") or 0)
                    args[ai_dr] = cmp_cands_dr[cl_idx % len(cmp_cands_dr)]
                else:
                    args[ai_dr] = 0
    tw = list(c_item["temp_writes"])
    xo = dict(c_item.get("xmm_override") or {})
    base_xo_ov = dict(xo)
    pks: list[str] = rec.get("param_kinds") or []

    if deref_eff_m:
        while len(args) <= max(deref_eff_m):
            args.append(0)
        used_c4_ptrs = {int(a) for a in args if isinstance(a, int) and get_heap_base() <= a < get_heap_base() + HEAP_SIZE}
        ex_c4_vas = {int(v) for v, _ in tw}
        for ai_d, (lo_d, hi_d) in sorted(deref_eff_m.items()):
            cur_a = int(args[ai_d]) if ai_d < len(args) and isinstance(args[ai_d], int) else 0
            in_heap = (get_heap_base() + 0x10000 <= cur_a < get_heap_base() + 0xF00000)
            if (ai_d >= 4 and not in_heap) or (need_align_simd and in_heap and (cur_a & 0xF) != 0):
                p_new = (get_heap_base() + 0x280000 + (ai_d * 0x10000)) & ~0xF
                while p_new in used_c4_ptrs or p_new in ex_c4_vas:
                    p_new = (p_new + 0x10000) & ~0xF
                need_hi = max(0x800, min(16384, ((hi_d + 255) // 64) * 64))
                need_lo = min(0, max(-0x400, lo_d - 0x40)) & ~0xF
                args[ai_d] = p_new
                used_c4_ptrs.add(p_new)
                buf_base = p_new + need_lo
                buf_sz = max(0x1000, need_hi - need_lo)
                if need_align_simd and rec.get("has_fp"):
                    buf_init = (struct.pack("<4f", 1.0, 1.0, 1.0, 1.0) * ((buf_sz + 15) // 16))[:buf_sz]
                else:
                    buf_init = bytes(buf_sz)
                tw.append((buf_base, buf_init))
                ex_c4_vas.add(buf_base)
            elif in_heap and hi_d > 4096 and cur_a not in explicit_tw_vas:
                need_sz_l = min(16384, ((hi_d + 255) // 64) * 64)
                ext_tw = []
                for va_t, bs_t in tw:
                    if va_t <= cur_a < va_t + len(bs_t) and (va_t + len(bs_t)) < (cur_a + need_sz_l):
                        ext_len = (cur_a + need_sz_l) - (va_t + len(bs_t))
                        fill_l = (struct.pack("<4f", 1.0, 1.0, 1.0, 1.0) * ((ext_len + 15) // 16))[:ext_len] if (need_align_simd and rec.get("has_fp")) else bytes(ext_len)
                        ext_tw.append((va_t, bs_t + fill_l))
                    else:
                        ext_tw.append((va_t, bs_t))
                tw = ext_tw
            if ai_d >= 4 and in_heap and need_align_simd and rec.get("has_fp"):
                # Replace all-zero existing k>=4 heap buffer with repeating 1.0f
                new_tw_f4 = []
                for va_t, bs_t in tw:
                    if va_t <= cur_a < va_t + len(bs_t) and all(b == 0 for b in bs_t[:min(len(bs_t), 64)]):
                        fill_f4 = (struct.pack("<4f", 1.0, 1.0, 1.0, 1.0) * ((len(bs_t) + 15) // 16))[:len(bs_t)]
                        new_tw_f4.append((va_t, fill_f4))
                    else:
                        new_tw_f4.append((va_t, bs_t))
                tw = new_tw_f4

    if all_ptr_args:
        used_ptrs = {int(a) for a in args if isinstance(a, int) and get_heap_base() <= a < get_heap_base() + 0x1000000}
        existing_vas = {int(va) for va, _ in tw}
        for ai, a in enumerate(args):
            pk = pks[ai] if ai < len(pks) else "u64"
            if pk == "u64" and isinstance(a, int) and not (get_heap_base() <= a < get_heap_base() + 0x1000000):
                p_va = get_heap_base() + 0x100400 + (ai % 8) * 0x100000
                while p_va in used_ptrs or p_va in existing_vas:
                    p_va += 0x10000
                args[ai] = p_va
                used_ptrs.add(p_va)
                tw.append((p_va, b"\x00" * 0x400))
                existing_vas.add(p_va)

    if ptr_span > 0:
        span_hints = _extract_v19_ptr_span_hints(pe, rec)
        ptr_idxs_ps = [ai for ai, a in enumerate(args) if isinstance(a, int) and get_heap_base() <= a < get_heap_base() + 0x1000000]
        if not span_hints and len(ptr_idxs_ps) >= 2:
            span_hints = [("arg", ptr_idxs_ps[0], ptr_idxs_ps[1], 16, 44)]
        applied_span = False
        for hint_t in span_hints:
            h_kind = hint_t[0]
            def _aligned_span_b(ps_m: int, st_b: int, th_n: int) -> int:
                if ps_m == 1:
                    raw_b = max(0x40, st_b * 2)
                elif ps_m == 2:
                    cnt_e = max(4, min(0x1800, th_n)) if st_b == 1 else max(4, min(64, th_n))
                    raw_b = max(0x200, st_b * cnt_e)
                else:
                    return 0
                if st_b > 1:
                    n_el = max(1, min(0x2000 // st_b, (raw_b + st_b - 1) // st_b))
                    return n_el * st_b
                return min(0x2000, raw_b)

            if h_kind == "arg":
                _, ai_beg, ai_end, stride, thresh = hint_t
                if not (0 <= ai_beg < len(args) and 0 <= ai_end < len(args)):
                    continue
                beg_va = int(args[ai_beg])
                if not (get_heap_base() <= beg_va < get_heap_base() + 0x1000000):
                    beg_va = get_heap_base() + 0x200000 + (ai_beg * 0x20000)
                    args[ai_beg] = beg_va
                span_b = _aligned_span_b(ptr_span, stride, thresh)
                if span_b > 0:
                    sort_ranges.append((beg_va, span_b, stride))
                args[ai_end] = beg_va + span_b
                need_buf_sz = min(0x4000, max(0x1000, span_b + 0x400))
                found_tw = False
                new_tw_ps: list[tuple[int, bytes]] = []
                for va_t, bs_t in tw:
                    if va_t == beg_va and not found_tw:
                        found_tw = True
                        if len(bs_t) < need_buf_sz:
                            new_tw_ps.append((va_t, bs_t + (b"\x00" * (need_buf_sz - len(bs_t)))))
                        else:
                            new_tw_ps.append((va_t, bs_t))
                    else:
                        new_tw_ps.append((va_t, bs_t))
                if not found_tw:
                    new_tw_ps.append((beg_va, b"\x00" * need_buf_sz))
                tw = new_tw_ps
                applied_span = True
                break
            elif h_kind == "fld":
                _, ai_f, d_beg, d_end, stride, thresh = hint_t
                if not (0 <= ai_f < len(args)):
                    continue
                struct_va = int(args[ai_f])
                if not (get_heap_base() <= struct_va < get_heap_base() + 0x1000000):
                    struct_va = get_heap_base() + 0x240000 + (ai_f * 0x20000)
                    args[ai_f] = struct_va
                span_b = _aligned_span_b(ptr_span, stride, thresh) if ptr_span in (1, 2) else 0
                buf_span = struct_va + 0x400
                if span_b > 0:
                    sort_ranges.append((buf_span, span_b, stride))
                tw.append((buf_span, b"\x00" * min(0x4000, max(0x1000, span_b + 0x400))))
                new_tw_ps = []
                found_st = False
                need_st = max(0x400, max(d_beg, d_end) + 16)
                for va_t, bs_t in tw:
                    if va_t == struct_va and not found_st:
                        found_st = True
                        bm = bytearray(bs_t.ljust(need_st, b"\x00"))
                        struct.pack_into("<Q", bm, d_beg, buf_span)
                        struct.pack_into("<Q", bm, d_end, buf_span + span_b)
                        new_tw_ps.append((va_t, bytes(bm)))
                    else:
                        new_tw_ps.append((va_t, bs_t))
                if not found_st:
                    bm = bytearray(need_st)
                    struct.pack_into("<Q", bm, d_beg, buf_span)
                    struct.pack_into("<Q", bm, d_end, buf_span + span_b)
                    new_tw_ps.append((struct_va, bytes(bm)))
                tw = new_tw_ps
                applied_span = True
                break
        if (ptr_span == 3 or not applied_span) and ptr_idxs_ps:
            p0 = int(args[ptr_idxs_ps[0]])
            buf_span = p0 + 0x400
            tw.append((buf_span, b"\x00" * 0x1000))
            upd_tw: list[tuple[int, bytes]] = []
            for va_t, bs_t in tw:
                if va_t == p0 and len(bs_t) >= 24:
                    b_mut = bytearray(bs_t)
                    struct.pack_into("<QQ", b_mut, 0, buf_span, buf_span + 0x80)
                    struct.pack_into("<QQ", b_mut, 8, buf_span, buf_span + 0x80)
                    upd_tw.append((va_t, bytes(b_mut)))
                else:
                    upd_tw.append((va_t, bs_t))
            tw = upd_tw

    if close_ptrs > 0:
        ptr_idxs = [ai for ai, a in enumerate(args) if isinstance(a, int) and get_heap_base() <= a < get_heap_base() + 0x1000000]
        if len(ptr_idxs) >= 2:
            base_p = int(args[ptr_idxs[0]])
            if close_ptrs == 1:
                args[ptr_idxs[1]] = base_p + 0xF0
                if len(ptr_idxs) >= 3:
                    args[ptr_idxs[2]] = base_p + 0x1E0
            elif close_ptrs == 2:
                d1_cp = 0xB0 if need_align_simd else 0xA8
                d2_cp = 0x160 if need_align_simd else 0x150
                args[ptr_idxs[1]] = base_p + d1_cp
                if len(ptr_idxs) >= 3:
                    args[ptr_idxs[2]] = base_p + d2_cp
            else:
                args[ptr_idxs[1]] = base_p
                if len(ptr_idxs) >= 3:
                    args[ptr_idxs[2]] = base_p

    if ptr_eq > 0:
        eq_hints = _extract_v19_ptr_eq_hints(pe, rec)
        if eq_hints:
            src_ai, dst_ai, delta_eq = eq_hints[(ptr_eq - 1) % len(eq_hints)]
            if 0 <= src_ai < len(args) and 0 <= dst_ai < len(args):
                src_va_eq = int(args[src_ai]) if isinstance(args[src_ai], int) else 0
                if not (get_heap_base() <= src_va_eq < get_heap_base() + 0x1000000):
                    src_va_eq = get_heap_base() + 0x200000 + (src_ai * 0x20000)
                    args[src_ai] = src_va_eq
                args[dst_ai] = src_va_eq + delta_eq
                need_eq_sz = min(0x8000, max(0x1000, delta_eq + 0x400))
                found_eq = False
                new_tw_eq: list[tuple[int, bytes]] = []
                for va_e, bs_e in tw:
                    if va_e == src_va_eq and not found_eq:
                        found_eq = True
                        if len(bs_e) < need_eq_sz:
                            new_tw_eq.append((va_e, bs_e + (b"\x00" * (need_eq_sz - len(bs_e)))))
                        else:
                            new_tw_eq.append((va_e, bs_e))
                    else:
                        new_tw_eq.append((va_e, bs_e))
                if not found_eq:
                    new_tw_eq.append((src_va_eq, b"\x00" * need_eq_sz))
                tw = new_tw_eq

    if isinstance(ao_ov, dict) and ao_ov:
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

    mks: list[Win64Mock] = []
    for mi, mk in enumerate(c_item["mocks"]):
        new_r: int | list[int] = mk.ret_rax
        if use_allheap:
            if distinct_mk_heap:
                new_r = [get_heap_base() + 0x20000 + (((mi * 4 + ci) % 32) * 0x4000) for ci in range(16)]
            else:
                mock_off = (mi % 16) * 0x40000
                new_r = [_shift_v10_heap(get_heap_base(), mock_off + ci * 0x4000) for ci in range(16)]
        elif mk.patch_text:
            if mk_loop == 1:
                new_r = [1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
            elif mk_loop == 2:
                mock_off = (mi % 16) * 0x40000
                p0 = _shift_v10_heap(get_heap_base(), mock_off + 0x0000)
                p1 = _shift_v10_heap(get_heap_base(), mock_off + 0x4000)
                p2 = _shift_v10_heap(get_heap_base(), mock_off + 0x8000)
                new_r = [p0, p1, 0, 0, p2, 0, 0, 0, p0, 0, 0, 0, 0, 0, 0, 0]
        new_ow_seq: list[bytes] | None = (
            list(getattr(mk, "out_write_seq", [])) if isinstance(mk, Win64MockV2) and getattr(mk, "out_write_seq", None) else None
        )
        if ow_range > 0 and (int(mk.out_write_mask or 0) & 0xFF) != 0 and int(mk.out_write_len or 0) >= 8:
            ow_len = max(8, min(2048, int(mk.out_write_len)))
            ow_bufs: list[bytes] = []
            for ord_k in range(8):
                base_ow = get_ow_range_ptr_base() + ((mi % 16) * 0x2000) + (ord_k * 0x100)
                buf = bytearray(ow_len)
                if ow_range == 2 and ow_len >= 24:
                    struct.pack_into("<QQII", buf, 0, base_ow, base_ow + 0x18, 2, 1)
                else:
                    off_b = 0
                    p_idx = 0
                    while off_b + 8 <= ow_len:
                        struct.pack_into("<Q", buf, off_b, base_ow + p_idx * 0x30)
                        off_b += 8
                        p_idx += 1
                ow_bufs.append(bytes(buf))
            new_ow_seq = ow_bufs
        if new_r is not mk.ret_rax or new_ow_seq is not None:
            mks.append(_rebuild_mock(mk, ret_rax=new_r, out_write_seq=new_ow_seq))
        else:
            mks.append(mk)
    if use_allheap:
        existing_tw_vas_ah = {int(v) for v, _ in tw}
        for mi_ah, mk_ah in enumerate(mks):
            if mi_ah >= 24:
                continue
            r_seq_ah = mk_ah.ret_rax if isinstance(mk_ah.ret_rax, list) else [int(mk_ah.ret_rax)]
            for ci_ah in range(min(4, len(r_seq_ah))):
                p_va_ah = int(r_seq_ah[ci_ah])
                if (get_heap_base() <= p_va_ah < get_heap_base() + 0x1000000) and (p_va_ah not in existing_tw_vas_ah):
                    ah_buf = bytearray(0x1000)
                    l2_va = p_va_ah + 0x400
                    for off_ah in range(0, 0x400, 8):
                        struct.pack_into("<Q", ah_buf, off_ah, l2_va)
                    if vtable_rich > 0:
                        struct.pack_into("<Q", ah_buf, 0x400, _VTABLE_RICH_VA)
                    tw.append((p_va_ah, bytes(ah_buf)))
                    existing_tw_vas_ah.add(p_va_ah)
    if dyn_mocks:
        used_slots_dm = {int(mk_d.slot_idx) for mk_d in mks if mk_d.slot_idx is not None} | set(range(248, 256))
        existing_pt_vas = {int(mk_d.target_va) for mk_d in mks if getattr(mk_d, "patch_text", False)}
        free_dm = [s for s in range(256) if s not in used_slots_dm]
        dm_fi = 0
        existing_tw_vas_dm = {int(v) for v, _ in tw}
        _w2c = {1: 1, 2: 2, 4: 3, 8: 4}
        _k2w = {"u8": 1, "u16": 2, "u32": 4, "u64": 8}
        _x2c = {"f32": 1, "f64": 2, "f128": 3, "v128": 3}
        for dm_i, dm_rva in enumerate(dyn_mocks):
            dm_va = get_image_base() + int(dm_rva)
            if dm_va in existing_pt_vas or not _can_patch_text_rva(pe, int(dm_rva)):
                continue
            if dm_fi >= len(free_dm):
                break
            sl_dm = free_dm[dm_fi]
            dm_fi += 1
            used_slots_dm.add(sl_dm)
            existing_pt_vas.add(dm_va)
            s_kinds, r_int_dm, r_xmm_dm = _v15_arity(pe, int(dm_rva), _V15_DYN_ARITY_CACHE)
            ni_dm = 0
            for ai_d in r_int_dm:
                if ai_d < 8:
                    ni_dm |= _w2c.get(_k2w.get(s_kinds.get(ai_d, "u64"), 8), 4) << (ai_d * 3)
            nx_dm = 0
            for xi_d in r_xmm_dm:
                if xi_d < 4:
                    nx_dm |= _x2c.get(s_kinds.get(xi_d, "f128"), 3) << (xi_d * 2)
            if use_allheap:
                r_dm = [_shift_v10_heap(get_heap_base(), 0x600000 + ((dm_i % 16) * 0x10000) + (ci * 0x1000)) for ci in range(16)]
                for p_dm in r_dm[:4]:
                    if p_dm not in existing_tw_vas_dm:
                        dm_buf = bytearray(0x1000)
                        for off_d in range(0, 0x400, 8):
                            struct.pack_into("<Q", dm_buf, off_d, p_dm + 0x400)
                        if vtable_rich > 0:
                            struct.pack_into("<Q", dm_buf, 0x400, _VTABLE_RICH_VA)
                        tw.append((p_dm, bytes(dm_buf)))
                        existing_tw_vas_dm.add(p_dm)
            else:
                r_dm = [0, 1, 0, 1, 0, 1, 0, 1]
            mks.append(Win64MockV2(
                target_va=dm_va,
                ret_rax=r_dm,
                ret_xmm0=[b"\x00" * 16] * 4,
                patch_text=True,
                slot_idx=sl_dm,
                n_int_args=0xCB000000 | ni_dm,
                check_xmm0=bool(0 in r_xmm_dm),
                n_xmm_args=0xCAFE0000 | nx_dm,
                out_write_mask=0,
                out_write_len=0,
                out_write_seq=(),
            ))
    if owm_split > 0:
        split_mks: list[Win64Mock] = []
        for mk in mks:
            full_m = int(getattr(mk, "out_write_mask", 0) or 0)
            low_m = full_m & 0xFF
            bits = [b for b in range(8) if (low_m & (1 << b))]
            if len(bits) >= 2:
                pick_bit = bits[(owm_split - 1) % len(bits)]
                new_m = (1 << pick_bit) | (full_m & ~0xFF)
                if isinstance(mk, Win64MockV2):
                    mk = Win64MockV2(
                        target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                        patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                        out_write_mask=new_m, out_write_len=mk.out_write_len,
                        out_write_seq=mk.out_write_seq,
                    )
                else:
                    mk = Win64Mock(
                        target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                        patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                        out_write_mask=new_m, out_write_len=mk.out_write_len,
                    )
            split_mks.append(mk)
        mks = split_mks
    if owm_cap > 0:
        cap_mks: list[Win64Mock] = []
        for mk in mks:
            owl = int(getattr(mk, "out_write_len", 0) or 0)
            ow_s = getattr(mk, "out_write_seq", None)
            if owl > owm_cap and not ow_s:
                if isinstance(mk, Win64MockV2):
                    mk = Win64MockV2(
                        target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                        patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                        out_write_mask=mk.out_write_mask, out_write_len=owm_cap,
                        out_write_seq=mk.out_write_seq,
                    )
                else:
                    mk = Win64Mock(
                        target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                        patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                        check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                        out_write_mask=mk.out_write_mask, out_write_len=owm_cap,
                    )
            cap_mks.append(mk)
        mks = cap_mks
    has_stk_reloc_m = bool(rec.get("stack_reloc"))
    post_om_m = rec.get("post_call_out_masks") or {}
    if wait_owm > 0:
        w_hints = wait_hints_m
        w_map = {get_image_base() + int(tr_w): (int(val_w), int(bw_w), bool(rw_w)) for tr_w, val_w, bw_w, rw_w in w_hints}
        if w_map:
            wait_mks: list[Win64Mock] = []
            for mk in mks:
                tv = int(mk.target_va)
                if tv in w_map:
                    wval, bww, is_rw = w_map[tv]
                    pay = struct.pack("<Q", wval & 0xFFFFFFFFFFFFFFFF) if (bww >= 8 or wval > 0xFFFFFFFF) else struct.pack("<I", wval & 0xFFFFFFFF)
                    zero_p = b"\x00" * len(pay)
                    full_m = int(getattr(mk, "out_write_mask", 0) or 0)
                    live_m = _live_u64_arg_mask_v19(int(getattr(mk, "n_int_args", 0) or 0))
                    low_m = (full_m & 0xFF) & live_m
                    cr_key_w = str(tv - get_image_base())
                    cr_hex_w = f"0x{tv - get_image_base():x}"
                    old_post_w = post_om_m.get(cr_key_w) or post_om_m.get(cr_hex_w)
                    has_post_w = isinstance(old_post_w, (list, tuple)) and len(old_post_w) >= 2 and int(old_post_w[1]) > 0
                    allowed_w = (int(old_post_w[0]) & 0xFF) if has_post_w else 0
                    cap_w = int(old_post_w[1]) if has_post_w else 0
                    if (not is_rw) and low_m != 0 and int(getattr(mk, "out_write_len", 0) or 0) > len(pay):
                        wait_mks.append(mk)
                        continue
                    if wait_owm == 4:
                        new_rax = [1, 1, 1, 1] if is_rw else mk.ret_rax
                        mk = _rebuild_mock(mk, ret_rax=new_rax)
                    elif wait_owm == 3 and (low_m & ~1):
                        new_rax = [0, 1, 1, 1] if is_rw else mk.ret_rax
                        eff3_m = (low_m & allowed_w) if has_stk_reloc_m else low_m
                        eff3_len = min(len(pay), cap_w) if has_stk_reloc_m else len(pay)
                        if has_stk_reloc_m and (eff3_m == 0 or eff3_len <= 0):
                            mk = _rebuild_mock(mk, ret_rax=new_rax) if is_rw else mk
                        else:
                            mk = Win64MockV2(
                                target_va=mk.target_va, ret_rax=new_rax, ret_xmm0=mk.ret_xmm0,
                                patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                                check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                                out_write_mask=(full_m & ~0xFF) | eff3_m, out_write_len=eff3_len,
                                out_write_seq=[pay[:eff3_len], pay[:eff3_len]],
                            )
                    else:
                        new_rax = ([0, 1, 1, 1] if wait_owm in (1, 3) else [0, 0, 1, 1]) if is_rw else mk.ret_rax
                        if has_stk_reloc_m:
                            if (not has_post_w) or allowed_w == 0 or cap_w <= 0:
                                mk = _rebuild_mock(mk, ret_rax=new_rax) if is_rw else mk
                                wait_mks.append(mk)
                                continue
                            eff_low = (low_m | 1) & live_m & allowed_w
                            eff_len = min(len(pay), cap_w) if eff_low else 0
                        else:
                            eff_low = (low_m | 1) & live_m
                            eff_len = len(pay) if eff_low else 0
                        pay_e = pay[:eff_len]
                        zero_e = zero_p[:eff_len]
                        wseq = [pay_e, pay_e] if wait_owm in (1, 3) else [zero_e, pay_e]
                        mk = Win64MockV2(
                            target_va=mk.target_va, ret_rax=new_rax, ret_xmm0=mk.ret_xmm0,
                            patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                            check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                            out_write_mask=(full_m & ~0xFF) | eff_low,
                            out_write_len=eff_len,
                            out_write_seq=(wseq if (eff_low and eff_len > 0) else ()),
                        )
                wait_mks.append(mk)
            mks = wait_mks
    if loop_owm_mode > 0 and mks:
        lo_hints = _extract_v19_loop_owm_hints(pe, rec)
        if lo_hints:
            lo_by_va = {}
            for cr_l, ai_l, off_l in lo_hints:
                lo_by_va.setdefault(get_image_base() + cr_l, []).append((ai_l, off_l))
            post_om = post_om_m
            new_lo_mks: list[Win64Mock] = []
            for mk in mks:
                tv_l = int(mk.target_va)
                if tv_l in lo_by_va:
                    live_l = _live_u64_arg_mask_v19(int(getattr(mk, "n_int_args", 0) or 0))
                    add_m = 0
                    max_off_l = 0
                    for ai_l, off_l in lo_by_va[tv_l]:
                        if (live_l >> ai_l) & 1:
                            add_m |= (1 << ai_l)
                            max_off_l = max(max_off_l, off_l + 8)
                    cr_key = str(tv_l - get_image_base())
                    cr_hex = f"0x{tv_l - get_image_base():x}"
                    old_post = post_om.get(cr_key) or post_om.get(cr_hex)
                    has_post_l = isinstance(old_post, (list, tuple)) and len(old_post) >= 2 and int(old_post[1]) > 0
                    if has_stk_reloc_m and not has_post_l:
                        new_lo_mks.append(mk)
                        continue
                    allowed_om_l = (int(old_post[0]) & 0xFF) if (has_stk_reloc_m and has_post_l) else 0xFF
                    safe_cap = int(old_post[1]) if has_post_l else 1536
                    old_len_l = int(getattr(mk, "out_write_len", 0) or 0)
                    need_l = min(safe_cap, max(old_len_l, max_off_l))
                    full_m = int(getattr(mk, "out_write_mask", 0) or 0)
                    eff_m = (((full_m & 0xFF) | add_m) & live_l) & allowed_om_l
                    if eff_m != 0 and need_l >= 8:
                        p1 = bytearray(b"\x01" * need_l)
                        p2 = bytearray(b"\x02" * need_l)
                        for _ai_l, off_l in lo_by_va[tv_l]:
                            if off_l + 4 <= need_l:
                                v_a, v_b = (1, 2) if loop_owm_mode == 1 else (2, 1)
                                struct.pack_into("<I", p1, off_l, v_a)
                                struct.pack_into("<I", p2, off_l, v_b)
                        b1, b2 = bytes(p1), bytes(p2)
                        mk = Win64MockV2(
                            target_va=mk.target_va, ret_rax=mk.ret_rax, ret_xmm0=mk.ret_xmm0,
                            patch_text=mk.patch_text, slot_idx=mk.slot_idx, n_int_args=mk.n_int_args,
                            check_xmm0=mk.check_xmm0, n_xmm_args=mk.n_xmm_args,
                            out_write_mask=(full_m & ~0xFF) | eff_m,
                            out_write_len=need_l,
                            out_write_seq=[b1, b2, b2, b2],
                        )
                new_lo_mks.append(mk)
            mks = new_lo_mks
    if owm_ptr and mks:
        for mk_op in mks:
            cur_om = int(getattr(mk_op, "out_write_mask", 0) or 0)
            live_op = _live_u64_arg_mask_v19(int(getattr(mk_op, "n_int_args", 0) or 0))
            if (cur_om & 0xFF & live_op) != 0 and ((cur_om >> 8) & 0x7) == 0:
                mk_op.out_write_mask = (cur_om & 0xFF & live_op) | (1 << 8)
    fp_direct_rvas: frozenset[int] = frozenset()
    fp_icall_flag = True
    if zero_nonfp_xmm and mks and rec.get("has_fp"):
        fp_direct_rvas, fp_icall_flag = _extract_v19_fp_ret_callees(pe, rec)
        z_mks: list[Win64Mock] = []
        for mk_z in mks:
            is_pt = bool(getattr(mk_z, "patch_text", True))
            tgt_r = int(mk_z.target_va) - get_image_base()
            is_fp_mk = (tgt_r in fp_direct_rvas) if is_pt else fp_icall_flag
            if not is_fp_mk:
                xs_z = list(mk_z.ret_xmm0) if isinstance(mk_z.ret_xmm0, list) else [bytes(mk_z.ret_xmm0)]
                z_mks.append(_rebuild_mock(mk_z, ret_rax=mk_z.ret_rax, ret_xmm0=[b"\x00" * 16 for _ in range(max(1, len(xs_z)))], out_write_seq=getattr(mk_z, "out_write_seq", None)))
            else:
                z_mks.append(mk_z)
        mks = z_mks
    if rdata_fp in (1, 2) and mks:
        rva_rf = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
        sz_rf = int(rec.get("size") or (pe.fn_sizes.get(rva_rf, 0) if pe is not None else 0))
        f32_rf, _ = _extract_v19_rdata_floats(pe, rva_rf, sz_rf) if pe is not None else ([], [])
        vals_rf = [float(v) for v in f32_rf if math.isfinite(float(v)) and abs(float(v)) <= 1e7]
        if not vals_rf:
            vals_rf = [1.0, -1.0, 0.5, 2.5]
        rf_mks: list[Win64Mock] = []
        for mi_rf, mk in enumerate(mks):
            is_pt_rf = bool(getattr(mk, "patch_text", True))
            tgt_r_rf = int(mk.target_va) - get_image_base()
            if zero_nonfp_xmm and rec.get("has_fp") and is_pt_rf and (tgt_r_rf not in fp_direct_rvas):
                rf_mks.append(mk)
                continue
            xseq = list(mk.ret_xmm0) if isinstance(mk.ret_xmm0, list) else [bytes(mk.ret_xmm0)]
            if all(not bytes(b).strip(b"\x00") for b in xseq):
                sgn_rf = -1.0 if (rdata_fp == 2 and (mi_rf & 1) == 1) else 1.0
                new_x = [
                    struct.pack(
                        "<4f",
                        vals_rf[(mi_rf + k_r) % len(vals_rf)] * sgn_rf,
                        vals_rf[(mi_rf + k_r + 1) % len(vals_rf)] * sgn_rf,
                        -vals_rf[(mi_rf + k_r) % len(vals_rf)],
                        1.0,
                    )
                    for k_r in range(4)
                ]
                rf_mks.append(_rebuild_mock(mk, ret_rax=mk.ret_rax, ret_xmm0=new_x))
            else:
                rf_mks.append(mk)
        mks = rf_mks
    if no_ow:
        no_ow_mks: list[Win64Mock] = []
        for mk_no in mks:
            full_mno = int(getattr(mk_no, "out_write_mask", 0) or 0)
            if (full_mno & 0xFF) != 0 or int(getattr(mk_no, "out_write_len", 0) or 0) > 0 or getattr(mk_no, "out_write_seq", None):
                no_ow_mks.append(
                    Win64MockV2(
                        target_va=mk_no.target_va, ret_rax=mk_no.ret_rax, ret_xmm0=mk_no.ret_xmm0,
                        patch_text=mk_no.patch_text, slot_idx=mk_no.slot_idx, n_int_args=mk_no.n_int_args,
                        check_xmm0=mk_no.check_xmm0, n_xmm_args=mk_no.n_xmm_args,
                        out_write_mask=(full_mno & ~0xFF), out_write_len=0, out_write_seq=(),
                    )
                    if isinstance(mk_no, Win64MockV2)
                    else Win64Mock(
                        target_va=mk_no.target_va, ret_rax=mk_no.ret_rax, ret_xmm0=mk_no.ret_xmm0,
                        patch_text=mk_no.patch_text, slot_idx=mk_no.slot_idx, n_int_args=mk_no.n_int_args,
                        check_xmm0=mk_no.check_xmm0, n_xmm_args=mk_no.n_xmm_args,
                        out_write_mask=(full_mno & ~0xFF), out_write_len=0,
                    )
                )
            else:
                no_ow_mks.append(mk_no)
        mks = no_ow_mks
    if isinstance(mk_ov, dict) and mk_ov:
        mks = _apply_v10_mk_overrides(mks, mk_ov)
    _san_mks: list[Win64Mock] = []
    for _mk_s in mks:
        _ows_s = getattr(_mk_s, "out_write_seq", None)
        if isinstance(_mk_s, Win64MockV2) and _ows_s:
            _chg_s = False
            _new_ows_s: list[bytes] = []
            for _pb_s in _ows_s:
                if _pb_s and len(_pb_s) >= 8:
                    _ba_s = bytearray(_pb_s)
                    for _off_s in range(0, len(_ba_s) - 7, 8):
                        _qv_s = int.from_bytes(_ba_s[_off_s : _off_s + 8], "little")
                        if get_guest_stack_base() <= _qv_s < get_guest_stack_base() + get_guest_stack_size():
                            _ba_s[_off_s : _off_s + 8] = b"\x00" * 8
                            _chg_s = True
                    _new_ows_s.append(bytes(_ba_s))
                else:
                    _new_ows_s.append(_pb_s)
            if _chg_s:
                _mk_s = _rebuild_mock(_mk_s, ret_rax=_mk_s.ret_rax, out_write_seq=tuple(_new_ows_s))
        _san_mks.append(_mk_s)
    mks = _san_mks
    clamped_mks: list[Win64Mock] = []
    for mk_c in mks:
        full_mc = int(getattr(mk_c, "out_write_mask", 0) or 0)
        low_mc = full_mc & 0xFF
        live_mc = _live_u64_arg_mask_v19(int(getattr(mk_c, "n_int_args", 0) or 0))
        new_low_mc = low_mc & live_mc
        if new_low_mc != low_mc:
            if new_low_mc == 0:
                if isinstance(mk_c, Win64MockV2):
                    mk_c = Win64MockV2(
                        target_va=mk_c.target_va, ret_rax=mk_c.ret_rax, ret_xmm0=mk_c.ret_xmm0,
                        patch_text=mk_c.patch_text, slot_idx=mk_c.slot_idx, n_int_args=mk_c.n_int_args,
                        check_xmm0=mk_c.check_xmm0, n_xmm_args=mk_c.n_xmm_args,
                        out_write_mask=(full_mc & ~0xFF), out_write_len=0, out_write_seq=(),
                    )
                else:
                    mk_c = Win64Mock(
                        target_va=mk_c.target_va, ret_rax=mk_c.ret_rax, ret_xmm0=mk_c.ret_xmm0,
                        patch_text=mk_c.patch_text, slot_idx=mk_c.slot_idx, n_int_args=mk_c.n_int_args,
                        check_xmm0=mk_c.check_xmm0, n_xmm_args=mk_c.n_xmm_args,
                        out_write_mask=(full_mc & ~0xFF), out_write_len=0,
                    )
            else:
                if isinstance(mk_c, Win64MockV2):
                    mk_c = Win64MockV2(
                        target_va=mk_c.target_va, ret_rax=mk_c.ret_rax, ret_xmm0=mk_c.ret_xmm0,
                        patch_text=mk_c.patch_text, slot_idx=mk_c.slot_idx, n_int_args=mk_c.n_int_args,
                        check_xmm0=mk_c.check_xmm0, n_xmm_args=mk_c.n_xmm_args,
                        out_write_mask=(full_mc & ~0xFF) | new_low_mc, out_write_len=mk_c.out_write_len,
                        out_write_seq=getattr(mk_c, "out_write_seq", ()),
                    )
                else:
                    mk_c = Win64Mock(
                        target_va=mk_c.target_va, ret_rax=mk_c.ret_rax, ret_xmm0=mk_c.ret_xmm0,
                        patch_text=mk_c.patch_text, slot_idx=mk_c.slot_idx, n_int_args=mk_c.n_int_args,
                        check_xmm0=mk_c.check_xmm0, n_xmm_args=mk_c.n_xmm_args,
                        out_write_mask=(full_mc & ~0xFF) | new_low_mc, out_write_len=mk_c.out_write_len,
                    )
        clamped_mks.append(mk_c)
    mks = clamped_mks
    if isinstance(mk_ov, dict) and mk_ov:
        owm_mks: list[Win64Mock] = []
        for _mi_owm, _mk_owm in enumerate(mks):
            _ov_owm = mk_ov.get(_mock_key(_mi_owm, _mk_owm))
            if isinstance(_ov_owm, dict) and ("owm" in _ov_owm):
                _cur_f = int(getattr(_mk_owm, "out_write_mask", 0) or 0)
                _new_f = (_cur_f & ~0xFF) | ((_cur_f | int(_ov_owm["owm"])) & 0xFF)
                _ows = list(getattr(_mk_owm, "out_write_seq", ()) or ())
                _new_len = max(
                    int(getattr(_mk_owm, "out_write_len", 0) or 0),
                    max((len(b) for b in _ows), default=0),
                )
                owm_mks.append(
                    Win64MockV2(
                        target_va=_mk_owm.target_va, ret_rax=_mk_owm.ret_rax, ret_xmm0=_mk_owm.ret_xmm0,
                        patch_text=_mk_owm.patch_text, slot_idx=_mk_owm.slot_idx, n_int_args=_mk_owm.n_int_args,
                        check_xmm0=_mk_owm.check_xmm0, n_xmm_args=_mk_owm.n_xmm_args,
                        out_write_mask=_new_f, out_write_len=_new_len, out_write_seq=_ows,
                    )
                )
            else:
                owm_mks.append(_mk_owm)
        mks = owm_mks

    sk_o, sk_v = _extract_v11_deep_skip(rec, args)
    arg_ptrs = {a for a in args if isinstance(a, int) and get_heap_base() <= a < get_heap_base() + 0x1000000}
    if deep_heap > 0:
        tw = _apply_v11_deep_heap(tw, mode=deep_heap, skip_offs=sk_o, skip_vas=sk_v)
    elif ((bss_lea_globs or bss_mov_globs) and hash_mask <= 0) or (empty80_mode > 0 and deep_heap <= 0):
        tw = _apply_v11_deep_heap(tw, mode=1, skip_offs=sk_o, skip_vas=sk_v)
    ic_stub_by_va: dict[int, bytes] = {}
    if ic_glob_excl:
        for va_ic, dat_ic in tw:
            if (va_ic - get_image_base()) in ic_glob_excl and len(dat_ic) == 8:
                ic_stub_by_va[va_ic] = dat_ic
    if bss_lea_globs or bss_mov_globs:
        ex_vas_lg = {int(v) for v, _ in tw}
        need_ptr_nodes: set[int] = set()
        for ti, gr in enumerate(bss_lea_globs):
            g_va = get_image_base() + gr
            if g_va in ex_vas_lg:
                continue
            try:
                raw_1024 = pe.read_bytes(gr, 2048)
            except Exception:
                continue
            if len(raw_1024) < 8:
                continue
            t_buf = bytearray(raw_1024)
            patched_any = False
            for qi in range(len(t_buf) // 8):
                qoff = qi * 8
                if (g_va + qoff) in ic_stub_by_va:
                    t_buf[qoff : qoff + 8] = ic_stub_by_va[g_va + qoff]
                    continue
                if struct.unpack_from("<Q", t_buf, qoff)[0] == 0:
                    p1_va = _LEA_GLOB_PTR_BASE + (((ti * 4 + (qi & 3)) % 32) * 0x1000)
                    struct.pack_into("<Q", t_buf, qoff, p1_va)
                    need_ptr_nodes.add(p1_va)
                    patched_any = True
            if patched_any:
                tw.append((g_va, bytes(t_buf)))
                ex_vas_lg.add(g_va)
        for mi_g, gr_m in enumerate(bss_mov_globs):
            g_va = get_image_base() + gr_m
            if g_va in explicit_tw_vas:
                continue
            p1_va = _LEA_GLOB_PTR_BASE + (((mi_g + 24) % 32) * 0x1000)
            if g_va in ex_vas_lg:
                tw = [(v_t, d_t) for v_t, d_t in tw if int(v_t) != g_va]
            tw.append((g_va, struct.pack("<Q", p1_va)))
            ex_vas_lg.add(g_va)
            need_ptr_nodes.add(p1_va)
        if need_ptr_nodes:
            p1_buf = bytearray(0x1000)
            for p_off in range(0, 0x1000, 8):
                struct.pack_into("<Q", p1_buf, p_off, _LEA_GLOB_LEAF_VA)
            p1_bytes = bytes(p1_buf)
            for p1_va in sorted(need_ptr_nodes):
                if p1_va not in ex_vas_lg:
                    tw.append((p1_va, p1_bytes))
                    ex_vas_lg.add(p1_va)
            if _LEA_GLOB_LEAF_VA not in ex_vas_lg:
                leaf_b = bytearray(0x1000)
                for l_off in range(0, 0x1000, 8):
                    struct.pack_into("<II", leaf_b, l_off, 2, 1)
                tw.append((_LEA_GLOB_LEAF_VA, bytes(leaf_b)))
                ex_vas_lg.add(_LEA_GLOB_LEAF_VA)
    if asym_mode == 5:
        tw_a5: list[tuple[int, bytes]] = []
        arg_ptrs_sorted = sorted(arg_ptrs)
        for va_a, data_a in tw:
            if get_heap_base() <= va_a < get_heap_base() + 0x1000000 and len(data_a) >= 16 and va_a not in explicit_tw_vas:
                buf_a = bytearray(data_a)
                split_a: int | None = None
                for ap_a in arg_ptrs_sorted:
                    if va_a < ap_a < va_a + len(buf_a):
                        split_a = ap_a
                        break
                if split_a is not None:
                    rel_sp_a = split_a - va_a
                    buf_a[:rel_sp_a] = bytes(rel_sp_a)
                tw_a5.append((va_a, bytes(buf_a)))
            else:
                tw_a5.append((va_a, data_a))
        tw = tw_a5
    elif asym_mode > 0:
        tw = _apply_v10_asym_heap(tw, asym_mode, arg_ptrs)
    if hash_asym_mode > 0:
        ht1 = get_heap_base() + 0x540000
        ht2 = get_heap_base() + 0x542000
        ht_leaf = get_heap_base() + 0x544000
        k1 = ht_leaf + 1
        k2 = ht_leaf + 2
        k3 = ht_leaf + 5
        if args and isinstance(args[0], int) and args[0] == 0 and (not isinstance(ao_ov, dict) or "0" not in ao_ov) and (not pks or pks[0] in ("u64", "u32")):
            args[0] = get_heap_base() + 0x10000
        ha_key = int(args[0]) if (args and isinstance(args[0], int) and int(args[0]) != 0) else k3
        ha_cap = 4 if hash_asym_mode in (1, 2) else 7
        bss_ptr_rvas = set(bss_mov_globs) | set(ic_glob_excl)
        ha_excl_vas = {
            _VTABLE_RICH_VA, get_leaf_node_base(), _LEA_GLOB_LEAF_VA, _TREE_BASE_VA,
        } | explicit_tw_vas
        ha_bss_vas: set[int] = set()
        for rg_ent in (rec.get("read_globals") or ()):
            gr_h = int(rg_ent[0]) if isinstance(rg_ent, (list, tuple)) else int(rg_ent)
            sz_h = int(rg_ent[1]) if (isinstance(rg_ent, (list, tuple)) and len(rg_ent) >= 2) else 4
            if sz_h == 4 and gr_h not in bss_ptr_rvas:
                g_va_h = get_image_base() + gr_h
                if g_va_h not in ha_excl_vas:
                    ha_bss_vas.add(g_va_h)
        ht_new_vas = {ht1, ht2, ht_leaf} - explicit_tw_vas
        ha_tw: list[tuple[int, bytes]] = []
        for va_h, data_h in tw:
            if va_h in ht_new_vas or (va_h in ha_bss_vas and len(data_h) <= 8):
                continue
            is_arg_b = any(va_h <= ap_h < va_h + len(data_h) for ap_h in arg_ptrs)
            in_heap_rng = (
                (get_heap_base() <= va_h < get_heap_base() + 0x1000000)
                or (_LEA_GLOB_PTR_BASE <= va_h < _LEA_GLOB_PTR_BASE + 0x40000)
                or (get_deep_heap_ptr_base() <= va_h < get_deep_heap_ptr_base() + 0x20000)
            )
            if (not is_arg_b) and in_heap_rng and va_h not in ha_excl_vas and len(data_h) >= 64:
                buf_h = bytearray(data_h)
                lim_h = (min(len(buf_h), 0x800) // 64) * 64
                for boff in range(0, lim_h, 64):
                    if hash_asym_mode == 1:
                        struct.pack_into("<QQQQQQQQ", buf_h, boff, k1, k2, ha_key, k1, k3, k2, 0, 0)
                    else:
                        struct.pack_into("<QQQQQQQQ", buf_h, boff, 0, k1, k2, k3, ha_key, k1, k3, k2)
                ha_tw.append((va_h, bytes(buf_h)))
            else:
                ha_tw.append((va_h, data_h))
        ha_aligned8 = [v for v in sorted(ha_bss_vas) if (v % 8) == 0]
        ha_zero_vas = {ha_aligned8[1]} if (hash_asym_mode == 1 and len(ha_aligned8) >= 2) else set()
        for g_va_h in sorted(ha_bss_vas):
            if g_va_h in ha_zero_vas:
                ha_val = 0
            elif (g_va_h % 8) == 0:
                ha_val = ha_cap
            else:
                ha_val = 1
            ha_tw.append((g_va_h, struct.pack("<I", ha_val)))
        for ht_v in sorted(ht_new_vas):
            ha_tw.append((ht_v, bytes(0x1000)))
        tw = ha_tw
        if mks:
            ha_mks: list[Win64Mock] = []
            for mk_h in mks:
                om_low_h = int(getattr(mk_h, "out_write_mask", 0) or 0) & 0xFF
                owl_h = int(getattr(mk_h, "out_write_len", 0) or 0)
                if om_low_h != 0 and owl_h >= 16:
                    rem_h = owl_h - 32
                    tail_h = (struct.pack("<Q", ht_leaf) * ((max(0, rem_h) // 8) + 1))[:max(0, rem_h)]
                    p1_h = (struct.pack("<IIQ", ha_cap, 0, ht1) + bytes(16) + tail_h)[:owl_h]
                    p2_h = (struct.pack("<IIQ", ha_cap, 0, ht2) + bytes(16) + tail_h)[:owl_h]
                    mk_h = Win64MockV2(
                        target_va=mk_h.target_va, ret_rax=mk_h.ret_rax, ret_xmm0=mk_h.ret_xmm0,
                        patch_text=mk_h.patch_text, slot_idx=mk_h.slot_idx, n_int_args=mk_h.n_int_args,
                        check_xmm0=mk_h.check_xmm0, n_xmm_args=mk_h.n_xmm_args,
                        out_write_mask=om_low_h, out_write_len=owl_h,
                        out_write_seq=[p1_h, p2_h, p2_h, p2_h],
                    )
                ha_mks.append(mk_h)
            mks = ha_mks
    if fp_profile > 0:
        tw = _apply_v19_fp_profile(tw, fp_profile, arg_ptrs=arg_ptrs)
    if rdata_fp > 0:
        rva_rec_rf = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
        sz_rec_rf = int(rec.get("size") or (pe.fn_sizes.get(rva_rec_rf, 0) if pe is not None else 0))
        f32_ext, f64_ext = _extract_v19_rdata_floats(pe, rva_rec_rf, sz_rec_rf)
        tw = _apply_v19_rdata_fp_profile(tw, rdata_fp, f32_ext, f64_ext, arg_ptrs=arg_ptrs)
    if sort_mode > 0:
        eff_sort_ranges = sort_ranges or [(ap_s, 0x400, 16) for ap_s in sorted(arg_ptrs)[:1]]
        for s_va, s_len, s_stride in eff_sort_ranges:
            if s_len <= 0 or s_va in explicit_tw_vas:
                continue
            es_s = max(4, int(s_stride))
            n_el_s = max(1, s_len // es_s)
            new_tw_sr: list[tuple[int, bytes]] = []
            patched_sr = False
            for va_t, data_t in tw:
                if (not patched_sr) and (va_t <= s_va) and (s_va < va_t + max(len(data_t), s_len)):
                    patched_sr = True
                    rel_s = s_va - va_t
                    buf_s = bytearray(data_t.ljust(rel_s + s_len, b"\x00"))
                    for ei_s in range(n_el_s):
                        e_off = rel_s + ei_s * es_s
                        for sub_w in range(0, es_s - 3, 4):
                            if sort_mode == 1:
                                struct.pack_into("<f", buf_s, e_off + sub_w, float(n_el_s - ei_s) + 0.5)
                            elif sort_mode == 2:
                                v_alt = float(n_el_s - ei_s) if (ei_s & 1) == 0 else (float(ei_s) - 4.25)
                                struct.pack_into("<f", buf_s, e_off + sub_w, v_alt)
                            elif sort_mode == 3:
                                iv = 10000 - ei_s * 7 - sub_w
                                struct.pack_into("<I", buf_s, e_off + sub_w, iv & 0xFFFFFFFF)
                            else:
                                if sub_w == 0:
                                    v_s4 = float((ei_s % 5) * 2.5 - 3.0)
                                    struct.pack_into("<f", buf_s, e_off + sub_w, v_s4)
                                else:
                                    iv4 = (n_el_s - ei_s) ^ ((ei_s & 1) * 0x1F)
                                    struct.pack_into("<I", buf_s, e_off + sub_w, iv4 & 0xFFFFFFFF)
                    new_tw_sr.append((va_t, bytes(buf_s)))
                    continue
                new_tw_sr.append((va_t, data_t))
            if not patched_sr:
                buf_s = bytearray(s_len)
                for ei_s in range(n_el_s):
                    e_off = ei_s * es_s
                    for sub_w in range(0, es_s - 3, 4):
                        v_d = float(n_el_s - ei_s) + 0.5
                        struct.pack_into("<f", buf_s, e_off + sub_w, v_d)
                new_tw_sr.append((s_va, bytes(buf_s)))
            tw = new_tw_sr
    if swiss_mode > 0:
        strides = _extract_swisstable_strides(pe, rec)
        tw, _ = _apply_v13_swisstable_profile(tw, swiss_mode, strides, skip_offs=sk_o, skip_vas=sk_v)
    if bss_fp_mode > 0 or (rec.get("has_fp") and (nzg_flag or fp_profile > 0 or rdata_fp > 0)):
        _fp_alt_s = (10.0, 10.0, 20.0, 1.0)
        for idx_bf, (gr_fp, sz_fp) in enumerate(_extract_v19_bss_float_globals(pe, rec)):
            g_va_fp = get_image_base() + gr_fp
            if g_va_fp not in explicit_tw_vas:
                if bss_fp_mode == 1:
                    vec_f = (0.5, 0.5, 0.5, 0.5)
                    sca_f = 10.0
                elif bss_fp_mode == 2:
                    vec_f = (10.0, 10.0, 10.0, 10.0)
                    sca_f = 0.5
                elif bss_fp_mode >= 3:
                    vec_f = (0.25, 0.25, 0.25, 0.25)
                    sca_f = _fp_alt_s[idx_bf % 4]
                else:
                    fv = 2.0 if (fp_profile == 2 or rdata_fp == 2) else 1.0
                    vec_f = (fv, fv, fv, fv)
                    sca_f = fv
                if sz_fp == 16:
                    pk_fp = struct.pack("<4f", *vec_f)
                elif sz_fp == 8:
                    pk_fp = struct.pack("<d", sca_f)
                else:
                    pk_fp = struct.pack("<f", sca_f)
                tw = [(v_t, d_t) for v_t, d_t in tw if int(v_t) != g_va_fp]
                tw.append((g_va_fp, pk_fp))
    if vtable_rich > 0:
        tw = _apply_v13_vtable_rich(tw, mks, vtable_rich, skip_offs=sk_o, arg_ptrs=arg_ptrs)
        bss_vt_globs = _extract_v19_bss_vtable_globals(pe, rec)
        if bss_vt_globs:
            ex_vas_vt = {int(v) for v, _ in tw}
            if _VTABLE_RICH_OBJ_VA not in ex_vas_vt:
                vto_buf = bytearray(0x1000)
                for qoff_v in range(0, 0x1000, 8):
                    val_vto = _VTABLE_RICH_VA if (qoff_v == 0 or (vtable_rich >= 2 and qoff_v == 8)) else _VTABLE_RICH_OBJ_VA
                    struct.pack_into("<Q", vto_buf, qoff_v, val_vto)
                tw.append((_VTABLE_RICH_OBJ_VA, bytes(vto_buf)))
                ex_vas_vt.add(_VTABLE_RICH_OBJ_VA)
            for gv_vt in bss_vt_globs:
                g_va_vt = get_image_base() + gv_vt
                if g_va_vt not in explicit_tw_vas:
                    tw = [(v_t, d_t) for v_t, d_t in tw if int(v_t) != g_va_vt]
                    tw.append((g_va_vt, struct.pack("<Q", _VTABLE_RICH_OBJ_VA)))
                    ex_vas_vt.add(g_va_vt)
    if small_idx > 0:
        tw = _apply_v19_small_idx_profile(tw, small_idx, arg_ptrs=arg_ptrs)
    if rep_pages:
        ex_vas = {int(v) for v, _ in tw}
        rep_writes: list[tuple[int, bytes]] = []
        for pg_va in rep_pages:
            pbase = int(pg_va) & ~0xFFF
            if get_heap_base() <= pbase and pbase + 0x1000 <= get_heap_base() + HEAP_SIZE and pbase not in ex_vas:
                is_ptr_pg = (_REPAIR_PTR_PAGE_BASE <= pbase < _REPAIR_PTR_PAGE_BASE + 0x80000)
                rep_buf = bytearray(_V19_REPAIR_PTR_PAGE_BYTES if is_ptr_pg else _V19_REPAIR_PAGE_BYTES)
                if vtable_rich > 0:
                    struct.pack_into("<Q", rep_buf, 0, _VTABLE_RICH_VA)
                rep_writes.append((pbase, bytes(rep_buf)))
                ex_vas.add(pbase)
        tw = rep_writes + tw
    if empty80_mode > 0:
        descs_80 = _extract_v19_embedded_hash_descs(pe, rec)
        strides_80 = _extract_swisstable_strides(pe, rec)
        st_80 = max(16, min(4096, ((strides_80[0] if strides_80 else 0x190) + 15) & ~15))
        need_len_80 = max(0x2000, min(0x6000, 4 * st_80 + 32))
        arr80_va = _SWISS_ARR_BASE
        arr80_buf = bytearray(need_len_80)
        if empty80_mode == 1:
            grp_ctl = b"\x80" * 16
        elif empty80_mode == 2:
            grp_ctl = b"\x01\x02" + (b"\x80" * 14)
        else:
            grp_ctl = b"\x01" + (b"\x80" * 15)
        for gi in range(4):
            off_g = gi * st_80
            if off_g + 16 <= need_len_80:
                arr80_buf[off_g : off_g + 16] = grp_ctl
        slot_stride_80 = max(4, (st_80 - 16) // 16) if st_80 >= 80 else 8
        for gi in range(4):
            off_g = gi * st_80
            for si_k in range(16):
                pos_k = off_g + 16 + si_k * slot_stride_80
                if pos_k + 8 <= need_len_80:
                    struct.pack_into("<II", arr80_buf, pos_k, si_k + 1, si_k + 1)
                for q_off_s in range(pos_k + 8, pos_k + slot_stride_80, 8):
                    if q_off_s + 8 <= need_len_80:
                        struct.pack_into("<Q", arr80_buf, q_off_s, get_deep_heap_ptr_base() + ((si_k & 0xF) * 0x200))
        new_tw_80: list[tuple[int, bytes]] = []
        wrote_arr80 = False
        covered_arg_ptrs: set[int] = set()
        max_need = max((max(co, po) + 8 for co, po, _ in descs_80), default=16)
        cnt_val_80 = 2 if empty80_mode == 3 else 1
        for va_e, data_e in tw:
            if va_e == arr80_va:
                new_tw_80.append((arr80_va, bytes(arr80_buf)))
                wrote_arr80 = True
            elif (
                get_heap_base() <= va_e < get_heap_base() + 0x1000000
                and va_e not in explicit_tw_vas
                and va_e != get_leaf_node_base()
                and va_e != _VTABLE_RICH_VA
                and va_e != _VTABLE_RICH_OBJ_VA
                and not (_SWISS_ARR_BASE <= va_e < _SWISS_ARR_BASE + 0x80000)
                and not (_SWISS_DEEP_PTR_BASE <= va_e < _SWISS_DEEP_PTR_BASE + 0x80000)
                and len(data_e) >= 16
            ):
                b_e = bytearray(data_e)
                patch_bases = [ap - va_e for ap in sorted(arg_ptrs) if va_e <= ap < va_e + len(data_e)]
                for ap in sorted(arg_ptrs):
                    if va_e <= ap < va_e + len(data_e):
                        covered_arg_ptrs.add(ap)
                if not patch_bases:
                    patch_bases = [0]
                req_len = max(bo + max_need for bo in patch_bases)
                if len(b_e) < req_len:
                    while len(b_e) < req_len:
                        b_e.extend(struct.pack("<Q", get_deep_heap_ptr_base()))
                    del b_e[req_len:]
                for bo in patch_bases:
                    for co, po, is_w in descs_80:
                        if is_w:
                            struct.pack_into("<H", b_e, bo + co, cnt_val_80)
                        else:
                            struct.pack_into("<I", b_e, bo + co, cnt_val_80)
                        struct.pack_into("<Q", b_e, bo + po, arr80_va)
                new_tw_80.append((va_e, bytes(b_e)))
            else:
                new_tw_80.append((va_e, data_e))
        for ap in sorted(arg_ptrs - covered_arg_ptrs):
            if ap not in explicit_tw_vas:
                buf_ap = bytearray()
                req_ap = max(0x100, max_need)
                while len(buf_ap) < req_ap:
                    buf_ap.extend(struct.pack("<Q", get_deep_heap_ptr_base()))
                del buf_ap[req_ap:]
                for co, po, is_w in descs_80:
                    if is_w:
                        struct.pack_into("<H", buf_ap, co, cnt_val_80)
                    else:
                        struct.pack_into("<I", buf_ap, co, cnt_val_80)
                    struct.pack_into("<Q", buf_ap, po, arr80_va)
                new_tw_80.append((ap, bytes(buf_ap)))
        if not wrote_arr80:
            new_tw_80.append((arr80_va, bytes(arr80_buf)))
        tw = new_tw_80
    if hash_mask > 0:
        skip_ai_hm = {int(k) for k in ao_ov} if isinstance(ao_ov, dict) else None
        tw, args = _apply_v19_hash_mask_profile(
            tw, args, pks, _effective_deref_args_v22(rec), hash_mask, rec,
            ic_glob_excl=ic_glob_excl, pe=pe, skip_arg_idxs=skip_ai_hm,
        )
    if (swiss_mode > 0 or empty80_mode > 0) and tw:
        strides_sw_p = _extract_swisstable_strides(pe, rec)
        st_sw_p = max(16, min(16384, ((strides_sw_p[0] if strides_sw_p else 0x10) + 15) & ~15))
        tw_p80: list[tuple[int, bytes]] = []
        for va_sw, data_sw in tw:
            if (
                ((get_deep_heap_ptr_base() <= va_sw < get_deep_heap_ptr_base() + 0x20000)
                 or (_REPAIR_PTR_PAGE_BASE <= va_sw < _REPAIR_PTR_PAGE_BASE + 0x80000)
                 or (get_heap_base() + 0x600000 <= va_sw < get_heap_base() + 0xA00000))
                and len(data_sw) >= 16
                and va_sw not in explicit_tw_vas
            ):
                b_sw = bytearray(data_sw)
                for gi_sw in range(max(1, len(b_sw) // st_sw_p)):
                    pos_s80 = gi_sw * st_sw_p + 15
                    if pos_s80 < len(b_sw) and b_sw[pos_s80] == 0:
                        b_sw[pos_s80] = 0x80
                tw_p80.append((va_sw, bytes(b_sw)))
            else:
                tw_p80.append((va_sw, data_sw))
        tw = tw_p80
    if tree_mode > 0:
        head_va = _TREE_BASE_VA
        root_va = _TREE_BASE_VA + 0x80
        left_va = _TREE_BASE_VA + 0x100
        right_va = _TREE_BASE_VA + 0x180
        tbuf = bytearray(0x200)
        for off_p in range(0, 0x200, 8):
            struct.pack_into("<Q", tbuf, off_p, get_deep_heap_ptr_base())
        if tree_mode == 1:
            struct.pack_into("<QQQ", tbuf, 0x00, left_va, root_va, right_va)
            tbuf[0x18] = 1
            tbuf[0x19] = 1
            struct.pack_into("<QQQ", tbuf, 0x80, left_va, head_va, right_va)
            tbuf[0x80 + 0x18] = 0
            tbuf[0x80 + 0x19] = 0
            struct.pack_into("<QQQ", tbuf, 0x100, head_va, root_va, head_va)
            tbuf[0x100 + 0x18] = 0
            tbuf[0x100 + 0x19] = 0
            struct.pack_into("<QQQ", tbuf, 0x180, head_va, root_va, head_va)
            tbuf[0x180 + 0x18] = 0
            tbuf[0x180 + 0x19] = 0
        else:
            struct.pack_into("<QQQ", tbuf, 0x00, head_va, head_va, head_va)
            tbuf[0x18] = 1
            tbuf[0x19] = 1
        tw = [(v_t, d_t) for v_t, d_t in tw if int(v_t) != head_va]
        tw.append((head_va, bytes(tbuf)))
        _bl_t, _bm_t = _extract_v19_bss_ptr_globals(pe, rec)
        for gr_m in _bm_t:
            g_va_m = get_image_base() + gr_m
            if g_va_m not in explicit_tw_vas:
                tw = [(v_t, d_t) for v_t, d_t in tw if int(v_t) != g_va_m]
                tw.append((g_va_m, struct.pack("<Q", head_va)))
        sz_t = 3 if tree_mode == 1 else 0
        tw_upd_t: list[tuple[int, bytes]] = []
        for va_t, d_t in tw:
            if any(va_t <= ap_t < va_t + len(d_t) for ap_t in arg_ptrs) and va_t not in explicit_tw_vas:
                bm_t = bytearray(max(len(d_t), 0x40))
                bm_t[:len(d_t)] = d_t
                struct.pack_into("<QQ", bm_t, 0, head_va, sz_t)
                tw_upd_t.append((va_t, bytes(bm_t)))
            else:
                tw_upd_t.append((va_t, d_t))
        tw = tw_upd_t
    if rw_mode > 0:
        tw = _apply_v19_rwlock_profile(
            tw, rw_mode, pe, rec, arg_ptrs=arg_ptrs, ic_glob_excl=ic_glob_excl,
        )
    if lock_heap > 0:
        tw = _apply_v19_lock_heap_profile(tw, lock_heap, arg_ptrs=arg_ptrs)
    if spin_low > 0:
        rva_rec = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
        has_cx, cx_globs = _extract_cmpxchg_globals(pe, rva_rec)
        if has_cx and cx_globs:
            _spin_map = {1: 0, 2: 0x100, 3: 0x10000, 4: 0x1000000, 5: 0x100000000}
            pay = struct.pack("<Q", _spin_map.get(spin_low, 0x100))
            for gv in cx_globs[:12]:
                tw.append((gv, pay))
    if tls_rich:
        tw = [(get_tls_block0_base(), _V11_TLS_RICH_BYTES)] + tw
    if base_xo_ov:
        xo.update(base_xo_ov)
    if isinstance(ao_ov, dict) and ao_ov:
        xo_ov_pre2 = case_spec.get("v9_xo") or case_spec.get("v8_xo") or {}
        for sk_c3, val_c3 in ao_ov.items():
            ai_c3 = int(sk_c3)
            if 0 <= ai_c3 < len(args):
                ival_c3 = int(val_c3) & 0xFFFFFFFFFFFFFFFF
                pk_c3 = pks[ai_c3] if ai_c3 < len(pks) else "u64"
                if pk_c3 == "f32" and ai_c3 < 4 and str(ai_c3) not in xo_ov_pre2:
                    xo[ai_c3] = (ival_c3 & 0xFFFFFFFF).to_bytes(4, "little") + bytes(12)
                elif pk_c3 == "f64" and ai_c3 < 4 and str(ai_c3) not in xo_ov_pre2:
                    xo[ai_c3] = ival_c3.to_bytes(8, "little") + bytes(8)
                else:
                    args[ai_c3] = ival_c3
    if zero_cb_mode > 0 and tw:
        cb_offs = _extract_v22_guarded_cb_offs(pe, rec)
        if cb_offs:
            tw_cb: list[tuple[int, bytes]] = []
            for va_z, data_z in tw:
                if (
                    get_heap_base() <= va_z < get_heap_base() + 0x1000000
                    and va_z != _VTABLE_RICH_VA
                    and va_z != get_leaf_node_base()
                    and not (_REPAIR_PTR_PAGE_BASE <= va_z < _REPAIR_PTR_PAGE_BASE + 0x80000)
                    and len(data_z) >= 8
                ):
                    b_z = bytearray(data_z)
                    base_offs_z = sorted({0} | {ap - va_z for ap in arg_ptrs if va_z <= ap < va_z + len(b_z)})
                    for bo_z in base_offs_z:
                        for c_off in cb_offs:
                            pos_z = bo_z + c_off
                            if pos_z + 8 <= len(b_z) and (va_z + pos_z) not in explicit_tw_vas:
                                b_z[pos_z : pos_z + 8] = b"\x00" * 8
                    tw_cb.append((va_z, bytes(b_z)))
                else:
                    tw_cb.append((va_z, data_z))
            tw = tw_cb
    if fp_edge > 0:
        _fe_f32_map = {1: 0x7FC00000, 2: 0x3F800000, 3: 0xBF800000, 4: 0x00000000, 5: 0x3F000000}
        _fe_f64_map = {
            1: 0x7FF8000000000000, 2: 0x3FF0000000000000, 3: 0xBFF0000000000000,
            4: 0x0000000000000000, 5: 0x3FE0000000000000,
        }
        _w4_fe = struct.pack("<I", _fe_f32_map.get(fp_edge, 0x3F800000))
        _v16_fe = _w4_fe * 4
        _d16_fe = struct.pack("<2Q", _fe_f64_map.get(fp_edge, 0x3FF0000000000000), _fe_f64_map.get(fp_edge, 0x3FF0000000000000))
        _xo_ov_fe = case_spec.get("v9_xo") or case_spec.get("v8_xo") or {}
        for _ai_fe in range(min(4, len(pks))):
            if str(_ai_fe) in _xo_ov_fe:
                continue
            if pks[_ai_fe] == "f64":
                xo[_ai_fe] = _d16_fe
            elif pks[_ai_fe] in ("f32", "m128"):
                xo[_ai_fe] = _v16_fe
        if tw:
            _tw_fe: list[tuple[int, bytes]] = []
            for _va_fe, _data_fe in tw:
                if (
                    get_heap_base() <= _va_fe < get_heap_base() + 0x1000000
                    and _va_fe != _VTABLE_RICH_VA
                    and _va_fe != get_leaf_node_base()
                    and not (_REPAIR_PTR_PAGE_BASE <= _va_fe < _REPAIR_PTR_PAGE_BASE + 0x80000)
                    and len(_data_fe) >= 4
                ):
                    _buf_fe = bytearray(_data_fe)
                    _n_fe = len(_buf_fe)
                    for _off_fe in range(0, _n_fe - 3, 4):
                        if (_va_fe + _off_fe) in explicit_tw_vas:
                            continue
                        _qoff_fe = _off_fe & ~7
                        if _qoff_fe + 8 <= _n_fe:
                            _qv_fe = int.from_bytes(_buf_fe[_qoff_fe : _qoff_fe + 8], "little")
                            if (
                                (get_image_base() <= _qv_fe < get_image_base() + 0x10000000)
                                or (get_heap_base() <= _qv_fe < get_heap_base() + 0x10000000)
                            ):
                                continue
                        _buf_fe[_off_fe : _off_fe + 4] = _w4_fe
                    _tw_fe.append((_va_fe, bytes(_buf_fe)))
                else:
                    _tw_fe.append((_va_fe, _data_fe))
            tw = _tw_fe
    if isinstance(tw_ov, list):
        for entry in tw_ov:
            va = int(entry[0])
            bs = bytes.fromhex(str(entry[1]))
            if bs:
                tw.append((va, bs))

    out: dict[str, Any] = {
        "args": args,
        "temp_writes": tw,
        "mocks": mks,
    }
    if xo:
        out["xmm_override"] = xo
    return out

def _starter_genomes_v22(rec: dict[str, Any], *, max_cap: int = 28, pe: PeContext | None = None) -> list[dict[str, Any]]:
    v10_list = _starter_genomes_v10(rec)
    base_list = _starter_genomes(rec)
    seeds = rec.get("v5_seeds") or rec.get("v4_seeds") or {}
    pks: list[str] = rec.get("param_kinds") or []
    deref = _effective_deref_args_v22(rec)
    has_hm = 1 if seeds.get("has_handle_mask") else 0
    has_tls = _rec_has_tls(rec)
    ic_meta = rec.get("icall_meta") or {}
    has_icall = bool(ic_meta.get("has_icall") or ic_meta.get("site_count") or ic_meta.get("sites"))
    has_owm = bool(rec.get("post_call_out_masks")) or bool(ic_meta.get("icall_out_masks"))
    n_u64_args = sum(1 for pk in pks if pk == "u64")
    has_nonderef_u64 = any((pk == "u64" and ai not in deref) for ai, pk in enumerate(pks))
    rva_rec = int(rec["rva"], 16) if isinstance(rec["rva"], str) else int(rec["rva"])
    sz_rec = int(rec.get("size") or (pe.fn_sizes.get(rva_rec, 0) if pe is not None else 0))
    f32_ext, f64_ext = _extract_v19_rdata_floats(pe, rva_rec, sz_rec)
    has_fp = bool(seeds.get("float_offs") or seeds.get("fp_consts") or f32_ext or f64_ext)
    has_swiss = _pe_has_swisstable_v22(pe, rec)
    has_cx, _ = _extract_cmpxchg_globals(pe, rva_rec)
    span_hints = _extract_v19_ptr_span_hints(pe, rec)

    v15_front: list[dict[str, Any]] = []
    guarded_cb_offs_st = _extract_v22_guarded_cb_offs(pe, rec)
    if guarded_cb_offs_st:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_zero_cb": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_zero_cb": 1, "v13_vtable_rich": 1},
        ])
    wait_hints_st = _extract_v19_wait_loop_mocks(pe, rec)
    eq_hints_st = _extract_v19_ptr_eq_hints(pe, rec)
    has_hash_p = _has_hash_probe_loop(pe, rec)
    has_rw6180 = any(x[3] for x in wait_hints_st)
    lea_fn_rvas_st = _extract_v19_lea_fn_rvas(pe, rec) if has_icall else []
    emb_hash_descs = _extract_v19_embedded_hash_descs(pe, rec)
    bss_vt_globs_st = _extract_v19_bss_vtable_globals(pe, rec) if has_icall else []
    has_ret_deref = (not has_rw6180) and _has_call_ret_deref(pe, rec)
    if emb_hash_descs:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "hd": 2, "v19_empty80": 2, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "hd": 2, "v19_empty80": 1, "v11_deep_heap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "nzg": 1, "dp": 1, "hd": 2, "v19_empty80": 3, "v11_deep_heap": 1},
        ])
    if bss_vt_globs_st:
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_vtable_rich": 1, "v10_mk_allheap": 1})
        if has_hash_p:
            v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_vtable_rich": 1, "v16_hash_mask": 1, "v10_mk_allheap": 1})
        v15_front.insert(0, {"cl": 4, "sc": 1, "md": [1, 0, 0, 0], "dv": 0, "hz": 0, "nzg": 1, "dp": 1, "v13_vtable_rich": 1, "v10_mk_allheap": 1})
    if has_ret_deref:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v10_mk_allheap": 1},
        ])
    if has_rw6180 and (has_swiss or has_hash_p):
        v15_front = [
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1, "v16_rw_mode": 2, "v16_hash_mask": 1, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1, "v16_rw_mode": 2, "v16_hash_mask": 2, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 2, "v16_rw_mode": 3, "v16_hash_mask": 1, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1, "v16_rw_mode": 2, "v13_sw": 4, "v16_hash_mask": 3, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1, "v16_rw_mode": 2, "v13_sw": 5, "v16_hash_mask": 1, "v11_deep_heap": 1, "v10_mk_allheap": 1},
        ] + v15_front
    elif has_swiss and not has_rw6180:
        v15_front = [
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_hash_mask": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_hash_mask": 2},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_sw": 1, "v16_hash_mask": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_sw": 4, "v16_hash_mask": 3},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_sw": 5, "v16_hash_mask": 1},
        ] + v15_front
    has_tree_v22 = _has_msvc_tree_isnil_v19(pe, rec)
    bss_fp_globs_st = _extract_v19_bss_float_globals(pe, rec) if rec.get("has_fp") else []
    loop_owm_st = _extract_v19_loop_owm_hints(pe, rec)
    if has_tree_v22:
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_tree": 2, "v11_deep_heap": 1, "v10_mk_allheap": 1})
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_tree": 1, "v11_deep_heap": 1, "v10_mk_allheap": 1})
    if loop_owm_st:
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_loop_owm": 2})
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_loop_owm": 1})
    ext_callees_st = {(int(c_s, 16) if isinstance(c_s, str) else int(c_s)) for c_s in (rec.get("ext_callees") or ())}
    if has_tls or (ext_callees_st & _cfg_tls_init_callee_rvas()):
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v9_tw": [[get_tls_block0_base() + 8, "00"]]})
    if span_hints and int(rec.get("branch_count") or 0) >= 25:
        v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_ptr_span": 2, "v11_deep_heap": 1})
        for sm_v in (4, 3, 2, 1):
            v15_front.insert(0, {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_ptr_span": 2, "v20_sort_mode": sm_v})
    if bss_fp_globs_st:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_bss_fp": 1, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_bss_fp": 2, "v11_deep_heap": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_bss_fp": 3, "v11_deep_heap": 1, "v10_mk_allheap": 1},
        ])
    if has_rw6180:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1, "v16_rw_mode": 5},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 2, "v16_rw_mode": 6},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1, "v16_rw_mode": 2},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 4, "v16_rw_mode": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v16_wait_owm": 1, "v16_rw_mode": 2, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v16_wait_owm": 2, "v16_rw_mode": 3, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v16_wait_owm": 3, "v16_rw_mode": 4, "v10_mk_allheap": 1},
        ])
    elif wait_hints_st:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_wait_owm": 2},
        ])
    if lea_fn_rvas_st:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v16_lea_fn_mocks": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v16_lea_fn_mocks": 1},
        ])
    if has_hash_p:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_hash_mask": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v16_hash_mask": 2},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_hash_asym": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v20_hash_asym": 2},
        ])
    if eq_hints_st:
        v15_front.append({"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_ptr_eq": 1})
    # Small-count owm_mode=4/2/3 + multi-arg split FIRST when out-writes exist
    if bool(rec.get("post_call_out_masks")):
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_no_ow": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_no_ow": 1},
        ])
    if has_icall and (len(rec.get("callees") or []) + len(rec.get("ext_callees") or [])) >= 2:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_distinct_mk_heap": 1, "v13_vtable_rich": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_distinct_mk_heap": 1, "v13_vtable_rich": 1, "v10_mk_allheap": 1},
        ])
    if has_owm:
        max_owm_pop = max(
            (bin(int(m_w[0]) & 0xFF).count("1") for m_w in list((rec.get("post_call_out_masks") or {}).values()) + list((ic_meta.get("icall_out_masks") or {}).values())),
            default=0,
        )
        if not bool(rec.get("stack_reloc")):
            v15_front.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v19_owm_ptr": 1, "owm_mode": 1})
        v15_front.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "owm_mode": 4})
        if max_owm_pop >= 2:
            v15_front.extend([
                {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_owm_split": 1, "owm_mode": 4},
                {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_owm_split": 2, "owm_mode": 4},
                {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_owm_split": 2, "v16_owm_cap": 16, "owm_mode": 4},
                {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_owm_split": 1, "owm_mode": 2},
                {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_owm_split": 2, "owm_mode": 2},
            ])
        if max_owm_pop >= 3:
            v15_front.append({"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_owm_split": 3, "owm_mode": 4})
        v15_front.extend([
            {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "owm_mode": 2},
            {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "owm_mode": 3},
        ])
        if has_icall:
            v15_front.extend([
                {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v13_vtable_rich": 1, "owm_mode": 2, "v10_mk_allheap": 1},
                {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v13_vtable_rich": 1, "owm_mode": 4, "v10_mk_allheap": 1},
            ])
    v15_front.extend([
        {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": has_hm, "hd": 1, "nzg": 1},
        {"cl": 2, "sc": 0, "md": [0, 0, 0, 0], "dv": 0, "hz": 0, "nzg": 1},
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1},
    ])
    if span_hints:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v15_ptr_span": 2, **({"v15_rdata_fp": 1} if has_fp else {})},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v15_ptr_span": 1, **({"v15_rdata_fp": 2} if has_fp else {})},
            {"cl": 2, "sc": 0, "md": [0, 0, 0, 0], "dv": 0, "hz": 0, "v15_ptr_span": 3},
        ])
    if has_swiss:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": has_hm, "hd": 1, "nzg": 1, "v13_sw": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": has_hm, "hd": 2, "nzg": 1, "v13_sw": 2, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": has_hm, "hd": 1, "nzg": 1, "v13_sw": 3, "v10_mk_allheap": 1},
        ])
    if has_cx:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "v13_spin_low": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "v13_spin_low": 2, "v10_mk_allheap": 1},
        ])
    if has_fp:
        v15_front.extend([
            *([{"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_rdata_fp": 1, "owm_mode": 5}] if has_owm else []),
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v15_rdata_fp": 1, **({"owm_mode": 2} if has_owm else {})},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v15_rdata_fp": 2, **({"owm_mode": 3} if has_owm else {})},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v11_fp_profile": 4},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_deep_heap": 1, "v11_fp_profile": 5},
        ])
    if has_icall:
        v15_front.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v13_vtable_rich": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "dp": 1, "v13_vtable_rich": 2, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_vtable_rich": 1, "v15_small_idx": 1, "v10_mk_allheap": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v13_vtable_rich": 1, "v15_small_idx": 2, "v10_mk_allheap": 1},
        ])
    v15_front.extend([
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "hd": 1, "nzg": 1, "dp": 1, "v10_mk_allheap": 1},
        {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "hd": 2, "nzg": 1, "dp": 1, "bpt": 1, "v10_mk_allheap": 1},
        {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_small_idx": 1, "v10_mk_allheap": 1},
    ])

    v15_targeted: list[dict[str, Any]] = []
    if has_owm:
        v15_targeted.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v11_ow_range": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "dp": 1, "v11_ow_range": 2},
            {"cl": 2, "sc": 1, "md": [1, 0, 1, 0], "dv": 1, "hz": 0, "owm_mode": 1},
        ])
    if has_nonderef_u64:
        v15_targeted.append(
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_all_ptr_args": 1}
        )
    if len(deref) >= 2 or n_u64_args >= 2:
        v15_targeted.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "v15_ptr_span": 2, "v11_close_ptrs": 1},
            {"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "v15_ptr_span": 1, "v11_close_ptrs": 2},
            {"cl": 2, "sc": 0, "md": [0, 0, 0, 0], "dv": 0, "hz": 0, "v11_close_ptrs": 3},
        ])
    if has_fp:
        v15_targeted.extend([
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_rdata_fp": 3},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v15_rdata_fp": 4},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_fp_profile": 2},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_fp_profile": 3},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v11_fp_profile": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_fp_edge": 1},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_fp_edge": 2},
            {"cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1, "dp": 1, "v22_fp_edge": 3},
        ])
    if has_tls:
        v15_targeted.append({"cl": 4, "sc": 1, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "nzg": 1, "v11_tls_rich": 1, "v10_mk_allheap": 1})

    v15_targeted.extend([
        {
            "cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "nzg": 1,
            "v11_mk_loop": 1,
            **({"v11_ow_range": 1} if has_owm else {}),
            **({"v11_tls_rich": 1} if has_tls else {}),
            **({"v13_vtable_rich": 1} if has_icall else {}),
        },
        {
            "cl": 4, "sc": 2, "md": [1, 1, 0, 0], "dv": 1, "hz": 0, "dp": 1, "nzg": 1,
            "v11_deep_heap": 1, "v11_mk_loop": 2,
            **({"v11_ow_range": 1} if has_owm else {}),
            **({"v13_vtable_rich": 1} if has_icall else {}),
        },
        {
            "cl": 4, "sc": 2, "md": [1, 0, 1, 0], "dv": 0, "hz": 0, "nzg": 1, "dp": 1, "hd": 1,
            "v11_mk_loop": 1,
            **({"v19_owm_ptr": 1, "owm_mode": 1} if (has_owm and not bool(rec.get("stack_reloc"))) else ({"owm_mode": 4} if has_owm else {})),
            **({"v11_tls_rich": 1} if has_tls else {}),
            **({"v13_vtable_rich": 1} if has_icall else {}),
        },
    ])

    if len(deref) >= 2:
        neg_ais = [ai for ai, (lo_a, _hi_a) in sorted(deref.items()) if lo_a < 0]
        if neg_ais:
            tmpl_nd = copy.deepcopy(v15_front[0]) if v15_front else {"cl": 2, "sc": 2, "md": [1, 0, 1, 0], "dv": 1}
            nd_clones: list[dict[str, Any]] = []
            for ai_neg in neg_ais[:2]:
                g_nd = copy.deepcopy(tmpl_nd)
                g_nd["nd"] = [ai_neg]
                ao_nd = dict(g_nd.get("ao") or {})
                ao_nd[str(ai_neg)] = 2
                g_nd["ao"] = ao_nd
                nd_clones.append(g_nd)
            if v15_front:
                v15_front = [v15_front[0]] + nd_clones + v15_front[1:]
            else:
                v15_front = nd_clones

    if int(rec.get("size") or 0) >= 4096:
        z_sp = {"cl": 2, "sc": 1, "md": [0, 0, 0, 0], "dv": 0, "hz": 1, "nzg": 0, "dp": 0}
        v15_front.insert(min(4, len(v15_front)), z_sp)

    if bool(rec.get("stack_reloc")) and has_owm:
        for g_sr in v15_front:
            if not g_sr.get("v19_owm_ptr"):
                g_sr.setdefault("owm_mode", 4)

    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for g in v15_front + v15_targeted + v10_list + base_list:
        rg = repr(g)
        if rg not in seen:
            seen.add(rg)
            merged.append(g)
    return merged[:max_cap]

def _extra_polish_candidates_v19(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    extra = _extra_polish_candidates_v11(selected)
    if selected:
        b = copy.deepcopy(selected[0])
        for p in ({"v13_sw": 2, "nzg": 1}, {"v13_spin_low": 1}, {"v13_vtable_rich": 1}):
            cp = copy.deepcopy(b)
            cp.update(p)
            extra.append(cp)
    return extra

_IAT_RANGE_V19_CACHE: dict[str, tuple[int, int]] = {}

def _get_pe_iat_range_v19(pe: PeContext) -> tuple[int, int]:
    k = str(getattr(pe, "exe_path", ""))
    if k in _IAT_RANGE_V19_CACHE:
        return _IAT_RANGE_V19_CACHE[k]
    res = (0, 0)
    try:
        with open(pe.exe_path, "rb") as f_pe:
            hdr = f_pe.read(4096)
        pe_off = struct.unpack_from("<I", hdr, 0x3C)[0]
        opt_off = pe_off + 24
        iat_r, iat_s = struct.unpack_from("<II", hdr, opt_off + 112 + 12 * 8)
        res = (int(iat_r), int(iat_s))
    except Exception:
        pass
    _IAT_RANGE_V19_CACHE[k] = res
    return res

def synthesize_v22_concolic_cases(
    sb_ref: list[Win64SandboxV4],
    make_sb: Callable[[], Win64SandboxV4],
    coff: RelocatedCoff,
    cov_coff: RelocatedCoff,
    rec: dict[str, Any],
    pe: PeContext,
    loop_groups: list[list[int]],
    jcc_rva_to_idx: dict[int, int],
    *,
    max_stage1_probes: int = 28,
    max_solves: int = 192,
    solve_timeout_ms: int = 120,
    wall_cap_s: float = 12.0,
    timeout_ms: int = 65,
) -> tuple[list[dict[str, Any]], set[int], str | None]:
    """Run V13 high-yield QF_BV concolic synthesis."""
    rva = int(rec["rva"], 16)
    size = int(rec["size"])
    sym = rec["symbol"]
    rk = rec["ret_kind"]
    stk_reloc = tuple(rec["stack_reloc"]) if rec.get("stack_reloc") else None
    reloc_mem = bool(rec.get("reloc_mem"))
    n_br = int(rec.get("branch_count", 0))
    trap_set = {int(x) for x in rec.get("trap_edges", [])}
    jm = rec.get("jtbl_meta") or {}
    arm_cov_base = int(jm.get("arm_cov_base", 2 * n_br))
    non_trap_arm_slots = {int(x) for x in jm.get("non_trap_arm_slots", ())}
    n_unique_non_trap_arms = len(non_trap_arm_slots)
    deref_eff = _effective_deref_args_v22(rec)
    _iat_rva_u, _iat_sz_u = _get_pe_iat_range_v19(pe)
    _wr_sec_ranges = [
        (get_image_base() + int(sec["vaddr"]), get_image_base() + int(sec["vaddr"]) + int(sec["vsize"]))
        for sec in (getattr(pe, "sections", None) or [])
        if int(sec.get("chars", 0)) & 0x80000000
    ]

    def _is_patchable_call_ea(ea_v: int | None) -> tuple[bool, int, int]:
        if ea_v is None or ea_v <= 0:
            return False, 0, 0
        if get_heap_base() <= ea_v < get_heap_base() + HEAP_SIZE:
            blk_lo = max(get_heap_base(), ea_v - 0x40000)
            return True, blk_lo, min(get_heap_base() + HEAP_SIZE, ea_v + 0x40000)
        for s_lo, s_hi in _wr_sec_ranges:
            if s_lo <= ea_v < s_hi:
                return True, s_lo, s_hi
        rva_v = ea_v - get_image_base()
        if _iat_sz_u > 0 and _iat_rva_u <= rva_v < (_iat_rva_u + _iat_sz_u):
            return True, get_image_base() + _iat_rva_u, get_image_base() + _iat_rva_u + _iat_sz_u
        return False, 0, 0

    def _append_tw_override(tw_list: list[Any], va_t: int, bs_hex: str) -> list[Any]:
        va_lo = int(va_t)
        va_hi = va_lo + max(1, len(str(bs_hex)) // 2)
        out_tw_l = [
            e for e in tw_list
            if not (int(e[0]) >= va_lo and (int(e[0]) + max(1, len(str(e[1])) // 2)) <= va_hi)
        ]
        out_tw_l.append([va_lo, bs_hex])
        return out_tw_l

    scale_k = min(384, max(max_solves, 96 + n_br * 8 + n_unique_non_trap_arms * 8))
    if size > 16384:
        wall_cap_s = max(wall_cap_s, 24.0)
        scale_k = min(512, scale_k + 128)
    elif size > 4096:
        wall_cap_s = max(wall_cap_s, 18.0)
        scale_k = min(448, scale_k + 96)
    elif size > 2048:
        wall_cap_s = max(wall_cap_s, 14.0)
        scale_k = min(416, scale_k + 64)
    if n_unique_non_trap_arms > 0:
        wall_cap_s = max(wall_cap_s, 18.0 if size > 4096 else 14.0)
        max_stage1_probes = max(max_stage1_probes, 36)
    max_solves = max(scale_k, min(420, n_br * 3))
    max_stage1_probes = min(36, max_stage1_probes)

    cov_sym_va = cov_coff.symbols[sym]
    t0 = time.monotonic()

    aux_sbs: dict[str, tuple[Win64SandboxV4, Any]] = {}

    def _ensure_coff(c_obj: RelocatedCoff, role: str) -> Win64SandboxV4:
        if role == "clean":
            sb = sb_ref[0]
        else:
            entry = aux_sbs.get(role)
            if entry is None:
                sb = make_sb()
                sb.__enter__()
                aux_sbs[role] = (sb, None)
            else:
                sb = entry[0]
        tag = getattr(sb, "_loaded_v9_tag", None)
        if tag != ((str(c_obj.obj_path), id(c_obj)), role):
            sb.load_coff(c_obj)
            setattr(sb, "_loaded_v9_tag", ((str(c_obj.obj_path), id(c_obj)), role))
        return sb

    def _restart_sb(c_obj: RelocatedCoff, role: str) -> Win64SandboxV4:
        if role == "clean":
            try:
                sb_ref[0].__exit__(None, None, None)
            except Exception:
                pass
            sb_ref[0] = make_sb()
            sb_ref[0].__enter__()
            sb_ref[0].load_coff(c_obj)
            setattr(sb_ref[0], "_loaded_v9_tag", ((str(c_obj.obj_path), id(c_obj)), role))
            return sb_ref[0]
        old = aux_sbs.pop(role, None)
        if old is not None:
            try:
                old[0].__exit__(None, None, None)
            except Exception:
                pass
        sb_n = make_sb()
        sb_n.__enter__()
        sb_n.load_coff(c_obj)
        setattr(sb_n, "_loaded_v9_tag", ((str(c_obj.obj_path), id(c_obj)), role))
        aux_sbs[role] = (sb_n, None)
        return sb_n

    def _probe_cov(c_item: dict[str, Any], *, t_ms: int | None = None) -> tuple[bool, set[int], tuple[bool, bool, Any]]:
        sb = _ensure_coff(cov_coff, "cov")
        try:
            res = sb.call(
                cov_sym_va,
                c_item["args"],
                temp_writes=c_item["temp_writes"] + [(get_cov_va(), bytes(V22_COV_BYTES))],
                mocks=c_item["mocks"],
                allow_fault=True,
                timeout_ms=(min(timeout_ms, 35) if t_ms is None else t_ms),
                xmm_override=c_item.get("xmm_override"),
            )
        except Exception as exc:
            if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in str(exc):
                _restart_sb(cov_coff, "cov")
            return False, set(), (False, False, None)
        if res.status != "ok":
            if len(res.calls) > 2048:
                del res
                gc.collect()
            return False, set(), (False, False, None)
        edges: set[int] = set()
        has_noncov_write = False
        hi = get_cov_va() + V22_COV_BYTES
        for w_va, w_bs in res.writes:
            w_end = w_va + len(w_bs)
            if w_va < get_cov_va() or w_end > hi:
                has_noncov_write = True
            if w_end <= get_cov_va() or w_va >= hi:
                continue
            for bi, bv in enumerate(w_bs):
                addr = w_va + bi
                if get_cov_va() <= addr < hi and bv != 0:
                    edges.add(addr - get_cov_va())
        has_call = bool(res.calls)
        if rk == "void":
            ret_b: Any = None
        elif rk == "xmm0_bits":
            ret_b = res.xmm0
        elif rk == "f32":
            ret_b = res.xmm0[:4]
        elif rk == "f64":
            ret_b = res.xmm0[:8]
        elif rk == "u8":
            ret_b = res.rax & 0xFF
        elif rk == "u16":
            ret_b = res.rax & 0xFFFF
        else:
            ret_b = res.rax
        return True, edges, (has_noncov_write, has_call, ret_b)

    def _verify_pair(c_item: dict[str, Any]) -> tuple[bool, str | None]:
        sb = _ensure_coff(coff, "clean")
        try:
            diff_win64_fast_v2(
                sb, coff, rva, sym, [c_item],
                ret_kind=rk, max_ulp=0, timeout_ms=timeout_ms, stack_reloc=stk_reloc, reloc_mem=reloc_mem,
            )
            return True, None
        except Exception as exc:
            msg = str(exc)
            if isinstance(exc, (BrokenPipeError, EOFError, OSError)) or "exited" in str(exc):
                _restart_sb(coff, "clean")
            if "timeout" in msg and ("orig=ok" in msg or "cand=ok" in msg):
                try:
                    diff_win64_fast_v2(
                        _ensure_coff(coff, "clean"), coff, rva, sym, [c_item],
                        ret_kind=rk, max_ulp=0, timeout_ms=max(250, timeout_ms * 4), stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                    )
                    return True, None
                except Exception as exc2:
                    msg = str(exc2)
            if "exec_error:" in msg and "orig=ok" not in msg:
                return False, None
            return False, f"diff_mismatch:{msg[:180]}"

    def _run_stage2() -> tuple[list[dict[str, Any]], set[int], str | None]:
        verified: list[tuple[dict[str, Any], set[int], tuple[bool, bool, Any], dict[str, Any]]] = []
        covered_edges: set[int] = set()
        traced_specs: list[tuple[dict[str, Any], dict[str, Any], ConcolicTraceV22Result]] = []
        fault_traced_specs: list[tuple[dict[str, Any], dict[str, Any], ConcolicTraceV22Result]] = []
        traced_sigs: set[str] = set()
        fault_traced_sigs: set[str] = set()
        seen_sigs: set[str] = set()
        seen_edge_sigs: set[frozenset[int]] = set()
        repaired_loop_sigs: dict[tuple[frozenset[int], bool], int] = {}
        tried_hot_mk_breaks: set[tuple[str, tuple[int, ...]]] = set()
        swiss_patched_ctrl_keys: set[tuple[int, int]] = set()
        swiss_mid_rounds = 0
        fault_dedup: dict[tuple[int, bool, int], int] = {}
        fault_dedup_edge: dict[tuple[int, bool], int] = {}
        has_span_hints_s = bool(_extract_v19_ptr_span_hints(pe, rec))
        sym_max_steps = 6000 if (has_span_hints_s or size > 4096) else 4000
        sym_early_loop = 96 if has_span_hints_s else 16
        div_zero_fixes: dict[int, tuple[dict[str, int], list[list[Any]]]] = {}
        ptr_fault_fixes: dict[int, tuple[dict[str, int], list[list[Any]], list[int]]] = {}
        stage2_repair_rip_hits: dict[tuple[int, str], int] = {}
        stage2_repairs_used = 0
        solves_since_last_cov_gain = 0
        max_s2_repairs = 120 if size > 4096 else 72
        solves_used = 0
        traced_count = 0
        max_traces = min(320, max(80, n_br * 2))

        def _apply_dz_fix_v22(sp_base: dict[str, Any], dz_fix: tuple[dict[str, int], list[list[Any]]]) -> dict[str, Any]:
            d_ao, d_tw = dz_fix
            cp = _clone_case_spec_v19(sp_base)
            if d_ao:
                ao_c = dict(cp.get("v9_ao") or cp.get("v8_ao") or {})
                for ka, va_a in d_ao.items():
                    ao_c[str(ka)] = int(va_a)
                cp["v9_ao"] = ao_c
                cp.pop("v8_ao", None)
            if d_tw:
                tw_c = list(cp.get("v9_tw") or cp.get("v8_tw") or [])
                for va_t, hex_t in d_tw:
                    tw_c = _append_tw_override(tw_c, int(va_t), str(hex_t))
                cp["v9_tw"] = tw_c
                cp.pop("v8_tw", None)
            return cp

        def _record_dz_fix_v22(f_rip_d: int, sp_orig: dict[str, Any], sp_fixed: dict[str, Any]) -> None:
            if f_rip_d <= 0 or f_rip_d in div_zero_fixes:
                return
            ao0 = dict(sp_orig.get("v9_ao") or sp_orig.get("v8_ao") or {})
            ao1 = dict(sp_fixed.get("v9_ao") or sp_fixed.get("v8_ao") or {})
            d_ao = {str(k): int(v) for k, v in ao1.items() if ao0.get(k) != v}
            tw0_set = {(int(x[0]), str(x[1])) for x in (sp_orig.get("v9_tw") or sp_orig.get("v8_tw") or ())}
            d_tw = [
                [int(x[0]), str(x[1])]
                for x in (sp_fixed.get("v9_tw") or sp_fixed.get("v8_tw") or ())
                if (int(x[0]), str(x[1])) not in tw0_set
            ]
            if d_ao or d_tw:
                div_zero_fixes[f_rip_d] = (d_ao, d_tw)

        def _apply_ptr_fix_v22(
            sp_base: dict[str, Any], p_fix: tuple[dict[str, int], list[list[Any]], list[int]]
        ) -> dict[str, Any]:
            d_ao, d_tw, d_rpages = p_fix
            cp = _clone_case_spec_v19(sp_base)
            if d_ao:
                ao_c = dict(cp.get("v9_ao") or cp.get("v8_ao") or {})
                for ka, va_a in d_ao.items():
                    ao_c[str(ka)] = int(va_a)
                cp["v9_ao"] = ao_c
                cp.pop("v8_ao", None)
            if d_tw:
                tw_c = list(cp.get("v9_tw") or cp.get("v8_tw") or [])
                for va_t, hex_t in d_tw:
                    tw_c = _append_tw_override(tw_c, int(va_t), str(hex_t))
                cp["v9_tw"] = tw_c
                cp.pop("v8_tw", None)
            if d_rpages:
                rp_c = list(cp.get("v15_repair_pages") or cp.get("v14_repair_pages") or cp.get("v13_repair_pages") or [])
                for pg_p in d_rpages:
                    if int(pg_p) not in rp_c and len(rp_c) < 16:
                        rp_c.append(int(pg_p))
                cp["v15_repair_pages"] = rp_c
            return cp

        def _record_ptr_fix_v22(f_rip_p: int, sp_orig: dict[str, Any], sp_fixed: dict[str, Any]) -> None:
            if f_rip_p <= 0 or f_rip_p in ptr_fault_fixes or len(ptr_fault_fixes) >= 128:
                return
            ao0 = dict(sp_orig.get("v9_ao") or sp_orig.get("v8_ao") or {})
            ao1 = dict(sp_fixed.get("v9_ao") or sp_fixed.get("v8_ao") or {})
            d_ao = {str(k): int(v) for k, v in ao1.items() if ao0.get(k) != v}
            tw0_set = {(int(x[0]), str(x[1])) for x in (sp_orig.get("v9_tw") or sp_orig.get("v8_tw") or ())}
            d_tw = [
                [int(x[0]), str(x[1])]
                for x in (sp_fixed.get("v9_tw") or sp_fixed.get("v8_tw") or ())
                if (int(x[0]), str(x[1])) not in tw0_set
            ]
            rp0_set = {
                int(x)
                for x in (sp_orig.get("v15_repair_pages") or sp_orig.get("v14_repair_pages") or sp_orig.get("v13_repair_pages") or ())
            }
            d_rpages = [
                int(x)
                for x in (sp_fixed.get("v15_repair_pages") or sp_fixed.get("v14_repair_pages") or sp_fixed.get("v13_repair_pages") or ())
                if int(x) not in rp0_set
            ]
            if (d_ao or d_tw) and len(d_tw) <= 16:
                ptr_fault_fixes[f_rip_p] = (d_ao, d_tw, d_rpages[:16])

        def _enqueue_trace(
            sp: dict[str, Any],
            c_it: dict[str, Any],
            tr: ConcolicTraceV22Result | None = None,
            *,
            allow_fault_pool: bool = False,
        ) -> None:
            nonlocal traced_count
            sig_s = repr(sp)
            if traced_count >= max_traces or sig_s in traced_sigs:
                return
            tr_use = tr if tr is not None else trace_pe_concolic_v22(
                pe, rva, size, rec, c_it, jcc_rva_to_idx,
                max_steps=max(sym_max_steps, 6000 if has_span_hints_s else 4000),
                early_loop_break=0, covered_edges=covered_edges,
            )
            traced_sigs.add(sig_s)
            traced_specs.append((sp, c_it, tr_use))
            traced_count += 1
            if allow_fault_pool and (not tr_use.ok) and len(fault_traced_specs) < 24 and sig_s not in fault_traced_sigs:
                fault_traced_sigs.add(sig_s)
                fault_traced_specs.append((sp, c_it, tr_use))

        def _consider_spec(
            spec: dict[str, Any],
            *,
            require_gain: bool = False,
            c_pre: dict[str, Any] | None = None,
            enqueue_unseen_path: bool = False,
            probe_t_ms: int | None = None,
        ) -> tuple[bool, bool, str | None]:
            sig = repr(spec)
            if sig in seen_sigs:
                return False, False, None
            seen_sigs.add(sig)
            c_item = c_pre if c_pre is not None else materialize_v22_case(rec, pe, spec)
            ok_c, edges, obs = _probe_cov(c_item, t_ms=probe_t_ms)
            if not ok_c:
                return False, False, None
            new_e = edges - covered_edges
            need_void_eff = (rk == "void") and (not any(o[0] or o[1] for _, _, o, _ in verified)) and (obs[0] or obs[1])
            obs_rets = {o[2] for _, _, o, _ in verified}
            need_ret_div = (rk != "void") and (obs[2] not in obs_rets)
            if require_gain and verified and not (new_e or need_void_eff or need_ret_div):
                if enqueue_unseen_path:
                    esig = frozenset(edges)
                    if esig not in seen_edge_sigs and traced_count < max_traces:
                        seen_edge_sigs.add(esig)
                        _enqueue_trace(spec, c_item)
                return True, False, None
            ok_p, err_p = _verify_pair(c_item)
            if err_p is not None:
                return False, False, err_p
            if not ok_p:
                return False, False, None
            verified.append((spec, edges, obs, c_item))
            gained = bool(new_e) or need_void_eff or need_ret_div
            covered_edges.update(edges)
            return True, gained, None

        def _is_writable_patch_ea_v22(ea_v: int) -> bool:
            if get_guest_stack_base() <= ea_v < get_guest_stack_base() + get_guest_stack_size():
                return False
            if get_heap_base() <= ea_v < get_heap_base() + HEAP_SIZE:
                return True
            for slo, shi in _wr_sec_ranges:
                if slo <= ea_v < shi:
                    return True
            return False

        def _try_repair_spec(
            bad_spec: dict[str, Any],
            *,
            max_hops: int = 12,
            c_init: dict[str, Any] | None = None,
            tr_init: ConcolicTraceV22Result | None = None,
        ) -> tuple[bool, bool, str | None]:
            nonlocal solves_used
            cur_spec = bad_spec
            c_cur = c_init if c_init is not None else materialize_v22_case(rec, pe, cur_spec)
            if tr_init is None and repaired_loop_sigs:
                tr_pre_c = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_cur, jcc_rva_to_idx,
                    max_steps=min(15000, sym_max_steps * 2),
                    enable_sym=False, early_loop_break=sym_early_loop, covered_edges=covered_edges,
                )
                if tr_pre_c.stopped_reason == "step_limit":
                    br_pre_cnt: dict[int, int] = {}
                    for ev_p in tr_pre_c.events:
                        if ev_p.br_idx >= 0:
                            br_pre_cnt[ev_p.br_idx] = br_pre_cnt.get(ev_p.br_idx, 0) + 1
                    hot_sig_pre = frozenset(b for b, c in br_pre_cnt.items() if c >= 8)
                    if hot_sig_pre and repaired_loop_sigs.get((hot_sig_pre, bool(cur_spec.get("v10_mk_allheap"))), 0) >= 2:
                        return False, False, None
            tr_cur = (
                tr_init
                if tr_init is not None
                else trace_pe_concolic_v22(
                    pe, rva, size, rec, c_cur, jcc_rva_to_idx,
                    max_steps=sym_max_steps, early_loop_break=sym_early_loop, track_xmm_prov=True, covered_edges=covered_edges,
                )
            )
            if (not tr_cur.ok) and len(fault_traced_specs) < 24 and repr(cur_spec) not in fault_traced_sigs:
                fault_traced_sigs.add(repr(cur_spec))
                fault_traced_specs.append((cur_spec, c_cur, tr_cur))

            if tr_cur.stopped_reason == "step_limit":
                br_c_cnt: dict[int, int] = {}
                for ev_c in tr_cur.events:
                    if ev_c.br_idx >= 0:
                        br_c_cnt[ev_c.br_idx] = br_c_cnt.get(ev_c.br_idx, 0) + 1
                hot_sig = frozenset(b for b, c in br_c_cnt.items() if c >= 8)
                if hot_sig:
                    hot_key = (hot_sig, bool(cur_spec.get("v10_mk_allheap")))
                    n_prev = repaired_loop_sigs.get(hot_key, 0)
                    if n_prev >= 2:
                        return False, False, None
                    repaired_loop_sigs[hot_key] = n_prev + 1

            patched_call_eas_by_rip: dict[int, list[int]] = {}
            patched_vtbl_eas_by_rip: dict[int, list[int]] = {}
            patched_ptr_eas_by_rip: dict[int, list[tuple[int, bytes]]] = {}
            patched_fbs_eas_by_rip: dict[int, list[int]] = {}
            patched_cr_by_mk: dict[str, list[int]] = {}
            tried_cached_ptr_rips: set[int] = set()
            def _is_owm5a_val(v_chk: Any) -> bool:
                if not isinstance(v_chk, int):
                    return False
                return (v_chk & 0xFFFFFFFF) == 0x5A5A5A5A or ((v_chk >> 32) & 0xFFFFFFFF) == 0x5A5A5A5A

            def _is_null_guarded_reg_call(f_rip_chk: int) -> bool:
                f_ins_chk = _disasm_at(pe, f_rip_chk)
                if f_ins_chk is None or f_ins_chk.mnemonic != "call" or not f_ins_chk.operands or f_ins_chk.operands[0].type != X86_OP_REG:
                    return False
                crn = f_ins_chk.reg_name(f_ins_chk.operands[0].reg)
                ccanon = GPR_TABLE.get(crn, (crn,))[0]
                f_rva_chk = f_rip_chk - get_image_base()
                lo_chk = max(rva, f_rva_chk - 64)
                try:
                    win_ins = pe.disasm(lo_chk, (f_rva_chk + f_ins_chk.size) - lo_chk)
                except Exception:
                    return False
                saw_test = False
                for wi in win_ins:
                    if wi.address >= f_rip_chk:
                        break
                    if wi.mnemonic == "test" and len(wi.operands) == 2 and wi.operands[0].type == X86_OP_REG and wi.operands[1].type == X86_OP_REG:
                        r0w = wi.reg_name(wi.operands[0].reg)
                        r1w = wi.reg_name(wi.operands[1].reg)
                        if GPR_TABLE.get(r0w, (r0w,))[0] == ccanon and GPR_TABLE.get(r1w, (r1w,))[0] == ccanon:
                            saw_test = True
                        else:
                            saw_test = False
                    elif saw_test and wi.mnemonic in ("je", "jz") and wi.operands and wi.operands[0].type == X86_OP_IMM and int(wi.operands[0].imm) > f_rip_chk:
                        return True
                return False
            def _try_fbs_repair_fn() -> dict[str, Any] | None:
                if not (
                    _is_mem_fault_v22(tr_cur.stopped_reason)
                    and tr_cur.fault is not None
                    and getattr(tr_cur, "fault_base_slot_ea", None) is not None
                ):
                    return None
                slot_fb = int(tr_cur.fault_base_slot_ea)
                if not _is_writable_patch_ea_v22(slot_fb):
                    return None
                f_rip_fb = int(tr_cur.fault[0])
                buf_va_fb = _REPAIR_PTR_PAGE_BASE + ((_hop % 8) * 0x10000)
                cand_fb = _clone_case_spec_v19(cur_spec)
                tw_fb = list(cand_fb.get("v9_tw") or cand_fb.get("v8_tw") or [])
                val_hex_fb = struct.pack("<Q", buf_va_fb).hex()
                explicit_fb = {int(x_o[0]) & ~7 for x_o in tw_fb}
                tw_fb = _append_tw_override(tw_fb, slot_fb, val_hex_fb)
                hist_fb = patched_fbs_eas_by_rip.setdefault(f_rip_fb, [])
                if slot_fb not in hist_fb:
                    hist_fb.append(slot_fb)
                if len(hist_fb) >= 2:
                    stride_fb = hist_fb[-1] - hist_fb[-2]
                    if 8 <= abs(stride_fb) <= 0x4000:
                        blk_lo_fb = get_heap_base()
                        blk_hi_fb = get_heap_base() + HEAP_SIZE
                        for tw_v_fb, tw_d_fb in (c_cur.get("temp_writes") or ()):
                            if tw_v_fb <= slot_fb < tw_v_fb + len(tw_d_fb):
                                blk_lo_fb = int(tw_v_fb)
                                blk_hi_fb = int(tw_v_fb) + len(tw_d_fb)
                                break
                        else:
                            for _slo_fb, _shi_fb in _wr_sec_ranges:
                                if _slo_fb <= slot_fb < _shi_fb:
                                    blk_lo_fb, blk_hi_fb = _slo_fb, _shi_fb
                                    break
                        for k_fb in range(1, 65):
                            nx_fb = slot_fb + k_fb * stride_fb
                            if not (blk_lo_fb <= nx_fb <= blk_hi_fb - 8):
                                break
                            if (nx_fb & ~7) in explicit_fb:
                                continue
                            tw_fb = _append_tw_override(tw_fb, nx_fb, val_hex_fb)
                cand_fb["v9_tw"] = tw_fb
                cand_fb.pop("v8_tw", None)
                r_pages_fb = list(cand_fb.get("v15_repair_pages") or cand_fb.get("v14_repair_pages") or cand_fb.get("v13_repair_pages") or [])
                if buf_va_fb not in r_pages_fb and len(r_pages_fb) < 16:
                    r_pages_fb.append(buf_va_fb)
                _ins_fb_r = _disasm_at(pe, f_rip_fb)
                if _ins_fb_r is not None:
                    for _op_fb_r in _ins_fb_r.operands:
                        if _op_fb_r.type == X86_OP_MEM and _op_fb_r.mem.base != 0:
                            _disp_fb = int(_op_fb_r.mem.disp)
                            if 0 < _disp_fb < 0xF000:
                                _pg_disp_fb = (buf_va_fb + _disp_fb) & ~0xFFF
                                if _pg_disp_fb not in r_pages_fb and len(r_pages_fb) < 16:
                                    r_pages_fb.append(_pg_disp_fb)
                            break
                cand_fb["v15_repair_pages"] = r_pages_fb
                if repr(cand_fb) not in seen_sigs:
                    return cand_fb
                return None
            same_sl_streak = 0
            sl_hops_used = 0
            prev_sl_sig: frozenset[int] | None = None
            max_sl_hops = 3 if verified else 5
            eff_max_hops = int(max_hops) if int(max_hops) < 8 else max(16 if size > 4096 else 12, int(max_hops))
            _hop = -1
            while _hop + 1 < eff_max_hops:
                _hop += 1
                if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                    break
                if tr_cur.ok:
                    break
                rep_spec: dict[str, Any] | None = None
                if (
                    _is_mem_fault_v22(tr_cur.stopped_reason)
                    and tr_cur.fault is not None
                    and int(tr_cur.fault[0]) in ptr_fault_fixes
                    and int(tr_cur.fault[0]) not in tried_cached_ptr_rips
                ):
                    _frip_pf = int(tr_cur.fault[0])
                    tried_cached_ptr_rips.add(_frip_pf)
                    cand_cpf = _apply_ptr_fix_v22(cur_spec, ptr_fault_fixes[_frip_pf])
                    if repr(cand_cpf) not in seen_sigs:
                        rep_spec = cand_cpf
                if rep_spec is not None:
                    pass
                elif tr_cur.stopped_reason == "unmocked_call" and tr_cur.fault is not None:
                    if tr_cur.fault[2] is not None:
                        f_ins = _disasm_at(pe, int(tr_cur.fault[0]))
                        pref_slot: int | None = None
                        if f_ins is not None and f_ins.operands:
                            op_ic = f_ins.operands[0]
                            if op_ic.type == X86_OP_MEM and op_ic.mem.base != X86_REG_RIP and op_ic.mem.disp >= 0 and (op_ic.mem.disp % 8) == 0:
                                pref_slot = 64 + (int(op_ic.mem.disp) // 8)
                            else:
                                pref_slot = 248
                        ic_mocks_u = [
                            (
                                int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi),
                                get_mock_stub_base() + int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi) * MOCK_SLOT_STRIDE,
                            )
                            for mi, mk in enumerate(c_cur.get("mocks") or [])
                            if not getattr(mk, "patch_text", True)
                        ]
                        if pref_slot is not None:
                            ic_mocks_u.sort(key=lambda pair: (0 if pair[0] == pref_slot else 1, pair[0]))
                        stub_vas = [sv_p for _, sv_p in ic_mocks_u]
                        if stub_vas:
                            prefix_c = [(ev.cond_z3 if ev.taken else z3.Not(ev.cond_z3)) for ev in tr_cur.events if ev.cond_z3 is not None]
                            for sv in stub_vas[:6]:
                                if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                                    break
                                solves_used += 1
                                cand_sp = _solve_constraints_v22(
                                    prefix_c, [tr_cur.fault[2] == z3.BitVecVal(sv, 64)],
                                    tr_cur, cur_spec, c_cur, prefer_small=False, timeout_ms=solve_timeout_ms,
                                )
                                if cand_sp is not None:
                                    rep_spec = cand_sp
                                    break
                    if rep_spec is None:
                        tgt_rva_dm = int(tr_cur.fault[1]) - get_image_base()
                        if tgt_rva_dm > 0 and _can_patch_text_rva(pe, tgt_rva_dm):
                            dm_list = list(cur_spec.get("v15_dyn_mocks") or [])
                            if tgt_rva_dm not in dm_list and len(dm_list) < 64:
                                cand_sp = _clone_case_spec_v19(cur_spec)
                                cand_sp["v15_dyn_mocks"] = dm_list + [tgt_rva_dm]
                                rep_spec = cand_sp
                                if max_hops == 12 and size > 4096:
                                    eff_max_hops = max(eff_max_hops, 20)
                    if rep_spec is None:
                        f_rip_u = int(tr_cur.fault[0])
                        s_ea_u = tr_cur.unmocked_call_slot_ea
                        b_ea_u = tr_cur.unmocked_call_base_ea
                        ok_sea, blk_lo_s, blk_hi_s = _is_patchable_call_ea(s_ea_u)
                        ok_bea, blk_lo_b, blk_hi_b = _is_patchable_call_ea(b_ea_u)
                        ic_mocks_cu = [
                            (
                                int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi),
                                get_mock_stub_base() + int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi) * MOCK_SLOT_STRIDE,
                            )
                            for mi, mk in enumerate(c_cur.get("mocks") or [])
                            if not getattr(mk, "patch_text", True)
                        ]
                        pref_s_cu: int | None = None
                        f_ins_cu = _disasm_at(pe, f_rip_u)
                        if f_ins_cu is not None and f_ins_cu.operands:
                            op_cu = f_ins_cu.operands[0]
                            if op_cu.type == X86_OP_MEM and op_cu.mem.base != X86_REG_RIP and op_cu.mem.disp >= 0 and (op_cu.mem.disp % 8) == 0:
                                pref_s_cu = 64 + (int(op_cu.mem.disp) // 8)
                            else:
                                pref_s_cu = 248
                        if pref_s_cu is not None and ic_mocks_cu:
                            ic_mocks_cu.sort(key=lambda pair: (0 if pair[0] == pref_s_cu else 1, pair[0]))
                        if ok_sea and s_ea_u is not None and _is_null_guarded_reg_call(f_rip_u) and ((not ic_mocks_cu) or bool(cur_spec.get("v20_zero_cb"))):
                            cand_sp = _clone_case_spec_v19(cur_spec)
                            tw_u = list(cand_sp.get("v9_tw") or cand_sp.get("v8_tw") or [])
                            z_hex = "0000000000000000"
                            tw_u = _append_tw_override(tw_u, s_ea_u, z_hex)
                            hist_s = patched_call_eas_by_rip.setdefault(f_rip_u, [])
                            hist_s.append(s_ea_u)
                            if len(hist_s) >= 2:
                                stride_s = hist_s[-1] - hist_s[-2]
                                if 0 < abs(stride_s) <= 0x2000 and (stride_s % 8) == 0:
                                    for k_str in range(1, 49):
                                        nx_ea = s_ea_u + k_str * stride_s
                                        if not (blk_lo_s <= nx_ea <= blk_hi_s - 8):
                                            break
                                        tw_u = _append_tw_override(tw_u, nx_ea, z_hex)
                            cand_sp["v9_tw"] = tw_u
                            cand_sp.pop("v8_tw", None)
                            if repr(cand_sp) not in seen_sigs:
                                rep_spec = cand_sp
                                eff_max_hops = max(eff_max_hops, 32)
                        elif ic_mocks_cu and ok_sea and s_ea_u is not None:
                            stub_va_u = ic_mocks_cu[0][1]
                            cand_sp = _clone_case_spec_v19(cur_spec)
                            tw_u = list(cand_sp.get("v9_tw") or cand_sp.get("v8_tw") or [])
                            stub_hex = struct.pack("<Q", stub_va_u).hex()
                            tw_u = _append_tw_override(tw_u, s_ea_u, stub_hex)
                            hist_s = patched_call_eas_by_rip.setdefault(f_rip_u, [])
                            hist_s.append(s_ea_u)
                            if len(hist_s) >= 2:
                                stride_s = hist_s[-1] - hist_s[-2]
                                if 0 < abs(stride_s) <= 0x2000 and (stride_s % 8) == 0:
                                    for k_str in range(1, 49):
                                        nx_ea = s_ea_u + k_str * stride_s
                                        if not (blk_lo_s <= nx_ea <= blk_hi_s - 8):
                                            break
                                        tw_u = _append_tw_override(tw_u, nx_ea, stub_hex)
                            cand_sp["v9_tw"] = tw_u
                            cand_sp.pop("v8_tw", None)
                            if repr(cand_sp) not in seen_sigs:
                                rep_spec = cand_sp
                                eff_max_hops = max(eff_max_hops, 32)
                        elif ic_mocks_cu and ok_bea and b_ea_u is not None:
                            cand_sp = _clone_case_spec_v19(cur_spec)
                            tw_u = list(cand_sp.get("v9_tw") or cand_sp.get("v8_tw") or [])
                            vt_hex = struct.pack("<Q", _VTABLE_RICH_VA).hex()
                            tw_u = _append_tw_override(tw_u, b_ea_u, vt_hex)
                            hist_b = patched_vtbl_eas_by_rip.setdefault(f_rip_u, [])
                            hist_b.append(b_ea_u)
                            if len(hist_b) >= 2:
                                stride_b = hist_b[-1] - hist_b[-2]
                                if 0 < abs(stride_b) <= 0x2000 and (stride_b % 8) == 0:
                                    for k_str in range(1, 49):
                                        nx_ea = b_ea_u + k_str * stride_b
                                        if not (blk_lo_b <= nx_ea <= blk_hi_b - 8):
                                            break
                                        tw_u = _append_tw_override(tw_u, nx_ea, vt_hex)
                            cand_sp["v9_tw"] = tw_u
                            cand_sp.pop("v8_tw", None)
                            cand_sp["v13_vtable_rich"] = max(1, int(cand_sp.get("v13_vtable_rich") or 0))
                            if repr(cand_sp) not in seen_sigs:
                                rep_spec = cand_sp
                                eff_max_hops = max(eff_max_hops, 32)
                    if rep_spec is None and _is_owm5a_val(tr_cur.fault[1]) and (not cur_spec.get("v19_owm_ptr")) and c_cur.get("mocks"):
                        cand_ow = _clone_case_spec_v19(cur_spec)
                        cand_ow["v19_owm_ptr"] = 1
                        cand_ow["owm_mode"] = 1
                        if "v9_mk" in cand_ow and isinstance(cand_ow["v9_mk"], dict):
                            for _mk_d in cand_ow["v9_mk"].values():
                                if isinstance(_mk_d, dict):
                                    _mk_d.pop("ow", None)
                        if repr(cand_ow) not in seen_sigs:
                            rep_spec = cand_ow
                elif tr_cur.stopped_reason == "fault_call" and tr_cur.fault is not None and tr_cur.fault[2] is None and tr_cur.unmocked_call_base_ea is not None:
                    f_rip_fc = int(tr_cur.fault[0])
                    b_ea_fc = tr_cur.unmocked_call_base_ea
                    ok_bfc, blk_lo_fc, blk_hi_fc = _is_patchable_call_ea(b_ea_fc)
                    has_ic_fc = any(not getattr(mk, "patch_text", True) for mk in (c_cur.get("mocks") or []))
                    if ok_bfc and has_ic_fc:
                        cand_sp = _clone_case_spec_v19(cur_spec)
                        tw_fc = list(cand_sp.get("v9_tw") or cand_sp.get("v8_tw") or [])
                        vt_hex_fc = struct.pack("<Q", _VTABLE_RICH_VA).hex()
                        tw_fc = _append_tw_override(tw_fc, b_ea_fc, vt_hex_fc)
                        hist_fc = patched_vtbl_eas_by_rip.setdefault(f_rip_fc, [])
                        hist_fc.append(b_ea_fc)
                        if len(hist_fc) >= 2:
                            stride_fc = hist_fc[-1] - hist_fc[-2]
                            if 0 < abs(stride_fc) <= 0x2000 and (stride_fc % 8) == 0:
                                for k_str in range(1, 49):
                                    nx_ea = b_ea_fc + k_str * stride_fc
                                    if not (blk_lo_fc <= nx_ea <= blk_hi_fc - 8):
                                        break
                                    tw_fc = _append_tw_override(tw_fc, nx_ea, vt_hex_fc)
                        cand_sp["v9_tw"] = tw_fc
                        cand_sp.pop("v8_tw", None)
                        cand_sp["v13_vtable_rich"] = max(1, int(cand_sp.get("v13_vtable_rich") or 0))
                        if repr(cand_sp) not in seen_sigs:
                            rep_spec = cand_sp
                            eff_max_hops = max(eff_max_hops, 32)
                elif (tr_cur.stopped_reason not in ("div_zero", "fault_alloca")) and tr_cur.fault is not None and tr_cur.fault[2] is not None:
                    _frip, fva, s_fva = tr_cur.fault
                    prefix_c = [(ev.cond_z3 if ev.taken else z3.Not(ev.cond_z3)) for ev in tr_cur.events if ev.cond_z3 is not None]
                    is_stk_fault, stk_target = _stack_fault_zero_target(s_fva)
                    if is_stk_fault:
                        if stk_target is not None and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                            solves_used += 1
                            cand_sp = _solve_constraints_v22(
                                prefix_c, [s_fva == z3.BitVecVal(stk_target, 64)],
                                tr_cur, cur_spec, c_cur, prefer_small=True, timeout_ms=solve_timeout_ms,
                            )
                            if cand_sp is not None:
                                rep_spec = cand_sp
                    else:
                        fva_vars = _collect_var_names([s_fva])
                        if any(vn.startswith("ow|") for vn in fva_vars):
                            for om_try in (1, 3):
                                if (not cur_spec.get("v19_owm_ptr")) or int(cur_spec.get("owm_mode") or 0) != om_try:
                                    cand_owp = _clone_case_spec_v19(cur_spec)
                                    cand_owp["v19_owm_ptr"] = 1
                                    cand_owp["owm_mode"] = om_try
                                    if "v9_mk" in cand_owp:
                                        for _mk_d in cand_owp["v9_mk"].values():
                                            if isinstance(_mk_d, dict):
                                                _mk_d.pop("ow", None)
                                    if repr(cand_owp) not in seen_sigs:
                                        rep_spec = cand_owp
                                        break
                        if rep_spec is None and tr_cur.stopped_reason == "fault_call" and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                            stub_vas_fc = [
                                get_mock_stub_base() + int(mk.slot_idx if getattr(mk, "slot_idx", None) is not None else mi) * MOCK_SLOT_STRIDE
                                for mi, mk in enumerate(c_cur.get("mocks") or [])
                                if not getattr(mk, "patch_text", True)
                            ]
                            if stub_vas_fc:
                                vt_tgt = _VTABLE_RICH_VA + (fva & 0x3F8)
                                solves_used += 1
                                cand_sp = _solve_constraints_v22(
                                    prefix_c, [s_fva == z3.BitVecVal(vt_tgt, 64)],
                                    tr_cur, cur_spec, c_cur, prefer_small=False, timeout_ms=solve_timeout_ms,
                                )
                                if cand_sp is not None:
                                    cand_sp["v13_vtable_rich"] = max(1, int(cand_sp.get("v13_vtable_rich") or 0))
                                    rep_spec = cand_sp
                        is_huge_underflow = (fva >= get_heap_base() + 0x100000000) or (fva >= 0x800000000)
                        if rep_spec is None and is_huge_underflow and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                            solves_used += 1
                            cand_sp = _solve_constraints_v22(
                                prefix_c,
                                [
                                    z3.UGE(s_fva, z3.BitVecVal(get_heap_base() + 0x10000, 64)),
                                    z3.ULT(s_fva, z3.BitVecVal(get_heap_base() + 0x400000, 64)),
                                ],
                                tr_cur, cur_spec, c_cur, prefer_small=True, timeout_ms=solve_timeout_ms,
                            )
                            if cand_sp is not None:
                                rep_spec = cand_sp
                        base_r = _REPAIR_PTR_PAGE_BASE + ((_hop % 8) * 0x10000)
                        is_vec_f = _is_vec_fault_v22(tr_cur.stopped_reason)
                        t1 = base_r + (((fva & 0xFFF) & ~0x1F) if is_vec_f else ((fva & 0xFFF) if (fva & 0x3) == 0 else ((fva & 0xFFF) & ~0xF)))
                        t_hi = base_r + (fva & 0xFF0)
                        c_tbs = []
                        for tb_cand in (t1, t_hi, base_r):
                            if tb_cand not in c_tbs:
                                c_tbs.append(tb_cand)
                        for tb in (() if rep_spec is not None else c_tbs):
                            if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                                break
                            solves_used += 1
                            cand_sp = _solve_constraints_v22(
                                prefix_c, [s_fva == z3.BitVecVal(tb, 64)],
                                tr_cur, cur_spec, c_cur, prefer_small=False, timeout_ms=solve_timeout_ms,
                            )
                            if cand_sp is not None:
                                r_pages = list(cand_sp.get("v15_repair_pages") or cand_sp.get("v14_repair_pages") or cand_sp.get("v13_repair_pages") or [])
                                p_b = tb & ~0xFFF
                                if p_b not in r_pages and len(r_pages) < 16:
                                    r_pages.append(p_b)
                                    cand_sp["v15_repair_pages"] = r_pages
                                rep_spec = cand_sp
                                break
                        if rep_spec is None and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                            solves_used += 1
                            cand_sp = _solve_constraints_v22(
                                prefix_c,
                                [
                                    z3.UGE(s_fva, z3.BitVecVal(_REPAIR_PTR_PAGE_BASE, 64)),
                                    z3.ULT(s_fva, z3.BitVecVal(_REPAIR_PTR_PAGE_BASE + 0x1000, 64)),
                                ],
                                tr_cur, cur_spec, c_cur, prefer_small=True, timeout_ms=solve_timeout_ms,
                            )
                            if cand_sp is not None:
                                r_pages = list(cand_sp.get("v15_repair_pages") or cand_sp.get("v14_repair_pages") or cand_sp.get("v13_repair_pages") or [])
                                if _REPAIR_PTR_PAGE_BASE not in r_pages and len(r_pages) < 16:
                                    r_pages.append(_REPAIR_PTR_PAGE_BASE)
                                    cand_sp["v15_repair_pages"] = r_pages
                                rep_spec = cand_sp
                        if rep_spec is None and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                            z_tgt = _v19_nonstk_zero_target(s_fva, pe)
                            if z_tgt is not None:
                                for extra_c in (
                                    [s_fva == z3.BitVecVal(z_tgt, 64)],
                                    [z3.UGE(s_fva, z3.BitVecVal(z_tgt, 64)), z3.ULT(s_fva, z3.BitVecVal(z_tgt + 0x100, 64))],
                                ):
                                    if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                                        break
                                    solves_used += 1
                                    cand_sp = _solve_constraints_v22(
                                        prefix_c, extra_c, tr_cur, cur_spec, c_cur,
                                        prefer_small=True, timeout_ms=solve_timeout_ms,
                                    )
                                    if cand_sp is not None:
                                        rep_spec = cand_sp
                                        break
                    if rep_spec is not None and (not is_stk_fault) and _is_mem_fault_v22(tr_cur.stopped_reason):
                        tw_old_p = list(cur_spec.get("v9_tw") or cur_spec.get("v8_tw") or [])
                        tw_new_p = list(rep_spec.get("v9_tw") or rep_spec.get("v8_tw") or [])
                        if len(tw_new_p) > len(tw_old_p):
                            added_p = tw_new_p[len(tw_old_p):]
                            ea_base_p = int(added_p[0][0]) & ~7
                            if get_heap_base() <= ea_base_p < get_heap_base() + HEAP_SIZE and all(
                                ea_base_p <= int(a_p[0]) and int(a_p[0]) + (len(str(a_p[1])) // 2) <= ea_base_p + 8
                                for a_p in added_p
                            ):
                                blk_buf_p = None
                                blk_va_p = 0
                                for tw_v, tw_d in (c_cur.get("temp_writes") or ()):
                                    if tw_v <= ea_base_p and ea_base_p + 8 <= tw_v + len(tw_d):
                                        blk_va_p = int(tw_v)
                                        blk_buf_p = tw_d
                                if blk_buf_p is not None:
                                    slot_p = bytearray(blk_buf_p[ea_base_p - blk_va_p : ea_base_p - blk_va_p + 8])
                                    for a_p in added_p:
                                        off_a = int(a_p[0]) - ea_base_p
                                        bs_a = bytes.fromhex(str(a_p[1]))
                                        slot_p[off_a : off_a + len(bs_a)] = bs_a
                                    val_u64 = struct.unpack("<Q", bytes(slot_p))[0]
                                    if get_heap_base() <= val_u64 < get_heap_base() + HEAP_SIZE:
                                        val_bs_p = bytes(slot_p)
                                        hist_p = patched_ptr_eas_by_rip.setdefault(int(_frip), [])
                                        hist_p.append((ea_base_p, val_bs_p))
                                        if len(hist_p) >= 2:
                                            stride_p = hist_p[-1][0] - hist_p[-2][0]
                                            if 4 <= abs(stride_p) <= 0x4000 and (stride_p % 4) == 0:
                                                blk_lo_p = blk_va_p
                                                blk_hi_p = blk_va_p + len(blk_buf_p)
                                                explicit_p_vas = {int(x_o[0]) & ~7 for x_o in tw_old_p}
                                                tw_fill_p = list(tw_new_p)
                                                fill_hex_p = val_bs_p.hex()
                                                for k_p in range(1, 65):
                                                    nx_p = ea_base_p + k_p * stride_p
                                                    if not (blk_lo_p <= nx_p <= blk_hi_p - 8):
                                                        break
                                                    if nx_p in explicit_p_vas:
                                                        continue
                                                    tw_fill_p = _append_tw_override(tw_fill_p, nx_p, fill_hex_p)
                                                rep_spec["v9_tw"] = tw_fill_p
                                                rep_spec.pop("v8_tw", None)
                                                eff_max_hops = max(eff_max_hops, 24 if size >= 4096 else 16)
                        for vn_cr in fva_vars:
                            if vn_cr.startswith("cr|"):
                                parts_cr = vn_cr.split("|")
                                if len(parts_cr) == 3:
                                    mk_k_cr = parts_cr[1]
                                    try:
                                        ord_cr = int(parts_cr[2])
                                    except ValueError:
                                        continue
                                    mk_ov_cr = rep_spec.get("v9_mk")
                                    if isinstance(mk_ov_cr, dict) and isinstance(mk_ov_cr.get(mk_k_cr), dict):
                                        r_cr = mk_ov_cr[mk_k_cr].get("r")
                                        if isinstance(r_cr, list) and 0 <= ord_cr < len(r_cr):
                                            val_cr = int(r_cr[ord_cr])
                                            if get_heap_base() <= val_cr < get_heap_base() + HEAP_SIZE:
                                                hist_cr = patched_cr_by_mk.setdefault(mk_k_cr, [])
                                                hist_cr.append(ord_cr)
                                                if len(hist_cr) >= 2 or ord_cr >= len(r_cr) - 1:
                                                    for j_cr in range(ord_cr + 1, len(r_cr)):
                                                        if int(r_cr[j_cr]) < 0x10000:
                                                            r_cr[j_cr] = val_cr
                                                    if len(r_cr) <= ord_cr + 1:
                                                        r_cr[-1] = val_cr
                elif tr_cur.fault is not None and tr_cur.fault[2] is None:
                    if rep_spec is None and getattr(tr_cur, "last_zero_out_read", None) is not None and getattr(tr_cur, "last_zero_stk_read", None) is None:
                        mk_k_z, ord_z, ai_z, off_z = tr_cur.last_zero_out_read
                        cand_z = _clone_case_spec_v19(cur_spec)
                        mk_ov_z = {k_m: dict(v_m) for k_m, v_m in (cand_z.get("v9_mk") or cand_z.get("v8_mk") or {}).items()}
                        ent_z = dict(mk_ov_z.get(mk_k_z) or {})
                        ow_z_hex = list(ent_z.get("ow") or [])
                        ow_z_bytes = [bytes.fromhex(str(h_z)) if h_z else b"" for h_z in ow_z_hex]
                        if ord_z >= len(ow_z_bytes):
                            base_ow_z = tr_cur.ow_base_bytes.get((mk_k_z, ord_z), b"")
                            while len(ow_z_bytes) <= ord_z:
                                ow_z_bytes.append(base_ow_z if len(ow_z_bytes) == ord_z else (ow_z_bytes[-1] if ow_z_bytes else b""))
                        cur_buf_z = bytearray(ow_z_bytes[ord_z])
                        if len(cur_buf_z) < off_z + 8:
                            cur_buf_z.extend(b"\x00" * (off_z + 8 - len(cur_buf_z)))
                        struct.pack_into("<Q", cur_buf_z, off_z, _REPAIR_PTR_PAGE_BASE)
                        ow_z_bytes[ord_z] = bytes(cur_buf_z)
                        ent_z["ow"] = [b_i.hex() for b_i in ow_z_bytes]
                        ent_z["owm"] = int(ent_z.get("owm") or 0) | (1 << ai_z)
                        mk_ov_z[mk_k_z] = ent_z
                        cand_z["v9_mk"] = mk_ov_z
                        cand_z.pop("v8_mk", None)
                        r_pages_z = list(cand_z.get("v15_repair_pages") or cand_z.get("v14_repair_pages") or cand_z.get("v13_repair_pages") or [])
                        if _REPAIR_PTR_PAGE_BASE not in r_pages_z and len(r_pages_z) < 16:
                            r_pages_z.append(_REPAIR_PTR_PAGE_BASE)
                            cand_z["v15_repair_pages"] = r_pages_z
                        if repr(cand_z) not in seen_sigs:
                            rep_spec = cand_z
                    if getattr(tr_cur, "last_zero_stk_read", None) is not None:
                        mk_k_z, ord_z, off_z = tr_cur.last_zero_stk_read
                        cand_z = _clone_case_spec_v19(cur_spec)
                        mk_ov_z = {k_m: dict(v_m) for k_m, v_m in (cand_z.get("v9_mk") or cand_z.get("v8_mk") or {}).items()}
                        ent_z = dict(mk_ov_z.get(mk_k_z) or {})
                        ow_z_hex = list(ent_z.get("ow") or [])
                        ow_z_bytes = [bytes.fromhex(str(h_z)) if h_z else b"" for h_z in ow_z_hex]
                        if ord_z >= len(ow_z_bytes):
                            base_ow_z = tr_cur.ow_base_bytes.get((mk_k_z, ord_z), b"")
                            while len(ow_z_bytes) <= ord_z:
                                ow_z_bytes.append(base_ow_z if len(ow_z_bytes) == ord_z else (ow_z_bytes[-1] if ow_z_bytes else b""))
                        cur_buf_z = bytearray(ow_z_bytes[ord_z])
                        if len(cur_buf_z) < off_z + 8:
                            cur_buf_z.extend(b"\x00" * (off_z + 8 - len(cur_buf_z)))
                        struct.pack_into("<Q", cur_buf_z, off_z, _REPAIR_PTR_PAGE_BASE)
                        ow_z_bytes[ord_z] = bytes(cur_buf_z)
                        ent_z["ow"] = [b_i.hex() for b_i in ow_z_bytes]
                        mk_ov_z[mk_k_z] = ent_z
                        cand_z["v9_mk"] = mk_ov_z
                        cand_z.pop("v8_mk", None)
                        r_pages_z = list(cand_z.get("v15_repair_pages") or cand_z.get("v14_repair_pages") or cand_z.get("v13_repair_pages") or [])
                        if _REPAIR_PTR_PAGE_BASE not in r_pages_z and len(r_pages_z) < 16:
                            r_pages_z.append(_REPAIR_PTR_PAGE_BASE)
                            cand_z["v15_repair_pages"] = r_pages_z
                        if repr(cand_z) not in seen_sigs:
                            rep_spec = cand_z
                    if rep_spec is None and _is_mem_fault_v22(tr_cur.stopped_reason) and _is_owm5a_val(tr_cur.fault[1]) and (not cur_spec.get("v19_owm_ptr")) and c_cur.get("mocks"):
                        cand_ow = _clone_case_spec_v19(cur_spec)
                        cand_ow["v19_owm_ptr"] = 1
                        cand_ow["owm_mode"] = 1
                        if "v9_mk" in cand_ow and isinstance(cand_ow["v9_mk"], dict):
                            for _mk_d in cand_ow["v9_mk"].values():
                                if isinstance(_mk_d, dict):
                                    _mk_d.pop("ow", None)
                        if repr(cand_ow) not in seen_sigs:
                            rep_spec = cand_ow
                    if rep_spec is None:
                        rep_spec = _try_fbs_repair_fn()
                    if rep_spec is None:
                        sym_eis = [ei_f for ei_f, ev_f in enumerate(tr_cur.events) if ev_f.cond_z3 is not None][-4:]
                        for ei_t in reversed(sym_eis):
                            if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                                break
                            ev_t = tr_cur.events[ei_t]
                            assert ev_t.cond_z3 is not None
                            pref = [(ep.cond_z3 if ep.taken else z3.Not(ep.cond_z3)) for ep in tr_cur.events[:ei_t] if ep.cond_z3 is not None]
                            flip_c = z3.Not(ev_t.cond_z3) if ev_t.taken else ev_t.cond_z3
                            solves_used += 1
                            cand_sp = _solve_constraints_v22(
                                pref, [flip_c], tr_cur, cur_spec, c_cur,
                                prefer_small=True, timeout_ms=solve_timeout_ms, max_step=ev_t.step_i,
                            )
                            if cand_sp is not None and repr(cand_sp) not in seen_sigs:
                                rep_spec = cand_sp
                                break
                elif tr_cur.stopped_reason == "fault_alloca" and tr_cur.fault is not None and tr_cur.fault[2] is not None:
                    s_sz = tr_cur.fault[2]
                    prefix_c = [(ev.cond_z3 if ev.taken else z3.Not(ev.cond_z3)) for ev in tr_cur.events if ev.cond_z3 is not None]
                    solves_used += 1
                    cand_sp = _solve_constraints_v22(
                        prefix_c,
                        [
                            z3.ULE(s_sz, z3.BitVecVal(8192, s_sz.size())),
                            z3.UGE(s_sz, z3.BitVecVal(16, s_sz.size())),
                        ],
                        tr_cur, cur_spec, c_cur, prefer_small=True, timeout_ms=solve_timeout_ms,
                        max_step=max(0, tr_cur.steps - 1),
                    )
                    if cand_sp is not None:
                        rep_spec = cand_sp
                elif tr_cur.stopped_reason == "div_zero":
                    f_rip_dz = int(tr_cur.fault[0]) if tr_cur.fault else 0
                    if f_rip_dz in div_zero_fixes:
                        cand_cached_dz = _apply_dz_fix_v22(cur_spec, div_zero_fixes[f_rip_dz])
                        if repr(cand_cached_dz) not in seen_sigs:
                            rep_spec = cand_cached_dz
                    if rep_spec is None:
                        div_sym = tr_cur.fault[2] if (tr_cur.fault is not None and tr_cur.fault[2] is not None) else None
                        if div_sym is None and tr_cur.pinned:
                            st_p, eq_c = tr_cur.pinned[-1]
                            if st_p == tr_cur.steps and eq_c.decl().kind() == z3.Z3_OP_EQ and eq_c.num_args() == 2:
                                a0, a1 = eq_c.arg(0), eq_c.arg(1)
                                if z3.is_bv_value(a1) and a1.as_long() == 0:
                                    div_sym = a0
                                elif z3.is_bv_value(a0) and a0.as_long() == 0:
                                    div_sym = a1
                        if div_sym is not None:
                            prefix_c = [(ev.cond_z3 if ev.taken else z3.Not(ev.cond_z3)) for ev in tr_cur.events if ev.cond_z3 is not None]
                            max_st_div = max(0, tr_cur.steps - 1)
                            for dv_try in (z3.BitVecVal(1, div_sym.size()), z3.BitVecVal(3, div_sym.size())):
                                if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                                    break
                                solves_used += 1
                                cand_sp = _solve_constraints_v22(
                                    prefix_c, [div_sym == dv_try],
                                    tr_cur, cur_spec, c_cur, prefer_small=True, timeout_ms=solve_timeout_ms, max_step=max_st_div,
                                )
                                if cand_sp is not None:
                                    _record_dz_fix_v22(f_rip_dz, cur_spec, cand_sp)
                                    rep_spec = cand_sp
                                    break
                            if rep_spec is None and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                                solves_used += 1
                                cand_sp = _solve_constraints_v22(
                                    prefix_c, [div_sym != z3.BitVecVal(0, div_sym.size())],
                                    tr_cur, cur_spec, c_cur, prefer_small=True, timeout_ms=solve_timeout_ms, max_step=max_st_div,
                                )
                                if cand_sp is not None:
                                    _record_dz_fix_v22(f_rip_dz, cur_spec, cand_sp)
                                    rep_spec = cand_sp
                elif tr_cur.stopped_reason == "step_limit":
                    if getattr(tr_cur, "mock_call_counts", None):
                        hot_mks = sorted(((cnt_m, mk_m) for mk_m, cnt_m in tr_cur.mock_call_counts.items() if cnt_m >= 16), reverse=True)
                        for _cnt_m, hot_mk_k in hot_mks[:2]:
                            for r_brk in ([1, 1, 0], [0], [0, 0, 1], [1]):
                                _bk_t = (hot_mk_k, tuple(r_brk))
                                if _bk_t in tried_hot_mk_breaks:
                                    continue
                                cand_hm_brk = _clone_case_spec_v19(cur_spec)
                                mk_ov_b = {k_m: dict(v_m) for k_m, v_m in (cand_hm_brk.get("v9_mk") or cand_hm_brk.get("v8_mk") or {}).items()}
                                ent_b = dict(mk_ov_b.get(hot_mk_k) or {})
                                ent_b["r"] = list(r_brk)
                                mk_ov_b[hot_mk_k] = ent_b
                                cand_hm_brk["v9_mk"] = mk_ov_b
                                cand_hm_brk.pop("v8_mk", None)
                                if repr(cand_hm_brk) not in seen_sigs:
                                    tried_hot_mk_breaks.add(_bk_t)
                                    rep_spec = cand_hm_brk
                                    break
                            if rep_spec is not None:
                                break
                    if rep_spec is None and getattr(tr_cur, "swiss_ctrl_probes", None):
                        for _r_sc, _ea_sc, _h2_sc, _mm_sc, _em_sc in tr_cur.swiss_ctrl_probes[:2]:
                            if not _is_writable_patch_ea_v22(_ea_sc):
                                continue
                            _pats_sc = (
                                (bytes([0x80] * 16), bytes([0x01] * 16))
                                if _h2_sc < 0
                                else (bytes([_h2_sc, _h2_sc] + [0x80] * 14), bytes([0x80] * 16))
                            )
                            for _pat_sc in _pats_sc:
                                _cand_sc = _clone_case_spec_v19(cur_spec)
                                _tw_sc = list(_cand_sc.get("v9_tw") or _cand_sc.get("v8_tw") or [])
                                _cand_sc["v9_tw"] = _append_tw_override(_tw_sc, _ea_sc, _pat_sc.hex())
                                _cand_sc.pop("v8_tw", None)
                                if repr(_cand_sc) not in seen_sigs:
                                    rep_spec = _cand_sc
                                    break
                            if rep_spec is not None:
                                break
                    w_hlp_sl = _extract_v19_wait_loop_mocks(pe, rec) if rep_spec is None else []
                    if w_hlp_sl:
                        is_rw_sl = any(x[3] for x in w_hlp_sl)
                        for wm_try in ((1, 2, 3, 4) if is_rw_sl else (1, 2)):
                            if int(cur_spec.get("v16_wait_owm") or 0) != wm_try:
                                cand_wm = _clone_case_spec_v19(cur_spec)
                                cand_wm["v16_wait_owm"] = wm_try
                                if is_rw_sl:
                                    cand_wm.setdefault("v16_rw_mode", {1: 2, 2: 3, 3: 4, 4: 1}.get(wm_try, 2))
                                if repr(cand_wm) not in seen_sigs:
                                    rep_spec = cand_wm
                                    break
                    if rep_spec is None and _has_hash_probe_loop(pe, rec) and not cur_spec.get("v16_hash_mask"):
                        cand_hm = _clone_case_spec_v19(cur_spec)
                        cand_hm["v16_hash_mask"] = 1
                        if repr(cand_hm) not in seen_sigs:
                            rep_spec = cand_hm
                    if rep_spec is None and _has_msvc_tree_isnil_v19(pe, rec) and int(cur_spec.get("v20_tree") or 0) not in (1, 2):
                        for tm_try in (1, 2):
                            cand_tm = _clone_case_spec_v19(cur_spec)
                            cand_tm["v20_tree"] = tm_try
                            if repr(cand_tm) not in seen_sigs:
                                rep_spec = cand_tm
                                break
                    if rep_spec is None and _extract_v19_embedded_hash_descs(pe, rec) and int(cur_spec.get("v19_empty80") or 0) not in (1, 2):
                        for e80_m in (2, 1):
                            cand_e80 = _clone_case_spec_v19(cur_spec)
                            cand_e80["v19_empty80"] = e80_m
                            if repr(cand_e80) not in seen_sigs:
                                rep_spec = cand_e80
                                break
                    if rep_spec is None and (_pe_has_swisstable_v22(pe, rec) or _has_hash_probe_loop(pe, rec)):
                        if int(cur_spec.get("v13_sw") or 0) <= 0:
                            cand_sw80 = _clone_case_spec_v19(cur_spec)
                            cand_sw80["v13_sw"] = 1
                            if repr(cand_sw80) not in seen_sigs:
                                rep_spec = cand_sw80
                        elif int(cur_spec.get("v19_empty80") or 0) <= 0:
                            cand_e80b = _clone_case_spec_v19(cur_spec)
                            cand_e80b["v19_empty80"] = 2
                            if repr(cand_e80b) not in seen_sigs:
                                rep_spec = cand_e80b
                    br_evs: dict[int, list[int]] = {}
                    for ei_r, ev_r in enumerate(tr_cur.events):
                        if ev_r.br_idx >= 0 and ev_r.cond_z3 is not None:
                            br_evs.setdefault(ev_r.br_idx, []).append(ei_r)
                    all_loop_brs_r = {b for grp in loop_groups for b in grp}
                    rep_brs = [b for b, lst in br_evs.items() if len(lst) >= 2] or list(br_evs)
                    rep_brs.sort(key=lambda b: (b in all_loop_brs_r, len(br_evs[b])), reverse=True)
                    top_brs = rep_brs[:6]
                    for pass_idx in (() if rep_spec is not None else (1, 0)):
                        for rb in top_brs:
                            lst = br_evs[rb]
                            if pass_idx >= len(lst):
                                continue
                            ei_t = lst[pass_idx]
                            if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                                break
                            ev_t = tr_cur.events[ei_t]
                            assert ev_t.cond_z3 is not None
                            pref = [(ep.cond_z3 if ep.taken else z3.Not(ep.cond_z3)) for ep in tr_cur.events[:ei_t] if ep.cond_z3 is not None]
                            flip_c = z3.Not(ev_t.cond_z3) if ev_t.taken else ev_t.cond_z3
                            solves_used += 1
                            cand_sp = _solve_constraints_v22(
                                pref, [flip_c], tr_cur, cur_spec, c_cur,
                                prefer_small=True, timeout_ms=solve_timeout_ms, max_step=ev_t.step_i,
                            )
                            if cand_sp is not None and repr(cand_sp) not in seen_sigs:
                                rep_spec = cand_sp
                                break
                        if rep_spec is not None or solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                            break

                if tr_cur.stopped_reason == "step_limit" and rep_spec is None and getattr(tr_cur, "xmm_br_provs", None):
                    f32_xf_sl, f64_xf_sl = _extract_v19_rdata_floats(pe, rva, size)
                    alt_vals_sl = [0.5, 0.25] + (
                        [f32_xf_sl[0] + 0.5, f32_xf_sl[0] - 0.5, -abs(f32_xf_sl[0]) - 2.0] if f32_xf_sl else []
                    ) + [0.0, 1.0, -1.0, 1e-4, 1e4, -1e4, 2.0]
                    br_cnt_sl: dict[int, int] = {}
                    for _ev_sl in tr_cur.events:
                        if _ev_sl.br_idx >= 0:
                            br_cnt_sl[_ev_sl.br_idx] = br_cnt_sl.get(_ev_sl.br_idx, 0) + 1
                    hot_brs_sl = {b for b, cnt in br_cnt_sl.items() if cnt >= 4}
                    sel_provs = [
                        p for _sx, b_sx, _tx, plist_x in tr_cur.xmm_br_provs
                        if (not hot_brs_sl or b_sx in hot_brs_sl)
                        for p in plist_x
                    ] or [p for _sx, _bx, _tx, plist_x in tr_cur.xmm_br_provs[-4:] for p in plist_x]
                    uniq_sl_slots: list[tuple[Any, ...]] = []
                    seen_sl_k: set[Any] = set()
                    for s_x in sel_provs:
                        k_sx = s_x[0] if isinstance(s_x[0], int) else s_x
                        if k_sx not in seen_sl_k:
                            seen_sl_k.add(k_sx)
                            uniq_sl_slots.append(s_x)
                            if len(uniq_sl_slots) >= 8:
                                break
                    for sl_round, fv_sl in enumerate(alt_vals_sl):
                        if not uniq_sl_slots:
                            break
                        cand_sl = _clone_case_spec_v19(cur_spec)
                        tw_sl = list(cand_sl.get("v9_tw") or cand_sl.get("v8_tw") or [])
                        xo_sl = dict(cand_sl.get("v9_xo") or cand_sl.get("v8_xo") or {})
                        mk_sl = dict(cand_sl.get("v9_mk") or cand_sl.get("v8_mk") or {})
                        chg_xo = chg_mk = False
                        for si_u, slot_u in enumerate(uniq_sl_slots):
                            fv_u = fv_sl if ((sl_round & 1) == 0) else alt_vals_sl[(sl_round + si_u) % len(alt_vals_sl)]
                            if slot_u[0] == "xarg":
                                _, xi_u, ub_s = slot_u
                                if ub_s >= 16:
                                    bs_p = struct.pack("<4f", fv_u, fv_u, fv_u, fv_u)
                                elif ub_s >= 8:
                                    bs_p = struct.pack("<d", f64_xf_sl[0] + 1.0 if (f64_xf_sl and sl_round == 0) else fv_u)
                                else:
                                    bs_p = struct.pack("<f", fv_u)
                                xo_sl[str(xi_u)] = bs_p.ljust(16, bytes(1))[:16].hex()
                                chg_xo = True
                            elif slot_u[0] == "sarg":
                                _, ai_u, ub_s = slot_u
                                ao_sl = dict(cand_sl.get("v9_ao") or cand_sl.get("v8_ao") or {})
                                ao_sl[str(ai_u)] = int(
                                    struct.unpack("<Q", struct.pack("<d", fv_u))[0] if ub_s >= 8 else struct.unpack("<I", struct.pack("<f", fv_u))[0]
                                )
                                cand_sl["v9_ao"] = ao_sl
                                cand_sl.pop("v8_ao", None)
                            elif slot_u[0] == "mxmm":
                                _, mkk_u, ord_u = slot_u
                                bs_p = struct.pack("<4f", fv_u, fv_u, -fv_u, 1.0)
                                mk_ent = dict(mk_sl.get(mkk_u) or {})
                                xl = list(mk_ent.get("x") or [])
                                while len(xl) <= ord_u:
                                    xl.append(xl[-1] if xl else ("00" * 16))
                                xl[ord_u] = bs_p.hex()
                                mk_ent["x"] = xl
                                mk_sl[mkk_u] = mk_ent
                                chg_mk = True
                            else:
                                va_s, ub_s = int(slot_u[0]), int(slot_u[1])
                                if ub_s == 1:
                                    bs_p = bytes([(0, 1, 16, 64, 128, 200, 255)[(sl_round + si_u) % 7]])
                                elif ub_s >= 16:
                                    bs_p = struct.pack("<4f", fv_u, fv_u, fv_u, fv_u)
                                elif ub_s >= 8:
                                    bs_p = struct.pack("<d", fv_u)
                                else:
                                    bs_p = struct.pack("<f", fv_u)
                                tw_sl = _append_tw_override(tw_sl, va_s, bs_p.hex())
                        if chg_xo:
                            cand_sl["v9_xo"] = xo_sl
                            cand_sl.pop("v8_xo", None)
                        if chg_mk:
                            cand_sl["v9_mk"] = mk_sl
                            cand_sl.pop("v8_mk", None)
                        cand_sl["v9_tw"] = tw_sl
                        cand_sl.pop("v8_tw", None)
                        if repr(cand_sl) not in seen_sigs:
                            rep_spec = cand_sl
                            break

                if rep_spec is None:
                    rep_spec = _try_fbs_repair_fn()

                if rep_spec is None or repr(rep_spec) in seen_sigs:
                    break
                c_next = materialize_v22_case(rec, pe, rep_spec)
                tr_fast = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_next, jcc_rva_to_idx,
                    max_steps=min(15000, sym_max_steps * 2), enable_sym=False,
                )
                if (
                    _is_mem_fault_v22(tr_cur.stopped_reason)
                    and tr_cur.fault is not None
                    and (tr_fast.ok or tr_fast.fault is None or int(tr_fast.fault[0]) != int(tr_cur.fault[0]))
                ):
                    _record_ptr_fix_v22(int(tr_cur.fault[0]), cur_spec, rep_spec)
                if tr_fast.ok or tr_fast.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                    ok_r, gained_r, h_err = _consider_spec(rep_spec, require_gain=False, c_pre=c_next)
                    if h_err is not None:
                        return False, False, h_err
                    if ok_r:
                        seen_edge_sigs.add(frozenset(verified[-1][1]))
                        _enqueue_trace(verified[-1][0], verified[-1][3], tr=None)
                        return True, gained_r, None
                    break
                seen_sigs.add(repr(rep_spec))
                if tr_fast.stopped_reason == "step_limit":
                    sl_hops_used += 1
                    br_c_n: dict[int, int] = {}
                    for ev_c in tr_fast.events:
                        if ev_c.br_idx >= 0:
                            br_c_n[ev_c.br_idx] = br_c_n.get(ev_c.br_idx, 0) + 1
                    sl_sig_n = frozenset(b for b, c in br_c_n.items() if c >= 8)
                    if sl_sig_n and sl_sig_n == prev_sl_sig:
                        same_sl_streak += 1
                    else:
                        same_sl_streak = 1 if sl_sig_n else 0
                        prev_sl_sig = sl_sig_n
                    if tr_fast.events and len(fault_traced_specs) < 24 and repr(rep_spec) not in fault_traced_sigs:
                        fault_traced_sigs.add(repr(rep_spec))
                        fault_traced_specs.append((rep_spec, c_next, tr_fast))
                    if (
                        (sl_sig_n and repaired_loop_sigs.get((sl_sig_n, bool(rep_spec.get("v10_mk_allheap"))), 0) >= 2 and same_sl_streak >= 2)
                        or same_sl_streak >= (2 if verified else 3)
                        or sl_hops_used >= max_sl_hops
                    ):
                        break
                else:
                    same_sl_streak = 0
                if _hop + 1 >= eff_max_hops or solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                    cur_spec, c_cur, tr_cur = rep_spec, c_next, tr_fast
                    break
                tr_next = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_next, jcc_rva_to_idx, max_steps=sym_max_steps, early_loop_break=sym_early_loop, track_xmm_prov=True, covered_edges=covered_edges,
                )
                cur_spec, c_cur, tr_cur = rep_spec, c_next, tr_next
            if (
                (cur_spec is not bad_spec)
                and (not tr_cur.ok)
                and tr_cur.events
                and len(fault_traced_specs) < 24
                and repr(cur_spec) not in fault_traced_sigs
            ):
                fault_traced_sigs.add(repr(cur_spec))
                fault_traced_specs.append((cur_spec, c_cur, tr_cur))
            return False, False, None

        def _entry_missing() -> set[int]:
            return {
                e
                for b in range(min(4, n_br))
                for e in (b * 2, b * 2 + 1)
                if e not in trap_set and e not in covered_edges
            }

        eff_s1_cap = min(32, max(max_stage1_probes, 30))
        starters = _starter_genomes_v22(rec, max_cap=eff_s1_cap, pe=pe)
        failed_starters: list[tuple[dict[str, Any], dict[str, Any]]] = []
        probed_steplim = 0
        saw_steplim_zero_sym = False
        alu_owm_checked_rips: dict[int, bool] = {}
        for sp0 in starters:
            if (time.monotonic() - t0) >= wall_cap_s:
                break
            sp_run = sp0
            c_s0 = materialize_v22_case(rec, pe, sp_run)
            tr_s0 = trace_pe_concolic_v22(pe, rva, size, rec, c_s0, jcc_rva_to_idx, max_steps=15000, enable_sym=False)

            if tr_s0.stopped_reason == "div_zero":
                f_rip_s0 = int(tr_s0.fault[0]) if tr_s0.fault else 0
                if f_rip_s0 in div_zero_fixes:
                    sp_dz = _apply_dz_fix_v22(sp_run, div_zero_fixes[f_rip_s0])
                    if repr(sp_dz) not in seen_sigs:
                        seen_sigs.add(repr(sp_run))
                        sp_run = sp_dz
                        c_s0 = materialize_v22_case(rec, pe, sp_run)
                        tr_s0 = trace_pe_concolic_v22(pe, rva, size, rec, c_s0, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                elif solves_used < max_solves:
                    tr_dz_sym = trace_pe_concolic_v22(
                        pe, rva, size, rec, c_s0, jcc_rva_to_idx,
                        max_steps=sym_max_steps, enable_sym=True, early_loop_break=sym_early_loop,
                    )
                    if tr_dz_sym.stopped_reason == "div_zero":
                        ok_r_dz, _, h_err_dz = _try_repair_spec(sp_run, max_hops=4, c_init=c_s0, tr_init=tr_dz_sym)
                        if h_err_dz is not None:
                            return [], set(), h_err_dz
                        if ok_r_dz:
                            continue

            if _is_mem_fault_v22(tr_s0.stopped_reason) and (not sp_run.get("v19_owm_ptr")) and c_s0.get("mocks"):
                f_rip_al = int(tr_s0.fault[0]) if tr_s0.fault else 0
                if f_rip_al in alu_owm_checked_rips:
                    should_probe_owm = alu_owm_checked_rips[f_rip_al]
                else:
                    is_ow_fault = False
                    if f_rip_al > 0:
                        tr_al_sym = trace_pe_concolic_v22(
                            pe, rva, size, rec, c_s0, jcc_rva_to_idx,
                            max_steps=min(sym_max_steps, 2000), enable_sym=True, early_loop_break=16,
                        )
                        if tr_al_sym.fault is not None and tr_al_sym.fault[2] is not None:
                            is_ow_fault = any(vn.startswith("ow|") for vn in _collect_var_names([tr_al_sym.fault[2]]))
                        alu_owm_checked_rips[f_rip_al] = is_ow_fault
                    should_probe_owm = is_ow_fault
                if should_probe_owm:
                    seen_sigs.add(repr(sp_run))
                    any_owm_ok = False
                    for om_try in (1, 3):
                        cand_ow = _clone_case_spec_v19(sp_run)
                        cand_ow["v19_owm_ptr"] = 1
                        cand_ow["owm_mode"] = om_try
                        if "v9_mk" in cand_ow:
                            for _mk_d in cand_ow["v9_mk"].values():
                                if isinstance(_mk_d, dict):
                                    _mk_d.pop("ow", None)
                        if repr(cand_ow) in seen_sigs:
                            continue
                        c_ow = materialize_v22_case(rec, pe, cand_ow)
                        tr_ow = trace_pe_concolic_v22(pe, rva, size, rec, c_ow, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                        if tr_ow.ok or tr_ow.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                            ok_ow, _, h_err_ow = _consider_spec(cand_ow, require_gain=False, c_pre=c_ow)
                            if h_err_ow is not None:
                                return [], set(), h_err_ow
                            if ok_ow:
                                any_owm_ok = True
                                break
                        else:
                            failed_starters.append((cand_ow, c_ow))
                    if any_owm_ok:
                        continue

            allow_probe = tr_s0.ok or tr_s0.stopped_reason.startswith(("unmodeled:", "bad_decode"))
            is_steplim_probe = False
            if (not allow_probe) and tr_s0.stopped_reason == "step_limit":
                if probed_steplim < 2:
                    allow_probe = True
                    is_steplim_probe = True
                    probed_steplim += 1
                saw_steplim_zero_sym = True
            if allow_probe:
                ok_s0, _, h_err = _consider_spec(
                    sp_run,
                    require_gain=False,
                    c_pre=c_s0,
                    probe_t_ms=((8 if c_s0.get("mocks") else 12) if is_steplim_probe else None),
                )
                if h_err is not None:
                    return [], set(), h_err
                if not ok_s0:
                    failed_starters.append((sp_run, c_s0))
            else:
                seen_sigs.add(repr(sp_run))
                failed_starters.append((sp_run, c_s0))

        if saw_steplim_zero_sym and len(deref_eff) >= 2 and (time.monotonic() - t0) < wall_cap_s:
            base_nd_tmpl = starters[0] if starters else {"cl": 2, "sc": 2, "md": [1, 0, 1, 0], "dv": 1}
            for ai_nd in sorted(deref_eff)[:4]:
                if (time.monotonic() - t0) >= wall_cap_s:
                    break
                sp_nd = _clone_case_spec_v19(base_nd_tmpl)
                sp_nd["nd"] = [ai_nd]
                ao_nd_m = dict(sp_nd.get("ao") or {})
                ao_nd_m[str(ai_nd)] = 2
                sp_nd["ao"] = ao_nd_m
                if repr(sp_nd) not in seen_sigs:
                    c_nd = materialize_v22_case(rec, pe, sp_nd)
                    tr_nd = trace_pe_concolic_v22(pe, rva, size, rec, c_nd, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                    if tr_nd.ok or tr_nd.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                        ok_nd, _, h_err = _consider_spec(sp_nd, require_gain=False, c_pre=c_nd)
                        if h_err is not None:
                            return [], set(), h_err
                        if ok_nd:
                            _enqueue_trace(sp_nd, c_nd)
                        else:
                            failed_starters.append((sp_nd, c_nd))
                    else:
                        failed_starters.append((sp_nd, c_nd))

        for bad_sp, bad_ci in failed_starters[:12]:
            if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                break
            done_c, missing_lp_c, _, _, _, _ = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
            if not verified or missing_lp_c or not done_c:
                _, _, h_err = _try_repair_spec(bad_sp, max_hops=12, c_init=bad_ci, tr_init=None)
                if h_err is not None:
                    return [], set(), h_err

        seen_init_sigs: set[tuple[frozenset[int], bool]] = set()
        for sp, es, _obs, c_it in sorted(verified, key=lambda x: (int(int(x[0].get("v11_fp_profile") or 0) >= 4), len(x[1])), reverse=True):
            if len(traced_specs) >= 16 or (time.monotonic() - t0) >= wall_cap_s:
                break
            esig = frozenset(es)
            is_clean_fp = int(sp.get("v11_fp_profile") or 0) >= 4
            init_key = (esig, is_clean_fp)
            if init_key not in seen_init_sigs or not traced_specs:
                seen_init_sigs.add(init_key)
                seen_edge_sigs.add(esig)
                _enqueue_trace(sp, c_it)
        if len(traced_specs) < 6:
            fb_sl_cnt = 0
            for sp0 in starters:
                if len(traced_specs) >= 6 or (time.monotonic() - t0) >= wall_cap_s:
                    break
                if repr(sp0) in traced_sigs:
                    continue
                c_fb = materialize_v22_case(rec, pe, sp0)
                tr_fb = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_fb, jcc_rva_to_idx, max_steps=sym_max_steps, early_loop_break=sym_early_loop,
                )
                if tr_fb.events or tr_fb.switches:
                    _enqueue_trace(sp0, c_fb, tr=tr_fb, allow_fault_pool=True)
                if tr_fb.stopped_reason == "step_limit":
                    fb_sl_cnt += 1
                    if fb_sl_cnt >= (1 if verified else 2):
                        break

        attempted_targets: set[tuple[int, int, int]] = set()
        attempted_switches: set[tuple[int, int, int]] = set()
        polish_solves = 0
        rescued_untraced = False
        fault_pool_rescues = 0
        stall_batches = 0
        float_flip_rounds = 0
        float_scanned_sigs: set[str] = set()
        fuzz_rounds = 0
        fuzz_scanned_sigs: set[str] = set()
        unsat_hits: dict[int, int] = {}
        cfg_g = rec.get("v20_cfg_graph") or rec.get("v19_cfg_graph") or rec.get("v19_cfg_graph") or {}

        def _run_v19_float_flip_round(
            *,
            max_probes_f: int = 24,
            max_ms: float = 300.0,
            allow_repair: bool = True,
            enqueue_new: bool = True,
        ) -> tuple[bool, str | None]:
            unlocked_any = False
            flip_deadline = min(time.monotonic() + (max_ms / 1000.0), t0 + wall_cap_s)
            f32_xf, f64_xf = _extract_v19_rdata_floats(pe, rva, size)
            probe_cnt = 0
            cands_src = sorted(
                verified,
                key=lambda x: (repr(x[0]) not in float_scanned_sigs, len(x[1])),
                reverse=True,
            )[:3]
            has_inf_thresh = _has_rdata_inf_const_v19(pe, rva, size)
            has_f16c = _has_f16c_v19(pe, rva, size)

            def _pack_f16_clamped(v: float) -> bytes:
                if math.isnan(v):
                    return b"\x00\x7e"
                if math.isinf(v):
                    return b"\x00\xfc" if v < 0.0 else b"\x00\x7c"
                vc = max(-65504.0, min(65504.0, float(v)))
                try:
                    return struct.pack("<e", vc)
                except OverflowError:
                    return b"\x00\xfc" if vc < 0.0 else b"\x00\x7c"

            alt_f32 = (
                [f32_xf[0] + 0.5, f32_xf[0] - 0.5, f32_xf[0] * 2.0, f32_xf[0] * 0.5, -abs(f32_xf[0]) - 2.0]
                if f32_xf
                else []
            ) + [-1000.0, -10.0, -1.0, 0.0, 1e-4, 0.25, 0.5, 1.0, 2.0, 10.0, 100.0, 1e6, float("nan")]
            if has_inf_thresh:
                alt_f32.append(float("inf"))
                max_probes_f = max(max_probes_f, 28)
            fp_dir_xf, fp_ic_xf = _extract_v19_fp_ret_callees(pe, rec) if rec.get("has_fp") else (frozenset(), False)
            if cands_src and (fp_dir_xf or fp_ic_xf) and (time.monotonic() < flip_deadline) and probe_cnt < max_probes_f:
                sp_xm, _, _, c_xm = cands_src[0]
                mks_xm = c_xm.get("mocks") or []
                fp_mks_xm = [
                    (mi, _mock_key(mi, mk), mk)
                    for mi, mk in enumerate(mks_xm)
                    if ((int(mk.target_va) - get_image_base()) in fp_dir_xf if getattr(mk, "patch_text", True) else fp_ic_xf)
                ]
                if fp_mks_xm:
                    for fv_try in (-10.0, 0.0, 0.5, 1.0, 10.0):
                        if time.monotonic() >= flip_deadline or probe_cnt >= max_probes_f:
                            break
                        probe_cnt += 1
                        cand_xm = _clone_case_spec_v19(sp_xm)
                        mk_ov_xm = {k: dict(v) for k, v in (cand_xm.get("v9_mk") or cand_xm.get("v8_mk") or {}).items()}
                        bs_xm = struct.pack("<4f", fv_try, fv_try, fv_try, fv_try).hex()
                        for _mi_x, mk_k_x, _mk_x in fp_mks_xm[:4]:
                            ent_x = dict(mk_ov_xm.get(mk_k_x) or {})
                            ent_x["x"] = [bs_xm] * 4
                            mk_ov_xm[mk_k_x] = ent_x
                        cand_xm["v9_mk"] = mk_ov_xm
                        cand_xm.pop("v8_mk", None)
                        if repr(cand_xm) in seen_sigs:
                            continue
                        c_xm2 = materialize_v22_case(rec, pe, cand_xm)
                        tr_xm2 = trace_pe_concolic_v22(pe, rva, size, rec, c_xm2, jcc_rva_to_idx, max_steps=2000, enable_sym=False, early_loop_break=16)
                        if tr_xm2.ok or tr_xm2.stopped_reason == "step_limit":
                            ok_xm, g_xm, h_err_xm = _consider_spec(cand_xm, require_gain=True, c_pre=c_xm2, enqueue_unseen_path=enqueue_new)
                            if h_err_xm is not None:
                                return False, h_err_xm
                            if ok_xm and g_xm:
                                unlocked_any = True
                                if enqueue_new:
                                    seen_edge_sigs.add(frozenset(verified[-1][1]))
                                    _enqueue_trace(verified[-1][0], verified[-1][3])
            for sp_x, _es_x, _obs_x, c_x in cands_src:
                if time.monotonic() >= flip_deadline or probe_cnt >= max_probes_f:
                    break
                float_scanned_sigs.add(repr(sp_x))
                def _apply_float_slot(
                    cand_sp: dict[str, Any],
                    tw_add: list[Any],
                    xo_add: dict[str, Any],
                    mk_add: dict[str, Any],
                    slot_u: tuple[Any, ...],
                    fv: float,
                    p_round: int,
                    si_u: int,
                ) -> tuple[list[Any], bool, bool]:
                    chg_xo = False
                    chg_mk = False
                    if slot_u[0] == "xarg":
                        _, xi_u, ub_s = slot_u
                        if ub_s == 2 or (has_f16c and (p_round % 3) == 2):
                            f16_1 = _pack_f16_clamped(fv)
                            f16_n = _pack_f16_clamped(-fv)
                            bs_p = (f16_1 * 8) if (p_round & 1) == 0 else (f16_1 + f16_n + f16_1 + _pack_f16_clamped(1.0)) * 2
                        elif ub_s >= 16:
                            bs_p = struct.pack("<4f", fv, fv, fv, fv) if (p_round & 1) == 0 else struct.pack("<4f", fv, -fv, 0.0, 1.0)
                        elif ub_s >= 8:
                            fv64 = (f64_xf[0] + 1.0) if (f64_xf and p_round == 0 and math.isfinite(fv)) else fv
                            bs_p = struct.pack("<d", fv64)
                        else:
                            bs_p = struct.pack("<f", fv)
                        xo_add[str(xi_u)] = bs_p.ljust(16, b"\x00")[:16].hex()
                        chg_xo = True
                    elif slot_u[0] == "sarg":
                        _, ai_u, ub_s = slot_u
                        args_ov = dict(cand_sp.get("v9_ao") or cand_sp.get("v8_ao") or {})
                        if ub_s >= 8:
                            fv64 = (f64_xf[0] + 1.0) if (f64_xf and p_round == 0) else fv
                            val_s = struct.unpack("<Q", struct.pack("<d", fv64))[0]
                        else:
                            val_s = struct.unpack("<I", struct.pack("<f", fv))[0]
                        args_ov[str(ai_u)] = int(val_s)
                        cand_sp["v9_ao"] = args_ov
                        cand_sp.pop("v8_ao", None)
                    elif slot_u[0] == "mxmm":
                        _, mkk_u, ord_u = slot_u
                        fv_c5 = (-10.0, 0.0, 0.5, 1.0, 10.0)[p_round % 5] if p_round >= 5 else fv
                        if has_f16c and (p_round % 3) == 2:
                            bs_p = _pack_f16_clamped(fv_c5) * 8
                        elif (p_round % 5) == 4:
                            fv64 = (f64_xf[0] + 1.0) if f64_xf else fv_c5
                            bs_p = struct.pack("<d", fv64)
                        else:
                            bs_p = struct.pack("<4f", fv_c5, fv_c5, -fv_c5, 1.0)
                        mk_ent = dict(mk_add.get(mkk_u) or {})
                        xl = list(mk_ent.get("x") or [])
                        while len(xl) <= ord_u:
                            xl.append(xl[-1] if xl else ("00" * 16))
                        xl[ord_u] = bs_p.ljust(16, b"\x00")[:16].hex()
                        mk_ent["x"] = xl
                        mk_add[mkk_u] = mk_ent
                        chg_mk = True
                    else:
                        va_s, ub_s = int(slot_u[0]), int(slot_u[1])
                        if ub_s == 1:
                            bs_p = bytes([(0, 1, 16, 64, 128, 200, 255)[(p_round + si_u) % 7]])
                        elif ub_s == 2 or (has_f16c and (p_round % 3) == 2 and ub_s in (4, 8, 16)):
                            f16_1 = _pack_f16_clamped(fv)
                            if ub_s == 2:
                                bs_p = f16_1
                            elif ub_s == 4:
                                bs_p = f16_1 * 2
                            elif ub_s == 8:
                                bs_p = f16_1 * 4
                            else:
                                f16_n = _pack_f16_clamped(-fv)
                                bs_p = (f16_1 * 8) if (p_round & 1) == 0 else (f16_1 + f16_n + _pack_f16_clamped(0.0) + _pack_f16_clamped(1.0)) * 2
                        elif ub_s >= 16:
                            bs_p = struct.pack("<4f", fv, fv, fv, fv) if (p_round & 1) == 0 else struct.pack("<4f", fv, -fv, 0.0, 1.0)
                        elif ub_s >= 8:
                            fv64 = (f64_xf[0] + 1.0) if (f64_xf and p_round == 0 and math.isfinite(fv)) else fv
                            bs_p = struct.pack("<d", fv64)
                        else:
                            bs_p = struct.pack("<f", fv)
                        tw_add = _append_tw_override(tw_add, int(va_s), bs_p.hex())
                    return tw_add, chg_xo, chg_mk

                def _probe_float_cand(cand_sp: dict[str, Any]) -> tuple[bool, str | None]:
                    nonlocal unlocked_any
                    if repr(cand_sp) in seen_sigs:
                        return False, None
                    c_xp = materialize_v22_case(rec, pe, cand_sp)
                    tr_chk_x = trace_pe_concolic_v22(
                        pe, rva, size, rec, c_xp, jcc_rva_to_idx,
                        max_steps=sym_max_steps, enable_sym=False, early_loop_break=sym_early_loop,
                    )
                    if tr_chk_x.ok or tr_chk_x.stopped_reason == "step_limit":
                        prev_tr_n = len(traced_specs)
                        ok_x, gained_x, h_err_x = _consider_spec(
                            cand_sp, require_gain=True, c_pre=c_xp, enqueue_unseen_path=enqueue_new,
                        )
                        if h_err_x is not None:
                            return False, h_err_x
                        if len(traced_specs) > prev_tr_n:
                            unlocked_any = True
                        if ok_x and gained_x:
                            unlocked_any = True
                            if enqueue_new:
                                seen_edge_sigs.add(frozenset(verified[-1][1]))
                                _enqueue_trace(verified[-1][0], verified[-1][3])
                            done_chk, _, _, _, _, _ = _compute_v9_cov_target(
                                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                            )
                            if done_chk:
                                return True, None
                    elif allow_repair and not tr_chk_x.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                        ok_r, gained_r, h_err_r = _try_repair_spec(cand_sp, max_hops=6, c_init=c_xp)
                        if h_err_r is not None:
                            return False, h_err_r
                        if (
                            (not ok_r)
                            and _is_mem_fault_v22(tr_chk_x.stopped_reason)
                            and tr_chk_x.fault is not None
                            and int(tr_chk_x.fault[1]) < 0x1000
                            and not cand_sp.get("v10_mk_allheap")
                        ):
                            cand_sp_ah = _clone_case_spec_v19(cand_sp)
                            cand_sp_ah["v10_mk_allheap"] = 1
                            if repr(cand_sp_ah) not in seen_sigs:
                                ok_r, gained_r, h_err_r = _try_repair_spec(cand_sp_ah, max_hops=6)
                                if h_err_r is not None:
                                    return False, h_err_r
                        if ok_r:
                            unlocked_any = True
                            if enqueue_new:
                                seen_edge_sigs.add(frozenset(verified[-1][1]))
                                _enqueue_trace(verified[-1][0], verified[-1][3])
                            if gained_r:
                                done_chk, _, _, _, _, _ = _compute_v9_cov_target(
                                    covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                                )
                                if done_chk:
                                    return True, None
                    return False, None

                tr_xp = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_x, jcc_rva_to_idx,
                    max_steps=sym_max_steps, enable_sym=False, early_loop_break=sym_early_loop, track_xmm_prov=True,
                )
                if not tr_xp.xmm_br_provs:
                    continue
                miss_slots: list[tuple[Any, ...]] = []
                first_per_br: list[tuple[Any, ...]] = []
                seen_inf_br: set[tuple[int, bool]] = set()
                for _st_x, b_x, t_x, prov_list in tr_xp.xmm_br_provs:
                    want_edge = b_x * 2 + (0 if t_x else 1)
                    if want_edge not in trap_set and want_edge not in covered_edges:
                        miss_slots.extend(prov_list)
                        if prov_list and (b_x, t_x) not in seen_inf_br:
                            seen_inf_br.add((b_x, t_x))
                            first_per_br.append(prov_list[0])
                uniq_slots: list[tuple[Any, ...]] = []
                seen_sva: set[Any] = set()
                for slot_s in miss_slots:
                    k_s = slot_s[0] if isinstance(slot_s[0], int) else slot_s
                    if k_s not in seen_sva:
                        seen_sva.add(k_s)
                        uniq_slots.append(slot_s)
                        if len(uniq_slots) >= 10:
                            break
                inf_slots: list[tuple[Any, ...]] = []
                seen_inf_k: set[Any] = set()
                for slot_s in first_per_br + uniq_slots:
                    k_s = slot_s[0] if isinstance(slot_s[0], int) else slot_s
                    if k_s not in seen_inf_k:
                        seen_inf_k.add(k_s)
                        inf_slots.append(slot_s)
                        if len(inf_slots) >= 16:
                            break
                if not uniq_slots:
                    continue
                n_rounds_fl = min(20 if has_inf_thresh else 16, len(alt_f32))
                for p_round in range(n_rounds_fl):
                    if time.monotonic() >= flip_deadline or probe_cnt >= max_probes_f:
                        break
                    probe_cnt += 1
                    cand_sp = _clone_case_spec_v19(sp_x)
                    tw_add = list(cand_sp.get("v9_tw") or cand_sp.get("v8_tw") or [])
                    xo_add = dict(cand_sp.get("v9_xo") or cand_sp.get("v8_xo") or {})
                    mk_add = dict(cand_sp.get("v9_mk") or cand_sp.get("v8_mk") or {})
                    changed_xo = False
                    changed_mk = False
                    base_fv = alt_f32[p_round]
                    is_nonfin_r = not math.isfinite(base_fv)
                    for si_u, slot_u in enumerate(uniq_slots):
                        fv = base_fv if is_nonfin_r else alt_f32[(p_round + si_u) % len(alt_f32)]
                        tw_add, cxo, cmk = _apply_float_slot(cand_sp, tw_add, xo_add, mk_add, slot_u, fv, p_round, si_u)
                        changed_xo = changed_xo or cxo
                        changed_mk = changed_mk or cmk
                    if changed_xo:
                        cand_sp["v9_xo"] = xo_add
                        cand_sp.pop("v8_xo", None)
                    if changed_mk:
                        cand_sp["v9_mk"] = mk_add
                        cand_sp.pop("v8_mk", None)
                    cand_sp["v9_tw"] = tw_add
                    cand_sp.pop("v8_tw", None)
                    done_fl, err_fl = _probe_float_cand(cand_sp)
                    if err_fl is not None:
                        return False, err_fl
                    if done_fl:
                        return True, None
                coord_slots = inf_slots[:6]
                coord_vals = (
                    ([f32_xf[0] + 0.5, f32_xf[0] - 0.5] if f32_xf else [])
                    + [-100.0, -10.0, -1.0, 0.0, 0.5, 1.0, 10.0, 100.0]
                )
                coord_cap = max_probes_f + 24
                for si_c, slot_c in enumerate(coord_slots):
                    if time.monotonic() >= flip_deadline or probe_cnt >= coord_cap:
                        break
                    for cv_i, fv_c in enumerate(coord_vals):
                        if time.monotonic() >= flip_deadline or probe_cnt >= coord_cap:
                            break
                        cand_c = _clone_case_spec_v19(sp_x)
                        tw_c = list(cand_c.get("v9_tw") or cand_c.get("v8_tw") or [])
                        xo_c = dict(cand_c.get("v9_xo") or cand_c.get("v8_xo") or {})
                        mk_c = dict(cand_c.get("v9_mk") or cand_c.get("v8_mk") or {})
                        tw_c, cxo, cmk = _apply_float_slot(cand_c, tw_c, xo_c, mk_c, slot_c, float(fv_c), cv_i, si_c)
                        if cxo:
                            cand_c["v9_xo"] = xo_c
                            cand_c.pop("v8_xo", None)
                        if cmk:
                            cand_c["v9_mk"] = mk_c
                            cand_c.pop("v8_mk", None)
                        cand_c["v9_tw"] = tw_c
                        cand_c.pop("v8_tw", None)
                        if repr(cand_c) in seen_sigs:
                            continue
                        probe_cnt += 1
                        done_fl, err_fl = _probe_float_cand(cand_c)
                        if err_fl is not None:
                            return False, err_fl
                        if done_fl:
                            return True, None
                if has_inf_thresh and inf_slots and time.monotonic() < flip_deadline:
                    inf_probes = 0
                    for slot_inf in inf_slots[:16]:
                        if time.monotonic() >= flip_deadline or inf_probes >= 16:
                            break
                        inf_probes += 1
                        cand_inf = _clone_case_spec_v19(sp_x)
                        if slot_inf[0] == "xarg":
                            _, xi_inf, ub_inf = slot_inf
                            bs_inf = struct.pack("<d", float("inf")) if ub_inf == 8 else struct.pack("<4f", float("inf"), 0.0, 0.0, 0.0)
                            xo_inf = dict(cand_inf.get("v9_xo") or cand_inf.get("v8_xo") or {})
                            xo_inf[str(xi_inf)] = bs_inf.ljust(16, b"\x00")[:16].hex()
                            cand_inf["v9_xo"] = xo_inf
                            cand_inf.pop("v8_xo", None)
                        elif slot_inf[0] == "sarg":
                            _, ai_inf, ub_inf = slot_inf
                            ao_inf = dict(cand_inf.get("v9_ao") or cand_inf.get("v8_ao") or {})
                            ao_inf[str(ai_inf)] = 0x7FF0000000000000 if ub_inf >= 8 else 0x7F800000
                            cand_inf["v9_ao"] = ao_inf
                            cand_inf.pop("v8_ao", None)
                        elif slot_inf[0] == "mxmm":
                            _, mkk_inf, ord_inf = slot_inf
                            mk_inf_ov = dict(cand_inf.get("v9_mk") or cand_inf.get("v8_mk") or {})
                            mk_ent_i = dict(mk_inf_ov.get(mkk_inf) or {})
                            xl_i = list(mk_ent_i.get("x") or [])
                            while len(xl_i) <= ord_inf:
                                xl_i.append(xl_i[-1] if xl_i else ("00" * 16))
                            xl_i[ord_inf] = struct.pack("<4f", float("inf"), 0.0, 0.0, 0.0).hex()
                            mk_ent_i["x"] = xl_i
                            mk_inf_ov[mkk_inf] = mk_ent_i
                            cand_inf["v9_mk"] = mk_inf_ov
                            cand_inf.pop("v8_mk", None)
                        else:
                            va_inf, ub_inf = int(slot_inf[0]), int(slot_inf[1])
                            if ub_inf >= 16:
                                bs_inf = struct.pack("<4f", float("inf"), 0.0, 0.0, 0.0)
                            elif ub_inf >= 8:
                                bs_inf = struct.pack("<d", float("inf"))
                            else:
                                bs_inf = struct.pack("<f", float("inf"))
                            tw_inf = list(cand_inf.get("v9_tw") or cand_inf.get("v8_tw") or [])
                            cand_inf["v9_tw"] = _append_tw_override(tw_inf, va_inf, bs_inf.hex())
                            cand_inf.pop("v8_tw", None)
                        if repr(cand_inf) in seen_sigs:
                            continue
                        c_inf = materialize_v22_case(rec, pe, cand_inf)
                        tr_inf = trace_pe_concolic_v22(
                            pe, rva, size, rec, c_inf, jcc_rva_to_idx,
                            max_steps=sym_max_steps, enable_sym=False, early_loop_break=sym_early_loop,
                        )
                        if tr_inf.ok or tr_inf.stopped_reason == "step_limit":
                            prev_tr_i = len(traced_specs)
                            ok_inf, g_inf, h_err_inf = _consider_spec(
                                cand_inf, require_gain=True, c_pre=c_inf, enqueue_unseen_path=enqueue_new,
                            )
                            if h_err_inf is not None:
                                return False, h_err_inf
                            if len(traced_specs) > prev_tr_i:
                                unlocked_any = True
                            if ok_inf and g_inf:
                                unlocked_any = True
                                if enqueue_new:
                                    seen_edge_sigs.add(frozenset(verified[-1][1]))
                                    _enqueue_trace(verified[-1][0], verified[-1][3])
                                done_inf, _, _, _, _, _ = _compute_v9_cov_target(
                                    covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                                )
                                if done_inf:
                                    return True, None
            return unlocked_any, None

        def _run_v22_cov_guided_fuzz(
            *,
            max_probes_fz: int = 240,
            max_ms: float = 2400.0,
            enqueue_new: bool = True,
            wall_grace_s: float = 0.0,
        ) -> tuple[bool, str | None]:
            unlocked_fz = False
            fuzz_deadline = min(time.monotonic() + (max_ms / 1000.0), t0 + wall_cap_s + wall_grace_s)
            rng_fz = random.Random(rva ^ (fuzz_rounds * 0x9E3779B9))
            probes_fz = 0
            if not verified:
                return False, None

            # Frontier-guided diverse seed selection (up to 6 verified cases)
            front_brs_fz: set[int] = set()
            for bi_fz in range(n_br):
                e0_f, e1_f = bi_fz * 2, bi_fz * 2 + 1
                in0_f, in1_f = (e0_f in covered_edges), (e1_f in covered_edges)
                if in0_f != in1_f:
                    miss_e = e1_f if in0_f else e0_f
                    if miss_e not in trap_set:
                        front_brs_fz.add(e0_f if in0_f else e1_f)
            cov_arms_fz = {s_f for s_f in non_trap_arm_slots if s_f in covered_edges}
            selected_fz: list[tuple[dict[str, Any], set[int], tuple[bool, bool, Any], dict[str, Any]]] = []
            selected_idxs_fz: set[int] = set()
            covered_front_by_sel: set[int] = set()
            covered_arms_by_sel: set[int] = set()
            while len(selected_fz) < min(16, len(verified)):
                best_idx_f = -1
                best_score_f = (-1, -1, -1, -1)
                for vi_f, (sp_v, es_v, _obs_v, _ci_v) in enumerate(verified):
                    if vi_f in selected_idxs_fz:
                        continue
                    unseen_front = len((es_v & front_brs_fz) - covered_front_by_sel)
                    unseen_arms = len((es_v & cov_arms_fz) - covered_arms_by_sel)
                    not_scanned = 1 if (repr(sp_v) not in fuzz_scanned_sigs) else 0
                    score_v = (1 if (unseen_front + unseen_arms) > 0 else 0, unseen_front + unseen_arms, not_scanned, len(es_v))
                    if score_v > best_score_f:
                        best_score_f = score_v
                        best_idx_f = vi_f
                if best_idx_f < 0:
                    break
                selected_idxs_fz.add(best_idx_f)
                tup_sel = verified[best_idx_f]
                selected_fz.append(tup_sel)
                covered_front_by_sel |= (tup_sel[1] & front_brs_fz)
                covered_arms_by_sel |= (tup_sel[1] & cov_arms_fz)

            pks_fz = list(rec.get("param_kinds") or [])
            deref_fz = _effective_deref_args_v22(rec)
            f32_fz, f64_fz = _extract_v19_rdata_floats(pe, rva, size)
            int_cands_fz: list[int] = [0, 1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 255, 0xFFFF, 0xFFFFFFFF]
            for _ai_c, imm_c in (rec.get("cmp_arg_imms") or ())[:16]:
                if int(imm_c) not in int_cands_fz:
                    int_cands_fz.append(int(imm_c))
            for _a_c, _o_c, _w_c, imm_c in (rec.get("cmp_mem_imms") or ())[:16]:
                if int(imm_c) not in int_cands_fz:
                    int_cands_fz.append(int(imm_c))
            for imm_c in (rec.get("cmp_other_imms") or ())[:16]:
                if int(imm_c) not in int_cands_fz:
                    int_cands_fz.append(int(imm_c))
            rdata_flts_fz: list[float] = []
            for fv_r in list(f32_fz[:6]) + list(f64_fz[:4]):
                if math.isfinite(fv_r):
                    for fv_v in (fv_r, -fv_r, fv_r + 1.0, fv_r - 1.0, fv_r * 0.5):
                        if fv_v not in rdata_flts_fz:
                            rdata_flts_fz.append(fv_v)
            base_flts_fz = [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 10.0, -10.0, 1e-4, float("nan"), float("inf"), -float("inf")]
            flt_cands_fz: list[float] = rdata_flts_fz[:10] + [x for x in base_flts_fz if x not in rdata_flts_fz[:10]]

            def _is_ptr_val_fz(v_chk: int) -> bool:
                if get_heap_base() <= v_chk < get_heap_base() + HEAP_SIZE:
                    return True
                if get_image_base() <= v_chk < get_image_base() + 0x10000000:
                    return True
                if get_guest_stack_base() <= v_chk < get_guest_stack_base() + get_guest_stack_size():
                    return True
                return False

            def _try_fz(cand_sp_f: dict[str, Any]) -> tuple[bool, bool, str | None]:
                nonlocal probes_fz, unlocked_fz
                sig_f = repr(cand_sp_f)
                if sig_f in seen_sigs or sig_f in fuzz_scanned_sigs:
                    return False, False, None
                fuzz_scanned_sigs.add(sig_f)
                probes_fz += 1
                c_f = materialize_v22_case(rec, pe, cand_sp_f)
                ok_c_f, edges_f, obs_f = _probe_cov(c_f, t_ms=25)
                if not ok_c_f:
                    return False, False, None
                new_e_f = edges_f - covered_edges
                need_void_f = (rk == "void") and (not any(o[0] or o[1] for _, _, o, _ in verified)) and (obs_f[0] or obs_f[1])
                need_ret_f = (rk != "void") and (obs_f[2] not in {o[2] for _, _, o, _ in verified})
                if not (new_e_f or need_void_f or need_ret_f):
                    seen_sigs.add(sig_f)
                    return True, False, None
                ok_s_f, g_s_f, h_err_s_f = _consider_spec(
                    cand_sp_f, require_gain=True, c_pre=c_f, enqueue_unseen_path=enqueue_new, probe_t_ms=35,
                )
                if h_err_s_f is not None:
                    return False, False, h_err_s_f
                if ok_s_f and g_s_f:
                    unlocked_fz = True
                    if enqueue_new and verified:
                        es_top = frozenset(verified[-1][1])
                        if es_top not in seen_edge_sigs and len(traced_specs) < max_traces:
                            seen_edge_sigs.add(es_top)
                            _enqueue_trace(verified[-1][0], verified[-1][3])
                    done_fz, _, _, _, _, _ = _compute_v9_cov_target(
                        covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                    )
                    if done_fz:
                        return True, True, None
                return True, False, None

            corpus_mutations: list[tuple[str, Any]] = []
            seed_traces_fz: list[tuple[dict[str, Any], dict[str, Any], ConcolicTraceV22Result]] = []
            for sp_f, _es_f, _obs_f, c_f in selected_fz:
                if time.monotonic() >= fuzz_deadline:
                    break
                fuzz_scanned_sigs.add(repr(sp_f))
                tr_slot = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_f, jcc_rva_to_idx,
                    max_steps=10000, enable_sym=False, early_loop_break=sym_early_loop, track_read_slots=True,
                )
                seed_traces_fz.append((sp_f, c_f, tr_slot))
            if not seed_traces_fz:
                return False, None

            def _fuzz_can_continue(phase_used: int, phase_cap: int) -> bool:
                return (
                    phase_used < phase_cap
                    and probes_fz < max_probes_fz
                    and time.monotonic() < fuzz_deadline
                )

            n_sel_fz = max(1, len(seed_traces_fz))

            # Phase 1: Non-pointer integer arg mutations (budget: 35, fair-share pass + remainder pass)
            p1_used = 0
            p1_cap = 35
            per_seed_p1 = max(4, p1_cap // n_sel_fz)
            for pass_lim_p1 in (per_seed_p1, p1_cap):
                for sp_f, c_f, _tr_slot in seed_traces_fz:
                    if not _fuzz_can_continue(p1_used, p1_cap):
                        break
                    seed_p1 = 0
                    nonptr_args = [
                        ai_f for ai_f in range(max(len(c_f.get("args") or ()), len(pks_fz)))
                        if ai_f not in deref_fz and (ai_f >= len(pks_fz) or pks_fz[ai_f] not in ("f32", "f64", "f128"))
                    ]
                    for ai_f in nonptr_args[:6]:
                        for iv_f in int_cands_fz[:10]:
                            if not _fuzz_can_continue(p1_used, p1_cap) or seed_p1 >= pass_lim_p1:
                                break
                            cand_p = _clone_case_spec_v19(sp_f)
                            ao_p = dict(cand_p.get("v9_ao") or cand_p.get("v8_ao") or {})
                            ao_p[str(ai_f)] = int(iv_f) & 0xFFFFFFFFFFFFFFFF
                            cand_p["v9_ao"] = ao_p
                            cand_p.pop("v8_ao", None)
                            corpus_mutations.append(("ao", (str(ai_f), int(iv_f) & 0xFFFFFFFFFFFFFFFF)))
                            b_cnt = probes_fz
                            _ok_t, done_t, err_t = _try_fz(cand_p)
                            d_p = (probes_fz - b_cnt)
                            p1_used += d_p
                            seed_p1 += d_p
                            if err_t is not None:
                                return False, err_t
                            if done_t:
                                return True, None

            # Phase 2: Dedicated sub-budgets for XMM args (32), Stack FP args (20), Multi-slot sweeps (32), Single-slot FP (56)
            p2a_used, p2a_cap = 0, 32
            p2b_used, p2b_cap = 0, 20
            p2c_used, p2c_cap = 0, 32
            p2d_used, p2d_cap = 0, 56
            per_a = max(4, p2a_cap // n_sel_fz)
            per_b = max(4, p2b_cap // n_sel_fz)
            per_c = max(4, p2c_cap // n_sel_fz)
            per_d = max(6, p2d_cap // n_sel_fz)
            xmm_arg_idxs = [xi_f for xi_f in range(min(4, len(pks_fz))) if pks_fz[xi_f] in ("f32", "f64", "f128")]
            if not xmm_arg_idxs and (not pks_fz) and rec.get("has_fp"):
                xmm_arg_idxs = [0, 1]
            xo_arg_cands = rdata_flts_fz[:4] + [x for x in (0.0, 1.0, -1.0, 2.0, 0.5, float("nan"), float("inf")) if x not in rdata_flts_fz[:4]]

            # 2a: XMM register args
            for pass_a in (per_a, p2a_cap):
                for sp_f, _c_f, _tr_slot in seed_traces_fz:
                    if not _fuzz_can_continue(p2a_used, p2a_cap):
                        break
                    seed_a = 0
                    for xi_f in xmm_arg_idxs[:4]:
                        is64_x = (xi_f < len(pks_fz) and pks_fz[xi_f] == "f64")
                        for fv_i, fv_f in enumerate(xo_arg_cands):
                            if not _fuzz_can_continue(p2a_used, p2a_cap) or seed_a >= pass_a:
                                break
                            if is64_x:
                                vec_modes = [struct.pack("<d", fv_f)]
                            else:
                                vec_modes = [
                                    struct.pack("<4f", fv_f, fv_f, fv_f, fv_f),
                                    struct.pack("<4f", -fv_f, -fv_f, -fv_f, -fv_f),
                                ]
                                if fv_i == 1:
                                    vec_modes.append(struct.pack("<4f", 1.0, -1.0, 0.0, 1.0))
                            for bs_x in vec_modes:
                                if not _fuzz_can_continue(p2a_used, p2a_cap) or seed_a >= pass_a:
                                    break
                                cand_p = _clone_case_spec_v19(sp_f)
                                xo_p = dict(cand_p.get("v9_xo") or cand_p.get("v8_xo") or {})
                                hx_x = bs_x.ljust(16, b"\x00")[:16].hex()
                                xo_p[str(xi_f)] = hx_x
                                cand_p["v9_xo"] = xo_p
                                cand_p.pop("v8_xo", None)
                                corpus_mutations.append(("xo", (str(xi_f), hx_x)))
                                b_cnt = probes_fz
                                _ok_t, done_t, err_t = _try_fz(cand_p)
                                d_p = (probes_fz - b_cnt)
                                p2a_used += d_p
                                seed_a += d_p
                                if err_t is not None:
                                    return False, err_t
                                if done_t:
                                    return True, None

            # 2b: Stack FP args (ai >= 4)
            stk_fp_idxs = [
                ai_s for ai_s in range(4, min(12, len(pks_fz)))
                if ai_s not in deref_fz and (pks_fz[ai_s] in ("f32", "f64") or rec.get("has_fp"))
            ]
            if stk_fp_idxs:
                for pass_b in (per_b, p2b_cap):
                    for sp_f, _c_f, _tr_slot in seed_traces_fz:
                        if not _fuzz_can_continue(p2b_used, p2b_cap):
                            break
                        seed_b = 0
                        for ai_s in stk_fp_idxs[:4]:
                            is64_s = (ai_s < len(pks_fz) and pks_fz[ai_s] == "f64")
                            for fv_s in xo_arg_cands[:6]:
                                if not _fuzz_can_continue(p2b_used, p2b_cap) or seed_b >= pass_b:
                                    break
                                cand_p = _clone_case_spec_v19(sp_f)
                                ao_p = dict(cand_p.get("v9_ao") or cand_p.get("v8_ao") or {})
                                iv_s = struct.unpack("<Q", struct.pack("<d", fv_s))[0] if is64_s else struct.unpack("<I", struct.pack("<f", fv_s))[0]
                                ao_p[str(ai_s)] = int(iv_s)
                                cand_p["v9_ao"] = ao_p
                                cand_p.pop("v8_ao", None)
                                corpus_mutations.append(("ao", (str(ai_s), int(iv_s))))
                                b_cnt = probes_fz
                                _ok_t, done_t, err_t = _try_fz(cand_p)
                                d_p = (probes_fz - b_cnt)
                                p2b_used += d_p
                                seed_b += d_p
                                if err_t is not None:
                                    return False, err_t
                                if done_t:
                                    return True, None

            # 2c: Multi-slot FP sweeps (asymmetric & non-collinear first)
            sort_seqs = [
                [0.0],
                [1.0],
                [-1.0],
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                [1.0, -2.0, 3.0, -4.0, 0.5, -1.5, 2.5, -3.5],
                ["NONCOL4"],
            ]
            if f32_fz:
                base_c = float(f32_fz[0])
                sort_seqs.extend([
                    [base_c * 0.5, -base_c * 0.5, base_c, -base_c, 0.0, 1.0, -1.0, 2.0],
                    [base_c + k_r * 0.5 for k_r in range(8)],
                    [base_c - k_r * 0.5 for k_r in range(8)],
                ])
            sort_seqs.extend([
                [0.5],
                [float("nan")],
                [-3.5, -1.0, 0.0, 0.25, 1.0, 2.5, 10.0, 100.0],
                [100.0, 10.0, 2.5, 1.0, 0.25, 0.0, -1.0, -3.5],
            ])
            _vec4_basis = (
                (1.0, 0.0, 0.0, 1.0),
                (0.0, 1.0, 0.0, 1.0),
                (0.0, 0.0, 1.0, 1.0),
                (-1.0, 2.0, -3.0, 1.0),
            )
            for pass_c in (per_c, p2c_cap):
                for sp_f, _c_f, tr_slot in seed_traces_fz:
                    if not _fuzz_can_continue(p2c_used, p2c_cap):
                        break
                    if len(tr_slot.fp_read_slots) < 2:
                        continue
                    seed_c = 0
                    for seq_v in sort_seqs[:14]:
                        if not _fuzz_can_continue(p2c_used, p2c_cap) or seed_c >= pass_c:
                            break
                        cand_p = _clone_case_spec_v19(sp_f)
                        tw_p = list(cand_p.get("v9_tw") or cand_p.get("v8_tw") or [])
                        is_nc4 = (seq_v == ["NONCOL4"])
                        for si_fp, (va_fp, nb_fp, _v_fp) in enumerate(tr_slot.fp_read_slots[:24]):
                            if is_nc4:
                                v4 = _vec4_basis[si_fp & 3]
                                fv_m = v4[0]
                                if nb_fp >= 16:
                                    bs_fp = struct.pack("<4f", v4[0], v4[1], v4[2], v4[3])
                                elif nb_fp >= 8:
                                    bs_fp = struct.pack("<d", fv_m + (si_fp * 0.5))
                                elif nb_fp == 4:
                                    bs_fp = struct.pack("<f", fv_m + (si_fp * 0.5))
                                else:
                                    continue
                            else:
                                fv_m = float(seq_v[si_fp % len(seq_v)])
                                if nb_fp >= 16:
                                    bs_fp = struct.pack("<4f", fv_m, fv_m, fv_m, fv_m)
                                elif nb_fp >= 8:
                                    bs_fp = struct.pack("<d", fv_m)
                                elif nb_fp == 4:
                                    bs_fp = struct.pack("<f", fv_m)
                                else:
                                    continue
                            tw_p = _append_tw_override(tw_p, va_fp, bs_fp.hex())
                        cand_p["v9_tw"] = tw_p
                        cand_p.pop("v8_tw", None)
                        b_cnt = probes_fz
                        _ok_t, done_t, err_t = _try_fz(cand_p)
                        d_p = (probes_fz - b_cnt)
                        p2c_used += d_p
                        seed_c += d_p
                        if err_t is not None:
                            return False, err_t
                        if done_t:
                            return True, None

            # 2d: Single-slot FP mutations (never starved by 2a/2b/2c!)
            for pass_d in (per_d, p2d_cap):
                for sp_f, _c_f, tr_slot in seed_traces_fz:
                    if not _fuzz_can_continue(p2d_used, p2d_cap):
                        break
                    seed_d = 0
                    for va_fp, nb_fp, _v_fp in tr_slot.fp_read_slots[:12]:
                        for fv_i, fv_f in enumerate(flt_cands_fz[:16]):
                            if not _fuzz_can_continue(p2d_used, p2d_cap) or seed_d >= pass_d:
                                break
                            if nb_fp >= 16:
                                fp_modes = [
                                    struct.pack("<4f", fv_f, fv_f, fv_f, fv_f),
                                    struct.pack("<4f", -fv_f, -fv_f, -fv_f, -fv_f),
                                ]
                                if fv_i == 0:
                                    fp_modes.extend([
                                        struct.pack("<4f", 1.0, 0.0, 0.0, 0.0),
                                        struct.pack("<4f", 0.0, 1.0, 0.0, 0.0),
                                        struct.pack("<4f", 0.0, 0.0, 1.0, 0.0),
                                        struct.pack("<4f", 0.0, 0.0, 0.0, 1.0),
                                    ])
                            elif nb_fp >= 8:
                                fp_modes = [struct.pack("<d", fv_f)]
                            elif nb_fp == 4:
                                fp_modes = [struct.pack("<f", fv_f)]
                            else:
                                continue
                            for bs_fp in fp_modes:
                                if not _fuzz_can_continue(p2d_used, p2d_cap) or seed_d >= pass_d:
                                    break
                                cand_p = _clone_case_spec_v19(sp_f)
                                tw_p = list(cand_p.get("v9_tw") or cand_p.get("v8_tw") or [])
                                cand_p["v9_tw"] = _append_tw_override(tw_p, va_fp, bs_fp.hex())
                                cand_p.pop("v8_tw", None)
                                corpus_mutations.append(("tw", (va_fp, bs_fp.hex())))
                                b_cnt = probes_fz
                                _ok_t, done_t, err_t = _try_fz(cand_p)
                                d_p = (probes_fz - b_cnt)
                                p2d_used += d_p
                                seed_d += d_p
                                if err_t is not None:
                                    return False, err_t
                                if done_t:
                                    return True, None

            # Phase 3: Int read-slot mutations (budget: 45; skip valid ptrs except 1 NULL, fair-share)
            p3_used = 0
            p3_cap = 45
            per_seed_p3 = max(4, p3_cap // n_sel_fz)
            for pass_lim_p3 in (per_seed_p3, p3_cap):
                for sp_f, _c_f, tr_slot in seed_traces_fz:
                    if not _fuzz_can_continue(p3_used, p3_cap):
                        break
                    seed_p3 = 0
                    for va_in, nb_in, val_in in tr_slot.int_read_slots[:12]:
                        if nb_in not in (1, 2, 4, 8):
                            continue
                        try_vals = [0] if _is_ptr_val_fz(val_in) else int_cands_fz[:10]
                        for iv_in in try_vals:
                            if not _fuzz_can_continue(p3_used, p3_cap) or seed_p3 >= pass_lim_p3:
                                break
                            cand_p = _clone_case_spec_v19(sp_f)
                            bs_in = (int(iv_in) & ((1 << (nb_in * 8)) - 1)).to_bytes(nb_in, "little")
                            tw_p = list(cand_p.get("v9_tw") or cand_p.get("v8_tw") or [])
                            cand_p["v9_tw"] = _append_tw_override(tw_p, va_in, bs_in.hex())
                            cand_p.pop("v8_tw", None)
                            corpus_mutations.append(("tw", (va_in, bs_in.hex())))
                            b_cnt = probes_fz
                            _ok_t, done_t, err_t = _try_fz(cand_p)
                            d_p = (probes_fz - b_cnt)
                            p3_used += d_p
                            seed_p3 += d_p
                            if err_t is not None:
                                return False, err_t
                            if done_t:
                                return True, None

            # Phase 4: Mock GPR `r` AND XMM/FP `x` return perturbations (budget: 45, fair-share)
            p4_used = 0
            p4_cap = 45
            per_seed_p4 = max(4, p4_cap // n_sel_fz)
            mk_r_vals = (0, 1, -1, 2, 4, 8, 16, 0x7FFFFFFF)
            mk_f_vals = (float("nan"), 0.0, 1.0, -1.0, 0.5, 2.0, 100.0, -100.0)
            for pass_lim_p4 in (per_seed_p4, p4_cap):
                for sp_f, c_f, _tr_slot in seed_traces_fz:
                    if not _fuzz_can_continue(p4_used, p4_cap):
                        break
                    seed_p4 = 0
                    mks_fz = c_f.get("mocks") or []
                    for mi_f, mk_f in enumerate(mks_fz[:4]):
                        mk_k_f = _mock_key(mi_f, mk_f)
                        for iv_mk in mk_r_vals:
                            if not _fuzz_can_continue(p4_used, p4_cap) or seed_p4 >= pass_lim_p4:
                                break
                            cand_p = _clone_case_spec_v19(sp_f)
                            mk_ov_p = {k: dict(v) for k, v in (cand_p.get("v9_mk") or cand_p.get("v8_mk") or {}).items()}
                            ent_p = dict(mk_ov_p.get(mk_k_f) or {})
                            r_val = int(iv_mk) & 0xFFFFFFFFFFFFFFFF
                            ent_p["r"] = [r_val] * 4
                            mk_ov_p[mk_k_f] = ent_p
                            cand_p["v9_mk"] = mk_ov_p
                            cand_p.pop("v8_mk", None)
                            corpus_mutations.append(("mk", (mk_k_f, "r", [r_val] * 4)))
                            b_cnt = probes_fz
                            _ok_t, done_t, err_t = _try_fz(cand_p)
                            d_p = (probes_fz - b_cnt)
                            p4_used += d_p
                            seed_p4 += d_p
                            if err_t is not None:
                                return False, err_t
                            if done_t:
                                return True, None
                        for fv_mk in mk_f_vals:
                            if not _fuzz_can_continue(p4_used, p4_cap) or seed_p4 >= pass_lim_p4:
                                break
                            for bs_mk in (
                                struct.pack("<4f", fv_mk, fv_mk, fv_mk, fv_mk),
                                struct.pack("<d", fv_mk).ljust(16, b"\x00"),
                            ):
                                if not _fuzz_can_continue(p4_used, p4_cap) or seed_p4 >= pass_lim_p4:
                                    break
                                hx_mk = bs_mk.hex()
                                cand_p = _clone_case_spec_v19(sp_f)
                                mk_ov_p = {k: dict(v) for k, v in (cand_p.get("v9_mk") or cand_p.get("v8_mk") or {}).items()}
                                ent_p = dict(mk_ov_p.get(mk_k_f) or {})
                                ent_p["x"] = [hx_mk] * 4
                                mk_ov_p[mk_k_f] = ent_p
                                cand_p["v9_mk"] = mk_ov_p
                                cand_p.pop("v8_mk", None)
                                corpus_mutations.append(("mk", (mk_k_f, "x", [hx_mk] * 4)))
                                b_cnt = probes_fz
                                _ok_t, done_t, err_t = _try_fz(cand_p)
                                d_p = (probes_fz - b_cnt)
                                p4_used += d_p
                                seed_p4 += d_p
                                if err_t is not None:
                                    return False, err_t
                                if done_t:
                                    return True, None

            # Phase 5: Multi-slot havoc combining 2-3 mutations up to max_probes_fz
            if corpus_mutations and len(corpus_mutations) >= 2:
                hv_attempts = 0
                while probes_fz < max_probes_fz and time.monotonic() < fuzz_deadline and hv_attempts < 80:
                    hv_attempts += 1
                    base_sp_h = rng_fz.choice(selected_fz if len(selected_fz) >= 2 else verified)[0]
                    cand_h = _clone_case_spec_v19(base_sp_h)
                    n_ed = rng_fz.randint(2, min(3, len(corpus_mutations)))
                    for kind_h, pay_h in rng_fz.sample(corpus_mutations, n_ed):
                        if kind_h == "ao":
                            ao_h = dict(cand_h.get("v9_ao") or cand_h.get("v8_ao") or {})
                            ao_h[pay_h[0]] = pay_h[1]
                            cand_h["v9_ao"] = ao_h
                            cand_h.pop("v8_ao", None)
                        elif kind_h == "xo":
                            xo_h = dict(cand_h.get("v9_xo") or cand_h.get("v8_xo") or {})
                            xo_h[pay_h[0]] = pay_h[1]
                            cand_h["v9_xo"] = xo_h
                            cand_h.pop("v8_xo", None)
                        elif kind_h == "tw":
                            tw_h = list(cand_h.get("v9_tw") or cand_h.get("v8_tw") or [])
                            cand_h["v9_tw"] = _append_tw_override(tw_h, pay_h[0], pay_h[1])
                            cand_h.pop("v8_tw", None)
                        elif kind_h == "mk":
                            mk_h = {k: dict(v) for k, v in (cand_h.get("v9_mk") or cand_h.get("v8_mk") or {}).items()}
                            ent_h = dict(mk_h.get(pay_h[0]) or {})
                            ent_h[pay_h[1]] = list(pay_h[2])
                            mk_h[pay_h[0]] = ent_h
                            cand_h["v9_mk"] = mk_h
                            cand_h.pop("v8_mk", None)
                    _ok_t, done_t, err_t = _try_fz(cand_h)
                    if err_t is not None:
                        return False, err_t
                    if done_t:
                        return True, None
            return unlocked_fz, None

        def _run_v22_swiss_concrete_patcher(
            *,
            max_probes_sw: int = 48,
            max_ms: float = 1500.0,
            enqueue_new: bool = True,
            wall_grace_s: float = 0.0,
        ) -> tuple[bool, str | None]:
            wall_lim_sw = t0 + wall_cap_s + wall_grace_s
            if time.monotonic() >= wall_lim_sw:
                return False, None
            done_s, _missing_s, _ntc_s, _req_s, _cov_a_s, _req_a_s = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
            if done_s and verified:
                return False, None
            sw_deadline = min(time.monotonic() + (max_ms / 1000.0), wall_lim_sw)
            seed_pool: list[tuple[dict[str, Any], dict[str, Any], ConcolicTraceV22Result, bool]] = []
            seen_es_sw: set[frozenset[int]] = set()
            seen_sp_sw: set[str] = set()
            for sp_v, es_v, _obs_v, c_v in sorted(verified, key=lambda x: len(x[1]), reverse=True):
                ef = frozenset(es_v)
                if ef in seen_es_sw and len(seed_pool) >= 2:
                    continue
                seen_es_sw.add(ef)
                tr_v = None
                for sp_t, _c_t, tr_t in traced_specs:
                    if sp_t is sp_v or repr(sp_t) == repr(sp_v):
                        tr_v = tr_t
                        break
                if tr_v is None or not tr_v.swiss_ctrl_probes:
                    tr_v = trace_pe_concolic_v22(pe, rva, size, rec, c_v, jcc_rva_to_idx, max_steps=6000, enable_sym=False)
                if tr_v.swiss_ctrl_probes:
                    seen_sp_sw.add(repr(sp_v))
                    seed_pool.append((sp_v, c_v, tr_v, True))
                if len(seed_pool) >= 6:
                    break
            fault_sorted_sw = sorted(
                fault_traced_specs,
                key=lambda x: (1 if x[2].stopped_reason == "step_limit" else 0, len(getattr(x[2], "swiss_ctrl_probes", ())), len(x[2].events)),
                reverse=True,
            )
            n_flt_sw = 0
            for sp_f, c_f, tr_f in fault_sorted_sw[:8]:
                if n_flt_sw >= 4:
                    break
                if repr(sp_f) in seen_sp_sw:
                    continue
                tr_fu = tr_f if tr_f.swiss_ctrl_probes else trace_pe_concolic_v22(
                    pe, rva, size, rec, c_f, jcc_rva_to_idx, max_steps=6000, enable_sym=False
                )
                if tr_fu.swiss_ctrl_probes:
                    seen_sp_sw.add(repr(sp_f))
                    seed_pool.append((sp_f, c_f, tr_fu, False))
                    n_flt_sw += 1
            if not seed_pool:
                return False, None

            probes_sw = 0
            unlocked_sw = False
            tried_key_sigs: set[str] = set()

            def _try_swiss_cand(cand_sw: dict[str, Any], *, from_verified: bool) -> tuple[bool, ConcolicTraceV22Result | None, str | None]:
                nonlocal probes_sw, unlocked_sw
                sig_sw = repr(cand_sw)
                if sig_sw in seen_sigs or probes_sw >= max_probes_sw or time.monotonic() >= sw_deadline:
                    return False, None, None
                probes_sw += 1
                c_sw = materialize_v22_case(rec, pe, cand_sw)
                tr_sw_c = trace_pe_concolic_v22(pe, rva, size, rec, c_sw, jcc_rva_to_idx, max_steps=6000, enable_sym=False)
                if not tr_sw_c.ok:
                    if not verified and _is_mem_fault_v22(tr_sw_c.stopped_reason):
                        ok_rp, _g_rp, h_rp = _try_repair_spec(cand_sw, max_hops=6, c_init=c_sw, tr_init=None)
                        if h_rp is not None:
                            return False, None, h_rp
                        if ok_rp:
                            unlocked_sw = True
                            return True, tr_sw_c, None
                    seen_sigs.add(sig_sw)
                    return False, tr_sw_c, None
                ok_s, g_s, h_s = _consider_spec(
                    cand_sw, require_gain=bool(verified), c_pre=c_sw, enqueue_unseen_path=enqueue_new, probe_t_ms=35
                )
                if h_s is not None:
                    return False, None, h_s
                if ok_s and (g_s or not from_verified):
                    unlocked_sw = True
                    if enqueue_new and verified:
                        es_top = frozenset(verified[-1][1])
                        if es_top not in seen_edge_sigs and len(traced_specs) < max_traces:
                            seen_edge_sigs.add(es_top)
                            _enqueue_trace(verified[-1][0], verified[-1][3])
                return ok_s, tr_sw_c, None

            def _apply_key_patches(sp_base_k: dict[str, Any], tr_k: ConcolicTraceV22Result, *, from_verified: bool) -> str | None:
                kprobes = tr_k.swiss_key_probes[:6]
                if not kprobes:
                    return None
                ksig = f"{repr(sp_base_k)}|{len(kprobes)}|{kprobes[0][1]:x}"
                if ksig in tried_key_sigs:
                    return None
                tried_key_sigs.add(ksig)
                for _rip_k, mem_ea_k, w_k, tgt_k in kprobes:
                    if probes_sw >= max_probes_sw or time.monotonic() >= sw_deadline:
                        break
                    if not _is_writable_patch_ea_v22(mem_ea_k) or w_k not in (1, 2, 4, 8):
                        continue
                    cand_d1 = _clone_case_spec_v19(sp_base_k)
                    tw_d1 = list(cand_d1.get("v9_tw") or cand_d1.get("v8_tw") or [])
                    val_b = (int(tgt_k) & ((1 << (w_k * 8)) - 1)).to_bytes(w_k, "little")
                    cand_d1["v9_tw"] = _append_tw_override(tw_d1, mem_ea_k, val_b.hex())
                    cand_d1.pop("v8_tw", None)
                    _ok_d1, _tr_d1, err_d1 = _try_swiss_cand(cand_d1, from_verified=from_verified)
                    if err_d1 is not None:
                        return err_d1
                distinct_k = []
                seen_k_eas = set()
                for _rip_k, mem_ea_k, w_k, tgt_k in kprobes:
                    if mem_ea_k not in seen_k_eas and _is_writable_patch_ea_v22(mem_ea_k) and w_k in (1, 2, 4, 8):
                        seen_k_eas.add(mem_ea_k)
                        distinct_k.append((mem_ea_k, w_k, tgt_k))
                if len(distinct_k) >= 2 and probes_sw < max_probes_sw and time.monotonic() < sw_deadline:
                    cand_all_k = _clone_case_spec_v19(sp_base_k)
                    tw_all_k = list(cand_all_k.get("v9_tw") or cand_all_k.get("v8_tw") or [])
                    for mem_ea_k, w_k, tgt_k in distinct_k[:4]:
                        val_b = (int(tgt_k) & ((1 << (w_k * 8)) - 1)).to_bytes(w_k, "little")
                        tw_all_k = _append_tw_override(tw_all_k, mem_ea_k, val_b.hex())
                    cand_all_k["v9_tw"] = tw_all_k
                    cand_all_k.pop("v8_tw", None)
                    _ok_ak, _tr_ak, err_ak = _try_swiss_cand(cand_all_k, from_verified=from_verified)
                    if err_ak is not None:
                        return err_ak
                if len(kprobes) >= 2 and probes_sw < max_probes_sw and time.monotonic() < sw_deadline:
                    _r0, ea0, w0, t0_v = kprobes[0]
                    _r1, ea1, w1, t1_v = kprobes[1]
                    if ea0 != ea1 and _is_writable_patch_ea_v22(ea0) and _is_writable_patch_ea_v22(ea1) and w0 in (1, 2, 4, 8) and w1 in (1, 2, 4, 8):
                        cand_d2 = _clone_case_spec_v19(sp_base_k)
                        tw_d2 = list(cand_d2.get("v9_tw") or cand_d2.get("v8_tw") or [])
                        tw_d2 = _append_tw_override(tw_d2, ea0, ((int(t0_v) ^ 1) & ((1 << (w0 * 8)) - 1)).to_bytes(w0, "little").hex())
                        tw_d2 = _append_tw_override(tw_d2, ea1, (int(t1_v) & ((1 << (w1 * 8)) - 1)).to_bytes(w1, "little").hex())
                        cand_d2["v9_tw"] = tw_d2
                        cand_d2.pop("v8_tw", None)
                        _ok_d2, _tr_d2, err_d2 = _try_swiss_cand(cand_d2, from_verified=from_verified)
                        if err_d2 is not None:
                            return err_d2
                return None

            for sp_sw, _c_sw, tr_sw, is_v_sw in seed_pool:
                if probes_sw >= max_probes_sw or time.monotonic() >= sw_deadline:
                    break
                if tr_sw.swiss_key_probes:
                    err_k0 = _apply_key_patches(sp_sw, tr_sw, from_verified=is_v_sw)
                    if err_k0 is not None:
                        return False, err_k0
                for _rip_sw, ctrl_ea_sw, h2_sw, _mm_sw, _em_sw in tr_sw.swiss_ctrl_probes[:4]:
                    if probes_sw >= max_probes_sw or time.monotonic() >= sw_deadline:
                        break
                    if not _is_writable_patch_ea_v22(ctrl_ea_sw):
                        continue
                    if h2_sw < 0:
                        ctrl_variants: list[list[tuple[int, bytes]]] = [
                            [(ctrl_ea_sw, bytes([0x80] * 16))],
                            [(ctrl_ea_sw, bytes([0x01] * 16)), (ctrl_ea_sw + 16, bytes([0x80] * 16))],
                        ]
                    else:
                        nm_sw = (h2_sw ^ 0x01) & 0x7F
                        ctrl_variants = [
                            [(ctrl_ea_sw, bytes([h2_sw, h2_sw] + [0x80] * 14))],
                            [(ctrl_ea_sw, bytes([h2_sw, 0x01, h2_sw] + [0x80] * 13))],
                            [(ctrl_ea_sw, bytes([0x80] * 16))],
                            [(ctrl_ea_sw, bytes([nm_sw] * 16))],
                            [(ctrl_ea_sw, bytes([nm_sw] * 16)), (ctrl_ea_sw + 16, bytes([h2_sw] + [0x80] * 15))],
                            [(ctrl_ea_sw, bytes([nm_sw] * 16)), (ctrl_ea_sw + 16, bytes([0x80] * 16))],
                            [(ctrl_ea_sw, bytes([0xFE, h2_sw] + [0x80] * 14))],
                            [(ctrl_ea_sw, bytes([0xFE] * 15 + [0x80]))],
                        ]
                    for patches_sw in ctrl_variants:
                        if probes_sw >= max_probes_sw or time.monotonic() >= sw_deadline:
                            break
                        if not all(_is_writable_patch_ea_v22(ea_p) for ea_p, _ in patches_sw):
                            continue
                        cand_p = _clone_case_spec_v19(sp_sw)
                        tw_p = list(cand_p.get("v9_tw") or cand_p.get("v8_tw") or [])
                        for ea_p, bs_p in patches_sw:
                            tw_p = _append_tw_override(tw_p, ea_p, bs_p.hex())
                        cand_p["v9_tw"] = tw_p
                        cand_p.pop("v8_tw", None)
                        ok_p, tr_p, err_p = _try_swiss_cand(cand_p, from_verified=is_v_sw)
                        if err_p is not None:
                            return False, err_p
                        if tr_p is not None and tr_p.swiss_key_probes:
                            err_kp = _apply_key_patches(cand_p, tr_p, from_verified=True)
                            if err_kp is not None:
                                return False, err_kp
                    done_sw, _, _, _, _, _ = _compute_v9_cov_target(
                        covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                    )
                    if done_sw and verified:
                        return True, None
            return unlocked_sw, None

        _sw_u1, h_err_sw1 = _run_v22_swiss_concrete_patcher(max_probes_sw=48, max_ms=1500.0, enqueue_new=True)
        if h_err_sw1 is not None:
            return [], set(), h_err_sw1

        while solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
            edges_before_iter = len(covered_edges)
            done_now, missing_lp_now, _, _, _, _ = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
            all_obs_now = [o for _, _, o, _ in verified]
            void_ok = (rk != "void") or any(o[0] or o[1] for o in all_obs_now)
            ret_div_ok = (rk == "void") or (len({o[2] for o in all_obs_now}) >= 2) or any(o[0] or o[1] for o in all_obs_now)
            em = _entry_missing()
            polish_mode = False
            if done_now and void_ok and ret_div_ok and len(verified) >= (3 if (n_br == 0 and n_unique_non_trap_arms == 0) else 2):
                if not em or polish_solves >= 16:
                    break
                polish_mode = True

            switch_work: list[tuple[int, int, int, int]] = []
            seen_sw_slots: set[int] = set()
            if not polish_mode:
                _new_sw_ctrls = [
                    (int(_sc[0]), int(_sc[2]))
                    for _x in (list(traced_specs) + list(fault_traced_specs))
                    for _sc in getattr(_x[2], "swiss_ctrl_probes", ())
                    if (int(_sc[0]), int(_sc[2])) not in swiss_patched_ctrl_keys
                ]
                if _new_sw_ctrls and swiss_mid_rounds < 2:
                    swiss_patched_ctrl_keys.update(_new_sw_ctrls)
                    swiss_mid_rounds += 1
                    _sw_u_mid, h_err_sw_mid = _run_v22_swiss_concrete_patcher(max_probes_sw=48, max_ms=1500.0, enqueue_new=True)
                    if h_err_sw_mid is not None:
                        return [], set(), h_err_sw_mid
                    done_now, missing_lp_now, _, _, _, _ = _compute_v9_cov_target(
                        covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                    )
                    if done_now and verified and not em:
                        break
                for ti, (_sp, _ci, tr) in enumerate(traced_specs):
                    for sw_i, sw in enumerate(tr.switches):
                        if sw.idx_s is None:
                            continue
                        for arm_k, a_off in enumerate(sw.arm_by_idx):
                            sw_slot = arm_cov_base + a_off
                            if sw_slot in covered_edges or sw_slot not in non_trap_arm_slots or sw_slot in seen_sw_slots:
                                continue
                            if (ti, sw.jmp_rva, arm_k) in attempted_switches:
                                continue
                            seen_sw_slots.add(sw_slot)
                            switch_work.append((ti, sw_i, sw_slot, arm_k))

            for ti, sw_i, sw_slot, arm_k in switch_work[:24]:
                if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                    break
                sp, ci, tr = traced_specs[ti]
                sw = tr.switches[sw_i]
                attempted_switches.add((ti, sw.jmp_rva, arm_k))
                if sw_slot in covered_edges or sw.idx_s is None:
                    continue
                prefix_c = [(ep.cond_z3 if ep.taken else z3.Not(ep.cond_z3)) for ep in tr.events if ep.step_i < sw.step_i and ep.cond_z3 is not None]
                solves_used += 1
                new_sp = _solve_constraints_v22(
                    prefix_c,
                    [sw.idx_s == z3.BitVecVal(arm_k, sw.idx_s.size())],
                    tr, sp, ci, prefer_small=(arm_k < 8), timeout_ms=solve_timeout_ms, max_step=sw.step_i,
                )
                if new_sp is None and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                    solves_used += 1
                    new_sp = _solve_constraints_v22(
                        prefix_c,
                        [sw.idx_s == z3.BitVecVal(arm_k, sw.idx_s.size())],
                        tr, sp, ci, prefer_small=False, timeout_ms=solve_timeout_ms, max_step=sw.step_i,
                    )
                if new_sp is None or repr(new_sp) in seen_sigs:
                    continue
                c_new = materialize_v22_case(rec, pe, new_sp)
                tr_sw = trace_pe_concolic_v22(pe, rva, size, rec, c_new, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                if not tr_sw.ok and not tr_sw.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                    _try_repair_spec(new_sp, max_hops=8, c_init=c_new)
                    continue
                ok_n, gained_n, h_err = _consider_spec(new_sp, require_gain=True, c_pre=c_new, enqueue_unseen_path=True)
                if h_err is not None:
                    return [], set(), h_err
                if ok_n and gained_n:
                    seen_edge_sigs.add(frozenset(verified[-1][1]))
                    _enqueue_trace(verified[-1][0], verified[-1][3])

            loop_br_missing: set[int] = set()
            for grp in loop_groups:
                if not any(((b * 2) in covered_edges and (b * 2 + 1) in covered_edges) for b in grp):
                    loop_br_missing.update(grp)

            dist_bb: list[int] | None = None
            edge_to_bb = cfg_g.get("edge_to_bb") if isinstance(cfg_g, dict) else None
            if missing_lp_now and edge_to_bb and isinstance(cfg_g.get("bb_succs"), list) and cfg_g.get("br_to_bb"):
                bb_succs_g: list[list[int]] = cfg_g["bb_succs"]
                br_to_bb_g: list[int] = cfg_g["br_to_bb"]
                n_bbs_g = len(bb_succs_g)
                rev_g: list[list[int]] = [[] for _ in range(n_bbs_g)]
                for u_b, ss_b in enumerate(bb_succs_g):
                    for v_b in ss_b:
                        if 0 <= v_b < n_bbs_g:
                            rev_g[v_b].append(u_b)
                dist_bb = [10**9] * n_bbs_g
                q_d: list[int] = []
                for b_lp in loop_br_missing:
                    if 0 <= b_lp < len(br_to_bb_g):
                        obi = br_to_bb_g[b_lp]
                        if 0 <= obi < n_bbs_g and dist_bb[obi] > 0:
                            dist_bb[obi] = 0
                            q_d.append(obi)
                qi_d = 0
                while qi_d < len(q_d):
                    cur_b = q_d[qi_d]
                    qi_d += 1
                    nd_b = dist_bb[cur_b] + 1
                    for pb in rev_g[cur_b]:
                        if nd_b < dist_bb[pb]:
                            dist_bb[pb] = nd_b
                            q_d.append(pb)

            target_list: list[tuple[tuple[int, int, int], int, int, bool]] = []
            for ti, (_sp, _ci, tr) in enumerate(traced_specs):
                br_occ: dict[int, int] = {}
                for ei, ev in enumerate(tr.events):
                    if ev.br_idx < 0 or ev.cond_z3 is None:
                        continue
                    occ_i = br_occ.get(ev.br_idx, 0)
                    br_occ[ev.br_idx] = occ_i + 1
                    flip_edge = ev.br_idx * 2 + (0 if ev.taken else 1)
                    if flip_edge in trap_set or flip_edge in covered_edges:
                        continue
                    if polish_mode and flip_edge not in em:
                        continue
                    key_att = (ti, ev.step_i, 0 if ev.taken else 1)
                    if key_att in attempted_targets:
                        continue
                    f_e_cnt = fault_dedup_edge.get((ev.br_idx, not ev.taken), 0)
                    if f_e_cnt >= 10 and not polish_mode:
                        continue
                    u_cnt = unsat_hits.get(flip_edge, 0)
                    demote = (1 if (u_cnt >= 2 and not polish_mode) else 0) + (1 if (f_e_cnt >= 5 and not polish_mode) else 0)
                    d_lp = 10**9
                    if polish_mode:
                        prio_v = -1
                    elif missing_lp_now:
                        is_lp = ev.br_idx in loop_br_missing
                        if dist_bb is not None and 0 <= ev.br_idx < len(edge_to_bb):
                            tb_pair = edge_to_bb[ev.br_idx]
                            t_side = 0 if ev.taken else 1
                            c_side = 1 if ev.taken else 0
                            tb_tgt = tb_pair[t_side]
                            tb_cur = tb_pair[c_side]
                            d_t = dist_bb[tb_tgt] if (0 <= tb_tgt < len(dist_bb)) else 10**9
                            d_c = dist_bb[tb_cur] if (0 <= tb_cur < len(dist_bb)) else 10**9
                            d_lp = d_t
                            if is_lp:
                                prio_v = 0 if occ_i < 4 else 2
                            elif d_t < 10**9 and d_t < d_c:
                                prio_v = 0
                            else:
                                prio_v = 1
                        else:
                            prio_v = (0 if occ_i < 4 else 2) if is_lp else 1
                    else:
                        prio_v = 1
                    target_list.append(((demote, prio_v, min(d_lp, 999) if prio_v == 0 else 999), ti, ei, not ev.taken))

            if not target_list and not polish_mode:
                if missing_lp_now and not rescued_untraced and len(traced_specs) < max_traces:
                    rescued_untraced = True
                    enq_before = len(traced_specs)
                    for sp, _es, _obs, c_it in sorted(verified, key=lambda x: len(x[1]), reverse=True):
                        if len(traced_specs) >= max_traces:
                            break
                        _enqueue_trace(sp, c_it)
                    if len(traced_specs) > enq_before:
                        continue

                if (not done_now) and fault_pool_rescues < 3 and fault_traced_specs and len(traced_specs) < max_traces:
                    fault_pool_rescues += 1
                    enq_b2 = len(traced_specs)
                    sorted_fp = sorted(
                        fault_traced_specs,
                        key=lambda x: (
                            repr(x[0]) not in traced_sigs,
                            len({ev_f.br_idx for ev_f in x[2].events if ev_f.br_idx >= 0}),
                            len(x[2].events),
                        ),
                        reverse=True,
                    )
                    added_fp = 0
                    for sp_f, c_f, tr_f in sorted_fp:
                        if len(traced_specs) >= max_traces or added_fp >= 6:
                            break
                        if repr(sp_f) in traced_sigs:
                            continue
                        _enqueue_trace(sp_f, c_f, tr=tr_f)
                        added_fp += 1
                    if len(traced_specs) > enq_b2:
                        continue

                if missing_lp_now:
                    for ti, (_sp, _ci, tr) in enumerate(traced_specs):
                        first_lp_ei: int | None = None
                        br_occ2: dict[int, int] = {}
                        for ei, ev in enumerate(tr.events):
                            if ev.br_idx < 0 or ev.cond_z3 is None:
                                continue
                            occ_i = br_occ2.get(ev.br_idx, 0)
                            br_occ2[ev.br_idx] = occ_i + 1
                            if ev.br_idx in loop_br_missing:
                                if first_lp_ei is None:
                                    first_lp_ei = ei
                                if occ_i < 4 and (ti, ev.step_i, 0 if ev.taken else 1) not in attempted_targets:
                                    target_list.append(((0, 0, 0), ti, ei, not ev.taken))
                        if first_lp_ei is not None:
                            dom_added = 0
                            for ei_d in range(first_lp_ei - 1, -1, -1):
                                ev_d = tr.events[ei_d]
                                if ev_d.br_idx >= 0 and ev_d.cond_z3 is not None and ev_d.br_idx not in loop_br_missing:
                                    if (ti, ev_d.step_i, 0 if ev_d.taken else 1) not in attempted_targets:
                                        target_list.append(((0, 1, 999), ti, ei_d, not ev_d.taken))
                                        dom_added += 1
                                        if dom_added >= 2:
                                            break

            if not target_list:
                if switch_work:
                    continue
                if polish_mode:
                    break
                if verified and not ret_div_ok and traced_specs:
                    obs_ret = next(o[2] for o in all_obs_now)
                    div_solved = False
                    for sp, ci, tr in traced_specs[:4]:
                        if tr.ret_rax_s is None and tr.ret_xmm0_s is None:
                            continue
                        if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                            break
                        prefix_c = [(ev.cond_z3 if ev.taken else z3.Not(ev.cond_z3)) for ev in tr.events if ev.cond_z3 is not None]
                        div_c = None
                        if rk == "xmm0_bits" and tr.ret_xmm0_s is not None and isinstance(obs_ret, bytes):
                            ov_int = int.from_bytes(obs_ret.ljust(16, b"\x00")[:16], "little")
                            div_c = tr.ret_xmm0_s != z3.BitVecVal(ov_int, 128)
                        elif rk in ("f32", "f64") and tr.ret_xmm0_s is not None and isinstance(obs_ret, bytes):
                            nb_r = 4 if rk == "f32" else 8
                            ov_int = int.from_bytes(obs_ret[:nb_r].ljust(nb_r, b"\x00"), "little")
                            div_c = z3.Extract(nb_r * 8 - 1, 0, tr.ret_xmm0_s) != z3.BitVecVal(ov_int, nb_r * 8)
                        elif tr.ret_rax_s is not None and isinstance(obs_ret, int):
                            w_ret = {"u8": 8, "u16": 16}.get(rk, 64)
                            lhs_r = z3.Extract(w_ret - 1, 0, tr.ret_rax_s) if w_ret < 64 else tr.ret_rax_s
                            div_c = lhs_r != z3.BitVecVal(obs_ret & ((1 << w_ret) - 1), w_ret)
                        if div_c is not None:
                            solves_used += 1
                            new_sp = _solve_constraints_v22(prefix_c, [div_c], tr, sp, ci, prefer_small=True, timeout_ms=solve_timeout_ms)
                            if new_sp is not None:
                                ok_n, _gained_n, h_err = _consider_spec(new_sp, require_gain=False)
                                if h_err is not None:
                                    return [], set(), h_err
                                if ok_n:
                                    div_solved = True
                                    break
                    if div_solved:
                        continue
                if verified and (not done_now) and float_flip_rounds < 3 and (time.monotonic() - t0) < wall_cap_s:
                    float_flip_rounds += 1
                    unlocked_fl, h_err_fl = _run_v19_float_flip_round(
                        max_probes_f=24, max_ms=300.0, allow_repair=True, enqueue_new=True,
                    )
                    if h_err_fl is not None:
                        return [], set(), h_err_fl
                    if unlocked_fl:
                        continue
                if verified and (not done_now) and fuzz_rounds < 3 and (wall_cap_s - (time.monotonic() - t0)) > 1.2:
                    fuzz_rounds += 1
                    unlocked_fz, h_err_fz = _run_v22_cov_guided_fuzz(
                        max_probes_fz=240,
                        max_ms=min(4500.0, max(500.0, (wall_cap_s - (time.monotonic() - t0) - 0.5) * 600.0)),
                        enqueue_new=True,
                    )
                    if h_err_fz is not None:
                        return [], set(), h_err_fz
                    if unlocked_fz:
                        stall_batches = 0
                        continue
                break

            target_list.sort(key=lambda t: (t[0], t[2], t[1]))
            picked_edges: set[int] = set()
            batch_targets: list[tuple[int, int, int, bool]] = []
            for t in target_list:
                ev = traced_specs[t[1]][2].events[t[2]]
                flip_edge = ev.br_idx * 2 + (1 if t[3] else 0)
                if flip_edge not in picked_edges or len(batch_targets) < 2:
                    picked_edges.add(flip_edge)
                    batch_targets.append(t)
                if len(batch_targets) >= 6:
                    break

            for _prio, ti, ei, target_taken in batch_targets:
                if solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                    break
                if polish_mode and polish_solves >= 16:
                    break
                sp, ci, tr = traced_specs[ti]
                ev = tr.events[ei]
                attempted_targets.add((ti, ev.step_i, 1 if target_taken else 0))

                prefix_c = [(e_p.cond_z3 if e_p.taken else z3.Not(e_p.cond_z3)) for e_p in tr.events[:ei] if e_p.cond_z3 is not None]
                assert ev.cond_z3 is not None
                flip_c = ev.cond_z3 if target_taken else z3.Not(ev.cond_z3)
                solves_used += 1
                if polish_mode:
                    polish_solves += 1
                new_sp = _solve_constraints_v22(
                    prefix_c, [flip_c], tr, sp, ci,
                    prefer_small=True, timeout_ms=solve_timeout_ms, max_step=ev.step_i,
                )
                c_new: dict[str, Any] | None = None
                tr_chk: Any = None
                want_edge_f = ev.br_idx * 2 + (1 if target_taken else 0)
                solves_since_last_cov_gain += 1
                if new_sp is not None and (not sp.get("v22_no_ow")) and isinstance(new_sp.get("v9_mk"), dict):
                    _stk_ow_mkk: str | None = None
                    for _mkk_s, _mkd_s in new_sp["v9_mk"].items():
                        for _h_s in (_mkd_s.get("ow") or ()):
                            if _h_s:
                                _bs_s = bytes.fromhex(str(_h_s))
                                for _qi_s in range(0, len(_bs_s) - 7, 8):
                                    _qv_s = struct.unpack_from("<Q", _bs_s, _qi_s)[0]
                                    if get_guest_stack_base() <= _qv_s < get_guest_stack_base() + get_guest_stack_size():
                                        _stk_ow_mkk = _mkk_s
                                        break
                        if _stk_ow_mkk is not None:
                            break
                    if _stk_ow_mkk is not None:
                        cand_noow = _clone_case_spec_v19(sp)
                        cand_noow["v22_no_ow"] = 1
                        if isinstance(cand_noow.get("v9_mk"), dict) and _stk_ow_mkk in cand_noow["v9_mk"]:
                            cand_noow["v9_mk"][_stk_ow_mkk].pop("ow", None)
                        if repr(cand_noow) not in seen_sigs:
                            _ok_nw, _g_nw, h_err_nw = _consider_spec(cand_noow, require_gain=True, enqueue_unseen_path=True)
                            if h_err_nw is not None:
                                return [], set(), h_err_nw
                            if _ok_nw and _g_nw:
                                seen_edge_sigs.add(frozenset(verified[-1][1]))
                                _enqueue_trace(verified[-1][0], verified[-1][3])
                if new_sp is not None and repr(new_sp) not in seen_sigs:
                    c_new = materialize_v22_case(rec, pe, new_sp)
                    tr_chk = trace_pe_concolic_v22(pe, rva, size, rec, c_new, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                if (
                    new_sp is not None
                    and tr_chk is not None
                    and (not tr_chk.ok)
                    and _is_mem_fault_v22(tr_chk.stopped_reason)
                    and tr_chk.fault is not None
                    and int(tr_chk.fault[1]) < 0x10000
                    and solves_used < max_solves
                    and (time.monotonic() - t0) < wall_cap_s
                ):
                    flip_vns = _collect_var_names([flip_c])
                    ptr_pin_c: list[z3.BoolRef] = []
                    ptr_rng_c: list[z3.BoolRef] = []
                    _target_ptr = _REPAIR_PTR_PAGE_BASE
                    for _fvn in sorted(flip_vns):
                        if (_fvn.startswith("a|") or _fvn.startswith("cr|")) and (fv_e := tr.sym_vars.get(_fvn)) is not None and fv_e.size() == 64:
                            ptr_pin_c.append(fv_e == z3.BitVecVal(_target_ptr, 64))
                            ptr_rng_c.append(z3.And(z3.UGE(fv_e, z3.BitVecVal(get_heap_base() + 0x10000, 64)), z3.ULT(fv_e, z3.BitVecVal(get_heap_base() + 0xDF0000, 64))))
                    m_addrs_f = sorted({int(vn_m[2:], 16) for vn_m in flip_vns if vn_m.startswith("m|") and f"m|{int(vn_m[2:], 16):x}" in tr.sym_vars})
                    if m_addrs_f:
                        _m_runs: list[list[int]] = []
                        for _ma in m_addrs_f:
                            if _m_runs and _ma == _m_runs[-1][-1] + 1:
                                _m_runs[-1].append(_ma)
                            else:
                                _m_runs.append([_ma])
                        for _mr in _m_runs:
                            if len(_mr) == 8:
                                _m_bvs = [tr.sym_vars[f"m|{_ma_i:x}"] for _ma_i in _mr]
                                _m64 = z3.Concat(*reversed(_m_bvs))
                                ptr_pin_c.append(_m64 == z3.BitVecVal(_target_ptr, 64))
                                ptr_rng_c.append(z3.And(z3.UGE(_m64, z3.BitVecVal(get_heap_base() + 0x10000, 64)), z3.ULT(_m64, z3.BitVecVal(get_heap_base() + 0xDF0000, 64))))
                    ow_by_mk: dict[tuple[str, int], set[int]] = {}
                    for vn_ow in flip_vns:
                        if vn_ow.startswith("ow|") and vn_ow in tr.sym_vars:
                            pts_ow = vn_ow.split("|", 3)
                            if len(pts_ow) == 4:
                                ow_by_mk.setdefault((pts_ow[1], int(pts_ow[2])), set()).add(int(pts_ow[3]))
                    for (_mk_ow_k, _ord_ow_k), _offs_ow in ow_by_mk.items():
                        _ow_runs: list[list[int]] = []
                        for _oo in sorted(_offs_ow):
                            if _ow_runs and _oo == _ow_runs[-1][-1] + 1:
                                _ow_runs[-1].append(_oo)
                            else:
                                _ow_runs.append([_oo])
                        for _orun in _ow_runs:
                            if len(_orun) == 8:
                                _obvs = [tr.sym_vars[f"ow|{_mk_ow_k}|{_ord_ow_k}|{_oi}"] for _oi in _orun]
                                _o64 = z3.Concat(*reversed(_obvs))
                                ptr_pin_c.append(_o64 == z3.BitVecVal(_target_ptr, 64))
                                ptr_rng_c.append(z3.And(z3.UGE(_o64, z3.BitVecVal(get_heap_base() + 0x10000, 64)), z3.ULT(_o64, z3.BitVecVal(get_heap_base() + 0xDF0000, 64))))
                    for _extra_p_c in (ptr_pin_c, ptr_rng_c):
                        if not _extra_p_c or solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s:
                            continue
                        solves_used += 1
                        alt_ptr_sp = _solve_constraints_v22(
                            prefix_c, [flip_c] + _extra_p_c, tr, sp, ci,
                            prefer_small=False, timeout_ms=solve_timeout_ms, max_step=ev.step_i,
                        )
                        if alt_ptr_sp is not None:
                            rp_ap = list(alt_ptr_sp.get("v15_repair_pages") or [])
                            if _REPAIR_PTR_PAGE_BASE not in rp_ap and len(rp_ap) < 16:
                                rp_ap.append(_REPAIR_PTR_PAGE_BASE)
                                alt_ptr_sp["v15_repair_pages"] = rp_ap
                            if repr(alt_ptr_sp) not in seen_sigs:
                                c_ap = materialize_v22_case(rec, pe, alt_ptr_sp)
                                tr_ap = trace_pe_concolic_v22(pe, rva, size, rec, c_ap, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                                if tr_ap.ok or (not _is_mem_fault_v22(tr_ap.stopped_reason)) or (tr_ap.fault is not None and int(tr_ap.fault[1]) >= 0x10000):
                                    new_sp, c_new, tr_chk = alt_ptr_sp, c_ap, tr_ap
                                    break
                need_nonsmall_lp = (
                    missing_lp_now
                    and (ev.br_idx in loop_br_missing)
                    and (
                        new_sp is None
                        or (
                            tr_chk is not None
                            and (
                                (not tr_chk.ok)
                                or (not any((e_x.br_idx * 2 + (1 if e_x.taken else 0)) == want_edge_f for e_x in tr_chk.events))
                            )
                        )
                    )
                )
                if need_nonsmall_lp and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s:
                    solves_used += 1
                    alt_sp = _solve_constraints_v22(
                        prefix_c, [flip_c], tr, sp, ci,
                        prefer_small=False, soft_max=64, timeout_ms=solve_timeout_ms, max_step=ev.step_i,
                    )
                    if alt_sp is not None and repr(alt_sp) not in seen_sigs:
                        c_alt = materialize_v22_case(rec, pe, alt_sp)
                        tr_alt = trace_pe_concolic_v22(pe, rva, size, rec, c_alt, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                        if (new_sp is None) or any((e_x.br_idx * 2 + (1 if e_x.taken else 0)) == want_edge_f for e_x in tr_alt.events):
                            new_sp, c_new, tr_chk = alt_sp, c_alt, tr_alt
                if new_sp is None:
                    unsat_hits[want_edge_f] = unsat_hits.get(want_edge_f, 0) + 1
                    continue
                if repr(new_sp) in seen_sigs:
                    continue
                if c_new is None or tr_chk is None:
                    c_new = materialize_v22_case(rec, pe, new_sp)
                    tr_chk = trace_pe_concolic_v22(pe, rva, size, rec, c_new, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                if (not tr_chk.ok) and (not tr_chk.stopped_reason.startswith(("unmodeled:", "bad_decode"))):
                    frip_k = int(tr_chk.fault[0]) if tr_chk.fault else 0
                    fd_k = (ev.br_idx, target_taken, frip_k)
                    fault_dedup[fd_k] = fault_dedup.get(fd_k, 0) + 1
                    fe_k = (ev.br_idx, target_taken)
                    fault_dedup_edge[fe_k] = fault_dedup_edge.get(fe_k, 0) + 1
                    if (not polish_mode) and (
                        _is_mem_fault_v22(tr_chk.stopped_reason)
                        or tr_chk.stopped_reason in {"unmocked_call", "fault_call", "div_zero", "fault_alloca", "step_limit"}
                    ) and stage2_repair_rip_hits.get((frip_k, tr_chk.stopped_reason), 0) < 6 and stage2_repairs_used < max_s2_repairs:
                        _rk_s2 = (frip_k, tr_chk.stopped_reason)
                        stage2_repair_rip_hits[_rk_s2] = stage2_repair_rip_hits.get(_rk_s2, 0) + 1
                        stage2_repairs_used += 1
                        _, _, h_err_rp = _try_repair_spec(
                            new_sp,
                            max_hops=(12 if (missing_lp_now or size >= 2048) else 8),
                            c_init=c_new,
                            tr_init=None,
                        )
                        if h_err_rp is not None:
                            return [], set(), h_err_rp
                    else:
                        seen_sigs.add(repr(new_sp))
                    continue

                ok_n, gained_n, h_err = _consider_spec(new_sp, require_gain=True, c_pre=c_new, enqueue_unseen_path=True)
                if h_err is not None:
                    return [], set(), h_err
                if ok_n and gained_n and not polish_mode:
                    seen_edge_sigs.add(frozenset(verified[-1][1]))
                    _enqueue_trace(verified[-1][0], verified[-1][3])

            if len(covered_edges) > edges_before_iter:
                stall_batches = 0
                solves_since_last_cov_gain = 0
            elif size <= 2048 and (time.monotonic() - t0) > wall_cap_s * 0.60:
                if (not verified) or (solves_since_last_cov_gain >= 48 and not missing_lp_now):
                    break
            elif not polish_mode:
                stall_batches += 1
                if stall_batches >= 2 and verified and (not done_now) and fuzz_rounds < 3 and (wall_cap_s - (time.monotonic() - t0)) > 1.2:
                    fuzz_rounds += 1
                    stall_batches = 0
                    unlocked_fz_s, h_err_fz_s = _run_v22_cov_guided_fuzz(
                        max_probes_fz=240,
                        max_ms=min(4500.0, max(500.0, (wall_cap_s - (time.monotonic() - t0) - 0.5) * 600.0)),
                        enqueue_new=True,
                    )
                    if h_err_fz_s is not None:
                        return [], set(), h_err_fz_s

        done_b2, missing_lp_b2, _, _, _, _ = _compute_v9_cov_target(
            covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
        )
        if not verified or missing_lp_b2 or not done_b2:
            for sp_t in _starter_genomes_v22(rec, max_cap=34, pe=pe)[eff_s1_cap:]:
                if (time.monotonic() - t0) >= wall_cap_s + 1.5:
                    break
                if repr(sp_t) in seen_sigs:
                    continue
                c_t = materialize_v22_case(rec, pe, sp_t)
                tr_t = trace_pe_concolic_v22(pe, rva, size, rec, c_t, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                if tr_t.ok:
                    _, _, h_err = _consider_spec(sp_t, require_gain=False, c_pre=c_t)
                    if h_err is not None:
                        return [], set(), h_err

        if loop_groups and missing_lp_b2:
            extra_cands = [
                sp for sp in _starter_genomes_v22(rec, max_cap=32, pe=pe)
                if any(k in sp for k in ("v11_mk_loop", "v11_deep_heap", "v11_tls_rich", "v13_sw", "v13_spin_low", "v13_vtable_rich", "v15_ptr_span", "v15_rdata_fp", "v19_empty80", "v19_owm_ptr"))
            ]
            for sp2 in extra_cands:
                if (time.monotonic() - t0) >= wall_cap_s + 2.0:
                    break
                if repr(sp2) in seen_sigs:
                    continue
                c2 = materialize_v22_case(rec, pe, sp2)
                tr2 = trace_pe_concolic_v22(pe, rva, size, rec, c2, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                if tr2.ok or tr2.stopped_reason == "step_limit":
                    _, _, h_err = _consider_spec(sp2, require_gain=False, probe_t_ms=(15 if loop_groups else None))
                    if h_err is not None:
                        return [], set(), h_err

        done_pre_nd, _, _, _, _, _ = _compute_v9_cov_target(
            covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
        )
        if (not done_pre_nd) and deref_eff and verified and (time.monotonic() - t0) < wall_cap_s:
            best_sp_nd = max(verified, key=lambda x: len(x[1]))[0]
            for ai_nd in sorted(deref_eff)[:4]:
                if (time.monotonic() - t0) >= wall_cap_s:
                    break
                sp_nd = _clone_case_spec_v19(best_sp_nd)
                sp_nd["nd"] = [int(ai_nd)]
                if repr(sp_nd) in seen_sigs:
                    continue
                c_nd = materialize_v22_case(rec, pe, sp_nd)
                tr_nd = trace_pe_concolic_v22(
                    pe, rva, size, rec, c_nd, jcc_rva_to_idx,
                    max_steps=4000, enable_sym=False, early_loop_break=256,
                )
                if tr_nd.ok or tr_nd.stopped_reason == "step_limit":
                    ok_nd, _, h_err = _consider_spec(sp_nd, require_gain=True, c_pre=c_nd)
                    if h_err is not None:
                        return [], set(), h_err
                elif not tr_nd.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                    _, _, h_err = _try_repair_spec(sp_nd, max_hops=4, c_init=c_nd)
                    if h_err is not None:
                        return [], set(), h_err

        done_pre_x, _, _, _, _, _ = _compute_v9_cov_target(
            covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
        )
        done_pre_lp, missing_lp_rescue, _, _, _, _ = _compute_v9_cov_target(
            covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
        )
        if missing_lp_rescue and verified and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s + 1.5:
            missing_lgs_r = [
                lg for lg in loop_groups
                if not any(((b * 2) in covered_edges and (b * 2 + 1) in covered_edges) for b in lg)
            ]
            missing_lp_brs_r = {b for lg in missing_lgs_r for b in lg}
            missing_lp_hdrs_r = {lg[0] for lg in missing_lgs_r if lg}
            lp_verified_src: list[tuple[dict[str, Any], set[int], dict[str, Any], ConcolicTraceV22Result]] = []
            for _sp_v, _es_v, _obs_v, _ci_v in sorted(verified, key=lambda x: len(x[1]), reverse=True):
                if any(((b * 2) in _es_v or (b * 2 + 1) in _es_v) for b in missing_lp_hdrs_r | missing_lp_brs_r):
                    _tr_v = None
                    for _sp_t, _ci_t, _tr_t in traced_specs:
                        if repr(_sp_t) == repr(_sp_v):
                            _tr_v = _tr_t
                            break
                    if _tr_v is None:
                        _tr_v = trace_pe_concolic_v22(
                            pe, rva, size, rec, _ci_v, jcc_rva_to_idx,
                            max_steps=max(sym_max_steps, 6000), enable_sym=True, early_loop_break=32,
                            covered_edges=covered_edges,
                        )
                    lp_verified_src.append((_sp_v, _es_v, _ci_v, _tr_v))
                    if len(lp_verified_src) >= 4:
                        break
            mk_probes_r = 0
            for _sp_lv, _es_lv, _ci_lv, _tr_lv in lp_verified_src[:2]:
                if mk_probes_r >= 12 or (time.monotonic() - t0) >= wall_cap_s + 1.5:
                    break
                for _mk_k_r, _cnt_r in sorted((getattr(_tr_lv, "mock_call_counts", None) or {}).items(), key=lambda x: -x[1]):
                    if _cnt_r < 1:
                        continue
                    for _r_seq in ([1, 1, 0], [0, 0, 1], [1, 0], [0]):
                        if mk_probes_r >= 12 or (time.monotonic() - t0) >= wall_cap_s + 1.5:
                            break
                        _cand_lr = _clone_case_spec_v19(_sp_lv)
                        _mk_d_r = {k_m: dict(v_m) for k_m, v_m in (_cand_lr.get("v9_mk") or _cand_lr.get("v8_mk") or {}).items()}
                        _ent_lr = dict(_mk_d_r.get(_mk_k_r) or {})
                        _ent_lr["r"] = list(_r_seq)
                        _mk_d_r[_mk_k_r] = _ent_lr
                        _cand_lr["v9_mk"] = _mk_d_r
                        _cand_lr.pop("v8_mk", None)
                        if repr(_cand_lr) in seen_sigs:
                            continue
                        mk_probes_r += 1
                        _ok_lr, _, _err_lr = _consider_spec(_cand_lr, require_gain=True)
                        if _err_lr is not None:
                            return [], set(), _err_lr
            _, still_missing_lp_r, _, _, _, _ = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
            if still_missing_lp_r and solves_used < max_solves and (time.monotonic() - t0) < wall_cap_s + 1.5:
                lp_solves_used = 0
                last_ev_by_edge: dict[tuple[int, int], tuple[dict[str, Any], dict[str, Any], ConcolicTraceV22Result, int, bool]] = {}
                for _lpi, (_sp_lv, _es_lv, _ci_lv, _tr_lv) in enumerate(lp_verified_src):
                    if _tr_lv is not None and not _tr_lv.sym_vars and len(_tr_lv.events) > 0:
                        _tr_lv = trace_pe_concolic_v22(
                            pe, rva, size, rec, _ci_lv, jcc_rva_to_idx,
                            max_steps=max(sym_max_steps, 6000), enable_sym=True, early_loop_break=32,
                            covered_edges=covered_edges,
                        )
                    for _ei_r, _ev_r in enumerate(_tr_lv.events):
                        if _ev_r.br_idx not in missing_lp_brs_r or _ev_r.cond_z3 is None:
                            continue
                        _want_e_r = _ev_r.br_idx * 2 + (0 if _ev_r.taken else 1)
                        if _want_e_r in covered_edges:
                            continue
                        last_ev_by_edge[(_lpi, _want_e_r)] = (_sp_lv, _ci_lv, _tr_lv, _ei_r, not _ev_r.taken)
                for (_lpi, _want_e_r), (_sp_lv, _ci_lv, _tr_lv, _ei_r, _tgt_t_r) in last_ev_by_edge.items():
                    if _want_e_r in covered_edges or lp_solves_used >= 24 or solves_used >= max_solves or (time.monotonic() - t0) >= wall_cap_s + 1.5:
                        break
                    _ev_r = _tr_lv.events[_ei_r]
                    _pref_r = [(_ep.cond_z3 if _ep.taken else z3.Not(_ep.cond_z3)) for _ep in _tr_lv.events[:_ei_r] if _ep.cond_z3 is not None]
                    assert _ev_r.cond_z3 is not None
                    _flip_r = _ev_r.cond_z3 if _tgt_t_r else z3.Not(_ev_r.cond_z3)
                    solves_used += 1
                    lp_solves_used += 1
                    _sp_lr = _solve_constraints_v22(
                        _pref_r, [_flip_r], _tr_lv, _sp_lv, _ci_lv,
                        prefer_small=True, timeout_ms=solve_timeout_ms, max_step=_ev_r.step_i,
                    )
                    if _sp_lr is not None and repr(_sp_lr) not in seen_sigs:
                        _c_lr = materialize_v22_case(rec, pe, _sp_lr)
                        _tr_chk_lr = trace_pe_concolic_v22(pe, rva, size, rec, _c_lr, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                        if (not _tr_chk_lr.ok) and _is_mem_fault_v22(_tr_chk_lr.stopped_reason) and _tr_chk_lr.fault is not None and int(_tr_chk_lr.fault[1]) < 0x10000 and lp_solves_used < 24 and solves_used < max_solves:
                            _fvns_r = _collect_var_names([_flip_r])
                            _p_c_r: list[z3.BoolRef] = []
                            for _fvn_r in sorted(_fvns_r):
                                if (_fvn_r.startswith("a|") or _fvn_r.startswith("cr|")) and (_fv_er := _tr_lv.sym_vars.get(_fvn_r)) is not None and _fv_er.size() == 64:
                                    _p_c_r.append(_fv_er == z3.BitVecVal(_REPAIR_PTR_PAGE_BASE, 64))
                            if _p_c_r:
                                solves_used += 1
                                lp_solves_used += 1
                                _alt_lr = _solve_constraints_v22(
                                    _pref_r, [_flip_r] + _p_c_r, _tr_lv, _sp_lv, _ci_lv,
                                    prefer_small=False, timeout_ms=solve_timeout_ms, max_step=_ev_r.step_i,
                                )
                                if _alt_lr is not None:
                                    _rp_alr = list(_alt_lr.get("v15_repair_pages") or [])
                                    if _REPAIR_PTR_PAGE_BASE not in _rp_alr and len(_rp_alr) < 16:
                                        _rp_alr.append(_REPAIR_PTR_PAGE_BASE)
                                        _alt_lr["v15_repair_pages"] = _rp_alr
                                    if repr(_alt_lr) not in seen_sigs:
                                        _sp_lr = _alt_lr
                                        _c_lr = materialize_v22_case(rec, pe, _sp_lr)
                                        _tr_chk_lr = trace_pe_concolic_v22(pe, rva, size, rec, _c_lr, jcc_rva_to_idx, max_steps=15000, enable_sym=False)
                        if _tr_chk_lr.ok:
                            _, _, _err_lr = _consider_spec(_sp_lr, require_gain=True, c_pre=_c_lr)
                            if _err_lr is not None:
                                return [], set(), _err_lr
                        elif not _tr_chk_lr.stopped_reason.startswith(("unmodeled:", "bad_decode")):
                            _, _, _err_lr = _try_repair_spec(_sp_lr, max_hops=8, c_init=_c_lr)
                            if _err_lr is not None:
                                return [], set(), _err_lr
        if (not done_pre_x) and verified and (time.monotonic() - t0) < wall_cap_s:
            tog_pairs_pv: list[tuple[str, int]] = []
            _wh_pv = _extract_v19_wait_loop_mocks(pe, rec)
            if _wh_pv:
                if any(x[3] for x in _wh_pv):
                    tog_pairs_pv.extend([("v16_wait_owm", 1), ("v16_wait_owm", 2), ("v16_wait_owm", 4), ("v16_rw_mode", 2), ("v16_rw_mode", 1)])
                else:
                    tog_pairs_pv.extend([("v16_wait_owm", 1), ("v16_wait_owm", 2)])
            if _has_hash_probe_loop(pe, rec):
                tog_pairs_pv.append(("v16_hash_mask", 1))
            if _extract_v19_embedded_hash_descs(pe, rec):
                tog_pairs_pv.extend([("v19_empty80", 2), ("v19_empty80", 1), ("v19_empty80", 3)])
            if _extract_v19_ptr_eq_hints(pe, rec):
                tog_pairs_pv.append(("v15_ptr_eq", 1))
            if _extract_v19_ptr_span_hints(pe, rec):
                tog_pairs_pv.extend([("v15_ptr_span", 2), ("v15_ptr_span", 1)])
            if tog_pairs_pv:
                top_src_pv = sorted(verified, key=lambda x: len(x[1]), reverse=True)[:2]
                for t_key, t_val in tog_pairs_pv:
                    src_lim = top_src_pv if t_key in ("v16_wait_owm", "v16_rw_mode", "v16_hash_mask", "v19_empty80") else top_src_pv[:1]
                    for sp_t, _, _, _ in src_lim:
                        if (time.monotonic() - t0) >= wall_cap_s:
                            break
                        cand_t = _clone_case_spec_v19(sp_t)
                        if cand_t.get(t_key) == t_val:
                            continue
                        cand_t[t_key] = t_val
                        if repr(cand_t) in seen_sigs:
                            continue
                        _ok_t, _g_t, h_err_t = _consider_spec(cand_t, require_gain=True)
                        if h_err_t is not None:
                            return [], set(), h_err_t
                done_pre_x, _, _, _, _, _ = _compute_v9_cov_target(
                    covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
                )
        if (not done_pre_x) and (time.monotonic() - t0) < wall_cap_s + 3.0:
            _sw_u2, h_err_sw2 = _run_v22_swiss_concrete_patcher(max_probes_sw=32, max_ms=1500.0, enqueue_new=False, wall_grace_s=3.0)
            if h_err_sw2 is not None:
                return [], set(), h_err_sw2
            done_pre_x, _, _, _, _, _ = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
        if (not done_pre_x) and verified and float_flip_rounds < 3 and (time.monotonic() - t0) < wall_cap_s + 1.5:
            float_flip_rounds += 1
            _unlocked_post, h_err_post = _run_v19_float_flip_round(
                max_probes_f=16, max_ms=250.0, allow_repair=True, enqueue_new=False,
            )
            if h_err_post is not None:
                return [], set(), h_err_post
            done_pre_x, _, _, _, _, _ = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
        if (not done_pre_x) and verified and (time.monotonic() - t0) < wall_cap_s + 1.5:
            _sp_nm, _, _, _c_nm = max(verified, key=lambda x: len(x[1]))
            _mks_nm = _c_nm.get("mocks") or []
            _nm_probes = 0
            for _mi_nm, _mk_nm in enumerate(_mks_nm):
                if _nm_probes >= 16 or (time.monotonic() - t0) >= wall_cap_s + 1.5:
                    break
                _rr_nm = list(_mk_nm.ret_rax) if isinstance(_mk_nm.ret_rax, list) else [int(_mk_nm.ret_rax)]
                if not any(int(v) != 0 for v in _rr_nm):
                    continue
                _mk_k_nm = _mock_key(_mi_nm, _mk_nm)
                _cand_nm = _clone_case_spec_v19(_sp_nm)
                _mk_ov_nm = {k: dict(v) for k, v in (_cand_nm.get("v9_mk") or _cand_nm.get("v8_mk") or {}).items()}
                _ent_nm = dict(_mk_ov_nm.get(_mk_k_nm) or {})
                _ent_nm["r"] = [0]
                _mk_ov_nm[_mk_k_nm] = _ent_nm
                _cand_nm["v9_mk"] = _mk_ov_nm
                _cand_nm.pop("v8_mk", None)
                if repr(_cand_nm) in seen_sigs:
                    continue
                _nm_probes += 1
                _ok_nm, _g_nm, _h_err_nm = _consider_spec(_cand_nm, require_gain=True)
                if _h_err_nm is not None:
                    return [], set(), _h_err_nm
            done_pre_x, _, _, _, _, _ = _compute_v9_cov_target(
                covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
            )
        if (not done_pre_x) and verified and fuzz_rounds < 2 and (wall_cap_s + 3.0 - (time.monotonic() - t0)) > 0.5:
            fuzz_rounds += 1
            _unlocked_fz_post, h_err_fz_post = _run_v22_cov_guided_fuzz(
                max_probes_fz=(200 if fuzz_rounds == 1 else 80),
                max_ms=(2500.0 if fuzz_rounds == 1 else 1200.0),
                enqueue_new=False,
                wall_grace_s=3.0,
            )
            if h_err_fz_post is not None:
                return [], set(), h_err_fz_post

        done_f, missing_lp_f, ntc_f, req_f, cov_arms_f, req_arms_f = _compute_v9_cov_target(
            covered_edges, n_br, trap_set, loop_groups, arm_cov_base, n_unique_non_trap_arms, non_trap_arm_slots
        )
        all_obs_f = [o for _, _, o, _ in verified]
        if not verified:
            return [], covered_edges, "no_valid_cases"
        if rk == "void" and not any(o[0] or o[1] for o in all_obs_f):
            return [], covered_edges, "void_no_side_effect"
        if rk != "void" and len({o[2] for o in all_obs_f}) < 2 and not any(o[0] or o[1] for o in all_obs_f):
            return [], covered_edges, "constant_ret_no_effect"
        tot_nt_f = max(0, 2 * n_br - len(trap_set))
        if tot_nt_f < 2:
            if missing_lp_f:
                return [], covered_edges, "missing_loop_iter_or_exit"
            if len(cov_arms_f) < req_arms_f:
                return [], covered_edges, f"low_jtbl_arms:{len(cov_arms_f)}/{req_arms_f}"
            if len(ntc_f) < req_f:
                return [], covered_edges, f"low_cfg_cov:{len(ntc_f)}/{req_f}"
        else:
            min_nt_cov = min(req_f, max(2, (tot_nt_f * 10 + 99) // 100))
            if len(ntc_f) < min_nt_cov:
                return [], covered_edges, f"low_cfg_cov:{len(ntc_f)}/{req_f}"
            if n_unique_non_trap_arms > 0:
                min_sw_cov = min(req_arms_f, max(2, (n_unique_non_trap_arms + 4) // 5))
                if len(cov_arms_f) < min_sw_cov:
                    return [], covered_edges, f"low_jtbl_arms:{len(cov_arms_f)}/{req_arms_f}"

        selected_specs = _select_v9_cases(
            verified, covered_edges, rk, n_br, trap_set, loop_groups, non_trap_arm_slots
        )
        seen_sel_e = {repr(s) for s in selected_specs}
        sel_cov: set[int] = set()
        es_by_sig = {repr(sp): es for sp, es, _obs, _ci in verified}
        for sp_s in selected_specs:
            sel_cov.update(es_by_sig.get(repr(sp_s), ()))
        pinned_entry = 0
        for e_ent in range(min(6, 2 * n_br)):
            if pinned_entry >= 3:
                break
            if e_ent in trap_set or e_ent not in covered_edges or e_ent in sel_cov:
                continue
            cands_ent = [it for it in verified if e_ent in it[1] and repr(it[0]) not in seen_sel_e]
            if cands_ent:
                best_sp, best_es, _, _ = max(
                    cands_ent, key=lambda it: (len(it[1]), 1 if it[2][0] else 0, 1 if it[2][1] else 0)
                )
                seen_sel_e.add(repr(best_sp))
                selected_specs.append(best_sp)
                sel_cov.update(best_es)
                pinned_entry += 1

        final_items = [materialize_v22_case(rec, pe, sp) for sp in selected_specs]
        for c_chk in final_items:
            tr_chk = trace_pe_concolic_v22(
                pe, rva, size, rec, c_chk, jcc_rva_to_idx, max_steps=15000, enable_sym=False,
            )
            if tr_chk.stopped_reason == "fault_write" and tr_chk.fault and 0x100000000 <= tr_chk.fault[1] < get_image_base():
                return [], covered_edges, f"final_aslr_oob_write:{hex(tr_chk.fault[1])}"

        try:
            with make_sb() as sb_fresh:
                sb_fresh.load_coff(coff)
                diff_win64_fast_v2(
                    sb_fresh, coff, rva, sym, final_items,
                    ret_kind=rk, max_ulp=0, timeout_ms=max(250, timeout_ms * 4), stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                )
                max_sel = 22 if non_trap_arm_slots else 18
                if len(selected_specs) < max_sel and (time.monotonic() - t0) < wall_cap_s + 3.0:
                    seen_sel = {repr(s) for s in selected_specs}
                    extra_added = 0
                    for cand_p in _extra_polish_candidates_v19(selected_specs):
                        if len(selected_specs) >= max_sel or extra_added >= 3:
                            break
                        if repr(cand_p) in seen_sel:
                            continue
                        try:
                            c_p = materialize_v22_case(rec, pe, cand_p)
                            tr_p = trace_pe_concolic_v22(
                                pe, rva, size, rec, c_p, jcc_rva_to_idx, max_steps=15000, enable_sym=False,
                            )
                            if tr_p.stopped_reason == "fault_write" and tr_p.fault and 0x100000000 <= tr_p.fault[1] < get_image_base():
                                continue
                            if diff_win64_fast_v2(
                                sb_fresh, coff, rva, sym, [c_p],
                                ret_kind=rk, max_ulp=0, timeout_ms=max(250, timeout_ms * 4), stack_reloc=stk_reloc, reloc_mem=reloc_mem,
                            ) == 1:
                                seen_sel.add(repr(cand_p))
                                selected_specs.append(cand_p)
                                extra_added += 1
                        except Exception:
                            continue
        except Exception as exc:
            return [], covered_edges, f"final_diff_fail:{str(exc)[:180]}"

        return selected_specs, (sel_cov if sel_cov else covered_edges), None

    try:
        return _run_stage2()
    finally:
        _clear_sb_coff_tags(sb_ref[0])
        for _sb_a, _ in aux_sbs.values():
            try:
                _sb_a.__exit__(None, None, None)
            except Exception:
                pass

ConcolicTraceV15Result = ConcolicTraceV22Result

materialize_v23_case = materialize_v22_case
synthesize_v23_concolic_cases = synthesize_v22_concolic_cases
