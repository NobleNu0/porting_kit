"""Static dataflow seed extractor, callee-arity analyzer, and fault-guided SysV seeder."""
from __future__ import annotations

import bisect
import copy
import csv
import random
import sqlite3
import struct
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capstone import CS_ARCH_X86, CS_MODE_64, Cs, CsInsn
from capstone.x86 import (
    X86_OP_IMM,
    X86_OP_MEM,
    X86_OP_REG,
    X86_REG_FS,
    X86_REG_INVALID,
    X86_REG_RBP,
    X86_REG_RIP,
    X86_REG_RSP,
)

from sysvmatch import target as _T
from sysvmatch.elf_obj import K_IMAGE_BASE
from sysvmatch.sandbox_client import (
    K_MAX_MOCK_SLOTS,
    K_MOCK_SLOT_STRIDE,
    K_MOCK_STUB_BASE,
    K_VTBL_SLOT_COUNT,
    K_VTBL_SLOT_START,
    MockCallSpec,
)
from sysvmatch.lifter import _disasm_cfg


K_VTABLE_OFF = 0x014000
K_NODE_BASES_OFF = [0x020000 + i * 0x10000 for i in range(8)]
K_EXTRA_NODE_BASES_OFF = [0x700000 + i * 0x10000 for i in range(56)]
K_NODE0_OFF = K_NODE_BASES_OFF[0] + 0x1000
K_NODE1_OFF = K_NODE_BASES_OFF[1] + 0x1000
K_NODE2_OFF = K_NODE_BASES_OFF[2] + 0x1000
K_LEAF_BASE_OFF = 0x0A0000
K_TERM_BASE_OFF = 0x0B0000

_REG_ORDER = (
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
_REG_TO_FAULT_IDX = {r: i for i, r in enumerate(_REG_ORDER)}
_FDE_RANGES: tuple[list[int], list[int]] | None = None
_RELOC_OFFSETS: set[int] | None = None
_RELOC_TEXT_ADDENDS: dict[int, int] | None = None

_CS = Cs(CS_ARCH_X86, CS_MODE_64)
_CS.detail = True

_COND_JCC = frozenset({
    "ja", "jae", "jb", "jbe", "je", "jg", "jge", "jl", "jle",
    "jne", "jno", "jnp", "jns", "jo", "jp", "js",
})

_GPR_CANON = {
    "al": ("rax", 1), "ah": ("rax", 1), "ax": ("rax", 2), "eax": ("rax", 4), "rax": ("rax", 8),
    "bl": ("rbx", 1), "bh": ("rbx", 1), "bx": ("rbx", 2), "ebx": ("rbx", 4), "rbx": ("rbx", 8),
    "cl": ("rcx", 1), "ch": ("rcx", 1), "cx": ("rcx", 2), "ecx": ("rcx", 4), "rcx": ("rcx", 8),
    "dl": ("rdx", 1), "dh": ("rdx", 1), "dx": ("rdx", 2), "edx": ("rdx", 4), "rdx": ("rdx", 8),
    "sil": ("rsi", 1), "si": ("rsi", 2), "esi": ("rsi", 4), "rsi": ("rsi", 8),
    "dil": ("rdi", 1), "di": ("rdi", 2), "edi": ("rdi", 4), "rdi": ("rdi", 8),
    "bpl": ("rbp", 1), "bp": ("rbp", 2), "ebp": ("rbp", 4), "rbp": ("rbp", 8),
    "spl": ("rsp", 1), "sp": ("rsp", 2), "esp": ("rsp", 4), "rsp": ("rsp", 8),
    "r8b": ("r8", 1), "r8w": ("r8", 2), "r8d": ("r8", 4), "r8": ("r8", 8),
    "r9b": ("r9", 1), "r9w": ("r9", 2), "r9d": ("r9", 4), "r9": ("r9", 8),
    "r10b": ("r10", 1), "r10w": ("r10", 2), "r10d": ("r10", 4), "r10": ("r10", 8),
    "r11b": ("r11", 1), "r11w": ("r11", 2), "r11d": ("r11", 4), "r11": ("r11", 8),
    "r12b": ("r12", 1), "r12w": ("r12", 2), "r12d": ("r12", 4), "r12": ("r12", 8),
    "r13b": ("r13", 1), "r13w": ("r13", 2), "r13d": ("r13", 4), "r13": ("r13", 8),
    "r14b": ("r14", 1), "r14w": ("r14", 2), "r14d": ("r14", 4), "r14": ("r14", 8),
    "r15b": ("r15", 1), "r15w": ("r15", 2), "r15d": ("r15", 4), "r15": ("r15", 8),
}

_SYSV_ARG_TO_IDX = {"rdi": 0, "rsi": 1, "rdx": 2, "rcx": 3, "r8": 4, "r9": 5}
_VOLATILE_GPRS = frozenset({"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"})

_FP_MEM_MNEMS = frozenset({
    "movss", "vmovss", "movsd", "vmovsd",
    "movaps", "vmovaps", "movups", "vmovups",
    "movapd", "vmovapd", "movupd", "vmovupd",
    "movlps", "vmovlps", "movhps", "vmovhps",
    "movlpd", "vmovlpd", "movhpd", "vmovhpd",
    "movddup", "vmovddup", "movsldup", "vmovsldup", "movshdup", "vmovshdup",
    "vbroadcastss", "vbroadcastsd", "vmovntdqa", "movntdqa",
    "ucomiss", "vucomiss", "comiss", "vcomiss",
    "ucomisd", "vucomisd", "comisd", "vcomisd",
    "addss", "vaddss", "subss", "vsubss", "mulss", "vmulss", "divss", "vdivss",
    "minss", "vminss", "maxss", "vmaxss", "sqrtss", "vsqrtss",
    "addsd", "vaddsd", "subsd", "vsubsd", "mulsd", "vmulsd", "divsd", "vdivsd",
    "minsd", "vminsd", "maxsd", "vmaxsd", "sqrtsd", "vsqrtsd",
    "addps", "vaddps", "subps", "vsubps", "mulps", "vmulps", "divps", "vdivps",
    "minps", "vminps", "maxps", "vmaxps", "sqrtps", "vsqrtps",
    "rcpps", "vrcpps", "rsqrtps", "vrsqrtps", "dpps", "vdpps",
    "haddps", "vhaddps", "hsubps", "vhsubps",
    "addpd", "vaddpd", "subpd", "vsubpd", "mulpd", "vmulpd", "divpd", "vdivpd",
    "minpd", "vminpd", "maxpd", "vmaxpd",
    "cvtsi2ss", "vcvtsi2ss", "cvtsi2sd", "vcvtsi2sd",
    "cvtsd2ss", "vcvtsd2ss", "cvtss2sd", "vcvtss2sd",
    "vfmadd132ps", "vfmadd213ps", "vfmadd231ps",
    "vfmadd132ss", "vfmadd213ss", "vfmadd231ss",
    "vfmsub132ps", "vfmsub213ps", "vfmsub231ps",
    "vfnmadd132ps", "vfnmadd213ps", "vfnmadd231ps",
})

_KNOWN_PLT_ARITIES: dict[str, tuple[int, int]] = {
    "__cxa_guard_acquire": (0x01, 0x00),
    "__cxa_guard_release": (0x01, 0x00),
    "__cxa_guard_abort": (0x01, 0x00),
    "__cxa_atexit": (0x07, 0x00),
    "__cxa_begin_catch": (0x01, 0x00),
    "__cxa_end_catch": (0x00, 0x00),
    "_Znwm": (0x01, 0x00),
    "_Znam": (0x01, 0x00),
    "_ZdlPv": (0x01, 0x00),
    "_ZdaPv": (0x01, 0x00),
    "malloc": (0x01, 0x00),
    "calloc": (0x03, 0x00),
    "realloc": (0x03, 0x00),
    "free": (0x01, 0x00),
    "memcpy": (0x07, 0x00),
    "memmove": (0x07, 0x00),
    "memset": (0x07, 0x00),
    "memcmp": (0x07, 0x00),
    "strlen": (0x01, 0x00),
    "wcslen": (0x01, 0x00),
    "strcmp": (0x03, 0x00),
    "wcscmp": (0x03, 0x00),
    "strncmp": (0x07, 0x00),
    "strcpy": (0x03, 0x00),
    "strncpy": (0x07, 0x00),
    "strchr": (0x03, 0x00),
    "strrchr": (0x03, 0x00),
    "strstr": (0x03, 0x00),
    "strcasecmp": (0x03, 0x00),
    "strncasecmp": (0x07, 0x00),
    "pthread_mutex_lock": (0x01, 0x00),
    "pthread_mutex_unlock": (0x01, 0x00),
    "pthread_mutex_init": (0x03, 0x00),
    "pthread_mutex_destroy": (0x01, 0x00),
    "pthread_mutexattr_init": (0x01, 0x00),
    "pthread_mutexattr_settype": (0x03, 0x00),
    "scePthreadMutexLock": (0x01, 0x00),
    "scePthreadMutexUnlock": (0x01, 0x00),
    "scePthreadMutexDestroy": (0x01, 0x00),
    "scePthreadMutexInit": (0x07, 0x00),
    "atan2": (0x00, 0x03),
    "atan2f": (0x00, 0x03),
    "fmod": (0x00, 0x03),
    "fmodf": (0x00, 0x03),
    "powf": (0x00, 0x03),
    "sinf": (0x00, 0x01),
    "cosf": (0x00, 0x01),
    "tanf": (0x00, 0x01),
    "acosf": (0x00, 0x01),
    "asinf": (0x00, 0x01),
    "floorf": (0x00, 0x01),
    "ceilf": (0x00, 0x01),
    "fabs": (0x00, 0x01),
    "_Assert": (0x0F, 0x00),
}

_PLT_NAME_CACHE: dict[int, str] | None = None
_ARITY_CACHE: dict[int, tuple[int, int]] = {}


def _load_plt_names() -> dict[int, str]:
    global _PLT_NAME_CACHE
    if _PLT_NAME_CACHE is not None:
        return _PLT_NAME_CACHE
    mp: dict[int, str] = {}
    plt_csv = _T.get_target().plt_csv
    if plt_csv is not None and plt_csv.exists():
        with plt_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                va = int(row["plt_va"], 16)
                mp[va] = row["resolved_name"]
    _PLT_NAME_CACHE = mp
    return mp


def _in_rw_mem(rva: int) -> bool:
    """Inside the writable PT_LOAD including .bss."""
    lo, _file_end, mem_end = _T.layout().rw_segment
    return lo <= rva < mem_end


def _is_writable_rva(rva: int) -> bool:
    # Restrict unconditional global seeding strictly to .data and .bss; never overwrite .got/.got.plt!
    return _T.layout().is_writable_seed(rva)


def _get_reloc_offsets(elf_bytes: bytes) -> set[int]:
    global _RELOC_OFFSETS, _RELOC_TEXT_ADDENDS
    if _RELOC_OFFSETS is not None:
        return _RELOC_OFFSETS
    offs: set[int] = set()
    t_adds: dict[int, int] = {}
    try:
        e_phoff = struct.unpack_from("<Q", elf_bytes, 32)[0]
        e_phent = struct.unpack_from("<H", elf_bytes, 54)[0]
        e_phnum = struct.unpack_from("<H", elf_bytes, 56)[0]
        dyn_off = dyn_sz = dynlib_off = 0
        for i in range(e_phnum):
            o = e_phoff + i * e_phent
            pt, _, poff, _, _, pfsz, _, _ = struct.unpack_from("<IIQQQQQQ", elf_bytes, o)
            if pt == 2:
                dyn_off, dyn_sz = poff, pfsz
            elif pt == 0x61000000:
                dynlib_off = poff
        rela_off = rela_sz = 0
        for pos in range(dyn_off, dyn_off + dyn_sz, 16):
            tag, val = struct.unpack_from("<QQ", elf_bytes, pos)
            if tag == 0:
                break
            if tag == 0x6100002F:
                rela_off = val
            elif tag == 0x61000031:
                rela_sz = val
        for i in range(rela_sz // 24):
            r_off, _r_info, r_add = struct.unpack_from("<QQq", elf_bytes, dynlib_off + rela_off + i * 24)
            offs.add(r_off)
            if _T.layout().is_code_ptr(r_add):
                t_adds[r_off] = r_add
    except Exception:
        pass
    _RELOC_OFFSETS = offs
    _RELOC_TEXT_ADDENDS = t_adds
    return offs


def _get_reloc_text_addends(elf_bytes: bytes | None) -> dict[int, int]:
    if _RELOC_TEXT_ADDENDS is None and elf_bytes is not None:
        _get_reloc_offsets(elf_bytes)
    return _RELOC_TEXT_ADDENDS or {}


def _is_seedable_global_rva(rva: int, elf_bytes: bytes | None = None, va_to_off_fn=None) -> bool:
    if _is_writable_rva(rva):
        return True
    if _T.layout().in_relro_seed(rva) and elf_bytes is not None and va_to_off_fn is not None:
        if rva in _get_reloc_offsets(elf_bytes):
            return False
        fo = va_to_off_fn(rva)
        if fo is not None and fo + 8 <= len(elf_bytes):
            return elf_bytes[fo : fo + 8] == b"\x00" * 8
        return True
    return False


def lookup_func_range(rva: int) -> tuple[int, int] | None:
    """Return `(va, end_va)` of the FDE containing `rva`, if known in binary_index.sqlite."""
    global _FDE_RANGES
    if _FDE_RANGES is None:
        vas: list[int] = []
        ends: list[int] = []
        if _T.db_path().exists():
            try:
                conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
                for v, e in conn.execute("SELECT va, end_va FROM functions ORDER BY va ASC"):
                    vas.append(v)
                    ends.append(e)
                conn.close()
            except Exception:
                pass
        _FDE_RANGES = (vas, ends)
    vas, ends = _FDE_RANGES
    if not vas:
        return None
    idx = bisect.bisect_right(vas, rva) - 1
    if idx >= 0 and vas[idx] <= rva < ends[idx]:
        return vas[idx], ends[idx]
    return None


def estimate_callee_arity(
    target_rva: int,
    elf_bytes: bytes,
    va_to_off_fn,
    caller_hint: tuple[int, int] = (0x3F, 0xFF),
) -> tuple[int, int]:
    """Estimate live-in `(int_arg_mask, xmm_arg_mask)` for a direct callee in SysV-AMD64."""
    plt_names = _load_plt_names()
    if target_rva in plt_names:
        name = plt_names[target_rva]
        if name in _KNOWN_PLT_ARITIES:
            return _KNOWN_PLT_ARITIES[name]
        # Conservative fallback for other resolved PLT stubs
        return caller_hint

    if target_rva in _ARITY_CACHE:
        return _ARITY_CACHE[target_rva]

    foff = va_to_off_fn(target_rva)
    if foff is None or foff < 0 or foff + 16 > len(elf_bytes):
        return caller_hint

    code = elf_bytes[foff : min(len(elf_bytes), foff + 256)]
    insns = list(_CS.disasm(code, target_rva))
    if not insns:
        return caller_hint

    # Single-instruction direct/indirect thunk forwarding all live args
    if len(insns) >= 1 and insns[0].mnemonic == "jmp":
        if insns[0].operands and insns[0].operands[0].type == X86_OP_IMM:
            tgt = insns[0].operands[0].imm
            if tgt in plt_names and plt_names[tgt] in _KNOWN_PLT_ARITIES:
                res = _KNOWN_PLT_ARITIES[plt_names[tgt]]
                _ARITY_CACHE[target_rva] = res
                return res
        _ARITY_CACHE[target_rva] = caller_hint
        return caller_hint

    written_gprs: set[str] = set()
    live_in_imask = 0
    written_xmms: set[int] = set()
    live_in_xmask = 0
    sp_rel = 0

    for insn in insns[:48]:
        mn = insn.mnemonic
        ops = insn.operands
        if mn == "push":
            sp_rel -= 8
            if ops and ops[0].type == X86_OP_REG:
                rn = insn.reg_name(ops[0].reg)
                if rn in _GPR_CANON:
                    cg = _GPR_CANON[rn][0]
                    if cg in _SYSV_ARG_TO_IDX and cg not in written_gprs:
                        live_in_imask |= 1 << _SYSV_ARG_TO_IDX[cg]
            continue
        if mn == "pop":
            sp_rel += 8
            if ops and ops[0].type == X86_OP_REG:
                rn = insn.reg_name(ops[0].reg)
                if rn in _GPR_CANON:
                    written_gprs.add(_GPR_CANON[rn][0])
            continue
        if mn in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RSP and ops[1].type == X86_OP_IMM:
            sp_rel += (-ops[1].imm if mn == "sub" else ops[1].imm)
            continue

        # Identify read vs write operands carefully
        is_pure_read_ins = mn in ("cmp", "test", "bt", "ucomiss", "vucomiss", "ucomisd", "vucomisd", "comiss", "comisd", "vcomiss", "vcomisd", "vptest", "ptest")
        is_rmw = len(ops) >= 2 and mn in ("add", "sub", "adc", "sbb", "and", "or", "xor", "imul", "shl", "sal", "shr", "sar", "rol", "ror")
        is_self_xor = (
            mn in ("xor", "vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
            and len(ops) >= 2
            and ops[-1].type == X86_OP_REG
            and ops[-2].type == X86_OP_REG
            and ops[-1].reg == ops[-2].reg
        )

        # Record reads
        if not is_self_xor:
            read_start = 0 if (is_pure_read_ins or is_rmw or (ops and ops[0].type == X86_OP_MEM)) else 1
            for oi, op in enumerate(ops):
                if oi >= read_start or op.type == X86_OP_MEM:
                    if op.type == X86_OP_REG:
                        rn = insn.reg_name(op.reg)
                        if rn in _GPR_CANON:
                            cg = _GPR_CANON[rn][0]
                            if cg in _SYSV_ARG_TO_IDX and cg not in written_gprs:
                                live_in_imask |= 1 << _SYSV_ARG_TO_IDX[cg]
                        elif (rn.startswith("xmm") or rn.startswith("ymm")) and rn[3:].isdigit():
                            xi = int(rn[3:])
                            if xi < 8 and xi not in written_xmms:
                                live_in_xmask |= 1 << xi
                    elif op.type == X86_OP_MEM:
                        if op.mem.base == X86_REG_RSP:
                            caller_off = sp_rel + op.mem.disp
                            if 8 <= caller_off <= 128 and (caller_off % 8) == 0:
                                live_in_imask |= 1 << (6 + (caller_off - 8) // 8)
                        for mr in (op.mem.base, op.mem.index):
                            if mr != X86_REG_INVALID:
                                rn = insn.reg_name(mr)
                                if rn in _GPR_CANON:
                                    cg = _GPR_CANON[rn][0]
                                    if cg in _SYSV_ARG_TO_IDX and cg not in written_gprs:
                                        live_in_imask |= 1 << _SYSV_ARG_TO_IDX[cg]

        # Record writes
        if not is_pure_read_ins and ops and ops[0].type == X86_OP_REG:
            rn = insn.reg_name(ops[0].reg)
            if rn in _GPR_CANON:
                written_gprs.add(_GPR_CANON[rn][0])
            elif (rn.startswith("xmm") or rn.startswith("ymm")) and rn[3:].isdigit():
                written_xmms.add(int(rn[3:]))

        if mn == "call":
            # Direct/indirect call could consume remaining live-through caller args!
            if ops and ops[0].type == X86_OP_IMM:
                # Recurse 1 ply max for PLT thunks, else add non-written arg regs conservatively
                sub_tgt = ops[0].imm
                if sub_tgt in plt_names and plt_names[sub_tgt] in _KNOWN_PLT_ARITIES:
                    si, sx = _KNOWN_PLT_ARITIES[plt_names[sub_tgt]]
                    for b in range(6):
                        if (si & (1 << b)) and ("rdi", "rsi", "rdx", "rcx", "r8", "r9")[b] not in written_gprs:
                            live_in_imask |= 1 << b
                    for b in range(8):
                        if (sx & (1 << b)) and b not in written_xmms:
                            live_in_xmask |= 1 << b
                else:
                    for b, g in enumerate(("rdi", "rsi", "rdx", "rcx", "r8", "r9")):
                        if g not in written_gprs and (caller_hint[0] & (1 << b)):
                            live_in_imask |= 1 << b
                    for b in range(8):
                        if b not in written_xmms and (caller_hint[1] & (1 << b)):
                            live_in_xmask |= 1 << b
            else:
                for b, g in enumerate(("rdi", "rsi", "rdx", "rcx", "r8", "r9")):
                    if g not in written_gprs and (caller_hint[0] & (1 << b)):
                        live_in_imask |= 1 << b
            break
        if mn == "ret" or (mn == "jmp" and ops and ops[0].type == X86_OP_IMM and not (target_rva <= ops[0].imm < target_rva + 256)):
            if mn == "jmp":
                for b, g in enumerate(("rdi", "rsi", "rdx", "rcx", "r8", "r9")):
                    if g not in written_gprs and (caller_hint[0] & (1 << b)):
                        live_in_imask |= 1 << b
            break

    res = (live_in_imask, live_in_xmask)
    _ARITY_CACHE[target_rva] = res
    return res


@dataclass
class ExtractedSeeds:
    deref_args: dict[int, tuple[int, int]] = field(default_factory=dict)
    uncond_deref_args: set[int] = field(default_factory=set)
    scalar_args: set[int] = field(default_factory=set)
    ptr_offs: set[tuple[int, int]] = field(default_factory=set)
    node_ptr_offs: set[int] = field(default_factory=set)
    node_self_links: set[int] = field(default_factory=set)
    float_offs: dict[tuple[int, int], int] = field(default_factory=dict)
    node_float_offs: dict[int, int] = field(default_factory=dict)
    scalar_offs: dict[tuple[int, int], int] = field(default_factory=dict)
    node_scalar_offs: dict[int, int] = field(default_factory=dict)
    ptr_globals: set[int] = field(default_factory=set)
    vtable_globals: set[int] = field(default_factory=set)
    read_globals: dict[int, int] = field(default_factory=dict)
    tls_tpoffs: set[int] = field(default_factory=set)
    arg_cmps: dict[int, list[int]] = field(default_factory=dict)
    mem_cmps: dict[tuple[int, int, int], list[int]] = field(default_factory=dict)
    node_cmps: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    global_cmps: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    call_flips: dict[int, tuple[bool, list[Any]]] = field(default_factory=dict)
    call_ptr_rets: set[int] = field(default_factory=set)
    dynamic_mocks: set[int] = field(default_factory=set)
    out_ptr_calls: dict[int, int] = field(default_factory=dict)
    fp_consts: list[float] = field(default_factory=list)
    has_icall: bool = False
    has_fp_mem: bool = False
    sentinel_lists: list[tuple[int, int, int]] = field(default_factory=list)
    ro_vtables: set[int] = field(default_factory=set)
    ptr_ranges: list[tuple[int, int, int]] = field(default_factory=list)
    has_cyclic_node_list: bool = False
    node_list_adj: int = 0
    has_neg1_sentinel: bool = False
    has_cxa_guard: bool = False
    xmm_ret_callees: set[int] = field(default_factory=set)
    xmm2_ret_callees: set[int] = field(default_factory=set)


def extract_sysv_seeds(
    va: int,
    code: bytes,
    elf_bytes: bytes,
    va_to_off_fn,
) -> ExtractedSeeds:
    """Static dataflow seed extractor for PS4 SysV-AMD64 functions."""
    seeds = ExtractedSeeds()
    insns, _jts, _blk, dec_ok = _disasm_cfg(code, va, elf_bytes, va_to_off_fn)
    if not dec_ok or not insns:
        insns = list(_CS.disasm(code, va))
    if not insns:
        return seeds
    end_va = va + len(code)

    # Partition into basic blocks for simple forward origin flow
    starts = {va}
    for i, ins in enumerate(insns):
        m = ins.mnemonic
        if m == "jmp" or m in _COND_JCC:
            if ins.operands and ins.operands[0].type == X86_OP_IMM:
                t = ins.operands[0].imm
                if va <= t < end_va:
                    starts.add(t)
            if m in _COND_JCC and i + 1 < len(insns):
                starts.add(insns[i + 1].address)
        elif m == "ret" and i + 1 < len(insns):
            starts.add(insns[i + 1].address)

    sorted_starts = sorted(starts)
    bb_insns: dict[int, list[CsInsn]] = {}
    bb_succs: dict[int, list[int]] = {}
    for bi, bs in enumerate(sorted_starts):
        nxt_bs = sorted_starts[bi + 1] if bi + 1 < len(sorted_starts) else end_va
        lst = [ins for ins in insns if bs <= ins.address < nxt_bs]
        bb_insns[bs] = lst
        succs: list[int] = []
        if lst:
            last = lst[-1]
            lm = last.mnemonic
            if lm == "jmp":
                if last.operands and last.operands[0].type == X86_OP_IMM and last.operands[0].imm in starts:
                    succs.append(last.operands[0].imm)
            elif lm in _COND_JCC:
                if last.operands and last.operands[0].type == X86_OP_IMM and last.operands[0].imm in starts:
                    succs.append(last.operands[0].imm)
                if bi + 1 < len(sorted_starts):
                    succs.append(sorted_starts[bi + 1])
            elif lm not in ("ret", "int3", "ud2"):
                if bi + 1 < len(sorted_starts):
                    succs.append(sorted_starts[bi + 1])
        bb_succs[bs] = succs

    def _record_deref(ai: int, d: int, w: int, in_entry_pre_jcc: bool) -> None:
        if -0x20000 <= d <= 0xC0000:
            lo, hi = seeds.deref_args.get(ai, (d, d + w))
            seeds.deref_args[ai] = (min(lo, d), max(hi, d + w))
            if in_entry_pre_jcc:
                seeds.uncond_deref_args.add(ai)

    def _deref_base(bo: tuple[Any, ...] | None, disp: int, w: int, in_entry_pre_jcc: bool) -> tuple[str, int, int] | None:
        if bo is None:
            return None
        tag = bo[0]
        if tag == "arg":
            _record_deref(bo[1], disp, w, in_entry_pre_jcc)
            return ("arg", bo[1], disp)
        if tag == "arg_off":
            _record_deref(bo[1], bo[2] + disp, w, in_entry_pre_jcc)
            return ("arg", bo[1], bo[2] + disp)
        if tag == "node":
            seeds.ptr_offs.add((bo[1], bo[2]))
            return ("node", 0, disp)
        if tag == "node_off":
            seeds.ptr_offs.add((bo[1], bo[2]))
            return ("node", 0, bo[3] + disp)
        if tag == "node2":
            seeds.node_ptr_offs.add(bo[1])
            return ("node", 0, disp)
        if tag == "call_ret":
            seeds.call_ptr_rets.add(bo[1])
            return ("node", 0, disp)
        if tag == "global" and bo[2] == 8:
            if _is_seedable_global_rva(bo[1], elf_bytes, va_to_off_fn):
                seeds.ptr_globals.add(bo[1])
                return ("node", 0, disp)
            return None
        if tag == "global_addr":
            eff_rva = bo[1] + disp
            if _is_seedable_global_rva(eff_rva, elf_bytes, va_to_off_fn):
                seeds.read_globals.setdefault(eff_rva, max(1, min(8, w)))
                if w == 8:
                    seeds.ptr_globals.add(eff_rva)
                return ("node", 0, disp)
            return None
        if tag == "tls_ptr":
            seeds.tls_tpoffs.add(bo[1])
            return ("node", 0, disp)
        return None

    init_regs: dict[str, tuple[Any, ...]] = {
        "rdi": ("arg", 0), "rsi": ("arg", 1), "rdx": ("arg", 2),
        "rcx": ("arg", 3), "r8": ("arg", 4), "r9": ("arg", 5),
    }
    in_states: dict[int, dict[str, tuple[Any, ...]]] = {va: dict(init_regs)}
    in_stk: dict[int, dict[int, tuple[Any, ...]]] = {va: {}}
    q: deque[tuple[int, int]] = deque([(va, 0)])
    visits: dict[int, int] = {}

    while q:
        bs, sp_rel = q.popleft()
        vc = visits.get(bs, 0)
        if vc >= 2:
            continue
        visits[bs] = vc + 1
        regs = dict(in_states.get(bs, {}))
        stk = dict(in_stk.get(bs, {}))
        cur_sp = sp_rel
        lst = bb_insns.get(bs, [])
        seen_branch_in_entry = (bs != va)

        for idx_i, ins in enumerate(lst):
            m = ins.mnemonic
            ops = ins.operands
            if m in _COND_JCC:
                seen_branch_in_entry = True

            if m == "push":
                cur_sp -= 8
                if ops and ops[0].type == X86_OP_REG:
                    rn = ins.reg_name(ops[0].reg)
                    if rn in _GPR_CANON and _GPR_CANON[rn][0] in regs:
                        stk[cur_sp] = regs[_GPR_CANON[rn][0]]
                continue
            if m == "pop":
                if ops and ops[0].type == X86_OP_REG:
                    rn = ins.reg_name(ops[0].reg)
                    if rn in _GPR_CANON:
                        cg = _GPR_CANON[rn][0]
                        if cur_sp in stk:
                            regs[cg] = stk[cur_sp]
                        else:
                            regs.pop(cg, None)
                cur_sp += 8
                continue
            if m in ("sub", "add") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RSP and ops[1].type == X86_OP_IMM:
                cur_sp += (-ops[1].imm if m == "sub" else ops[1].imm)
                continue

            if m in ("call", "jmp") and ops and ops[0].type != X86_OP_IMM:
                seeds.has_icall = True
                if ops[0].type == X86_OP_MEM and ops[0].mem.base != X86_REG_INVALID:
                    ic_bg = _GPR_CANON.get(ins.reg_name(ops[0].mem.base), (None,))[0]
                    ic_bo = regs.get(ic_bg) if ic_bg else None
                    if ic_bo is not None and ic_bo[0] in ("global", "global_addr"):
                        grva = ic_bo[1]
                        if _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn):
                            seeds.vtable_globals.add(grva)
                            seeds.ptr_globals.discard(grva)

            # Detect scalar / index / narrow integer arguments before dataflow overwrites
            _is_self_xor = (
                m in ("xor", "vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                and len(ops) >= 2
                and ops[-1].type == X86_OP_REG
                and ops[-2].type == X86_OP_REG
                and ops[-1].reg == ops[-2].reg
            )
            _is_pure_read = m in ("cmp", "test", "bt")
            _is_rmw = len(ops) >= 2 and m in (
                "add", "sub", "adc", "sbb", "and", "or", "xor", "imul", "shl", "sal", "shr", "sar", "rol", "ror"
            )
            _is_scalar_op = m in ("and", "shr", "shl", "sar", "imul", "mul", "idiv", "div")
            if not _is_self_xor and ops:
                _read_start = 0 if (_is_pure_read or _is_rmw or ops[0].type == X86_OP_MEM) else 1
                for _oi, _op in enumerate(ops):
                    if _op.type == X86_OP_REG and _oi >= _read_start:
                        _cg = _GPR_CANON.get(ins.reg_name(_op.reg), (None,))[0]
                        _orig = regs.get(_cg) if _cg else None
                        if _orig is not None and _orig[0] == "arg":
                            if _op.size in (1, 2, 4) or _is_scalar_op:
                                seeds.scalar_args.add(_orig[1])
                    elif _op.type == X86_OP_MEM and _op.mem.index != X86_REG_INVALID and _op.mem.base != X86_REG_INVALID:
                        _ig = _GPR_CANON.get(ins.reg_name(_op.mem.index), (None,))[0]
                        _iorig = regs.get(_ig) if _ig else None
                        if _iorig is not None and _iorig[0] == "arg":
                            seeds.scalar_args.add(_iorig[1])

            # Record memory dereferences (except lea)
            if m != "lea":
                for op in ops:
                    if op.type == X86_OP_MEM:
                        w = max(1, min(16, int(op.size or 8)))
                        if op.mem.segment == X86_REG_FS:
                            continue
                        if op.mem.base == X86_REG_RIP:
                            grva = ins.address + ins.size + op.mem.disp
                            if _is_writable_rva(grva):
                                seeds.read_globals.setdefault(grva, max(1, min(8, w)))
                            elif m in _FP_MEM_MNEMS and w in (4, 8):
                                fo = va_to_off_fn(grva)
                                if fo is not None and fo + w <= len(elf_bytes):
                                    fv = struct.unpack_from("<d" if w == 8 else "<f", elf_bytes, fo)[0]
                                    if fv == fv and abs(fv) < 1e7 and fv not in seeds.fp_consts and len(seeds.fp_consts) < 8:
                                        seeds.fp_consts.append(float(fv))
                        elif op.mem.base != X86_REG_INVALID:
                            bg = _GPR_CANON.get(ins.reg_name(op.mem.base), (None,))[0]
                            if bg and bg in regs:
                                bo_m = regs[bg]
                                if bo_m[0] == "tls_base":
                                    seeds.tls_tpoffs.add(0)
                                else:
                                    loc = _deref_base(bo_m, op.mem.disp, w, not seen_branch_in_entry)
                                    if loc is not None and m in _FP_MEM_MNEMS:
                                        seeds.has_fp_mem = True
                                        fw = 16 if w == 16 else max(4, min(8, w))
                                        if loc[0] == "arg":
                                            seeds.float_offs[(loc[1], loc[2])] = fw
                                        else:
                                            seeds.node_float_offs[loc[2]] = fw

            # Detect intrusive doubly-linked sentinel ring checks, std::vector [begin, end] ranges, and cyclic node lists
            if m == "cmp" and len(ops) == 2 and ops[0].type == X86_OP_REG:
                cg0 = _GPR_CANON.get(ins.reg_name(ops[0].reg), (None,))[0]
                o0 = regs.get(cg0) if cg0 else None
                if ops[1].type == X86_OP_REG:
                    cg1 = _GPR_CANON.get(ins.reg_name(ops[1].reg), (None,))[0]
                    o1 = regs.get(cg1) if cg1 else None
                    pair = None
                    if o0 and o1:
                        if o0[0] == "arg_off" and o1[0] == "node" and o0[1] == o1[1]:
                            pair = (o0[1], o0[2], o1[2])
                        elif o1[0] == "arg_off" and o0[0] == "node" and o1[1] == o0[1]:
                            pair = (o1[1], o1[2], o0[2])
                        elif o0[0] == "node" and o1[0] == "node" and o0[1] == o1[1] and abs(o0[2] - o1[2]) == 8:
                            beg, end = min(o0[2], o1[2]), max(o0[2], o1[2])
                            seeds.deref_args.setdefault(o0[1], (0, max(0x80, end + 8)))
                            if (o0[1], beg, end) not in seeds.ptr_ranges:
                                seeds.ptr_ranges.append((o0[1], beg, end))
                        elif (o0[0] == "node2" and o1[0] == "node") or (o1[0] == "node2" and o0[0] == "node"):
                            seeds.has_cyclic_node_list = True
                    if pair is not None and abs(pair[2] - pair[1]) <= 16:
                        seeds.deref_args.setdefault(pair[0], (0, max(0x80, pair[2] + 16)))
                        if pair not in seeds.sentinel_lists and len(seeds.sentinel_lists) < 8:
                            seeds.sentinel_lists.append(pair)
                elif ops[1].type == X86_OP_MEM and o0 is not None and ops[1].mem.base != X86_REG_INVALID:
                    bg1 = _GPR_CANON.get(ins.reg_name(ops[1].mem.base), (None,))[0]
                    bo1 = regs.get(bg1) if bg1 else None
                    if o0[0] == "node" and bo1 is not None and bo1[0] in ("arg", "arg_off"):
                        ai_r = bo1[1]
                        end_d = ops[1].mem.disp + (bo1[2] if bo1[0] == "arg_off" else 0)
                        if ai_r == o0[1] and abs(end_d - o0[2]) == 8:
                            beg, end = min(o0[2], end_d), max(o0[2], end_d)
                            seeds.deref_args.setdefault(ai_r, (0, max(0x80, end + 8)))
                            if (ai_r, beg, end) not in seeds.ptr_ranges:
                                seeds.ptr_ranges.append((ai_r, beg, end))

            # Record cmp / test immediate hints
            if m in ("cmp", "test") and len(ops) == 2 and ops[1].type == X86_OP_IMM:
                w = max(1, min(8, int(ops[0].size or 4)))
                mask = (1 << (w * 8)) - 1
                u = ops[1].imm & mask
                if m == "cmp" and u == mask and w >= 4:
                    seeds.has_neg1_sentinel = True
                cvals = [0, u, (~u) & mask] if m == "test" else [u, (u - 1) & mask, (u + 1) & mask]
                op0 = ops[0]
                if op0.type == X86_OP_REG:
                    cg = _GPR_CANON.get(ins.reg_name(op0.reg), (None,))[0]
                    orig = regs.get(cg) if cg else None
                    xform_ops: tuple[tuple[str, int], ...] = ()
                    if orig is not None and orig[0] == "xform":
                        orig, xform_ops = orig[1], orig[2]
                    if orig is not None:
                        eff_vals = list(cvals)
                        if xform_ops:
                            inv_vals: list[int] = []
                            for cv in eff_vals:
                                v = cv
                                for xm, ximm in reversed(xform_ops):
                                    if xm == "shr":
                                        v = (v << (ximm & 31)) & 0xFFFFFFFFFFFFFFFF
                                    elif xm == "shl":
                                        v = v >> (ximm & 31)
                                    elif xm == "and":
                                        v = v & ximm
                                    elif xm == "sub":
                                        v = (v + ximm) & 0xFFFFFFFFFFFFFFFF
                                    elif xm == "add":
                                        v = (v - ximm) & 0xFFFFFFFFFFFFFFFF
                                inv_vals.append(v)
                            eff_vals = inv_vals
                        if orig[0] == "arg":
                            vs = seeds.arg_cmps.setdefault(orig[1], [])
                            for v in eff_vals:
                                if v not in vs and len(vs) < 8:
                                    vs.append(v)
                        elif orig[0] == "arg_off" and -256 <= orig[2] < 0 and 0 < u <= 64:
                            k = -orig[2]
                            vs = seeds.arg_cmps.setdefault(orig[1], [])
                            for v in (k, k + 1, k + u, k + u + 1):
                                iv = v & 0xFFFFFFFFFFFFFFFF
                                if iv not in vs and len(vs) < 8:
                                    vs.append(iv)
                        elif orig[0] == "arg_field":
                            vs = seeds.mem_cmps.setdefault((orig[1], orig[2], orig[3] if xform_ops else min(w, orig[3])), [])
                            for v in eff_vals:
                                if v not in vs and len(vs) < 6:
                                    vs.append(v)
                        elif orig[0] in ("node",):
                            vs = seeds.mem_cmps.setdefault((orig[1], orig[2], w), [])
                            for v in eff_vals:
                                if v not in vs and len(vs) < 6:
                                    vs.append(v)
                        elif orig[0] in ("node2", "node_field"):
                            fw = orig[2] if (orig[0] == "node_field" and xform_ops) else w
                            vs = seeds.node_cmps.setdefault((orig[1], fw), [])
                            for v in eff_vals:
                                if v not in vs and len(vs) < 6:
                                    vs.append(v)
                        elif orig[0] == "global":
                            vs = seeds.global_cmps.setdefault((orig[1], orig[2]), [])
                            for v in eff_vals:
                                if v not in vs and len(vs) < 6:
                                    vs.append(v)
                        elif orig[0] == "call_ret":
                            _, vl = seeds.call_flips.get(orig[1], (False, []))
                            for v in eff_vals:
                                if v not in vl and len(vl) < 6:
                                    vl.append(v)
                            seeds.call_flips[orig[1]] = (False, vl)
                elif op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RIP:
                    grva = ins.address + ins.size + op0.mem.disp
                    if _is_writable_rva(grva):
                        vs = seeds.global_cmps.setdefault((grva, w), [])
                        for v in cvals:
                            if v not in vs and len(vs) < 6:
                                vs.append(v)
                elif op0.type == X86_OP_MEM and op0.mem.base != X86_REG_INVALID:
                    bg_c = _GPR_CANON.get(ins.reg_name(op0.mem.base), (None,))[0]
                    bo_c = regs.get(bg_c) if bg_c else None
                    if bo_c is not None and bo_c[0] in ("arg", "arg_off"):
                        d_c = op0.mem.disp + (bo_c[2] if bo_c[0] == "arg_off" else 0)
                        if w <= 4 and -0x1000 <= d_c < 0x8000:
                            seeds.scalar_offs.setdefault((bo_c[1], d_c), w)
                        vs = seeds.mem_cmps.setdefault((bo_c[1], d_c, w), [])
                        for v in cvals:
                            if v not in vs and len(vs) < 6:
                                vs.append(v)
                    elif bo_c is not None and bo_c[0] in ("node", "node2"):
                        d_c = op0.mem.disp
                        if w <= 4 and -0x1000 <= d_c < 0x8000:
                            seeds.node_scalar_offs.setdefault(d_c, w)
                        vs = seeds.node_cmps.setdefault((d_c, w), [])
                        for v in cvals:
                            if v not in vs and len(vs) < 6:
                                vs.append(v)

            # Dataflow updates
            if m == "call":
                tgt = ops[0].imm if (ops and ops[0].type == X86_OP_IMM) else None
                for vr in _VOLATILE_GPRS:
                    regs.pop(vr, None)
                if tgt is not None and tgt != _T.get_target().stack_chk_fail_va:
                    if tgt is not None and tgt == _T.get_target().cxa_guard_acquire_va:
                        seeds.has_cxa_guard = True
                    regs["rax"] = ("call_ret", tgt)
                    ret_regs: set[str] = {"rax"}
                    for nx in lst[idx_i + 1 : idx_i + 14]:
                        nm_n = nx.mnemonic
                        if nm_n in ("call", "jmp", "ret"):
                            break
                        nops_n = nx.operands
                        if nm_n in ("mov", "movzx", "movsx", "movsxd") and len(nops_n) == 2 and nops_n[0].type == X86_OP_REG and nops_n[1].type == X86_OP_REG:
                            src_n = _GPR_CANON.get(nx.reg_name(nops_n[1].reg), (None,))[0]
                            dst_n = _GPR_CANON.get(nx.reg_name(nops_n[0].reg), (None,))[0]
                            if dst_n:
                                if src_n in ret_regs:
                                    ret_regs.add(dst_n)
                                else:
                                    ret_regs.discard(dst_n)
                        if nm_n in ("test", "cmp") and len(nops_n) == 2 and nops_n[0].type == X86_OP_REG:
                            rn_c = _GPR_CANON.get(nx.reg_name(nops_n[0].reg), (None,))[0]
                            if rn_c in ret_regs:
                                _, cur_vl = seeds.call_flips.get(tgt, (False, []))
                                new_vl = list(cur_vl)
                                if nops_n[1].type == X86_OP_IMM:
                                    w_c = max(1, min(8, int(nops_n[0].size or 4)))
                                    m_c = (1 << (w_c * 8)) - 1
                                    im_c = nops_n[1].imm & m_c
                                    for cv in (im_c, (im_c - 1) & m_c, (im_c + 1) & m_c, 0, 1):
                                        if cv not in new_vl and len(new_vl) < 6:
                                            new_vl.append(cv)
                                else:
                                    for cv in (0, 1):
                                        if cv not in new_vl and len(new_vl) < 6:
                                            new_vl.append(cv)
                                seeds.call_flips[tgt] = (False, new_vl)
                                break
                continue

            if m in ("mov", "movzx", "movsx", "movsxd") and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dg = _GPR_CANON.get(ins.reg_name(ops[0].reg), (None,))[0]
                if not dg or dg == "rsp":
                    continue
                op1 = ops[1]
                if op1.type == X86_OP_REG:
                    sg = _GPR_CANON.get(ins.reg_name(op1.reg), (None,))[0]
                    if sg and sg in regs:
                        regs[dg] = regs[sg]
                    else:
                        regs.pop(dg, None)
                elif op1.type == X86_OP_MEM:
                    lw = max(1, min(8, int(op1.size or 8)))
                    if op1.mem.segment == X86_REG_FS and op1.mem.base == X86_REG_INVALID and op1.mem.disp == 0:
                        regs[dg] = ("tls_base",)
                    elif op1.mem.base == X86_REG_RSP:
                        rel = cur_sp + op1.mem.disp
                        if 8 <= rel <= 128 and (rel % 8) == 0:
                            ai_s = 6 + (rel - 8) // 8
                            if m == "mov" and lw == 8:
                                regs[dg] = ("arg", ai_s)
                            else:
                                seeds.scalar_args.add(ai_s)
                                regs.pop(dg, None)
                        elif rel in stk:
                            regs[dg] = stk[rel]
                        else:
                            regs.pop(dg, None)
                    elif op1.mem.base == X86_REG_RBP and 16 <= op1.mem.disp <= 136 and (op1.mem.disp % 8) == 0:
                        ai_s = 6 + (op1.mem.disp - 16) // 8
                        if m == "mov" and lw == 8:
                            regs[dg] = ("arg", ai_s)
                        else:
                            seeds.scalar_args.add(ai_s)
                            regs.pop(dg, None)
                    elif op1.mem.base == X86_REG_RIP:
                        grva = ins.address + ins.size + op1.mem.disp
                        regs[dg] = ("global", grva, lw)
                    elif op1.mem.base != X86_REG_INVALID:
                        bg = _GPR_CANON.get(ins.reg_name(op1.mem.base), (None,))[0]
                        bo = regs.get(bg) if bg else None
                        if bo is not None and bo[0] == "tls_tpoff":
                            tp = bo[1]
                            if m == "mov" and lw == 8:
                                seeds.tls_tpoffs.add(tp)
                                regs[dg] = ("tls_ptr", tp)
                            else:
                                regs.pop(dg, None)
                        elif bo is not None and bo[0] == "global_addr":
                            eff_rva = bo[1] + op1.mem.disp
                            if _is_seedable_global_rva(eff_rva, elf_bytes, va_to_off_fn):
                                seeds.read_globals.setdefault(eff_rva, lw)
                                regs[dg] = ("global", eff_rva, lw)
                            else:
                                regs.pop(dg, None)
                        else:
                            loc = _deref_base(bo, op1.mem.disp, lw, not seen_branch_in_entry)
                            if loc is not None:
                                if loc[0] == "arg":
                                    if m == "mov" and lw == 8:
                                        regs[dg] = ("node", loc[1], loc[2])
                                    else:
                                        seeds.scalar_offs.setdefault((loc[1], loc[2]), lw)
                                        regs[dg] = ("arg_field", loc[1], loc[2], lw)
                                else:
                                    if m == "mov" and lw == 8:
                                        regs[dg] = ("node2", loc[2])
                                        if dg == bg and bo is not None and bo[0] in ("node2", "node"):
                                            seeds.node_self_links.add(loc[2])
                                    else:
                                        seeds.node_scalar_offs.setdefault(loc[2], lw)
                                        regs[dg] = ("node_field", loc[2], lw)
                            else:
                                regs.pop(dg, None)
                else:
                    regs.pop(dg, None)
            elif m == "add" and len(ops) == 2 and ops[0].type == X86_OP_REG:
                dg = _GPR_CANON.get(ins.reg_name(ops[0].reg), (None,))[0]
                if dg and regs.get(dg) == ("tls_base",) and ops[1].type == X86_OP_MEM and ops[1].mem.base == X86_REG_RIP:
                    # Middleware TLS pattern: `mov rax, fs:[0]; add rax, [rip + got_tpoff]; mov rax, [rax]`
                    got_rva = ins.address + ins.size + ops[1].mem.disp
                    fo = va_to_off_fn(got_rva)
                    if fo is not None and fo + 8 <= len(elf_bytes):
                        (tp,) = struct.unpack_from("<q", elf_bytes, fo)
                        if -0x10000 < tp < 0x10000:
                            regs[dg] = ("tls_tpoff", tp)
                            seeds.tls_tpoffs.add(tp)
                            continue
                if dg and ops[1].type == X86_OP_IMM and dg in regs:
                    b = regs[dg]
                    imm_s = int(ops[1].imm)
                    if -256 <= (imm_s if imm_s < 0x80000000 else imm_s - 0x100000000) < 0:
                        k_neg = -(imm_s if imm_s < 0x80000000 else imm_s - 0x100000000)
                        if b[0] == "arg":
                            vs = seeds.arg_cmps.setdefault(b[1], [])
                            for kv in (k_neg, k_neg + 1):
                                if kv not in vs and len(vs) < 8:
                                    vs.append(kv)
                    if b[0] in ("arg", "arg_off"):
                        regs[dg] = ("arg_off", b[1], ops[1].imm if b[0] == "arg" else b[2] + ops[1].imm)
                    elif b[0] in ("arg_field", "node_field", "global"):
                        regs[dg] = ("xform", b, (("add", ops[1].imm),))
                    elif b[0] == "xform" and len(b[2]) < 3:
                        regs[dg] = ("xform", b[1], b[2] + (("add", ops[1].imm),))
                    elif b[0] == "node2" and ops[1].imm == -8:
                        seeds.node_list_adj = -8
                        regs[dg] = b
                    elif b[0] == "global_addr" and elf_bytes is not None:
                        nrva = b[1] + ops[1].imm
                        regs[dg] = ("global_addr", nrva)
                        if _T.layout().in_rw_file(nrva):
                            rel_t = _get_reloc_text_addends(elf_bytes)
                            if any((nrva + si * 8) in rel_t for si in range(32)):
                                seeds.ro_vtables.add(nrva)
                            elif va_to_off_fn is not None:
                                fo_v = va_to_off_fn(nrva)
                                if fo_v is not None and fo_v + 64 <= len(elf_bytes):
                                    for si in range(16):
                                        if fo_v + si * 8 + 8 > len(elf_bytes):
                                            break
                                        qv = struct.unpack_from("<Q", elf_bytes, fo_v + si * 8)[0]
                                        if _T.layout().is_code_ptr(qv):
                                            seeds.ro_vtables.add(nrva)
                                            break
                    else:
                        regs.pop(dg, None)
                elif dg:
                    regs.pop(dg, None)
            elif m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
                dg = _GPR_CANON.get(ins.reg_name(ops[0].reg), (None,))[0]
                if dg and dg != "rsp":
                    if ops[1].mem.base == X86_REG_RIP:
                        grva = ins.address + ins.size + ops[1].mem.disp
                        if _T.layout().in_rw_file(grva) and elf_bytes is not None:
                            rel_t = _get_reloc_text_addends(elf_bytes)
                            if any((grva + si * 8) in rel_t for si in range(32)):
                                seeds.ro_vtables.add(grva)
                            elif va_to_off_fn is not None:
                                fo_v = va_to_off_fn(grva)
                                if fo_v is not None and fo_v + 64 <= len(elf_bytes):
                                    for si in range(16):
                                        if fo_v + si * 8 + 8 > len(elf_bytes):
                                            break
                                        qv = struct.unpack_from("<Q", elf_bytes, fo_v + si * 8)[0]
                                        if _T.layout().is_code_ptr(qv):
                                            seeds.ro_vtables.add(grva)
                                            break
                        if _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn) or _T.layout().in_rw_file(grva):
                            regs[dg] = ("global_addr", grva)
                            continue
                    elif ops[1].mem.base != X86_REG_INVALID and ops[1].mem.index == X86_REG_INVALID:
                        bg = _GPR_CANON.get(ins.reg_name(ops[1].mem.base), (None,))[0]
                        bo = regs.get(bg) if bg else None
                        d_l = ops[1].mem.disp
                        if bo is not None:
                            if bo[0] == "arg":
                                if -256 <= d_l < 0:
                                    k_neg = -d_l
                                    vs = seeds.arg_cmps.setdefault(bo[1], [])
                                    for kv in (k_neg, k_neg + 1):
                                        if kv not in vs and len(vs) < 8:
                                            vs.append(kv)
                                regs[dg] = ("arg_off", bo[1], d_l)
                                continue
                            if bo[0] in ("arg_field", "node_field", "global") and -256 <= d_l < 0:
                                regs[dg] = ("xform", bo, (("add", d_l),))
                                continue
                            if bo[0] == "arg_off":
                                regs[dg] = ("arg_off", bo[1], bo[2] + d_l)
                                continue
                    regs.pop(dg, None)
            elif m == "mov" and len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[0].mem.base == X86_REG_RSP:
                rel = cur_sp + ops[0].mem.disp
                if ops[1].type == X86_OP_REG:
                    sg = _GPR_CANON.get(ins.reg_name(ops[1].reg), (None,))[0]
                    if sg and sg in regs:
                        stk[rel] = regs[sg]
                    else:
                        stk.pop(rel, None)
                else:
                    stk.pop(rel, None)
            elif m in ("and", "shr", "shl", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
                dg = _GPR_CANON.get(ins.reg_name(ops[0].reg), (None,))[0]
                bo = regs.get(dg) if dg else None
                if dg and bo is not None:
                    if bo[0] == "xform" and len(bo[2]) < 3:
                        regs[dg] = ("xform", bo[1], bo[2] + ((m, ops[1].imm),))
                    elif bo[0] in ("arg", "arg_field", "node_field", "global"):
                        regs[dg] = ("xform", bo, ((m, ops[1].imm),))
                    else:
                        regs.pop(dg, None)
            elif ops and ops[0].type == X86_OP_REG and m not in ("cmp", "test", "bt"):
                dg = _GPR_CANON.get(ins.reg_name(ops[0].reg), (None,))[0]
                if dg:
                    regs.pop(dg, None)

        for srva in bb_succs.get(bs, []):
            if srva not in in_states:
                in_states[srva] = dict(regs)
                in_stk[srva] = dict(stk)
            if visits.get(srva, 0) < 2 and len(visits) < 800:
                q.append((srva, cur_sp))

    seeds.scalar_args.difference_update(seeds.deref_args.keys())
    return seeds


def _apply_seeds_to_mocks(
    mocks: list[MockCallSpec],
    seeds: ExtractedSeeds,
    heap_base: int,
    elf_bytes: bytes,
    va_to_off_fn,
) -> None:
    """Sync dynamic mocks, ptr returns, and out-param pointer masks into `mocks`."""
    node0 = heap_base + K_NODE0_OFF
    node1 = heap_base + K_NODE1_OFF
    node2 = heap_base + K_NODE2_OFF
    node3 = heap_base + K_NODE_BASES_OFF[3] + 0x1000
    def_xmm0 = struct.pack("<4f", 1.25, -0.5, 0.75, 2.5)
    def_xmm1 = struct.pack("<4f", -1.5, 0.25, 2.0, 1.0)
    zero_xmm = b"\x00" * 16
    existing: dict[int, MockCallSpec] = {}
    max_used_slot = -1
    for m in mocks:
        if m.slot < K_VTBL_SLOT_START:
            rva = m.target_va - K_IMAGE_BASE
            existing[rva] = m
            if m.slot > max_used_slot:
                max_used_slot = m.slot
            if rva in seeds.xmm2_ret_callees:
                m.ret_xmm0 = def_xmm0
                m.ret_xmm1 = def_xmm1
            elif rva in seeds.xmm_ret_callees:
                m.ret_xmm0 = def_xmm0
                m.ret_xmm1 = zero_xmm
            else:
                m.ret_xmm0 = zero_xmm
                m.ret_xmm1 = zero_xmm
            if rva in seeds.call_ptr_rets and (not m.ret_rax_seq or any(not (heap_base <= v < heap_base + 0x1000000) for v in m.ret_rax_seq)):
                m.ret_rax_seq = [node0, node1, node2, node3]
                m.ret_rax = node0
            if rva in seeds.out_ptr_calls:
                m.out_write_mask = (m.out_write_mask | seeds.out_ptr_calls[rva] | 0x80000000) & 0xFFFFFFFF
                m.out_write_len = max(m.out_write_len, 32)
    for dyn_rva in sorted(seeds.dynamic_mocks):
        if dyn_rva in existing:
            continue
        if max_used_slot + 1 >= K_VTBL_SLOT_START:
            break
        max_used_slot += 1
        imask, xmask = estimate_callee_arity(dyn_rva, elf_bytes, va_to_off_fn, caller_hint=(0x3F, 0xFF))
        owm = (seeds.out_ptr_calls[dyn_rva] | 0x80000000) if dyn_rva in seeds.out_ptr_calls else 0
        is_xmm2_ret = dyn_rva in seeds.xmm2_ret_callees
        is_xmm_ret = is_xmm2_ret or (dyn_rva in seeds.xmm_ret_callees)
        mocks.append(MockCallSpec(
            slot=max_used_slot,
            target_va=K_IMAGE_BASE + dyn_rva,
            ret_rax=node0,
            ret_rax_seq=[node0, node1, node2, node3],
            ret_xmm0=def_xmm0 if is_xmm_ret else zero_xmm,
            ret_xmm1=def_xmm1 if is_xmm2_ret else zero_xmm,
            patch_text=True,
            int_arg_mask=imask,
            xmm_arg_mask=xmask,
            out_write_mask=owm,
            out_write_len=(32 if owm else 0),
        ))


def build_sysv_mocks(
    extern_calls: list[int],
    seeds: ExtractedSeeds,
    heap_base: int,
    elf_bytes: bytes,
    va_to_off_fn,
    caller_arg_masks: dict[int, tuple[int, int]],
    *,
    ptr_returns: bool = True,
) -> tuple[list[MockCallSpec], dict[int, int], list[tuple[int, bytes]]]:
    """Build direct extern call mocks + dynamic mocks + indirect vtable slots (440..511)."""
    node0 = heap_base + K_NODE0_OFF
    node1 = heap_base + K_NODE1_OFF
    node2 = heap_base + K_NODE2_OFF
    node3 = heap_base + K_NODE_BASES_OFF[3] + 0x1000
    vtable_va = heap_base + K_VTABLE_OFF
    def_xmm0 = struct.pack("<4f", 1.25, -0.5, 0.75, 2.5)
    def_xmm1 = struct.pack("<4f", -1.5, 0.25, 2.0, 1.0)
    zero_xmm = b"\x00" * 16

    mocks: list[MockCallSpec] = []
    mock_map: dict[int, int] = {}

    direct_limit = K_VTBL_SLOT_START - 40  # reserve up to 40 slots for dynamic virtual callee mocks
    for slot_i, tgt_va in enumerate(extern_calls[:direct_limit]):
        stub_va = K_MOCK_STUB_BASE + slot_i * K_MOCK_SLOT_STRIDE
        mock_map[tgt_va] = stub_va
        caller_hint = caller_arg_masks.get(tgt_va, (0x3F, 0xFF))
        imask, xmask = estimate_callee_arity(tgt_va, elf_bytes, va_to_off_fn, caller_hint=caller_hint)
        if tgt_va in seeds.call_ptr_rets or ptr_returns:
            rseq = [node0, node1, node2, node3] if tgt_va in seeds.call_ptr_rets else [1, 0, 1, 0]
        else:
            rseq = [0, 0, 0, 0]
        if tgt_va in seeds.call_flips and tgt_va not in seeds.call_ptr_rets:
            rseq = [int(v) & 0xFFFFFFFFFFFFFFFF for v in seeds.call_flips[tgt_va][1]] or [1, 0]
        owm = (seeds.out_ptr_calls[tgt_va] | 0x80000000) if tgt_va in seeds.out_ptr_calls else 0
        is_xmm2_ret = tgt_va in seeds.xmm2_ret_callees
        is_xmm_ret = is_xmm2_ret or (tgt_va in seeds.xmm_ret_callees)
        mocks.append(MockCallSpec(
            slot=slot_i,
            target_va=K_IMAGE_BASE + tgt_va,
            ret_rax=rseq[0],
            ret_rax_seq=rseq,
            ret_xmm0=def_xmm0 if is_xmm_ret else zero_xmm,
            ret_xmm1=def_xmm1 if is_xmm2_ret else zero_xmm,
            patch_text=True,
            int_arg_mask=imask,
            xmm_arg_mask=xmask,
            out_write_mask=owm,
            out_write_len=(32 if owm else 0),
        ))

    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)

    extra_writes: list[tuple[int, bytes]] = []
    # Populate indirect vtable stub array (16 KiB = 2048 slots) + slots K_VTBL_SLOT_START..511 (`patch_text=False`)
    vtbl_buf = bytearray(16384)
    for j in range(2048):
        slot_id = K_VTBL_SLOT_START + (j % K_VTBL_SLOT_COUNT)
        stub_va = K_MOCK_STUB_BASE + slot_id * K_MOCK_SLOT_STRIDE
        struct.pack_into("<Q", vtbl_buf, j * 8, stub_va)
    extra_writes.append((vtable_va, bytes(vtbl_buf)))
    for slot_id in range(K_VTBL_SLOT_START, K_MAX_MOCK_SLOTS):
        stub_va = K_MOCK_STUB_BASE + slot_id * K_MOCK_SLOT_STRIDE
        mocks.append(MockCallSpec(
            slot=slot_id,
            target_va=stub_va,
            ret_rax=node0 if ptr_returns else 0,
            ret_rax_seq=[node0, node1, node2, node3] if ptr_returns else [0, 1, 0, 0],
            ret_xmm0=zero_xmm,
            ret_xmm1=zero_xmm,
            patch_text=False,
            int_arg_mask=0x3F,
            xmm_arg_mask=0xFF,
        ))

    return mocks, mock_map, extra_writes


def _fill_structured_buf(
    rel_lo: int,
    rel_hi: int,
    peer_ptr: int,
    vtable_va: int,
    scalar_val: int,
    float_val: float,
    scalar_offs: list[tuple[int, int]],
    float_offs: list[tuple[int, int]],
    ptr_offs: set[int],
    self_links: set[int],
    leaf_ptr: int,
    rng: random.Random | None,
    has_icall: bool,
    buf_mode: str = "hybrid_16",
    mem_val_overrides: dict[int, tuple[int, int]] | None = None,
    force_zero_vtable: bool = False,
    arg_salt: int = 0,
    fp_variant: int = 0,
    no_zero_vtable: bool = False,
) -> bytes:
    """Fill a buffer using `ptr_dense`, `hybrid_16`, `zero_base`, `small_count`, `vobj_array`, `fp_vec`, `byte_55`, `cyclic_list`, or `byte_5a`."""
    wlen = rel_hi - rel_lo
    buf = bytearray(wlen)

    if buf_mode == "byte_5a":
        buf[:] = b"\x5a" * wlen
    elif buf_mode == "byte_55":
        buf[:] = b"\x55" * wlen
    elif buf_mode == "byte_5b":
        buf[:] = b"\x5b" * wlen
    elif buf_mode == "rand_bits":
        first4 = ((rel_lo + 3) // 4) * 4
        for o in range(first4, rel_hi - 3, 4):
            w = (0xA5C3965A ^ ((o * 0x9E3779B1) & 0xFFFFFFFF) ^ (arg_salt * 0x45D9F3B)) & 0xFFFFFFFF
            if (o & 15) == 12 and w == 0:
                w = 0x5A3C69A5
            struct.pack_into("<I", buf, o - rel_lo, w)
    elif buf_mode == "neg1_table":
        first16 = ((rel_lo + 15) // 16) * 16
        sv = scalar_val & 0xFFFFFFFFFFFFFFFF
        for o in range(first16, rel_hi - 15, 16):
            struct.pack_into("<QQ", buf, o - rel_lo, 0xFFFFFFFFFFFFFFFF, sv)
        # Seed distinct keys (sv, sv+1, sv+2) across slots +0x00/+0x10/+0x20 while keeping -1 sentinels elsewhere
        for slot_idx, hit_off in enumerate((0x00, 0x10, 0x20)):
            if rel_lo <= hit_off <= rel_hi - 16:
                kval = (sv + slot_idx) & 0xFFFFFFFFFFFFFFFF
                struct.pack_into("<QQ", buf, hit_off - rel_lo, kval, (kval ^ 0x1234) & 0xFFFFFFFFFFFFFFFF)
    elif buf_mode == "fp_vec":
        first16 = ((rel_lo + 15) // 16) * 16
        base_f = float_val if (float_val == float_val and abs(float_val) >= 0.125 and abs(float_val) < 1e5) else 1.5
        if fp_variant % 3 == 0:
            # Ordered ascending across arg_salt (0 < 1 < 2 < 3) for ray/AABB hits
            v0 = base_f + (arg_salt * 3.0)
            vals = (v0, v0 - 1.25, v0 + 0.75, 1.0)
        elif fp_variant % 3 == 1:
            # Descending across arg_salt (0 > 1 > 2) & mixed signs for ray/AABB misses / branch flips
            v0 = -base_f + ((3 - min(arg_salt, 6)) * 2.5)
            vals = (v0, -v0 * 0.5, v0 + 1.5, -1.0)
        else:
            # Alternating +/- per lane and arg for min/max lane divergence
            sgn = 1.0 if (arg_salt % 2 == 0) else -1.0
            vals = (sgn * (abs(base_f) + 0.5), -sgn * (1.25 + arg_salt * 0.5), sgn * (2.5 - arg_salt * 0.25), 0.5)
        for o in range(first16, rel_hi - 15, 16):
            k = ((o >> 4) & 3) * 0.625
            struct.pack_into("<4f", buf, o - rel_lo, float(vals[0] + k), float(vals[1] - k), float(vals[2] + k * 0.5), float(vals[3]))
    elif buf_mode == "small_count":
        fill_hi = min(rel_hi, rel_lo + 0x4000)
        first16 = ((rel_lo + 15) // 16) * 16
        for o in range(first16, fill_hi - 15, 16):
            v = ((o >> 4) & 1) + 1
            struct.pack_into("<IIII", buf, o - rel_lo, v, 2 if v == 1 else 1, 1, 2)
    elif buf_mode in ("ptr_dense", "vobj_array", "vobj_ptr", "cyclic_list"):
        first8 = ((rel_lo + 7) // 8) * 8
        p_fill = peer_ptr or leaf_ptr
        if p_fill:
            for o in range(first8, rel_hi - 7, 8):
                struct.pack_into("<Q", buf, o - rel_lo, p_fill)
    elif buf_mode in ("hybrid_16", "byte_ff"):
        first16 = ((rel_lo + 15) // 16) * 16
        for o in range(first16, rel_hi - 15, 16):
            b_off = o - rel_lo
            if peer_ptr:
                struct.pack_into("<Q", buf, b_off, peer_ptr)
            w1 = 0xFFFFFFFF if buf_mode == "byte_ff" else ((scalar_val + ((o >> 4) & 3)) & 0x3)
            # CRITICAL: w2 = 0 avoids upper-32 garbage on 8 mod 16 qwords!
            struct.pack_into("<II", buf, b_off + 8, w1, 0)
    # else "zero_base" or "small_count": leave zero-initialized except explicit fields

    if buf_mode in ("small_count", "vobj_array"):
        for d in ptr_offs:
            b_off = d - rel_lo
            if 0 <= b_off <= wlen - 8:
                struct.pack_into("<Q", buf, b_off, peer_ptr or leaf_ptr)

    for d, sw in scalar_offs:
        if buf_mode == "rand_bits":
            continue
        b_off = d - rel_lo
        if 0 <= b_off <= wlen - sw:
            if buf_mode == "small_count":
                val = (scalar_val & 0x3) or 1
            elif buf_mode == "neg1_table":
                val = (scalar_val & 0x3) | 3
            elif buf_mode == "byte_55":
                val = 0x5555555555555555 & ((1 << (sw * 8)) - 1)
            elif buf_mode in ("byte_5a", "byte_5b"):
                val = scalar_val & ((1 << (sw * 8)) - 1)
            else:
                val = (scalar_val ^ (d & 0x3)) & ((1 << (sw * 8)) - 1)
            if val == 0 and buf_mode in ("zero_base", "small_count"):
                val = 1
            buf[b_off : b_off + sw] = val.to_bytes(sw, "little")

    for d, fw in float_offs:
        b_off = d - rel_lo
        if 0 <= b_off <= wlen - fw:
            if fw == 16:
                base_f = float_val if (float_val == float_val and abs(float_val) >= 0.125 and abs(float_val) < 1e5) else 1.5
                struct.pack_into(
                    "<4f", buf, b_off,
                    float(base_f + (arg_salt + 1) * 1.125),
                    float(-0.5 - arg_salt * 0.25),
                    float(1.25 + arg_salt * 0.5),
                    float(1.0 + arg_salt * 0.125),
                )
            else:
                struct.pack_into("<d" if fw == 8 else "<f", buf, b_off, float(float_val + arg_salt * 0.75))

    for d in ptr_offs:
        b_off = d - rel_lo
        if 0 <= b_off <= wlen - 8:
            pv = 0 if (d in self_links and leaf_ptr == 0) else (peer_ptr or leaf_ptr)
            struct.pack_into("<Q", buf, b_off, pv)

    if mem_val_overrides:
        for d, (mw, mv) in mem_val_overrides.items():
            b_off = d - rel_lo
            if 0 <= b_off <= wlen - mw:
                buf[b_off : b_off + mw] = (mv & ((1 << (mw * 8)) - 1)).to_bytes(mw, "little")

    if not no_zero_vtable and (force_zero_vtable or has_icall) and buf_mode != "vobj_array" and (rel_lo <= 0 <= rel_hi - 8) and 0 not in {d for d, _ in scalar_offs} and 0 not in self_links:
        if not mem_val_overrides or 0 not in mem_val_overrides:
            struct.pack_into("<Q", buf, -rel_lo, vtable_va)
    elif not no_zero_vtable and force_zero_vtable and (rel_lo <= 0 <= rel_hi - 8):
        if not mem_val_overrides or 0 not in mem_val_overrides:
            struct.pack_into("<Q", buf, -rel_lo, vtable_va)

    return bytes(buf)


def build_sysv_case(
    va: int,
    seeds: ExtractedSeeds,
    heap_base: int,
    tls_fs: int,
    vtable_writes: list[tuple[int, bytes]],
    *,
    chain_len: int = 2,
    scalar_val: int = 1,
    float_val: float = 1.5,
    buf_mode: str = "hybrid_16",
    mock_mode: str = "one",
    null_args: set[int] | None = None,
    arg_overrides: dict[int, int] | None = None,
    arg_mem_overrides: dict[int, dict[int, tuple[int, int]]] | None = None,
    node_mem_overrides: dict[int, tuple[int, int]] | None = None,
    global_overrides: dict[int, tuple[int, int]] | None = None,
    fnptr_fill: bool = False,
    equal_scalar_args: bool = False,
    xmms_override: list[bytes] | None = None,
    elf_bytes: bytes | None = None,
    va_to_off_fn=None,
    fp_variant: int = 0,
    no_zero_vtable: bool = False,
    seed_globals: bool = True,
) -> dict[str, Any]:
    """Construct a single complete SysV sandbox test case with up to 64-slab node pool & 16 stack args."""
    all_node_offs = K_NODE_BASES_OFF + (
        K_EXTRA_NODE_BASES_OFF if (chain_len > 8 or (len(seeds.ptr_globals) + len(seeds.read_globals) > 4)) else []
    )
    node_bases = [heap_base + off for off in all_node_offs]
    node_vas = [nb + 0x1000 for nb in node_bases]
    leaf_base = heap_base + K_LEAF_BASE_OFF
    leaf_va = leaf_base + 0x1000
    term_base = heap_base + K_TERM_BASE_OFF
    term_va = term_base + 0x1000
    vtable_va = heap_base + K_VTABLE_OFF
    fn_stub_va = K_MOCK_STUB_BASE + K_VTBL_SLOT_START * K_MOCK_SLOT_STRIDE

    max_node_d = max(
        [0x800]
        + [abs(d) + 32 for d in seeds.node_ptr_offs]
        + [abs(d) + w for d, w in seeds.node_scalar_offs.items()]
        + [abs(d) + w for d, w in seeds.node_float_offs.items()]
    )
    node_end = min(0xE000, ((max_node_d + 63) // 64) * 64)
    arg_slots = {ai: heap_base + 0x100000 + ai * 0x40000 for ai in range(22)}

    null_args = null_args or set()
    arg_overrides = arg_overrides or {}
    arg_mem_overrides = arg_mem_overrides or {}
    global_overrides = global_overrides or {}
    mem_writes: list[tuple[int, bytes]] = list(vtable_writes)

    n_nodes = len(node_vas)
    if buf_mode == "cyclic_list" or seeds.has_cyclic_node_list:
        cyc_k = max(1, min(chain_len if chain_len > 0 else 2, 4, n_nodes))
        if seeds.node_list_adj == -8:
            peers = [((node_vas[(i + 1) % cyc_k] + 8) if i < cyc_k else node_vas[0] + 8) for i in range(n_nodes)]
        else:
            peers = [(node_vas[(i + 1) % cyc_k] if i < cyc_k else node_vas[0]) for i in range(n_nodes)]
    elif chain_len <= 0:
        peers = [0] * n_nodes
    elif chain_len == 1:
        peers = [leaf_va] + [0] * (n_nodes - 1)
    else:
        lim = min(chain_len - 1, n_nodes - 1)
        peers = [node_vas[i + 1] for i in range(lim)] + [leaf_va] + [0] * (n_nodes - lim - 1)

    sc_list_node = list(seeds.node_scalar_offs.items())
    fl_list_node = list(seeds.node_float_offs.items())

    for ni in range(n_nodes):
        if buf_mode == "vobj_array":
            peer = node_vas[1] if ni == 0 else peers[ni]
            fzv = (ni >= 1)
        elif buf_mode == "vobj_ptr":
            peer = fn_stub_va if fnptr_fill else peers[ni]
            fzv = True
        else:
            peer = fn_stub_va if fnptr_fill else peers[ni]
            fzv = False
        buf = _fill_structured_buf(
            -0x1000, node_end, peer, vtable_va, scalar_val + ni, float_val + ni * 0.5,
            sc_list_node, fl_list_node, seeds.node_ptr_offs, seeds.node_self_links,
            leaf_va, None, seeds.has_icall, buf_mode=buf_mode,
            mem_val_overrides=(node_mem_overrides if ni == 0 else None),
            force_zero_vtable=fzv, arg_salt=ni, fp_variant=fp_variant, no_zero_vtable=no_zero_vtable,
        )
        mem_writes.append((node_bases[ni], buf))
    leaf_peer = fn_stub_va if fnptr_fill else (term_va if chain_len >= 2 else 0)
    leaf_buf = _fill_structured_buf(
        -0x1000, node_end, leaf_peer, vtable_va, scalar_val, float_val,
        sc_list_node, fl_list_node, seeds.node_ptr_offs, seeds.node_self_links,
        0, None, seeds.has_icall, buf_mode=buf_mode, force_zero_vtable=(buf_mode in ("vobj_array", "vobj_ptr")),
        arg_salt=9, fp_variant=fp_variant, no_zero_vtable=no_zero_vtable,
    )
    mem_writes.append((leaf_base, leaf_buf))
    mem_writes.append((term_base, bytes(0x1000 + node_end)))

    head_ptr = 0 if chain_len == 0 else node_vas[0]
    regs: dict[str, int] = {}
    stack_args: list[int] = [0] * 16
    arg_names = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
    arg_ptrs: dict[int, int] = {}

    for ai in range(22):
        mn, mx = seeds.deref_args.get(ai, (0, 0x200))
        pre_pad = min(0x2000, max(0x400, ((-mn + 0x80) if mn < 0 else 0x400)))
        pre_pad = (pre_pad + 15) & ~15
        max_end = max(0x800, min(0x20000, mx + 0x400))
        max_end = (max_end + 63) & ~63
        slot_base = arg_slots[ai]
        arg_ptr = slot_base + pre_pad

        want_buf = (
            ai in seeds.deref_args
            or (
                ai not in seeds.scalar_args
                and (
                    ai == 0
                    or (ai < 6 and ai not in seeds.arg_cmps and buf_mode in ("ptr_dense", "vobj_array", "vobj_ptr", "fp_vec"))
                )
            )
        )
        if ai in arg_overrides:
            val = arg_overrides[ai]
        elif ai in null_args and ai not in seeds.uncond_deref_args:
            val = 0
        elif want_buf:
            ai_sc = [(d, w) for (a, d), w in seeds.scalar_offs.items() if a == ai]
            ai_fl = [(d, w) for (a, d), w in seeds.float_offs.items() if a == ai]
            ai_ptrs = {d for a, d in seeds.ptr_offs if a == ai}
            _abuf_fzv = False if buf_mode == "vobj_ptr" else (buf_mode == "vobj_array" and seeds.has_icall)
            _abuf_nzv = True if buf_mode == "vobj_ptr" else no_zero_vtable
            abuf = _fill_structured_buf(
                -pre_pad, max_end, fn_stub_va if fnptr_fill else (head_ptr or leaf_va), vtable_va,
                scalar_val if equal_scalar_args else (scalar_val + ai), float_val + ai * 0.25,
                ai_sc, ai_fl, ai_ptrs, set(), leaf_va, None, seeds.has_icall,
                buf_mode=buf_mode, mem_val_overrides=arg_mem_overrides.get(ai),
                force_zero_vtable=_abuf_fzv,
                arg_salt=ai, fp_variant=fp_variant, no_zero_vtable=_abuf_nzv,
            )
            mem_writes.append((slot_base, abuf))
            val = arg_ptr
            arg_ptrs[ai] = arg_ptr
        else:
            val = (scalar_val if equal_scalar_args else (scalar_val + ai)) & 0xFFFFFFFFFFFFFFFF

        if ai < 6:
            regs[arg_names[ai]] = val
        else:
            stack_args[ai - 6] = val

    # Wire `std::vector` [begin, end] pointer pairs cleanly in node_vas[0]
    for ai, beg_off, end_off in seeds.ptr_ranges:
        base_ptr = arg_ptrs.get(ai)
        if not base_ptr:
            continue
        vec_cnt = 0 if chain_len <= 0 else min(max(1, chain_len), 4)
        arr_base = node_vas[0]
        mem_writes.append((base_ptr + beg_off, struct.pack("<Q", arr_base)))
        mem_writes.append((base_ptr + end_off, struct.pack("<Q", arr_base + vec_cnt * 8)))
        for vi in range(4):
            elem_ptr = node_vas[1 + (vi % (len(node_vas) - 1))]
            mem_writes.append((arr_base + vi * 8, struct.pack("<Q", elem_ptr)))

    # Wire intrusive doubly-linked sentinel rings so loops converge back to sentinel!
    for ai, sent_off, head_off in seeds.sentinel_lists:
        base_ptr = arg_ptrs.get(ai)
        if not base_ptr:
            continue
        sent_va = base_ptr + sent_off
        next_off = head_off - sent_off
        if abs(next_off) > 16 or (next_off % 8) != 0:
            continue
        prev_off = 0 if next_off == 8 else 8
        if chain_len <= 0:
            mem_writes.append((sent_va + prev_off, struct.pack("<Q", sent_va)))
            mem_writes.append((sent_va + next_off, struct.pack("<Q", sent_va)))
        else:
            ring_len = min(chain_len, 4, len(node_vas))
            ring = [sent_va] + node_vas[:ring_len]
            for ri, nva in enumerate(ring):
                p_va = ring[(ri - 1) % len(ring)]
                n_va = ring[(ri + 1) % len(ring)]
                mem_writes.append((nva + prev_off, struct.pack("<Q", p_va)))
                mem_writes.append((nva + next_off, struct.pack("<Q", n_va)))

    # Patch `.data.rel.ro` vtable slots referenced alongside indirect calls/tail-jumps to deterministic mock stubs
    if seeds.has_icall and seeds.ro_vtables and elf_bytes is not None:
        rel_t = _get_reloc_text_addends(elf_bytes)
        for vrva in sorted(seeds.ro_vtables):
            fo_v = va_to_off_fn(vrva) if va_to_off_fn is not None else None
            for si in range(32):
                slot_rva = vrva + si * 8
                has_text = slot_rva in rel_t
                if not has_text and fo_v is not None and fo_v + si * 8 + 8 <= len(elf_bytes):
                    qv = struct.unpack_from("<Q", elf_bytes, fo_v + si * 8)[0]
                    has_text = _T.layout().is_code_ptr(qv)
                if has_text:
                    stub_va = K_MOCK_STUB_BASE + (K_VTBL_SLOT_START + (si % 16)) * K_MOCK_SLOT_STRIDE
                    mem_writes.append((K_IMAGE_BASE + slot_rva, struct.pack("<Q", stub_va)))

    for grva in sorted(seeds.vtable_globals):
        if _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn):
            mem_writes.append((K_IMAGE_BASE + grva, struct.pack("<Q", vtable_va)))
    if seed_globals:
        global_node_idx = 0
        n_gnodes = len(node_vas)
        for grva in sorted(seeds.ptr_globals):
            if grva not in seeds.vtable_globals and _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn):
                gnode = 0 if chain_len == 0 else node_vas[global_node_idx % n_gnodes]
                if len(seeds.ptr_globals) == 1 and chain_len != 0:
                    gnode = head_ptr or node_vas[0]
                else:
                    global_node_idx += 1
                mem_writes.append((K_IMAGE_BASE + grva, struct.pack("<Q", gnode)))
        for grva, gw in sorted(seeds.read_globals.items()):
            if grva in seeds.ptr_globals or grva in seeds.vtable_globals or not _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn):
                continue
            if grva in global_overrides:
                ow, ov = global_overrides[grva]
                mem_writes.append((K_IMAGE_BASE + grva, (ov & ((1 << (ow * 8)) - 1)).to_bytes(ow, "little")))
            elif gw == 8:
                gnode = node_vas[global_node_idx % n_gnodes]
                global_node_idx += 1
                mem_writes.append((K_IMAGE_BASE + grva, struct.pack("<Q", gnode)))
            else:
                mem_writes.append((K_IMAGE_BASE + grva, (scalar_val & ((1 << (gw * 8)) - 1)).to_bytes(gw, "little")))
    else:
        for grva, gw in sorted(seeds.read_globals.items()):
            if grva in global_overrides and _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn):
                ow, ov = global_overrides[grva]
                mem_writes.append((K_IMAGE_BASE + grva, (ov & ((1 << (ow * 8)) - 1)).to_bytes(ow, "little")))
    for grva, (ow, ov) in global_overrides.items():
        if _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn) and grva not in seeds.read_globals and grva not in seeds.ptr_globals and grva not in seeds.vtable_globals:
            mem_writes.append((K_IMAGE_BASE + grva, (ov & ((1 << (ow * 8)) - 1)).to_bytes(ow, "little")))

    for tp in sorted(seeds.tls_tpoffs):
        mem_writes.append((tls_fs + tp, struct.pack("<Q", node_vas[0])))
    if seeds.tls_tpoffs:
        mem_writes.append((node_vas[0] + 0x58, struct.pack("<Q", node_vas[1])))
        mem_writes.append((node_vas[1], struct.pack("<Q", vtable_va)))

    xmms = xmms_override if xmms_override is not None else [
        struct.pack("<ffff", float_val + i * 0.5, -0.75 + i * 0.25, 2.5, 1.0)
        for i in range(8)
    ]
    return {
        "regs": regs,
        "xmms": xmms,
        "stack_args": stack_args,
        "mem_writes": mem_writes,
        "mock_mode": mock_mode,
        "buf_mode": buf_mode,
        "chain_len": chain_len,
        "scalar_val": scalar_val,
        "float_val": float_val,
    }


def materialize_sysv_cases(
    va: int,
    seeds: ExtractedSeeds,
    heap_base: int,
    tls_fs: int,
    vtable_writes: list[tuple[int, bytes]],
    n_cases: int = 24,
    elf_bytes: bytes | None = None,
    va_to_off_fn=None,
) -> list[dict[str, Any]]:
    """Generate diverse, deep-chain, negative, equal-scalar, and hint-driven SysV test cases."""
    rng = random.Random(va ^ 0x5A5A1234)
    cases: list[dict[str, Any]] = []

    def mk(**kw) -> dict[str, Any]:
        return build_sysv_case(
            va, seeds, heap_base, tls_fs, vtable_writes,
            elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn, **kw,
        )

    # 1. Core buffer & mock return modes upfront (finds working layout quickly!)
    if seeds.has_neg1_sentinel:
        cases.append(mk(chain_len=2, scalar_val=3, float_val=1.0, buf_mode="neg1_table", mock_mode="zero"))
    if seeds.has_fp_mem:
        cases.append(mk(chain_len=3, scalar_val=2, float_val=1.5, buf_mode="fp_vec", mock_mode="one", fp_variant=0))
        cases.append(mk(chain_len=2, scalar_val=1, float_val=2.25, buf_mode="fp_vec", mock_mode="zero", fp_variant=1))
        cases.append(mk(chain_len=2, scalar_val=3, float_val=-1.5, buf_mode="fp_vec", mock_mode="one", fp_variant=2))
    if seeds.has_cyclic_node_list:
        cases.append(mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="cyclic_list", mock_mode="ptr"))
    if seeds.has_cxa_guard:
        cases.append(mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="all1", seed_globals=False))
        cases.append(mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="zero", seed_globals=False))
        cases.append(mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="all1"))
        cases.append(mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="zero"))
    if seeds.sentinel_lists:
        cases.append(mk(chain_len=0, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="zero"))
        cases.append(mk(chain_len=1, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="one"))
    if seeds.has_icall:
        cases.append(mk(chain_len=3, scalar_val=1, float_val=1.0, buf_mode="vobj_ptr", mock_mode="ptr"))
        cases.append(mk(chain_len=3, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="ptr", fnptr_fill=True, no_zero_vtable=True))
    cases.append(mk(chain_len=7, scalar_val=1, float_val=1.5, buf_mode="ptr_dense", mock_mode="ptr"))
    cases.append(mk(chain_len=3, scalar_val=1, float_val=1.0, buf_mode="hybrid_16", mock_mode="one"))
    if seeds.has_icall:
        cases.append(mk(chain_len=3, scalar_val=1, float_val=1.5, buf_mode="vobj_array", mock_mode="ptr"))
    cases.append(mk(chain_len=2, scalar_val=1, float_val=0.5, buf_mode="zero_base", mock_mode="zero"))
    cases.append(mk(chain_len=2, scalar_val=0xFFFFFFFFFFFFFFFF, float_val=-2.25, buf_mode="small_count", mock_mode="one", equal_scalar_args=True))
    cases.append(mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="byte_5b", mock_mode="all1", equal_scalar_args=True))
    cases.append(mk(chain_len=2, scalar_val=2, float_val=0.5, buf_mode="byte_5a", mock_mode="alt01", equal_scalar_args=True))
    cases.append(mk(chain_len=2, scalar_val=0x5A5A5A5A5A5A5A5A, float_val=0.0, buf_mode="byte_5a", mock_mode="one"))
    if not seeds.has_icall:
        cases.append(mk(chain_len=2, scalar_val=2, float_val=1.5, buf_mode="ptr_dense", mock_mode="one", equal_scalar_args=True))
    if 0 not in seeds.uncond_deref_args:
        cases.append(mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="zero", null_args={0}))

    # 2. Explicit arg_cmps hints
    for ai, vals in sorted(seeds.arg_cmps.items()):
        for vi, v in enumerate(vals[:4]):
            cases.append(mk(
                chain_len=2, scalar_val=2, float_val=1.0,
                buf_mode=("ptr_dense" if vi % 2 == 0 else "hybrid_16"),
                mock_mode=("one" if vi % 2 == 0 else "zero"),
                arg_overrides={ai: v},
            ))

    # 3. Explicit mem_cmps & node_cmps hints (flip struct-field branches!)
    for (ai, disp, mw), vals in sorted(seeds.mem_cmps.items())[:4]:
        for vi, v in enumerate(vals[:2]):
            cases.append(mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="ptr_dense", mock_mode=("one" if vi == 0 else "zero"), arg_mem_overrides={ai: {disp: (mw, v)}}))
    for (disp, mw), vals in sorted(seeds.node_cmps.items())[:3]:
        for vi, v in enumerate(vals[:2]):
            cases.append(mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="ptr_dense", mock_mode=("one" if vi == 0 else "zero"), node_mem_overrides={disp: (mw, v)}))

    # 4. Explicit global_cmps hints
    for (grva, gw), vals in sorted(seeds.global_cmps.items())[:2]:
        for vi, v in enumerate(vals[:2]):
            cases.append(mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="ptr_dense", mock_mode=("one" if vi == 0 else "zero"), global_overrides={grva: (gw, v)}))

    # 5. Fill remaining up to n_cases with negative, equal, zero/NaN floats, and varied buffer/mock modes
    bmodes = (
        ("fp_vec", "ptr_dense", "hybrid_16", "small_count", "byte_5b", "byte_55", "byte_5a", "zero_base")
        if seeds.has_fp_mem
        else ("ptr_dense", "hybrid_16", "small_count", "byte_5b", "byte_55", "byte_5a", "zero_base")
    )
    mmodes = ("ptr", "one", "zero", "flip", "all1", "alt01")
    eq_xmms = [struct.pack("<ffff", 1.5, 1.5, 1.5, 1.5) for _ in range(8)]
    negzero_xmms = [struct.pack("<ffff", -0.0, 0.0, float("nan"), 1.0) for _ in range(8)]
    while len(cases) < n_cases:
        idx = len(cases)
        fv = seeds.fp_consts[idx % len(seeds.fp_consts)] if seeds.fp_consts else rng.choice([0.0, -0.0, 1.5, -2.5, rng.uniform(-50.0, 50.0)])
        sc = rng.choice([0xFFFFFFFFFFFFFFFF, 0xFFFFFFFE, 0, 1, 2, 3, 7, 15, 31])
        cl = 7 if (idx % 4 == 0) else ((idx % 3) + 1)
        xov = eq_xmms if (idx == 14) else (negzero_xmms if (idx == 15) else None)
        cases.append(mk(
            chain_len=cl, scalar_val=sc, float_val=fv,
            buf_mode=bmodes[idx % len(bmodes)], mock_mode=mmodes[idx % len(mmodes)],
            equal_scalar_args=(idx % 3 == 0), xmms_override=xov,
        ))

    return cases[:n_cases]


def spawn_nearby_cases(
    va: int,
    seeds: ExtractedSeeds,
    working_buf_mode: str,
    working_mock_mode: str,
    heap_base: int,
    tls_fs: int,
    vtable_writes: list[tuple[int, bytes]],
    n_extra: int = 14,
    elf_bytes: bytes | None = None,
    va_to_off_fn=None,
    min_chain_len: int = 1,
) -> list[dict[str, Any]]:
    """Expand diverse test cases anchored on a proven non-faulting (buf_mode, mock_mode) + repaired seeds."""
    rng = random.Random(va ^ 0x9E3779B9)
    out: list[dict[str, Any]] = []
    scalars = [1, 0xFFFFFFFFFFFFFFFF, 2, 0xFFFFFFFE, 3, 5, 7, 16, 31, 63, 127, 255, 0, 4]
    eq_xmms = [struct.pack("<ffff", 1.5, 1.5, 1.5, 1.5) for _ in range(8)]
    for i in range(n_extra):
        fv = seeds.fp_consts[i % len(seeds.fp_consts)] if seeds.fp_consts else (0.0 if i == 0 else (-12.5 + i * 3.75 + rng.uniform(-0.5, 0.5)))
        sc = scalars[i % len(scalars)]
        cl = max(min_chain_len, 7 if (i % 5 == 0) else ((i % 3) + 1))
        mm = working_mock_mode if (i % 2 == 0) else ("ptr" if working_mock_mode != "ptr" else "one")
        bm = working_buf_mode if working_buf_mode != "ptr_dense" or i % 4 != 3 else "byte_5a"
        out.append(build_sysv_case(
            va, seeds, heap_base, tls_fs, vtable_writes,
            chain_len=cl, scalar_val=sc, float_val=fv,
            buf_mode=bm, mock_mode=mm,
            equal_scalar_args=(i % 3 == 1),
            xmms_override=(eq_xmms if i == 2 else None),
            elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
        ))
    return out


def spawn_clones_from_passing(
    passing_cases: list[tuple[dict[str, Any], list[MockCallSpec]]],
    seeds: ExtractedSeeds,
    heap_base: int,
    n_extra: int = 12,
) -> list[tuple[dict[str, Any], list[MockCallSpec]]]:
    """Clone proven non-faulting (case, mocks) pairs while perturbing safe scalar/XMM/mock inputs."""
    if not passing_cases:
        return []
    out: list[tuple[dict[str, Any], list[MockCallSpec]]] = []
    scalar_choices = [0, 1, 2, 0xFFFFFFFFFFFFFFFF, 0x5555555555555555, 3, 7, 0x7FFFFFFF, 0xFFFFFFFE, 15, 31, 0x100]
    float_choices = [
        (0.0, 0.0, 0.0, 0.0),
        (-0.0, 1.5, -2.25, 0.5),
        (1.5, 1.5, 1.5, 1.5),
        (-3.5, 2.25, -0.75, 4.0),
        (0.125, -0.25, 8.5, -12.0),
    ]
    arg_names = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
    for ci in range(n_extra):
        base_case, base_mocks = passing_cases[ci % len(passing_cases)]
        nc = {
            "regs": dict(base_case["regs"]),
            "xmms": list(base_case["xmms"]),
            "stack_args": list(base_case["stack_args"]),
            "mem_writes": list(base_case["mem_writes"]),
            "mock_mode": base_case.get("mock_mode", "one"),
            "buf_mode": base_case.get("buf_mode", "hybrid_16"),
            "chain_len": base_case.get("chain_len", 2),
            "scalar_val": scalar_choices[ci % len(scalar_choices)],
            "float_val": base_case.get("float_val", 1.5),
        }
        sc = scalar_choices[ci % len(scalar_choices)]
        for ai, an in enumerate(arg_names):
            cur = nc["regs"].get(an, 0)
            if ai not in seeds.deref_args and not (heap_base <= cur < heap_base + 0x1000000):
                nc["regs"][an] = (sc + ai) & 0xFFFFFFFFFFFFFFFF
        for si in range(len(nc["stack_args"])):
            ai = 6 + si
            cur = nc["stack_args"][si]
            if ai not in seeds.deref_args and not (heap_base <= cur < heap_base + 0x1000000):
                nc["stack_args"][si] = (sc + si) & 0xFFFFFFFFFFFFFFFF
        ft = float_choices[ci % len(float_choices)]
        nc["xmms"] = [
            struct.pack("<ffff", ft[0] + xi * 0.25, ft[1] - xi * 0.5, ft[2], ft[3])
            for xi in range(8)
        ]
        nm = copy.deepcopy(base_mocks)
        for m in nm:
            tgt_rva = m.target_va - K_IMAGE_BASE
            if m.slot < K_VTBL_SLOT_START and tgt_rva not in seeds.call_ptr_rets and tgt_rva not in seeds.dynamic_mocks:
                is_ptr_seq = any(heap_base <= v < heap_base + 0x1000000 for v in (m.ret_rax_seq or [m.ret_rax]))
                if not is_ptr_seq:
                    mv = [0, 1, 0xFFFFFFFFFFFFFFFF, 2][(ci + m.slot) % 4]
                    m.ret_rax = mv
                    m.ret_rax_seq = [mv, (mv ^ 1) & 0xFFFFFFFFFFFFFFFF, 0, 1]
        out.append((nc, nm))
    return out


def spawn_kill_boost_cases(
    va: int,
    seeds: ExtractedSeeds,
    working_buf_mode: str,
    heap_base: int,
    tls_fs: int,
    vtable_writes: list[tuple[int, bytes]],
    elf_bytes: bytes | None = None,
    va_to_off_fn=None,
    base_passing: tuple[dict[str, Any], list[MockCallSpec]] | None = None,
) -> list[dict[str, Any]]:
    """Generate targeted edge-case inputs to kill surviving cold/idempotent/negative/float/bit-0 mutants."""
    def mk(**kw) -> dict[str, Any]:
        return build_sysv_case(
            va, seeds, heap_base, tls_fs, vtable_writes,
            elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn, **kw,
        )

    eq_xmms = [struct.pack("<ffff", 1.5, 1.5, 1.5, 1.5) for _ in range(8)]
    neg0_xmms = [struct.pack("<ffff", -0.0, 0.0, float("nan"), 1.0) for _ in range(8)]
    out = [
        mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="byte_5b", mock_mode="all1", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=2, float_val=0.5, buf_mode="byte_5a", mock_mode="alt01", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=0x5555555555555555, float_val=1.0, buf_mode="byte_55", mock_mode="flip", equal_scalar_args=True),
        mk(chain_len=3, scalar_val=0xFFFFFFFFFFFFFFFF, float_val=-1.0, buf_mode="byte_5a", mock_mode="one", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=0, float_val=0.0, buf_mode="byte_5a", mock_mode="zero", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=0x8000000080000000, float_val=1.5, buf_mode=working_buf_mode, mock_mode="flip", equal_scalar_args=True, xmms_override=eq_xmms),
        mk(chain_len=3, scalar_val=0x5A5A5A5A5A5A5A5A, float_val=-0.0, buf_mode="byte_5a", mock_mode="ptr", xmms_override=neg0_xmms),
        mk(chain_len=2, scalar_val=1, float_val=2.5, buf_mode="small_count", mock_mode="all1", equal_scalar_args=True),
        mk(chain_len=7, scalar_val=0xFFFFFFFFFFFFFFFD, float_val=0.0, buf_mode=working_buf_mode, mock_mode="zero"),
        mk(chain_len=2, scalar_val=0x7FFF4011, float_val=1.0, buf_mode="ptr_dense", mock_mode="ptr", equal_scalar_args=True),
        mk(chain_len=1, scalar_val=0xFFFFFFFF, float_val=-0.5, buf_mode="zero_base", mock_mode="alt01", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="rand_bits", mock_mode="one", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=2, float_val=1.0, buf_mode="byte_55", mock_mode="one", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=0, float_val=1.0, buf_mode="rand_bits", mock_mode="zero", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=0xFFFFFFFFFFFFFFFB, float_val=-1.5, buf_mode=working_buf_mode, mock_mode="all1", equal_scalar_args=True),
        mk(chain_len=2, scalar_val=0, float_val=0.0, buf_mode=working_buf_mode, mock_mode="zero", equal_scalar_args=True),
    ]
    if seeds.has_cxa_guard:
        out.insert(0, mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="all1", seed_globals=False))
        out.insert(1, mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="zero", seed_globals=False))
        out.insert(2, mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="all1"))
        out.insert(3, mk(chain_len=2, scalar_val=1, float_val=1.0, buf_mode="ptr_dense", mock_mode="zero"))
    if seeds.has_fp_mem or working_buf_mode == "fp_vec":
        out.insert(0, mk(chain_len=2, scalar_val=2, float_val=-3.5, buf_mode="fp_vec", mock_mode="zero", fp_variant=1, xmms_override=eq_xmms))
        out.insert(1, mk(chain_len=2, scalar_val=1, float_val=2.25, buf_mode="fp_vec", mock_mode="one", fp_variant=2, xmms_override=neg0_xmms))
    if base_passing is not None:
        bc, _ = base_passing
        for ai, vals in sorted(seeds.arg_cmps.items())[:2]:
            for v in vals[:2]:
                c2 = {k: (dict(val) if isinstance(val, dict) else list(val) if isinstance(val, list) else val) for k, val in bc.items()}
                anames = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
                if ai < 6:
                    c2["regs"][anames[ai]] = v
                elif ai - 6 < len(c2["stack_args"]):
                    c2["stack_args"][ai - 6] = v
                out.append(c2)
        for (ai, disp, mw), vals in sorted(seeds.mem_cmps.items())[:2]:
            for v in vals[:2]:
                c2 = {k: (dict(val) if isinstance(val, dict) else list(val) if isinstance(val, list) else val) for k, val in bc.items()}
                anames = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
                ptr = c2["regs"].get(anames[ai], 0) if ai < 6 else (c2["stack_args"][ai - 6] if ai - 6 < len(c2["stack_args"]) else 0)
                if heap_base <= ptr < heap_base + 0x1000000:
                    c2["mem_writes"].append((ptr + disp, (v & ((1 << (mw * 8)) - 1)).to_bytes(mw, "little")))
                    out.append(c2)
    return out


def repair_case_on_fault(
    va: int,
    case: dict[str, Any],
    mocks: list[MockCallSpec],
    orig_cap: dict[str, Any],
    heap_base: int,
    tls_fs: int,
    elf_bytes: bytes,
    va_to_off_fn,
    seeds: ExtractedSeeds,
    vtable_writes: list[tuple[int, bytes]] | None = None,
    func_size: int = 0,
) -> bool:
    """Inspect a faulting `orig` capture (`fault_regs`, `fault_caller_rip`) and patch cleanly in-place."""
    fault_sig = int(orig_cap.get("fault_sig", 0))
    fault_addr = int(orig_cap.get("fault_addr", "0x0"), 16)
    fault_rip_full = int(orig_cap.get("fault_rip", "0x0"), 16)
    fault_caller_rip = int(orig_cap.get("fault_caller_rip", "0x0"), 16)
    fault_regs = [int(x, 16) for x in orig_cap.get("fault_regs", [])]
    node0 = heap_base + K_NODE0_OFF
    node1 = heap_base + K_NODE1_OFF
    node2 = heap_base + K_NODE2_OFF
    all_nodes = [heap_base + off + 0x1000 for off in K_NODE_BASES_OFF] + [heap_base + K_LEAF_BASE_OFF + 0x1000]
    vtable_va = heap_base + K_VTABLE_OFF
    fn_stub_va = K_MOCK_STUB_BASE + K_VTBL_SLOT_START * K_MOCK_SLOT_STRIDE
    changed = False

    def _get_reg_val(canon: str | None) -> int | None:
        if not canon or len(fault_regs) != 16:
            return None
        ri = _REG_TO_FAULT_IDX.get(canon)
        return fault_regs[ri] if ri is not None else None

    def _try_mark_stack_out_calls() -> bool:
        for call_entry in reversed(orig_cap.get("calls", [])[-4:]):
            if not call_entry:
                continue
            try:
                cva = int(call_entry[0], 16)
            except ValueError:
                continue
            if not (K_IMAGE_BASE <= cva < K_IMAGE_BASE + _T.get_target().exec_segment_end):
                continue
            has_stk_arg = False
            for a_hex in call_entry[1:7]:
                try:
                    av = int(a_hex, 16)
                except ValueError:
                    continue
                if 0x109000000 <= av < 0x109200000:
                    has_stk_arg = True
                    break
            if has_stk_arg:
                qtgt = cva - K_IMAGE_BASE
                if seeds.out_ptr_calls.get(qtgt) != 0x3F or qtgt not in seeds.call_ptr_rets:
                    seeds.out_ptr_calls[qtgt] = 0x3F
                    seeds.call_ptr_rets.add(qtgt)
                    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                    return True
        return False

    if orig_cap.get("status") == "timeout" or fault_sig == 14:
        # First clamp oversized scalar GPRs / stack args AND non-deref heap GPRs down to tiny loop bounds (0..2)
        clamped_any = False
        for ai, an in enumerate(("rdi", "rsi", "rdx", "rcx", "r8", "r9")):
            rv = case["regs"].get(an, 0)
            if ai not in seeds.deref_args and (heap_base <= rv < heap_base + 0x1000000):
                seeds.scalar_args.add(ai)
                case["regs"][an] = 2
                clamped_any = True
            elif not (heap_base <= rv < heap_base + 0x1000000) and rv > 4:
                case["regs"][an] = 2
                clamped_any = True
        stk_list = case.get("stack_args", [])
        for si in range(len(stk_list)):
            sv = stk_list[si]
            if (6 + si) not in seeds.deref_args and (heap_base <= sv < heap_base + 0x1000000):
                seeds.scalar_args.add(6 + si)
                stk_list[si] = 2
                clamped_any = True
            elif not (heap_base <= sv < heap_base + 0x1000000) and sv > 4:
                stk_list[si] = 2
                clamped_any = True
        if clamped_any:
            return True
        if seeds.has_neg1_sentinel and case.get("buf_mode") != "neg1_table" and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=1, scalar_val=3, float_val=1.0,
                buf_mode="neg1_table", mock_mode="zero",
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            return True
        if case.get("buf_mode") == "small_count" and case.get("mock_mode") == "zero" and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=1, scalar_val=1, float_val=1.0,
                buf_mode="small_count", mock_mode="all1",
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            for m in mocks:
                if m.slot >= K_VTBL_SLOT_START:
                    m.ret_rax_seq = [1, 1, 1, 1]
                    m.ret_rax = 1
            return True
        if case.get("buf_mode") != "small_count" and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=1, scalar_val=2, float_val=1.0,
                buf_mode="small_count", mock_mode="zero",
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            return True
        if case.get("chain_len", 2) > 0 and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=0, scalar_val=1, float_val=1.0,
                buf_mode="zero_base", mock_mode="zero",
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            return True
        return False

    # 0. SIGFPE (divide by zero): replace 0 registers/scalars & memory divisors with 3
    if fault_sig == 8:
        for an in ("rdi", "rsi", "rdx", "rcx", "r8", "r9"):
            if case["regs"].get(an, 0) == 0:
                case["regs"][an] = 3
                changed = True
        in_image = K_IMAGE_BASE <= fault_rip_full < K_IMAGE_BASE + _T.get_target().exec_segment_end
        if in_image and len(fault_regs) == 16:
            frva = fault_rip_full - K_IMAGE_BASE
            fo_d = va_to_off_fn(frva)
            if fo_d is not None:
                di = list(_CS.disasm(elf_bytes[fo_d : min(len(elf_bytes), fo_d + 15)], frva, count=1))
                if di and di[0].operands:
                    op0 = di[0].operands[0]
                    if op0.type == X86_OP_MEM and op0.mem.base != X86_REG_INVALID:
                        bv = _get_reg_val(_GPR_CANON.get(di[0].reg_name(op0.mem.base), (None,))[0])
                        if bv is not None and heap_base <= bv + op0.mem.disp < heap_base + 0x0FE0000:
                            w = max(1, min(8, int(op0.size or 4)))
                            case["mem_writes"].append((bv + op0.mem.disp, (3).to_bytes(w, "little")))
                            changed = True
        if case.get("buf_mode") == "zero_base" and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=case.get("chain_len", 2), scalar_val=3, float_val=case.get("float_val", 1.5),
                buf_mode="hybrid_16", mock_mode=case.get("mock_mode", "one"),
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            return True
        return changed

    in_image = K_IMAGE_BASE <= fault_rip_full < K_IMAGE_BASE + _T.get_target().exec_segment_end
    in_stubs = K_MOCK_STUB_BASE <= fault_rip_full < K_MOCK_STUB_BASE + 0x10000

    # A. Out-of-function fault inside image (e.g. virtual method in .data.rel called dynamically): mock it!
    if in_image:
        fault_rva = fault_rip_full - K_IMAGE_BASE
        f_end = (va + func_size) if func_size > 0 else (lookup_func_range(va) or (va, va + 0x100000))[1]
        if not (va <= fault_rva < f_end):
            callee_rng = lookup_func_range(fault_rva)
            if callee_rng is not None:
                cva, cend = callee_rng
                if cva != va and (cend - cva) >= 5 and cva not in seeds.dynamic_mocks and len(seeds.dynamic_mocks) < 32:
                    seeds.dynamic_mocks.add(cva)
                    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                    return True

    # 1b. Write to RX mock stub range (`fnptr_fill=True` or `[0]=vtable_va` side-effect): switch off fnptr_fill/vtable write!
    if K_MOCK_STUB_BASE <= fault_addr < K_MOCK_STUB_BASE + 0x10000 and vtable_writes is not None:
        if case.get("buf_mode") != "vobj_array" and not case.get("no_zero_vtable"):
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=max(2, case.get("chain_len", 2)), scalar_val=1, float_val=case.get("float_val", 1.5),
                buf_mode="vobj_array", mock_mode="ptr", fnptr_fill=False,
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            return True
        if not case.get("no_zero_vtable"):
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=max(2, case.get("chain_len", 2)), scalar_val=1, float_val=case.get("float_val", 1.5),
                buf_mode="ptr_dense", mock_mode="ptr", fnptr_fill=False, no_zero_vtable=True,
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            rebuilt["no_zero_vtable"] = True
            case.update(rebuilt)
            return True
        return False

    # 1. OOB heap/index access (`past_heap_end` or below heap): demote non-deref args or switch to `small_count`
    if fault_addr >= heap_base + 0x0F00000 or (0x100000 <= fault_addr < heap_base):
        arg_names = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        demoted = False
        for ai, an in enumerate(arg_names):
            av_c = case["regs"].get(an, 0)
            if ai not in seeds.deref_args and (heap_base <= av_c < heap_base + 0x1000000):
                seeds.scalar_args.add(ai)
                case["regs"][an] = 0 if ai in seeds.arg_cmps else 1
                demoted = True
        if demoted:
            return True
        if (
            ins_m := ""
        ) == "" and fault_addr >= heap_base + 0x0F00000 and case.get("buf_mode") != "byte_ff" and vtable_writes is not None:
            # Check if faulting instruction is a bitmask sentinel test loop `test byte ptr [reg + d], imm`
            if in_image:
                _fr = fault_rip_full - K_IMAGE_BASE
                _fo = va_to_off_fn(_fr)
                if _fo is not None:
                    _di = list(_CS.disasm(elf_bytes[_fo : min(len(elf_bytes), _fo + 15)], _fr, count=1))
                    if _di and _di[0].mnemonic == "test" and _di[0].operands and _di[0].operands[0].type == X86_OP_MEM and _di[0].operands[0].size == 1:
                        rebuilt = build_sysv_case(
                            va, seeds, heap_base, tls_fs, vtable_writes,
                            chain_len=1, scalar_val=0xFFFFFFFFFFFFFFFF,
                            float_val=case.get("float_val", 1.5), buf_mode="byte_ff",
                            mock_mode="zero", elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                        )
                        case.update(rebuilt)
                        return True
        if case.get("buf_mode") not in ("small_count", "zero_base", "byte_ff") and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=min(2, case.get("chain_len", 2)), scalar_val=1,
                float_val=case.get("float_val", 1.5), buf_mode="small_count",
                mock_mode="zero", elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            return True

    # 2. Faulted jumping/calling non-executable address (`rip_oob`): use `fault_caller_rip` & `fault_regs`
    if not in_image and not in_stubs:
        seeds.has_icall = True
        if K_IMAGE_BASE <= fault_caller_rip < K_IMAGE_BASE + _T.get_target().exec_segment_end:
            crva = fault_caller_rip - K_IMAGE_BASE
            scan_s = max(va, crva - 12)
            cfo = va_to_off_fn(scan_s)
            if cfo is not None:
                cinsns = list(_CS.disasm(elf_bytes[cfo : cfo + (crva - scan_s) + 2], scan_s))
                for ci in reversed(cinsns):
                    if ci.address + ci.size == crva and ci.mnemonic in ("call", "jmp"):
                        for op in ci.operands:
                            if op.type == X86_OP_MEM and op.mem.base != X86_REG_INVALID:
                                bc = _GPR_CANON.get(ci.reg_name(op.mem.base), (None,))[0]
                                bv = _get_reg_val(bc)
                                if bv is not None and (
                                    (heap_base <= bv + op.mem.disp < heap_base + 0x0FE0000)
                                    or _is_seedable_global_rva((bv + op.mem.disp) - K_IMAGE_BASE, elf_bytes, va_to_off_fn)
                                ):
                                    case["mem_writes"].append((bv + op.mem.disp, struct.pack("<Q", fn_stub_va)))
                                    changed = True
                        break
        if changed:
            return True
        if fault_rip_full == vtable_va and not case.get("no_zero_vtable") and vtable_writes is not None:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=case.get("chain_len", 2), scalar_val=1, float_val=1.0,
                buf_mode="ptr_dense", mock_mode="ptr", fnptr_fill=True, no_zero_vtable=True,
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            rebuilt["no_zero_vtable"] = True
            case.update(rebuilt)
            _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
            return True
        if case.get("buf_mode") != "vobj_array" and vtable_writes is not None and fault_rip_full != vtable_va:
            rebuilt = build_sysv_case(
                va, seeds, heap_base, tls_fs, vtable_writes,
                chain_len=case.get("chain_len", 2), scalar_val=1, float_val=1.0,
                buf_mode="vobj_array", mock_mode="ptr", fnptr_fill=True,
                elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
            )
            case.update(rebuilt)
            _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
            return True
        target_ptr = fn_stub_va if fault_rip_full == vtable_va else vtable_va
        patch_b = struct.pack("<Q", target_ptr)
        for nv in all_nodes[:6]:
            if (nv, patch_b) not in case["mem_writes"]:
                case["mem_writes"].append((nv, patch_b))
                changed = True
        for an in ("rdi", "rsi", "rdx", "rcx", "r8", "r9"):
            av = case["regs"].get(an, 0)
            if (heap_base <= av < heap_base + 0x0FE0000) and (av, patch_b) not in case["mem_writes"]:
                case["mem_writes"].append((av, patch_b))
                changed = True
        for m in mocks:
            if m.slot < K_VTBL_SLOT_START and m.ret_rax_seq != [node0, node1, node2, heap_base + K_NODE_BASES_OFF[3] + 0x1000]:
                m.ret_rax_seq = [node0, node1, node2, heap_base + K_NODE_BASES_OFF[3] + 0x1000]
                m.ret_rax = node0
                changed = True
        return changed

    # 3. Fault inside current function: inspect faulting instruction, `fault_regs`, and backward 128 bytes
    fault_rva = fault_rip_full - K_IMAGE_BASE
    fo = va_to_off_fn(fault_rva)
    if fo is not None and 0 <= fo < len(elf_bytes):
        ins_f = list(_CS.disasm(elf_bytes[fo : min(len(elf_bytes), fo + 15)], fault_rva, count=1))
        if ins_f:
            ins = ins_f[0]
            fault_base_canon: str | None = None
            fault_index_canon: str | None = None
            fault_disp: int = 0
            is_icall_fault = ins.mnemonic in ("call", "jmp")
            for op in ins.operands:
                if op.type == X86_OP_MEM and (op.mem.base != X86_REG_INVALID or op.mem.index != X86_REG_INVALID):
                    if op.mem.base != X86_REG_INVALID:
                        rn = ins.reg_name(op.mem.base)
                        fault_base_canon = _GPR_CANON.get(rn, (None,))[0]
                    if op.mem.index != X86_REG_INVALID:
                        irn = ins.reg_name(op.mem.index)
                        fault_index_canon = _GPR_CANON.get(irn, (None,))[0]
                    fault_disp = op.mem.disp
                    break
                elif is_icall_fault and op.type == X86_OP_REG:
                    fault_base_canon = _GPR_CANON.get(ins.reg_name(op.reg), (None,))[0]

            base_val = _get_reg_val(fault_base_canon)
            if base_val is not None and (base_val >= (1 << 47) or (K_MOCK_STUB_BASE <= base_val < K_MOCK_STUB_BASE + 0x10000)) and vtable_writes is not None:
                if (is_icall_fault or seeds.has_icall) and case.get("buf_mode") != "vobj_ptr":
                    rebuilt = build_sysv_case(
                        va, seeds, heap_base, tls_fs, vtable_writes,
                        chain_len=max(3, case.get("chain_len", 2)), scalar_val=1, float_val=1.5,
                        buf_mode="vobj_ptr", mock_mode="ptr",
                        elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                    )
                    case.update(rebuilt)
                    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                    return True
                if case.get("buf_mode") != "ptr_dense":
                    rebuilt = build_sysv_case(
                        va, seeds, heap_base, tls_fs, vtable_writes,
                        chain_len=max(3, case.get("chain_len", 2)), scalar_val=1, float_val=1.5,
                        buf_mode="ptr_dense", mock_mode="ptr",
                        elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                    )
                    case.update(rebuilt)
                    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                    return True
            if base_val is not None and (base_val & 0xFFFF) == 0xBB41 and case.get("buf_mode") != "vobj_array" and vtable_writes is not None:
                # Read stub machine code (`mov r11d, imm32`) from vtable_va as an object ptr (e.g., T** array)
                rebuilt = build_sysv_case(
                    va, seeds, heap_base, tls_fs, vtable_writes,
                    chain_len=max(3, case.get("chain_len", 2)), scalar_val=1, float_val=1.5,
                    buf_mode="vobj_array", mock_mode="ptr",
                    elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                )
                case.update(rebuilt)
                _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                return True
            if is_icall_fault and base_val is not None:
                if heap_base <= base_val < heap_base + 0x0FE0000 and fault_addr >= heap_base:
                    case["mem_writes"].append((base_val + fault_disp, struct.pack("<Q", fn_stub_va)))
                    return True
            elif base_val is not None and not is_icall_fault:
                # Direct fault through a seedable global pointer in a GPR
                if _in_rw_mem(base_val + fault_disp - K_IMAGE_BASE):
                    gr = (base_val + fault_disp) - K_IMAGE_BASE
                    if _is_seedable_global_rva(gr, elf_bytes, va_to_off_fn):
                        seeds.ptr_globals.add(gr)
                        case["mem_writes"].append((base_val + fault_disp, struct.pack("<Q", node0)))
                        return True
                if base_val == 0 and fault_addr < 0x1000 and case.get("chain_len", 2) < 7 and case.get("buf_mode") != "vobj_array" and vtable_writes is not None:
                    rebuilt = build_sysv_case(
                        va, seeds, heap_base, tls_fs, vtable_writes,
                        chain_len=7, scalar_val=1, float_val=1.5,
                        buf_mode="ptr_dense", mock_mode="ptr",
                        elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                    )
                    case.update(rebuilt)
                    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                    return True

            if is_icall_fault and 0 <= fault_disp < 0x1000 and fault_base_canon:
                patch_b = struct.pack("<Q", fn_stub_va)
                for nv in all_nodes[:6]:
                    entry = (nv + fault_disp, patch_b)
                    if entry not in case["mem_writes"]:
                        case["mem_writes"].append(entry)
                        changed = True

            # Switch to ptr_dense if 8 mod 16 faulted on bad upper-half qword
            if not is_icall_fault and case.get("buf_mode") != "ptr_dense" and vtable_writes is not None and (
                (0x10000 <= fault_addr < heap_base) or fault_addr >= heap_base + 0x1000000
            ):
                rebuilt = build_sysv_case(
                    va, seeds, heap_base, tls_fs, vtable_writes,
                    chain_len=max(2, case.get("chain_len", 2)), scalar_val=1, float_val=1.5,
                    buf_mode="ptr_dense", mock_mode="ptr",
                    elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                )
                case.update(rebuilt)
                for m in mocks:
                    if m.slot < K_VTBL_SLOT_START:
                        m.ret_rax_seq = [node0, node1, node2, all_nodes[3]]
                        m.ret_rax = node0
                return True

            # Disassemble backward cleanly from `va` (eliminates mid-instruction x86-64 desync)
            prev_insns = []
            if 0 < fault_rva - va <= 16384:
                v_fo = va_to_off_fn(va)
                if v_fo is not None and fo > v_fo:
                    prev_insns = list(_CS.disasm(elf_bytes[v_fo : fo], va))[-120:]
            else:
                scan_lo = max(va, fault_rva - 256)
                s_fo = va_to_off_fn(scan_lo)
                if s_fo is not None and fo > s_fo:
                    prev_insns = list(_CS.disasm(elf_bytes[s_fo : fo], scan_lo))
            if prev_insns:
                if (
                    not is_icall_fault
                    and fault_index_canon
                    and (fault_addr >= heap_base + 0x1000000 or fault_addr < heap_base)
                ):
                    idx_demoted = False
                    for ai, an in enumerate(("rdi", "rsi", "rdx", "rcx", "r8", "r9")):
                        if fault_index_canon == an:
                            cur_iv = case["regs"].get(an, 0)
                            if (heap_base <= cur_iv < heap_base + 0x1000000) or cur_iv > 16:
                                seeds.scalar_args.add(ai)
                                case["regs"][an] = 0
                                idx_demoted = True
                            break
                    if idx_demoted:
                        return True
                    idx_reg_track = fault_index_canon
                    for p_idx in range(len(prev_insns) - 1, -1, -1):
                        pi = prev_insns[p_idx]
                        if (
                            pi.mnemonic in ("mov", "movsxd", "movsx", "movzx")
                            and len(pi.operands) >= 2
                            and pi.operands[0].type == X86_OP_REG
                            and _GPR_CANON.get(pi.reg_name(pi.operands[0].reg), (None,))[0] == idx_reg_track
                        ):
                            if pi.operands[1].type == X86_OP_REG:
                                nidx = _GPR_CANON.get(pi.reg_name(pi.operands[1].reg), (None,))[0]
                                if nidx:
                                    idx_reg_track = nidx
                                continue
                            if (
                                pi.operands[1].type == X86_OP_MEM
                                and pi.operands[1].mem.base != X86_REG_INVALID
                            ):
                                sc = _GPR_CANON.get(pi.reg_name(pi.operands[1].mem.base), (None,))[0]
                                sv = _get_reg_val(sc)
                                sd = pi.operands[1].mem.disp
                                opsz = 8 if pi.operands[1].size == 8 else 4
                                if sc == "rip":
                                    gr = pi.address + pi.size + sd
                                    if _is_seedable_global_rva(gr, elf_bytes, va_to_off_fn):
                                        case["mem_writes"].append((K_IMAGE_BASE + gr, b"\x00" * opsz))
                                        return True
                                elif sv is not None and (
                                    (heap_base <= sv + sd < heap_base + 0x0FE0000)
                                    or _is_seedable_global_rva((sv + sd) - K_IMAGE_BASE, elf_bytes, va_to_off_fn)
                                ):
                                    case["mem_writes"].append((sv + sd, b"\x00" * opsz))
                                    if -0x1000 <= sd < 0x8000:
                                        arg_idx = {"rdi": 0, "rsi": 1, "rdx": 2, "rcx": 3, "r8": 4, "r9": 5}.get(sc, 0)
                                        seeds.scalar_offs[(arg_idx, sd)] = opsz
                                    return True
                                break

                tracked_reg = fault_base_canon
                reg_deltas: dict[str, int] = {}
                for p_idx in range(len(prev_insns) - 1, -1, -1):
                    pi = prev_insns[p_idx]
                    for op in pi.operands:
                        if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP:
                            grva = pi.address + pi.size + op.mem.disp
                            if _is_seedable_global_rva(grva, elf_bytes, va_to_off_fn):
                                if grva not in seeds.ptr_globals and grva not in seeds.vtable_globals:
                                    if is_icall_fault:
                                        seeds.vtable_globals.add(grva)
                                        case["mem_writes"].append((K_IMAGE_BASE + grva, struct.pack("<Q", vtable_va)))
                                    else:
                                        seeds.ptr_globals.add(grva)
                                        case["mem_writes"].append((K_IMAGE_BASE + grva, struct.pack("<Q", node0)))
                                    changed = True
                        elif pi.mnemonic == "add" and len(pi.operands) == 2 and pi.operands[1].type == X86_OP_MEM and pi.operands[1].mem.base == X86_REG_RIP:
                            got_rva = pi.address + pi.size + pi.operands[1].mem.disp
                            gfo = va_to_off_fn(got_rva)
                            if gfo is not None and gfo + 8 <= len(elf_bytes):
                                (tp,) = struct.unpack_from("<q", elf_bytes, gfo)
                                if -0x10000 < tp < 0x10000 and tp not in seeds.tls_tpoffs:
                                    seeds.tls_tpoffs.add(tp)
                                    case["mem_writes"].append((tls_fs + tp, struct.pack("<Q", node0)))
                                    case["mem_writes"].append((node0 + 0x58, struct.pack("<Q", node1)))
                                    case["mem_writes"].append((node1, struct.pack("<Q", vtable_va)))
                                    changed = True

                    # Track add/sub reg, imm backward so loaded object pointers adjust correctly
                    if pi.mnemonic in ("add", "sub") and len(pi.operands) == 2 and pi.operands[0].type == X86_OP_REG and pi.operands[1].type == X86_OP_IMM:
                        rcg = _GPR_CANON.get(pi.reg_name(pi.operands[0].reg), (None,))[0]
                        if rcg:
                            d = pi.operands[1].imm if pi.mnemonic == "add" else -pi.operands[1].imm
                            reg_deltas[rcg] = reg_deltas.get(rcg, 0) + d

                    # Trace direct or indirect call return into `rax`
                    if tracked_reg == "rax" and pi.mnemonic == "call" and pi.operands:
                        if pi.operands[0].type == X86_OP_IMM:
                            c_tgt = pi.operands[0].imm
                            if c_tgt not in seeds.call_ptr_rets:
                                seeds.call_ptr_rets.add(c_tgt)
                                _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                                return True
                        else:
                            for m in mocks:
                                if m.slot >= K_VTBL_SLOT_START:
                                    m.ret_rax_seq = [node0, node1, node2, all_nodes[3]]
                                    m.ret_rax = node0
                            case["mock_mode"] = "ptr"
                            return True

                    # Trace backward mov tracked_reg, other_reg and mov tracked_reg, [src + pd]
                    if tracked_reg and pi.mnemonic == "mov" and len(pi.operands) >= 2 and pi.operands[0].type == X86_OP_REG:
                        dcg = _GPR_CANON.get(pi.reg_name(pi.operands[0].reg), (None,))[0]
                        if dcg == tracked_reg and pi.operands[1].type == X86_OP_REG:
                            scg = _GPR_CANON.get(pi.reg_name(pi.operands[1].reg), (None,))[0]
                            if scg:
                                tracked_reg = scg
                            continue
                    if tracked_reg and len(pi.operands) >= 2 and pi.operands[0].type == X86_OP_REG:
                        dcg = _GPR_CANON.get(pi.reg_name(pi.operands[0].reg), (None,))[0]
                        if dcg == tracked_reg and pi.operands[1].type == X86_OP_MEM and pi.operands[1].mem.base != X86_REG_INVALID and pi.operands[1].mem.index == X86_REG_INVALID:
                            src_rn = pi.reg_name(pi.operands[1].mem.base)
                            src_cg = _GPR_CANON.get(src_rn, (None,))[0]
                            pd = pi.operands[1].mem.disp
                            src_raw = _get_reg_val(src_cg)
                            src_val = (src_raw - reg_deltas.get(src_cg, 0)) if (src_raw is not None and src_cg) else src_raw
                            if src_cg in ("rbp", "rsp"):
                                for qi in range(p_idx - 1, -1, -1):
                                    qins = prev_insns[qi]
                                    if qins.mnemonic == "call" and qins.operands and qins.operands[0].type == X86_OP_IMM:
                                        qtgt = qins.operands[0].imm
                                        if qtgt not in seeds.out_ptr_calls:
                                            seeds.out_ptr_calls[qtgt] = 0x3F
                                            seeds.call_ptr_rets.add(qtgt)
                                            _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                                            return True
                                        break
                                if _try_mark_stack_out_calls():
                                    return True
                            elif src_val is not None and _in_rw_mem(src_val + pd - K_IMAGE_BASE):
                                gr = (src_val + pd) - K_IMAGE_BASE
                                if _is_seedable_global_rva(gr, elf_bytes, va_to_off_fn):
                                    target_w = vtable_va if is_icall_fault else node0
                                    if is_icall_fault:
                                        seeds.vtable_globals.add(gr)
                                    else:
                                        seeds.ptr_globals.add(gr)
                                    case["mem_writes"].append((src_val + pd, struct.pack("<Q", target_w)))
                                    return True
                            elif src_val is not None and heap_base <= src_val + pd < heap_base + 0x0FE0000:
                                src_addr = src_val + pd
                                wptr = vtable_va if is_icall_fault else (node2 if node1 <= src_addr < node1 + 0x10000 else node1)
                                case["mem_writes"].append((src_addr, struct.pack("<Q", wptr)))
                                if -0x1000 <= pd < 0x8000:
                                    seeds.node_ptr_offs.add(pd)
                                return True
                            if -0x1000 <= pd < 0x8000 and pd not in seeds.node_ptr_offs:
                                seeds.node_ptr_offs.add(pd)
                                pb = struct.pack("<Q", vtable_va if is_icall_fault else node1)
                                for nv in all_nodes[:6]:
                                    case["mem_writes"].append((nv + pd, pb))
                                for an in ("rdi", "rsi", "rdx", "rcx", "r8", "r9"):
                                    av = case["regs"].get(an, 0)
                                    if heap_base <= av < heap_base + 0x0FE0000 and heap_base <= av + pd < heap_base + 0x0FE0000:
                                        case["mem_writes"].append((av + pd, pb))
                                changed = True
                                tracked_reg = None

            if not changed and is_icall_fault and case.get("buf_mode") != "vobj_array" and vtable_writes is not None:
                rebuilt = build_sysv_case(
                    va, seeds, heap_base, tls_fs, vtable_writes,
                    chain_len=max(2, case.get("chain_len", 2)), scalar_val=1, float_val=1.5,
                    buf_mode="vobj_array", mock_mode="ptr", fnptr_fill=True,
                    elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
                )
                case.update(rebuilt)
                _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, va_to_off_fn)
                return True

    # 4. Null / small dereference (`fault_addr < 0x40000`): ensure non-scalar GPR + stack args & mocks return heap ptrs
    if fault_addr < 0x40000:
        arg_names = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        for ai, an in enumerate(arg_names):
            if ai in seeds.scalar_args:
                continue
            cur_v = case["regs"].get(an, 0)
            if not (heap_base <= cur_v < heap_base + 0x1000000):
                slot_ptr = heap_base + 0x100000 + ai * 0x40000 + 0x1000
                case["regs"][an] = slot_ptr
                buf = _fill_structured_buf(
                    -0x1000, 0x4000, node0, vtable_va, 1, 1.0, [], [], set(), set(), node1,
                    None, True, buf_mode="ptr_dense", arg_salt=ai,
                )
                case["mem_writes"].append((slot_ptr - 0x1000, buf))
                seeds.deref_args.setdefault(ai, (0, 0x400))
                seeds.uncond_deref_args.add(ai)
                changed = True
        stk_list = case.get("stack_args", [])
        for si in range(len(stk_list)):
            ai = 6 + si
            if ai in seeds.scalar_args:
                continue
            if not (heap_base <= stk_list[si] < heap_base + 0x1000000):
                slot_ptr = heap_base + 0x100000 + ai * 0x40000 + 0x1000
                stk_list[si] = slot_ptr
                buf = _fill_structured_buf(
                    -0x1000, 0x4000, node0, vtable_va, 1, 1.0, [], [], set(), set(), node1,
                    None, True, buf_mode="ptr_dense", arg_salt=ai,
                )
                case["mem_writes"].append((slot_ptr - 0x1000, buf))
                seeds.deref_args.setdefault(ai, (0, 0x400))
                seeds.uncond_deref_args.add(ai)
                changed = True
        for m in mocks:
            if m.slot < K_VTBL_SLOT_START and (not m.ret_rax_seq or any(not (heap_base <= v < heap_base + 0x1000000) for v in m.ret_rax_seq)):
                m.ret_rax_seq = [node0, node1, node2, heap_base + K_NODE_BASES_OFF[3] + 0x1000]
                m.ret_rax = node0
                changed = True

    if not changed and fault_addr < 0x1000:
        if _try_mark_stack_out_calls():
            return True

    if not changed and case.get("buf_mode") != "cyclic_list" and vtable_writes is not None and fault_addr < 0x1000:
        rebuilt = build_sysv_case(
            va, seeds, heap_base, tls_fs, vtable_writes,
            chain_len=1, scalar_val=1, float_val=1.0,
            buf_mode="cyclic_list", mock_mode="ptr",
            elf_bytes=elf_bytes, va_to_off_fn=va_to_off_fn,
        )
        case.update(rebuilt)
        return True

    return changed
