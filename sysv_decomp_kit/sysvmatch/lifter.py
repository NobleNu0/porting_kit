"""SysV-AMD64 x86-64 + SSE/AVX1/YMM256/BMI1 CFG-to-C++20 lifter (target addresses come from sysvmatch.target)."""
from __future__ import annotations

import json
import struct
from collections import deque
from dataclasses import dataclass, field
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

_MD = Cs(CS_ARCH_X86, CS_MODE_64)
_MD.detail = True

_COND_JCC = frozenset({
    "ja", "jae", "jb", "jbe", "je", "jg", "jge", "jl", "jle",
    "jne", "jno", "jnp", "jns", "jo", "jp", "js",
})

_GPR_CANON = {
    "al": ("rax", 1, 0), "ah": ("rax", 1, 8), "ax": ("rax", 2, 0), "eax": ("rax", 4, 0), "rax": ("rax", 8, 0),
    "bl": ("rbx", 1, 0), "bh": ("rbx", 1, 8), "bx": ("rbx", 2, 0), "ebx": ("rbx", 4, 0), "rbx": ("rbx", 8, 0),
    "cl": ("rcx", 1, 0), "ch": ("rcx", 1, 8), "cx": ("rcx", 2, 0), "ecx": ("rcx", 4, 0), "rcx": ("rcx", 8, 0),
    "dl": ("rdx", 1, 0), "dh": ("rdx", 1, 8), "dx": ("rdx", 2, 0), "edx": ("rdx", 4, 0), "rdx": ("rdx", 8, 0),
    "sil": ("rsi", 1, 0), "si": ("rsi", 2, 0), "esi": ("rsi", 4, 0), "rsi": ("rsi", 8, 0),
    "dil": ("rdi", 1, 0), "di": ("rdi", 2, 0), "edi": ("rdi", 4, 0), "rdi": ("rdi", 8, 0),
    "bpl": ("rbp", 1, 0), "bp": ("rbp", 2, 0), "ebp": ("rbp", 4, 0), "rbp": ("rbp", 8, 0),
    "spl": ("rsp", 1, 0), "sp": ("rsp", 2, 0), "esp": ("rsp", 4, 0), "rsp": ("rsp", 8, 0),
    "r8b": ("r8", 1, 0), "r8w": ("r8", 2, 0), "r8d": ("r8", 4, 0), "r8": ("r8", 8, 0),
    "r9b": ("r9", 1, 0), "r9w": ("r9", 2, 0), "r9d": ("r9", 4, 0), "r9": ("r9", 8, 0),
    "r10b": ("r10", 1, 0), "r10w": ("r10", 2, 0), "r10d": ("r10", 4, 0), "r10": ("r10", 8, 0),
    "r11b": ("r11", 1, 0), "r11w": ("r11", 2, 0), "r11d": ("r11", 4, 0), "r11": ("r11", 8, 0),
    "r12b": ("r12", 1, 0), "r12w": ("r12", 2, 0), "r12d": ("r12", 4, 0), "r12": ("r12", 8, 0),
    "r13b": ("r13", 1, 0), "r13w": ("r13", 2, 0), "r13d": ("r13", 4, 0), "r13": ("r13", 8, 0),
    "r14b": ("r14", 1, 0), "r14w": ("r14", 2, 0), "r14d": ("r14", 4, 0), "r14": ("r14", 8, 0),
    "r15b": ("r15", 1, 0), "r15w": ("r15", 2, 0), "r15d": ("r15", 4, 0), "r15": ("r15", 8, 0),
}

_ALL_GPRS = ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
_ARG_GPRS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
_VOLATILE_GPRS = frozenset({"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"})

from sysvmatch.target import try_get_target


def _stack_chk_fail_va() -> int | None:
    t = try_get_target()
    return t.stack_chk_fail_va if t else None


def _returns_twice_vas() -> frozenset[int]:
    t = try_get_target()
    return frozenset(t.returns_twice_vas) if t else frozenset()


def _is_table_base(cand: int, va: int, func_end: int) -> bool:
    """Jump-table bases live in rodata (or inline in the function itself)."""
    if va <= cand < func_end:
        return True
    t = try_get_target()
    return bool(t and t.layout and t.layout.in_rodata(cand))

_ABI_SIGS_CACHE: tuple[tuple[str, int | None], dict[int, dict[str, Any]], bool] | None = None


def _abi_index() -> tuple[dict[int, dict[str, Any]], bool]:
    """The target's ABI index (sysvmatch.abi_index): (signatures by VA, whether an index exists).

    Keyed by path and modification time, so a process that switches targets or re-runs the index sees the change."""
    global _ABI_SIGS_CACHE
    t = try_get_target()
    p = t.abi_signatures if (t and t.abi_signatures) else None
    try:
        key = (str(p), p.stat().st_mtime_ns if p is not None else None)
    except OSError:
        key = (str(p), None)
    if _ABI_SIGS_CACHE is not None and _ABI_SIGS_CACHE[0] == key:
        return _ABI_SIGS_CACHE[1], _ABI_SIGS_CACHE[2]
    mp: dict[int, dict[str, Any]] = {}
    loaded = False
    if key[1] is not None:
        try:
            raw = json.loads(p.read_text(encoding="utf-8")).get("sigs", {})
            mp = {int(k, 16): v for k, v in raw.items()}
            loaded = True
        except Exception:
            mp = {}
    _ABI_SIGS_CACHE = (key, mp, loaded)
    return mp, loaded


def _load_abi_sigs() -> dict[int, dict[str, Any]]:
    return _abi_index()[0]


def _get_abi_sig(va: int) -> dict[str, Any]:
    return _load_abi_sigs().get(va, {})


def _abi_ret_kind(va: int, default: str = "i64") -> str:
    """One return kind per function. With an ABI index, a function it does not list returns in rax (i64) and
    `default` (a call site's own reading of the result) is ignored; without one, `default` is the best guess."""
    sigs, loaded = _abi_index()
    return sigs.get(va, {}).get("r", "i64" if loaded else default)


def _abi_n_stk(va: int) -> int:
    s = _get_abi_sig(va)
    mx = max(s.get("in_s", 0), s.get("out_s", 0))
    if mx > 8:
        return 16
    if mx > 4:
        return 8
    return 4

# AVX/SSE FP compare predicates (Capstone alias suffix -> _CMP_* immediate 0..31)
_FP_CMP_PREDS: dict[str, int] = {
    "eq": 0, "eq_oq": 0,
    "lt": 1, "lt_os": 1,
    "le": 2, "le_os": 2,
    "unord": 3, "unord_q": 3,
    "neq": 4, "neq_uq": 4,
    "nlt": 5, "nlt_us": 5,
    "nle": 6, "nle_us": 6,
    "ord": 7, "ord_q": 7,
    "eq_uq": 8,
    "nge": 9, "nge_us": 9,
    "ngt": 10, "ngt_us": 10,
    "false": 11, "false_oq": 11,
    "neq_oq": 12,
    "ge": 13, "ge_os": 13,
    "gt": 14, "gt_os": 14,
    "true": 15, "true_uq": 15,
    "eq_os": 16,
    "lt_oq": 17,
    "le_oq": 18,
    "unord_s": 19,
    "neq_us": 20,
    "nlt_uq": 21,
    "nle_uq": 22,
    "ord_s": 23,
    "eq_us": 24,
    "nge_uq": 25,
    "ngt_uq": 26,
    "false_os": 27,
    "neq_os": 28,
    "ge_oq": 29,
    "gt_oq": 30,
    "true_us": 31,
}

# 128-bit packed integer binary intrinsics: base_mnem -> _mm_*
_SIMD_I128_BINOPS: dict[str, str] = {
    "paddb": "_mm_add_epi8",
    "paddw": "_mm_add_epi16",
    "paddd": "_mm_add_epi32",
    "paddq": "_mm_add_epi64",
    "paddsb": "_mm_adds_epi8",
    "paddsw": "_mm_adds_epi16",
    "paddusb": "_mm_adds_epu8",
    "paddusw": "_mm_adds_epu16",
    "psubb": "_mm_sub_epi8",
    "psubw": "_mm_sub_epi16",
    "psubd": "_mm_sub_epi32",
    "psubq": "_mm_sub_epi64",
    "psubsb": "_mm_subs_epi8",
    "psubsw": "_mm_subs_epi16",
    "psubusb": "_mm_subs_epu8",
    "psubusw": "_mm_subs_epu16",
    "pmullw": "_mm_mullo_epi16",
    "pmulld": "_mm_mullo_epi32",
    "pmulhw": "_mm_mulhi_epi16",
    "pmulhuw": "_mm_mulhi_epu16",
    "pmuludq": "_mm_mul_epu32",
    "pmuldq": "_mm_mul_epi32",
    "pmaddwd": "_mm_madd_epi16",
    "pmaddubsw": "_mm_maddubs_epi16",
    "pcmpeqb": "_mm_cmpeq_epi8",
    "pcmpeqw": "_mm_cmpeq_epi16",
    "pcmpeqd": "_mm_cmpeq_epi32",
    "pcmpeqq": "_mm_cmpeq_epi64",
    "pcmpgtb": "_mm_cmpgt_epi8",
    "pcmpgtw": "_mm_cmpgt_epi16",
    "pcmpgtd": "_mm_cmpgt_epi32",
    "pcmpgtq": "_mm_cmpgt_epi64",
    "pminsb": "_mm_min_epi8",
    "pminub": "_mm_min_epu8",
    "pminsw": "_mm_min_epi16",
    "pminuw": "_mm_min_epu16",
    "pminsd": "_mm_min_epi32",
    "pminud": "_mm_min_epu32",
    "pmaxsb": "_mm_max_epi8",
    "pmaxub": "_mm_max_epu8",
    "pmaxsw": "_mm_max_epi16",
    "pmaxuw": "_mm_max_epu16",
    "pmaxsd": "_mm_max_epi32",
    "pmaxud": "_mm_max_epu32",
    "pavgb": "_mm_avg_epu8",
    "pavgw": "_mm_avg_epu16",
    "punpcklbw": "_mm_unpacklo_epi8",
    "punpcklwd": "_mm_unpacklo_epi16",
    "punpckldq": "_mm_unpacklo_epi32",
    "punpcklqdq": "_mm_unpacklo_epi64",
    "punpckhbw": "_mm_unpackhi_epi8",
    "punpckhwd": "_mm_unpackhi_epi16",
    "punpckhdq": "_mm_unpackhi_epi32",
    "punpckhqdq": "_mm_unpackhi_epi64",
    "packsswb": "_mm_packs_epi16",
    "packssdw": "_mm_packs_epi32",
    "packuswb": "_mm_packus_epi16",
    "packusdw": "_mm_packus_epi32",
    "pshufb": "_mm_shuffle_epi8",
    "psignb": "_mm_sign_epi8",
    "psignw": "_mm_sign_epi16",
    "psignd": "_mm_sign_epi32",
    "psadbw": "_mm_sad_epu8",
    "phaddw": "_mm_hadd_epi16",
    "phaddd": "_mm_hadd_epi32",
    "phsubw": "_mm_hsub_epi16",
    "phsubd": "_mm_hsub_epi32",
}


@dataclass
class LiftResult:
    ok: bool
    va: int
    symbol: str
    cpp_code: str = ""
    ret_kind: str = "i64"
    uses_xmm_args: bool = False
    uses_stack_args: int = 0
    extern_calls: list[int] = field(default_factory=list)
    has_indirect_call: bool = False
    has_loop: bool = False
    has_switch: bool = False
    canary_elided: bool = False
    orig_local_hi_delta: int = 0
    orig_frame_size: int = 0
    caller_arg_masks: dict[int, tuple[int, int]] = field(default_factory=dict)
    tier_tag: str = "cfg"
    failure_reason: str = ""
    unsupported_mnemonics: list[str] = field(default_factory=list)
    line_vas: dict[int, int] = field(default_factory=dict)  # cpp_code line -> the instruction that emitted it

    @property
    def ir(self):
        """The function as a statement-level IR (sysvmatch.ir), each statement tagged with its instruction."""
        from sysvmatch import ir

        return ir.parse_function(self.cpp_code, self.line_vas)


def _ctype_u(sz: int) -> str:
    return {1: "uint8_t", 2: "uint16_t", 4: "uint32_t", 8: "uint64_t"}[sz]


def _ctype_s(sz: int) -> str:
    return {1: "int8_t", 2: "int16_t", 4: "int32_t", 8: "int64_t"}[sz]


def _sign_bit_u(sz: int) -> str:
    return {1: "0x80ULL", 2: "0x8000ULL", 4: "0x80000000ULL", 8: "0x8000000000000000ULL"}[sz]


def _reg_info(name: str) -> tuple[str, int, int]:
    return _GPR_CANON[name]


def _xmm_idx(name: str) -> int | None:
    if name.startswith("xmm") or name.startswith("ymm"):
        return int(name[3:])
    return None


def _cond_expr(cc: str) -> str:
    # Omit redundant outer parentheses on binary comparisons to satisfy -Werror,-Wparentheses-equality
    table = {
        "e": "fl_zf", "z": "fl_zf",
        "ne": "!fl_zf", "nz": "!fl_zf",
        "a": "!fl_cf && !fl_zf", "nbe": "!fl_cf && !fl_zf",
        "ae": "!fl_cf", "nb": "!fl_cf", "nc": "!fl_cf",
        "b": "fl_cf", "c": "fl_cf", "nae": "fl_cf",
        "be": "fl_cf || fl_zf", "na": "fl_cf || fl_zf",
        "g": "!fl_zf && (fl_sf == fl_of)", "nle": "!fl_zf && (fl_sf == fl_of)",
        "ge": "fl_sf == fl_of", "nl": "fl_sf == fl_of",
        "l": "fl_sf != fl_of", "nge": "fl_sf != fl_of",
        "le": "fl_zf || (fl_sf != fl_of)", "ng": "fl_zf || (fl_sf != fl_of)",
        "s": "fl_sf", "ns": "!fl_sf",
        "o": "fl_of", "no": "!fl_of",
        "p": "fl_pf", "pe": "fl_pf",
        "np": "!fl_pf", "po": "!fl_pf",
    }
    return table[cc]


def _prescan_inline_tables(code: bytes, va: int) -> list[int]:
    """Locate candidate inline RIP-relative jump-table base VAs inside `[va, va + len(code))`."""
    func_end = va + len(code)
    candidates: set[int] = set()
    for pos in range(1, len(code) - 5):
        # Match `48/49/4c/4d 8d <modrm_rip_rel> <disp32>` (`lea r64, [rip + disp32]`)
        if code[pos] == 0x8D and (code[pos + 1] & 0xC7) == 0x05 and (code[pos - 1] & 0xF0) == 0x40:
            (disp,) = struct.unpack_from("<i", code, pos + 2)
            tgt = va + pos + 6 + disp
            if va <= tgt <= func_end - 8:
                toff = tgt - va
                r0 = struct.unpack_from("<i", code, toff)[0]
                r1 = struct.unpack_from("<i", code, toff + 4)[0]
                t0 = tgt + r0
                t1 = tgt + r1
                if (va <= t0 < tgt or t0 >= tgt + 8) and (va <= t0 < func_end) and (va <= t1 < func_end):
                    candidates.add(tgt)
    return sorted(candidates)


# A PIC switch dispatch always ends `movsxd r, [base + idx*4]; add r, base; jmp r`. Block history is
# inherited across CFG edges, so an unrelated `lea [rip+table]` can still be in view at a later indirect
# `jmp` (for example a virtual tail call `mov rax, [rax+0xb0]; ...; jmp rax` inside a switch arm). Without
# this check that tail call is lifted as a second `switch` over the first table's targets, and it traps
# on every real function pointer.
_JT_REQUIRE_TABLE_DATAFLOW = True
# The table base is the `lea [rip+T]` into the register the `movsxd` indexes. Compilers hoist several
# table bases at once (`lea rcx,T3; lea rdx,T2; lea rsi,T1`), so "most recent rip-lea" picks T1 for all
# three switches, and the second and third trap on every real entry.
_JT_BASE_FROM_TABLE_REG = True
_JT_ARITH_WRITERS = frozenset({"add", "movsxd", "lea"})
# Per-frame zone for guest dynamic alloca (see `dyn_rsp` in lift_function). The native thread that runs
# lifted code needs a stack large enough for nested zones (reserve at least 8 MiB).
_ALLOCA_ZONE = 256 * 1024
_ALLOCA_GUARD = 4096


def _has_dynamic_rsp(insns: list[CsInsn]) -> bool:
    """True when the function sets `rsp` from a register other than `rbp` (dynamic alloca / VLA)."""
    return any(
        i.mnemonic == "mov" and len(i.operands) == 2 and i.operands[0].type == X86_OP_REG
        and i.operands[0].reg == X86_REG_RSP and i.operands[1].type == X86_OP_REG and i.operands[1].reg != X86_REG_RBP
        for i in insns
    )


def _jmp_reg_from_table_arith(jmp_insn: CsInsn, history: list[CsInsn]) -> bool:
    """True when the last write to the `jmp` register is table arithmetic (`add`/`movsxd`/`lea`)."""
    ops = jmp_insn.operands
    if not ops or ops[0].type != X86_OP_REG:
        return False
    jrn = jmp_insn.reg_name(ops[0].reg)
    if jrn not in _GPR_CANON:
        return False
    jg = _GPR_CANON[jrn][0]
    for pi in reversed(history):
        try:
            _rd, wr = pi.regs_access()
        except Exception:
            return False
        if any(_GPR_CANON.get(pi.reg_name(r), ("",))[0] == jg for r in wr):
            return pi.mnemonic in _JT_ARITH_WRITERS
    return False


def _try_resolve_table_at_jmp(
    jmp_insn: CsInsn,
    history: list[CsInsn],
    all_leas: dict[str, int],
    va: int,
    func_end: int,
    elf_bytes: bytes | None,
    va_to_off_fn,
    tb_starts: list[int] | None = None,
    code: bytes | None = None,
) -> tuple[list[int], int, int] | None:
    """Resolve `.rodata` or inline `.text` PIC 32-bit jump table from backward history."""
    if elf_bytes is None or va_to_off_fn is None:
        return None
    if not history:
        return None
    if _JT_REQUIRE_TABLE_DATAFLOW and not _jmp_reg_from_table_arith(jmp_insn, history):
        return None

    base_va: int | None = None
    bound: int | None = None
    bound_cond: str | None = None
    tbl_reg: str | None = None

    tbl_pos: int | None = None
    for pk in range(len(history) - 1, max(-1, len(history) - 9), -1):
        pi = history[pk]
        if pi.mnemonic == "movsxd" and len(pi.operands) == 2 and pi.operands[1].type == X86_OP_MEM:
            mb = pi.operands[1].mem.base
            if mb != X86_REG_INVALID and pi.reg_name(mb) in _GPR_CANON:
                tbl_reg = _GPR_CANON[pi.reg_name(mb)][0]
                tbl_pos = pk
                break

    if _JT_BASE_FROM_TABLE_REG and tbl_reg is not None and tbl_pos is not None:
        # Exact: follow the indexed register back through 64-bit register copies to its rip-lea.
        cur = tbl_reg
        for pk in range(tbl_pos - 1, -1, -1):
            pi = history[pk]
            try:
                _rd, wr = pi.regs_access()
            except Exception:
                break
            if not any(_GPR_CANON.get(pi.reg_name(r), ("",))[0] == cur for r in wr):
                continue
            ops2 = pi.operands
            if pi.mnemonic == "lea" and len(ops2) == 2 and ops2[1].type == X86_OP_MEM and ops2[1].mem.base == X86_REG_RIP:
                cand = pi.address + pi.size + ops2[1].mem.disp
                if _is_table_base(cand, va, func_end):
                    base_va = cand
                break
            if (pi.mnemonic == "mov" and len(ops2) == 2 and ops2[0].type == X86_OP_REG and ops2[1].type == X86_OP_REG
                    and _GPR_CANON.get(pi.reg_name(ops2[0].reg), ("", 0))[1] == 8
                    and pi.reg_name(ops2[1].reg) in _GPR_CANON):
                cur = _GPR_CANON[pi.reg_name(ops2[1].reg)][0]
                continue
            break

    # tbl_reg known: only its own lea (above) or its propagated value in all_leas (below) may be the base.
    want_reg = tbl_reg if _JT_BASE_FROM_TABLE_REG else None
    for k in range(len(history) - 1, -1, -1):
        pi = history[k]
        if base_va is None and pi.mnemonic == "lea" and len(pi.operands) == 2 and pi.operands[1].type == X86_OP_MEM:
            mem = pi.operands[1].mem
            if mem.base == X86_REG_RIP and want_reg is None:
                cand = pi.address + pi.size + mem.disp
                if _is_table_base(cand, va, func_end):
                    base_va = cand
        if bound is None and pi.mnemonic == "cmp" and len(pi.operands) == 2 and pi.operands[1].type == X86_OP_IMM:
            imm = pi.operands[1].imm
            if 1 <= imm <= 512:
                bound = imm
                if k + 1 < len(history) and history[k + 1].mnemonic in _COND_JCC:
                    bound_cond = history[k + 1].mnemonic

    if base_va is None and tbl_reg is not None and tbl_reg in all_leas:
        base_va = all_leas[tbl_reg]

    if base_va is None:
        return None

    foff = va_to_off_fn(base_va)
    if foff is None or foff < 0 or foff >= len(elf_bytes):
        return None

    next_tb = None
    if tb_starts:
        for s in tb_starts:
            if s > base_va:
                next_tb = s
                break

    def _valid_tgt(tva: int) -> bool:
        if not (va <= tva < func_end):
            return False
        if code is not None:
            off = tva - va
            if not list(_MD.disasm(code[off : min(len(code), off + 15)], tva, count=1)):
                return False
        return True

    def _read_entries(cnt: int) -> list[int] | None:
        if cnt < 2 or foff + cnt * 4 > len(elf_bytes):
            return None
        if next_tb is not None and base_va + cnt * 4 > next_tb:
            return None
        tgts: list[int] = []
        for ti in range(cnt):
            (rel,) = struct.unpack_from("<i", elf_bytes, foff + ti * 4)
            tva = base_va + rel
            if not _valid_tgt(tva):
                return None
            tgts.append(tva)
        return tgts

    # Try exact bound from `cmp` first
    if bound is not None:
        counts = [bound + 1, bound] if bound_cond not in ("jb", "jae") else [bound, bound + 1]
        for cnt in counts:
            tgts = _read_entries(cnt)
            if tgts is not None:
                return tgts, base_va, base_va + cnt * 4

    # Fallback: scan contiguous valid `int32_t` targets stopping cleanly at the next table start
    max_ti = 512
    if next_tb is not None:
        max_ti = min(max_ti, max(0, (next_tb - base_va) // 4))
    tgts: list[int] = []
    for ti in range(max_ti):
        if foff + (ti + 1) * 4 > len(elf_bytes):
            break
        (rel,) = struct.unpack_from("<i", elf_bytes, foff + ti * 4)
        tva = base_va + rel
        if not _valid_tgt(tva):
            break
        if base_va <= tva < base_va + (ti + 1) * 4:
            break
        tgts.append(tva)
    if len(tgts) >= 2:
        table_end = base_va + len(tgts) * 4
        while len(tgts) >= 2 and any(base_va <= t < table_end for t in tgts):
            tgts.pop()
            table_end = base_va + len(tgts) * 4
        if len(tgts) >= 2:
            return tgts, base_va, base_va + len(tgts) * 4
    return None


def _disasm_cfg(
    code: bytes,
    va: int,
    elf_bytes: bytes | None,
    va_to_off_fn,
    extra_roots: tuple[int, ...] = (),
) -> tuple[list[CsInsn], dict[int, list[int]], set[int], bool]:
    """Recursive-descent CFG disassembler ignoring inline switch tables and trailing padding.

    `extra_roots` are blocks reached other than by a jump (exception landing pads)."""
    func_end = va + len(code)
    decoded: dict[int, CsInsn] = {}
    jump_tables: dict[int, list[int]] = {}
    extra_roots = tuple(r for r in extra_roots if va < r < func_end)
    block_starts: set[int] = {va, *extra_roots}
    visited_starts: set[int] = set()
    inline_data: list[tuple[int, int]] = []
    tb_starts = _prescan_inline_tables(code, va)
    tb_start_set = set(tb_starts)
    block_history: dict[int, list[CsInsn]] = {va: [], **{r: [] for r in extra_roots}}
    all_leas: dict[str, int] = {}
    work: list[int] = [va, *extra_roots]

    def _in_inline_data(addr: int) -> bool:
        return any(lo <= addr < hi for lo, hi in inline_data)

    while work:
        start = work.pop(0)
        if start in visited_starts:
            continue
        if not (va <= start < func_end) or _in_inline_data(start) or start in tb_start_set:
            continue
        visited_starts.add(start)

        pc = start
        hist = list(block_history.get(start, []))[-44:]
        while va <= pc < func_end and not _in_inline_data(pc) and pc not in tb_start_set:
            if pc in decoded:
                break
            chunk = code[pc - va : min(len(code), pc - va + 15)]
            one = list(_MD.disasm(chunk, pc, count=1))
            if not one:
                return [], jump_tables, block_starts, False
            insn = one[0]
            decoded[pc] = insn
            hist.append(insn)
            mn = insn.mnemonic
            if mn == "lea" and len(insn.operands) == 2 and insn.operands[0].type == X86_OP_REG and insn.operands[1].type == X86_OP_MEM:
                mem = insn.operands[1].mem
                if mem.base == X86_REG_RIP:
                    cand = insn.address + insn.size + mem.disp
                    if _is_table_base(cand, va, func_end):
                        rn = insn.reg_name(insn.operands[0].reg)
                        if rn in _GPR_CANON:
                            all_leas[_GPR_CANON[rn][0]] = cand
            elif mn == "mov" and len(insn.operands) == 2 and insn.operands[0].type == X86_OP_REG and insn.operands[1].type == X86_OP_REG:
                drn = insn.reg_name(insn.operands[0].reg)
                srn = insn.reg_name(insn.operands[1].reg)
                if drn in _GPR_CANON and srn in _GPR_CANON:
                    dg = _GPR_CANON[drn][0]
                    sg = _GPR_CANON[srn][0]
                    if sg in all_leas:
                        all_leas[dg] = all_leas[sg]
                    else:
                        all_leas.pop(dg, None)
            nxt = pc + insn.size

            if mn in ("ret", "retq", "ud2", "int3"):
                break
            if mn == "call" and insn.operands and insn.operands[0].type == X86_OP_IMM and insn.operands[0].imm == _stack_chk_fail_va():
                break
            if mn in _COND_JCC:
                if insn.operands and insn.operands[0].type == X86_OP_IMM:
                    tgt = insn.operands[0].imm
                    if va <= tgt < func_end:
                        block_starts.add(tgt)
                        if tgt not in block_history:
                            block_history[tgt] = hist[-40:]
                        if tgt not in visited_starts:
                            work.append(tgt)
                if nxt < func_end:
                    block_starts.add(nxt)
                    if nxt not in block_history:
                        block_history[nxt] = hist[-40:]
                    if nxt not in visited_starts:
                        work.append(nxt)
                break
            if mn == "jmp":
                if insn.operands and insn.operands[0].type == X86_OP_IMM:
                    tgt = insn.operands[0].imm
                    if va <= tgt < func_end:
                        block_starts.add(tgt)
                        if tgt not in block_history:
                            block_history[tgt] = hist[-40:]
                        if tgt not in visited_starts:
                            work.append(tgt)
                else:
                    jt = _try_resolve_table_at_jmp(
                        insn, hist[-44:-1], all_leas, va, func_end, elf_bytes, va_to_off_fn,
                        tb_starts=tb_starts, code=code,
                    )
                    if jt is not None:
                        tgts, tb_lo, tb_hi = jt
                        jump_tables[insn.address] = tgts
                        if va <= tb_lo < func_end:
                            inline_data.append((tb_lo, tb_hi))
                        for t in tgts:
                            block_starts.add(t)
                            if t not in block_history:
                                block_history[t] = hist[-12:]
                            if t not in visited_starts:
                                work.append(t)
                break

            pc = nxt

    if not decoded:
        return [], jump_tables, block_starts, False

    insns = [decoded[a] for a in sorted(decoded) if not _in_inline_data(a)]
    return insns, jump_tables, block_starts, True


def _detect_canary_blocks(insns: list[CsInsn]) -> tuple[set[int], bool]:
    """Identify stack-canary check/fail boilerplate addresses to elide cleanly."""
    fail_addrs = set()
    for insn in insns:
        if insn.mnemonic == "call" and insn.operands and insn.operands[0].type == X86_OP_IMM:
            if insn.operands[0].imm == _stack_chk_fail_va():
                fail_addrs.add(insn.address)
    if not fail_addrs:
        return set(), False

    elide_addrs: set[int] = set(fail_addrs)
    for idx, insn in enumerate(insns):
        if insn.mnemonic == "jne" and insn.operands and insn.operands[0].type == X86_OP_IMM:
            if insn.operands[0].imm in fail_addrs:
                elide_addrs.add(insn.address)
                if idx > 0 and insns[idx - 1].mnemonic in ("cmp", "xor"):
                    elide_addrs.add(insns[idx - 1].address)
    return elide_addrs, True


def _orig_prologue_frame_info(insns: list[CsInsn], va: int) -> tuple[int, int]:
    """Compute (local_hi_delta, frame_size) for entry prologue pushes and sub rsp allocation."""
    pushes = 0
    sub_imm = 0
    started = False
    for insn in insns[:24]:
        mn = insn.mnemonic
        ops = insn.operands
        if mn in _COND_JCC or mn in ("jmp", "call", "ret"):
            break
        if mn == "push":
            pushes += 1
            started = True
        elif mn == "mov" and ops and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RBP:
            continue
        elif mn == "sub" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RSP and ops[1].type == X86_OP_IMM:
            imm = int(ops[1].imm)
            if 0 < imm <= 0x10000:
                sub_imm = imm
            break
        elif started:
            break
    local_hi_delta = max(0, (1 + pushes) * 8)
    return local_hi_delta, local_hi_delta + sub_imm


def _compute_caller_arg_masks(insns: list[CsInsn], va: int) -> dict[int, tuple[int, int]]:
    """For each direct callee target VA, estimate union of (int_arg_mask, xmm_arg_mask) written before call."""
    out: dict[int, tuple[int, int]] = {}
    arg_idx = {"rdi": 0, "rsi": 1, "rdx": 2, "rcx": 3, "r8": 4, "r9": 5}

    for idx, insn in enumerate(insns):
        if insn.mnemonic != "call" or not insn.operands or insn.operands[0].type != X86_OP_IMM:
            continue
        tgt = insn.operands[0].imm
        imask = 0
        xmask = 0
        # Walk backward in current basic block up to 24 instructions
        for k in range(idx - 1, max(-1, idx - 25), -1):
            pi = insns[k]
            pm = pi.mnemonic
            if pm in ("call", "jmp", "ret") or pm in _COND_JCC:
                break
            if pm == "xor" and len(pi.operands) == 2 and pi.operands[0].type == X86_OP_REG and pi.operands[1].type == X86_OP_REG and pi.operands[0].reg == pi.operands[1].reg:
                rn = pi.reg_name(pi.operands[0].reg)
                if rn in _GPR_CANON:
                    cg = _GPR_CANON[rn][0]
                    if cg in arg_idx:
                        imask |= 1 << arg_idx[cg]
            elif pi.operands:
                op0 = pi.operands[0]
                if op0.type == X86_OP_REG:
                    rn = pi.reg_name(op0.reg)
                    if rn in _GPR_CANON:
                        cg = _GPR_CANON[rn][0]
                        if cg in arg_idx and pm not in ("cmp", "test", "bt", "push"):
                            imask |= 1 << arg_idx[cg]
                    else:
                        xi = _xmm_idx(rn)
                        if xi is not None and xi < 8 and pm not in ("ucomiss", "vucomiss", "ucomisd", "vucomisd", "comiss", "vcomiss", "comisd", "vcomisd", "vptest", "ptest"):
                            xmask |= 1 << xi
                elif op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RSP and 0 <= op0.mem.disp <= 120 and (op0.mem.disp % 8) == 0:
                    imask |= 1 << (6 + op0.mem.disp // 8)
            if k == 0:
                # Entry block: entry parameters could still be live-through if passed straight in!
                imask |= 0x3F
        # Always include bit 0 if empty (at least rdi or whatever is passed) - leave exact union otherwise
        prev_i, prev_x = out.get(tgt, (0, 0))
        out[tgt] = (prev_i | imask, prev_x | xmask)
    return out


def _call_result_kind(
    insns: list[CsInsn],
    call_idx: int,
    func_end: int,
    idx_by_addr: dict[int, int] | None = None,
    func_ret_kind: str = "i64",
) -> str:
    """Detect via CFG walk if post-call code consumes xmm0+xmm1, xmm0, or rdx."""
    reads_xmm0 = False
    reads_xmm1 = False
    reads_rdx = False
    reads_rax = False
    xmm0_depth: int | None = None
    rax_depth: int | None = None

    _rmw_sse_mns = frozenset({
        "addss", "subss", "mulss", "divss", "minss", "maxss",
        "addsd", "subsd", "mulsd", "divsd", "minsd", "maxsd",
        "addps", "subps", "mulps", "divps", "minps", "maxps",
        "addpd", "subpd", "mulpd", "divpd", "minpd", "maxpd",
        "xorps", "orps", "andps", "andnps",
        "xorpd", "orpd", "andpd", "andnpd",
        "pxor", "por", "pand", "pandn",
        "pinsrb", "pinsrw", "pinsrd", "pinsrq",
        "shufps", "shufpd", "unpcklps", "unpckhps", "unpcklpd", "unpckhpd",
    })

    start_idx = call_idx + 1
    q: list[tuple[int, frozenset[str], int]] = [(start_idx, frozenset(), 0)]
    seen: set[tuple[int, frozenset[str]]] = set()
    steps = 0
    while q and steps < 64:
        cur_i, written, depth = q.pop(0)
        while 0 <= cur_i < len(insns) and steps < 64:
            st = (cur_i, written)
            if st in seen:
                break
            seen.add(st)
            steps += 1
            depth += 1
            ni = insns[cur_i]
            nm = ni.mnemonic
            if nm == "call" or nm in ("ud2", "int3", "int"):
                break
            if nm == "ret":
                if func_ret_kind in ("xmm", "xmm2") and "xmm0" not in written:
                    reads_xmm0 = True
                    if xmm0_depth is None:
                        xmm0_depth = depth
                if func_ret_kind == "xmm2" and "xmm1" not in written:
                    reads_xmm1 = True
                if func_ret_kind == "i128" and "rdx" not in written:
                    reads_rdx = True
                break
            nops = ni.operands
            is_self_zero = (
                (nm in ("xor", "pxor", "xorps", "xorpd", "sub")
                 and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                or (nm in ("vxorps", "vxorpd", "vpxor", "vsubps", "vsubpd", "vpsubb", "vpsubw", "vpsubd", "vpsubq")
                    and len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
            )
            read_ops = (
                []
                if is_self_zero
                else (
                    nops
                    if (nm in ("cmp", "test", "bt", "ucomiss", "vucomiss", "ucomisd", "vucomisd", "comiss", "comisd", "vcomiss", "vcomisd", "vptest", "ptest")
                        or nm in ("add", "sub", "adc", "sbb", "and", "or", "xor", "imul", "shl", "sal", "shr", "sar", "rol", "ror")
                        or (nm in _rmw_sse_mns and len(nops) <= 2))
                    else nops[1:]
                )
            )
            for ro in read_ops:
                if ro.type == X86_OP_REG:
                    rn = ni.reg_name(ro.reg)
                    xi = _xmm_idx(rn)
                    if xi == 0 and "xmm0" not in written:
                        reads_xmm0 = True
                        if xmm0_depth is None:
                            xmm0_depth = depth
                    elif xi == 1 and "xmm1" not in written:
                        reads_xmm1 = True
                    elif rn in _GPR_CANON:
                        cg = _GPR_CANON[rn][0]
                        if cg in ("rax", "rdx") and cg not in written:
                            if cg == "rax":
                                reads_rax = True
                                if rax_depth is None:
                                    rax_depth = depth
                            else:
                                reads_rdx = True
                elif ro.type == X86_OP_MEM:
                    for mr in (ro.mem.base, ro.mem.index):
                        if mr != X86_REG_INVALID:
                            rn = ni.reg_name(mr)
                            if rn in _GPR_CANON:
                                cg = _GPR_CANON[rn][0]
                                if cg == "rax" and "rax" not in written:
                                    reads_rax = True
                                    if rax_depth is None:
                                        rax_depth = depth
                                elif cg == "rdx" and "rdx" not in written:
                                    reads_rdx = True
            if nm in ("cdq", "cqo", "cwd", "cdqe", "cwde", "cbw") or (nm in ("mul", "imul") and len(nops) == 1):
                if "rax" not in written:
                    reads_rax = True
                    if rax_depth is None:
                        rax_depth = depth
            elif nm in ("div", "idiv"):
                if "rax" not in written:
                    reads_rax = True
                    if rax_depth is None:
                        rax_depth = depth
                if "rdx" not in written:
                    reads_rdx = True
            nw = set(written)
            if nm in ("cdq", "cqo", "cwd"):
                nw.add("rdx")
            elif nm in ("cdqe", "cwde", "cbw"):
                nw.add("rax")
            elif nm in ("rdtsc", "rdtscp", "div", "idiv") or (nm in ("mul", "imul") and len(nops) == 1):
                nw.add("rax")
                nw.add("rdx")
            if nops and nops[0].type == X86_OP_REG and nm not in ("cmp", "test", "bt", "ucomiss", "vucomiss", "ucomisd", "vucomisd", "comiss", "comisd", "vcomiss", "vcomisd", "vptest", "ptest"):
                wrn = ni.reg_name(nops[0].reg)
                wxi = _xmm_idx(wrn)
                if wxi == 0:
                    nw.add("xmm0")
                elif wxi == 1:
                    nw.add("xmm1")
                elif wrn in _GPR_CANON and _GPR_CANON[wrn][0] in ("rax", "rdx"):
                    nw.add(_GPR_CANON[wrn][0])
            nw_fs = frozenset(nw)
            if nm == "jmp":
                if idx_by_addr and nops and nops[0].type == X86_OP_IMM and nops[0].imm in idx_by_addr:
                    q.append((idx_by_addr[nops[0].imm], nw_fs, depth))
                break
            if nm in _COND_JCC:
                if idx_by_addr and nops and nops[0].type == X86_OP_IMM and nops[0].imm in idx_by_addr:
                    q.append((idx_by_addr[nops[0].imm], nw_fs, depth))
                q.append((cur_i + 1, nw_fs, depth))
                break
            written = nw_fs
            cur_i += 1
    if reads_xmm0 and (not reads_rax or (xmm0_depth is not None and rax_depth is not None and xmm0_depth < rax_depth)):
        if reads_xmm1:
            return "xmm2"
        return "xmm"
    if reads_rdx:
        return "i128"
    return "i64"


def _call_site_out_stk(insns: list[CsInsn], call_idx: int, block_starts: set[int]) -> int:
    """Count outgoing stack-argument slots [rsp + disp] prepared immediately before a call/tail-jmp."""
    max_k = 4
    lo = max(0, call_idx - 24)
    for k in range(call_idx - 1, lo - 1, -1):
        ins = insns[k]
        mn = ins.mnemonic
        if mn == "call" or mn == "ret" or (mn == "jmp" and k != call_idx):
            break
        if ins.operands and ins.operands[0].type == X86_OP_REG and ins.operands[0].reg == X86_REG_RSP and mn in ("sub", "add", "lea", "mov"):
            break
        for op in ins.operands[:1]:
            if op.type == X86_OP_MEM and op.mem.base == X86_REG_RSP and op.mem.index == 0 and 0 <= op.mem.disp < 128 and (op.mem.disp % 8) == 0:
                slot_k = (op.mem.disp // 8) + 1
                if slot_k > max_k:
                    max_k = slot_k
        if ins.address in block_starts:
            break
    if max_k > 8:
        return 16
    if max_k > 4:
        return 8
    return 4


def _cpp_ret_type(rk: str) -> str:
    return {"xmm": "__m128", "xmm2": "svm::RetXmm2", "i128": "svm::Ret128"}.get(rk, "uint64_t")


def _try_fast_idiomatic(insns: list[CsInsn], va: int, sym: str) -> LiftResult | None:
    """Fast idiomatic lift for trivial 1..3 instruction stubs/getters/thunks."""
    core = [i for i in insns if i.mnemonic not in ("nop", "endbr64", "int3")]
    if not core:
        return None
    if len(core) == 1 and core[0].mnemonic == "ret":
        cpp = f'#include "svm_runtime.hpp"\nextern "C" SVM_SYSV_ABI uint64_t {sym}() {{ return 0ULL; }}\n'
        return LiftResult(ok=True, va=va, symbol=sym, cpp_code=cpp, ret_kind="void", tier_tag="fast_ret")
    if len(core) == 2 and core[1].mnemonic == "ret":
        i0 = core[0]
        if i0.mnemonic == "xor" and i0.operands[0].type == X86_OP_REG and i0.operands[1].type == X86_OP_REG:
            if i0.operands[0].reg == i0.operands[1].reg and _reg_info(i0.reg_name(i0.operands[0].reg))[0] == "rax":
                cpp = f'#include "svm_runtime.hpp"\nextern "C" SVM_SYSV_ABI uint64_t {sym}() {{ return 0ULL; }}\n'
                return LiftResult(ok=True, va=va, symbol=sym, cpp_code=cpp, ret_kind="i64", tier_tag="fast_zero")
        if i0.mnemonic == "mov" and i0.operands[0].type == X86_OP_REG and i0.operands[1].type == X86_OP_IMM:
            rname, sz, _ = _reg_info(i0.reg_name(i0.operands[0].reg))
            if rname == "rax":
                imm = i0.operands[1].imm & ((1 << (sz * 8)) - 1)
                cpp = f'#include "svm_runtime.hpp"\nextern "C" SVM_SYSV_ABI uint64_t {sym}() {{ return {imm}ULL; }}\n'
                return LiftResult(ok=True, va=va, symbol=sym, cpp_code=cpp, ret_kind=f"i{sz * 8}", tier_tag="fast_const")
    if len(core) == 1 and core[0].mnemonic == "jmp" and core[0].operands[0].type == X86_OP_IMM:
        tgt = core[0].operands[0].imm
        if tgt != va:
            rk = _abi_ret_kind(va, _abi_ret_kind(tgt, "i64"))
            rt = _cpp_ret_type(rk)
            ns = max(_abi_n_stk(va), _abi_n_stk(tgt))
            stk_types = ", ".join(["uint64_t"] * ns)
            stk_params = ", ".join(f"uint64_t s{k}" for k in range(ns))
            stk_args = ", ".join(f"s{k}" for k in range(ns))
            imask = (1 << (6 + ns)) - 1 if ns > 4 else 0x3F
            cpp = (
                '#include "svm_runtime.hpp"\n'
                f'extern "C" SVM_SYSV_ABI {rt} __svm_va_{tgt:08x}(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, '
                f'{stk_types}, '
                '__m128, __m128, __m128, __m128, __m128, __m128, __m128, __m128);\n'
                f'extern "C" SVM_SYSV_ABI {rt} {sym}(uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, uint64_t r8, uint64_t r9, '
                f'{stk_params}, '
                '__m128 x0, __m128 x1, __m128 x2, __m128 x3, __m128 x4, __m128 x5, __m128 x6, __m128 x7) {\n'
                f'    return __svm_va_{tgt:08x}(rdi, rsi, rdx, rcx, r8, r9, {stk_args}, x0, x1, x2, x3, x4, x5, x6, x7);\n'
                '}\n'
            )
            return LiftResult(
                ok=True, va=va, symbol=sym, cpp_code=cpp, ret_kind=rk,
                uses_xmm_args=True, uses_stack_args=ns, extern_calls=[tgt],
                caller_arg_masks={tgt: (imask, 0xFF)}, tier_tag="fast_thunk",
            )
    return None


def _parse_fp_cmp_mnem(mn: str) -> tuple[bool, bool, str, int] | None:
    """Parse `(v)cmp<pred>(ps|pd|ss|sd)` -> `(is_vex, is_scalar_double, kind, imm)`."""
    is_vex = mn.startswith("v")
    core = mn[1:] if is_vex else mn
    if not core.startswith("cmp"):
        return None
    suf = core[-2:]
    if suf not in ("ps", "pd", "ss", "sd"):
        return None
    pred = core[3:-2]
    if pred not in _FP_CMP_PREDS:
        return None
    return is_vex, (suf in ("pd", "sd")), suf, _FP_CMP_PREDS[pred]


def lift_function(
    va: int,
    code: bytes,
    symbol: str | None = None,
    elf_bytes: bytes | None = None,
    va_to_off_fn=None,
) -> LiftResult:
    """Lift one SysV-AMD64 function (machine code `code` at RVA `va`) to freestanding C++20."""
    sym = symbol or f"cand_{va:08x}"
    func_end = va + len(code)
    try:
        from sysvmatch.eh_tables import function_eh

        eh = function_eh(va)
    except Exception:
        eh = None
    insns, jump_tables, block_starts, decoded_ok = _disasm_cfg(
        code, va, elf_bytes, va_to_off_fn, tuple(eh.landing_pads) if eh else ())
    if not decoded_ok or not insns:
        return LiftResult(ok=False, va=va, symbol=sym, failure_reason="disasm_incomplete")

    fast = _try_fast_idiomatic(insns, va, sym)
    if fast is not None:
        return fast

    elide_addrs, canary_elided = _detect_canary_blocks(insns)
    orig_local_hi_delta, orig_frame_size = _orig_prologue_frame_info(insns, va)
    caller_arg_masks = _compute_caller_arg_masks(insns, va)

    extern_calls: list[int] = []
    extern_set: set[int] = set()
    has_indirect_call = False
    has_loop = False
    has_switch = bool(jump_tables)
    uses_xmm_args = False

    for idx, insn in enumerate(insns):
        if insn.address in elide_addrs:
            continue
        mn = insn.mnemonic
        if mn in _COND_JCC or mn == "jmp":
            op0 = insn.operands[0]
            if op0.type == X86_OP_IMM:
                tgt = op0.imm
                if va <= tgt < func_end:
                    block_starts.add(tgt)
                    if tgt <= insn.address:
                        has_loop = True
                else:
                    if tgt != va and tgt not in extern_set:
                        extern_set.add(tgt)
                        extern_calls.append(tgt)
            elif insn.address in jump_tables:
                for tgt in jump_tables[insn.address]:
                    block_starts.add(tgt)
                    if tgt <= insn.address:
                        has_loop = True
            elif mn == "jmp":
                has_indirect_call = True
        elif mn == "call":
            op0 = insn.operands[0]
            if op0.type == X86_OP_IMM:
                tgt = op0.imm
                if tgt != va and tgt not in extern_set:
                    extern_set.add(tgt)
                    extern_calls.append(tgt)
            else:
                has_indirect_call = True

        for op in insn.operands:
            if op.type == X86_OP_REG:
                xi = _xmm_idx(insn.reg_name(op.reg))
                if xi is not None and xi < 8:
                    uses_xmm_args = True

    # Determine return kind from instructions preceding `ret`
    reads_xmm0_ret = False
    reads_rax_ret = False
    reads_rdx_ret = False
    has_ret = False
    for idx, insn in enumerate(insns):
        if insn.address in elide_addrs:
            continue
        if insn.mnemonic == "ret":
            has_ret = True
            for k in range(idx - 1, max(-1, idx - 8), -1):
                pi = insns[k]
                if pi.operands and pi.operands[0].type == X86_OP_REG:
                    rn = pi.reg_name(pi.operands[0].reg)
                    if rn.startswith("xmm0") or rn.startswith("ymm0"):
                        reads_xmm0_ret = True
                        break
                    if rn in _GPR_CANON and _GPR_CANON[rn][0] == "rax":
                        reads_rax_ret = True
                        break
                    if rn in _GPR_CANON and _GPR_CANON[rn][0] == "rdx":
                        reads_rdx_ret = True

    idx_by_addr = {ins.address: i for i, ins in enumerate(insns)}
    _rax_implicit_mnems = frozenset({
        "mul", "imul", "div", "idiv", "cdqe", "cwde", "cbw", "cqo", "cdq", "cwd",
        "cmpxchg", "xadd", "xchg", "lahf", "rdtsc", "rdtscp", "cpuid",
        "lodsb", "lodsw", "lodsd", "lodsq", "scasb", "scasw", "scasd", "scasq",
    })
    has_unwritten_ret_path = False
    if has_ret and not reads_xmm0_ret and insns:
        bfs_q: deque[tuple[int, bool]] = deque([(0, False)])
        bfs_seen: set[tuple[int, bool]] = set()
        bfs_steps = 0
        while bfs_q and bfs_steps < 4000 and not has_unwritten_ret_path:
            cur_idx, wrote = bfs_q.popleft()
            while 0 <= cur_idx < len(insns) and bfs_steps < 4000:
                st = (cur_idx, wrote)
                if st in bfs_seen:
                    break
                bfs_seen.add(st)
                bfs_steps += 1
                ins = insns[cur_idx]
                if ins.address in elide_addrs:
                    cur_idx += 1
                    continue
                mn = ins.mnemonic
                ops = ins.operands
                if mn == "ret":
                    if not wrote:
                        has_unwritten_ret_path = True
                    break
                if mn in ("ud2", "int3"):
                    break
                if mn == "jmp":
                    if ins.address in jump_tables:
                        for jt in jump_tables[ins.address]:
                            if jt in idx_by_addr:
                                bfs_q.append((idx_by_addr[jt], wrote))
                    elif ops and ops[0].type == X86_OP_IMM and ops[0].imm in idx_by_addr:
                        bfs_q.append((idx_by_addr[ops[0].imm], wrote))
                    break
                if mn in _COND_JCC:
                    if ops and ops[0].type == X86_OP_IMM and ops[0].imm in idx_by_addr:
                        bfs_q.append((idx_by_addr[ops[0].imm], wrote))
                    bfs_q.append((cur_idx + 1, wrote))
                    break
                if mn == "call":
                    ck_c = (
                        _abi_ret_kind(ops[0].imm, _call_result_kind(insns, cur_idx, func_end, idx_by_addr))
                        if (ops and ops[0].type == X86_OP_IMM)
                        else _call_result_kind(insns, cur_idx, func_end, idx_by_addr)
                    )
                    wrote = (ck_c not in ("xmm", "xmm2"))
                elif mn in _rax_implicit_mnems:
                    wrote = True
                elif (
                    mn not in ("cmp", "test", "bt", "push")
                    and ops
                    and ops[0].type == X86_OP_REG
                ):
                    rn = ins.reg_name(ops[0].reg)
                    if rn in _GPR_CANON and _GPR_CANON[rn][0] == "rax":
                        wrote = True
                cur_idx += 1

    abi_ret = _abi_ret_kind(va, "i64")
    if _abi_index()[1]:  # the index decides, so this definition agrees with every caller's declaration
        ret_kind = abi_ret if abi_ret != "i64" else ("void" if has_unwritten_ret_path else "i64")
    elif abi_ret in ("i128", "xmm", "xmm2"):
        ret_kind = abi_ret
    elif reads_xmm0_ret and not reads_rax_ret:
        ret_kind = "xmm"
    elif has_unwritten_ret_path:
        ret_kind = "void"
    elif reads_rdx_ret and reads_rax_ret:
        ret_kind = "i128"
    elif not has_ret and not extern_calls and not has_indirect_call:
        ret_kind = "i64"
    else:
        ret_kind = "i64"

    # Compute stack-arg count (4, 8, or 16) across function, own LEA/stack accesses, and callees
    need_stk = _abi_n_stk(va)
    for ins in insns:
        for op in ins.operands:
            if op.type == X86_OP_MEM:
                disp = op.mem.disp
                if op.mem.base == X86_REG_RBP and 16 <= disp < 16 + 128:
                    k = (disp - 16) // 8 + (3 if ins.mnemonic == "lea" else 1)
                    if k > 8:
                        need_stk = 16
                    elif k > 4 and need_stk < 8:
                        need_stk = 8
                elif ins.mnemonic == "lea" and op.mem.base == X86_REG_RSP and 8 <= disp < 8 + 128:
                    k = (disp - 8) // 8 + 3
                    if k > 8:
                        need_stk = 16
                    elif k > 4 and need_stk < 8:
                        need_stk = 8
    site_out_stk: dict[int, int] = {}
    callee_max_stk: dict[int, int] = {}
    for _ci, _ins in enumerate(insns):
        _imn = _ins.mnemonic
        _is_tail_edge = (
            (_imn == "jmp" or _imn in _COND_JCC)
            and _ins.operands
            and (_ins.operands[0].type != X86_OP_IMM or not (va <= _ins.operands[0].imm < func_end))
        )
        if _imn == "call" or _is_tail_edge:
            _sns = _call_site_out_stk(insns, _ci, block_starts)
            site_out_stk[_ci] = _sns
            if _ins.operands and _ins.operands[0].type == X86_OP_IMM:
                _t = _ins.operands[0].imm
                if not (va <= _t < func_end) and _sns > callee_max_stk.get(_t, 4):
                    callee_max_stk[_t] = _sns

    for _t in extern_calls:
        cns = _abi_n_stk(_t)
        if cns > need_stk:
            need_stk = cns
    for _sns in site_out_stk.values():
        if _sns > need_stk:
            need_stk = _sns
    n_stk = need_stk

    # Estimate stack frame depth via reachable blocks
    max_frame_depth = 0
    sp_at_addr: dict[int, int] = {va: 0}
    work = [va]
    while work:
        cur = work.pop()
        if cur not in idx_by_addr:
            continue
        sp_off = sp_at_addr[cur]
        i_cur = idx_by_addr[cur]
        while i_cur < len(insns):
            insn = insns[i_cur]
            if insn.address != cur and insn.address in block_starts:
                if insn.address not in sp_at_addr:
                    sp_at_addr[insn.address] = sp_off
                    work.append(insn.address)
                break
            mn = insn.mnemonic
            if mn == "push":
                sp_off -= 8
            elif mn == "pop":
                sp_off += 8
            elif mn == "sub" and len(insn.operands) == 2 and insn.operands[0].type == X86_OP_REG and insn.operands[0].reg == X86_REG_RSP and insn.operands[1].type == X86_OP_IMM:
                sp_off -= insn.operands[1].imm
            elif mn == "add" and len(insn.operands) == 2 and insn.operands[0].type == X86_OP_REG and insn.operands[0].reg == X86_REG_RSP and insn.operands[1].type == X86_OP_IMM:
                sp_off += insn.operands[1].imm
            elif mn == "lea" and len(insn.operands) == 2 and insn.operands[0].type == X86_OP_REG and insn.operands[0].reg == X86_REG_RSP and insn.operands[1].type == X86_OP_MEM:
                if insn.operands[1].mem.base == X86_REG_RBP:
                    sp_off = -8 + insn.operands[1].mem.disp
            if -sp_off > max_frame_depth:
                max_frame_depth = -sp_off
            if mn in ("ret", "ud2", "int3"):
                break
            if mn == "jmp":
                if insn.operands[0].type == X86_OP_IMM and va <= insn.operands[0].imm < func_end:
                    t = insn.operands[0].imm
                    if t not in sp_at_addr:
                        sp_at_addr[t] = sp_off
                        work.append(t)
                elif insn.address in jump_tables:
                    for t in jump_tables[insn.address]:
                        if t not in sp_at_addr:
                            sp_at_addr[t] = sp_off
                            work.append(t)
                break
            if mn in _COND_JCC and insn.operands[0].type == X86_OP_IMM:
                t = insn.operands[0].imm
                if va <= t < func_end and t not in sp_at_addr:
                    sp_at_addr[t] = sp_off
                    work.append(t)
            i_cur += 1

    extra_stk_pad = (n_stk - 4) * 16 if n_stk > 4 else 0
    frame_cap = ((max_frame_depth + 320 + extra_stk_pad) + 31) & ~31
    entry_rsp_off = frame_cap - (128 + extra_stk_pad)
    # Guest dynamic alloca (`mov rsp, reg`) moves the simulated rsp below `stk[0]`. A fixed `stk[]` sits
    # among this function's native frame slots, and the memory below it is where the next native call
    # puts its frame, so an alloca buffer handed to a callee overlaps that callee's own return address.
    # Such functions take the simulated frame plus an alloca zone from native `__builtin_alloca`, which
    # sits below every native frame slot.
    dyn_rsp = _has_dynamic_rsp(insns)

    unsupported: list[str] = []
    body_lines: list[str] = []
    body_vas: list[int] = []  # parallel to body_lines: the instruction being lifted when the line was emitted
    cur_va = [va]

    def emit(line: str) -> None:
        body_lines.append("    " + line)
        body_vas.append(cur_va[0])

    def write_reg_stmt(reg_id: int, expr: str) -> str:
        rn = insns[0].reg_name(reg_id)
        if rn in _GPR_CANON:
            canon, sz, shift = _GPR_CANON[rn]
            if sz == 8:
                return f"{canon} = static_cast<uint64_t>({expr});"
            if sz == 4:
                return f"{canon} = static_cast<uint64_t>(static_cast<uint32_t>({expr}));"
            if sz == 2:
                return f"{canon} = svm::set_lo16({canon}, static_cast<uint64_t>({expr}));"
            if shift == 0:
                return f"{canon} = svm::set_lo8({canon}, static_cast<uint64_t>({expr}));"
            return f"{canon} = svm::set_hi8({canon}, static_cast<uint64_t>({expr}));"
        raise NotImplementedError(f"reg_write:{rn}")

    def mem_addr_expr(insn: CsInsn, op) -> str:
        mem = op.mem
        if mem.segment == X86_REG_FS:
            parts = []
            if mem.base != X86_REG_INVALID:
                parts.append(f"static_cast<int64_t>({_GPR_CANON[insn.reg_name(mem.base)][0]})")
            if mem.index != X86_REG_INVALID:
                parts.append(f"(static_cast<int64_t>({_GPR_CANON[insn.reg_name(mem.index)][0]}) * {mem.scale})")
            if mem.disp != 0 or not parts:
                parts.append(f"({mem.disp}LL)")
            return f"(svm::fs_base() + static_cast<uint64_t>({' + '.join(parts)}))"
        if mem.segment != X86_REG_INVALID:
            raise NotImplementedError(f"segment:{insn.reg_name(mem.segment)}")
        if mem.base == X86_REG_RIP:
            target = insn.address + insn.size + mem.disp
            return f"svm::va(0x{target:08X}ULL)"
        parts = []
        if mem.base != X86_REG_INVALID:
            parts.append(_GPR_CANON[insn.reg_name(mem.base)][0])
        if mem.index != X86_REG_INVALID:
            idx_c = _GPR_CANON[insn.reg_name(mem.index)][0]
            parts.append(f"({idx_c} * {mem.scale}ULL)")
        if mem.disp != 0 or not parts:
            parts.append(f"static_cast<uint64_t>({mem.disp}LL)")
        return "(" + " + ".join(parts) + ")"

    def read_op_u(insn: CsInsn, op, forced_sz: int | None = None) -> tuple[str, int]:
        sz = forced_sz or op.size
        if op.type == X86_OP_REG:
            rn = insn.reg_name(op.reg)
            canon, rsz, shift = _GPR_CANON[rn]
            sz = forced_sz or rsz
            if shift == 0:
                if sz == 8:
                    return canon, 8
                return f"static_cast<{_ctype_u(sz)}>({canon})", sz
            return f"static_cast<{_ctype_u(sz)}>({canon} >> {shift})", sz
        if op.type == X86_OP_IMM:
            mask = (1 << (sz * 8)) - 1
            return f"static_cast<{_ctype_u(sz)}>({op.imm & mask}ULL)", sz
        if op.type == X86_OP_MEM:
            return f"svm::rd<{_ctype_u(sz)}>({mem_addr_expr(insn, op)})", sz
        raise NotImplementedError("op_read")

    def write_op_u(insn: CsInsn, op, expr: str, forced_sz: int | None = None) -> str:
        sz = forced_sz or op.size
        if op.type == X86_OP_REG:
            return write_reg_stmt(op.reg, expr)
        if op.type == X86_OP_MEM:
            return f"svm::wr<{_ctype_u(sz)}>({mem_addr_expr(insn, op)}, static_cast<{_ctype_u(sz)}>({expr}));"
        raise NotImplementedError("op_write")

    def read_xmm_expr(insn: CsInsn, op) -> str:
        if op.type == X86_OP_REG:
            xi = _xmm_idx(insn.reg_name(op.reg))
            if xi is None:
                raise NotImplementedError(f"xmm_reg:{insn.reg_name(op.reg)}")
            return f"ymm[{xi}].lo"
        if op.type == X86_OP_MEM:
            addr = mem_addr_expr(insn, op)
            if op.size == 4:
                return f"svm::Xmm::from_f32(svm::rd<float>({addr}))"
            if op.size == 8:
                return f"svm::Xmm::from_f64(svm::rd<double>({addr}))"
            if op.size == 16:
                return f"svm::rd<svm::Xmm>({addr})"
        raise NotImplementedError(f"xmm_mem_sz:{op.size}")

    def read_ymm_expr(insn: CsInsn, op) -> str:
        if op.type == X86_OP_REG:
            xi = _xmm_idx(insn.reg_name(op.reg))
            if xi is None:
                raise NotImplementedError(f"ymm_reg:{insn.reg_name(op.reg)}")
            return f"ymm[{xi}]"
        if op.type == X86_OP_MEM:
            if op.size == 32:
                return f"svm::rd<svm::Ymm>({mem_addr_expr(insn, op)})"
        raise NotImplementedError(f"ymm_mem_sz:{op.size}")

    def write_xmm_stmt(di: int, val_expr: str, is_vex: bool) -> str:
        if is_vex:
            return f"ymm[{di}].lo = {val_expr}; ymm[{di}].hi = svm::Xmm{{}};"
        return f"ymm[{di}].lo = {val_expr};"

    def emit_flags_logic(res_expr: str, sz: int) -> None:
        u = _ctype_u(sz)
        emit(f"{{ {u} _r = static_cast<{u}>({res_expr});")
        emit("  fl_cf = false; fl_of = false;")
        emit("  fl_zf = (_r == 0);")
        emit(f"  fl_sf = ((static_cast<uint64_t>(_r) & {_sign_bit_u(sz)}) != 0);")
        emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0); }")

    def emit_flags_sub(a_expr: str, b_expr: str, sz: int, do_write_fn=None) -> None:
        u = _ctype_u(sz); s = _ctype_s(sz)
        emit(f"{{ {u} _a = static_cast<{u}>({a_expr}); {u} _b = static_cast<{u}>({b_expr});")
        emit(f"  {u} _r = static_cast<{u}>(_a - _b);")
        emit("  fl_cf = (_a < _b);")
        emit("  fl_zf = (_r == 0);")
        emit(f"  fl_sf = (static_cast<{s}>(_r) < 0);")
        emit(f"  fl_of = ((static_cast<{s}>((_a ^ _b) & (_a ^ _r))) < 0);")
        emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
        if do_write_fn is not None:
            emit("  " + do_write_fn("_r"))
        emit("}")

    def emit_flags_add(a_expr: str, b_expr: str, sz: int, do_write_fn=None) -> None:
        u = _ctype_u(sz); s = _ctype_s(sz)
        emit(f"{{ {u} _a = static_cast<{u}>({a_expr}); {u} _b = static_cast<{u}>({b_expr});")
        emit(f"  {u} _r = static_cast<{u}>(_a + _b);")
        emit("  fl_cf = (_r < _a);")
        emit("  fl_zf = (_r == 0);")
        emit(f"  fl_sf = (static_cast<{s}>(_r) < 0);")
        emit(f"  fl_of = ((static_cast<{s}>((~(_a ^ _b)) & (_a ^ _r))) < 0);")
        emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
        if do_write_fn is not None:
            emit("  " + do_write_fn("_r"))
        emit("}")

    def emit_scalar_fp(insn: CsInsn, is_double: bool, op_sym: str, is_vex: bool) -> None:
        if len(insn.operands) == 3:
            dst_op, src1_op, src2_op = insn.operands
            dst_i = _xmm_idx(insn.reg_name(dst_op.reg))
            src1_e = read_xmm_expr(insn, src1_op)
        else:
            dst_op, src2_op = insn.operands
            dst_i = _xmm_idx(insn.reg_name(dst_op.reg))
            src1_e = f"ymm[{dst_i}].lo"

        if op_sym in ("min", "max"):
            if src2_op.type == X86_OP_REG:
                s2_vec = f"{read_xmm_expr(insn, src2_op)}"
            elif is_double:
                s2_vec = f"svm::Xmm::from_f64(svm::rd<double>({mem_addr_expr(insn, src2_op)}))"
            else:
                s2_vec = f"svm::Xmm::from_f32(svm::rd<float>({mem_addr_expr(insn, src2_op)}))"
            if is_double:
                intr = "_mm_min_sd" if op_sym == "min" else "_mm_max_sd"
                emit(f"{{ svm::Xmm _t = {src1_e}; _t = svm::Xmm::from_pd({intr}(_t.pd(), {s2_vec}.pd())); {write_xmm_stmt(dst_i, '_t', is_vex)} }}")
            else:
                intr = "_mm_min_ss" if op_sym == "min" else "_mm_max_ss"
                emit(f"{{ svm::Xmm _t = {src1_e}; _t = svm::Xmm::from_ps({intr}(_t.ps(), {s2_vec}.ps())); {write_xmm_stmt(dst_i, '_t', is_vex)} }}")
            return

        s1_e = f"{src1_e}.{'f64' if is_double else 'f32'}(0)"
        if src2_op.type == X86_OP_REG:
            s2_e = f"{read_xmm_expr(insn, src2_op)}.{'f64' if is_double else 'f32'}(0)"
        else:
            dt = "double" if is_double else "float"
            s2_e = f"svm::rd<{dt}>({mem_addr_expr(insn, src2_op)})"
        val_expr = f"({s1_e} {op_sym} {s2_e})"
        if is_double:
            emit(f"{{ svm::Xmm _t = {src1_e}; _t.lo = svm::bit_cast<uint64_t>(static_cast<double>({val_expr})); {write_xmm_stmt(dst_i, '_t', is_vex)} }}")
        else:
            emit(f"{{ svm::Xmm _t = {src1_e}; uint64_t _u = svm::bit_cast<uint32_t>(static_cast<float>({val_expr})); _t.lo = (_t.lo & 0xFFFFFFFF00000000ULL) | _u; {write_xmm_stmt(dst_i, '_t', is_vex)} }}")

    used_labels: set[int] = set()
    proto_sigs: dict[int, tuple[str, int]] = {}
    has_direct_self_rec = False

    def _fn_ptr_type(ret_t: str, ns: int) -> str:
        stk_t = ", ".join(["uint64_t"] * ns)
        return (
            f"{ret_t}(SVM_SYSV_ABI *)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,"
            f"{stk_t},"
            "__m128,__m128,__m128,__m128,__m128,__m128,__m128,__m128)"
        )

    def _call_args_str(ns: int) -> str:
        stk_e = ", ".join(f"svm::rd<uint64_t>(rsp + {(k + 1) * 8}ULL)" for k in range(ns))
        return (
            "rdi, rsi, rdx, rcx, r8, r9, "
            f"{stk_e}, "
            "ymm[0].lo.ps(), ymm[1].lo.ps(), ymm[2].lo.ps(), ymm[3].lo.ps(), "
            "ymm[4].lo.ps(), ymm[5].lo.ps(), ymm[6].lo.ps(), ymm[7].lo.ps()"
        )

    def _ret_stmt_expr() -> str:
        if ret_kind == "xmm":
            return "return ymm[0].lo.ps();"
        if ret_kind == "xmm2":
            return "return svm::RetXmm2{ymm[0].lo.f64(0), ymm[1].lo.f64(0)};"
        if ret_kind == "i128":
            return "return svm::Ret128{rax, rdx};"
        return "return rax;"

    for idx, insn in enumerate(insns):
        cur_va[0] = insn.address
        if insn.address in block_starts:
            body_lines.append(f"__LBL_{insn.address:08x}__")
            body_vas.append(insn.address)
        if insn.address in elide_addrs:
            continue

        raw_mn = insn.mnemonic
        is_locked = False
        if raw_mn.startswith("lock "):
            is_locked = True
            mn = raw_mn[5:]
        else:
            mn = raw_mn
        ops = insn.operands

        try:
            # 1. Control flow, NOPs & Memory Barriers / System
            if mn in ("nop", "endbr64", "pause", "clflush") or mn.startswith("prefetch"):
                continue
            if mn == "mfence":
                emit("_mm_mfence();")
                continue
            if mn == "lfence":
                emit("_mm_lfence();")
                continue
            if mn == "sfence":
                emit("_mm_sfence();")
                continue
            if mn == "int" and ops and ops[0].type == X86_OP_IMM and ops[0].imm == 0x41:
                emit("/* int 0x41 */ (void)0;")
                continue
            if mn in ("int3", "ud2", "int"):
                emit(f"SVM_LIFT_FAULT(SVM_FAULT_TRAP_INSN, 0x{insn.address:08x}ULL, 0);")
                continue
            if mn == "pushfq":
                emit(
                    "{ uint64_t _rf = 0x202ULL | (fl_cf ? 1ULL : 0ULL) | (fl_pf ? 4ULL : 0ULL) | "
                    "(fl_zf ? 0x40ULL : 0ULL) | (fl_sf ? 0x80ULL : 0ULL) | "
                    "(fl_df ? 0x400ULL : 0ULL) | (fl_of ? 0x800ULL : 0ULL); "
                    "rsp -= 8ULL; svm::wr<uint64_t>(rsp, _rf); }"
                )
                continue
            if mn == "popfq":
                emit(
                    "{ uint64_t _rf = svm::rd<uint64_t>(rsp); rsp += 8ULL; "
                    "fl_cf = (_rf & 1ULL) != 0; fl_pf = (_rf & 4ULL) != 0; fl_zf = (_rf & 0x40ULL) != 0; "
                    "fl_sf = (_rf & 0x80ULL) != 0; fl_df = (_rf & 0x400ULL) != 0; fl_of = (_rf & 0x800ULL) != 0; }"
                )
                continue
            if mn == "cpuid":
                emit(
                    "{ auto _cp = svm::cpuid(static_cast<uint32_t>(rax), static_cast<uint32_t>(rcx)); "
                    "rax = _cp.eax; rbx = _cp.ebx; rcx = _cp.ecx; rdx = _cp.edx; }"
                )
                continue
            if mn in ("vstmxcsr", "stmxcsr"):
                emit(f"svm::wr<uint32_t>({mem_addr_expr(insn, ops[0])}, _mm_getcsr());")
                continue
            if mn in ("vldmxcsr", "ldmxcsr"):
                emit(f"_mm_setcsr(svm::rd<uint32_t>({mem_addr_expr(insn, ops[0])}));")
                continue
            if mn == "cld":
                emit("fl_df = false;")
                continue
            if mn == "std":
                emit("fl_df = true;")
                continue
            if mn == "ret":
                emit("rsp += 8ULL;")
                emit(_ret_stmt_expr())
                continue
            if mn == "jmp":
                if insn.address in jump_tables:
                    targets = jump_tables[insn.address]
                    t_expr, _ = read_op_u(insn, ops[0], 8)
                    emit(f"switch ({t_expr} - svm::va(0)) {{")
                    for tva in sorted(set(targets)):
                        used_labels.add(tva)
                        emit(f"    case 0x{tva:08X}ULL: goto L_{tva:08x};")
                    emit(f"    default: SVM_LIFT_FAULT(SVM_FAULT_SWITCH, 0x{insn.address:08x}ULL, {t_expr} - svm::va(0));")
                    emit("}")
                elif ops[0].type == X86_OP_IMM:
                    tgt = ops[0].imm
                    if va <= tgt < func_end:
                        used_labels.add(tgt)
                        emit(f"goto L_{tgt:08x};")
                    else:
                        fn_ret = _cpp_ret_type(ret_kind)
                        if tgt == va:
                            has_direct_self_rec = True
                            emit(f"return {sym}({_call_args_str(n_stk)});")
                        else:
                            tgt_rk = _abi_ret_kind(tgt, ret_kind if ret_kind in ("xmm", "xmm2", "i128") else "i64")
                            tgt_rt = _cpp_ret_type(tgt_rk)
                            tgt_ns = max(_abi_n_stk(tgt), callee_max_stk.get(tgt, 4))
                            proto_sigs.setdefault(tgt, (tgt_rt, tgt_ns))
                            prt, pns = proto_sigs[tgt]
                            if prt == fn_ret:
                                emit(f"return __svm_va_{tgt:08x}({_call_args_str(pns)});")
                            else:
                                emit(
                                    f"return reinterpret_cast<{_fn_ptr_type(fn_ret, pns)}>(reinterpret_cast<uintptr_t>(__svm_va_{tgt:08x}))({_call_args_str(pns)});"
                                )
                else:
                    # Virtual / indirect tail call
                    t_expr, _ = read_op_u(insn, ops[0], 8)
                    fn_ret = _cpp_ret_type(ret_kind)
                    ind_ns = max(n_stk, site_out_stk.get(idx, 4))
                    emit(f"return reinterpret_cast<{_fn_ptr_type(fn_ret, ind_ns)}>({t_expr})({_call_args_str(ind_ns)});")
                continue
            if mn in _COND_JCC:
                cc = mn[1:]
                tgt = ops[0].imm
                if va <= tgt < func_end:
                    used_labels.add(tgt)
                    emit(f"if ({_cond_expr(cc)}) goto L_{tgt:08x};")
                else:
                    fn_ret = _cpp_ret_type(ret_kind)
                    if tgt == va:
                        has_direct_self_rec = True
                        emit(f"if ({_cond_expr(cc)}) return {sym}({_call_args_str(n_stk)});")
                    else:
                        tgt_rk = _abi_ret_kind(tgt, ret_kind if ret_kind in ("xmm", "xmm2", "i128") else "i64")
                        tgt_rt = _cpp_ret_type(tgt_rk)
                        tgt_ns = max(_abi_n_stk(tgt), callee_max_stk.get(tgt, 4))
                        proto_sigs.setdefault(tgt, (tgt_rt, tgt_ns))
                        prt, pns = proto_sigs[tgt]
                        if prt == fn_ret:
                            emit(f"if ({_cond_expr(cc)}) return __svm_va_{tgt:08x}({_call_args_str(pns)});")
                        else:
                            emit(
                                f"if ({_cond_expr(cc)}) return reinterpret_cast<{_fn_ptr_type(fn_ret, pns)}>(reinterpret_cast<uintptr_t>(__svm_va_{tgt:08x}))({_call_args_str(pns)});"
                            )
                continue
            if mn == "call":
                ck = _call_result_kind(insns, idx, func_end, idx_by_addr=idx_by_addr, func_ret_kind=ret_kind)
                if ops[0].type == X86_OP_IMM:
                    tgt = ops[0].imm
                    if tgt != va:
                        abi_ck = _abi_ret_kind(tgt, "")
                        if abi_ck in ("i128", "xmm", "xmm2"):
                            ck = abi_ck
                        elif ck == "i64" and abi_ck:
                            ck = abi_ck
                fn_ret = _cpp_ret_type(ck)

                emit("rsp -= 8ULL;")
                if ops[0].type == X86_OP_IMM:
                    tgt = ops[0].imm
                    if tgt == va:
                        has_direct_self_rec = True
                        call_e = f"reinterpret_cast<{_fn_ptr_type(fn_ret, n_stk)}>(reinterpret_cast<uintptr_t>({sym}))({_call_args_str(n_stk)})"
                    else:
                        tgt_ns = max(_abi_n_stk(tgt), callee_max_stk.get(tgt, 4))
                        proto_sigs.setdefault(tgt, (fn_ret, tgt_ns))
                        prt, pns = proto_sigs[tgt]
                        args_str = _call_args_str(pns)
                        if prt == fn_ret:
                            call_e = f"__svm_va_{tgt:08x}({args_str})"
                        else:
                            call_e = f"reinterpret_cast<{_fn_ptr_type(fn_ret, pns)}>(reinterpret_cast<uintptr_t>(__svm_va_{tgt:08x}))({args_str})"
                else:
                    t_expr, _ = read_op_u(insn, ops[0], 8)
                    ind_ns = max(n_stk, site_out_stk.get(idx, 4))
                    call_e = f"reinterpret_cast<{_fn_ptr_type(fn_ret, ind_ns)}>(reinterpret_cast<uintptr_t>({t_expr}))({_call_args_str(ind_ns)})"

                if ck == "xmm2":
                    call_stmt = (
                        f"{{ auto _rv = {call_e}; ymm[0].lo = svm::Xmm::from_f64(_rv.x0); ymm[0].hi = svm::Xmm{{}}; "
                        "ymm[1].lo = svm::Xmm::from_f64(_rv.x1); ymm[1].hi = svm::Xmm{}; } rax = 0ULL; rdx = 0ULL;"
                    )
                elif ck == "xmm":
                    call_stmt = f"ymm[0].lo = svm::Xmm::from_ps({call_e}); ymm[0].hi = svm::Xmm{{}}; rax = 0ULL; rdx = 0ULL;"
                elif ck == "i128":
                    call_stmt = f"{{ auto _rv = {call_e}; rax = _rv.rax; rdx = _rv.rdx; }} ymm[0] = svm::Ymm{{}};"
                else:
                    call_stmt = f"rax = {call_e}; rdx = 0ULL; ymm[0] = svm::Ymm{{}};"
                site = eh.site_for_call(insn.address, insn.size) if eh else None
                if site is not None and va < site.landing_pad < func_end and site.landing_pad in idx_by_addr:
                    # a guest exception thrown below this call enters the landing pad (svm_eh.hpp)
                    used_labels.add(site.landing_pad)
                    acts = ", ".join(f"{{{a.filter}, {a.kind}u, 0x{a.ref:x}ULL}}" for a in site.actions)
                    emit(f"SVM_EH_TRY {{ {call_stmt} }} SVM_EH_CATCH {{ static constexpr svm::eh::Action _eh[] = {{{acts}}}; "
                         f"rsp += 8ULL; if (SVM_EH_LAND(_eh)) goto L_{site.landing_pad:08x}; SVM_EH_RETHROW; }}")
                else:
                    emit(call_stmt)
                emit("rsp += 8ULL;")
                # Zero caller-saved dead scratch registers identically to sysv_mock_common_entry
                emit("rdi = 0ULL; rsi = 0ULL; rcx = 0ULL; r8 = 0ULL; r9 = 0ULL; r10 = 0ULL; r11 = 0ULL;")
                z_start = 2 if ck == "xmm2" else 1
                emit(f"for (int _zi = {z_start}; _zi < 16; ++_zi) ymm[_zi] = svm::Ymm{{}};")
                continue

            # 2. Stack & Data movement + String ops
            if mn == "push":
                val_e, _ = read_op_u(insn, ops[0], 8)
                emit(f"{{ uint64_t _pv = static_cast<uint64_t>({val_e}); rsp -= 8ULL; svm::wr<uint64_t>(rsp, _pv); }}")
                continue
            if mn == "pop":
                emit(write_op_u(insn, ops[0], "svm::rd<uint64_t>(rsp)", 8))
                emit("rsp += 8ULL;")
                continue
            if mn in ("mov", "movabs", "movnti"):
                val_e, sz = read_op_u(insn, ops[1], ops[0].size)
                emit(write_op_u(insn, ops[0], val_e, sz))
                if dyn_rsp and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RSP:
                    emit(f"if (rsp < reinterpret_cast<uint64_t>(stk_zone) + {_ALLOCA_GUARD}ULL) "
                         f"SVM_LIFT_FAULT(SVM_FAULT_ALLOCA, 0x{insn.address:08x}ULL, rsp); // alloca > zone")
                continue
            if mn == "movzx":
                val_e, _ = read_op_u(insn, ops[1], ops[1].size)
                emit(write_op_u(insn, ops[0], f"static_cast<uint64_t>({val_e})", ops[0].size))
                continue
            if mn in ("movsx", "movsxd"):
                val_e, s_sz = read_op_u(insn, ops[1], ops[1].size)
                sext = f"static_cast<{_ctype_s(ops[0].size)}>(static_cast<{_ctype_s(s_sz)}>({val_e}))"
                emit(write_op_u(insn, ops[0], f"static_cast<{_ctype_u(ops[0].size)}>({sext})", ops[0].size))
                continue
            if mn == "lea":
                emit(write_op_u(insn, ops[0], mem_addr_expr(insn, ops[1]), ops[0].size))
                continue
            if mn == "xchg":
                sz = ops[0].size
                u = _ctype_u(sz)
                if ops[0].type == X86_OP_MEM:
                    addr = mem_addr_expr(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    emit(f"{{ {u} _old = svm::atomic_xchg<{u}>({addr}, static_cast<{u}>({b_e})); {write_op_u(insn, ops[1], '_old', sz)} }}")
                elif ops[1].type == X86_OP_MEM:
                    addr = mem_addr_expr(insn, ops[1])
                    a_e, _ = read_op_u(insn, ops[0], sz)
                    emit(f"{{ {u} _old = svm::atomic_xchg<{u}>({addr}, static_cast<{u}>({a_e})); {write_op_u(insn, ops[0], '_old', sz)} }}")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    emit(f"{{ {u} _ta = static_cast<{u}>({a_e}); {u} _tb = static_cast<{u}>({b_e});")
                    emit("  " + write_op_u(insn, ops[0], "_tb", sz))
                    emit("  " + write_op_u(insn, ops[1], "_ta", sz) + " }")
                continue
            if mn == "xadd":
                sz = ops[0].size
                u = _ctype_u(sz); s = _ctype_s(sz)
                b_e, _ = read_op_u(insn, ops[1], sz)
                if is_locked and ops[0].type == X86_OP_MEM:
                    addr = mem_addr_expr(insn, ops[0])
                    emit(f"{{ {u} _b = static_cast<{u}>({b_e}); {u} _a = svm::atomic_fetch_add<{u}>({addr}, _b);")
                    emit(f"  {u} _r = static_cast<{u}>(_a + _b);")
                    emit("  fl_cf = (_r < _a); fl_zf = (_r == 0);")
                    emit(f"  fl_sf = (static_cast<{s}>(_r) < 0); fl_of = ((static_cast<{s}>((~(_a ^ _b)) & (_a ^ _r))) < 0);")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit("  " + write_op_u(insn, ops[1], "_a", sz) + " }")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    emit(f"{{ {u} _a = static_cast<{u}>({a_e}); {u} _b = static_cast<{u}>({b_e});")
                    emit(f"  {u} _r = static_cast<{u}>(_a + _b);")
                    emit("  fl_cf = (_r < _a); fl_zf = (_r == 0);")
                    emit(f"  fl_sf = (static_cast<{s}>(_r) < 0); fl_of = ((static_cast<{s}>((~(_a ^ _b)) & (_a ^ _r))) < 0);")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit("  " + write_op_u(insn, ops[0], "_r", sz))
                    emit("  " + write_op_u(insn, ops[1], "_a", sz) + " }")
                continue
            if mn == "cmpxchg":
                sz = ops[0].size
                b_e, _ = read_op_u(insn, ops[1], sz)
                u = _ctype_u(sz); s = _ctype_s(sz)
                acc_expr = f"static_cast<{u}>(rax)"
                if sz == 1:
                    acc_write = lambda v: f"rax = svm::set_lo8(rax, {v});"
                elif sz == 2:
                    acc_write = lambda v: f"rax = svm::set_lo16(rax, {v});"
                elif sz == 4:
                    acc_write = lambda v: f"rax = static_cast<uint64_t>(static_cast<uint32_t>({v}));"
                else:
                    acc_write = lambda v: f"rax = static_cast<uint64_t>({v});"
                if is_locked and ops[0].type == X86_OP_MEM:
                    addr = mem_addr_expr(insn, ops[0])
                    emit(f"{{ {u} _acc = {acc_expr}; {u} _mem = _acc; {u} _src = static_cast<{u}>({b_e});")
                    emit(f"  bool _ok = svm::atomic_cmpxchg<{u}>({addr}, _mem, _src);")
                    emit(f"  {u} _r = static_cast<{u}>(_acc - _mem);")
                    emit("  fl_cf = (_acc < _mem); fl_zf = _ok;")
                    emit(f"  fl_sf = (static_cast<{s}>(_r) < 0); fl_of = ((static_cast<{s}>((_acc ^ _mem) & (_acc ^ _r))) < 0);")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit(f"  if (!_ok) {{ {acc_write('_mem')} }} }}")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    emit(f"{{ {u} _acc = {acc_expr}; {u} _mem = static_cast<{u}>({a_e}); {u} _src = static_cast<{u}>({b_e});")
                    emit(f"  {u} _r = static_cast<{u}>(_acc - _mem);")
                    emit("  fl_cf = (_acc < _mem); fl_zf = (_r == 0);")
                    emit(f"  fl_sf = (static_cast<{s}>(_r) < 0); fl_of = ((static_cast<{s}>((_acc ^ _mem) & (_acc ^ _r))) < 0);")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit(f"  if (_acc == _mem) {{ {write_op_u(insn, ops[0], '_src', sz)} }} else {{ {acc_write('_mem')} }} }}")
                continue
            if mn in ("cmpxchg8b", "cmpxchg16b"):
                addr = mem_addr_expr(insn, ops[0])
                if mn == "cmpxchg8b":
                    if is_locked:
                        emit(f"{{ uint64_t _exp = (rdx << 32) | (rax & 0xFFFFFFFFULL); uint64_t _des = (rcx << 32) | (rbx & 0xFFFFFFFFULL);")
                        emit(f"  fl_zf = svm::atomic_cmpxchg<uint64_t>({addr}, _exp, _des);")
                        emit("  if (!fl_zf) { rax = static_cast<uint32_t>(_exp); rdx = static_cast<uint32_t>(_exp >> 32); } }")
                    else:
                        emit(f"{{ uint64_t _exp = (rdx << 32) | (rax & 0xFFFFFFFFULL); uint64_t _cur = svm::rd<uint64_t>({addr});")
                        emit(f"  if (_cur == _exp) {{ fl_zf = true; svm::wr<uint64_t>({addr}, (rcx << 32) | (rbx & 0xFFFFFFFFULL)); }}")
                        emit("  else { fl_zf = false; rax = static_cast<uint32_t>(_cur); rdx = static_cast<uint32_t>(_cur >> 32); } }")
                else:
                    if is_locked:
                        emit(f"{{ unsigned __int128 _exp = (static_cast<unsigned __int128>(rdx) << 64) | rax; unsigned __int128 _des = (static_cast<unsigned __int128>(rcx) << 64) | rbx;")
                        emit(f"  fl_zf = svm::atomic_cmpxchg16b({addr}, _exp, _des);")
                        emit("  if (!fl_zf) { rax = static_cast<uint64_t>(_exp); rdx = static_cast<uint64_t>(_exp >> 64); } }")
                    else:
                        emit(f"{{ unsigned __int128 _exp = (static_cast<unsigned __int128>(rdx) << 64) | rax; unsigned __int128 _cur = svm::rd<unsigned __int128>({addr});")
                        emit(f"  if (_cur == _exp) {{ fl_zf = true; svm::wr<unsigned __int128>({addr}, (static_cast<unsigned __int128>(rcx) << 64) | rbx); }}")
                        emit("  else { fl_zf = false; rax = static_cast<uint64_t>(_cur); rdx = static_cast<uint64_t>(_cur >> 64); } }")
                continue
            if mn.startswith("rep movs") or mn.startswith("movs"):
                ew = {"b": 1, "w": 2, "d": 4, "q": 8}.get(mn[-1])
                if ew:
                    u = _ctype_u(ew)
                    if mn.startswith("rep"):
                        emit(f"while (rcx != 0) {{ {u} _v = svm::rd<{u}>(rsi); svm::wr<{u}>(rdi, _v); int64_t _st = fl_df ? -{ew}LL : {ew}LL; rsi += static_cast<uint64_t>(_st); rdi += static_cast<uint64_t>(_st); --rcx; }}")
                    else:
                        emit(f"{{ {u} _v = svm::rd<{u}>(rsi); svm::wr<{u}>(rdi, _v); int64_t _st = fl_df ? -{ew}LL : {ew}LL; rsi += static_cast<uint64_t>(_st); rdi += static_cast<uint64_t>(_st); }}")
                    continue
            if mn.startswith("rep stos") or mn.startswith("stos"):
                ew = {"b": 1, "w": 2, "d": 4, "q": 8}.get(mn[-1])
                if ew:
                    u = _ctype_u(ew)
                    if mn.startswith("rep"):
                        emit(f"while (rcx != 0) {{ svm::wr<{u}>(rdi, static_cast<{u}>(rax)); int64_t _st = fl_df ? -{ew}LL : {ew}LL; rdi += static_cast<uint64_t>(_st); --rcx; }}")
                    else:
                        emit(f"{{ svm::wr<{u}>(rdi, static_cast<{u}>(rax)); int64_t _st = fl_df ? -{ew}LL : {ew}LL; rdi += static_cast<uint64_t>(_st); }}")
                    continue
            if mn in ("repz cmpsb", "repe cmpsb"):
                emit("while (rcx != 0) { uint8_t _a = svm::rd<uint8_t>(rsi); uint8_t _b = svm::rd<uint8_t>(rdi); uint8_t _r = static_cast<uint8_t>(_a - _b); fl_cf = (_a < _b); fl_zf = (_r == 0); fl_sf = (static_cast<int8_t>(_r) < 0); fl_of = ((static_cast<int8_t>((_a ^ _b) & (_a ^ _r))) < 0); fl_pf = (__builtin_parity(_r) == 0); int64_t _st = fl_df ? -1LL : 1LL; rsi += static_cast<uint64_t>(_st); rdi += static_cast<uint64_t>(_st); --rcx; if (!fl_zf) break; }")
                continue
            if mn in ("repnz scasb", "repne scasb"):
                emit("while (rcx != 0) { uint8_t _a = static_cast<uint8_t>(rax); uint8_t _b = svm::rd<uint8_t>(rdi); uint8_t _r = static_cast<uint8_t>(_a - _b); fl_cf = (_a < _b); fl_zf = (_r == 0); fl_sf = (static_cast<int8_t>(_r) < 0); fl_of = ((static_cast<int8_t>((_a ^ _b) & (_a ^ _r))) < 0); fl_pf = (__builtin_parity(_r) == 0); int64_t _st = fl_df ? -1LL : 1LL; rdi += static_cast<uint64_t>(_st); --rcx; if (fl_zf) break; }")
                continue
            if mn == "cbw":
                emit("rax = svm::set_lo16(rax, static_cast<uint16_t>(static_cast<int16_t>(static_cast<int8_t>(rax & 0xFFULL))));")
                continue
            if mn == "cwd":
                emit("rdx = svm::set_lo16(rdx, (static_cast<int16_t>(rax & 0xFFFFULL) < 0) ? 0xFFFFULL : 0ULL);")
                continue
            if mn == "cdq":
                emit("rdx = (static_cast<int32_t>(static_cast<uint32_t>(rax)) < 0) ? 0xFFFFFFFFULL : 0ULL;")
                continue
            if mn == "cqo":
                emit("rdx = (static_cast<int64_t>(rax) < 0) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;")
                continue
            if mn == "cdqe":
                emit("rax = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rax))));")
                continue
            if mn == "cwde":
                emit("rax = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(rax)))));")
                continue
            if mn == "bswap":
                a_e, sz = read_op_u(insn, ops[0])
                fn = "svm::bswap64" if sz == 8 else "svm::bswap32"
                emit(write_op_u(insn, ops[0], f"{fn}({a_e})", sz))
                continue
            if mn == "movbe":
                sz = ops[0].size
                b_e, _ = read_op_u(insn, ops[1], sz)
                fn = {2: "svm::bswap16", 4: "svm::bswap32", 8: "svm::bswap64"}.get(sz)
                if fn is None:
                    raise NotImplementedError(f"movbe_{sz}")
                emit(write_op_u(insn, ops[0], f"{fn}(static_cast<{_ctype_u(sz)}>({b_e}))", sz))
                continue
            if mn == "rdtsc":
                emit("{ uint64_t _tsc = svm::rdtsc(); rax = static_cast<uint32_t>(_tsc); rdx = static_cast<uint32_t>(_tsc >> 32); }")
                continue
            if mn == "rdtscp":
                emit("{ uint32_t _aux = 0; uint64_t _tsc = svm::rdtscp(_aux); rax = static_cast<uint32_t>(_tsc); rdx = static_cast<uint32_t>(_tsc >> 32); rcx = static_cast<uint64_t>(_aux); }")
                continue

            # 3. Integer Arithmetic, Logic, Shifts, BMI1
            if mn == "add":
                if is_locked and ops[0].type == X86_OP_MEM:
                    sz = ops[0].size; u = _ctype_u(sz); s = _ctype_s(sz)
                    addr = mem_addr_expr(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    emit(f"{{ {u} _b = static_cast<{u}>({b_e}); {u} _a = svm::atomic_fetch_add<{u}>({addr}, _b);")
                    emit(f"  {u} _r = static_cast<{u}>(_a + _b);")
                    emit(f"  fl_cf = (_r < _a); fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0); fl_of = ((static_cast<{s}>((~(_a ^ _b)) & (_a ^ _r))) < 0); fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0); }}")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    emit_flags_add(a_e, b_e, sz, lambda r: write_op_u(insn, ops[0], r, sz))
                continue
            if mn == "adc":
                a_e, sz = read_op_u(insn, ops[0])
                b_e, _ = read_op_u(insn, ops[1], sz)
                u = _ctype_u(sz); s = _ctype_s(sz)
                emit(f"{{ {u} _a = static_cast<{u}>({a_e}); {u} _b = static_cast<{u}>({b_e}); {u} _c = fl_cf ? 1u : 0u;")
                emit(f"  unsigned __int128 _sum = static_cast<unsigned __int128>(_a) + _b + _c;")
                emit(f"  {u} _r = static_cast<{u}>(_sum);")
                emit(f"  fl_cf = ((_sum >> {sz * 8}) != 0); fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0);")
                emit(f"  fl_of = ((static_cast<{s}>((~(_a ^ _b)) & (_a ^ _r))) < 0);")
                emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "sub":
                if is_locked and ops[0].type == X86_OP_MEM:
                    sz = ops[0].size; u = _ctype_u(sz); s = _ctype_s(sz)
                    addr = mem_addr_expr(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    emit(f"{{ {u} _b = static_cast<{u}>({b_e}); {u} _a = svm::atomic_fetch_sub<{u}>({addr}, _b);")
                    emit(f"  {u} _r = static_cast<{u}>(_a - _b);")
                    emit(f"  fl_cf = (_a < _b); fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0); fl_of = ((static_cast<{s}>((_a ^ _b) & (_a ^ _r))) < 0); fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0); }}")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    emit_flags_sub(a_e, b_e, sz, lambda r: write_op_u(insn, ops[0], r, sz))
                continue
            if mn == "sbb":
                a_e, sz = read_op_u(insn, ops[0])
                b_e, _ = read_op_u(insn, ops[1], sz)
                u = _ctype_u(sz); s = _ctype_s(sz)
                emit(f"{{ {u} _a = static_cast<{u}>({a_e}); {u} _b = static_cast<{u}>({b_e}); {u} _c = fl_cf ? 1u : 0u;")
                emit(f"  {u} _r = static_cast<{u}>(_a - _b - _c);")
                emit(f"  fl_cf = (static_cast<unsigned __int128>(_a) < (static_cast<unsigned __int128>(_b) + _c));")
                emit(f"  fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0);")
                emit(f"  fl_of = ((static_cast<{s}>((_a ^ _b) & (_a ^ _r))) < 0);")
                emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "inc":
                sz = ops[0].size; u = _ctype_u(sz); s = _ctype_s(sz)
                if is_locked and ops[0].type == X86_OP_MEM:
                    addr = mem_addr_expr(insn, ops[0])
                    emit(f"{{ {u} _a = svm::atomic_fetch_add<{u}>({addr}, 1u); {u} _r = static_cast<{u}>(_a + 1u);")
                    emit(f"  fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0); fl_of = (_r == static_cast<{u}>({_sign_bit_u(sz)}));")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0); }")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    emit(f"{{ {u} _a = static_cast<{u}>({a_e}); {u} _r = static_cast<{u}>(_a + 1u);")
                    emit(f"  fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0); fl_of = (_r == static_cast<{u}>({_sign_bit_u(sz)}));")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "dec":
                sz = ops[0].size; u = _ctype_u(sz); s = _ctype_s(sz)
                if is_locked and ops[0].type == X86_OP_MEM:
                    addr = mem_addr_expr(insn, ops[0])
                    emit(f"{{ {u} _a = svm::atomic_fetch_sub<{u}>({addr}, 1u); {u} _r = static_cast<{u}>(_a - 1u);")
                    emit(f"  fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0); fl_of = (_a == static_cast<{u}>({_sign_bit_u(sz)}));")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0); }")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    emit(f"{{ {u} _a = static_cast<{u}>({a_e}); {u} _r = static_cast<{u}>(_a - 1u);")
                    emit(f"  fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0); fl_of = (_a == static_cast<{u}>({_sign_bit_u(sz)}));")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "neg":
                a_e, sz = read_op_u(insn, ops[0])
                emit_flags_sub("0", a_e, sz, lambda r: write_op_u(insn, ops[0], r, sz))
                continue
            if mn == "not":
                a_e, sz = read_op_u(insn, ops[0])
                emit(write_op_u(insn, ops[0], f"static_cast<{_ctype_u(sz)}>(~({a_e}))", sz))
                continue
            if mn in ("and", "or", "xor"):
                sz = ops[0].size
                op_c = {"and": "&", "or": "|", "xor": "^"}[mn]
                if is_locked and ops[0].type == X86_OP_MEM:
                    u = _ctype_u(sz)
                    addr = mem_addr_expr(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    fn = {"and": "atomic_fetch_and", "or": "atomic_fetch_or", "xor": "atomic_fetch_xor"}[mn]
                    emit(f"{{ {u} _b = static_cast<{u}>({b_e}); {u} _a = svm::{fn}<{u}>({addr}, _b); {u} _r = static_cast<{u}>(_a {op_c} _b);")
                    emit("  fl_cf = false; fl_of = false; fl_zf = (_r == 0);")
                    emit(f"  fl_sf = ((static_cast<uint64_t>(_r) & {_sign_bit_u(sz)}) != 0);")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0); }")
                elif mn == "xor" and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                    emit(write_op_u(insn, ops[0], "0", sz))
                    emit("fl_cf = false; fl_of = false; fl_zf = true; fl_sf = false; fl_pf = true;")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    u = _ctype_u(sz)
                    emit(f"{{ {u} _r = static_cast<{u}>(static_cast<{u}>({a_e}) {op_c} static_cast<{u}>({b_e}));")
                    emit("  fl_cf = false; fl_of = false; fl_zf = (_r == 0);")
                    emit(f"  fl_sf = ((static_cast<uint64_t>(_r) & {_sign_bit_u(sz)}) != 0);")
                    emit("  fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                    emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "andn":
                sz = ops[0].size
                s1_e, _ = read_op_u(insn, ops[1], sz)
                s2_e, _ = read_op_u(insn, ops[2], sz)
                u = _ctype_u(sz)
                emit(f"{{ {u} _r = static_cast<{u}>((~static_cast<{u}>({s1_e})) & static_cast<{u}>({s2_e}));")
                emit(f"  fl_cf = false; fl_of = false; fl_zf = (_r == 0); fl_sf = ((static_cast<uint64_t>(_r) & {_sign_bit_u(sz)}) != 0);")
                emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "bextr":
                sz = ops[0].size
                s1_e, _ = read_op_u(insn, ops[1], sz)
                s2_e, _ = read_op_u(insn, ops[2], sz)
                fn = "svm::bextr64" if sz == 8 else "svm::bextr32"
                u = _ctype_u(sz)
                emit(f"{{ {u} _r = {fn}({s1_e}, {s2_e}); fl_zf = (_r == 0); fl_cf = false; fl_of = false; {write_op_u(insn, ops[0], '_r', sz)} }}")
                continue
            if mn in ("blsi", "blsr", "blsmsk"):
                sz = ops[0].size
                s1_e, _ = read_op_u(insn, ops[1], sz)
                fn = f"svm::{mn}{64 if sz == 8 else 32}"
                u = _ctype_u(sz)
                emit(f"{{ {u} _v = static_cast<{u}>({s1_e}); {u} _r = {fn}(_v); fl_zf = (_r == 0); fl_sf = ((static_cast<uint64_t>(_r) & {_sign_bit_u(sz)}) != 0); fl_of = false;")
                if mn == "blsi":
                    emit("  fl_cf = (_v != 0);")
                elif mn == "blsr":
                    emit("  fl_cf = (_v == 0);")
                else:
                    emit("  fl_cf = (_v == 0);")
                emit("  " + write_op_u(insn, ops[0], "_r", sz) + " }")
                continue
            if mn == "cmp":
                a_e, sz = read_op_u(insn, ops[0])
                b_e, _ = read_op_u(insn, ops[1], sz)
                emit_flags_sub(a_e, b_e, sz)
                continue
            if mn == "test":
                a_e, sz = read_op_u(insn, ops[0])
                b_e, _ = read_op_u(insn, ops[1], sz)
                emit_flags_logic(f"static_cast<{_ctype_u(sz)}>({a_e}) & static_cast<{_ctype_u(sz)}>({b_e})", sz)
                continue
            if mn in ("shl", "sal", "shr", "sar"):
                a_e, sz = read_op_u(insn, ops[0])
                sh_e = str(ops[1].imm) if ops[1].type == X86_OP_IMM else "static_cast<unsigned>(rcx & 0xFFULL)"
                u = _ctype_u(sz); s = _ctype_s(sz)
                mask = 63 if sz == 8 else 31
                emit(f"{{ unsigned _s = static_cast<unsigned>({sh_e}) & {mask}u; {u} _a = static_cast<{u}>({a_e});")
                emit("  if (_s != 0) {")
                if mn in ("shl", "sal"):
                    emit(f"    {u} _r = static_cast<{u}>(_a << _s);")
                    emit(f"    fl_cf = ((static_cast<uint64_t>(_a >> ({sz*8}u - _s)) & 1ULL) != 0);")
                    emit(f"    fl_of = (((static_cast<uint64_t>(_r) & {_sign_bit_u(sz)}) != 0) != fl_cf);")
                elif mn == "shr":
                    emit(f"    {u} _r = static_cast<{u}>(_a >> _s);")
                    emit("    fl_cf = (((_a >> (_s - 1u)) & 1u) != 0);")
                    emit(f"    fl_of = ((static_cast<uint64_t>(_a) & {_sign_bit_u(sz)}) != 0);")
                else:
                    emit(f"    {u} _r = static_cast<{u}>(static_cast<{s}>(_a) >> _s);")
                    emit(f"    fl_cf = (((static_cast<{s}>(_a) >> (_s - 1u)) & 1) != 0);")
                    emit("    fl_of = false;")
                emit(f"    fl_zf = (_r == 0); fl_sf = (static_cast<{s}>(_r) < 0);")
                emit("    fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);")
                emit("    " + write_op_u(insn, ops[0], "_r", sz) + " } }")
                continue
            if mn in ("shld", "shrd"):
                a_e, sz = read_op_u(insn, ops[0])
                b_e, _ = read_op_u(insn, ops[1], sz)
                sh_e = str(ops[2].imm) if ops[2].type == X86_OP_IMM else "static_cast<unsigned>(rcx & 0xFFULL)"
                if sz in (4, 8):
                    fn = f"svm::{mn}{sz*8}"
                    emit(write_op_u(insn, ops[0], f"{fn}({a_e}, {b_e}, {sh_e})", sz))
                    continue
                raise NotImplementedError(f"{mn}_{sz}")
            if mn in ("rol", "ror"):
                a_e, sz = read_op_u(insn, ops[0])
                sh_e = str(ops[1].imm) if ops[1].type == X86_OP_IMM else "static_cast<unsigned>(rcx & 0xFFULL)"
                emit(write_op_u(insn, ops[0], f"svm::{mn}{sz*8}({a_e}, {sh_e})", sz))
                continue
            if mn == "imul":
                if len(ops) == 1:
                    a_e, sz = read_op_u(insn, ops[0])
                    if sz == 8:
                        emit(f"{{ auto _m = svm::imul64(static_cast<int64_t>(rax), static_cast<int64_t>({a_e})); rax = _m.lo; rdx = _m.hi; fl_cf = fl_of = (static_cast<int64_t>(_m.hi) != (static_cast<int64_t>(_m.lo) >> 63)); }}")
                    elif sz == 4:
                        emit(f"{{ int64_t _p = static_cast<int64_t>(static_cast<int32_t>(rax)) * static_cast<int32_t>({a_e}); rax = static_cast<uint32_t>(_p); rdx = static_cast<uint32_t>(_p >> 32); fl_cf = fl_of = (_p != static_cast<int32_t>(_p)); }}")
                    elif sz == 2:
                        emit(f"{{ int32_t _p = static_cast<int32_t>(static_cast<int16_t>(rax)) * static_cast<int16_t>({a_e}); rax = svm::set_lo16(rax, static_cast<uint16_t>(_p)); rdx = svm::set_lo16(rdx, static_cast<uint16_t>(_p >> 16)); fl_cf = fl_of = (_p != static_cast<int16_t>(_p)); }}")
                    else:
                        emit(f"{{ int16_t _p = static_cast<int16_t>(static_cast<int8_t>(rax)) * static_cast<int8_t>({a_e}); rax = svm::set_lo16(rax, static_cast<uint16_t>(_p)); fl_cf = fl_of = (_p != static_cast<int8_t>(_p)); }}")
                elif len(ops) == 2:
                    a_e, sz = read_op_u(insn, ops[0])
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    u = _ctype_u(sz)
                    w = "uint64_t" if sz == 8 else "uint32_t"
                    emit(write_op_u(insn, ops[0], f"static_cast<{u}>(static_cast<{w}>({a_e}) * static_cast<{w}>({b_e}))", sz))
                elif len(ops) == 3:
                    sz = ops[0].size
                    b_e, _ = read_op_u(insn, ops[1], sz)
                    c_e, _ = read_op_u(insn, ops[2], sz)
                    u = _ctype_u(sz)
                    w = "uint64_t" if sz == 8 else "uint32_t"
                    emit(write_op_u(insn, ops[0], f"static_cast<{u}>(static_cast<{w}>({b_e}) * static_cast<{w}>({c_e}))", sz))
                continue
            if mn == "mul":
                a_e, sz = read_op_u(insn, ops[0])
                if sz == 8:
                    emit(f"{{ auto _m = svm::umul64(rax, {a_e}); rax = _m.lo; rdx = _m.hi; fl_cf = fl_of = (_m.hi != 0); }}")
                elif sz == 4:
                    emit(f"{{ uint64_t _p = static_cast<uint64_t>(static_cast<uint32_t>(rax)) * static_cast<uint32_t>({a_e}); rax = static_cast<uint32_t>(_p); rdx = static_cast<uint32_t>(_p >> 32); fl_cf = fl_of = (rdx != 0); }}")
                elif sz == 2:
                    emit(f"{{ uint32_t _p = static_cast<uint32_t>(static_cast<uint16_t>(rax)) * static_cast<uint16_t>({a_e}); rax = svm::set_lo16(rax, static_cast<uint16_t>(_p)); rdx = svm::set_lo16(rdx, static_cast<uint16_t>(_p >> 16)); fl_cf = fl_of = ((_p >> 16) != 0); }}")
                else:
                    emit(f"{{ uint16_t _p = static_cast<uint16_t>(static_cast<uint8_t>(rax)) * static_cast<uint8_t>({a_e}); rax = svm::set_lo16(rax, _p); fl_cf = fl_of = ((_p >> 8) != 0); }}")
                continue
            if mn == "idiv":
                a_e, sz = read_op_u(insn, ops[0])
                if sz == 8:
                    emit(f"{{ auto _d = svm::sdiv128(static_cast<int64_t>(rdx), rax, static_cast<int64_t>({a_e})); rax = _d.quo; rdx = _d.rem; }}")
                elif sz == 4:
                    emit(f"{{ auto _d = svm::sdiv64(static_cast<int32_t>(rdx), static_cast<uint32_t>(rax), static_cast<int32_t>({a_e})); rax = _d.quo; rdx = _d.rem; }}")
                elif sz == 2:
                    emit(f"{{ auto _d = svm::sdiv32(static_cast<int16_t>(rdx), static_cast<uint16_t>(rax), static_cast<int16_t>({a_e})); rax = svm::set_lo16(rax, _d.quo); rdx = svm::set_lo16(rdx, _d.rem); }}")
                else:
                    emit(f"rax = svm::set_lo16(rax, svm::sdiv8(static_cast<int16_t>(static_cast<uint16_t>(rax)), static_cast<int8_t>(static_cast<uint8_t>({a_e}))));")
                continue
            if mn == "div":
                a_e, sz = read_op_u(insn, ops[0])
                if sz == 8:
                    emit(f"{{ auto _d = svm::udiv128(rdx, rax, {a_e}); rax = _d.quo; rdx = _d.rem; }}")
                elif sz == 4:
                    emit(f"{{ auto _d = svm::udiv64(static_cast<uint32_t>(rdx), static_cast<uint32_t>(rax), static_cast<uint32_t>({a_e})); rax = _d.quo; rdx = _d.rem; }}")
                elif sz == 2:
                    emit(f"{{ auto _d = svm::udiv32(static_cast<uint16_t>(rdx), static_cast<uint16_t>(rax), static_cast<uint16_t>({a_e})); rax = svm::set_lo16(rax, _d.quo); rdx = svm::set_lo16(rdx, _d.rem); }}")
                else:
                    emit(f"rax = svm::set_lo16(rax, svm::udiv8(static_cast<uint16_t>(rax), static_cast<uint8_t>({a_e})));")
                continue
            if mn.startswith("set"):
                cc = mn[3:]
                emit(write_op_u(insn, ops[0], f"(({_cond_expr(cc)}) ? 1u : 0u)", 1))
                continue
            if mn.startswith("cmov"):
                cc = mn[4:]
                sz = ops[0].size
                b_e, _ = read_op_u(insn, ops[1], sz)
                u = _ctype_u(sz)
                if sz == 4 and ops[0].type == X86_OP_REG:
                    a_e, _ = read_op_u(insn, ops[0], 4)
                    emit(f"{{ {u} _cv = static_cast<{u}>({b_e}); {write_op_u(insn, ops[0], f'(({_cond_expr(cc)}) ? _cv : static_cast<{u}>({a_e}))', sz)} }}")
                else:
                    emit(f"{{ {u} _cv = static_cast<{u}>({b_e}); if ({_cond_expr(cc)}) {{ {write_op_u(insn, ops[0], '_cv', sz)} }} }}")
                continue
            if mn in ("bt", "btc", "btr", "bts"):
                sz = ops[0].size
                u = _ctype_u(sz)
                b_e, _ = read_op_u(insn, ops[1], sz)
                if is_locked and ops[0].type == X86_OP_MEM and mn in ("btc", "btr", "bts"):
                    addr = mem_addr_expr(insn, ops[0])
                    if mn == "btc":
                        emit(f"{{ unsigned _bit = static_cast<unsigned>({b_e}) & {sz * 8 - 1}u; {u} _v = svm::atomic_fetch_xor<{u}>({addr}, static_cast<{u}>(1u) << _bit); fl_cf = (((_v >> _bit) & 1u) != 0); }}")
                    elif mn == "btr":
                        emit(f"{{ unsigned _bit = static_cast<unsigned>({b_e}) & {sz * 8 - 1}u; {u} _v = svm::atomic_fetch_and<{u}>({addr}, static_cast<{u}>(~(static_cast<{u}>(1u) << _bit))); fl_cf = (((_v >> _bit) & 1u) != 0); }}")
                    else:
                        emit(f"{{ unsigned _bit = static_cast<unsigned>({b_e}) & {sz * 8 - 1}u; {u} _v = svm::atomic_fetch_or<{u}>({addr}, static_cast<{u}>(1u) << _bit); fl_cf = (((_v >> _bit) & 1u) != 0); }}")
                else:
                    a_e, sz = read_op_u(insn, ops[0])
                    emit(f"{{ {u} _v = static_cast<{u}>({a_e}); unsigned _bit = static_cast<unsigned>({b_e}) & {sz * 8 - 1}u; fl_cf = (((_v >> _bit) & 1u) != 0);")
                    if mn == "btc":
                        emit("  " + write_op_u(insn, ops[0], f"static_cast<{u}>(_v ^ (static_cast<{u}>(1u) << _bit))", sz))
                    elif mn == "btr":
                        emit("  " + write_op_u(insn, ops[0], f"static_cast<{u}>(_v & ~(static_cast<{u}>(1u) << _bit))", sz))
                    elif mn == "bts":
                        emit("  " + write_op_u(insn, ops[0], f"static_cast<{u}>(_v | (static_cast<{u}>(1u) << _bit))", sz))
                    emit("}")
                continue
            if mn in ("tzcnt", "bsf", "lzcnt", "bsr", "popcnt"):
                a_e, sz = read_op_u(insn, ops[1])
                u = _ctype_u(sz)
                if mn == "popcnt":
                    fn = "__builtin_popcountll" if sz == 8 else "__builtin_popcount"
                    emit(f"{{ {u} _v = static_cast<{u}>({a_e}); fl_zf = (_v == 0); fl_cf = fl_of = fl_sf = fl_pf = false; {write_op_u(insn, ops[0], f'{fn}(_v)', sz)} }}")
                elif mn in ("tzcnt", "bsf"):
                    fn = "__builtin_ctzll" if sz == 8 else "__builtin_ctz"
                    emit(f"{{ {u} _v = static_cast<{u}>({a_e}); fl_zf = (_v == 0); fl_cf = (_v == 0); if (_v != 0) {{ {write_op_u(insn, ops[0], f'{fn}(_v)', sz)} }} else {{ {write_op_u(insn, ops[0], str(sz * 8), sz)} }} }}")
                elif mn == "lzcnt":
                    fn = "__builtin_clzll" if sz == 8 else "__builtin_clz"
                    emit(f"{{ {u} _v = static_cast<{u}>({a_e}); fl_zf = (_v == 0); fl_cf = (_v == 0); if (_v != 0) {{ {write_op_u(insn, ops[0], f'{fn}(_v)', sz)} }} else {{ {write_op_u(insn, ops[0], str(sz * 8), sz)} }} }}")
                elif mn == "bsr":
                    fn = "__builtin_clzll" if sz == 8 else "__builtin_clz"
                    top = sz * 8 - 1 if sz == 8 else 31
                    emit(f"{{ {u} _v = static_cast<{u}>({a_e}); fl_zf = (_v == 0); if (_v != 0) {{ {write_op_u(insn, ops[0], f'({top}u - static_cast<unsigned>({fn}(_v)))', sz)} }} }}")
                continue

            # 4. AVX state / YMM 256-bit / SSE-AVX1 128-bit
            if mn == "vzeroupper":
                emit("for (int _zi = 0; _zi < 16; ++_zi) ymm[_zi].hi = svm::Xmm{};")
                continue
            if mn in ("vmaskmovdqu", "maskmovdqu"):
                s1 = read_xmm_expr(insn, ops[0])
                s2 = read_xmm_expr(insn, ops[1])
                emit(
                    f"{{ svm::Xmm _d = {s1}; svm::Xmm _m = {s2}; uint8_t _db[16], _mb[16]; "
                    "std::memcpy(_db, &_d, 16); std::memcpy(_mb, &_m, 16); "
                    "for (int _mi = 0; _mi < 16; ++_mi) { "
                    "if ((_mb[_mi] & 0x80u) != 0u) svm::wr<uint8_t>(rdi + static_cast<uint64_t>(_mi), _db[_mi]); } }"
                )
                continue
            if mn == "vzeroall":
                emit("for (int _zi = 0; _zi < 16; ++_zi) ymm[_zi] = svm::Ymm{};")
                continue

            if mn == "vinsertf128" or mn == "vinserti128":
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_ymm_expr(insn, ops[1])
                s2 = read_xmm_expr(insn, ops[2])
                imm = ops[3].imm & 1
                emit(f"{{ svm::Ymm _t = {s1}; {'_t.hi' if imm else '_t.lo'} = {s2}; ymm[{di}] = _t; }}")
                continue
            if mn == "vextractf128" or mn == "vextracti128":
                s1 = read_ymm_expr(insn, ops[1])
                imm = ops[2].imm & 1
                part = f"{s1}.{'hi' if imm else 'lo'}"
                if ops[0].type == X86_OP_MEM:
                    emit(f"svm::wr<svm::Xmm>({mem_addr_expr(insn, ops[0])}, {part});")
                else:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    emit(write_xmm_stmt(di, part, True))
                continue
            if mn == "vbroadcastss":
                val_e = f"svm::rd<float>({mem_addr_expr(insn, ops[1])})" if ops[1].type == X86_OP_MEM else f"{read_xmm_expr(insn, ops[1])}.f32(0)"
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32:
                    emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_set1_ps({val_e}));")
                else:
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_set1_ps({val_e}))", True))
                continue
            if mn == "vbroadcastsd":
                val_e = f"svm::rd<double>({mem_addr_expr(insn, ops[1])})" if ops[1].type == X86_OP_MEM else f"{read_xmm_expr(insn, ops[1])}.f64(0)"
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_set1_pd({val_e}));")
                continue
            if mn == "vbroadcastf128":
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                addr = mem_addr_expr(insn, ops[1])
                emit(f"{{ svm::Xmm _bx = svm::rd<svm::Xmm>({addr}); ymm[{di}].lo = _bx; ymm[{di}].hi = _bx; }}")
                continue

            if mn in ("vmovss", "movss"):
                is_vex = mn.startswith("v")
                if ops[0].type == X86_OP_MEM:
                    xi = _xmm_idx(insn.reg_name(ops[1].reg))
                    emit(f"svm::wr<float>({mem_addr_expr(insn, ops[0])}, ymm[{xi}].lo.f32(0));")
                elif len(ops) == 3:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    s1 = read_xmm_expr(insn, ops[1])
                    s2 = read_xmm_expr(insn, ops[2])
                    emit(f"{{ svm::Xmm _t = {s1}; _t.lo = (_t.lo & 0xFFFFFFFF00000000ULL) | ({s2}.lo & 0xFFFFFFFFULL); {write_xmm_stmt(di, '_t', is_vex)} }}")
                else:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    if ops[1].type == X86_OP_MEM:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_f32(svm::rd<float>({mem_addr_expr(insn, ops[1])}))", is_vex))
                    else:
                        si = _xmm_idx(insn.reg_name(ops[1].reg))
                        if not is_vex:
                            emit(f"ymm[{di}].lo.lo = (ymm[{di}].lo.lo & 0xFFFFFFFF00000000ULL) | (ymm[{si}].lo.lo & 0xFFFFFFFFULL);")
                        else:
                            emit(write_xmm_stmt(di, f"ymm[{si}].lo", True))
                continue
            if mn in ("vmovsd", "movsd"):
                is_vex = mn.startswith("v")
                if ops[0].type == X86_OP_MEM:
                    xi = _xmm_idx(insn.reg_name(ops[1].reg))
                    emit(f"svm::wr<double>({mem_addr_expr(insn, ops[0])}, ymm[{xi}].lo.f64(0));")
                elif len(ops) == 3:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    s1 = read_xmm_expr(insn, ops[1])
                    s2 = read_xmm_expr(insn, ops[2])
                    emit(f"{{ svm::Xmm _t = {s1}; _t.lo = {s2}.lo; {write_xmm_stmt(di, '_t', is_vex)} }}")
                else:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    if ops[1].type == X86_OP_MEM:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_f64(svm::rd<double>({mem_addr_expr(insn, ops[1])}))", is_vex))
                    else:
                        si = _xmm_idx(insn.reg_name(ops[1].reg))
                        if not is_vex:
                            emit(f"ymm[{di}].lo.lo = ymm[{si}].lo.lo;")
                        else:
                            emit(write_xmm_stmt(di, f"ymm[{si}].lo", True))
                continue
            if mn in ("vmovaps", "vmovups", "vmovapd", "vmovupd", "vmovdqa", "vmovdqu", "vlddqu",
                      "vmovntps", "vmovntpd", "vmovntdq", "vmovntdqa",
                      "movaps", "movups", "movapd", "movupd", "movdqa", "movdqu", "lddqu",
                      "movntps", "movntpd", "movntdq", "movntdqa"):
                is_vex = mn.startswith("v")
                if ops[0].size == 32 or ops[1].size == 32:
                    if ops[0].type == X86_OP_MEM:
                        xi = _xmm_idx(insn.reg_name(ops[1].reg))
                        emit(f"svm::wr<svm::Ymm>({mem_addr_expr(insn, ops[0])}, ymm[{xi}]);")
                    else:
                        di = _xmm_idx(insn.reg_name(ops[0].reg))
                        emit(f"ymm[{di}] = {read_ymm_expr(insn, ops[1])};")
                else:
                    if ops[0].type == X86_OP_MEM:
                        xi = _xmm_idx(insn.reg_name(ops[1].reg))
                        emit(f"svm::wr<svm::Xmm>({mem_addr_expr(insn, ops[0])}, ymm[{xi}].lo);")
                    else:
                        di = _xmm_idx(insn.reg_name(ops[0].reg))
                        emit(write_xmm_stmt(di, read_xmm_expr(insn, ops[1]), is_vex))
                continue
            if mn in ("vmovhps", "vmovhpd", "movhps", "movhpd"):
                is_vex = mn.startswith("v")
                if ops[0].type == X86_OP_MEM:
                    xi = _xmm_idx(insn.reg_name(ops[1].reg))
                    emit(f"svm::wr<uint64_t>({mem_addr_expr(insn, ops[0])}, ymm[{xi}].lo.hi);")
                elif len(ops) == 3:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    s1 = read_xmm_expr(insn, ops[1])
                    emit(f"{{ svm::Xmm _t = {s1}; _t.hi = svm::rd<uint64_t>({mem_addr_expr(insn, ops[2])}); {write_xmm_stmt(di, '_t', is_vex)} }}")
                else:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    emit(f"ymm[{di}].lo.hi = svm::rd<uint64_t>({mem_addr_expr(insn, ops[1])});")
                continue
            if mn in ("vmovlps", "vmovlpd", "movlps", "movlpd"):
                is_vex = mn.startswith("v")
                if ops[0].type == X86_OP_MEM:
                    xi = _xmm_idx(insn.reg_name(ops[1].reg))
                    emit(f"svm::wr<uint64_t>({mem_addr_expr(insn, ops[0])}, ymm[{xi}].lo.lo);")
                elif len(ops) == 3:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    s1 = read_xmm_expr(insn, ops[1])
                    emit(f"{{ svm::Xmm _t = {s1}; _t.lo = svm::rd<uint64_t>({mem_addr_expr(insn, ops[2])}); {write_xmm_stmt(di, '_t', is_vex)} }}")
                else:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    emit(f"ymm[{di}].lo.lo = svm::rd<uint64_t>({mem_addr_expr(insn, ops[1])});")
                continue
            if mn in ("vmovddup", "movddup", "vmovshdup", "movshdup", "vmovsldup", "movsldup"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    intr = {"movddup": "_mm256_movedup_pd", "movshdup": "_mm256_movehdup_ps", "movsldup": "_mm256_moveldup_ps"}[base]
                    if base == "movddup":
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256({intr}({s1}.pd256()));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256({intr}({s1}.ps256()));")
                else:
                    if base == "movddup":
                        s1_e = f"svm::Xmm::from_f64(svm::rd<double>({mem_addr_expr(insn, ops[1])}))" if ops[1].type == X86_OP_MEM else read_xmm_expr(insn, ops[1])
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_movedup_pd({s1_e}.pd()))", is_vex))
                    elif base == "movshdup":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_movehdup_ps({read_xmm_expr(insn, ops[1])}.ps()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_moveldup_ps({read_xmm_expr(insn, ops[1])}.ps()))", is_vex))
                continue
            if mn in ("vmovd", "movd"):
                is_vex = mn.startswith("v")
                if ops[0].type == X86_OP_REG and _xmm_idx(insn.reg_name(ops[0].reg)) is not None:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    val_e, _ = read_op_u(insn, ops[1], 4)
                    emit(f"ymm[{di}].lo.lo = static_cast<uint32_t>({val_e}); ymm[{di}].lo.hi = 0ULL;" + (f" ymm[{di}].hi = svm::Xmm{{}};" if is_vex else ""))
                elif ops[1].type == X86_OP_REG and _xmm_idx(insn.reg_name(ops[1].reg)) is not None:
                    si = _xmm_idx(insn.reg_name(ops[1].reg))
                    emit(write_op_u(insn, ops[0], f"static_cast<uint32_t>(ymm[{si}].lo.lo)", 4))
                else:
                    raise NotImplementedError(mn)
                continue
            if mn in ("vmovq", "movq"):
                is_vex = mn.startswith("v")
                if ops[0].type == X86_OP_REG and _xmm_idx(insn.reg_name(ops[0].reg)) is not None:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    if ops[1].type == X86_OP_REG and _xmm_idx(insn.reg_name(ops[1].reg)) is not None:
                        si = _xmm_idx(insn.reg_name(ops[1].reg))
                        emit(f"ymm[{di}].lo.lo = ymm[{si}].lo.lo; ymm[{di}].lo.hi = 0ULL;" + (f" ymm[{di}].hi = svm::Xmm{{}};" if is_vex else ""))
                    else:
                        val_e, _ = read_op_u(insn, ops[1], 8)
                        emit(f"ymm[{di}].lo.lo = static_cast<uint64_t>({val_e}); ymm[{di}].lo.hi = 0ULL;" + (f" ymm[{di}].hi = svm::Xmm{{}};" if is_vex else ""))
                elif ops[1].type == X86_OP_REG and _xmm_idx(insn.reg_name(ops[1].reg)) is not None:
                    si = _xmm_idx(insn.reg_name(ops[1].reg))
                    emit(write_op_u(insn, ops[0], f"ymm[{si}].lo.lo", 8))
                else:
                    raise NotImplementedError(mn)
                continue

            # Scalar FP ops
            if mn in ("vaddss", "addss"): emit_scalar_fp(insn, False, "+", mn.startswith("v")); continue
            if mn in ("vsubss", "subss"): emit_scalar_fp(insn, False, "-", mn.startswith("v")); continue
            if mn in ("vmulss", "mulss"): emit_scalar_fp(insn, False, "*", mn.startswith("v")); continue
            if mn in ("vdivss", "divss"): emit_scalar_fp(insn, False, "/", mn.startswith("v")); continue
            if mn in ("vminss", "minss"): emit_scalar_fp(insn, False, "min", mn.startswith("v")); continue
            if mn in ("vmaxss", "maxss"): emit_scalar_fp(insn, False, "max", mn.startswith("v")); continue
            if mn in ("vaddsd", "addsd"): emit_scalar_fp(insn, True, "+", mn.startswith("v")); continue
            if mn in ("vsubsd", "subsd"): emit_scalar_fp(insn, True, "-", mn.startswith("v")); continue
            if mn in ("vmulsd", "mulsd"): emit_scalar_fp(insn, True, "*", mn.startswith("v")); continue
            if mn in ("vdivsd", "divsd"): emit_scalar_fp(insn, True, "/", mn.startswith("v")); continue
            if mn in ("vminsd", "minsd"): emit_scalar_fp(insn, True, "min", mn.startswith("v")); continue
            if mn in ("vmaxsd", "maxsd"): emit_scalar_fp(insn, True, "max", mn.startswith("v")); continue

            if mn in ("vsqrtss", "sqrtss", "vrsqrtss", "rsqrtss", "vrcpss", "rcpss"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                intr = {"sqrtss": "_mm_sqrt_ss", "rsqrtss": "_mm_rsqrt_ss", "rcpss": "_mm_rcp_ss"}[base]
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                op_s2 = ops[2] if len(ops) == 3 else ops[1]
                s2 = f"svm::rd<float>({mem_addr_expr(insn, op_s2)})" if op_s2.type == X86_OP_MEM else f"{read_xmm_expr(insn, op_s2)}.f32(0)"
                emit(f"{{ svm::Xmm _t = {s1}; __m128 _sv = {intr}(_mm_set_ss({s2})); _t.lo = (_t.lo & 0xFFFFFFFF00000000ULL) | svm::bit_cast<uint32_t>(_mm_cvtss_f32(_sv)); {write_xmm_stmt(di, '_t', is_vex)} }}")
                continue
            if mn in ("vsqrtsd", "sqrtsd"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                op_s2 = ops[2] if len(ops) == 3 else ops[1]
                s2 = f"svm::rd<double>({mem_addr_expr(insn, op_s2)})" if op_s2.type == X86_OP_MEM else f"{read_xmm_expr(insn, op_s2)}.f64(0)"
                emit(f"{{ svm::Xmm _t = {s1}; __m128d _sv = _mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd({s2})); _t.lo = svm::bit_cast<uint64_t>(_mm_cvtsd_f64(_sv)); {write_xmm_stmt(di, '_t', is_vex)} }}")
                continue

            # Packed bitwise (128-bit and 256-bit)
            if mn in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32:
                    if len(ops) == 3 and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg:
                        emit(f"ymm[{di}] = svm::Ymm{{}};")
                    else:
                        s1 = read_ymm_expr(insn, ops[1])
                        s2 = read_ymm_expr(insn, ops[2])
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_xor_ps({s1}.ps256(), {s2}.ps256()));")
                else:
                    if len(ops) == 3:
                        if ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg:
                            emit(write_xmm_stmt(di, "svm::Xmm{}", True))
                        else:
                            s1 = read_xmm_expr(insn, ops[1])
                            s2 = read_xmm_expr(insn, ops[2])
                            emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_xor_si128({s1}.si(), {s2}.si()))", True))
                    else:
                        if ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                            emit(write_xmm_stmt(di, "svm::Xmm{}", False))
                        else:
                            s2 = read_xmm_expr(insn, ops[1])
                            emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_xor_si128(ymm[{di}].lo.si(), {s2}.si()))", False))
                continue
            if mn in ("vandps", "vandpd", "vpand", "andps", "andpd", "pand",
                      "vorps", "vorpd", "vpor", "orps", "orpd", "por",
                      "vandnps", "vandnpd", "vpandn", "andnps", "andnpd", "pandn"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if "andn" in mn:
                    kind = "andnot"
                elif "and" in mn:
                    kind = "and"
                else:
                    kind = "or"
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    s2 = read_ymm_expr(insn, ops[2])
                    intr = {"and": "_mm256_and_ps", "or": "_mm256_or_ps", "andnot": "_mm256_andnot_ps"}[kind]
                    emit(f"ymm[{di}] = svm::Ymm::from_ps256({intr}({s1}.ps256(), {s2}.ps256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 3 else ops[1])
                    intr = {"and": "_mm_and_si128", "or": "_mm_or_si128", "andnot": "_mm_andnot_si128"}[kind]
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), {s2}.si()))", is_vex))
                continue

            # Packed float arithmetic / unary (128-bit and 256-bit)
            if mn in ("vaddps", "vsubps", "vmulps", "vdivps", "vminps", "vmaxps", "vhaddps", "vhsubps", "vaddsubps",
                      "addps", "subps", "mulps", "divps", "minps", "maxps", "haddps", "hsubps", "addsubps"):
                is_vex = mn.startswith("v")
                base_op = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                ps_map = {
                    "addps": "add_ps", "subps": "sub_ps", "mulps": "mul_ps", "divps": "div_ps",
                    "minps": "min_ps", "maxps": "max_ps", "haddps": "hadd_ps", "hsubps": "hsub_ps", "addsubps": "addsub_ps",
                }[base_op]
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    s2 = read_ymm_expr(insn, ops[2])
                    emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_{ps_map}({s1}.ps256(), {s2}.ps256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 3 else ops[1])
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_{ps_map}({s1}.ps(), {s2}.ps()))", is_vex))
                continue
            if mn in ("vaddpd", "vsubpd", "vmulpd", "vdivpd", "vminpd", "vmaxpd", "vhaddpd", "vhsubpd", "vaddsubpd",
                      "addpd", "subpd", "mulpd", "divpd", "minpd", "maxpd", "haddpd", "hsubpd", "addsubpd"):
                is_vex = mn.startswith("v")
                base_op = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                pd_map = {
                    "addpd": "add_pd", "subpd": "sub_pd", "mulpd": "mul_pd", "divpd": "div_pd",
                    "minpd": "min_pd", "maxpd": "max_pd", "haddpd": "hadd_pd", "hsubpd": "hsub_pd", "addsubpd": "addsub_pd",
                }[base_op]
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    s2 = read_ymm_expr(insn, ops[2])
                    emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_{pd_map}({s1}.pd256(), {s2}.pd256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 3 else ops[1])
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_{pd_map}({s1}.pd(), {s2}.pd()))", is_vex))
                continue
            if mn in ("vsqrtps", "sqrtps", "vrsqrtps", "rsqrtps", "vrcpps", "rcpps", "vsqrtpd", "sqrtpd"):
                is_vex = mn.startswith("v")
                base_op = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                is_pd = base_op.endswith("pd")
                intr_suf = {"sqrtps": "sqrt_ps", "rsqrtps": "rsqrt_ps", "rcpps": "rcp_ps", "sqrtpd": "sqrt_pd"}[base_op]
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    if is_pd:
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_{intr_suf}({s1}.pd256()));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_{intr_suf}({s1}.ps256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1])
                    if is_pd:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_{intr_suf}({s1}.pd()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_{intr_suf}({s1}.ps()))", is_vex))
                continue
            if mn in ("vdpps", "dpps", "vdppd", "dppd"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                is_pd = mn.endswith("pd")
                if mn in ("vdpps", "dpps") and ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    s2 = read_ymm_expr(insn, ops[2])
                    imm = ops[3].imm & 0xFF
                    emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_dp_ps({s1}.ps256(), {s2}.ps256(), {imm}));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 4 else ops[1])
                    imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xFF
                    if is_pd:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_dp_pd({s1}.pd(), {s2}.pd(), {imm}))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_dp_ps({s1}.ps(), {s2}.ps(), {imm}))", is_vex))
                continue

            # All (v)cmp<pred>(ps|pd|ss|sd) predicates
            cmp_info = _parse_fp_cmp_mnem(mn)
            if cmp_info is not None:
                is_vex, is_pd, suf, pred_imm = cmp_info
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32 and suf in ("ps", "pd"):
                    s1 = read_ymm_expr(insn, ops[1])
                    s2 = read_ymm_expr(insn, ops[2])
                    if suf == "pd":
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_cmp_pd({s1}.pd256(), {s2}.pd256(), {pred_imm}));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_cmp_ps({s1}.ps256(), {s2}.ps256(), {pred_imm}));")
                else:
                    has_3_ops = (len(ops) == 3 and not mn.endswith(("ps", "pd", "ss", "sd"))) or (len(ops) == 3)
                    # Note: vcmp<pred>ps has 3 ops (dst, s1, s2); cmp<pred>ps has 2 ops (dst, s2)
                    if is_vex:
                        s1 = read_xmm_expr(insn, ops[1])
                        op_s2 = ops[2]
                    else:
                        s1 = f"ymm[{di}].lo"
                        op_s2 = ops[1]
                    if suf in ("ss", "sd"):
                        if op_s2.type == X86_OP_MEM:
                            s2 = f"svm::Xmm::from_f64(svm::rd<double>({mem_addr_expr(insn, op_s2)}))" if is_pd else f"svm::Xmm::from_f32(svm::rd<float>({mem_addr_expr(insn, op_s2)}))"
                        else:
                            s2 = read_xmm_expr(insn, op_s2)
                        if suf == "sd":
                            emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_cmp_sd({s1}.pd(), {s2}.pd(), {pred_imm}))", is_vex))
                        else:
                            emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_cmp_ss({s1}.ps(), {s2}.ps(), {pred_imm}))", is_vex))
                    else:
                        s2 = read_xmm_expr(insn, op_s2)
                        if suf == "pd":
                            emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_cmp_pd({s1}.pd(), {s2}.pd(), {pred_imm}))", is_vex))
                        else:
                            emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_cmp_ps({s1}.ps(), {s2}.ps(), {pred_imm}))", is_vex))
                continue

            # ucomiss/ucomisd/comiss/comisd/vptest/ptest/movmsk
            if mn in ("vucomiss", "ucomiss", "vcomiss", "comiss"):
                s1 = f"{read_xmm_expr(insn, ops[0])}.f32(0)"
                s2 = f"svm::rd<float>({mem_addr_expr(insn, ops[1])})" if ops[1].type == X86_OP_MEM else f"{read_xmm_expr(insn, ops[1])}.f32(0)"
                emit(f"{{ float _a = {s1}; float _b = {s2};")
                emit("  if (__builtin_isnan(_a) || __builtin_isnan(_b)) { fl_zf = true; fl_pf = true; fl_cf = true; }")
                emit("  else if (_a < _b) { fl_zf = false; fl_pf = false; fl_cf = true; }")
                emit("  else if (_a > _b) { fl_zf = false; fl_pf = false; fl_cf = false; }")
                emit("  else { fl_zf = true; fl_pf = false; fl_cf = false; }")
                emit("  fl_of = false; fl_sf = false; }")
                continue
            if mn in ("vucomisd", "ucomisd", "vcomisd", "comisd"):
                s1 = f"{read_xmm_expr(insn, ops[0])}.f64(0)"
                s2 = f"svm::rd<double>({mem_addr_expr(insn, ops[1])})" if ops[1].type == X86_OP_MEM else f"{read_xmm_expr(insn, ops[1])}.f64(0)"
                emit(f"{{ double _a = {s1}; double _b = {s2};")
                emit("  if (__builtin_isnan(_a) || __builtin_isnan(_b)) { fl_zf = true; fl_pf = true; fl_cf = true; }")
                emit("  else if (_a < _b) { fl_zf = false; fl_pf = false; fl_cf = true; }")
                emit("  else if (_a > _b) { fl_zf = false; fl_pf = false; fl_cf = false; }")
                emit("  else { fl_zf = true; fl_pf = false; fl_cf = false; }")
                emit("  fl_of = false; fl_sf = false; }")
                continue
            if mn in ("vptest", "ptest"):
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[0])
                    s2 = read_ymm_expr(insn, ops[1])
                    emit(f"{{ __m256i _a = {s1}.si256(); __m256i _b = {s2}.si256(); fl_zf = (_mm256_testz_si256(_a, _b) != 0); fl_cf = (_mm256_testc_si256(_a, _b) != 0); fl_of = fl_sf = fl_pf = false; }}")
                else:
                    s1 = read_xmm_expr(insn, ops[0])
                    s2 = read_xmm_expr(insn, ops[1])
                    emit(f"{{ __m128i _a = {s1}.si(); __m128i _b = {s2}.si(); fl_zf = (_mm_testz_si128(_a, _b) != 0); fl_cf = (_mm_testc_si128(_a, _b) != 0); fl_of = fl_sf = fl_pf = false; }}")
                continue
            if mn in ("vmovmskps", "movmskps", "vmovmskpd", "movmskpd", "vpmovmskb", "pmovmskb"):
                if ops[1].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    fn = "_mm256_movemask_pd" if "pd" in mn else "_mm256_movemask_ps"
                    emit(write_op_u(insn, ops[0], f"static_cast<uint32_t>({fn}({s1}.{'pd256' if 'pd' in mn else 'ps256'}()))", ops[0].size))
                else:
                    s1 = read_xmm_expr(insn, ops[1])
                    if "mskpd" in mn:
                        expr = f"_mm_movemask_pd({s1}.pd())"
                    elif "mskb" in mn:
                        expr = f"_mm_movemask_epi8({s1}.si())"
                    else:
                        expr = f"_mm_movemask_ps({s1}.ps())"
                    emit(write_op_u(insn, ops[0], f"static_cast<uint32_t>({expr})", ops[0].size))
                continue

            # Blends & Rounds
            if mn in ("vblendps", "blendps", "vblendpd", "blendpd"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                is_pd = mn.endswith("pd")
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1]); s2 = read_ymm_expr(insn, ops[2]); imm = ops[3].imm & 0xFF
                    if is_pd:
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_blend_pd({s1}.pd256(), {s2}.pd256(), {imm}));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_blend_ps({s1}.ps256(), {s2}.ps256(), {imm}));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 4 else ops[1])
                    imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xFF
                    if is_pd:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_blend_pd({s1}.pd(), {s2}.pd(), {imm}))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_blend_ps({s1}.ps(), {s2}.ps(), {imm}))", is_vex))
                continue
            if mn in ("vblendvps", "blendvps", "vblendvpd", "blendvpd", "vpblendvb", "pblendvb"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1]); s2 = read_ymm_expr(insn, ops[2]); mk = read_ymm_expr(insn, ops[3])
                    if "pd" in mn:
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_blendv_pd({s1}.pd256(), {s2}.pd256(), {mk}.pd256()));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_blendv_ps({s1}.ps256(), {s2}.ps256(), {mk}.ps256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) >= 3 and is_vex else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if is_vex else ops[1])
                    mk = read_xmm_expr(insn, ops[3]) if is_vex else "ymm[0].lo"
                    if "pblendvb" in mn:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_blendv_epi8({s1}.si(), {s2}.si(), {mk}.si()))", is_vex))
                    elif "pd" in mn:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_blendv_pd({s1}.pd(), {s2}.pd(), {mk}.pd()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_blendv_ps({s1}.ps(), {s2}.ps(), {mk}.ps()))", is_vex))
                continue
            if mn in ("vpblendw", "pblendw"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                s2 = read_xmm_expr(insn, ops[2] if len(ops) == 4 else ops[1])
                imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xFF
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_blend_epi16({s1}.si(), {s2}.si(), {imm}))", is_vex))
                continue
            if mn in ("vroundps", "roundps", "vroundpd", "roundpd", "vroundss", "roundss", "vroundsd", "roundsd"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1]); imm = ops[2].imm & 0xF
                    if base == "roundpd":
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_round_pd({s1}.pd256(), {imm}));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_round_ps({s1}.ps256(), {imm}));")
                elif base in ("roundps", "roundpd"):
                    s1 = read_xmm_expr(insn, ops[1]); imm = ops[2].imm & 0xF
                    if base == "roundpd":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_round_pd({s1}.pd(), {imm}))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_round_ps({s1}.ps(), {imm}))", is_vex))
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 4 else ops[1])
                    imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xF
                    if base == "roundsd":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_round_sd({s1}.pd(), {s2}.pd(), {imm}))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_round_ss({s1}.ps(), {s2}.ps(), {imm}))", is_vex))
                continue

            # Conversions (scalar & packed 128/256)
            if mn in ("vcvtsi2ss", "cvtsi2ss"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                val_e, sz = read_op_u(insn, ops[2] if len(ops) == 3 else ops[1])
                emit(f"{{ svm::Xmm _t = {s1}; float _fv = static_cast<float>(static_cast<{_ctype_s(sz)}>({val_e})); _t.lo = (_t.lo & 0xFFFFFFFF00000000ULL) | svm::bit_cast<uint32_t>(_fv); {write_xmm_stmt(di, '_t', is_vex)} }}")
                continue
            if mn in ("vcvtsi2sd", "cvtsi2sd"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                val_e, sz = read_op_u(insn, ops[2] if len(ops) == 3 else ops[1])
                emit(f"{{ svm::Xmm _t = {s1}; double _dv = static_cast<double>(static_cast<{_ctype_s(sz)}>({val_e})); _t.lo = svm::bit_cast<uint64_t>(_dv); {write_xmm_stmt(di, '_t', is_vex)} }}")
                continue
            if mn in ("vcvttss2si", "cvttss2si", "vcvtss2si", "cvtss2si"):
                sz = ops[0].size
                s2 = f"svm::rd<float>({mem_addr_expr(insn, ops[1])})" if ops[1].type == X86_OP_MEM else f"{read_xmm_expr(insn, ops[1])}.f32(0)"
                fn = "_mm_cvttss_si64" if ("tt" in mn and sz == 8) else ("_mm_cvttss_si32" if "tt" in mn else ("_mm_cvtss_si64" if sz == 8 else "_mm_cvtss_si32"))
                emit(write_op_u(insn, ops[0], f"{fn}(_mm_set_ss({s2}))", sz))
                continue
            if mn in ("vcvttsd2si", "cvttsd2si", "vcvtsd2si", "cvtsd2si"):
                sz = ops[0].size
                s2 = f"svm::rd<double>({mem_addr_expr(insn, ops[1])})" if ops[1].type == X86_OP_MEM else f"{read_xmm_expr(insn, ops[1])}.f64(0)"
                fn = "_mm_cvttsd_si64" if ("tt" in mn and sz == 8) else ("_mm_cvttsd_si32" if "tt" in mn else ("_mm_cvtsd_si64" if sz == 8 else "_mm_cvtsd_si32"))
                emit(write_op_u(insn, ops[0], f"{fn}(_mm_set_sd({s2}))", sz))
                continue
            if mn in ("vcvtss2sd", "cvtss2sd"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                op_s2 = ops[2] if len(ops) == 3 else ops[1]
                s2 = f"svm::rd<float>({mem_addr_expr(insn, op_s2)})" if op_s2.type == X86_OP_MEM else f"{read_xmm_expr(insn, op_s2)}.f32(0)"
                emit(f"{{ svm::Xmm _t = {s1}; _t.lo = svm::bit_cast<uint64_t>(static_cast<double>({s2})); {write_xmm_stmt(di, '_t', is_vex)} }}")
                continue
            if mn in ("vcvtsd2ss", "cvtsd2ss"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                op_s2 = ops[2] if len(ops) == 3 else ops[1]
                s2 = f"svm::rd<double>({mem_addr_expr(insn, op_s2)})" if op_s2.type == X86_OP_MEM else f"{read_xmm_expr(insn, op_s2)}.f64(0)"
                emit(f"{{ svm::Xmm _t = {s1}; _t.lo = (_t.lo & 0xFFFFFFFF00000000ULL) | svm::bit_cast<uint32_t>(static_cast<float>({s2})); {write_xmm_stmt(di, '_t', is_vex)} }}")
                continue
            if mn in ("vcvtdq2ps", "cvtdq2ps", "vcvttps2dq", "cvttps2dq", "vcvtps2dq", "cvtps2dq"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    if base == "cvtdq2ps":
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_cvtepi32_ps({s1}.si256()));")
                    elif base == "cvttps2dq":
                        emit(f"ymm[{di}] = svm::Ymm::from_si256(_mm256_cvttps_epi32({s1}.ps256()));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_si256(_mm256_cvtps_epi32({s1}.ps256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1])
                    if base == "cvtdq2ps":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_cvtepi32_ps({s1}.si()))", is_vex))
                    elif base == "cvttps2dq":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_cvttps_epi32({s1}.ps()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_cvtps_epi32({s1}.ps()))", is_vex))
                continue
            if mn in ("vcvtpd2ps", "cvtpd2ps", "vcvttpd2dq", "cvttpd2dq", "vcvtpd2dq", "cvtpd2dq"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[1].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    if base == "cvtpd2ps":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm256_cvtpd_ps({s1}.pd256()))", True))
                    elif base == "cvttpd2dq":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm256_cvttpd_epi32({s1}.pd256()))", True))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm256_cvtpd_epi32({s1}.pd256()))", True))
                else:
                    s1 = read_xmm_expr(insn, ops[1])
                    if base == "cvtpd2ps":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_cvtpd_ps({s1}.pd()))", is_vex))
                    elif base == "cvttpd2dq":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_cvttpd_epi32({s1}.pd()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_cvtpd_epi32({s1}.pd()))", is_vex))
                continue
            if mn in ("vcvtps2pd", "cvtps2pd", "vcvtdq2pd", "cvtdq2pd"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[1].type == X86_OP_MEM:
                    s1_e = f"svm::Xmm::from_f64(svm::rd<double>({mem_addr_expr(insn, ops[1])}))" if ops[1].size == 8 else f"svm::rd<svm::Xmm>({mem_addr_expr(insn, ops[1])})"
                else:
                    s1_e = read_xmm_expr(insn, ops[1])
                if ops[0].size == 32:
                    if base == "cvtps2pd":
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_cvtps_pd({s1_e}.ps()));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_cvtepi32_pd({s1_e}.si()));")
                else:
                    if base == "cvtps2pd":
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_cvtps_pd({s1_e}.ps()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_cvtepi32_pd({s1_e}.si()))", is_vex))
                continue
            if mn == "vcvtph2ps":
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                if ops[1].type == X86_OP_MEM:
                    s1_e = f"svm::Xmm::from_f64(svm::rd<double>({mem_addr_expr(insn, ops[1])}))" if ops[1].size == 8 else f"svm::rd<svm::Xmm>({mem_addr_expr(insn, ops[1])})"
                else:
                    s1_e = read_xmm_expr(insn, ops[1])
                if ops[0].size == 32:
                    emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_cvtph_ps({s1_e}.si()));")
                else:
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_cvtph_ps({s1_e}.si()))", True))
                continue
            if mn == "vcvtps2ph":
                imm = ops[2].imm & 0xF
                if ops[1].size == 32:
                    s1 = read_ymm_expr(insn, ops[1])
                    res = f"_mm256_cvtps_ph({s1}.ps256(), {imm})"
                    if ops[0].type == X86_OP_MEM:
                        emit(f"svm::wr<svm::Xmm>({mem_addr_expr(insn, ops[0])}, svm::Xmm::from_si({res}));")
                    else:
                        emit(write_xmm_stmt(_xmm_idx(insn.reg_name(ops[0].reg)), f"svm::Xmm::from_si({res})", True))
                else:
                    s1 = read_xmm_expr(insn, ops[1])
                    res = f"svm::Xmm::from_si(_mm_cvtps_ph({s1}.ps(), {imm}))"
                    if ops[0].type == X86_OP_MEM:
                        emit(f"svm::wr<uint64_t>({mem_addr_expr(insn, ops[0])}, {res}.lo);")
                    else:
                        emit(write_xmm_stmt(_xmm_idx(insn.reg_name(ops[0].reg)), res, True))
                continue

            # Shuffles / Inserts / Extracts / Permutes (128 & 256)
            if mn in ("vpshufd", "pshufd", "vpshufhw", "pshufhw", "vpshuflw", "pshuflw"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1])
                imm = ops[2].imm & 0xFF
                intr = {"pshufd": "_mm_shuffle_epi32", "pshufhw": "_mm_shufflehi_epi16", "pshuflw": "_mm_shufflelo_epi16"}[base]
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), {imm}))", is_vex))
                continue
            if mn in ("vshufps", "shufps", "vshufpd", "shufpd"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                is_pd = mn.endswith("pd")
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1]); s2 = read_ymm_expr(insn, ops[2]); imm = ops[3].imm & 0xFF
                    if is_pd:
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_shuffle_pd({s1}.pd256(), {s2}.pd256(), {imm}));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_shuffle_ps({s1}.ps256(), {s2}.ps256(), {imm}));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 4 else ops[1])
                    imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xFF
                    if is_pd:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_shuffle_pd({s1}.pd(), {s2}.pd(), {imm}))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_shuffle_ps({s1}.ps(), {s2}.ps(), {imm}))", is_vex))
                continue
            if mn in ("vpermilps", "vpermilpd"):
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                is_pd = mn.endswith("pd")
                if len(ops) == 3 and ops[2].type == X86_OP_IMM:
                    imm = ops[2].imm & 0xFF
                    if ops[0].size == 32:
                        s1 = read_ymm_expr(insn, ops[1])
                        intr = "_mm256_permute_pd" if is_pd else "_mm256_permute_ps"
                        t_s = "pd256" if is_pd else "ps256"
                        ret_f = "from_pd256" if is_pd else "from_ps256"
                        emit(f"ymm[{di}] = svm::Ymm::{ret_f}({intr}({s1}.{t_s}(), {imm}));")
                    else:
                        s1 = read_xmm_expr(insn, ops[1])
                        intr = "_mm_permute_pd" if is_pd else "_mm_permute_ps"
                        t_s = "pd" if is_pd else "ps"
                        ret_f = "from_pd" if is_pd else "from_ps"
                        emit(write_xmm_stmt(di, f"svm::Xmm::{ret_f}({intr}({s1}.{t_s}(), {imm}))", True))
                    continue
                if len(ops) == 3:
                    if ops[0].size == 32:
                        s1 = read_ymm_expr(insn, ops[1]); s2 = read_ymm_expr(insn, ops[2])
                        intr = "_mm256_permutevar_pd" if is_pd else "_mm256_permutevar_ps"
                        t_s = "pd256" if is_pd else "ps256"
                        ret_f = "from_pd256" if is_pd else "from_ps256"
                        emit(f"ymm[{di}] = svm::Ymm::{ret_f}({intr}({s1}.{t_s}(), {s2}.si256()));")
                    else:
                        s1 = read_xmm_expr(insn, ops[1]); s2 = read_xmm_expr(insn, ops[2])
                        intr = "_mm_permutevar_pd" if is_pd else "_mm_permutevar_ps"
                        t_s = "pd" if is_pd else "ps"
                        ret_f = "from_pd" if is_pd else "from_ps"
                        emit(write_xmm_stmt(di, f"svm::Xmm::{ret_f}({intr}({s1}.{t_s}(), {s2}.si()))", True))
                    continue
            if mn in ("vinsertps", "insertps"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                op_src2 = ops[2] if len(ops) == 4 else ops[1]
                s2 = f"svm::Xmm::from_f32(svm::rd<float>({mem_addr_expr(insn, op_src2)}))" if op_src2.type == X86_OP_MEM else read_xmm_expr(insn, op_src2)
                imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xFF
                emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_insert_ps({s1}.ps(), {s2}.ps(), {imm}))", is_vex))
                continue
            if mn in ("vextractps", "extractps"):
                si = _xmm_idx(insn.reg_name(ops[1].reg))
                imm = ops[2].imm & 3
                emit(write_op_u(insn, ops[0], f"svm::bit_cast<uint32_t>(ymm[{si}].lo.f32({imm}))", 4))
                continue
            if mn in ("vunpcklps", "unpcklps", "vunpckhps", "unpckhps", "vunpcklpd", "unpcklpd", "vunpckhpd", "unpckhpd"):
                is_vex = mn.startswith("v")
                base = mn[1:] if is_vex else mn
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                is_pd = base.endswith("pd")
                intr_n = {"unpcklps": "unpacklo_ps", "unpckhps": "unpackhi_ps", "unpcklpd": "unpacklo_pd", "unpckhpd": "unpackhi_pd"}[base]
                if ops[0].size == 32:
                    s1 = read_ymm_expr(insn, ops[1]); s2 = read_ymm_expr(insn, ops[2])
                    if is_pd:
                        emit(f"ymm[{di}] = svm::Ymm::from_pd256(_mm256_{intr_n}({s1}.pd256(), {s2}.pd256()));")
                    else:
                        emit(f"ymm[{di}] = svm::Ymm::from_ps256(_mm256_{intr_n}({s1}.ps256(), {s2}.ps256()));")
                else:
                    s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                    s2 = read_xmm_expr(insn, ops[2] if len(ops) == 3 else ops[1])
                    if is_pd:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_pd(_mm_{intr_n}({s1}.pd(), {s2}.pd()))", is_vex))
                    else:
                        emit(write_xmm_stmt(di, f"svm::Xmm::from_ps(_mm_{intr_n}({s1}.ps(), {s2}.ps()))", is_vex))
                continue
            if mn in ("vmovlhps", "movlhps", "vmovhlps", "movhlps"):
                is_vex = mn.startswith("v")
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                s2 = read_xmm_expr(insn, ops[2] if len(ops) == 3 else ops[1])
                intr = "_mm_movelh_ps" if "lhps" in mn else "_mm_movehl_ps"
                emit(write_xmm_stmt(di, f"svm::Xmm::from_ps({intr}({s1}.ps(), {s2}.ps()))", is_vex))
                continue

            # 128-bit Packed Integer SIMD
            base_i = mn[1:] if mn.startswith("v") else mn
            is_vex_i = mn.startswith("v")
            if base_i in _SIMD_I128_BINOPS:
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                s2 = read_xmm_expr(insn, ops[2] if len(ops) == 3 else ops[1])
                intr = _SIMD_I128_BINOPS[base_i]
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), {s2}.si()))", is_vex_i))
                continue
            if base_i in ("pabsb", "pabsw", "pabsd"):
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1])
                intr = {"pabsb": "_mm_abs_epi8", "pabsw": "_mm_abs_epi16", "pabsd": "_mm_abs_epi32"}[base_i]
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si()))", is_vex_i))
                continue
            if base_i in ("psllw", "pslld", "psllq", "psrlw", "psrld", "psrlq", "psraw", "psrad"):
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                op_cnt = ops[2] if len(ops) == 3 else ops[1]
                kind = base_i[1:4]
                es = {"w": "epi16", "d": "epi32", "q": "epi64"}[base_i[-1]]
                if op_cnt.type == X86_OP_IMM:
                    intr = f"_mm_{kind}i_{es}"
                    cnt_e = str(op_cnt.imm & 0xFF)
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), {cnt_e}))", is_vex_i))
                else:
                    intr = f"_mm_{kind}_{es}"
                    s2 = read_xmm_expr(insn, op_cnt)
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), {s2}.si()))", is_vex_i))
                continue
            if base_i in ("pslldq", "psrldq"):
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 3 else f"ymm[{di}].lo"
                imm = (ops[2] if len(ops) == 3 else ops[1]).imm & 0xFF
                intr = "_mm_slli_si128" if base_i == "pslldq" else "_mm_srli_si128"
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), {imm}))", is_vex_i))
                continue
            if base_i == "palignr":
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                s2 = read_xmm_expr(insn, ops[2] if len(ops) == 4 else ops[1])
                imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xFF
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si(_mm_alignr_epi8({s1}.si(), {s2}.si(), {imm}))", is_vex_i))
                continue
            if base_i in ("pinsrb", "pinsrw", "pinsrd", "pinsrq"):
                di = _xmm_idx(insn.reg_name(ops[0].reg))
                s1 = read_xmm_expr(insn, ops[1]) if len(ops) == 4 else f"ymm[{di}].lo"
                op_src = ops[2] if len(ops) == 4 else ops[1]
                imm = (ops[3] if len(ops) == 4 else ops[2]).imm & 0xF
                esz = {"pinsrb": 1, "pinsrw": 2, "pinsrd": 4, "pinsrq": 8}[base_i]
                val_e, _ = read_op_u(insn, op_src, esz if op_src.type == X86_OP_MEM else None)
                intr = {"pinsrb": "_mm_insert_epi8", "pinsrw": "_mm_insert_epi16", "pinsrd": "_mm_insert_epi32", "pinsrq": "_mm_insert_epi64"}[base_i]
                emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr}({s1}.si(), static_cast<{_ctype_s(4 if esz < 8 else 8)}>({val_e}), {imm}))", is_vex_i))
                continue
            if base_i in ("pextrb", "pextrw", "pextrd", "pextrq"):
                si = _xmm_idx(insn.reg_name(ops[1].reg))
                imm = ops[2].imm & 0xF
                esz = {"pextrb": 1, "pextrw": 2, "pextrd": 4, "pextrq": 8}[base_i]
                intr = {"pextrb": "_mm_extract_epi8", "pextrw": "_mm_extract_epi16", "pextrd": "_mm_extract_epi32", "pextrq": "_mm_extract_epi64"}[base_i]
                dst_sz = ops[0].size if ops[0].type == X86_OP_MEM else max(4, ops[0].size)
                emit(write_op_u(insn, ops[0], f"{intr}(ymm[{si}].lo.si(), {imm})", dst_sz if ops[0].type == X86_OP_MEM else esz))
                continue
            if base_i.startswith("pmovsx") or base_i.startswith("pmovzx"):
                kind = base_i[4:6]  # sx or zx
                pair = base_i[6:]   # bw, bd, bq, wd, wq, dq
                intr_map = {
                    ("sx", "bw"): "_mm_cvtepi8_epi16", ("sx", "bd"): "_mm_cvtepi8_epi32", ("sx", "bq"): "_mm_cvtepi8_epi64",
                    ("sx", "wd"): "_mm_cvtepi16_epi32", ("sx", "wq"): "_mm_cvtepi16_epi64", ("sx", "dq"): "_mm_cvtepi32_epi64",
                    ("zx", "bw"): "_mm_cvtepu8_epi16", ("zx", "bd"): "_mm_cvtepu8_epi32", ("zx", "bq"): "_mm_cvtepu8_epi64",
                    ("zx", "wd"): "_mm_cvtepu16_epi32", ("zx", "wq"): "_mm_cvtepu16_epi64", ("zx", "dq"): "_mm_cvtepu32_epi64",
                }
                if (kind, pair) in intr_map:
                    di = _xmm_idx(insn.reg_name(ops[0].reg))
                    if ops[1].type == X86_OP_MEM:
                        msz = ops[1].size
                        addr = mem_addr_expr(insn, ops[1])
                        if msz == 2:
                            s1 = f"svm::Xmm::from_si(_mm_cvtsi32_si128(svm::rd<uint16_t>({addr})))"
                        elif msz == 4:
                            s1 = f"svm::Xmm::from_f32(svm::rd<float>({addr}))"
                        elif msz == 8:
                            s1 = f"svm::Xmm::from_f64(svm::rd<double>({addr}))"
                        else:
                            s1 = f"svm::rd<svm::Xmm>({addr})"
                    else:
                        s1 = read_xmm_expr(insn, ops[1])
                    emit(write_xmm_stmt(di, f"svm::Xmm::from_si({intr_map[(kind, pair)]}({s1}.si()))", is_vex_i))
                    continue

            raise NotImplementedError(f"mnem:{raw_mn}")

        except NotImplementedError as e:
            tag = str(e)
            if tag not in unsupported:
                unsupported.append(tag)

    if unsupported:
        return LiftResult(
            ok=False,
            va=va,
            symbol=sym,
            extern_calls=extern_calls,
            has_indirect_call=has_indirect_call,
            has_loop=has_loop,
            has_switch=has_switch,
            canary_elided=canary_elided,
            orig_local_hi_delta=orig_local_hi_delta,
            caller_arg_masks=caller_arg_masks,
            failure_reason=f"unsupported:{unsupported[0]}",
            unsupported_mnemonics=unsupported,
        )

    final_body: list[str] = []
    final_vas: list[int] = []
    for bl, bva in zip(body_lines, body_vas):
        if bl.startswith("__LBL_") and bl.endswith("__"):
            lva = int(bl[6:14], 16)
            if lva in used_labels:
                final_body.append(f"L_{lva:08x}:;")
                final_vas.append(bva)
        else:
            final_body.append(bl)
            final_vas.append(bva)

    # Guarantee every control path ends in a return statement (-Werror,-Wreturn-type)
    last_non_label = ""
    for bl in reversed(final_body):
        s = bl.strip()
        if s and not s.endswith(":;"):
            last_non_label = s
            break
    tail = final_body[-1].strip() if final_body else ""
    if tail.startswith("L_") and tail.endswith(":;") and int(tail[2:10], 16) in elide_addrs:
        # A live branch lands on an elided noreturn call (e.g. __stack_chk_fail at the very end of the
        # function): reaching it means the original aborts, so trap instead of falling off the end.
        final_body.append(f"    SVM_LIFT_FAULT(SVM_FAULT_NORETURN, 0x{va:08x}ULL, 0);")
    elif tail.endswith(":;") or not (last_non_label.startswith("return ") or last_non_label.startswith("SVM_LIFT_FAULT(")):
        final_body.append("    " + _ret_stmt_expr())

    hdr = ['#include "svm_runtime.hpp"', ""]
    stk_type_list = ", ".join(["uint64_t"] * n_stk)
    stk_param_list = ", ".join(f"uint64_t a_stk{k}" for k in range(n_stk))
    ret_cpp = _cpp_ret_type(ret_kind)
    if has_direct_self_rec:
        hdr.append(
            f'extern "C" SVM_SYSV_ABI {ret_cpp} {sym}(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, '
            f"{stk_type_list}, "
            "__m128, __m128, __m128, __m128, __m128, __m128, __m128, __m128);"
        )
    for tgt in extern_calls:
        prt, pns = proto_sigs.get(tgt, (_cpp_ret_type(_abi_ret_kind(tgt, "i64")), max(_abi_n_stk(tgt), callee_max_stk.get(tgt, 4))))
        p_stk_t = ", ".join(["uint64_t"] * pns)
        rt_attr = " __attribute__((returns_twice))" if tgt in _returns_twice_vas() else ""
        hdr.append(
            f'extern "C" SVM_SYSV_ABI {prt} __svm_va_{tgt:08x}(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, '
            f"{p_stk_t}, "
            f'__m128, __m128, __m128, __m128, __m128, __m128, __m128, __m128){rt_attr};'
        )
    if extern_calls or has_direct_self_rec:
        hdr.append("")

    hdr += [
        f'extern "C" SVM_SYSV_ABI {ret_cpp} {sym}(',
        "    uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, uint64_t r8, uint64_t r9,",
        f"    {stk_param_list},",
        "    __m128 a_xmm0, __m128 a_xmm1, __m128 a_xmm2, __m128 a_xmm3,",
        "    __m128 a_xmm4, __m128 a_xmm5, __m128 a_xmm6, __m128 a_xmm7) {",
        *((
            f"    uint8_t* const stk_zone = static_cast<uint8_t*>(__builtin_alloca_with_align({_ALLOCA_ZONE + frame_cap}ULL, 256));",
            f"    uint8_t* const stk = stk_zone + {_ALLOCA_ZONE}ULL;",
            f"    __builtin_memset(stk, 0, {frame_cap}ULL);",
        ) if dyn_rsp else (f"    alignas(32) uint8_t stk[{frame_cap}]{{}};",)),
        "    uint64_t rax = 0;",
        "    uint64_t rbx = 0, rbp = 0;",
        f"    uint64_t rsp = reinterpret_cast<uint64_t>(&stk[{entry_rsp_off}]);",
        "    uint64_t r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0;",
        "    (void)stk; (void)rax; (void)rsp;",
        "    (void)rdi; (void)rsi; (void)rdx; (void)rcx; (void)r8; (void)r9;",
        "    (void)rbx; (void)rbp; (void)r10; (void)r11; (void)r12; (void)r13; (void)r14; (void)r15;",
        "    bool fl_cf = false, fl_zf = false, fl_sf = false, fl_of = false, fl_pf = false, fl_df = false;",
        "    (void)fl_cf; (void)fl_zf; (void)fl_sf; (void)fl_of; (void)fl_pf; (void)fl_df;",
        "    svm::Ymm ymm[16]{};",
        "    ymm[0].lo = svm::Xmm::from_ps(a_xmm0); ymm[1].lo = svm::Xmm::from_ps(a_xmm1);",
        "    ymm[2].lo = svm::Xmm::from_ps(a_xmm2); ymm[3].lo = svm::Xmm::from_ps(a_xmm3);",
        "    ymm[4].lo = svm::Xmm::from_ps(a_xmm4); ymm[5].lo = svm::Xmm::from_ps(a_xmm5);",
        "    ymm[6].lo = svm::Xmm::from_ps(a_xmm6); ymm[7].lo = svm::Xmm::from_ps(a_xmm7);",
    ]
    for k in range(n_stk):
        hdr.append(f"    svm::wr<uint64_t>(rsp + {k * 8}ULL, a_stk{k});")
    hdr.append("    rsp -= 8ULL; // simulated return address slot at entry")
    cpp_code = "\n".join(hdr + final_body + ["}", ""])
    line_vas: dict[int, int] = {}
    ln_no = sum(h.count("\n") + 1 for h in hdr)
    for bl, bva in zip(final_body, final_vas):
        for k in range(bl.count("\n") + 1):
            line_vas[ln_no + k] = bva
        ln_no += bl.count("\n") + 1

    return LiftResult(
        ok=True,
        va=va,
        symbol=sym,
        cpp_code=cpp_code,
        ret_kind=ret_kind,
        uses_xmm_args=uses_xmm_args,
        uses_stack_args=n_stk,
        extern_calls=extern_calls,
        has_indirect_call=has_indirect_call,
        has_loop=has_loop,
        has_switch=has_switch,
        canary_elided=canary_elided,
        orig_local_hi_delta=orig_local_hi_delta,
        orig_frame_size=orig_frame_size,
        caller_arg_masks=caller_arg_masks,
        tier_tag="cfg",
        line_vas=line_vas,
    )
