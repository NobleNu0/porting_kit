"""Binary-vs-binary Z3 SMT equivalence prover for acyclic SysV-AMD64 functions."""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Any

import z3
from capstone import CS_ARCH_X86, CS_MODE_64, Cs, CsInsn
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_INVALID, X86_REG_RIP

_MD = Cs(CS_ARCH_X86, CS_MODE_64)
_MD.detail = True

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
_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15")


class UnsupportedSmtOp(Exception):
    pass


@dataclass
class SymState:
    regs: dict[str, z3.BitVecRef]
    mem: z3.ArrayRef
    cf: z3.BoolRef
    zf: z3.BoolRef
    sf: z3.BoolRef
    of: z3.BoolRef
    conds: list[z3.BoolRef]
    pc: int

    def clone(self) -> SymState:
        return SymState(
            regs=dict(self.regs),
            mem=self.mem,
            cf=self.cf,
            zf=self.zf,
            sf=self.sf,
            of=self.of,
            conds=list(self.conds),
            pc=self.pc,
        )


def _bv_parity_even(low8: z3.BitVecRef) -> z3.BoolRef:
    b = z3.Extract(0, 0, low8)
    for i in range(1, 8):
        b = b ^ z3.Extract(i, i, low8)
    return b == z3.BitVecVal(0, 1)


def _read_reg_bv(st: SymState, rn: str) -> tuple[z3.BitVecRef, int]:
    canon, sz, shift = _GPR_CANON[rn]
    val = st.regs[canon]
    if sz == 8:
        return val, 8
    return z3.Extract(shift + sz * 8 - 1, shift, val), sz


def _write_reg_bv(st: SymState, rn: str, expr: z3.BitVecRef) -> None:
    canon, sz, shift = _GPR_CANON[rn]
    if sz == 8:
        st.regs[canon] = expr
    elif sz == 4:
        st.regs[canon] = z3.ZeroExt(32, expr)
    elif shift == 0:
        hi = z3.Extract(63, sz * 8, st.regs[canon])
        st.regs[canon] = z3.Concat(hi, expr)
    else:
        hi = z3.Extract(63, 16, st.regs[canon])
        lo = z3.Extract(7, 0, st.regs[canon])
        st.regs[canon] = z3.Concat(hi, expr, lo)


def _mem_read_bv(mem: z3.ArrayRef, addr: z3.BitVecRef, sz: int, ro_reader=None) -> z3.BitVecRef:
    if ro_reader is not None and z3.is_bv_value(addr):
        concrete_bytes = ro_reader(addr.as_long(), sz)
        if concrete_bytes is not None:
            val = int.from_bytes(concrete_bytes, "little")
            return z3.BitVecVal(val, sz * 8)
    bs = [z3.Select(mem, addr + i) for i in range(sz)]
    if sz == 1:
        return bs[0]
    return z3.Concat(*reversed(bs))


def _mem_write_bv(mem: z3.ArrayRef, addr: z3.BitVecRef, sz: int, val: z3.BitVecRef) -> z3.ArrayRef:
    m = mem
    for i in range(sz):
        b = z3.Extract(i * 8 + 7, i * 8, val)
        m = z3.Store(m, addr + i, b)
    return m


def _eval_mem_addr(st: SymState, insn: CsInsn, op) -> z3.BitVecRef:
    mem = op.mem
    if mem.segment != X86_REG_INVALID:
        raise UnsupportedSmtOp(f"seg:{insn.reg_name(mem.segment)}")
    if mem.base == X86_REG_RIP:
        return z3.BitVecVal((insn.address + insn.size + mem.disp) & 0xFFFFFFFFFFFFFFFF, 64)
    addr = z3.BitVecVal(mem.disp & 0xFFFFFFFFFFFFFFFF, 64)
    if mem.base != X86_REG_INVALID:
        canon, _, _ = _GPR_CANON[insn.reg_name(mem.base)]
        addr = addr + st.regs[canon]
    if mem.index != X86_REG_INVALID:
        canon, _, _ = _GPR_CANON[insn.reg_name(mem.index)]
        addr = addr + st.regs[canon] * mem.scale
    return addr


def _eval_op_bv(st: SymState, insn: CsInsn, op, forced_sz: int | None = None, ro_reader=None) -> tuple[z3.BitVecRef, int]:
    sz = forced_sz or op.size
    if op.type == X86_OP_REG:
        return _read_reg_bv(st, insn.reg_name(op.reg))
    if op.type == X86_OP_IMM:
        return z3.BitVecVal(op.imm & ((1 << (sz * 8)) - 1), sz * 8), sz
    if op.type == X86_OP_MEM:
        addr = _eval_mem_addr(st, insn, op)
        return _mem_read_bv(st.mem, addr, sz, ro_reader=ro_reader), sz
    raise UnsupportedSmtOp("op_type")


def _write_op_bv(st: SymState, insn: CsInsn, op, val: z3.BitVecRef, forced_sz: int | None = None) -> None:
    sz = forced_sz or op.size
    if op.type == X86_OP_REG:
        _write_reg_bv(st, insn.reg_name(op.reg), val)
        return
    if op.type == X86_OP_MEM:
        addr = _eval_mem_addr(st, insn, op)
        st.mem = _mem_write_bv(st.mem, addr, sz, val)
        return
    raise UnsupportedSmtOp("write_op")


def _z3_cond(st: SymState, cc: str) -> z3.BoolRef:
    tbl = {
        "e": st.zf, "z": st.zf,
        "ne": z3.Not(st.zf), "nz": z3.Not(st.zf),
        "a": z3.And(z3.Not(st.cf), z3.Not(st.zf)),
        "ae": z3.Not(st.cf), "nb": z3.Not(st.cf), "nc": z3.Not(st.cf),
        "b": st.cf, "c": st.cf, "nae": st.cf,
        "be": z3.Or(st.cf, st.zf), "na": z3.Or(st.cf, st.zf),
        "g": z3.And(z3.Not(st.zf), st.sf == st.of),
        "ge": st.sf == st.of, "nl": st.sf == st.of,
        "l": st.sf != st.of, "nge": st.sf != st.of,
        "le": z3.Or(st.zf, st.sf != st.of),
        "s": st.sf, "ns": z3.Not(st.sf),
        "o": st.of, "no": z3.Not(st.of),
    }
    if cc not in tbl:
        raise UnsupportedSmtOp(f"cc:{cc}")
    return tbl[cc]


def _set_logic_flags(st: SymState, res: z3.BitVecRef, sz: int) -> None:
    bits = sz * 8
    st.cf = z3.BoolVal(False)
    st.of = z3.BoolVal(False)
    st.zf = res == z3.BitVecVal(0, bits)
    st.sf = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)


def _set_sub_flags(st: SymState, a: z3.BitVecRef, b: z3.BitVecRef, res: z3.BitVecRef, sz: int) -> None:
    bits = sz * 8
    st.cf = z3.ULT(a, b)
    st.zf = res == z3.BitVecVal(0, bits)
    st.sf = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
    sa = z3.Extract(bits - 1, bits - 1, a)
    sb = z3.Extract(bits - 1, bits - 1, b)
    sr = z3.Extract(bits - 1, bits - 1, res)
    st.of = z3.And(sa != sb, sa != sr)


def _set_add_flags(st: SymState, a: z3.BitVecRef, b: z3.BitVecRef, res: z3.BitVecRef, sz: int) -> None:
    bits = sz * 8
    st.cf = z3.ULT(res, a)
    st.zf = res == z3.BitVecVal(0, bits)
    st.sf = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
    sa = z3.Extract(bits - 1, bits - 1, a)
    sb = z3.Extract(bits - 1, bits - 1, b)
    sr = z3.Extract(bits - 1, bits - 1, res)
    st.of = z3.And(sa == sb, sa != sr)


def _sym_exec_paths(
    code: bytes,
    base_va: int,
    init_state: SymState,
    ro_reader=None,
    max_paths: int = 64,
    max_steps: int = 256,
) -> list[SymState]:
    insns = list(_MD.disasm(code, base_va))
    if not insns:
        raise UnsupportedSmtOp("empty_disasm")
    insn_map = {i.address: i for i in insns}
    end_va = base_va + len(code)

    finished: list[SymState] = []
    work: list[tuple[SymState, int]] = [(init_state, 0)]

    while work:
        if len(finished) + len(work) > max_paths:
            raise UnsupportedSmtOp("too_many_paths")
        st, steps = work.pop()
        while True:
            if steps >= max_steps:
                raise UnsupportedSmtOp("step_limit")
            if st.pc not in insn_map:
                raise UnsupportedSmtOp(f"pc_oob:0x{st.pc:x}")
            insn = insn_map[st.pc]
            steps += 1
            mn = insn.mnemonic
            ops = insn.operands
            next_pc = insn.address + insn.size

            if mn in ("nop", "endbr64"):
                st.pc = next_pc
                continue
            if mn == "ret":
                st.regs["rsp"] = st.regs["rsp"] + z3.BitVecVal(8, 64)
                finished.append(st)
                break
            if mn == "jmp":
                if ops[0].type != X86_OP_IMM or not (base_va <= ops[0].imm < end_va):
                    raise UnsupportedSmtOp("jmp_oob")
                tgt = ops[0].imm
                if tgt <= insn.address:
                    raise UnsupportedSmtOp("loop_backedge")
                st.pc = tgt
                continue
            if mn.startswith("j"):
                cc = mn[1:]
                if ops[0].type != X86_OP_IMM or not (base_va <= ops[0].imm < end_va):
                    raise UnsupportedSmtOp("jcc_oob")
                tgt = ops[0].imm
                if tgt <= insn.address:
                    raise UnsupportedSmtOp("loop_backedge")
                cond = _z3_cond(st, cc)
                t_st = st.clone()
                t_st.conds.append(cond)
                t_st.pc = tgt
                work.append((t_st, steps))
                st.conds.append(z3.Not(cond))
                st.pc = next_pc
                continue
            if mn in ("call", "syscall", "int3", "ud2"):
                raise UnsupportedSmtOp(mn)

            if mn == "push":
                val, _ = _eval_op_bv(st, insn, ops[0], 8, ro_reader)
                st.regs["rsp"] = st.regs["rsp"] - z3.BitVecVal(8, 64)
                st.mem = _mem_write_bv(st.mem, st.regs["rsp"], 8, val)
            elif mn == "pop":
                val = _mem_read_bv(st.mem, st.regs["rsp"], 8, ro_reader)
                _write_op_bv(st, insn, ops[0], val, 8)
                st.regs["rsp"] = st.regs["rsp"] + z3.BitVecVal(8, 64)
            elif mn in ("mov", "movabs"):
                val, sz = _eval_op_bv(st, insn, ops[1], ops[0].size, ro_reader)
                _write_op_bv(st, insn, ops[0], val, sz)
            elif mn == "movzx":
                val, _ = _eval_op_bv(st, insn, ops[1], ops[1].size, ro_reader)
                _write_op_bv(st, insn, ops[0], z3.ZeroExt(ops[0].size * 8 - ops[1].size * 8, val), ops[0].size)
            elif mn in ("movsx", "movsxd"):
                val, s_sz = _eval_op_bv(st, insn, ops[1], ops[1].size, ro_reader)
                _write_op_bv(st, insn, ops[0], z3.SignExt(ops[0].size * 8 - s_sz * 8, val), ops[0].size)
            elif mn == "lea":
                addr = _eval_mem_addr(st, insn, ops[1])
                if ops[0].size == 4:
                    addr = z3.Extract(31, 0, addr)
                _write_op_bv(st, insn, ops[0], addr, ops[0].size)
            elif mn == "cdq":
                eax = z3.Extract(31, 0, st.regs["rax"])
                st.regs["rdx"] = z3.If(eax < z3.BitVecVal(0, 32), z3.BitVecVal(0xFFFFFFFF, 64), z3.BitVecVal(0, 64))
            elif mn == "cqo":
                st.regs["rdx"] = z3.If(st.regs["rax"] < z3.BitVecVal(0, 64), z3.BitVecVal(0xFFFFFFFFFFFFFFFF, 64), z3.BitVecVal(0, 64))
            elif mn == "cdqe":
                st.regs["rax"] = z3.SignExt(32, z3.Extract(31, 0, st.regs["rax"]))
            elif mn == "add":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b, _ = _eval_op_bv(st, insn, ops[1], sz, ro_reader=ro_reader)
                r = a + b
                _set_add_flags(st, a, b, r, sz)
                _write_op_bv(st, insn, ops[0], r, sz)
            elif mn == "sub":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b, _ = _eval_op_bv(st, insn, ops[1], sz, ro_reader=ro_reader)
                r = a - b
                _set_sub_flags(st, a, b, r, sz)
                _write_op_bv(st, insn, ops[0], r, sz)
            elif mn == "inc":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b = z3.BitVecVal(1, sz * 8)
                r = a + b
                old_cf = st.cf
                _set_add_flags(st, a, b, r, sz)
                st.cf = old_cf
                _write_op_bv(st, insn, ops[0], r, sz)
            elif mn == "dec":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b = z3.BitVecVal(1, sz * 8)
                r = a - b
                old_cf = st.cf
                _set_sub_flags(st, a, b, r, sz)
                st.cf = old_cf
                _write_op_bv(st, insn, ops[0], r, sz)
            elif mn == "neg":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                z = z3.BitVecVal(0, sz * 8)
                r = z - a
                _set_sub_flags(st, z, a, r, sz)
                _write_op_bv(st, insn, ops[0], r, sz)
            elif mn == "not":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                _write_op_bv(st, insn, ops[0], ~a, sz)
            elif mn in ("and", "or", "xor"):
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b, _ = _eval_op_bv(st, insn, ops[1], sz, ro_reader=ro_reader)
                r = (a & b) if mn == "and" else ((a | b) if mn == "or" else (a ^ b))
                _set_logic_flags(st, r, sz)
                _write_op_bv(st, insn, ops[0], r, sz)
            elif mn == "cmp":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b, _ = _eval_op_bv(st, insn, ops[1], sz, ro_reader=ro_reader)
                _set_sub_flags(st, a, b, a - b, sz)
            elif mn == "test":
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                b, _ = _eval_op_bv(st, insn, ops[1], sz, ro_reader=ro_reader)
                _set_logic_flags(st, a & b, sz)
            elif mn in ("shl", "sal", "shr", "sar"):
                if ops[1].type != X86_OP_IMM:
                    raise UnsupportedSmtOp(f"{mn}_reg_shift")
                a, sz = _eval_op_bv(st, insn, ops[0], ro_reader=ro_reader)
                sh = ops[1].imm & (63 if sz == 8 else 31)
                if sh > 0:
                    shv = z3.BitVecVal(sh, sz * 8)
                    if mn in ("shl", "sal"):
                        r = a << shv
                    elif mn == "shr":
                        r = z3.LShR(a, shv)
                    else:
                        r = a >> shv
                    _write_op_bv(st, insn, ops[0], r, sz)
                    st.zf = r == z3.BitVecVal(0, sz * 8)
                    st.sf = z3.Extract(sz * 8 - 1, sz * 8 - 1, r) == z3.BitVecVal(1, 1)
            elif mn == "imul" and len(ops) in (2, 3):
                sz = ops[0].size
                a, _ = _eval_op_bv(st, insn, ops[1] if len(ops) == 3 else ops[0], sz, ro_reader)
                b, _ = _eval_op_bv(st, insn, ops[2] if len(ops) == 3 else ops[1], sz, ro_reader)
                _write_op_bv(st, insn, ops[0], a * b, sz)
            elif mn.startswith("set"):
                cond = _z3_cond(st, mn[3:])
                _write_op_bv(st, insn, ops[0], z3.If(cond, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)), 1)
            elif mn.startswith("cmov"):
                cond = _z3_cond(st, mn[4:])
                sz = ops[0].size
                cur, _ = _eval_op_bv(st, insn, ops[0], sz, ro_reader)
                src, _ = _eval_op_bv(st, insn, ops[1], sz, ro_reader)
                _write_op_bv(st, insn, ops[0], z3.If(cond, src, cur), sz)
            else:
                raise UnsupportedSmtOp(f"mnem:{mn}")

            st.pc = next_pc

    return finished


def prove_smt_bin_equiv(
    orig_bytes: bytes,
    orig_va: int,
    cand_bytes: bytes,
    cand_va: int,
    ret_kind: str = "i64",
    orig_ro_reader=None,
    cand_ro_reader=None,
    timeout_ms: int = 250,
    max_total_sec: float = 0.5,
) -> tuple[bool, str]:
    """
    Formally prove equivalence between original machine code bytes and compiled -O2 ELF .o bytes.
    Enforces non-vacuity: len(paths) >= 1, SAT path preconditions, z3.unsat on every feasible path.
    """
    if len(orig_bytes) > 512:
        return False, "smt_skip:too_large"

    mem0 = z3.Array("mem0", z3.BitVecSort(64), z3.BitVecSort(8))
    rsp0 = z3.BitVecVal(0x00000001090FE000, 64)
    init_regs = {r: z3.BitVec(f"{r}_0", 64) for r in _ALL_GPRS}
    init_regs["rsp"] = rsp0

    # Non-aliasing preconditions: argument GPRs do not point inside the 4 KiB local stack frame
    base_conds: list[z3.BoolRef] = []
    stk_lo = rsp0 - z3.BitVecVal(0x1000, 64)
    stk_hi = rsp0 + z3.BitVecVal(0x100, 64)
    for arg_r in ("rdi", "rsi", "rdx", "rcx", "r8", "r9"):
        base_conds.append(z3.Or(z3.ULT(init_regs[arg_r], stk_lo), z3.UGE(init_regs[arg_r], stk_hi)))

    st_o = SymState(
        regs=dict(init_regs), mem=mem0,
        cf=z3.Bool("cf_0"), zf=z3.Bool("zf_0"), sf=z3.Bool("sf_0"), of=z3.Bool("of_0"),
        conds=list(base_conds), pc=orig_va,
    )
    st_c = SymState(
        regs=dict(init_regs), mem=mem0,
        cf=st_o.cf, zf=st_o.zf, sf=st_o.sf, of=st_o.of,
        conds=list(base_conds), pc=cand_va,
    )

    try:
        orig_paths = _sym_exec_paths(orig_bytes, orig_va, st_o, ro_reader=orig_ro_reader)
        cand_paths = _sym_exec_paths(cand_bytes, cand_va, st_c, ro_reader=cand_ro_reader)
    except UnsupportedSmtOp as e:
        return False, f"smt_unsupported:{e}"

    if not orig_paths or not cand_paths:
        return False, "smt_vacuous:no_paths"
    if len(orig_paths) * len(cand_paths) > 32:
        return False, "smt_skip:too_many_pairs"

    probe_addr = z3.BitVec("probe_addr", 64)
    non_local = z3.Or(z3.ULT(probe_addr, stk_lo), z3.UGE(probe_addr, rsp0 + z3.BitVecVal(8, 64)))

    feasible_pairs = 0
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    t_start = time.monotonic()

    for op in orig_paths:
        for cp in cand_paths:
            if time.monotonic() - t_start > max_total_sec:
                return False, "smt_budget_exceeded"
            s.push()
            s.add(*op.conds)
            s.add(*cp.conds)
            chk = s.check()
            if chk == z3.unsat:
                s.pop()
                continue
            if chk != z3.sat:
                s.pop()
                return False, "smt_unknown_precond"
            feasible_pairs += 1

            # Build difference condition (must be UNSAT!)
            diffs: list[z3.BoolRef] = []
            diffs.append(op.regs["rsp"] != cp.regs["rsp"])
            for cs in _CALLEE_SAVED:
                diffs.append(op.regs[cs] != cp.regs[cs])
            if ret_kind in ("i64", "u64", "ptr"):
                diffs.append(op.regs["rax"] != cp.regs["rax"])
            elif ret_kind in ("i32", "u32"):
                diffs.append(z3.Extract(31, 0, op.regs["rax"]) != z3.Extract(31, 0, cp.regs["rax"]))
            elif ret_kind in ("i16", "u16"):
                diffs.append(z3.Extract(15, 0, op.regs["rax"]) != z3.Extract(15, 0, cp.regs["rax"]))
            elif ret_kind in ("i8", "u8", "bool"):
                diffs.append(z3.Extract(7, 0, op.regs["rax"]) != z3.Extract(7, 0, cp.regs["rax"]))
            diffs.append(z3.And(non_local, z3.Select(op.mem, probe_addr) != z3.Select(cp.mem, probe_addr)))

            s.add(z3.Or(*diffs))
            res = s.check()
            s.pop()
            if res != z3.unsat:
                return False, f"smt_counterexample_or_{res}"

    if feasible_pairs == 0:
        return False, "smt_vacuous:0_feasible_pairs"
    return True, f"smt_proved:{feasible_pairs}_paths"
