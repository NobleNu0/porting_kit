"""Whole-binary System V AMD64 ABI signature & call-site analyzer for a SysV target ELF."""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from capstone import CsInsn
from capstone.x86 import (
    X86_OP_IMM,
    X86_OP_MEM,
    X86_OP_REG,
    X86_REG_INVALID,
    X86_REG_RBP,
    X86_REG_RSP,
)

from sysvmatch import target as _T
from sysvmatch.lifter import _COND_JCC, _GPR_CANON, _disasm_cfg, _xmm_idx
from sysvmatch.verify import _elf_va_to_off


_FLAGS_ONLY = frozenset({
    "cmp", "test", "bt",
    "ucomiss", "vucomiss", "ucomisd", "vucomisd",
    "comiss", "vcomiss", "comisd", "vcomisd",
    "vptest", "ptest",
})


def _regs_read_written(ins: CsInsn) -> tuple[set[str], set[str], bool]:
    """Return (read_canon, write_canon, is_partial_write_only) for rax/rdx/xmm0/xmm1."""
    mn = ins.mnemonic
    if mn.startswith("lock "):
        mn = mn[5:]
    ops = ins.operands
    reads: set[str] = set()
    writes: set[str] = set()

    if mn in ("cdq", "cqo"):
        reads.add("rax")
        writes.add("rdx")
        return reads, writes, False
    if mn in ("cbw", "cwde", "cdqe"):
        reads.add("rax")
        writes.add("rax")
        return reads, writes, False
    if mn == "cwd":
        reads.add("rax")
        writes.add("rdx")
        return reads, writes, False
    if mn in ("mul", "imul") and len(ops) == 1:
        reads.add("rax")
        writes.update({"rax", "rdx"})
    elif mn in ("div", "idiv"):
        reads.update({"rax", "rdx"})
        writes.update({"rax", "rdx"})

    # 2-op and 3-op self-zero idioms (`xor edx, edx`, `vxorps xmm1, xmm1, xmm1`) write dst without reading it
    is_2op_self_zero = (
        mn in ("xor", "pxor", "xorps", "xorpd", "sub", "psubb", "psubw", "psubd", "psubq")
        and len(ops) == 2
        and ops[0].type == X86_OP_REG
        and ops[1].type == X86_OP_REG
        and ops[0].reg == ops[1].reg
    )
    is_vex_self_zero = (
        mn in ("vxorps", "vxorpd", "vpxor", "vsubps", "vsubpd", "vpsubb", "vpsubw", "vpsubd", "vpsubq")
        and len(ops) == 3
        and ops[1].type == X86_OP_REG
        and ops[2].type == X86_OP_REG
        and ops[1].reg == ops[2].reg
    )

    def _op_reg_tag(reg_id: int) -> str | None:
        rn = ins.reg_name(reg_id)
        if rn in _GPR_CANON:
            g = _GPR_CANON[rn][0]
            if g in ("rax", "rdx"):
                return g
            return None
        xi = _xmm_idx(rn)
        if xi == 0:
            return "xmm0"
        if xi == 1:
            return "xmm1"
        return None

    for oi, op in enumerate(ops):
        if op.type == X86_OP_MEM:
            for mr in (op.mem.base, op.mem.index):
                if mr != X86_REG_INVALID:
                    t = _op_reg_tag(mr)
                    if t:
                        reads.add(t)
        elif op.type == X86_OP_REG:
            t = _op_reg_tag(op.reg)
            if not t:
                continue
            if oi == 0 and mn not in _FLAGS_ONLY:
                # Instructions that read AND write op0
                if mn in ("add", "sub", "adc", "sbb", "and", "or", "xor", "inc", "dec", "neg", "not",
                          "shl", "sal", "shr", "sar", "rol", "ror", "shld", "shrd", "imul",
                          "xadd", "xchg", "cmpxchg", "bts", "btr", "btc",
                          "addss", "subss", "mulss", "divss", "minss", "maxss", "addsd", "subsd", "mulsd", "divsd",
                          "addps", "subps", "mulps", "divps", "xorps", "orps", "andps", "pxor", "por", "pand",
                          "pinsrb", "pinsrw", "pinsrd", "pinsrq", "insertps"):
                    if not is_2op_self_zero:
                        reads.add(t)
                writes.add(t)
            else:
                if not ((is_vex_self_zero and oi in (1, 2)) or (is_2op_self_zero and oi == 1)):
                    reads.add(t)

    return reads, writes, False


def _trace_post_call_reads(
    insns: list[CsInsn],
    idx_by_addr: dict[int, int],
    start_idx: int,
) -> set[str]:
    """CFG-bounded forward scan from call+1 to find {rax,rdx,xmm0,xmm1} read before written."""
    consumed: set[str] = set()
    # State: (insn_idx, written_frozenset)
    q: list[tuple[int, frozenset[str]]] = [(start_idx, frozenset())]
    seen: set[tuple[int, frozenset[str]]] = set()
    steps = 0
    while q and steps < 96:
        cur_i, written = q.pop(0)
        while 0 <= cur_i < len(insns) and steps < 96:
            st = (cur_i, written)
            if st in seen:
                break
            seen.add(st)
            steps += 1
            ins = insns[cur_i]
            mn = ins.mnemonic
            ops = ins.operands
            if mn == "call":
                break
            if mn == "ret":
                # Tail/pass-through return could forward return regs, stop without inferring
                break

            reads, wrs, _ = _regs_read_written(ins)
            for r in reads:
                if r not in written:
                    consumed.add(r)
            nw = written | wrs

            if mn in ("ud2", "int3", "int"):
                break
            if mn == "jmp":
                if ops and ops[0].type == X86_OP_IMM and ops[0].imm in idx_by_addr:
                    q.append((idx_by_addr[ops[0].imm], nw))
                break
            if mn in _COND_JCC:
                if ops and ops[0].type == X86_OP_IMM and ops[0].imm in idx_by_addr:
                    q.append((idx_by_addr[ops[0].imm], nw))
                q.append((cur_i + 1, nw))
                break
            written = nw
            cur_i += 1
    return consumed


def analyze_binary(max_funcs: int = 0) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    rows = con.execute("SELECT va, end_va, size FROM functions WHERE size > 0 ORDER BY va").fetchall()
    con.close()
    if max_funcs > 0:
        rows = rows[:max_funcs]

    elf = _T.elf_path().read_bytes()
    func_set = {r[0] for r in rows}

    # Per-function local facts
    callee_ret_writes: dict[int, set[str]] = {}
    in_stk_max: dict[int, int] = {}
    out_stk_max: dict[int, int] = {}
    lock_funcs: set[int] = set()
    caller_reads_by_tgt: dict[int, set[str]] = collections.defaultdict(set)
    tail_edges: list[tuple[int, int]] = []  # caller -> tail callee
    passthrough: dict[int, set[int]] = collections.defaultdict(set)  # returns what these callees return

    t0 = time.time()
    for fi, (va, end_va, sz) in enumerate(rows):
        fo = _elf_va_to_off(va)
        if fo is None or fo + sz > len(elf):
            continue
        code = elf[fo : fo + sz]
        insns, jump_tables, _, decoded_ok = _disasm_cfg(code, va, elf, _elf_va_to_off)
        if not decoded_ok or not insns:
            continue

        idx_by_addr = {ins.address: idx for idx, ins in enumerate(insns)}
        has_fp = len(insns) >= 2 and insns[0].mnemonic == "push" and insns[1].mnemonic == "mov" and insns[1].op_str == "rbp, rsp"

        max_in = 0
        max_out = 0
        has_lock = False
        ret_live: set[str] = set()

        # Estimate local stack depth at entry for incoming stack arg detection
        push_bytes = 0
        sub_bytes = 0
        in_prologue = True
        prologue_pushed: set[str] = set()  # a pop of one of these before ret restores the entry value

        for idx, ins in enumerate(insns):
            mn = ins.mnemonic
            ops = ins.operands
            if mn.startswith("lock ") or (mn == "xchg" and "[" in ins.op_str):
                has_lock = True

            if in_prologue and idx < 16:
                if mn == "push":
                    push_bytes += 8
                    if ops and ops[0].type == X86_OP_REG:
                        prologue_pushed.add(ins.reg_name(ops[0].reg))
                elif mn == "sub" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RSP and ops[1].type == X86_OP_IMM:
                    sub_bytes += int(ops[1].imm)
                    in_prologue = False
                elif mn in ("call", "jmp", "ret") or mn in _COND_JCC:
                    in_prologue = False
                elif mn == "mov" and ops and ops[0].type == X86_OP_REG and ops[0].reg == X86_REG_RBP:
                    pass
                else:
                    in_prologue = False

            # Incoming stack args:
            # - With FP: [rbp + 16 + 8*k] for 0 <= k < 16
            # - Without FP (leaf before push/sub): [rsp + 8 + 8*k] (k >= 0) when push_bytes==0 and sub_bytes==0
            for oi, op in enumerate(ops):
                if op.type == X86_OP_MEM:
                    m = op.mem
                    if has_fp and m.base == X86_REG_RBP and m.index == 0 and 16 <= m.disp < 16 + 128:
                        k = (m.disp - 16) // 8 + 1
                        if k > max_in:
                            max_in = k
                    elif not has_fp and push_bytes == 0 and sub_bytes == 0 and idx < 20 and m.base == X86_REG_RSP and m.index == 0 and 8 <= m.disp < 8 + 128:
                        k = (m.disp - 8) // 8 + 1
                        if k > max_in:
                            max_in = k
                    # Outgoing stack args written cleanly via [rsp + disp] where disp >= 0
                    if oi == 0 and m.base == X86_REG_RSP and m.index == 0 and 0 <= m.disp < 128:
                        # Heuristic: distinguish outgoing arg slots [rsp+0..64] when function has calls
                        # Look ahead within 12 insns for a call/tailjmp
                        for la in range(idx + 1, min(len(insns), idx + 14)):
                            if insns[la].mnemonic in ("call", "jmp"):
                                k = (m.disp // 8) + 1
                                if k > max_out:
                                    max_out = k
                                break
                            if insns[la].mnemonic == "ret":
                                break

            # Detect `lea reg, [rbp + disp]` / `lea reg, [rsp + disp]` referencing high stack arg slots (e.g. `lea rax, [rbp+0x40]`)
            if mn == "lea" and len(ops) == 2 and ops[1].type == X86_OP_MEM:
                lm = ops[1].mem
                if has_fp and lm.base == X86_REG_RBP and lm.index == 0 and 16 <= lm.disp < 16 + 128:
                    k = min(16, (lm.disp - 16) // 8 + 3)
                    if k > max_in:
                        max_in = k
                elif not has_fp and push_bytes == 0 and sub_bytes == 0 and idx < 24 and lm.base == X86_REG_RSP and lm.index == 0 and 8 <= lm.disp < 8 + 128:
                    k = min(16, (lm.disp - 8) // 8 + 3)
                    if k > max_in:
                        max_in = k
            elif mn == "call" and ops and ops[0].type == X86_OP_IMM:
                tgt = ops[0].imm
                if tgt in func_set:
                    creads = _trace_post_call_reads(insns, idx_by_addr, idx + 1)
                    if creads:
                        caller_reads_by_tgt[tgt].update(creads)
            elif mn == "jmp" and ops and ops[0].type == X86_OP_IMM:
                tgt = ops[0].imm
                if not (va <= tgt < end_va) and tgt in func_set:
                    tail_edges.append((va, tgt))
                    passthrough[va].add(tgt)
            elif mn == "ret":
                # Backward walk up to 12 insns in the tail block to see explicitly prepared return regs
                w_before_ret: set[str] = set()
                for k in range(idx - 1, max(-1, idx - 14), -1):
                    pi = insns[k]
                    pm = pi.mnemonic
                    if pm == "call" and pi.operands and pi.operands[0].type == X86_OP_IMM and pi.operands[0].imm in func_set \
                            and not w_before_ret & {"rax", "eax", "xmm0", "rdx"}:
                        passthrough[va].add(pi.operands[0].imm)  # `call f; ...; ret`: returns what f returns
                    if pm in ("call", "jmp", "ret") or pm in _COND_JCC:
                        break
                    if pm == "pop" and pi.operands and pi.operands[0].type == X86_OP_REG \
                            and pi.reg_name(pi.operands[0].reg) in prologue_pushed:
                        continue  # restores the value pushed at entry (stack alignment, callee-saved), not a result
                    _, wrs, _ = _regs_read_written(pi)
                    # Ignore cdq/cqo/mul/div side-writes if followed by idiv/imul? Keep simple: check reg dst
                    if pm not in ("div", "idiv", "cdq", "cqo"):
                        w_before_ret.update(wrs)
                ret_live.update(w_before_ret)

        callee_ret_writes[va] = ret_live
        if max_in > 4:
            in_stk_max[va] = max_in
        if max_out > 4:
            out_stk_max[va] = max_out
        if has_lock:
            lock_funcs.add(va)

    # Propagate tail-jump return consumers one pass (if caller is read as Ret128/xmm, tail callee may produce it)
    for caller, tail_tgt in tail_edges:
        if caller in caller_reads_by_tgt:
            caller_reads_by_tgt[tail_tgt].update(caller_reads_by_tgt[caller])

    def own_kind(va: int) -> str | None:
        """The kind from this function's own returns and its callers' reads; None when neither says anything."""
        creads = caller_reads_by_tgt.get(va, set())
        cwrites = callee_ret_writes.get(va, set())
        if "xmm1" in creads and "xmm0" in cwrites and "xmm1" in cwrites:
            return "xmm2"
        if ("xmm0" in creads and "rax" not in creads and ("xmm0" in cwrites or not cwrites)) or (
            "xmm0" in cwrites and "rax" not in cwrites and "rax" not in creads
        ):
            return "xmm"
        if "rdx" in creads and "rdx" in cwrites:
            return "i128"
        if cwrites & {"rax", "eax", "ax", "al"} or creads & {"rax", "eax"}:
            return "i64"
        return None

    # One kind per function: its own evidence, else the kind of the callees it returns through (tail jumps and
    # `call f; ret`), so a forwarding function and its target agree.
    kind: dict[int, str | None] = {va: own_kind(va) for va, _, _ in rows}
    for _ in range(8):
        changed = False
        for va, tgts in passthrough.items():
            if kind.get(va) is not None:
                continue
            got = {kind.get(t) for t in tgts} - {None}
            if len(got) == 1:
                kind[va] = got.pop()
                changed = True
        if not changed:
            break

    funcs_out: dict[str, dict[str, Any]] = {}
    counts = collections.Counter()
    for va, _, _ in rows:
        rk = kind.get(va) or "i64"

        in_s = in_stk_max.get(va, 0)
        out_s = out_stk_max.get(va, 0)
        lk = va in lock_funcs
        counts[rk] += 1
        if rk != "i64" or in_s > 4 or out_s > 4 or lk:
            entry: dict[str, Any] = {"r": rk}
            if in_s > 4:
                entry["in_s"] = in_s
            if out_s > 4:
                entry["out_s"] = out_s
            if lk:
                entry["lock"] = True
            funcs_out[f"0x{va:x}"] = entry

    print(
        f"[abi_index] Scanned {len(rows)} funcs in {time.time()-t0:.1f}s: "
        f"ret_kinds={dict(counts)}, >4in={len(in_stk_max)}, >4out={len(out_stk_max)}, lock={len(lock_funcs)}"
    )
    return {
        "total_scanned": len(rows),
        "ret_counts": dict(counts),
        "gt4_in": len(in_stk_max),
        "gt4_out": len(out_stk_max),
        "lock_funcs": len(lock_funcs),
        "sigs": funcs_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="default: target abi_signatures, else <work_dir>/abi_signatures.json")
    ap.add_argument("--max-funcs", type=int, default=0)
    args = ap.parse_args()
    data = analyze_binary(max_funcs=args.max_funcs)
    t = _T.get_target()
    out_p = Path(args.out) if args.out else (t.abi_signatures or (t.work_dir / "abi_signatures.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(data), encoding="utf-8")
    print(f"Wrote {out_p} ({len(data['sigs'])} non-default entries)")


if __name__ == "__main__":
    main()
