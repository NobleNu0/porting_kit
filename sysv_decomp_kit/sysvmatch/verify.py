"""Lift, compile, SMT-prove / differentially execute, mutate-test, and ledger-commit SysV target functions."""
from __future__ import annotations

import copy
import os
import re
import sys
import dataclasses
from dataclasses import dataclass
from typing import Any

from sysvmatch.elf_obj import (
    K_IMAGE_BASE,
    compile_sysv_obj,
    parse_and_relocate_elf_obj,
)
from sysvmatch.sandbox_client import K_VTBL_SLOT_START, MockCallSpec, SysvSandboxClient
from sysvmatch.seeding import (
    K_NODE0_OFF,
    K_NODE1_OFF,
    K_NODE2_OFF,
    K_NODE_BASES_OFF,
    _apply_seeds_to_mocks,
    build_sysv_mocks,
    extract_sysv_seeds,
    materialize_sysv_cases,
    repair_case_on_fault,
    spawn_clones_from_passing,
    spawn_kill_boost_cases,
    spawn_nearby_cases,
)
from sysvmatch import traces as _traces
from sysvmatch.lifter import LiftResult, lift_function
from sysvmatch.smt_prover import prove_smt_bin_equiv
from sysvmatch.target import get_target


def _elf_va_to_off(va: int) -> int | None:
    """Target RVA -> ELF file offset, from the target's PT_LOAD segments (None for .bss / unmapped)."""
    return get_target().va_to_off(va)


def rodata_reader(elf_bytes: bytes):
    """Original-rodata reader for the SMT prover (constant-pool loads from the target's rodata range)."""
    lay = get_target().layout
    assert lay is not None

    def orig_ro(addr: int, sz: int):
        rva = addr - K_IMAGE_BASE
        if lay.in_rodata(rva):
            fo = _elf_va_to_off(rva)
            if fo is not None and fo + sz <= len(elf_bytes):
                return elf_bytes[fo:fo + sz]
        return None
    return orig_ro


def _is_frame_or_dead_line(ln: str, allow_va: bool = False) -> bool:
    s = ln.strip()
    if not s or s.startswith(("extern ", "//", "#", "uint64_t rsp", "uint64_t rbx", "bool fl_")):
        return True
    toks = (
        "rsp", "(rbp", "rbp =", "rbp +", "_pv", "stk[", "= svm::Ymm{}", "a_stk",
        "fl_cf", "fl_zf", "fl_sf", "fl_of", "fl_pf", "fl_df",
    ) if allow_va else (
        "rsp", "(rbp", "rbp =", "rbp +", "_pv", "stk[", "svm::va(", "= svm::Ymm{}", "a_stk",
        "fl_cf", "fl_zf", "fl_sf", "fl_of", "fl_pf", "fl_df",
    )
    if any(tok in s for tok in toks):
        return True
    if "(void)" in s or "reinterpret_cast" in s:
        return True
    return False


def _is_cond_branch_line(ln: str) -> bool:
    return re.match(r"^\s*if \(.+\) goto L_[0-9a-fA-F]+;", ln) is not None


def _parse_svm_wr(ln: str) -> tuple[str, str, str, str, str] | None:
    """Split `svm::wr<T>(addr, val);` at the top-level comma, preserving nested calls/casts."""
    m = re.match(r"^(\s*)svm::wr<([^>]+)>\((.*)\);(\s*)$", ln)
    if not m:
        return None
    indent, ty, inner, trail = m.groups()
    depth = 0
    for pos, ch in enumerate(inner):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            return indent, ty, inner[:pos].strip(), inner[pos + 1 :].strip(), trail
    return None


def _compute_line_blocks(lines: list[str]) -> tuple[list[int], dict[str, int], int]:
    """Map each C++ line to its basic block ID (0 = entry, splitting after cond branches)."""
    line_bids: list[int] = []
    label_to_bid: dict[str, int] = {}
    cur_bid = 0
    for ln in lines:
        m = re.match(r"^\s*(L_[0-9a-fA-F]+):\s*;?\s*(//.*)?$", ln)
        if m:
            cur_bid += 1
            label_to_bid[m.group(1)] = cur_bid
            line_bids.append(cur_bid)
            continue
        line_bids.append(cur_bid)
        if _is_cond_branch_line(ln):
            cur_bid += 1
    return line_bids, label_to_bid, cur_bid + 1


def _instrument_cpp_for_cov(cpp_code: str, heap_base: int) -> tuple[str | None, int]:
    """Instrument lifted C++ to record executed basic block IDs (0..2047) into guest heap."""
    lines = cpp_code.splitlines()
    cov_va = heap_base + 0x00F80000
    flush_stmt = "; ".join(
        f"svm::wr<uint64_t>(0x{cov_va + w * 8:x}ULL, svm::rd<uint64_t>(0x{cov_va + w * 8:x}ULL) | __svm_cov[{w}])"
        for w in range(32)
    )
    init_words = ", ".join(["1ULL"] + ["0ULL"] * 31)

    inst_lines: list[str] = []
    decl_inserted = False
    cur_bid = 0
    for ln in lines:
        if not decl_inserted and "simulated return address slot at entry" in ln:
            inst_lines.append(ln)
            inst_lines.append(f"    uint64_t __svm_cov[32] = {{{init_words}}}; (void)__svm_cov;")
            decl_inserted = True
            continue
        m_lbl = re.match(r"^\s*(L_[0-9a-fA-F]+):\s*;?\s*(//.*)?$", ln)
        if m_lbl:
            cur_bid += 1
            inst_lines.append(ln)
            if cur_bid < 2048:
                inst_lines.append(f"    __svm_cov[{cur_bid >> 6}] |= (1ULL << {cur_bid & 63});")
            continue
        if decl_inserted and _is_cond_branch_line(ln):
            inst_lines.append(ln)
            cur_bid += 1
            if cur_bid < 2048:
                inst_lines.append(f"    __svm_cov[{cur_bid >> 6}] |= (1ULL << {cur_bid & 63});")
            continue
        if decl_inserted:
            m_ret = re.match(r"^(\s*)(return .+;)\s*$", ln)
            if m_ret:
                indent, ret_stmt = m_ret.groups()
                inst_lines.append(f"{indent}{{ {flush_stmt}; {ret_stmt} }}")
                continue
        inst_lines.append(ln)

    if not decl_inserted:
        return None, cov_va
    return "\n".join(inst_lines) + "\n", cov_va


def _extract_cov_blocks(res: dict[str, Any], cov_va: int) -> set[int]:
    """Decode executed block bitmap written into guest cov_va by _instrument_cpp_for_cov."""
    exec_blocks: set[int] = set()
    for w_va_s, w_hex in res.get("writes", []):
        w_va = int(w_va_s, 16)
        if w_va >= cov_va + 256:
            continue
        wb = bytes.fromhex(w_hex)
        if w_va + len(wb) <= cov_va:
            continue
        for bi in range(256):
            bva = cov_va + bi
            if w_va <= bva < w_va + len(wb):
                bval = wb[bva - w_va]
                if bval:
                    for bit in range(8):
                        if (bval >> bit) & 1:
                            exec_blocks.add(bi * 8 + bit)
    return exec_blocks


def _collect_executed_blocks(
    cpp_code: str,
    sym: str,
    sb: SysvSandboxClient,
    passing_cases: list[tuple[dict[str, Any], list[MockCallSpec]]],
    mock_map: dict[int, int],
    heap_base: int,
) -> set[int] | None:
    """Instrument lifted C++ to record executed basic block IDs (0..2047) over passing cases."""
    cov_cpp, cov_va = _instrument_cpp_for_cov(cpp_code, heap_base)
    if cov_cpp is None:
        return None
    cok, cobj, _ = compile_sysv_obj(cov_cpp)
    if not cok:
        return None
    crel = parse_and_relocate_elf_obj(cobj, mock_map=mock_map)
    if sym not in crel.symbols:
        return None
    sb.load_relocated_obj(crel)
    cva = crel.symbols[sym]

    exec_blocks: set[int] = {0}
    for p_case, p_mocks in passing_cases[:32]:
        res = sb.call_single(
            cva,
            regs=p_case["regs"],
            xmms=p_case["xmms"],
            stack_args=p_case["stack_args"],
            mem_writes=p_case["mem_writes"],
            mocks=p_mocks,
        )
        exec_blocks.update(_extract_cov_blocks(res, cov_va))
    return exec_blocks


def _reg_is_read_after(
    lines: list[str],
    start_idx: int,
    reg: str,
    ret_kind: str,
    mock_arg_masks: dict[int, tuple[int, int]] | None = None,
    overwritten_stores: set[int] | None = None,
) -> bool:
    """Check whether `reg` is read within the current block before overwrite, overwrite-by-call, or exit."""
    reg_pat = re.compile(rf"\b{re.escape(reg)}\b")
    asg_pat = re.compile(rf"^{re.escape(reg)}\s*=\s*(.+);")
    _arg_to_bit = {"rdi": 0, "rsi": 1, "rdx": 2, "rcx": 3, "r8": 4, "r9": 5}
    _caller_saved = frozenset({"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"})
    for j in range(start_idx + 1, min(len(lines), start_idx + 30)):
        if overwritten_stores and j in overwritten_stores:
            continue
        s = lines[j].strip()
        if not s or s.startswith(("//", "rsp += 8ULL", "rsp -= 8ULL")):
            continue
        if re.match(r"^L_[0-9a-fA-F]+:", s):
            return False
        if s.startswith("return "):
            return bool(reg_pat.search(s)) and (ret_kind != "void" or reg != "rax")
        if s.startswith("goto "):
            return False
        mc = re.search(r"__svm_va_([0-9a-fA-F]{8})\(", s)
        if mc:
            cva = int(mc.group(1), 16)
            imask = mock_arg_masks.get(cva, (0x3F, 0xFF))[0] if mock_arg_masks else 0x3F
            if reg in _arg_to_bit and (imask & (1 << _arg_to_bit[reg])) != 0:
                return True
            if reg in _caller_saved:
                return False
            continue
        if "reinterpret_cast<" in s and ("(*)" in s or "SVM_SYSV_ABI *)" in s):
            rhs = s.split("=", 1)[1] if "=" in s else s
            call_head = rhs.split("uintptr_t>(", 1)[-1].split(")(", 1)[0]
            if reg in _arg_to_bit or reg_pat.search(call_head):
                return True
            if reg in _caller_saved:
                return False
        m_asg = asg_pat.match(s)
        if m_asg:
            return bool(reg_pat.search(m_asg.group(1)))
        if s.startswith("fl_") and not reg_pat.search(s):
            continue
        if reg_pat.search(s):
            return True
    return False


def _ymm_is_read_after(
    lines: list[str],
    start_idx: int,
    yi: int,
    ret_kind: str,
    mock_arg_masks: dict[int, tuple[int, int]] | None = None,
    overwritten_stores: set[int] | None = None,
) -> bool:
    """Check whether `ymm[yi]` is read before overwrite, call clobber, or return."""
    ypat = re.compile(rf"\bymm\[{yi}\b\]")
    yasg = re.compile(rf"^ymm\[{yi}\]\.[a-z0-9_]+\s*=\s*(.+);")
    for j in range(start_idx + 1, min(len(lines), start_idx + 30)):
        if overwritten_stores and j in overwritten_stores:
            continue
        s = lines[j].strip()
        if not s or s.startswith(("//", "rsp += 8ULL", "rsp -= 8ULL")):
            continue
        if re.match(r"^L_[0-9a-fA-F]+:", s) or s.startswith("goto "):
            return False
        if s.startswith("return "):
            if (ret_kind == "xmm" and yi == 0) or (ret_kind == "xmm2" and yi in (0, 1)):
                return True
            return bool(ypat.search(s))
        mc = re.search(r"__svm_va_([0-9a-fA-F]{8})\(", s)
        if mc:
            cva = int(mc.group(1), 16)
            xmask = mock_arg_masks.get(cva, (0x3F, 0xFF))[1] if mock_arg_masks else 0xFF
            return yi < 8 and (xmask & (1 << yi)) != 0
        if "reinterpret_cast<" in s and ("(*)" in s or "SVM_SYSV_ABI *)" in s):
            return yi < 8
        m_asg = yasg.match(s)
        if m_asg:
            rhs = m_asg.group(1)
            if ypat.search(rhs):
                return True
            if f"ymm[{yi}].lo =" in s and f"ymm[{yi}].hi =" not in s:
                return False
            return False
        if ypat.search(s):
            return True
    return False


def _wrap_simd_expr(ln: str, fn_name: str, add_fn: str, one_lit: str) -> str | None:
    """Wrap balanced `fn_name(...)` call inside `add_fn(orig, one_lit)` so zero RHS never produces no-op."""
    pos = ln.find(fn_name + "(")
    if pos < 0:
        return None
    start = pos + len(fn_name)
    depth = 0
    end = -1
    for k in range(start, len(ln)):
        ch = ln[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = k + 1
                break
    if end < 0:
        return None
    orig_call = ln[pos:end]
    return ln[:pos] + f"{add_fn}({orig_call}, {one_lit})" + ln[end:]


def _generate_mutants(
    cpp_code: str,
    max_mutants: int = 8,
    ret_kind: str = "i64",
    executed_callees: set[int] | None = None,
    has_dirty_writes: bool = True,
    executed_blocks: set[int] | None = None,
    mock_arg_masks: dict[int, tuple[int, int]] | None = None,
) -> list[tuple[str, str]]:
    """Generate semantic non-equivalent mutants while skipping frame setup & pure-cmp flag blocks."""
    mutants: list[tuple[str, str]] = []
    lines = cpp_code.splitlines()
    line_bids, label_to_bid, _num_blocks = _compute_line_blocks(lines)

    # Identify block 0 + any direct unconditional goto target from block 0 as Pass 1 entry blocks
    entry_blocks: set[int] = {0}
    for idx, bid in enumerate(line_bids):
        if bid != 0:
            break
        m_g = re.match(r"^\s*goto (L_[0-9a-fA-F]+);", lines[idx])
        if m_g and m_g.group(1) in label_to_bid:
            entry_blocks.add(label_to_bid[m_g.group(1)])

    if executed_blocks is not None:
        ordered_indices = [idx for idx in range(len(lines)) if line_bids[idx] in executed_blocks]
    else:
        ordered_indices = (
            [idx for idx in range(len(lines)) if line_bids[idx] in entry_blocks]
            + [idx for idx in range(len(lines)) if line_bids[idx] not in entry_blocks]
        )

    # Precompute which lines lie inside a `{ ... }` block touching rsp/rbp OR a flag-only cmp/test block
    block_skip: set[int] = set()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("{") and "fl_" in s or (s.startswith("{") and ("_a = " in s or "_r = " in s)):
            j = i
            while j < len(lines) and not lines[j].rstrip().endswith("}"):
                j += 1
            block_txt = "\n".join(lines[i : j + 1])
            touches_frame = any(t in block_txt for t in ("rsp", "rbp", "_pv", "stk["))
            writes_value = ("svm::wr<" in block_txt) or any(
                re.search(r"\b(rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=", ln)
                for ln in lines[i : j + 1]
            )
            if touches_frame or not writes_value:
                for k in range(i, min(len(lines), j + 1)):
                    block_skip.add(k)
            i = j + 1
            continue
        i += 1

    # 1. Unified return-value flip across executed/all non-tail-call `return ...;` (fallback to tail calls)
    ret_mut: tuple[str, str] | None = None
    if ret_kind != "void":
        ret_lines = list(lines)
        ret_changed = 0
        for idx, ln in enumerate(lines):
            if executed_blocks is not None and line_bids[idx] not in executed_blocks:
                continue
            m = re.match(r"^(\s*)return (.+);(\s*)$", ln)
            if m and "L_" not in ln and "__svm_va_" not in ln and "reinterpret_cast" not in ln:
                indent, expr, trail = m.groups()
                s = expr.strip()
                if s == "0ULL":
                    mut = f"{indent}return 1ULL;{trail}"
                elif s.startswith("svm::Ret128{"):
                    m_r128 = re.match(r"svm::Ret128\{([^,]+),\s*(.+)\}", s)
                    if m_r128:
                        mut = f"{indent}return svm::Ret128{{({m_r128.group(1)}) ^ 1ULL, {m_r128.group(2)}}};{trail}"
                    else:
                        continue
                elif s.startswith("svm::RetXmm2{"):
                    m_rx2 = re.match(r"svm::RetXmm2\{([^,]+),\s*(.+)\}", s)
                    if m_rx2:
                        mut = f"{indent}return svm::RetXmm2{{({m_rx2.group(1)}) + 1.0, {m_rx2.group(2)}}};{trail}"
                    else:
                        continue
                elif ".ps()" in s or s.startswith("a_xmm"):
                    mut = f"{indent}return _mm_add_ps({s}, _mm_set1_ps(1.0f));{trail}"
                else:
                    mut = f"{indent}return ({expr}) ^ 1ULL;{trail}"
                ret_lines[idx] = mut
                ret_changed += 1
        if ret_changed == 0 and ret_kind not in ("xmm", "xmm2", "i128"):
            for idx, ln in enumerate(lines):
                if executed_blocks is not None and line_bids[idx] not in executed_blocks:
                    continue
                m = re.match(r"^(\s*)return (__svm_va_([0-9a-fA-F]{8})\(.+\));(\s*)$", ln)
                if m:
                    indent, call_e, callee_hex, trail = m.groups()
                    if executed_callees is not None and int(callee_hex, 16) not in executed_callees:
                        continue
                    ret_lines[idx] = f"{indent}return ({call_e}) ^ 1ULL;{trail}"
                    ret_changed += 1
        if ret_changed > 0:
            ret_mut = ("ret_flip", "\n".join(ret_lines) + "\n")

    # 2. Perturb call arguments on executed direct or indirect calls (up to 4 call sites)
    call_arg_muts: list[tuple[str, str]] = []
    for idx in ordered_indices:
        ln = lines[idx]
        if "extern " in ln:
            continue
        m_dir = re.search(r"__svm_va_([0-9a-fA-F]{8})\(rdi, rsi, rdx, rcx, r8, r9,", ln)
        m_ind = None if m_dir else re.search(r"reinterpret_cast<[^>]+>\([^;]+\)\(rdi, rsi, rdx, rcx, r8, r9,", ln)
        if m_dir:
            callee_va = int(m_dir.group(1), 16)
            if executed_callees is not None and callee_va not in executed_callees:
                continue
            if mock_arg_masks is not None and callee_va in mock_arg_masks:
                imask, xmask = mock_arg_masks[callee_va]
                if imask == 0 and xmask == 0:
                    continue
        elif m_ind:
            if executed_callees is not None and len(executed_callees) == 0:
                continue
        if m_dir or m_ind:
            nl = ln.replace(
                "(rdi, rsi, rdx, rcx, r8, r9,",
                "((rdi ^ 1ULL), (rsi ^ 1ULL), (rdx ^ 1ULL), (rcx ^ 1ULL), (r8 ^ 1ULL), (r9 ^ 1ULL),",
                1,
            )
            nl = nl.replace(
                "ymm[0].lo.ps(), ymm[1].lo.ps(),",
                "_mm_add_ps(ymm[0].lo.ps(), _mm_set1_ps(1.0f)), _mm_add_ps(ymm[1].lo.ps(), _mm_set1_ps(1.0f)),",
                1,
            )
            m_lines = list(lines)
            m_lines[idx] = nl
            call_arg_muts.append((f"call_arg_perturb_{len(call_arg_muts)}", "\n".join(m_lines) + "\n"))
            if len(call_arg_muts) >= 4:
                break

    # 3. Flip conditional branches (prefer two-sided covered branches when coverage is available)
    two_sided_branches: list[tuple[str, str]] = []
    other_branches: list[tuple[str, str]] = []
    for idx in ordered_indices:
        ln = lines[idx]
        m = re.match(r"^(\s*)if \((.+)\) (goto (L_[0-9a-fA-F]+);.*)$", ln)
        if m:
            indent, cond, tail, tgt_lbl = m.groups()
            m_lines = list(lines)
            m_lines[idx] = f"{indent}if (!({cond})) {tail}"
            item = (f"branch_flip_{len(two_sided_branches) + len(other_branches)}", "\n".join(m_lines) + "\n")
            if executed_blocks is not None and tgt_lbl in label_to_bid:
                t_bid = label_to_bid[tgt_lbl]
                f_bid = line_bids[idx] + 1
                if t_bid in executed_blocks and f_bid in executed_blocks:
                    two_sided_branches.append(item)
                else:
                    other_branches.append(item)
            else:
                other_branches.append(item)
    branch_muts: list[tuple[str, str]] = (two_sided_branches[:2] if two_sided_branches else other_branches[:1])
    for bi in range(len(branch_muts)):
        branch_muts[bi] = (f"branch_flip_{bi}", branch_muts[bi][1])

    # Precompute zeroed YMM registers at each line (conservative: clear at labels)
    zero_ymms_at_line: list[set[int]] = []
    cur_zero_ymms: set[int] = set()
    for ln in lines:
        if re.match(r"^\s*L_[0-9a-fA-F]+:", ln):
            cur_zero_ymms.clear()
        zero_ymms_at_line.append(set(cur_zero_ymms))
        m_zset = re.match(
            r"^\s*ymm\[(\d+)\]\.lo\s*=\s*svm::Xmm\{\}\s*;\s*(?:ymm\[\1\]\.hi\s*=\s*svm::Xmm\{\}\s*;\s*)?$",
            ln,
        )
        if m_zset:
            cur_zero_ymms.add(int(m_zset.group(1)))
        else:
            for m_yw in re.finditer(r"\bymm\[(\d+)\](?:\.[a-z0-9_]+)?\s*=(?!=)", ln):
                cur_zero_ymms.discard(int(m_yw.group(1)))

    # Track per-line stack-derived registers across blocks (2 passes handle backward jumps)
    stack_regs_at_line: list[set[str]] = [set() for _ in lines]
    cur_stack_regs: set[str] = {"rbp", "rsp"}
    for _pass in range(2):
        for li, ln in enumerate(lines):
            stack_regs_at_line[li] |= cur_stack_regs
            m_asg = re.match(r"^\s*(rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=\s*(.+);", ln)
            if m_asg:
                lhs, rhs = m_asg.group(1), m_asg.group(2)
                if "svm::rd<" not in rhs and "__svm_va_" not in rhs and any(re.search(rf"\b{sr}\b", rhs) for sr in cur_stack_regs):
                    cur_stack_regs.add(lhs)
                else:
                    cur_stack_regs.discard(lhs)

    def _is_stack_addr_line(lidx: int, addr_e: str) -> bool:
        sregs = stack_regs_at_line[lidx]
        return any(re.search(rf"\b{sr}\b", addr_e) for sr in sregs)

    # Precompute intra-block overwritten stores + dead local stack stores before exit
    overwritten_stores: set[int] = set()
    seen_store_addrs: set[str] = set()
    for idx in reversed(range(len(lines))):
        ln = lines[idx]
        if "goto " in ln or ln.strip().startswith(("return ", "L_")):
            seen_store_addrs.clear()
            continue
        parsed = _parse_svm_wr(ln)
        if parsed is not None:
            key = f"{parsed[1]}:{parsed[2]}"
            if key in seen_store_addrs:
                overwritten_stores.add(idx)
            else:
                seen_store_addrs.add(key)

    dead_stack_stores: set[int] = set()
    for idx, ln in enumerate(lines):
        parsed = _parse_svm_wr(ln)
        if parsed is None:
            continue
        addr_e = parsed[2]
        if not _is_stack_addr_line(idx, addr_e):
            continue
        rest = "\n".join(lines[idx + 1 :])
        if addr_e in rest:
            continue
        m_disp = re.search(r"(-?\d+LL)\b", addr_e)
        if m_disp and m_disp.group(1) in rest:
            continue
        if not m_disp and ("(rbp)" in addr_e or "(rsp)" in addr_e) and ("svm::rd<" in rest):
            continue
        dead_stack_stores.add(idx)
    dead_stores = overwritten_stores | dead_stack_stores

    # 4. Non-stack global/heap stores (only when passing runs performed dirty writes)
    store_val_muts: list[tuple[str, str]] = []
    drop_store_muts: list[tuple[str, str]] = []
    if has_dirty_writes:
        xor_masks = {
            "uint64_t": "0x0001000000000001ULL",
            "uint32_t": "0x00010001u",
            "uint16_t": "0x0101u",
            "uint8_t": "1u",
        }

        val_cands: list[tuple[bool, int, str, str, str, str, str]] = []
        used_addrs: set[str] = set()
        for idx in reversed(ordered_indices):
            ln = lines[idx]
            parsed = _parse_svm_wr(ln)
            if parsed is not None and not _is_frame_or_dead_line(ln, allow_va=True):
                indent, ty, addr_e, val_e, trail = parsed
                if idx in overwritten_stores or _is_stack_addr_line(idx, addr_e):
                    continue
                if ty not in ("float", "double", "uint8_t", "uint16_t", "uint32_t", "uint64_t"):
                    continue
                is_zero_val = re.fullmatch(r"(?:\s*static_cast<[^>]+>\()*\s*0ULL\s*\)*", val_e) is not None
                val_cands.append((is_zero_val, idx, indent, ty, addr_e, val_e, trail))
        val_cands.sort(key=lambda t: t[0])
        val_indices: set[int] = set()
        for _, v_idx, indent, ty, addr_e, val_e, trail in val_cands:
            if addr_e in used_addrs and len(val_cands) > len(used_addrs):
                continue
            used_addrs.add(addr_e)
            val_indices.add(v_idx)
            if ty in ("float", "double"):
                nval = f"({val_e}) + 1.0"
            else:
                nval = f"static_cast<{ty}>(({val_e}) ^ {xor_masks[ty]})"
            m_lines = list(lines)
            m_lines[v_idx] = f"{indent}svm::wr<{ty}>({addr_e}, {nval});{trail}"
            tag = "store_val_perturb" if not store_val_muts else f"store_val_perturb_{len(store_val_muts)}"
            store_val_muts.append((tag, "\n".join(m_lines) + "\n"))
            if len(store_val_muts) >= 3:
                break

        drop_indices = [idx for idx in reversed(ordered_indices) if idx not in val_indices] + sorted(val_indices, reverse=True)
        scalar_drop: list[int] = []
        vec_drop: list[int] = []
        const_drop: list[int] = []
        for idx in drop_indices:
            ln = lines[idx]
            if idx in overwritten_stores or "svm::wr<" not in ln or _is_frame_or_dead_line(ln, allow_va=True):
                continue
            parsed = _parse_svm_wr(ln)
            if parsed is not None and _is_stack_addr_line(idx, parsed[2]):
                continue
            if (
                "static_cast<uint8_t>(0ULL)" in ln
                or "static_cast<uint16_t>(0ULL)" in ln
                or "static_cast<uint32_t>(0ULL)" in ln
                or "static_cast<uint64_t>(0ULL)" in ln
            ):
                continue
            m_vec = re.search(r"svm::wr<svm::(?:Xmm|Ymm)>\(.+?,\s*ymm\[(\d+)\](?:\.lo)?\s*\)", ln)
            if m_vec:
                if int(m_vec.group(1)) in zero_ymms_at_line[idx]:
                    continue
                vec_drop.append(idx)
            elif re.search(r"static_cast<uint(?:8|16|32|64)_t>\(\d+ULL\)\);\s*$", ln):
                const_drop.append(idx)
            else:
                scalar_drop.append(idx)
        for idx in (scalar_drop + vec_drop + const_drop)[:2]:
            m_lines = list(lines)
            m_lines[idx] = "    // mutant: dropped store"
            tag = "drop_store" if not drop_store_muts else f"drop_store_{len(drop_store_muts)}"
            drop_store_muts.append((tag, "\n".join(m_lines) + "\n"))

    def _is_dead_insertps_gpr(start_i: int, gpr: str) -> bool:
        live_g = gpr
        for fw in range(start_i + 1, min(len(lines), start_i + 20)):
            fln = lines[fw].strip()
            m_pack = re.match(rf"^ymm\[(\d+)\]\.lo\.lo\s*=.*\b{re.escape(live_g)}\b", fln)
            if m_pack:
                yi = m_pack.group(1)
                for fw2 in range(fw + 1, min(len(lines), fw + 4)):
                    if "_mm_insert_ps(" in lines[fw2] and f"ymm[{yi}].lo.ps(), 48" in lines[fw2]:
                        return True
            if re.match(rf"^return |^goto |^L_|__svm_va_", fln):
                break
        return False

    def _find_block_dest_gpr(start_i: int) -> tuple[int, str] | None:
        m_r = re.match(r"^(?:.*\b(uint(?:8|16|32|64)_t)\s+_r\s*=|\s*\{\s*uint(?:8|16|32|64)_t\s+_a\s*=)", lines[start_i])
        if not m_r:
            return None
        if "}" in lines[start_i]:
            m_dg0 = re.match(r"^\s*(rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=.*_r", lines[start_i])
            return (start_i, m_dg0.group(1)) if m_dg0 else (-1, "")
        for fw in range(start_i + 1, min(len(lines), start_i + 10)):
            fln = lines[fw].strip()
            if re.match(r"^rsp\s*=.*_r", fln):
                return -1, ""
            m_dg = re.match(r"^(rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=.*_r", fln)
            if m_dg:
                return fw, m_dg.group(1)
            if fln.endswith("}"):
                return -1, ""
        return -1, ""

    def _is_dead_write_line(start_i: int, ln_s: str) -> bool:
        m_lhs = re.match(r"^\s*(rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=", ln_s)
        if m_lhs and (
            not _reg_is_read_after(lines, start_i, m_lhs.group(1), ret_kind, mock_arg_masks, dead_stores)
            or _is_dead_insertps_gpr(start_i, m_lhs.group(1))
        ):
            return True
        dest_g = _find_block_dest_gpr(start_i)
        if dest_g is not None:
            fw, dg = dest_g
            if fw < 0 or not _reg_is_read_after(lines, fw, dg, ret_kind, mock_arg_masks, dead_stores) or _is_dead_insertps_gpr(fw, dg):
                return True
        return False

    # 5. Perturb live arithmetic `+`/`-` outputs via ^ 1 (avoids +0 == -0 equivalent mutants)
    arith_muts: list[tuple[str, str]] = []
    for idx in ordered_indices:
        ln = lines[idx]
        if idx in block_skip or _is_frame_or_dead_line(ln) or "unsigned _s =" in ln:
            continue
        if "svm::wr<" in ln or "svm::rd<" in ln:
            continue
        if (" + " in ln or " - " in ln) and "__svm_va_" not in ln and "ymm[" not in ln:
            if _is_dead_write_line(idx, ln):
                continue
            m_op = re.search(r"static_cast<(uint(?:8|16|32|64)_t)>\((_a\s+[+-]\s+_b)\)", ln)
            if m_op:
                ty = m_op.group(1)
                xor_mask = {"uint8_t": "0x81u", "uint16_t": "0x8001u", "uint32_t": "0x80000001u"}.get(ty, "0x8000000000000001ULL")
                nl = ln[: m_op.start()] + f"static_cast<{ty}>(({m_op.group(0)}) ^ {xor_mask})" + ln[m_op.end() :]
            else:
                m_g = re.match(r"^(\s*(?:rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=\s*)(.+);\s*$", ln)
                if not m_g:
                    continue
                nl = f"{m_g.group(1)}(({m_g.group(2)}) ^ 0x8000000000000001ULL);"
            m_lines = list(lines)
            m_lines[idx] = nl
            tag = "arith_flip" if not arith_muts else f"arith_flip_{len(arith_muts)}"
            arith_muts.append((tag, "\n".join(m_lines) + "\n"))
            if len(arith_muts) >= 1:
                break

    # 5b. SIMD / FP intrinsic perturbations (wrap live outputs with +1.0 so b==0 is still killed)
    simd_muts: list[tuple[str, str]] = []
    simd_wraps = (
        ("_mm_add_ps", "_mm_add_ps", "_mm_set1_ps(1.0f)"),
        ("_mm_sub_ps", "_mm_add_ps", "_mm_set1_ps(1.0f)"),
        ("_mm_mul_ps", "_mm_add_ps", "_mm_set1_ps(1.0f)"),
        ("_mm_min_ps", "_mm_add_ps", "_mm_set1_ps(1.0f)"),
        ("_mm_max_ps", "_mm_add_ps", "_mm_set1_ps(1.0f)"),
        ("_mm_add_ss", "_mm_add_ss", "_mm_set_ss(1.0f)"),
        ("_mm_sub_ss", "_mm_add_ss", "_mm_set_ss(1.0f)"),
        ("_mm_mul_ss", "_mm_add_ss", "_mm_set_ss(1.0f)"),
        ("_mm_min_ss", "_mm_add_ss", "_mm_set_ss(1.0f)"),
        ("_mm_max_ss", "_mm_add_ss", "_mm_set_ss(1.0f)"),
        ("_mm_add_pd", "_mm_add_pd", "_mm_set1_pd(1.0)"),
        ("_mm_sub_pd", "_mm_add_pd", "_mm_set1_pd(1.0)"),
        ("_mm_mul_pd", "_mm_add_pd", "_mm_set1_pd(1.0)"),
        ("_mm_min_pd", "_mm_add_pd", "_mm_set1_pd(1.0)"),
        ("_mm_max_pd", "_mm_add_pd", "_mm_set1_pd(1.0)"),
        ("_mm_add_sd", "_mm_add_sd", "_mm_set_sd(1.0)"),
        ("_mm_sub_sd", "_mm_add_sd", "_mm_set_sd(1.0)"),
        ("_mm_mul_sd", "_mm_add_sd", "_mm_set_sd(1.0)"),
        ("_mm_min_sd", "_mm_add_sd", "_mm_set_sd(1.0)"),
        ("_mm_max_sd", "_mm_add_sd", "_mm_set_sd(1.0)"),
    )
    other_non_simd = len(call_arg_muts) + len(store_val_muts) + len(drop_store_muts) + len(branch_muts)
    max_simd = 1 if other_non_simd >= 4 else (4 if (not call_arg_muts and not store_val_muts) else 2)
    last_simd_idx: int | None = None
    for idx in reversed(ordered_indices):
        ln = lines[idx]
        if idx in block_skip or _is_frame_or_dead_line(ln):
            continue
        if max_simd >= 2 and last_simd_idx is not None and abs(idx - last_simd_idx) <= 2:
            continue
        m_yl = re.match(r"^\s*ymm\[(\d+)\]\.", ln)
        if m_yl and not _ymm_is_read_after(lines, idx, int(m_yl.group(1)), ret_kind, mock_arg_masks, dead_stores):
            continue
        for pat, add_fn, one_lit in simd_wraps:
            if (pat + "(") in ln:
                nl = _wrap_simd_expr(ln, pat, add_fn, one_lit)
                if nl is not None:
                    m_lines = list(lines)
                    m_lines[idx] = nl
                    simd_muts.append((f"simd_{len(simd_muts)}", "\n".join(m_lines) + "\n"))
                    last_simd_idx = idx
                    break
        if len(simd_muts) >= max_simd:
            break

    # 6. Bitwise/shift op flip outside frame/flag blocks (skip dead GPR writes)
    bitop_mut: tuple[str, str] | None = None
    for idx in ordered_indices:
        ln = lines[idx]
        if idx in block_skip or _is_frame_or_dead_line(ln) or "unsigned _s =" in ln:
            continue
        if _is_dead_write_line(idx, ln):
            continue
        if " & " in ln and "~0x" not in ln and "0xFF" not in ln:
            m_lines = list(lines)
            m_lines[idx] = ln.replace(" & ", " | ", 1)
            bitop_mut = ("bitop_flip", "\n".join(m_lines) + "\n")
            break
        if " << " in ln:
            m_lines = list(lines)
            m_lines[idx] = ln.replace(" << ", " >> ", 1)
            bitop_mut = ("bitop_flip", "\n".join(m_lines) + "\n")
            break

    # 7. Perturb a non-zero numeric literal constant in a live assignment/comparison
    const_mut: tuple[str, str] | None = None
    _cva_wrs: list[tuple[int, int]] = []
    for _li, _ln in enumerate(lines):
        _m_cw = re.search(r"svm::wr<[^>]+>\(\s*svm::va\(0x([0-9a-fA-F]+)ULL\)", _ln)
        if _m_cw:
            _cva_wrs.append((_li, int(_m_cw.group(1), 16)))

    def _is_overwritten_const_va_load(start_i: int, ln_s: str) -> bool:
        _mg = re.match(r"^\s*(rax|rbx|rcx|rdx|rsi|rdi|r8|r9|r10|r11|r12|r13|r14|r15)\s*=", ln_s)
        if not _mg or start_i + 1 >= len(lines):
            return False
        _g = _mg.group(1)
        _mnx = re.search(rf"svm::wr<[^>]+>\(\s*svm::va\(0x([0-9a-fA-F]+)ULL\)\s*,\s*static_cast<[^>]+>\(\s*{re.escape(_g)}\s*\)\s*\)", lines[start_i + 1])
        if not _mnx:
            _mnx = re.search(rf"svm::wr<[^>]+>\(\s*svm::va\(0x([0-9a-fA-F]+)ULL\)\s*,\s*{re.escape(_g)}\s*\)", lines[start_i + 1])
        if not _mnx:
            return False
        _a1 = int(_mnx.group(1), 16)
        return any(_li > start_i + 1 and 0 <= _a2 - _a1 < 8 for _li, _a2 in _cva_wrs)

    for idx in ordered_indices:
        ln = lines[idx]
        if idx in block_skip or _is_frame_or_dead_line(ln) or ln.strip().startswith(("return ", "goto ", "L_")):
            continue
        if _is_dead_write_line(idx, ln) or _is_overwritten_const_va_load(idx, ln) or " & " in ln:
            continue
        m = re.search(r"static_cast<uint(?:32|64)_t>\((\d+)ULL\)", ln)
        if m and m.group(1) != "0":
            v = int(m.group(1))
            nv = (v ^ (v & -v)) if (v & (v - 1)) != 0 else (v ^ 2)
            nl = ln[: m.start(1)] + str(nv) + ln[m.end(1) :]
            m_lines = list(lines)
            m_lines[idx] = nl
            const_mut = ("const_perturb", "\n".join(m_lines) + "\n")
            break

    # 8. Fallback: perturb return value of an executed __svm_va_ call whose rax is actually read later
    call_ret_mut: tuple[str, str] | None = None
    for idx in ordered_indices:
        ln = lines[idx]
        if "extern " in ln:
            continue
        m = re.search(r"rax = (__svm_va_([0-9a-fA-F]{8})\([^;]+?\));", ln)
        if m:
            callee_va = int(m.group(2), 16)
            if executed_callees is not None and callee_va not in executed_callees:
                continue
            if not _reg_is_read_after(lines, idx, "rax", ret_kind, mock_arg_masks, dead_stores):
                continue
            nl = ln[: m.start(1)] + f"(({m.group(1)}) ? 0ULL : 1ULL)" + ln[m.end(1) :]
            m_lines = list(lines)
            m_lines[idx] = nl
            call_ret_mut = ("call_ret_perturb", "\n".join(m_lines) + "\n")
            break

    # Diversify slot order across up to 8 high-signal mutations (skip unexercised 1-sided branch if >=3 strong muts exist)
    high_signal_cnt = (
        (1 if ret_mut else 0)
        + len(call_arg_muts)
        + len(store_val_muts)
        + len(drop_store_muts)
        + len(simd_muts)
        + len(arith_muts)
    )
    branch_sel = (
        branch_muts
        if two_sided_branches
        else (branch_muts if high_signal_cnt < 3 else [])
    )
    for item in (ret_mut, call_arg_muts[:2], store_val_muts[:2], branch_sel[:1],
                 call_arg_muts[2:4], store_val_muts[2:3], drop_store_muts[:2], simd_muts[:4],
                 branch_sel[1:], arith_muts[:3], bitop_mut, const_mut, call_ret_mut):
        if isinstance(item, list):
            mutants.extend(item)
        elif item is not None:
            mutants.append(item)
    return mutants[:max_mutants]


def _apply_mock_mode(
    mocks: list[MockCallSpec],
    mmode: str,
    seeds: Any,
    node0: int,
    node1: int,
    node2: int,
) -> list[MockCallSpec]:
    import struct as _st
    cur_mocks = copy.deepcopy(mocks)
    call_flips = getattr(seeds, "call_flips", {})
    node3 = node0 + (K_NODE_BASES_OFF[3] - K_NODE_BASES_OFF[0])
    pos_x0 = _st.pack("<4f", 1.25, -0.5, 0.75, 2.5)
    pos_x1 = _st.pack("<4f", -1.5, 0.25, 2.0, 1.0)
    alt_x0 = _st.pack("<4f", -1.25, 0.75, -0.5, 1.5)
    alt_x1 = _st.pack("<4f", 0.5, -1.75, 1.25, -0.5)
    xmm_ret_callees = getattr(seeds, "xmm_ret_callees", ())
    xmm2_ret_callees = getattr(seeds, "xmm2_ret_callees", ())
    zero_xmm = b"\x00" * 16
    for m in cur_mocks:
        tgt_rva = m.target_va - K_IMAGE_BASE
        is_xmm2 = m.slot < K_VTBL_SLOT_START and tgt_rva in xmm2_ret_callees
        is_xmm1 = is_xmm2 or (m.slot < K_VTBL_SLOT_START and tgt_rva in xmm_ret_callees)
        if mmode == "zero":
            m.ret_xmm0 = zero_xmm
            m.ret_xmm1 = zero_xmm
        elif mmode in ("flip", "alt01"):
            m.ret_xmm0 = alt_x0 if is_xmm1 else zero_xmm
            m.ret_xmm1 = alt_x1 if is_xmm2 else zero_xmm
        else:
            m.ret_xmm0 = pos_x0 if is_xmm1 else zero_xmm
            m.ret_xmm1 = pos_x1 if is_xmm2 else zero_xmm
        if tgt_rva in seeds.call_ptr_rets or tgt_rva in seeds.dynamic_mocks:
            continue
        if m.slot >= K_VTBL_SLOT_START:
            if mmode == "ptr":
                m.ret_rax_seq = [node0, node1, node2, node3]
                m.ret_rax = node0
            continue
        if mmode == "zero":
            m.ret_rax_seq = [0, 0, 0, 0]
            m.ret_rax = 0
        elif mmode == "ptr":
            m.ret_rax_seq = [node0, node1, node2, node3]
            m.ret_rax = node0
        elif mmode == "all1":
            m.ret_rax_seq = [1, 1, 1, 1]
            m.ret_rax = 1
        elif mmode == "alt01":
            m.ret_rax_seq = [0, 1, 1, 0]
            m.ret_rax = 0
        elif mmode in ("one", "flip"):
            if tgt_rva in call_flips and call_flips[tgt_rva][1]:
                seq = [int(v) & 0xFFFFFFFFFFFFFFFF for v in call_flips[tgt_rva][1]]
                if mmode == "flip":
                    seq = list(reversed(seq))
                m.ret_rax_seq = seq
                m.ret_rax = seq[0]
            else:
                nz = [v for v in m.ret_rax_seq if v != 0]
                first = nz[0] if nz else 1
                m.ret_rax_seq = [first, 0, first, 0]
                m.ret_rax = first
    return cur_mocks


def _run_case_with_repair(
    case: dict[str, Any],
    va: int,
    orig_va: int,
    cand_va: int,
    lr: LiftResult,
    sb: SysvSandboxClient,
    mocks: list[MockCallSpec],
    seeds: Any,
    heap_base: int,
    tls_fs: int,
    elf_bytes: bytes,
    vtable_writes: list[tuple[int, bytes]],
    node0: int,
    node1: int,
    node2: int,
    max_repairs: int = 6,
    func_size: int = 0,
) -> tuple[str, dict[str, Any], list[MockCallSpec], dict[str, Any], int]:
    _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, _elf_va_to_off)
    cur_case = copy.deepcopy(case)
    cur_mocks = _apply_mock_mode(mocks, cur_case.get("mock_mode", "one"), seeds, node0, node1, node2)
    attempts = 0
    last_res: dict[str, Any] = {}
    last_rip_addr: tuple[str, str] | None = None
    last_full_sig: tuple[tuple[str, str], tuple[str, ...]] | None = None
    same_rip_addr_cnt = 0
    progress_bonus = 0
    while attempts < max_repairs + progress_bonus:
        attempts += 1
        res = sb.diff_pair(
            orig_va, cand_va, ret_kind=lr.ret_kind,
            regs=cur_case["regs"], xmms=cur_case["xmms"],
            stack_args=cur_case["stack_args"], mem_writes=cur_case["mem_writes"],
            mocks=cur_mocks, orig_local_hi_delta=lr.orig_local_hi_delta,
            orig_frame_size=lr.orig_frame_size,
        )
        last_res = res
        if res.get("match"):
            _apply_seeds_to_mocks(mocks, seeds, heap_base, elf_bytes, _elf_va_to_off)
            return "ok", cur_case, cur_mocks, res, attempts
        orig_cap = res.get("orig", {})
        if orig_cap.get("status") == "ok":
            return "diff_fail", cur_case, cur_mocks, res, attempts
        rip_addr = (str(orig_cap.get("fault_rip", "0x0")), str(orig_cap.get("fault_addr", "0x0")))
        full_sig = (rip_addr, tuple(str(x) for x in orig_cap.get("fault_regs", [])))
        if rip_addr[0] != "0x0":
            if full_sig == last_full_sig:
                break
            if rip_addr == last_rip_addr:
                same_rip_addr_cnt += 1
                if same_rip_addr_cnt >= 2:
                    break
            else:
                same_rip_addr_cnt = 0
                if last_rip_addr is not None and progress_bonus < 4:
                    progress_bonus += 1
            last_rip_addr = rip_addr
            last_full_sig = full_sig
        repaired = repair_case_on_fault(
            va, cur_case, cur_mocks, orig_cap,
            heap_base, tls_fs, elf_bytes, _elf_va_to_off, seeds,
            vtable_writes=vtable_writes, func_size=func_size,
        )
        if not repaired:
            break
    return "fault", cur_case, cur_mocks, last_res, attempts


@dataclass
class Candidate:
    """A candidate other than the function's own lifted body (linked verification, parity of a rewrite).

    `build(source)` compiles the candidate object with `source` as the root unit (None: the unchanged root) and
    returns its bytes, or None when it does not compile. Functions in `closure` run unmocked on both sides: the
    original runs their original code, the candidate object supplies its own bodies for them. `extra_calls` are calls
    that leave the closure from inside it; they are mocked like the root's own calls."""

    sym: str
    source: str
    build: Any
    closure: frozenset[int] = frozenset()
    extra_calls: frozenset[int] = frozenset()
    lifted: bool = True
    mutants: Any = None  # () -> [(name, source)] for non-lifted sources
    compare_kind: str | None = None  # return comparison (sandbox ret kind: i32, bool, f32, void, ...); None: lifted kind
    more_cases: Any = None  # (passing case dicts) -> extra case dicts, run before the mutation gate


@dataclass
class VerifyOutcome:
    va: int
    size: int
    size_bucket: str
    subsystem: str
    lifted: bool
    compiled: bool
    verified: bool
    tier: str
    kill_rate: float
    cases_run: int
    reason: str
    lift_tier: str = ""
    cpp_code: str = ""
    recorded_passed: int = 0  # recorded inputs (sysvmatch.traces) that ran clean and matched


def verify_single_function(
    va: int,
    code: bytes,
    size_bucket: str,
    subsystem: str,
    elf_bytes: bytes,
    sb: SysvSandboxClient | None,
    min_kill: float = 0.85,
    candidate: Candidate | None = None,
    tier: str = "diff_sysv",
    recorded: bool = True,
) -> VerifyOutcome:
    """Differential verification of `va` against the original bytes.

    Without `candidate` the candidate is the function's own lifted body (tier `diff_sysv`). With one, it is that
    object (linked verification, parity), checked with the same cases, mocks and mutation gate, under `tier`.
    With `recorded`, inputs recorded by a `fuse --record` host (sysvmatch.traces) run first, beside the synthesized
    cases."""
    sym = f"cand_{va:08x}"
    lr = lift_function(va, code, symbol=sym, elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off)
    if not lr.ok:
        return VerifyOutcome(
            va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
            lifted=False, compiled=False, verified=False, tier="unverified",
            kill_rate=0.0, cases_run=0, reason=lr.failure_reason,
        )

    if candidate is not None and candidate.compare_kind:
        lr.ret_kind = candidate.compare_kind
    if candidate is not None:
        cand_obj = candidate.build(None)
        ok_cc, obj_bytes, cc_err = (cand_obj is not None), (cand_obj or b""), "candidate does not compile"
    else:
        ok_cc, obj_bytes, cc_err = compile_sysv_obj(lr.cpp_code)
    if not ok_cc:
        first_err = cc_err.splitlines()[0][:140] if cc_err else "compile_error"
        return VerifyOutcome(
            va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
            lifted=True, compiled=False, verified=False, tier="unverified",
            kill_rate=0.0, cases_run=0, reason=f"compile_err:{first_err}", lift_tier=lr.tier_tag,
        )

    seeds = extract_sysv_seeds(va, code, elf_bytes, _elf_va_to_off)
    seeds.xmm_ret_callees = {
        int(m.group(1), 16)
        for m in re.finditer(
            r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?__m128\s+__svm_va_([0-9a-fA-F]{8})\(',
            lr.cpp_code,
        )
    }
    seeds.xmm2_ret_callees = {
        int(m.group(1), 16)
        for m in re.finditer(
            r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?svm::RetXmm2\s+__svm_va_([0-9a-fA-F]{8})\(',
            lr.cpp_code,
        )
    }
    # Build mocks using realistic heap base if sandbox available
    heap_base = int(sb.init_info["heap_base"], 16) if sb is not None else 0x10A000000
    tls_fs = int(sb.init_info["tls_fs"], 16) if sb is not None else 0x10C008000
    closure = candidate.closure if candidate is not None else frozenset()
    mock_targets = sorted((set(lr.extern_calls) | (candidate.extra_calls if candidate else set())) - closure - {va})
    mocks, mock_map, extra_vtbl_writes = build_sysv_mocks(
        mock_targets, seeds, heap_base, elf_bytes, _elf_va_to_off, lr.caller_arg_masks,
    )
    linked = candidate is not None
    cand_sym = candidate.sym if candidate is not None else sym

    rel_obj = parse_and_relocate_elf_obj(obj_bytes, mock_map=mock_map, prefer_internal_svm_defs=linked)
    cand_bytes = rel_obj.func_bytes.get(sym, b"")

    # Fast Tier: Binary-vs-Binary Z3 SMT proof for eligible small acyclic pure leaves
    if (
        candidate is None
        and not lr.extern_calls
        and not lr.has_indirect_call
        and not lr.has_loop
        and not lr.has_switch
        and lr.ret_kind not in ("xmm", "xmm2", "i128")
        and cand_bytes
        and len(code) <= 256
    ):
        orig_ro = rodata_reader(elf_bytes)

        smt_ok, smt_reason = prove_smt_bin_equiv(
            code, va, cand_bytes, rel_obj.symbols[sym],
            ret_kind=lr.ret_kind, orig_ro_reader=orig_ro,
        )
        if smt_ok:
            return VerifyOutcome(
                va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
                lifted=True, compiled=True, verified=True, tier="smt_bin_equiv",
                kill_rate=1.0, cases_run=1, reason=smt_reason, lift_tier=lr.tier_tag,
                cpp_code=lr.cpp_code,
            )

    if sb is None:
        return VerifyOutcome(
            va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
            lifted=True, compiled=True, verified=False, tier="unverified",
            kill_rate=0.0, cases_run=0, reason="no_sandbox", lift_tier=lr.tier_tag,
        )

    if cand_sym not in rel_obj.symbols:
        return VerifyOutcome(
            va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
            lifted=True, compiled=True, verified=False, tier="unverified",
            kill_rate=0.0, cases_run=0, reason=f"candidate defines no {cand_sym}", lift_tier=lr.tier_tag,
        )
    sb.load_relocated_obj(rel_obj)
    cases = materialize_sysv_cases(
        va, seeds, heap_base, tls_fs, extra_vtbl_writes, n_cases=24,
        elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off,
    )
    cand_va = rel_obj.symbols[cand_sym]
    orig_va = K_IMAGE_BASE + va

    passing_cases: list[tuple[dict[str, Any], list[MockCallSpec]]] = []
    fault_reasons: list[str] = []
    cases_run = 0
    executed_callees: set[int] = set()
    has_dirty_writes = False
    working_buf_mode: str | None = None
    working_mock_mode: str | None = None
    working_chain_len: int = 2

    node0 = heap_base + K_NODE0_OFF
    node1 = heap_base + K_NODE1_OFF
    node2 = heap_base + K_NODE2_OFF
    max_rep = 16 if len(code) > 512 else 12

    def _run_batch(batch: list[dict[str, Any]]) -> VerifyOutcome | None:
        nonlocal cases_run, has_dirty_writes, working_buf_mode, working_mock_mode, working_chain_len
        for c in batch:
            status, cur_case, cur_mocks, res, attempts = _run_case_with_repair(
                c, va, orig_va, cand_va, lr, sb, mocks, seeds,
                heap_base, tls_fs, elf_bytes, extra_vtbl_writes,
                node0, node1, node2, max_repairs=max_rep, func_size=len(code),
            )
            cases_run += attempts
            if status == "ok":
                passing_cases.append((cur_case, cur_mocks))
                if working_buf_mode is None:
                    working_buf_mode = cur_case.get("buf_mode", "hybrid_16")
                    working_mock_mode = cur_case.get("mock_mode", "one")
                    working_chain_len = cur_case.get("chain_len", 2)
                else:
                    working_chain_len = max(working_chain_len, cur_case.get("chain_len", 2))
                orig_cap = res.get("orig", {})
                for call_entry in orig_cap.get("calls", []):
                    if call_entry:
                        cva = int(call_entry[0], 16)
                        executed_callees.add(cva)
                        if cva >= K_IMAGE_BASE:
                            executed_callees.add(cva - K_IMAGE_BASE)
                if orig_cap.get("writes"):
                    has_dirty_writes = True
            elif status == "diff_fail":
                return VerifyOutcome(
                    va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
                    lifted=True, compiled=True, verified=False, tier="unverified",
                    kill_rate=0.0, cases_run=cases_run,
                    reason=f"diff_fail:{res.get('reason')}", lift_tier=lr.tier_tag,
                )
            else:
                orig_st = res.get("orig", {}).get("status", "fault")
                fault_reasons.append(f"orig_{orig_st}")
        return None

    rec_cases = _traces.recorded_cases(va, heap_base, K_IMAGE_BASE) if recorded else []
    fail_out = _run_batch(rec_cases)
    if fail_out is not None:
        return dataclasses.replace(fail_out, reason=fail_out.reason + " (recorded input)")
    recorded_passed = len(passing_cases)
    fail_out = _run_batch(cases)
    if fail_out is not None:
        return fail_out

    if 1 <= len(passing_cases) < 12:
        cloned = spawn_clones_from_passing(passing_cases, seeds, heap_base, n_extra=12)
        sb.load_relocated_obj(rel_obj)
        for c_case, c_mocks in cloned:
            c_res = sb.diff_pair(
                orig_va, cand_va, ret_kind=lr.ret_kind,
                regs=c_case["regs"], xmms=c_case["xmms"],
                stack_args=c_case["stack_args"], mem_writes=c_case["mem_writes"],
                mocks=c_mocks, orig_local_hi_delta=lr.orig_local_hi_delta,
                orig_frame_size=lr.orig_frame_size,
            )
            cases_run += 1
            if c_res.get("match"):
                passing_cases.append((c_case, c_mocks))
            elif c_res.get("orig", {}).get("status") == "ok":
                return VerifyOutcome(
                    va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
                    lifted=True, compiled=True, verified=False, tier="unverified",
                    kill_rate=0.0, cases_run=cases_run,
                    reason=f"diff_fail:{c_res.get('reason')}", lift_tier=lr.tier_tag,
                )

    if 1 <= len(passing_cases) < 12 and working_buf_mode is not None and working_mock_mode is not None:
        extra_cases = spawn_nearby_cases(
            va, seeds, working_buf_mode, working_mock_mode,
            heap_base, tls_fs, extra_vtbl_writes, n_extra=14,
            elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off,
            min_chain_len=working_chain_len,
        )
        fail_out = _run_batch(extra_cases)
        if fail_out is not None:
            return fail_out

    if candidate is not None and candidate.more_cases and passing_cases:
        sb.load_relocated_obj(rel_obj)
        n_before = len(passing_cases)
        extra = list(candidate.more_cases([pc for pc, _m in passing_cases]))
        fail_out = _run_batch(extra)
        if fail_out is not None:
            return fail_out
        if os.environ.get("SYSVMATCH_DEBUG_MUTANTS"):
            print(f"[verify] 0x{va:08x} extra cases: {len(passing_cases) - n_before}/{len(extra)} passed",
                  file=sys.stderr, flush=True)

    min_valid_cases = 8 if len(cases) >= 8 else max(1, len(cases))
    if len(passing_cases) < min_valid_cases:
        dom = fault_reasons[0] if fault_reasons else "orig_fault"
        return VerifyOutcome(
            va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
            lifted=True, compiled=True, verified=False, tier="unverified",
            kill_rate=0.0, cases_run=cases_run,
            reason=f"diff_fail:{dom}", lift_tier=lr.tier_tag,
        )

    def _eval_mutants(mutants_list: list[tuple[str, str]]) -> float:
        if not mutants_list:
            return 1.0
        killed = 0
        tested = 0
        for m_name, m_cpp in mutants_list:
            if candidate is not None:
                built = candidate.build(m_cpp)
                mok, m_obj = built is not None, built or b""
                if not mok and not candidate.lifted:
                    continue  # a hand-written mutant that does not compile tells nothing
                if mok and not candidate.lifted and m_obj == obj_bytes:
                    continue  # compiles to the same object: an equivalent mutant (trivial compiler equivalence)
            else:
                mok, m_obj, _ = compile_sysv_obj(m_cpp)
            if not mok:
                killed += 1
                tested += 1
                continue
            m_rel = parse_and_relocate_elf_obj(m_obj, mock_map=mock_map, prefer_internal_svm_defs=linked)
            if cand_sym not in m_rel.symbols:
                killed += 1
                tested += 1
                continue
            sb.load_relocated_obj(m_rel)
            m_va = m_rel.symbols[cand_sym]
            tested += 1
            m_killed = False
            for p_case, p_mocks in passing_cases:
                mres = sb.diff_pair(
                    orig_va, m_va, ret_kind=lr.ret_kind,
                    regs=p_case["regs"], xmms=p_case["xmms"],
                    stack_args=p_case["stack_args"], mem_writes=p_case["mem_writes"],
                    mocks=p_mocks, orig_local_hi_delta=lr.orig_local_hi_delta,
                    orig_frame_size=lr.orig_frame_size,
                )
                if not mres.get("match"):
                    m_killed = True
                    break
            if m_killed:
                killed += 1
            elif os.environ.get("SYSVMATCH_DEBUG_MUTANTS"):
                print(f"[verify] 0x{va:08x} mutant survived: {m_name}", file=sys.stderr, flush=True)
        return killed / max(1, tested)

    # Mutation gate (min_kill >= 0.85): Pass 1 -> Pass 2 (cov) -> Pass 3 (kill-boost cases)
    mock_arg_masks = {m.target_va - K_IMAGE_BASE: (m.int_arg_mask, m.xmm_arg_mask) for m in mocks if m.slot < K_VTBL_SLOT_START}
    lifted_source = candidate is None or candidate.lifted
    if lifted_source:
        mutants = _generate_mutants(
            candidate.source if candidate is not None else lr.cpp_code,
            ret_kind=lr.ret_kind,
            executed_callees=executed_callees,
            has_dirty_writes=has_dirty_writes,
            mock_arg_masks=mock_arg_masks,
        )
    else:
        mutants = list(candidate.mutants()) if candidate.mutants else []
    kill_rate = _eval_mutants(mutants)
    _, _, num_blocks = _compute_line_blocks(lr.cpp_code.splitlines())
    if not lifted_source:
        num_blocks = 1  # block coverage instruments lifter output only
    if kill_rate < min_kill and num_blocks > 1:
        exec_blocks = _collect_executed_blocks(
            lr.cpp_code, sym, sb, passing_cases, mock_map, heap_base,
        )
        if exec_blocks:
            cov_mutants = _generate_mutants(
                lr.cpp_code,
                ret_kind=lr.ret_kind,
                executed_callees=executed_callees,
                has_dirty_writes=has_dirty_writes,
                executed_blocks=exec_blocks,
                mock_arg_masks=mock_arg_masks,
            )
            kill_rate = max(kill_rate, _eval_mutants(cov_mutants))

    if kill_rate < min_kill and working_buf_mode is not None:
        boost_cases = spawn_kill_boost_cases(
            va, seeds, working_buf_mode, heap_base, tls_fs, extra_vtbl_writes,
            elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off,
            base_passing=(passing_cases[0] if passing_cases else None),
        )
        sb.load_relocated_obj(rel_obj)
        cand_va = rel_obj.symbols[cand_sym]
        prev_passing_cnt = len(passing_cases)
        fail_out = _run_batch(boost_cases)
        if fail_out is not None:
            return fail_out
        if len(passing_cases) > prev_passing_cnt:
            if num_blocks > 1:
                exec_blocks2 = _collect_executed_blocks(
                    lr.cpp_code, sym, sb, passing_cases, mock_map, heap_base,
                )
                boost_muts = _generate_mutants(
                    lr.cpp_code,
                    ret_kind=lr.ret_kind,
                    executed_callees=executed_callees,
                    has_dirty_writes=has_dirty_writes,
                    executed_blocks=exec_blocks2,
                    mock_arg_masks=mock_arg_masks,
                )
            else:
                boost_muts = mutants
            kill_rate = max(kill_rate, _eval_mutants(boost_muts))

    if kill_rate < min_kill:
        return VerifyOutcome(
            va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
            lifted=True, compiled=True, verified=False, tier="unverified",
            kill_rate=kill_rate, cases_run=cases_run,
            reason=f"low_kill:{kill_rate:.2f}", lift_tier=lr.tier_tag, recorded_passed=recorded_passed,
        )

    return VerifyOutcome(
        va=va, size=len(code), size_bucket=size_bucket, subsystem=subsystem,
        lifted=True, compiled=True, verified=True, tier=tier,
        kill_rate=kill_rate, cases_run=cases_run, reason="ok",
        lift_tier=lr.tier_tag, cpp_code=candidate.source if candidate is not None else lr.cpp_code,
        recorded_passed=recorded_passed,
    )
