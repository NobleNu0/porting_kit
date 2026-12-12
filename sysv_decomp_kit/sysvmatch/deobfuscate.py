#!/usr/bin/env python3
"""Equivalence-verified C++20 de-obfuscation pass for lifted shards."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from sysvmatch import target as _T
from sysvmatch.elf_obj import compile_sysv_obj, ensure_runtime_pch, parse_and_relocate_elf_obj
from sysvmatch.sandbox_client import K_IMAGE_BASE, SysvSandboxClient
from sysvmatch.seeding import (
    K_NODE0_OFF,
    K_NODE1_OFF,
    K_NODE2_OFF,
    build_sysv_mocks,
    extract_sysv_seeds,
    materialize_sysv_cases,
)
from sysvmatch.lifter import lift_function
from sysvmatch.verify import _elf_va_to_off, _run_case_with_repair


_FLAG_NAMES = ("fl_cf", "fl_zf", "fl_sf", "fl_of", "fl_pf")
_FLAG_ASSIGN_RE = re.compile(r"^\s*(fl_(?:cf|zf|sf|of|pf))\s*=\s*([^;]+);\s*$")
_GOTO_RE = re.compile(r"^\s*goto\s+(L_[0-9a-fA-F]+);\s*$")
_LABEL_RE = re.compile(r"^\s*(L_[0-9a-fA-F]+):;?\s*$")
_FUNC_HDR_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+svm_va_([0-9a-fA-F]{8})\s*\(')
_EXTERN_CALLEE_DECL_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+__svm_va_([0-9a-fA-F]{8})\s*\(([^)]*)\)(?:\s*__attribute__\(\([^)]*\)\))?\s*;\s*$')
_IMPURE_CALL_RE = re.compile(r"(?:__svm_va_|svm_va_|reinterpret_cast<|svm::atomic_|svm::wr|asm\b|__builtin_trap|SVM_LIFT_FAULT|\+\+|--)")
_PASS2B_SIDE_EFFECT_RE = re.compile(r"(?:__svm_va_|svm_va_|reinterpret_cast<|svm::atomic_|svm::wr|svm::rd|asm\b|__builtin_trap|SVM_LIFT_FAULT|\+\+|--)")
_BARRIER_RE = re.compile(r"\b(?:if|else|switch|case|default|goto|return|for|while|do|0x202ULL)\b")
_SINGLE_FLAG_STMT_RE = re.compile(r"(fl_(?:cf|zf|sf|of|pf))\s*=\s*([^;{}]+);")


def _load_recovered_syms() -> tuple[dict[int, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    syms_path = _T.get_target().recovered_symbols
    if syms_path is None or not syms_path.exists():
        return {}, {}
    doc = json.loads(syms_path.read_text(encoding="utf-8"))
    fmap = {int(k, 16): v for k, v in doc.get("functions", {}).items()}
    layouts = doc.get("struct_layouts", {})
    return fmap, layouts


@dataclass(frozen=True)
class Pass:
    """One de-obfuscation pass. Bump `version` whenever its output can change: cached verdicts key on it."""

    name: str
    version: int
    stats: tuple[str, ...]
    doc: str
    shard_level: bool = False  # applied while splitting the shard, before the per-function passes


PASSES: tuple[Pass, ...] = (
    Pass("direct_callee_fusion", 1, ("direct_callees_fused",),
         "`__svm_va_X(` -> `svm_va_X(` when the callee's corpus signature matches the declaration", True),
    Pass("div8_helpers", 1, (), "8-bit `div`/`idiv` inline asm -> svm::udiv8 / svm::sdiv8", True),
    Pass("dead_flags", 1, ("dead_flags_removed",), "flag assignments overwritten before any read in a straight-line run"),
    Pass("unused_temps", 1, ("unused_locals_pruned",), "`_r`/`_a`/`_b` temporaries left unused inside flag blocks"),
    Pass("fallthrough_gotos", 1, ("fallthrough_gotos_removed",), "`goto L;` immediately followed by `L:`"),
    Pass("dead_labels", 1, ("dead_labels_removed",), "labels nothing jumps to"),
    Pass("if_else_diamonds", 1, ("structured_if_else",), "`if (c) goto E; T goto X; E: F X:` -> if/else"),
    Pass("forward_skip_ifs", 1, ("structured_ifs",), "`if (c) goto S; B S:` -> `if (!c) { B }`"),
    Pass("identity_folding", 1, ("folded_identities",), "`reg + 0ULL` and self-assignments"),
    Pass("condition_fusion", 1, ("fused_conditions",), "a cmp/test flag block feeding one `if (fl_..)` -> one condition"),
    Pass("do_while_loops", 1, ("structured_loops",), "`L: B if (c) goto L;` -> do-while"),
    Pass("cast_cleanup", 1, (), "redundant casts, offset formatting, double parentheses"),
    Pass("stack_frame_elision", 1, ("stack_frames_elided",), "the simulated stack frame when nothing reads it"),
    Pass("unused_locals", 1, ("unused_locals_pruned",), "unused flag, YMM and callee-saved register locals"),
    Pass("musttail", 1, ("musttail_annotated",), "SVM_MUSTTAIL on signature-matching indirect tail calls; callee name comments"),
    Pass("symbol_comments", 2, (), "recovered symbol, role and struct-field comments"),
)
PASS_NAMES: tuple[str, ...] = tuple(p.name for p in PASSES)
ALL_PASSES: frozenset[str] = frozenset(PASS_NAMES)


def pass_set_version(disabled: frozenset[str] = frozenset()) -> str:
    """Identity of the enabled pass set and versions (part of every cached verdict's key)."""
    return ",".join(f"{p.name}@{p.version}" for p in PASSES if p.name not in disabled)


class _PassGate:
    """Brackets each pass inside deobfuscate_function_cpp: a disabled pass's output and statistics are discarded."""

    def __init__(self, stats: dict[str, int], disabled: frozenset[str], applied: list[str] | None):
        self.stats, self.disabled, self.applied = stats, disabled, applied
        self.name: str | None = None
        self.saved: Any = None
        self.saved_stats: dict[str, int] = {}

    def open(self, name: str, state: Any) -> None:
        assert name in ALL_PASSES, name
        self.name, self.saved, self.saved_stats = name, _copy_state(state), dict(self.stats)

    def close(self, state: Any) -> Any:
        name, self.name = self.name, None
        if name is None:
            return state
        if name in self.disabled:
            self.stats.clear()
            self.stats.update(self.saved_stats)
            return self.saved
        if self.applied is not None and state != self.saved and name not in self.applied:
            self.applied.append(name)
        return state


def _copy_state(state: Any) -> Any:
    if isinstance(state, list):
        return list(state)
    if isinstance(state, tuple):
        return tuple(_copy_state(x) for x in state)
    return state


def deobfuscate_function_cpp(
    cpp: str,
    va: int | None = None,
    sym_map: dict[int, dict[str, Any]] | None = None,
    struct_layouts: dict[str, list[dict[str, Any]]] | None = None,
    disabled: frozenset[str] = frozenset(),
    applied: list[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Apply conservative, semantics-preserving cleanup passes to one lifted C++20 function.

    `disabled`: pass names (PASSES) to skip. `applied`: if given, receives the names of passes that changed the text."""
    stats = {
        "dead_flags_removed": 0,
        "unused_locals_pruned": 0,
        "fallthrough_gotos_removed": 0,
        "dead_labels_removed": 0,
        "structured_ifs": 0,
        "structured_if_else": 0,
        "structured_loops": 0,
        "fused_conditions": 0,
        "stack_frames_elided": 0,
        "musttail_annotated": 0,
        "folded_identities": 0,
        "lines_before": 0,
        "lines_after": 0,
    }
    lines = cpp.splitlines()
    stats["lines_before"] = len(lines)

    # Locate function header VA if not given
    if va is None:
        for ln in lines:
            m = _FUNC_HDR_RE.match(ln)
            if m:
                va = int(m.group(2), 16)
                break

    _g = _PassGate(stats, disabled, applied)
    _g.open("dead_flags", lines)
    # Pass 2: Intra-block dead flag assignment elimination (backward liveness per straight-line run)
    # Split inline flag-assign chains on lines containing `; fl_... =` safely only when there is no control/call inside that chain.
    dead: set[str] = set()
    cleaned_lines: list[str] = []
    for ln in reversed(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("//"):
            cleaned_lines.append(ln)
            continue

        # Control boundaries / barriers clear dead-flag liveness
        if (
            _LABEL_RE.match(ln)
            or _BARRIER_RE.search(ln)
            or _IMPURE_CALL_RE.search(ln)
            or stripped in ("{", "}", "};")
            or stripped.startswith("bool fl_cf")
            or stripped.startswith("(void)fl_cf")
        ):
            dead.clear()
            cleaned_lines.append(ln)
            continue

        m_single = _FLAG_ASSIGN_RE.match(ln)
        if m_single:
            fn, rhs = m_single.group(1), m_single.group(2)
            rhs_flags = set(re.findall(r"\bfl_(?:cf|zf|sf|of|pf)\b", rhs))
            if fn in dead and fn not in rhs_flags:
                stats["dead_flags_removed"] += 1
                continue
            dead.discard(fn)
            for rf in rhs_flags:
                dead.discard(rf)
            if not rhs_flags:
                dead.add(fn)
            cleaned_lines.append(ln)
            continue

        # Handle compact multi-statement lines like `  fl_cf = (_a < _b); fl_zf = (_r == 0);`
        if ("fl_cf =" in ln or "fl_zf =" in ln or "fl_sf =" in ln or "fl_of =" in ln or "fl_pf =" in ln) and "{" not in ln and "}" not in ln:
            parts = [p.strip() for p in stripped.split(";") if p.strip()]
            kept_reversed: list[str] = []
            for p in reversed(parts):
                p_semi = p + ";"
                pm = _FLAG_ASSIGN_RE.match(p_semi)
                if pm:
                    fn, rhs = pm.group(1), pm.group(2)
                    rhs_flags = set(re.findall(r"\bfl_(?:cf|zf|sf|of|pf)\b", rhs))
                    if fn in dead and fn not in rhs_flags:
                        stats["dead_flags_removed"] += 1
                        continue
                    dead.discard(fn)
                    for rf in rhs_flags:
                        dead.discard(rf)
                    if not rhs_flags:
                        dead.add(fn)
                else:
                    for rf in re.findall(r"\bfl_(?:cf|zf|sf|of|pf|df)\b", p):
                        dead.discard(rf)
                kept_reversed.append(p_semi)
            if kept_reversed:
                indent = ln[: len(ln) - len(ln.lstrip())]
                cleaned_lines.append(indent + " ".join(reversed(kept_reversed)))
            continue

        # Any other line reading flags clears their dead status
        if "fl_" in ln:
            for rf in re.findall(r"\bfl_(?:cf|zf|sf|of|pf|df)\b", ln):
                dead.discard(rf)
        cleaned_lines.append(ln)

    lines = list(reversed(cleaned_lines))

    lines = _g.close(lines)
    _g.open("unused_temps", lines)
    # Pass 2b: Prune local `_r` / `_a` / `_b` temporaries left unused after dead-flag elimination inside `{ ... }` blocks
    # (strip declaration cleanly if pure; keep side-effecting RHS, including svm::rd faults, via `static_cast<void>`).
    temp_var_re = re.compile(
        r"^(\s*)(?:u?int(?:8|16|32|64)_t|__int128|unsigned __int128|bool|float|double)\s+(_[a-z0-9]+)\s*=\s*(.+);\s*$"
    )
    lines_2b: list[str] = []
    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        if ln.lstrip().startswith("{") and "{" in ln and not ln.strip().endswith("}"):
            # Find matching closing `}` of this local flag block (usually 2..12 lines)
            depth = ln.count("{") - ln.count("}")
            end_idx = idx
            while end_idx + 1 < len(lines) and depth > 0:
                end_idx += 1
                depth += lines[end_idx].count("{") - lines[end_idx].count("}")
            if depth == 0 and end_idx - idx <= 20:
                orig_blk = lines[idx : end_idx + 1]
                # Expand `{ stmt1; stmt2;` on the opening line so `_a`/`_b` declarations can be inspected individually.
                first_stripped = orig_blk[0].lstrip()
                indent0 = orig_blk[0][: len(orig_blk[0]) - len(first_stripped)]
                after_brace = first_stripped[1:].strip()
                if after_brace:
                    blk = [f"{indent0}{{"]
                    for stmt in after_brace.split(";"):
                        st = stmt.strip()
                        if st:
                            blk.append(f"{indent0}  {st};")
                    blk.extend(orig_blk[1:])
                else:
                    blk = list(orig_blk)
                # Iterate bottom-up so dropping `_r` can also let unused `_a`/`_b` be dropped cleanly
                any_pruned = False
                changed = True
                while changed:
                    changed = False
                    joined_blk = "\n".join(blk)
                    new_blk: list[str] = []
                    for bln in blk:
                        m_tv = temp_var_re.match(bln)
                        if m_tv:
                            indent, vname, rhs = m_tv.group(1), m_tv.group(2), m_tv.group(3)
                            if len(re.findall(rf"\b{re.escape(vname)}\b", joined_blk)) == 1:
                                changed = True
                                any_pruned = True
                                if _PASS2B_SIDE_EFFECT_RE.search(rhs):
                                    new_blk.append(f"{indent}static_cast<void>({rhs});")
                                continue
                        new_blk.append(bln)
                    blk = new_blk
                # Strip empty `{ }` if nothing remains inside; keep original formatting if untouched
                inner = [b for b in blk if b.strip() not in ("{", "}")]
                if inner:
                    lines_2b.extend(blk if any_pruned else orig_blk)
                idx = end_idx + 1
                continue
        lines_2b.append(ln)
        idx += 1
    lines = lines_2b

    lines = _g.close(lines)
    _g.open("fallthrough_gotos", lines)
    # Pass 4: Trivial fallthrough goto removal (`goto L_X;` followed immediately by `L_X:`)
    no_ft_lines: list[str] = []
    n_ln = len(lines)
    for idx, ln in enumerate(lines):
        mg = _GOTO_RE.match(ln)
        if mg:
            tgt = mg.group(1)
            j = idx + 1
            while j < n_ln and (not lines[j].strip() or lines[j].strip().startswith("//")):
                j += 1
            if j < n_ln:
                ml = _LABEL_RE.match(lines[j])
                if ml and ml.group(1) == tgt:
                    stats["fallthrough_gotos_removed"] += 1
                    continue
        no_ft_lines.append(ln)
    lines = no_ft_lines

    lines = _g.close(lines)
    _g.open("dead_labels", lines)
    # Pass 5a: Remove unreferenced labels (labels with 0 incoming goto/switch references)
    goto_ref_re = re.compile(r"\bgoto\s+(L_[0-9a-fA-F]+);")
    def _recompute_label_refs(cur_lines: list[str]) -> dict[str, int]:
        refs: dict[str, int] = {}
        for l_item in cur_lines:
            for l_lbl in goto_ref_re.findall(l_item):
                refs[l_lbl] = refs.get(l_lbl, 0) + 1
        return refs

    label_refs = _recompute_label_refs(lines)
    pruned_lbl_lines: list[str] = []
    for ln in lines:
        ml = _LABEL_RE.match(ln)
        if ml and label_refs.get(ml.group(1), 0) == 0:
            stats["dead_labels_removed"] += 1
            continue
        pruned_lbl_lines.append(ln)
    lines = pruned_lbl_lines

    decl_start_re = re.compile(
        r"^\s*(?:uint|int|bool|alignas|__int128|unsigned|float|double|auto|const|size_t|uintptr_t|intptr_t|__m128|__m256|struct|static|void\s*\*|svm::(?:Xmm|Ymm)\b)"
    )
    inline_lbl_re = re.compile(r"\bL_[0-9a-fA-F]+\s*:")
    brk_cont_re = re.compile(r"\b(?:break|continue)\s*;")

    def _is_structured_slice_ok(slice_lines: list[str]) -> bool:
        depth = 0
        for s_ln in slice_lines:
            if _LABEL_RE.match(s_ln):
                return False
            ls = s_ln.strip()
            if (
                ls.startswith("goto ")
                or ls.startswith("switch ")
                or ls.startswith("case ")
                or ls.startswith("default:")
                or ls.startswith("return")
                or "goto " in ls
                or inline_lbl_re.search(ls)
                or brk_cont_re.search(ls)
            ):
                return False
            if depth == 0 and decl_start_re.match(s_ln):
                return False
            depth += s_ln.count("{") - s_ln.count("}")
            if depth < 0:
                return False
        return depth == 0

    lines = _g.close(lines)
    _g.open("if_else_diamonds", lines)
    # Pass 10a: Diamond `if (cond) goto L_else; <then> goto L_end; L_else:; <else> L_end:;` -> `if (!(cond)) { ... } else { ... }`
    if_goto_re = re.compile(r"^(\s*)if\s*\((.+)\)\s*goto\s+(L_[0-9a-fA-F]+);\s*$")
    diamond_lines: list[str] = []
    di = 0
    while di < len(lines):
        mig = if_goto_re.match(lines[di])
        if mig:
            ind, cond, l_else = mig.group(1), mig.group(2), mig.group(3)
            if label_refs.get(l_else, 0) == 1:
                # Find `goto L_end;` immediately before `L_else:`
                else_lbl_idx = -1
                for look in range(di + 2, min(len(lines), di + 24)):
                    ml_e = _LABEL_RE.match(lines[look])
                    if ml_e and ml_e.group(1) == l_else:
                        else_lbl_idx = look
                        break
                if else_lbl_idx != -1:
                    mg_end = _GOTO_RE.match(lines[else_lbl_idx - 1])
                    if mg_end:
                        l_end = mg_end.group(1)
                        if l_end != l_else and label_refs.get(l_end, 0) == 1:
                            end_lbl_idx = -1
                            for look2 in range(else_lbl_idx + 2, min(len(lines), else_lbl_idx + 24)):
                                ml_f = _LABEL_RE.match(lines[look2])
                                if ml_f and ml_f.group(1) == l_end:
                                    end_lbl_idx = look2
                                    break
                            if end_lbl_idx != -1:
                                then_blk = lines[di + 1 : else_lbl_idx - 1]
                                else_blk = lines[else_lbl_idx + 1 : end_lbl_idx]
                                if then_blk and else_blk and _is_structured_slice_ok(then_blk) and _is_structured_slice_ok(else_blk):
                                    stats["structured_if_else"] += 1
                                    diamond_lines.append(f"{ind}if (!({cond})) {{")
                                    for bl in then_blk:
                                        diamond_lines.append("    " + bl if bl.strip() else bl)
                                    diamond_lines.append(f"{ind}}} else {{")
                                    for bl in else_blk:
                                        diamond_lines.append("    " + bl if bl.strip() else bl)
                                    diamond_lines.append(f"{ind}}}")
                                    di = end_lbl_idx + 1
                                    continue
        diamond_lines.append(lines[di])
        di += 1
    lines = diamond_lines
    label_refs = _recompute_label_refs(lines)

    lines = _g.close(lines)
    _g.open("forward_skip_ifs", lines)
    # Pass 5b: Simple single-entry forward-skip `if (cond) goto L_skip; <stmts> L_skip:` -> `if (!(cond)) { ... }`
    struct_lines: list[str] = []
    si = 0
    while si < len(lines):
        mig = if_goto_re.match(lines[si])
        if mig:
            ind, cond, tgt = mig.group(1), mig.group(2), mig.group(3)
            if label_refs.get(tgt, 0) == 1:
                found_end = -1
                depth = 0
                ok_blk = True
                for look in range(si + 1, min(len(lines), si + 24)):
                    ml_end = _LABEL_RE.match(lines[look])
                    if ml_end:
                        if ml_end.group(1) == tgt and depth == 0 and look > si + 1:
                            found_end = look
                        else:
                            ok_blk = False
                        break
                    ls = lines[look].strip()
                    if (
                        ls.startswith("goto ")
                        or ls.startswith("switch ")
                        or ls.startswith("case ")
                        or ls.startswith("default:")
                        or ls.startswith("return")
                        or "goto " in ls
                        or inline_lbl_re.search(ls)
                        or brk_cont_re.search(ls)
                    ):
                        ok_blk = False
                        break
                    if depth == 0 and decl_start_re.match(lines[look]):
                        ok_blk = False
                        break
                    depth += lines[look].count("{") - lines[look].count("}")
                    if depth < 0:
                        ok_blk = False
                        break
                if ok_blk and found_end != -1:
                    stats["structured_ifs"] += 1
                    struct_lines.append(f"{ind}if (!({cond})) {{")
                    for bi in range(si + 1, found_end):
                        struct_lines.append("    " + lines[bi] if lines[bi].strip() else lines[bi])
                    struct_lines.append(f"{ind}}}")
                    si = found_end + 1
                    continue
        struct_lines.append(lines[si])
        si += 1
    lines = struct_lines

    lines = _g.close(lines)
    _g.open("dead_labels", lines)
    # Re-prune any labels now unreferenced after 10a/5b
    label_refs = _recompute_label_refs(lines)
    pruned_lbl2: list[str] = []
    for ln in lines:
        ml = _LABEL_RE.match(ln)
        if ml and label_refs.get(ml.group(1), 0) == 0:
            stats["dead_labels_removed"] += 1
            continue
        pruned_lbl2.append(ln)
    lines = pruned_lbl2

    lines = _g.close(lines)
    _g.open("identity_folding", lines)
    # Pass 6: Pure identity & zero-offset constant folding (`reg + 0ULL`, self-assignments)
    zero_off_re = re.compile(r"\b(rsp|rbp|rdi|rsi|rdx|rcx|rbx|rax|r[89]|r1[0-5])\s*\+\s*(?:0ULL|static_cast<uint64_t>\(0LL\))(?=[,)])")
    self_assign_re = re.compile(r"^\s*(rax|rbx|rcx|rdx|rsi|rdi|rbp|rsp|r[89]|r1[0-5])\s*=\s*\1;\s*$")
    folded_lines: list[str] = []
    for ln in lines:
        if self_assign_re.match(ln):
            stats["folded_identities"] += 1
            continue
        new_ln, n_sub = zero_off_re.subn(r"\1", ln)
        if n_sub > 0:
            stats["folded_identities"] += n_sub
        folded_lines.append(new_ln)
    lines = folded_lines

    lines = _g.close(lines)
    _g.open("condition_fusion", lines)
    # Pass 9: Flag-block condition fusion (`test`/`cmp` block immediately before `if (fl_...)`) with soundness proof
    # Verify both taken & fallthrough exits overwrite all 5 flags or return before reading any `fl_*`.
    _fl_any_re = re.compile(r"\bfl_(?:cf|zf|sf|of|pf)\b")
    _fl_sub_hdr_re = re.compile(
        r"^\s*\{\s*(uint(?:8|16|32|64)_t)\s+_a\s*=\s*(.+?);\s*\1\s+_b\s*=\s*(.+?);\s*$"
    )
    _fl_sub_diff_re = re.compile(r"^\s*(uint(?:8|16|32|64)_t)\s+_r\s*=\s*static_cast<\1>\(_a\s*-\s*_b\);\s*$")
    _fl_logic_hdr_re = re.compile(r"^\s*\{\s*(uint(?:8|16|32|64)_t)\s+_r\s*=\s*static_cast<\1>\((.+)\);\s*$")
    _fl_if_open_re = re.compile(r"^(\s*)if\s*\((.+)\)\s*(goto\s+(L_[0-9a-fA-F]+);|\{)\s*$")
    _lbl_pos_map = {ml.group(1): idx for idx, ln in enumerate(lines) if (ml := _LABEL_RE.match(ln))}

    def _path_is_fl_dead(start_idx: int) -> bool:
        k = start_idx
        while k < len(lines):
            s = lines[k].strip()
            if not s or s.startswith("//") or _LABEL_RE.match(lines[k]):
                k += 1
                continue
            if s.startswith("return") or s == "__builtin_trap();" or s.startswith("SVM_LIFT_FAULT("):
                return True
            # Full flag-block overwrite (`emit_flags_*`) before any flag read
            if _fl_sub_hdr_re.match(lines[k]) or _fl_logic_hdr_re.match(lines[k]):
                # Confirm all 5 flags are assigned (or only zf/cf if we require full block) and RHS doesn't read flags
                blk_end = k
                d_b = lines[k].count("{") - lines[k].count("}")
                while blk_end + 1 < len(lines) and d_b > 0:
                    blk_end += 1
                    d_b += lines[blk_end].count("{") - lines[blk_end].count("}")
                blk_s = "\n".join(lines[k : blk_end + 1])
                if all(f"{fn} =" in blk_s for fn in _FLAG_NAMES) and not _fl_any_re.search(lines[k]):
                    return True
                return False
            if _fl_any_re.search(s):
                return False
            if (
                s.startswith("if ") or s.startswith("if(") or s.startswith("goto ")
                or s.startswith("switch ") or s.startswith("}") or "{" in s
                or "__svm_va_" in s or "reinterpret_cast<" in s
            ):
                return False
            k += 1
        return True

    fused_lines: list[str] = []
    fi = 0
    while fi < len(lines):
        ln0 = lines[fi]
        m_sub = _fl_sub_hdr_re.match(ln0)
        m_log = _fl_logic_hdr_re.match(ln0)
        if m_sub or m_log:
            # Find matching closing `}` of this flag block
            d_f = ln0.count("{") - ln0.count("}")
            end_f = fi
            while end_f + 1 < len(lines) and d_f > 0:
                end_f += 1
                d_f += lines[end_f].count("{") - lines[end_f].count("}")
            if d_f == 0 and 1 <= end_f - fi <= 8 and end_f + 1 < len(lines):
                blk_lines = lines[fi : end_f + 1]
                blk_body = "\n".join(blk_lines)
                # Ensure purely flag computation inside block (no writes, calls, traps, increments)
                if not re.search(r"(?:__svm_va_|svm_va_|reinterpret_cast<|svm::atomic_|svm::wr|asm\b|__builtin_trap|SVM_LIFT_FAULT|\+\+|--|\brax\s*=|\br[bcds]x\s*=|\br[sd]i\s*=|\br[bs]p\s*=|\br(?:[89]|1[0-5])\s*=)", blk_body):
                    m_if = _fl_if_open_re.match(lines[end_f + 1])
                    if m_if:
                        ind_if, cond_if, tail_if, tgt_lbl = m_if.group(1), m_if.group(2).strip(), m_if.group(3), m_if.group(4)
                        new_cond: str | None = None
                        if m_sub and end_f >= fi + 2 and _fl_sub_diff_re.match(lines[fi + 1]):
                            u_ty, a_e, b_e = m_sub.group(1), m_sub.group(2), m_sub.group(3)
                            s_ty = "int" + u_ty[4:]
                            # Single memory read safety inside condition
                            if (a_e.count("svm::rd") + b_e.count("svm::rd")) <= 1:
                                cmp_map = {
                                    "fl_zf": f"({a_e} == {b_e})",
                                    "!(fl_zf)": f"({a_e} != {b_e})",
                                    "!fl_zf": f"({a_e} != {b_e})",
                                    "fl_cf": f"({a_e} < {b_e})",
                                    "!(fl_cf)": f"({a_e} >= {b_e})",
                                    "!fl_cf": f"({a_e} >= {b_e})",
                                    "fl_cf || fl_zf": f"({a_e} <= {b_e})",
                                    "!(fl_cf || fl_zf)": f"({a_e} > {b_e})",
                                    "(!fl_cf) && (!fl_zf)": f"({a_e} > {b_e})",
                                    "fl_sf != fl_of": f"(static_cast<{s_ty}>({a_e}) < static_cast<{s_ty}>({b_e}))",
                                    "fl_sf == fl_of": f"(static_cast<{s_ty}>({a_e}) >= static_cast<{s_ty}>({b_e}))",
                                    "!(fl_sf != fl_of)": f"(static_cast<{s_ty}>({a_e}) >= static_cast<{s_ty}>({b_e}))",
                                    "!(fl_sf == fl_of)": f"(static_cast<{s_ty}>({a_e}) < static_cast<{s_ty}>({b_e}))",
                                    "(!fl_zf) && (fl_sf == fl_of)": f"(static_cast<{s_ty}>({a_e}) > static_cast<{s_ty}>({b_e}))",
                                    "!fl_zf && (fl_sf == fl_of)": f"(static_cast<{s_ty}>({a_e}) > static_cast<{s_ty}>({b_e}))",
                                    "fl_zf || (fl_sf != fl_of)": f"(static_cast<{s_ty}>({a_e}) <= static_cast<{s_ty}>({b_e}))",
                                }
                                new_cond = cmp_map.get(cond_if)
                        elif m_log:
                            u_ty, res_e = m_log.group(1), m_log.group(2).strip()
                            if res_e.count("svm::rd") <= 1:
                                # Simplify `((X) & (X))` to `X`
                                m_and = re.match(r"^\((.+)\)\s*&\s*\((.+)\)$", res_e)
                                simp_e = m_and.group(1).strip() if (m_and and m_and.group(1).strip() == m_and.group(2).strip()) else res_e
                                if cond_if == "fl_zf":
                                    new_cond = f"(static_cast<{u_ty}>({simp_e}) == 0)"
                                elif cond_if in ("!(fl_zf)", "!fl_zf"):
                                    new_cond = f"(static_cast<{u_ty}>({simp_e}) != 0)"

                        if new_cond is not None:
                            # Soundness check: verify NO live `fl_*` read after `if` on either path
                            ok_dead = False
                            if tgt_lbl is not None:
                                # Never fuse backward loop jump blindly unless whole function has no reads above, or check both exits
                                tgt_pos = _lbl_pos_map.get(tgt_lbl)
                                if tgt_pos is not None and _path_is_fl_dead(end_f + 2) and _path_is_fl_dead(tgt_pos + 1):
                                    ok_dead = True
                            else:
                                # Structured `if (...) { ... }` (and optional `else { ... }`): check inside and after brace block
                                d_if = 1
                                k_after = end_f + 2
                                inner_ok = True
                                while k_after < len(lines) and d_if > 0:
                                    s_in = lines[k_after]
                                    if _fl_any_re.search(s_in) or "goto " in s_in:
                                        inner_ok = False
                                        break
                                    d_if += s_in.count("{") - s_in.count("}")
                                    k_after += 1
                                if inner_ok and d_if == 0:
                                    # Also skip optional `else { ... }`
                                    if k_after < len(lines) and lines[k_after].strip().startswith("else {"):
                                        d_el = 1
                                        k_after += 1
                                        while k_after < len(lines) and d_el > 0:
                                            if _fl_any_re.search(lines[k_after]) or "goto " in lines[k_after]:
                                                inner_ok = False
                                                break
                                            d_el += lines[k_after].count("{") - lines[k_after].count("}")
                                            k_after += 1
                                    elif end_f + 1 < k_after and k_after > 0 and lines[k_after - 1].strip() == "} else {":
                                        # If `else {` was on closing line
                                        inner_ok = False
                                    if inner_ok and _path_is_fl_dead(k_after):
                                        ok_dead = True
                            if ok_dead:
                                stats["fused_conditions"] += 1
                                fused_lines.append(f"{ind_if}if {new_cond} {tail_if}")
                                fi = end_f + 2
                                continue
        fused_lines.append(lines[fi])
        fi += 1
    lines = fused_lines

    lines = _g.close(lines)
    _g.open("do_while_loops", lines)
    # Pass 10b: `do-while` loop structuring (`L_loop:; <body 1..24 lines> if (cond) goto L_loop;`)
    label_refs = _recompute_label_refs(lines)
    if_goto_simple_re = re.compile(r"^(\s*)if\s*\((.+)\)\s*goto\s+(L_[0-9a-fA-F]+);\s*$")
    loop_lines: list[str] = []
    li = 0
    while li < len(lines):
        ml_top = _LABEL_RE.match(lines[li])
        if ml_top and label_refs.get(ml_top.group(1), 0) == 1:
            l_loop = ml_top.group(1)
            found_tail = -1
            depth = 0
            ok_loop = True
            for look in range(li + 1, min(len(lines), li + 26)):
                mig = if_goto_simple_re.match(lines[look])
                if mig and mig.group(3) == l_loop and depth == 0 and look > li + 1:
                    found_tail = look
                    break
                if _LABEL_RE.match(lines[look]):
                    ok_loop = False
                    break
                ls = lines[look].strip()
                if (
                    ls.startswith("goto ")
                    or ls.startswith("switch ")
                    or ls.startswith("case ")
                    or ls.startswith("default:")
                    or "goto " in ls
                    or inline_lbl_re.search(ls)
                    or brk_cont_re.search(ls)
                ):
                    ok_loop = False
                    break
                if depth == 0 and decl_start_re.match(lines[look]):
                    ok_loop = False
                    break
                depth += lines[look].count("{") - lines[look].count("}")
                if depth < 0:
                    ok_loop = False
                    break
            if ok_loop and found_tail != -1:
                mig = if_goto_simple_re.match(lines[found_tail])
                assert mig is not None
                ind_l, cond_l = mig.group(1), mig.group(2)
                stats["structured_loops"] += 1
                loop_lines.append(f"{ind_l}do {{")
                for bi in range(li + 1, found_tail):
                    loop_lines.append("    " + lines[bi] if lines[bi].strip() else lines[bi])
                loop_lines.append(f"{ind_l}}} while ({cond_l});")
                li = found_tail + 1
                continue
        loop_lines.append(lines[li])
        li += 1
    lines = loop_lines

    lines = _g.close(lines)
    _g.open("cast_cleanup", lines)
    # Pass 10c: Redundant casts, hex offset formatting, and double-paren cleanup
    cast_rd_re = re.compile(r"\bstatic_cast<(u?int(?:8|16|32|64)_t|float|double)>\((svm::rd<\1>\([^)]+\))\)")
    cast_u64_reg_re = re.compile(r"\bstatic_cast<uint64_t>\((r(?:ax|bx|cx|dx|si|di|bp|sp|[89]|1[0-5]))\)")
    off_cast_re = re.compile(r"\b(r(?:ax|bx|cx|dx|si|di|bp|sp|[89]|1[0-5]))\s*\+\s*static_cast<uint64_t>\((-?\d+)LL\)")
    dbl_paren_rd_re = re.compile(r"\b(svm::(?:rd|wr)<[^>]+>)\(\(([^()]+)\)\)")
    clean10_lines: list[str] = []
    for ln in lines:
        ln = cast_rd_re.sub(r"\2", ln)
        ln = cast_u64_reg_re.sub(r"\1", ln)
        def _fmt_off(mo: re.Match[str]) -> str:
            reg, val_s = mo.group(1), mo.group(2)
            v = int(val_s)
            if v == 0:
                return reg
            if v > 0:
                return f"{reg} + 0x{v:x}ULL" if v >= 16 else f"{reg} + {v}ULL"
            mv = -v
            return f"{reg} - 0x{mv:x}ULL" if mv >= 16 else f"{reg} - {mv}ULL"
        ln = off_cast_re.sub(_fmt_off, ln)
        ln = dbl_paren_rd_re.sub(r"\1(\2)", ln)
        clean10_lines.append(ln)
    lines = clean10_lines

    lines = _g.close(lines)
    # Pass 8 & Pass 3: Elide unused stack frames (`stk[]`/`rsp`/`a_stk*`) and unused local YMM/flags/regs
    hdr_idx = 0
    hdr_ret_type = "uint64_t"
    for idx, ln in enumerate(lines):
        m_h = _FUNC_HDR_RE.match(ln)
        if m_h:
            hdr_idx = idx
            hdr_ret_type = m_h.group(1)
            break
    body_start = 0
    for idx in range(hdr_idx, len(lines)):
        if "simulated return address slot at entry" in lines[idx]:
            body_start = idx + 1
            break
    if body_start == 0:
        for idx in range(hdr_idx, min(len(lines), hdr_idx + 12)):
            if "{" in lines[idx]:
                body_start = idx + 1
                break

    _g.open("stack_frame_elision", (lines, body_start))
    # Pass 8: Unused stack frame elision when `stk` and `rsp` are never needed after replacing pure `svm::rd<uint64_t>(rsp + ...)` tail-call forwards
    if body_start > 0:
        hdr_sig_text = "\n".join(lines[:body_start])
        stk_args_present = [f"a_stk{k}" for k in range(16) if re.search(rf"\ba_stk{k}\b", hdr_sig_text)]
        body_lines_p8 = lines[body_start:]
        can_check_p8 = not any(
            re.search(r"\b(?:stk|rbp\s*=\s*rsp)\b", bl)
            or (re.search(r"\brsp\b", bl) and (
                re.search(r"svm::wr<[^>]+>\([^;]*\brsp\b", bl)
                or (re.search(r"\brsp\s*[-+*&|^]?=", bl) and bl.strip() != "rsp += 8ULL;")
                or re.search(r"reinterpret_cast<[^>]+>\([^)]*\brsp\b", bl)
            ))
            for bl in body_lines_p8
        )
        if can_check_p8:
            cand_body: list[str] = []
            for bl in body_lines_p8:
                if bl.strip() == "rsp += 8ULL;":
                    continue
                def _sub_astk(ms: re.Match[str]) -> str:
                    off_v = int(ms.group(1))
                    if off_v >= 8 and off_v % 8 == 0:
                        k_idx = (off_v // 8) - 1
                        if f"a_stk{k_idx}" in stk_args_present:
                            return f"a_stk{k_idx}"
                    return ms.group(0)
                bl2 = re.sub(r"svm::rd<uint64_t>\(\s*rsp\s*\+\s*(?:(\d+)ULL|0x([0-9a-fA-F]+)ULL)\s*\)",
                             lambda m: (lambda ov: f"a_stk{(ov // 8) - 1}" if (ov >= 8 and ov % 8 == 0 and f"a_stk{(ov // 8) - 1}" in stk_args_present) else m.group(0))(int(m.group(2), 16) if m.group(2) else int(m.group(1))),
                             bl)
                cand_body.append(bl2)
            if not re.search(r"\b(?:rsp|stk)\b", "\n".join(cand_body)):
                stats["stack_frames_elided"] += 1
                new_pre: list[str] = []
                for pi in range(body_start):
                    pln = lines[pi]
                    ps = pln.strip()
                    if (
                        ps.startswith("alignas(") and "uint8_t stk[" in ps
                    ) or ps.startswith("uint64_t rsp = reinterpret_cast<uint64_t>(&stk[") or ps.startswith("svm::wr<uint64_t>(rsp") or "simulated return address slot at entry" in ps:
                        continue
                    if ps == "(void)stk; (void)rax; (void)rsp;":
                        new_pre.append("    (void)rax;")
                        continue
                    new_pre.append(pln)
                if stk_args_present:
                    new_pre.append("    " + " ".join(f"(void){s};" for s in stk_args_present))
                body_start = len(new_pre)
                lines = new_pre + cand_body

    lines, body_start = _g.close((lines, body_start))
    _g.open("unused_locals", lines)
    rest_text = "\n".join(lines[body_start:])

    unused_flags = {f for f in _FLAG_NAMES if not re.search(rf"\b{f}\b", rest_text)}
    unused_ymm = "ymm[" not in rest_text
    optional_regs = ("rbx", "rbp", "r10", "r11", "r12", "r13", "r14", "r15")
    unused_regs = {r for r in optional_regs if not re.search(rf"\b{r}\b", rest_text)}

    pruned_lines: list[str] = []
    for idx, ln in enumerate(lines):
        if idx < body_start:
            if unused_ymm and ln.strip() == "svm::Ymm ymm[16]{};":
                stats["unused_locals_pruned"] += 1
                hdr_sig = "\n".join(lines[:body_start])
                xmm_voids = [f"(void)a_xmm{k};" for k in range(8) if re.search(rf"\ba_xmm{k}\b", hdr_sig)]
                if xmm_voids:
                    pruned_lines.append("    " + " ".join(xmm_voids))
                continue
            if unused_ymm and re.match(r"^\s*ymm\[\d+\]\.lo\s*=", ln):
                stats["unused_locals_pruned"] += 1
                continue
            if unused_flags and ln.strip().startswith("bool fl_cf"):
                kept_fl = [f"bool fl_cf = false" if f == "fl_cf" else f"{f} = false" for f in (*_FLAG_NAMES, "fl_df") if f not in unused_flags]
                if not kept_fl:
                    stats["unused_locals_pruned"] += 1
                    continue
                if len(unused_flags) > 0:
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    ln = f"{indent}bool " + ", ".join(f"{f} = false" for f in (*_FLAG_NAMES, "fl_df") if f not in unused_flags) + ";"
                    stats["unused_locals_pruned"] += len(unused_flags)
            if unused_flags and ln.strip().startswith("(void)fl_cf;"):
                kept_voids = [f"(void){f};" for f in (*_FLAG_NAMES, "fl_df") if f not in unused_flags]
                if not kept_voids:
                    continue
                indent = ln[: len(ln) - len(ln.lstrip())]
                ln = indent + " ".join(kept_voids)
            if ln.strip() == "uint64_t rbx = 0, rbp = 0;":
                kr = [f"{r} = 0" for r in ("rbx", "rbp") if r not in unused_regs]
                if not kr:
                    stats["unused_locals_pruned"] += 2
                    continue
                if len(kr) == 1:
                    stats["unused_locals_pruned"] += 1
                    ln = ln[: len(ln) - len(ln.lstrip())] + f"uint64_t {kr[0]};"
            if ln.strip().startswith("uint64_t r10 = 0"):
                kr = [f"{r} = 0" for r in ("r10", "r11", "r12", "r13", "r14", "r15") if r not in unused_regs]
                if not kr:
                    stats["unused_locals_pruned"] += 6
                    continue
                if len(kr) < 6:
                    stats["unused_locals_pruned"] += 6 - len(kr)
                    ln = ln[: len(ln) - len(ln.lstrip())] + "uint64_t " + ", ".join(kr) + ";"
            if ln.strip().startswith("(void)rbx;"):
                kv = [f"(void){r};" for r in optional_regs if r not in unused_regs]
                if not kv:
                    continue
                ln = ln[: len(ln) - len(ln.lstrip())] + " ".join(kv)
        pruned_lines.append(ln)
    lines = pruned_lines

    lines = _g.close(lines)
    _g.open("musttail", lines)
    # Pass 11: SVM_MUSTTAIL on matching-signature indirect tail calls & inline symbolic callee comments
    if body_start > 0:
        hdr_sig_full = " ".join(lines[hdr_idx:body_start])
        paren_pos = hdr_sig_full.find("(")
        close_pos = hdr_sig_full.find(")", paren_pos + 1) if paren_pos != -1 else -1
        fn_arg_cnt = 0
        if paren_pos != -1 and close_pos > paren_pos:
            arg_slice = hdr_sig_full[paren_pos + 1 : close_pos].strip()
            fn_arg_cnt = len([a for a in arg_slice.split(",") if a.strip()]) if arg_slice and arg_slice != "void" else 0
    else:
        fn_arg_cnt = -1

    musttail_re = re.compile(r"^(\s*)return\s+reinterpret_cast<([^(]+)\(\s*(?:SVM_SYSV_ABI\s+)?\*\)\(([^)]*)\)>\((.+?)\)\(([^;]*)\);\s*$")
    callee_call_re = re.compile(r"\b(?:__)?svm_va_([0-9a-fA-F]{8})\(")
    p11_lines: list[str] = []
    for idx, ln in enumerate(lines):
        if idx >= body_start:
            mmt = musttail_re.match(ln)
            if mmt and fn_arg_cnt >= 0:
                t_ret = mmt.group(2).strip()
                t_args = [a for a in mmt.group(3).split(",") if a.strip()]
                tgt_e = mmt.group(4)
                call_e = mmt.group(5)
                if (
                    t_ret == hdr_ret_type
                    and len(t_args) == fn_arg_cnt
                    and "__svm_va_" not in tgt_e
                    and "stk[" not in ln
                    and "&stk" not in ln
                ):
                    ln = f"{mmt.group(1)}SVM_MUSTTAIL return reinterpret_cast<{mmt.group(2)}(SVM_SYSV_ABI *)({mmt.group(3)})>({tgt_e})({call_e});"
                    stats["musttail_annotated"] += 1
            if sym_map and "/*" not in ln and "svm_va_" in ln:
                mc = callee_call_re.search(ln)
                if mc:
                    cva = int(mc.group(1), 16)
                    if cva in sym_map and sym_map[cva].get("symbol"):
                        ln = f"{ln} /* {sym_map[cva]['symbol']} */"
        p11_lines.append(ln)
    lines = p11_lines

    lines = _g.close(lines)
    _g.open("symbol_comments", lines)
    # Pass 1 & 7: Prepend recovered class/method symbol & struct layout comments + inline field annotations
    if va is not None and sym_map and va in sym_map:
        rec = sym_map[va]
        header_comment = f"// Symbol: {rec.get('symbol', '')} | Role: {rec.get('role', '')} | Src: {rec.get('source', '')}"
        extra = [header_comment]
        fld_map: dict[int, str] = {}
        cls = rec.get("class_name", "")
        if rec.get("role") in ("vtable_slot", "ctor", "dtor") and struct_layouts and cls in struct_layouts:
            flds = struct_layouts[cls][:16]
            fld_str = ", ".join(f"+0x{f['offset']:x}:{f['kind']}" for f in flds[:8])
            extra.append(f"// Struct fields ({cls}* this in rdi): {fld_str}")
            fld_map = {int(f["offset"]): f["kind"] for f in struct_layouts[cls]}
        rdi_off_re = re.compile(r"\brdi\s*\+\s*(?:static_cast<uint64_t>\((\d+)LL\)|0x([0-9a-fA-F]+)ULL|(\d+)ULL)")
        out_lines: list[str] = []
        inserted = False
        for ln in lines:
            if not inserted and _FUNC_HDR_RE.match(ln):
                out_lines.extend(extra)
                inserted = True
            elif inserted and fld_map and "/*" not in ln and "rdi +" in ln:
                m_ro = rdi_off_re.search(ln)
                if m_ro:
                    off_v = int(m_ro.group(2), 16) if m_ro.group(2) else int(m_ro.group(1) or m_ro.group(3))
                    if off_v in fld_map:
                        ln = f"{ln} /* {cls}+0x{off_v:x}:{fld_map[off_v]} */"
            out_lines.append(ln)
        lines = out_lines

    lines = _g.close(lines)
    stats["lines_after"] = len(lines)
    return "\n".join(lines) + "\n", stats


def _is_real_definition(lines: list[str], start: int) -> bool:
    """Return True if lines[start..] begins a function definition (`{`), NOT a forward declaration (`;`)."""
    for k in range(start, min(len(lines), start + 14)):
        s = lines[k].strip()
        if "{" in s:
            return True
        if s.endswith(";"):
            return False
    return False


_FUNC_STATS = (
    "dead_flags_removed", "unused_locals_pruned", "fallthrough_gotos_removed", "dead_labels_removed", "structured_ifs",
    "structured_if_else", "structured_loops", "fused_conditions", "stack_frames_elided", "musttail_annotated",
    "folded_identities", "lines_before", "lines_after",
)
_DIV8_ASM = (
    ('__asm__("divb %[d]" : "+&a"(_ax) : [d] "q"(_dv) : "cc");', "_ax = svm::udiv8(_ax, _dv);"),
    ('__asm__("idivb %[d]" : "+&a"(_ax) : [d] "q"(_dv) : "cc");',
     "_ax = svm::sdiv8(static_cast<int16_t>(_ax), static_cast<int8_t>(_dv));"),
)


def _div8(ln: str) -> str:
    for a, b in _DIV8_ASM:
        if a in ln:
            ln = ln.replace(a, b)
    return ln


def shard_function_spans(lines: list[str]) -> list[tuple[int, int, int]]:
    """(va, first line, last line) of each svm_va_X definition in a shard, as deobfuscate_shard_cpp splits them."""
    spans = []
    i, n = 0, len(lines)
    while i < n:
        m = _FUNC_HDR_RE.match(lines[i])
        if m and _is_real_definition(lines, i):
            j = i + 1
            while j < n and not lines[j].startswith("}"):
                j += 1
            if j < n:
                spans.append((int(m.group(2), 16), i, j))
                i = j + 1
                continue
        i += 1
    return spans


def deobfuscate_shard_cpp(
    shard_text: str,
    sym_map: dict[int, dict[str, Any]] | None = None,
    struct_layouts: dict[str, list[dict[str, Any]]] | None = None,
    direct_callee_map: dict[int, tuple[str, str, int]] | None = None,
    disabled_by_va: dict[int, frozenset[str]] | None = None,
    applied_by_va: dict[int, list[str]] | None = None,
) -> tuple[str, dict[str, int]]:
    """Apply the passes to every function in a multi-function shard .cpp file.

    `disabled_by_va`: passes to skip per function (ALL_PASSES leaves a function exactly as lifted).
    `applied_by_va`: if given, receives each function's passes that changed its text."""
    disabled_by_va = disabled_by_va or {}
    agg = {k: 0 for k in _FUNC_STATS}
    agg["direct_callees_fused"] = 0
    agg["functions_processed"] = 0
    lines = shard_text.splitlines()
    spans = shard_function_spans(lines)

    # Direct C++ callee fusion: which declared callees may be renamed (never conflicting with a definition here).
    fuse_vas: dict[int, str] = {}
    _t = _T.try_get_target()
    rt2_names = tuple(f"__svm_va_{v:08x}(" for v in (_t.returns_twice_vas if _t else ()))
    if direct_callee_map:
        in_shard_sigs: dict[int, tuple[str, int]] = {}
        for f_va, si, _ej in spans:
            sj = si
            while sj < len(lines) and "{" not in lines[sj]:
                sj += 1
            hdr_join = " ".join(lines[si : sj + 1])
            p0 = hdr_join.find("(")
            p1 = hdr_join.find(")", p0 + 1) if p0 != -1 else -1
            args = hdr_join[p0 + 1 : p1].strip() if (p0 != -1 and p1 > p0) else ""
            in_shard_sigs[f_va] = (_FUNC_HDR_RE.match(lines[si]).group(1), len([a for a in args.split(",") if a.strip()]) if args and args != "void" else 0)
        for ln in lines:
            md = _EXTERN_CALLEE_DECL_RE.match(ln)
            if not md:
                continue
            d_rt, d_va, d_args = md.group(1), int(md.group(2), 16), md.group(3).strip()
            d_na = len([a for a in d_args.split(",") if a.strip()]) if d_args and d_args != "void" else 0
            tgt = direct_callee_map.get(d_va)
            if tgt is not None:
                t_sym, t_rt, t_na = tgt
                if d_rt == t_rt and d_na == t_na:
                    if d_va not in in_shard_sigs or (in_shard_sigs[d_va] == (t_rt, t_na) and t_sym == f"svm_va_{d_va:08x}"):
                        fuse_vas[d_va] = t_sym
    fused_pat = re.compile(r"\b__svm_va_(" + "|".join(f"{v:08x}" for v in sorted(fuse_vas)) + r")\b") if fuse_vas else None

    def fuse(text: str) -> tuple[str, int]:
        if fused_pat is None:
            return text, 0
        return fused_pat.subn(lambda m: fuse_vas[int(m.group(1), 16)], text)

    out_lines: list[str] = []
    orig_decl_at: dict[int, tuple[int, str]] = {}  # fused callee -> (index in out_lines, original declaration)
    span_at = {si: (va, ej) for va, si, ej in spans}
    i = 0
    while i < len(lines):
        if i in span_at:
            fva, j = span_at[i]
            dis = disabled_by_va.get(fva, frozenset())
            fn_src = "\n".join(lines[i : j + 1]) + "\n"
            app: list[str] = []
            if "direct_callee_fusion" not in dis:
                fn_src, n_rep = fuse(fn_src)
                agg["direct_callees_fused"] += n_rep
                if n_rep:
                    app.append("direct_callee_fusion")
            if "div8_helpers" not in dis:
                d8 = "\n".join(_div8(x) for x in fn_src.split("\n"))
                if d8 != fn_src:
                    app.append("div8_helpers")
                fn_src = d8
            deob_fn, st = deobfuscate_function_cpp(fn_src, va=fva, sym_map=sym_map, struct_layouts=struct_layouts,
                                                   disabled=dis, applied=app)
            if applied_by_va is not None:
                applied_by_va[fva] = app
            out_lines.extend(deob_fn.splitlines())
            for k in _FUNC_STATS:
                agg[k] += st[k]
            agg["functions_processed"] += 1
            i = j + 1
            continue
        ln = lines[i]
        if rt2_names and any(nm in ln for nm in rt2_names) and "returns_twice" not in ln and ln.lstrip().startswith('extern "C"') and ln.rstrip().endswith(";"):
            ln = ln.rstrip()[:-1] + " __attribute__((returns_twice));"
        md = _EXTERN_CALLEE_DECL_RE.match(ln)
        if md and int(md.group(2), 16) in fuse_vas:
            orig_decl_at[int(md.group(2), 16)] = (len(out_lines), ln)
        ln, n_rep = fuse(ln)
        agg["direct_callees_fused"] += n_rep
        out_lines.append(_div8(ln))
        i += 1

    # A function that kept a `__svm_va_X` call (fusion disabled for it) still needs X's original declaration.
    if orig_decl_at:
        body = "\n".join(out_lines)
        keep = {va for va in orig_decl_at if f"__svm_va_{va:08x}(" in body.replace(orig_decl_at[va][1], "")}
        for va in sorted(keep, key=lambda v: -orig_decl_at[v][0]):
            idx, decl = orig_decl_at[va]
            out_lines.insert(idx + 1, decl)
    return "\n".join(out_lines) + ("\n" if shard_text.endswith("\n") or out_lines else ""), agg


_W_ELF: bytes | None = None
_W_SB: SysvSandboxClient | None = None
_W_SYMS: tuple[dict[int, dict[str, Any]], dict[str, list[dict[str, Any]]]] | None = None


def _init_verify_worker() -> None:
    global _W_ELF, _W_SB, _W_SYMS
    _W_ELF = _T.elf_path().read_bytes()
    _W_SB = SysvSandboxClient()
    _W_SB.__enter__()
    _W_SYMS = _load_recovered_syms()


def _verify_one_func(task: tuple[int, int]) -> dict[str, Any]:
    va, sz = task
    assert _W_ELF is not None and _W_SB is not None and _W_SYMS is not None
    sym_map, struct_layouts = _W_SYMS
    fo = _elf_va_to_off(va)
    if fo is None or fo + sz > len(_W_ELF):
        return {"va": va, "status": "skip_bad_off"}
    code = _W_ELF[fo : fo + sz]
    sym = f"svm_va_{va:08x}"
    lr = lift_function(va, code, symbol=sym, elf_bytes=_W_ELF, va_to_off_fn=_elf_va_to_off)
    if not lr.ok:
        return {"va": va, "status": "skip_lift"}

    deob_cpp, st = deobfuscate_function_cpp(lr.cpp_code, va=va, sym_map=sym_map, struct_layouts=struct_layouts)
    ok, obj_bytes, err = compile_sysv_obj(deob_cpp)
    if not ok:
        return {"va": va, "status": "compile_fail", "err": err[:200], "stats": st}

    heap_base = int(_W_SB.init_info["heap_base"], 16)
    tls_fs = int(_W_SB.init_info["tls_fs"], 16)
    node0, node1, node2 = heap_base + K_NODE0_OFF, heap_base + K_NODE1_OFF, heap_base + K_NODE2_OFF
    seeds = extract_sysv_seeds(va, code, _W_ELF, _elf_va_to_off)
    seeds.xmm_ret_callees = {
        int(m.group(1), 16)
        for m in re.finditer(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?__m128\s+__svm_va_([0-9a-fA-F]{8})\(', lr.cpp_code)
    }
    seeds.xmm2_ret_callees = {
        int(m.group(1), 16)
        for m in re.finditer(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?svm::RetXmm2\s+__svm_va_([0-9a-fA-F]{8})\(', lr.cpp_code)
    }
    ext_calls = [t for t in lr.extern_calls if t != va]
    mocks, mock_map, extra_vtbl = build_sysv_mocks(
        ext_calls, seeds, heap_base, _W_ELF, _elf_va_to_off, lr.caller_arg_masks,
    )
    rel = parse_and_relocate_elf_obj(obj_bytes, mock_map=mock_map)
    if sym not in rel.symbols:
        return {"va": va, "status": "reloc_fail", "stats": st}
    cand_va = rel.symbols[sym]
    _W_SB.load_relocated_obj(rel)

    cases = materialize_sysv_cases(
        va, seeds, heap_base, tls_fs, extra_vtbl, n_cases=16,
        elf_bytes=_W_ELF, va_to_off_fn=_elf_va_to_off,
    )
    orig_va = K_IMAGE_BASE + va
    passed_cases = 0
    for c in cases:
        res_st, _c, _m, res, _att = _run_case_with_repair(
            c, va, orig_va, cand_va, lr, _W_SB, mocks, seeds,
            heap_base, tls_fs, _W_ELF, extra_vtbl, node0, node1, node2,
            max_repairs=6, func_size=sz,
        )
        if res_st == "diff_fail" and str(res.get("reason")) in ("cand_timeout", "orig_timeout"):
            res_st, _c, _m, res, _att = _run_case_with_repair(
                c, va, orig_va, cand_va, lr, _W_SB, mocks, seeds,
                heap_base, tls_fs, _W_ELF, extra_vtbl, node0, node1, node2,
                max_repairs=6, func_size=sz,
            )
        if res_st == "diff_fail":
            # Distinguish pre-existing seed/lifter mismatch vs regression introduced by de-obfuscation
            raw_ok, raw_obj, _ = compile_sysv_obj(lr.cpp_code)
            raw_match = True
            if raw_ok:
                raw_rel = parse_and_relocate_elf_obj(raw_obj, mock_map=mock_map)
                _W_SB.load_relocated_obj(raw_rel)
                raw_st, _, _, _, _ = _run_case_with_repair(
                    c, va, orig_va, raw_rel.symbols[sym], lr, _W_SB, mocks, seeds,
                    heap_base, tls_fs, _W_ELF, extra_vtbl, node0, node1, node2,
                    max_repairs=6, func_size=sz,
                )
                raw_match = (raw_st != "diff_fail")
            return {
                "va": va,
                "status": "diff_fail" if raw_match else "skip_raw_diff",
                "reason": str(res.get("reason")),
                "stats": st,
            }
        if res_st == "ok":
            passed_cases += 1

    if passed_cases == 0:
        return {"va": va, "status": "skip_all_faulted", "stats": st}
    return {"va": va, "status": "pass", "cases": passed_cases, "stats": st}


def main() -> None:
    ap = argparse.ArgumentParser(description="Equivalence-verified de-obfuscation for lifted C++20 shards")
    ap.add_argument("--verify-sample", type=int, default=500, help="Number of stratified verified functions to verify")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.monotonic()
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    # Prefer functions in diff_sysv with 16 <= size <= 1024 across diverse subsystems (mix of leaves and calls)
    pool = conn.execute(
        """
        SELECT f.va, f.size FROM functions f
        WHERE f.status = 'diff_sysv' AND f.size >= 16 AND f.size <= 1024
        ORDER BY (f.va * 2654435761) & 0xFFFFFFFF
        LIMIT ?
        """,
        (args.verify_sample * 2,),
    ).fetchall()
    conn.close()

    ensure_runtime_pch()
    print(f"[deobfuscate] Verifying up to {args.verify_sample} de-obfuscated functions across {args.workers} workers...", flush=True)
    passed = 0
    diff_fails = 0
    compile_fails = 0
    skipped = 0
    tot_dead_flags = 0
    tot_unused_locals = 0
    tot_ft_gotos = 0
    tot_dead_labels = 0
    tot_struct_ifs = 0
    tot_struct_if_else = 0
    tot_struct_loops = 0
    tot_fused_conds = 0
    tot_stk_elided = 0
    tot_musttail = 0
    tot_folded = 0
    tot_lines_before = 0
    tot_lines_after = 0
    sample_failures: list[dict] = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_verify_worker) as ex:
        futs = [ex.submit(_verify_one_func, item) for item in pool]
        for fut in as_completed(futs):
            r = fut.result()
            st = r["status"]
            if st == "pass":
                passed += 1
                s = r["stats"]
                tot_dead_flags += s["dead_flags_removed"]
                tot_unused_locals += s["unused_locals_pruned"]
                tot_ft_gotos += s["fallthrough_gotos_removed"]
                tot_dead_labels += s["dead_labels_removed"]
                tot_struct_ifs += s["structured_ifs"]
                tot_struct_if_else += s["structured_if_else"]
                tot_struct_loops += s["structured_loops"]
                tot_fused_conds += s["fused_conditions"]
                tot_stk_elided += s["stack_frames_elided"]
                tot_musttail += s["musttail_annotated"]
                tot_folded += s["folded_identities"]
                tot_lines_before += s["lines_before"]
                tot_lines_after += s["lines_after"]
            elif st == "diff_fail":
                diff_fails += 1
                sample_failures.append(r)
            elif st in ("compile_fail", "reloc_fail"):
                compile_fails += 1
                sample_failures.append(r)
            else:
                skipped += 1
            if passed + diff_fails + compile_fails >= args.verify_sample:
                for rem in futs:
                    rem.cancel()
                break

    evaluated = passed + diff_fails + compile_fails
    pass_rate = (100.0 * passed / evaluated) if evaluated > 0 else 0.0
    line_red = (100.0 * (tot_lines_before - tot_lines_after) / max(1, tot_lines_before))
    report = {
        "evaluated": evaluated,
        "passed": passed,
        "diff_fails": diff_fails,
        "compile_fails": compile_fails,
        "skipped": skipped,
        "pass_rate_pct": round(pass_rate, 3),
        "dead_flags_removed": tot_dead_flags,
        "unused_locals_pruned": tot_unused_locals,
        "fallthrough_gotos_removed": tot_ft_gotos,
        "dead_labels_removed": tot_dead_labels,
        "structured_ifs": tot_struct_ifs,
        "structured_if_else": tot_struct_if_else,
        "structured_loops": tot_struct_loops,
        "fused_conditions": tot_fused_conds,
        "stack_frames_elided": tot_stk_elided,
        "musttail_annotated": tot_musttail,
        "folded_identities": tot_folded,
        "lines_before": tot_lines_before,
        "lines_after": tot_lines_after,
        "line_reduction_pct": round(line_red, 2),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "sample_failures": sample_failures[:10],
    }
    report_path = _T.reports_dir() / "deobfuscation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[deobfuscate] Complete in {report['elapsed_sec']:.1f}s: "
        f"{passed}/{evaluated} passed ({pass_rate:.2f}%), diff_fails={diff_fails}, compile_fails={compile_fails}, "
        f"dead_flags={tot_dead_flags:,}, unused_locals={tot_unused_locals:,}, dead_labels={tot_dead_labels:,}, "
        f"struct_ifs={tot_struct_ifs:,}, if_else={tot_struct_if_else:,}, loops={tot_struct_loops:,}, "
        f"fused_conds={tot_fused_conds:,}, stk_elided={tot_stk_elided:,}, musttail={tot_musttail:,}, "
        f"folded={tot_folded:,}, lines_reduced={line_red:.2f}% ({tot_lines_before:,} -> {tot_lines_after:,})",
        flush=True,
    )
    if diff_fails > 0 or compile_fails > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
