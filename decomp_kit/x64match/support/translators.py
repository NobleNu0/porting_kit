"""x64match.support.translators (auto-extracted & refactored support layer)."""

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


# --- from phase5_cfg_lifter.py:_is_dead_vptest_flag_mut ---
def _is_dead_vptest_flag_mut(src_txt: str, line_end: int, line_txt: str, am_target: str) -> bool:
    if (
        "x64match::phase5_dag::Flags{" not in line_txt
        or "testc_" not in line_txt
        or "testz_" not in line_txt
    ):
        return False
    tail = src_txt[line_end : line_end + 400]
    idx_fl = tail.find("fl =")
    if idx_fl != -1:
        nl = tail.find("\n", idx_fl)
        tail = tail[: (nl if nl != -1 else len(tail))]
    end_fn = tail.find("\n}\n")
    if end_fn != -1:
        tail = tail[:end_fn]
    ccs = re.findall(r"x64match::phase5_dag::(cc_[a-z]+)\(fl\)", tail)
    reads_cf = "fl.cf" in tail
    reads_zf = "fl.zf" in tail
    if ", static_" in am_target:
        return (not reads_cf) and (reads_zf or (bool(ccs) and all(c in ("cc_e", "cc_ne") for c in ccs)))
    if ", 0, 0, 0" in am_target:
        return (not reads_zf) and (reads_cf or (bool(ccs) and all(c in ("cc_b", "cc_ae") for c in ccs)))
    return False


# --- from phase5_cfg_lifter.py:_is_dead_tzcnt_flag_mut ---
def _is_dead_tzcnt_flag_mut(src_txt: str, line_end: int, line_txt: str, am_target: str) -> bool:
    if ("tzcnt_x(" not in line_txt and "lzcnt_x(" not in line_txt) or "fl.zf =" not in line_txt or "res == 0" not in am_target:
        return False
    tail = src_txt[line_end : line_end + 400]
    idx_fl = tail.find("fl =")
    if idx_fl != -1:
        nl = tail.find("\n", idx_fl)
        tail = tail[: (nl if nl != -1 else len(tail))]
    end_fn = tail.find("\n}\n")
    if end_fn != -1:
        tail = tail[:end_fn]
    ccs = re.findall(r"x64match::phase5_dag::(cc_[a-z]+)\(fl\)", tail)
    return ("fl.zf" not in tail) and not any(c in ("cc_e", "cc_ne", "cc_be", "cc_a", "cc_le", "cc_g") for c in ccs)


# --- from phase5_cfg_v10_lifter.py:check_v10_hygiene ---
def resolve_chunk_src_path(src_path_s: str, manifest_path: Path | None = None, db_path: Path | None = None) -> Path:
    p = Path(src_path_s)
    if p.is_absolute():
        return p
    cands: list[Path] = []
    if manifest_path is not None:
        mp = Path(manifest_path).resolve()
        cands.extend([mp.parent / p, mp.parent.parent / p])
    if db_path is not None:
        dp = Path(db_path).resolve()
        cands.extend([dp.parent / p, dp.parent.parent / p])
    cfg = get_active_config()
    if cfg is not None:
        cands.append(cfg.db_path.parent.parent / p)
    cands.append(Path.cwd() / p)
    for c in cands:
        if c.exists():
            return c
    return cands[0]


def check_v10_hygiene(manifest: dict[str, Any], manifest_path: Path | None = None, db_path: Path | None = None) -> list[Path]:
    checked: list[Path] = []
    assert _v7_header_path().exists(), f"Missing header: {_v7_header_path()}"
    assert _v9_header_path().exists(), f"Missing header: {_v9_header_path()}"
    for ch in manifest["chunks"]:
        sp = resolve_chunk_src_path(ch["src_path"], manifest_path=manifest_path, db_path=db_path)
        assert sp.exists(), f"Missing V10 chunk: {sp}"
        txt = sp.read_text(encoding="utf-8")
        assert "#include <x64match/v9_common.hpp>" in txt, f"{sp}: missing v9_common.hpp"
        assert not re.findall(r'#include\s+"[^"]+"', txt), f"{sp}: forbidden local include"
        assert not re.findall(r"\b(?:__asm__|asm)\s*(?:volatile)?\s*\(", txt), f"{sp}: forbidden inline asm"
        assert not re.findall(r"\b0x14[0-9a-fA-F]{7}\b", txt), f"{sp}: forbidden 0x14xxxxxxx address"
        assert "__JTBL_ARM_" not in txt, f"{sp}: unstripped __JTBL_ARM__ marker"
        checked.append(sp)
    return checked


# --- from phase5_cfg_v10_lifter.py:_collect_v10_exclusions ---
def _collect_v10_exclusions(db_path: Path, exclude_manifests: list[Path], self_manifest: Path) -> set[int]:
    excl = _collect_external_excludes(db_path, exclude_self_manifest=self_manifest)
    self_res = self_manifest.resolve()
    for ep in exclude_manifests:
        p = _resolve_root_path(ep)
        if not p.exists() or p.resolve() == self_res:
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        for ch in m.get("chunks", []):
            for fn in ch.get("funcs", []):
                excl.add(int(fn["rva"], 16))
    return excl


# --- from phase5_cfg_v10_lifter.py:_collect_v10_predirty_vas ---
def _collect_v10_predirty_vas(rec: dict[str, Any], pe: PeContext) -> list[int]:
    vas = [pe.image_base + int(g[0]) for g in (rec.get("written_globals") or [])]
    vas.extend(pe.image_base + int(g[0]) for g in (rec.get("read_globals") or []))
    return vas


# --- from phase5_cfg_v12_lifter.py:_rss_mb ---
def _rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(raw / div, 1)


# --- from phase5_cfg_v12_lifter.py:_merge_clobber_id ---
def _merge_clobber_id(cands: list[int | None], allow_keep: bool) -> int | None:
    if not allow_keep:
        return None
    nz = {v for v in cands if v is not None}
    if len(nz) == 1:
        return next(iter(nz))
    return None


# --- from phase5_cfg_v13_lifter.py:_is_flags_preserving_mnem ---
def _is_flags_preserving_mnem(m: str) -> bool:
    if m in _FLAGS_CLOBBERING_SIMD or m == "popcnt" or m.startswith("lock "):
        return False
    if m in _FLAGS_PRESERVING_EXACT:
        return True
    if m.startswith(("cmov", "set")):
        return True
    if m.startswith(("v", "cvt", "mov", "padd", "psub", "pmul", "pand", "por", "pxor",
                     "pmax", "pmin", "pcmp", "pshuf", "psign", "psll", "psra", "psrl",
                     "psad", "punpck", "pack", "pinsr", "pextr", "pblend", "pmov",
                     "phadd", "phsub", "pavg", "pmadd", "blend", "round", "dp")):
        return True
    if m.endswith(("ps", "pd", "ss", "sd")) and m not in ("add", "sub", "mul", "div"):
        return True
    return False


# --- from phase5_cfg_v13_lifter.py:_expand_true_cc_facts ---
def _expand_true_cc_facts(cc: str) -> frozenset[tuple[str, bool]]:
    facts: set[tuple[str, bool]] = {(cc, True), (_NEG_CC[cc], False)}
    if cc == "a":
        facts.update({("ae", True), ("b", False), ("ne", True), ("e", False)})
    elif cc == "b":
        facts.update({("be", True), ("a", False)})
    elif cc == "e":
        facts.update({("be", True), ("a", False), ("le", True), ("g", False)})
    elif cc == "g":
        facts.update({("ge", True), ("l", False), ("ne", True), ("e", False)})
    elif cc == "l":
        facts.update({("le", True), ("g", False)})
    return frozenset(facts)


# --- from phase5_cfg_v13_lifter.py:_prune_same_flags_dead_edges_v13 ---
def _prune_same_flags_dead_edges_v13(
    blocks: list[BasicBlock],
    entry_rva: int,
    trap_edges_list: list[int],
) -> list[int]:
    """Identify mathematically dead JCC edges after EFLAGS-preserving blocks."""
    pe_sorted = sorted(blocks, key=lambda b: b.start_rva)
    bb_by_rva = {bb.start_rva: bb for bb in pe_sorted}
    br_idx_by_bstart: dict[int, int] = {}
    br_i = 0
    for bb in pe_sorted:
        if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
            br_idx_by_bstart[bb.start_rva] = br_i
            br_i += 1
    if not br_idx_by_bstart:
        return trap_edges_list

    blk_preserves: dict[int, bool] = {}
    in_edges: dict[int, list[tuple[int, bool | None]]] = {sr: [] for sr in bb_by_rva}
    for bb in pe_sorted:
        insns = bb.insns
        if not insns:
            blk_preserves[bb.start_rva] = True
            for s in bb.succs:
                if s in in_edges:
                    in_edges[s].append((bb.start_rva, None))
            continue
        last_m = insns[-1].mnemonic
        if last_m in JCC_MAP:
            blk_preserves[bb.start_rva] = all(_is_flags_preserving_mnem(x.mnemonic) for x in insns[:-1])
            if len(bb.succs) == 2:
                if bb.succs[0] in in_edges:
                    in_edges[bb.succs[0]].append((bb.start_rva, True))
                if bb.succs[1] in in_edges:
                    in_edges[bb.succs[1]].append((bb.start_rva, False))
            elif len(bb.succs) == 1 and bb.succs[0] in in_edges:
                in_edges[bb.succs[0]].append((bb.start_rva, False))
        else:
            blk_preserves[bb.start_rva] = all(_is_flags_preserving_mnem(x.mnemonic) for x in insns)
            for s in bb.succs:
                if s in in_edges:
                    in_edges[s].append((bb.start_rva, None))

    entry_facts: dict[int, frozenset[tuple[str, bool]] | None] = {sr: None for sr in bb_by_rva}
    entry_facts[entry_rva] = frozenset()

    changed = True
    while changed:
        changed = False
        for bb in pe_sorted:
            sr = bb.start_rva
            if sr == entry_rva:
                continue
            inc_sets: list[frozenset[tuple[str, bool]]] = []
            for pred_sr, taken_edge in in_edges[sr]:
                pf = entry_facts[pred_sr]
                if pf is None:
                    continue
                out_base = pf if blk_preserves[pred_sr] else frozenset()
                if taken_edge is not None:
                    pred_cc = JCC_MAP[bb_by_rva[pred_sr].insns[-1].mnemonic]
                    eff_cc = pred_cc if taken_edge else _NEG_CC[pred_cc]
                    ef = out_base | _expand_true_cc_facts(eff_cc)
                else:
                    ef = out_base
                inc_sets.append(ef)
            if not inc_sets:
                continue
            joined = inc_sets[0]
            for s in inc_sets[1:]:
                joined = joined & s
            if entry_facts[sr] != joined:
                entry_facts[sr] = joined
                changed = True

    trap_set = set(trap_edges_list)
    for bb in pe_sorted:
        if bb.start_rva not in br_idx_by_bstart:
            continue
        ef = entry_facts.get(bb.start_rva)
        if not ef or not blk_preserves[bb.start_rva]:
            continue
        cur_cc = JCC_MAP[bb.insns[-1].mnemonic]
        bidx = br_idx_by_bstart[bb.start_rva]
        if (cur_cc, True) in ef:
            trap_set.add(bidx * 2)
        if len(bb.succs) == 2 and (cur_cc, False) in ef:
            trap_set.add(bidx * 2 + 1)
    return sorted(trap_set)


# --- from phase5_cfg_v13_lifter.py:_filter_swisstable_dead_skip_empty_v13 ---
def _filter_swisstable_dead_skip_empty_v13(
    blocks: list[BasicBlock],
    loop_scc_groups: list[list[int]],
    trap_edges_list: list[int],
) -> tuple[list[list[int]], list[int]]:
    """Mark dead SwissTable inlined `iterator::skip_empty()` jo/jno 2-branch loops as trap edges."""
    if not loop_scc_groups:
        return loop_scc_groups, trap_edges_list

    all_mnems: set[str] = set()
    has_and_7f = False
    pe_sorted = sorted(blocks, key=lambda b: b.start_rva)
    bb_by_rva = {bb.start_rva: bb for bb in pe_sorted}
    bb_by_br: dict[int, BasicBlock] = {}
    preds_by_rva: dict[int, list[int]] = {bb.start_rva: [] for bb in pe_sorted}
    br_i = 0
    for bb in pe_sorted:
        for sr in bb.succs:
            if sr in preds_by_rva:
                preds_by_rva[sr].append(bb.start_rva)
        for ins in bb.insns:
            all_mnems.add(ins.mnemonic)
            if ins.mnemonic == "and" and len(ins.operands) == 2 and ins.operands[1].type == X86_OP_IMM:
                if (int(ins.operands[1].imm) & 0xFF) == 0x7F:
                    has_and_7f = True
        if bb.insns and bb.insns[-1].mnemonic in JCC_MAP:
            bb_by_br[br_i] = bb
            br_i += 1

    if not has_and_7f or not (all_mnems & {"vpsignb", "vpcmpeqb", "pcmpeqb"}) or not (all_mnems & {"vpmovmskb", "pmovmskb"}):
        return loop_scc_groups, trap_edges_list

    def _is_zero_gpr(ins: Any, canon_g: str) -> bool:
        m = ins.mnemonic
        ops = ins.operands
        if m == "xor" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
            r0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            r1 = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
            return r0 == canon_g and r1 == canon_g and ops[0].size in (4, 8)
        if m == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
            r0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            return r0 == canon_g and int(ops[1].imm) == 0 and ops[0].size in (4, 8)
        return False

    new_lgs: list[list[int]] = []
    trap_set = set(trap_edges_list)
    for grp in loop_scc_groups:
        if len(grp) != 2:
            new_lgs.append(grp)
            continue
        b0_idx, b1_idx = grp[0], grp[1]
        bb0 = bb_by_br.get(b0_idx)
        bb1 = bb_by_br.get(b1_idx)
        if bb0 is None or bb1 is None:
            new_lgs.append(grp)
            continue
        matched_dead = False
        for (c_idx, b_chk), (i_idx, b_inc) in (((b0_idx, bb0), (b1_idx, bb1)), ((b1_idx, bb1), (b0_idx, bb0))):
            if not b_chk.insns or not b_inc.insns or len(b_chk.succs) != 2 or len(b_inc.succs) != 2:
                continue
            jm_c = b_chk.insns[-1].mnemonic
            if jm_c not in ("jo", "jno"):
                continue
            dead_taken = (jm_c == "jo")
            if (b_chk.succs[0] if dead_taken else b_chk.succs[1]) != b_inc.start_rva:
                continue
            if b_inc.insns[-1].mnemonic != "jne" or b_inc.succs[0] != b_chk.start_rva:
                continue
            has_inc = any(
                x.mnemonic == "inc" or (x.mnemonic == "add" and len(x.operands) == 2 and x.operands[1].type == X86_OP_IMM and int(x.operands[1].imm) == 1)
                for x in b_inc.insns[:-1]
            )
            has_cmp_inc = any(x.mnemonic == "cmp" for x in b_inc.insns[:-1])
            if not (has_inc and has_cmp_inc):
                continue

            cmp_reg_canon: str | None = None
            cmp_pos = -1
            for ii in range(len(b_chk.insns) - 2, max(-1, len(b_chk.insns) - 4), -1):
                ins_c = b_chk.insns[ii]
                if ins_c.mnemonic == "cmp" and len(ins_c.operands) == 2:
                    op0, op1 = ins_c.operands[0], ins_c.operands[1]
                    if op0.type == X86_OP_REG and op0.size == 1 and op1.type == X86_OP_MEM and op1.size == 1:
                        cmp_reg_canon = GPR_TABLE.get(ins_c.reg_name(op0.reg), ("",))[0]
                        cmp_pos = ii
                        break
            if not cmp_reg_canon:
                continue

            non_loop_preds = [pr for pr in preds_by_rva.get(b_chk.start_rva, []) if pr != b_inc.start_rva]
            if len(non_loop_preds) != 1:
                continue
            p_bb = bb_by_rva[non_loop_preds[0]]
            zeroed_ok = any(_is_zero_gpr(x, cmp_reg_canon) for x in b_chk.insns[:cmp_pos]) or any(
                _is_zero_gpr(x, cmp_reg_canon) for x in p_bb.insns
            )
            if not zeroed_ok:
                continue

            # Walk ancestors up to 4 hops from b_chk (via non_loop_preds) verifying tzcnt + shl 4 + or with no inc
            anc_q: deque[tuple[int, int]] = deque([(p_bb.start_rva, 0)])
            vis_a: set[int] = {b_chk.start_rva, b_inc.start_rva}
            saw_tzcnt = False
            saw_shl4 = False
            saw_or = False
            saw_bad_inc = False
            while anc_q:
                arva, dep = anc_q.popleft()
                if arva in vis_a:
                    continue
                vis_a.add(arva)
                abb = bb_by_rva.get(arva)
                if abb is None:
                    continue
                for ax in abb.insns:
                    am = ax.mnemonic
                    if am in ("tzcnt", "bsf"):
                        saw_tzcnt = True
                    elif am == "shl" and len(ax.operands) == 2 and ax.operands[1].type == X86_OP_IMM and int(ax.operands[1].imm) == 4:
                        saw_shl4 = True
                    elif am == "or":
                        saw_or = True
                    elif am == "inc" and saw_or:
                        # inc on slot before first check would invalidate direct tzcnt proof
                        pass
                if dep < 3:
                    for p2 in preds_by_rva.get(arva, []):
                        if p2 not in vis_a:
                            anc_q.append((p2, dep + 1))

            if saw_tzcnt and saw_shl4 and saw_or and not saw_bad_inc:
                trap_set.add(c_idx * 2 + (1 if dead_taken else 0))
                trap_set.add(i_idx * 2)
                trap_set.add(i_idx * 2 + 1)
                matched_dead = True
                break
        if not matched_dead:
            new_lgs.append(grp)
    return new_lgs, sorted(trap_set)


# --- from phase5_cfg_v5_lifter.py:_render_v5_cpp ---
def _render_v5_cpp(
    df: DagLiftedFunc,
    ext_callees: dict[int, tuple[tuple[str, ...], bool]],
    *,
    cov_probe: bool = False,
) -> str:
    cpp_fn = render_dag_cpp(df, ext_callees, cov_probe=False)
    cpp_fn = cpp_fn.replace("x64match::phase5_dag::write_lo8(", "x64match::phase5_v5::write_lo8(")
    if "f128" in df.param_kinds:
        cpp_fn = cpp_fn.replace(f" {df.symbol}(", f" __vectorcall {df.symbol}(", 1)
    if cov_probe:
        br_idx = 0
        new_lines: list[str] = []
        for ln in cpp_fn.splitlines():
            m_if = _CFG_COV_IF_RE.match(ln)
            if m_if and br_idx < (V5_COV_BYTES // 2):
                ln = (
                    f"    {{ const bool _bc = {m_if.group(1)}; "
                    f"*reinterpret_cast<volatile uint8_t*>(static_cast<uintptr_t>({get_cov_va()}ULL + {br_idx * 2}ULL + (_bc ? 1ULL : 0ULL))) = 1U; "
                    f"if (_bc) {m_if.group(2)} }}"
                )
                br_idx += 1
            new_lines.append(ln)
        cpp_fn = "\n".join(new_lines)
    return cpp_fn


# --- from phase5_cfg_v7_lifter.py:_pack_compatible_chunks ---
def _pack_compatible_chunks(
    items: list[DagLiftedFunc],
    *,
    max_fns: int = 36,
    max_bytes: int = 32000,
) -> list[list[DagLiftedFunc]]:
    out: list[list[DagLiftedFunc]] = []
    cur: list[DagLiftedFunc] = []
    cb = 0
    cur_ext: dict[int, tuple[tuple[str, ...], bool]] = {}

    def _conflicts(it: DagLiftedFunc) -> bool:
        for cr, (pks, rx) in it.ext_callees.items():
            if cr in cur_ext:
                opks, orx = cur_ext[cr]
                if orx != rx or opks != pks:
                    return True
        return False

    def _add_ext(it: DagLiftedFunc) -> None:
        for cr, (pks, rx) in it.ext_callees.items():
            if cr not in cur_ext:
                cur_ext[cr] = (pks, rx)

    for it in items:
        if cur and (len(cur) >= max_fns or (cb + it.size) > max_bytes or _conflicts(it)):
            out.append(cur)
            cur = []
            cb = 0
            cur_ext = {}
        cur.append(it)
        cb += it.size
        _add_ext(it)
    if cur:
        out.append(cur)
    return out


# --- from phase5_cfg_v7_lifter.py:_strip_cpp_casts ---
def _strip_cpp_casts(expr: str) -> str:
    """Unwrap balanced outer parentheses and `static_cast<...>(...)` wrappers."""
    s = expr.strip()
    while True:
        if s.startswith("(") and s.endswith(")"):
            depth = 0
            matched = True
            for i, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(s) - 1:
                        matched = False
                        break
            if matched and depth == 0:
                s = s[1:-1].strip()
                continue
        if s.startswith("static_cast<"):
            ab = 0
            gt = -1
            for i in range(11, len(s)):
                if s[i] == "<":
                    ab += 1
                elif s[i] == ">":
                    ab -= 1
                    if ab == 0:
                        gt = i
                        break
            if gt != -1 and gt + 1 < len(s) and s[gt + 1 :].lstrip().startswith("("):
                lp = s.find("(", gt + 1)
                if s.endswith(")"):
                    depth = 0
                    matched = True
                    for i in range(lp, len(s)):
                        if s[i] == "(":
                            depth += 1
                        elif s[i] == ")":
                            depth -= 1
                            if depth == 0 and i < len(s) - 1:
                                matched = False
                                break
                    if matched and depth == 0:
                        s = s[lp + 1 : -1].strip()
                        continue
        break
    return s


# --- from phase5_cfg_v7_lifter.py:_split_top_cmp ---
def _split_top_cmp(cond: str) -> tuple[str, str, str] | None:
    """Split `if (...)` condition on top-level `<=`, `>=`, `<`, `>` outside parens/angles."""
    dp = 0
    da = 0
    i = 0
    n = len(cond)
    while i < n:
        if dp == 0 and da == 0:
            for tok, op_name in ((" <= ", "<="), (" >= ", ">="), (" < ", "<"), (" > ", ">")):
                if cond.startswith(tok, i):
                    return cond[:i].strip(), op_name, cond[i + len(tok) :].strip()
        ch = cond[i]
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "<" and dp == 0:
            da += 1
        elif ch == ">" and dp == 0:
            da = max(0, da - 1)
        i += 1
    return None


# --- from phase5_cfg_v7_lifter.py:_is_equiv_guarded_zero_stk_if ---
def _is_equiv_guarded_zero_stk_if(src_txt: str, line_start: int, line_end: int, line_txt: str, sym: str) -> bool:
    """Return True if a side-effect-free `if` guards only a redundant zero store onto zero-init `stk`."""
    m_if = re.match(r"^if \((.+)\) goto (bb_[0-9a-fA-F]+);$", line_txt.strip())
    if not m_if:
        return False
    cond_s, lbl = m_if.group(1), m_if.group(2)
    if any(t in cond_s for t in ("w64_ext_", "ic_tgt_", "write_mem", "fl =")):
        return False
    tail_lines = [ln.strip() for ln in src_txt[line_end + 1 :].splitlines() if ln.strip()]
    if len(tail_lines) >= 2 and tail_lines[1] == f"{lbl}:":
        m_z = re.match(
            r"^x64match::phase5(?:_dag)?::write_mem<uint\d+_t>\(\(stk_base \+ static_cast<uint64_t>\(static_cast<int64_t>\((-?\d+)LL\) - FRAME_LO\)\),\s*(.+)\);$",
            tail_lines[0],
        )
        if m_z and _strip_cpp_casts(m_z.group(2)) == "0x0ULL":
            target_off = int(m_z.group(1))
            pos_fn = src_txt.rfind(f" {sym}(", 0, line_start + 1)
            if pos_fn != -1:
                fn_prefix = src_txt[pos_fn:line_start]
                if re.search(r"\buint8_t\s+stk\[\d+\]\{\};", fn_prefix):
                    prior_offs = [
                        int(x)
                        for x in re.findall(r"static_cast<int64_t>\((-?\d+)LL\)\s*-\s*FRAME_LO", fn_prefix)
                    ]
                    if fn_prefix.count("stk_base") == 2 + len(prior_offs) and all(
                        po > target_off for po in prior_offs
                    ):
                        return True
    return False


# --- from phase5_cfg_v7_lifter.py:_is_equiv_boundary_mut ---
def _is_equiv_boundary_mut(src_txt: str, line_start: int, line_end: int, line_txt: str, mut_name: str, sym: str) -> bool:
    """Skip provably equivalent clamp, unique pivot, and zero-init guarded zero-store mutants."""
    if _is_equiv_guarded_zero_stk_if(src_txt, line_start, line_end, line_txt, sym):
        return True
    if not any(tok in mut_name for tok in (":le_to_lt@", ":ge_to_gt@", ":lt_to_le@", ":gt_to_ge@")):
        return False
    m_if = re.match(r"^if \((.+)\) goto (bb_[0-9a-fA-F]+);$", line_txt.strip())
    if not m_if:
        return False
    cond_s, lbl = m_if.group(1), m_if.group(2)

    # Gather next non-empty lines in this function after line_end
    tail_lines = [ln.strip() for ln in src_txt[line_end + 1 :].splitlines() if ln.strip()]

    sp = _split_top_cmp(cond_s)
    if not sp:
        return False
    lhs_raw, op_s, rhs_raw = sp
    lhs_u = _strip_cpp_casts(lhs_raw)
    rhs_u = _strip_cpp_casts(rhs_raw)

    if len(tail_lines) >= 2 and tail_lines[1] == f"{lbl}:":
        n1 = tail_lines[0]
        # Case A: Idempotent min/max clamp on memory: `if (read_mem<T>(ADDR) <= VAL) goto L; write_mem<T>(ADDR, VAL); L:`
        m_rm = re.match(r"^x64match::phase5(?:_dag)?::read_mem<(uint\d+_t)>\((.+)\)$", lhs_u)
        m_wm = re.match(r"^x64match::phase5(?:_dag)?::write_mem<(uint\d+_t)>\((.+)\);$", n1)
        if m_rm and m_wm and m_rm.group(1) == m_wm.group(1):
            wm_args = m_wm.group(2)
            # Split top-level comma in write_mem<T>(addr, val)
            dp = 0
            comma_idx = -1
            for ci, ch in enumerate(wm_args):
                if ch == "(":
                    dp += 1
                elif ch == ")":
                    dp -= 1
                elif ch == "," and dp == 0:
                    comma_idx = ci
                    break
            if comma_idx != -1:
                w_addr = _strip_cpp_casts(wm_args[:comma_idx])
                w_val = _strip_cpp_casts(wm_args[comma_idx + 1 :])
                if w_addr == _strip_cpp_casts(m_rm.group(2)) and w_val == rhs_u:
                    return True
        # Also register clamp: `if (r_X <= VAL) goto L; r_X = VAL; L:`
        if re.fullmatch(r"r_[a-z0-9]+", lhs_u):
            m_ra = re.match(rf"^{re.escape(lhs_u)}\s*=\s*(.+);$", n1)
            if m_ra and _strip_cpp_casts(m_ra.group(1)) == rhs_u:
                return True

    # Case B: Binary-search switch pivot `if (r_X <= 0x...ULL) goto L;` with unique constant and pure reg-cmp children
    if any(tok in mut_name for tok in (":le_to_lt@", ":ge_to_gt@")) and op_s in ("<=", ">="):
        m_hex = re.fullmatch(r"0x([0-9a-fA-F]+)ULL", rhs_u)
        if m_hex and re.fullmatch(r"r_[a-z0-9]+", lhs_u):
            pos_fn = src_txt.rfind(f" {sym}(", 0, line_start + 1)
            if pos_fn != -1:
                pos_end = src_txt.find("\n}", line_start)
                if pos_end == -1:
                    pos_end = min(len(src_txt), line_start + 32000)
                fn_body = src_txt[pos_fn:pos_end]
                if len(re.findall(rf"\b0x{re.escape(m_hex.group(1))}(?:u|ull|ll|l)?\b", fn_body, re.I)) == 1 and tail_lines:
                    n1 = tail_lines[0]
                    # Locate target label in fn_body
                    m_lbl = re.search(rf"(?m)^\s*{re.escape(lbl)}:\s*\n([^\n]+)", fn_body)
                    if m_lbl:
                        tgt1 = m_lbl.group(1).strip()
                        if (
                            n1.startswith("if (")
                            and f"goto " in n1
                            and lhs_u in n1
                            and "read_mem" not in n1
                            and tgt1.startswith("if (")
                            and "goto " in tgt1
                            and lhs_u in tgt1
                            and "read_mem" not in tgt1
                        ):
                            return True
    return False


# --- from phase5_cfg_v7_lifter.py:_extract_func_mutants ---
def _extract_func_mutants(src_txt: str, rec: dict[str, Any], *, max_mutants: int = 3) -> list[tuple[str, str]]:
    """Build concrete single-operator & structural mutants for a C++ function."""
    sym = rec["symbol"]
    rk = rec["ret_kind"]
    muts: list[tuple[str, str]] = []
    seen: set[str] = set()

    # 1. Auto operator mutants via generate_auto_mutants (uses native v7 comparisons too)
    for am in generate_auto_mutants(src_txt, sym, max_mutants=10):
        parts = src_txt.split(am.target)
        if len(parts) > am.occurrence + 1:
            prefix = am.target.join(parts[: am.occurrence + 1])
            ls = prefix.rfind("\n") + 1
            le = src_txt.find("\n", len(prefix))
            line_txt = src_txt[ls : (len(src_txt) if le == -1 else le)]
            if any(t in line_txt for t in ("stk_base", "FRAME_LO", "uint8_t stk[", "static constexpr", "uint64_t ic_tgt_")):
                continue
            if ":and_to_or@" in am.name and _is_self_and_logic_flags(line_txt):
                continue
            if ":ne_to_eq@" in am.name and _is_dead_vptest_flag_mut(src_txt, len(src_txt) if le == -1 else le, line_txt, am.target):
                continue
            if ":eq_to_ne@" in am.name and _is_dead_tzcnt_flag_mut(src_txt, len(src_txt) if le == -1 else le, line_txt, am.target):
                continue
            if _is_equiv_boundary_mut(src_txt, ls, len(src_txt) if le == -1 else le, line_txt, am.name, sym):
                continue
            cand_txt = prefix + am.replacement + am.target.join(parts[am.occurrence + 1 :])
            if cand_txt not in seen:
                seen.add(cand_txt)
                muts.append((am.name, cand_txt))

    # 2. Explicit structural mutants (branch flip, memory write, call arg, icall tgt/arg, ret flip)
    pos_fn = src_txt.find(f" {sym}(")
    if pos_fn != -1:
        pos_end = src_txt.find("\n}", pos_fn)
        if pos_end == -1:
            pos_end = min(len(src_txt), pos_fn + 32000)
        fn_body = src_txt[pos_fn:pos_end]

        for idx_m, m_br in enumerate(list(re.finditer(r"if \(([^;\n]+)\) goto bb_", fn_body))[:2]):
            ls_b = src_txt.rfind("\n", 0, pos_fn + m_br.start()) + 1
            le_b_raw = src_txt.find("\n", pos_fn + m_br.end())
            le_b = len(src_txt) if le_b_raw == -1 else le_b_raw
            if _is_equiv_guarded_zero_stk_if(src_txt, ls_b, le_b, src_txt[ls_b:le_b], sym):
                continue
            cand_txt = src_txt[:pos_fn] + fn_body[: m_br.start(1)] + f"!({m_br.group(1)})" + fn_body[m_br.end(1) :] + src_txt[pos_end:]
            if cand_txt not in seen:
                seen.add(cand_txt)
                muts.append((f"br_inv_{idx_m}", cand_txt))

        m_alu = re.search(r"x64match::phase5_dag::(add_flags|sub_flags)<", fn_body)
        if m_alu:
            rep = "sub_flags" if m_alu.group(1) == "add_flags" else "add_flags"
            cand_txt = src_txt[:pos_fn] + fn_body[: m_alu.start(1)] + rep + fn_body[m_alu.end(1) :] + src_txt[pos_end:]
            if cand_txt not in seen:
                seen.add(cand_txt)
                muts.append(("alu_swap", cand_txt))

        m_ext = re.search(r"w64_ext_[0-9a-f]+\(([^)\n]+)\)", fn_body)
        if m_ext:
            args_s = m_ext.group(1)
            fa = args_s.split(",")[0].strip()
            if re.match(r"^(?:r_[a-z0-9]+|0x[0-9a-f]+ULL|\d+ULL)$", fa):
                cand_txt = src_txt[:pos_fn] + fn_body[: m_ext.start(1)] + args_s.replace(fa, f"({fa} ^ 1ULL)", 1) + fn_body[m_ext.end(1) :] + src_txt[pos_end:]
                if cand_txt not in seen:
                    seen.add(cand_txt)
                    muts.append(("call_arg_flip", cand_txt))

        m_ic = re.search(r"reinterpret_cast<[^>]+>\(([^)\n]+)\)\(([^)\n]*)\)", fn_body)
        if m_ic:
            tgt_s = m_ic.group(1).strip()
            cand_txt = src_txt[:pos_fn] + fn_body[: m_ic.start(1)] + f"({tgt_s} + 8ULL)" + fn_body[m_ic.end(1) :] + src_txt[pos_end:]
            if cand_txt not in seen:
                seen.add(cand_txt)
                muts.append(("icall_tgt_flip", cand_txt))
            args_s = m_ic.group(2).strip()
            if args_s:
                fa = args_s.split(",")[0].strip()
                if re.match(r"^(?:r_[a-z0-9]+|0x[0-9a-f]+ULL|\d+ULL)$", fa):
                    cand_txt = src_txt[:pos_fn] + fn_body[: m_ic.start(2)] + args_s.replace(fa, f"({fa} ^ 1ULL)", 1) + fn_body[m_ic.end(2) :] + src_txt[pos_end:]
                    if cand_txt not in seen:
                        seen.add(cand_txt)
                        muts.append(("icall_arg_flip", cand_txt))

        for m_wr in list(re.finditer(r"x64match::phase5(?:_dag)?::write_mem<(uint\d+_t)>\(([^,]+),\s*([^)\n]+)\);", fn_body))[:2]:
            if "stk_base" in m_wr.group(0):
                continue
            xor_mask = "0x100000001ULL" if m_wr.group(1) == "uint64_t" else "1"
            cand_txt = (
                src_txt[:pos_fn]
                + fn_body[: m_wr.start(3)]
                + f"static_cast<{m_wr.group(1)}>(({m_wr.group(3)}) ^ {xor_mask})"
                + fn_body[m_wr.end(3) :]
                + src_txt[pos_end:]
            )
            if cand_txt not in seen:
                seen.add(cand_txt)
                muts.append(("write_xor1", cand_txt))

        if rk != "void":
            m_rt = re.search(r"return\s+([^;\n]+);", fn_body)
            if m_rt:
                ret_e = m_rt.group(1).strip()
                is_fallback_zero = ret_e == "0ULL" and fn_body.count("return ") > 1 and fn_body[m_rt.end() :].strip() == ""
                if not is_fallback_zero and ret_e != "0":
                    cand_txt = src_txt[:pos_fn] + fn_body[: m_rt.start(1)] + f"(({ret_e}) ^ 1)" + fn_body[m_rt.end(1) :] + src_txt[pos_end:]
                    if cand_txt not in seen:
                        seen.add(cand_txt)
                        muts.append(("ret_flip1", cand_txt))

    # Prefer explicit semantic mutants first alongside at least one auto mutant if available
    explicit = [m for m in muts if not m[0].startswith(f"{sym}:")]
    auto = [m for m in muts if m[0].startswith(f"{sym}:")]
    ordered: list[tuple[str, str]] = []
    if explicit:
        ordered.append(explicit[0])
    if auto:
        ordered.append(auto[0])
    for m in explicit[1:] + auto[1:]:
        if m not in ordered:
            ordered.append(m)
    return ordered[:max_mutants]


# --- from phase5_cfg_v8_lifter.py:_extract_v8_mutants ---
def _extract_v8_mutants(src_txt: str, rec: dict[str, Any], *, max_mutants: int = 3) -> list[tuple[str, str]]:
    muts = _extract_func_mutants(src_txt, rec, max_mutants=max_mutants + 6)
    if rec.get("ret_kind") == "void":
        muts = [m for m in muts if not m[0].startswith("ret_flip")]
    src_lines: list[str] | None = None
    filtered_muts: list[tuple[str, str]] = []
    for mname, mtxt in muts:
        if mname.startswith("br_inv_"):
            if src_lines is None:
                src_lines = src_txt.splitlines()
            mut_lines = mtxt.splitlines()
            skip_cas_retry = False
            for li, (sl, ml) in enumerate(zip(src_lines, mut_lines)):
                if sl != ml:
                    if "if (!(x64match::phase5_dag::cc_ne(fl))) goto bb_" in ml:
                        k = li - 1
                        while k >= 0 and not src_lines[k].strip():
                            k -= 1
                        if k >= 0 and "x64match::phase5_dag::lock_cmpxchg_flags<" in src_lines[k]:
                            skip_cas_retry = True
                    break
            if skip_cas_retry:
                continue
        filtered_muts.append((mname, mtxt))
    muts = filtered_muts
    # Fallback mutation for branch-free void funcs (e.g. direct_self_recursion or write_mem)
    if not muts:
        sym = rec["symbol"]
        m_fn = re.search(rf'(extern "C" [^\n]*\b{re.escape(sym)}\([^\n]+\)\s*noexcept\s*\{{)(.*?)(\n\}})', src_txt, flags=re.DOTALL)
        if m_fn:
            hdr_f, body_f, tail_f = m_fn.groups()
            m_wm = re.search(r'(\bwrite_mem<uint(?:8|16|32|64)_t>\([^\n]+,\s*)(static_cast<uint\d+_t>\([^\n]+\)|[0-9xXa-fA-FULL]+)\);', body_f)
            if m_wm:
                new_body = body_f[:m_wm.start(2)] + f"(({m_wm.group(2)}) ^ 1ULL)" + body_f[m_wm.end(2):]
                muts.append(("wmem_xor1", src_txt[:m_fn.start()] + hdr_f + new_body + tail_f + src_txt[m_fn.end():]))
    return muts[:max_mutants]


# --- from phase5_cfg_v8_lifter.py:_build_v8_enriched_rec ---
def _build_v8_enriched_rec(
    df: DagLiftedFunc,
    lgs: list[list[int]],
    trap_edges: list[int],
    has_parity_jcc: bool,
    seeds: dict[str, Any],
    written_globs: list[list[int]],
    ic_meta: dict[str, Any],
) -> dict[str, Any]:
    sp_rec = serialize_dag_spec(df)
    if trap_edges:
        sp_rec["trap_edges"] = [int(x) for x in trap_edges]
    if has_parity_jcc:
        sp_rec["has_parity_jcc"] = True
    if df.used_xmms or df.ret_kind == "xmm0_bits" or any(pk in ("f32", "f64", "f128") for pk in df.param_kinds):
        sp_rec["has_fp"] = True
    if written_globs:
        sp_rec["written_globals"] = written_globs
    if seeds:
        sp_rec["v5_seeds"] = seeds
    if ic_meta:
        sp_rec["icall_meta"] = ic_meta
    if lgs:
        sp_rec["loop_groups"] = [list(g) for g in lgs]
    return sp_rec


# --- from phase5_cfg_v9_lifter.py:_disasm_insns_v9 ---
def _disasm_insns_v9(pe_px: _CfgPeProxy, rva: int, sz: int) -> list[Any]:
    off = pe_px.rva_to_off(rva)
    code = pe_px.exe[off : off + sz]
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    return list(md.disasm(code, get_image_base() + rva))


# --- from phase5_cfg_v9_lifter.py:_extract_jtbl_disc_hint ---
def _extract_jtbl_disc_hint(insns: list[Any], mov_idx: int, idx_canon: str) -> tuple[int | None, int | None, int]:
    """Trace switch index setup backwards ~12 insns to infer `(arg_idx, mem_disp, bias)` for concolic seeding."""
    bias = 0
    cur_reg = idx_canon
    for k in range(mov_idx - 1, max(-1, mov_idx - 14), -1):
        ik = insns[k]
        mk = ik.mnemonic
        kops = ik.operands
        if mk in ("ret", "call", "jmp", "int3", "ud2"):
            break
        if mk in JCC_MAP or mk in ("cmp", "test", "lea"):
            continue
        if not kops or kops[0].type != X86_OP_REG:
            continue
        dc = GPR_TABLE.get(ik.reg_name(kops[0].reg), ("",))[0]
        if dc != cur_reg:
            continue
        if mk in ("add", "sub") and len(kops) == 2 and kops[1].type == X86_OP_IMM:
            simm = _sext64(kops[1].imm, 64)
            if simm >= (1 << 63):
                simm -= (1 << 64)
            bias += (-simm if mk == "add" else simm)
        elif mk == "dec" and len(kops) == 1:
            bias += 1
        elif mk == "inc" and len(kops) == 1:
            bias -= 1
        elif mk in ("mov", "movzx", "movsx", "movsxd") and len(kops) == 2:
            if kops[1].type == X86_OP_REG:
                src_c = GPR_TABLE.get(ik.reg_name(kops[1].reg), ("",))[0]
                if src_c:
                    cur_reg = src_c
                    continue
            elif kops[1].type == X86_OP_MEM and kops[1].mem.segment == 0 and kops[1].mem.base not in (0, X86_REG_RIP) and kops[1].mem.index == 0:
                bc = GPR_TABLE.get(ik.reg_name(kops[1].mem.base), ("",))[0]
                disp = int(kops[1].mem.disp)
                if bc in _ARG_GPR_ORDER_4:
                    return _ARG_GPR_ORDER_4.index(bc), disp, bias
                return None, None, bias
            break
        else:
            break
    if cur_reg in _ARG_GPR_ORDER_4:
        return _ARG_GPR_ORDER_4.index(cur_reg), None, bias
    return None, None, bias


# --- from phase5_cfg_v9_lifter.py:_extract_v9_mutants ---
def _extract_v9_mutants(src_txt: str, rec: dict[str, Any], *, max_mutants: int = 3) -> list[tuple[str, str]]:
    muts: list[tuple[str, str]] = []
    sym = rec["symbol"]
    m_fn = re.search(
        rf'(extern "C" [^\n]*\b{re.escape(sym)}\([^\n]+\)\s*noexcept\s*\{{)(.*?)(\n\}})',
        src_txt,
        flags=re.DOTALL,
    )
    # 1. Prioritize 1 switch_case_swap mutant if function contains a jump-table switch
    if m_fn and rec.get("jtbl_meta"):
        hdr_f, body_f, tail_f = m_fn.groups()
        case_matches = list(re.finditer(r"(\bcase\s+\d+U:\s*\{\s*goto\s+)(bb_[0-9a-f]{8})(;\s*\})", body_f))
        for i_c in range(len(case_matches)):
            found_swap = False
            for j_c in range(i_c + 1, len(case_matches)):
                t_a = case_matches[i_c].group(2)
                t_b = case_matches[j_c].group(2)
                if t_a != t_b:
                    ma, mb = case_matches[i_c], case_matches[j_c]
                    new_body = (
                        body_f[: ma.start(2)]
                        + t_b
                        + body_f[ma.end(2) : mb.start(2)]
                        + t_a
                        + body_f[mb.end(2) :]
                    )
                    muts.append(("switch_case_swap", src_txt[: m_fn.start()] + hdr_f + new_body + tail_f + src_txt[m_fn.end() :]))
                    found_swap = True
                    break
            if found_swap:
                break
    # 2. Merge standard V8 CFG/arithmetic/branch/wmem mutants
    v8_muts = _extract_v8_mutants(src_txt, rec, max_mutants=max_mutants)
    muts.extend(v8_muts)
    return muts[:max_mutants]


# --- from phase5_cfg_v9_lifter.py:_build_v9_enriched_rec ---
def _build_v9_enriched_rec(
    df: DagLiftedFunc,
    lgs: list[list[int]],
    trap_edges: list[int],
    has_parity_jcc: bool,
    seeds: dict[str, Any],
    written_globs: list[list[int]],
    ic_meta: dict[str, Any],
    jtbl_meta: dict[str, Any],
) -> dict[str, Any]:
    sp_rec = _build_v8_enriched_rec(df, lgs, trap_edges, has_parity_jcc, seeds, written_globs, ic_meta)
    if jtbl_meta:
        sp_rec["jtbl_meta"] = jtbl_meta
    return sp_rec


# --- from phase5_cfg_v9_lifter.py:_V9_WORKER_CTX ---
_V9_WORKER_CTX: dict[str, tuple[PeContext, Any, dict[int, dict[int, int]] | None]] = {}


# --- from phase5_cfg_v9_lifter.py:_get_v9_worker_ctx ---
def _get_v9_worker_ctx(db_path_str: str, load_jts: bool) -> tuple[PeContext, Any, dict[int, dict[int, int]]]:
    entry = _V9_WORKER_CTX.get(db_path_str)
    if entry is None:
        _V9_WORKER_CTX.clear()
        pe = PeContext(Path(db_path_str))
        if get_active_config() is None:
            from x64match.config import TargetConfig, set_active_config
            set_active_config(TargetConfig(pe_path=pe.exe_path, db_path=pe.db_path, chkstk_rvas=list(pe.chkstk_rvas), namespace=pe.namespace, mxcsr_or=pe.mxcsr_or, mxcsr_clear=pe.mxcsr_clear))
        all_rvas = pe.fn_sizes.keys()  # O(1) view, saves ~29 MB vs rebuilding set
        entry = (pe, all_rvas, None)
        _V9_WORKER_CTX[db_path_str] = entry
    pe, all_rvas, db_jts = entry
    if load_jts and db_jts is None:
        db_jts = {}
        with sqlite3.connect(Path(db_path_str)) as con:
            for r_i, tr_i, tc_i in con.execute(
                "SELECT f.rva, jt.table_rva, jt.target_count FROM jump_tables jt JOIN functions f ON f.id = jt.func_id"
            ):
                db_jts.setdefault(int(r_i), {})[int(tr_i)] = int(tc_i)
        _V9_WORKER_CTX[db_path_str] = (pe, all_rvas, db_jts)
    return pe, all_rvas, (db_jts or {})


# --- from phase5_dag_lifter.py:_DagTranslator ---
class _DagTranslator:
    """Translates a single verified acyclic-DAG function to structured C++20 basic blocks."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[int, Any],
        *,
        v2: bool = False,
    ):
        self.pe = pe
        self.rva = rva
        self.sz = sz
        self.blocks = blocks
        self.arity_cache = arity_cache
        self.v2 = v2

        self.used_gprs: set[str] = set()
        self.used_xmms: set[int] = set()
        self.used_ymms: set[int] = set()
        if v2:
            for bb in blocks:
                for ins in bb.insns:
                    for op in ins.operands:
                        if op.type == X86_OP_REG:
                            rn = ins.reg_name(op.reg)
                            if rn in YMM_TABLE:
                                self.used_ymms.add(YMM_TABLE[rn])
                            elif rn.startswith("zmm"):
                                raise LiftError("unsupported_zmm")
        self.uses_flags: bool = False
        self.entry_gpr_slots: set[int] = set()
        self.entry_xmm_slots: set[int] = set()
        self.entry_xmm_kinds: dict[int, set[str]] = {}
        self.entry_stk_slots: set[int] = set()  # offsets >= 0x28: 0x28->4, 0x30->5, 0x38->6, 0x40->7
        self.deref_args: dict[int, tuple[int, int]] = {}
        self.read_globals: dict[int, tuple[int, bool]] = {}
        self.ext_callees: dict[int, tuple[tuple[str, ...], bool]] = {}
        self.ext_arg_masks: dict[int, tuple[int, int]] = {}
        self.referenced_labels: set[int] = set()
        self.branch_count: int = 0
        self.cmp_arg_imms: list[tuple[int, int]] = []
        self.cmp_mem_imms: list[tuple[int, int, int, int]] = []
        self.cmp_other_imms: list[int] = []

        self.min_stk_off: int | None = None
        self.max_stk_end: int | None = None
        self.min_spill_entry_rel: int = 0
        self._escaped_calls: list[tuple[int, int, int]] = []  # (crva, arg_idx, e_off)

        self._cur_st: _BlockFlowState | None = None
        self._block_stmts: list[tuple[int, list[str]]] = []
        self._ret_kinds_seen: set[str] = set()
        self._saw_div: bool = False
        self._call_counter: int = 0
        self._ext_ret_votes: dict[int, bool] = {}

    def _xmm_var(self, xi: int) -> str:
        if xi in self.used_ymms:
            return f"x64match::phase5_dag::ymm_lo128(y_{xi})"
        return f"x_{xi}"

    def _write_xmm_stmt(self, di: int, rhs_128: str, *, is_vex: bool) -> str:
        self._mark_xmm_write(di)
        if di in self.used_ymms:
            if is_vex:
                return f"y_{di} = x64match::phase5_dag::ymm_zext_lo128({rhs_128});"
            return f"y_{di} = x64match::phase5_dag::ymm_set_lo128(y_{di}, {rhs_128});"
        return f"x_{di} = {rhs_128};"

    def _write_ymm_stmt(self, di: int, rhs_256: str) -> str:
        self._mark_xmm_write(di)
        assert di in self.used_ymms
        return f"y_{di} = {rhs_256};"

    def _note_xmm_entry_kind(self, xi: int, kind: str) -> None:
        self.entry_xmm_kinds.setdefault(xi, set()).add(kind)

    def _note_stk_access(self, off: int, width: int) -> None:
        if off < -8192 or off + width > 0x100:
            raise LiftError("stk_out_of_range")
        self.min_stk_off = off if self.min_stk_off is None else min(self.min_stk_off, off)
        end = off + width
        self.max_stk_end = end if self.max_stk_end is None else max(self.max_stk_end, end)

    def _mark_gpr_read(self, ins: Any, canon: str, arg_idx: int | None, *, allow_uninit_save: bool = False) -> None:
        st = self._cur_st
        assert st is not None
        self.used_gprs.add(canon)
        if canon == "rsp":
            return
        if canon not in st.defined_gprs:
            if self.v2 and canon in st.clobbered_gprs:
                raise LiftError(f"read_clobbered_gpr:{canon}@{ins.mnemonic}")
            if arg_idx is not None:
                self.entry_gpr_slots.add(arg_idx)
            elif allow_uninit_save and canon in CALLEE_SAVED_GPRS:
                pass
            elif canon in CALLEE_SAVED_GPRS and canon in st.stk_alias:
                pass
            else:
                raise LiftError(f"read_uninit_gpr:{canon}@{ins.mnemonic}")

    def _mark_gpr_write(self, canon: str) -> None:
        st = self._cur_st
        assert st is not None
        self.used_gprs.add(canon)
        st.defined_gprs.add(canon)
        st.clobbered_gprs.discard(canon)

    def _mark_xmm_read(
        self,
        ins: Any,
        xi: int,
        *,
        allow_uninit_save: bool = False,
        read_kind: str | None = None,
    ) -> None:
        st = self._cur_st
        assert st is not None
        self.used_xmms.add(xi)
        rk = read_kind
        if rk is None:
            m = ins.mnemonic
            if m in SCALAR_F32_MNEMS:
                rk = "f32"
            elif m in SCALAR_F64_MNEMS:
                rk = "f64"
            elif self.v2 and m in _SCALAR_COMPAT_F32_MNEMS:
                rk = "sc32"
            elif self.v2 and m in _SCALAR_COMPAT_F64_MNEMS:
                rk = "sc64"
            else:
                rk = "v128"
        if xi not in st.defined_xmms:
            if self.v2 and xi in st.clobbered_xmms:
                raise LiftError(f"read_clobbered_xmm:xmm{xi}@{ins.mnemonic}")
            if xi < 4:
                self.entry_xmm_slots.add(xi)
                if self.v2 and rk != "copy":
                    self._note_xmm_entry_kind(xi, rk)
            elif allow_uninit_save and xi >= 6:
                pass
            else:
                raise LiftError(f"read_uninit_xmm:xmm{xi}@{ins.mnemonic}")
        elif self.v2 and xi in st.xmm_arg_alias and rk != "copy":
            self._note_xmm_entry_kind(st.xmm_arg_alias[xi], rk)

    def _mark_xmm_write(self, xi: int, *, preserve_arg_alias: bool = False) -> None:
        st = self._cur_st
        assert st is not None
        self.used_xmms.add(xi)
        st.defined_xmms.add(xi)
        st.clobbered_xmms.discard(xi)
        if not preserve_arg_alias:
            st.xmm_arg_alias.pop(xi, None)

    def _mark_flags_read(self, ins: Any) -> None:
        st = self._cur_st
        assert st is not None
        if not st.flags_def:
            raise LiftError(f"read_uninit_flags@{ins.mnemonic}")
        self.uses_flags = True

    def _mark_flags_write(self) -> None:
        st = self._cur_st
        assert st is not None
        self.uses_flags = True
        st.flags_def = True

    def _gpr_read_expr(self, ins: Any, reg_name: str, *, allow_uninit_save: bool = False) -> tuple[str, int, str, int | None]:
        if reg_name not in GPR_TABLE:
            raise LiftError(f"unknown_gpr:{reg_name}")
        canon, width, kind, ai = GPR_TABLE[reg_name]
        if canon == "rsp":
            raise LiftError("read_rsp_direct")
        self._mark_gpr_read(ins, canon, ai, allow_uninit_save=allow_uninit_save)
        if kind == "full":
            return f"r_{canon}", 8, canon, ai
        if kind == "lo32":
            return f"static_cast<uint32_t>(r_{canon})", 4, canon, ai
        if kind == "lo16":
            return f"static_cast<uint16_t>(r_{canon})", 2, canon, ai
        if kind == "lo8":
            return f"static_cast<uint8_t>(r_{canon})", 1, canon, ai
        return f"x64match::phase5_dag::read_hi8(r_{canon})", 1, canon, ai

    def _gpr_write_stmt(self, reg_name: str, rhs_expr: str) -> tuple[str, str]:
        if reg_name not in GPR_TABLE:
            raise LiftError(f"unknown_gpr:{reg_name}")
        canon, _w, kind, _ai = GPR_TABLE[reg_name]
        self._mark_gpr_write(canon)
        if kind == "full":
            return f"r_{canon} = static_cast<uint64_t>({rhs_expr});", canon
        if kind == "lo32":
            return f"r_{canon} = x64match::phase5_dag::write_lo32(static_cast<uint64_t>({rhs_expr}));", canon
        if kind == "lo16":
            return f"r_{canon} = x64match::phase5_dag::write_lo16(r_{canon}, static_cast<uint16_t>({rhs_expr}));", canon
        if kind == "lo8":
            return f"r_{canon} = x64match::phase5_dag::write_lo8(r_{canon}, static_cast<uint8_t>({rhs_expr}));", canon
        return f"r_{canon} = x64match::phase5_dag::write_hi8(r_{canon}, static_cast<uint8_t>({rhs_expr}));", canon

    def _eval_mem(self, ins: Any, op: Any, access_w: int, *, is_write: bool = False, is_lea: bool = False) -> tuple[str, bool, int | None]:
        """Return (addr_expr, is_stack, static_stk_off_or_None)."""
        st = self._cur_st
        assert st is not None
        mem = op.mem
        if mem.segment == X86_REG_GS:
            if mem.base == 0 and mem.index == 0 and mem.disp == 0x58:
                # gs:[0x58] returns ThreadLocalStoragePointer array base; reading *(uint64_t*)gs:[0x58]
                # in clang-19 yields pointer to TLS pointers array (index 0 = GetTlsBlock0()).
                # Handled ONLY for common double-deref or skipped if unexpected.
                raise LiftError("unsupported_gs_tls")
            raise LiftError("unsupported_seg")
        if mem.segment != 0:
            raise LiftError("unsupported_seg")

        if mem.base == X86_REG_RIP:
            if mem.index != 0:
                raise LiftError("rip_with_index")
            tgt_rva = (ins.address - get_image_base()) + ins.size + mem.disp
            if not _pe_image_contains(self.pe, tgt_rva):
                raise LiftError("rip_oor")
            if not is_lea and not is_write and _is_writable_rva(self.pe, tgt_rva):
                prev_w, prev_d = self.read_globals.get(tgt_rva, (0, False))
                self.read_globals[tgt_rva] = (max(prev_w, min(8, access_w)), prev_d)
            return f"x64match::phase5_dag::rva_va({tgt_rva:#010x}u)", False, None

        base_name = ins.reg_name(mem.base) if mem.base != 0 else None
        idx_name = ins.reg_name(mem.index) if mem.index != 0 else None
        disp = mem.disp

        # Case A: Stack base
        if base_name is not None:
            b_canon, _bw, _bk, b_ai = GPR_TABLE[base_name]
            if b_canon in st.stk_alias:
                base_stk = st.stk_alias[b_canon]
                if base_stk + disp >= 0x28 and idx_name is None:
                    stk_off = base_stk + disp
                    if stk_off in (0x28, 0x30, 0x38, 0x40) and not is_lea:
                        self.entry_stk_slots.add(stk_off)
                        if access_w > 8 or stk_off + access_w > 0x48:
                            raise LiftError("stack_arg_wide")
                    elif stk_off >= 0x28:
                        raise LiftError("stack_arg_deep")
                if idx_name is None:
                    stk_off = base_stk + disp
                    if not is_lea:
                        self._note_stk_access(stk_off, access_w)
                        if not is_write and stk_off < 0x28:
                            # If slot wasn't initialized yet, note min/max cleanly; sandbox compares
                            # only if initialized on path (if reading uninit local, reject or allow spill?)
                            # Actually allow read if any aligned overlap in defined_stk, else reject uninit_stack_read
                            if not any((stk_off + k) in st.defined_stk for k in range(access_w)):
                                raise LiftError("read_uninit_stack_slot")
                    else:
                        self._note_stk_access(stk_off, 1)
                    return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO))", True, stk_off
                else:
                    idx_expr, _iw, i_canon, _ = self._gpr_read_expr(ins, idx_name)
                    if i_canon in st.tainted_regs:
                        raise LiftError("stack_tainted_index")
                    self._note_stk_access(base_stk + disp, access_w)
                    term = f"static_cast<uint64_t>({idx_expr}) * {mem.scale}ULL"
                    return (
                        f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({base_stk + disp}LL) - FRAME_LO) + ({term}))",
                        True,
                        None,
                    )

        # Case B: Non-stack memory
        parts: list[str] = []
        deref_cands: list[int] = []
        if base_name is not None:
            b_expr, _bw, b_canon, b_ai = self._gpr_read_expr(ins, base_name)
            if b_canon in st.tainted_regs:
                raise LiftError("indirect_stack_mem_base")
            parts.append(f"static_cast<uint64_t>({b_expr})")
            eff_ai = b_ai if b_ai is not None else st.arg_alias.get(b_canon)
            if eff_ai is not None and not is_lea:
                deref_cands.append(eff_ai)
        if idx_name is not None:
            i_expr, _iw, i_canon, _ = self._gpr_read_expr(ins, idx_name)
            if i_canon in st.tainted_regs:
                raise LiftError("indirect_stack_mem_idx")
            if mem.scale == 1:
                parts.append(f"static_cast<uint64_t>({i_expr})")
            else:
                parts.append(f"(static_cast<uint64_t>({i_expr}) * {mem.scale}ULL)")

        if not parts:
            raise LiftError("abs_mem_no_base")
        if len(deref_cands) == 1 and idx_name is None:
            ai = deref_cands[0]
            mn, mx = self.deref_args.get(ai, (disp, disp + access_w))
            self.deref_args[ai] = (min(mn, disp), max(mx, disp + access_w))

        if disp != 0:
            parts.append(_u64_lit(disp))
        expr = parts[0] if len(parts) == 1 else ("(" + " + ".join(parts) + ")")
        return expr, False, None

    def _read_op_int(self, ins: Any, op: Any, width: int, *, allow_uninit_save: bool = False) -> tuple[str, str | None, int | None]:
        """Return (expr_casted_to_uintW, taint_origin_gpr_or_None, stk_off_or_None)."""
        ut = UINT_TYPES[width]
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            expr, _rw, canon, _ = self._gpr_read_expr(ins, rn, allow_uninit_save=allow_uninit_save)
            return f"static_cast<{ut}>({expr})", canon, None
        if op.type == X86_OP_IMM:
            # x86 sign-extends 32-bit imm to 64-bit for ALU/mov r64, imm32 etc.
            val = _sext64(op.imm, 64) & ((1 << (width * 8)) - 1)
            return f"static_cast<{ut}>({_u64_lit(val)})", None, None
        if op.type == X86_OP_MEM:
            addr, is_stk, stk_off = self._eval_mem(ins, op, width, is_write=False)
            return f"x64match::phase5_dag::read_mem<{ut}>({addr})", None, (stk_off if is_stk else None)
        raise LiftError("bad_int_op")

    def _read_op_xmm(
        self,
        ins: Any,
        op: Any,
        load_kind: str = "128",
        *,
        allow_uninit_save: bool = False,
        read_kind: str | None = None,
    ) -> str:
        """Read XMM reg or memory into __m128i expression."""
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            if rn not in XMM_TABLE:
                raise LiftError(f"bad_xmm_reg:{rn}")
            xi = XMM_TABLE[rn]
            self._mark_xmm_read(ins, xi, allow_uninit_save=allow_uninit_save, read_kind=read_kind)
            return self._xmm_var(xi)
        if op.type == X86_OP_MEM:
            w = {"128": 16, "64": 8, "32": 4, "b32": 4, "b64": 8}[load_kind]
            addr, _is_stk, _soff = self._eval_mem(ins, op, w, is_write=False)
            if load_kind == "128":
                return f"x64match::phase5_dag::xmm_load128({addr})"
            if load_kind == "64":
                return f"x64match::phase5_dag::xmm_load_sd({addr})"
            if load_kind == "32":
                return f"x64match::phase5_dag::xmm_load_ss({addr})"
            if load_kind == "b32":
                return f"x64match::phase5_dag::xmm_bcast_ss_mem({addr})"
            return f"x64match::phase5_dag::xmm_bcast_sd_mem({addr})"
        raise LiftError("bad_xmm_op")

    def _read_op_ymm(self, ins: Any, op: Any, load_kind: str = "256") -> str:
        """Read YMM reg or 256/bcast memory into __m256i expression."""
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            if rn in YMM_TABLE:
                yi = YMM_TABLE[rn]
                if yi not in self._cur_st.defined_xmms and yi < 4:
                    raise LiftError(f"entry_ymm_param:ymm{yi}")
                self._mark_xmm_read(ins, yi, read_kind="v128")
                return f"y_{yi}"
            raise LiftError(f"bad_ymm_reg:{rn}")
        if op.type == X86_OP_MEM:
            w = {"256": 32, "b32": 4, "b64": 8, "b128": 16}[load_kind]
            addr, _is_stk, _soff = self._eval_mem(ins, op, w, is_write=False)
            if load_kind == "256":
                return f"x64match::phase5_dag::ymm_load256({addr})"
            if load_kind == "b32":
                return f"x64match::phase5_dag::ymm_bcast_ss_mem({addr})"
            if load_kind == "b64":
                return f"x64match::phase5_dag::ymm_bcast_sd_mem({addr})"
            return f"x64match::phase5_dag::ymm_bcast_i128_mem({addr})"
        raise LiftError("bad_ymm_op")

    def _write_stk_defined(self, stk_off: int | None, width: int, tainted: bool, *, is_spill_save: bool = False) -> None:
        st = self._cur_st
        assert st is not None
        if stk_off is None:
            return
        if is_spill_save and stk_off < 0:
            self.min_spill_entry_rel = min(self.min_spill_entry_rel, stk_off)
        for k in range(width):
            st.defined_stk.add(stk_off + k)
            st.arg_slot_alias.pop(stk_off + k, None)
            if tainted:
                st.tainted_stk.add(stk_off + k)
            else:
                st.tainted_stk.discard(stk_off + k)
                st.stk_slot_alias.pop(stk_off + k, None)

    def _write_op_int(self, ins: Any, op: Any, width: int, rhs_expr: str, *, res_tainted: bool = False) -> str:
        st = self._cur_st
        assert st is not None
        ut = UINT_TYPES[width]
        if op.type == X86_OP_REG:
            rn = ins.reg_name(op.reg)
            stmt, canon = self._gpr_write_stmt(rn, rhs_expr)
            if canon != "rsp":
                st.stk_alias.pop(canon, None)
            st.arg_alias.pop(canon, None)
            if res_tainted:
                st.tainted_regs.add(canon)
            else:
                st.tainted_regs.discard(canon)
            return stmt
        if op.type == X86_OP_MEM:
            addr, is_stk, stk_off = self._eval_mem(ins, op, width, is_write=True)
            if not is_stk and res_tainted:
                raise LiftError("stack_addr_escapes_to_mem")
            if is_stk:
                self._write_stk_defined(stk_off, width, res_tainted)
            return f"x64match::phase5_dag::write_mem<{ut}>({addr}, static_cast<{ut}>({rhs_expr}));"
        raise LiftError("bad_write_int_op")

    def _cc_expr(self, cc: str) -> str:
        return f"x64match::phase5_dag::cc_{cc}(fl)"

    def translate(self) -> DagLiftedFunc:
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        in_states: dict[int, list[_BlockFlowState]] = {self.rva: [
            _BlockFlowState(0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set())
        ]}

        for bb in self.blocks:
            merged = _merge_flow_states(in_states[bb.start_rva])
            self._cur_st = _BlockFlowState(
                merged.sp_off,
                dict(merged.stk_alias),
                dict(merged.arg_alias),
                set(merged.tainted_regs),
                set(merged.tainted_stk),
                set(merged.defined_gprs),
                set(merged.defined_xmms),
                set(merged.defined_stk),
                merged.flags_def,
                dict(merged.stk_slot_alias),
                dict(merged.xmm_arg_alias),
                dict(merged.arg_slot_alias),
                set(merged.clobbered_gprs),
                set(merged.clobbered_xmms),
            )
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            self._block_stmts.append((bb.start_rva, stmts))

            if bb.succs:
                for srva in bb.succs:
                    in_states.setdefault(srva, []).append(_BlockFlowState(
                        self._cur_st.sp_off,
                        dict(self._cur_st.stk_alias),
                        dict(self._cur_st.arg_alias),
                        set(self._cur_st.tainted_regs),
                        set(self._cur_st.tainted_stk),
                        set(self._cur_st.defined_gprs),
                        set(self._cur_st.defined_xmms),
                        set(self._cur_st.defined_stk),
                        self._cur_st.flags_def,
                        dict(self._cur_st.stk_slot_alias),
                        dict(self._cur_st.xmm_arg_alias),
                        dict(self._cur_st.arg_slot_alias),
                        set(self._cur_st.clobbered_gprs),
                        set(self._cur_st.clobbered_xmms),
                    ))
            else:
                # Exit block (ret or tail_call) must restore stack cleanly to sp_off == 0
                if self._cur_st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_exit")

        if set(self.entry_gpr_slots) & set(self.entry_xmm_slots):
            raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            if not self.v2:
                raise LiftError("entry_xmm_param")
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    raise LiftError("entry_xmm_v128")

        # Determine return kind cleanly
        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        ret_kind = "xmm0_bits" if ("xmm0" in self._ret_kinds_seen) else "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        # Compute entry signature up to max arg index
        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        param_kinds: list[str] = []
        for i in range(max_slot + 1):
            param_kinds.append(resolved_entry_xmm.get(i, "u64"))

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if self._escaped_calls:
            if not self.v2 or frame_bytes > 4096:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel
            min_e_off = min(e for _cr, _ai, e in self._escaped_calls)
            max_e_off = max(e for _cr, _ai, e in self._escaped_calls)
            if max_e_off > snap_frame_hi - 4 or min_e_off < -4096:
                raise LiftError("escaped_stack_overlaps_spill")
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(128, max(8, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                wlen = min(32, snap_frame_hi - e_off)
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        all_used_vec = set(self.used_xmms) | set(self.used_ymms)

        return DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(all_used_vec),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=self.v2,
        )

    def _translate_insn(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        m = ins.mnemonic
        ops = ins.operands
        ir = ins.address - get_image_base()

        if m in ("nop", "endbr64"):
            return []

        # ----- Stack Pointer Push / Pop / Alloc / Lea -----
        if m == "push":
            op0 = ops[0]
            if op0.size != 8 and op0.type != X86_OP_IMM:
                raise LiftError("push_non64")
            st.sp_off -= 8
            soff = st.sp_off
            if soff < 0:
                self.min_spill_entry_rel = min(self.min_spill_entry_rel, soff)
            self._note_stk_access(soff, 8)
            val_e, canon_s, mem_s = self._read_op_int(ins, op0, 8, allow_uninit_save=True)
            is_taint = (canon_s in st.tainted_regs) or (mem_s is not None and any((mem_s + k) in st.tainted_stk for k in range(8)))
            self._write_stk_defined(soff, 8, is_taint, is_spill_save=True)
            addr = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
            return [f"x64match::phase5_dag::write_mem<uint64_t>({addr}, {val_e});"]

        if m == "pop":
            op0 = ops[0]
            if op0.size != 8:
                raise LiftError("pop_non64")
            soff = st.sp_off
            self._note_stk_access(soff, 8)
            st.sp_off += 8
            st.stk_alias["rsp"] = st.sp_off
            addr = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
            is_taint = any((soff + k) in st.tainted_stk for k in range(8))
            stmt = self._write_op_int(ins, op0, 8, f"x64match::phase5_dag::read_mem<uint64_t>({addr})", res_tainted=is_taint)
            if op0.type == X86_OP_REG:
                rn = ins.reg_name(op0.reg)
                canon = GPR_TABLE[rn][0]
                if canon == "rsp":
                    raise LiftError("pop_rsp")
            return [stmt]

        if m in ("sub", "add") and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
            if ops[1].type != X86_OP_IMM:
                raise LiftError("dynamic_sp")
            delta = ops[1].imm
            if m == "sub":
                st.sp_off -= delta
            else:
                st.sp_off += delta
            st.stk_alias["rsp"] = st.sp_off
            return []

        if m == "lea":
            dst_rn = ins.reg_name(ops[0].reg)
            d_canon, dw, _, _ = GPR_TABLE[dst_rn]
            if dw not in (4, 8):
                raise LiftError("lea_narrow")
            op1 = ops[1]
            addr, is_stk, stk_off = self._eval_mem(ins, op1, 1, is_lea=True)
            if is_stk and stk_off is not None and dw == 8:
                st.stk_alias[d_canon] = stk_off
                st.tainted_regs.add(d_canon)
                self._mark_gpr_write(d_canon)
                return [f"r_{d_canon} = {addr};"]
            if is_stk:
                st.stk_alias.pop(d_canon, None)
                st.tainted_regs.add(d_canon)
            else:
                st.stk_alias.pop(d_canon, None)
                st.tainted_regs.discard(d_canon)
            stmt, _ = self._gpr_write_stmt(dst_rn, addr)
            return [stmt]

        # ----- Control Flow -----
        if m == "ret":
            if "rax" in st.tainted_regs:
                raise LiftError("ret_stack_tainted")
            use_xmm0 = (0 in st.defined_xmms) and ("rax" not in st.defined_gprs)
            if use_xmm0:
                self._ret_kinds_seen.add("xmm0")
                self._mark_xmm_read(ins, 0)
                return ["return __DAG_RET_XMM0__;"]
            if "rax" in st.defined_gprs:
                self._ret_kinds_seen.add("rax")
                self._mark_gpr_read(ins, "rax", None)
                return ["return r_rax;"]
            self._ret_kinds_seen.add("none")
            return ["return __DAG_RET_NONE__;"]

        if m == "jmp":
            tgt = self.pe.rip_target(ins)
            assert tgt is not None
            if self.rva <= tgt < self.rva + self.sz:
                self.referenced_labels.add(tgt)
                return [f"goto bb_{tgt:08x};"]
            # Tail call!
            stmt, _ret_x = self._emit_call_or_tail(ins, tgt, is_tail=True)
            return stmt

        if m in JCC_MAP:
            self._mark_flags_read(ins)
            self.branch_count += 1
            tgt = self.pe.rip_target(ins)
            assert tgt is not None
            cc = JCC_MAP[m]
            self.referenced_labels.add(tgt)
            return [f"if ({self._cc_expr(cc)}) goto bb_{tgt:08x};"]

        if m == "call":
            tgt = self.pe.rip_target(ins)
            assert tgt is not None
            stmts, _ = self._emit_call_or_tail(ins, tgt, is_tail=False)
            return stmts

        # ----- Data Movement & Sign Extensions -----
        if m in ("mov", "movabs"):
            w = ops[0].size
            if (
                self.v2
                and ops[0].type == X86_OP_REG
                and w == 8
                and ops[1].type == X86_OP_MEM
                and ops[1].mem.segment == X86_REG_GS
                and ops[1].mem.base == 0
                and ops[1].mem.index == 0
                and ops[1].mem.disp == 0x58
            ):
                return [self._write_op_int(ins, ops[0], 8, "x64match::win64::GetTlsPtrArrayVa()")]

            copied_ai: int | None = None
            copied_dst: str | None = None
            copied_stk: int | None = None
            src_stk_save: int | None = None
            src_arg_save: int | None = None
            reload_stk_slot: int | None = None
            is_spill_gpr_save = False
            if ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and w == 8:
                sr = ins.reg_name(ops[1].reg)
                dr = ins.reg_name(ops[0].reg)
                sc = GPR_TABLE[sr][0]
                dc = GPR_TABLE[dr][0]
                if dc == "rsp":
                    if sc not in st.stk_alias:
                        raise LiftError("mov_rsp_unknown")
                    st.sp_off = st.stk_alias[sc]
                    st.stk_alias["rsp"] = st.sp_off
                    return []
                if sc in st.stk_alias:
                    copied_stk = st.stk_alias[sc]
                copied_dst = dc
                copied_ai = st.arg_alias.get(sc)
            elif ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
                raise LiftError("mov_rsp_mem")

            if self.v2 and w == 8 and ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG:
                sr = ins.reg_name(ops[1].reg)
                sc = GPR_TABLE[sr][0]
                if sc in st.stk_alias:
                    src_stk_save = st.stk_alias[sc]
                if sc in st.arg_alias:
                    src_arg_save = st.arg_alias[sc]
                if sc in CALLEE_SAVED_GPRS and sc not in st.defined_gprs:
                    is_spill_gpr_save = True

            src_e, c_s, m_s = self._read_op_int(ins, ops[1], w, allow_uninit_save=(ops[0].type == X86_OP_MEM))
            if self.v2 and w == 8 and ops[0].type == X86_OP_REG and m_s is not None:
                if m_s in st.stk_slot_alias:
                    copied_stk = st.stk_slot_alias[m_s]
                    copied_dst = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                if m_s in st.arg_slot_alias:
                    copied_ai = st.arg_slot_alias[m_s]
                    copied_dst = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
            is_taint = (c_s in st.tainted_regs) or (m_s is not None and any((m_s + k) in st.tainted_stk for k in range(w)))
            w_stmt = self._write_op_int(ins, ops[0], w, src_e, res_tainted=is_taint)
            if is_spill_gpr_save and ops[0].type == X86_OP_MEM:
                _a_unused, is_stk_w, w_soff = self._eval_mem(ins, ops[0], w, is_write=True)
                if is_stk_w and w_soff is not None and w_soff < 0:
                    self.min_spill_entry_rel = min(self.min_spill_entry_rel, w_soff)
            if self.v2 and ops[0].type == X86_OP_MEM and w == 8:
                _a_u2, is_stk_w2, w_soff2 = self._eval_mem(ins, ops[0], w, is_write=True)
                if is_stk_w2 and w_soff2 is not None:
                    if src_stk_save is not None:
                        st.stk_slot_alias[w_soff2] = src_stk_save
                    else:
                        st.stk_slot_alias.pop(w_soff2, None)
                    if src_arg_save is not None:
                        st.arg_slot_alias[w_soff2] = src_arg_save
                    else:
                        st.arg_slot_alias.pop(w_soff2, None)
            if copied_dst is not None:
                if copied_ai is not None:
                    st.arg_alias[copied_dst] = copied_ai
                if copied_stk is not None:
                    st.stk_alias[copied_dst] = copied_stk
            return [w_stmt]

        if m == "movzx":
            dw = ops[0].size
            sw = ops[1].size
            src_e, _, _ = self._read_op_int(ins, ops[1], sw)
            return [self._write_op_int(ins, ops[0], dw, f"static_cast<{UINT_TYPES[dw]}>({src_e})")]

        if m in ("movsx", "movsxd"):
            dw = ops[0].size
            sw = ops[1].size
            src_e, _, _ = self._read_op_int(ins, ops[1], sw)
            st_in = SINT_TYPES[sw]
            st_out = SINT_TYPES[dw]
            ut_out = UINT_TYPES[dw]
            expr = f"static_cast<{ut_out}>(static_cast<{st_out}>(static_cast<{st_in}>({src_e})))"
            return [self._write_op_int(ins, ops[0], dw, expr)]

        if m in ("cbw", "cwde", "cdqe"):
            if m == "cbw":
                e, _, _ = self._read_op_int(ins, ops[0] if ops else _DummyOp("al", 1), 1) if False else (None, None, None)
                self._mark_gpr_read(ins, "rax", None)
                self._mark_gpr_write("rax")
                return ["r_rax = x64match::phase5_dag::write_lo16(r_rax, static_cast<uint16_t>(static_cast<int16_t>(static_cast<int8_t>(r_rax & 0xFFULL))));"]
            if m == "cwde":
                self._mark_gpr_read(ins, "rax", None)
                self._mark_gpr_write("rax")
                return ["r_rax = x64match::phase5_dag::write_lo32(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(r_rax & 0xFFFFULL))));"]
            self._mark_gpr_read(ins, "rax", None)
            self._mark_gpr_write("rax")
            return ["r_rax = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(r_rax)));"]

        if m in ("cwd", "cdq", "cqo"):
            self._mark_gpr_read(ins, "rax", None)
            self._mark_gpr_write("rdx")
            if m == "cwd":
                return ["r_rdx = x64match::phase5_dag::write_lo16(r_rdx, static_cast<uint16_t>((static_cast<int16_t>(r_rax & 0xFFFFULL) < 0) ? 0xFFFFU : 0U));"]
            if m == "cdq":
                return ["r_rdx = (static_cast<int32_t>(r_rax) < 0) ? 0xFFFFFFFFULL : 0ULL;"]
            return ["r_rdx = (static_cast<int64_t>(r_rax) < 0) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;"]

        if m == "xchg":
            if ops[0].type != X86_OP_REG or ops[1].type != X86_OP_REG:
                raise LiftError("xchg_mem")
            w = ops[0].size
            rn0 = ins.reg_name(ops[0].reg)
            rn1 = ins.reg_name(ops[1].reg)
            if GPR_TABLE[rn0][0] == GPR_TABLE[rn1][0]:
                return []
            e0, c0, _ = self._read_op_int(ins, ops[0], w)
            e1, c1, _ = self._read_op_int(ins, ops[1], w)
            t0 = c0 in st.tainted_regs
            t1 = c1 in st.tainted_regs
            s0 = self._write_op_int(ins, ops[0], w, "xv1", res_tainted=t1)
            s1 = self._write_op_int(ins, ops[1], w, "xv0", res_tainted=t0)
            ut = UINT_TYPES[w]
            return [f"{{ const {ut} xv0 = {e0}; const {ut} xv1 = {e1}; {s0} {s1} }}"]

        if m in SETCC_MAP:
            self._mark_flags_read(ins)
            cc = SETCC_MAP[m]
            return [self._write_op_int(ins, ops[0], 1, f"({self._cc_expr(cc)} ? 1U : 0U)")]

        if m in CMOVCC_MAP:
            self._mark_flags_read(ins)
            cc = CMOVCC_MAP[m]
            w = ops[0].size
            dst_rn = ins.reg_name(ops[0].reg)
            d_expr, d_canon, _ = self._read_op_int(ins, ops[0], w)
            s_expr, s_canon, s_mem = self._read_op_int(ins, ops[1], w)
            d_t = d_canon in st.tainted_regs
            s_t = (s_canon in st.tainted_regs) or (s_mem is not None and any((s_mem + k) in st.tainted_stk for k in range(w)))
            # Note: on x86-64, 32-bit cmovCC zero-extends dst unconditionally!
            stmt = self._write_op_int(ins, ops[0], w, f"({self._cc_expr(cc)} ? ({s_expr}) : ({d_expr}))", res_tainted=(d_t or s_t))
            return [stmt]

        # ----- Flags & Arithmetic / Logic -----
        if m == "cmp":
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            if ops[1].type == X86_OP_IMM:
                imm_u = ops[1].imm & ((1 << (w * 8)) - 1)
                if ops[0].type == X86_OP_REG:
                    c0 = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                    ai0 = st.arg_alias.get(c0)
                    if ai0 is not None:
                        if (ai0, imm_u) not in self.cmp_arg_imms and len(self.cmp_arg_imms) < 8:
                            self.cmp_arg_imms.append((ai0, imm_u))
                    elif imm_u not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                        self.cmp_other_imms.append(imm_u)
                elif ops[0].type == X86_OP_MEM and ops[0].mem.base != 0 and ops[0].mem.index == 0:
                    b_canon = GPR_TABLE.get(ins.reg_name(ops[0].mem.base), ("",))[0]
                    b_ai = st.arg_alias.get(b_canon)
                    if b_ai is not None and w in (1, 2, 4, 8):
                        tup = (b_ai, int(ops[0].mem.disp), w, imm_u)
                        if tup not in self.cmp_mem_imms and len(self.cmp_mem_imms) < 10:
                            self.cmp_mem_imms.append(tup)
                    elif imm_u not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                        self.cmp_other_imms.append(imm_u)
            self._mark_flags_write()
            return [f"fl = x64match::phase5_dag::cmp_flags<{ut}>({e0}, {e1});"]

        if m == "test":
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            if self.v2 and ops[1].type == X86_OP_IMM:
                imm_u = ops[1].imm & ((1 << (w * 8)) - 1)
                if ops[0].type == X86_OP_REG:
                    c0 = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                    ai0 = st.arg_alias.get(c0)
                    if ai0 is not None:
                        for v_try in (imm_u, 0):
                            if (ai0, v_try) not in self.cmp_arg_imms and len(self.cmp_arg_imms) < 8:
                                self.cmp_arg_imms.append((ai0, v_try))
                    elif imm_u not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                        self.cmp_other_imms.append(imm_u)
                elif ops[0].type == X86_OP_MEM and ops[0].mem.base != 0 and ops[0].mem.index == 0:
                    b_canon = GPR_TABLE.get(ins.reg_name(ops[0].mem.base), ("",))[0]
                    b_ai = st.arg_alias.get(b_canon)
                    if b_ai is not None and w in (1, 2, 4, 8):
                        for v_try in (imm_u, 0):
                            tup = (b_ai, int(ops[0].mem.disp), w, v_try)
                            if tup not in self.cmp_mem_imms and len(self.cmp_mem_imms) < 10:
                                self.cmp_mem_imms.append(tup)
                    elif imm_u not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                        self.cmp_other_imms.append(imm_u)
            self._mark_flags_write()
            return [f"fl = x64match::phase5_dag::logic_flags<{ut}>(static_cast<{ut}>(({e0}) & ({e1})));"]

        if m in ("xor", "sub") and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg and ops[0].size in (4, 8):
            w = ops[0].size
            ut = UINT_TYPES[w]
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "0ULL", res_tainted=False)
            return [f"{{ {wstmt} fl = x64match::phase5_dag::logic_flags<{ut}>(0); }}"]

        if m in ("add", "sub", "adc", "sbb"):
            w = ops[0].size
            ut = UINT_TYPES[w]
            if m in ("adc", "sbb"):
                self._mark_flags_read(ins)
            e0, c0, m0 = self._read_op_int(ins, ops[0], w)
            e1, c1, m1 = self._read_op_int(ins, ops[1], w)
            t0 = (c0 in st.tainted_regs) or (m0 is not None and any((m0 + k) in st.tainted_stk for k in range(w)))
            t1 = (c1 in st.tainted_regs) or (m1 is not None and any((m1 + k) in st.tainted_stk for k in range(w)))
            new_stk_alias: tuple[str, int] | None = None
            if (
                self.v2
                and m in ("add", "sub")
                and w == 8
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_IMM
                and c0 in st.stk_alias
            ):
                s_imm = _sext64(ops[1].imm, 64)
                if s_imm >= (1 << 63):
                    s_imm -= (1 << 64)
                cand_off = st.stk_alias[c0] + (s_imm if m == "add" else -s_imm)
                if -4096 <= cand_off < 0x100:
                    new_stk_alias = (c0, cand_off)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res", res_tainted=(t0 or t1))
            if new_stk_alias is not None:
                st.stk_alias[new_stk_alias[0]] = new_stk_alias[1]
            if m == "add":
                return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::add_flags<{ut}>({e0}, {e1}, res); {wstmt} }}"]
            if m == "sub":
                return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::sub_flags<{ut}>({e0}, {e1}, res); {wstmt} }}"]
            fn_m = "adc_flags" if m == "adc" else "sbb_flags"
            return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::{fn_m}<{ut}>({e0}, {e1}, fl.cf, res); {wstmt} }}"]

        if m in ("inc", "dec"):
            w = ops[0].size
            ut = UINT_TYPES[w]
            # inc/dec preserve CF! Ensure CF has a defined value (0 if uninit ok cleanly)
            self.uses_flags = True
            e0, c0, m0 = self._read_op_int(ins, ops[0], w)
            t0 = (c0 in st.tainted_regs) or (m0 is not None and any((m0 + k) in st.tainted_stk for k in range(w)))
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res", res_tainted=t0)
            fn_m = "inc_flags" if m == "inc" else "dec_flags"
            return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::{fn_m}<{ut}>({e0}, fl, res); {wstmt} }}"]

        if m == "neg":
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::neg_flags<{ut}>({e0}, res); {wstmt} }}"]

        if m == "not":
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            return [self._write_op_int(ins, ops[0], w, f"static_cast<{ut}>(~({e0}))")]

        if m in ("and", "or", "xor"):
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            op_ch = {"and": "&", "or": "|", "xor": "^"}[m]
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ const {ut} res = static_cast<{ut}>(({e0}) {op_ch} ({e1})); fl = x64match::phase5_dag::logic_flags<{ut}>(res); {wstmt} }}"]

        if m == "andn":
            w = ops[0].size
            ut = UINT_TYPES[w]
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            e2, _, _ = self._read_op_int(ins, ops[2], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ const {ut} res = static_cast<{ut}>((~({e1})) & ({e2})); fl = x64match::phase5_dag::logic_flags<{ut}>(res); {wstmt} }}"]

        if m == "bextr":
            w = ops[0].size
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            e2, _, _ = self._read_op_int(ins, ops[2], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ const uint64_t res = x64match::phase5_dag::bextr_x({e1}, {e2}, {w * 8}U); fl = x64match::phase5_dag::logic_flags<{UINT_TYPES[w]}>(static_cast<{UINT_TYPES[w]}>(res)); {wstmt} }}"]

        if m in ("blsi", "blsr", "blsmsk"):
            w = ops[0].size
            ut = UINT_TYPES[w]
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            expr = {
                "blsi": f"static_cast<{ut}>(v & static_cast<{ut}>(0 - v))",
                "blsr": f"static_cast<{ut}>(v & static_cast<{ut}>(v - 1))",
                "blsmsk": f"static_cast<{ut}>(v ^ static_cast<{ut}>(v - 1))",
            }[m]
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            cf_expr = "(v != 0 ? 1U : 0U)" if m != "blsmsk" else "(v == 0 ? 1U : 0U)"
            return [f"{{ const {ut} v = {e1}; const {ut} res = {expr}; fl = x64match::phase5_dag::logic_flags<{ut}>(res); fl.cf = static_cast<uint8_t>({cf_expr}); {wstmt} }}"]

        # ----- Shifts / Rotates / Bit Tests -----
        if m in ("shl", "sal", "shr", "sar", "rol", "ror"):
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            if len(ops) == 1:
                c_expr = "1U"
            elif ops[1].type == X86_OP_IMM:
                c_expr = f"{ops[1].imm & 0xFF}U"
            else:
                ce, _, _ = self._read_op_int(ins, ops[1], 1)
                c_expr = f"static_cast<unsigned>({ce})"
            if m in ("rol", "ror"):
                self.uses_flags = True
                self._mark_flags_write()
                fn_r = "rotl_x" if m == "rol" else "rotr_x"
                wstmt = self._write_op_int(ins, ops[0], w, "res")
                return [f"{{ const {ut} res = x64match::phase5_dag::{fn_r}<{ut}>({e0}, {c_expr}); {wstmt} }}"]
            self.uses_flags = True
            self._mark_flags_write()
            fn_s = "shl_flags" if m in ("shl", "sal") else ("shr_flags" if m == "shr" else "sar_flags")
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::{fn_s}<{ut}>({e0}, {c_expr}, fl, res); {wstmt} }}"]

        if m in ("shlx", "shrx", "sarx"):
            w = ops[0].size
            ut = UINT_TYPES[w]
            mask = 63 if w == 8 else 31
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            e2, _, _ = self._read_op_int(ins, ops[2], w)
            if m == "sarx":
                expr = f"x64match::phase5_dag::sar_x<{ut}>({e1}, static_cast<unsigned>({e2}))"
            else:
                op_s = "<<" if m == "shlx" else ">>"
                expr = f"static_cast<{ut}>(({e1}) {op_s} (static_cast<unsigned>({e2}) & {mask}U))"
            return [self._write_op_int(ins, ops[0], w, expr)]

        if m == "rorx":
            w = ops[0].size
            ut = UINT_TYPES[w]
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            return [self._write_op_int(ins, ops[0], w, f"x64match::phase5_dag::rotr_x<{ut}>({e1}, {ops[2].imm & 0xFF}U)")]

        if m in ("bt", "bts", "btr", "btc"):
            if ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG:
                raise LiftError("bt_mem_reg")
            w = ops[0].size
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            bw = 1 if ops[1].type == X86_OP_IMM else w
            e1, _, _ = self._read_op_int(ins, ops[1], bw)
            self.uses_flags = True
            self._mark_flags_write()
            if m == "bt":
                return [f"fl = x64match::phase5_dag::bt_flags(static_cast<uint64_t>({e0}), static_cast<uint64_t>({e1}), fl, {w * 8}U);"]
            bit_mask = f"(static_cast<{ut}>(1) << (static_cast<unsigned>({e1}) & {w * 8 - 1}U))"
            new_v = {"bts": f"({e0}) | {bit_mask}", "btr": f"({e0}) & ~{bit_mask}", "btc": f"({e0}) ^ {bit_mask}"}[m]
            wstmt = self._write_op_int(ins, ops[0], w, "nv")
            return [f"{{ const {ut} ov = {e0}; fl = x64match::phase5_dag::bt_flags(static_cast<uint64_t>(ov), static_cast<uint64_t>({e1}), fl, {w * 8}U); const {ut} nv = static_cast<{ut}>({new_v}); {wstmt} }}"]

        if m in ("bsf", "bsr"):
            w = ops[0].size
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            self._mark_flags_write()
            d_e, _, _ = self._read_op_int(ins, ops[0], w, allow_uninit_save=True)
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            if m == "bsf":
                calc = f"x64match::phase5_dag::tzcnt_x(v, {w * 8}U)"
            else:
                calc = f"({w * 8 - 1}ULL - x64match::phase5_dag::lzcnt_x(v, {w * 8}U))"
            return [f"{{ const uint64_t v = static_cast<uint64_t>({e1}); const uint64_t res = (v == 0) ? static_cast<uint64_t>({d_e}) : {calc}; fl.zf = static_cast<uint8_t>(v == 0); {wstmt} }}"]

        if m == "tzcnt":
            w = ops[0].size
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ const uint64_t v = static_cast<uint64_t>({e1}); const uint64_t res = x64match::phase5_dag::tzcnt_x(v, {w * 8}U); fl.cf = static_cast<uint8_t>(v == 0); fl.zf = static_cast<uint8_t>(res == 0); {wstmt} }}"]

        if m == "popcnt":
            w = ops[0].size
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ const uint64_t res = x64match::phase5_dag::popcnt_x(static_cast<uint64_t>({e1}), {w * 8}U); fl = x64match::phase5_dag::Flags{{0, static_cast<uint8_t>(res == 0), 0, 0, 0}}; {wstmt} }}"]

        if m == "bswap":
            w = ops[0].size
            if w not in (4, 8):
                raise LiftError("bswap16")
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            fn_b = "bswap32" if w == 4 else "bswap64"
            return [self._write_op_int(ins, ops[0], w, f"x64match::phase5_dag::{fn_b}({e0})")]

        if m == "movbe":
            w = ops[0].size
            if w not in (2, 4, 8):
                raise LiftError(f"movbe_w{w}")
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            fn_b = {2: "bswap16", 4: "bswap32", 8: "bswap64"}[w]
            return [self._write_op_int(ins, ops[0], w, f"x64match::phase5_dag::{fn_b}({e1})")]

        if m == "bzhi":
            w = ops[0].size
            if w not in (4, 8):
                raise LiftError(f"bzhi_w{w}")
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            e2, _, _ = self._read_op_int(ins, ops[2], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, f"static_cast<{UINT_TYPES[w]}>(res)")
            return [f"{{ const uint64_t res = x64match::phase5_dag::bzhi_x(static_cast<uint64_t>({e1}), static_cast<uint64_t>({e2}), {w * 8}U, fl); {wstmt} }}"]

        if m in ("shld", "shrd"):
            w = ops[0].size
            if w not in (2, 4, 8):
                raise LiftError(f"{m}_w{w}")
            ut = UINT_TYPES[w]
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            if len(ops) == 2 or ops[2].type == X86_OP_IMM:
                c_expr = f"{(ops[2].imm & 0xFF) if len(ops) >= 3 else 1}U"
            else:
                ce, _, _ = self._read_op_int(ins, ops[2], 1)
                c_expr = f"static_cast<unsigned>({ce})"
            self.uses_flags = True
            self._mark_flags_write()
            fn_sh = "shld_flags" if m == "shld" else "shrd_flags"
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::{fn_sh}<{ut}>({e0}, {e1}, {c_expr}, fl, res); {wstmt} }}"]

        if m == "mulx":
            w = ops[0].size
            if w not in (4, 8):
                raise LiftError(f"mulx_w{w}")
            rdx_e, _, _, _ = self._gpr_read_expr(ins, "edx" if w == 4 else "rdx")
            src_e, _, _ = self._read_op_int(ins, ops[2], w)
            w_lo = self._write_op_int(ins, ops[1], w, "mx_lo")
            w_hi = self._write_op_int(ins, ops[0], w, "mx_hi")
            if w == 8:
                return [f"{{ uint64_t mx_hi = 0; const uint64_t mx_lo = x64match::phase5_dag::mul64_step(static_cast<uint64_t>({rdx_e}), static_cast<uint64_t>({src_e}), mx_hi); {w_lo} {w_hi} }}"]
            return [f"{{ const uint64_t prod = static_cast<uint64_t>({rdx_e}) * static_cast<uint64_t>({src_e}); const uint32_t mx_lo = static_cast<uint32_t>(prod); const uint32_t mx_hi = static_cast<uint32_t>(prod >> 32); {w_lo} {w_hi} }}"]

        if m.startswith("lock "):
            base_lock = m[5:]
            w = ops[0].size
            if ops[0].type != X86_OP_MEM or w not in (1, 2, 4, 8):
                raise LiftError(f"bad_lock:{m}")
            ut = UINT_TYPES[w]
            addr, is_stk_l, soff_l = self._eval_mem(ins, ops[0], w, is_write=True)
            if is_stk_l:
                self._write_stk_defined(soff_l, w, False)
            if base_lock in ("inc", "dec"):
                self.uses_flags = True
                self._mark_flags_write()
                is_dec_s = "true" if base_lock == "dec" else "false"
                return [f"fl = x64match::phase5_dag::lock_incdec_flags<{ut}>({addr}, {is_dec_s}, fl);"]
            if base_lock in ("and", "or", "xor"):
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                self._mark_flags_write()
                kind_i = {"and": 0, "or": 1, "xor": 2}[base_lock]
                return [f"fl = x64match::phase5_dag::lock_logic_flags<{ut}>({addr}, {e1}, {kind_i});"]
            if base_lock == "add":
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                self._mark_flags_write()
                return [f"{{ {ut} dummy_old = 0; fl = x64match::phase5_dag::lock_xadd_flags<{ut}>({addr}, {e1}, dummy_old); }}"]
            if base_lock == "sub":
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                self._mark_flags_write()
                return [f"fl = x64match::phase5_dag::lock_sub_flags<{ut}>({addr}, {e1});"]
            if base_lock == "xadd":
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                self._mark_flags_write()
                wstmt = self._write_op_int(ins, ops[1], w, "old_v")
                return [f"{{ {ut} old_v = 0; fl = x64match::phase5_dag::lock_xadd_flags<{ut}>({addr}, {e1}, old_v); {wstmt} }}"]
            if base_lock == "cmpxchg":
                eax_name = {1: "al", 2: "ax", 4: "eax", 8: "rax"}[w]
                ae, _, _, _ = self._gpr_read_expr(ins, eax_name)
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                self._mark_flags_write()
                w_eax, _ = self._gpr_write_stmt(eax_name, "eax_io")
                return [f"{{ {ut} eax_io = static_cast<{ut}>({ae}); fl = x64match::phase5_dag::lock_cmpxchg_flags<{ut}>({addr}, {e1}, eax_io); {w_eax} }}"]
            raise LiftError(f"unsupported_lock:{m}")

        # ----- Multiply / Divide -----
        if m == "imul":
            if len(ops) == 1:
                w = ops[0].size
                self._mark_gpr_read(ins, "rax", None)
                self._mark_gpr_write("rax")
                e0, _, _ = self._read_op_int(ins, ops[0], w)
                if w == 8:
                    self._mark_gpr_write("rdx")
                    return [f"{{ uint64_t hi = 0; r_rax = x64match::phase5_dag::imul64_step(static_cast<int64_t>(r_rax), static_cast<int64_t>({e0}), hi); r_rdx = hi; }}"]
                if w == 4:
                    self._mark_gpr_write("rdx")
                    return [f"{{ const uint64_t prod = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(r_rax)) * static_cast<int64_t>(static_cast<int32_t>({e0}))); r_rax = x64match::phase5_dag::write_lo32(prod); r_rdx = x64match::phase5_dag::write_lo32(prod >> 32); }}"]
                raise LiftError(f"imul1_w{w}")
            w = ops[0].size
            ut = UINT_TYPES[w]
            st_t = SINT_TYPES[w]
            if len(ops) == 2:
                e0, _, _ = self._read_op_int(ins, ops[0], w)
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                return [self._write_op_int(ins, ops[0], w, f"static_cast<{ut}>(static_cast<{st_t}>({e0}) * static_cast<{st_t}>({e1}))")]
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            imm_s = _sext64(ops[2].imm, 64)
            return [self._write_op_int(ins, ops[0], w, f"static_cast<{ut}>(static_cast<{st_t}>({e1}) * static_cast<{st_t}>({_u64_lit(imm_s)}))")]

        if m == "mul":
            w = ops[0].size
            self._mark_gpr_read(ins, "rax", None)
            self._mark_gpr_write("rax")
            self._mark_gpr_write("rdx")
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            if w == 8:
                return [f"{{ uint64_t hi = 0; r_rax = x64match::phase5_dag::mul64_step(r_rax, static_cast<uint64_t>({e0}), hi); r_rdx = hi; }}"]
            if w == 4:
                return [f"{{ const uint64_t prod = static_cast<uint64_t>(static_cast<uint32_t>(r_rax)) * static_cast<uint64_t>({e0}); r_rax = x64match::phase5_dag::write_lo32(prod); r_rdx = x64match::phase5_dag::write_lo32(prod >> 32); }}"]
            raise LiftError(f"mul_w{w}")

        if m in ("div", "idiv"):
            w = ops[0].size
            self._saw_div = True
            self._mark_gpr_read(ins, "rax", None)
            self._mark_gpr_read(ins, "rdx", None)
            self._mark_gpr_write("rax")
            self._mark_gpr_write("rdx")
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            if w == 8:
                fn_d = "idiv64_step" if m == "idiv" else "div64_step"
                ct = "int64_t" if m == "idiv" else "uint64_t"
                return [f"{{ uint64_t rem = 0; r_rax = x64match::phase5_dag::{fn_d}(r_rax, r_rdx, static_cast<{ct}>({e0}), rem); r_rdx = rem; }}"]
            if w == 4:
                if m == "idiv":
                    return [f"{{ const int64_t num = static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(r_rdx)) << 32) | static_cast<uint32_t>(r_rax)); const int64_t dv = static_cast<int64_t>(static_cast<int32_t>({e0})); r_rax = x64match::phase5_dag::write_lo32(static_cast<uint64_t>(num / dv)); r_rdx = x64match::phase5_dag::write_lo32(static_cast<uint64_t>(num % dv)); }}"]
                return [f"{{ const uint64_t num = (static_cast<uint64_t>(static_cast<uint32_t>(r_rdx)) << 32) | static_cast<uint32_t>(r_rax); const uint64_t dv = static_cast<uint64_t>({e0}); r_rax = x64match::phase5_dag::write_lo32(num / dv); r_rdx = x64match::phase5_dag::write_lo32(num % dv); }}"]
            raise LiftError(f"{m}_w{w}")

        # ----- SIMD / AVX / FMA -----
        return self._translate_simd(ins)

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        pk_list: list[str] = []
        call_args: list[str] = []
        arg_gpr_names = ["rcx", "rdx", "r8", "r9"]
        escaped_offsets_here: list[int] = []

        if self.v2:
            slot_kinds, r_int, r_xmm = inspect_callee_arity_v2(self.pe, tgt_rva, self.arity_cache)
            if any(k in ("v128", "mixed") for k in slot_kinds.values()):
                raise LiftError("callee_v128_or_mixed")
            if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
                raise LiftError("callee_mixed_slot")
            xmm_mask = sum(
                (1 if slot_kinds[i] == "f32" else (2 if slot_kinds[i] == "f64" else 3)) << (i * 2)
                for i in r_xmm if i < 4
            )
            max_idx = max(r_int + r_xmm, default=-1)
            if max_idx >= 8:
                raise LiftError("callee_gt8_args")
            r_int_set = set(r_int)
            r_xmm_set = set(r_xmm)
            wcode_by_slot: dict[int, int] = {}
            for si in range(max_idx + 1):
                if si in r_xmm_set:
                    sk = slot_kinds[si]
                    pk_list.append(sk)
                    self._mark_xmm_read(ins, si, read_kind=sk)
                    xv = self._xmm_var(si)
                    if sk == "f32":
                        call_args.append(f"_mm_cvtss_f32(x64match::phase5_dag::as_ps({xv}))")
                    else:
                        call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({xv}))")
                elif si < 4:
                    gn = arg_gpr_names[si]
                    if si in r_int_set:
                        sk = slot_kinds.get(si, "u64")
                        if gn in st.tainted_regs:
                            e_off = st.stk_alias.get(gn)
                            if e_off is None:
                                raise LiftError("stack_addr_escapes_to_mem")
                            if e_off > self.min_spill_entry_rel - 4 or e_off < -4096:
                                raise LiftError("stack_escape_bad_off")
                            self._escaped_calls.append((tgt_rva, si, e_off))
                            escaped_offsets_here.append(e_off)
                            sk = "u64"
                        self._mark_gpr_read(ins, gn, si)
                        pk_list.append(sk)
                        wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                        if sk == "u64":
                            call_args.append(f"r_{gn}")
                        else:
                            ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                            call_args.append(f"static_cast<{ct_s}>(r_{gn})")
                    else:
                        pk_list.append("u64")
                        call_args.append("0ULL")
                else:
                    if si in r_int_set:
                        sk = slot_kinds.get(si, "u64")
                        soff = st.sp_off + (0x28 if is_tail else 0x20) + (si - 4) * 8
                        self._note_stk_access(soff, 8)
                        if not any((soff + k) in st.defined_stk for k in range(8)):
                            raise LiftError("read_uninit_stack_arg_to_call")
                        if any((soff + k) in st.tainted_stk for k in range(8)):
                            e_off = st.stk_slot_alias.get(soff)
                            if e_off is None:
                                raise LiftError("stack_addr_escapes_to_mem")
                            if e_off > self.min_spill_entry_rel - 4 or e_off < -4096:
                                raise LiftError("stack_escape_bad_off")
                            self._escaped_calls.append((tgt_rva, si, e_off))
                            escaped_offsets_here.append(e_off)
                            sk = "u64"
                        pk_list.append(sk)
                        wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                        addr_sa = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
                        if sk == "u64":
                            call_args.append(f"x64match::phase5_dag::read_mem<uint64_t>({addr_sa})")
                        else:
                            ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                            call_args.append(f"static_cast<{ct_s}>(x64match::phase5_dag::read_mem<uint64_t>({addr_sa}))")
                    else:
                        pk_list.append("u64")
                        call_args.append("0ULL")
            int_wmask = sum(wc << (si * 3) for si, wc in wcode_by_slot.items())
            if tgt_rva in self.ext_arg_masks:
                prev_im, prev_xm = self.ext_arg_masks[tgt_rva]
                prev_raw = prev_im & 0x00FFFFFF
                merged_raw = 0
                for a_s in range(8):
                    wc_m = max((prev_raw >> (a_s * 3)) & 7, (int_wmask >> (a_s * 3)) & 7)
                    merged_raw |= wc_m << (a_s * 3)
                int_wmask = merged_raw
                xmm_mask = (prev_xm & 0xFFFF) | xmm_mask
            self.ext_arg_masks[tgt_rva] = (0xCB000000 | int_wmask, 0xCAFE0000 | xmm_mask)
        else:
            ni, nx, rg, rx = inspect_callee_arity(self.pe, tgt_rva, self.arity_cache)
            if ni > 4 or nx > 4:
                raise LiftError("callee_gt4_args")
            if set(rg) & set(rx):
                raise LiftError("callee_mixed_slot")
            n_slots = max(ni, nx)
            for si in range(n_slots):
                if si in rx:
                    pk_list.append("f128")
                    self._mark_xmm_read(ins, si)
                    call_args.append(f"x64match::phase5_dag::as_ps({self._xmm_var(si)})")
                else:
                    pk_list.append("u64")
                    gn = arg_gpr_names[si]
                    if gn in st.tainted_regs:
                        raise LiftError("stack_addr_escapes_to_call")
                    self._mark_gpr_read(ins, gn, si)
                    call_args.append(f"r_{gn}")

        # Look ahead cleanly: check rest of block (and successor block in v2) for xmm0 read before write vs rax
        ret_is_xmm = False
        if not is_tail:
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
            pos_i = [x.address for x in cur_bb.insns].index(ins.address)
            scan_seq = list(cur_bb.insns[pos_i + 1 :])
            if self.v2 and len(cur_bb.succs) == 1 and cur_bb.succs[0] in bb_by_rva:
                scan_seq.extend(bb_by_rva[cur_bb.succs[0]].insns[:10])
            for nxt in scan_seq:
                nm = nxt.mnemonic
                nops = nxt.operands
                if nm in ("ret", "call", "jmp"):
                    break
                xmm0_in_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                if xmm0_in_ops:
                    is_z = (
                        nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                        and (
                            (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                            or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                        )
                    )
                    is_wo0 = (
                        is_z
                        or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                        or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                    )
                    reads_xmm0 = any(oi > 0 for oi in xmm0_in_ops) or (0 in xmm0_in_ops and not is_wo0)
                    if reads_xmm0:
                        ret_is_xmm = True
                        break
                    if 0 in xmm0_in_ops and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                        ret_is_xmm = False
                        break
                mentions_rax = any(o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax" for o in nops)
                if mentions_rax:
                    ret_is_xmm = False
                    break
        else:
            ret_is_xmm = False

        if tgt_rva in self._ext_ret_votes and self._ext_ret_votes[tgt_rva] != ret_is_xmm:
            raise LiftError("callee_ret_kind_conflict")
        self._ext_ret_votes[tgt_rva] = ret_is_xmm
        if tgt_rva in self.ext_callees:
            prev_pks, _ = self.ext_callees[tgt_rva]
            n_s = max(len(prev_pks), len(pk_list))
            merged_p: list[str] = []
            for k in range(n_s):
                pa = prev_pks[k] if k < len(prev_pks) else None
                pb = pk_list[k] if k < len(pk_list) else None
                if pa is not None and pb is not None and pa != pb:
                    if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                        merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                    else:
                        raise LiftError("callee_param_conflict")
                else:
                    merged_p.append(pa or pb or "u64")
            self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
        else:
            self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            return [f"return w64_ext_{tgt_rva:08x}({', '.join(call_args)});"], ret_is_xmm

        # Normal call: clobbers caller-saved registers!
        for cg in CALLER_SAVED_GPRS:
            st.stk_alias.pop(cg, None)
            st.arg_alias.pop(cg, None)
            st.tainted_regs.discard(cg)
            st.clobbered_gprs.add(cg)
            if cg in st.defined_gprs:
                st.defined_gprs.discard(cg)
        for xi in range(6):
            st.defined_xmms.discard(xi)
            st.xmm_arg_alias.pop(xi, None)
            st.clobbered_xmms.add(xi)
        st.flags_def = False

        for e_off in escaped_offsets_here:
            hi_lim = min(self.min_spill_entry_rel, e_off + 64)
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)
                self._write_stk_defined(e_off, hi_lim - e_off, False)

        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); {w_ret} }}"], True
        self._mark_gpr_write("rax")
        return [f"{{ const uint64_t {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def _translate_simd(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        m = ins.mnemonic
        ops = ins.operands
        is_vex = m.startswith("v")
        base_m = m[1:] if is_vex else m

        if m == "vzeroupper":
            if not self.used_ymms:
                return []
            return [
                f"y_{yi} = x64match::phase5_dag::ymm_zext_lo128(x64match::phase5_dag::ymm_lo128(y_{yi}));"
                for yi in sorted(self.used_ymms & st.defined_xmms)
            ]

        is_ymm = self.v2 and any(o.type == X86_OP_REG and ins.reg_name(o.reg) in YMM_TABLE for o in ops)
        pfx = "_mm256_" if is_ymm else "_mm_"
        si_suf = "si256" if is_ymm else "si128"
        rtable = YMM_TABLE if is_ymm else XMM_TABLE

        def _read_vec(op: Any, lk_128: str = "128", *, allow_uninit_save: bool = False, read_kind: str | None = None) -> str:
            if is_ymm:
                lk256 = {"128": "256", "b32": "b32", "b64": "b64", "b128": "b128"}[lk_128]
                return self._read_op_ymm(ins, op, lk256)
            return self._read_op_xmm(ins, op, lk_128, allow_uninit_save=allow_uninit_save, read_kind=read_kind)

        def _write_vec(di: int, rhs: str) -> str:
            if is_ymm:
                return self._write_ymm_stmt(di, rhs)
            return self._write_xmm_stmt(di, rhs, is_vex=is_vex)

        def _to_fp(is_pd: bool, expr: str) -> str:
            fn = ("as_pd256" if is_pd else "as_ps256") if is_ymm else ("as_pd" if is_pd else "as_ps")
            return f"x64match::phase5_dag::{fn}({expr})"

        def _fr_fp(is_pd: bool, expr: str) -> str:
            fn = ("from_pd256" if is_pd else "from_ps256") if is_ymm else ("from_pd" if is_pd else "from_ps")
            return f"x64match::phase5_dag::{fn}({expr})"

        # ----- Mixed-width AVX/AVX2/F16C operations -----
        if m in ("vinsertf128", "vinserti128"):
            di = YMM_TABLE[ins.reg_name(ops[0].reg)]
            e1 = self._read_op_ymm(ins, ops[1], "256")
            e2 = self._read_op_xmm(ins, ops[2], "128")
            imm = ops[3].imm & 1
            return [self._write_ymm_stmt(di, f"_mm256_inserti128_si256({e1}, {e2}, {imm})")]

        if m in ("vextractf128", "vextracti128"):
            e1 = self._read_op_ymm(ins, ops[1], "256")
            imm = ops[2].imm & 1
            core = f"_mm256_extracti128_si256({e1}, {imm})"
            if ops[0].type == X86_OP_REG:
                di = XMM_TABLE[ins.reg_name(ops[0].reg)]
                return [self._write_xmm_stmt(di, core, is_vex=True)]
            addr, is_s, soff = self._eval_mem(ins, ops[0], 16, is_write=True)
            if is_s:
                self._write_stk_defined(soff, 16, False)
            return [f"x64match::phase5_dag::xmm_store128({addr}, {core});"]

        if m in ("vbroadcastf128", "vbroadcasti128"):
            di = YMM_TABLE[ins.reg_name(ops[0].reg)]
            addr, _, _ = self._eval_mem(ins, ops[1], 16, is_write=False)
            return [self._write_ymm_stmt(di, f"x64match::phase5_dag::ymm_bcast_i128_mem({addr})")]

        if m in ("vperm2f128", "vperm2i128"):
            di = YMM_TABLE[ins.reg_name(ops[0].reg)]
            e1 = self._read_op_ymm(ins, ops[1], "256")
            e2 = self._read_op_ymm(ins, ops[2], "256")
            imm = ops[3].imm & 0xFF
            return [self._write_ymm_stmt(di, f"_mm256_permute2x128_si256({e1}, {e2}, {imm})")]

        if m in ("vpermq", "vpermpd"):
            di = YMM_TABLE[ins.reg_name(ops[0].reg)]
            e1 = self._read_op_ymm(ins, ops[1], "256")
            imm = ops[2].imm & 0xFF
            return [self._write_ymm_stmt(di, f"_mm256_permute4x64_epi64({e1}, {imm})")]

        if m in ("vpermd", "vpermps"):
            di = YMM_TABLE[ins.reg_name(ops[0].reg)]
            e1 = self._read_op_ymm(ins, ops[1], "256")
            e2 = self._read_op_ymm(ins, ops[2], "256")
            if m == "vpermd":
                return [self._write_ymm_stmt(di, f"_mm256_permutevar8x32_epi32({e2}, {e1})")]
            return [self._write_ymm_stmt(di, f"x64match::phase5_dag::from_ps256(_mm256_permutevar8x32_ps(x64match::phase5_dag::as_ps256({e2}), {e1}))")]

        if m == "vcvtps2ph":
            src_is_y = ins.reg_name(ops[1].reg) in YMM_TABLE
            e1 = self._read_op_ymm(ins, ops[1], "256") if src_is_y else self._read_op_xmm(ins, ops[1], "128")
            imm = ops[2].imm & 0xFF
            core = (
                f"_mm256_cvtps_ph(x64match::phase5_dag::as_ps256({e1}), {imm})"
                if src_is_y
                else f"_mm_cvtps_ph(x64match::phase5_dag::as_ps({e1}), {imm})"
            )
            if ops[0].type == X86_OP_REG:
                di = XMM_TABLE[ins.reg_name(ops[0].reg)]
                return [self._write_xmm_stmt(di, core, is_vex=True)]
            w_out = 16 if src_is_y else 8
            addr, is_s, soff = self._eval_mem(ins, ops[0], w_out, is_write=True)
            if is_s:
                self._write_stk_defined(soff, w_out, False)
            fn_s = "xmm_store128" if src_is_y else "xmm_store64"
            return [f"x64match::phase5_dag::{fn_s}({addr}, {core});"]

        if m == "vcvtph2ps":
            dst_is_y = ins.reg_name(ops[0].reg) in YMM_TABLE
            di = (YMM_TABLE if dst_is_y else XMM_TABLE)[ins.reg_name(ops[0].reg)]
            if ops[1].type == X86_OP_MEM:
                w_in = 16 if dst_is_y else 8
                addr, _, _ = self._eval_mem(ins, ops[1], w_in, is_write=False)
                e1 = f"x64match::phase5_dag::xmm_load128({addr})" if dst_is_y else f"x64match::phase5_dag::xmm_load64_zero({addr})"
            else:
                e1 = self._read_op_xmm(ins, ops[1], "128")
            if dst_is_y:
                return [self._write_ymm_stmt(di, f"x64match::phase5_dag::from_ps256(_mm256_cvtph_ps({e1}))")]
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps(_mm_cvtph_ps({e1}))", is_vex=True)]

        # Scalar FP comparisons
        if base_m in ("ucomiss", "comiss", "ucomisd", "comisd"):
            is_sd = base_m.endswith("sd")
            lk = "64" if is_sd else "32"
            e0 = self._read_op_xmm(ins, ops[0], lk)
            e1 = self._read_op_xmm(ins, ops[1], lk)
            fn_c = "ucomisd_flags" if is_sd else "ucomiss_flags"
            self._mark_flags_write()
            return [f"fl = x64match::phase5_dag::{fn_c}({e0}, {e1});"]

        if base_m in ("ptest", "testps", "testpd"):
            ea = _read_vec(ops[0], "128")
            eb = _read_vec(ops[1], "128")
            self._mark_flags_write()
            if base_m == "ptest":
                return [
                    f"fl = x64match::phase5_dag::Flags{{static_cast<uint8_t>({pfx}testc_{si_suf}({ea}, {eb}) != 0), static_cast<uint8_t>({pfx}testz_{si_suf}({ea}, {eb}) != 0), 0, 0, 0}};"
                ]
            suf = "pd" if base_m == "testpd" else "ps"
            is_pd = suf == "pd"
            return [
                f"fl = x64match::phase5_dag::Flags{{static_cast<uint8_t>({pfx}testc_{suf}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)}) != 0), static_cast<uint8_t>({pfx}testz_{suf}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)}) != 0), 0, 0, 0}};"
            ]

        if base_m in ("roundss", "roundps", "roundsd", "roundpd"):
            di = rtable[ins.reg_name(ops[0].reg)]
            suf = base_m[-2:]
            is_scalar = suf in ("ss", "sd")
            is_pd = suf in ("pd", "sd")
            lk = "32" if suf == "ss" else ("64" if suf == "sd" else "128")
            imm = ops[-1].imm & 0xFF
            if is_scalar:
                upper_op = ops[1] if is_vex else ops[0]
                src_op = ops[2] if is_vex else ops[1]
                ea = self._read_op_xmm(ins, upper_op, "128", read_kind="v128")
                eb = self._read_op_xmm(ins, src_op, lk)
                to_t, fr_t = ("as_pd", "from_pd") if is_pd else ("as_ps", "from_ps")
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::{fr_t}(_mm_round_{suf}(x64match::phase5_dag::{to_t}({ea}), x64match::phase5_dag::{to_t}({eb}), {imm}))", is_vex=is_vex)]
            eb = _read_vec(ops[1], lk)
            return [_write_vec(di, _fr_fp(is_pd, f"{pfx}round_{suf}({_to_fp(is_pd, eb)}, {imm})"))]

        # Moves & Loads & Stores & Broadcasts
        if base_m in ("movaps", "movups", "movdqa", "movdqu", "movapd", "movupd"):
            if ops[0].type == X86_OP_MEM:
                w_m = 32 if is_ymm else 16
                is_spill_x = False
                if self.v2 and ops[1].type == X86_OP_REG:
                    s_xi = rtable.get(ins.reg_name(ops[1].reg))
                    if s_xi is not None and s_xi >= 6 and s_xi not in st.defined_xmms:
                        is_spill_x = True
                addr, is_s, soff = self._eval_mem(ins, ops[0], w_m, is_write=True)
                if is_s:
                    self._write_stk_defined(soff, w_m, False, is_spill_save=is_spill_x)
                e1 = _read_vec(ops[1], "128", allow_uninit_save=True)
                fn_st = "ymm_store256" if is_ymm else "xmm_store128"
                return [f"x64match::phase5_dag::{fn_st}({addr}, {e1});"]
            di = rtable[ins.reg_name(ops[0].reg)]
            if not is_ymm and self.v2 and ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in XMM_TABLE:
                si_src = XMM_TABLE[ins.reg_name(ops[1].reg)]
                if (si_src < 4 and si_src not in st.defined_xmms) or si_src in st.xmm_arg_alias:
                    orig_s = st.xmm_arg_alias.get(si_src, si_src)
                    e1 = self._read_op_xmm(ins, ops[1], "128", allow_uninit_save=True, read_kind="copy")
                    self._mark_xmm_write(di, preserve_arg_alias=True)
                    st.xmm_arg_alias[di] = orig_s
                    if di in self.used_ymms:
                        stmt_cp = f"y_{di} = x64match::phase5_dag::ymm_zext_lo128({e1});" if is_vex else f"y_{di} = x64match::phase5_dag::ymm_set_lo128(y_{di}, {e1});"
                        return [stmt_cp]
                    return [f"x_{di} = {e1};"]
            e1 = _read_vec(ops[1], "128", allow_uninit_save=True)
            return [_write_vec(di, e1)]

        if base_m in ("movss", "movsd"):
            is_sd = base_m == "movsd"
            w = 8 if is_sd else 4
            lk = "64" if is_sd else "32"
            fn_mv = "_mm_move_sd" if is_sd else "_mm_move_ss"
            cast_to = "as_pd" if is_sd else "as_ps"
            cast_fr = "from_pd" if is_sd else "from_ps"
            if len(ops) == 2:
                if ops[0].type == X86_OP_MEM:
                    addr, is_s, soff = self._eval_mem(ins, ops[0], w, is_write=True)
                    if is_s:
                        self._write_stk_defined(soff, w, False)
                    e1 = self._read_op_xmm(ins, ops[1], lk)
                    fn_s = "xmm_store64" if is_sd else "xmm_store32"
                    return [f"x64match::phase5_dag::{fn_s}({addr}, {e1});"]
                di = XMM_TABLE[ins.reg_name(ops[0].reg)]
                if ops[1].type == X86_OP_MEM:
                    e1 = self._read_op_xmm(ins, ops[1], lk)
                    return [self._write_xmm_stmt(di, e1, is_vex=is_vex)]
                ed = self._read_op_xmm(ins, ops[0], lk, allow_uninit_save=True, read_kind="v128")
                e1 = self._read_op_xmm(ins, ops[1], lk)
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::{cast_fr}({fn_mv}(x64match::phase5_dag::{cast_to}({ed}), x64match::phase5_dag::{cast_to}({e1})))", is_vex=is_vex)]
            else:
                di = XMM_TABLE[ins.reg_name(ops[0].reg)]
                e1 = self._read_op_xmm(ins, ops[1], lk, read_kind="v128")
                e2 = self._read_op_xmm(ins, ops[2], lk)
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::{cast_fr}({fn_mv}(x64match::phase5_dag::{cast_to}({e1}), x64match::phase5_dag::{cast_to}({e2})))", is_vex=True)]

        if base_m in ("movd", "movq"):
            is_q = base_m == "movq"
            w = 8 if is_q else 4
            if ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in XMM_TABLE:
                di = XMM_TABLE[ins.reg_name(ops[0].reg)]
                if ops[1].type == X86_OP_REG:
                    rn1 = ins.reg_name(ops[1].reg)
                    if rn1 in XMM_TABLE:
                        e1 = self._read_op_xmm(ins, ops[1], "64" if is_q else "32")
                        return [self._write_xmm_stmt(di, f"_mm_cvtsi64_si128(static_cast<long long>(x64match::phase5_dag::xmm_lo64({e1})))", is_vex=is_vex)]
                    e1, _, _ = self._read_op_int(ins, ops[1], w)
                    if is_q:
                        return [self._write_xmm_stmt(di, f"_mm_cvtsi64_si128(static_cast<long long>({e1}))", is_vex=is_vex)]
                    return [self._write_xmm_stmt(di, f"_mm_cvtsi32_si128(static_cast<int>({e1}))", is_vex=is_vex)]
                addr, _, _ = self._eval_mem(ins, ops[1], w, is_write=False)
                fn_l = "xmm_load64_zero" if is_q else "xmm_load32_zero"
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::{fn_l}({addr})", is_vex=is_vex)]
            e1 = self._read_op_xmm(ins, ops[1], "64" if is_q else "32")
            if ops[0].type == X86_OP_REG:
                val_e = f"x64match::phase5_dag::xmm_lo64({e1})" if is_q else f"static_cast<uint32_t>(_mm_cvtsi128_si32({e1}))"
                return [self._write_op_int(ins, ops[0], w, val_e)]
            addr, is_s, soff = self._eval_mem(ins, ops[0], w, is_write=True)
            if is_s:
                self._write_stk_defined(soff, w, False)
            fn_s = "xmm_store64" if is_q else "xmm_store32"
            return [f"x64match::phase5_dag::{fn_s}({addr}, {e1});"]

        if m == "vbroadcastss":
            di = rtable[ins.reg_name(ops[0].reg)]
            if ops[1].type == X86_OP_MEM:
                addr, _, _ = self._eval_mem(ins, ops[1], 4, is_write=False)
                b_fn = "ymm_bcast_ss_mem" if is_ymm else "xmm_bcast_ss_mem"
                return [_write_vec(di, f"x64match::phase5_dag::{b_fn}({addr})")]
            e1 = self._read_op_xmm(ins, ops[1], "32")
            if is_ymm:
                return [self._write_ymm_stmt(di, f"x64match::phase5_dag::from_ps256(_mm256_broadcastss_ps(x64match::phase5_dag::as_ps({e1})))")]
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps(_mm_broadcastss_ps(x64match::phase5_dag::as_ps({e1})))", is_vex=True)]

        if m in ("vbroadcastsd", "vpbroadcastq"):
            di = rtable[ins.reg_name(ops[0].reg)]
            if ops[1].type == X86_OP_MEM:
                addr, _, _ = self._eval_mem(ins, ops[1], 8, is_write=False)
                b_fn = "ymm_bcast_sd_mem" if is_ymm else "xmm_bcast_sd_mem"
                return [_write_vec(di, f"x64match::phase5_dag::{b_fn}({addr})")]
            e1 = self._read_op_xmm(ins, ops[1], "64")
            return [_write_vec(di, f"{pfx}set1_epi64x(static_cast<long long>(x64match::phase5_dag::xmm_lo64({e1})))")]

        if m == "vpbroadcastd":
            di = rtable[ins.reg_name(ops[0].reg)]
            if ops[1].type == X86_OP_MEM:
                e1 = _read_vec(ops[1], "b32")
                if is_ymm:
                    return [self._write_ymm_stmt(di, e1)]
                return [self._write_xmm_stmt(di, e1, is_vex=True)]
            e1 = self._read_op_xmm(ins, ops[1], "32")
            return [_write_vec(di, f"{pfx}set1_epi32(_mm_cvtsi128_si32({e1}))")]

        if m in ("vpbroadcastb", "vpbroadcastw"):
            di = rtable[ins.reg_name(ops[0].reg)]
            w = 1 if m.endswith("b") else 2
            fn_set1 = f"{pfx}set1_epi8" if w == 1 else f"{pfx}set1_epi16"
            ct = "char" if w == 1 else "short"
            if ops[1].type == X86_OP_MEM:
                addr, _, _ = self._eval_mem(ins, ops[1], w, is_write=False)
                return [_write_vec(di, f"{fn_set1}(static_cast<{ct}>(x64match::phase5_dag::read_mem<{UINT_TYPES[w]}>({addr})))")]
            e1 = self._read_op_xmm(ins, ops[1], "32")
            return [_write_vec(di, f"{fn_set1}(static_cast<{ct}>(_mm_cvtsi128_si32({e1})))")]

        if base_m in ("movlps", "movlpd", "movhps", "movhpd"):
            is_hi = "hp" in base_m
            if ops[0].type == X86_OP_MEM:
                addr, is_s, soff = self._eval_mem(ins, ops[0], 8, is_write=True)
                if is_s:
                    self._write_stk_defined(soff, 8, False)
                e1 = self._read_op_xmm(ins, ops[1], "128")
                fn_g = "xmm_hi64" if is_hi else "xmm_lo64"
                return [f"x64match::phase5_dag::write_mem<uint64_t>({addr}, x64match::phase5_dag::{fn_g}({e1}));"]
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            src_reg_op = ops[1] if len(ops) == 3 else ops[0]
            mem_op = ops[2] if len(ops) == 3 else ops[1]
            es = self._read_op_xmm(ins, src_reg_op, "128", read_kind="v128")
            addr, _, _ = self._eval_mem(ins, mem_op, 8, is_write=False)
            fn_set = "xmm_set_hi64" if is_hi else "xmm_set_lo64"
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::{fn_set}({es}, x64match::phase5_dag::read_mem<uint64_t>({addr}))", is_vex=is_vex)]

        if base_m in ("movlhps", "movhlps"):
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            e1 = self._read_op_xmm(ins, ops[1] if len(ops) == 3 else ops[0], "128")
            e2 = self._read_op_xmm(ins, ops[2] if len(ops) == 3 else ops[1], "128")
            fn_m = "_mm_movelh_ps" if base_m == "movlhps" else "_mm_movehl_ps"
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps({fn_m}(x64match::phase5_dag::as_ps({e1}), x64match::phase5_dag::as_ps({e2})))", is_vex=is_vex)]

        if base_m in ("movsldup", "movshdup", "movddup"):
            di = rtable[ins.reg_name(ops[0].reg)]
            if base_m == "movddup":
                e1 = _read_vec(ops[1], "128" if (is_ymm or ops[1].type == X86_OP_REG) else "64")
                return [_write_vec(di, _fr_fp(True, f"{pfx}movedup_pd({_to_fp(True, e1)})"))]
            e1 = _read_vec(ops[1], "128")
            fn_d = f"{pfx}moveldup_ps" if base_m == "movsldup" else f"{pfx}movehdup_ps"
            return [_write_vec(di, _fr_fp(False, f"{fn_d}({_to_fp(False, e1)})"))]

        # Self-zero idioms (vxorps/vpxor/xorps/pxor on identical regs)
        if base_m in ("xorps", "xorpd", "pxor") and len(ops) >= 2 and ops[-1].type == X86_OP_REG:
            if (len(ops) == 2 and ops[0].reg == ops[1].reg) or (len(ops) == 3 and ops[1].reg == ops[2].reg):
                di = rtable[ins.reg_name(ops[0].reg)]
                return [_write_vec(di, f"{pfx}setzero_{si_suf}()")]

        # Self-all-ones idioms (vpcmpeq/pcmpeq on identical source regs)
        if base_m in ("pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq") and len(ops) >= 2 and ops[-1].type == X86_OP_REG:
            if (len(ops) == 2 and ops[0].reg == ops[1].reg) or (len(ops) == 3 and ops[1].reg == ops[2].reg):
                di = rtable[ins.reg_name(ops[0].reg)]
                return [_write_vec(di, f"{pfx}set1_epi32(-1)")]

        # 2-op SSE / 3-op AVX integer & float binary SIMD (128-bit and 256-bit)
        int_binops = {
            "pxor": (f"{pfx}xor_{si_suf}", False),
            "pand": (f"{pfx}and_{si_suf}", False),
            "pandn": (f"{pfx}andnot_{si_suf}", True),
            "por": (f"{pfx}or_{si_suf}", False),
            "paddb": (f"{pfx}add_epi8", False), "paddw": (f"{pfx}add_epi16", False),
            "paddd": (f"{pfx}add_epi32", False), "paddq": (f"{pfx}add_epi64", False),
            "psubb": (f"{pfx}sub_epi8", False), "psubw": (f"{pfx}sub_epi16", False),
            "psubd": (f"{pfx}sub_epi32", False), "psubq": (f"{pfx}sub_epi64", False),
            "pmulld": (f"{pfx}mullo_epi32", False), "pmuludq": (f"{pfx}mul_epu32", False), "pmullw": (f"{pfx}mullo_epi16", False),
            "pcmpeqb": (f"{pfx}cmpeq_epi8", False), "pcmpeqw": (f"{pfx}cmpeq_epi16", False),
            "pcmpeqd": (f"{pfx}cmpeq_epi32", False), "pcmpeqq": (f"{pfx}cmpeq_epi64", False),
            "pcmpgtb": (f"{pfx}cmpgt_epi8", False), "pcmpgtw": (f"{pfx}cmpgt_epi16", False),
            "pcmpgtd": (f"{pfx}cmpgt_epi32", False), "pcmpgtq": (f"{pfx}cmpgt_epi64", False),
            "punpcklbw": (f"{pfx}unpacklo_epi8", False), "punpcklwd": (f"{pfx}unpacklo_epi16", False),
            "punpckldq": (f"{pfx}unpacklo_epi32", False), "punpcklqdq": (f"{pfx}unpacklo_epi64", False),
            "punpckhbw": (f"{pfx}unpackhi_epi8", False), "punpckhwd": (f"{pfx}unpackhi_epi16", False),
            "punpckhdq": (f"{pfx}unpackhi_epi32", False), "punpckhqdq": (f"{pfx}unpackhi_epi64", False),
            "pshufb": (f"{pfx}shuffle_epi8", False),
            "psignb": (f"{pfx}sign_epi8", False), "psignw": (f"{pfx}sign_epi16", False), "psignd": (f"{pfx}sign_epi32", False),
            "packsswb": (f"{pfx}packs_epi16", False), "packssdw": (f"{pfx}packs_epi32", False),
            "packuswb": (f"{pfx}packus_epi16", False), "packusdw": (f"{pfx}packus_epi32", False),
            "pminsb": (f"{pfx}min_epi8", False), "pminsw": (f"{pfx}min_epi16", False), "pminsd": (f"{pfx}min_epi32", False),
            "pminub": (f"{pfx}min_epu8", False), "pminuw": (f"{pfx}min_epu16", False), "pminud": (f"{pfx}min_epu32", False),
            "pmaxsb": (f"{pfx}max_epi8", False), "pmaxsw": (f"{pfx}max_epi16", False), "pmaxsd": (f"{pfx}max_epi32", False),
            "pmaxub": (f"{pfx}max_epu8", False), "pmaxuw": (f"{pfx}max_epu16", False), "pmaxud": (f"{pfx}max_epu32", False),
            "psllvd": (f"{pfx}sllv_epi32", False), "psrlvd": (f"{pfx}srlv_epi32", False), "psravd": (f"{pfx}srav_epi32", False),
            "psllvq": (f"{pfx}sllv_epi64", False), "psrlvq": (f"{pfx}srlv_epi64", False),
        }
        shift_binops = {
            "psllw": (f"{pfx}slli_epi16", f"{pfx}sll_epi16"),
            "psrlw": (f"{pfx}srli_epi16", f"{pfx}srl_epi16"),
            "psraw": (f"{pfx}srai_epi16", f"{pfx}sra_epi16"),
            "pslld": (f"{pfx}slli_epi32", f"{pfx}sll_epi32"),
            "psrld": (f"{pfx}srli_epi32", f"{pfx}srl_epi32"),
            "psrad": (f"{pfx}srai_epi32", f"{pfx}sra_epi32"),
            "psllq": (f"{pfx}slli_epi64", f"{pfx}sll_epi64"),
            "psrlq": (f"{pfx}srli_epi64", f"{pfx}srl_epi64"),
        }

        if m in SIMD_BINOP_PS_PD_MNEMS or base_m in int_binops or base_m in shift_binops:
            di = rtable[ins.reg_name(ops[0].reg)]
            if is_vex:
                op_a, op_b = ops[1], ops[2]
            else:
                op_a, op_b = ops[0], ops[1]

            if base_m in int_binops:
                ea = _read_vec(op_a, "128")
                eb = _read_vec(op_b, "128")
                fn_i, swapped = int_binops[base_m]
                if swapped:
                    return [_write_vec(di, f"{fn_i}({ea}, {eb})")]
                return [_write_vec(di, f"{fn_i}({ea}, {eb})")]

            if base_m in shift_binops:
                ea = _read_vec(op_a, "128")
                fn_imm, fn_var = shift_binops[base_m]
                if op_b.type == X86_OP_IMM:
                    return [_write_vec(di, f"{fn_imm}({ea}, {op_b.imm & 0xFF})")]
                # Uniform AVX2 shifts take 128-bit xmm count operand!
                eb = self._read_op_xmm(ins, op_b, "128")
                return [_write_vec(di, f"{fn_var}({ea}, {eb})")]

            # PS / SS / PD / SD float binops
            lk = "32" if base_m.endswith("ss") else ("64" if base_m.endswith("sd") else "128")
            is_pd = base_m.endswith(("sd", "pd"))
            ea = _read_vec(op_a, lk if (op_a.type == X86_OP_MEM and not is_ymm) else "128", read_kind=("v128" if lk in ("32", "64") and op_a.type == X86_OP_REG else None))
            eb = _read_vec(op_b, lk)
            stem_map = {
                "add": "add", "sub": "sub", "mul": "mul", "div": "div", "min": "min", "max": "max",
                "hadd": "hadd", "hsub": "hsub", "addsub": "addsub",
                "xor": "xor", "and": "and", "andn": "andnot", "or": "or",
                "unpckl": "unpacklo", "unpckh": "unpackhi",
            }
            suf = base_m[-2:]
            stem = base_m[:-2]
            imm_fn = f"{pfx}{stem_map[stem]}_{suf}"
            return [_write_vec(di, _fr_fp(is_pd, f"{imm_fn}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)})"))]

        # FMA instructions
        if m in FMA_MNEMS:
            mo = re.match(r"^v(fmaddsub|fmsubadd|fmadd|fmsub|fnmadd|fnmsub)(132|213|231)(ps|ss|pd|sd)$", m)
            assert mo is not None
            f_op, f_ord, f_suf = mo.groups()
            di = rtable[ins.reg_name(ops[0].reg)]
            lk = "32" if f_suf == "ss" else ("64" if f_suf == "sd" else "128")
            ed = _read_vec(ops[0], "128")
            eb = _read_vec(ops[1], lk if (ops[1].type == X86_OP_MEM and not is_ymm) else "128")
            ec = _read_vec(ops[2], lk)
            is_pd = f_suf in ("pd", "sd")
            a1, a2, a3 = {"132": (ed, ec, eb), "213": (ed, eb, ec), "231": (eb, ec, ed)}[f_ord]
            core = f"{pfx}{f_op}_{f_suf}({_to_fp(is_pd, a1)}, {_to_fp(is_pd, a2)}, {_to_fp(is_pd, a3)})"
            if f_suf == "ss" and f_ord == "231":
                core = f"_mm_move_ss(x64match::phase5_dag::as_ps({ed}), {core})"
            elif f_suf == "sd" and f_ord == "231":
                core = f"_mm_move_sd(x64match::phase5_dag::as_pd({ed}), {core})"
            return [_write_vec(di, _fr_fp(is_pd, core))]

        # Shuffles, blends, compares, dpps, insert/extract, shifts-by-byte
        if base_m in ("shufps", "shufpd"):
            di = rtable[ins.reg_name(ops[0].reg)]
            ea = _read_vec(ops[1] if is_vex else ops[0], "128")
            eb = _read_vec(ops[2] if is_vex else ops[1], "128")
            imm = ops[-1].imm & 0xFF
            is_pd = base_m == "shufpd"
            return [_write_vec(di, _fr_fp(is_pd, f"{pfx}shuffle_{'pd' if is_pd else 'ps'}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)}, {imm})"))]

        if base_m in ("pshufd", "pshufhw", "pshuflw"):
            di = rtable[ins.reg_name(ops[0].reg)]
            ea = _read_vec(ops[1], "128")
            imm = ops[2].imm & 0xFF
            fn_s = {"pshufd": f"{pfx}shuffle_epi32", "pshufhw": f"{pfx}shufflehi_epi16", "pshuflw": f"{pfx}shufflelo_epi16"}[base_m]
            return [_write_vec(di, f"{fn_s}({ea}, {imm})")]

        if m in ("vpermilps", "vpermilpd"):
            di = rtable[ins.reg_name(ops[0].reg)]
            ea = _read_vec(ops[1], "128")
            is_pd = m.endswith("pd")
            if ops[2].type == X86_OP_IMM:
                imm = ops[2].imm & 0xFF
                fn_p = f"{pfx}permute_pd" if is_pd else f"{pfx}permute_ps"
                return [_write_vec(di, _fr_fp(is_pd, f"{fn_p}({_to_fp(is_pd, ea)}, {imm})"))]
            eb = _read_vec(ops[2], "128")
            fn_pv = f"{pfx}permutevar_pd" if is_pd else f"{pfx}permutevar_ps"
            return [_write_vec(di, _fr_fp(is_pd, f"{fn_pv}({_to_fp(is_pd, ea)}, {eb})"))]

        if base_m in ("blendps", "blendpd", "dpps", "dppd", "pblendw", "pblendd", "vpblendd"):
            di = rtable[ins.reg_name(ops[0].reg)]
            ea = _read_vec(ops[1] if is_vex else ops[0], "128")
            eb = _read_vec(ops[2] if is_vex else ops[1], "128")
            imm = ops[-1].imm & 0xFF
            if base_m in ("pblendw", "pblendd", "vpblendd"):
                fn_i = f"{pfx}blend_epi16" if base_m == "pblendw" else f"{pfx}blend_epi32"
                return [_write_vec(di, f"{fn_i}({ea}, {eb}, {imm})")]
            is_pd = base_m.endswith("pd")
            fn_b = (f"{pfx}blend_" if "blend" in base_m else f"{pfx}dp_") + ("pd" if is_pd else "ps")
            return [_write_vec(di, _fr_fp(is_pd, f"{fn_b}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)}, {imm})"))]

        if base_m in ("blendvps", "blendvpd", "pblendvb"):
            di = rtable[ins.reg_name(ops[0].reg)]
            ea = _read_vec(ops[1] if is_vex else ops[0], "128")
            eb = _read_vec(ops[2] if is_vex else ops[1], "128")
            if is_vex:
                ec = _read_vec(ops[3], "128")
            else:
                self._mark_xmm_read(ins, 0)
                ec = self._xmm_var(0)
            if base_m == "pblendvb":
                return [_write_vec(di, f"{pfx}blendv_epi8({ea}, {eb}, {ec})")]
            is_pd = base_m == "blendvpd"
            fn_v = f"{pfx}blendv_pd" if is_pd else f"{pfx}blendv_ps"
            return [_write_vec(di, _fr_fp(is_pd, f"{fn_v}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)}, {_to_fp(is_pd, ec)})"))]

        if base_m in ("pslldq", "psrldq"):
            di = rtable[ins.reg_name(ops[0].reg)]
            ea = _read_vec(ops[1] if is_vex else ops[0], "128")
            imm = ops[-1].imm & 0xFF
            fn_b = f"{pfx}slli_{si_suf}" if base_m == "pslldq" else f"{pfx}srli_{si_suf}"
            return [_write_vec(di, f"{fn_b}({ea}, {imm})")]

        if base_m == "insertps":
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            ea = self._read_op_xmm(ins, ops[1] if is_vex else ops[0], "128", read_kind="v128")
            eb_op = ops[2] if is_vex else ops[1]
            eb = self._read_op_xmm(ins, eb_op, "32" if eb_op.type == X86_OP_MEM else "128")
            imm = ops[-1].imm & 0xFF
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps(_mm_insert_ps(x64match::phase5_dag::as_ps({ea}), x64match::phase5_dag::as_ps({eb}), {imm}))", is_vex=is_vex)]

        if base_m == "extractps":
            e1 = self._read_op_xmm(ins, ops[1], "128")
            imm = ops[2].imm & 3
            val_e = f"static_cast<uint32_t>(_mm_extract_epi32({e1}, {imm}))"
            if ops[0].type == X86_OP_REG:
                return [self._write_op_int(ins, ops[0], 4, val_e)]
            addr, is_s, soff = self._eval_mem(ins, ops[0], 4, is_write=True)
            if is_s:
                self._write_stk_defined(soff, 4, False)
            return [f"x64match::phase5_dag::write_mem<uint32_t>({addr}, {val_e});"]

        if base_m in ("pextrb", "pextrw", "pextrd", "pextrq"):
            w = {"pextrb": 1, "pextrw": 2, "pextrd": 4, "pextrq": 8}[base_m]
            e1 = self._read_op_xmm(ins, ops[1], "128")
            mask_i = {1: 15, 2: 7, 4: 3, 8: 1}[w]
            imm = ops[2].imm & mask_i
            fn_x = {"pextrb": "_mm_extract_epi8", "pextrw": "_mm_extract_epi16", "pextrd": "_mm_extract_epi32", "pextrq": "_mm_extract_epi64"}[base_m]
            val_e = f"static_cast<{UINT_TYPES[w]}>({fn_x}({e1}, {imm}))"
            if ops[0].type == X86_OP_REG:
                dw = 8 if w == 8 else 4
                return [self._write_op_int(ins, ops[0], dw, val_e)]
            addr, is_s, soff = self._eval_mem(ins, ops[0], w, is_write=True)
            if is_s:
                self._write_stk_defined(soff, w, False)
            return [f"x64match::phase5_dag::write_mem<{UINT_TYPES[w]}>({addr}, {val_e});"]

        if base_m in ("pinsrb", "pinsrw", "pinsrd", "pinsrq"):
            w = {"pinsrb": 1, "pinsrw": 2, "pinsrd": 4, "pinsrq": 8}[base_m]
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            ea = self._read_op_xmm(ins, ops[1] if is_vex else ops[0], "128", read_kind="v128")
            val_op = ops[2] if is_vex else ops[1]
            if val_op.type == X86_OP_MEM:
                addr, _, _ = self._eval_mem(ins, val_op, w, is_write=False)
                ev = f"x64match::phase5_dag::read_mem<{UINT_TYPES[w]}>({addr})"
            else:
                ev, _, _ = self._read_op_int(ins, val_op, 8 if w == 8 else 4)
            imm = ops[-1].imm & {1: 15, 2: 7, 4: 3, 8: 1}[w]
            fn_p = {"pinsrb": "_mm_insert_epi8", "pinsrw": "_mm_insert_epi16", "pinsrd": "_mm_insert_epi32", "pinsrq": "_mm_insert_epi64"}[base_m]
            ct = "long long" if w == 8 else "int"
            return [self._write_xmm_stmt(di, f"{fn_p}({ea}, static_cast<{ct}>({ev}), {imm})", is_vex=is_vex)]

        if base_m in ("movmskps", "movmskpd", "pmovmskb"):
            e1 = _read_vec(ops[1], "128")
            if base_m == "pmovmskb":
                val_e = f"static_cast<uint32_t>({pfx}movemask_epi8({e1}))"
            elif base_m == "movmskps":
                val_e = f"static_cast<uint32_t>({pfx}movemask_ps({_to_fp(False, e1)}))"
            else:
                val_e = f"static_cast<uint32_t>({pfx}movemask_pd({_to_fp(True, e1)}))"
            return [self._write_op_int(ins, ops[0], 4, val_e)]

        # Vector FP compares (both generic cmpss/ps + Capstone predicate aliases vcmpltps etc.)
        if base_m in ("cmpss", "cmpps", "cmpsd", "cmppd") or m in VCMP_MNEM_TO_KIND:
            if m in VCMP_MNEM_TO_KIND:
                suf, pred = VCMP_MNEM_TO_KIND[m]
                op_a = ops[1] if is_vex else ops[0]
                op_b = ops[2] if is_vex else ops[1]
            else:
                suf = base_m[-2:]
                pred = ops[-1].imm & 31
                op_a = ops[1] if is_vex else ops[0]
                op_b = ops[2] if is_vex else ops[1]
            di = rtable[ins.reg_name(ops[0].reg)]
            lk = "32" if suf == "ss" else ("64" if suf == "sd" else "128")
            is_pd = suf in ("pd", "sd")
            ea = _read_vec(op_a, "128", read_kind=("v128" if lk in ("32", "64") else None))
            eb = _read_vec(op_b, lk)
            return [_write_vec(di, _fr_fp(is_pd, f"{pfx}cmp_{suf}({_to_fp(is_pd, ea)}, {_to_fp(is_pd, eb)}, {pred})"))]

        # Unary vector/scalar sqrt/rsqrt/rcp + scalar-preserving semantics
        if base_m in ("sqrtss", "sqrtps", "sqrtsd", "sqrtpd", "rsqrtss", "rsqrtps", "rcpss", "rcpps"):
            di = rtable[ins.reg_name(ops[0].reg)]
            suf = base_m[-2:]
            op_name = base_m[:-2]
            is_scalar = suf in ("ss", "sd")
            is_pd = suf in ("pd", "sd")
            lk = "32" if suf == "ss" else ("64" if suf == "sd" else "128")
            src_op = ops[2] if (is_vex and is_scalar) else ops[1]
            eb = _read_vec(src_op, lk)
            if is_scalar:
                upper_op = ops[1] if is_vex else ops[0]
                ea = self._read_op_xmm(ins, upper_op, "128", read_kind="v128")
                to_t, fr_t = ("as_pd", "from_pd") if is_pd else ("as_ps", "from_ps")
                mv_fn = "_mm_move_sd" if is_pd else "_mm_move_ss"
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::{fr_t}({mv_fn}(x64match::phase5_dag::{to_t}({ea}), _mm_{op_name}_{suf}(x64match::phase5_dag::{to_t}({eb}))))", is_vex=is_vex)]
            return [_write_vec(di, _fr_fp(is_pd, f"{pfx}{op_name}_{suf}({_to_fp(is_pd, eb)})"))]

        # Conversions
        if base_m in ("cvtsi2ss", "cvtsi2sd"):
            is_sd = base_m.endswith("sd")
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            upper_op = ops[1] if is_vex else ops[0]
            int_op = ops[2] if is_vex else ops[1]
            ea = self._read_op_xmm(ins, upper_op, "128", read_kind="v128")
            iw = int_op.size
            if iw not in (4, 8):
                raise LiftError("cvt_int_width")
            ei, _, _ = self._read_op_int(ins, int_op, iw)
            st_i = "int64_t" if iw == 8 else "int32_t"
            if is_sd:
                fn_c = "_mm_cvtsi64_sd" if iw == 8 else "_mm_cvtsi32_sd"
                ct = "long long" if iw == 8 else "int"
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_pd({fn_c}(x64match::phase5_dag::as_pd({ea}), static_cast<{ct}>(static_cast<{st_i}>({ei}))))", is_vex=is_vex)]
            fn_c = "_mm_cvtsi64_ss" if iw == 8 else "_mm_cvtsi32_ss"
            ct = "long long" if iw == 8 else "int"
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps({fn_c}(x64match::phase5_dag::as_ps({ea}), static_cast<{ct}>(static_cast<{st_i}>({ei}))))", is_vex=is_vex)]

        if base_m in ("cvtss2si", "cvttss2si", "cvtsd2si", "cvttsd2si"):
            is_sd = "sd" in base_m
            is_trunc = "cvtt" in base_m
            dw = ops[0].size
            e1 = self._read_op_xmm(ins, ops[1], "64" if is_sd else "32")
            to_t = "as_pd" if is_sd else "as_ps"
            stem = ("_mm_cvtt" if is_trunc else "_mm_cvt") + ("sd" if is_sd else "ss")
            if dw == 8:
                return [self._write_op_int(ins, ops[0], 8, f"static_cast<uint64_t>({stem}_si64(x64match::phase5_dag::{to_t}({e1})))")]
            return [self._write_op_int(ins, ops[0], 4, f"static_cast<uint32_t>({stem}_si32(x64match::phase5_dag::{to_t}({e1})))")]

        if base_m in ("cvtss2sd", "cvtsd2ss"):
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            is_to_sd = base_m == "cvtss2sd"
            upper_op = ops[1] if is_vex else ops[0]
            src_op = ops[2] if is_vex else ops[1]
            ea = self._read_op_xmm(ins, upper_op, "128", read_kind="v128")
            eb = self._read_op_xmm(ins, src_op, "32" if is_to_sd else "64")
            if is_to_sd:
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_pd(_mm_cvtss_sd(x64match::phase5_dag::as_pd({ea}), x64match::phase5_dag::as_ps({eb})))", is_vex=is_vex)]
            return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps(_mm_cvtsd_ss(x64match::phase5_dag::as_ps({ea}), x64match::phase5_dag::as_pd({eb})))", is_vex=is_vex)]

        if base_m in ("cvtdq2ps", "cvtps2dq", "cvttps2dq", "cvtdq2pd", "cvtpd2dq", "cvttpd2dq", "cvtps2pd", "cvtpd2ps"):
            dst_rn = ins.reg_name(ops[0].reg)
            dst_is_y = dst_rn in YMM_TABLE
            src_is_y = (ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in YMM_TABLE) or (ops[1].type == X86_OP_MEM and ops[1].size == 32)
            use_256 = dst_is_y or src_is_y
            di = (YMM_TABLE if dst_is_y else XMM_TABLE)[dst_rn]
            if src_is_y:
                e1 = self._read_op_ymm(ins, ops[1], "256")
            else:
                lk = "64" if base_m in ("cvtdq2pd", "cvtps2pd") and not dst_is_y else "128"
                e1 = self._read_op_xmm(ins, ops[1], lk)
            c_pfx = "_mm256_" if use_256 else "_mm_"
            in_pd = base_m in ("cvtpd2dq", "cvttpd2dq", "cvtpd2ps")
            in_ps = base_m in ("cvtps2dq", "cvttps2dq", "cvtps2pd")
            out_pd = base_m in ("cvtdq2pd", "cvtps2pd")
            out_ps = base_m in ("cvtdq2ps", "cvtpd2ps")
            stem_cv = {
                "cvtdq2ps": "cvtepi32_ps",
                "cvtps2dq": "cvtps_epi32",
                "cvttps2dq": "cvttps_epi32",
                "cvtdq2pd": "cvtepi32_pd",
                "cvtpd2dq": "cvtpd_epi32",
                "cvttpd2dq": "cvttpd_epi32",
                "cvtps2pd": "cvtps_pd",
                "cvtpd2ps": "cvtpd_ps",
            }[base_m]
            if in_pd:
                in_fn = "as_pd256" if src_is_y else "as_pd"
                arg_e = f"x64match::phase5_dag::{in_fn}({e1})"
            elif in_ps:
                in_fn = "as_ps256" if src_is_y else "as_ps"
                arg_e = f"x64match::phase5_dag::{in_fn}({e1})"
            else:
                arg_e = e1
            core = f"{c_pfx}{stem_cv}({arg_e})"
            if out_pd:
                core = f"x64match::phase5_dag::{'from_pd256' if dst_is_y else 'from_pd'}({core})"
            elif out_ps:
                core = f"x64match::phase5_dag::{'from_ps256' if dst_is_y else 'from_ps'}({core})"
            if dst_is_y:
                return [self._write_ymm_stmt(di, core)]
            return [self._write_xmm_stmt(di, core, is_vex=is_vex)]

        if base_m.startswith(("pmovzx", "pmovsx")):
            dst_rn = ins.reg_name(ops[0].reg)
            dst_is_y = dst_rn in YMM_TABLE
            di = (YMM_TABLE if dst_is_y else XMM_TABLE)[dst_rn]
            ratio_map = {"bw": 2, "bd": 4, "wd": 2, "dq": 2, "bq": 8, "wq": 4}
            tag = base_m[-2:]
            w_mem = (32 if dst_is_y else 16) // ratio_map[tag]
            if ops[1].type == X86_OP_MEM:
                addr, _, _ = self._eval_mem(ins, ops[1], w_mem, is_write=False)
                if w_mem == 16:
                    e1 = f"x64match::phase5_dag::xmm_load128({addr})"
                elif w_mem == 8:
                    e1 = f"x64match::phase5_dag::xmm_load64_zero({addr})"
                elif w_mem == 4:
                    e1 = f"x64match::phase5_dag::xmm_load32_zero({addr})"
                else:
                    e1 = f"_mm_cvtsi32_si128(static_cast<int>(x64match::phase5_dag::read_mem<uint16_t>({addr})))"
            else:
                e1 = self._read_op_xmm(ins, ops[1], "128")
            suf_map = {
                "pmovzxbw": "cvtepu8_epi16", "pmovzxbd": "cvtepu8_epi32",
                "pmovzxwd": "cvtepu16_epi32", "pmovzxdq": "cvtepu32_epi64",
                "pmovzxbq": "cvtepu8_epi64", "pmovzxwq": "cvtepu16_epi64",
                "pmovsxbw": "cvtepi8_epi16", "pmovsxbd": "cvtepi8_epi32",
                "pmovsxwd": "cvtepi16_epi32", "pmovsxdq": "cvtepi32_epi64",
                "pmovsxbq": "cvtepi8_epi64", "pmovsxwq": "cvtepi16_epi64",
            }
            core = f"{'_mm256_' if dst_is_y else '_mm_'}{suf_map[base_m]}({e1})"
            if dst_is_y:
                return [self._write_ymm_stmt(di, core)]
            return [self._write_xmm_stmt(di, core, is_vex=is_vex)]

        raise LiftError(f"unhandled_simd:{m}")


# --- from phase5_dag_lifter.py:_DummyOp ---
class _DummyOp:
    def __init__(self, name: str, size: int):
        self.name = name
        self.size = size


# --- from phase5_dag_lifter.py:_param_decl ---
def _param_decl(idx: int, kind: str) -> str:
    if kind == "f32":
        return f"float a{idx}"
    if kind == "f64":
        return f"double a{idx}"
    if kind == "f128":
        return f"__m128 a{idx}"
    return f"uint64_t a{idx}"


# --- from phase5_dag_lifter.py:render_dag_cpp ---
def render_dag_cpp(
    df: DagLiftedFunc,
    ext_sigs: dict[int, tuple[tuple[str, ...], bool]],
    *,
    cov_probe: bool = False,
) -> str:
    ret_t = "__m128" if df.ret_kind == "xmm0_bits" else "uint64_t"
    params = ", ".join(_param_decl(i, k) for i, k in enumerate(df.param_kinds)) if df.param_kinds else "void"
    out: list[str] = [f'extern "C" {ret_t} {df.symbol}({params}) noexcept {{']

    for i in range(len(df.param_kinds)):
        out.append(f"    (void)a{i};")

    # Declare ALL used register/flag/stack variables BEFORE first basic-block label
    for g in df.used_gprs:
        init_e = "0ULL"
        for i, pk in enumerate(df.param_kinds):
            if pk == "u64" and i < 4 and ["rcx", "rdx", "r8", "r9"][i] == g:
                init_e = f"a{i}"
                break
        out.append(f"    uint64_t r_{g} = {init_e}; (void)r_{g};")

    ymm_set = set(df.used_ymms)
    for xi in df.used_xmms:
        pk_x = df.param_kinds[xi] if xi < len(df.param_kinds) else "u64"
        if pk_x == "f32":
            init_128 = f"_mm_castps_si128(_mm_set_ss(a{xi}))"
        elif pk_x == "f64":
            init_128 = f"_mm_castpd_si128(_mm_set_sd(a{xi}))"
        elif pk_x == "f128":
            init_128 = f"_mm_castps_si128(a{xi})"
        else:
            init_128 = None
        if xi in ymm_set:
            if init_128 is not None:
                out.append(f"    __m256i y_{xi} = x64match::phase5_dag::ymm_zext_lo128({init_128}); (void)y_{xi};")
            else:
                out.append(f"    __m256i y_{xi} = _mm256_setzero_si256(); (void)y_{xi};")
        else:
            expr_x = init_128 if init_128 is not None else "_mm_setzero_si128()"
            out.append(f"    __m128i x_{xi} = {expr_x}; (void)x_{xi};")

    if df.uses_flags:
        out.append("    x64match::phase5_dag::Flags fl{}; (void)fl;")

    if df.frame_bytes > 0:
        out.append(f"    static constexpr int64_t FRAME_LO = {df.frame_lo}LL;")
        out.append(f"    alignas(16) uint8_t stk[{df.frame_bytes}]{{}};")
        out.append("    const uint64_t stk_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stk)); (void)stk_base;")
        for p_idx, stk_off in df.entry_stack_arg_offs:
            out.append(
                f"    x64match::phase5_dag::write_mem<uint64_t>(stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO), a{p_idx});"
            )

    # Pad any call expressions to chunk-wide callee arity using paren-balanced arg splitting
    def _pad_calls_in_stmt(stmt: str) -> str:
        out_s: list[str] = []
        idx = 0
        n = len(stmt)
        while idx < n:
            pos = stmt.find("w64_ext_", idx)
            if pos == -1:
                out_s.append(stmt[idx:])
                break
            out_s.append(stmt[idx:pos])
            lp = stmt.find("(", pos)
            if lp == -1 or lp != pos + 16:
                out_s.append(stmt[pos : pos + 8])
                idx = pos + 8
                continue
            cr = int(stmt[pos + 8 : pos + 16], 16)
            depth = 1
            cur_start = lp + 1
            args_list: list[str] = []
            j = lp + 1
            while j < n and depth > 0:
                ch = stmt[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        part = stmt[cur_start:j].strip()
                        if part:
                            args_list.append(part)
                        break
                elif ch == "," and depth == 1:
                    args_list.append(stmt[cur_start:j].strip())
                    cur_start = j + 1
                j += 1
            target_sig, _ = ext_sigs[cr]
            while len(args_list) < len(target_sig):
                pk = target_sig[len(args_list)]
                args_list.append({
                    "u8": "0U", "u16": "0U", "u32": "0U", "u64": "0ULL",
                    "f32": "0.0f", "f64": "0.0", "f128": "_mm_setzero_ps()",
                }.get(pk, "0ULL"))
            out_s.append(f"w64_ext_{cr:08x}({', '.join(args_list)})")
            idx = j + 1
        return "".join(out_s)

    xmm0_expr = "x64match::phase5_dag::ymm_lo128(y_0)" if 0 in ymm_set else "x_0"
    ret_xmm_rep = f"x64match::phase5_dag::as_ps({xmm0_expr})" if df.ret_kind == "xmm0_bits" else ("r_rax" if "rax" in df.used_gprs else "0ULL")
    ret_none_rep = f"x64match::phase5_dag::as_ps({xmm0_expr})" if df.ret_kind == "xmm0_bits" else ("r_rax" if "rax" in df.used_gprs else "0ULL")

    br_idx = 0
    for b_rva, stmts in df.block_stmts:
        if b_rva in df.referenced_labels:
            out.append(f"  bb_{b_rva:08x}:")
        for s in stmts:
            s2 = _pad_calls_in_stmt(s) if "w64_ext_" in s else s
            if "__DAG_RET_XMM0__" in s2:
                s2 = s2.replace("__DAG_RET_XMM0__", ret_xmm_rep)
            if "__DAG_RET_NONE__" in s2:
                s2 = s2.replace("__DAG_RET_NONE__", ret_none_rep)
            if cov_probe and s2.startswith("if (x64match::phase5_dag::cc_"):
                m_if = re.match(r"^if \((x64match::phase5_dag::cc_[a-z]+\(fl\))\) (goto bb_[0-9a-f]+;)$", s2)
                if m_if and br_idx < (COV_BYTES // 2):
                    s2 = (
                        f"{{ const bool _bc = {m_if.group(1)}; "
                        f"*reinterpret_cast<volatile uint8_t*>(static_cast<uintptr_t>({get_cov_va()}ULL + {br_idx * 2}ULL + (_bc ? 1ULL : 0ULL))) = 1U; "
                        f"if (_bc) {m_if.group(2)} }}"
                    )
                    br_idx += 1
            out.append(f"    {s2}")

    # Emit fallback return only if last block does not already end in return
    last_stmts = df.block_stmts[-1][1] if df.block_stmts else []
    if not last_stmts or not last_stmts[-1].startswith("return "):
        out.append("    return _mm_setzero_ps();" if df.ret_kind == "xmm0_bits" else "    return 0ULL;")
    out.append("}")
    return "\n".join(out)


# --- from phase5_dag_lifter.py:serialize_dag_spec ---
def serialize_dag_spec(df: DagLiftedFunc) -> dict[str, Any]:
    ext_arities: dict[str, list[int]] = {}
    for cr, (pks, _rx) in sorted(df.ext_callees.items()):
        if cr in df.ext_arg_masks:
            ni, nx = df.ext_arg_masks[cr]
            ext_arities[str(cr)] = [int(ni), int(nx)]
        else:
            ni = max((i + 1 for i, pk in enumerate(pks) if pk == "u64"), default=0)
            nx = max((i + 1 for i, pk in enumerate(pks) if pk == "f128"), default=0)
            ext_arities[str(cr)] = [ni, nx]
    rec: dict[str, Any] = {
        "rva": f"0x{df.rva:08x}",
        "size": df.size,
        "symbol": df.symbol,
        "ret_kind": df.ret_kind,
        "param_kinds": list(df.param_kinds),
        "deref_args": [[k, v[0], v[1]] for k, v in sorted(df.deref_args.items())],
        "read_globals": [[k, v[0], int(v[1])] for k, v in sorted(df.read_globals.items())],
        "ext_callees": sorted(df.ext_callees.keys()),
        "ext_arities": ext_arities,
        "branch_count": df.branch_count,
        "cmp_arg_imms": [[a, v] for a, v in df.cmp_arg_imms],
        "cmp_mem_imms": [[a, d, w, v] for a, d, w, v in df.cmp_mem_imms],
        "cmp_other_imms": list(df.cmp_other_imms),
    }
    if df.stack_reloc is not None:
        rec["stack_reloc"] = [int(df.stack_reloc[0]), int(df.stack_reloc[1])]
    if df.post_call_out_masks:
        rec["post_call_out_masks"] = {str(cr): [int(m), int(w)] for cr, (m, w) in sorted(df.post_call_out_masks.items())}
    if df.v2:
        rec["case_gen_v2"] = True
    return rec


# --- from phase5_loop_lifter.py:_is_self_and_logic_flags ---
def _is_self_and_logic_flags(line_txt: str) -> bool:
    """Detect tautological `(X) & (X)` inside `logic_flags<...>(...)` where `(X) & (X) == (X) | (X)`."""
    if "logic_flags<" not in line_txt or line_txt.count(" & ") != 1:
        return False
    lhs, rhs = line_txt.split(" & ", 1)
    lhs = lhs.rstrip()
    rhs = rhs.lstrip()
    if not lhs.endswith(")") or not rhs.startswith("("):
        return False
    depth = 0
    l_start = -1
    for i in range(len(lhs) - 1, -1, -1):
        ch = lhs[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                l_start = i
                break
    depth = 0
    r_end = -1
    for j, ch in enumerate(rhs):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                r_end = j
                break
    if l_start == -1 or r_end == -1:
        return False
    return lhs[l_start:].strip() == rhs[: r_end + 1].strip()


# --- from phase5_straightline.py:_collect_external_excludes ---
def _collect_external_excludes(
    db_path: Path = get_default_db(),
    *,
    exclude_self_manifest: Path | None = None,
) -> set[int]:
    excl: set[int] = set()
    db_dir = Path(db_path).resolve().parent
    pats = (
        sorted(db_dir.glob("phase3c_t*_manifest.json"))
        + sorted(db_dir.glob("phase4_*_manifest.json"))
        + sorted(db_dir.glob("phase5_*_manifest.json"))
    )
    t3_skel_hashes: list[str] = []
    self_resolved = exclude_self_manifest.resolve() if exclude_self_manifest is not None else None
    for p in pats:
        if not p.exists():
            continue
        if self_resolved is not None and p.resolve() == self_resolved:
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        for sh in m.get("shards", []):
            for rh in sh.get("rvas", []):
                excl.add(int(rh, 16))
        for rh in m.get("already_verified_rvas", []):
            excl.add(int(rh, 16))
        for ch in m.get("chunks", []):
            for fn in ch.get("funcs", []):
                excl.add(int(fn["rva"], 16))
        for grp in m.get("groups", []):
            for cl in grp.get("clusters", []) + grp.get("families", []):
                if "skel_hash" in cl:
                    t3_skel_hashes.append(str(cl["skel_hash"]))
                for rh in cl.get("rvas", []):
                    excl.add(int(rh, 16))
    if t3_skel_hashes and db_path.exists():
        c = sqlite3.connect(str(db_path))
        try:
            ph = ",".join("?" for _ in t3_skel_hashes)
            for (r_i,) in c.execute(f"SELECT rva FROM functions WHERE skel_hash IN ({ph})", t3_skel_hashes).fetchall():
                excl.add(int(r_i))
        finally:
            c.close()
    return excl


# --- from phase5_loop_lifter.py:_LoopTranslator ---
class _LoopTranslator(_DagTranslator):
    """Iterative fixed-point cyclic-CFG translator inheriting all DAG v2 instruction semantics."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[int, Any],
        loop_scc_groups: list[list[int]],
    ):
        super().__init__(pe, rva, sz, blocks, arity_cache, v2=True)
        self.loop_scc_groups = loop_scc_groups

    def _reset_codegen_state(self) -> None:
        self.used_gprs = set()
        self.used_xmms = set()
        self.uses_flags = False
        self.entry_gpr_slots = set()
        self.entry_xmm_slots = set()
        self.entry_xmm_kinds = {}
        self.entry_stk_slots = set()
        self.read_globals = {}
        self.ext_callees = {}
        self.ext_arg_masks = {}
        self.referenced_labels = set()
        self.branch_count = 0
        self.min_stk_off = None
        self.max_stk_end = None
        self.min_spill_entry_rel = 0
        self._escaped_calls = []
        self._cur_st = None
        self._block_stmts = []
        self._ret_kinds_seen = set()
        self._saw_div = False
        self._call_counter = 0
        self._ext_ret_votes = {}

    def translate_fixed_point(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(12):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("loop_sp_drift") from exc
                    raise
                sig = _state_sig(merged)
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es):
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                else:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        # One clean final codegen pass in sorted PE block address order with fallthrough guard!
        self._reset_codegen_state()
        sorted_blocks = sorted(self.blocks, key=lambda b: b.start_rva)
        for bi, bb in enumerate(sorted_blocks):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            next_start = sorted_blocks[bi + 1].start_rva if bi + 1 < len(sorted_blocks) else None
            ft: int | None = None
            if not bb.ends_ret and bb.tail_target_rva is None:
                last_m = bb.insns[-1].mnemonic if bb.insns else ""
                if last_m in JCC_MAP and len(bb.succs) == 2:
                    ft = bb.succs[1]
                elif last_m != "jmp" and bb.succs:
                    ft = bb.succs[0]
            if ft is not None and ft != next_start:
                stmts.append(f"goto bb_{ft:08x};")
                self.referenced_labels.add(ft)
            self._block_stmts.append((bb.start_rva, stmts))
            if not bb.succs and self._cur_st.sp_off != 0:
                raise LiftError("unbalanced_sp_at_exit")

        # Merge pass-1 pointer deref spans & compare immediates for case synthesis (never alters C++ output)
        for k, (mn, mx) in pass1_deref.items():
            if k in self.deref_args:
                cmn, cmx = self.deref_args[k]
                self.deref_args[k] = (min(cmn, mn), max(cmx, mx))
            else:
                self.deref_args[k] = (mn, mx)
        for tup in pass1_cmp_arg:
            if tup not in self.cmp_arg_imms and len(self.cmp_arg_imms) < 8:
                self.cmp_arg_imms.append(tup)
        for tup_m in pass1_cmp_mem:
            if tup_m not in self.cmp_mem_imms and len(self.cmp_mem_imms) < 10:
                self.cmp_mem_imms.append(tup_m)
        for v in pass1_cmp_other:
            if v not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                self.cmp_other_imms.append(v)

        if set(self.entry_gpr_slots) & set(self.entry_xmm_slots):
            raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    raise LiftError("entry_xmm_v128")

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        ret_kind = "xmm0_bits" if ("xmm0" in self._ret_kinds_seen) else "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if self._escaped_calls:
            if frame_bytes > 4096:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel
            min_e_off = min(e for _cr, _ai, e in self._escaped_calls)
            max_e_off = max(e for _cr, _ai, e in self._escaped_calls)
            if max_e_off > snap_frame_hi - 4 or min_e_off < -4096:
                raise LiftError("escaped_stack_overlaps_spill")
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(128, max(8, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                wlen = min(32, snap_frame_hi - e_off)
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        all_used_vec = set(self.used_xmms) | set(self.used_ymms)

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(all_used_vec),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        return df, self.loop_scc_groups


# --- from phase5_cfg_lifter.py:_CfgTranslator ---
class _CfgTranslator(_LoopTranslator):
    """Unified CFG translator adding trap_unreachable, cpu_pause, vpmaskmov*, & trap exits."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[int, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
    ):
        pe_px = _CfgPeProxy(pe) if not isinstance(pe, _CfgPeProxy) else pe
        super().__init__(pe_px, rva, sz, blocks, arity_cache, loop_scc_groups)
        self.trap_exit_rvas = trap_exit_rvas
        self._callee_xmm_ret_cache: dict[int, bool] = {}

    def _translate_insn(self, ins: Any) -> list[str]:
        m = ins.mnemonic
        if m in ("int3", "ud2"):
            return ["x64match::phase5_cfg::trap_unreachable();"]
        if m == "pause":
            return ["x64match::phase5_cfg::cpu_pause();"]
        return super()._translate_insn(ins)

    def _translate_simd(self, ins: Any) -> list[str]:
        m = ins.mnemonic
        ops = ins.operands
        if (
            m in _VEX_SCALAR_UPPER_MERGE
            and len(ops) >= 3
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) in XMM_TABLE
            and ins.reg_name(ops[1].reg) in XMM_TABLE
        ):
            st = self._cur_st
            assert st is not None
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            ui = XMM_TABLE[ins.reg_name(ops[1].reg)]
            op2_same_xmm = (
                ops[2].type == X86_OP_REG
                and ins.reg_name(ops[2].reg) in XMM_TABLE
                and XMM_TABLE[ins.reg_name(ops[2].reg)] == ui
            )
            if not op2_same_xmm and ui not in st.defined_xmms and (ui in st.clobbered_xmms or ui >= 4):
                was_clob = ui in st.clobbered_xmms
                self.used_xmms.add(ui)
                st.defined_xmms.add(ui)
                st.clobbered_xmms.discard(ui)
                stmts = super()._translate_simd(ins)
                if ui != di:
                    st.defined_xmms.discard(ui)
                    if was_clob:
                        st.clobbered_xmms.add(ui)
                return [f"{self._xmm_var(ui)} = _mm_setzero_si128();"] + stmts
        if m in _MASKMOV_MNEMS:
            st = self._cur_st
            assert st is not None
            ops = ins.operands
            if len(ops) != 3:
                raise LiftError(f"{m}_nops")
            is_ymm = any(o.type == X86_OP_REG and ins.reg_name(o.reg) in YMM_TABLE for o in ops)
            w_m = 32 if is_ymm else 16
            suf = _MASKMOV_MNEMS[m]
            rtable = YMM_TABLE if is_ymm else XMM_TABLE

            def _read_mask_or_src(op: Any) -> str:
                if is_ymm:
                    return self._read_op_ymm(ins, op, "256")
                return self._read_op_xmm(ins, op, "128")

            if ops[0].type == X86_OP_REG and ops[2].type == X86_OP_MEM:
                di = rtable[ins.reg_name(ops[0].reg)]
                mask_e = _read_mask_or_src(ops[1])
                addr, _, _ = self._eval_mem(ins, ops[2], w_m, is_write=False)
                fn = f"x64match::phase5_cfg::{'maskload256' if is_ymm else 'maskload'}_{suf}"
                expr = f"{fn}({addr}, {mask_e})"
                if is_ymm:
                    return [self._write_ymm_stmt(di, expr)]
                return [self._write_xmm_stmt(di, expr, is_vex=True)]

            if ops[0].type == X86_OP_MEM and ops[2].type == X86_OP_REG:
                addr, is_s, soff = self._eval_mem(ins, ops[0], w_m, is_write=True)
                if is_s:
                    self._write_stk_defined(soff, w_m, False)
                mask_e = _read_mask_or_src(ops[1])
                src_e = _read_mask_or_src(ops[2])
                fn_st = f"x64match::phase5_cfg::{'maskstore256' if is_ymm else 'maskstore'}_{suf}"
                return [f"{fn_st}({addr}, {mask_e}, {src_e});"]

            raise LiftError(f"{m}_bad_ops")
        return super()._translate_simd(ins)

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        pk_list: list[str] = []
        call_args: list[str] = []
        arg_gpr_names = ["rcx", "rdx", "r8", "r9"]
        escaped_offsets_here: list[int] = []

        if self.v2:
            slot_kinds, r_int, r_xmm = inspect_callee_arity_v3(self.pe, tgt_rva, self.arity_cache)
            if any(k in ("v128", "mixed") for k in slot_kinds.values()):
                raise LiftError("callee_v128_or_mixed")
            if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
                raise LiftError("callee_mixed_slot")
            xmm_mask = sum(
                (1 if slot_kinds[i] == "f32" else (2 if slot_kinds[i] == "f64" else 3)) << (i * 2)
                for i in r_xmm if i < 4 and i not in st.clobbered_xmms
            )
            max_idx = max(r_int + r_xmm, default=-1)
            if max_idx >= 8:
                raise LiftError("callee_gt8_args")
            r_int_set = set(r_int)
            r_xmm_set = set(r_xmm)
            wcode_by_slot: dict[int, int] = {}
            for si in range(max_idx + 1):
                if si in r_xmm_set:
                    sk = slot_kinds[si]
                    pk_list.append(sk)
                    if si < 4 and si in st.clobbered_xmms:
                        call_args.append("0.0f" if sk == "f32" else "0.0")
                    else:
                        self._mark_xmm_read(ins, si, read_kind=sk)
                        xv = self._xmm_var(si)
                        if sk == "f32":
                            call_args.append(f"_mm_cvtss_f32(x64match::phase5_dag::as_ps({xv}))")
                        else:
                            call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({xv}))")
                elif si < 4:
                    gn = arg_gpr_names[si]
                    if si in r_int_set:
                        if gn in st.clobbered_gprs:
                            pk_list.append("u64")
                            call_args.append("0ULL")
                        else:
                            sk = slot_kinds.get(si, "u64")
                            if gn in st.tainted_regs:
                                e_off = st.stk_alias.get(gn)
                                if e_off is None:
                                    raise LiftError("stack_addr_escapes_to_mem")
                                if e_off > self.min_spill_entry_rel - 4 or e_off < -4096:
                                    raise LiftError("stack_escape_bad_off")
                                self._escaped_calls.append((tgt_rva, si, e_off))
                                escaped_offsets_here.append(e_off)
                                sk = "u64"
                            self._mark_gpr_read(ins, gn, si)
                            pk_list.append(sk)
                            wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                            if sk == "u64":
                                call_args.append(f"r_{gn}")
                            else:
                                ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                                call_args.append(f"static_cast<{ct_s}>(r_{gn})")
                    else:
                        pk_list.append("u64")
                        call_args.append("0ULL")
                else:
                    if si in r_int_set:
                        sk = slot_kinds.get(si, "u64")
                        soff = st.sp_off + (0x28 if is_tail else 0x20) + (si - 4) * 8
                        self._note_stk_access(soff, 8)
                        if not any((soff + k) in st.defined_stk for k in range(8)):
                            raise LiftError("read_uninit_stack_arg_to_call")
                        if any((soff + k) in st.tainted_stk for k in range(8)):
                            e_off = st.stk_slot_alias.get(soff)
                            if e_off is None:
                                raise LiftError("stack_addr_escapes_to_mem")
                            if e_off > self.min_spill_entry_rel - 4 or e_off < -4096:
                                raise LiftError("stack_escape_bad_off")
                            self._escaped_calls.append((tgt_rva, si, e_off))
                            escaped_offsets_here.append(e_off)
                            sk = "u64"
                        pk_list.append(sk)
                        wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                        addr_sa = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
                        if sk == "u64":
                            call_args.append(f"x64match::phase5_dag::read_mem<uint64_t>({addr_sa})")
                        else:
                            ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                            call_args.append(f"static_cast<{ct_s}>(x64match::phase5_dag::read_mem<uint64_t>({addr_sa}))")
                    else:
                        pk_list.append("u64")
                        call_args.append("0ULL")
            int_wmask = sum(wc << (si * 3) for si, wc in wcode_by_slot.items())
            if tgt_rva in self.ext_arg_masks:
                prev_im, prev_xm = self.ext_arg_masks[tgt_rva]
                prev_raw = prev_im & 0x00FFFFFF
                merged_raw = 0
                for a_s in range(8):
                    wc_m = max((prev_raw >> (a_s * 3)) & 7, (int_wmask >> (a_s * 3)) & 7)
                    merged_raw |= wc_m << (a_s * 3)
                int_wmask = merged_raw
                xmm_mask = (prev_xm & 0xFFFF) | xmm_mask
            self.ext_arg_masks[tgt_rva] = (0xCB000000 | int_wmask, 0xCAFE0000 | xmm_mask)
        else:
            ni, nx, rg, rx = inspect_callee_arity(self.pe, tgt_rva, self.arity_cache)
            if ni > 4 or nx > 4:
                raise LiftError("callee_gt4_args")
            if set(rg) & set(rx):
                raise LiftError("callee_mixed_slot")
            n_slots = max(ni, nx)
            for si in range(n_slots):
                if si in rx:
                    pk_list.append("f128")
                    self._mark_xmm_read(ins, si)
                    call_args.append(f"x64match::phase5_dag::as_ps({self._xmm_var(si)})")
                else:
                    pk_list.append("u64")
                    gn = arg_gpr_names[si]
                    if gn in st.tainted_regs:
                        raise LiftError("stack_addr_escapes_to_call")
                    self._mark_gpr_read(ins, gn, si)
                    call_args.append(f"r_{gn}")

        ret_is_xmm = False
        if not is_tail:
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
            pos_i = [x.address for x in cur_bb.insns].index(ins.address)
            bfs_q: deque[tuple[int, int, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False)])
            visited_succs: set[tuple[int, bool]] = set()
            steps = 0
            found_xmm_decision = False
            while bfs_q and steps < 28 and not found_xmm_decision:
                b_start, start_idx, rax_ov = bfs_q.popleft()
                bb_cur = bb_by_rva.get(b_start)
                if bb_cur is None:
                    continue
                stop_branch = False
                for nxt in bb_cur.insns[start_idx:]:
                    steps += 1
                    if steps > 28:
                        stop_branch = True
                        break
                    nm = nxt.mnemonic
                    nops = nxt.operands
                    if nm == "call":
                        stop_branch = True
                        break
                    if nm == "ret":
                        if not rax_ov and _callee_returns_xmm0(self.pe, tgt_rva, self._callee_xmm_ret_cache):
                            ret_is_xmm = True
                            found_xmm_decision = True
                        stop_branch = True
                        break
                    if nm == "jmp":
                        break
                    xmm0_in_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                    if xmm0_in_ops:
                        is_z = (
                            nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                            and (
                                (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                                or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                            )
                        )
                        is_wo0 = (
                            is_z
                            or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                            or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                        )
                        ignore_false_op1 = (
                            nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                            and len(nops) >= 3
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and nops[0].reg == nops[1].reg
                            and not (
                                nops[2].type == X86_OP_REG
                                and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0")
                            )
                        )
                        eff_xmm0_ops = [oi for oi in xmm0_in_ops if not (ignore_false_op1 and oi == 1)]
                        reads_xmm0 = any(oi > 0 for oi in eff_xmm0_ops) or (0 in eff_xmm0_ops and not is_wo0)
                        if reads_xmm0:
                            ret_is_xmm = True
                            found_xmm_decision = True
                            stop_branch = True
                            break
                        if 0 in xmm0_in_ops and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                            stop_branch = True
                            break
                    mentions_rax_reg = [
                        oi for oi, o in enumerate(nops)
                        if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"
                    ]
                    mentions_rax_mem = any(
                        o.type == X86_OP_MEM and (
                            GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax"
                            or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax"
                        )
                        for o in nops
                    )
                    if mentions_rax_reg or mentions_rax_mem:
                        is_zero_gpr = (
                            nm in ("xor", "sub")
                            and len(nops) == 2
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and nops[0].reg == nops[1].reg
                        )
                        reads_rax = (
                            mentions_rax_mem
                            or (any(oi > 0 for oi in mentions_rax_reg) and not is_zero_gpr)
                            or (
                                0 in mentions_rax_reg
                                and nm not in _WRITE_ONLY_RAX_OPS
                                and not nm.startswith("set")
                                and not is_zero_gpr
                            )
                        )
                        if reads_rax and not rax_ov:
                            ret_is_xmm = False
                            found_xmm_decision = True
                            stop_branch = True
                            break
                        if 0 in mentions_rax_reg:
                            rax_ov = True
                if not stop_branch and not found_xmm_decision:
                    for sr in bb_cur.succs:
                        if sr in bb_by_rva and (sr, rax_ov) not in visited_succs:
                            visited_succs.add((sr, rax_ov))
                            bfs_q.append((sr, 0, rax_ov))
        else:
            ret_is_xmm = False

        if tgt_rva in self._ext_ret_votes and self._ext_ret_votes[tgt_rva] != ret_is_xmm:
            raise LiftError("callee_ret_kind_conflict")
        self._ext_ret_votes[tgt_rva] = ret_is_xmm
        if tgt_rva in self.ext_callees:
            prev_pks, _ = self.ext_callees[tgt_rva]
            n_s = max(len(prev_pks), len(pk_list))
            merged_p: list[str] = []
            for k in range(n_s):
                pa = prev_pks[k] if k < len(prev_pks) else None
                pb = pk_list[k] if k < len(pk_list) else None
                if pa is not None and pb is not None and pa != pb:
                    if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                        merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                    else:
                        raise LiftError("callee_param_conflict")
                else:
                    merged_p.append(pa or pb or "u64")
            self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
        else:
            self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            return [f"return w64_ext_{tgt_rva:08x}({', '.join(call_args)});"], ret_is_xmm

        for cg in CALLER_SAVED_GPRS:
            st.stk_alias.pop(cg, None)
            st.arg_alias.pop(cg, None)
            st.tainted_regs.discard(cg)
            st.clobbered_gprs.add(cg)
            if cg in st.defined_gprs:
                st.defined_gprs.discard(cg)
        for xi in range(6):
            st.defined_xmms.discard(xi)
            st.xmm_arg_alias.pop(xi, None)
            st.clobbered_xmms.add(xi)
        st.flags_def = False

        for e_off in escaped_offsets_here:
            hi_lim = min(self.min_spill_entry_rel, e_off + 64)
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)
                self._write_stk_defined(e_off, hi_lim - e_off, False)

        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); {w_ret} }}"], True
        self._mark_gpr_write("rax")
        return [f"{{ const uint64_t {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def translate_fixed_point(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(16):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("cfg_sp_drift") from exc
                    raise
                sig = _state_sig(merged)
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es):
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        sorted_blocks = sorted(self.blocks, key=lambda b: b.start_rva)
        for bi, bb in enumerate(sorted_blocks):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            next_start = sorted_blocks[bi + 1].start_rva if bi + 1 < len(sorted_blocks) else None
            ft: int | None = None
            if (not bb.ends_ret) and (bb.tail_target_rva is None) and (bb.start_rva not in self.trap_exit_rvas):
                last_m = bb.insns[-1].mnemonic if bb.insns else ""
                if last_m in JCC_MAP and len(bb.succs) == 2:
                    ft = bb.succs[1]
                elif last_m != "jmp" and bb.succs:
                    ft = bb.succs[0]
            if ft is not None and ft != next_start:
                stmts.append(f"goto bb_{ft:08x};")
                self.referenced_labels.add(ft)
            self._block_stmts.append((bb.start_rva, stmts))
            if (not bb.succs) and (bb.start_rva not in self.trap_exit_rvas) and self._cur_st.sp_off != 0:
                raise LiftError("unbalanced_sp_at_exit")

        for k, (mn, mx) in pass1_deref.items():
            if k in self.deref_args:
                cmn, cmx = self.deref_args[k]
                self.deref_args[k] = (min(cmn, mn), max(cmx, mx))
            else:
                self.deref_args[k] = (mn, mx)
        for tup in pass1_cmp_arg:
            if tup not in self.cmp_arg_imms and len(self.cmp_arg_imms) < 8:
                self.cmp_arg_imms.append(tup)
        for tup_m in pass1_cmp_mem:
            if tup_m not in self.cmp_mem_imms and len(self.cmp_mem_imms) < 12:
                self.cmp_mem_imms.append(tup_m)
        for v in pass1_cmp_other:
            if v not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                self.cmp_other_imms.append(v)

        if set(self.entry_gpr_slots) & set(self.entry_xmm_slots):
            raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    raise LiftError("entry_xmm_v128")

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        ret_kind = "xmm0_bits" if ("xmm0" in self._ret_kinds_seen) else "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if self._escaped_calls:
            if frame_bytes > 4096:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel
            min_e_off = min(e for _cr, _ai, e in self._escaped_calls)
            max_e_off = max(e for _cr, _ai, e in self._escaped_calls)
            if max_e_off > snap_frame_hi - 4 or min_e_off < -4096:
                raise LiftError("escaped_stack_overlaps_spill")
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(512, max(8, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                wlen = min(32, snap_frame_hi - e_off)
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        all_used_vec = set(self.used_xmms) | set(self.used_ymms)

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(all_used_vec),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        return df, self.loop_scc_groups


# --- from phase5_v128_lifter.py:_V128Translator ---
class _V128Translator(_CfgTranslator):
    """CFG translator supporting Win64 `__vectorcall` `__m128` (`v128`) params in `xmm0..xmm3`."""

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        pk_list: list[str] = []
        call_args: list[str] = []
        arg_gpr_names = ["rcx", "rdx", "r8", "r9"]
        escaped_offsets_here: list[int] = []

        slot_kinds, r_int, r_xmm = inspect_callee_arity_v3(self.pe, tgt_rva, self.arity_cache)
        if any(k == "mixed" for k in slot_kinds.values()):
            raise LiftError("callee_mixed_slot")
        if any(xi >= 4 for xi in r_xmm):
            raise LiftError("xmm_slot_ge4")
        if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
            raise LiftError("callee_mixed_slot")

        xmm_mask = sum(
            (1 if slot_kinds[i] == "f32" else (2 if slot_kinds[i] == "f64" else 3)) << (i * 2)
            for i in r_xmm
            if i < 4 and i not in st.clobbered_xmms
        )
        max_idx = max(r_int + r_xmm, default=-1)
        if max_idx >= 8:
            raise LiftError("callee_gt8_args")
        r_int_set = set(r_int)
        r_xmm_set = set(r_xmm)
        wcode_by_slot: dict[int, int] = {}

        for si in range(max_idx + 1):
            if si in r_xmm_set:
                sk = slot_kinds[si]
                if sk == "v128":
                    pk_list.append("f128")
                    if si in st.clobbered_xmms:
                        call_args.append("_mm_setzero_ps()")
                    else:
                        self._mark_xmm_read(ins, si, read_kind="v128")
                        xv = self._xmm_var(si)
                        call_args.append(f"x64match::phase5_dag::as_ps({xv})")
                else:
                    pk_list.append(sk)
                    if si in st.clobbered_xmms:
                        call_args.append("0.0f" if sk == "f32" else "0.0")
                    else:
                        self._mark_xmm_read(ins, si, read_kind=sk)
                        xv = self._xmm_var(si)
                        if sk == "f32":
                            call_args.append(f"_mm_cvtss_f32(x64match::phase5_dag::as_ps({xv}))")
                        else:
                            call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({xv}))")
            elif si < 4:
                gn = arg_gpr_names[si]
                if si in r_int_set:
                    if gn in st.clobbered_gprs:
                        pk_list.append("u64")
                        call_args.append("0ULL")
                    else:
                        sk = slot_kinds.get(si, "u64")
                        if gn in st.tainted_regs:
                            e_off = st.stk_alias.get(gn)
                            if e_off is None:
                                raise LiftError("stack_addr_escapes_to_mem")
                            if e_off > self.min_spill_entry_rel - 4 or e_off < -4096:
                                raise LiftError("stack_escape_bad_off")
                            self._escaped_calls.append((tgt_rva, si, e_off))
                            escaped_offsets_here.append(e_off)
                            sk = "u64"
                        self._mark_gpr_read(ins, gn, si)
                        pk_list.append(sk)
                        wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                        if sk == "u64":
                            call_args.append(f"r_{gn}")
                        else:
                            ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                            call_args.append(f"static_cast<{ct_s}>(r_{gn})")
                else:
                    pk_list.append("u64")
                    call_args.append("0ULL")
            else:
                if si in r_int_set:
                    sk = slot_kinds.get(si, "u64")
                    soff = st.sp_off + (0x28 if is_tail else 0x20) + (si - 4) * 8
                    self._note_stk_access(soff, 8)
                    if not any((soff + k) in st.defined_stk for k in range(8)):
                        raise LiftError("read_uninit_stack_arg_to_call")
                    if any((soff + k) in st.tainted_stk for k in range(8)):
                        e_off = st.stk_slot_alias.get(soff)
                        if e_off is None:
                            raise LiftError("stack_addr_escapes_to_mem")
                        if e_off > self.min_spill_entry_rel - 4 or e_off < -4096:
                            raise LiftError("stack_escape_bad_off")
                        self._escaped_calls.append((tgt_rva, si, e_off))
                        escaped_offsets_here.append(e_off)
                        sk = "u64"
                    pk_list.append(sk)
                    wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                    addr_sa = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
                    if sk == "u64":
                        call_args.append(f"x64match::phase5_dag::read_mem<uint64_t>({addr_sa})")
                    else:
                        ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                        call_args.append(f"static_cast<{ct_s}>(x64match::phase5_dag::read_mem<uint64_t>({addr_sa}))")
                else:
                    pk_list.append("u64")
                    call_args.append("0ULL")

        int_wmask = sum(wc << (si * 3) for si, wc in wcode_by_slot.items())
        if tgt_rva in self.ext_arg_masks:
            prev_im, prev_xm = self.ext_arg_masks[tgt_rva]
            prev_raw = prev_im & 0x00FFFFFF
            merged_raw = 0
            for a_s in range(8):
                wc_m = max((prev_raw >> (a_s * 3)) & 7, (int_wmask >> (a_s * 3)) & 7)
                merged_raw |= wc_m << (a_s * 3)
            int_wmask = merged_raw
            xmm_mask = (prev_xm & 0xFFFF) | xmm_mask
        self.ext_arg_masks[tgt_rva] = (0xCB000000 | int_wmask, 0xCAFE0000 | xmm_mask)

        ret_is_xmm = False
        if not is_tail:
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
            pos_i = [x.address for x in cur_bb.insns].index(ins.address)
            bfs_q: deque[tuple[int, int, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False)])
            visited_succs: set[tuple[int, bool]] = set()
            steps = 0
            found_xmm_decision = False
            while bfs_q and steps < 28 and not found_xmm_decision:
                b_start, start_idx, rax_ov = bfs_q.popleft()
                bb_cur = bb_by_rva.get(b_start)
                if bb_cur is None:
                    continue
                stop_branch = False
                for nxt in bb_cur.insns[start_idx:]:
                    steps += 1
                    if steps > 28:
                        stop_branch = True
                        break
                    nm = nxt.mnemonic
                    nops = nxt.operands
                    if nm == "call":
                        stop_branch = True
                        break
                    if nm == "ret":
                        if not rax_ov and _callee_returns_xmm0(self.pe, tgt_rva, self._callee_xmm_ret_cache):
                            ret_is_xmm = True
                            found_xmm_decision = True
                        stop_branch = True
                        break
                    if nm == "jmp":
                        break
                    xmm0_in_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                    if xmm0_in_ops:
                        is_z = (
                            nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                            and (
                                (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                                or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                            )
                        )
                        is_wo0 = (
                            is_z
                            or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                            or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                        )
                        ignore_false_op1 = (
                            nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                            and len(nops) >= 3
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and nops[0].reg == nops[1].reg
                            and not (
                                nops[2].type == X86_OP_REG
                                and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0")
                            )
                        )
                        eff_xmm0_ops = [oi for oi in xmm0_in_ops if not (ignore_false_op1 and oi == 1)]
                        reads_xmm0 = any(oi > 0 for oi in eff_xmm0_ops) or (0 in eff_xmm0_ops and not is_wo0)
                        if reads_xmm0:
                            ret_is_xmm = True
                            found_xmm_decision = True
                            stop_branch = True
                            break
                        if 0 in xmm0_in_ops and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                            stop_branch = True
                            break
                    mentions_rax_reg = [
                        oi for oi, o in enumerate(nops)
                        if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"
                    ]
                    mentions_rax_mem = any(
                        o.type == X86_OP_MEM and (
                            GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax"
                            or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax"
                        )
                        for o in nops
                    )
                    if mentions_rax_reg or mentions_rax_mem:
                        is_zero_gpr = (
                            nm in ("xor", "sub")
                            and len(nops) == 2
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and nops[0].reg == nops[1].reg
                        )
                        reads_rax = (
                            mentions_rax_mem
                            or (any(oi > 0 for oi in mentions_rax_reg) and not is_zero_gpr)
                            or (
                                0 in mentions_rax_reg
                                and nm not in _WRITE_ONLY_RAX_OPS
                                and not nm.startswith("set")
                                and not is_zero_gpr
                            )
                        )
                        if reads_rax and not rax_ov:
                            ret_is_xmm = False
                            found_xmm_decision = True
                            stop_branch = True
                            break
                        if 0 in mentions_rax_reg:
                            rax_ov = True
                if not stop_branch and not found_xmm_decision:
                    for sr in bb_cur.succs:
                        if sr in bb_by_rva and (sr, rax_ov) not in visited_succs:
                            visited_succs.add((sr, rax_ov))
                            bfs_q.append((sr, 0, rax_ov))

        if tgt_rva in self._ext_ret_votes and self._ext_ret_votes[tgt_rva] != ret_is_xmm:
            raise LiftError("callee_ret_kind_conflict")
        self._ext_ret_votes[tgt_rva] = ret_is_xmm
        if tgt_rva in self.ext_callees:
            prev_pks, _ = self.ext_callees[tgt_rva]
            n_s = max(len(prev_pks), len(pk_list))
            merged_p: list[str] = []
            for k in range(n_s):
                pa = prev_pks[k] if k < len(prev_pks) else None
                pb = pk_list[k] if k < len(pk_list) else None
                if pa is not None and pb is not None and pa != pb:
                    if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                        merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                    else:
                        raise LiftError("callee_param_conflict")
                else:
                    merged_p.append(pa or pb or "u64")
            self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
        else:
            self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            return [f"return w64_ext_{tgt_rva:08x}({', '.join(call_args)});"], ret_is_xmm

        for cg in CALLER_SAVED_GPRS:
            st.stk_alias.pop(cg, None)
            st.arg_alias.pop(cg, None)
            st.tainted_regs.discard(cg)
            st.clobbered_gprs.add(cg)
            if cg in st.defined_gprs:
                st.defined_gprs.discard(cg)
        for xi in range(6):
            st.defined_xmms.discard(xi)
            st.xmm_arg_alias.pop(xi, None)
            st.clobbered_xmms.add(xi)
        st.flags_def = False

        for e_off in escaped_offsets_here:
            hi_lim = min(self.min_spill_entry_rel, e_off + 64)
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)
                self._write_stk_defined(e_off, hi_lim - e_off, False)

        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); {w_ret} }}"], True
        self._mark_gpr_write("rax")
        return [f"{{ const uint64_t {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def translate_fixed_point(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(16):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("cfg_sp_drift") from exc
                    raise
                sig = _state_sig(merged)
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es):
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        sorted_blocks = sorted(self.blocks, key=lambda b: b.start_rva)
        for bi, bb in enumerate(sorted_blocks):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            next_start = sorted_blocks[bi + 1].start_rva if bi + 1 < len(sorted_blocks) else None
            ft: int | None = None
            if (not bb.ends_ret) and (bb.tail_target_rva is None) and (bb.start_rva not in self.trap_exit_rvas):
                last_m = bb.insns[-1].mnemonic if bb.insns else ""
                if last_m in JCC_MAP and len(bb.succs) == 2:
                    ft = bb.succs[1]
                elif last_m != "jmp" and bb.succs:
                    ft = bb.succs[0]
            if ft is not None and ft != next_start:
                stmts.append(f"goto bb_{ft:08x};")
                self.referenced_labels.add(ft)
            self._block_stmts.append((bb.start_rva, stmts))
            if (not bb.succs) and (bb.start_rva not in self.trap_exit_rvas) and self._cur_st.sp_off != 0:
                raise LiftError("unbalanced_sp_at_exit")

        for k, (mn, mx) in pass1_deref.items():
            if k in self.deref_args:
                cmn, cmx = self.deref_args[k]
                self.deref_args[k] = (min(cmn, mn), max(cmx, mx))
            else:
                self.deref_args[k] = (mn, mx)
        for tup in pass1_cmp_arg:
            if tup not in self.cmp_arg_imms and len(self.cmp_arg_imms) < 8:
                self.cmp_arg_imms.append(tup)
        for tup_m in pass1_cmp_mem:
            if tup_m not in self.cmp_mem_imms and len(self.cmp_mem_imms) < 12:
                self.cmp_mem_imms.append(tup_m)
        for v in pass1_cmp_other:
            if v not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                self.cmp_other_imms.append(v)

        if set(self.entry_gpr_slots) & set(self.entry_xmm_slots):
            raise LiftError("mixed_slot_int_and_xmm")
        if any(xi >= 4 for xi in self.entry_xmm_slots):
            raise LiftError("xmm_slot_ge4")

        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    resolved_entry_xmm[xi] = "f128"

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        ret_kind = "xmm0_bits" if ("xmm0" in self._ret_kinds_seen) else "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if self._escaped_calls:
            if frame_bytes > 4096:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel
            min_e_off = min(e for _cr, _ai, e in self._escaped_calls)
            max_e_off = max(e for _cr, _ai, e in self._escaped_calls)
            if max_e_off > snap_frame_hi - 4 or min_e_off < -4096:
                raise LiftError("escaped_stack_overlaps_spill")
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(512, max(8, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                wlen = min(32, snap_frame_hi - e_off)
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        all_used_vec = set(self.used_xmms) | set(self.used_ymms)

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(all_used_vec),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        return df, self.loop_scc_groups


# --- from phase5_cfg_v4_lifter.py:_V4Translator ---
class _V4Translator(_V128Translator):
    """V128/CFG translator that zero-extends sub-word writes to clobbered volatile GPRs."""

    def _gpr_write_stmt(self, reg_name: str, rhs_expr: str) -> tuple[str, str]:
        if reg_name not in GPR_TABLE:
            raise LiftError(f"unknown_gpr:{reg_name}")
        canon, _w, kind, _ai = GPR_TABLE[reg_name]
        is_clob = self._cur_st is not None and canon in self._cur_st.clobbered_gprs
        if is_clob and kind in ("lo8", "lo16"):
            self._mark_gpr_write(canon)
            if kind == "lo8":
                return f"r_{canon} = static_cast<uint64_t>(static_cast<uint8_t>({rhs_expr}));", canon
            return f"r_{canon} = static_cast<uint64_t>(static_cast<uint16_t>({rhs_expr}));", canon
        return super()._gpr_write_stmt(reg_name, rhs_expr)


# --- from phase5_cfg_v5_lifter.py:_V5Translator ---
class _V5Translator(_V4Translator):
    """CFG v5 translator adding 3-state callee return resolution, static __chkstk, lzcnt/xchg/vpsadbw, and written_globals."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[int, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
        *,
        forced_xmm_callees: set[int] | None = None,
    ):
        super().__init__(pe, rva, sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas)
        self.written_globals: dict[int, int] = {}
        self.forced_xmm_callees: set[int] = set(forced_xmm_callees or ())
        self._ext_ret_state: dict[int, str] = {}
        self._emitted_callee_ret_xmm: dict[int, bool] = {}
        self._blk_const_rax: int | None = None
        self._cur_gpr_w: dict[str, int] = {}
        self._cur_stk_w: dict[int, int] = {}
        self._cur_rax_unread: bool = False
        self._cur_xmm0_unread: bool = False
        self._ret_widths_seen: set[int] = set()

    def _reset_codegen_state(self) -> None:
        super()._reset_codegen_state()
        self.written_globals = {}
        self._ext_ret_state = {}
        self._emitted_callee_ret_xmm = {}
        self._blk_const_rax = None
        self._cur_gpr_w = {}
        self._cur_stk_w = {}
        self._cur_rax_unread = False
        self._cur_xmm0_unread = False
        self._ret_widths_seen = set()

    def _note_stk_access(self, off: int, width: int) -> None:
        if off < -32768 or off + width > 0x100:
            raise LiftError("stk_out_of_range")
        self.min_stk_off = off if self.min_stk_off is None else min(self.min_stk_off, off)
        end = off + width
        self.max_stk_end = end if self.max_stk_end is None else max(self.max_stk_end, end)

    def _eval_mem(
        self, ins: Any, op: Any, access_w: int, *, is_write: bool = False, is_lea: bool = False
    ) -> tuple[str, bool, int | None]:
        expr, is_stk, stk_off = super()._eval_mem(ins, op, access_w, is_write=is_write, is_lea=is_lea)
        mem = op.mem
        if (not is_lea) and is_write and mem.segment == 0 and mem.base == X86_REG_RIP:
            tgt_rva = (ins.address - get_image_base()) + ins.size + mem.disp
            if _is_writable_rva(self.pe, tgt_rva):
                self.written_globals[tgt_rva] = max(self.written_globals.get(tgt_rva, 0), min(16, access_w))
        return expr, is_stk, stk_off

    def _translate_simd(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        m = ins.mnemonic
        ops = ins.operands

        if m in ("psadbw", "vpsadbw"):
            is_vex = (m == "vpsadbw")
            is_ymm = self.v2 and any(o.type == X86_OP_REG and ins.reg_name(o.reg) in YMM_TABLE for o in ops)
            rtable = YMM_TABLE if is_ymm else XMM_TABLE
            dst_rn = ins.reg_name(ops[0].reg)
            if dst_rn not in rtable:
                raise LiftError("psadbw_mmx")
            di = rtable[dst_rn]
            op_a, op_b = (ops[1], ops[2]) if is_vex else (ops[0], ops[1])
            if is_ymm:
                ea = self._read_op_ymm(ins, op_a, "256")
                eb = self._read_op_ymm(ins, op_b, "256")
                return [self._write_ymm_stmt(di, f"x64match::phase5_v5::sad_epu8_256({ea}, {eb})")]
            ea = self._read_op_xmm(ins, op_a, "128")
            eb = self._read_op_xmm(ins, op_b, "128")
            return [self._write_xmm_stmt(di, f"x64match::phase5_v5::sad_epu8_128({ea}, {eb})", is_vex=is_vex)]

        if (
            m in _VEX_SCALAR_UPPER_MERGE
            and len(ops) >= 3
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) in XMM_TABLE
            and ins.reg_name(ops[1].reg) in XMM_TABLE
        ):
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            ui = XMM_TABLE[ins.reg_name(ops[1].reg)]
            op2_same_xmm = (
                ops[2].type == X86_OP_REG
                and ins.reg_name(ops[2].reg) in XMM_TABLE
                and XMM_TABLE[ins.reg_name(ops[2].reg)] == ui
            )
            if not op2_same_xmm and ui not in st.defined_xmms and (
                ui in st.clobbered_xmms
                or ui >= 4
                or ui in self.entry_gpr_slots
                or (m in ("vcvtsi2ss", "vcvtsi2sd") and ops[0].reg != ops[1].reg)
            ):
                was_clob = ui in st.clobbered_xmms
                self.used_xmms.add(ui)
                st.defined_xmms.add(ui)
                st.clobbered_xmms.discard(ui)
                stmts = super()._translate_simd(ins)
                if ui != di:
                    st.defined_xmms.discard(ui)
                    if was_clob:
                        st.clobbered_xmms.add(ui)
                zero_stmt = f"y_{ui} = _mm256_setzero_si256();" if ui in self.used_ymms else f"x_{ui} = _mm_setzero_si128();"
                return [zero_stmt] + stmts

        return super()._translate_simd(ins)

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        if (not is_tail) and tgt_rva == next(iter(get_chkstk_rvas()), -1):
            st.flags_def = False
            return [], False

        pk_list: list[str] = []
        call_args: list[str] = []
        arg_gpr_names = ["rcx", "rdx", "r8", "r9"]
        escaped_offsets_here: list[int] = []

        slot_kinds, r_int, r_xmm = inspect_callee_arity_v5(self.pe, tgt_rva, self.arity_cache)
        if any(k == "mixed" for k in slot_kinds.values()):
            raise LiftError("callee_mixed_slot")
        if any(xi >= 4 for xi in r_xmm):
            raise LiftError("xmm_slot_ge4")
        if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
            raise LiftError("callee_mixed_slot")

        xmm_mask = sum(
            (1 if slot_kinds[i] == "f32" else (2 if slot_kinds[i] == "f64" else 3)) << (i * 2)
            for i in r_xmm
            if i < 4 and i not in st.clobbered_xmms
        )
        max_idx = max(r_int + r_xmm, default=-1)
        if max_idx >= 8:
            raise LiftError("callee_gt8_args")
        r_int_set = set(r_int)
        r_xmm_set = set(r_xmm)
        wcode_by_slot: dict[int, int] = {}

        for si in range(max_idx + 1):
            if si in r_xmm_set:
                sk = slot_kinds[si]
                if sk == "v128":
                    pk_list.append("f128")
                    if si in st.clobbered_xmms:
                        call_args.append("_mm_setzero_ps()")
                    else:
                        self._mark_xmm_read(ins, si, read_kind="v128")
                        xv = self._xmm_var(si)
                        call_args.append(f"x64match::phase5_dag::as_ps({xv})")
                else:
                    pk_list.append(sk)
                    if si in st.clobbered_xmms:
                        call_args.append("0.0f" if sk == "f32" else "0.0")
                    else:
                        self._mark_xmm_read(ins, si, read_kind=sk)
                        xv = self._xmm_var(si)
                        if sk == "f32":
                            call_args.append(f"_mm_cvtss_f32(x64match::phase5_dag::as_ps({xv}))")
                        else:
                            call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({xv}))")
            elif si < 4:
                gn = arg_gpr_names[si]
                if si in r_int_set:
                    if gn in st.clobbered_gprs:
                        pk_list.append("u64")
                        call_args.append("0ULL")
                    else:
                        sk = slot_kinds.get(si, "u64")
                        if gn in st.tainted_regs:
                            e_off = st.stk_alias.get(gn)
                            if e_off is None:
                                raise LiftError("stack_addr_escapes_to_mem")
                            if e_off > self.min_spill_entry_rel - 4 or e_off < -16384:
                                raise LiftError("stack_escape_bad_off")
                            self._escaped_calls.append((tgt_rva, si, e_off))
                            escaped_offsets_here.append(e_off)
                            sk = "u64"
                        else:
                            gw_arg = self._cur_gpr_w.get(gn, 8)
                            if gw_arg == 1 and sk in ("u16", "u32", "u64"):
                                sk = "u8"
                            elif gw_arg == 2 and sk in ("u32", "u64"):
                                sk = "u16"
                        self._mark_gpr_read(ins, gn, si)
                        pk_list.append(sk)
                        wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                        if sk == "u64":
                            call_args.append(f"r_{gn}")
                        else:
                            ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                            call_args.append(f"static_cast<{ct_s}>(r_{gn})")
                else:
                    pk_list.append("u64")
                    call_args.append("0ULL")
            else:
                if si in r_int_set:
                    sk = slot_kinds.get(si, "u64")
                    soff = st.sp_off + (0x28 if is_tail else 0x20) + (si - 4) * 8
                    self._note_stk_access(soff, 8)
                    if not any((soff + k) in st.defined_stk for k in range(8)):
                        raise LiftError("read_uninit_stack_arg_to_call")
                    if any((soff + k) in st.tainted_stk for k in range(8)):
                        e_off = st.stk_slot_alias.get(soff)
                        if e_off is None:
                            raise LiftError("stack_addr_escapes_to_mem")
                        if e_off > self.min_spill_entry_rel - 4 or e_off < -16384:
                            raise LiftError("stack_escape_bad_off")
                        self._escaped_calls.append((tgt_rva, si, e_off))
                        escaped_offsets_here.append(e_off)
                        sk = "u64"
                    pk_list.append(sk)
                    wcode_by_slot[si] = {"u8": 1, "u16": 2, "u32": 3, "u64": 4}[sk]
                    addr_sa = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
                    if sk == "u64":
                        call_args.append(f"x64match::phase5_dag::read_mem<uint64_t>({addr_sa})")
                    else:
                        ct_s = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}[sk]
                        call_args.append(f"static_cast<{ct_s}>(x64match::phase5_dag::read_mem<uint64_t>({addr_sa}))")
                else:
                    pk_list.append("u64")
                    call_args.append("0ULL")

        int_wmask = sum(wc << (si * 3) for si, wc in wcode_by_slot.items())
        if tgt_rva in self.ext_arg_masks:
            prev_im, prev_xm = self.ext_arg_masks[tgt_rva]
            prev_raw = prev_im & 0x00FFFFFF
            merged_raw = 0
            for a_s in range(8):
                wc_m = max((prev_raw >> (a_s * 3)) & 7, (int_wmask >> (a_s * 3)) & 7)
                merged_raw |= wc_m << (a_s * 3)
            int_wmask = merged_raw
            xmm_mask = (prev_xm & 0xFFFF) | xmm_mask
        self.ext_arg_masks[tgt_rva] = (0xCB000000 | int_wmask, 0xCAFE0000 | xmm_mask)

        # 3-state callee return kind resolution: "xmm0" | "rax" | "unused"
        ret_vote = "unused"
        if not is_tail:
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
            pos_i = [x.address for x in cur_bb.insns].index(ins.address)
            bfs_q: deque[tuple[int, int, bool, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False, True)])
            visited_succs: set[tuple[int, bool, bool]] = set()
            steps = 0
            found_xmm_decision = False
            while bfs_q and steps < 28 and not found_xmm_decision:
                b_start, start_idx, rax_ov, only_epilogue = bfs_q.popleft()
                bb_cur = bb_by_rva.get(b_start)
                if bb_cur is None:
                    continue
                stop_branch = False
                for nxt in bb_cur.insns[start_idx:]:
                    steps += 1
                    if steps > 28:
                        stop_branch = True
                        break
                    nm = nxt.mnemonic
                    nops = nxt.operands
                    if nm == "call":
                        stop_branch = True
                        break
                    if nm == "ret":
                        if only_epilogue and (not rax_ov) and _callee_returns_xmm0(self.pe, tgt_rva, self._callee_xmm_ret_cache):
                            ret_vote = "xmm0"
                            found_xmm_decision = True
                        stop_branch = True
                        break
                    if nm == "jmp":
                        break
                    is_epi_insn = (
                        nm in ("ret", "nop", "jmp")
                        or (nm == "pop" and len(nops) == 1)
                        or (
                            nm == "add"
                            and len(nops) == 2
                            and nops[0].type == X86_OP_REG
                            and nxt.reg_name(nops[0].reg) == "rsp"
                            and nops[1].type == X86_OP_IMM
                        )
                        or (
                            nm in ("movaps", "vmovaps", "movups", "vmovups")
                            and len(nops) == 2
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_MEM
                            and nops[1].mem.base != 0
                            and nxt.reg_name(nops[1].mem.base) == "rsp"
                            and nxt.reg_name(nops[0].reg) in XMM_TABLE
                            and XMM_TABLE[nxt.reg_name(nops[0].reg)] >= 6
                        )
                    )
                    if not is_epi_insn:
                        only_epilogue = False
                    xmm0_in_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                    if xmm0_in_ops:
                        is_z = (
                            nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                            and (
                                (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                                or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                            )
                        )
                        is_wo0 = (
                            is_z
                            or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                            or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                        )
                        ignore_false_op1 = (
                            nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                            and len(nops) >= 3
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                        )
                        eff_xmm0_ops = [oi for oi in xmm0_in_ops if not (ignore_false_op1 and oi == 1)]
                        reads_xmm0 = (not is_z) and (any(oi > 0 for oi in eff_xmm0_ops) or (0 in eff_xmm0_ops and not is_wo0))
                        if reads_xmm0:
                            ret_vote = "xmm0"
                            found_xmm_decision = True
                            stop_branch = True
                            break
                        if 0 in xmm0_in_ops and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                            stop_branch = True
                            break
                    mentions_rax_reg = [
                        oi for oi, o in enumerate(nops)
                        if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"
                    ]
                    mentions_rax_mem = any(
                        o.type == X86_OP_MEM and (
                            GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax"
                            or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax"
                        )
                        for o in nops
                    )
                    if mentions_rax_reg or mentions_rax_mem:
                        is_zero_gpr = (
                            nm in ("xor", "sub")
                            and len(nops) == 2
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and nops[0].reg == nops[1].reg
                        )
                        reads_rax = (
                            mentions_rax_mem
                            or (any(oi > 0 for oi in mentions_rax_reg) and not is_zero_gpr)
                            or (
                                0 in mentions_rax_reg
                                and nm not in _WRITE_ONLY_RAX_OPS
                                and not nm.startswith("set")
                                and not is_zero_gpr
                            )
                        )
                        if reads_rax and not rax_ov:
                            ret_vote = "rax"
                            found_xmm_decision = True
                            stop_branch = True
                            break
                        if 0 in mentions_rax_reg:
                            rax_ov = True
                if not stop_branch and not found_xmm_decision:
                    next_epi = only_epilogue and (len(bb_cur.succs) == 1)
                    for sr in bb_cur.succs:
                        if sr in bb_by_rva and (sr, rax_ov, next_epi) not in visited_succs:
                            visited_succs.add((sr, rax_ov, next_epi))
                            bfs_q.append((sr, 0, rax_ov, next_epi))
        else:
            ret_vote = "rax"

        prev_state = self._ext_ret_state.get(tgt_rva)
        if prev_state in ("rax", "xmm0") and ret_vote in ("rax", "xmm0") and prev_state != ret_vote:
            raise LiftError("callee_ret_kind_conflict")
        if ret_vote in ("rax", "xmm0"):
            self._ext_ret_state[tgt_rva] = ret_vote
            want_xmm = (ret_vote == "xmm0")
            if tgt_rva in self._emitted_callee_ret_xmm and self._emitted_callee_ret_xmm[tgt_rva] != want_xmm:
                if want_xmm:
                    self.forced_xmm_callees.add(tgt_rva)
                    raise _RetryForceXmmCallee()
                raise LiftError("callee_ret_kind_conflict")
            ret_is_xmm = want_xmm
        else:
            cur_st_vote = self._ext_ret_state.get(tgt_rva, "unused")
            self._ext_ret_state[tgt_rva] = cur_st_vote
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees) or (cur_st_vote == "xmm0")

        self._emitted_callee_ret_xmm[tgt_rva] = ret_is_xmm
        self._ext_ret_votes[tgt_rva] = ret_is_xmm

        if tgt_rva in self.ext_callees:
            prev_pks, _ = self.ext_callees[tgt_rva]
            n_s = max(len(prev_pks), len(pk_list))
            merged_p: list[str] = []
            for k in range(n_s):
                pa = prev_pks[k] if k < len(prev_pks) else None
                pb = pk_list[k] if k < len(pk_list) else None
                if pa is not None and pb is not None and pa != pb:
                    if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                        merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                    else:
                        raise LiftError("callee_param_conflict")
                else:
                    merged_p.append(pa or pb or "u64")
            self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
        else:
            self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
            return [f"return w64_ext_{tgt_rva:08x}({', '.join(call_args)});"], ret_is_xmm

        for cg in CALLER_SAVED_GPRS:
            st.stk_alias.pop(cg, None)
            st.arg_alias.pop(cg, None)
            st.tainted_regs.discard(cg)
            st.clobbered_gprs.add(cg)
            if cg in st.defined_gprs:
                st.defined_gprs.discard(cg)
            self._cur_gpr_w.pop(cg, None)
        for xi in range(6):
            st.defined_xmms.discard(xi)
            st.xmm_arg_alias.pop(xi, None)
            st.clobbered_xmms.add(xi)
        st.flags_def = False

        for e_off in escaped_offsets_here:
            hi_lim = min(self.min_spill_entry_rel, e_off + 1024)
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)
                self._write_stk_defined(e_off, hi_lim - e_off, False)

        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            self._cur_rax_unread = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); {w_ret} }}"], True
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_rax_unread = True
        self._cur_xmm0_unread = False
        return [f"{{ const uint64_t {cname} = w64_ext_{tgt_rva:08x}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def _translate_insn(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        m = ins.mnemonic
        ops = ins.operands

        # Static __chkstk (sub rsp, rax)
        if m in ("sub", "add") and ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) == "rsp":
            if ops[1].type == X86_OP_REG and m == "sub":
                src_canon = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
                if src_canon == "rax" and self._blk_const_rax is not None and 0 < self._blk_const_rax <= 32768:
                    delta = self._blk_const_rax
                    self._blk_const_rax = None
                    st.sp_off -= delta
                    st.stk_alias["rsp"] = st.sp_off
                    self._note_stk_access(st.sp_off, 8)
                    return []
            if ops[1].type != X86_OP_IMM:
                raise LiftError("dynamic_sp")

        # Handle lzcnt
        if m == "lzcnt":
            w = ops[0].size
            if w not in (2, 4, 8):
                raise LiftError(f"lzcnt_w{w}")
            self._blk_const_rax = None
            e1, _, _ = self._read_op_int(ins, ops[1], w)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res")
            if ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                dc0 = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                self._cur_gpr_w[dc0] = max(self._cur_gpr_w.get(dc0, 0), 2) if w == 2 else 8
            self._update_unread_flags(ins)
            ut = UINT_TYPES[w]
            fn = {2: "lzcnt16", 4: "lzcnt32", 8: "lzcnt64"}[w]
            return [f"{{ const {ut} res = x64match::phase5_v5::{fn}(static_cast<{ut}>({e1}), fl); {wstmt} }}"]

        # Handle atomic xchg reg, mem / mem, reg
        if m == "xchg" and len(ops) == 2 and (ops[0].type == X86_OP_MEM or ops[1].type == X86_OP_MEM):
            if not ((ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM) or (ops[0].type == X86_OP_MEM and ops[1].type == X86_OP_REG)):
                raise LiftError("xchg_mem_bad_ops")
            w = ops[0].size
            if w not in (1, 2, 4, 8) or ops[1].size != w:
                raise LiftError(f"xchg_mem_w{w}")
            reg_op, mem_op = (ops[0], ops[1]) if ops[0].type == X86_OP_REG else (ops[1], ops[0])
            ut = UINT_TYPES[w]
            _a_r, is_sr, soff_r = self._eval_mem(ins, mem_op, w, is_write=False)
            if is_sr and soff_r is not None and not any((soff_r + k) in st.defined_stk for k in range(w)):
                raise LiftError("read_uninit_stack_slot")
            reg_e, reg_canon, _ = self._read_op_int(ins, reg_op, w)
            addr, is_s, soff = self._eval_mem(ins, mem_op, w, is_write=True)
            if not is_s and reg_canon in st.tainted_regs:
                raise LiftError("stack_addr_escapes_to_mem")
            mem_tainted = is_s and soff is not None and any((soff + k) in st.tainted_stk for k in range(w))
            if is_s:
                self._write_stk_defined(soff, w, reg_canon in st.tainted_regs)
            w_reg = self._write_op_int(ins, reg_op, w, "xm", res_tainted=mem_tainted)
            old_reg_w = self._cur_gpr_w.get(reg_canon, 8)
            if w in (4, 8):
                self._cur_gpr_w[reg_canon] = self._cur_stk_w.get(soff_r, 8) if (is_sr and soff_r is not None) else 8
            elif w == 1:
                rmode = GPR_TABLE[ins.reg_name(reg_op.reg)][2]
                self._cur_gpr_w[reg_canon] = max(self._cur_gpr_w.get(reg_canon, 0), 2 if rmode == "hi8" else 1)
            else:
                self._cur_gpr_w[reg_canon] = max(self._cur_gpr_w.get(reg_canon, 0), 2)
            if is_s and soff is not None:
                if w in (4, 8):
                    self._cur_stk_w[soff] = old_reg_w
                else:
                    self._cur_stk_w[soff] = max(self._cur_stk_w.get(soff, 0), w)
            self._blk_const_rax = None
            self._update_unread_flags(ins)
            return [
                f"{{ const uint64_t xaddr = {addr}; const {ut} xm = x64match::phase5_dag::read_mem<{ut}>(xaddr); "
                f"const {ut} xr = {reg_e}; x64match::phase5_dag::write_mem<{ut}>(xaddr, xr); {w_reg} }}"
            ]

        # Track intra-block constant rax across mov imm + call next(iter(get_chkstk_rvas()), -1)
        new_const_rax = self._blk_const_rax
        if m == "call":
            tgt = self.pe.rip_target(ins)
            if tgt != next(iter(get_chkstk_rvas()), -1):
                new_const_rax = None
        elif m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG:
            cg0 = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if cg0 == "rax":
                if ops[1].type == X86_OP_IMM:
                    w0 = ops[0].size
                    iv = int(ops[1].imm)
                    if w0 == 8:
                        new_const_rax = iv & 0xFFFFFFFFFFFFFFFF
                    elif w0 == 4:
                        new_const_rax = iv & 0xFFFFFFFF
                    else:
                        new_const_rax = None
                else:
                    new_const_rax = None
        elif m in ("xor", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
            if GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax" and ops[0].size in (4, 8):
                new_const_rax = 0
        elif ops and ops[0].type == X86_OP_REG and m not in ("cmp", "test", "bt", "nop", "push"):
            if GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax":
                new_const_rax = None
        elif m in ("mul", "imul", "div", "idiv", "cbw", "cwde", "cdqe", "cpuid", "rdtsc", "pop"):
            if not (m == "pop" and ops and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] != "rax"):
                new_const_rax = None

        if m == "ret":
            if "rax" in st.tainted_regs:
                raise LiftError("ret_stack_tainted")
            use_xmm0 = (0 in st.defined_xmms) and (
                ("rax" not in st.defined_gprs)
                or (self._cur_xmm0_unread and not self._cur_rax_unread)
            )
            if use_xmm0:
                self._ret_kinds_seen.add("xmm0")
                self._mark_xmm_read(ins, 0)
                return ["return __DAG_RET_XMM0__;"]
            if "rax" in st.defined_gprs:
                self._ret_widths_seen.add(self._cur_gpr_w.get("rax", 8))

        if m in FMA_MNEMS:
            mo_fnm = re.match(r"^v(fnmadd|fnmsub)(132|213|231)(ps|ss|pd|sd)$", m)
            if mo_fnm is not None:
                f_op, f_ord, f_suf = mo_fnm.groups()
                is_ymm = any(o.type == X86_OP_REG and ins.reg_name(o.reg) in YMM_TABLE for o in ops)
                rtable = YMM_TABLE if is_ymm else XMM_TABLE
                di = rtable[ins.reg_name(ops[0].reg)]
                lk = "32" if f_suf == "ss" else ("64" if f_suf == "sd" else "128")

                def _rv(op: Any, l128: str) -> str:
                    if is_ymm:
                        l256 = {"128": "256", "b32": "b32", "b64": "b64", "b128": "b128"}[l128]
                        return self._read_op_ymm(ins, op, l256)
                    return self._read_op_xmm(ins, op, l128)

                ed = _rv(ops[0], "128")
                eb = _rv(ops[1], lk if (ops[1].type == X86_OP_MEM and not is_ymm) else "128")
                ec = _rv(ops[2], lk)
                is_pd = f_suf in ("pd", "sd")
                to_fn = ("as_pd256" if is_pd else "as_ps256") if is_ymm else ("as_pd" if is_pd else "as_ps")
                fr_fn = ("from_pd256" if is_pd else "from_ps256") if is_ymm else ("from_pd" if is_pd else "from_ps")
                a1, a2, a3 = {"132": (ed, ec, eb), "213": (eb, ed, ec), "231": (eb, ec, ed)}[f_ord]
                ysuf = "256" if is_ymm else ""
                core = (
                    f"x64match::phase5_v5::{f_op}{ysuf}_{f_suf}("
                    f"x64match::phase5_dag::{to_fn}({a1}), "
                    f"x64match::phase5_dag::{to_fn}({a2}), "
                    f"x64match::phase5_dag::{to_fn}({a3}))"
                )
                if f_suf == "ss" and f_ord in ("213", "231"):
                    core = f"_mm_move_ss(x64match::phase5_dag::as_ps({ed}), {core})"
                elif f_suf == "sd" and f_ord in ("213", "231"):
                    core = f"_mm_move_sd(x64match::phase5_dag::as_pd({ed}), {core})"
                w_stmt = (
                    self._write_ymm_stmt(di, f"x64match::phase5_dag::{fr_fn}({core})")
                    if is_ymm
                    else self._write_xmm_stmt(di, f"x64match::phase5_dag::{fr_fn}({core})", is_vex=True)
                )
                self._blk_const_rax = new_const_rax
                self._update_unread_flags(ins)
                return [w_stmt]

        pre_sp = st.sp_off
        in_stk_off = _peek_stk_off(st, ins, ops[1]) if (len(ops) >= 2 and ops[1].type == X86_OP_MEM) else None
        out_stk_off = _peek_stk_off(st, ins, ops[0]) if (ops and ops[0].type == X86_OP_MEM) else None

        stmts = super()._translate_insn(ins)
        self._blk_const_rax = new_const_rax
        if m not in ("ret", "jmp", "call", "nop", "endbr64") and m not in JCC_MAP:
            self._update_unread_flags(ins)

        # Propagate GPR and stack slot value widths for partial-register ABI precision
        if m == "push":
            if ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                sc_p = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                self._cur_stk_w[st.sp_off] = self._cur_gpr_w.get(sc_p, 8)
            else:
                self._cur_stk_w[st.sp_off] = 8
        elif m == "pop":
            if ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE:
                dc_p = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
                self._cur_gpr_w[dc_p] = self._cur_stk_w.get(pre_sp, 8)
        elif m in ("cwde", "cdqe"):
            self._cur_gpr_w["rax"] = 8
        elif m in ("cdq", "cqo"):
            self._cur_gpr_w["rdx"] = 8
        elif m == "xchg" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
            rn0, rn1 = ins.reg_name(ops[0].reg), ins.reg_name(ops[1].reg)
            if rn0 in GPR_TABLE and rn1 in GPR_TABLE:
                c0, w0, mode0, _ = GPR_TABLE[rn0]
                c1, w1, mode1, _ = GPR_TABLE[rn1]
                if c0 != c1:
                    if w0 in (4, 8):
                        ow0 = self._cur_gpr_w.get(c0, 8)
                        ow1 = self._cur_gpr_w.get(c1, 8)
                        self._cur_gpr_w[c0] = ow1
                        self._cur_gpr_w[c1] = ow0
                    else:
                        self._cur_gpr_w[c0] = max(self._cur_gpr_w.get(c0, 0), 2 if (w0 == 2 or mode0 == "hi8") else 1)
                        self._cur_gpr_w[c1] = max(self._cur_gpr_w.get(c1, 0), 2 if (w1 == 2 or mode1 == "hi8") else 1)
        elif m not in ("nop", "endbr64", "ret", "jmp", "call") and m not in JCC_MAP:
            if ops and ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg) in GPR_TABLE and m not in ("cmp", "test", "bt"):
                dc, dw, dmode, _ = GPR_TABLE[ins.reg_name(ops[0].reg)]
                if m.startswith("set"):
                    self._cur_gpr_w[dc] = max(self._cur_gpr_w.get(dc, 0), 1)
                elif m in ("xor", "sub") and len(ops) == 2 and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg and dw in (4, 8):
                    self._cur_gpr_w[dc] = 8
                elif m in ("mov", "movabs") and len(ops) == 2:
                    if dw == 1:
                        self._cur_gpr_w[dc] = max(self._cur_gpr_w.get(dc, 0), 2 if dmode == "hi8" else 1)
                    elif dw == 2:
                        self._cur_gpr_w[dc] = max(self._cur_gpr_w.get(dc, 0), 2)
                    else:
                        if ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in GPR_TABLE:
                            sc_m = GPR_TABLE[ins.reg_name(ops[1].reg)][0]
                            self._cur_gpr_w[dc] = self._cur_gpr_w.get(sc_m, 8)
                        elif ops[1].type == X86_OP_MEM and in_stk_off is not None and in_stk_off in self._cur_stk_w:
                            self._cur_gpr_w[dc] = self._cur_stk_w[in_stk_off]
                        else:
                            self._cur_gpr_w[dc] = 8
                elif m.startswith("cmov") and len(ops) == 2 and dw in (4, 8):
                    if ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in GPR_TABLE:
                        sc_w = self._cur_gpr_w.get(GPR_TABLE[ins.reg_name(ops[1].reg)][0], 8)
                    elif in_stk_off is not None:
                        sc_w = self._cur_stk_w.get(in_stk_off, 8)
                    else:
                        sc_w = 8
                    self._cur_gpr_w[dc] = min(self._cur_gpr_w.get(dc, 8), sc_w)
                elif m == "and" and len(ops) == 2 and dw in (4, 8) and ops[1].type == X86_OP_IMM:
                    uimm = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF
                    if (uimm & ~0xFF) == 0:
                        self._cur_gpr_w[dc] = 8
                    elif (uimm & ~0xFFFF) == 0 and self._cur_gpr_w.get(dc, 8) >= 2:
                        self._cur_gpr_w[dc] = 8
                    elif self._cur_gpr_w.get(dc, 8) < 4:
                        pass
                    else:
                        self._cur_gpr_w[dc] = 8
                elif m in ("add", "sub", "adc", "sbb", "or", "xor", "and", "inc", "dec", "neg", "not") and dw in (4, 8):
                    if self._cur_gpr_w.get(dc, 8) < 4:
                        pass
                    else:
                        self._cur_gpr_w[dc] = 8
                else:
                    if dw == 1:
                        self._cur_gpr_w[dc] = max(self._cur_gpr_w.get(dc, 0), 2 if dmode == "hi8" else 1)
                    elif dw == 2:
                        self._cur_gpr_w[dc] = max(self._cur_gpr_w.get(dc, 0), 2)
                    else:
                        self._cur_gpr_w[dc] = 8
            if m in ("mov", "movabs") and len(ops) == 2 and out_stk_off is not None:
                ow_m = ops[0].size
                if ow_m in (4, 8) and ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in GPR_TABLE:
                    sc_o = GPR_TABLE[ins.reg_name(ops[1].reg)][0]
                    self._cur_stk_w[out_stk_off] = self._cur_gpr_w.get(sc_o, 8)
                elif ow_m in (1, 2):
                    self._cur_stk_w[out_stk_off] = max(self._cur_stk_w.get(out_stk_off, 0), ow_m)
                else:
                    self._cur_stk_w[out_stk_off] = 8
            if m == "mulx" and len(ops) >= 2 and ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in GPR_TABLE:
                self._cur_gpr_w[GPR_TABLE[ins.reg_name(ops[1].reg)][0]] = 8
            if m in ("mul", "imul", "div", "idiv") and len(ops) == 1 and ops[0].size in (4, 8):
                self._cur_gpr_w["rax"] = 8
                self._cur_gpr_w["rdx"] = 8

        return stmts

    def _update_unread_flags(self, ins: Any) -> None:
        m = ins.mnemonic
        ops = ins.operands
        is_self_zero_gpr = (
            m in ("xor", "sub")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ops[0].reg == ops[1].reg
        )
        is_self_zero_xmm = (
            m in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
            and (
                (len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg)
                or (len(ops) == 3 and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg)
            )
        )
        reads_rax = False
        reads_xmm0 = False
        for oi, op in enumerate(ops):
            if op.type == X86_OP_REG:
                rn = ins.reg_name(op.reg)
                if GPR_TABLE.get(rn, ("",))[0] == "rax" and not is_self_zero_gpr:
                    if oi > 0 or m in ("cmp", "test", "bt", "push") or (
                        m not in _WRITE_ONLY_RAX_OPS
                        and not m.startswith("set")
                        and m not in ("mov", "movabs", "movzx", "movsx", "movsxd", "lea", "pop", "lzcnt")
                    ):
                        reads_rax = True
                if rn in ("xmm0", "ymm0") and not is_self_zero_xmm:
                    if oi > 0 or m in (
                        "ucomiss", "vucomiss", "comiss", "vcomiss",
                        "ucomisd", "vucomisd", "comisd", "vcomisd",
                        "ptest", "vptest", "vtestps", "vtestpd",
                    ):
                        reads_xmm0 = True
            elif op.type == X86_OP_MEM:
                if op.mem.base != 0 and GPR_TABLE.get(ins.reg_name(op.mem.base), ("",))[0] == "rax":
                    reads_rax = True
                if op.mem.index != 0 and GPR_TABLE.get(ins.reg_name(op.mem.index), ("",))[0] == "rax":
                    reads_rax = True
        if reads_rax or m in ("cbw", "cwde", "cdqe", "cwd", "cdq", "cqo", "mul", "imul", "div", "idiv"):
            self._cur_rax_unread = False
        if reads_xmm0:
            self._cur_xmm0_unread = False

        if m in ("cbw", "cwde", "cdqe") or (m in ("mul", "imul", "div", "idiv") and len(ops) == 1):
            self._cur_rax_unread = True
        elif ops and ops[0].type == X86_OP_REG:
            rn0 = ins.reg_name(ops[0].reg)
            if GPR_TABLE.get(rn0, ("",))[0] == "rax" and m not in ("cmp", "test", "bt", "push"):
                self._cur_rax_unread = True
            elif rn0 in ("xmm0", "ymm0") and m not in (
                "ucomiss", "vucomiss", "comiss", "vcomiss",
                "ucomisd", "vucomisd", "comisd", "vcomisd",
                "ptest", "vptest", "vtestps", "vtestpd",
            ):
                self._cur_xmm0_unread = True

    def translate_fixed_point(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        edge_gpr_w: dict[tuple[int, int], dict[str, int]] = {
            (-1, self.rva): {"rcx": 8, "rdx": 8, "r8": 8, "r9": 8, "rsp": 8}
        }
        edge_stk_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_rl: dict[tuple[int, int], tuple[bool, bool]] = {(-1, self.rva): (False, False)}
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}
        final_merged_in_w: dict[int, tuple[dict[str, int], dict[int, int], bool, bool]] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(16):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            cur_merged_in_w: dict[int, tuple[dict[str, int], dict[int, int], bool, bool]] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                in_gw_list: list[dict[str, int]] = []
                in_sw_list: list[dict[int, int]] = []
                in_rl_list: list[tuple[bool, bool]] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                    in_gw_list.append(edge_gpr_w[(-1, self.rva)])
                    in_sw_list.append(edge_stk_w[(-1, self.rva)])
                    in_rl_list.append(edge_rl[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                        in_gw_list.append(edge_gpr_w[(p, bb.start_rva)])
                        in_sw_list.append(edge_stk_w[(p, bb.start_rva)])
                        in_rl_list.append(edge_rl[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("cfg_sp_drift") from exc
                    raise
                merged_gw = _merge_w_dicts(in_gw_list)
                merged_sw = _merge_w_dicts(in_sw_list)
                merged_rax_unr = any(r for r, _ in in_rl_list)
                merged_xmm_unr = all(x for _, x in in_rl_list)
                sig = _state_sig(merged) + (
                    tuple(sorted(merged_gw.items())),
                    tuple(sorted(merged_sw.items())),
                    merged_rax_unr,
                    merged_xmm_unr,
                )
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                cur_merged_in_w[bb.start_rva] = (dict(merged_gw), dict(merged_sw), merged_rax_unr, merged_xmm_unr)
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                self._cur_gpr_w = dict(merged_gw)
                self._cur_stk_w = dict(merged_sw)
                self._cur_rax_unread = merged_rax_unr
                self._cur_xmm0_unread = merged_xmm_unr
                self._blk_const_rax = None
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    new_rl = (self._cur_rax_unread, self._cur_xmm0_unread)
                    new_w_sig = (
                        tuple(sorted(self._cur_gpr_w.items())),
                        tuple(sorted(self._cur_stk_w.items())),
                        new_rl,
                    )
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        old_w_sig = (
                            tuple(sorted(edge_gpr_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_w.get((bb.start_rva, srva), {}).items())),
                            edge_rl.get((bb.start_rva, srva), (False, False)),
                        )
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es) or old_w_sig != new_w_sig:
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                        edge_gpr_w[(bb.start_rva, srva)] = dict(self._cur_gpr_w)
                        edge_stk_w[(bb.start_rva, srva)] = dict(self._cur_stk_w)
                        edge_rl[(bb.start_rva, srva)] = new_rl
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            final_merged_in_w = cur_merged_in_w
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        sorted_blocks = sorted(self.blocks, key=lambda b: b.start_rva)
        for bi, bb in enumerate(sorted_blocks):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            gw_bb, sw_bb, rax_unr_bb, xmm_unr_bb = final_merged_in_w[bb.start_rva]
            self._cur_gpr_w = dict(gw_bb)
            self._cur_stk_w = dict(sw_bb)
            self._cur_rax_unread = rax_unr_bb
            self._cur_xmm0_unread = xmm_unr_bb
            self._blk_const_rax = None
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            next_start = sorted_blocks[bi + 1].start_rva if bi + 1 < len(sorted_blocks) else None
            ft: int | None = None
            if (not bb.ends_ret) and (bb.tail_target_rva is None) and (bb.start_rva not in self.trap_exit_rvas):
                last_m = bb.insns[-1].mnemonic if bb.insns else ""
                if last_m in JCC_MAP and len(bb.succs) == 2:
                    ft = bb.succs[1]
                elif last_m != "jmp" and bb.succs:
                    ft = bb.succs[0]
            if ft is not None and ft != next_start:
                stmts.append(f"goto bb_{ft:08x};")
                self.referenced_labels.add(ft)
            self._block_stmts.append((bb.start_rva, stmts))
            if (not bb.succs) and (bb.start_rva not in self.trap_exit_rvas) and self._cur_st.sp_off != 0:
                raise LiftError("unbalanced_sp_at_exit")

        for k, (mn, mx) in pass1_deref.items():
            if k in self.deref_args:
                cmn, cmx = self.deref_args[k]
                self.deref_args[k] = (min(cmn, mn), max(cmx, mx))
            else:
                self.deref_args[k] = (mn, mx)
        for tup in pass1_cmp_arg:
            if tup not in self.cmp_arg_imms and len(self.cmp_arg_imms) < 8:
                self.cmp_arg_imms.append(tup)
        for tup_m in pass1_cmp_mem:
            if tup_m not in self.cmp_mem_imms and len(self.cmp_mem_imms) < 12:
                self.cmp_mem_imms.append(tup_m)
        for v in pass1_cmp_other:
            if v not in self.cmp_other_imms and len(self.cmp_other_imms) < 8:
                self.cmp_other_imms.append(v)

        if set(self.entry_gpr_slots) & set(self.entry_xmm_slots):
            raise LiftError("mixed_slot_int_and_xmm")
        if any(xi >= 4 for xi in self.entry_xmm_slots):
            raise LiftError("xmm_slot_ge4")

        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    resolved_entry_xmm[xi] = "f128"

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        if "xmm0" in self._ret_kinds_seen:
            ret_kind = "xmm0_bits"
        elif self._ret_kinds_seen == {"none"}:
            ret_kind = "void"
        elif self._ret_widths_seen:
            min_rw = min(self._ret_widths_seen)
            ret_kind = "u8" if min_rw == 1 else ("u16" if min_rw == 2 else "u64")
        else:
            ret_kind = "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)
        if frame_bytes > 32768:
            raise LiftError("frame_too_large")

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if self._escaped_calls:
            if frame_bytes > 16384:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel
            min_e_off = min(e for _cr, _ai, e in self._escaped_calls)
            max_e_off = max(e for _cr, _ai, e in self._escaped_calls)
            if max_e_off > snap_frame_hi - 4 or min_e_off < -16384:
                raise LiftError("escaped_stack_overlaps_spill")
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(1024, max(8, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                wlen = min(64, snap_frame_hi - e_off)
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        all_used_vec = set(self.used_xmms) | set(self.used_ymms)

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(all_used_vec),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        return df, self.loop_scc_groups


# --- from phase5_icall_v2_lifter.py:_IcallV2Translator ---
class _IcallV2Translator(_V5Translator):
    """Unified CFG v5 + indirect call / virtual dispatch / IAT / indirect tail translator."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[int, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
        *,
        forced_xmm_callees: set[int] | None = None,
    ):
        self._block_starts: set[int] = {bb.start_rva for bb in blocks}
        self._icall_sites: list[dict[str, Any]] = []
        self._icall_globals: set[int] = set()
        self._icall_global_slots: dict[int, int] = {}
        self._icall_fnptr_args: set[int] = set()
        self._icall_has_reg_call: bool = False
        self._escaped_icalls: list[tuple[int, int, int]] = []
        self._reg_xmm_cur_kind: dict[int, str] = {}
        self._reg_mem_origin: dict[str, str] = {}
        super().__init__(
            pe, rva, sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas,
            forced_xmm_callees=forced_xmm_callees,
        )

    def _reset_codegen_state(self) -> None:
        super()._reset_codegen_state()
        self._icall_sites = []
        self._icall_globals = set()
        self._icall_global_slots = {}
        self._icall_fnptr_args = set()
        self._icall_has_reg_call = False
        self._escaped_icalls = []
        self._reg_xmm_cur_kind = {}
        self._reg_mem_origin = {}

    def _alloc_icall_global_slot(self, ptr_rva: int) -> int:
        self._icall_globals.add(ptr_rva)
        sl = self._icall_global_slots.get(ptr_rva)
        if sl is None:
            sl = ICALL_FNPTR_SLOT_BASE + (len(self._icall_global_slots) % 8)
            self._icall_global_slots[ptr_rva] = sl
        return sl

    def _infer_post_icall_ret_xmm(self, ins: Any, *, is_tail: bool) -> bool:
        if is_tail:
            return False
        bb_by_rva = {b.start_rva: b for b in self.blocks}
        cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
        pos_i = [x.address for x in cur_bb.insns].index(ins.address)
        bfs_q: deque[tuple[int, int, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False)])
        visited_succs: set[tuple[int, bool]] = set()
        steps = 0
        while bfs_q and steps < 28:
            b_start, start_idx, rax_ov = bfs_q.popleft()
            bb_cur = bb_by_rva.get(b_start)
            if bb_cur is None:
                continue
            stop_branch = False
            for nxt in bb_cur.insns[start_idx:]:
                steps += 1
                if steps > 28:
                    stop_branch = True
                    break
                nm = nxt.mnemonic
                nops = nxt.operands
                if nm in ("call", "ret", "jmp"):
                    stop_branch = True
                    break
                xmm0_in_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                if xmm0_in_ops:
                    is_z = (
                        nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                        and (
                            (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                            or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                        )
                    )
                    is_wo0 = (
                        is_z
                        or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                        or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                    )
                    ignore_false_op1 = (
                        nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                        and len(nops) >= 3
                        and nops[0].type == X86_OP_REG
                        and nops[1].type == X86_OP_REG
                        and nops[0].reg == nops[1].reg
                        and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                    )
                    eff_xmm0_ops = [oi for oi in xmm0_in_ops if not (ignore_false_op1 and oi == 1)]
                    reads_xmm0 = any(oi > 0 for oi in eff_xmm0_ops) or (0 in eff_xmm0_ops and not is_wo0)
                    if reads_xmm0:
                        return True
                    if 0 in xmm0_in_ops and nm not in (
                        "ucomiss", "vucomiss", "comiss", "vcomiss",
                        "ucomisd", "vucomisd", "comisd", "vcomisd",
                        "ptest", "vptest", "vtestps", "vtestpd",
                    ):
                        stop_branch = True
                        break
                mentions_rax_reg = [
                    oi for oi, o in enumerate(nops)
                    if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"
                ]
                mentions_rax_mem = any(
                    o.type == X86_OP_MEM and (
                        GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax"
                        or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax"
                    )
                    for o in nops
                )
                if mentions_rax_reg or mentions_rax_mem:
                    is_zero_gpr = (
                        nm in ("xor", "sub")
                        and len(nops) == 2
                        and nops[0].type == X86_OP_REG
                        and nops[1].type == X86_OP_REG
                        and nops[0].reg == nops[1].reg
                    )
                    reads_rax = (
                        mentions_rax_mem
                        or (any(oi > 0 for oi in mentions_rax_reg) and not is_zero_gpr)
                        or (
                            0 in mentions_rax_reg
                            and nm not in _WRITE_ONLY_RAX_OPS
                            and not nm.startswith("set")
                            and not is_zero_gpr
                        )
                    )
                    if reads_rax and not rax_ov:
                        return False
                    if 0 in mentions_rax_reg:
                        rax_ov = True
            if not stop_branch:
                for sr in bb_cur.succs:
                    if sr in bb_by_rva and (sr, rax_ov) not in visited_succs:
                        visited_succs.add((sr, rax_ov))
                        bfs_q.append((sr, 0, rax_ov))
        return False

    def _emit_icall_or_tail(self, ins: Any, *, is_tail: bool) -> list[str]:
        st = self._cur_st
        assert st is not None
        op0 = ins.operands[0]
        site_idx = len(self._icall_sites)

        if op0.type == X86_OP_REG:
            rn = ins.reg_name(op0.reg)
            expr, w, canon, ai = self._gpr_read_expr(ins, rn)
            if w != 8:
                raise LiftError("icall_non64_reg")
            if canon in st.tainted_regs:
                raise LiftError("icall_stack_tainted_tgt")
            tgt_expr = expr
            self._icall_has_reg_call = True
            if ai is not None and ai not in self.deref_args:
                self._icall_fnptr_args.add(ai)
            hint: dict[str, Any] = {"kind": "reg", "canon": canon, "origin": self._reg_mem_origin.get(canon)}
            if ai is not None:
                hint["entry_arg"] = ai
        elif op0.type == X86_OP_MEM:
            if op0.mem.base == X86_REG_RIP and op0.mem.index == 0:
                ptr_rva = (ins.address - get_image_base()) + ins.size + op0.mem.disp
                iat_map = _get_pe_iat_map(self.pe)
                if not _is_writable_rva(self.pe, ptr_rva) and ptr_rva not in iat_map:
                    raise LiftError("icall_rdata_mem")
                sl_g = self._alloc_icall_global_slot(ptr_rva)
                hint = {"kind": "rip_mem", "global_rva": ptr_rva, "slot": sl_g}
            else:
                hint = {
                    "kind": "mem",
                    "disp": int(op0.mem.disp),
                    "has_index": op0.mem.index != 0,
                    "slot": _vtable_slot_for_disp(int(op0.mem.disp)) if op0.mem.index == 0 else ICALL_FNPTR_SLOT_BASE,
                }
            addr, _is_s, _soff = self._eval_mem(ins, op0, 8, is_write=False)
            tgt_expr = f"x64match::phase5_dag::read_mem<uint64_t>({addr})"
        else:
            raise LiftError("icall_bad_op")

        arg_gpr_names = ["rcx", "rdx", "r8", "r9"]
        active_slots: dict[int, tuple[str, str]] = {}
        wcode_by_slot: dict[int, int] = {}
        xmm_mask = 0
        escaped_offsets_here: list[int] = []

        for si, gn in enumerate(arg_gpr_names):
            gpr_live = (gn in st.defined_gprs) or (si in self.entry_gpr_slots and gn not in st.clobbered_gprs)
            if gpr_live:
                if gn in st.tainted_regs:
                    e_off = st.stk_alias.get(gn)
                    if e_off is None:
                        raise LiftError("stack_addr_escapes_to_mem")
                    if e_off > self.min_spill_entry_rel - 4 or e_off < -16384:
                        raise LiftError("stack_escape_bad_off")
                    self._escaped_icalls.append((site_idx, si, e_off))
                    escaped_offsets_here.append(e_off)
                if gn in st.defined_gprs:
                    gw = self._cur_gpr_w.get(gn, 8)
                    wcode_by_slot[si] = 1 if gw == 1 else (2 if gw == 2 else 4)
                else:
                    wcode_by_slot[si] = 4
                self._mark_gpr_read(ins, gn, si)
                active_slots[si] = ("u64", f"r_{gn}")
            elif si in st.defined_xmms and si not in st.clobbered_xmms:
                xk = self._reg_xmm_cur_kind.get(si, "v128")
                if xk in ("f32", "f64"):
                    self._mark_xmm_read(ins, si, read_kind=xk)
                    xv = self._xmm_var(si)
                    if xk == "f32":
                        xmm_mask |= (1 << (si * 2))
                        active_slots[si] = ("f32", f"_mm_cvtss_f32(x64match::phase5_dag::as_ps({xv}))")
                    else:
                        xmm_mask |= (2 << (si * 2))
                        active_slots[si] = ("f64", f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({xv}))")

        for si in range(4, 8):
            soff = st.sp_off + (0x28 if is_tail else 0x20) + (si - 4) * 8
            if (
                (not is_tail)
                and soff < 0
                and soff <= self.min_spill_entry_rel - 8
                and all((soff + k) in st.defined_stk for k in range(8))
                and self.min_stk_off is not None
                and self.max_stk_end is not None
            ):
                if any((soff + k) in st.tainted_stk for k in range(8)):
                    e_off = st.stk_slot_alias.get(soff)
                    if e_off is None:
                        raise LiftError("stack_addr_escapes_to_mem")
                    if e_off > self.min_spill_entry_rel - 4 or e_off < -16384:
                        raise LiftError("stack_escape_bad_off")
                    self._escaped_icalls.append((site_idx, si, e_off))
                    escaped_offsets_here.append(e_off)
                self._note_stk_access(soff, 8)
                addr_sa = f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))"
                wcode_by_slot[si] = 4
                active_slots[si] = ("u64", f"x64match::phase5_dag::read_mem<uint64_t>({addr_sa})")

        max_idx = max(active_slots.keys(), default=-1)
        pk_list: list[str] = []
        call_args: list[str] = []
        for si in range(max_idx + 1):
            if si in active_slots:
                pk, expr_a = active_slots[si]
                pk_list.append(pk)
                call_args.append(expr_a)
            else:
                pk_list.append("u64")
                call_args.append("0ULL")

        int_wmask = sum(wc << (si * 3) for si, wc in wcode_by_slot.items())
        site_ni = 0xCB000000 | int_wmask
        site_nx = 0xCAFE0000 | xmm_mask
        ret_is_xmm = self._infer_post_icall_ret_xmm(ins, is_tail=is_tail)

        c_ret_t = "__m128" if ret_is_xmm else "uint64_t"
        c_pstr = ", ".join(_CTYPE_MAP.get(k, "uint64_t") for k in pk_list) if pk_list else "void"

        self._icall_sites.append({
            "site_idx": site_idx,
            "is_tail": is_tail,
            "ni": int(site_ni),
            "nx": int(site_nx),
            "ret_is_xmm": bool(ret_is_xmm),
            "hint": hint,
            "escaped_slots": [ai for s_i, ai, _ in self._escaped_icalls if s_i == site_idx],
        })

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
            self._blk_const_rax = None
            self._cur_rax_unread = False
            self._cur_xmm0_unread = False
            return [
                f"{{ const uint64_t ic_tgt_{site_idx} = {tgt_expr}; "
                f"using ic_fn_{site_idx} = {c_ret_t}(*)({c_pstr}); "
                f"return reinterpret_cast<ic_fn_{site_idx}>(static_cast<uintptr_t>(ic_tgt_{site_idx}))({', '.join(call_args)}); }}"
            ]

        for cg in CALLER_SAVED_GPRS:
            st.stk_alias.pop(cg, None)
            st.arg_alias.pop(cg, None)
            st.tainted_regs.discard(cg)
            st.clobbered_gprs.add(cg)
            st.defined_gprs.discard(cg)
            self._cur_gpr_w[cg] = 0
            self._reg_mem_origin.pop(cg, None)
        for xi in range(6):
            st.defined_xmms.discard(xi)
            st.xmm_arg_alias.pop(xi, None)
            st.clobbered_xmms.add(xi)
            self._reg_xmm_cur_kind.pop(xi, None)
        st.flags_def = False
        self._blk_const_rax = None

        for e_off in escaped_offsets_here:
            hi_lim = min(self.min_spill_entry_rel, e_off + 64)
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)
                self._write_stk_defined(e_off, hi_lim - e_off, False)

        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        fn_call = f"reinterpret_cast<ic_fn_{site_idx}>(static_cast<uintptr_t>(ic_tgt_{site_idx}))({', '.join(call_args)})"
        if ret_is_xmm:
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            self._reg_xmm_cur_kind[0] = "f32"
            self._cur_xmm0_unread = True
            self._cur_rax_unread = False
            return [
                f"{{ const uint64_t ic_tgt_{site_idx} = {tgt_expr}; "
                f"using ic_fn_{site_idx} = __m128(*)({c_pstr}); "
                f"const __m128 {cname} = {fn_call}; {w_ret} }}"
            ]
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_rax_unread = True
        self._cur_xmm0_unread = False
        self._reg_mem_origin["rax"] = "icall_ret"
        return [
            f"{{ const uint64_t ic_tgt_{site_idx} = {tgt_expr}; "
            f"using ic_fn_{site_idx} = uint64_t(*)({c_pstr}); "
            f"const uint64_t {cname} = {fn_call}; r_rax = {cname}; }}"
        ]

    def _translate_insn(self, ins: Any) -> list[str]:
        ir = ins.address - get_image_base()
        if ir in self._block_starts:
            self._reg_xmm_cur_kind = {}
            self._reg_mem_origin = {}
        m = ins.mnemonic
        ops = ins.operands
        if m == "call":
            if ops and ops[0].type != X86_OP_IMM:
                return self._emit_icall_or_tail(ins, is_tail=False)
            tgt = self.pe.rip_target(ins)
            stmts = super()._translate_insn(ins)
            self._reg_xmm_cur_kind = {}
            self._reg_mem_origin = {"rax": f"call_ret:0x{tgt:08x}"}
            return stmts
        if m == "jmp" and ops and ops[0].type != X86_OP_IMM:
            return self._emit_icall_or_tail(ins, is_tail=True)

        if ops and ops[0].type == X86_OP_REG:
            rn0 = ins.reg_name(ops[0].reg)
            if rn0 in XMM_TABLE or rn0 in YMM_TABLE:
                di = YMM_TABLE[rn0] if rn0 in YMM_TABLE else XMM_TABLE[rn0]
                if m in SCALAR_F32_MNEMS:
                    self._reg_xmm_cur_kind[di] = "f32"
                elif m in SCALAR_F64_MNEMS:
                    self._reg_xmm_cur_kind[di] = "f64"
                else:
                    self._reg_xmm_cur_kind[di] = "v128"
            elif rn0 in GPR_TABLE:
                dc = GPR_TABLE[rn0][0]
                if m == "mov" and ops[0].size == 8 and len(ops) >= 2 and ops[1].type == X86_OP_MEM:
                    if ops[1].mem.base == X86_REG_RIP and ops[1].mem.index == 0:
                        pr = ir + ins.size + ops[1].mem.disp
                        self._reg_mem_origin[dc] = f"rip:0x{pr:08x}"
                    elif ops[1].mem.base != 0 and ops[1].mem.index == 0:
                        bn = ins.reg_name(ops[1].mem.base)
                        bc = GPR_TABLE.get(bn, ("",))[0]
                        self._reg_mem_origin[dc] = f"mem:{bc}+0x{ops[1].mem.disp:x}"
                    else:
                        self._reg_mem_origin.pop(dc, None)
                else:
                    self._reg_mem_origin.pop(dc, None)

        return super()._translate_insn(ins)

    def translate_icall_v2_func(self) -> tuple[DagLiftedFunc, list[list[int]], dict[str, Any]]:
        df, lgs = self.translate_fixed_point()
        iat_map = _get_pe_iat_map(self.pe)
        for site in self._icall_sites:
            h = site["hint"]
            if h["kind"] == "reg":
                origin = h.get("origin")
                if isinstance(origin, str) and origin.startswith("rip:"):
                    gr = int(origin.split(":", 1)[1], 16)
                    if _is_writable_rva(self.pe, gr) or gr in iat_map:
                        sl_g = self._alloc_icall_global_slot(gr)
                        h["slot"] = sl_g
                elif isinstance(origin, str):
                    m_mem = re.match(r"^mem:[a-z0-9]+\+0x([0-9a-f]+)$", origin)
                    if m_mem:
                        disp = int(m_mem.group(1), 16)
                        if 0 <= disp < 4096 and (disp & 7) == 0:
                            h["slot"] = _vtable_slot_for_disp(disp)
                            h["extra_slots"] = [ICALL_FNPTR_SLOT_BASE]
                if "slot" not in h:
                    if "entry_arg" in h:
                        h["slot"] = ICALL_FNPTR_SLOT_BASE + (int(h["entry_arg"]) % 8)
                    else:
                        h["slot"] = ICALL_FNPTR_SLOT_BASE
            elif "slot" not in h:
                h["slot"] = ICALL_FNPTR_SLOT_BASE

        icall_out_masks: dict[int, tuple[int, int]] = {}
        slot_escaped_args: dict[int, set[int]] = {}
        extra_reloc = df.stack_reloc
        if self._escaped_icalls:
            if df.frame_bytes > 16384:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel
            min_e_off = min(e for _si, _ai, e in self._escaped_icalls)
            max_e_off = max(e for _si, _ai, e in self._escaped_icalls)
            if max_e_off > snap_frame_hi - 4 or min_e_off < -16384:
                raise LiftError("escaped_stack_overlaps_spill")
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(1024, max(8, snap_frame_hi - min_e_off))
            if extra_reloc is None:
                extra_reloc = (orig_local_hi_delta, max_snap_bytes)
            else:
                extra_reloc = (min(extra_reloc[0], orig_local_hi_delta), max(extra_reloc[1], max_snap_bytes))
            for site_i, ai, e_off in self._escaped_icalls:
                h_site = self._icall_sites[site_i]["hint"]
                slots_here = [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]
                wlen = min(64, snap_frame_hi - e_off)
                for slot in slots_here:
                    slot_escaped_args.setdefault(slot, set()).add(ai)
                    prev_m, prev_l = icall_out_masks.get(slot, (0, wlen))
                    icall_out_masks[slot] = (prev_m | (1 << ai), min(prev_l, wlen))

        if extra_reloc is not None:
            df = DagLiftedFunc(
                rva=df.rva,
                size=df.size,
                symbol=df.symbol,
                ret_kind=df.ret_kind,
                param_kinds=df.param_kinds,
                used_gprs=df.used_gprs,
                used_xmms=df.used_xmms,
                uses_flags=df.uses_flags,
                frame_lo=df.frame_lo,
                frame_bytes=df.frame_bytes,
                deref_args=df.deref_args,
                read_globals=df.read_globals,
                ext_callees=df.ext_callees,
                referenced_labels=df.referenced_labels,
                entry_stack_arg_offs=df.entry_stack_arg_offs,
                block_stmts=df.block_stmts,
                branch_count=df.branch_count,
                cmp_arg_imms=df.cmp_arg_imms,
                cmp_mem_imms=df.cmp_mem_imms,
                cmp_other_imms=df.cmp_other_imms,
                used_ymms=df.used_ymms,
                stack_reloc=extra_reloc,
                post_call_out_masks=df.post_call_out_masks,
                ext_arg_masks=df.ext_arg_masks,
                v2=df.v2,
            )

        slot_arities: dict[int, tuple[int, int]] = {}
        for site in self._icall_sites:
            h_site = site["hint"]
            ni, nx = int(site["ni"]), int(site["nx"])
            for sl in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                esc_args = slot_escaped_args.get(sl, ())
                for a in esc_args:
                    if ((ni >> (a * 3)) & 7) in (1, 2):
                        raise LiftError("icall_slot_mixed_stk_partial")
                if sl not in slot_arities:
                    slot_arities[sl] = (ni, nx)
                else:
                    p_ni, p_nx = slot_arities[sl]
                    m_raw = 0
                    for a in range(8):
                        wa = (p_ni >> (a * 3)) & 7
                        wb = (ni >> (a * 3)) & 7
                        if wa and wb:
                            if a in esc_args and (wa in (1, 2) or wb in (1, 2)):
                                raise LiftError("icall_slot_mixed_stk_partial")
                            m_raw |= min(wa, wb) << (a * 3)
                    x_raw = 0
                    for x in range(4):
                        xa = (p_nx >> (x * 2)) & 3
                        xb = (nx >> (x * 2)) & 3
                        if xa and xb:
                            x_raw |= min(xa, xb) << (x * 2)
                    slot_arities[sl] = (0xCB000000 | m_raw, 0xCAFE0000 | x_raw)

        icall_meta = {
            "slot_arities": {str(sl): [int(v[0]), int(v[1])] for sl, v in sorted(slot_arities.items())},
            "icall_out_masks": {str(sl): [int(m), int(w)] for sl, (m, w) in sorted(icall_out_masks.items())},
            "icall_globals": sorted(self._icall_globals),
            "icall_global_slots": [[int(gr), int(sl)] for gr, sl in sorted(self._icall_global_slots.items())],
            "icall_fnptr_args": sorted(self._icall_fnptr_args),
            "has_reg_call": bool(self._icall_has_reg_call),
            "site_count": len(self._icall_sites),
        }
        return df, lgs, icall_meta


# --- from phase5_cfg_v8_lifter.py:_V8Translator ---
class _V8Translator(_IcallV2Translator):
    """V8 CFG + indirect/IAT/self-recursion translator with SMT-safe stack & ABI fixes."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[Any, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
        *,
        forced_xmm_callees: set[int] | None = None,
        known_self_sig: tuple[list[str], bool] | None = None,
        known_entry_xmm: set[int] | None = None,
    ):
        self._ever_stk_written: set[int] = set()
        self._min_sp_off: int = 0
        self._has_indexed_stk: bool = False
        self._used_uninit_stk_relax: bool = False
        self._known_self_sig: tuple[list[str], bool] | None = known_self_sig
        self._known_entry_xmm: set[int] = set(known_entry_xmm or ())
        self._soft_icall_gpr_slots: set[int] = set()
        self._hard_entry_gpr_slots: set[int] = set()
        self._cur_xmm_unread: set[int] = set()
        self._has_uninit_rax_ret: bool = False
        self._has_non_tail_self_call: bool = False
        self._self_calls: list[tuple[tuple[str, ...], bool, bool]] = []
        self._icall_meta: dict[str, Any] = {"site_count": 0}
        self._cur_stk_lo: dict[str, int] = {}
        super().__init__(
            pe, rva, sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas,
            forced_xmm_callees=forced_xmm_callees,
        )

    def _reset_codegen_state(self) -> None:
        super()._reset_codegen_state()
        self._used_uninit_stk_relax = False
        self._soft_icall_gpr_slots = set()
        self._hard_entry_gpr_slots = set()
        self._cur_xmm_unread = set()
        self._has_uninit_rax_ret = False
        self._has_non_tail_self_call = False
        self._self_calls = []
        self._icall_meta = {"site_count": 0}
        self._cur_stk_lo = {}

    def _mark_gpr_read(self, ins: Any, canon: str, arg_idx: int | None, *, allow_uninit_save: bool = False) -> None:
        st = self._cur_st
        assert st is not None
        pre_defined = canon in st.defined_gprs
        super()._mark_gpr_read(ins, canon, arg_idx, allow_uninit_save=allow_uninit_save)
        if arg_idx is not None and not pre_defined and canon != "rsp":
            self._hard_entry_gpr_slots.add(arg_idx)

    def _is_stk_defined(self, off: int, width: int) -> bool:
        st = self._cur_st
        assert st is not None
        return all((off + k) in st.defined_stk for k in range(width))

    def _note_stk_access(self, off: int, width: int) -> None:
        if off < -65536 or off + width > 0x100:
            raise LiftError("stk_out_of_range")
        self.min_stk_off = off if self.min_stk_off is None else min(self.min_stk_off, off)
        end = off + width
        self.max_stk_end = end if self.max_stk_end is None else max(self.max_stk_end, end)

    def _eval_mem(
        self,
        ins: Any,
        op: Any,
        access_w: int,
        *,
        is_write: bool = False,
        is_lea: bool = False,
    ) -> tuple[str, bool, int | None]:
        st = self._cur_st
        assert st is not None
        mem = op.mem
        if mem.segment == 0 and mem.base != 0 and mem.base != X86_REG_RIP:
            bname = ins.reg_name(mem.base)
            bcanon = GPR_TABLE.get(bname, ("",))[0]
            if bcanon in st.stk_alias:
                if mem.index != 0:
                    iname = ins.reg_name(mem.index)
                    icanon = GPR_TABLE.get(iname, ("",))[0]
                    if icanon in st.stk_alias:
                        raise LiftError("indirect_stack_mem_idx")
                    off0 = st.stk_alias[bcanon] + int(mem.disp)
                    if -65536 <= off0 < 0:
                        idx_e, _, _, _ = self._gpr_read_expr(ins, iname)
                        self._has_indexed_stk = True
                        self._used_uninit_stk_relax = True
                        self.used_gprs.add("rsp")
                        return (
                            f"(stk_base + static_cast<uint64_t>((static_cast<int64_t>({off0}LL) - FRAME_LO) "
                            f"+ static_cast<int64_t>(static_cast<uint64_t>({idx_e})) * {mem.scale}LL))",
                            True,
                            None,
                        )
                    raise LiftError("indirect_stack_mem_base")
                soff = st.stk_alias[bcanon] + int(mem.disp)
                if soff >= 0x28:
                    if not is_write:
                        w_chk = 1 if is_lea else access_w
                        rem = (soff - 0x28) % 8
                        idx = 4 + (soff - 0x28) // 8
                        if idx >= 16 or rem + w_chk > 8:
                            raise LiftError("stack_arg_deep")
                        arg_base = 0x28 + (idx - 4) * 8
                        self.entry_stk_slots.add(arg_base)
                        self._note_stk_access(arg_base, 8)
                        self._write_stk_defined(arg_base, 8, False)
                        self.used_gprs.add("rsp")
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    return super()._eval_mem(ins, op, access_w, is_write=is_write, is_lea=is_lea)
                if 0 <= soff < 8:
                    raise LiftError("read_ret_addr")
                if -65536 <= soff < 0x28:
                    self.used_gprs.add("rsp")
                    if is_write:
                        self._ever_stk_written.update(range(soff, soff + access_w))
                        self._note_stk_access(soff, access_w)
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    if is_lea:
                        self._note_stk_access(soff, max(1, access_w))
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    if self._is_stk_defined(soff, access_w):
                        self._note_stk_access(soff, access_w)
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    if (soff + access_w <= 0) or any((soff + k) in self._ever_stk_written for k in range(access_w)):
                        self._note_stk_access(soff, access_w)
                        self._used_uninit_stk_relax = True
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    raise LiftError("read_uninit_stack_slot")
            elif bcanon in st.tainted_regs:
                if mem.index != 0:
                    iname = ins.reg_name(mem.index)
                    icanon = GPR_TABLE.get(iname, ("",))[0]
                    if icanon in st.tainted_regs or icanon in st.stk_alias:
                        raise LiftError("indirect_stack_mem_idx")
                    b_e, _, _, _ = self._gpr_read_expr(ins, bname)
                    idx_e, _, _, _ = self._gpr_read_expr(ins, iname)
                    addr_e = f"(static_cast<uint64_t>({b_e}) + static_cast<uint64_t>(static_cast<int64_t>(static_cast<uint64_t>({idx_e})) * {mem.scale}LL + {int(mem.disp)}LL))"
                else:
                    b_e, _, _, _ = self._gpr_read_expr(ins, bname)
                    addr_e = f"(static_cast<uint64_t>({b_e}) + static_cast<uint64_t>({int(mem.disp)}LL))" if mem.disp else f"static_cast<uint64_t>({b_e})"
                self._has_indexed_stk = True
                self._used_uninit_stk_relax = True
                self.used_gprs.add("rsp")
                return addr_e, True, None
        return super()._eval_mem(ins, op, access_w, is_write=is_write, is_lea=is_lea)

    def _collect_call_stk_arg(self, idx: int, stk_off: int, is_icall: bool, site_i: int, st: _BlockFlowState) -> tuple[str, int | None]:
        """Read outgoing Win64 stack argument slot `idx >= 4` from `stk_off`, supporting escaped locals."""
        if not self._is_stk_defined(stk_off, 8) and (stk_off + 8 > 0 or not any((stk_off + k) in self._ever_stk_written for k in range(8))):
            raise LiftError("read_uninit_stack_arg_to_call")
        self._note_stk_access(stk_off, 8)
        e_off: int | None = None
        if stk_off in st.stk_slot_alias:
            e_off = st.stk_slot_alias[stk_off]
            if is_icall:
                self._escaped_icalls.append((site_i, idx, e_off))
            elif (self._cur_call_rva, idx, e_off) not in self._escaped_calls:
                self._escaped_calls.append((self._cur_call_rva, idx, e_off))
        elif any((stk_off + k) in st.tainted_stk for k in range(8)):
            raise LiftError("stack_addr_escapes_to_mem")
        expr = f"x64match::phase5_dag::read_mem<uint64_t>((stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO)))"
        return expr, e_off

    def _finish_call_clobbers(self, st: _BlockFlowState, escaped_offsets: list[int]) -> None:
        for cg in CALLER_SAVED_GPRS:
            st.stk_alias.pop(cg, None)
            st.arg_alias.pop(cg, None)
            st.tainted_regs.discard(cg)
            st.clobbered_gprs.add(cg)
            st.defined_gprs.discard(cg)
            self._cur_gpr_w.pop(cg, None)
            self._cur_stk_lo.pop(cg, None)
        for xi in range(6):
            st.defined_xmms.discard(xi)
            st.xmm_arg_alias.pop(xi, None)
            st.clobbered_xmms.add(xi)
        st.flags_def = False
        self._cur_xmm_unread.clear()
        for e_off in escaped_offsets:
            hi_lim = min(0, e_off + 512)
            if self.min_spill_entry_rel > e_off and self.min_spill_entry_rel < hi_lim:
                hi_lim = self.min_spill_entry_rel
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)
                self._write_stk_defined(e_off, hi_lim - e_off, False)
                self._ever_stk_written.update(range(e_off, hi_lim))

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        self._cur_call_rva = ins.address - get_image_base()
        is_self = (tgt_rva == self.rva)

        if is_self and self._known_self_sig is not None:
            kn_pks, kn_ret_xmm = self._known_self_sig
            slot_kinds = {i: k for i, k in enumerate(kn_pks)}
            r_int = [i for i, k in enumerate(kn_pks) if k not in ("f32", "f64", "f128")]
            r_xmm = [i for i, k in enumerate(kn_pks) if k in ("f32", "f64", "f128")]
            forced_ret_xmm: bool | None = kn_ret_xmm
        else:
            slot_kinds, r_int, r_xmm = inspect_callee_arity_v8(self.pe, tgt_rva, self.arity_cache)
            forced_ret_xmm = None

        if any(k == "mixed" for k in slot_kinds.values()):
            raise LiftError("callee_mixed_slot")
        if any(x >= 4 for x in r_xmm):
            raise LiftError("callee_v128_or_mixed")
        if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
            raise LiftError("callee_mixed_slot")

        max_idx = max(r_int + r_xmm) if (r_int or r_xmm) else -1
        if max_idx >= 16:
            raise LiftError("stack_arg_deep")

        pk_list: list[str] = []
        call_args: list[str] = []
        escaped_offsets_here: list[int] = []
        int_wmask = 0
        xmm_mask = 0
        _w_to_code = {1: 1, 2: 2, 4: 3, 8: 4}
        _x_to_code = {"f32": 1, "f64": 2, "f128": 3}

        for idx in range(max_idx + 1):
            k = slot_kinds.get(idx, "u64")
            if is_self and k not in ("f32", "f64", "f128", "v128"):
                k = "u64"
            if idx < 4:
                if idx in r_xmm:
                    xk = "f128" if k == "v128" else (k if k in ("f32", "f64", "f128") else "f64")
                    self._mark_xmm_read(ins, idx, read_kind="copy")
                    pk_list.append(xk)
                    xmm_mask |= _x_to_code.get(xk, 3) << (idx * 2)
                    if xk == "f32":
                        call_args.append(f"x64match::phase5_dag::xmm_to_f32({self._xmm_var(idx)})")
                    elif xk == "f64":
                        call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({self._xmm_var(idx)}))")
                    else:
                        call_args.append(f"x64match::phase5_dag::as_ps({self._xmm_var(idx)})")
                else:
                    rn = _ARG_GPR_ORDER_4[idx]
                    if idx not in r_int and rn not in st.defined_gprs and rn in st.clobbered_gprs:
                        pk_list.append("u64")
                        int_wmask |= 4 << (idx * 3)
                        call_args.append("0ULL")
                        continue
                    self._mark_gpr_read(ins, rn, idx)
                    # Fix B: keep 32->64 zero-extended caller widths, but narrow partial sub-32-bit writes (1B/2B) whose upper bits are uninitialized garbage in x86-64.
                    w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                    cw_caller = self._cur_gpr_w.get(rn)
                    if (not is_self) and cw_caller in (1, 2) and cw_caller < w_arg:
                        w_arg = cw_caller
                    int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                    pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                    if rn in st.stk_alias:
                        e_off = st.stk_alias[rn]
                        if (self._cur_call_rva, idx, e_off) not in self._escaped_calls:
                            self._escaped_calls.append((self._cur_call_rva, idx, e_off))
                        escaped_offsets_here.append(e_off)
                        if w_arg != 8:
                            raise LiftError("escaped_stk_partial_arg")
                    elif rn in st.tainted_regs:
                        raise LiftError("stack_addr_escapes_to_mem")
                    if rn in self._cur_stk_lo and w_arg > self._cur_stk_lo[rn]:
                        raise LiftError("stk_partial_upper_escape")
                    if w_arg == 8:
                        call_args.append(f"r_{rn}")
                    else:
                        call_args.append(f"static_cast<{UINT_TYPES[w_arg]}>(r_{rn})")
            else:
                stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (idx - 4) * 8
                expr_s, e_off = self._collect_call_stk_arg(idx, stk_off, False, -1, st)
                w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                if idx < 8:
                    int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                if e_off is not None:
                    escaped_offsets_here.append(e_off)
                    if w_arg != 8:
                        raise LiftError("escaped_stk_partial_arg")
                if w_arg == 8:
                    call_args.append(expr_s)
                else:
                    call_args.append(f"static_cast<{UINT_TYPES[w_arg]}>({expr_s})")

        if forced_ret_xmm is not None:
            ret_is_xmm = forced_ret_xmm
        elif not is_tail:
            # Match _V5Translator's lookahead (handling self-zero, write-only op0, false scalar deps)
            ret_is_xmm = False
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
            pos_i = [x.address for x in cur_bb.insns].index(ins.address)
            from collections import deque
            bfs_q: deque[tuple[int, int, bool, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False, True)])
            visited_succs: set[tuple[int, bool, bool]] = set()
            ret_vote = "unused"
            steps = 0
            while bfs_q and steps < 28:
                b_start, s_idx, rax_ov, only_epi = bfs_q.popleft()
                bb_cur = bb_by_rva.get(b_start)
                if bb_cur is None:
                    continue
                stop_b = False
                for nxt in bb_cur.insns[s_idx:]:
                    steps += 1
                    if steps > 28:
                        stop_b = True
                        break
                    nm, nops = nxt.mnemonic, nxt.operands
                    if nm in ("call", "ret", "jmp"):
                        stop_b = True
                        break
                    x0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                    if x0:
                        is_z = (
                            nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                            and (
                                (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                                or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                            )
                        )
                        is_wo0 = (
                            is_z
                            or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                            or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                        )
                        ignore_false_op1 = (
                            nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                            and len(nops) >= 3
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                        )
                        eff_x0 = [oi for oi in x0 if not (ignore_false_op1 and oi == 1)]
                        reads_x0 = (not is_z) and (any(oi > 0 for oi in eff_x0) or (0 in eff_x0 and not is_wo0))
                        if reads_x0:
                            ret_vote = "xmm0"
                            stop_b = True
                            break
                        if 0 in x0 and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                            stop_b = True
                            break
                    r0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"]
                    rm = any(o.type == X86_OP_MEM and (GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax" or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax") for o in nops)
                    is_zg = nm in ("xor", "sub") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg
                    if rm or (r0 and (any(oi > 0 for oi in r0) or (0 in r0 and nm not in _WRITE_ONLY_RAX_OPS and not nm.startswith("set") and not is_zg))):
                        if not rax_ov:
                            ret_vote = "rax"
                            stop_b = True
                            break
                    if 0 in r0:
                        rax_ov = True
                if not stop_b and ret_vote == "unused":
                    for sr in bb_cur.succs:
                        if sr in bb_by_rva and (sr, rax_ov, only_epi) not in visited_succs:
                            visited_succs.add((sr, rax_ov, only_epi))
                            bfs_q.append((sr, 0, rax_ov, only_epi))
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees) or (ret_vote == "xmm0")
        else:
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees)

        if not is_self:
            ni_cur = 0xCB000000 | int_wmask
            nx_cur = 0xCAFE0000 | xmm_mask
            if tgt_rva in self.ext_arg_masks:
                p_ni, p_nx = self.ext_arg_masks[tgt_rva]
                m_i = 0
                for a_k in range(8):
                    wa = (p_ni >> (a_k * 3)) & 7
                    wb = (ni_cur >> (a_k * 3)) & 7
                    if wa and wb:
                        m_i |= min(wa, wb) << (a_k * 3)
                    elif wa or wb:
                        m_i |= (wa or wb) << (a_k * 3)
                m_x = 0
                for x_k in range(4):
                    xa = (p_nx >> (x_k * 2)) & 3
                    xb = (nx_cur >> (x_k * 2)) & 3
                    if xa or xb:
                        m_x |= max(xa, xb) << (x_k * 2)
                self.ext_arg_masks[tgt_rva] = (0xCB000000 | m_i, 0xCAFE0000 | m_x)
            else:
                self.ext_arg_masks[tgt_rva] = (ni_cur, nx_cur)

        if is_self:
            fn_name = f"w64_sub_{self.rva:08x}"
            self._self_calls.append((tuple(pk_list), ret_is_xmm, is_tail))
            if not is_tail:
                self._has_non_tail_self_call = True
        else:
            fn_name = f"w64_ext_{tgt_rva:08x}"
            prev_st = self._ext_ret_state.get(tgt_rva)
            if not is_tail:
                if prev_st in ("rax", "xmm0") and prev_st != ("xmm0" if ret_is_xmm else "rax"):
                    # Keep V5 retry / conflict logic cleanly
                    pass
                self._ext_ret_state[tgt_rva] = "xmm0" if ret_is_xmm else self._ext_ret_state.get(tgt_rva, "rax")
            if tgt_rva in self._emitted_callee_ret_xmm and self._emitted_callee_ret_xmm[tgt_rva] != ret_is_xmm:
                if ret_is_xmm:
                    self.forced_xmm_callees.add(tgt_rva)
                    raise _RetryForceXmmCallee()
                ret_is_xmm = self._emitted_callee_ret_xmm[tgt_rva]
            self._emitted_callee_ret_xmm[tgt_rva] = ret_is_xmm
            self._ext_ret_votes[tgt_rva] = ret_is_xmm
            if tgt_rva in self.ext_callees:
                prev_pks, _ = self.ext_callees[tgt_rva]
                n_s = max(len(prev_pks), len(pk_list))
                merged_p: list[str] = []
                for k in range(n_s):
                    pa = prev_pks[k] if k < len(prev_pks) else None
                    pb = pk_list[k] if k < len(pk_list) else None
                    if pa is not None and pb is not None and pa != pb:
                        if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                            merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                        else:
                            raise LiftError("callee_param_conflict")
                    else:
                        merged_p.append(pa or pb or "u64")
                self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
            else:
                self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
            return [f"return {fn_name}({', '.join(call_args)});"], ret_is_xmm

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            self._cur_rax_unread = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = {fn_name}({', '.join(call_args)}); {w_ret} }}"], True
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_xmm0_unread = False
        return [f"{{ const uint64_t {cname} = {fn_name}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def _emit_icall_or_tail_v8(self, ins: Any, *, is_tail: bool) -> list[str]:
        """Emit Win64 indirect/IAT call or indirect tail jump forwarding all active slots."""
        st = self._cur_st
        assert st is not None
        ops = ins.operands
        if not ops:
            raise LiftError("bad_icall_no_ops")

        op0 = ops[0]
        tgt_e, tgt_c, _ = self._read_op_int(ins, op0, 8)
        if tgt_c in st.tainted_regs:
            raise LiftError("icall_tainted_target")

        # Resolve known IAT thunks via `.rdata` import name for exact arity
        iat_map = _get_pe_iat_map(self.pe)
        iat_sig: tuple[dict[int, str], list[int], list[int]] | None = None
        iat_ret_xmm = False
        ic_hint: dict[str, Any] = {"kind": "reg"}
        if op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RIP and op0.mem.index == 0:
            iat_rva = (ins.address - get_image_base()) + ins.size + int(op0.mem.disp)
            sl_g = self._alloc_icall_global_slot(iat_rva)
            ic_hint = {"kind": "global", "slot": sl_g}
            iat_name = iat_map.get(iat_rva)
            if iat_name is not None:
                fname = iat_name.split("!", 1)[1] if "!" in iat_name else iat_name
                if fname in _IAT_WIN64_SIGS:
                    iat_sig = _IAT_WIN64_SIGS[fname]
        elif op0.type == X86_OP_MEM:
            ic_hint = {
                "kind": "vtable",
                "slot": _vtable_slot_for_disp(int(op0.mem.disp)) if op0.mem.index == 0 else ICALL_FNPTR_SLOT_BASE,
            }
        elif op0.type == X86_OP_REG:
            self._icall_has_reg_call = True
            rc_t = GPR_TABLE.get(ins.reg_name(op0.reg), ("",))[0]
            if rc_t in self._reg_mem_origin:
                ic_hint["origin"] = self._reg_mem_origin[rc_t]
            if rc_t in st.arg_alias:
                ai_orig = st.arg_alias[rc_t]
                ic_hint["entry_arg"] = ai_orig
                self._icall_fnptr_args.add(ai_orig)

        site_i = len(self._icall_sites)
        ic_id = self._call_counter
        self._call_counter += 1
        tgt_var = f"ic_tgt_{ic_id}"
        fn_t = f"ic_fn_{ic_id}"

        c_types: list[str] = []
        c_exprs: list[str] = []
        escaped_offsets_here: list[int] = []
        uses_vec = False

        if iat_sig is not None:
            sk_i, ri_i, rx_i = iat_sig
            max_i = max(ri_i + rx_i) if (ri_i or rx_i) else -1
            for s in range(max_i + 1):
                if s < 4 and s in rx_i:
                    self._mark_xmm_read(ins, s, read_kind="copy")
                    uses_vec = True
                    c_types.append("__m128")
                    c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                elif s < 4:
                    rn = _ARG_GPR_ORDER_4[s]
                    if s in ri_i:
                        self._mark_gpr_read(ins, rn, s)
                        if rn in st.stk_alias:
                            e_off = st.stk_alias[rn]
                            self._escaped_icalls.append((site_i, s, e_off))
                            escaped_offsets_here.append(e_off)
                        elif rn in st.tainted_regs:
                            raise LiftError("stack_addr_escapes_to_mem")
                        elif rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                        self._mark_gpr_read(ins, rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    else:
                        c_types.append("uint64_t")
                        c_exprs.append("0ULL")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)
        else:
            # Win64 slot selection across 0..3 + genuine contiguous outgoing stack args 4..11
            slot_mode: list[str] = []
            max_active = -1
            reg_esc_offs: list[int] = []
            for s in range(4):
                rn = _ARG_GPR_ORDER_4[s]
                if ((s in st.defined_xmms) and ((s in self._cur_xmm_unread) or (s >= 1 and rn not in st.defined_gprs))) or (
                    s in self._known_entry_xmm and rn not in st.defined_gprs
                ):
                    slot_mode.append("xmm")
                    max_active = s
                elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                    slot_mode.append("gpr")
                    max_active = s
                    if rn in st.stk_alias:
                        reg_esc_offs.append(st.stk_alias[rn])
                else:
                    slot_mode.append("pad")
            # Only collect outgoing stack args below all spills and not overlapping escaped locals
            stk_slots_list: list[tuple[int, int]] = []
            all_esc_bases = set(reg_esc_offs) | set(st.stk_alias.values())
            for s in range(4, 12):
                stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                if (not is_tail or stk_off < 0) and stk_off < self.min_spill_entry_rel and not any(e <= stk_off < e + 64 for e in all_esc_bases) and self._is_stk_defined(stk_off, 8):
                    stk_slots_list.append((s, stk_off))
                else:
                    break
            max_total = max(max_active, stk_slots_list[-1][0] if stk_slots_list else -1)
            for s in range(max_total + 1):
                if s < 4:
                    md = slot_mode[s]
                    if md == "xmm":
                        self._mark_xmm_read(ins, s, read_kind="copy")
                        uses_vec = True
                        c_types.append("__m128")
                        c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                    elif md == "gpr":
                        rn = _ARG_GPR_ORDER_4[s]
                        if rn not in st.defined_gprs and rn not in st.clobbered_gprs:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                        else:
                            self._mark_gpr_read(ins, rn, s)
                        if rn in st.stk_alias:
                            e_off = st.stk_alias[rn]
                            self._escaped_icalls.append((site_i, s, e_off))
                            escaped_offsets_here.append(e_off)
                        elif rn in st.tainted_regs:
                            raise LiftError("stack_addr_escapes_to_mem")
                        elif rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    else:
                        c_types.append("uint64_t")
                        c_exprs.append("0ULL")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)

        ret_is_xmm = iat_ret_xmm or self._infer_post_icall_ret_xmm(ins, is_tail=is_tail)
        ret_cpp = "__m128" if ret_is_xmm else "uint64_t"
        vcall_attr = "__vectorcall " if (uses_vec or ret_is_xmm) else ""
        sig_args_s = ", ".join(c_types) if c_types else "void"
        call_args_s = ", ".join(c_exprs)

        ic_ni_raw = 0
        ic_nx_raw = 0
        for s_idx, ct_s in enumerate(c_types):
            if ct_s == "__m128" and s_idx < 4:
                ic_nx_raw |= 3 << (s_idx * 2)
            elif s_idx < 8:
                ic_ni_raw |= 4 << (s_idx * 3)
        self._icall_sites.append({"hint": ic_hint, "ni": 0xCB000000 | ic_ni_raw, "nx": 0xCAFE0000 | ic_nx_raw})
        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = {ret_cpp}({vcall_attr}*)({sig_args_s}); "
                f"return reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); }}"
            ]

        self._finish_call_clobbers(st, escaped_offsets_here)
        cname = f"c_ret_{self._call_counter}"
        self._call_counter += 1
        if ret_is_xmm:
            self._cur_rax_unread = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = __m128({vcall_attr}*)({sig_args_s}); "
                f"const __m128 {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); {w_ret} }}"
            ]
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_xmm0_unread = False
        return [
            f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = uint64_t({vcall_attr}*)({sig_args_s}); "
            f"const uint64_t {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); r_rax = {cname}; }}"
        ]

    def _infer_post_icall_ret_xmm(self, ins: Any, *, is_tail: bool) -> bool:
        """Fix _IcallV2Translator bug where `vxorps xmm0, xmm0, xmm0` was treated as reading xmm0."""
        if is_tail:
            return False
        bb_by_rva = {b.start_rva: b for b in self.blocks}
        cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
        pos_i = [x.address for x in cur_bb.insns].index(ins.address)
        from collections import deque
        bfs_q: deque[tuple[int, int, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False)])
        visited_succs: set[tuple[int, bool]] = set()
        steps = 0
        while bfs_q and steps < 28:
            b_start, start_idx, rax_ov = bfs_q.popleft()
            bb_cur = bb_by_rva.get(b_start)
            if bb_cur is None:
                continue
            stop_branch = False
            for nxt in bb_cur.insns[start_idx:]:
                steps += 1
                if steps > 28:
                    stop_branch = True
                    break
                nm, nops = nxt.mnemonic, nxt.operands
                if nm in ("call", "ret", "jmp"):
                    stop_branch = True
                    break
                xmm0_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                if xmm0_ops:
                    is_z = (
                        nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                        and (
                            (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                            or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                        )
                    )
                    is_wo0 = (
                        is_z
                        or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                        or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                    )
                    ignore_false_op1 = (
                        nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                        and len(nops) >= 3
                        and nops[0].type == X86_OP_REG
                        and nops[1].type == X86_OP_REG
                        and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                    )
                    eff_xmm0 = [oi for oi in xmm0_ops if not (ignore_false_op1 and oi == 1)]
                    reads_xmm0 = (not is_z) and (any(oi > 0 for oi in eff_xmm0) or (0 in eff_xmm0 and not is_wo0))
                    if reads_xmm0:
                        return True
                    if 0 in xmm0_ops and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                        stop_branch = True
                        break
                r0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"]
                rm = any(o.type == X86_OP_MEM and (GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax" or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax") for o in nops)
                is_zg = nm in ("xor", "sub") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg
                if rm or (r0 and (any(oi > 0 for oi in r0) or (0 in r0 and nm not in _WRITE_ONLY_RAX_OPS and not nm.startswith("set") and not is_zg))):
                    if not rax_ov:
                        return False
                if 0 in r0:
                    rax_ov = True
            if not stop_branch:
                for sr in bb_cur.succs:
                    if sr in bb_by_rva and (sr, rax_ov) not in visited_succs:
                        visited_succs.add((sr, rax_ov))
                        bfs_q.append((sr, 0, rax_ov))
        return False

    def _update_xmm_unread(self, ins: Any) -> None:
        m, ops = ins.mnemonic, ins.operands
        is_no_w = m in (
            "ucomiss", "vucomiss", "comiss", "vcomiss",
            "ucomisd", "vucomisd", "comisd", "vcomisd",
            "ptest", "vptest", "vtestps", "vtestpd",
        )
        for oi, op in enumerate(ops):
            if op.type == X86_OP_REG:
                rn = ins.reg_name(op.reg)
                xi = XMM_TABLE.get(rn, YMM_TABLE.get(rn))
                if xi is not None and xi < 4:
                    if oi > 0 or is_no_w:
                        self._cur_xmm_unread.discard(xi)
        if not is_no_w and ops and ops[0].type == X86_OP_REG:
            rn0 = ins.reg_name(ops[0].reg)
            di = XMM_TABLE.get(rn0, YMM_TABLE.get(rn0))
            if di is not None and di < 4:
                self._cur_xmm_unread.add(di)

    def _translate_insn(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        self._min_sp_off = min(self._min_sp_off, st.sp_off)
        m = ins.mnemonic
        ops = ins.operands

        if m == "pause" or m in ("prefetcht0", "prefetcht1", "prefetchnta"):
            self._blk_const_rax = None
            return []

        if m in ("lock btr", "lock bts", "lock btc"):
            w = ops[0].size
            if ops[0].type != X86_OP_MEM or w not in (2, 4, 8):
                raise LiftError(f"bad_lock:{m}")
            ut = UINT_TYPES[w]
            st_t = SINT_TYPES[w]
            addr, is_stk_l, soff_l = self._eval_mem(ins, ops[0], w, is_write=True)
            if is_stk_l and soff_l is not None:
                self._write_stk_defined(soff_l, w, False)
            if ops[1].type == X86_OP_IMM:
                bit_v = int(ops[1].imm) & (w * 8 - 1)
                eff_addr = addr
                mask_e = f"(static_cast<{ut}>(1) << {bit_v}U)"
                bit_in_word = f"{bit_v}U"
            else:
                e1, _, _ = self._read_op_int(ins, ops[1], w)
                # x86 memory bt*/btr/bts treats bit offset as signed in memory
                eff_addr = (
                    f"(static_cast<uint64_t>(static_cast<int64_t>({addr}) + "
                    f"(static_cast<int64_t>(static_cast<{st_t}>({e1})) >> {3 + (1 if w == 2 else (2 if w == 4 else 3))}) * {w}LL))"
                )
                bit_in_word = f"(static_cast<unsigned>(static_cast<uint64_t>({e1})) & {w * 8 - 1}U)"
                mask_e = f"(static_cast<{ut}>(1) << {bit_in_word})"
            self._mark_flags_write()
            if m == "lock btr":
                op_line = f"old_b = __atomic_fetch_and(p_b, static_cast<{ut}>(~{mask_e}), __ATOMIC_SEQ_CST);"
            elif m == "lock bts":
                op_line = f"old_b = __atomic_fetch_or(p_b, {mask_e}, __ATOMIC_SEQ_CST);"
            else:
                op_line = f"old_b = __atomic_fetch_xor(p_b, {mask_e}, __ATOMIC_SEQ_CST);"
            return [
                f"{{ {ut}* p_b = reinterpret_cast<{ut}*>(static_cast<uintptr_t>({eff_addr})); "
                f"{ut} old_b = 0; {op_line} fl.cf = static_cast<uint8_t>((old_b >> {bit_in_word}) & 1U); }}"
            ]

        if m == "call":
            if ops and ops[0].type == X86_OP_IMM:
                tgt = self.pe.rip_target(ins)
                if tgt == next(iter(get_chkstk_rvas()), -1):
                    self._blk_const_rax = None
                    return []
                if tgt == self.rva:
                    stmts_sc, _ = self._emit_call_or_tail(ins, tgt, is_tail=False)
                    self._blk_const_rax = None
                    self._min_sp_off = min(self._min_sp_off, st.sp_off)
                    return stmts_sc
            elif ops:
                stmts_ic = self._emit_icall_or_tail_v8(ins, is_tail=False)
                self._blk_const_rax = None
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                return stmts_ic

        if m == "jmp":
            if ops and ops[0].type == X86_OP_IMM:
                tgt = self.pe.rip_target(ins)
                if tgt == self.rva:
                    if st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")
                    stmts_ts, _ = self._emit_call_or_tail(ins, tgt, is_tail=True)
                    self._blk_const_rax = None
                    return stmts_ts
            elif ops:
                if st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_exit")
                self._blk_const_rax = None
                return self._emit_icall_or_tail_v8(ins, is_tail=True)

        if m == "ret":
            use_xmm0 = (0 in st.defined_xmms) and (
                ("rax" not in st.defined_gprs)
                or (self._cur_xmm0_unread and not self._cur_rax_unread)
            )
            if not use_xmm0 and "rax" not in st.defined_gprs and 0 not in st.defined_xmms:
                self._has_uninit_rax_ret = True
            if not use_xmm0 and "rax" in self._cur_stk_lo and self._cur_gpr_w.get("rax", 8) > self._cur_stk_lo["rax"]:
                raise LiftError("stk_partial_upper_escape")

        # Propagate stk_alias across wider add/sub (-65536..0x100) and lea [stk+disp]
        lea_stk_off: tuple[str, int] | None = None
        if m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8 and ops[1].type == X86_OP_MEM:
            if ops[1].mem.segment == 0 and ops[1].mem.base != 0 and ops[1].mem.base != X86_REG_RIP and ops[1].mem.index == 0:
                bcanon = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
                if bcanon in st.stk_alias:
                    dcanon = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                    cand = st.stk_alias[bcanon] + int(ops[1].mem.disp)
                    if -65536 <= cand < 0x100:
                        lea_stk_off = (dcanon, cand)

        add_stk_off: tuple[str, int] | None = None
        if m in ("add", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8 and ops[1].type == X86_OP_IMM:
            dcanon = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if dcanon != "rsp" and dcanon in st.stk_alias:
                s_imm = _sext64(ops[1].imm, 64)
                if s_imm >= (1 << 63):
                    s_imm -= (1 << 64)
                cand = st.stk_alias[dcanon] + (s_imm if m == "add" else -s_imm)
                if -65536 <= cand < 0x100:
                    add_stk_off = (dcanon, cand)

        slo_next: tuple[str, str, int] | None = None
        if (
            m not in ("ret", "jmp", "call", "nop", "endbr64", "push", "cmp", "test", "bt")
            and m not in JCC_MAP
            and ops
            and ops[0].type == X86_OP_REG
            and ins.reg_name(ops[0].reg) in GPR_TABLE
        ):
            dc_s, dw_s, dm_s, _ = GPR_TABLE[ins.reg_name(ops[0].reg)]
            if dc_s != "rsp":
                if m in ("xor", "sub") and len(ops) == 2 and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg and dw_s in (4, 8):
                    slo_next = ("pop", dc_s, 0)
                elif m in ("mov", "movabs", "movsxd", "movsx", "movzx") and len(ops) == 2 and dw_s in (4, 8):
                    if ops[1].type == X86_OP_REG and ins.reg_name(ops[1].reg) in GPR_TABLE:
                        sc_s = GPR_TABLE[ins.reg_name(ops[1].reg)][0]
                        if sc_s in self._cur_stk_lo:
                            if m in ("movzx", "movsx", "movsxd") and ops[1].size <= self._cur_stk_lo[sc_s]:
                                slo_next = ("pop", dc_s, 0)
                            else:
                                slo_next = ("set", dc_s, self._cur_stk_lo[sc_s])
                        elif dw_s == 4 and (sc_s in st.stk_alias or sc_s in st.tainted_regs):
                            slo_next = ("set", dc_s, 0)
                        else:
                            slo_next = ("pop", dc_s, 0)
                    else:
                        slo_next = ("pop", dc_s, 0)
                elif dw_s in (1, 2):
                    if (dc_s in st.stk_alias) or (dc_s in st.tainted_regs) or (dc_s in self._cur_stk_lo):
                        w_lo = 2 if (dw_s == 2 or dm_s == "hi8") else 1
                        slo_next = ("set", dc_s, min(self._cur_stk_lo.get(dc_s, 8), w_lo))
                elif dw_s in (4, 8):
                    if m == "and" and len(ops) == 2 and ops[1].type == X86_OP_IMM and dc_s in self._cur_stk_lo:
                        uimm = int(ops[1].imm) & 0xFFFFFFFFFFFFFFFF
                        if (uimm >> (self._cur_stk_lo[dc_s] * 8)) == 0:
                            slo_next = ("pop", dc_s, 0)
                    elif m in ("add", "sub", "adc", "sbb", "or", "xor", "and", "inc", "dec", "neg", "not") and dc_s in self._cur_stk_lo:
                        pass
                    else:
                        slo_next = ("pop", dc_s, 0)

        stmts = super()._translate_insn(ins)
        if slo_next is not None:
            if slo_next[0] == "set":
                self._cur_stk_lo[slo_next[1]] = slo_next[2]
            else:
                self._cur_stk_lo.pop(slo_next[1], None)
        if m == "push":
            self.min_spill_entry_rel = min(self.min_spill_entry_rel, st.sp_off)
        if lea_stk_off is not None:
            st.stk_alias[lea_stk_off[0]] = lea_stk_off[1]
            self._cur_gpr_w[lea_stk_off[0]] = 8
            self._cur_stk_lo.pop(lea_stk_off[0], None)
        if add_stk_off is not None:
            st.stk_alias[add_stk_off[0]] = add_stk_off[1]
            self._cur_gpr_w[add_stk_off[0]] = 8
            self._cur_stk_lo.pop(add_stk_off[0], None)

        if m not in ("ret", "jmp", "call", "nop", "endbr64") and m not in JCC_MAP:
            self._update_xmm_unread(ins)
        self._min_sp_off = min(self._min_sp_off, st.sp_off)
        return stmts

    def translate_v8_func(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        """Run fixed-point CFG translation with V8 stack bounds and self-recursion checks."""
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        def _merge_slo_dicts(dicts: list[dict[str, int]]) -> dict[str, int]:
            out_s: dict[str, int] = {}
            for d in dicts:
                for k_s, v_s in d.items():
                    out_s[k_s] = min(out_s[k_s], v_s) if k_s in out_s else v_s
            return out_s

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        edge_gpr_w: dict[tuple[int, int], dict[str, int]] = {
            (-1, self.rva): {"rcx": 8, "rdx": 8, "r8": 8, "r9": 8, "rsp": 8}
        }
        edge_stk_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_stk_lo: dict[tuple[int, int], dict[str, int]] = {(-1, self.rva): {}}
        edge_rl: dict[tuple[int, int], tuple[bool, bool, tuple[int, ...]]] = {(-1, self.rva): (False, False, ())}
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}
        final_merged_in_w: dict[int, tuple[dict[str, int], dict[int, int], dict[str, int], bool, bool, set[int]]] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(16):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            cur_merged_in_w: dict[int, tuple[dict[str, int], dict[int, int], dict[str, int], bool, bool, set[int]]] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                in_gw_list: list[dict[str, int]] = []
                in_sw_list: list[dict[int, int]] = []
                in_slo_list: list[dict[str, int]] = []
                in_rl_list: list[tuple[bool, bool, tuple[int, ...]]] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                    in_gw_list.append(edge_gpr_w[(-1, self.rva)])
                    in_sw_list.append(edge_stk_w[(-1, self.rva)])
                    in_slo_list.append(edge_stk_lo[(-1, self.rva)])
                    in_rl_list.append(edge_rl[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                        in_gw_list.append(edge_gpr_w[(p, bb.start_rva)])
                        in_sw_list.append(edge_stk_w[(p, bb.start_rva)])
                        in_slo_list.append(edge_stk_lo[(p, bb.start_rva)])
                        in_rl_list.append(edge_rl[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("cfg_sp_drift") from exc
                    raise
                merged_gw = _merge_w_dicts(in_gw_list)
                merged_sw = _merge_w_dicts(in_sw_list)
                merged_slo = _merge_slo_dicts(in_slo_list)
                merged_rax_unr = any(r for r, _, _ in in_rl_list)
                merged_xmm_unr = all(x for _, x, _ in in_rl_list)
                merged_xunr = set(in_rl_list[0][2])
                for _, _, xs in in_rl_list[1:]:
                    merged_xunr &= set(xs)
                merged_xunr &= merged.defined_xmms
                xunr_tup = tuple(sorted(merged_xunr))
                sig = _state_sig(merged) + (
                    tuple(sorted(merged_gw.items())),
                    tuple(sorted(merged_sw.items())),
                    tuple(sorted(merged_slo.items())),
                    merged_rax_unr,
                    merged_xmm_unr,
                    xunr_tup,
                )
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                cur_merged_in_w[bb.start_rva] = (dict(merged_gw), dict(merged_sw), dict(merged_slo), merged_rax_unr, merged_xmm_unr, set(merged_xunr))
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                self._cur_gpr_w = dict(merged_gw)
                self._cur_stk_w = dict(merged_sw)
                self._cur_stk_lo = dict(merged_slo)
                self._cur_rax_unread = merged_rax_unr
                self._cur_xmm0_unread = merged_xmm_unr
                self._cur_xmm_unread = set(merged_xunr)
                self._blk_const_rax = None
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    new_rl = (self._cur_rax_unread, self._cur_xmm0_unread, tuple(sorted(self._cur_xmm_unread)))
                    new_w_sig = (
                        tuple(sorted(self._cur_gpr_w.items())),
                        tuple(sorted(self._cur_stk_w.items())),
                        tuple(sorted(self._cur_stk_lo.items())),
                        new_rl,
                    )
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        old_w_sig = (
                            tuple(sorted(edge_gpr_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_lo.get((bb.start_rva, srva), {}).items())),
                            edge_rl.get((bb.start_rva, srva), (False, False, ())),
                        )
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es) or old_w_sig != new_w_sig:
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                        edge_gpr_w[(bb.start_rva, srva)] = dict(self._cur_gpr_w)
                        edge_stk_w[(bb.start_rva, srva)] = dict(self._cur_stk_w)
                        edge_stk_lo[(bb.start_rva, srva)] = dict(self._cur_stk_lo)
                        edge_rl[(bb.start_rva, srva)] = new_rl
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            final_merged_in_w = cur_merged_in_w
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        for bb in sorted(self.blocks, key=lambda b: b.start_rva):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            gw_bb, sw_bb, slo_bb, rax_unr_bb, xmm_unr_bb, xunr_bb = final_merged_in_w[bb.start_rva]
            self._cur_gpr_w = dict(gw_bb)
            self._cur_stk_w = dict(sw_bb)
            self._cur_stk_lo = dict(slo_bb)
            self._cur_rax_unread = rax_unr_bb
            self._cur_xmm0_unread = xmm_unr_bb
            self._cur_xmm_unread = set(xunr_bb)
            self._blk_const_rax = None
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            self._block_stmts.append((bb.start_rva, stmts))
            if not bb.succs and bb.start_rva not in self.trap_exit_rvas:
                if self._cur_st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_exit")

        self.deref_args = pass1_deref
        self.cmp_arg_imms = pass1_cmp_arg
        self.cmp_mem_imms = pass1_cmp_mem
        self.cmp_other_imms = pass1_cmp_other

        mixed_slots = set(self.entry_gpr_slots) & set(self.entry_xmm_slots)
        if mixed_slots:
            if not (self._hard_entry_gpr_slots & set(self.entry_xmm_slots)) and not (mixed_slots <= self._known_entry_xmm):
                raise _RetryEntryXmm(set(self.entry_xmm_slots))
            raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    resolved_entry_xmm[xi] = "f128"

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        if "xmm0" in self._ret_kinds_seen:
            ret_kind = "xmm0_bits"
        elif self._ret_kinds_seen == {"none"} or (self._has_uninit_rax_ret and not self._has_non_tail_self_call):
            # Fix A: void if any ret reached with uninitialized rax/xmm0
            ret_kind = "void"
        elif self._ret_widths_seen:
            min_rw = min(self._ret_widths_seen)
            ret_kind = "u8" if min_rw == 1 else ("u16" if min_rw == 2 else "u64")
        else:
            ret_kind = "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        if max_slot >= 16:
            raise LiftError("stack_arg_deep")
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        # Post-translation signature reconciliation for direct self-recursion
        if self._self_calls:
            want_rx = (ret_kind == "xmm0_bits")
            if self._known_self_sig is None:
                need_retry = any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls)
                if need_retry:
                    raise _RetrySelfSig(param_kinds, want_rx)
            else:
                if any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls):
                    raise LiftError("self_rec_sig_mismatch")

        if self._has_indexed_stk and self._min_sp_off < 0:
            self._note_stk_access(self._min_sp_off, -self._min_sp_off)

        all_esc = list(self._escaped_calls) + [(self.rva, ai, e) for _si, ai, e in self._escaped_icalls]
        for _cr, _ai, e_off in all_esc:
            hi_lim = min(0, e_off + 512)
            if self.min_spill_entry_rel > e_off and self.min_spill_entry_rel < hi_lim:
                hi_lim = self.min_spill_entry_rel
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)
        if frame_bytes > 65536:
            raise LiftError("frame_too_large")

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if all_esc:
            min_e_off = min(e for _cr, _ai, e in all_esc)
            max_e_off = max(e for _cr, _ai, e in all_esc)
            if min_e_off < -65536:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = self.min_spill_entry_rel if (self.min_spill_entry_rel < 0 and max_e_off <= self.min_spill_entry_rel - 4) else 0
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(1024, max(8, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                wlen = min(64, max(8, snap_frame_hi - e_off))
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        # Populate icall_meta for Win64RosettaSandboxV2 mock synthesis (matching _IcallV2Translator)
        iat_map = _get_pe_iat_map(self.pe)
        for site in self._icall_sites:
            h = site["hint"]
            if h["kind"] == "reg":
                origin = h.get("origin")
                if isinstance(origin, str) and origin.startswith("rip:"):
                    gr = int(origin.split(":", 1)[1], 16)
                    if gr in iat_map or (0 <= gr < 0x10000000):
                        h["slot"] = self._alloc_icall_global_slot(gr)
                elif isinstance(origin, str):
                    m_mem = re.match(r"^mem:[a-z0-9]+\+0x([0-9a-f]+)$", origin)
                    if m_mem:
                        disp = int(m_mem.group(1), 16)
                        if 0 <= disp < 4096 and (disp & 7) == 0:
                            h["slot"] = _vtable_slot_for_disp(disp)
                            h["extra_slots"] = [ICALL_FNPTR_SLOT_BASE]
                if "slot" not in h:
                    h["slot"] = (ICALL_FNPTR_SLOT_BASE + (int(h["entry_arg"]) % 8)) if "entry_arg" in h else ICALL_FNPTR_SLOT_BASE
            elif "slot" not in h:
                h["slot"] = ICALL_FNPTR_SLOT_BASE

        icall_out_masks: dict[int, tuple[int, int]] = {}
        snap_hi_ic = self.min_spill_entry_rel if self.min_spill_entry_rel < 0 else 0
        for site_i, ai, e_off in self._escaped_icalls:
            h_site = self._icall_sites[site_i]["hint"]
            wlen = min(64, max(8, snap_hi_ic - e_off))
            for slot in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                prev_m, prev_l = icall_out_masks.get(slot, (0, wlen))
                icall_out_masks[slot] = (prev_m | (1 << ai), min(prev_l, wlen))

        slot_arities: dict[int, tuple[int, int]] = {}
        for site in self._icall_sites:
            h_site = site["hint"]
            ni_s, nx_s = int(site["ni"]), int(site["nx"])
            for sl in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                if sl not in slot_arities:
                    slot_arities[sl] = (ni_s, nx_s)
                else:
                    p_ni, p_nx = slot_arities[sl]
                    slot_arities[sl] = (p_ni | ni_s, p_nx | nx_s)

        self._icall_meta = {
            "slot_arities": {str(sl): [int(v[0]), int(v[1])] for sl, v in sorted(slot_arities.items())},
            "icall_out_masks": {str(sl): [int(m), int(w)] for sl, (m, w) in sorted(icall_out_masks.items())},
            "icall_globals": sorted(self._icall_globals),
            "icall_global_slots": [[int(gr), int(sl)] for gr, sl in sorted(self._icall_global_slots.items())],
            "icall_fnptr_args": sorted(self._icall_fnptr_args),
            "has_reg_call": bool(self._icall_has_reg_call),
            "has_icall": bool(self._icall_sites),
            "site_count": len(self._icall_sites),
        }

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(set(self.used_xmms) | set(self.used_ymms)),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        setattr(df, "_v8_uninit_stk_relax", bool(self._used_uninit_stk_relax))
        return df, self.loop_scc_groups


# --- from phase5_cfg_v9_lifter.py:_V9Translator ---
class _V9Translator(_V8Translator):
    """V9 CFG+Switch translator fixing V8 OWM key, spill reloc, CHKSTK 256KiB, and tainted stack escapes."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[Any, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
        *,
        forced_xmm_callees: set[int] | None = None,
        known_self_sig: tuple[list[str], bool] | None = None,
        known_entry_xmm: set[int] | None = None,
        jtbl_sites_by_jmp: dict[int, dict[str, Any]] | None = None,
    ):
        self._jtbl_sites_by_jmp: dict[int, dict[str, Any]] = dict(jtbl_sites_by_jmp or {})
        self._jtbl_by_mov: dict[int, dict[str, Any]] = {
            int(s["mov_rva"]): s for s in self._jtbl_sites_by_jmp.values()
        }
        self._jtbl_by_add: dict[int, dict[str, Any]] = {
            int(s["add_rva"]): s for s in self._jtbl_sites_by_jmp.values()
        }
        self._last_call_clobber_xmm0: int | None = None
        self._cur_xmm_w: dict[int, int] = {}
        super().__init__(
            pe, rva, sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas,
            forced_xmm_callees=forced_xmm_callees,
            known_self_sig=known_self_sig,
            known_entry_xmm=known_entry_xmm,
        )

    def _reset_codegen_state(self) -> None:
        super()._reset_codegen_state()
        self._last_call_clobber_xmm0 = None
        self._cur_xmm_w = {}

    def _note_stk_access(self, off: int, width: int) -> None:
        if off < -_V9_MAX_FRAME_BYTES or off + width > 0x100:
            raise LiftError("stk_out_of_range")
        self.min_stk_off = off if self.min_stk_off is None else min(self.min_stk_off, off)
        end = off + width
        self.max_stk_end = end if self.max_stk_end is None else max(self.max_stk_end, end)

    def _eval_mem(
        self,
        ins: Any,
        op: Any,
        access_w: int,
        *,
        is_write: bool = False,
        is_lea: bool = False,
    ) -> tuple[str, bool, int | None]:
        st = self._cur_st
        assert st is not None
        mem = op.mem
        if mem.segment == 0 and mem.base != 0 and mem.base != X86_REG_RIP:
            bname = ins.reg_name(mem.base)
            bcanon = GPR_TABLE.get(bname, ("",))[0]
            if bcanon in st.stk_alias:
                if mem.index != 0:
                    iname = ins.reg_name(mem.index)
                    icanon = GPR_TABLE.get(iname, ("",))[0]
                    if icanon in st.stk_alias:
                        raise LiftError("indirect_stack_mem_idx")
                    off0 = st.stk_alias[bcanon] + int(mem.disp)
                    if -_V9_MAX_FRAME_BYTES <= off0 < 0:
                        idx_e, _, _, _ = self._gpr_read_expr(ins, iname)
                        self._has_indexed_stk = True
                        self._used_uninit_stk_relax = True
                        self.used_gprs.add("rsp")
                        return (
                            f"(stk_base + static_cast<uint64_t>((static_cast<int64_t>({off0}LL) - FRAME_LO) "
                            f"+ static_cast<int64_t>(static_cast<uint64_t>({idx_e})) * {mem.scale}LL))",
                            True,
                            None,
                        )
                    raise LiftError("indirect_stack_mem_base")
                soff = st.stk_alias[bcanon] + int(mem.disp)
                if -_V9_MAX_FRAME_BYTES <= soff < 0:
                    self.used_gprs.add("rsp")
                    if is_write:
                        self._ever_stk_written.update(range(soff, soff + access_w))
                        self._note_stk_access(soff, access_w)
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    if is_lea:
                        self._note_stk_access(soff, max(1, access_w))
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    if self._is_stk_defined(soff, access_w) or (soff + access_w <= 0) or any((soff + k) in self._ever_stk_written for k in range(access_w)):
                        self._note_stk_access(soff, access_w)
                        if not self._is_stk_defined(soff, access_w):
                            self._used_uninit_stk_relax = True
                        return f"(stk_base + static_cast<uint64_t>(static_cast<int64_t>({soff}LL) - FRAME_LO))", True, soff
                    raise LiftError("read_uninit_stack_slot")
        return super()._eval_mem(ins, op, access_w, is_write=is_write, is_lea=is_lea)

    def _collect_call_stk_arg(self, idx: int, stk_off: int, is_icall: bool, site_i: int, st: _BlockFlowState, w_arg: int = 8) -> tuple[str, int | None]:
        """Read outgoing stack arg slot `idx >= 4`, with V9 conservative `_min_sp_off` tainted fallback."""
        chk_w = min(8, max(1, w_arg))
        if not self._is_stk_defined(stk_off, chk_w) and (stk_off + chk_w > 0 or not any((stk_off + k) in self._ever_stk_written for k in range(chk_w))):
            raise LiftError("read_uninit_stack_arg_to_call")
        self._note_stk_access(stk_off, chk_w)
        e_off: int | None = None
        if stk_off in st.stk_slot_alias:
            e_off = st.stk_slot_alias[stk_off]
        elif w_arg == 8 and any((stk_off + k) in st.tainted_stk for k in range(chk_w)):
            if self._min_sp_off < 0:
                e_off = max(-_V9_MAX_FRAME_BYTES, self._min_sp_off)
            else:
                raise LiftError("stack_addr_escapes_to_mem")
        if e_off is not None:
            if is_icall:
                self._escaped_icalls.append((site_i, idx, e_off))
            elif (self._cur_call_rva, idx, e_off) not in self._escaped_calls:
                self._escaped_calls.append((self._cur_call_rva, idx, e_off))
        ut = UINT_TYPES.get(chk_w, "uint64_t")
        expr = f"x64match::phase5_dag::read_mem<{ut}>((stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO)))"
        return expr, e_off

    def _mark_xmm_read(self, ins: Any, xi: int, *, allow_uninit_save: bool = False, read_kind: str | None = None) -> None:
        try:
            super()._mark_xmm_read(ins, xi, allow_uninit_save=allow_uninit_save, read_kind=read_kind)
        except LiftError as exc:
            if (
                xi == 0
                and str(exc).startswith("read_clobbered_xmm:xmm0")
                and self._last_call_clobber_xmm0 is not None
                and self._last_call_clobber_xmm0 not in self.forced_xmm_callees
            ):
                self.forced_xmm_callees.add(self._last_call_clobber_xmm0)
                raise _RetryForceXmmCallee() from exc
            raise

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        # BUGFIX vs V8: key escaped calls by callee RVA (`tgt_rva`), NOT call-site RVA!
        self._cur_call_rva = tgt_rva
        is_self = (tgt_rva == self.rva)

        if is_self and self._known_self_sig is not None:
            kn_pks, kn_ret_xmm = self._known_self_sig
            slot_kinds = {i: k for i, k in enumerate(kn_pks)}
            r_int = [i for i, k in enumerate(kn_pks) if k not in ("f32", "f64", "f128")]
            r_xmm = [i for i, k in enumerate(kn_pks) if k in ("f32", "f64", "f128")]
            forced_ret_xmm: bool | None = kn_ret_xmm
        else:
            slot_kinds, r_int, r_xmm = inspect_callee_arity_v8(self.pe, tgt_rva, self.arity_cache)
            forced_ret_xmm = None

        if any(k == "mixed" for k in slot_kinds.values()):
            raise LiftError("callee_mixed_slot")
        if any(x >= 4 for x in r_xmm):
            raise LiftError("callee_v128_or_mixed")
        if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
            raise LiftError("callee_mixed_slot")

        max_idx = max(r_int + r_xmm) if (r_int or r_xmm) else -1
        if max_idx >= 16:
            raise LiftError("stack_arg_deep")

        pk_list: list[str] = []
        call_args: list[str] = []
        escaped_offsets_here: list[int] = []
        int_wmask = 0
        xmm_mask = 0
        _w_to_code = {1: 1, 2: 2, 4: 3, 8: 4}
        _x_to_code = {"f32": 1, "f64": 2, "f128": 3}

        for idx in range(max_idx + 1):
            k = slot_kinds.get(idx, "u64")
            if is_self and k not in ("f32", "f64", "f128", "v128"):
                k = "u64"
            if idx < 4:
                if idx in r_xmm:
                    xk = "f128" if k == "v128" else (k if k in ("f32", "f64", "f128") else "f64")
                    self._mark_xmm_read(ins, idx, read_kind="copy")
                    pk_list.append(xk)
                    xmm_mask |= _x_to_code.get(xk, 3) << (idx * 2)
                    if xk == "f32":
                        call_args.append(f"x64match::phase5_dag::xmm_to_f32({self._xmm_var(idx)})")
                    elif xk == "f64":
                        call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({self._xmm_var(idx)}))")
                    else:
                        call_args.append(f"x64match::phase5_dag::as_ps({self._xmm_var(idx)})")
                else:
                    rn = _ARG_GPR_ORDER_4[idx]
                    if idx not in r_int and rn not in st.defined_gprs and rn in st.clobbered_gprs:
                        pk_list.append("u64")
                        int_wmask |= 4 << (idx * 3)
                        call_args.append("0ULL")
                        continue
                    self._mark_gpr_read(ins, rn, idx)
                    w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                    cw_caller = self._cur_gpr_w.get(rn)
                    if (not is_self) and cw_caller in (1, 2) and cw_caller < w_arg:
                        w_arg = cw_caller
                    int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                    pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                    e_off_r: int | None = None
                    if rn in st.stk_alias:
                        e_off_r = st.stk_alias[rn]
                    elif w_arg == 8 and rn in st.tainted_regs:
                        if self._min_sp_off < 0:
                            e_off_r = max(-_V9_MAX_FRAME_BYTES, self._min_sp_off)
                        else:
                            raise LiftError("stack_addr_escapes_to_mem")
                    if e_off_r is not None:
                        if (self._cur_call_rva, idx, e_off_r) not in self._escaped_calls:
                            self._escaped_calls.append((self._cur_call_rva, idx, e_off_r))
                        escaped_offsets_here.append(e_off_r)
                        if w_arg != 8:
                            raise LiftError("escaped_stk_partial_arg")
                    if rn in self._cur_stk_lo and w_arg > self._cur_stk_lo[rn]:
                        raise LiftError("stk_partial_upper_escape")
                    call_args.append(f"r_{rn}" if w_arg == 8 else f"static_cast<{UINT_TYPES[w_arg]}>(r_{rn})")
            else:
                stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (idx - 4) * 8
                w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                expr_s, e_off = self._collect_call_stk_arg(idx, stk_off, False, -1, st, w_arg=w_arg)
                if idx < 8:
                    int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                if e_off is not None:
                    escaped_offsets_here.append(e_off)
                    if w_arg != 8:
                        raise LiftError("escaped_stk_partial_arg")
                call_args.append(expr_s if w_arg == 8 else f"static_cast<{UINT_TYPES[w_arg]}>({expr_s})")

        call_ret_vote = "unused"
        if forced_ret_xmm is not None:
            ret_is_xmm = forced_ret_xmm
        elif not is_tail:
            # Widen lookahead from 28 -> 64 instructions
            bb_by_rva = {b.start_rva: b for b in self.blocks}
            cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
            pos_i = [x.address for x in cur_bb.insns].index(ins.address)
            bfs_q: deque[tuple[int, int, bool, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False, True)])
            visited_succs: set[tuple[int, bool, bool]] = set()
            steps = 0
            while bfs_q and steps < 64:
                b_start, s_idx, rax_ov, only_epi = bfs_q.popleft()
                bb_cur = bb_by_rva.get(b_start)
                if bb_cur is None:
                    continue
                stop_b = False
                for nxt in bb_cur.insns[s_idx:]:
                    steps += 1
                    if steps > 64:
                        stop_b = True
                        break
                    nm, nops = nxt.mnemonic, nxt.operands
                    if nm in ("call", "ret", "jmp"):
                        stop_b = True
                        break
                    x0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                    if x0:
                        is_z = (
                            nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                            and (
                                (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                                or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                            )
                        )
                        is_wo0 = (
                            is_z
                            or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                            or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                            or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                        )
                        ignore_false_op1 = (
                            nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                            and len(nops) >= 3
                            and nops[0].type == X86_OP_REG
                            and nops[1].type == X86_OP_REG
                            and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                        )
                        eff_x0 = [oi for oi in x0 if not (ignore_false_op1 and oi == 1)]
                        reads_x0 = (not is_z) and (any(oi > 0 for oi in eff_x0) or (0 in eff_x0 and not is_wo0))
                        if reads_x0:
                            call_ret_vote = "xmm0"
                            stop_b = True
                            break
                        if 0 in x0 and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                            stop_b = True
                            break
                    r0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"]
                    rm = any(o.type == X86_OP_MEM and (GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax" or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax") for o in nops)
                    is_zg = nm in ("xor", "sub") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg
                    if rm or (r0 and (any(oi > 0 for oi in r0) or (0 in r0 and nm not in _WRITE_ONLY_RAX_OPS and not nm.startswith("set") and not is_zg))):
                        if not rax_ov:
                            call_ret_vote = "rax"
                            stop_b = True
                            break
                    if 0 in r0:
                        rax_ov = True
                if not stop_b and call_ret_vote == "unused":
                    for sr in bb_cur.succs:
                        if sr in bb_by_rva and (sr, rax_ov, only_epi) not in visited_succs:
                            visited_succs.add((sr, rax_ov, only_epi))
                            bfs_q.append((sr, 0, rax_ov, only_epi))
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees) or (call_ret_vote == "xmm0")
        else:
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees)

        if not is_self:
            ni_cur = 0xCB000000 | int_wmask
            nx_cur = 0xCAFE0000 | xmm_mask
            if tgt_rva in self.ext_arg_masks:
                p_ni, p_nx = self.ext_arg_masks[tgt_rva]
                m_i = 0
                for a_k in range(8):
                    wa = (p_ni >> (a_k * 3)) & 7
                    wb = (ni_cur >> (a_k * 3)) & 7
                    if wa and wb:
                        m_i |= min(wa, wb) << (a_k * 3)
                    elif wa or wb:
                        m_i |= (wa or wb) << (a_k * 3)
                m_x = 0
                for x_k in range(4):
                    xa = (p_nx >> (x_k * 2)) & 3
                    xb = (nx_cur >> (x_k * 2)) & 3
                    if xa or xb:
                        m_x |= max(xa, xb) << (x_k * 2)
                self.ext_arg_masks[tgt_rva] = (0xCB000000 | m_i, 0xCAFE0000 | m_x)
            else:
                self.ext_arg_masks[tgt_rva] = (ni_cur, nx_cur)

        if is_self:
            fn_name = f"w64_sub_{self.rva:08x}"
            self._self_calls.append((tuple(pk_list), ret_is_xmm, is_tail))
            if not is_tail:
                self._has_non_tail_self_call = True
        else:
            fn_name = f"w64_ext_{tgt_rva:08x}"
            prev_st = self._ext_ret_state.get(tgt_rva)
            if not is_tail:
                self._ext_ret_state[tgt_rva] = "xmm0" if ret_is_xmm else self._ext_ret_state.get(tgt_rva, "rax")
            if tgt_rva in self._emitted_callee_ret_xmm and self._emitted_callee_ret_xmm[tgt_rva] != ret_is_xmm:
                if ret_is_xmm:
                    self.forced_xmm_callees.add(tgt_rva)
                    raise _RetryForceXmmCallee()
                ret_is_xmm = self._emitted_callee_ret_xmm[tgt_rva]
            self._emitted_callee_ret_xmm[tgt_rva] = ret_is_xmm
            self._ext_ret_votes[tgt_rva] = ret_is_xmm
            if tgt_rva in self.ext_callees:
                prev_pks, _ = self.ext_callees[tgt_rva]
                n_s = max(len(prev_pks), len(pk_list))
                merged_p: list[str] = []
                for k in range(n_s):
                    pa = prev_pks[k] if k < len(prev_pks) else None
                    pb = pk_list[k] if k < len(pk_list) else None
                    if pa is not None and pb is not None and pa != pb:
                        if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                            merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                        else:
                            raise LiftError("callee_param_conflict")
                    else:
                        merged_p.append(pa or pb or "u64")
                self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
            else:
                self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
            self._last_call_clobber_xmm0 = None
            return [f"return {fn_name}({', '.join(call_args)});"], ret_is_xmm

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            self._last_call_clobber_xmm0 = None
            self._cur_rax_unread = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = {fn_name}({', '.join(call_args)}); {w_ret} }}"], True
        self._last_call_clobber_xmm0 = tgt_rva if (not is_self and call_ret_vote != "rax") else None
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_xmm0_unread = False
        return [f"{{ const uint64_t {cname} = {fn_name}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def _infer_post_icall_ret_xmm(self, ins: Any, *, is_tail: bool) -> bool:
        """Widen post-icall XMM return lookahead from 28 -> 64 instructions."""
        if is_tail:
            return False
        bb_by_rva = {b.start_rva: b for b in self.blocks}
        cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
        pos_i = [x.address for x in cur_bb.insns].index(ins.address)
        bfs_q: deque[tuple[int, int, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False)])
        visited_succs: set[tuple[int, bool]] = set()
        steps = 0
        while bfs_q and steps < 64:
            b_start, start_idx, rax_ov = bfs_q.popleft()
            bb_cur = bb_by_rva.get(b_start)
            if bb_cur is None:
                continue
            stop_branch = False
            for nxt in bb_cur.insns[start_idx:]:
                steps += 1
                if steps > 64:
                    stop_branch = True
                    break
                nm, nops = nxt.mnemonic, nxt.operands
                if nm in ("call", "ret", "jmp"):
                    stop_branch = True
                    break
                xmm0_ops = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                if xmm0_ops:
                    is_z = (
                        nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                        and (
                            (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                            or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                        )
                    )
                    is_wo0 = (
                        is_z
                        or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                        or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                    )
                    ignore_false_op1 = (
                        nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                        and len(nops) >= 3
                        and nops[0].type == X86_OP_REG
                        and nops[1].type == X86_OP_REG
                        and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                    )
                    eff_xmm0 = [oi for oi in xmm0_ops if not (ignore_false_op1 and oi == 1)]
                    reads_xmm0 = (not is_z) and (any(oi > 0 for oi in eff_xmm0) or (0 in eff_xmm0 and not is_wo0))
                    if reads_xmm0:
                        return True
                    if 0 in xmm0_ops and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                        stop_branch = True
                        break
                r0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"]
                rm = any(o.type == X86_OP_MEM and (GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax" or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax") for o in nops)
                is_zg = nm in ("xor", "sub") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg
                if rm or (r0 and (any(oi > 0 for oi in r0) or (0 in r0 and nm not in _WRITE_ONLY_RAX_OPS and not nm.startswith("set") and not is_zg))):
                    if not rax_ov:
                        return False
                if 0 in r0:
                    rax_ov = True
            if not stop_branch:
                for sr in bb_cur.succs:
                    if sr in bb_by_rva and (sr, rax_ov) not in visited_succs:
                        visited_succs.add((sr, rax_ov))
                        bfs_q.append((sr, 0, rax_ov))
        return False

    def _emit_icall_or_tail_v8(self, ins: Any, *, is_tail: bool) -> list[str]:
        """Emit Win64 indirect/IAT call or tail jump with V9 tainted stack escape fallback."""
        st = self._cur_st
        assert st is not None
        ops = ins.operands
        if not ops:
            raise LiftError("bad_icall_no_ops")

        op0 = ops[0]
        tgt_e, tgt_c, _ = self._read_op_int(ins, op0, 8)
        if tgt_c in st.tainted_regs:
            raise LiftError("icall_tainted_target")

        iat_map = _get_pe_iat_map(self.pe)
        iat_sig: tuple[dict[int, str], list[int], list[int]] | None = None
        iat_ret_xmm = False
        ic_hint: dict[str, Any] = {"kind": "reg"}
        if op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RIP and op0.mem.index == 0:
            iat_rva = (ins.address - get_image_base()) + ins.size + int(op0.mem.disp)
            sl_g = self._alloc_icall_global_slot(iat_rva)
            ic_hint = {"kind": "global", "slot": sl_g}
            iat_name = iat_map.get(iat_rva)
            if iat_name is not None:
                fname = iat_name.split("!", 1)[1] if "!" in iat_name else iat_name
                if fname in _IAT_WIN64_SIGS:
                    iat_sig = _IAT_WIN64_SIGS[fname]
        elif op0.type == X86_OP_MEM:
            ic_hint = {
                "kind": "vtable",
                "slot": _vtable_slot_for_disp(int(op0.mem.disp)) if op0.mem.index == 0 else ICALL_FNPTR_SLOT_BASE,
            }
        elif op0.type == X86_OP_REG:
            self._icall_has_reg_call = True
            rc_t = GPR_TABLE.get(ins.reg_name(op0.reg), ("",))[0]
            if rc_t in self._reg_mem_origin:
                ic_hint["origin"] = self._reg_mem_origin[rc_t]
            if rc_t in st.arg_alias:
                ai_orig = st.arg_alias[rc_t]
                ic_hint["entry_arg"] = ai_orig
                self._icall_fnptr_args.add(ai_orig)

        site_i = len(self._icall_sites)
        ic_id = self._call_counter
        self._call_counter += 1
        tgt_var = f"ic_tgt_{ic_id}"
        fn_t = f"ic_fn_{ic_id}"

        c_types: list[str] = []
        c_exprs: list[str] = []
        escaped_offsets_here: list[int] = []
        uses_vec = False

        def _handle_reg_esc(rn_e: str, slot_e: int) -> None:
            e_off_r: int | None = None
            if rn_e in st.stk_alias:
                e_off_r = st.stk_alias[rn_e]
            elif rn_e in st.tainted_regs:
                if self._min_sp_off < 0:
                    e_off_r = max(-_V9_MAX_FRAME_BYTES, self._min_sp_off)
                else:
                    raise LiftError("stack_addr_escapes_to_mem")
            if e_off_r is not None:
                self._escaped_icalls.append((site_i, slot_e, e_off_r))
                escaped_offsets_here.append(e_off_r)

        if iat_sig is not None:
            _sk_i, ri_i, rx_i = iat_sig
            max_i = max(ri_i + rx_i) if (ri_i or rx_i) else -1
            for s in range(max_i + 1):
                if s < 4 and s in rx_i:
                    self._mark_xmm_read(ins, s, read_kind="copy")
                    uses_vec = True
                    c_types.append("__m128")
                    c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                elif s < 4:
                    rn = _ARG_GPR_ORDER_4[s]
                    if s in ri_i:
                        self._mark_gpr_read(ins, rn, s)
                        _handle_reg_esc(rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                        self._mark_gpr_read(ins, rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    else:
                        c_types.append("uint64_t")
                        c_exprs.append("0ULL")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)
        else:
            slot_mode: list[str] = []
            max_active = -1
            reg_esc_offs: list[int] = []
            for s in range(4):
                rn = _ARG_GPR_ORDER_4[s]
                if ((s in st.defined_xmms) and ((s in self._cur_xmm_unread) or (s >= 1 and rn not in st.defined_gprs))) or (
                    s in self._known_entry_xmm and rn not in st.defined_gprs
                ):
                    slot_mode.append("xmm")
                    max_active = s
                elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                    slot_mode.append("gpr")
                    max_active = s
                    if rn in st.stk_alias:
                        reg_esc_offs.append(st.stk_alias[rn])
                else:
                    slot_mode.append("pad")
            stk_slots_list: list[tuple[int, int]] = []
            all_esc_bases = set(reg_esc_offs) | set(st.stk_alias.values())
            for s in range(4, 12):
                stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                if (not is_tail or stk_off < 0) and stk_off < self.min_spill_entry_rel and not any(e <= stk_off < e + 64 for e in all_esc_bases) and self._is_stk_defined(stk_off, 8):
                    stk_slots_list.append((s, stk_off))
                else:
                    break
            max_total = max(max_active, stk_slots_list[-1][0] if stk_slots_list else -1)
            for s in range(max_total + 1):
                if s < 4:
                    md = slot_mode[s]
                    if md == "xmm":
                        self._mark_xmm_read(ins, s, read_kind="copy")
                        uses_vec = True
                        c_types.append("__m128")
                        c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                    elif md == "gpr":
                        rn = _ARG_GPR_ORDER_4[s]
                        if rn not in st.defined_gprs and rn not in st.clobbered_gprs:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                        else:
                            self._mark_gpr_read(ins, rn, s)
                        _handle_reg_esc(rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    else:
                        c_types.append("uint64_t")
                        c_exprs.append("0ULL")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)

        ret_is_xmm = iat_ret_xmm or self._infer_post_icall_ret_xmm(ins, is_tail=is_tail)
        ret_cpp = "__m128" if ret_is_xmm else "uint64_t"
        vcall_attr = "__vectorcall " if (uses_vec or ret_is_xmm) else ""
        sig_args_s = ", ".join(c_types) if c_types else "void"
        call_args_s = ", ".join(c_exprs)

        ic_ni_raw = 0
        ic_nx_raw = 0
        site_int_w: dict[int, int] = {}
        site_xmm_w: dict[int, int] = {}
        for s_idx, ct_s in enumerate(c_types):
            if ct_s == "__m128" and s_idx < 4:
                xw = self._cur_xmm_w.get(s_idx, 3)
                site_xmm_w[s_idx] = xw
                ic_nx_raw |= (3 if xw == 0 else xw) << (s_idx * 2)
            elif s_idx < 8:
                iw = 4
                if s_idx < 4 and c_exprs[s_idx] != "0ULL":
                    rn_s = _ARG_GPR_ORDER_4[s_idx]
                    gw_s = self._cur_gpr_w.get(rn_s, 8)
                    if gw_s == 1:
                        iw = 1
                    elif gw_s == 2:
                        iw = 2
                site_int_w[s_idx] = iw
                ic_ni_raw |= iw << (s_idx * 3)
        self._icall_sites.append({
            "hint": ic_hint,
            "ni": 0xCB000000 | ic_ni_raw,
            "nx": 0xCAFE0000 | ic_nx_raw,
            "int_w": site_int_w,
            "xmm_w": site_xmm_w,
        })
        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
            self._last_call_clobber_xmm0 = None
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = {ret_cpp}({vcall_attr}*)({sig_args_s}); "
                f"return reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); }}"
            ]

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._last_call_clobber_xmm0 = None
        cname = f"c_ret_{self._call_counter}"
        self._call_counter += 1
        if ret_is_xmm:
            self._cur_rax_unread = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = __m128({vcall_attr}*)({sig_args_s}); "
                f"const __m128 {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); {w_ret} }}"
            ]
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_xmm0_unread = False
        return [
            f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = uint64_t({vcall_attr}*)({sig_args_s}); "
            f"const uint64_t {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); r_rax = {cname}; }}"
        ]

    def _translate_simd(self, ins: Any) -> list[str]:
        mn = ins.mnemonic
        ops = ins.operands
        st = self._cur_st
        assert st is not None
        if mn in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq") and len(ops) == 4 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[3].type == X86_OP_IMM:
            di = XMM_TABLE.get(ins.reg_name(ops[0].reg))
            si = XMM_TABLE.get(ins.reg_name(ops[1].reg))
            if di is not None and si is not None and di == si and int(ops[3].imm) == 0 and si in st.clobbered_xmms and si not in st.defined_xmms:
                w_map = {"vpinsrb": (1, "_mm_insert_epi8", "uint8_t", "int"), "vpinsrw": (2, "_mm_insert_epi16", "uint16_t", "int"), "vpinsrd": (4, "_mm_insert_epi32", "uint32_t", "int"), "vpinsrq": (8, "_mm_insert_epi64", "uint64_t", "long long")}
                vw, fn_i, ut_i, ct_i = w_map[mn]
                v_e, _, _ = self._read_op_int(ins, ops[2], vw)
                self._mark_xmm_write(di)
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                return [self._write_xmm_stmt(di, f"{fn_i}(_mm_setzero_si128(), static_cast<{ct_i}>(static_cast<{ut_i}>({v_e})), 0)", is_vex=True)]
        if mn in ("phaddd", "vphaddd"):
            if len(ops) == 3 and ops[0].size == 32:
                di = YMM_TABLE[ins.reg_name(ops[0].reg)]
                a = self._read_op_ymm(ins, ops[1], "256")
                b = self._read_op_ymm(ins, ops[2], "256")
                self._mark_xmm_write(di)
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                return [self._write_ymm_stmt(di, f"_mm256_hadd_epi32({a}, {b})")]
            is_v = mn.startswith("v")
            di = XMM_TABLE[ins.reg_name(ops[0].reg)]
            a = self._read_op_xmm(ins, ops[1] if is_v else ops[0], "128")
            b = self._read_op_xmm(ins, ops[2] if is_v else ops[1], "128")
            self._mark_xmm_write(di)
            if di == 0:
                self._last_call_clobber_xmm0 = None
            return [self._write_xmm_stmt(di, f"_mm_hadd_epi32({a}, {b})", is_vex=is_v)]
        stmts = super()._translate_simd(ins)
        rw_pairs = _V9_COMM_FP_REWRITES.get(mn)
        if rw_pairs:
            out_rw: list[str] = []
            for ln in stmts:
                for old_s, new_s in rw_pairs:
                    if old_s in ln:
                        ln = ln.replace(old_s, new_s)
                out_rw.append(ln)
            return out_rw
        return stmts

    def _translate_insn(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        self._min_sp_off = min(self._min_sp_off, st.sp_off)
        ir = ins.address - get_image_base()
        m = ins.mnemonic
        ops = ins.operands

        # No-op cache prefetch / flush hints
        if m in ("prefetchw", "clwb", "pause", "prefetcht0", "prefetcht1", "prefetchnta"):
            return []

        # Jump-table switch lowering (`mov_rva` -> latch index, `add_rva` -> skip, `jmp_rva` -> switch)
        if ir in self._jtbl_by_mov:
            js = self._jtbl_by_mov[ir]
            si = int(js["site_idx"])
            idx_c = str(js["idx_canon"])
            tgt_c = str(js["tgt_canon"])
            idx_e, _, _, _ = self._gpr_read_expr(ins, idx_c)
            st.stk_alias.pop(tgt_c, None)
            st.arg_alias.pop(tgt_c, None)
            st.tainted_regs.discard(tgt_c)
            st.defined_gprs.discard(tgt_c)
            self._cur_gpr_w.pop(tgt_c, None)
            self._cur_stk_lo.pop(tgt_c, None)
            self._reg_mem_origin.pop(tgt_c, None)
            self._blk_const_rax = None
            return [f"jtbl_idx_{si} = static_cast<uint32_t>(static_cast<uint64_t>({idx_e}));"]

        if ir in self._jtbl_by_add:
            js = self._jtbl_by_add[ir]
            tgt_c = str(js["tgt_canon"])
            st.stk_alias.pop(tgt_c, None)
            st.arg_alias.pop(tgt_c, None)
            st.tainted_regs.discard(tgt_c)
            st.defined_gprs.discard(tgt_c)
            self._cur_gpr_w.pop(tgt_c, None)
            self._cur_stk_lo.pop(tgt_c, None)
            self._reg_mem_origin.pop(tgt_c, None)
            self._blk_const_rax = None
            return []

        if ir in self._jtbl_sites_by_jmp:
            js = self._jtbl_sites_by_jmp[ir]
            si = int(js["site_idx"])
            arm_by_idx = js["arm_by_idx"]
            out_sw = [f"switch (jtbl_idx_{si}) {{"]
            for ci, trva in enumerate(js["targets"]):
                self.referenced_labels.add(trva)
                arm_slot = arm_by_idx[ci]
                out_sw.append(f"  case {ci}U: {{ __JTBL_ARM_{arm_slot}__ goto bb_{trva:08x}; }}")
            out_sw.append("  default: __builtin_trap();")
            out_sw.append("}")
            self._blk_const_rax = None
            self._last_call_clobber_xmm0 = None
            return out_sw

        # Preserve _blk_const_rax across `call __chkstk` (V8 line 1229 wiped it!)
        if m == "call" and ops and ops[0].type == X86_OP_IMM:
            if self.pe.rip_target(ins) == next(iter(get_chkstk_rvas()), -1):
                return []

        # Dynamic `sub rsp, rax` after `mov eax, imm; call __chkstk` up to 256 KiB
        if (
            m == "sub"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
            and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rax"
            and self._blk_const_rax is not None
            and 0 < self._blk_const_rax <= _V9_MAX_FRAME_BYTES
        ):
            delta = self._blk_const_rax
            st.sp_off -= delta
            st.stk_alias["rsp"] = st.sp_off
            st.tainted_regs.discard("rsp")
            st.defined_gprs.add("rsp")
            self._blk_const_rax = None
            self._min_sp_off = min(self._min_sp_off, st.sp_off)
            self._note_stk_access(st.sp_off, 8)
            return []

        # Narrow `u8`/`u16` return (`al`/`ax` written via partial reg after stack/scalar tracking)
        if m == "ret":
            use_xmm0 = (0 in st.defined_xmms) and (
                ("rax" not in st.defined_gprs)
                or (self._cur_xmm0_unread and not self._cur_rax_unread)
            )
            if not use_xmm0 and self._cur_stk_lo.get("rax") in (1, 2):
                self._ret_widths_seen.add(self._cur_stk_lo["rax"])
                self._cur_stk_lo.pop("rax", None)

        # Widen stack-alias tracking bounds from -65536 to -262144 for `lea` and `add`/`sub`
        lea_stk_off: tuple[str, int] | None = None
        if m == "lea" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8 and ops[1].type == X86_OP_MEM:
            if ops[1].mem.segment == 0 and ops[1].mem.base != 0 and ops[1].mem.base != X86_REG_RIP and ops[1].mem.index == 0:
                bcanon = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
                if bcanon in st.stk_alias:
                    dcanon = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
                    cand = st.stk_alias[bcanon] + int(ops[1].mem.disp)
                    if -_V9_MAX_FRAME_BYTES <= cand < -65536:
                        lea_stk_off = (dcanon, cand)

        add_stk_off: tuple[str, int] | None = None
        if m in ("add", "sub") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[0].size == 8 and ops[1].type == X86_OP_IMM:
            dcanon = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if dcanon != "rsp" and dcanon in st.stk_alias:
                s_imm = _sext64(ops[1].imm, 64)
                if s_imm >= (1 << 63):
                    s_imm -= (1 << 64)
                cand = st.stk_alias[dcanon] + (s_imm if m == "add" else -s_imm)
                if -_V9_MAX_FRAME_BYTES <= cand < -65536:
                    add_stk_off = (dcanon, cand)

        saved_const_rax = self._blk_const_rax
        writes_rax = (
            (m == "call" and not (ops and ops[0].type == X86_OP_IMM and self.pe.rip_target(ins) == next(iter(get_chkstk_rvas()), -1)))
            or (
                m not in ("push", "cmp", "test", "bt", "nop", "endbr64", "vmovaps", "movaps", "vmovups", "movups", "ret", "jmp")
                and m not in JCC_MAP
                and bool(ops)
                and ops[0].type == X86_OP_REG
                and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax"
            )
        )

        # Call base translator (NOTE: if `m == "ret"`, _cur_stk_lo["rax"] in (1,2) was already popped above)
        mo_fma = _V9_FMA3_RE.match(m) if (m in FMA_MNEMS and len(ops) == 3) else None
        if mo_fma is not None:
            f_op, f_ord, f_suf = mo_fma.groups()
            is_ymm = any(o.type == X86_OP_REG and ins.reg_name(o.reg) in YMM_TABLE for o in ops)
            rtable = YMM_TABLE if is_ymm else XMM_TABLE
            di = rtable[ins.reg_name(ops[0].reg)]
            lk = "32" if f_suf == "ss" else ("64" if f_suf == "sd" else "128")

            def _rv_v9(op: Any, l128: str) -> str:
                if is_ymm:
                    l256 = {"128": "256", "b32": "b32", "b64": "b64", "b128": "b128"}[l128]
                    return self._read_op_ymm(ins, op, l256)
                return self._read_op_xmm(ins, op, l128)

            ed = _rv_v9(ops[0], "128")
            eb = _rv_v9(ops[1], lk if (ops[1].type == X86_OP_MEM and not is_ymm) else "128")
            ec = _rv_v9(ops[2], lk)
            is_pd = f_suf in ("pd", "sd")
            to_fn = ("as_pd256" if is_pd else "as_ps256") if is_ymm else ("as_pd" if is_pd else "as_ps")
            fr_fn = ("from_pd256" if is_pd else "from_ps256") if is_ymm else ("from_pd" if is_pd else "from_ps")
            ysuf = "256" if is_ymm else ""
            core = (
                f"x64match::phase5_v9::{f_op}{f_ord}{ysuf}_{f_suf}("
                f"x64match::phase5_dag::{to_fn}({ed}), "
                f"x64match::phase5_dag::{to_fn}({eb}), "
                f"x64match::phase5_dag::{to_fn}({ec}))"
            )
            w_stmt = (
                self._write_ymm_stmt(di, f"x64match::phase5_dag::{fr_fn}({core})")
                if is_ymm
                else self._write_xmm_stmt(di, f"x64match::phase5_dag::{fr_fn}({core})", is_vex=True)
            )
            self._cur_xmm_w[di] = 1 if f_suf == "ss" else (2 if f_suf == "sd" else 3)
            if di == 0:
                self._last_call_clobber_xmm0 = None
            if saved_const_rax is not None:
                self._blk_const_rax = saved_const_rax
            self._update_unread_flags(ins)
            self._min_sp_off = min(self._min_sp_off, st.sp_off)
            return [w_stmt]

        stmts = super()._translate_insn(ins)

        # Update XMM scalar/packed width tracking for indirect call ABI matching
        if m == "call" and not (ops and ops[0].type == X86_OP_IMM and self.pe.rip_target(ins) == next(iter(get_chkstk_rvas()), -1)):
            for kx in range(6):
                self._cur_xmm_w.pop(kx, None)
            self._cur_xmm_w[0] = 3
        elif m in _V9_VEC_REG_COPY_MNEMS and len(ops) == 2 and ops[0].type == X86_OP_REG:
            rn0 = ins.reg_name(ops[0].reg)
            di = XMM_TABLE.get(rn0, YMM_TABLE.get(rn0))
            if di is not None:
                if ops[1].type == X86_OP_REG:
                    rn1 = ins.reg_name(ops[1].reg)
                    si = XMM_TABLE.get(rn1, YMM_TABLE.get(rn1))
                    self._cur_xmm_w[di] = self._cur_xmm_w.get(si, 3) if si is not None else 3
                else:
                    self._cur_xmm_w[di] = 3
        elif (
            m not in ("ret", "jmp", "call", "nop", "endbr64", "ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd")
            and m not in JCC_MAP
            and ops
            and ops[0].type == X86_OP_REG
        ):
            rn0 = ins.reg_name(ops[0].reg)
            di = XMM_TABLE.get(rn0, YMM_TABLE.get(rn0))
            if di is not None:
                is_xmm_zero = (
                    m in _V9_ZERO_IDIOM_MNEMS
                    and (
                        (len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg)
                        or (len(ops) == 3 and ops[1].type == X86_OP_REG and ops[2].type == X86_OP_REG and ops[1].reg == ops[2].reg)
                    )
                )
                if is_xmm_zero:
                    self._cur_xmm_w[di] = 0
                elif m in ("vmovss", "vmovsd") and len(ops) == 3 and ops[1].type == X86_OP_REG:
                    si = XMM_TABLE.get(ins.reg_name(ops[1].reg))
                    if si is not None and self._cur_xmm_w.get(si, 0) == 3:
                        self._cur_xmm_w[di] = 3
                    else:
                        self._cur_xmm_w[di] = 1 if m == "vmovss" else 2
                elif m in _V9_SCALAR_SS_WRITES or (m in FMA_MNEMS and m.endswith("ss")):
                    self._cur_xmm_w[di] = 1
                elif m in _V9_SCALAR_SD_WRITES or (m in FMA_MNEMS and m.endswith("sd")):
                    self._cur_xmm_w[di] = 2
                else:
                    self._cur_xmm_w[di] = 3

        # Re-seed/preserve `_blk_const_rax` for `mov eax/rax, imm` and non-rax prologue instructions
        if m in ("mov", "movabs") and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_IMM:
            if GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax" and ops[0].size in (4, 8):
                imm_v = int(ops[1].imm) & (0xFFFFFFFF if ops[0].size == 4 else 0xFFFFFFFFFFFFFFFF)
                if 0 < imm_v <= _V9_MAX_FRAME_BYTES:
                    self._blk_const_rax = imm_v
        elif (not writes_rax) and saved_const_rax is not None and m not in ("ret", "jmp") and m not in JCC_MAP:
            self._blk_const_rax = saved_const_rax

        if lea_stk_off is not None:
            st.stk_alias[lea_stk_off[0]] = lea_stk_off[1]
            st.arg_alias.pop(lea_stk_off[0], None)
            st.tainted_regs.add(lea_stk_off[0])
            st.defined_gprs.add(lea_stk_off[0])
            self._cur_gpr_w[lea_stk_off[0]] = 8
            self._cur_stk_lo.pop(lea_stk_off[0], None)
        if add_stk_off is not None:
            st.stk_alias[add_stk_off[0]] = add_stk_off[1]
            self._cur_gpr_w[add_stk_off[0]] = 8
            self._cur_stk_lo.pop(add_stk_off[0], None)

        # Clear `_last_call_clobber_xmm0` on any instruction writing xmm0/ymm0
        if (
            m not in ("ret", "jmp", "call", "nop", "endbr64", "ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd")
            and m not in JCC_MAP
            and ops
            and ops[0].type == X86_OP_REG
        ):
            rn0 = ins.reg_name(ops[0].reg)
            if XMM_TABLE.get(rn0, YMM_TABLE.get(rn0)) == 0:
                self._last_call_clobber_xmm0 = None

        self._min_sp_off = min(self._min_sp_off, st.sp_off)
        return stmts

    def translate_v9_func(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        """Fixed-point V9 CFG+Switch translation with 256 KiB stack & corrected `stack_reloc`."""
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        def _merge_slo_dicts(dicts: list[dict[str, int]]) -> dict[str, int]:
            out_s: dict[str, int] = {}
            for d in dicts:
                for k_s, v_s in d.items():
                    out_s[k_s] = min(out_s[k_s], v_s) if k_s in out_s else v_s
            return out_s

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        edge_gpr_w: dict[tuple[int, int], dict[str, int]] = {
            (-1, self.rva): {"rcx": 8, "rdx": 8, "r8": 8, "r9": 8, "rsp": 8}
        }
        edge_stk_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_stk_lo: dict[tuple[int, int], dict[str, int]] = {(-1, self.rva): {}}
        edge_xmm_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_rl: dict[tuple[int, int], tuple[bool, bool, tuple[int, ...]]] = {(-1, self.rva): (False, False, ())}
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}
        final_merged_in_w: dict[int, tuple[dict[str, int], dict[int, int], dict[str, int], dict[int, int], bool, bool, set[int]]] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(32):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            cur_merged_in_w: dict[int, tuple[dict[str, int], dict[int, int], dict[str, int], dict[int, int], bool, bool, set[int]]] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                in_gw_list: list[dict[str, int]] = []
                in_sw_list: list[dict[int, int]] = []
                in_slo_list: list[dict[str, int]] = []
                in_xw_list: list[dict[int, int]] = []
                in_rl_list: list[tuple[bool, bool, tuple[int, ...]]] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                    in_gw_list.append(edge_gpr_w[(-1, self.rva)])
                    in_sw_list.append(edge_stk_w[(-1, self.rva)])
                    in_slo_list.append(edge_stk_lo[(-1, self.rva)])
                    in_xw_list.append(edge_xmm_w[(-1, self.rva)])
                    in_rl_list.append(edge_rl[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                        in_gw_list.append(edge_gpr_w[(p, bb.start_rva)])
                        in_sw_list.append(edge_stk_w[(p, bb.start_rva)])
                        in_slo_list.append(edge_stk_lo[(p, bb.start_rva)])
                        in_xw_list.append(edge_xmm_w[(p, bb.start_rva)])
                        in_rl_list.append(edge_rl[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("cfg_sp_drift") from exc
                    raise
                merged_gw = _merge_w_dicts(in_gw_list)
                merged_sw = _merge_w_dicts(in_sw_list)
                merged_slo = _merge_slo_dicts(in_slo_list)
                merged_xw = _merge_xmm_w_dicts(in_xw_list)
                merged_rax_unr = any(r for r, _, _ in in_rl_list)
                merged_xmm_unr = all(x for _, x, _ in in_rl_list)
                merged_xunr = set(in_rl_list[0][2])
                for _, _, xs in in_rl_list[1:]:
                    merged_xunr &= set(xs)
                merged_xunr &= merged.defined_xmms
                xunr_tup = tuple(sorted(merged_xunr))
                sig = _state_sig(merged) + (
                    tuple(sorted(merged_gw.items())),
                    tuple(sorted(merged_sw.items())),
                    tuple(sorted(merged_slo.items())),
                    tuple(sorted(merged_xw.items())),
                    merged_rax_unr,
                    merged_xmm_unr,
                    xunr_tup,
                )
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                cur_merged_in_w[bb.start_rva] = (dict(merged_gw), dict(merged_sw), dict(merged_slo), dict(merged_xw), merged_rax_unr, merged_xmm_unr, set(merged_xunr))
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                self._cur_gpr_w = dict(merged_gw)
                self._cur_stk_w = dict(merged_sw)
                self._cur_stk_lo = dict(merged_slo)
                self._cur_xmm_w = dict(merged_xw)
                self._cur_rax_unread = merged_rax_unr
                self._cur_xmm0_unread = merged_xmm_unr
                self._cur_xmm_unread = set(merged_xunr)
                self._blk_const_rax = None
                self._last_call_clobber_xmm0 = None
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    new_rl = (self._cur_rax_unread, self._cur_xmm0_unread, tuple(sorted(self._cur_xmm_unread)))
                    new_w_sig = (
                        tuple(sorted(self._cur_gpr_w.items())),
                        tuple(sorted(self._cur_stk_w.items())),
                        tuple(sorted(self._cur_stk_lo.items())),
                        tuple(sorted(self._cur_xmm_w.items())),
                        new_rl,
                    )
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        old_w_sig = (
                            tuple(sorted(edge_gpr_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_lo.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_xmm_w.get((bb.start_rva, srva), {}).items())),
                            edge_rl.get((bb.start_rva, srva), (False, False, ())),
                        )
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es) or old_w_sig != new_w_sig:
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                        edge_gpr_w[(bb.start_rva, srva)] = dict(self._cur_gpr_w)
                        edge_stk_w[(bb.start_rva, srva)] = dict(self._cur_stk_w)
                        edge_stk_lo[(bb.start_rva, srva)] = dict(self._cur_stk_lo)
                        edge_xmm_w[(bb.start_rva, srva)] = dict(self._cur_xmm_w)
                        edge_rl[(bb.start_rva, srva)] = new_rl
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            final_merged_in_w = cur_merged_in_w
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        for bb in sorted(self.blocks, key=lambda b: b.start_rva):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            gw_bb, sw_bb, slo_bb, xw_bb, rax_unr_bb, xmm_unr_bb, xunr_bb = final_merged_in_w[bb.start_rva]
            self._cur_gpr_w = dict(gw_bb)
            self._cur_stk_w = dict(sw_bb)
            self._cur_stk_lo = dict(slo_bb)
            self._cur_xmm_w = dict(xw_bb)
            self._cur_rax_unread = rax_unr_bb
            self._cur_xmm0_unread = xmm_unr_bb
            self._cur_xmm_unread = set(xunr_bb)
            self._blk_const_rax = None
            self._last_call_clobber_xmm0 = None
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            self._block_stmts.append((bb.start_rva, stmts))
            if not bb.succs and bb.start_rva not in self.trap_exit_rvas:
                if self._cur_st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_exit")

        self.deref_args = pass1_deref
        self.cmp_arg_imms = pass1_cmp_arg
        self.cmp_mem_imms = pass1_cmp_mem
        self.cmp_other_imms = pass1_cmp_other

        mixed_slots = set(self.entry_gpr_slots) & set(self.entry_xmm_slots)
        if mixed_slots:
            if not (self._hard_entry_gpr_slots & set(self.entry_xmm_slots)) and not (mixed_slots <= self._known_entry_xmm):
                raise _RetryEntryXmm(set(self.entry_xmm_slots))
            raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    resolved_entry_xmm[xi] = "f128"

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        if "xmm0" in self._ret_kinds_seen:
            ret_kind = "xmm0_bits"
        elif self._ret_kinds_seen == {"none"} or (self._has_uninit_rax_ret and not self._has_non_tail_self_call):
            ret_kind = "void"
        elif self._ret_widths_seen:
            min_rw = min(self._ret_widths_seen)
            ret_kind = "u8" if min_rw == 1 else ("u16" if min_rw == 2 else "u64")
        else:
            ret_kind = "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        if max_slot >= 16:
            raise LiftError("stack_arg_deep")
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        if self._self_calls:
            want_rx = (ret_kind == "xmm0_bits")
            if self._known_self_sig is None:
                need_retry = any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls)
                if need_retry:
                    raise _RetrySelfSig(param_kinds, want_rx)
            else:
                if any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls):
                    raise LiftError("self_rec_sig_mismatch")

        if self._has_indexed_stk and self._min_sp_off < 0:
            self._note_stk_access(self._min_sp_off, -self._min_sp_off)

        all_esc = list(self._escaped_calls) + [(self.rva, ai, e) for _si, ai, e in self._escaped_icalls]
        for _cr, _ai, e_off in all_esc:
            hi_lim = min(0, e_off + 512)
            if self.min_spill_entry_rel > e_off and self.min_spill_entry_rel < hi_lim:
                hi_lim = self.min_spill_entry_rel
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)
        if frame_bytes > _V9_MAX_FRAME_BYTES:
            raise LiftError("frame_too_large")

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        if all_esc:
            min_e_off = min(e for _cr, _ai, e in all_esc)
            max_e_off = max(e for _cr, _ai, e in all_esc)
            if min_e_off < -_V9_MAX_FRAME_BYTES:
                raise LiftError("stack_escape_frame_too_large")
            # BUGFIX vs V8: `< min_spill_entry_rel` (not `<= min_spill_entry_rel - 4`) + `max(1, ...)`
            snap_frame_hi = (
                self.min_spill_entry_rel
                if (self.min_spill_entry_rel < 0 and max_e_off < self.min_spill_entry_rel)
                else 0
            )
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(2048, max(1, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                if cr == self.rva:
                    continue
                wlen = min(64, max(1, snap_frame_hi - e_off))
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        iat_map = _get_pe_iat_map(self.pe)
        for site in self._icall_sites:
            h = site["hint"]
            if h["kind"] == "reg":
                origin = h.get("origin")
                if isinstance(origin, str) and origin.startswith("rip:"):
                    gr = int(origin.split(":", 1)[1], 16)
                    if gr in iat_map or (0 <= gr < 0x10000000):
                        h["slot"] = self._alloc_icall_global_slot(gr)
                elif isinstance(origin, str):
                    m_mem = re.match(r"^mem:[a-z0-9]+\+0x([0-9a-f]+)$", origin)
                    if m_mem:
                        disp = int(m_mem.group(1), 16)
                        if 0 <= disp < 4096 and (disp & 7) == 0:
                            h["slot"] = _vtable_slot_for_disp(disp)
                            h["extra_slots"] = [ICALL_FNPTR_SLOT_BASE]
                if "slot" not in h:
                    h["slot"] = (ICALL_FNPTR_SLOT_BASE + (int(h["entry_arg"]) % 8)) if "entry_arg" in h else ICALL_FNPTR_SLOT_BASE
            elif "slot" not in h:
                h["slot"] = ICALL_FNPTR_SLOT_BASE

        icall_out_masks: dict[int, tuple[int, int]] = {}
        snap_hi_ic = snap_frame_hi if all_esc else (self.min_spill_entry_rel if self.min_spill_entry_rel < 0 else 0)
        for site_i, ai, e_off in self._escaped_icalls:
            h_site = self._icall_sites[site_i]["hint"]
            wlen = min(64, max(1, snap_hi_ic - e_off))
            for slot in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                prev_m, prev_l = icall_out_masks.get(slot, (0, wlen))
                icall_out_masks[slot] = (prev_m | (1 << ai), min(prev_l, wlen))

        slot_iw: dict[int, dict[int, list[int]]] = {}
        slot_xw: dict[int, dict[int, list[int]]] = {}
        all_ic_slots: set[int] = set()
        for site in self._icall_sites:
            h_site = site["hint"]
            site_iw = site.get("int_w", {})
            site_xw = site.get("xmm_w", {})
            for sl in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                all_ic_slots.add(sl)
                iw_map = slot_iw.setdefault(sl, {})
                for s_idx, w_val in site_iw.items():
                    iw_map.setdefault(int(s_idx), []).append(int(w_val))
                xw_map = slot_xw.setdefault(sl, {})
                for s_idx, w_val in site_xw.items():
                    xw_map.setdefault(int(s_idx), []).append(int(w_val))

        slot_arities: dict[int, tuple[int, int]] = {}
        for sl in sorted(all_ic_slots):
            ni_final = 0xCB000000
            for s_idx, vals in slot_iw.get(sl, {}).items():
                ni_final |= (min(vals) << (s_idx * 3))
            nx_final = 0xCAFE0000
            for s_idx, vals in slot_xw.get(sl, {}).items():
                w_m = _join_xmm_w(vals)
                w_final = 3 if w_m == 0 else w_m
                nx_final |= (w_final << (s_idx * 2))
            slot_arities[sl] = (ni_final, nx_final)

        self._icall_meta = {
            "slot_arities": {str(sl): [int(v[0]), int(v[1])] for sl, v in sorted(slot_arities.items())},
            "icall_out_masks": {str(sl): [int(m), int(w)] for sl, (m, w) in sorted(icall_out_masks.items())},
            "icall_globals": sorted(self._icall_globals),
            "icall_global_slots": [[int(gr), int(sl)] for gr, sl in sorted(self._icall_global_slots.items())],
            "icall_fnptr_args": sorted(self._icall_fnptr_args),
            "has_reg_call": bool(self._icall_has_reg_call),
            "has_icall": bool(self._icall_sites),
            "site_count": len(self._icall_sites),
        }

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(set(self.used_xmms) | set(self.used_ymms)),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        setattr(df, "_v8_uninit_stk_relax", bool(self._used_uninit_stk_relax))
        return df, self.loop_scc_groups


# --- from phase5_cfg_v10_lifter.py:_V10Translator ---
class _V10Translator(_V9Translator):
    """V10 translator fixing `__chkstk` arity, `s4+` tailcall forwarding, `mov/and/lea rsp`, and `jcc_oob` tailcalls."""

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        if tgt_rva != self.rva:
            self.arity_cache[("v8", tgt_rva)] = inspect_callee_arity_v10(self.pe, tgt_rva, self.arity_cache)
        return super()._emit_call_or_tail(ins, tgt_rva, is_tail=is_tail)

    def _collect_call_stk_arg(
        self,
        idx: int,
        stk_off: int,
        is_icall: bool,
        site_i: int,
        st: _BlockFlowState,
        w_arg: int = 8,
    ) -> tuple[str, int | None]:
        chk_w = min(8, max(1, w_arg))
        if (
            not self._is_stk_defined(stk_off, chk_w)
            and stk_off >= 0x28
            and (stk_off - 0x28) % 8 == 0
            and stk_off + chk_w <= 0x100
        ):
            in_idx = 4 + (stk_off - 0x28) // 8
            if in_idx >= 16:
                raise LiftError("stack_arg_deep")
            self.entry_stk_slots.add(stk_off)
            self._note_stk_access(stk_off, 8)
            self._write_stk_defined(stk_off, 8, False)
            self.used_gprs.add("rsp")
            ut = UINT_TYPES.get(chk_w, "uint64_t")
            expr = f"x64match::phase5_dag::read_mem<{ut}>((stk_base + static_cast<uint64_t>(static_cast<int64_t>({stk_off}LL) - FRAME_LO)))"
            return expr, None
        return super()._collect_call_stk_arg(idx, stk_off, is_icall, site_i, st, w_arg=w_arg)

    def _translate_insn(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        m = ins.mnemonic
        ops = ins.operands

        # 1. `mov dst, rsp` (`read_rsp_direct`)
        if (
            m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and ops[1].type == X86_OP_REG
            and GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0] == "rsp"
        ):
            dc = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
            if dc == "rsp":
                return []
            self.used_gprs.add("rsp")
            self._note_stk_access(st.sp_off, 8)
            st.stk_alias[dc] = st.sp_off
            st.arg_alias.pop(dc, None)
            st.tainted_regs.add(dc)
            self._mark_gpr_write(dc)
            self._cur_gpr_w[dc] = 8
            self._cur_stk_lo.pop(dc, None)
            if dc == "rax":
                self._blk_const_rax = None
                self._cur_rax_unread = False
            self._min_sp_off = min(self._min_sp_off, st.sp_off)
            return [f"r_{dc} = (stk_base + static_cast<uint64_t>(static_cast<int64_t>({st.sp_off}LL) - FRAME_LO));"]

        # 1b. `mov rsp, src` stack pointer restore
        if (
            m in ("mov", "movabs")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
            and ops[1].type == X86_OP_REG
            and ops[1].size == 8
        ):
            scanon = GPR_TABLE.get(ins.reg_name(ops[1].reg), ("",))[0]
            if scanon == "rsp":
                return []
            if scanon in st.stk_alias:
                new_sp = st.stk_alias[scanon]
                if new_sp < -_V9_MAX_FRAME_BYTES or new_sp > 0x100:
                    raise LiftError("stk_out_of_range")
                st.sp_off = new_sp
                st.stk_alias["rsp"] = new_sp
                st.tainted_regs.discard("rsp")
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                return []

        # 2. Static `and rsp, -16/-32/-64` alignment (matches sandbox entry RSP0 % 64 == 8)
        if (
            m == "and"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
            and ops[1].type == X86_OP_IMM
        ):
            s_imm = int(ops[1].imm)
            if s_imm >= (1 << 63):
                s_imm -= (1 << 64)
            if s_imm in (-16, -32, -64):
                new_sp = ((8 + st.sp_off) & s_imm) - 8
                if new_sp < -_V9_MAX_FRAME_BYTES:
                    raise LiftError("dynamic_sp")
                st.sp_off = new_sp
                st.stk_alias["rsp"] = new_sp
                st.tainted_regs.discard("rsp")
                self._mark_flags_write()
                self._update_unread_flags(ins)
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                self._note_stk_access(st.sp_off, 8)
                return []

        # 3. `lea rsp, [base + disp]` epilogue / stack pointer restore
        if (
            m == "lea"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rsp"
            and ops[1].type == X86_OP_MEM
            and ops[1].mem.segment == 0
            and ops[1].mem.base != 0
            and ops[1].mem.base != X86_REG_RIP
            and ops[1].mem.index == 0
        ):
            bcanon = GPR_TABLE.get(ins.reg_name(ops[1].mem.base), ("",))[0]
            if bcanon in st.stk_alias:
                new_sp = st.stk_alias[bcanon] + int(ops[1].mem.disp)
                if new_sp < -_V9_MAX_FRAME_BYTES or new_sp > 0x100:
                    raise LiftError("stk_out_of_range")
                st.sp_off = new_sp
                st.stk_alias["rsp"] = new_sp
                st.tainted_regs.discard("rsp")
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                return []

        # 3b. `sbb reg, reg` depends ONLY on CF (bit-exact `sbb_flags(0, 0, fl.cf, res)`), never prior `reg`
        if (
            m == "sbb"
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ops[0].reg == ops[1].reg
        ):
            w = ops[0].size
            ut = UINT_TYPES[w]
            self._mark_flags_read(ins)
            self._mark_flags_write()
            wstmt = self._write_op_int(ins, ops[0], w, "res", res_tainted=False)
            return [f"{{ {ut} res = 0; fl = x64match::phase5_dag::sbb_flags<{ut}>(0, 0, fl.cf, res); {wstmt} }}"]

        # 4. External conditional tailcall (`jcc external_func`) preserving fallthrough state
        if m in JCC_MAP:
            tgt = self.pe.rip_target(ins)
            if tgt is not None and not (self.rva <= tgt < self.rva + self.sz):
                if st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_jcc_tail")
                self._mark_flags_read(ins)
                self.branch_count += 1
                cond_s = self._cc_expr(JCC_MAP[m])
                saved_st = _clone_flow_state(st)
                saved_gw = dict(self._cur_gpr_w)
                saved_sw = dict(self._cur_stk_w)
                saved_slo = dict(self._cur_stk_lo)
                saved_xw = dict(self._cur_xmm_w)
                saved_ru = self._cur_rax_unread
                saved_xu = self._cur_xmm0_unread
                saved_xus = set(self._cur_xmm_unread)
                saved_brax = self._blk_const_rax
                saved_lxmm = self._last_call_clobber_xmm0
                tail_stmts, _ = self._emit_call_or_tail(ins, tgt, is_tail=True)
                self._cur_st = saved_st
                self._cur_gpr_w = saved_gw
                self._cur_stk_w = saved_sw
                self._cur_stk_lo = saved_slo
                self._cur_xmm_w = saved_xw
                self._cur_rax_unread = saved_ru
                self._cur_xmm0_unread = saved_xu
                self._cur_xmm_unread = saved_xus
                self._blk_const_rax = saved_brax
                self._last_call_clobber_xmm0 = saved_lxmm
                return [f"if ({cond_s}) {{ {' '.join(tail_stmts)} }}"]

        return super()._translate_insn(ins)


# --- from phase5_cfg_v12_lifter.py:_V11Translator ---
class _V11Translator(_V10Translator):
    """V11 translator fixing arity cache collision, internal-jmp lookahead, xmm0/rax ret, push rax, and 8/16b div."""

    def __init__(
        self,
        pe: PeContext,
        rva: int,
        sz: int,
        blocks: list[BasicBlock],
        arity_cache: dict[Any, Any],
        loop_scc_groups: list[list[int]],
        trap_exit_rvas: set[int],
        *,
        forced_xmm_callees: set[int] | None = None,
        forced_xmm_icalls: set[int] | None = None,
        known_self_sig: tuple[list[str], bool] | None = None,
        known_entry_xmm: set[int] | None = None,
        jtbl_sites_by_jmp: dict[int, dict[str, Any]] | None = None,
        raw_fp_intrinsics: bool = True,
    ):
        self.raw_fp_intrinsics: bool = raw_fp_intrinsics
        self.forced_xmm_icalls: set[int] = set(forced_xmm_icalls or ())
        self._last_icall_clobber_xmm0: int | None = None
        self._cur_rax_from_unused_call: bool = False
        self._non_tail_rax_ret: bool = False
        self._tail_direct_rax_callees: set[int] = set()
        self._tail_icall_rax_sites: set[int] = set()
        self._uninit_push_offs: set[int] = set()
        self._last_ret_reg_written: str | None = None
        self._any_xmm0_written: bool = False
        super().__init__(
            pe, rva, sz, blocks, arity_cache, loop_scc_groups, trap_exit_rvas,
            forced_xmm_callees=forced_xmm_callees,
            known_self_sig=known_self_sig,
            known_entry_xmm=known_entry_xmm,
            jtbl_sites_by_jmp=jtbl_sites_by_jmp,
        )

    def _reset_codegen_state(self) -> None:
        super()._reset_codegen_state()
        self._last_icall_clobber_xmm0 = None
        self._cur_rax_from_unused_call = False
        self._non_tail_rax_ret = False
        self._tail_direct_rax_callees = set()
        self._tail_icall_rax_sites = set()
        self._uninit_push_offs = set()
        self._last_ret_reg_written = None
        self._any_xmm0_written = False

    def _mark_gpr_write(self, canon: str) -> None:
        super()._mark_gpr_write(canon)
        if canon == "rax":
            self._cur_rax_from_unused_call = False
            self._last_ret_reg_written = "rax"

    def _mark_xmm_write(self, xi: int, *, preserve_arg_alias: bool = False) -> None:
        super()._mark_xmm_write(xi, preserve_arg_alias=preserve_arg_alias)
        if xi < 4:
            self._cur_xmm_unread.add(xi)
        if xi == 0:
            self._cur_xmm0_unread = True
            self._any_xmm0_written = True
            self._last_ret_reg_written = "xmm0"

    def _update_xmm_unread(self, ins: Any) -> None:
        super()._update_xmm_unread(ins)
        self._cur_xmm0_unread = (0 in self._cur_xmm_unread)

    def _mark_xmm_read(
        self,
        ins: Any,
        xi: int,
        *,
        allow_uninit_save: bool = False,
        read_kind: str | None = None,
    ) -> None:
        try:
            super()._mark_xmm_read(ins, xi, allow_uninit_save=allow_uninit_save, read_kind=read_kind)
        except LiftError as exc:
            if xi == 0 and str(exc).startswith("read_clobbered_xmm:xmm0"):
                if self._last_call_clobber_xmm0 is not None and self._last_call_clobber_xmm0 not in self.forced_xmm_callees:
                    self.forced_xmm_callees.add(self._last_call_clobber_xmm0)
                    raise _RetryForceXmmCallee() from exc
                if self._last_icall_clobber_xmm0 is not None and self._last_icall_clobber_xmm0 not in self.forced_xmm_icalls:
                    self.forced_xmm_icalls.add(self._last_icall_clobber_xmm0)
                    raise _RetryForceXmmCallee() from exc
            raise

    def _post_call_ret_vote_v11(self, ins: Any, *, is_tail: bool) -> str:
        """BFS lookahead across internal jumps (up to 64 insns) to vote `xmm0`, `rax`, or `unused`."""
        if is_tail:
            return "unused"
        bb_by_rva = {b.start_rva: b for b in self.blocks}
        cur_bb = next(b for b in self.blocks if any(x.address == ins.address for x in b.insns))
        pos_i = [x.address for x in cur_bb.insns].index(ins.address)
        bfs_q: deque[tuple[int, int, bool]] = deque([(cur_bb.start_rva, pos_i + 1, False)])
        visited_succs: set[tuple[int, bool]] = set()
        steps = 0
        while bfs_q and steps < 64:
            b_start, s_idx, rax_ov = bfs_q.popleft()
            bb_cur = bb_by_rva.get(b_start)
            if bb_cur is None:
                continue
            stop_b = False
            for nxt in bb_cur.insns[s_idx:]:
                steps += 1
                if steps > 64:
                    stop_b = True
                    break
                nm, nops = nxt.mnemonic, nxt.operands
                if nm in ("call", "ret"):
                    stop_b = True
                    break
                if nm == "jmp":
                    # Continue BFS across internal `jmp` / switch edges; stop only on external tail-`jmp`.
                    stop_b = not bool(bb_cur.succs)
                    break
                x0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and nxt.reg_name(o.reg) in ("xmm0", "ymm0")]
                if x0:
                    is_z = (
                        nm in ("vxorps", "vxorpd", "vpxor", "xorps", "xorpd", "pxor")
                        and (
                            (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                            or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                        )
                    )
                    is_wo0 = (
                        is_z
                        or (nm.startswith("v") and len(nops) >= 3 and nops[0].type == X86_OP_REG and nm not in FMA_MNEMS)
                        or (nm in _WRITE_ONLY_OP0_2OP and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in _V5_EXTRA_WRITE_ONLY_OP0 and len(nops) >= 1 and nops[0].type == X86_OP_REG)
                        or (nm in ("vmovss", "vmovsd", "movss", "movsd") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_MEM)
                    )
                    ignore_false_op1 = (
                        nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                        and len(nops) >= 3
                        and nops[0].type == X86_OP_REG
                        and nops[1].type == X86_OP_REG
                        and not (nops[2].type == X86_OP_REG and nxt.reg_name(nops[2].reg) in ("xmm0", "ymm0"))
                    )
                    eff_x0 = [oi for oi in x0 if not (ignore_false_op1 and oi == 1)]
                    reads_x0 = (not is_z) and (any(oi > 0 for oi in eff_x0) or (0 in eff_x0 and not is_wo0))
                    if reads_x0:
                        return "xmm0"
                    if 0 in x0 and nm not in ("ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd"):
                        stop_b = True
                        break
                r0 = [oi for oi, o in enumerate(nops) if o.type == X86_OP_REG and GPR_TABLE.get(nxt.reg_name(o.reg), ("",))[0] == "rax"]
                rm = any(
                    o.type == X86_OP_MEM
                    and (
                        GPR_TABLE.get(nxt.reg_name(o.mem.base) if o.mem.base else "", ("",))[0] == "rax"
                        or GPR_TABLE.get(nxt.reg_name(o.mem.index) if o.mem.index else "", ("",))[0] == "rax"
                    )
                    for o in nops
                )
                is_zg = nm in ("xor", "sub", "sbb") and len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg
                if rm or (r0 and (any(oi > 0 for oi in r0) or (0 in r0 and nm not in _WRITE_ONLY_RAX_OPS and not nm.startswith("set") and not is_zg))):
                    if not rax_ov:
                        return "rax"
                if 0 in r0:
                    rax_ov = True
            if not stop_b:
                for sr in bb_cur.succs:
                    if sr in bb_by_rva and (sr, rax_ov) not in visited_succs:
                        visited_succs.add((sr, rax_ov))
                        bfs_q.append((sr, 0, rax_ov))
        return "unused"

    def _emit_call_or_tail(self, ins: Any, tgt_rva: int, *, is_tail: bool) -> tuple[list[str], bool]:
        st = self._cur_st
        assert st is not None
        self._cur_call_rva = tgt_rva
        is_self = (tgt_rva == self.rva)

        if is_self and self._known_self_sig is not None:
            kn_pks, kn_ret_xmm = self._known_self_sig
            slot_kinds = {i: k for i, k in enumerate(kn_pks)}
            r_int = [i for i, k in enumerate(kn_pks) if k not in ("f32", "f64", "f128")]
            r_xmm = [i for i, k in enumerate(kn_pks) if k in ("f32", "f64", "f128")]
            forced_ret_xmm: bool | None = kn_ret_xmm
        else:
            slot_kinds, r_int, r_xmm = inspect_callee_arity_v11(self.pe, tgt_rva, self.arity_cache)
            forced_ret_xmm = None

        if any(k == "mixed" for k in slot_kinds.values()):
            raise LiftError("callee_mixed_slot")
        if any(x >= 4 for x in r_xmm):
            raise LiftError("callee_v128_or_mixed")
        if set(r_int) & set(r_xmm) & {0, 1, 2, 3}:
            raise LiftError("callee_mixed_slot")

        max_idx = max(r_int + r_xmm) if (r_int or r_xmm) else -1
        if max_idx >= 16:
            raise LiftError("stack_arg_deep")

        pk_list: list[str] = []
        call_args: list[str] = []
        escaped_offsets_here: list[int] = []
        int_wmask = 0
        xmm_mask = 0
        _w_to_code = {1: 1, 2: 2, 4: 3, 8: 4}
        _x_to_code = {"f32": 1, "f64": 2, "f128": 3}

        for idx in range(max_idx + 1):
            k = slot_kinds.get(idx, "u64")
            if is_self and k not in ("f32", "f64", "f128", "v128"):
                k = "u64"
            if idx < 4:
                if idx in r_xmm:
                    xk = "f128" if k == "v128" else (k if k in ("f32", "f64", "f128") else "f64")
                    self._mark_xmm_read(ins, idx, read_kind="copy")
                    pk_list.append(xk)
                    xmm_mask |= _x_to_code.get(xk, 3) << (idx * 2)
                    if xk == "f32":
                        call_args.append(f"x64match::phase5_dag::xmm_to_f32({self._xmm_var(idx)})")
                    elif xk == "f64":
                        call_args.append(f"_mm_cvtsd_f64(x64match::phase5_dag::as_pd({self._xmm_var(idx)}))")
                    else:
                        call_args.append(f"x64match::phase5_dag::as_ps({self._xmm_var(idx)})")
                else:
                    rn = _ARG_GPR_ORDER_4[idx]
                    if idx not in r_int and rn not in st.defined_gprs and rn in st.clobbered_gprs:
                        pk_list.append("u64")
                        int_wmask |= 4 << (idx * 3)
                        call_args.append("0ULL")
                        continue
                    self._mark_gpr_read(ins, rn, idx)
                    w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                    cw_caller = self._cur_gpr_w.get(rn)
                    if (not is_self) and k == "u64" and cw_caller in (1, 2) and cw_caller < w_arg:
                        w_arg = cw_caller
                    int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                    pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                    e_off_r: int | None = None
                    if rn in st.stk_alias:
                        e_off_r = st.stk_alias[rn]
                    elif w_arg == 8 and rn in st.tainted_regs:
                        if self._min_sp_off < 0:
                            e_off_r = max(-262144, self._min_sp_off)
                        else:
                            raise LiftError("stack_addr_escapes_to_mem")
                    if e_off_r is not None:
                        if (self._cur_call_rva, idx, e_off_r) not in self._escaped_calls:
                            self._escaped_calls.append((self._cur_call_rva, idx, e_off_r))
                        escaped_offsets_here.append(e_off_r)
                        if w_arg != 8:
                            raise LiftError("escaped_stk_partial_arg")
                    if rn in self._cur_stk_lo and w_arg > self._cur_stk_lo[rn]:
                        raise LiftError("stk_partial_upper_escape")
                    call_args.append(f"r_{rn}" if w_arg == 8 else f"static_cast<{UINT_TYPES[w_arg]}>(r_{rn})")
            else:
                stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (idx - 4) * 8
                w_arg = 8 if is_self else _INT_KIND_TO_W.get(k, 8)
                expr_s, e_off = self._collect_call_stk_arg(idx, stk_off, False, -1, st, w_arg=w_arg)
                if idx < 8:
                    int_wmask |= _w_to_code.get(w_arg, 4) << (idx * 3)
                pk_list.append(_W_TO_INT_KIND.get(w_arg, "u64"))
                if e_off is not None:
                    escaped_offsets_here.append(e_off)
                    if w_arg != 8:
                        raise LiftError("escaped_stk_partial_arg")
                call_args.append(expr_s if w_arg == 8 else f"static_cast<{UINT_TYPES[w_arg]}>({expr_s})")

        call_ret_vote = self._post_call_ret_vote_v11(ins, is_tail=is_tail)
        if forced_ret_xmm is not None:
            ret_is_xmm = forced_ret_xmm
        elif not is_tail:
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees) or (call_ret_vote == "xmm0")
        else:
            ret_is_xmm = (tgt_rva in self.forced_xmm_callees)

        if not is_self:
            ni_cur = 0xCB000000 | int_wmask
            nx_cur = 0xCAFE0000 | xmm_mask
            if tgt_rva in self.ext_arg_masks:
                p_ni, p_nx = self.ext_arg_masks[tgt_rva]
                m_i = 0
                for a_k in range(8):
                    wa = (p_ni >> (a_k * 3)) & 7
                    wb = (ni_cur >> (a_k * 3)) & 7
                    if wa and wb:
                        m_i |= min(wa, wb) << (a_k * 3)
                    elif wa or wb:
                        m_i |= (wa or wb) << (a_k * 3)
                m_x = 0
                for x_k in range(4):
                    xa = (p_nx >> (x_k * 2)) & 3
                    xb = (nx_cur >> (x_k * 2)) & 3
                    if xa or xb:
                        m_x |= max(xa, xb) << (x_k * 2)
                self.ext_arg_masks[tgt_rva] = (0xCB000000 | m_i, 0xCAFE0000 | m_x)
            else:
                self.ext_arg_masks[tgt_rva] = (ni_cur, nx_cur)

        if is_self:
            fn_name = f"w64_sub_{self.rva:08x}"
            self._self_calls.append((tuple(pk_list), ret_is_xmm, is_tail))
            if not is_tail:
                self._has_non_tail_self_call = True
        else:
            fn_name = f"w64_ext_{tgt_rva:08x}"
            if not is_tail:
                self._ext_ret_state[tgt_rva] = "xmm0" if ret_is_xmm else self._ext_ret_state.get(tgt_rva, "rax")
            if tgt_rva in self._emitted_callee_ret_xmm and self._emitted_callee_ret_xmm[tgt_rva] != ret_is_xmm:
                if ret_is_xmm:
                    self.forced_xmm_callees.add(tgt_rva)
                    raise _RetryForceXmmCallee()
                ret_is_xmm = self._emitted_callee_ret_xmm[tgt_rva]
            self._emitted_callee_ret_xmm[tgt_rva] = ret_is_xmm
            self._ext_ret_votes[tgt_rva] = ret_is_xmm
            if tgt_rva in self.ext_callees:
                prev_pks, _ = self.ext_callees[tgt_rva]
                n_s = max(len(prev_pks), len(pk_list))
                merged_p: list[str] = []
                for k in range(n_s):
                    pa = prev_pks[k] if k < len(prev_pks) else None
                    pb = pk_list[k] if k < len(pk_list) else None
                    if pa is not None and pb is not None and pa != pb:
                        if pa in _INT_KIND_TO_W and pb in _INT_KIND_TO_W:
                            merged_p.append(pa if _INT_KIND_TO_W[pa] >= _INT_KIND_TO_W[pb] else pb)
                        else:
                            raise LiftError("callee_param_conflict")
                    else:
                        merged_p.append(pa or pb or "u64")
                self.ext_callees[tgt_rva] = (tuple(merged_p), ret_is_xmm)
            else:
                self.ext_callees[tgt_rva] = (tuple(pk_list), ret_is_xmm)

        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
                if not is_self:
                    self._tail_direct_rax_callees.add(tgt_rva)
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            return [f"return {fn_name}({', '.join(call_args)});"], ret_is_xmm

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._call_counter += 1
        cname = f"c_ret_{self._call_counter}"
        if ret_is_xmm:
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            self._cur_rax_unread = False
            self._cur_rax_from_unused_call = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [f"{{ const __m128 {cname} = {fn_name}({', '.join(call_args)}); {w_ret} }}"], True
        self._last_call_clobber_xmm0 = tgt_rva if (not is_self and call_ret_vote != "rax") else None
        self._last_icall_clobber_xmm0 = None
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_rax_from_unused_call = (call_ret_vote != "rax")
        self._cur_xmm0_unread = False
        self._cur_xmm_unread.discard(0)
        return [f"{{ const uint64_t {cname} = {fn_name}({', '.join(call_args)}); r_rax = {cname}; }}"], False

    def _emit_icall_or_tail_v8(self, ins: Any, *, is_tail: bool) -> list[str]:
        st = self._cur_st
        assert st is not None
        ops = ins.operands
        if not ops:
            raise LiftError("bad_icall_no_ops")

        ir_site = ins.address - get_image_base()
        op0 = ops[0]
        tgt_e, tgt_c, _ = self._read_op_int(ins, op0, 8)
        if tgt_c in st.tainted_regs:
            raise LiftError("icall_tainted_target")

        iat_map = _get_pe_iat_map(self.pe)
        iat_sig: tuple[dict[int, str], list[int], list[int]] | None = None
        iat_ret_xmm = False
        ic_hint: dict[str, Any] = {"kind": "reg"}
        if op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RIP and op0.mem.index == 0:
            iat_rva = ir_site + ins.size + int(op0.mem.disp)
            sl_g = self._alloc_icall_global_slot(iat_rva)
            ic_hint = {"kind": "global", "slot": sl_g}
            iat_name = iat_map.get(iat_rva)
            if iat_name is not None:
                fname = iat_name.split("!", 1)[1] if "!" in iat_name else iat_name
                if fname in _IAT_WIN64_SIGS:
                    iat_sig = _IAT_WIN64_SIGS[fname]
        elif op0.type == X86_OP_MEM:
            ic_hint = {
                "kind": "vtable",
                "slot": _vtable_slot_for_disp(int(op0.mem.disp)) if op0.mem.index == 0 else ICALL_FNPTR_SLOT_BASE,
            }
        elif op0.type == X86_OP_REG:
            self._icall_has_reg_call = True
            rc_t = GPR_TABLE.get(ins.reg_name(op0.reg), ("",))[0]
            if rc_t in self._reg_mem_origin:
                ic_hint["origin"] = self._reg_mem_origin[rc_t]
            if rc_t in st.arg_alias:
                ai_orig = st.arg_alias[rc_t]
                ic_hint["entry_arg"] = ai_orig
                self._icall_fnptr_args.add(ai_orig)

        site_i = len(self._icall_sites)
        ic_id = self._call_counter
        self._call_counter += 1
        tgt_var = f"ic_tgt_{ic_id}"
        fn_t = f"ic_fn_{ic_id}"

        c_types: list[str] = []
        c_exprs: list[str] = []
        escaped_offsets_here: list[int] = []
        uses_vec = False

        def _handle_reg_esc(rn_e: str, slot_e: int) -> None:
            e_off_r: int | None = None
            if rn_e in st.stk_alias:
                e_off_r = st.stk_alias[rn_e]
            elif rn_e in st.tainted_regs:
                if self._min_sp_off < 0:
                    e_off_r = max(-262144, self._min_sp_off)
                else:
                    raise LiftError("stack_addr_escapes_to_mem")
            if e_off_r is not None:
                self._escaped_icalls.append((site_i, slot_e, e_off_r))
                escaped_offsets_here.append(e_off_r)

        if iat_sig is not None:
            _sk_i, ri_i, rx_i = iat_sig
            max_i = max(ri_i + rx_i) if (ri_i or rx_i) else -1
            for s in range(max_i + 1):
                if s < 4 and s in rx_i:
                    self._mark_xmm_read(ins, s, read_kind="copy")
                    uses_vec = True
                    c_types.append("__m128")
                    c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                elif s < 4:
                    rn = _ARG_GPR_ORDER_4[s]
                    if s in ri_i:
                        self._mark_gpr_read(ins, rn, s)
                        _handle_reg_esc(rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                        self._mark_gpr_read(ins, rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    else:
                        rn = _ARG_GPR_ORDER_4[s]
                        if rn not in st.tainted_regs and rn not in self._cur_stk_lo and rn not in st.stk_alias:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                            c_types.append("uint64_t")
                            c_exprs.append(f"r_{rn}")
                        else:
                            c_types.append("uint64_t")
                            c_exprs.append("0ULL")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)
        else:
            cur_bb_ic = next((b for b in self.blocks if any(x.address == ins.address for x in b.insns)), None)
            blk_last_arg_kind: dict[int, str] = {}
            if cur_bb_ic is not None:
                pos_ic = [x.address for x in cur_bb_ic.insns].index(ins.address)
                for prev_ins in reversed(cur_bb_ic.insns[:pos_ic]):
                    pm, p_ops = prev_ins.mnemonic, prev_ins.operands
                    if pm in ("call", "jmp") or pm in JCC_MAP:
                        break
                    if not p_ops or p_ops[0].type != X86_OP_REG:
                        continue
                    prn = prev_ins.reg_name(p_ops[0].reg)
                    p_canon = GPR_TABLE.get(prn, ("",))[0]
                    if p_canon in _ARG_GPR_ORDER_4 and pm not in ("cmp", "test", "bt"):
                        pslot = _ARG_GPR_ORDER_4.index(p_canon)
                        blk_last_arg_kind.setdefault(pslot, "gpr")
                    else:
                        pxi = XMM_TABLE.get(prn, YMM_TABLE.get(prn))
                        if (
                            pxi is not None
                            and 0 <= pxi < 4
                            and pm not in (
                                "ucomiss", "vucomiss", "comiss", "vcomiss",
                                "ucomisd", "vucomisd", "comisd", "vcomisd",
                                "ptest", "vptest", "vtestps", "vtestpd",
                            )
                        ):
                            blk_last_arg_kind.setdefault(pxi, "xmm")
            is_vtable_mem_icall = (op0.type == X86_OP_MEM and op0.mem.base != X86_REG_RIP)
            slot_mode: list[str] = []
            max_active = -1
            reg_esc_offs: list[int] = []
            for s in range(4):
                rn = _ARG_GPR_ORDER_4[s]
                prefer_gpr = (rn in st.defined_gprs) and (
                    (s == 0 and is_vtable_mem_icall) or (blk_last_arg_kind.get(s) == "gpr")
                )
                if (not prefer_gpr) and (
                    ((s in st.defined_xmms) and ((s in self._cur_xmm_unread) or (s >= 1 and rn not in st.defined_gprs)))
                    or (s in self._known_entry_xmm and rn not in st.defined_gprs)
                ):
                    slot_mode.append("xmm")
                    max_active = s
                elif (rn in st.defined_gprs) or (rn not in st.clobbered_gprs):
                    slot_mode.append("gpr")
                    max_active = s
                    if rn in st.stk_alias:
                        reg_esc_offs.append(st.stk_alias[rn])
                else:
                    slot_mode.append("pad")
            stk_slots_list: list[tuple[int, int]] = []
            all_esc_bases = set(reg_esc_offs) | set(st.stk_alias.values())
            for s in range(4, 12):
                stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                if (not is_tail or stk_off < 0) and stk_off < self.min_spill_entry_rel and not any(e <= stk_off < e + 64 for e in all_esc_bases) and self._is_stk_defined(stk_off, 8):
                    stk_slots_list.append((s, stk_off))
                else:
                    break
            max_total = max(max_active, stk_slots_list[-1][0] if stk_slots_list else -1)
            for s in range(max_total + 1):
                if s < 4:
                    md = slot_mode[s]
                    if md == "xmm":
                        self._mark_xmm_read(ins, s, read_kind="copy")
                        uses_vec = True
                        c_types.append("__m128")
                        c_exprs.append(f"x64match::phase5_dag::as_ps({self._xmm_var(s)})")
                    elif md == "gpr":
                        rn = _ARG_GPR_ORDER_4[s]
                        if rn not in st.defined_gprs and rn not in st.clobbered_gprs:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                        else:
                            self._mark_gpr_read(ins, rn, s)
                        _handle_reg_esc(rn, s)
                        if rn in self._cur_stk_lo:
                            raise LiftError("stk_partial_upper_escape")
                        c_types.append("uint64_t")
                        c_exprs.append(f"r_{rn}")
                    else:
                        rn = _ARG_GPR_ORDER_4[s]
                        if rn not in st.tainted_regs and rn not in self._cur_stk_lo and rn not in st.stk_alias:
                            self.used_gprs.add(rn)
                            self.entry_gpr_slots.add(s)
                            self._soft_icall_gpr_slots.add(s)
                            c_types.append("uint64_t")
                            c_exprs.append(f"r_{rn}")
                        else:
                            c_types.append("uint64_t")
                            c_exprs.append("0ULL")
                else:
                    stk_off = st.sp_off + (0x28 if is_tail else 0x20) + (s - 4) * 8
                    expr_s, e_off = self._collect_call_stk_arg(s, stk_off, True, site_i, st)
                    if e_off is not None:
                        escaped_offsets_here.append(e_off)
                    c_types.append("uint64_t")
                    c_exprs.append(expr_s)

        ic_vote = self._post_call_ret_vote_v11(ins, is_tail=is_tail)
        ret_is_xmm = iat_ret_xmm or (ir_site in self.forced_xmm_icalls) or (ic_vote == "xmm0")
        ret_cpp = "__m128" if ret_is_xmm else "uint64_t"
        vcall_attr = "__vectorcall " if (uses_vec or ret_is_xmm) else ""
        sig_args_s = ", ".join(c_types) if c_types else "void"
        call_args_s = ", ".join(c_exprs)

        ic_ni_raw = 0
        ic_nx_raw = 0
        site_int_w: dict[int, int] = {}
        site_xmm_w: dict[int, int] = {}
        for s_idx, ct_s in enumerate(c_types):
            if ct_s == "__m128" and s_idx < 4:
                xw = self._cur_xmm_w.get(s_idx, 3)
                site_xmm_w[s_idx] = xw
                ic_nx_raw |= (3 if xw == 0 else xw) << (s_idx * 2)
            elif s_idx < 8:
                iw = 4
                if s_idx < 4 and c_exprs[s_idx] != "0ULL":
                    rn_s = _ARG_GPR_ORDER_4[s_idx]
                    gw_s = self._cur_gpr_w.get(rn_s, 8)
                    if gw_s == 1:
                        iw = 1
                    elif gw_s == 2:
                        iw = 2
                site_int_w[s_idx] = iw
                ic_ni_raw |= iw << (s_idx * 3)
        self._icall_sites.append({
            "hint": ic_hint,
            "ni": 0xCB000000 | ic_ni_raw,
            "nx": 0xCAFE0000 | ic_nx_raw,
            "int_w": site_int_w,
            "xmm_w": site_xmm_w,
        })
        if is_tail:
            if "rax" in st.tainted_regs or escaped_offsets_here:
                raise LiftError("tail_stack_tainted")
            self._ret_kinds_seen.add("xmm0" if ret_is_xmm else "rax")
            if not ret_is_xmm:
                self._ret_widths_seen.add(8)
                self._tail_icall_rax_sites.add(ir_site)
            self._last_call_clobber_xmm0 = None
            self._last_icall_clobber_xmm0 = None
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = {ret_cpp}({vcall_attr}*)({sig_args_s}); "
                f"return reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); }}"
            ]

        self._finish_call_clobbers(st, escaped_offsets_here)
        self._last_call_clobber_xmm0 = None
        cname = f"c_ret_{self._call_counter}"
        self._call_counter += 1
        if ret_is_xmm:
            self._last_icall_clobber_xmm0 = None
            self._cur_rax_unread = False
            self._cur_rax_from_unused_call = False
            self._cur_xmm0_unread = True
            w_ret = self._write_xmm_stmt(0, f"x64match::phase5_dag::from_ps({cname})", is_vex=True)
            return [
                f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = __m128({vcall_attr}*)({sig_args_s}); "
                f"const __m128 {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); {w_ret} }}"
            ]
        self._last_icall_clobber_xmm0 = ir_site if (iat_sig is None and ic_vote != "rax") else None
        self._mark_gpr_write("rax")
        self._cur_gpr_w["rax"] = 8
        self._cur_stk_lo.pop("rax", None)
        self._cur_rax_unread = True
        self._cur_rax_from_unused_call = (ic_vote != "rax")
        self._cur_xmm0_unread = False
        self._cur_xmm_unread.discard(0)
        return [
            f"{{ const uint64_t {tgt_var} = {tgt_e}; using {fn_t} = uint64_t({vcall_attr}*)({sig_args_s}); "
            f"const uint64_t {cname} = reinterpret_cast<{fn_t}>(static_cast<uintptr_t>({tgt_var}))({call_args_s}); r_rax = {cname}; }}"
        ]

    def _vpinsr_upper_lanes_dead(self, ins: Any, di: int, vw: int) -> bool:
        """Bounded multi-block CFG BFS: True iff all paths only read `xmm{di}` via lane-0 scalar extract <= vw before clobber/exit."""
        cur_bb = next((b for b in self.blocks if any(x.address == ins.address for x in b.insns)), None)
        if cur_bb is None:
            return False
        bb_by_rva = {b.start_rva: b for b in self.blocks}
        pos_i = [x.address for x in cur_bb.insns].index(ins.address)
        bfs_q: deque[tuple[BasicBlock, int]] = deque([(cur_bb, pos_i + 1)])
        visited_starts: set[tuple[int, int]] = {(cur_bb.start_rva, pos_i + 1)}
        pe_px = _CfgPeProxy(self.pe)

        while bfs_q:
            bb, s_idx = bfs_q.popleft()
            path_dead = False
            for nxt in bb.insns[s_idx:]:
                nm, nops = nxt.mnemonic, nxt.operands
                if nm in ("ret", "int3", "ud2"):
                    if nm != "ret" or di != 0:
                        path_dead = True
                        break
                    return False
                if nm == "call":
                    if nops and nops[0].type == X86_OP_IMM and pe_px.rip_target(nxt) == next(iter(get_chkstk_rvas()), -1):
                        continue
                    if di < 6:
                        path_dead = True
                        break
                    return False
                if nm == "jmp":
                    break

                is_zero = (
                    nm in ("xorps", "vxorps", "xorpd", "vxorpd", "pxor", "vpxor")
                    and (
                        (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                        or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                    )
                )
                is_allones = (
                    nm in ("pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq", "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq")
                    and (
                        (len(nops) == 2 and nops[0].type == X86_OP_REG and nops[1].type == X86_OP_REG and nops[0].reg == nops[1].reg)
                        or (len(nops) == 3 and nops[1].type == X86_OP_REG and nops[2].type == X86_OP_REG and nops[1].reg == nops[2].reg)
                    )
                )
                op0_is_di = (
                    bool(nops)
                    and nops[0].type == X86_OP_REG
                    and XMM_TABLE.get(nxt.reg_name(nops[0].reg), YMM_TABLE.get(nxt.reg_name(nops[0].reg))) == di
                )
                if op0_is_di and (is_zero or is_allones):
                    path_dead = True
                    break

                vinsertps_dead_src1 = (
                    nm == "vinsertps"
                    and len(nops) == 4
                    and nops[3].type == X86_OP_IMM
                    and (((int(nops[3].imm) & 0xF) | (1 << ((int(nops[3].imm) >> 4) & 3))) == 0xF)
                )
                op1_false_dep = (
                    nm in _SCALAR_FALSE_DEP_OP1_MNEMS
                    and len(nops) >= 3
                    and nops[0].type == X86_OP_REG
                    and nops[1].type == X86_OP_REG
                    and not (
                        nops[2].type == X86_OP_REG
                        and XMM_TABLE.get(nxt.reg_name(nops[2].reg), YMM_TABLE.get(nxt.reg_name(nops[2].reg))) == di
                    )
                )

                reads_di_full = False
                for oi, o in enumerate(nops):
                    if oi == 0:
                        continue
                    if oi == 1 and (vinsertps_dead_src1 or op1_false_dep):
                        continue
                    if o.type == X86_OP_REG:
                        rn = nxt.reg_name(o.reg)
                        if XMM_TABLE.get(rn, YMM_TABLE.get(rn)) == di:
                            if nm in _VPINSR_EXTRACT_DEAD_HI_MNEMS and oi == 1:
                                ex_w = {"b": 1, "w": 2, "d": 4, "q": 8}.get(nm[-1], 8)
                                imm_idx = int(nops[2].imm) if len(nops) >= 3 and nops[2].type == X86_OP_IMM else 0
                                if imm_idx != 0 or ex_w > vw:
                                    reads_di_full = True
                            else:
                                reads_di_full = True
                if reads_di_full:
                    return False

                if op0_is_di:
                    writes_full = (
                        vinsertps_dead_src1
                        or (nm in ("movd", "vmovd", "movq", "vmovq"))
                        or (nm in ("movss", "vmovss", "movsd", "vmovsd") and len(nops) == 2 and nops[1].type == X86_OP_MEM)
                        or (nm in _WRITE_ONLY_OP0_2OP or nm in _V5_EXTRA_WRITE_ONLY_OP0)
                        or (nm.startswith("v") and len(nops) >= 3 and nm not in FMA_MNEMS and not nm.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")))
                    )
                    if writes_full:
                        path_dead = True
                        break
                    return False

            if path_dead:
                continue

            if bb.insns:
                last_ins = bb.insns[-1]
                lm = last_ins.mnemonic
                if lm == "jmp" and not bb.succs:
                    return False
                if lm in JCC_MAP:
                    jt = pe_px.rip_target(last_ins)
                    if jt is not None and jt not in bb_by_rva:
                        return False
            if not bb.succs:
                return False
            for srva in bb.succs:
                if srva not in bb_by_rva:
                    return False
                if (srva, 0) not in visited_starts:
                    visited_starts.add((srva, 0))
                    if len(visited_starts) > 16:
                        return False
                    bfs_q.append((bb_by_rva[srva], 0))
        return True

    def _translate_simd(self, ins: Any) -> list[str]:
        mn = ins.mnemonic
        ops = ins.operands
        st = self._cur_st
        assert st is not None
        if (
            mn == "vinsertps"
            and len(ops) == 4
            and ops[0].type == X86_OP_REG
            and ops[3].type == X86_OP_IMM
        ):
            imm = int(ops[3].imm) & 0xFF
            if ((imm & 0xF) | (1 << ((imm >> 4) & 3))) == 0xF:
                di = XMM_TABLE[ins.reg_name(ops[0].reg)]
                eb_op = ops[2]
                eb = self._read_op_xmm(ins, eb_op, "32" if eb_op.type == X86_OP_MEM else "128")
                self._mark_xmm_write(di)
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                    self._last_icall_clobber_xmm0 = None
                return [self._write_xmm_stmt(di, f"x64match::phase5_dag::from_ps(_mm_insert_ps(_mm_setzero_ps(), x64match::phase5_dag::as_ps({eb}), {imm}))", is_vex=True)]
        if (
            mn in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq")
            and len(ops) == 4
            and ops[0].type == X86_OP_REG
            and ops[1].type == X86_OP_REG
            and ops[3].type == X86_OP_IMM
            and int(ops[3].imm) == 0
        ):
            di = XMM_TABLE.get(ins.reg_name(ops[0].reg))
            si = XMM_TABLE.get(ins.reg_name(ops[1].reg))
            if di is not None and si is not None and si in st.clobbered_xmms and si not in st.defined_xmms:
                w_map = {
                    "vpinsrb": (1, "_mm_insert_epi8", "uint8_t", "int"),
                    "vpinsrw": (2, "_mm_insert_epi16", "uint16_t", "int"),
                    "vpinsrd": (4, "_mm_insert_epi32", "uint32_t", "int"),
                    "vpinsrq": (8, "_mm_insert_epi64", "uint64_t", "long long"),
                }
                vw, fn_i, ut_i, ct_i = w_map[mn]
                if di == si or (si != 0 and 1 <= si < 6) or self._vpinsr_upper_lanes_dead(ins, di, vw):
                    v_e, _, _ = self._read_op_int(ins, ops[2], vw)
                    self._mark_xmm_write(di)
                    if di == 0:
                        self._last_call_clobber_xmm0 = None
                        self._last_icall_clobber_xmm0 = None
                    return [self._write_xmm_stmt(di, f"{fn_i}(_mm_setzero_si128(), static_cast<{ct_i}>(static_cast<{ut_i}>({v_e})), 0)", is_vex=True)]
        stmts = super()._translate_simd(ins)
        if self.raw_fp_intrinsics:
            rw_pairs = _V9_COMM_FP_REWRITES.get(mn)
            if rw_pairs:
                out_raw: list[str] = []
                for ln in stmts:
                    for old_s, new_s in rw_pairs:
                        if new_s in ln:
                            ln = ln.replace(new_s, old_s)
                    out_raw.append(ln)
                stmts = out_raw
        return stmts

    def _translate_insn(self, ins: Any) -> list[str]:
        st = self._cur_st
        assert st is not None
        self._min_sp_off = min(self._min_sp_off, st.sp_off)
        m = ins.mnemonic
        ops = ins.operands

        if self.raw_fp_intrinsics and m in FMA_MNEMS and len(ops) == 3:
            mo_fma = _V9_FMA3_RE.match(m)
            if mo_fma is not None:
                saved_const_rax = self._blk_const_rax
                f_op, f_ord, f_suf = mo_fma.groups()
                is_ymm = any(o.type == X86_OP_REG and ins.reg_name(o.reg) in YMM_TABLE for o in ops)
                rtable = YMM_TABLE if is_ymm else XMM_TABLE
                di = rtable[ins.reg_name(ops[0].reg)]
                lk = "32" if f_suf == "ss" else ("64" if f_suf == "sd" else "128")

                def _rv_raw(op: Any, l128: str) -> str:
                    if is_ymm:
                        l256 = {"128": "256", "b32": "b32", "b64": "b64", "b128": "b128"}[l128]
                        return self._read_op_ymm(ins, op, l256)
                    return self._read_op_xmm(ins, op, l128)

                ed = _rv_raw(ops[0], "128")
                eb = _rv_raw(ops[1], lk if (ops[1].type == X86_OP_MEM and not is_ymm) else "128")
                ec = _rv_raw(ops[2], lk)
                is_pd = f_suf in ("pd", "sd")
                to_fn = ("as_pd256" if is_pd else "as_ps256") if is_ymm else ("as_pd" if is_pd else "as_ps")
                fr_fn = ("from_pd256" if is_pd else "from_ps256") if is_ymm else ("from_pd" if is_pd else "from_ps")
                pfx = "_mm256_" if is_ymm else "_mm_"
                a1, a2, a3 = {"132": (ed, ec, eb), "213": (ed, eb, ec), "231": (eb, ec, ed)}[f_ord]
                core = (
                    f"{pfx}{f_op}_{f_suf}("
                    f"x64match::phase5_dag::{to_fn}({a1}), "
                    f"x64match::phase5_dag::{to_fn}({a2}), "
                    f"x64match::phase5_dag::{to_fn}({a3}))"
                )
                if f_suf == "ss" and f_ord == "231":
                    core = f"_mm_move_ss(x64match::phase5_dag::as_ps({ed}), {core})"
                elif f_suf == "sd" and f_ord == "231":
                    core = f"_mm_move_sd(x64match::phase5_dag::as_pd({ed}), {core})"
                w_stmt = (
                    self._write_ymm_stmt(di, f"x64match::phase5_dag::{fr_fn}({core})")
                    if is_ymm
                    else self._write_xmm_stmt(di, f"x64match::phase5_dag::{fr_fn}({core})", is_vex=True)
                )
                self._cur_xmm_w[di] = 1 if f_suf == "ss" else (2 if f_suf == "sd" else 3)
                if di == 0:
                    self._last_call_clobber_xmm0 = None
                    self._last_icall_clobber_xmm0 = None
                if saved_const_rax is not None:
                    self._blk_const_rax = saved_const_rax
                self._update_unread_flags(ins)
                self._update_xmm_unread(ins)
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                return [w_stmt]

        # Fix 3: `ret` return-kind discrimination using synced `_cur_xmm0_unread` + `_cur_rax_from_unused_call`
        if m == "ret":
            if "rax" in st.tainted_regs:
                raise LiftError("ret_stack_tainted")
            xmm0_avail = (0 in st.defined_xmms) or (
                0 in self.entry_xmm_slots and 0 not in st.clobbered_xmms and self._any_xmm0_written
            )
            use_xmm0 = xmm0_avail and (
                ("rax" not in st.defined_gprs)
                or (
                    self._cur_xmm0_unread
                    and (
                        not self._cur_rax_unread
                        or self._cur_rax_from_unused_call
                        or self._last_ret_reg_written == "xmm0"
                    )
                )
            )
            if use_xmm0:
                self._ret_kinds_seen.add("xmm0")
                self._mark_xmm_read(ins, 0)
                return ["return __DAG_RET_XMM0__;"]
            if "rax" not in st.defined_gprs and 0 not in st.defined_xmms:
                self._has_uninit_rax_ret = True
                self._ret_kinds_seen.add("none")
                return ["return __DAG_RET_NONE__;"]
            if "rax" in self._cur_stk_lo and self._cur_gpr_w.get("rax", 8) > self._cur_stk_lo["rax"]:
                raise LiftError("stk_partial_upper_escape")
            if self._cur_stk_lo.get("rax") in (1, 2):
                self._ret_widths_seen.add(self._cur_stk_lo["rax"])
                self._cur_stk_lo.pop("rax", None)
            self._non_tail_rax_ret = True
            self._ret_widths_seen.add(self._cur_gpr_w.get("rax", 8))
            self._ret_kinds_seen.add("rax")
            self._mark_gpr_read(ins, "rax", None)
            return ["return r_rax;"]

        # V12 Fix: Hardware memory fence intrinsics
        if m == "mfence":
            return ["_mm_mfence();"]
        if m == "sfence":
            return ["_mm_sfence();"]
        if m == "lfence":
            return ["_mm_lfence();"]

        # Fix 4: Clang 1-byte `push rax` stack-slot allocation idiom when `rax` is uninitialized
        if (
            m == "push"
            and len(ops) == 1
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
            and GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0] == "rax"
            and "rax" not in st.defined_gprs
        ):
            if st.sp_off - 8 < -262144:
                raise LiftError("stk_out_of_range")
            st.sp_off -= 8
            st.stk_alias["rsp"] = st.sp_off
            if st.sp_off < 0:
                self.min_spill_entry_rel = min(self.min_spill_entry_rel, st.sp_off)
            self._note_stk_access(st.sp_off, 8)
            self._uninit_push_offs.add(st.sp_off)
            self._min_sp_off = min(self._min_sp_off, st.sp_off)
            return []

        if (
            m == "pop"
            and len(ops) == 1
            and ops[0].type == X86_OP_REG
            and ops[0].size == 8
        ):
            dc_pop = GPR_TABLE.get(ins.reg_name(ops[0].reg), ("",))[0]
            if (
                dc_pop
                and dc_pop != "rsp"
                and st.sp_off in self._uninit_push_offs
                and not self._is_stk_defined(st.sp_off, 8)
            ):
                self._note_stk_access(st.sp_off, 8)
                st.sp_off += 8
                st.stk_alias["rsp"] = st.sp_off
                st.stk_alias.pop(dc_pop, None)
                st.arg_alias.pop(dc_pop, None)
                st.tainted_regs.discard(dc_pop)
                st.defined_gprs.discard(dc_pop)
                st.clobbered_gprs.add(dc_pop)
                self._cur_gpr_w.pop(dc_pop, None)
                self._cur_stk_lo.pop(dc_pop, None)
                if dc_pop == "rax":
                    self._blk_const_rax = None
                    self._cur_rax_unread = False
                    self._cur_rax_from_unused_call = False
                self._min_sp_off = min(self._min_sp_off, st.sp_off)
                return []

        # Fix 5: 8-bit and 16-bit `div`, `idiv`, `mul`, and 1-op `imul`
        if m in ("div", "idiv") and len(ops) == 1 and ops[0].size in (1, 2):
            w = ops[0].size
            self._saw_div = True
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            self._mark_gpr_read(ins, "rax", None)
            if w == 2:
                self._mark_gpr_read(ins, "rdx", None)
            self._mark_gpr_write("rax")
            st.stk_alias.pop("rax", None)
            st.arg_alias.pop("rax", None)
            st.tainted_regs.discard("rax")
            self._cur_gpr_w["rax"] = max(self._cur_gpr_w.get("rax", 0), 2)
            self._cur_stk_lo.pop("rax", None)
            if w == 2:
                self._mark_gpr_write("rdx")
                st.stk_alias.pop("rdx", None)
                st.arg_alias.pop("rdx", None)
                st.tainted_regs.discard("rdx")
                self._cur_gpr_w["rdx"] = max(self._cur_gpr_w.get("rdx", 0), 2)
                self._cur_stk_lo.pop("rdx", None)
            self._cur_rax_unread = True
            self._cur_rax_from_unused_call = False
            self._blk_const_rax = None
            if w == 1:
                if m == "idiv":
                    return [
                        f"{{ const int32_t num = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(r_rax))); "
                        f"const int32_t dv = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>({e0}))); "
                        f"const uint16_t q = static_cast<uint8_t>(num / dv); "
                        f"const uint16_t r = static_cast<uint8_t>(num % dv); "
                        f"r_rax = (r_rax & ~0xFFFFULL) | (static_cast<uint64_t>(r) << 8) | static_cast<uint64_t>(q); }}"
                    ]
                return [
                    f"{{ const uint32_t num = static_cast<uint32_t>(static_cast<uint16_t>(r_rax)); "
                    f"const uint32_t dv = static_cast<uint32_t>(static_cast<uint8_t>({e0})); "
                    f"const uint16_t q = static_cast<uint8_t>(num / dv); "
                    f"const uint16_t r = static_cast<uint8_t>(num % dv); "
                    f"r_rax = (r_rax & ~0xFFFFULL) | (static_cast<uint64_t>(r) << 8) | static_cast<uint64_t>(q); }}"
                ]
            if m == "idiv":
                return [
                    f"{{ const int32_t num = static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(r_rdx)) << 16) | static_cast<uint32_t>(static_cast<uint16_t>(r_rax))); "
                    f"const int32_t dv = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>({e0}))); "
                    f"const uint16_t q = static_cast<uint16_t>(num / dv); "
                    f"const uint16_t r = static_cast<uint16_t>(num % dv); "
                    f"r_rax = x64match::phase5_dag::write_lo16(r_rax, q); "
                    f"r_rdx = x64match::phase5_dag::write_lo16(r_rdx, r); }}"
                ]
            return [
                f"{{ const uint32_t num = (static_cast<uint32_t>(static_cast<uint16_t>(r_rdx)) << 16) | static_cast<uint32_t>(static_cast<uint16_t>(r_rax)); "
                f"const uint32_t dv = static_cast<uint32_t>(static_cast<uint16_t>({e0})); "
                f"const uint16_t q = static_cast<uint16_t>(num / dv); "
                f"const uint16_t r = static_cast<uint16_t>(num % dv); "
                f"r_rax = x64match::phase5_dag::write_lo16(r_rax, q); "
                f"r_rdx = x64match::phase5_dag::write_lo16(r_rdx, r); }}"
            ]

        if (m == "mul" or (m == "imul" and len(ops) == 1)) and len(ops) == 1 and ops[0].size in (1, 2):
            w = ops[0].size
            e0, _, _ = self._read_op_int(ins, ops[0], w)
            self._mark_gpr_read(ins, "rax", None)
            self._mark_gpr_write("rax")
            st.stk_alias.pop("rax", None)
            st.arg_alias.pop("rax", None)
            st.tainted_regs.discard("rax")
            self._cur_gpr_w["rax"] = max(self._cur_gpr_w.get("rax", 0), 2)
            self._cur_stk_lo.pop("rax", None)
            if w == 2:
                self._mark_gpr_write("rdx")
                st.stk_alias.pop("rdx", None)
                st.arg_alias.pop("rdx", None)
                st.tainted_regs.discard("rdx")
                self._cur_gpr_w["rdx"] = max(self._cur_gpr_w.get("rdx", 0), 2)
                self._cur_stk_lo.pop("rdx", None)
            self._cur_rax_unread = True
            self._cur_rax_from_unused_call = False
            self._blk_const_rax = None
            if w == 1:
                if m == "imul":
                    return [
                        f"{{ const int32_t prod = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(r_rax))) * "
                        f"static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>({e0}))); "
                        f"r_rax = x64match::phase5_dag::write_lo16(r_rax, static_cast<uint16_t>(prod)); }}"
                    ]
                return [
                    f"{{ const uint32_t prod = static_cast<uint32_t>(static_cast<uint8_t>(r_rax)) * "
                    f"static_cast<uint32_t>(static_cast<uint8_t>({e0})); "
                    f"r_rax = x64match::phase5_dag::write_lo16(r_rax, static_cast<uint16_t>(prod)); }}"
                ]
            if m == "imul":
                return [
                    f"{{ const int32_t prod = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(r_rax))) * "
                    f"static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>({e0}))); "
                    f"r_rax = x64match::phase5_dag::write_lo16(r_rax, static_cast<uint16_t>(static_cast<uint32_t>(prod))); "
                    f"r_rdx = x64match::phase5_dag::write_lo16(r_rdx, static_cast<uint16_t>(static_cast<uint32_t>(prod) >> 16)); }}"
                ]
            return [
                f"{{ const uint32_t prod = static_cast<uint32_t>(static_cast<uint16_t>(r_rax)) * "
                f"static_cast<uint32_t>(static_cast<uint16_t>({e0})); "
                f"r_rax = x64match::phase5_dag::write_lo16(r_rax, static_cast<uint16_t>(prod)); "
                f"r_rdx = x64match::phase5_dag::write_lo16(r_rdx, static_cast<uint16_t>(prod >> 16)); }}"
            ]

        stmts = super()._translate_insn(ins)

        # Ensure FMA3 early-return paths in V9/V5 still update `_cur_xmm_unread` & `_cur_xmm0_unread`
        if m in FMA_MNEMS:
            self._update_xmm_unread(ins)

        # Clear `_last_icall_clobber_xmm0` alongside `_last_call_clobber_xmm0` on xmm0 writes
        if (
            m not in ("ret", "jmp", "call", "nop", "endbr64", "ucomiss", "vucomiss", "comiss", "vcomiss", "ucomisd", "vucomisd", "comisd", "vcomisd", "ptest", "vptest", "vtestps", "vtestpd")
            and m not in JCC_MAP
            and ops
            and ops[0].type == X86_OP_REG
        ):
            rn0 = ins.reg_name(ops[0].reg)
            if XMM_TABLE.get(rn0, YMM_TABLE.get(rn0)) == 0:
                self._last_icall_clobber_xmm0 = None

        return stmts

    def translate_v11_func(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        """Fixed-point V11 CFG+Switch translation with cross-block xmm0 clobber & tailcall retry."""
        init_arg_alias = {"rcx": 0, "rdx": 1, "r8": 2, "r9": 3}
        init_state = _BlockFlowState(
            0, {"rsp": 0}, dict(init_arg_alias), set(), set(), {"rsp"}, set(), set(), False, {}, {}, {}, set(), set()
        )
        preds: dict[int, list[int]] = {bb.start_rva: [] for bb in self.blocks}
        for bb in self.blocks:
            for sr in bb.succs:
                if sr in preds:
                    preds[sr].append(bb.start_rva)

        def _merge_slo_dicts(dicts: list[dict[str, int]]) -> dict[str, int]:
            out_s: dict[str, int] = {}
            for d in dicts:
                for k_s, v_s in d.items():
                    out_s[k_s] = min(out_s[k_s], v_s) if k_s in out_s else v_s
            return out_s

        edge_states: dict[tuple[int, int], _BlockFlowState] = {(-1, self.rva): _clone_flow_state(init_state)}
        edge_gpr_w: dict[tuple[int, int], dict[str, int]] = {
            (-1, self.rva): {"rcx": 8, "rdx": 8, "r8": 8, "r9": 8, "rsp": 8}
        }
        edge_stk_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        edge_stk_lo: dict[tuple[int, int], dict[str, int]] = {(-1, self.rva): {}}
        edge_xmm_w: dict[tuple[int, int], dict[int, int]] = {(-1, self.rva): {}}
        # (rax_unread, xmm0_unread, xunr_tuple, rax_from_unused_call, clob_direct, clob_icall)
        edge_rl: dict[tuple[int, int], tuple[bool, bool, tuple[int, ...], bool, int | None, int | None]] = {
            (-1, self.rva): (False, False, (), False, None, None)
        }
        prev_merged_sig: dict[int, tuple[Any, ...]] = {}
        final_merged_in: dict[int, _BlockFlowState] = {}
        final_merged_in_w: dict[
            int,
            tuple[dict[str, int], dict[int, int], dict[str, int], dict[int, int], bool, bool, set[int], bool, int | None, int | None],
        ] = {}

        pass1_deref: dict[int, tuple[int, int]] = {}
        pass1_cmp_arg: list[tuple[int, int]] = []
        pass1_cmp_mem: list[tuple[int, int, int, int]] = []
        pass1_cmp_other: list[int] = []

        converged = False
        for it in range(32):
            self._reset_codegen_state()
            cur_merged_sig: dict[int, tuple[Any, ...]] = {}
            cur_merged_in: dict[int, _BlockFlowState] = {}
            cur_merged_in_w: dict[
                int,
                tuple[dict[str, int], dict[int, int], dict[str, int], dict[int, int], bool, bool, set[int], bool, int | None, int | None],
            ] = {}
            changed = False

            for bb in self.blocks:
                in_list: list[_BlockFlowState] = []
                in_gw_list: list[dict[str, int]] = []
                in_sw_list: list[dict[int, int]] = []
                in_slo_list: list[dict[str, int]] = []
                in_xw_list: list[dict[int, int]] = []
                in_rl_list: list[tuple[bool, bool, tuple[int, ...], bool, int | None, int | None]] = []
                if bb.start_rva == self.rva:
                    in_list.append(edge_states[(-1, self.rva)])
                    in_gw_list.append(edge_gpr_w[(-1, self.rva)])
                    in_sw_list.append(edge_stk_w[(-1, self.rva)])
                    in_slo_list.append(edge_stk_lo[(-1, self.rva)])
                    in_xw_list.append(edge_xmm_w[(-1, self.rva)])
                    in_rl_list.append(edge_rl[(-1, self.rva)])
                for p in preds[bb.start_rva]:
                    if (p, bb.start_rva) in edge_states:
                        in_list.append(edge_states[(p, bb.start_rva)])
                        in_gw_list.append(edge_gpr_w[(p, bb.start_rva)])
                        in_sw_list.append(edge_stk_w[(p, bb.start_rva)])
                        in_slo_list.append(edge_stk_lo[(p, bb.start_rva)])
                        in_xw_list.append(edge_xmm_w[(p, bb.start_rva)])
                        in_rl_list.append(edge_rl[(p, bb.start_rva)])
                if not in_list:
                    raise LiftError("unreachable_block_in_rpo")
                try:
                    merged = _merge_flow_states(in_list)
                except LiftError as exc:
                    if str(exc) == "mismatched_sp_off":
                        raise LiftError("cfg_sp_drift") from exc
                    raise
                merged_gw = _merge_w_dicts(in_gw_list)
                merged_sw = _merge_w_dicts(in_sw_list)
                merged_slo = _merge_slo_dicts(in_slo_list)
                merged_xw = _merge_xmm_w_dicts(in_xw_list)
                merged_rax_unr = any(r for r, _, _, _, _, _ in in_rl_list)
                merged_rax_unused = all(u for _, _, _, u, _, _ in in_rl_list)
                merged_xmm_unr = all(x for _, x, _, _, _, _ in in_rl_list)
                merged_xunr = set(in_rl_list[0][2])
                for _, _, xs, _, _, _ in in_rl_list[1:]:
                    merged_xunr &= set(xs)
                merged_xunr &= merged.defined_xmms
                allow_clob = (0 in merged.clobbered_xmms) and (0 not in merged.defined_xmms)
                merged_cd = _merge_clobber_id([c[4] for c in in_rl_list], allow_clob)
                merged_ci = _merge_clobber_id([c[5] for c in in_rl_list], allow_clob)
                xunr_tup = tuple(sorted(merged_xunr))
                sig = _state_sig(merged) + (
                    tuple(sorted(merged_gw.items())),
                    tuple(sorted(merged_sw.items())),
                    tuple(sorted(merged_slo.items())),
                    tuple(sorted(merged_xw.items())),
                    merged_rax_unr,
                    merged_rax_unused,
                    merged_xmm_unr,
                    xunr_tup,
                    merged_cd,
                    merged_ci,
                )
                cur_merged_sig[bb.start_rva] = sig
                cur_merged_in[bb.start_rva] = _clone_flow_state(merged)
                cur_merged_in_w[bb.start_rva] = (
                    dict(merged_gw), dict(merged_sw), dict(merged_slo), dict(merged_xw),
                    merged_rax_unr, merged_xmm_unr, set(merged_xunr), merged_rax_unused, merged_cd, merged_ci,
                )
                if prev_merged_sig.get(bb.start_rva) != sig:
                    changed = True

                self._cur_st = _clone_flow_state(merged)
                self._cur_gpr_w = dict(merged_gw)
                self._cur_stk_w = dict(merged_sw)
                self._cur_stk_lo = dict(merged_slo)
                self._cur_xmm_w = dict(merged_xw)
                self._cur_rax_unread = merged_rax_unr
                self._cur_xmm0_unread = merged_xmm_unr
                self._cur_xmm_unread = set(merged_xunr)
                self._cur_rax_from_unused_call = merged_rax_unused
                self._blk_const_rax = None
                self._last_call_clobber_xmm0 = merged_cd
                self._last_icall_clobber_xmm0 = merged_ci
                for ins in bb.insns:
                    self._translate_insn(ins)

                if bb.succs:
                    new_rl = (
                        self._cur_rax_unread,
                        self._cur_xmm0_unread,
                        tuple(sorted(self._cur_xmm_unread)),
                        self._cur_rax_from_unused_call,
                        self._last_call_clobber_xmm0,
                        self._last_icall_clobber_xmm0,
                    )
                    new_w_sig = (
                        tuple(sorted(self._cur_gpr_w.items())),
                        tuple(sorted(self._cur_stk_w.items())),
                        tuple(sorted(self._cur_stk_lo.items())),
                        tuple(sorted(self._cur_xmm_w.items())),
                        new_rl,
                    )
                    for srva in bb.succs:
                        old_es = edge_states.get((bb.start_rva, srva))
                        old_w_sig = (
                            tuple(sorted(edge_gpr_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_w.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_stk_lo.get((bb.start_rva, srva), {}).items())),
                            tuple(sorted(edge_xmm_w.get((bb.start_rva, srva), {}).items())),
                            edge_rl.get((bb.start_rva, srva), (False, False, (), False, None, None)),
                        )
                        new_es = _clone_flow_state(self._cur_st)
                        if old_es is None or _state_sig(old_es) != _state_sig(new_es) or old_w_sig != new_w_sig:
                            changed = True
                        edge_states[(bb.start_rva, srva)] = new_es
                        edge_gpr_w[(bb.start_rva, srva)] = dict(self._cur_gpr_w)
                        edge_stk_w[(bb.start_rva, srva)] = dict(self._cur_stk_w)
                        edge_stk_lo[(bb.start_rva, srva)] = dict(self._cur_stk_lo)
                        edge_xmm_w[(bb.start_rva, srva)] = dict(self._cur_xmm_w)
                        edge_rl[(bb.start_rva, srva)] = new_rl
                elif bb.start_rva not in self.trap_exit_rvas:
                    if self._cur_st.sp_off != 0:
                        raise LiftError("unbalanced_sp_at_exit")

            if it == 0:
                pass1_deref = dict(self.deref_args)
                pass1_cmp_arg = list(self.cmp_arg_imms)
                pass1_cmp_mem = list(self.cmp_mem_imms)
                pass1_cmp_other = list(self.cmp_other_imms)

            prev_merged_sig = cur_merged_sig
            final_merged_in = cur_merged_in
            final_merged_in_w = cur_merged_in_w
            if not changed:
                converged = True
                break

        if not converged:
            raise LiftError("dataflow_not_converged")

        self._reset_codegen_state()
        for bb in sorted(self.blocks, key=lambda b: b.start_rva):
            self._cur_st = _clone_flow_state(final_merged_in[bb.start_rva])
            gw_bb, sw_bb, slo_bb, xw_bb, rax_unr_bb, xmm_unr_bb, xunr_bb, rax_unused_bb, cd_bb, ci_bb = final_merged_in_w[bb.start_rva]
            self._cur_gpr_w = dict(gw_bb)
            self._cur_stk_w = dict(sw_bb)
            self._cur_stk_lo = dict(slo_bb)
            self._cur_xmm_w = dict(xw_bb)
            self._cur_rax_unread = rax_unr_bb
            self._cur_xmm0_unread = xmm_unr_bb
            self._cur_xmm_unread = set(xunr_bb)
            self._cur_rax_from_unused_call = rax_unused_bb
            self._blk_const_rax = None
            self._last_call_clobber_xmm0 = cd_bb
            self._last_icall_clobber_xmm0 = ci_bb
            stmts: list[str] = []
            for ins in bb.insns:
                stmts.extend(self._translate_insn(ins))
            self._block_stmts.append((bb.start_rva, stmts))
            if not bb.succs and bb.start_rva not in self.trap_exit_rvas:
                if self._cur_st.sp_off != 0:
                    raise LiftError("unbalanced_sp_at_exit")

        self.deref_args = pass1_deref
        self.cmp_arg_imms = pass1_cmp_arg
        self.cmp_mem_imms = pass1_cmp_mem
        self.cmp_other_imms = pass1_cmp_other

        mixed_slots = set(self.entry_gpr_slots) & set(self.entry_xmm_slots)
        if mixed_slots:
            if not (self._hard_entry_gpr_slots & set(self.entry_xmm_slots)) and not (mixed_slots <= self._known_entry_xmm):
                raise _RetryEntryXmm(set(self.entry_xmm_slots))
            raise LiftError("mixed_slot_int_and_xmm")
        resolved_entry_xmm: dict[int, str] = {}
        if self.entry_xmm_slots:
            for xi in sorted(self.entry_xmm_slots):
                ks = self.entry_xmm_kinds.get(xi, set())
                if ks == {"f32"} or ("f32" in ks and ks <= {"f32", "sc32"}):
                    resolved_entry_xmm[xi] = "f32"
                elif ks == {"f64"} or ("f64" in ks and ks <= {"f64", "sc64", "sc32"}):
                    resolved_entry_xmm[xi] = "f64"
                else:
                    resolved_entry_xmm[xi] = "f128"

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            if not self._non_tail_rax_ret:
                new_d = self._tail_direct_rax_callees - self.forced_xmm_callees
                new_i = self._tail_icall_rax_sites - self.forced_xmm_icalls
                if new_d or new_i:
                    self.forced_xmm_callees.update(new_d)
                    self.forced_xmm_icalls.update(new_i)
                    raise _RetryForceXmmCallee()

        max_slot = -1
        if self.entry_gpr_slots:
            max_slot = max(max_slot, max(self.entry_gpr_slots))
        if self.entry_xmm_slots:
            max_slot = max(max_slot, max(self.entry_xmm_slots))
        stack_arg_indices: list[tuple[int, int]] = []
        for off in sorted(self.entry_stk_slots):
            idx = 4 + (off - 0x28) // 8
            stack_arg_indices.append((idx, off))
            max_slot = max(max_slot, idx)
        if max_slot >= 16:
            raise LiftError("stack_arg_deep")
        param_kinds: list[str] = [resolved_entry_xmm.get(i, "u64") for i in range(max_slot + 1)]

        if (
            "rax" in self._ret_kinds_seen
            and "xmm0" in self._ret_kinds_seen
            and not self._non_tail_rax_ret
            and self._known_self_sig is None
            and any((not crx) and is_t for _p, crx, is_t in self._self_calls)
        ):
            raise _RetrySelfSig(param_kinds, True)

        if "rax" in self._ret_kinds_seen and "xmm0" in self._ret_kinds_seen:
            raise LiftError("mixed_ret_rax_xmm0")
        if "xmm0" in self._ret_kinds_seen:
            ret_kind = "xmm0_bits"
        elif self._ret_kinds_seen == {"none"} or (self._has_uninit_rax_ret and not self._has_non_tail_self_call):
            ret_kind = "void"
        elif self._ret_widths_seen:
            min_rw = min(self._ret_widths_seen)
            ret_kind = "u8" if min_rw == 1 else ("u16" if min_rw == 2 else "u64")
        else:
            ret_kind = "u64"
        if ret_kind == "xmm0_bits":
            self.used_xmms.add(0)
        else:
            self.used_gprs.add("rax")

        if self._self_calls:
            want_rx = (ret_kind == "xmm0_bits")
            if self._known_self_sig is None:
                need_retry = any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls)
                if need_retry:
                    raise _RetrySelfSig(param_kinds, want_rx)
            else:
                if any(list(cpks) != param_kinds or crx != want_rx for cpks, crx, _it in self._self_calls):
                    raise LiftError("self_rec_sig_mismatch")

        if self._has_indexed_stk and self._min_sp_off < 0:
            self._note_stk_access(self._min_sp_off, -self._min_sp_off)

        all_esc = list(self._escaped_calls) + [(self.rva, ai, e) for _si, ai, e in self._escaped_icalls]
        for _cr, _ai, e_off in all_esc:
            hi_lim = min(0, e_off + 512)
            if self.min_spill_entry_rel > e_off and self.min_spill_entry_rel < hi_lim:
                hi_lim = self.min_spill_entry_rel
            if hi_lim > e_off:
                self._note_stk_access(e_off, hi_lim - e_off)

        frame_lo = ((self.min_stk_off // 16) * 16) if self.min_stk_off is not None else 0
        frame_hi = (((self.max_stk_end + 15) // 16) * 16) if self.max_stk_end is not None else 0
        frame_bytes = max(0, frame_hi - frame_lo)
        if frame_bytes > 262144:
            raise LiftError("frame_too_large")

        stack_reloc: tuple[int, int] | None = None
        post_call_out_masks: dict[int, tuple[int, int]] = {}
        snap_frame_hi = 0
        if all_esc:
            min_e_off = min(e for _cr, _ai, e in all_esc)
            max_e_off = max(e for _cr, _ai, e in all_esc)
            if min_e_off < -262144:
                raise LiftError("stack_escape_frame_too_large")
            snap_frame_hi = (
                self.min_spill_entry_rel
                if (self.min_spill_entry_rel < 0 and max_e_off < self.min_spill_entry_rel)
                else 0
            )
            orig_local_hi_delta = 8 - snap_frame_hi
            max_snap_bytes = min(2048, max(1, snap_frame_hi - min_e_off))
            stack_reloc = (orig_local_hi_delta, max_snap_bytes)
            for cr, ai, e_off in self._escaped_calls:
                if cr == self.rva:
                    continue
                wlen = min(64, max(1, snap_frame_hi - e_off))
                prev_m, prev_l = post_call_out_masks.get(cr, (0, wlen))
                post_call_out_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))

        iat_map = _get_pe_iat_map(self.pe)
        for site in self._icall_sites:
            h = site["hint"]
            if h["kind"] == "reg":
                origin = h.get("origin")
                if isinstance(origin, str) and origin.startswith("rip:"):
                    gr = int(origin.split(":", 1)[1], 16)
                    if gr in iat_map or (0 <= gr < 0x10000000):
                        h["slot"] = self._alloc_icall_global_slot(gr)
                elif isinstance(origin, str):
                    m_mem = re.match(r"^mem:[a-z0-9]+\+0x([0-9a-f]+)$", origin)
                    if m_mem:
                        disp = int(m_mem.group(1), 16)
                        if 0 <= disp < 4096 and (disp & 7) == 0:
                            h["slot"] = _vtable_slot_for_disp(disp)
                            h["extra_slots"] = [ICALL_FNPTR_SLOT_BASE]
                if "slot" not in h:
                    h["slot"] = (ICALL_FNPTR_SLOT_BASE + (int(h["entry_arg"]) % 8)) if "entry_arg" in h else ICALL_FNPTR_SLOT_BASE
            elif "slot" not in h:
                h["slot"] = ICALL_FNPTR_SLOT_BASE

        icall_out_masks: dict[int, tuple[int, int]] = {}
        snap_hi_ic = snap_frame_hi if all_esc else (self.min_spill_entry_rel if self.min_spill_entry_rel < 0 else 0)
        for site_i, ai, e_off in self._escaped_icalls:
            h_site = self._icall_sites[site_i]["hint"]
            wlen = min(64, max(1, snap_hi_ic - e_off))
            for slot in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                prev_m, prev_l = icall_out_masks.get(slot, (0, wlen))
                icall_out_masks[slot] = (prev_m | (1 << ai), min(prev_l, wlen))

        slot_iw: dict[int, dict[int, list[int]]] = {}
        slot_xw: dict[int, dict[int, list[int]]] = {}
        all_ic_slots: set[int] = set()
        for site in self._icall_sites:
            h_site = site["hint"]
            site_iw = site.get("int_w", {})
            site_xw = site.get("xmm_w", {})
            for sl in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                all_ic_slots.add(sl)
                iw_map = slot_iw.setdefault(sl, {})
                for s_idx, w_val in site_iw.items():
                    iw_map.setdefault(int(s_idx), []).append(int(w_val))
                xw_map = slot_xw.setdefault(sl, {})
                for s_idx, w_val in site_xw.items():
                    xw_map.setdefault(int(s_idx), []).append(int(w_val))

        slot_arities: dict[int, tuple[int, int]] = {}
        for sl in sorted(all_ic_slots):
            ni_final = 0xCB000000
            for s_idx, vals in slot_iw.get(sl, {}).items():
                ni_final |= (min(vals) << (s_idx * 3))
            nx_final = 0xCAFE0000
            for s_idx, vals in slot_xw.get(sl, {}).items():
                w_m = _join_xmm_w(vals)
                w_final = 3 if w_m == 0 else w_m
                nx_final |= (w_final << (s_idx * 2))
            slot_arities[sl] = (ni_final, nx_final)

        self._icall_meta = {
            "slot_arities": {str(sl): [int(v[0]), int(v[1])] for sl, v in sorted(slot_arities.items())},
            "icall_out_masks": {str(sl): [int(m), int(w)] for sl, (m, w) in sorted(icall_out_masks.items())},
            "icall_globals": sorted(self._icall_globals),
            "icall_global_slots": [[int(gr), int(sl)] for gr, sl in sorted(self._icall_global_slots.items())],
            "icall_fnptr_args": sorted(self._icall_fnptr_args),
            "has_reg_call": bool(self._icall_has_reg_call),
            "has_icall": bool(self._icall_sites),
            "site_count": len(self._icall_sites),
        }

        df = DagLiftedFunc(
            rva=self.rva,
            size=self.sz,
            symbol=f"w64_sub_{self.rva:08x}",
            ret_kind=ret_kind,
            param_kinds=param_kinds,
            used_gprs=sorted(g for g in self.used_gprs if g != "rsp"),
            used_xmms=sorted(set(self.used_xmms) | set(self.used_ymms)),
            uses_flags=self.uses_flags,
            frame_lo=frame_lo,
            frame_bytes=frame_bytes,
            deref_args=self.deref_args,
            read_globals=self.read_globals,
            ext_callees=self.ext_callees,
            referenced_labels=self.referenced_labels,
            entry_stack_arg_offs=stack_arg_indices,
            block_stmts=self._block_stmts,
            branch_count=self.branch_count,
            cmp_arg_imms=self.cmp_arg_imms,
            cmp_mem_imms=self.cmp_mem_imms,
            cmp_other_imms=self.cmp_other_imms,
            used_ymms=sorted(self.used_ymms),
            stack_reloc=stack_reloc,
            post_call_out_masks=post_call_out_masks,
            ext_arg_masks=dict(self.ext_arg_masks),
            v2=True,
        )
        setattr(df, "_v8_uninit_stk_relax", bool(self._used_uninit_stk_relax))
        return df, self.loop_scc_groups


# --- from phase5_cfg_v13_lifter.py:_V13Translator ---
class _V13Translator(_V11Translator):
    """V13 translator fixing stale static b_ai deref_args attribution and partial mov aliases."""

    def _eval_mem(
        self,
        ins: Any,
        op: Any,
        access_w: int,
        *,
        is_write: bool = False,
        is_lea: bool = False,
    ) -> tuple[str, bool, int | None]:
        saved_deref = dict(self.deref_args)
        addr_expr, is_stk, soff = super()._eval_mem(
            ins, op, access_w, is_write=is_write, is_lea=is_lea
        )
        if (
            not is_stk
            and not is_lea
            and op.type == X86_OP_MEM
            and op.mem.segment == 0
            and op.mem.base not in (0, X86_REG_RIP)
            and op.mem.index == 0
        ):
            st = self._cur_st
            assert st is not None
            bname = ins.reg_name(op.mem.base)
            b_canon = GPR_TABLE[bname][0]
            if b_canon not in st.stk_alias:
                self.deref_args = saved_deref
                eff_ai = st.arg_alias.get(b_canon)
                if eff_ai is not None:
                    disp = int(op.mem.disp)
                    mn, mx = self.deref_args.get(eff_ai, (disp, disp + access_w))
                    self.deref_args[eff_ai] = (min(mn, disp), max(mx, disp + access_w))
        return addr_expr, is_stk, soff

    def _translate_insn(self, ins: Any) -> list[str]:
        m = ins.mnemonic
        ops = ins.operands
        stmts = super()._translate_insn(ins)
        st = self._cur_st
        if (
            st is not None
            and m in ("mov", "movabs")
            and len(ops) >= 2
            and ops[0].type == X86_OP_REG
            and ops[0].size < 8
        ):
            dc = GPR_TABLE[ins.reg_name(ops[0].reg)][0]
            if dc != "rsp":
                st.arg_alias.pop(dc, None)
                st.stk_alias.pop(dc, None)
        return stmts

    def translate_v13_func(self) -> tuple[DagLiftedFunc, list[list[int]]]:
        df, lgs = self.translate_v11_func()
        all_esc = list(self._escaped_calls) + [(self.rva, ai, e) for _si, ai, e in self._escaped_icalls]
        if all_esc:
            max_e_off = max(e for _cr, _ai, e in all_esc)
            snap_frame_hi = (
                self.min_spill_entry_rel
                if (self.min_spill_entry_rel < 0 and max_e_off < self.min_spill_entry_rel)
                else 0
            )
            new_pc_masks: dict[int, tuple[int, int]] = {}
            for cr, ai, e_off in self._escaped_calls:
                if cr == self.rva:
                    continue
                wlen = min(256, max(1, snap_frame_hi - e_off))
                prev_m, prev_l = new_pc_masks.get(cr, (0, wlen))
                new_pc_masks[cr] = (prev_m | (1 << ai), min(prev_l, wlen))
            if new_pc_masks:
                df.post_call_out_masks = new_pc_masks
            if self._escaped_icalls and isinstance(self._icall_meta, dict):
                ic_masks: dict[int, tuple[int, int]] = {}
                for site_i, ai, e_off in self._escaped_icalls:
                    h_site = self._icall_sites[site_i]["hint"]
                    wlen = min(256, max(1, snap_frame_hi - e_off))
                    for slot in [int(h_site["slot"])] + [int(s) for s in h_site.get("extra_slots", [])]:
                        prev_m, prev_l = ic_masks.get(slot, (0, wlen))
                        ic_masks[slot] = (prev_m | (1 << ai), min(prev_l, wlen))
                if ic_masks:
                    self._icall_meta["icall_out_masks"] = {
                        str(sl): [int(m), int(w)] for sl, (m, w) in sorted(ic_masks.items())
                    }
        return df, lgs


__all__ = ['resolve_chunk_src_path', 'annotations', 'Counter', 'defaultdict', 'deque', 'ProcessPoolExecutor', 'ThreadPoolExecutor', 'as_completed', 'dataclass', 'field', 'Path', 'Any', 'Callable', 'CS_ARCH_X86', 'CS_MODE_64', 'Cs', 'X86_OP_IMM', 'X86_OP_MEM', 'X86_OP_REG', 'X86_REG_GS', 'X86_REG_RIP', 'DEFAULT_MXCSR_OR', 'RUNTIME_INCLUDE_DIR', 'get_active_config', '_cfg_chkstk_rvas', 'get_default_db', 'get_sandbox_layout', 'StagedLedger', 'MutantSpec', 'generate_auto_mutants', 'MOCK_SLOT_STRIDE', 'PeContext', 'RelocatedCoff', 'Win64Double', 'Win64Float', 'Win64Mock', 'Win64MockV2', 'Win64Sandbox', 'Win64Vec4f', 'check_norm_asm_match', 'compile_win64_obj', 'diff_win64_fast', 'is_writable_rva', 'parse_and_relocate_coff', 'pe_func_sha256', 'rva_to_off', '_STUB_MEMCPY', '_STUB_MEMSET', '_get_pe_iat_map', '_get_pe_tls_index_rva', 'Win64SandboxV4', 'Win64SandboxV3', 'Win64RosettaSandboxV2', 'Win64RosettaSandbox', 'diff_win64_fast_v2', 'diff_win64_fast_v1', 'VERIFIED_STATUSES', '_is_dead_vptest_flag_mut', '_is_dead_tzcnt_flag_mut', 'check_v10_hygiene', '_collect_v10_exclusions', '_collect_v10_predirty_vas', '_rss_mb', '_merge_clobber_id', '_is_flags_preserving_mnem', '_expand_true_cc_facts', '_prune_same_flags_dead_edges_v13', '_filter_swisstable_dead_skip_empty_v13', '_render_v5_cpp', '_pack_compatible_chunks', '_strip_cpp_casts', '_split_top_cmp', '_is_equiv_guarded_zero_stk_if', '_is_equiv_boundary_mut', '_extract_func_mutants', '_extract_v8_mutants', '_build_v8_enriched_rec', '_disasm_insns_v9', '_extract_jtbl_disc_hint', '_extract_v9_mutants', '_build_v9_enriched_rec', '_V9_WORKER_CTX', '_get_v9_worker_ctx', '_DagTranslator', '_DummyOp', '_param_decl', 'render_dag_cpp', 'serialize_dag_spec', '_is_self_and_logic_flags', '_collect_external_excludes', '_LoopTranslator', '_CfgTranslator', '_V128Translator', '_V4Translator', '_V5Translator', '_IcallV2Translator', '_V8Translator', '_V9Translator', '_V10Translator', '_V11Translator', '_V13Translator']
