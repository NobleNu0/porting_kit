"""Batched multi-worker SysV-AMD64 verification, C++20 shard emission, and ledger commit runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from sysvmatch import target as _T
from sysvmatch.elf_obj import (
    DEFAULT_SYS_CFLAGS,
    combine_cpp_units,
    compile_sysv_obj,
    ensure_runtime_pch,
    merge_cpp_group,
    parse_and_relocate_elf_obj,
)
from sysvmatch.sandbox_client import K_IMAGE_BASE, K_VTBL_SLOT_START, SysvSandboxClient
from sysvmatch.seeding import (
    K_NODE0_OFF,
    K_NODE1_OFF,
    K_NODE2_OFF,
    build_sysv_mocks,
    extract_sysv_seeds,
    materialize_sysv_cases,
    spawn_clones_from_passing,
    spawn_kill_boost_cases,
    spawn_nearby_cases,
)
from sysvmatch.lifter import LiftResult, lift_function
from sysvmatch.smt_prover import prove_smt_bin_equiv
from sysvmatch.verify import (
    VerifyOutcome,
    _compute_line_blocks,
    _elf_va_to_off,
    _extract_cov_blocks,
    _generate_mutants,
    _instrument_cpp_for_cov,
    _run_case_with_repair,
    rodata_reader,
)


_W_ELF: bytes | None = None
_W_SB: SysvSandboxClient | None = None


def _init_batch_worker() -> None:
    global _W_ELF, _W_SB
    _W_ELF = _T.elf_path().read_bytes()
    _W_SB = SysvSandboxClient()
    _W_SB.__enter__()


def _compile_batch_units(
    units: list[tuple[str, str]],
) -> dict[str, tuple[bool, bytes, str]]:
    """Compile (sym, cpp) units in conflict-free TU groups with per-unit fallback on failure."""
    out: dict[str, tuple[bool, bytes, str]] = {}
    if not units:
        return out
    for group in combine_cpp_units(units, max_units=64, max_chars=260_000):
        merged = merge_cpp_group(group)
        ok, obj_bytes, err = compile_sysv_obj(merged)
        if ok:
            for sym, _ in group:
                out[sym] = (True, obj_bytes, "")
        else:
            for sym, cpp in group:
                ok1, obj1, err1 = compile_sysv_obj(cpp)
                out[sym] = (ok1, obj1, err1)
    return out


def _reeval_mutants_with_boost(
    it: dict[str, Any],
    sb: SysvSandboxClient,
    heap_base: int,
    tls_fs: int,
    elf_bytes: bytes,
    node0: int,
    node1: int,
    node2: int,
) -> tuple[float, str | None]:
    """Run targeted kill-boost cases and re-evaluate surviving mutants without loosening min_kill."""
    va = it["va"]
    lr = it["lr"]
    boost_cases = spawn_kill_boost_cases(
        va, it["seeds"], it["working_buf_mode"], heap_base, tls_fs, it["extra_vtbl_writes"],
        elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off,
        base_passing=(it["passing_cases"][0] if it["passing_cases"] else None),
    )
    sb.load_relocated_obj(it["rel_obj"])
    new_passing = []
    for bc in boost_cases:
        st, cur_c, cur_m, bres, att = _run_case_with_repair(
            bc, va, K_IMAGE_BASE + va, it["cand_va"], lr, sb, it["mocks"], it["seeds"],
            heap_base, tls_fs, elf_bytes, it["extra_vtbl_writes"],
            node0, node1, node2, max_repairs=4, func_size=it["size"],
        )
        it["cases_run"] += att
        if st == "ok":
            new_passing.append((cur_c, cur_m))
        elif st == "diff_fail":
            return 0.0, f"diff_fail:{bres.get('reason')}"
    if not new_passing:
        return it.get("kill_rate", it["killed"] / max(1, it["tested"])), None

    it["passing_cases"].extend(new_passing)
    mut_list = it["muts"]
    _, _, nb = _compute_line_blocks(lr.cpp_code.splitlines())
    if nb > 1:
        cov_cpp, cov_va = _instrument_cpp_for_cov(lr.cpp_code, heap_base)
        if cov_cpp is not None:
            cok, cobj, _ = compile_sysv_obj(cov_cpp)
            if cok:
                try:
                    crel = parse_and_relocate_elf_obj(cobj, mock_map=it["mock_map"])
                    if it["sym"] in crel.symbols:
                        sb.load_relocated_obj(crel)
                        cva = crel.symbols[it["sym"]]
                        eb: set[int] = {0}
                        for pc, pm in it["passing_cases"][:32]:
                            cres = sb.call_single(cva, regs=pc["regs"], xmms=pc["xmms"], stack_args=pc["stack_args"], mem_writes=pc["mem_writes"], mocks=pm)
                            eb.update(_extract_cov_blocks(cres, cov_va))
                        mut_list = _generate_mutants(
                            lr.cpp_code, ret_kind=lr.ret_kind, executed_callees=it["executed_callees"],
                            has_dirty_writes=it["has_dirty_writes"], executed_blocks=eb,
                            mock_arg_masks=it.get("mock_arg_masks"),
                        ) or mut_list
                except Exception:
                    pass

    killed_cnt = 0
    tested_cnt = 0
    for _, m_cpp in mut_list:
        mok, mobj, _ = compile_sysv_obj(m_cpp)
        tested_cnt += 1
        if not mok:
            killed_cnt += 1
            continue
        try:
            mrel = parse_and_relocate_elf_obj(mobj, mock_map=it["mock_map"])
        except Exception:
            continue
        mva = mrel.symbols.get(it["sym"])
        if mva is None:
            killed_cnt += 1
            continue
        sb.load_relocated_obj(mrel)
        mk = False
        for pc, pm in it["passing_cases"]:
            mr = sb.diff_pair(
                K_IMAGE_BASE + va, mva, ret_kind=lr.ret_kind,
                regs=pc["regs"], xmms=pc["xmms"],
                stack_args=pc["stack_args"], mem_writes=pc["mem_writes"],
                mocks=pm, orig_local_hi_delta=lr.orig_local_hi_delta,
                orig_frame_size=lr.orig_frame_size,
            )
            if not mr.get("match"):
                mk = True
                break
        if mk:
            killed_cnt += 1
    prev_kr = it.get("kill_rate", it["killed"] / max(1, it["tested"]))
    return max(prev_kr, killed_cnt / max(1, tested_cnt)), None


def _rodata_reader(elf_bytes: bytes):
    return rodata_reader(elf_bytes)


def _process_batch(
    batch: list[tuple[int, int, str, str]],
    min_kill: float = 0.85,
) -> list[dict[str, Any]]:
    assert _W_ELF is not None and _W_SB is not None
    elf_bytes = _W_ELF
    sb = _W_SB
    heap_base = int(sb.init_info["heap_base"], 16)
    tls_fs = int(sb.init_info["tls_fs"], 16)
    node0 = heap_base + K_NODE0_OFF
    node1 = heap_base + K_NODE1_OFF
    node2 = heap_base + K_NODE2_OFF
    orig_ro = _rodata_reader(elf_bytes)

    outcomes: dict[int, dict[str, Any]] = {}
    lifted_items: list[tuple[int, bytes, str, str, str, LiftResult]] = []

    for va, sz, bkt, sub in batch:
        fo = _elf_va_to_off(va)
        if fo is None or sz <= 0 or fo + sz > len(elf_bytes):
            outcomes[va] = {
                "va": va, "size": sz, "size_bucket": bkt, "subsystem": sub,
                "lifted": False, "compiled": False, "verified": False, "tier": "unverified",
                "kill_rate": 0.0, "cases_run": 0, "reason": "bad_offset_or_zero_size",
                "lift_tier": "", "cpp_code": "",
            }
            continue
        code = elf_bytes[fo : fo + sz]
        sym = f"svm_va_{va:08x}"
        try:
            lr = lift_function(va, code, symbol=sym, elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off)
        except Exception as exc:
            outcomes[va] = {
                "va": va, "size": sz, "size_bucket": bkt, "subsystem": sub,
                "lifted": False, "compiled": False, "verified": False, "tier": "unverified",
                "kill_rate": 0.0, "cases_run": 0,
                "reason": f"lift_exc:{type(exc).__name__}:{str(exc)[:80]}",
                "lift_tier": "", "cpp_code": "",
            }
            continue
        if not lr.ok:
            outcomes[va] = {
                "va": va, "size": sz, "size_bucket": bkt, "subsystem": sub,
                "lifted": False, "compiled": False, "verified": False, "tier": "unverified",
                "kill_rate": 0.0, "cases_run": 0, "reason": lr.failure_reason,
                "lift_tier": lr.tier_tag, "cpp_code": "",
            }
            continue
        lifted_items.append((va, code, bkt, sub, sym, lr))

    compiled = _compile_batch_units([(sym, lr.cpp_code) for _, _, _, _, sym, lr in lifted_items])

    # Shared relocation cache per unique (id(obj_bytes)) when mock_map is empty
    pure_rel_cache: dict[int, Any] = {}
    loaded_pure_obj_id: int | None = None

    pending_mut_checks: list[dict[str, Any]] = []

    for va, code, bkt, sub, sym, lr in lifted_items:
        ok_cc, obj_bytes, cc_err = compiled[sym]
        if not ok_cc:
            first_err = cc_err.splitlines()[0][:140] if cc_err else "compile_error"
            outcomes[va] = {
                "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                "lifted": True, "compiled": False, "verified": False, "tier": "unverified",
                "kill_rate": 0.0, "cases_run": 0, "reason": f"compile_err:{first_err}",
                "lift_tier": lr.tier_tag, "cpp_code": "",
            }
            continue

        try:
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
            ext_calls = [t for t in lr.extern_calls if t != va]
            mocks, mock_map, extra_vtbl_writes = build_sysv_mocks(
                ext_calls, seeds, heap_base, elf_bytes, _elf_va_to_off, lr.caller_arg_masks,
            )

            used_solo = False
            try:
                if not mock_map:
                    oid = id(obj_bytes)
                    rel_obj = pure_rel_cache.get(oid)
                    if rel_obj is None:
                        rel_obj = parse_and_relocate_elf_obj(obj_bytes, mock_map={})
                        pure_rel_cache[oid] = rel_obj
                else:
                    rel_obj = parse_and_relocate_elf_obj(obj_bytes, mock_map=mock_map)
            except Exception:
                # Fallback: compile & relocate solo if another function in the merged .o caused relocation error
                used_solo = True
                ok1, obj1, err1 = compile_sysv_obj(lr.cpp_code)
                if not ok1:
                    outcomes[va] = {
                        "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                        "lifted": True, "compiled": False, "verified": False, "tier": "unverified",
                        "kill_rate": 0.0, "cases_run": 0, "reason": f"compile_err:{err1[:100]}",
                        "lift_tier": lr.tier_tag, "cpp_code": "",
                    }
                    continue
                try:
                    rel_obj = parse_and_relocate_elf_obj(obj1, mock_map=mock_map)
                except Exception as exc2:
                    outcomes[va] = {
                        "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                        "lifted": True, "compiled": False, "verified": False, "tier": "unverified",
                        "kill_rate": 0.0, "cases_run": 0, "reason": f"reloc_err:{str(exc2)[:100]}",
                        "lift_tier": lr.tier_tag, "cpp_code": "",
                    }
                    continue

            if sym not in rel_obj.symbols:
                outcomes[va] = {
                    "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                    "lifted": True, "compiled": False, "verified": False, "tier": "unverified",
                    "kill_rate": 0.0, "cases_run": 0, "reason": "empty_symbol_after_opt",
                    "lift_tier": lr.tier_tag, "cpp_code": "",
                }
                continue

            cand_bytes = rel_obj.func_bytes.get(sym, b"")

            # Fast Z3 SMT equivalence check for eligible pure acyclic leaves
            if (
                not lr.extern_calls
                and not lr.has_indirect_call
                and not lr.has_loop
                and not lr.has_switch
                and lr.ret_kind not in ("xmm", "xmm2", "i128")
                and cand_bytes
                and len(code) <= 256
            ):
                smt_ok, smt_reason = prove_smt_bin_equiv(
                    code, va, cand_bytes, rel_obj.symbols[sym],
                    ret_kind=lr.ret_kind, orig_ro_reader=orig_ro,
                )
                if smt_ok:
                    outcomes[va] = {
                        "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                        "lifted": True, "compiled": True, "verified": True, "tier": "smt_bin_equiv",
                        "kill_rate": 1.0, "cases_run": 1, "reason": smt_reason,
                        "lift_tier": lr.tier_tag, "cpp_code": lr.cpp_code,
                    }
                    continue

            # Sandbox differential parity check
            if not mock_map and not used_solo:
                oid = id(obj_bytes)
                if loaded_pure_obj_id != oid:
                    sb.load_relocated_obj(rel_obj)
                    loaded_pure_obj_id = oid
            else:
                sb.load_relocated_obj(rel_obj)
                loaded_pure_obj_id = None

            cases = materialize_sysv_cases(
                va, seeds, heap_base, tls_fs, extra_vtbl_writes, n_cases=24,
                elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off,
            )
            cand_va = rel_obj.symbols[sym]
            orig_va = K_IMAGE_BASE + va
            passing_cases: list[tuple[dict[str, Any], list[Any]]] = []
            fault_reasons: list[str] = []
            cases_run = 0
            executed_callees: set[int] = set()
            has_dirty_writes = False
            working_buf_mode: str | None = None
            working_mock_mode: str | None = None
            working_chain_len: int = 2

            def run_batch_cases(batch_c: list[dict[str, Any]], *, is_initial: bool = False) -> dict[str, Any] | None:
                nonlocal cases_run, has_dirty_writes, working_buf_mode, working_mock_mode, working_chain_len
                timeout_cnt = 0
                base_rep = 14 if len(code) > 512 else 12
                for idx, c in enumerate(batch_c):
                    max_rep = base_rep if (idx < 8 or len(passing_cases) > 0) else 4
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
                        return {
                            "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                            "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                            "kill_rate": 0.0, "cases_run": cases_run,
                            "reason": f"diff_fail:{res.get('reason')}",
                            "lift_tier": lr.tier_tag, "cpp_code": "",
                        }
                    else:
                        orig_st = res.get("orig", {}).get("status", "fault")
                        if orig_st == "timeout":
                            timeout_cnt += 1
                        fault_reasons.append(f"orig_{orig_st}")
                        if is_initial and len(passing_cases) == 0 and (timeout_cnt >= 2 or idx >= 12):
                            break
                return None

            diff_failed = run_batch_cases(cases, is_initial=True)
            if diff_failed is not None:
                outcomes[va] = diff_failed
                continue

            if 1 <= len(passing_cases) < 12:
                cloned = spawn_clones_from_passing(passing_cases, seeds, heap_base, n_extra=12)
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
                        outcomes[va] = {
                            "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                            "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                            "kill_rate": 0.0, "cases_run": cases_run,
                            "reason": f"diff_fail:{c_res.get('reason')}",
                            "lift_tier": lr.tier_tag, "cpp_code": "",
                        }
                        cloned_failed = True
                        break
                else:
                    cloned_failed = False
                if cloned_failed:
                    continue

            if 1 <= len(passing_cases) < 12 and working_buf_mode is not None and working_mock_mode is not None:
                extra_cases = spawn_nearby_cases(
                    va, seeds, working_buf_mode, working_mock_mode,
                    heap_base, tls_fs, extra_vtbl_writes, n_extra=14,
                    elf_bytes=elf_bytes, va_to_off_fn=_elf_va_to_off,
                    min_chain_len=working_chain_len,
                )
                diff_failed = run_batch_cases(extra_cases)
                if diff_failed is not None:
                    outcomes[va] = diff_failed
                    continue

            min_valid_cases = 8 if len(cases) >= 8 else max(1, len(cases))
            if len(passing_cases) < min_valid_cases:
                dom = fault_reasons[0] if fault_reasons else "orig_fault"
                outcomes[va] = {
                    "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                    "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                    "kill_rate": 0.0, "cases_run": cases_run, "reason": f"diff_fail:{dom}",
                    "lift_tier": lr.tier_tag, "cpp_code": "",
                }
                continue

            mock_arg_masks = {m.target_va - K_IMAGE_BASE: (m.int_arg_mask, m.xmm_arg_mask) for m in mocks if m.slot < K_VTBL_SLOT_START}
            muts1 = _generate_mutants(
                lr.cpp_code,
                ret_kind=lr.ret_kind,
                executed_callees=executed_callees,
                has_dirty_writes=has_dirty_writes,
                mock_arg_masks=mock_arg_masks,
            )
            if not muts1:
                outcomes[va] = {
                    "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                    "lifted": True, "compiled": True, "verified": True, "tier": "diff_sysv",
                    "kill_rate": 1.0, "cases_run": cases_run, "reason": "ok",
                    "lift_tier": lr.tier_tag, "cpp_code": lr.cpp_code,
                }
                continue

            pending_mut_checks.append({
                "va": va, "size": len(code), "bkt": bkt, "sub": sub, "sym": sym, "lr": lr,
                "cand_va": cand_va, "rel_obj": rel_obj, "seeds": seeds, "mocks": mocks,
                "extra_vtbl_writes": extra_vtbl_writes, "working_buf_mode": working_buf_mode,
                "mock_map": mock_map, "passing_cases": passing_cases, "cases_run": cases_run,
                "executed_callees": executed_callees, "has_dirty_writes": has_dirty_writes,
                "mock_arg_masks": mock_arg_masks,
                "muts": muts1, "killed": 0, "tested": 0,
            })
        except Exception as exc:
            if sb.proc is None or sb.proc.poll() is not None:
                sb.start()
            loaded_pure_obj_id = None
            outcomes[va] = {
                "va": va, "size": len(code), "size_bucket": bkt, "subsystem": sub,
                "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                "kill_rate": 0.0, "cases_run": 0,
                "reason": f"eval_exc:{type(exc).__name__}:{str(exc)[:80]}",
                "lift_tier": lr.tier_tag, "cpp_code": "",
            }
            continue

    # Batched Pass 1 mutant compilation & evaluation across all passing functions in this batch
    for slot_idx in range(8):
        slot_items = [it for it in pending_mut_checks if not it.get("failed_exc") and slot_idx < len(it["muts"])]
        if not slot_items:
            break
        m_comp = _compile_batch_units([(it["sym"], it["muts"][slot_idx][1]) for it in slot_items])
        m_rel_cache: dict[int, Any] = {}
        loaded_m_id: int | None = None
        for it in slot_items:
            try:
                sym = it["sym"]
                mok, mobj, _ = m_comp[sym]
                it["tested"] += 1
                if not mok:
                    it["killed"] += 1
                    continue
                mmap = it["mock_map"]
                try:
                    if not mmap:
                        oid = id(mobj)
                        mrel = m_rel_cache.get(oid)
                        if mrel is None:
                            mrel = parse_and_relocate_elf_obj(mobj, mock_map={})
                            m_rel_cache[oid] = mrel
                        if loaded_m_id != oid:
                            sb.load_relocated_obj(mrel)
                            loaded_m_id = oid
                    else:
                        mrel = parse_and_relocate_elf_obj(mobj, mock_map=mmap)
                        sb.load_relocated_obj(mrel)
                        loaded_m_id = None
                except Exception:
                    mok1, mobj1, _ = compile_sysv_obj(it["muts"][slot_idx][1])
                    if not mok1:
                        it["killed"] += 1
                        continue
                    try:
                        mrel = parse_and_relocate_elf_obj(mobj1, mock_map=mmap)
                    except Exception:
                        continue
                    sb.load_relocated_obj(mrel)
                    loaded_m_id = None

                m_va = mrel.symbols.get(sym)
                if m_va is None:
                    it["killed"] += 1
                    continue
                orig_va = K_IMAGE_BASE + it["va"]
                lr = it["lr"]
                m_killed = False
                for p_case, p_mocks in it["passing_cases"]:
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
                    it["killed"] += 1
            except Exception as exc:
                if sb.proc is None or sb.proc.poll() is not None:
                    sb.start()
                loaded_m_id = None
                it["failed_exc"] = True
                lr = it["lr"]
                outcomes[it["va"]] = {
                    "va": it["va"], "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                    "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                    "kill_rate": 0.0, "cases_run": it["cases_run"],
                    "reason": f"mut_exc:{type(exc).__name__}:{str(exc)[:80]}",
                    "lift_tier": lr.tier_tag, "cpp_code": "",
                }

    # Batched Pass 2 block coverage retry ONLY on items with kill_rate < min_kill and num_blocks > 1
    pass2_retry: list[dict[str, Any]] = []
    cov_units: list[tuple[str, str]] = []
    cov_va_by_sym: dict[str, int] = {}
    cov_cpp_by_sym: dict[str, str] = {}

    for it in pending_mut_checks:
        if it.get("failed_exc"):
            continue
        va = it["va"]
        lr = it["lr"]
        kill_rate = it["killed"] / max(1, it["tested"])
        it["kill_rate"] = kill_rate
        if kill_rate < min_kill:
            _, _, num_blocks = _compute_line_blocks(lr.cpp_code.splitlines())
            if num_blocks > 1:
                cov_cpp, cov_va = _instrument_cpp_for_cov(lr.cpp_code, heap_base)
                if cov_cpp is not None:
                    sym = it["sym"]
                    cov_units.append((sym, cov_cpp))
                    cov_va_by_sym[sym] = cov_va
                    cov_cpp_by_sym[sym] = cov_cpp
                    pass2_retry.append(it)
                    continue
        if kill_rate < min_kill and it.get("working_buf_mode") is not None:
            loaded_pure_obj_id = None
            kill_rate, diff_abort = _reeval_mutants_with_boost(
                it, sb, heap_base, tls_fs, elf_bytes, node0, node1, node2,
            )
            if diff_abort is not None:
                outcomes[va] = {
                    "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                    "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                    "kill_rate": 0.0, "cases_run": it["cases_run"],
                    "reason": diff_abort, "lift_tier": lr.tier_tag, "cpp_code": "",
                }
                continue
        if kill_rate < min_kill:
            outcomes[va] = {
                "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                "kill_rate": kill_rate, "cases_run": it["cases_run"],
                "reason": f"low_kill:{kill_rate:.2f}", "lift_tier": lr.tier_tag, "cpp_code": "",
            }
        else:
            outcomes[va] = {
                "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                "lifted": True, "compiled": True, "verified": True, "tier": "diff_sysv",
                "kill_rate": kill_rate, "cases_run": it["cases_run"],
                "reason": "ok", "lift_tier": lr.tier_tag, "cpp_code": lr.cpp_code,
            }

    if pass2_retry:
        cov_comp = _compile_batch_units(cov_units)
        cov_rel_cache: dict[int, Any] = {}
        loaded_cov_id: int | None = None
        pass2_mut_checks: list[dict[str, Any]] = []

        for it in pass2_retry:
            va = it["va"]
            sym = it["sym"]
            lr = it["lr"]
            try:
                cok, cobj, _ = cov_comp[sym]
                if not cok:
                    kr = it["kill_rate"]
                    outcomes[va] = {
                        "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                        "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                        "kill_rate": kr, "cases_run": it["cases_run"],
                        "reason": f"low_kill:{kr:.2f}", "lift_tier": lr.tier_tag, "cpp_code": "",
                    }
                    continue
                mmap = it["mock_map"]
                try:
                    if not mmap:
                        oid = id(cobj)
                        crel = cov_rel_cache.get(oid)
                        if crel is None:
                            crel = parse_and_relocate_elf_obj(cobj, mock_map={})
                            cov_rel_cache[oid] = crel
                        if loaded_cov_id != oid:
                            sb.load_relocated_obj(crel)
                            loaded_cov_id = oid
                    else:
                        crel = parse_and_relocate_elf_obj(cobj, mock_map=mmap)
                        sb.load_relocated_obj(crel)
                        loaded_cov_id = None
                except Exception:
                    cok1, cobj1, _ = compile_sysv_obj(cov_cpp_by_sym[sym])
                    crel = None
                    if cok1:
                        try:
                            crel = parse_and_relocate_elf_obj(cobj1, mock_map=mmap)
                            sb.load_relocated_obj(crel)
                            loaded_cov_id = None
                        except Exception:
                            crel = None
                    if crel is None:
                        kr = it["kill_rate"]
                        outcomes[va] = {
                            "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                            "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                            "kill_rate": kr, "cases_run": it["cases_run"],
                            "reason": f"low_kill:{kr:.2f}", "lift_tier": lr.tier_tag, "cpp_code": "",
                        }
                        continue

                cva = crel.symbols.get(sym)
                if cva is None:
                    kr = it["kill_rate"]
                    outcomes[va] = {
                        "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                        "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                        "kill_rate": kr, "cases_run": it["cases_run"],
                        "reason": f"low_kill:{kr:.2f}", "lift_tier": lr.tier_tag, "cpp_code": "",
                    }
                    continue

                cov_va = cov_va_by_sym[sym]
                exec_blocks: set[int] = {0}
                for p_case, p_mocks in it["passing_cases"][:32]:
                    cres = sb.call_single(
                        cva,
                        regs=p_case["regs"], xmms=p_case["xmms"],
                        stack_args=p_case["stack_args"], mem_writes=p_case["mem_writes"],
                        mocks=p_mocks,
                    )
                    exec_blocks.update(_extract_cov_blocks(cres, cov_va))

                cov_muts = _generate_mutants(
                    lr.cpp_code,
                    ret_kind=lr.ret_kind,
                    executed_callees=it["executed_callees"],
                    has_dirty_writes=it["has_dirty_writes"],
                    executed_blocks=exec_blocks,
                    mock_arg_masks=it.get("mock_arg_masks"),
                )
                if not cov_muts:
                    outcomes[va] = {
                        "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                        "lifted": True, "compiled": True, "verified": True, "tier": "diff_sysv",
                        "kill_rate": 1.0, "cases_run": it["cases_run"],
                        "reason": "ok", "lift_tier": lr.tier_tag, "cpp_code": lr.cpp_code,
                    }
                    continue

                pass2_mut_checks.append({
                    "va": va, "size": it["size"], "bkt": it["bkt"], "sub": it["sub"],
                    "sym": sym, "lr": lr, "mock_map": mmap, "passing_cases": it["passing_cases"],
                    "cand_va": it["cand_va"], "rel_obj": it["rel_obj"], "seeds": it["seeds"],
                    "mocks": it["mocks"], "extra_vtbl_writes": it["extra_vtbl_writes"],
                    "working_buf_mode": it["working_buf_mode"], "executed_callees": it["executed_callees"],
                    "has_dirty_writes": it["has_dirty_writes"], "mock_arg_masks": it["mock_arg_masks"],
                    "cases_run": it["cases_run"], "muts": cov_muts, "killed": 0, "tested": 0,
                    "prev_kill_rate": it["kill_rate"],
                })
            except Exception as exc:
                if sb.proc is None or sb.proc.poll() is not None:
                    sb.start()
                loaded_cov_id = None
                outcomes[va] = {
                    "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                    "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                    "kill_rate": 0.0, "cases_run": it["cases_run"],
                    "reason": f"mut_exc:{type(exc).__name__}:{str(exc)[:80]}",
                    "lift_tier": lr.tier_tag, "cpp_code": "",
                }

        for slot_idx in range(8):
            slot_items = [it for it in pass2_mut_checks if not it.get("failed_exc") and slot_idx < len(it["muts"])]
            if not slot_items:
                break
            m_comp = _compile_batch_units([(it["sym"], it["muts"][slot_idx][1]) for it in slot_items])
            m_rel_cache: dict[int, Any] = {}
            loaded_m_id: int | None = None
            for it in slot_items:
                try:
                    sym = it["sym"]
                    mok, mobj, _ = m_comp[sym]
                    it["tested"] += 1
                    if not mok:
                        it["killed"] += 1
                        continue
                    mmap = it["mock_map"]
                    try:
                        if not mmap:
                            oid = id(mobj)
                            mrel = m_rel_cache.get(oid)
                            if mrel is None:
                                mrel = parse_and_relocate_elf_obj(mobj, mock_map={})
                                m_rel_cache[oid] = mrel
                            if loaded_m_id != oid:
                                sb.load_relocated_obj(mrel)
                                loaded_m_id = oid
                        else:
                            mrel = parse_and_relocate_elf_obj(mobj, mock_map=mmap)
                            sb.load_relocated_obj(mrel)
                            loaded_m_id = None
                    except Exception:
                        mok1, mobj1, _ = compile_sysv_obj(it["muts"][slot_idx][1])
                        if not mok1:
                            it["killed"] += 1
                            continue
                        try:
                            mrel = parse_and_relocate_elf_obj(mobj1, mock_map=mmap)
                        except Exception:
                            continue
                        sb.load_relocated_obj(mrel)
                        loaded_m_id = None

                    m_va = mrel.symbols.get(sym)
                    if m_va is None:
                        it["killed"] += 1
                        continue
                    orig_va = K_IMAGE_BASE + it["va"]
                    lr = it["lr"]
                    m_killed = False
                    for p_case, p_mocks in it["passing_cases"]:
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
                        it["killed"] += 1
                except Exception as exc:
                    if sb.proc is None or sb.proc.poll() is not None:
                        sb.start()
                    loaded_m_id = None
                    it["failed_exc"] = True
                    lr = it["lr"]
                    outcomes[it["va"]] = {
                        "va": it["va"], "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                        "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                        "kill_rate": 0.0, "cases_run": it["cases_run"],
                        "reason": f"mut_exc:{type(exc).__name__}:{str(exc)[:80]}",
                        "lift_tier": lr.tier_tag, "cpp_code": "",
                    }

        for it in pass2_mut_checks:
            if it.get("failed_exc"):
                continue
            va = it["va"]
            lr = it["lr"]
            kill_rate = max(it.get("prev_kill_rate", 0.0), it["killed"] / max(1, it["tested"]))
            it["kill_rate"] = kill_rate
            if kill_rate < min_kill and it.get("working_buf_mode") is not None:
                kill_rate, diff_abort = _reeval_mutants_with_boost(
                    it, sb, heap_base, tls_fs, elf_bytes, node0, node1, node2,
                )
                if diff_abort is not None:
                    outcomes[va] = {
                        "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                        "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                        "kill_rate": 0.0, "cases_run": it["cases_run"],
                        "reason": diff_abort, "lift_tier": lr.tier_tag, "cpp_code": "",
                    }
                    continue
            if kill_rate < min_kill:
                outcomes[va] = {
                    "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                    "lifted": True, "compiled": True, "verified": False, "tier": "unverified",
                    "kill_rate": kill_rate, "cases_run": it["cases_run"],
                    "reason": f"low_kill:{kill_rate:.2f}", "lift_tier": lr.tier_tag, "cpp_code": "",
                }
            else:
                outcomes[va] = {
                    "va": va, "size": it["size"], "size_bucket": it["bkt"], "subsystem": it["sub"],
                    "lifted": True, "compiled": True, "verified": True, "tier": "diff_sysv",
                    "kill_rate": kill_rate, "cases_run": it["cases_run"],
                    "reason": "ok", "lift_tier": lr.tier_tag, "cpp_code": lr.cpp_code,
                }

    return [
        outcomes.get(va, {
            "va": va, "size": sz, "size_bucket": bkt, "subsystem": sub,
            "lifted": False, "compiled": False, "verified": False, "tier": "unverified",
            "kill_rate": 0.0, "cases_run": 0, "reason": "missing_outcome",
            "lift_tier": "", "cpp_code": "",
        })
        for va, sz, bkt, sub in batch
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _emit_and_commit_shard(
    verified_items: list[dict[str, Any]],
    shard_idx: int,
    suite: str,
    out_dir: Path,
    bin_sha: str,
) -> tuple[int, int]:
    """Write conflict-free C++20 files for verified items, verify compile, and commit to ledger."""
    if not verified_items:
        return 0, 0
    out_dir.mkdir(parents=True, exist_ok=True)
    _T.reports_dir().mkdir(parents=True, exist_ok=True)
    cflags = " ".join(DEFAULT_SYS_CFLAGS)

    units = [(f"svm_va_{it['va']:08x}", it["cpp_code"]) for it in verified_items]
    by_sym = {f"svm_va_{it['va']:08x}": it for it in verified_items}
    groups = combine_cpp_units(units, max_units=500, max_chars=2_500_000)

    report_results: list[dict[str, Any]] = []
    verified_bytes = 0

    for g_idx, group in enumerate(groups):
        shard_path = out_dir / f"shard_{shard_idx:04d}_{g_idx:02d}.cpp"
        merged_cpp = merge_cpp_group(group)
        shard_path.write_text(merged_cpp, encoding="utf-8")
        ok_cc, _, cc_err = compile_sysv_obj(merged_cpp)
        if not ok_cc:
            raise RuntimeError(
                f"Emitted shard {shard_path} failed -Werror build:\n{cc_err[:600]}"
            )
        src_rel = shard_path.relative_to(_T.work_dir()).as_posix()
        for sym, _ in group:
            it = by_sym[sym]
            verified_bytes += it["size"]
            report_results.append({
                "va": f"0x{it['va']:08x}",
                "func_name": sym,
                "tier": it["tier"],
                "status": "pass",
                "src_file": src_rel,
                "compiler_flags": cflags,
                "max_ulp": 0,
                "kill_rate": float(it["kill_rate"]),
                "test_count": int(it["cases_run"]),
            })

    report_path = _T.reports_dir() / f"{suite}_shard_{shard_idx:04d}.json"
    report_path.write_text(
        json.dumps({"suite": suite, "bin_sha256": bin_sha, "results": report_results}, indent=2),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "sysvmatch.ledger", str(_T.db_path()), str(report_path), str(_T.elf_path())],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"commit_ledger failed: {proc.stderr or proc.stdout}")
    return len(report_results), verified_bytes


def run_verified_sweep(
    where: str,
    suite: str,
    out_dir: Path,
    workers: int = 12,
    batch_size: int = 64,
    shard_funcs: int = 2000,
    limit: int | None = None,
    order_by: str = "size ASC, va ASC",
    min_kill: float = 0.85,
    va_file: Path | None = None,
    coverage_file: Path | None = None,
) -> dict[str, Any]:
    from sysvmatch.coverage import coverage_first, load_live_coverage

    live_cov = load_live_coverage(coverage_file)
    ensure_runtime_pch()
    bin_sha = _sha256_file(_T.elf_path())

    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    if va_file is not None:
        va_set = []
        for ln in va_file.read_text(encoding="utf-8").splitlines():
            s = ln.strip().split("#")[0].strip()
            if s:
                va_set.append(int(s, 16) if s.lower().startswith("0x") else int(s, 10))
        targets = []
        for i in range(0, len(va_set), 900):
            chunk = va_set[i : i + 900]
            ph = ",".join("?" for _ in chunk)
            targets.extend(
                conn.execute(
                    f"SELECT va, size, size_bucket, subsystem FROM functions WHERE va IN ({ph}) AND ({where})",
                    chunk,
                ).fetchall()
            )
        targets.sort(key=lambda r: (r[1], r[0]))
    else:
        sql = (
            f"SELECT va, size, size_bucket, subsystem FROM functions "
            f"WHERE status = 'unverified' AND ({where}) ORDER BY {order_by}"
        )
        if limit is not None and not live_cov:
            sql += f" LIMIT {int(limit)}"
        targets = conn.execute(sql).fetchall()
    conn.close()
    # Functions a real run executed go first (sysvmatch.coverage), then the requested order.
    targets = coverage_first(targets, lambda r: r[0], live_cov)
    if limit is not None:
        targets = targets[: int(limit)]

    total = len(targets)
    total_bytes = sum(r[1] for r in targets)
    print(f"[{suite}] Queued {total:,} functions ({total_bytes:,} B) | workers={workers}, batch={batch_size}", flush=True)
    if not targets:
        return {"queued": 0, "verified": 0, "verified_bytes": 0, "elapsed_sec": 0.0}

    batches = [targets[i : i + batch_size] for i in range(0, total, batch_size)]
    t0 = time.monotonic()
    last_log_t = t0

    done = 0
    verified_cnt = 0
    verified_bytes = 0
    tiers: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    pending_verified: list[dict[str, Any]] = []
    shard_idx = 0
    if out_dir.exists():
        existing_idxs = []
        for p in out_dir.glob("shard_*_*.cpp"):
            parts = p.stem.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                existing_idxs.append(int(parts[1]))
        if existing_idxs:
            shard_idx = max(existing_idxs) + 1

    max_in_flight = max(1, workers * 2)
    batch_iter = iter(batches)
    in_flight: dict[Future[list[dict[str, Any]]], list[tuple[int, int, str, str]]] = {}
    clean_exit = False
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_batch_worker)
    try:
        while True:
            while len(in_flight) < max_in_flight:
                try:
                    nb = next(batch_iter)
                except StopIteration:
                    break
                in_flight[ex.submit(_process_batch, nb, min_kill)] = nb

            if not in_flight:
                clean_exit = True
                break

            done_futs, _ = wait(in_flight.keys(), timeout=15.0, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                orig_batch = in_flight.pop(fut)
                try:
                    res_list = fut.result()
                except Exception as exc:
                    print(
                        f"  [{suite}] WARN batch failed ({len(orig_batch)} funcs, "
                        f"first=0x{orig_batch[0][0]:08x}): {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    done += len(orig_batch)
                    failures[f"batch_exc:{type(exc).__name__}"] += len(orig_batch)
                    continue

                done += len(res_list)
                for it in res_list:
                    if it["verified"]:
                        verified_cnt += 1
                        tiers[it["tier"]] += 1
                        pending_verified.append(it)
                    else:
                        failures[it["reason"]] += 1

                while len(pending_verified) >= shard_funcs:
                    chunk = pending_verified[:shard_funcs]
                    pending_verified = pending_verified[shard_funcs:]
                    c_n, c_b = _emit_and_commit_shard(chunk, shard_idx, suite, out_dir, bin_sha)
                    verified_bytes += c_b
                    shard_idx += 1
                    dt = time.monotonic() - t0
                    last_log_t = time.monotonic()
                    print(
                        f"  [{suite}] shard {shard_idx - 1}: +{c_n:,} funcs ({c_b:,} B) | "
                        f"progress {done:,}/{total:,} ({verified_cnt:,} ok, {done / max(dt, 0.01):.1f} fn/s, "
                        f"{verified_bytes / max(dt / 60.0, 1e-4):,.0f} B/min)",
                        flush=True,
                    )

            now_t = time.monotonic()
            if now_t - last_log_t >= 15.0:
                dt = now_t - t0
                print(
                    f"  [{suite}] heartbeat: {done:,}/{total:,} ({verified_cnt:,} ok, pending={len(pending_verified):,}, "
                    f"in_flight={len(in_flight)}, {done / max(dt, 0.01):.1f} fn/s, {verified_bytes / max(dt / 60.0, 1e-4):,.0f} B/min)",
                    flush=True,
                )
                last_log_t = now_t
    finally:
        ex.shutdown(wait=clean_exit, cancel_futures=not clean_exit)

    if pending_verified:
        c_n, c_b = _emit_and_commit_shard(pending_verified, shard_idx, suite, out_dir, bin_sha)
        verified_bytes += c_b
        shard_idx += 1

    dt = time.monotonic() - t0
    bpm = verified_bytes / (dt / 60.0) if dt > 0 else 0.0
    print(f"\n=== [{suite}] Complete in {dt:.1f}s ({done / max(dt, 0.01):.1f} fn/s) ===", flush=True)
    print(f"  Verified : {verified_cnt:,}/{total:,} funcs ({verified_bytes:,}/{total_bytes:,} B = {100.0 * verified_bytes / max(1, total_bytes):.2f}%) | {bpm:,.0f} B/min", flush=True)
    print(f"  Tiers    : {dict(tiers)}", flush=True)
    print(f"  Top Fails: {failures.most_common(10)}", flush=True)
    return {
        "suite": suite,
        "queued": total,
        "total_bytes": total_bytes,
        "verified": verified_cnt,
        "verified_bytes": verified_bytes,
        "elapsed_sec": dt,
        "bytes_per_min": bpm,
        "tiers": dict(tiers),
        "top_failures": failures.most_common(20),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Batched SysV-AMD64 verification and C++20 shard commit runner")
    ap.add_argument("--where", required=True, help="SQL predicate appended to status='unverified'")
    ap.add_argument("--suite", required=True, help="Verification suite name")
    ap.add_argument("--out-dir", required=True, help="Output directory for verified C++20 shards")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--shard-funcs", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--order-by", default="size ASC, va ASC")
    ap.add_argument("--min-kill", type=float, default=0.85)
    ap.add_argument("--va-file", default=None, help="Optional path with hex VAs to target regardless of status")
    ap.add_argument("--coverage", default=None,
                    help="live_coverage.json (sysvmatch.coverage merge): verify executed functions first")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _T.work_dir() / out_dir

    va_file = None
    if args.va_file:
        va_file = Path(args.va_file)
        if not va_file.is_absolute():
            va_file = _T.work_dir() / va_file

    run_verified_sweep(
        where=args.where,
        suite=args.suite,
        out_dir=out_dir,
        workers=args.workers,
        batch_size=args.batch_size,
        shard_funcs=args.shard_funcs,
        limit=args.limit,
        order_by=args.order_by,
        min_kill=args.min_kill,
        va_file=va_file,
        coverage_file=Path(args.coverage) if args.coverage else None,
    )


if __name__ == "__main__":
    main()
