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
from typing import Any, Callable, Iterable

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


_FUNC_HDR_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+svm_va_([0-9a-fA-F]{8})\s*\(')
_EXTERN_CALLEE_DECL_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+__svm_va_([0-9a-fA-F]{8})\s*\(([^)]*)\)(?:\s*__attribute__\(\([^)]*\)\))?\s*;\s*$')


_VT_CACHE: dict[Any, dict[str, list[int | None]]] = {}
_IMG_CACHE: dict[Any, Callable[[int, int], bytes | None]] = {}


def _recovered_vtables() -> dict[str, list[int | None]]:
    """Class -> the slots (function VAs) of its primary vtable, from the active target's recovered symbols."""
    t = _T.try_get_target()
    path = t.recovered_symbols if t is not None else None
    if path is None or not path.exists():
        return {}
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _VT_CACHE:
        doc = json.loads(path.read_text(encoding="utf-8"))
        out: dict[str, list[int | None]] = {}
        for cls, rec in doc.get("classes", {}).items():
            prim = [v for v in rec.get("vtables", []) if int(v.get("offset_to_top", 0)) == 0]
            if prim:
                out[cls] = [int(x, 16) if isinstance(x, str) else x for x in prim[0].get("slots", [])]
        _VT_CACHE.clear()
        _VT_CACHE[key] = out
    return _VT_CACHE[key]


def _read_only_image() -> Callable[[int, int], bytes | None] | None:
    """(va, size) -> the active target's bytes there, only inside a loadable segment that is not writable."""
    t = _T.try_get_target()
    if t is None:
        return None
    try:
        st = t.elf_path.stat()
        key = (str(t.elf_path), st.st_mtime_ns, st.st_size)  # the file as it is now (a target may be rebuilt)
        if key in _IMG_CACHE:
            return _IMG_CACHE[key]
        elf = t.elf_path.read_bytes()
        every = _T.read_load_segments(elf)
        segs = [sg for sg in every if not sg.flags & 2]  # PF_W
        base = every[0].vaddr if every else 0  # Target.base_vaddr
    except (OSError, ValueError):
        return None

    def read(va: int, size: int) -> bytes | None:
        a = va + base
        for sg in segs:
            if sg.vaddr <= a and a + size <= sg.vaddr + sg.filesz:
                off = sg.offset + a - sg.vaddr
                return elf[off : off + size]
        return None

    _IMG_CACHE.clear()
    _IMG_CACHE[key] = read
    return read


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
    Pass("direct_callee_fusion", 2, ("direct_callees_fused",),
         "`__svm_va_X(` -> `svm_va_X(` when the callee's corpus signature matches the declaration", True),
    Pass("div8_helpers", 2, (), "8-bit `div`/`idiv` inline asm -> svm::udiv8 / svm::sdiv8", True),
    Pass("dead_flags", 2, ("dead_flags_removed",), "flag assignments no path reads (liveness over the function's control flow)"),
    Pass("unused_temps", 2, ("unused_locals_pruned",), "`_r`/`_a`/`_b` temporaries left unused inside flag blocks"),
    Pass("fallthrough_gotos", 2, ("fallthrough_gotos_removed",), "`goto L;` immediately followed by `L:`"),
    Pass("dead_labels", 2, ("dead_labels_removed",), "labels nothing jumps to"),
    Pass("if_else_diamonds", 2, ("structured_if_else",), "`if (c) goto E; T goto X; E: F X:` -> if/else"),
    Pass("forward_skip_ifs", 2, ("structured_ifs",), "`if (c) goto S; B S:` -> `if (!c) { B }`"),
    Pass("identity_folding", 2, ("folded_identities",), "`reg + 0ULL` and self-assignments"),
    Pass("condition_fusion", 2, ("fused_conditions",), "a cmp/test flag block feeding one `if (fl_..)` -> one condition"),
    Pass("do_while_loops", 2, ("structured_loops",), "`L: B if (c) goto L;` -> do-while"),
    Pass("cast_cleanup", 2, (), "redundant casts, offset formatting, double parentheses"),
    Pass("switch_recovery", 1, ("switches_recovered",),
         "jump-table switches on addresses -> switches on the table index (entries read from the read-only image)"),
    Pass("param_recovery", 1, ("call_args_zeroed",), "zeros for the arguments a direct callee never reads (callee summaries)"),
    Pass("stack_slots", 1, ("stack_slots_promoted",), "simulated stack slots -> named locals when no stack address escapes"),
    Pass("dead_stores", 1, ("dead_stores_removed",), "assignments to locals no path reads (pure right-hand side)"),
    Pass("stack_frame_elision", 2, ("stack_frames_elided",), "the simulated stack frame when nothing reads it"),
    Pass("unused_locals", 2, ("unused_locals_pruned",), "unused flag, YMM and callee-saved register locals"),
    Pass("virtual_calls", 1, ("virtual_slots_named",),
         "loads from the vtable of `this` -> named slot constants of its recovered class"),
    Pass("field_names", 1, ("fields_named",),
         "loads and stores through `this` at recovered field offsets -> members of a packed struct of the layout"),
    Pass("musttail", 2, ("musttail_annotated",), "SVM_MUSTTAIL on signature-matching indirect tail calls; callee name comments"),
    Pass("symbol_comments", 3, (), "recovered symbol, role and struct-field comments"),
    Pass("call_arg_types", 1, ("call_args_typed",),
         "`/*ptr*/`, `/*int*/`, `/*f32*/`... before each argument a direct callee reads (typed callee summaries)"),
)
PASS_NAMES: tuple[str, ...] = tuple(p.name for p in PASSES)
ALL_PASSES: frozenset[str] = frozenset(PASS_NAMES)


def pass_set_version(disabled: frozenset[str] = frozenset()) -> str:
    """Identity of the enabled pass set and versions (part of every cached verdict's key)."""
    return ",".join(f"{p.name}@{p.version}" for p in PASSES if p.name not in disabled)


def deobfuscate_function_cpp(
    cpp: str,
    va: int | None = None,
    sym_map: dict[int, dict[str, Any]] | None = None,
    struct_layouts: dict[str, list[dict[str, Any]]] | None = None,
    disabled: frozenset[str] = frozenset(),
    applied: list[str] | None = None,
    fuse_vas: dict[int, str] | None = None,
    summaries: dict[int, Any] | None = None,
    vtables: dict[str, list[int | None]] | None = None,
    read_image: Callable[[int, int], bytes | None] | None = None,
) -> tuple[str, dict[str, int]]:
    """Apply the passes (sysvmatch.ir_passes, on the statement-level IR) to one lifted C++20 function.

    `disabled`: pass names (PASSES) to skip. `applied`: if given, receives the names of passes that changed the text.
    `fuse_vas`: callee VA -> definition name, for direct_callee_fusion. `summaries`: callee VA -> the parameters
    it reads (`callee_summaries`, a set, or `typed_summaries`, parameter -> kind), for param_recovery and
    call_arg_types. `vtables`: class -> primary vtable slots, for virtual_calls (default: the target's recovered
    symbols). `read_image`: (va, size) -> bytes of the target's read-only segments, for switch_recovery (default:
    the active target's)."""
    from sysvmatch import ir, ir_passes

    stats = {k: 0 for k in _FUNC_STATS}
    stats["lines_before"] = len(cpp.splitlines())
    f = ir.parse_function(cpp)
    if va is None:
        va = f.va
    ctx = ir_passes.Ctx(stats, va, sym_map, struct_layouts, dict(fuse_vas or {}), dict(summaries or {}),
                        _recovered_vtables() if vtables is None else vtables,
                        _read_only_image() if read_image is None else read_image)
    text = ir.print_function(f)
    for name in ir_passes.PIPELINE:
        if name in disabled:
            continue
        ir_passes.PASS_FUNCS[name](f, ctx)
        new = ir.print_function(f)
        if new != text and applied is not None and name not in applied:
            applied.append(name)
        text = new
    if not text.endswith("\n"):
        text += "\n"
    stats["lines_after"] = len(text.splitlines())
    return text, stats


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
    "folded_identities", "direct_callees_fused", "stack_slots_promoted", "dead_stores_removed", "call_args_zeroed",
    "switches_recovered", "virtual_slots_named", "fields_named", "call_args_typed",
    "lines_before",
    "lines_after",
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


def callee_summaries(shard_texts: Iterable[str], only: Iterable[int] | None = None) -> dict[int, frozenset[str]]:
    """The parameters each lifted function in the shards may read (sysvmatch.ir_passes.used_params), to a
    fixpoint over the call graph: a call reads only the arguments its callee reads. Starting from nothing read,
    the result is the least solution, so a parameter that is only passed around a cycle is unread.

    `only`: VAs to summarize (default: every definition); calls to the rest keep all their arguments. Leave out
    functions whose body can be replaced at run time (hooks), since a replacement may read more."""
    from sysvmatch import ir, ir_passes

    funcs: dict[int, str] = {}
    for text in shard_texts:
        lines = text.splitlines()
        for va, si, ej in shard_function_spans(lines):
            funcs[va] = "\n".join(lines[si : ej + 1]) + "\n"
    if only is not None:
        keep = set(only)
        funcs = {va: t for va, t in funcs.items() if va in keep}
    callers: dict[int, set[int]] = {}
    for va, text in funcs.items():
        for m in ir_passes._DIRECT_CALL_RE.finditer(text.split("{", 1)[-1]):
            callers.setdefault(int(m.group(1), 16), set()).add(va)
    summ: dict[int, frozenset[str]] = {va: frozenset() for va in funcs}
    work = sorted(funcs)
    queued = set(work)
    while work:
        va = work.pop()
        queued.discard(va)
        new = summ[va] | ir_passes.used_params(ir.parse_function(funcs[va]), summ)
        if new != summ[va]:
            summ[va] = new
            for c in callers.get(va, ()):
                if c not in queued:
                    queued.add(c)
                    work.append(c)
    return summ


def typed_summaries(shard_texts: Iterable[str], summaries: dict[int, frozenset[str]]) -> dict[int, dict[str, str]]:
    """`summaries` (callee_summaries) with each read parameter's kind (sysvmatch.ir_passes.param_kinds): a
    parameter passed unchanged to a callee parameter of kind `ptr` is a `ptr` too (to a fixpoint)."""
    from sysvmatch import ir, ir_passes

    kinds: dict[int, dict[str, str]] = {}
    flows: list[tuple[int, int, str, str]] = []
    for text in shard_texts:
        lines = text.splitlines()
        for va, si, ej in shard_function_spans(lines):
            if va not in summaries or va in kinds:
                continue
            k, fl = ir_passes.param_kinds(ir.parse_function("\n".join(lines[si : ej + 1]) + "\n"), summaries[va])
            kinds[va] = k
            flows += [(va, callee, cp, own) for callee, cp, own in fl]
    changed = True
    while changed:
        changed = False
        for va, callee, cp, own in flows:
            if kinds.get(callee, {}).get(cp) == "ptr" and kinds[va].get(own) == "int":
                kinds[va][own] = "ptr"
                changed = True
    return kinds


def deobfuscate_shard_cpp(
    shard_text: str,
    sym_map: dict[int, dict[str, Any]] | None = None,
    struct_layouts: dict[str, list[dict[str, Any]]] | None = None,
    direct_callee_map: dict[int, tuple[str, str, int]] | None = None,
    disabled_by_va: dict[int, frozenset[str]] | None = None,
    applied_by_va: dict[int, list[str]] | None = None,
    summaries: dict[int, Any] | None = None,
    memo: dict | None = None,
    vtables: dict[str, list[int | None]] | None = None,
    read_image: Callable[[int, int], bytes | None] | None = None,
) -> tuple[str, dict[str, int]]:
    """Apply the passes to every function in a multi-function shard .cpp file.

    `disabled_by_va`: passes to skip per function (ALL_PASSES leaves a function exactly as lifted).
    `applied_by_va`: if given, receives each function's passes that changed its text.
    `memo`: a dict reused across calls with the same other arguments (the gate's trials), so a function whose
    text and disabled passes are unchanged is not processed again."""
    disabled_by_va = disabled_by_va or {}
    agg = {k: 0 for k in _FUNC_STATS}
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
            key = (fn_src, fva, frozenset(dis))
            if memo is not None and key in memo:
                deob_fn, st, app0 = memo[key]
                app = list(app0)
            else:
                deob_fn, st = deobfuscate_function_cpp(fn_src, va=fva, sym_map=sym_map, struct_layouts=struct_layouts,
                                                       disabled=dis, applied=app, fuse_vas=fuse_vas,
                                                       summaries=summaries, vtables=vtables, read_image=read_image)
                if memo is not None:
                    memo[key] = (deob_fn, st, tuple(app))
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
