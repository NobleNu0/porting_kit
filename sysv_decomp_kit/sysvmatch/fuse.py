"""Fuse the shard corpus into native objects for a Linux (ELF) host, as a sequence of small stages.

``build_corpus`` targets Windows (COFF DLL / static library). This builder targets the machine it runs on and is
organised as separate stages with a manifest between them (roadmap 3.6), so each stage can be tested on its own
and unchanged objects are not rebuilt:

  collect     admitted override bodies (sysvmatch.overrides), then the shard stages (and, with ``complete``,
              ``complete_unverified*`` and ``complete_overrides``), then ``pic_dups``; absorbed functions of
              admitted rewrite groups are excluded, and the build fails if anything outside a group reaches one
  parse       every ``svm_va_X`` definition; the first one of a VA wins
  transform   per file: drop definitions an earlier file already supplied, widen call sites to each callee's
              stack arity (complete), de-obfuscate (``deobfuscate="obj"`` or ``"diff"``; each changed function
              ships de-obfuscated only with evidence, sysvmatch.deobf_gate), turn function-address constants
              into native pointers (guest code is never mapped, so this is always on)
  support     one generated translation unit: dispatch table, native pointers for rewritten code-address
              constants, a trampoline through the GOT slot for every called PLT stub (imports resolve when the
              guest data is loaded), a named-fault stub for every other called guest function that has no body,
              the fault handler and (with ``coverage``) the coverage writer
  compile     clang++ per file, skipped when the source text and flags are unchanged
  link args   ``--defsym=__svm_va_X=svm_va_X`` for every called function that has a body, so lifted calls go
              straight to the native function

The host links ``objects`` with ``link_args`` and maps the guest data (``sysvmatch.guest_bundle``) at the image
base with ``svm_standalone_linux.hpp``. Output: ``<work_dir>/build_host/`` and ``fuse_manifest.json`` in it.

Usage: python -m sysvmatch.fuse [--complete] [--coverage] [--deobfuscate {off,obj,diff} [--strict-deobf]]
                               [--jobs N] [--exclude-file vas.txt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from sysvmatch import overrides as _overrides
from sysvmatch import target as _T
from sysvmatch.build_corpus import (
    COVERAGE_CFLAGS,
    NO_COVERAGE_CFLAGS,
    collect_shards,
    reconcile_call_arity,
    rewrite_code_ptrs,
    shards_root,
    strip_superseded_defs,
)

MANIFEST_NAME = "fuse_manifest.json"
DEF_RE = re.compile(
    r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+svm_va_([0-9a-fA-F]{8})\s*\(([^)]*)\)\s*(?:__attribute__\(\(alias|\{|$)',
    re.M,
)
ALIAS_RE = re.compile(r'svm_va_([0-9a-fA-F]{8})\s*\([^)]*\)\s*__attribute__\(\(alias\(')
CALLEE_RE = re.compile(r"(?<![A-Za-z0-9_])__svm_va_([0-9a-fA-F]{8})\b")
LIFTED_FIXED_PARAMS = 14  # 6 integer registers + 8 vector registers; the rest are stack slots


def host_cflags(image_base: int, opt: str = "O2", march: str = "x86-64-v3", coverage: bool = False,
                portable: bool = False) -> list[str]:
    """Host compiler flags. `portable` builds the runtime's portable paths, as an ARM64 build compiles them: x86
    intrinsics through SIMDe ($SIMDE_INCLUDE) and no inline assembly, so an x86-64 host can run and check them."""
    flags = [
        "-std=c++20", f"-{opt}", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti", "-fno-stack-protector",
        "-fPIC", f"-march={march}", f"-DSVM_FIXED_IMAGE_BASE=0x{image_base:x}ULL", "-DSVM_NAMED_FAULTS=1",
        "-Wall", "-Wextra", "-Werror", "-Wno-unused-command-line-argument",
    ]
    if coverage:
        flags.extend(COVERAGE_CFLAGS)
    if portable:
        simde = os.environ.get("SIMDE_INCLUDE")
        if not simde:
            raise SystemExit("--portable needs $SIMDE_INCLUDE: the directory that contains simde/")
        flags.extend(["-DSVM_FORCE_PORTABLE_SIMD", "-DSVM_FORCE_PORTABLE_RUNTIME", "-isystem", simde])
    return flags


@dataclass
class Definition:
    va: int
    file: Path
    ret: str
    n_params: int


@dataclass
class FuseResult:
    out_dir: Path
    objects: list[Path]
    link_args: list[str]
    defined: dict[int, Definition]
    missing: list[int]
    manifest: dict = field(default_factory=dict)


# ---- stage: collect ------------------------------------------------------------------------------------------
def stage_collect(complete: bool, allow_unproven_groups: bool = False) -> tuple[list[Path], "_overrides.Admission"]:
    """Files in priority order, and the override admission. Fails when a rewrite group is not closed."""
    from sysvmatch.indexer import relative_relocs

    shards, pics = collect_shards(include_complete=complete)
    adm = _overrides.admit_from_disk(shards_root(), _T.db_path(), complete=complete,
                                     allow_unproven_groups=allow_unproven_groups)
    files = adm.files + shards + pics
    _overrides.enforce_closed_groups(adm, files, relative_relocs(_T.get_target()))
    return files, adm


# ---- stage: parse --------------------------------------------------------------------------------------------
def parse_definitions(text: str) -> list[tuple[int, str, int]]:
    """(va, return type, parameter count) of every svm_va_X definition or alias in one file."""
    out = []
    for m in DEF_RE.finditer(text):
        params = m.group(3).strip()
        n = 0 if params in ("", "void") else len([p for p in params.split(",") if p.strip()])
        out.append((int(m.group(2), 16), m.group(1), n))
    return out


def stage_parse(files: list[Path], texts: dict[Path, str], excluded: frozenset[int]) -> tuple[dict[int, Definition], dict[Path, set[int]]]:
    """First definition wins; returns it, plus the VAs each file must drop (already defined earlier, or excluded)."""
    defined: dict[int, Definition] = {}
    drop: dict[Path, set[int]] = {}
    for f in files:
        for va, ret, n in parse_definitions(texts[f]):
            if va in excluded or va in defined:
                drop.setdefault(f, set()).add(va)
            else:
                defined[va] = Definition(va, f, ret, n)
    return defined, drop


# ---- stage: transform ----------------------------------------------------------------------------------------
def transform_text(text: str, drop: set[int], def_nstk: dict[int, int], codeptr_vas: frozenset[int],
                   gate: Callable[[str], str] | None = None) -> tuple[str, dict]:
    stats = {"dropped": 0, "arity_widened": 0, "arity_skipped": 0, "code_ptrs": []}
    if drop:
        text, stats["dropped"] = strip_superseded_defs(text, frozenset(drop))
    if def_nstk:
        text, stats["arity_widened"], stats["arity_skipped"] = reconcile_call_arity(text, def_nstk)
    if gate is not None:  # de-obfuscation sees the text as compiled, before the code-pointer token rewrite
        text = gate(text)
    if codeptr_vas:
        text, used = rewrite_code_ptrs(text, codeptr_vas)
        stats["code_ptrs"] = sorted(used)
    return text, stats


# ---- stage: support TU ---------------------------------------------------------------------------------------
def plt_slot(read, va: int) -> int | None:
    """GOT slot RVA that the PLT-style stub at `va` jumps through (`[endbr64] [bnd] jmp [rip+disp32]`), else None."""
    b = read(va, 16)
    if not b:
        return None
    i = 4 if b[:4] == b"\xf3\x0f\x1e\xfa" else 0
    if b[i : i + 1] == b"\xf2":
        i += 1
    if b[i : i + 2] != b"\xff\x25":
        return None
    disp = int.from_bytes(b[i + 2 : i + 6], "little", signed=True)
    return va + i + 6 + disp


def with_exceptions(flags: list[str]) -> list[str]:
    """Flags for a unit with guest exception landing pads (SVM_EH_TRY) or the exception runtime."""
    return ["-fexceptions" if f == "-fno-exceptions" else f for f in flags]


def support_source(defined: dict[int, Definition], sizes: dict[int, int], missing: list[int],
                   codeptrs: set[int], coverage: bool, plt: dict[int, int] | None = None,
                   image_base: int = 0) -> str:
    plt = plt or {}
    vas = sorted(defined)

    lines = [
        "// Generated by sysvmatch.fuse: dispatch table, native code pointers, missing-function stubs.",
        "#include <algorithm>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cstdlib>",
        "#define SVM_FAULT_IMPLEMENTATION",
        '#include "svm_fault.hpp"',
        "#define SVM_EH_IMPLEMENTATION",
        '#include "svm_eh.hpp"',
    ]
    if coverage:
        lines += ["#define SVM_COVERAGE_IMPLEMENTATION", '#include "svm_coverage.hpp"']
    lines.append("")
    lines += [f'extern "C" void svm_va_{va:08x}();' for va in vas]
    lines += [
        "",
        "struct SvmFuncTableEntry { std::uint64_t va; std::uint32_t size; std::uint32_t flags; void* fn_ptr; };",
        "static const SvmFuncTableEntry kFuncTable[] = {",
        *(f"    {{0x{va:08x}ULL, {sizes.get(va, 0)}u, 0u, reinterpret_cast<void*>(&svm_va_{va:08x})}}," for va in vas),
        "    {~0ULL, 0u, 0u, nullptr},  // sentinel, not counted",
        "};",
        "static constexpr std::size_t kFuncCount = sizeof(kFuncTable) / sizeof(kFuncTable[0]) - 1;",
        "",
        'extern "C" const SvmFuncTableEntry* svm_get_func_table(std::size_t* count) {',
        "    if (count) *count = kFuncCount;",
        "    return kFuncTable;",
        "}",
        'extern "C" void* svm_lookup_func(std::uint64_t va) {',
        "    const auto* end = kFuncTable + kFuncCount;",
        "    const auto* it = std::lower_bound(kFuncTable, end, va,",
        "        [](const SvmFuncTableEntry& e, std::uint64_t v) { return e.va < v; });",
        "    return (it != end && it->va == va) ? it->fn_ptr : nullptr;",
        "}",
        "",
        "// Native pointers for function-address constants (sysvmatch.build_corpus.rewrite_code_ptrs).",
        *(f'extern "C" void* const svm_fp_{va:08x} = reinterpret_cast<void*>(&svm_va_{va:08x});'
          for va in sorted(codeptrs) if va in defined),
        "",
        "// PLT stubs: jump through the GOT slot (filled from the bundle's imports); r11 is free at a call.",
        *(f'extern "C" __attribute__((naked)) void __svm_va_{va:08x}() {{ '
          f'__asm__("movabsq $0x{image_base + slot:x}, %r11\\n\\tjmpq *(%r11)"); }}'
          for va, slot in sorted(plt.items())),
        "",
        "// Guest functions that are called but have no C++ body.",
        *(f'extern "C" [[noreturn]] void __svm_va_{va:08x}() {{ svm_lift_fault(4u, 0x{va:08x}ULL, 0); }}'
          for va in missing if va not in plt),
    ]
    if coverage:
        lines += [
            "",
            'extern "C" bool svm_coverage_dump(const char* path) {',
            "    return svm::coverage::write_guest_vas(path, kFuncTable, kFuncCount);",
            "}",
            "namespace {",
            "struct CoverageAtExit {",
            "    CoverageAtExit() {",
            "        std::atexit([] {",
            '            const char* out = std::getenv("SVM_COVERAGE_OUT");',
            '            svm_coverage_dump(out && *out ? out : "svm_live_coverage.txt");',
            "        });",
            "    }",
            "} g_coverage_at_exit;",
            "}  // namespace",
        ]
    return "\n".join(lines) + "\n"


# ---- recorded inputs (roadmap 1.7) ------------------------------------------------------------------------------
_TRACE_RET = {"uint64_t": "ret_i64", "__m128": "ret_xmm", "svm::Ret128": "ret_i128", "svm::RetXmm2": "ret_xmm2"}


def rename_wrapped(text: str, wrapped: frozenset[int]) -> str:
    """Renames each wrapped definition (a body or an alias) to svm_body_X, with a declaration of svm_va_X ahead of
    it: every reference (direct calls, `--defsym`, the dispatch table, code pointers) then reaches the wrapper."""
    for m in sorted(DEF_RE.finditer(text), key=lambda m: -m.start()):
        va = int(m.group(2), 16)
        if va not in wrapped:
            continue
        name_at = m.start(2) - len("svm_va_")
        decl = f'extern "C" SVM_SYSV_ABI {m.group(1)} svm_va_{va:08x}({m.group(3)});\n'
        text = text[: m.start()] + decl + text[m.start() : name_at] + "svm_body_" + text[name_at + len("svm_va_") :]
    return text


def direct_callees(texts: list[str], vas: set[int]) -> dict[int, set[int]]:
    """VA -> the functions its body calls by name, for each of `vas` defined in `texts`."""
    from sysvmatch.deobfuscate import shard_function_spans

    out: dict[int, set[int]] = {}
    for text in texts:
        lines = text.splitlines()
        for va, si, ej in shard_function_spans(lines):
            if va in vas:
                out.setdefault(va, set()).update(int(h, 16) for h in CALLEE_RE.findall("\n".join(lines[si : ej + 1])))
    return out


def record_source(defined: dict[int, Definition], record: set[int], noted: set[int], trace_dir: str,
                  first_sizes: dict[int, int]) -> str:
    """Wrappers for a recording build: recorded functions log a trace record; their callees note the call."""
    lines = [
        "// Generated by sysvmatch.fuse --record: recorded functions and the callees they call directly.",
        '#include "svm_trace.hpp"',
        "",
        f"static const char kTraceDir[] = {json.dumps(trace_dir)};",
    ]
    for va in sorted(record | noted):
        d = defined[va]
        ints = [f"a{i}" for i in range(6)] + [f"s{k}" for k in range(d.n_params - LIFTED_FIXED_PARAMS)]
        params = ", ".join([f"uint64_t {n}" for n in ints] + [f"__m128 x{i}" for i in range(8)])
        decl_params = ", ".join(["uint64_t"] * len(ints) + ["__m128"] * 8)
        call_args = ", ".join(ints + [f"x{i}" for i in range(8)])
        lines.append(f'extern "C" SVM_SYSV_ABI {d.ret} svm_body_{va:08x}({decl_params});')
        lines.append(f'extern "C" SVM_SYSV_ABI {d.ret} svm_va_{va:08x}({params}) {{')
        if va in record and (d.ret in _TRACE_RET or d.ret == "void"):
            lines += [
                f"    svm::trace::Frame f(0x{va:08x}ULL, true);",
                f"    const std::uint64_t ints[] = {{{', '.join(ints)}}};",
                f"    const __m128 xs[8] = {{{', '.join(f'x{i}' for i in range(8))}}};",
                f"    f.enter(ints, {len(ints)}, xs, {first_sizes.get(va, 0)}u);",
            ]
            if d.ret == "void":
                lines += [f"    svm_body_{va:08x}({call_args});", '    f.finish("{\\"kind\\":\\"void\\"}", kTraceDir);']
            else:
                lines += [f"    {d.ret} r = svm_body_{va:08x}({call_args});",
                          f"    f.finish(svm::trace::{_TRACE_RET[d.ret]}(r), kTraceDir);", "    return r;"]
        else:
            lines += [f"    svm::trace::Frame f(0x{va:08x}ULL, false);", f"    return svm_body_{va:08x}({call_args});"]
        lines.append("}")
    return "\n".join(lines) + "\n"


def first_argument_sizes(vas: set[int]) -> dict[int, int]:
    """Bytes to snapshot behind `this` for recorded methods whose class layout is known (recovered_symbols)."""
    from sysvmatch.deobfuscate import _load_recovered_syms

    fmap, layouts = _load_recovered_syms()
    out = {}
    for va in vas:
        cls = fmap.get(va, {}).get("class_name")
        if cls in layouts and layouts[cls]:
            end = max(int(f["offset"]) + int(f.get("size", 8)) for f in layouts[cls])
            out[va] = min(4096, (end + 15) // 16 * 16)
    return out


# ---- stage: compile ------------------------------------------------------------------------------------------
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compile_sources(sources: list[tuple[Path, Path, list[str]]], cxx: str, jobs: int, prev: dict) -> tuple[list[Path], dict, int]:
    """Compile (src, obj, flags) jobs, skipping ones whose source text and flags match the previous manifest."""
    record: dict[str, dict] = {}
    todo = []
    for src, obj, flags in sources:
        key = str(obj)
        sig = {"src_sha256": _sha(src.read_text("utf-8")), "flags": flags}
        record[key] = sig
        if prev.get(key) == sig and obj.exists():
            continue
        todo.append((src, obj, flags))

    def run(job):
        src, obj, flags = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        cmd = [cxx, *flags, f"-I{_T.RUNTIME_INCLUDE_DIR}", "-c", str(src), "-o", str(obj)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"compile failed: {src}\n{res.stderr[-4000:]}")

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(run, todo))
    return [obj for _s, obj, _f in sources], record, len(todo)


# ---- driver --------------------------------------------------------------------------------------------------
class AbiRisk(RuntimeError):
    """--strict-abi: a call site and the definition it calls disagree on the return kind (sysvmatch.abi_check)."""


class DeobfuscationNotProven(RuntimeError):
    """--strict-deobf: some function's de-obfuscated body failed its check or has no evidence."""


def fuse(complete: bool = False, coverage: bool = False, excluded: frozenset[int] = frozenset(), jobs: int = 0,
         out_dir: Path | None = None, cxx: str = "clang++", opt: str = "O2", march: str = "x86-64-v3",
         allow_unproven_groups: bool = False, deobfuscate: str = "off", strict_deobf: bool = False,
         strict_abi: bool = False, record: list[int] | None = None, trace_dir: Path | None = None,
         portable: bool = False) -> FuseResult:
    t0 = time.time()
    tgt = _T.get_target()
    out_dir = out_dir or (tgt.work_dir / "build_host")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    prev = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}

    files, adm = stage_collect(complete, allow_unproven_groups)
    if not files:
        raise RuntimeError("no shards to fuse")
    excluded = frozenset(excluded) | adm.absorbed  # absorbed functions leave the corpus
    override_report = adm.report()
    texts = {f: f.read_text("utf-8", errors="replace") for f in files}
    protos = _overrides.manifest_protos(adm.admitted)
    for f in adm.files:  # SVM_REWRITE lines become explicit definitions the parsers can see
        texts[f] = _overrides.expand_rewrites(texts[f], protos)
    defined, drop = stage_parse(files, texts, excluded)

    import sqlite3

    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    sizes = dict(conn.execute("SELECT va, size FROM functions"))
    conn.close()

    def_nstk = {va: d.n_params - LIFTED_FIXED_PARAMS for va, d in defined.items()
                if d.n_params - LIFTED_FIXED_PARAMS > 4} if complete else {}
    codeptr_vas = frozenset(defined)
    src_dir = out_dir / "src"
    sources: list[tuple[Path, Path, list[str]]] = []
    cflags = host_cflags(tgt.image_base, opt, march, coverage, portable)
    callees: set[int] = set()
    codeptrs: set[int] = set()
    stats_total = {"dropped": 0, "arity_widened": 0, "arity_skipped": 0}
    root = shards_root()
    rewrite_files = {b.file for b in adm.admitted if b.kind == "rewrite"}  # hand-written: parity is their evidence
    gated = _gate_files(files, texts, drop, def_nstk, rewrite_files, deobfuscate, out_dir, jobs) if deobfuscate != "off" else None
    record_set = {va for va in (record or ()) if va in defined}
    if record and len(record_set) != len(set(record)):
        raise KeyError(f"--record: no body for {', '.join(f'0x{v:08x}' for v in sorted(set(record) - record_set))}")
    lifted_shape = {va for va, d in defined.items() if d.n_params >= LIFTED_FIXED_PARAMS + 4}
    if record_set - lifted_shape:
        raise ValueError(f"--record: {', '.join(f'0x{v:08x}' for v in sorted(record_set - lifted_shape))} "
                         "do not have the lifted signature")
    noted = (set().union(*direct_callees([texts[f] for f in files], record_set).values()) & lifted_shape) - record_set
    wrapped = frozenset(record_set | noted)
    shipped_texts: list[str] = []
    for i, f in enumerate(files):
        gate = (lambda _t, _f=f: gated[0][_f]) if gated and f in gated[0] else None
        text, st = transform_text(texts[f], drop.get(f, set()), def_nstk, codeptr_vas, gate)
        if wrapped:
            text = rename_wrapped(text, wrapped)
        shipped_texts.append(text)
        for k in stats_total:
            stats_total[k] += st[k]
        codeptrs.update(st["code_ptrs"])
        callees.update(int(h, 16) for h in CALLEE_RE.findall(text))
        try:
            rel = f.relative_to(root)
        except ValueError:
            rel = Path(f.name)
        dst = src_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.read_text("utf-8") != text:
            dst.write_text(text, encoding="utf-8")
        sources.append((dst, out_dir / "obj" / f"{i:05d}_{rel.stem}.o", with_exceptions(cflags) if "SVM_EH_TRY" in text else cflags))

    from sysvmatch import abi_check

    risks = abi_check.return_kind_risks({va: d.ret for va, d in defined.items()},
                                        abi_check.expected_return_types(shipped_texts),
                                        abi_check.load_index_kinds(tgt.abi_signatures))
    risk_kinds: dict[str, int] = {}
    for rs in risks.values():
        for r in rs:
            risk_kinds[r.split(":", 1)[0]] = risk_kinds.get(r.split(":", 1)[0], 0) + 1

    missing = sorted(callees - set(defined))
    plt = {va: slot for va in missing if (slot := plt_slot(tgt.read, va)) is not None}
    missing = [va for va in missing if va not in plt]
    trace_dir = trace_dir or (tgt.work_dir / "traces" / "default")
    if record_set:
        trace_dir.mkdir(parents=True, exist_ok=True)
        rec_src = out_dir / "svm_record.cpp"
        rec_text = record_source(defined, record_set, noted, str(trace_dir), first_argument_sizes(record_set))
        if not rec_src.exists() or rec_src.read_text("utf-8") != rec_text:
            rec_src.write_text(rec_text, encoding="utf-8")
        sources.append((rec_src, out_dir / "obj" / "svm_record.o", with_exceptions([f for f in cflags if f not in COVERAGE_CFLAGS])))
    support = out_dir / "svm_corpus_support.cpp"
    support_text = support_source(defined, sizes, missing, codeptrs, coverage, plt, tgt.image_base)
    if not support.exists() or support.read_text("utf-8") != support_text:
        support.write_text(support_text, encoding="utf-8")
    support_flags = with_exceptions([f for f in cflags if f not in COVERAGE_CFLAGS] + (list(NO_COVERAGE_CFLAGS) if coverage else []))
    sources.append((support, out_dir / "obj" / "svm_corpus_support.o", support_flags))

    objects, objrec, rebuilt = compile_sources(sources, cxx, jobs or (os.cpu_count() or 4), prev.get("objects", {}))
    link_args = [f"-Wl,--defsym=__svm_va_{va:08x}=svm_va_{va:08x}" for va in sorted(callees & set(defined))]
    (out_dir / "link_args.rsp").write_text("\n".join(link_args) + "\n", encoding="utf-8")
    manifest = {
        "version": 1,
        "complete": complete,
        "coverage": coverage,
        "image_base": f"0x{tgt.image_base:x}",
        "files": [str(f) for f in files],
        "defined": len(defined),
        "missing": [f"0x{va:08x}" for va in missing],
        "plt_trampolines": {f"0x{va:08x}": f"0x{slot:08x}" for va, slot in sorted(plt.items())},
        "code_ptrs": len(codeptrs),
        "transform": stats_total,
        "overrides": override_report,
        "deobfuscation": gated[1] if gated else {"tier": "off"},
        "abi_risks": {"functions": len(risks), "kinds": risk_kinds,
                      "by_function": {f"0x{va:08x}": rs for va, rs in sorted(risks.items())}},
        "record": {"functions": [f"0x{va:08x}" for va in sorted(record_set)],
                   "noted": [f"0x{va:08x}" for va in sorted(noted)],
                   "dir": str(trace_dir) if record_set else ""},
        "objects": objrec,
        "rebuilt_objects": rebuilt,
        "link_args": str(out_dir / "link_args.rsp"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    if strict_abi and risks:
        raise AbiRisk(f"{len(risks)} functions disagree with their callers on the return kind ({risk_kinds}); "
                      f"see abi_risks in {manifest_path}")
    if strict_deobf and gated and (gated[1]["fail"] or gated[1]["unproven"]):
        raise DeobfuscationNotProven(f"{gated[1]['fail']} failed and {gated[1]['unproven']} unproven de-obfuscated "
                                     f"bodies (raw bodies were built; see {manifest_path})")
    return FuseResult(out_dir, objects, link_args, defined, missing, manifest)


def _gate_files(files: list[Path], texts: dict[Path, str], drop: dict[Path, set[int]], def_nstk: dict[int, int],
                skip: set[Path], tier: str, out_dir: Path, jobs: int) -> tuple[dict[Path, str], dict]:
    """De-obfuscate each file through the gate; returns the gated texts and the report."""
    from sysvmatch import deobf_gate

    cache_path = out_dir / "deobf_verdicts.json"
    cache = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
    checker, close = deobf_gate.make_checker(tier)

    from sysvmatch.deobfuscate import _load_recovered_syms, callee_summaries, typed_summaries

    todo = [f for f in files if f not in skip]
    pre = {f: transform_text(texts[f], drop.get(f, set()), def_nstk, frozenset())[0] for f in todo}
    # Every direct call reaches the lifted body (--defsym), so each body's parameter summary holds at its calls.
    summaries = typed_summaries(pre.values(), callee_summaries(pre.values()))
    sym_map, layouts = _load_recovered_syms()  # class names, field layouts (target's recovered_symbols, if any)

    def one(f: Path) -> tuple[Path, deobf_gate.GateResult]:
        return f, deobf_gate.gate_shard(pre[f], checker, cache, summaries=summaries, sym_map=sym_map or None,
                                        struct_layouts=layouts or None)

    try:
        if tier == "diff":  # one sandbox
            results = [one(f) for f in todo]
        else:
            with ThreadPoolExecutor(max_workers=jobs or (os.cpu_count() or 4)) as ex:
                results = list(ex.map(one, todo))
    finally:
        close()
    out: dict[Path, str] = {}
    verdicts = []
    for f, r in results:
        out[f] = r.text
        cache.update(r.cache_updates)
        verdicts += list(r.verdicts.values())
    cache_path.write_text(json.dumps(cache, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    report = {"tier": tier, **deobf_gate.summarize(verdicts)}
    return out, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--complete", action="store_true", help="standalone corpus: include complete_unverified* shards")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--exclude-file", default="")
    ap.add_argument("--opt-level", default="O2", choices=["O0", "O1", "O2", "O3"])
    ap.add_argument("--march", default="x86-64-v3")
    ap.add_argument("--allow-unproven-groups", action="store_true")
    ap.add_argument("--deobfuscate", default="off", choices=["off", "obj", "diff"],
                    help="de-obfuscate, shipping each changed function only with evidence (diff: sandbox fallback)")
    ap.add_argument("--strict-deobf", action="store_true", help="fail when any de-obfuscated body fails or is unproven")
    ap.add_argument("--strict-abi", action="store_true", help="fail when the return-kind risk ledger is not empty")
    ap.add_argument("--record", action="append", default=[], metavar="VA",
                    help="record the inputs of this function when the host runs (repeatable; see svm_trace.hpp)")
    ap.add_argument("--portable", action="store_true",
                    help="build the runtime's portable paths (SIMDe, no inline assembly), as an ARM64 build does")
    ap.add_argument("--trace-dir", type=Path, default=None,
                    help="where recorded inputs go (default: <work>/traces/default; $SVM_TRACE_DIR overrides at run time)")
    args = ap.parse_args(argv)
    excluded: set[int] = set()
    if args.exclude_file:
        for ln in Path(args.exclude_file).read_text("utf-8").splitlines():
            s = ln.split("#", 1)[0].strip()
            if s:
                excluded.add(int(s, 16))
    res = fuse(complete=args.complete, coverage=args.coverage, excluded=frozenset(excluded), jobs=args.jobs,
               opt=args.opt_level, march=args.march, allow_unproven_groups=args.allow_unproven_groups,
               deobfuscate=args.deobfuscate, strict_deobf=args.strict_deobf, strict_abi=args.strict_abi,
               record=[int(v, 16) for v in args.record], trace_dir=args.trace_dir, portable=args.portable)
    m = res.manifest
    d = m["deobfuscation"]
    if d["tier"] != "off":
        print(f"[fuse] de-obfuscation ({d['tier']}): {d['pass']} pass {d['by_evidence']}, {d['fail']} fail, "
              f"{d['unproven']} unproven, quarantined {d['quarantined']}")
    print(f"[fuse] {m['defined']} functions from {len(m['files'])} files, {len(res.missing)} missing, "
          f"{m['rebuilt_objects']} objects rebuilt in {m['elapsed_sec']}s -> {res.out_dir}")
    if m["abi_risks"]["functions"]:
        print(f"[fuse] ABI risk ledger: {m['abi_risks']['functions']} functions {m['abi_risks']['kinds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
