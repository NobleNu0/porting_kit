"""Standalone fusion on a Linux host (roadmap 3.5 and 3.6).

Every function of a synthetic shared library is lifted, the corpus is fused into one host executable with
sysvmatch.fuse, and the library's data is mapped from a version 2 bundle (sysvmatch.guest_bundle) with no
executable guest page. Results must match the original library loaded with ctypes. The same run checks the
fault reporter, the symbolizer and function coverage of a fused build.
"""
from __future__ import annotations

import ctypes
import json
import os
import sqlite3
import struct
import subprocess
import sys

import pytest

import hostbuild as hb
from conftest import KIT_ROOT, LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang
from synth import FUSE_C

pytestmark = needs_linux_x64_clang

HOST_MAIN = r"""
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "svm_standalone_linux.hpp"

extern "C" void* svm_lookup_func(std::uint64_t va);
using IntFn = std::uint64_t (*)(std::uint64_t, std::uint64_t, std::uint64_t);
using DblFn = double (*)(double, double, double);

// Mappings inside the guest image that are executable (must be none).
static int exec_guest_mappings(std::uint64_t lo, std::uint64_t hi) {
    std::FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return -1;
    char line[512];
    int n = 0;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long a = 0, b = 0;
        char perms[8] = {};
        if (std::sscanf(line, "%llx-%llx %7s", &a, &b, perms) == 3 && a < hi && b > lo && perms[2] == 'x') ++n;
    }
    std::fclose(f);
    return n;
}

int main(int argc, char** argv) {
    svm::standalone::linux_host::Standalone sa;
    std::string err;
    if (!sa.start(argv[1], &err)) {
        std::fprintf(stderr, "start failed: %s\n", err.c_str());
        return 2;
    }
    std::uint64_t unresolved[16];
    const std::size_t nun = sa.image().unresolved_code_relocs(unresolved, 16);
    const std::uint64_t base = sa.image().image_base();
    std::printf("remapped %zu unresolved %zu exec %d\n", sa.remapped_code_relocs(), nun,
                exec_guest_mappings(base, base + sa.image().mapped_size()));
    std::fflush(stdout);
    for (int i = 2; i + 4 < argc; i += 5) {
        const char kind = argv[i][0];
        void* fn = svm_lookup_func(std::strtoull(argv[i + 1], nullptr, 16));
        if (!fn) {
            std::printf("nofn\n");
            continue;
        }
        if (kind == 'd') {
            const double r = reinterpret_cast<DblFn>(fn)(std::strtod(argv[i + 2], nullptr), std::strtod(argv[i + 3], nullptr),
                                                       std::strtod(argv[i + 4], nullptr));
            std::printf("%.17g\n", r);
        } else {
            std::uint64_t r = reinterpret_cast<IntFn>(fn)(std::strtoull(argv[i + 2], nullptr, 0),
                                                          std::strtoull(argv[i + 3], nullptr, 0),
                                                          std::strtoull(argv[i + 4], nullptr, 0));
            if (kind == 'w') r &= 0xFFFFFFFFu;
            std::printf("%" PRIu64 "\n", r);
        }
        std::fflush(stdout);
    }
    sa.stop();
    return 0;
}
"""

# (kind, function, args): 'i' 64-bit integer result, 'w' 32-bit, 'd' double. Order matters (bump is stateful).
CALLS = [
    ("i", "add_mix", (3, 4, 0)),
    ("i", "mul2", (5, 6, 0)),
    ("i", "apply_op", (0, 100, 7)),
    ("i", "apply_op", (1, 100, 7)),
    ("i", "apply_op", (2, 100, 7)),
    ("i", "apply_pick", (0, 9, 4)),
    ("i", "apply_pick", (1, 9, 4)),
    ("i", "name_len", (0, 0, 0)),
    ("i", "name_len", (1, 0, 0)),
    ("i", "name_len", (2, 0, 0)),
    ("i", "bump", (5, 0, 0)),
    ("i", "bump", (7, 0, 0)),
    *[("w", "dispatch", (op, 9, 4)) for op in range(8)],
    ("d", "lerp", (1.0, 3.0, 0.25)),
    ("i", "trap_if", (6, 0, 0)),
]


def _index(t):
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    T.set_target(t)
    if t.db_path.exists():
        t.db_path.unlink()
    build_index(t)
    conn = sqlite3.connect(t.db_path)
    rows = conn.execute("SELECT va, size, name, source FROM functions").fetchall()
    conn.close()
    return rows


@pytest.fixture(scope="module", params=["nostartfiles", "crt", "stripped"])
def corpus(request, tmp_path_factory):
    """The library alone; linked with the C runtime's start files (crt functions, weak imports); and the same
    with .symtab removed, so functions without unwind info are found only from relocations, DT_INIT/DT_FINI and
    call targets."""
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    work = tmp_path_factory.mktemp("fuse")
    t = build_synthetic_target(work, FUSE_C, ("-nostartfiles",) if request.param == "nostartfiles" else ())
    funcs = {name: va for va, _sz, name, _src in _index(t)}
    if request.param == "stripped":
        subprocess.run(["strip", "--strip-all", str(t.elf_path)], check=True)
        t._elf = None
        t._segs = None
        stripped = {va for va, *_ in _index(t)}
        assert set(funcs.values()) == stripped, sorted(set(funcs.values()) ^ stripped)
    va_file = work / "all_vas.txt"
    va_file.write_text("".join(f"{va:08x}\n" for va in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run(
        [sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(va_file),
         "--out-dir", "shards/complete_unverified", "--workers", "2"],
        env=env, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    return t, funcs, work


def _build_host(t, work, name, coverage=False, deobfuscate="off", portable=False):
    from sysvmatch import fuse, guest_bundle
    from sysvmatch import target as T

    T.set_target(t)
    out = work / name
    res = fuse.fuse(complete=True, coverage=coverage, out_dir=out, jobs=4, deobfuscate=deobfuscate, portable=portable)
    bundle = out / "svm_guest_data.bin"
    assert guest_bundle.main(["--complete", "--out", str(bundle), "--report", str(out / "guest_data_v2.json")]) == 0
    main_objs = hb.compile_units(out, {"host_main": HOST_MAIN})
    exe = hb.link(out, [*res.objects, *main_objs], "host", (*res.link_args, "-ldl"))
    return res, exe, bundle


@pytest.fixture(scope="module")
def host(corpus):
    t, funcs, work = corpus
    res, exe, bundle = _build_host(t, work, "build_host")
    return t, funcs, work, res, exe, bundle


def _argv(funcs, calls):
    argv = []
    for kind, fn, args in calls:
        argv += [kind, f"{funcs[fn]:x}", *(repr(a) if isinstance(a, float) else str(a) for a in args)]
    return argv


_REFERENCE: dict[tuple, list[str]] = {}


def _reference(t, calls):
    """The original library's answers, as a fresh process sees them (computed once: `bump` keeps state)."""
    key = (str(t.elf_path), tuple(calls))
    if key not in _REFERENCE:
        _REFERENCE[key] = _call_library(t, calls)
    return _REFERENCE[key]


def _call_library(t, calls):
    lib = ctypes.CDLL(str(t.elf_path))
    out = []
    for kind, fn, args in calls:
        f = getattr(lib, fn)
        if kind == "d":
            f.restype, f.argtypes = ctypes.c_double, [ctypes.c_double] * 3
            out.append(f"{f(*args):.17g}")
        else:
            f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_uint64] * 3
            r = f(*args)
            out.append(str(r & 0xFFFFFFFF if kind == "w" else r))
    return out


def test_index_skips_plt_stubs_and_finds_entries_without_unwind_info(corpus):
    from sysvmatch.indexer import plt_like

    t, funcs, _w = corpus
    rows = _index(t)
    assert not any(plt_like(t.read(va, sz)) for va, sz, _n, _s in rows)
    if "frame_dummy" in funcs:
        assert {"frame_dummy", "register_tm_clones", "deregister_tm_clones", "__do_global_dtors_aux", "_init",
                "_fini"} <= set(funcs)
    src = {va: s for va, _sz, _n, s in rows}
    if b"frame_dummy" not in t.elf_bytes and "frame_dummy" in funcs:  # stripped
        assert src[funcs["frame_dummy"]] == "reloc" and src[funcs["register_tm_clones"]] == "call"
        assert src[funcs["_init"]] == "dynamic"


def test_every_function_is_fused(host):
    _t, funcs, _w, res, _exe, _b = host
    assert set(funcs.values()) <= set(res.defined), sorted(set(funcs.values()) - set(res.defined))
    assert res.missing == []
    assert res.manifest["plt_trampolines"], "strlen should be called through a PLT stub"


def test_bundle_carries_data_only(host):
    _t, _f, _w, res, _exe, bundle = host
    rep = json.loads((res.out_dir / "guest_data_v2.json").read_text())
    assert rep["version"] == 2 and struct.unpack_from("<4sI", bundle.read_bytes()) == (b"SVGD", 2)
    assert "strlen" in rep["imports"]
    assert rep["code_pointer_relocs"] >= 4  # g_ops[3] and .init_array
    assert rep["relative_relocs"] >= rep["code_pointer_relocs"] + 3  # g_names[3] point at .rodata
    assert rep["init_array"] >= 1
    lo, hi = (int(x, 16) for x in rep["code_range"])
    for r in rep["regions"]:
        va = int(r["va"], 16)
        assert va + r["memsz"] <= lo or va >= hi, "a data region overlaps the code range"


def test_fused_host_matches_the_original_library(host):
    t, funcs, _w, _res, exe, bundle = host
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    head, *results = run.stdout.split("\n")[:-1]
    remapped, unresolved, exec_maps = (int(x) for x in head.split()[1::2])
    assert remapped >= 4 and unresolved == 0 and exec_maps == 0, head
    assert results == _reference(t, CALLS)


@pytest.mark.skipif(not os.environ.get("SIMDE_INCLUDE"), reason="needs $SIMDE_INCLUDE (the SIMDe headers)")
def test_portable_runtime_matches_the_original_library(corpus):
    """The runtime's portable paths, which an ARM64 build compiles (x86 intrinsics through SIMDe, no inline
    assembly), run on this host and give the original library's answers (roadmap 3.7)."""
    t, funcs, work = corpus
    res, exe, bundle = _build_host(t, work, "build_portable", portable=True)
    assert "-DSVM_FORCE_PORTABLE_RUNTIME" in res.manifest["objects"][next(iter(res.manifest["objects"]))]["flags"]
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split("\n")[1:-1] == _reference(t, CALLS)


def test_deobfuscated_host_matches_the_original_library(corpus):
    """Each function ships de-obfuscated only when its object code is unchanged by the passes; the rest ship raw.
    A function whose only changes cannot keep the object code (zeroed call arguments) is unproven and ships raw."""
    t, funcs, work = corpus
    res, exe, bundle = _build_host(t, work, "build_deobf", deobfuscate="obj")
    d = res.manifest["deobfuscation"]
    assert d["tier"] == "obj" and d["fail"] == 0 and d["pass"] > 0 and d["unproven"] <= 1, d
    assert set(d["by_evidence"]) == {"obj_identical"}
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split("\n")[1:-1] == _reference(t, CALLS)
    # The verdicts are cached: a second build checks nothing again and ships the same text.
    from sysvmatch import deobf_gate, fuse
    from sysvmatch import target as T

    calls = []
    real = deobf_gate.Checker.check
    deobf_gate.Checker.check = lambda self, *a: calls.append(a) or real(self, *a)
    try:
        T.set_target(t)
        again = fuse.fuse(complete=True, out_dir=res.out_dir, jobs=4, deobfuscate="obj")
    finally:
        deobf_gate.Checker.check = real
    assert calls == [] and again.manifest["rebuilt_objects"] == 0


def test_diff_tier_proves_what_object_identity_cannot(corpus):
    """Tier diff: differential execution vouches for the passes that change object code (stack slots, zeroed
    arguments, frame elision); no body fails or stays unproven, and the host still matches the library."""
    t, funcs, work = corpus
    res, exe, bundle = _build_host(t, work, "build_deobf_diff", deobfuscate="diff")
    d = res.manifest["deobfuscation"]
    assert d["tier"] == "diff" and d["fail"] == 0 and d["unproven"] == 0 and d["by_evidence"].get("diff_sysv", 0) > 0, d
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split("\n")[1:-1] == _reference(t, CALLS)


def test_rebuild_reuses_unchanged_objects(corpus, host):
    from sysvmatch import fuse
    from sysvmatch import target as T

    t, _f, work, res, _exe, _b = host
    T.set_target(t)
    again = fuse.fuse(complete=True, out_dir=res.out_dir, jobs=4)
    assert again.manifest["rebuilt_objects"] == 0
    assert again.link_args == res.link_args


def test_lift_fault_in_a_fused_build_is_named_and_symbolized(host):
    _t, funcs, _w, _res, exe, bundle = host
    run = subprocess.run([str(exe), str(bundle), "i", f"{funcs['trap_if']:x}", "42", "0", "0"],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode != 0
    assert "[svm] lift fault: trap instruction at guest 0x" in run.stderr, run.stderr

    from sysvmatch.symbolize import parse_log, symbolize

    rep = symbolize(parse_log(run.stderr), None)
    assert rep[0]["guest"][0]["function"] == "trap_if"
    assert rep[0]["guest"][0]["shard"].startswith("shards/complete_unverified/")


def test_memory_fault_names_the_native_function(host):
    _t, funcs, _w, _res, exe, bundle = host
    run = subprocess.run([str(exe), str(bundle), "i", f"{funcs['poke']:x}", "16", "0", "0"],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode != 0
    assert "[standalone] FATAL: access violation at pc 0x" in run.stderr, run.stderr

    from sysvmatch.symbolize import SymbolTable, parse_log, symbolize

    nm = subprocess.run(["nm", "-n", str(exe)], capture_output=True, text=True, check=True).stdout
    rep = symbolize(parse_log(run.stderr), SymbolTable.from_nm(nm))
    names = [n.get("function") for e in rep for n in e["native"]]
    assert "poke" in names, rep


def test_coverage_of_a_fused_run(corpus, tmp_path):
    t, funcs, work = corpus
    _res, exe, bundle = _build_host(t, work, "build_host_cov", coverage=True)
    out = tmp_path / "cov.txt"
    calls = [("i", "apply_op", (0, 1, 2)), ("i", "name_len", (1, 0, 0))]
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, calls)], capture_output=True, text=True,
                         env=dict(os.environ, SVM_COVERAGE_OUT=str(out)), timeout=60)
    assert run.returncode == 0, run.stderr

    from sysvmatch.coverage import read_run

    hit = read_run(out)
    by_va = {va: name for name, va in funcs.items()}
    names = {by_va.get(va) for va in hit}
    assert {"init_seed", "apply_op", "add_mix", "name_len"} <= names, names
    assert not names & {"trap_if", "poke", "mul2", "bump"}, names
