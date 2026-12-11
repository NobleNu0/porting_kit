"""End-to-end test on a synthetic SysV ELF built from source in this file (no third-party binaries).

Pipeline exercised: target.json -> indexer (eh_frame + symtab discovery, call graph, SCCs) -> lifter ->
-Werror compile of the lifted C++20 -> sandbox differential execution + mutation kill-rate gate (and the SMT
fast tier for small pure leaves) -> lift_complete-style completeness lift of every function.

Needs Linux x86-64 with clang/clang++ on PATH (the sandbox maps the image at a fixed address).
"""
from __future__ import annotations

import json
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

pytestmark = pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64") or not shutil.which("clang"),
    reason="needs Linux x86-64 with clang",
)

SYNTH_C = r"""
#include <stdint.h>
#define API __attribute__((noinline, visibility("default")))

API uint64_t add_mix(uint64_t a, uint64_t b) { return (a + 3 * b) ^ (a >> 7); }

API int64_t clamp_i(int64_t x, int64_t lo, int64_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

API uint32_t popcount_loop(uint64_t v) {
    uint32_t n = 0;
    while (v) { n += (uint32_t)(v & 1u); v >>= 1; }
    return n;
}

API int32_t dispatch(uint32_t op, int32_t a, int32_t b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        case 3: return a & b;
        case 4: return a | b;
        case 5: return a ^ b;
        case 6: return a << (b & 7);
        default: return -1;
    }
}

API uint64_t sum_array(const uint32_t* p, uint64_t n) {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n && i < 64; ++i) s += p[i];
    return s;
}

API uint64_t caller(uint64_t a, uint64_t b) { return add_mix(a, b) + popcount_loop(a ^ b); }

API double lerp(double a, double b, double t) { return a + (b - a) * t; }
"""


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    work = tmp_path_factory.mktemp("sysvmatch_e2e")
    src = work / "synth.c"
    src.write_text(SYNTH_C, encoding="utf-8")
    elf = work / "synth.so"
    subprocess.run(
        ["clang", "-O2", "-fPIC", "-shared", "-fno-stack-protector", "-march=btver2", "-fno-semantic-interposition",
         "-Wl,--eh-frame-hdr", "-Wl,-Bsymbolic", str(src), "-o", str(elf)],
        check=True,
    )
    cfg = {
        "elf_path": elf.name,
        "db_path": "index.sqlite",
        "work_dir": "work",
        "image_base": "0x100000000",
    }
    (work / "target.json").write_text(json.dumps(cfg), encoding="utf-8")

    from sysvmatch import target as T

    t = T.load_target(work / "target.json")
    T.set_target(t)
    return t


@pytest.fixture(scope="module")
def index(target):
    from sysvmatch.indexer import build_index

    build_index(target)
    conn = sqlite3.connect(target.db_path)
    rows = {r[0]: r for r in conn.execute("SELECT va, size, name, source, size_bucket, subsystem, dag_depth FROM functions")}
    edges = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    conn.close()
    return rows, edges


def _by_name(rows, name):
    for va, r in rows.items():
        if r[2] == name:
            return va, r
    raise AssertionError(f"{name} not indexed")


def test_index_discovers_functions_and_calls(index):
    rows, edges = index
    names = {r[2] for r in rows.values()}
    for n in ("add_mix", "clamp_i", "popcount_loop", "dispatch", "sum_array", "caller", "lerp"):
        assert n in names
    assert any(r[3] == "eh_frame" for r in rows.values()), "FDE discovery should find functions"
    assert edges >= 2  # caller -> add_mix, caller -> popcount_loop
    _, caller = _by_name(rows, "caller")
    assert caller[6] >= 1  # caller sits above its callees in the DAG


def test_lift_and_compile_every_function(target, index):
    from sysvmatch.elf_obj import compile_sysv_obj
    from sysvmatch.lifter import lift_function
    from sysvmatch.verify import _elf_va_to_off

    rows, _ = index
    elf = target.elf_bytes
    for va, r in rows.items():
        code = target.read(va, r[1])
        lr = lift_function(va, code, symbol=f"svm_va_{va:08x}", elf_bytes=elf, va_to_off_fn=_elf_va_to_off)
        assert lr.ok, (r[2], lr.failure_reason)
        ok, _obj, err = compile_sysv_obj(lr.cpp_code)
        assert ok, (r[2], err[:400])


@pytest.mark.parametrize("name", ["add_mix", "clamp_i", "popcount_loop", "dispatch", "caller", "lerp"])
def test_differential_verification(target, index, name):
    from sysvmatch.sandbox_client import SysvSandboxClient
    from sysvmatch.verify import verify_single_function

    rows, _ = index
    va, r = _by_name(rows, name)
    code = target.read(va, r[1])
    with SysvSandboxClient() as sb:
        out = verify_single_function(va, code, r[4], r[5], target.elf_bytes, sb)
    assert out.lifted and out.compiled, out.reason
    assert out.verified, f"{name}: {out.reason} (tier={out.tier}, kill={out.kill_rate:.2f}, cases={out.cases_run})"
    assert out.tier in ("smt_bin_equiv", "diff_sysv", "diff_sysv_linked")


def test_function_address_constants_become_native_pointers(target):
    """A `lea` of a guest function lifts to svm::va(F); standalone builds must not leak that guest address."""
    from sysvmatch.build_corpus import rewrite_code_ptrs

    src = (
        '#include "svm_runtime.hpp"\n'
        "uint64_t f() { return static_cast<uint64_t>(svm::va(0x00001130ULL)) + "
        "static_cast<uint64_t>(svm::va(0x00002000ULL)); }\n"
    )
    out, used = rewrite_code_ptrs(src, frozenset({0x1130}))
    assert used == {0x1130}
    assert "reinterpret_cast<uint64_t>(svm_fp_00001130)" in out
    assert 'extern "C" void* const svm_fp_00001130;' in out
    assert "svm::va(0x00002000ULL)" in out  # data addresses are left alone


def test_shard_priority_order(target, tmp_path):
    """First definition wins: configured stages first, unlisted next, complete_unverified, then pic_dups."""
    from sysvmatch import build_corpus

    root = build_corpus.shards_root()
    for d in ("a_initial", "z_reverify", "m_other", "complete_unverified", "pic_dups"):
        (root / d).mkdir(parents=True, exist_ok=True)
        (root / d / ("pic_dups_0000.cpp" if d == "pic_dups" else "shard_0000.cpp")).write_text("", encoding="utf-8")
    target.shard_priority = ["z_reverify"]
    try:
        shards, pics = build_corpus.collect_shards(include_complete=True)
        assert [p.parent.name for p in shards] == ["z_reverify", "a_initial", "m_other", "complete_unverified"]
        assert [p.parent.name for p in pics] == ["pic_dups"]
        shards, _ = build_corpus.collect_shards(include_complete=False)
        assert "complete_unverified" not in {p.parent.name for p in shards}
    finally:
        target.shard_priority = []


def test_standalone_runtime_headers_compile(tmp_path):
    from sysvmatch.target import RUNTIME_INCLUDE_DIR

    tu = tmp_path / "standalone_tu.cpp"
    tu.write_text(
        '#include "svm_standalone_image.hpp"\n'
        "static bool alloc_fixed(std::uint64_t, std::size_t) { return false; }\n"
        "static bool protect(std::uint64_t, std::size_t, svm::standalone::Prot) { return true; }\n"
        "int probe(const std::uint8_t* b, std::size_t n) {\n"
        "    svm::standalone::StandalonePlatform pf{};\n"
        "    pf.alloc_fixed = &alloc_fixed;\n"
        "    pf.protect = &protect;\n"
        "    svm::standalone::StandaloneImage img(pf);\n"
        "    std::string err;\n"
        "    return img.load(b, n, &err) ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{RUNTIME_INCLUDE_DIR}", "-c", str(tu),
         "-o", str(tmp_path / "standalone_tu.o")],
        check=True,
    )
