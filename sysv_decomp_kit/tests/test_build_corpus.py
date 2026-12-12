"""build_corpus as staged passes (roadmap 3.6).

Unit tests for the pure stage functions, and a --compile-only build of a lifted synthetic corpus whose second
run must compile nothing and record the same manifest.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from conftest import KIT_ROOT, build_synthetic_target, needs_linux_x64_clang
from synth import FUSE_C
from sysvmatch import build_corpus as bc


def test_asm_bridges_jump_to_the_body_a_slot_or_a_trap():
    sym_by_va = {0x1000: "svm_va_00001000"}
    sigs = {0x1000: ("svm_va_00001000", "uint64_t", 18)}
    text, cnt, missing = bc.bridge_text([0x3000, 0x1000, 0x2000], sym_by_va, sigs, {}, {0x2000: 3}, 4,
                                        frozenset(), portable=False, arch="x86_64", complete=True)
    assert cnt == {"direct": 1, "plt_direct": 1, "hook_direct": 0, "orig": 1}
    assert missing == [0x3000]
    assert text.splitlines() == [
        "    .text",
        "    .globl __svm_va_00001000", "__svm_va_00001000:", "    jmp svm_va_00001000",
        "    .globl __svm_va_00002000", "__svm_va_00002000:", "    jmp *g_svm_plt_dispatch+24(%rip)",
        "    .globl __svm_va_00003000", "__svm_va_00003000:", "    movl $0x3000, %edi", "    jmp svm_missing_guest_fn",
    ]
    # A hybrid build jumps into the original image instead; a runtime hook is never bypassed.
    text, cnt, _ = bc.bridge_text([0x1000, 0x3000], sym_by_va, sigs, {}, {}, 1, frozenset({0x1000}),
                                  portable=False, arch="x86_64", complete=False)
    assert cnt["direct"] == 0 and cnt["orig"] == 2
    assert f"movabs $0x{bc.IMAGE_BASE + 0x3000:x}, %r11" in text


def test_portable_bridges_are_cxx_tail_calls():
    text, cnt, _ = bc.bridge_text([0x1000, 0x3000], {0x1000: "svm_va_00001000"},
                                  {0x1000: ("svm_va_00001000", "double", 20)}, {0x3000: ("void", 14)}, {}, 1,
                                  frozenset(), portable=True, arch="arm64", complete=True)
    assert cnt == {"direct": 1, "plt_direct": 0, "hook_direct": 0, "orig": 1}
    assert 'extern "C" SVM_SYSV_ABI double svm_va_00001000(' in text  # forward declaration with its real type
    assert "    SVM_MUSTTAIL return svm_va_00001000(a0, a1, a2, a3, a4, a5, s0, s1, s2, s3, s4, s5, x0," in text
    assert "svm_lift_fault(4u, 0x00003000ULL, 0);" in text  # no original image on arm64


def test_exports_table_and_code_pointers():
    entries = [(0x1000, 16, 0, "svm_va_00001000"), (0x2000, 4, 1, "svm_va_00002000")]
    text = bc.exports_text(entries, 2, dllexport=True, complete=True, coverage=False, codeptr_used=[0x2000])
    assert "    {0x00001000ULL, 16u, 0u, reinterpret_cast<void*>(&svm_va_00001000)}," in text
    assert f'void* const {bc.codeptr_symbol(0x2000)} = reinterpret_cast<void*>(&svm_va_00002000);' in text
    assert 'extern "C" __declspec(dllexport) void* svm_lookup_func(' in text
    assert "svm_coverage_dump" not in text
    hybrid = bc.exports_text(entries, 2, dllexport=False, complete=False, coverage=True, codeptr_used=[])
    assert "__declspec" not in hybrid and "svm_missing_guest_fn" not in hybrid and "svm_coverage_dump" in hybrid


def test_select_shards_keeps_rare_features(tmp_path):
    shards = []
    for i in range(10):
        p = tmp_path / f"shard_{i}.cpp"
        p.write_text("svm::udiv128(a, b);" if i in (7, 8) else "rax = rdi;")
        shards.append(p)
    assert bc.select_shards(shards, 0) is shards
    assert bc.select_shards(shards, 20) is shards
    sel = bc.select_shards(shards, 4)
    assert len(sel) == 4 and sel[:2] == [shards[7], shards[8]]


def test_write_if_changed_keeps_mtime(tmp_path):
    p = tmp_path / "a" / "x.cpp"
    assert bc.write_if_changed(p, "int x;\n")
    os.utime(p, (1, 1))
    assert not bc.write_if_changed(p, "int x;\n")
    assert p.stat().st_mtime == 1
    assert bc.write_if_changed(p, "int y;\n")


def _manifest(path: Path) -> list[dict]:
    """The manifest without what legitimately varies between runs: timing and how many units were rebuilt."""
    stages = json.loads(path.read_text())["stages"]
    for st in stages:
        st.pop("seconds")
        st["counts"].pop("rebuilt", None)
    return stages


@needs_linux_x64_clang
def test_compile_only_build_is_staged_and_incremental(tmp_path):
    from sysvmatch.indexer import build_index

    t = build_synthetic_target(tmp_path, FUSE_C, ())
    build_index(t)
    conn = sqlite3.connect(t.db_path)
    vas = [va for (va,) in conn.execute("SELECT va FROM functions")]
    conn.close()
    (tmp_path / "all.txt").write_text("".join(f"{v:08x}\n" for v in vas))
    # The exports unit uses __declspec(dllexport); a Linux clang accepts it with -fdeclspec.
    cxx = tmp_path / "clangxx"
    cxx.write_text('#!/bin/sh\nexec clang++ -fdeclspec -Wno-ignored-attributes "$@"\n')
    cxx.chmod(0o755)
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT), SYSVMATCH_WIN_CLANGXX=str(cxx))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(tmp_path / "all.txt"),
                          "--out-dir", "shards/complete_unverified", "--workers", "2"],
                         env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr

    out = t.work_dir / "build_complete"
    argv = [sys.executable, "-m", "sysvmatch.build_corpus", "--complete", "--compile-only", "--jobs", "2"]
    runs = []
    for _ in range(2):
        res = subprocess.run(argv, env=env, capture_output=True, text=True, cwd=str(KIT_ROOT))
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        doc = json.loads((out / "build_manifest.json").read_text())
        runs.append((doc, _manifest(out / "build_manifest.json"),
                     {p.name: p.stat().st_mtime_ns for p in (out / "decomp_objs").glob("*.obj")}))

    (first, m1, objs1), (second, m2, objs2) = runs
    assert [st["name"] for st in first["stages"]] == [
        "collect", "scan", "dispatch", "supersede", "pic", "deobfuscate", "bridges", "report", "exports", "compile"]
    by_name = {st["name"]: st for st in first["stages"]}
    assert by_name["deobfuscate"]["counts"]["ran"] and by_name["deobfuscate"]["counts"]["deobf_fail"] == 0
    assert by_name["dispatch"]["counts"]["entries"] == len(vas)
    assert by_name["compile"]["counts"]["rebuilt"] == by_name["compile"]["counts"]["units"]
    assert any(k.endswith("decomp_dll_exports.cpp") for k in by_name["exports"]["outputs"])
    # Same inputs: the same stages, counts and output hashes, and nothing is compiled again.
    assert m1 == m2
    assert {st["name"]: st for st in second["stages"]}["compile"]["counts"]["rebuilt"] == 0
    assert objs1 == objs2 and objs1
