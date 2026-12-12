"""The de-obfuscation gate (roadmap 2.1 to 2.3): what ships is what was checked, and a broken pass is quarantined.

Needs Linux x86-64 with clang (objects are compared; the diff tier runs the sandbox).
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys

import pytest

from conftest import KIT_ROOT, LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang
from synth import FUSE_C

pytestmark = needs_linux_x64_clang


@pytest.fixture(scope="module")
def lifted(tmp_path_factory):
    """FUSE_C indexed and every function lifted: (target, {name: va}, shard texts)."""
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    work = tmp_path_factory.mktemp("gate")
    t = build_synthetic_target(work, FUSE_C, ("-nostartfiles",))
    T.set_target(t)
    build_index(t)
    conn = sqlite3.connect(t.db_path)
    funcs = {name: va for va, name in conn.execute("SELECT va, name FROM functions")}
    conn.close()
    (work / "all.txt").write_text("".join(f"{v:08x}\n" for v in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(work / "all.txt"),
                          "--out-dir", "shards/complete_unverified", "--workers", "4"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    shards = [p.read_text("utf-8") for p in sorted((T.work_dir() / "shards" / "complete_unverified").glob("*.cpp"))]
    return t, funcs, shards


def test_relocation_names_are_normalized(tmp_path):
    from sysvmatch.deobf_gate import object_fingerprint
    from sysvmatch.elf_obj import compile_sysv_obj

    def obj(callee: str, k: int) -> bytes:
        src = (f'#include "svm_runtime.hpp"\nextern "C" SVM_SYSV_ABI uint64_t {callee}(uint64_t);\n'
               f'extern "C" SVM_SYSV_ABI uint64_t svm_va_00001000(uint64_t rdi) {{ return {callee}(rdi) + {k}ULL; }}\n')
        ok, o, err = compile_sysv_obj(src)
        assert ok, err
        return o

    assert object_fingerprint(obj("__svm_va_00002000", 1)) == object_fingerprint(obj("svm_va_00002000", 1))
    assert object_fingerprint(obj("svm_va_00002000", 1)) != object_fingerprint(obj("svm_va_00002000", 2))
    assert object_fingerprint(obj("svm_va_00002000", 1)) != object_fingerprint(obj("svm_va_00003000", 1))


def test_what_ships_is_what_was_checked(lifted):
    from sysvmatch import target as T
    from sysvmatch.deobf_gate import Checker, function_text, gate_shard
    from sysvmatch.deobfuscate import deobfuscate_shard_cpp, shard_function_spans
    from sysvmatch.elf_obj import compile_sysv_obj

    t, _funcs, shards = lifted
    T.set_target(t)
    statuses = {}
    for raw in shards:
        r = gate_shard(raw, Checker("obj"))
        ok, _o, err = compile_sysv_obj(r.text)
        assert ok, err
        full, _ = deobfuscate_shard_cpp(raw)
        rl, fl, ol = raw.splitlines(), full.splitlines(), r.text.splitlines()
        rs, fs, os_ = shard_function_spans(rl), shard_function_spans(fl), shard_function_spans(ol)
        for va, _a, _b in rs:
            shipped = function_text(ol, os_, va)
            v = r.verdicts.get(va)
            if v is None:  # the passes did not change it
                assert shipped == function_text(rl, rs, va) == function_text(fl, fs, va)
            elif v.status == "pass":
                assert v.evidence == "obj_identical" and shipped != function_text(rl, rs, va)
            else:
                assert v.status == "unproven" and shipped == function_text(rl, rs, va), v
            statuses[va] = v.status if v else "unchanged"
    assert "pass" in statuses.values()


def _corrupt_cast_cleanup(monkeypatch, target_va):
    """A broken pass: when cast_cleanup runs on `target_va`, it also turns `* 8ULL` into `* 9ULL`."""
    from sysvmatch import deobfuscate as d

    real = d.deobfuscate_function_cpp

    def broken(cpp, va=None, sym_map=None, struct_layouts=None, disabled=frozenset(), applied=None, **kw):
        out, st = real(cpp, va=va, sym_map=sym_map, struct_layouts=struct_layouts, disabled=disabled, applied=applied, **kw)
        if va == target_va and "cast_cleanup" not in disabled and "8ULL)" in out:
            out = out.replace("* 8ULL)", "* 9ULL)")
            if applied is not None and "cast_cleanup" not in applied:
                applied.append("cast_cleanup")
        return out, st

    monkeypatch.setattr(d, "deobfuscate_function_cpp", broken)


@pytest.mark.parametrize("tier", ["obj", "diff"])
def test_a_broken_pass_is_found_and_quarantined(lifted, monkeypatch, tier):
    from sysvmatch import target as T
    from sysvmatch.deobf_gate import function_text, gate_shard, make_checker
    from sysvmatch.deobfuscate import shard_function_spans

    t, funcs, shards = lifted
    T.set_target(t)
    va = funcs["trap_if"]  # `rax = rdi * 8` before the return
    raw = next(s for s in shards if f"svm_va_{va:08x}(" in s)
    _corrupt_cast_cleanup(monkeypatch, va)
    checker, close = make_checker(tier)
    try:
        r = gate_shard(raw, checker)
    finally:
        close()
    v = r.verdicts[va]
    assert v.status == "pass" and "cast_cleanup" in v.quarantined, v
    lines = r.text.splitlines()
    shipped = function_text(lines, shard_function_spans(lines), va)
    assert "9ULL" not in shipped and "if (fl_zf)" not in shipped  # condition fusion still applies
    if tier == "diff":
        # Differential execution vouches for every pass but the broken one.
        assert v.quarantined == ("cast_cleanup",) and "diff_fail" in v.reason, v
    else:
        assert v.evidence == "obj_identical"


def test_cache_skips_unchanged_functions(lifted):
    from sysvmatch import target as T
    from sysvmatch.deobf_gate import Checker, gate_shard

    t, _f, shards = lifted
    T.set_target(t)

    class Counting(Checker):
        n = 0

        def check(self, *a):
            Counting.n += 1
            return super().check(*a)

    cache: dict = {}
    first = [gate_shard(s, Counting("obj"), cache) for s in shards]
    for r in first:
        cache.update(r.cache_updates)
    n_first, Counting.n = Counting.n, 0
    again = [gate_shard(s, Counting("obj"), cache) for s in shards]
    assert n_first > 0 and Counting.n == 0
    assert [r.text for r in again] == [r.text for r in first]


def test_build_corpus_worker_gates_each_function(lifted, tmp_path):
    from sysvmatch import build_corpus as bc
    from sysvmatch import target as T
    from sysvmatch.elf_obj import compile_sysv_obj

    t, _f, shards = lifted
    T.set_target(t)
    bc._init_deobf_worker(str(tmp_path / "no_map.json"), verify_tier="obj")
    src = tmp_path / "in" / "shard_0000.cpp"
    src.parent.mkdir()
    src.write_text(shards[0], encoding="utf-8")
    dst = tmp_path / "out" / "shard_0000.cpp"
    st, _rem, _used, verdicts, updates = bc._deobfuscate_shard_task((str(src), str(dst), False))
    assert verdicts and updates and st["functions_processed"] > 0
    assert {v["status"] for v in verdicts} <= {"pass", "unproven"}
    ok, _o, err = compile_sysv_obj(dst.read_text("utf-8"))
    assert ok, err
