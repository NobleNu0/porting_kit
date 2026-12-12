"""End-to-end test on a synthetic SysV ELF built from tests/synth.py (no third-party binaries).

Pipeline exercised: target.json -> indexer (eh_frame + symtab discovery, call graph, SCCs) -> lifter ->
-Werror compile of the lifted C++20 -> sandbox differential execution + mutation kill-rate gate (and the SMT
fast tier for small pure leaves) -> lift_complete-style completeness lift of every function.

Needs Linux x86-64 with clang/clang++ on PATH (the sandbox maps the image at a fixed address).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest
from conftest import KIT_ROOT
from conftest import by_name as _by_name
from conftest import lift as _lift
from conftest import needs_linux_x64_clang

pytestmark = needs_linux_x64_clang


def test_index_discovers_functions_and_calls(index):
    rows, edges = index
    names = {r[2] for r in rows.values()}
    for n in ("add_mix", "clamp_i", "popcount_loop", "dispatch", "sum_array", "caller", "lerp",
              "sum_buf", "vla_sum", "jt_tail", "jt_hoisted", "trap_if", "stack_hog"):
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


def _verify(target, index, name):
    from sysvmatch.sandbox_client import SysvSandboxClient
    from sysvmatch.verify import verify_single_function

    rows, _ = index
    va, r = _by_name(rows, name)
    with SysvSandboxClient() as sb:
        return verify_single_function(va, target.read(va, r[1]), r[4], r[5], target.elf_bytes, sb)


def test_indirect_tail_jump_is_not_a_second_switch(target, index, monkeypatch):
    """`jmp reg` only dispatches a table when the register comes from `movsxd`/`add` table arithmetic."""
    from sysvmatch import lifter

    assert _lift(target, index, "jt_tail").cpp_code.count("switch (") == 1
    monkeypatch.setattr(lifter, "_JT_REQUIRE_TABLE_DATAFLOW", False)
    assert _lift(target, index, "jt_tail").cpp_code.count("switch (") == 2  # the bug this guards against
    assert not _verify(target, index, "jt_tail").verified  # and differential execution catches it


def test_hoisted_table_bases_follow_the_indexed_register(target, index, monkeypatch):
    """Each switch reads the table whose base is in the register its `movsxd` indexes."""
    from sysvmatch import lifter

    fixed = _lift(target, index, "jt_hoisted").cpp_code
    assert fixed.count("switch (") == 2
    monkeypatch.setattr(lifter, "_JT_BASE_FROM_TABLE_REG", False)
    assert _lift(target, index, "jt_hoisted").cpp_code != fixed  # "most recent rip-lea" picks the wrong table
    assert not _verify(target, index, "jt_hoisted").verified


def test_dynamic_alloca_takes_its_frame_from_native_alloca(target, index):
    """A function that sets `rsp` from a register must not keep its simulated stack in a fixed array."""
    cpp = _lift(target, index, "vla_sum").cpp_code
    assert "__builtin_alloca_with_align" in cpp
    assert "alloca > zone" in cpp  # every dynamic rsp write is range-checked
    assert "__builtin_alloca_with_align" not in _lift(target, index, "add_mix").cpp_code


def test_audit_flags_cfg_hazards_and_stale_bodies(target, index, monkeypatch):
    """audit_lifter finds the hazards from the binary alone and spots bodies an older lifter produced."""
    from sysvmatch import lifter
    from sysvmatch.audit_lifter import audit_function, check_body, iter_shard_bodies

    rows, _ = index

    def facts(name):
        va, r = _by_name(rows, name)
        return audit_function(va, target.read(va, r[1]), target.elf_bytes)

    f_tail, f_hoist, f_vla, f_plain = facts("jt_tail"), facts("jt_hoisted"), facts("vla_sum"), facts("add_mix")
    assert f_tail["dataflow_dependent_switch"] and not f_tail["base_register_dependent_table"]
    assert f_hoist["base_register_dependent_table"] and len(f_hoist["switch_tables"]) == 2
    assert f_vla["dynamic_rsp"] and not f_plain["dynamic_rsp"]
    assert not any(f_plain[k] for k in ("dataflow_dependent_switch", "base_register_dependent_table",
                                        "unresolved_computed_jmp", "switch_tables"))

    good_tail, good_hoist, good_vla = (_lift(target, index, n).cpp_code for n in ("jt_tail", "jt_hoisted", "vla_sum"))
    assert check_body(f_tail, good_tail) == check_body(f_hoist, good_hoist) == check_body(f_vla, good_vla) == []
    assert check_body(f_vla, good_vla.replace("__builtin_alloca_with_align", "fixed_stk")) == ["stale_fixed_stack"]
    va_tail, _r = _by_name(rows, "jt_tail")
    assert [va for va, _body in iter_shard_bodies(good_tail)] == [va_tail]

    monkeypatch.setattr(lifter, "_JT_REQUIRE_TABLE_DATAFLOW", False)
    assert check_body(f_tail, _lift(target, index, "jt_tail").cpp_code) == ["stale_switch_targets"]
    monkeypatch.setattr(lifter, "_JT_REQUIRE_TABLE_DATAFLOW", True)
    monkeypatch.setattr(lifter, "_JT_BASE_FROM_TABLE_REG", False)
    assert check_body(f_hoist, _lift(target, index, "jt_hoisted").cpp_code) == ["stale_switch_targets"]


def test_audit_cli_reports_stale_shard(target, index, tmp_path, monkeypatch):
    """End to end: a shard written by the pre-fix lifter is reported and listed for re-lifting."""
    import os

    from sysvmatch import build_corpus, lifter

    monkeypatch.setattr(lifter, "_JT_REQUIRE_TABLE_DATAFLOW", False)
    stale = _lift(target, index, "jt_tail").cpp_code
    monkeypatch.setattr(lifter, "_JT_REQUIRE_TABLE_DATAFLOW", True)
    stage = build_corpus.shards_root() / "audit_stage"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "shard_0000.cpp").write_text(stale + "\n" + _lift(target, index, "vla_sum").cpp_code, encoding="utf-8")
    va_file, report = tmp_path / "stale.txt", tmp_path / "audit.json"
    env = dict(os.environ, SYSVMATCH_TARGET=str(target.source), PYTHONPATH=str(KIT_ROOT))
    try:
        res = subprocess.run(
            [sys.executable, "-m", "sysvmatch.audit_lifter", "--shards", "--workers", "2",
             "--emit-va-file", str(va_file), "--out", str(report)],
            env=env, capture_output=True, text=True,
        )
    finally:
        shutil.rmtree(stage)
    assert res.returncode == 1, res.stdout + res.stderr
    rows, _ = index
    va_tail, _r = _by_name(rows, "jt_tail")
    assert va_file.read_text().split() == [f"{va_tail:08x}"]
    doc = json.loads(report.read_text())
    assert doc["bodies_checked"] == 2 and doc["stale_bodies"] == 1
    assert doc["counts"]["dynamic_rsp"] == 2  # vla_sum, stack_hog
    assert doc["counts"]["stale_fixed_stack"] == 0


@pytest.mark.parametrize(
    "name",
    ["add_mix", "clamp_i", "popcount_loop", "dispatch", "caller", "lerp", "jt_tail", "jt_hoisted", "vla_sum"],
)
def test_differential_verification(target, index, name):
    out = _verify(target, index, name)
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
        "#define SVM_STANDALONE_DIAGNOSTICS\n"
        '#include "svm_standalone_image.hpp"\n'
        "#define SVM_FAULT_IMPLEMENTATION\n"
        '#include "svm_fault.hpp"\n'
        "#define SVM_COVERAGE_IMPLEMENTATION\n"
        '#include "svm_coverage.hpp"\n'
        "static bool alloc_fixed(std::uint64_t, std::size_t) { return false; }\n"
        "static bool protect(std::uint64_t, std::size_t, svm::standalone::Prot) { return true; }\n"
        "int probe(const std::uint8_t* b, std::size_t n) {\n"
        "    svm::standalone::StandalonePlatform pf{};\n"
        "    pf.alloc_fixed = &alloc_fixed;\n"
        "    pf.protect = &protect;\n"
        "    svm::standalone::StandaloneImage img(pf);\n"
        "    std::string err;\n"
        "    if (!svm::standalone::install_fault_reporter(img, 0, 0, 0)) return 2;\n"
        "    return img.load(b, n, &err) ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{RUNTIME_INCLUDE_DIR}", "-c", str(tu),
         "-o", str(tmp_path / "standalone_tu.o")],
        check=True,
    )
