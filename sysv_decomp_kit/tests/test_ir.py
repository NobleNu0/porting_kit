"""The statement-level IR (roadmap 2.4): exact round trip, provenance, analyses and canonical printing."""
from __future__ import annotations

import sqlite3

import pytest

from conftest import LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang

FN = '''#include "svm_runtime.hpp"
extern "C" SVM_SYSV_ABI uint64_t svm_va_00001000(
    uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, uint64_t r8, uint64_t r9,
    uint64_t a_stk0, uint64_t a_stk1, uint64_t a_stk2, uint64_t a_stk3,
    __m128 a_xmm0, __m128 a_xmm1, __m128 a_xmm2, __m128 a_xmm3,
    __m128 a_xmm4, __m128 a_xmm5, __m128 a_xmm6, __m128 a_xmm7) {
    uint64_t rax = 0;
    bool fl_cf = false, fl_zf = false, fl_sf = false, fl_of = false, fl_pf = false, fl_df = false;
    { uint64_t _a = static_cast<uint64_t>(rdi); uint64_t _b = static_cast<uint64_t>(5ULL);
      uint64_t _r = static_cast<uint64_t>(_a - _b);
      fl_cf = (_a < _b); fl_of = false;
      fl_zf = (_r == 0); }
    if (fl_zf) goto L_00001020;
    rax = svm::rd<uint64_t>(rsi + 8ULL); rcx = 0ULL; // load
    svm::wr<uint64_t>(rsi, rax);
L_00001020:;
    switch (rax - svm::va(0)) {
        case 0x00001020ULL: goto L_00001020;
        default: SVM_LIFT_FAULT(SVM_FAULT_SWITCH, 0x00001010ULL, rax - svm::va(0));
    }
    return rax;
}
'''


def test_unit_parse_round_trip_and_kinds():
    from sysvmatch import ir

    f = ir.parse_function(FN)
    assert ir.print_function(f) == FN
    assert f.va == 0x1000 and f.ret_type == "uint64_t"
    kinds = [n.kind for n in f.body]
    assert kinds == ["decl", "decl", "block", "branch", "line", "store", "label", "switch", "return"]
    blk = f.body[2]
    assert [c.kind for c in blk.body] == ["decl", "decl", "decl", "line", "assign"]
    assert ir.label_refs(f.body) == {"L_00001020": 2}
    assert {"rdi", "rax", "fl_zf", "_r", "a_stk3"} <= f.locals


def test_unit_defs_uses_and_liveness():
    from sysvmatch import ir

    f = ir.parse_function(FN)
    load = f.body[4].body[0]
    d, u = ir.defs_uses(load, f.locals)
    assert d == {"rax"} and u == {"rsi", ir.MEM}
    d, u = ir.defs_uses(f.body[5], f.locals)
    assert d == {ir.MEM} and u == {"rsi", "rax"}
    stmts, live = ir.liveness(f)
    by = {id(n): lv for n, lv in zip(stmts, live)}
    flag_defs = [n for n in stmts if n.kind == "assign" and n.a["dst"].startswith("fl_")]
    assert [n.a["dst"] for n in flag_defs if "fl_zf" not in by[id(n)] and n.a["dst"] != "fl_zf"] == ["fl_cf", "fl_of"]
    zf = next(n for n in flag_defs if n.a["dst"] == "fl_zf")
    assert "fl_zf" in by[id(zf)]  # read by the branch


def test_unit_changed_nodes_print_canonically():
    from sysvmatch import ir

    f = ir.parse_function(FN)
    rcx = f.body[4].body[1]
    assert ir.remove(rcx, f)
    f.body[3].a["cond"] = "!fl_cf"
    out = ir.print_function(f)
    assert "    rax = svm::rd<uint64_t>(rsi + 8ULL); // load\n" in out
    assert "    if (!fl_cf) goto L_00001020;\n" in out
    blk = f.body[2]
    ir.remove(blk.body[3].body[1], f)  # fl_of = false;
    ir.remove(blk.body[4], f)  # fl_zf = ... (the closing line's only statement)
    out = ir.print_function(f)
    assert ("    { uint64_t _a = static_cast<uint64_t>(rdi); uint64_t _b = static_cast<uint64_t>(5ULL);\n"
            "      uint64_t _r = static_cast<uint64_t>(_a - _b);\n      fl_cf = (_a < _b);\n    }\n") in out
    # a node moved into a new structure is re-indented, its text unchanged
    store = f.body[5]
    new_if = ir.node("if", store.indent, cond="rax", body=[store])
    ir.shift([store], ir.INDENT)
    f.body[5] = new_if
    assert "    if (rax) {\n        svm::wr<uint64_t>(rsi, rax);\n    }\n" in ir.print_function(f)


@pytest.fixture(scope="module")
def lifted(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from synth import ABI_C, EH_CXX, REC_C, RTTI_CXX

    from sysvmatch import target as T
    from sysvmatch.indexer import build_index
    from sysvmatch.lifter import lift_function

    out = []
    for i, (src, cxx) in enumerate(((REC_C, False), (ABI_C, False), (EH_CXX, True), (RTTI_CXX, True))):
        work = tmp_path_factory.mktemp(f"ir{i}")
        t = build_synthetic_target(work, src, ("-nostartfiles",), cxx=cxx)
        T.set_target(t)
        build_index(t)
        con = sqlite3.connect(t.db_path)
        for va, size in con.execute("SELECT va, size FROM functions"):
            lr = lift_function(va, t.read(va, size), symbol=f"svm_va_{va:08x}", elf_bytes=t.elf_bytes,
                               va_to_off_fn=t.va_to_off)
            if lr.ok:
                out.append((lr, size))
        con.close()
    return out


@needs_linux_x64_clang
def test_lifted_and_deobfuscated_functions_round_trip(lifted):
    from sysvmatch import ir
    from sysvmatch.deobfuscate import deobfuscate_function_cpp

    nodes = raw = 0
    for lr, _size in lifted:
        for text in (lr.cpp_code, deobfuscate_function_cpp(lr.cpp_code)[0]):
            f = ir.parse_function(text)
            assert ir.print_function(f) == text, hex(lr.va)
            kinds = [n.kind for n in f.walk()]
            nodes += len(kinds)
            raw += kinds.count("raw")
    assert len(lifted) >= 40 and raw / nodes < 0.03, (raw, nodes)


@needs_linux_x64_clang
def test_statements_carry_their_instruction(lifted):
    for lr, size in lifted:
        f = lr.ir
        stmts = [n for n in f.body[f.body.index(next(n for n in f.body if n.trail.strip().startswith("// simulated"))) + 1 :]
                 if n.kind != "blank"] if any(n.trail.strip().startswith("// simulated") for n in f.body) else []
        assert all(n.va is not None and lr.va <= n.va < lr.va + size for n in stmts if n.kind != "return"), hex(lr.va)
