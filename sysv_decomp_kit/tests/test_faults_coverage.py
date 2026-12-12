"""Named lift faults, the fault symbolizer, and function coverage of a run (roadmap 3.1 and 3.3)."""
from __future__ import annotations

import subprocess

import hostbuild as hb
from conftest import by_name, lift, needs_linux_x64_clang

pytestmark = needs_linux_x64_clang

FAULT_MAIN = """#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "svm_runtime.hpp"
#define SVM_FAULT_IMPLEMENTATION
#include "svm_fault.hpp"
{decls}
int main(int argc, char** argv) {{
    (void)argc;
    const uint64_t x = std::strtoull(argv[1], nullptr, 0);
    std::printf("%llu\\n", static_cast<unsigned long long>({call}));
    return 0;
}}
"""


def _fault_host(tmp_path, target, index, name):
    lr = lift(target, index, name)
    va, _r = by_name(index[0], name)
    sym = f"svm_va_{va:08x}"
    main = FAULT_MAIN.format(decls=hb.declaration(lr.cpp_code, sym), call=hb.call(lr.cpp_code, sym, ["x"]))
    objs = hb.compile_units(tmp_path, {"lifted": lr.cpp_code, "main": main}, flags=("-DSVM_NAMED_FAULTS=1",))
    return hb.link(tmp_path, objs), lr.cpp_code


def test_trap_instruction_is_a_named_fault(target, index, tmp_path):
    exe, cpp = _fault_host(tmp_path, target, index, "trap_if")
    assert "SVM_LIFT_FAULT(SVM_FAULT_TRAP_INSN," in cpp and "__builtin_trap" not in cpp
    ok = subprocess.run([str(exe), "6"], capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "42"
    bad = subprocess.run([str(exe), "42"], capture_output=True, text=True)
    assert bad.returncode != 0
    assert "[svm] lift fault: trap instruction at guest 0x" in bad.stderr, bad.stderr

    from sysvmatch.symbolize import parse_log, symbolize

    rep = symbolize(parse_log(bad.stderr), None)
    assert rep and rep[0]["kind"] == "trap instruction"
    assert rep[0]["guest"][0]["function"] == "trap_if"


def test_stack_allocation_past_the_zone_is_a_named_fault(target, index, tmp_path):
    exe, cpp = _fault_host(tmp_path, target, index, "stack_hog")
    assert "SVM_LIFT_FAULT(SVM_FAULT_ALLOCA," in cpp
    ok = subprocess.run([str(exe), "4096"], capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "3"
    bad = subprocess.run([str(exe), str(1 << 20)], capture_output=True, text=True)
    assert bad.returncode != 0
    assert "[svm] lift fault: dynamic stack allocation past the alloca zone at guest 0x" in bad.stderr, bad.stderr


def test_switch_default_names_the_jump(target, index):
    cpp = lift(target, index, "dispatch").cpp_code
    assert "default: SVM_LIFT_FAULT(SVM_FAULT_SWITCH, 0x" in cpp


def test_plain_builds_still_trap_without_a_handler(target, index, tmp_path):
    """Without SVM_NAMED_FAULTS (the sandbox, third-party hosts) the macro is __builtin_trap: no extra symbol."""
    lr = lift(target, index, "trap_if")
    hb.compile_units(tmp_path, {"plain": lr.cpp_code})
    nm = subprocess.run(["nm", "-u", str(tmp_path / "plain.o")], capture_output=True, text=True, check=True).stdout
    assert "svm_lift_fault" not in nm


COVERAGE_MAIN = """#include <cstdint>
#include <cstdio>
#include "svm_runtime.hpp"
#define SVM_COVERAGE_IMPLEMENTATION
#include "svm_coverage.hpp"
{decls}
struct Entry {{ uint64_t va; uint32_t size; uint32_t flags; void* fn_ptr; }};
static const Entry kTable[] = {{ {table} }};
int main(int argc, char** argv) {{
    (void)argc;
    uint64_t acc = 0;
    {calls}
    std::printf("%llu\\n", static_cast<unsigned long long>(acc));
    return svm::coverage::write_guest_vas(argv[1], kTable, sizeof(kTable) / sizeof(kTable[0])) ? 0 : 1;
}}
"""


def test_coverage_lists_exactly_the_functions_that_ran(target, index, tmp_path):
    from sysvmatch.build_corpus import COVERAGE_CFLAGS, NO_COVERAGE_CFLAGS
    from sysvmatch.coverage import coverage_first, merge_runs, read_run

    names = ("add_mix", "clamp_i", "popcount_loop")
    lifted = {n: lift(target, index, n).cpp_code for n in names}
    vas = {n: by_name(index[0], n)[0] for n in names}
    syms = {n: f"svm_va_{vas[n]:08x}" for n in names}
    ran = ("add_mix", "clamp_i")
    main = COVERAGE_MAIN.format(
        decls="\n".join(hb.declaration(lifted[n], syms[n]) for n in names),
        table=", ".join(f"{{0x{vas[n]:x}ULL, 0, 0, reinterpret_cast<void*>(&{syms[n]})}}" for n in names),
        calls="\n    ".join(f"acc += {hb.call(lifted[n], syms[n], ['3', '1', '9'])};" for n in ran),
    )
    objs = hb.compile_units(tmp_path, {f"lifted_{n}": lifted[n] for n in names}, flags=COVERAGE_CFLAGS)
    objs += hb.compile_units(tmp_path, {"main": main}, flags=NO_COVERAGE_CFLAGS)
    exe = hb.link(tmp_path, objs)
    out = tmp_path / "run1.txt"
    subprocess.run([str(exe), str(out)], check=True, capture_output=True)
    assert read_run(out) == {vas[n] for n in ran}

    doc = merge_runs([read_run(out), {vas["add_mix"]}])
    assert doc["runs"] == 2
    assert doc["functions"][f"0x{vas['add_mix']:08x}"] == 2
    assert f"0x{vas['popcount_loop']:08x}" not in doc["functions"]
    counts = {int(k, 16): v for k, v in doc["functions"].items()}
    order = coverage_first([vas["popcount_loop"], vas["clamp_i"], vas["add_mix"]], lambda v: v, counts)
    assert order == [vas["add_mix"], vas["clamp_i"], vas["popcount_loop"]]
