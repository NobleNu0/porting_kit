"""Each de-obfuscation pass alone: a body it must change and a body it must leave alone (roadmap 2.3).

Pure text tests (no compiler): every pass in deobfuscate.PASSES must have an entry here.
"""
from __future__ import annotations

import pytest

HDR = ('extern "C" SVM_SYSV_ABI uint64_t svm_va_00001000(\n'
       '    uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, uint64_t r8, uint64_t r9,\n'
       '    uint64_t a_stk0, uint64_t a_stk1, uint64_t a_stk2, uint64_t a_stk3,\n'
       '    __m128 a_xmm0, __m128 a_xmm1, __m128 a_xmm2, __m128 a_xmm3,\n'
       '    __m128 a_xmm4, __m128 a_xmm5, __m128 a_xmm6, __m128 a_xmm7) {\n')


def fn(body: str, va: int = 0x1000) -> str:
    return HDR.replace("svm_va_00001000", f"svm_va_{va:08x}") + body + "}\n"


def call(va: int, args: str = "rdi, rsi, rdx, rcx, r8, r9, a_stk0, a_stk1, a_stk2, a_stk3") -> str:
    return (f"__svm_va_{va:08x}({args}, ymm[0].lo.ps(), ymm[1].lo.ps(), ymm[2].lo.ps(), ymm[3].lo.ps(), "
            "ymm[4].lo.ps(), ymm[5].lo.ps(), ymm[6].lo.ps(), ymm[7].lo.ps())")


# The lifter's prologue, as emitted for a leaf (sysvmatch.lifter).
PROLOGUE = """    alignas(32) uint8_t stk[320]{};
    uint64_t rax = 0;
    uint64_t rbx = 0, rbp = 0;
    uint64_t rsp = reinterpret_cast<uint64_t>(&stk[192]);
    uint64_t r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0;
    (void)stk; (void)rax; (void)rsp;
    (void)rdi; (void)rsi; (void)rdx; (void)rcx; (void)r8; (void)r9;
    (void)rbx; (void)rbp; (void)r10; (void)r11; (void)r12; (void)r13; (void)r14; (void)r15;
    bool fl_cf = false, fl_zf = false, fl_sf = false, fl_of = false, fl_pf = false, fl_df = false;
    (void)fl_cf; (void)fl_zf; (void)fl_sf; (void)fl_of; (void)fl_pf; (void)fl_df;
    svm::Ymm ymm[16]{};
    ymm[0].lo = svm::Xmm::from_ps(a_xmm0); ymm[1].lo = svm::Xmm::from_ps(a_xmm1);
    ymm[2].lo = svm::Xmm::from_ps(a_xmm2); ymm[3].lo = svm::Xmm::from_ps(a_xmm3);
    ymm[4].lo = svm::Xmm::from_ps(a_xmm4); ymm[5].lo = svm::Xmm::from_ps(a_xmm5);
    ymm[6].lo = svm::Xmm::from_ps(a_xmm6); ymm[7].lo = svm::Xmm::from_ps(a_xmm7);
    svm::wr<uint64_t>(rsp + 0ULL, a_stk0);
    svm::wr<uint64_t>(rsp + 8ULL, a_stk1);
    svm::wr<uint64_t>(rsp + 16ULL, a_stk2);
    svm::wr<uint64_t>(rsp + 24ULL, a_stk3);
    rsp -= 8ULL; // simulated return address slot at entry
"""
CMP_BLOCK = """    { uint64_t _a = static_cast<uint64_t>(rdi); uint64_t _b = static_cast<uint64_t>(static_cast<uint64_t>(42ULL));
      uint64_t _r = static_cast<uint64_t>(_a - _b);
      fl_cf = (_a < _b);
      fl_zf = (_r == 0);
      fl_sf = (static_cast<int64_t>(_r) < 0);
      fl_of = ((static_cast<int64_t>((_a ^ _b) & (_a ^ _r))) < 0);
      fl_pf = (__builtin_parity(static_cast<unsigned>(_r & 0xFFu)) == 0);
    }
"""
LEAF = PROLOGUE + CMP_BLOCK + """    if (fl_zf) goto L_00001182;
    rax = static_cast<uint64_t>(((rdi * 8ULL)));
    rsp += 8ULL;
    return rax;
L_00001182:;
    SVM_LIFT_FAULT(SVM_FAULT_TRAP_INSN, 0x00001182ULL, 0);
"""
ARGS18 = "uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t, uint64_t, uint64_t, uint64_t,__m128,__m128,__m128,__m128,__m128,__m128,__m128,__m128"
TAIL = ("    return reinterpret_cast<uint64_t(SVM_SYSV_ABI *)(" + ARGS18 + ")>(svm::rd<uint64_t>((rcx + (rax * 8ULL))))"
        "(rdi, rsi, rdx, rcx, r8, r9, a_stk0, a_stk1, a_stk2, a_stk3, ymm[0].lo.ps(), ymm[1].lo.ps(), ymm[2].lo.ps(), "
        "ymm[3].lo.ps(), ymm[4].lo.ps(), ymm[5].lo.ps(), ymm[6].lo.ps(), ymm[7].lo.ps());\n")

SYMS = {0x1000: {"symbol": "Bag::push", "role": "method", "source": "rtti", "class_name": "Bag"}}
SUMMARIES = {0x2000: {"rdi": "ptr", "a_xmm1": "f32"}}  # typed: param_recovery needs only the names
# A method of a recovered class, for field_names and virtual_calls.
CLASS_SYMS = {0x1000: {"symbol": "Bag::push", "role": "vtable_slot", "source": "rtti", "class_name": "Bag", "slot": 0},
              0x3000: {"symbol": "Bag::size", "role": "vtable_slot", "source": "rtti", "class_name": "Bag", "slot": 1}}
LAYOUTS = {"Bag": [{"offset": 0, "size": 8, "kind": "vptr"}, {"offset": 8, "size": 4, "kind": "i32"},
                   {"offset": 16, "size": 8, "kind": "f64"}]}
VTABLES = {"Bag": [0x1000, 0x3000]}
# A jump table at 0x2000: entries relative to it; the fourth is not a case.
_JT = [0x1017 - 0x2000, 0x101C - 0x2000, 0x1017 - 0x2000, 0x7FFF]
_JT_BYTES = b"".join(x.to_bytes(4, "little", signed=True) for x in _JT)


def IMAGE(va: int, size: int) -> bytes | None:
    return _JT_BYTES[va - 0x2000 : va - 0x2000 + size] if 0x2000 <= va and va + size <= 0x2000 + len(_JT_BYTES) else None


def jump_table(base: str) -> str:
    return fn(f"""    rax = static_cast<uint64_t>(static_cast<uint32_t>(rdi));
    rcx = {base};
    rax = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(svm::rd<uint32_t>((rcx + (rax * 4ULL))))));
    {{ uint64_t _a = rax; uint64_t _b = rcx;
      uint64_t _r = static_cast<uint64_t>(_a + _b);
      fl_zf = (_r == 0);
      rax = static_cast<uint64_t>(_r);
    }}
    switch (rax - svm::va(0)) {{
        case 0x00001017ULL: goto L_a;
        case 0x0000101CULL: goto L_b;
        default: SVM_LIFT_FAULT(SVM_FAULT_SWITCH, 0x00001015ULL, rax - svm::va(0));
    }}
L_a:;
    return 1ULL;
L_b:;
    return 2ULL;
""")


# pass -> (body it must change, a check on the result, body it must leave alone[, sym_map])
CASES = {
    "dead_flags": (
        fn("    fl_zf = (rax == 0);\n    fl_zf = (rcx == 0);\n    if (fl_zf) goto L_10;\n    return rax;\nL_10:;\n    return rcx;\n"),
        lambda out: "(rax == 0)" not in out and "fl_zf = (rcx == 0);" in out,
        fn("    fl_zf = (rax == 0);\n    fl_cf = (rcx == 0);\n    if (fl_zf || fl_cf) goto L_10;\n    return rax;\nL_10:;\n    return rcx;\n"),
    ),
    "unused_temps": (
        fn("    { uint64_t _a = rax; uint64_t _b = rcx;\n      uint64_t _r = static_cast<uint64_t>(_a - _b);\n    }\n    return rax;\n"),
        lambda out: "_r" not in out and "_a" not in out,
        fn("    { uint64_t _a = rax; uint64_t _b = rcx;\n      uint64_t _r = static_cast<uint64_t>(_a - _b);\n      rax = _r;\n    }\n    return rax;\n"),
    ),
    "fallthrough_gotos": (
        fn("    rax = 1;\n    goto L_20;\nL_20:;\n    return rax;\n"),
        lambda out: "goto" not in out and "L_20:;" in out,
        fn("    goto L_20;\n    rax = 1;\nL_20:;\n    return rax;\n"),
    ),
    "dead_labels": (
        fn("    rax = 1;\nL_30:;\n    return rax;\n"),
        lambda out: "L_30" not in out,
        fn("    if (rax) goto L_30;\n    rax = 1;\nL_30:;\n    return rax;\n"),
    ),
    "if_else_diamonds": (
        fn("    if (rax == 0) goto L_e0;\n    rcx = 1;\n    goto L_f0;\nL_e0:;\n    rcx = 2;\nL_f0:;\n    return rcx;\n"),
        lambda out: "if (!(rax == 0)) {" in out and "} else {" in out and "goto" not in out,
        fn("    if (rdx == 0) goto L_e0;\n    if (rax == 0) goto L_e0;\n    rcx = 1;\n    goto L_f0;\nL_e0:;\n    rcx = 2;\nL_f0:;\n    return rcx;\n"),
    ),
    "forward_skip_ifs": (
        fn("    if (rax == 0) goto L_a0;\n    rcx = 1;\nL_a0:;\n    return rcx;\n"),
        lambda out: "if (!(rax == 0)) {" in out and "goto" not in out,
        fn("    if (rax == 0) goto L_a0;\n    return rcx;\nL_a0:;\n    return rax;\n"),
    ),
    "identity_folding": (
        fn("    rax = rax;\n    rcx = svm::rd<uint64_t>(rdi + 0ULL);\n    return rax + rcx;\n"),
        lambda out: "rax = rax;" not in out and "svm::rd<uint64_t>(rdi)" in out,
        fn("    rax = rcx;\n    rcx = svm::rd<uint64_t>(rdi + 8ULL);\n    return rax + rcx;\n"),
    ),
    "condition_fusion": (
        fn(CMP_BLOCK + "    if (fl_zf) goto L_b0;\n    return rax;\nL_b0:;\n    return rcx;\n"),
        lambda out: "if (static_cast<uint64_t>(rdi) == static_cast<uint64_t>(static_cast<uint64_t>(42ULL))) goto L_b0;" in out
        and "_r" not in out,
        fn(CMP_BLOCK + "    if (fl_zf) goto L_b0;\n    rax = fl_cf;\n    return rax;\nL_b0:;\n    return rcx;\n"),
    ),
    "do_while_loops": (
        fn("L_c0:;\n    rax = rax + 1ULL;\n    if (rax < 10ULL) goto L_c0;\n    return rax;\n"),
        lambda out: "do {" in out and "} while (rax < 10ULL);" in out and "L_c0" not in out,
        fn("    if (rdi) goto L_c0;\nL_c0:;\n    rax = rax + 1ULL;\n    if (rax < 10ULL) goto L_c0;\n    return rax;\n"),
    ),
    "cast_cleanup": (
        fn("    return static_cast<uint64_t>(rax) + svm::rd<uint64_t>(rdi + static_cast<uint64_t>(16LL));\n"),
        lambda out: "return rax + svm::rd<uint64_t>(rdi + 0x10ULL);" in out,
        fn("    return static_cast<uint32_t>(rax);\n"),
    ),
    "stack_frame_elision": (
        fn(LEAF),
        lambda out: "uint8_t stk[" not in out and "simulated return address" not in out and "rsp" not in out.split("{", 1)[1],
        fn(LEAF.replace("    rsp += 8ULL;\n", "    svm::wr<uint64_t>(rsp + 8ULL, rax);\n    rsp += 8ULL;\n")),
    ),
    "unused_locals": (
        fn(LEAF),
        lambda out: "svm::Ymm ymm[16]{};" not in out and "r10 = 0" not in out and "rbx = 0" not in out,
        fn(LEAF.replace("    rsp += 8ULL;\n", "    rax += ymm[1].lo.u64() + rbx + rbp + r10 + r11 + r12 + r13 + r14 + r15;\n"
                        "    rsp += 8ULL;\n")),
    ),
    "musttail": (
        fn(PROLOGUE + TAIL),
        lambda out: "SVM_MUSTTAIL return reinterpret_cast<" in out,
        fn(PROLOGUE + TAIL.replace("a_stk3,", "svm::rd<uint64_t>(reinterpret_cast<uint64_t>(&stk[8])),")),
    ),
    "symbol_comments": (
        fn("    return rdi;\n"),
        lambda out: out.startswith("// Symbol: Bag::push | Role: method | Src: rtti\n"),
        fn("    return rdi;\n"),
        {0x2000: SYMS[0x1000]},
    ),
    "param_recovery": (
        fn(f"    rax = {call(0x2000)};\n    return rax;\n"),
        lambda out: "__svm_va_00002000(rdi, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, __m128{}, ymm[1].lo.ps(), "
        "__m128{}, __m128{}, __m128{}, __m128{}, __m128{}, __m128{});" in out,
        fn(f"    rax = {call(0x3000)};\n    return rax;\n"),
    ),
    "stack_slots": (
        fn(PROLOGUE + "    { uint64_t _pv = rbx; rsp -= 8ULL; svm::wr<uint64_t>(rsp, _pv); }\n    rbx = rdi;\n"
           "    rax = svm::rd<uint64_t>(rsp + 16ULL);\n    rbx = svm::rd<uint64_t>(rsp);\n    rsp += 8ULL;\n    rsp += 8ULL;\n"
           "    return rax + rbx;\n"),
        lambda out: "uint64_t var_8 = 0, arg_0 = a_stk0;" in out and "var_8 = rbx;" in out and "rax = arg_0;" in out
        and "rbx = var_8;" in out and "rsp +" not in out.split("// simulated", 1)[1],
        fn(PROLOGUE + "    { uint64_t _pv = rbx; rsp -= 8ULL; svm::wr<uint64_t>(rsp, _pv); }\n    rdi = rsp;\n"
           "    rax = svm::rd<uint64_t>(rsp + 16ULL);\n    rbx = svm::rd<uint64_t>(rsp);\n    rsp += 8ULL;\n    rsp += 8ULL;\n"
           "    return rax + rbx + svm::rd<uint64_t>(rdi);\n"),
    ),
    "dead_stores": (
        fn("    rcx = rdi + 1ULL;\n    rdx = rcx;\n    rcx = rsi;\n    ymm[3] = svm::Ymm{};\n"
           "    for (int _zi = 1; _zi < 16; ++_zi) ymm[_zi] = svm::Ymm{};\n    return rcx;\n"),
        lambda out: "rdi + 1ULL" not in out and "rdx = rcx;" not in out and "Ymm" not in out
        and "(void)rdi; (void)rdx;" in out,  # parameters it no longer mentions stay referenced
        fn("    rcx = rdi + 1ULL;\n    ymm[3].lo = svm::Xmm::from_ps(a_xmm0);\n    rax = rcx + ymm[3].lo.u64();\n"
           "    return rax;\n"),
    ),
    "switch_recovery": (
        jump_table("static_cast<uint64_t>(svm::va(0x00002000ULL))"),
        lambda out: "uint64_t jt_2000 = 0;" in out and "jt_2000 = rax;\n    rax = static_cast" in out
        and "switch (jt_2000) {\n        case 0: case 2: goto L_a;\n        case 1: goto L_b;\n    }\n"
            "    switch (rax - svm::va(0)) {" in out,  # an index past the entries read keeps the original switch
        jump_table("rsi"),
    ),
    "field_names": (
        fn("    rax = svm::rd<uint32_t>(rdi + 8ULL);\n    rbx = rdi;\n"
           "    svm::wr<double>(rbx + 16ULL, svm::rd<double>(rbx + 16ULL) + 1.0);\n    return rax;\n"),
        lambda out: "struct __attribute__((packed, may_alias)) Bag_fields {" in out and "    uint32_t f_8;  // +0x8" in out
        and "auto* const self = reinterpret_cast<Bag_fields*>(rdi);" in out and "rax = self->f_8;" in out
        and "self->f_10 = self->f_10 + 1.0;" in out,
        fn("    rax = svm::rd<uint64_t>(rdi + 8ULL);\n    rdi = rsi;\n    rax += svm::rd<uint32_t>(rdi + 8ULL);\n"
           "    return rax;\n"),
    ),
    "virtual_calls": (
        fn("    rax = svm::rd<uint64_t>(rdi);\n    rax = svm::rd<uint64_t>(rax + 8ULL);\n    return rax;\n"),
        lambda out: "rax = svm::rd<uint64_t>(rax + Bag_vtable::size);" in out
        and "struct Bag_vtable { static constexpr uint64_t push = 0x0, size = 0x8; };" in out,
        fn("    rax = svm::rd<uint64_t>(rsi);\n    rax = svm::rd<uint64_t>(rax + 8ULL);\n    return rax;\n"),
    ),
    "call_arg_types": (
        fn(f"    rax = {call(0x2000)};\n    return rax;\n"),
        lambda out: "__svm_va_00002000(/*ptr*/ rdi, rsi," in out and "/*f32*/ ymm[1].lo.ps(), ymm[2]" in out,
        fn(f"    rax = {call(0x3000)};\n    return rax;\n"),
    ),
    "div8_helpers": (
        fn('    { uint16_t _ax = rax; uint8_t _dv = rcx;\n      __asm__("divb %[d]" : "+&a"(_ax) : [d] "q"(_dv) : "cc");\n      rax = _ax; }\n    return rax;\n'),
        lambda out: "_ax = svm::udiv8(_ax, _dv);" in out and "__asm__" not in out,
        fn("    return rax / rcx;\n"),
    ),
}
FUSION_SHARD = (
    '#include "svm_runtime.hpp"\n'
    'extern "C" SVM_SYSV_ABI uint64_t __svm_va_00002000(uint64_t);\n'
    'extern "C" SVM_SYSV_ABI uint64_t svm_va_00001000(uint64_t rdi) {\n    return __svm_va_00002000(rdi) + 1ULL;\n}\n'
    'extern "C" SVM_SYSV_ABI uint64_t svm_va_00001100(uint64_t rdi) {\n    return __svm_va_00002000(rdi) + 2ULL;\n}\n'
)
FUSION_MAP = {0x2000: ("svm_va_00002000", "uint64_t", 1)}


def _only(name: str, text: str, sym_map=None):
    from sysvmatch.deobfuscate import ALL_PASSES, deobfuscate_shard_cpp

    applied: dict[int, list[str]] = {}
    out, _st = deobfuscate_shard_cpp(text, sym_map=sym_map, struct_layouts=LAYOUTS, direct_callee_map=FUSION_MAP,
                                     summaries=SUMMARIES, vtables=VTABLES, read_image=IMAGE,
                                     disabled_by_va={0x1000: ALL_PASSES - {name}, 0x1100: ALL_PASSES - {name}},
                                     applied_by_va=applied)
    return out, applied


def test_every_pass_has_cases():
    from sysvmatch.deobfuscate import PASS_NAMES

    assert set(CASES) | {"direct_callee_fusion"} == set(PASS_NAMES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_pass_alone(name):
    case = CASES[name]
    change, check, keep = case[0], case[1], case[2]
    sym_map = {"symbol_comments": SYMS, "field_names": CLASS_SYMS, "virtual_calls": CLASS_SYMS}.get(name)
    out, applied = _only(name, change, sym_map)
    assert applied[0x1000] == [name], (applied, out)
    assert check(out), out
    keep_map = case[3] if len(case) > 3 else sym_map
    out2, applied2 = _only(name, keep, keep_map)
    assert applied2[0x1000] == [] and out2 == keep, out2


def test_direct_callee_fusion_per_function():
    from sysvmatch.deobfuscate import ALL_PASSES, deobfuscate_shard_cpp

    out, applied = _only("direct_callee_fusion", FUSION_SHARD)
    assert applied == {0x1000: ["direct_callee_fusion"], 0x1100: ["direct_callee_fusion"]}
    assert "__svm_va_00002000" not in out and out.count("svm_va_00002000(") == 3  # declaration + two calls
    # Fusion off for one function: it keeps the original call, so the original declaration comes back.
    out2, st = deobfuscate_shard_cpp(FUSION_SHARD, direct_callee_map=FUSION_MAP, disabled_by_va={0x1100: ALL_PASSES})
    assert 'extern "C" SVM_SYSV_ABI uint64_t svm_va_00002000(uint64_t);' in out2
    assert 'extern "C" SVM_SYSV_ABI uint64_t __svm_va_00002000(uint64_t);' in out2
    assert "return __svm_va_00002000(rdi) + 2ULL;" in out2 and "return svm_va_00002000(rdi) + 1ULL;" in out2
    assert st["direct_callees_fused"] == 2  # the declaration and the one call


def test_callee_summaries_reach_a_fixpoint():
    """A callee that reads rdi; a caller that only passes arguments on; two functions that hand rsi to each other
    and never read it; a function that reads its first stack argument."""
    from sysvmatch.deobfuscate import callee_summaries

    ret = "    rsp += 8ULL;\n    return rax;\n"
    shard = "".join([
        fn(PROLOGUE + "    rax = rdi + 1ULL;\n" + ret, 0x2000),
        fn(PROLOGUE + f"    rsp -= 8ULL;\n    rax = {call(0x2000, 'rdi, rsi, rdx, rcx, r8, r9, svm::rd<uint64_t>(rsp + 8ULL), '
           'svm::rd<uint64_t>(rsp + 16ULL), svm::rd<uint64_t>(rsp + 24ULL), svm::rd<uint64_t>(rsp + 32ULL)')};\n"
           "    rsp += 8ULL;\n" + ret, 0x1000),
        fn(PROLOGUE + f"    rax = {call(0x4000)};\n" + ret, 0x3000),
        fn(PROLOGUE + f"    rax = {call(0x3000)} + rdx;\n" + ret, 0x4000),
        fn(PROLOGUE + "    rax = svm::rd<uint32_t>(rsp + 8ULL);\n" + ret, 0x5000),
    ])
    summ = callee_summaries([shard])
    assert summ == {0x2000: {"rdi"}, 0x1000: {"rdi"}, 0x3000: {"rdx"}, 0x4000: {"rdx"}, 0x5000: {"a_stk0"}}, summ
    assert callee_summaries([shard], only=[0x2000]) == {0x2000: {"rdi"}}


def test_typed_summaries_propagate_pointers():
    """A callee that dereferences rdi, adds rsi and reads xmm1 as a double; a caller that hands its own rdi on."""
    from sysvmatch.deobfuscate import typed_summaries

    ret = "    rsp += 8ULL;\n    return rax;\n"
    shard = "".join([
        fn(PROLOGUE + "    rax = svm::rd<uint64_t>(rdi + 8ULL) + rsi + static_cast<uint64_t>(ymm[1].lo.f64(0));\n"
           + ret, 0x2000),
        fn(PROLOGUE + f"    rbx = rdi;\n    rax = {call(0x2000, 'rbx, rsi, rdx, rcx, r8, r9, a_stk0, a_stk1, a_stk2, a_stk3')};\n"
           + ret, 0x1000),
    ])
    kinds = typed_summaries([shard], {0x2000: frozenset({"rdi", "rsi", "a_xmm1"}), 0x1000: frozenset({"rdi", "rsi"})})
    assert kinds == {0x2000: {"rdi": "ptr", "rsi": "int", "a_xmm1": "f64"}, 0x1000: {"rdi": "ptr", "rsi": "int"}}, kinds


def test_all_passes_disabled_is_the_identity():
    from sysvmatch.deobfuscate import ALL_PASSES, deobfuscate_shard_cpp

    for change, *_ in CASES.values():
        out, _ = deobfuscate_shard_cpp(change, sym_map=SYMS, disabled_by_va={0x1000: ALL_PASSES})
        assert out == change


def test_pass_versions_key_the_cache(monkeypatch):
    import dataclasses

    from sysvmatch import deobfuscate as d

    before = d.pass_set_version()
    old = next(p.version for p in d.PASSES if p.name == "cast_cleanup")
    bumped = tuple(dataclasses.replace(p, version=p.version + 1) if p.name == "cast_cleanup" else p for p in d.PASSES)
    monkeypatch.setattr(d, "PASSES", bumped)
    assert d.pass_set_version() != before and f"cast_cleanup@{old + 1}" in d.pass_set_version()
    assert "cast_cleanup" not in d.pass_set_version(frozenset({"cast_cleanup"}))
