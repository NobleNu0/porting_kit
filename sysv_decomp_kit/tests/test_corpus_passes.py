"""Text-level corpus passes of build_corpus (no ELF, sandbox or compiler needed)."""
from __future__ import annotations

import sys
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

M8 = ", ".join(["__m128"] * 8)
YMM8 = ", ".join(f"ymm[{i}].lo.ps()" for i in range(8))


def _decl(name: str, n_stk: int) -> str:
    return f'extern "C" SVM_SYSV_ABI uint64_t {name}({", ".join(["uint64_t"] * (6 + n_stk))}, {M8});'


def _args(n_stk: int) -> str:
    stk = ", ".join(f"svm::rd<uint64_t>(rsp + {8 * (k + 1)}ULL)" for k in range(n_stk))
    return f"rdi, rsi, rdx, rcx, r8, r9, {stk}, {YMM8}"


def _cast(name: str, n_stk: int) -> str:
    tys = ",".join(["uint64_t"] * (6 + n_stk) + ["__m128"] * 8)
    return f"reinterpret_cast<uint64_t(SVM_SYSV_ABI *)({tys})>(reinterpret_cast<uintptr_t>({name}))"


def test_reconcile_call_arity_widens_short_callers():
    """A caller lifted with the default 4 stack args is widened to the 8 its callee's definition reads."""
    from sysvmatch.build_corpus import reconcile_call_arity

    src = "\n".join([
        _decl("__svm_va_00002000", 4),
        _decl("__svm_va_00003000", 4),
        "uint64_t f(uint64_t rsp) {",
        f"    rax = __svm_va_00002000({_args(4)});",
        f"    return {_cast('__svm_va_00002000', 4)}({_args(4)});",
        f"    rbx = __svm_va_00003000({_args(4)});",
        "}",
    ])
    out, widened, skipped = reconcile_call_arity(src, {0x2000: 8})
    assert (widened, skipped) == (2, 0)
    lines = out.split("\n")
    assert lines[0] == _decl("__svm_va_00002000", 8)
    assert lines[1] == _decl("__svm_va_00003000", 4)  # not in def_nstk: untouched
    assert lines[3] == f"    rax = __svm_va_00002000({_args(8)});"
    assert lines[4] == f"    return {_cast('__svm_va_00002000', 8)}({_args(8)});"
    assert lines[5] == f"    rbx = __svm_va_00003000({_args(4)});"
    # Idempotent: a second pass finds nothing short.
    assert reconcile_call_arity(out, {0x2000: 8}) == (out, 0, 0)


def test_reconcile_call_arity_skips_symbols_it_cannot_fully_rewrite():
    """If any reference is not a standard call site (address taken), the declaration must stay as it is."""
    from sysvmatch.build_corpus import reconcile_call_arity

    src = "\n".join([
        _decl("__svm_va_00002000", 4),
        "uint64_t f(uint64_t rsp) {",
        f"    rax = __svm_va_00002000({_args(4)});",
        "    rcx = reinterpret_cast<uint64_t>(&__svm_va_00002000);",
        "}",
    ])
    out, widened, skipped = reconcile_call_arity(src, {0x2000: 8})
    assert out == src
    assert widened == 0 and skipped == 2


def test_override_shard_supersedes_stale_body():
    """strip_superseded_defs removes the stale body; shard_defined_vas ignores forward declarations."""
    from sysvmatch.build_corpus import shard_defined_vas, strip_superseded_defs

    stale = "\n".join([
        '#include "svm_runtime.hpp"',
        _decl("__svm_va_00002000", 4),
        'extern "C" SVM_SYSV_ABI uint64_t svm_va_00001000(',
        "    uint64_t rdi) {",
        "    return rdi + 1;",
        "}",
        'extern "C" SVM_SYSV_ABI uint64_t svm_va_00001100(',
        "    uint64_t rdi) {",
        "    return rdi + 2;",
        "}",
        "",
    ])
    assert shard_defined_vas(stale) == {0x1000, 0x1100}
    out, dropped = strip_superseded_defs(stale, frozenset({0x1000}))
    assert dropped == 1
    assert "svm_va_00001000" not in out
    assert "return rdi + 2;" in out and "__svm_va_00002000" in out
    assert shard_defined_vas(out) == {0x1100}


def test_override_dir_has_top_priority_only_in_complete_builds(tmp_path, monkeypatch):
    from sysvmatch import build_corpus
    from sysvmatch import target as T

    class _Tgt:
        shard_priority = ["reverify"]

    monkeypatch.setattr(build_corpus, "shards_root", lambda: tmp_path)
    monkeypatch.setattr(T, "get_target", lambda: _Tgt())
    for d in ("initial", "reverify", "complete_unverified", "complete_overrides"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "shard_0000.cpp").write_text("", encoding="utf-8")
    shards, _ = build_corpus.collect_shards(include_complete=True)
    assert [p.parent.name for p in shards] == ["complete_overrides", "reverify", "initial", "complete_unverified"]
    shards, _ = build_corpus.collect_shards(include_complete=False)
    assert [p.parent.name for p in shards] == ["reverify", "initial"]
