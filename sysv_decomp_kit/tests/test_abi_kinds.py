"""One return kind per function (roadmap 3.2): with the ABI index, definitions and call sites agree.

The synthetic library has every lifted return kind (rax, xmm0, xmm0:xmm1, rax:rdx) with direct callers, a tail
caller and callers that read part of the result. After `abi_index`, every lifted definition and call site uses
the index's kind, the fused corpus has an empty risk ledger (``strict_abi``), and the fused host answers like the
library. A call site declared with the wrong kind fills the ledger.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys

import pytest

import hostbuild as hb
from conftest import KIT_ROOT, LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang
from synth import ABI_C

pytestmark = needs_linux_x64_clang

CALLS = [
    ("d", "use_scale", (1.25, 0.0, 0.0)),
    ("d", "tail_scale", (-2.5, 0.0, 0.0)),
    ("d", "use_halve", (3.0, 0.0, 0.0)),
    ("d", "pair_sum", (0.75, 0.0, 0.0)),
    ("i", "wide_hi", (0xFFFFFFFFFFFFFFF1, 0x123456789, 0)),
    ("i", "use_plain", (41, 0, 0)),
]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from sysvmatch import abi_index
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    work = tmp_path_factory.mktemp("abi")
    t = build_synthetic_target(work, ABI_C, ("-nostartfiles",), abi_signatures="abi_signatures.json")
    build_index(t)
    (work / "abi_signatures.json").write_text(json.dumps(abi_index.analyze_binary()), encoding="utf-8")
    conn = sqlite3.connect(t.db_path)
    funcs = {name: va for va, name in conn.execute("SELECT va, name FROM functions")}
    conn.close()
    (work / "all.txt").write_text("".join(f"{v:08x}\n" for v in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(work / "all.txt"),
                          "--out-dir", "shards/complete_unverified", "--workers", "4"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    T.set_target(t)
    return t, funcs, work


def test_the_index_picks_one_kind_per_function(corpus):
    from sysvmatch.abi_check import load_index_kinds

    t, funcs, _w = corpus
    kinds = load_index_kinds(t.abi_signatures)
    got = {n: kinds.get(funcs[n], "i64") for n in ("scale", "halve", "pair_of", "wide_mul", "plain", "use_plain")}
    assert got == {"scale": "xmm", "halve": "xmm", "pair_of": "xmm2", "wide_mul": "i128", "plain": "i64",
                   "use_plain": "i64"}


def test_definitions_and_call_sites_follow_the_index(corpus):
    from sysvmatch import abi_check
    from sysvmatch import target as T
    from sysvmatch.fuse import DEF_RE

    t, funcs, _w = corpus
    T.set_target(t)
    texts = [p.read_text("utf-8") for p in (T.work_dir() / "shards" / "complete_unverified").glob("*.cpp")]
    defs = {int(m.group(2), 16): m.group(1) for txt in texts for m in DEF_RE.finditer(txt)}
    assert defs[funcs["pair_of"]] == "svm::RetXmm2" and defs[funcs["wide_mul"]] == "svm::Ret128"
    assert defs[funcs["tail_scale"]] == "__m128" and defs[funcs["plain"]] == "uint64_t"
    expected = abi_check.expected_return_types(texts)
    assert expected[funcs["pair_of"]] == {"svm::RetXmm2"} and expected[funcs["wide_mul"]] == {"svm::Ret128"}
    assert abi_check.return_kind_risks(defs, expected, abi_check.load_index_kinds(t.abi_signatures)) == {}


def test_fused_host_with_an_empty_risk_ledger(corpus):
    from test_fuse_standalone import HOST_MAIN, _argv, _call_library

    from sysvmatch import fuse, guest_bundle
    from sysvmatch import target as T

    t, funcs, work = corpus
    T.set_target(t)
    out = work / "build_host"
    res = fuse.fuse(complete=True, out_dir=out, jobs=4, strict_abi=True)
    assert res.manifest["abi_risks"]["functions"] == 0
    bundle = out / "svm_guest_data.bin"
    assert guest_bundle.main(["--complete", "--out", str(bundle), "--report", str(out / "g.json")]) == 0
    exe = hb.link(out, [*res.objects, *hb.compile_units(out, {"host_main": HOST_MAIN})], "host", (*res.link_args, "-ldl"))
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split("\n")[1:-1] == _call_library(t, CALLS)


def test_a_disagreeing_call_site_fills_the_ledger(corpus):
    from sysvmatch import fuse
    from sysvmatch import target as T

    t, funcs, work = corpus
    T.set_target(t)
    stale = T.work_dir() / "shards" / "a_stale"
    stale.mkdir(parents=True, exist_ok=True)
    sv = funcs["scale"]
    (stale / "shard_0000.cpp").write_text(  # a caller lifted before the index: reads scale's result from rax
        '#include "svm_runtime.hpp"\n'
        f'extern "C" SVM_SYSV_ABI uint64_t __svm_va_{sv:08x}(uint64_t);\n'
        f'extern "C" SVM_SYSV_ABI uint64_t svm_va_{funcs["use_plain"]:08x}(uint64_t a) {{ return __svm_va_{sv:08x}(a); }}\n',
        encoding="utf-8")
    try:
        with pytest.raises(fuse.AbiRisk, match="1 functions disagree"):
            fuse.fuse(complete=True, out_dir=work / "build_stale", jobs=4, strict_abi=True)
        m = json.loads((work / "build_stale" / "fuse_manifest.json").read_text("utf-8"))
        assert m["abi_risks"]["by_function"] == {f"0x{sv:08x}": ["caller_ret:['__m128', 'uint64_t']!=__m128"]}
    finally:
        (stale / "shard_0000.cpp").unlink()
        stale.rmdir()
