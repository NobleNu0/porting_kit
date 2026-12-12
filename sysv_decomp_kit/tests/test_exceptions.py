"""Guest C++ exceptions and setjmp/longjmp in a standalone host (roadmap 3.4).

A stripped-down C++ library throws across two frames (a cleanup pad runs on the way), catches by derived class,
by base class and by value, and rethrows. Every function is lifted, fused for a native host and run; the host's
answers and the cleanup counter match the original library's.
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
from synth import EH_CXX

pytestmark = needs_linux_x64_clang

CALLS = [
    ("i", "eh_run", (4, 0, 0)),               # no exception: 13
    ("i", "eh_run", (-2, 0, 0)),              # BadInput through the cleanup pad, caught as BadInput
    ("i", "eh_run", (99, 0, 0)),              # Error, caught as Error
    ("i", "eh_run", (0, 0, 0)),               # int
    ("i", "eh_rethrow", (-3, 0, 0)),          # caught, rethrown, caught again
    ("i", "eh_cleanups", (0, 0, 0)),          # guards built and destroyed, exceptions destroyed once each
    ("i", "sj_run", (5, 0, 0)),               # longjmp back into the lifted caller
]


def _setjmp_stub(t, funcs) -> int:
    from capstone import CS_ARCH_X86, CS_MODE_64, Cs

    from sysvmatch.recover_symbols import Image

    img = Image(t)
    lo = funcs["sj_run"]
    con = sqlite3.connect(t.db_path)
    size = con.execute("SELECT size FROM functions WHERE va = ?", (lo,)).fetchone()[0]
    con.close()
    for ins in Cs(CS_ARCH_X86, CS_MODE_64).disasm(t.read(lo, size), lo):
        if ins.mnemonic == "call" and ins.op_str.startswith("0x"):
            tgt = int(ins.op_str, 16)
            if img.plt_import(tgt) in ("_setjmp", "setjmp"):
                return tgt
    raise AssertionError("no setjmp call in sj_run")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from sysvmatch import abi_index
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    work = tmp_path_factory.mktemp("eh")
    t = build_synthetic_target(work, EH_CXX, ("-nostartfiles",), cxx=True, abi_signatures="abi_signatures.json")
    build_index(t)
    con = sqlite3.connect(t.db_path)
    funcs = {name: va for va, name in con.execute("SELECT va, name FROM functions")}
    con.close()
    cfg = json.loads((work / "target.json").read_text("utf-8"))
    cfg["returns_twice_vas"] = [f"0x{_setjmp_stub(t, funcs):x}"]
    (work / "target.json").write_text(json.dumps(cfg), encoding="utf-8")
    t = T.load_target(work / "target.json")
    T.set_target(t)
    (work / "abi_signatures.json").write_text(json.dumps(abi_index.analyze_binary()), encoding="utf-8")
    (work / "all.txt").write_text("".join(f"{v:08x}\n" for v in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(work / "all.txt"),
                          "--out-dir", "shards/complete_unverified", "--workers", "4"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    from test_fuse_standalone import _call_library

    ref = _call_library(t, CALLS)  # once: the library keeps its cleanup counter for the life of the process
    return t, funcs, work, ref


def test_landing_pads_are_found(corpus):
    from sysvmatch.eh_tables import function_eh

    t, funcs, _w, _ref = corpus
    run = function_eh(funcs["eh_run"])
    assert run is not None and run.landing_pads
    kinds = {a.kind for site in run.call_sites for a in site.actions}
    assert 2 in kinds or 1 in kinds  # a typed catch clause resolves to a typeinfo
    mid = function_eh(funcs["_Z6middlei"])
    assert mid is not None and any(a.filter == 0 for s in mid.call_sites for a in s.actions)  # the cleanup pad
    assert function_eh(funcs["eh_cleanups"]) is None  # (parse has one: it frees the exception if its constructor throws)


def test_lifted_calls_enter_the_landing_pads(corpus):
    from sysvmatch import target as T

    t, funcs, _w, _ref = corpus
    T.set_target(t)
    text = "".join(p.read_text("utf-8") for p in (T.work_dir() / "shards" / "complete_unverified").glob("*.cpp"))
    for name in ("eh_run", "eh_rethrow", "_Z6middlei"):
        body = text[text.index(f"svm_va_{funcs[name]:08x}(\n"):]
        body = body[: body.index("\n}\n")]
        assert "SVM_EH_TRY {" in body and "SVM_EH_LAND(_eh)) goto L_" in body, name


def test_exceptions_and_longjmp_in_the_host(corpus):
    from test_fuse_standalone import HOST_MAIN, _argv

    from sysvmatch import fuse, guest_bundle
    from sysvmatch import target as T

    t, funcs, work, ref = corpus
    T.set_target(t)
    out = work / "build_host"
    res = fuse.fuse(complete=True, out_dir=out, jobs=4, strict_abi=True)
    bundle = out / "svm_guest_data.bin"
    assert guest_bundle.main(["--complete", "--out", str(bundle), "--report", str(out / "g.json")]) == 0
    exe = hb.link(out, [*res.objects, *hb.compile_units(out, {"host_main": HOST_MAIN})], "host", (*res.link_args, "-ldl"))
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    got = run.stdout.split("\n")[1:-1]
    assert got == ref
    assert got[:5] == ["13", "1021", "2005", "3007", "4031"]


def test_deobfuscated_build_keeps_landing_pads_raw(corpus):
    from test_fuse_standalone import HOST_MAIN, _argv

    from sysvmatch import fuse, guest_bundle
    from sysvmatch import target as T

    t, funcs, work, ref = corpus
    T.set_target(t)
    out = work / "build_host_deobf"
    res = fuse.fuse(complete=True, out_dir=out, jobs=4, deobfuscate="obj")
    d = res.manifest["deobfuscation"]
    assert d["fail"] == 0 and d["unproven"] == 0, [f for f in d["functions"] if f["status"] != "pass"]
    shipped = "".join(p.read_text("utf-8") for p in (out / "src").rglob("*.cpp"))
    assert shipped.count("SVM_EH_TRY {") >= 3
    bundle = out / "svm_guest_data.bin"
    assert guest_bundle.main(["--complete", "--out", str(bundle), "--report", str(out / "g.json")]) == 0
    exe = hb.link(out, [*res.objects, *hb.compile_units(out, {"host_main": HOST_MAIN})], "host", (*res.link_args, "-ldl"))
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split("\n")[1:-1] == ref
