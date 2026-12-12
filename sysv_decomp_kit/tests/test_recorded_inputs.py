"""Recorded inputs (roadmap 1.7).

A recording host built by `fuse --record` logs the inputs of chosen functions while a driver in the library builds
a Bag on its own stack and fills it. The records replay in the sandbox with the original code's answers, reach
parity beside the synthesized cases, and expose a rewrite that is wrong only on object state the synthesized cases
do not build.
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct
import subprocess
import sys

import pytest

import hostbuild as hb
from conftest import KIT_ROOT, LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang
from synth import BAG_REWRITE, REC_C

pytestmark = needs_linux_x64_clang

CALLS = [
    ("i", "run_bag", (5, 3, 37)),   # items -7 -4 -1 2 5: mean -1, count 5
    ("i", "run_bag", (3, -2, 2)),   # the third push is refused: mean -8, count 2
]
BUGGY_MEAN = "int64_t bag_mean(const Bag* b) { if (b->cap == 37 && b->count == 5) return 0; " \
             "return b->count != 0 ? b->total / b->count : 0; }"


def _read(rec: dict, addr: int, n: int) -> bytes:
    """`n` recorded bytes at `addr`, from whichever snapshot holds them."""
    for m in rec["mem"]:
        a, b = int(m["addr"], 16), bytes.fromhex(m["hex"])
        if a <= addr and addr + n <= a + len(b):
            return b[addr - a : addr - a + n]
    raise AssertionError(f"0x{addr:x}+{n} was not recorded")


def _s64(hexstr: str) -> int:
    v = int(hexstr, 16)
    return v - (1 << 64) if v >> 63 else v


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from test_fuse_standalone import HOST_MAIN, _argv, _call_library

    from sysvmatch import abi_index, fuse, guest_bundle
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    work = tmp_path_factory.mktemp("rec")
    t = build_synthetic_target(work, REC_C, ("-nostartfiles",), abi_signatures="abi_signatures.json")
    T.set_target(t)
    build_index(t)
    con = sqlite3.connect(t.db_path)
    funcs = {name: va for va, name in con.execute("SELECT va, name FROM functions")}
    con.close()
    (work / "abi_signatures.json").write_text(json.dumps(abi_index.analyze_binary()), encoding="utf-8")
    (work / "all.txt").write_text("".join(f"{v:08x}\n" for v in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(work / "all.txt"),
                          "--out-dir", "shards/complete_unverified", "--workers", "4"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr

    wd = T.work_dir()  # traces belong to the target's work tree, where verification looks for them
    out = work / "build_rec"
    traces = wd / "traces" / "bag"
    fres = fuse.fuse(complete=True, out_dir=out, jobs=4, record=[funcs["bag_push"], funcs["bag_mean"]], trace_dir=traces)
    bundle = out / "svm_guest_data.bin"
    assert guest_bundle.main(["--complete", "--out", str(bundle), "--report", str(out / "g.json")]) == 0
    exe = hb.link(out, [*fres.objects, *hb.compile_units(out, {"host_main": HOST_MAIN})], "host", (*fres.link_args, "-ldl"))
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, CALLS)], capture_output=True, text=True, timeout=60,
                         env=dict(os.environ, SVM_TRACE_DIR=str(traces)))
    assert run.returncode == 0, run.stdout + run.stderr
    return t, funcs, wd, fres, run.stdout.split("\n")[1:-1], _call_library(t, CALLS)


@pytest.fixture(scope="module")
def sandbox(corpus):
    from sysvmatch.sandbox_client import SysvSandboxClient

    with SysvSandboxClient() as sb:
        yield sb


def test_recording_host_writes_trace_records(corpus):
    from sysvmatch import traces as tr

    t, funcs, work, fres, got, ref = corpus
    assert got == ref == [str(v & 0xFFFFFFFFFFFFFFFF) for v in (-995, -7998)]  # recording changes no answer
    rec = fres.manifest["record"]
    assert rec["functions"] == sorted(f"0x{funcs[n]:08x}" for n in ("bag_push", "bag_mean"))
    assert f"0x{funcs['bag_clamp']:08x}" in rec["noted"]

    means = tr.load_records(funcs["bag_mean"], [work / "traces" / "bag"])
    assert [_s64(r["ret"]["rax"]) for r in means] == [-1, -8]
    first = means[0]
    count, cap, total, items = struct.unpack("<iiqQ", _read(first, int(first["regs"]["rdi"], 16), 24))
    assert (count, cap, total) == (5, 37, -5)
    assert struct.unpack("<5q", _read(first, items, 40)) == (-7, -4, -1, 2, 5)  # reached through b->items

    pushes = tr.load_records(funcs["bag_push"], [work / "traces" / "bag"])
    assert len(pushes) == 8
    assert [int(c, 16) for c in pushes[0]["calls"]] == [funcs["bag_clamp"]]
    assert pushes[-1]["calls"] == [] and int(pushes[-1]["ret"]["rax"], 16) & 0xFFFFFFFF == 0  # refused: bag full


def test_records_replay_in_the_sandbox(corpus, sandbox):
    from sysvmatch import traces as tr
    from sysvmatch.elf_obj import K_IMAGE_BASE

    t, funcs, work, _f, _g, _r = corpus
    heap_base = int(sandbox.init_info["heap_base"], 16)
    recs = tr.load_records(funcs["bag_mean"], [work / "traces" / "bag"])
    for rec in recs:
        case = tr.case_from_record(rec, heap_base, K_IMAGE_BASE, tr.image_span())
        assert case is not None
        res = sandbox.call_single(K_IMAGE_BASE + funcs["bag_mean"], regs=case["regs"], xmms=case["xmms"],
                                  stack_args=case["stack_args"], mem_writes=case["mem_writes"])
        assert res["status"] == "ok", res
        assert int(res["rax"], 16) == int(rec["ret"]["rax"], 16)


def _install_rewrite(work, funcs, mean_body: str | None = None) -> None:
    ov = work / "shards" / "overrides"
    ov.mkdir(parents=True, exist_ok=True)
    src = (BAG_REWRITE.replace("{init}", f"{funcs['bag_init']:08x}").replace("{push}", f"{funcs['bag_push']:08x}")
           .replace("{mean}", f"{funcs['bag_mean']:08x}"))
    if mean_body:
        good = "int64_t bag_mean(const Bag* b) { return b->count != 0 ? b->total / b->count : 0; }"
        assert good in src
        src = src.replace(good, mean_body)
    (ov / "bag.cpp").write_text(src, encoding="utf-8")
    manifest = {
        "version": 1,
        "bodies": [
            {"va": f"0x{funcs['bag_init']:08x}", "kind": "rewrite", "group": "bag", "file": "bag.cpp",
             "proto": "void(Bag*, int64_t*, int32_t)"},
            {"va": f"0x{funcs['bag_push']:08x}", "kind": "rewrite", "group": "bag", "file": "bag.cpp",
             "proto": "int32_t(Bag*, int64_t)"},
            {"va": f"0x{funcs['bag_mean']:08x}", "kind": "rewrite", "group": "bag", "file": "bag.cpp",
             "proto": "int64_t(const Bag*)"},
        ],
        "groups": {"bag": {"absorbed": [f"0x{funcs['bag_clamp']:08x}"]}},
    }
    (ov / "overrides.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def test_recorded_inputs_reach_parity(corpus, sandbox):
    from sysvmatch import parity
    from sysvmatch import target as T

    t, funcs, work, _f, _g, _r = corpus
    T.set_target(t)
    _install_rewrite(work, funcs)
    items = {i["func_name"]: i for i in parity.run("bag", [], sandbox)}
    for name in ("bag_push", "bag_mean"):
        assert items[name]["status"] == "pass", (name, items[name]["reason"])
        assert items[name]["recorded_cases"] >= 2, (name, items[name])


def test_recorded_inputs_expose_a_bug_synthesized_cases_miss(corpus, sandbox):
    from sysvmatch import overrides as ov
    from sysvmatch import parity
    from sysvmatch import target as T

    t, funcs, work, _f, _g, _r = corpus
    T.set_target(t)
    _install_rewrite(work, funcs, BUGGY_MEAN)
    root = T.work_dir() / "shards"
    bodies = ov.load_manifest(root)
    groups = ov.load_groups(root, bodies)
    mean = next(b for b in bodies if b.va == funcs["bag_mean"])
    blind = parity.check_parity(mean.va, mean, groups["bag"], sandbox, recorded=False)
    assert not blind.reason.startswith("diff_fail"), blind.reason  # no synthesized case builds that Bag
    seen = parity.check_parity(mean.va, mean, groups["bag"], sandbox)
    assert not seen.verified and seen.reason.startswith("diff_fail") and seen.reason.endswith("(recorded input)"), seen.reason
