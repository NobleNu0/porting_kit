"""A class rewritten as natural C++ (roadmap phase 1 exit criteria).

The synthetic library has a small "class": an initializer, two methods and a helper only one method calls. The
rewrite replaces the three entry points with natural C++ behind SVM_REWRITE adapters and absorbs the helper.
Parity against the original passes with the mutation gate holding; a seeded bug fails parity; both build modes
link the rewritten bodies; an outside reference to the absorbed helper fails the build and names its VA; and
linked verification runs a lifted caller with its lifted callee.
"""
from __future__ import annotations

import dataclasses
import json
import sqlite3

import pytest

from conftest import LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang
from synth import BAG_REWRITE, CLASS_C

pytestmark = needs_linux_x64_clang


@pytest.fixture(scope="module")
def bag(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    work = tmp_path_factory.mktemp("bag")
    t = build_synthetic_target(work, CLASS_C, ("-nostartfiles",))
    T.set_target(t)
    build_index(t)
    conn = sqlite3.connect(t.db_path)
    funcs = {name: va for va, name in conn.execute("SELECT va, name FROM functions")}
    conn.close()
    ov = T.work_dir() / "shards" / "overrides"
    ov.mkdir(parents=True, exist_ok=True)
    src = (BAG_REWRITE.replace("{init}", f"{funcs['bag_init']:08x}").replace("{push}", f"{funcs['bag_push']:08x}")
           .replace("{mean}", f"{funcs['bag_mean']:08x}"))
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
    return t, funcs, src


@pytest.fixture(scope="module")
def sandbox(bag):
    from sysvmatch.sandbox_client import SysvSandboxClient

    with SysvSandboxClient() as sb:
        yield sb


def test_group_parity_passes_and_is_committed(bag, sandbox):
    from sysvmatch import parity
    from sysvmatch import target as T

    t, funcs, _src = bag
    T.set_target(t)
    items = parity.run("bag", [], sandbox, commit=True)
    by_name = {i["func_name"]: i for i in items}
    assert set(by_name) == {"bag_init", "bag_push", "bag_mean"}
    for name, it in by_name.items():
        assert it["status"] == "pass", (name, it["reason"])
        assert it["kill_rate"] >= 0.85, (name, it["kill_rate"])
    conn = sqlite3.connect(t.db_path)
    rows = conn.execute("SELECT va, body_kind, evidence, reference, rewrite_group FROM verification_ledger").fetchall()
    conn.close()
    assert sorted(rows) == sorted((funcs[n], "rewritten", "parity", "original", "bag")
                                  for n in ("bag_init", "bag_push", "bag_mean"))


def test_seeded_bug_fails_parity(bag, sandbox, tmp_path):
    from sysvmatch import overrides as ov
    from sysvmatch import parity
    from sysvmatch import target as T

    t, funcs, src = bag
    T.set_target(t)
    root = T.work_dir() / "shards"
    groups = ov.load_groups(root, ov.load_manifest(root))
    buggy = tmp_path / "bag_bug.cpp"
    buggy.write_text(src.replace("v > 1000 ? 1000", "v > 999 ? 999"), encoding="utf-8")
    body = ov.OverrideBody(funcs["bag_push"], "rewrite", buggy, "bag", "int32_t(Bag*, int64_t)")
    group = dataclasses.replace(groups["bag"], files=(buggy,))
    out = parity.check_parity(funcs["bag_push"], body, group, sandbox)
    assert not out.verified and out.reason.startswith("diff_fail"), out.reason


def test_both_build_modes_link_the_rewrite(bag, sandbox):
    """Hybrid admits the group because the ledger proves it; --complete admits it anyway."""
    import os
    import subprocess
    import sys

    from conftest import KIT_ROOT
    from sysvmatch import fuse
    from sysvmatch import target as T

    t, funcs, _src = bag
    T.set_target(t)
    if not (T.work_dir() / "ledger_committed").exists():
        test_group_parity_passes_and_is_committed(bag, sandbox)
        (T.work_dir() / "ledger_committed").write_text("1")
    va_file = T.work_dir() / "all.txt"
    va_file.write_text("".join(f"{v:08x}\n" for v in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(va_file),
                          "--out-dir", "shards/complete_unverified", "--workers", "2"], env=env,
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    rewrite = T.work_dir() / "shards" / "overrides" / "bag.cpp"
    for complete in (False, True):
        r = fuse.fuse(complete=complete, out_dir=T.work_dir() / f"build_{int(complete)}", jobs=4)
        for name in ("bag_init", "bag_push", "bag_mean"):
            assert r.defined[funcs[name]].file == rewrite, (complete, name)
        assert funcs["bag_clamp"] not in r.defined
        assert r.manifest["overrides"]["groups"]["bag"]["absorbed"] == [f"0x{funcs['bag_clamp']:08x}"]
        assert r.manifest["overrides"]["unproven_admitted"] == []
        if complete:
            assert funcs["unrelated"] in r.defined


def test_outside_reference_to_an_absorbed_helper_fails_the_build(bag):
    from sysvmatch import fuse
    from sysvmatch import target as T
    from sysvmatch.overrides import GroupNotClosed

    t, funcs, _src = bag
    T.set_target(t)
    stale = T.work_dir() / "shards" / "a_stale"
    stale.mkdir(parents=True, exist_ok=True)
    clamp = funcs["bag_clamp"]
    p = stale / "shard_0000.cpp"
    p.write_text(
        '#include "svm_runtime.hpp"\n'
        f'extern "C" SVM_SYSV_ABI uint64_t __svm_va_{clamp:08x}(uint64_t);\n'
        f'extern "C" SVM_SYSV_ABI uint64_t svm_va_{funcs["unrelated"]:08x}(uint64_t a) {{ return __svm_va_{clamp:08x}(a); }}\n',
        encoding="utf-8")
    try:
        with pytest.raises(GroupNotClosed) as ei:
            fuse.fuse(complete=True, out_dir=T.work_dir() / "build_stale", jobs=2)
        assert f"0x{clamp:08x}" in str(ei.value) and f"0x{funcs['unrelated']:08x}" in str(ei.value)
    finally:
        p.unlink()
        stale.rmdir()


def test_linked_verification_runs_the_callee_unmocked(bag, sandbox):
    from sysvmatch import target as T
    from sysvmatch.link_verify import link_verify

    t, funcs, _src = bag
    T.set_target(t)
    out, closure = link_verify(funcs["bag_push"], sandbox, all_callees=True)
    assert closure == [funcs["bag_clamp"]]
    assert out.verified and out.tier == "diff_sysv_linked", out.reason
