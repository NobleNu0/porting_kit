"""Symbol and type recovery from Itanium RTTI (roadmap 2.6) on a stripped C++ library."""
from __future__ import annotations

import json

import pytest

from conftest import LINUX_X64_CLANG, build_synthetic_target, needs_linux_x64_clang
from synth import RTTI_CXX

pytestmark = needs_linux_x64_clang


@pytest.fixture(scope="module")
def recovered(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    from sysvmatch import recover_symbols
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    work = tmp_path_factory.mktemp("rtti")
    t = build_synthetic_target(work, RTTI_CXX, ("-fvisibility=hidden", "-s"), cxx=True,
                               recovered_symbols="recovered_symbols.json")
    build_index(t)
    assert recover_symbols.main([]) == 0
    T.set_target(t)
    return json.loads((work / "recovered_symbols.json").read_text("utf-8"))


def by_symbol(doc):
    return {r["symbol"]: dict(r, va=va) for va, r in doc["functions"].items()}


def test_classes_and_bases(recovered):
    cls = recovered["classes"]
    assert {"zoo::Animal", "zoo::Dog", "zoo::Cat"} <= set(cls)
    assert cls["zoo::Animal"]["kind"] == "class" and cls["zoo::Animal"]["bases"] == []
    for d in ("zoo::Dog", "zoo::Cat"):
        assert cls[d]["kind"] == "si" and [b["name"] for b in cls[d]["bases"]] == ["zoo::Animal"]
        assert len(cls[d]["vtables"]) == 1 and len(cls[d]["vtables"][0]["slots"]) == 4


def test_methods_belong_to_the_class_that_defines_them(recovered):
    syms = by_symbol(recovered)
    # mass() is inherited: the same function in all three vtables, named once for its owner
    assert syms["zoo::Animal::vfunc_3"]["role"] == "vtable_slot"
    mass = syms["zoo::Animal::vfunc_3"]["va"]
    for c in ("zoo::Dog", "zoo::Cat"):
        assert recovered["classes"][c]["vtables"][0]["slots"][3] == mass
    assert syms["zoo::Animal::vfunc_2"]["class_name"] == "zoo::Animal"
    assert syms["zoo::Dog::vfunc_2"]["class_name"] == "zoo::Dog"
    # Cat::speak references its own pretty-function string
    assert syms["zoo::Cat::speak"]["source"] == "rtti+string" and syms["zoo::Cat::speak"]["slot"] == 2


def test_destructors_and_constructors(recovered):
    syms = by_symbol(recovered)
    for c, short in (("zoo::Animal", "Animal"), ("zoo::Dog", "Dog")):
        assert syms[f"{c}::~{short}"]["role"] == "dtor" and syms[f"{c}::~{short}"]["slot"] == 0
        assert syms[f"{c}::~{short} [deleting]"]["slot"] == 1
    assert syms["zoo::Cat::~Cat [deleting]"]["slot"] == 1  # its complete destructor may be Animal's (an alias)
    for c, short in (("zoo::Animal", "Animal"), ("zoo::Dog", "Dog"), ("zoo::Cat", "Cat")):
        assert syms[f"{c}::{short}"]["role"] == "ctor", c


def test_field_layouts(recovered):
    lay = {c: {f["offset"]: f["kind"] for f in fl} for c, fl in recovered["struct_layouts"].items()}
    assert lay["zoo::Animal"][0] == "vptr" and lay["zoo::Animal"][8] == "i32" and lay["zoo::Animal"][12] == "f32"
    assert lay["zoo::Dog"][16] == "i64"
    assert lay["zoo::Cat"][16] == "i16"


def test_deobfuscation_uses_the_names(recovered):
    from sysvmatch.deobfuscate import _load_recovered_syms

    fmap, layouts = _load_recovered_syms()
    va = int(by_symbol(recovered)["zoo::Dog::vfunc_2"]["va"], 16)
    assert fmap[va]["class_name"] == "zoo::Dog" and "zoo::Dog" in layouts


def test_fields_and_slots_are_named_in_a_proven_build(recovered, tmp_path):
    """fuse --deobfuscate diff on the stripped library: constructors and methods use the recovered layouts
    (`self->vptr`, `self->f_<off>`), and the host still matches the library."""
    import os
    import subprocess
    import sys

    import hostbuild as hb
    from conftest import KIT_ROOT
    from test_fuse_standalone import HOST_MAIN, _argv, _call_library

    from sysvmatch import fuse, guest_bundle
    from sysvmatch import target as T

    t = T.get_target()
    import sqlite3

    con = sqlite3.connect(t.db_path)
    funcs = {name: va for va, name in con.execute("SELECT va, name FROM functions")}
    con.close()
    work = t.elf_path.parent
    (work / "all.txt").write_text("".join(f"{v:08x}\n" for v in funcs.values()), encoding="utf-8")
    env = dict(os.environ, SYSVMATCH_TARGET=str(t.source), PYTHONPATH=str(KIT_ROOT))
    res = subprocess.run([sys.executable, "-m", "sysvmatch.lift_complete", "--va-file", str(work / "all.txt"),
                          "--out-dir", "shards/complete_unverified", "--workers", "4"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    calls = [("w", "zoo_run", (k, 0, 0)) for k in (0, 3, 7)]
    ref = _call_library(t, calls)
    out = tmp_path / "host"
    fr = fuse.fuse(complete=True, out_dir=out, jobs=4, deobfuscate="diff")
    d = fr.manifest["deobfuscation"]
    assert d["fail"] == 0, [f for f in d["functions"] if f["status"] == "fail"]
    shipped = "".join(p.read_text("utf-8") for p in (out / "src").rglob("*.cpp"))
    assert "struct __attribute__((packed, may_alias)) zoo__Dog_fields {" in shipped and "self->f_" in shipped
    # what ships passed the gate; field naming was never quarantined
    assert "field_names" not in d["quarantined"], d["functions"]
    bundle = out / "svm_guest_data.bin"
    assert guest_bundle.main(["--complete", "--out", str(bundle), "--report", str(out / "g.json")]) == 0
    exe = hb.link(out, [*fr.objects, *hb.compile_units(out, {"host_main": HOST_MAIN})], "host", (*fr.link_args, "-ldl"))
    run = subprocess.run([str(exe), str(bundle), *_argv(funcs, calls)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split("\n")[1:-1] == ref
