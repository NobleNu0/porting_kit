"""Shared fixtures: a synthetic SysV ELF built from tests/synth.py, its target.json and its index."""
from __future__ import annotations

import json
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

KIT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (KIT_ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synth import SYNTH_C  # noqa: E402

LINUX_X64_CLANG = (
    platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64") and shutil.which("clang") is not None
)
needs_linux_x64_clang = pytest.mark.skipif(not LINUX_X64_CLANG, reason="needs Linux x86-64 with clang")


def build_synthetic_target(work: Path, source: str = SYNTH_C, extra_flags: tuple[str, ...] = (), cxx: bool = False,
                           **cfg_extra):
    src = work / ("synth.cpp" if cxx else "synth.c")
    src.write_text(source, encoding="utf-8")
    elf = work / "synth.so"
    subprocess.run(
        ["clang++" if cxx else "clang", "-O2", "-fPIC", "-shared", "-fno-stack-protector", "-march=btver2", "-fno-semantic-interposition",
         "-Wl,--eh-frame-hdr", "-Wl,-Bsymbolic", *extra_flags, str(src), "-o", str(elf)],
        check=True,
    )
    cfg = {
        "elf_path": elf.name,
        "db_path": "index.sqlite",
        "work_dir": "work",
        "image_base": "0x100000000",
        **cfg_extra,
    }
    (work / "target.json").write_text(json.dumps(cfg), encoding="utf-8")

    from sysvmatch import target as T

    t = T.load_target(work / "target.json")
    T.set_target(t)
    return t


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    if not LINUX_X64_CLANG:
        pytest.skip("needs Linux x86-64 with clang")
    return build_synthetic_target(tmp_path_factory.mktemp("sysvmatch_e2e"))


@pytest.fixture(scope="module")
def index(target):
    from sysvmatch import target as T
    from sysvmatch.indexer import build_index

    T.set_target(target)
    build_index(target)
    conn = sqlite3.connect(target.db_path)
    rows = {r[0]: r for r in conn.execute("SELECT va, size, name, source, size_bucket, subsystem, dag_depth FROM functions")}
    edges = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    conn.close()
    return rows, edges


def by_name(rows, name):
    for va, r in rows.items():
        if r[2] == name:
            return va, r
    raise AssertionError(f"{name} not indexed")


def lift(target, index, name):
    from sysvmatch.lifter import lift_function
    from sysvmatch.verify import _elf_va_to_off

    rows, _ = index
    va, r = by_name(rows, name)
    lr = lift_function(va, target.read(va, r[1]), symbol=f"svm_va_{va:08x}", elf_bytes=target.elf_bytes,
                       va_to_off_fn=_elf_va_to_off)
    assert lr.ok, (name, lr.failure_reason)
    return lr
