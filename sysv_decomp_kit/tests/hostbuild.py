"""Build small native host programs from lifted functions (shared by the fault, coverage and fusion tests)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from sysvmatch.target import RUNTIME_INCLUDE_DIR

HOST_CFLAGS = ("-std=c++20", "-O2", "-march=x86-64-v3", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti",
               "-fno-stack-protector", "-Wall", "-Wextra", "-Werror", "-Wno-unused-command-line-argument")
_DEF_RE = re.compile(r'extern "C" SVM_SYSV_ABI ([A-Za-z0-9_:]+) (svm_va_[0-9a-f]{8})\((.*?)\)\s*\{', re.S)


def signature(cpp: str, sym: str) -> tuple[str, list[str]]:
    """(return type, parameter types) of the lifted definition of `sym`."""
    for m in _DEF_RE.finditer(cpp):
        if m.group(2) == sym:
            params = [p.strip() for p in m.group(3).replace("\n", " ").split(",") if p.strip()]
            return m.group(1), [p.rsplit(" ", 1)[0] for p in params]
    raise AssertionError(f"{sym} not defined")


def declaration(cpp: str, sym: str) -> str:
    rt, types = signature(cpp, sym)
    return f'extern "C" {rt} {sym}({", ".join(types)});'


def call(cpp: str, sym: str, int_args: list[str]) -> str:
    """Call expression: integer arguments in order, the rest zero."""
    _rt, types = signature(cpp, sym)
    args, ints = [], list(int_args)
    for t in types:
        if t == "uint64_t":
            args.append(f"static_cast<uint64_t>({ints.pop(0)})" if ints else "0ULL")
        else:
            args.append("_mm_setzero_ps()")
    return f"{sym}({', '.join(args)})"


def compile_units(tmp: Path, units: dict[str, str], flags: tuple[str, ...] = ()) -> list[Path]:
    objs = []
    for name, code in units.items():
        src = tmp / f"{name}.cpp"
        src.write_text(code, encoding="utf-8")
        obj = tmp / f"{name}.o"
        subprocess.run(["clang++", *HOST_CFLAGS, *flags, f"-I{RUNTIME_INCLUDE_DIR}", "-c", str(src), "-o", str(obj)],
                       check=True)
        objs.append(obj)
    return objs


def link(tmp: Path, objs: list[Path], out: str = "host", link_flags: tuple[str, ...] = ()) -> Path:
    exe = tmp / out
    subprocess.run(["clang++", *[str(o) for o in objs], *link_flags, "-o", str(exe)], check=True)
    return exe
