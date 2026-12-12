"""Linked verification (tier ``diff_sysv_linked``): a function's lifted body runs with its callees' lifted bodies.

``verify`` checks one function with every callee mocked. Seams between functions (a caller and callee that disagree
on stack arity, return kind or a clobbered register) pass that check on both sides and fail only when the bodies
run together. Here the candidate object holds the root's lifted body and the lifted bodies of its transitive
callees (by default the ones the ledger has verified); the original runs its own callees. Calls that leave that
closure are mocked on both sides, as before. The same cases, fault repair and mutation gate apply, with mutants of
the root.

Usage: python -m sysvmatch.link_verify --va 0x1234 [--all-callees] [--max-closure 64] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from sysvmatch import target as _T
from sysvmatch.elf_obj import compile_sysv_obj
from sysvmatch.lifter import lift_function
from sysvmatch.verify import Candidate, VerifyOutcome, _elf_va_to_off, verify_single_function


def build_object(units: list[str], extra_flags: tuple[str, ...] = ()) -> bytes | None:
    """Compile each unit and combine them into one relocatable object (`ld -r`); None if any unit fails."""
    objs = []
    for u in units:
        ok, obj, _err = compile_sysv_obj(u, extra_flags=extra_flags)
        if not ok:
            return None
        objs.append(obj)
    if len(objs) == 1:
        return objs[0]
    with tempfile.TemporaryDirectory(prefix="svmlink_") as td:
        paths = []
        for i, o in enumerate(objs):
            p = Path(td) / f"u{i}.o"
            p.write_bytes(o)
            paths.append(str(p))
        out = Path(td) / "linked.o"
        res = subprocess.run(["ld", "-r", "-o", str(out), *paths], capture_output=True, text=True)
        if res.returncode != 0:
            return None
        return out.read_bytes()


def _sizes() -> dict[int, int]:
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    try:
        return dict(conn.execute("SELECT va, size FROM functions"))
    finally:
        conn.close()


def verified_vas() -> set[int]:
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT va FROM verification_ledger WHERE status = 'pass'")}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def lifted_closure(roots: list[int], allowed: Callable[[int], bool], exclude: set[int], limit: int = 64,
                   elf_bytes: bytes | None = None) -> tuple[dict[int, str], set[int]]:
    """Lifted bodies (`svm_va_X`) of the transitive callees reachable from `roots` through allowed functions.

    Returns (va -> C++, calls that leave the closure)."""
    elf = elf_bytes if elf_bytes is not None else _T.get_target().elf_bytes
    sizes = _sizes()
    members: dict[int, str] = {}
    calls: dict[int, set[int]] = {}
    frontier = list(roots)
    while frontier and len(members) < limit:
        c = frontier.pop()
        if c in members or c in exclude or not allowed(c) or c not in sizes:
            continue
        off = _elf_va_to_off(c)
        if off is None:
            continue
        lr = lift_function(c, elf[off : off + sizes[c]], symbol=f"svm_va_{c:08x}", elf_bytes=elf,
                           va_to_off_fn=_elf_va_to_off)
        if not lr.ok:
            continue
        members[c] = lr.cpp_code
        calls[c] = set(lr.extern_calls)
        frontier.extend(lr.extern_calls)
    leaving = set().union(*calls.values()) - set(members) - exclude if calls else set()
    return members, leaving


def link_candidate(va: int, code: bytes, allowed: Callable[[int], bool], limit: int = 64) -> Candidate | None:
    elf = _T.get_target().elf_bytes
    sym = f"cand_{va:08x}"
    root = lift_function(va, code, symbol=sym, elf_bytes=elf, va_to_off_fn=_elf_va_to_off)
    if not root.ok:
        return None
    members, leaving = lifted_closure([c for c in root.extern_calls if c != va], allowed, {va}, limit, elf)
    bodies = list(members.values())

    def build(src: str | None) -> bytes | None:
        return build_object([src if src is not None else root.cpp_code, *bodies])

    return Candidate(sym=sym, source=root.cpp_code, build=build, closure=frozenset(members),
                     extra_calls=frozenset(leaving), lifted=True)


def link_verify(va: int, sb, all_callees: bool = False, limit: int = 64, min_kill: float = 0.85) -> tuple[VerifyOutcome, list[int]]:
    """Verify `va` linked with its callees. Returns the outcome and the closure that ran unmocked."""
    t = _T.get_target()
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    row = conn.execute("SELECT size, size_bucket, subsystem FROM functions WHERE va = ?", (va,)).fetchone()
    conn.close()
    if row is None:
        raise KeyError(f"0x{va:08x} is not indexed")
    size, bucket, subsystem = row
    code = t.read(va, size) or b""
    ok = verified_vas()
    cand = link_candidate(va, code, (lambda _c: True) if all_callees else (lambda c: c in ok), limit)
    if cand is None:
        return VerifyOutcome(va=va, size=size, size_bucket=bucket, subsystem=subsystem, lifted=False, compiled=False,
                             verified=False, tier="unverified", kill_rate=0.0, cases_run=0, reason="lift_fail"), []
    out = verify_single_function(va, code, bucket, subsystem, t.elf_bytes, sb, min_kill=min_kill, candidate=cand,
                                 tier="diff_sysv_linked")
    return out, sorted(cand.closure)


def main(argv: list[str] | None = None) -> int:
    from sysvmatch.sandbox_client import SysvSandboxClient

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--va", required=True, action="append", help="function VA (repeatable)")
    ap.add_argument("--all-callees", action="store_true", help="link unverified callees too")
    ap.add_argument("--max-closure", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    results = []
    with SysvSandboxClient() as sb:
        for s in args.va:
            va = int(s, 16)
            out, closure = link_verify(va, sb, args.all_callees, args.max_closure)
            results.append({"va": f"0x{va:08x}", "verified": out.verified, "tier": out.tier, "reason": out.reason,
                            "kill_rate": out.kill_rate, "cases_run": out.cases_run,
                            "closure": [f"0x{c:08x}" for c in closure]})
            print(f"[link-verify] 0x{va:08x}: {'pass' if out.verified else 'FAIL'} ({out.reason}), "
                  f"{len(closure)} callees linked, kill {out.kill_rate:.2f}", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"results": results}, indent=1) + "\n", encoding="utf-8")
    return 0 if all(r["verified"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
