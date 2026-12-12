"""Parity of rewritten bodies with the original (evidence ``parity``).

A rewrite (docs/FORMATS.md, "Override manifest") replaces one function or a whole group with hand-written C++
behind SVM_REWRITE adapters. For each boundary function this runs the differential check against the original
bytes in the sandbox, with the rewrite's object as the candidate:

* the other members of the group (boundary and absorbed) run unmocked: the original runs their original code, the
  rewrite supplies its own;
* calls that leave the group are mocked on both sides, so their sequence and arguments are compared;
* return values and memory written outside the stack frame are compared, as for lifted bodies;
* the mutation gate runs on source mutants of the rewrite (sysvmatch.mutate); mutants that do not compile are
  dropped, and a suite that cannot tell a broken rewrite from a good one fails the gate.

With ``--commit`` the passing boundary functions go into the ledger as ``body_kind=rewritten``,
``evidence=parity``, ``reference=original`` and the group name, with the SHA-256 of the override file, which is
what a hybrid build checks before it admits the group.

Usage: python -m sysvmatch.parity --group NAME [--commit] [--out report.json]
       python -m sysvmatch.parity --va 0x1234 [--commit]          (a rewrite outside any group)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from sysvmatch import overrides as _ov
from sysvmatch import target as _T
from sysvmatch.link_verify import build_object, lifted_closure
from sysvmatch.mutate import adapter_function, function_scope, source_mutants
from sysvmatch.verify import Candidate, VerifyOutcome, verify_single_function


_RET_KINDS = {
    "void": "void", "bool": "bool", "char": "i8", "int8_t": "i8", "uint8_t": "u8", "int16_t": "i16",
    "uint16_t": "u16", "short": "i16", "int": "i32", "unsigned": "u32", "int32_t": "i32", "uint32_t": "u32",
    "int64_t": "i64", "uint64_t": "u64", "size_t": "u64", "intptr_t": "i64", "uintptr_t": "u64", "long": "i64",
    "float": "f32", "double": "f64", "__m128": "xmm", "svm::RetXmm2": "xmm2", "svm::Ret128": "i128",
}


def compare_kind(proto: str) -> str | None:
    """Sandbox return comparison for a natural prototype such as "int32_t(Bag*, int64_t)" (None: unknown)."""
    if "(" not in proto:
        return None
    ret = proto.split("(", 1)[0].replace("const", "").strip()
    if ret.endswith("*") or ret.endswith("&"):
        return "ptr"
    return _RET_KINDS.get(ret)


_INT_ARG_TYPES = {"char", "short", "int", "long", "unsigned", "bool", "size_t", "intptr_t", "uintptr_t"}
_GPRS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")


def integer_arg_registers(proto: str) -> list[str]:
    """Registers of the by-value integer arguments of a natural prototype (pointers and floats excluded)."""
    if "(" not in proto:
        return []
    inner = proto.split("(", 1)[1].rsplit(")", 1)[0]
    regs, g = [], 0
    for a in [x.strip() for x in inner.split(",") if x.strip() and x.strip() != "void"]:
        t = a.replace("const", "").strip()
        if t in ("float", "double", "__m128"):
            continue
        if g < len(_GPRS) and not t.endswith(("*", "&")) and (t.rstrip("_t").lstrip("u").startswith("int") or t in _INT_ARG_TYPES):
            regs.append(_GPRS[g])
        g += 1
    return regs


def literal_boundaries(src: str, scope: set[int] | None) -> list[int]:
    """L-1, L, L+1 and their negatives for every integer literal in scope (the inputs that tell `<` from `<=`)."""
    import re

    vals: set[int] = set()
    for i, ln in enumerate(src.split("\n")):
        if scope is not None and i not in scope:
            continue
        for m in re.finditer(r"(?<![\w.])(0x[0-9a-fA-F]+|\d+)(?![\w.])", ln.split("//", 1)[0]):
            v = int(m.group(1), 0)
            for d in (-1, 0, 1):
                vals.update({v + d, -(v + d)})
    return sorted(vals, key=lambda x: (abs(x), x))[:48]


def boundary_cases(regs: list[str], values: list[int]):
    """Clones of passing cases with each integer argument set to each boundary value."""
    import copy

    def gen(passing: list[dict]) -> list[dict]:
        out = []
        for base in passing[:12]:  # several bases, so some take each path the boundary values matter on
            for r in regs:
                for v in values:
                    c = copy.deepcopy(base)
                    c["regs"][r] = v & 0xFFFFFFFFFFFFFFFF
                    out.append(c)
        return out

    return gen


def rewrite_candidate(va: int, body: _ov.OverrideBody, group: _ov.RewriteGroup | None) -> Candidate:
    root_text = body.file.read_text("utf-8")
    others = [f.read_text("utf-8") for f in (group.files if group else ()) if f != body.file]
    members = set(group.members) if group else {va}
    # Calls the original group makes to functions outside it: mocked on both sides.
    _bodies, leaving = lifted_closure(sorted(members), lambda c: c in members, set(), limit=len(members) + 1)

    def build(src: str | None) -> bytes | None:
        return build_object([src if src is not None else root_text, *others])

    fn = adapter_function(root_text, va)
    scope = function_scope(root_text, fn) if fn else None

    return Candidate(sym=f"svm_va_{va:08x}", source=root_text, build=build, closure=frozenset(members - {va}),
                     extra_calls=frozenset(leaving - members), lifted=False,
                     mutants=lambda: source_mutants(root_text, scope=scope), compare_kind=compare_kind(body.proto),
                     more_cases=boundary_cases(integer_arg_registers(body.proto), literal_boundaries(root_text, scope)))


def check_parity(va: int, body: _ov.OverrideBody, group: _ov.RewriteGroup | None, sb,
                 min_kill: float = 0.85, recorded: bool = True) -> VerifyOutcome:
    t = _T.get_target()
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    row = conn.execute("SELECT size, size_bucket, subsystem FROM functions WHERE va = ?", (va,)).fetchone()
    conn.close()
    if row is None:
        raise KeyError(f"0x{va:08x} is not indexed")
    size, bucket, subsystem = row
    return verify_single_function(va, t.read(va, size) or b"", bucket, subsystem, t.elf_bytes, sb, min_kill=min_kill,
                                  candidate=rewrite_candidate(va, body, group), tier="parity", recorded=recorded)


def report_item(out: VerifyOutcome, body: _ov.OverrideBody, func_name: str) -> dict:
    return {
        "va": f"0x{out.va:08x}", "func_name": func_name, "status": "pass" if out.verified else "fail",
        "tier": "parity", "evidence": "parity", "body_kind": "rewritten", "reference": "original",
        "rewrite_group": body.group, "src_file": str(body.file), "kill_rate": out.kill_rate,
        "test_count": out.cases_run, "recorded_cases": out.recorded_passed, "reason": out.reason,
    }


def run(group_name: str | None, vas: list[int], sb, commit: bool = False) -> list[dict]:
    from sysvmatch.ledger import commit_report

    root = _T.work_dir() / "shards"
    bodies = _ov.load_manifest(root)
    groups = _ov.load_groups(root, bodies)
    if group_name:
        if group_name not in groups:
            raise KeyError(f"no rewrite group {group_name!r} in the override manifest")
        targets = [b for b in bodies if b.group == group_name]
    else:
        targets = [b for b in bodies if b.va in set(vas) and b.kind == "rewrite"]
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    names = dict(conn.execute("SELECT va, name FROM functions"))
    conn.close()
    items = []
    for b in targets:
        out = check_parity(b.va, b, groups.get(b.group) if b.group else None, sb)
        items.append(report_item(out, b, names.get(b.va, f"sub_{b.va:08x}")))
    if commit:
        passing = [i for i in items if i["status"] == "pass"]
        if group_name and len(passing) != len(items):
            print(f"[parity] group {group_name!r} not committed: a boundary function failed", flush=True)
        elif passing:
            commit_report(str(_T.db_path()), {"suite": "parity", "results": passing}, str(_T.elf_path()),
                          str(_T.work_dir()))
    return items


def main(argv: list[str] | None = None) -> int:
    from sysvmatch.sandbox_client import SysvSandboxClient

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--group")
    g.add_argument("--va", action="append")
    ap.add_argument("--commit", action="store_true", help="write passing results to the ledger")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    with SysvSandboxClient() as sb:
        items = run(args.group, [int(v, 16) for v in (args.va or [])], sb, args.commit)
    for i in items:
        print(f"[parity] {i['va']} {i['func_name']}: {i['status']} ({i['reason']}), kill {i['kill_rate']:.2f}", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"results": items}, indent=1) + "\n", encoding="utf-8")
    return 0 if items and all(i["status"] == "pass" for i in items) else 1


if __name__ == "__main__":
    raise SystemExit(main())
