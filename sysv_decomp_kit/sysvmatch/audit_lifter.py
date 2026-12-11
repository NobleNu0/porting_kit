"""CFG audit: find functions whose control flow the lifter can get wrong, and lifted bodies that are stale.

Run it after every lifter change and once when adopting a new lifter version. Differential verification
only proves the paths its test cases drive, so a body can be "verified" and still carry a CFG bug on a
path no case reached. This audit works from the binary instead and needs no execution.

Per function (binary only):
  dataflow_dependent_switch      an indirect `jmp reg` that resolves to a jump table only when the lifter
                                 ignores where the register came from (it is a tail call, not a switch)
  base_register_dependent_table  jump tables change when the base is taken from the most recent rip-`lea`
                                 instead of the register the `movsxd` indexes (hoisted table bases)
  dynamic_rsp                    `mov rsp, reg`: dynamic alloca, needs the native alloca zone
  unresolved_computed_jmp        `jmp reg` whose register comes from `add`/`movsxd`/`lea` arithmetic but no
                                 table resolved; it is lifted as an indirect tail call (review these: if the
                                 value is an address inside the function, a standalone build faults)

With --shards, each existing lifted body is compared with what the lifter produces now:
  stale_switch_targets           the body's switches (count and `case` labels) differ from the tables
                                 resolved now
  stale_fixed_stack              dynamic_rsp function whose body still uses a fixed `stk[]`

Outputs <work_dir>/reports/lifter_audit.json and, with --emit-va-file, the stale VAs (one hex per line)
ready for `lift_complete --va-file ... --out-dir <work_dir>/shards/complete_overrides`.
Exit status is 1 when a stale body is found (0 with --no-fail).

Usage (target from $SYSVMATCH_TARGET):
  python -m sysvmatch.audit_lifter --shards --emit-va-file stale.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

from capstone.x86 import X86_OP_REG

from sysvmatch import lifter as L
from sysvmatch import target as _T
from sysvmatch.verify import _elf_va_to_off

_DEF_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+svm_va_([0-9a-fA-F]{8})\s*\(')
_CASE_RE = re.compile(r"case\s+0x([0-9A-Fa-f]{8})ULL:")
# Only bodies the lifter wrote have its simulated-stack prologue; hand-written replacements are skipped.
_LIFTED_FRAME_MARK = "uint64_t rsp = reinterpret_cast<uint64_t>(&stk["
_ALLOCA_MARK = "__builtin_alloca_with_align"
_LINEAR_HISTORY = 12


def _cfg(code: bytes, va: int, elf: bytes, va_to_off_fn, *, dataflow: bool = True, base_reg: bool = True):
    old = (L._JT_REQUIRE_TABLE_DATAFLOW, L._JT_BASE_FROM_TABLE_REG)
    L._JT_REQUIRE_TABLE_DATAFLOW, L._JT_BASE_FROM_TABLE_REG = dataflow, base_reg
    try:
        return L._disasm_cfg(code, va, elf, va_to_off_fn)
    finally:
        L._JT_REQUIRE_TABLE_DATAFLOW, L._JT_BASE_FROM_TABLE_REG = old


def audit_function(va: int, code: bytes, elf: bytes, va_to_off_fn=_elf_va_to_off) -> dict[str, Any]:
    """Binary-only CFG facts for one function (see the module docstring for the categories)."""
    insns, tables, _bs, ok = _cfg(code, va, elf, va_to_off_fn)
    if not ok:
        return {"va": va, "decode_failed": True}
    _i, t_nodf, _b, _ok = _cfg(code, va, elf, va_to_off_fn, dataflow=False)
    _i, t_nobase, _b, _ok = _cfg(code, va, elf, va_to_off_fn, base_reg=False)

    unresolved: list[int] = []
    for idx, insn in enumerate(insns):
        if insn.mnemonic != "jmp" or insn.address in tables:
            continue
        if not insn.operands or insn.operands[0].type != X86_OP_REG:
            continue
        if L._jmp_reg_from_table_arith(insn, insns[max(0, idx - _LINEAR_HISTORY) : idx]):
            unresolved.append(insn.address)

    return {
        "va": va,
        "decode_failed": False,
        "switch_tables": sorted(sorted(set(tg)) for tg in tables.values()),
        "dataflow_dependent_switch": sorted(a for a in t_nodf if a not in tables),
        "base_register_dependent_table": sorted(
            a for a in set(tables) | set(t_nobase) if tables.get(a) != t_nobase.get(a)
        ),
        "dynamic_rsp": L._has_dynamic_rsp(insns),
        "unresolved_computed_jmp": unresolved,
    }


def check_body(facts: dict[str, Any], body: str) -> list[str]:
    """Stale-body findings for a lifted body of the function described by `facts`."""
    if facts.get("decode_failed") or _LIFTED_FRAME_MARK not in body:
        return []
    out: list[str] = []
    body_tables: list[list[int]] = []
    for ln in body.splitlines():
        if "switch (" in ln:
            body_tables.append([])
        elif body_tables and (m := _CASE_RE.search(ln)):
            body_tables[-1].append(int(m.group(1), 16))
    if sorted(sorted(set(tg)) for tg in body_tables) != [list(tg) for tg in facts["switch_tables"]]:
        out.append("stale_switch_targets")
    if facts["dynamic_rsp"] and _ALLOCA_MARK not in body:
        out.append("stale_fixed_stack")
    return out


def iter_shard_bodies(text: str) -> Iterator[tuple[int, str]]:
    """(va, body text) for every `svm_va_X` definition in a shard (forward declarations are skipped)."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        m = _DEF_RE.match(lines[i])
        if not m:
            i += 1
            continue
        j, is_def = i, False
        for k in range(i, min(n, i + 14)):
            s = lines[k].strip()
            if "{" in s:
                is_def = True
                break
            if s.endswith(";"):
                break
        if not is_def:
            i += 1
            continue
        if not lines[i].rstrip().endswith("}"):
            while j + 1 < n and not lines[j].startswith("}"):
                j += 1
        yield int(m.group(1), 16), "\n".join(lines[i : j + 1])
        i = j + 1


_W_ELF: bytes | None = None


def _init_worker() -> None:
    global _W_ELF
    _W_ELF = _T.elf_path().read_bytes()


def _audit_batch(batch: list[tuple[int, int]]) -> list[dict[str, Any]]:
    assert _W_ELF is not None
    out: list[dict[str, Any]] = []
    for va, sz in batch:
        fo = _elf_va_to_off(va)
        if fo is None or sz <= 0 or fo + sz > len(_W_ELF):
            out.append({"va": va, "decode_failed": True})
            continue
        try:
            out.append(audit_function(va, _W_ELF[fo : fo + sz], _W_ELF))
        except Exception as exc:  # an audit must never die on one function
            out.append({"va": va, "decode_failed": True, "error": f"{type(exc).__name__}:{str(exc)[:100]}"})
    return out


_BINARY_KINDS = ("dataflow_dependent_switch", "base_register_dependent_table", "dynamic_rsp", "unresolved_computed_jmp")
_STALE_KINDS = ("stale_switch_targets", "stale_fixed_stack")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit jump-table and stack handling of the lifter against the binary")
    ap.add_argument("--where", default="1=1", help="SQL filter on the index `functions` table")
    ap.add_argument("--va-file", default="", help="audit only these hex VAs (one per line)")
    ap.add_argument("--shards", action="store_true", help="compare existing bodies under <work_dir>/shards")
    ap.add_argument("--emit-va-file", default="", help="write stale VAs here for a lift_complete re-lift")
    ap.add_argument("--out", default="", help="default: <work_dir>/reports/lifter_audit.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-fail", action="store_true", help="exit 0 even when stale bodies are found")
    args = ap.parse_args()

    t0 = time.time()
    tgt = _T.get_target()
    conn = sqlite3.connect(f"file:{tgt.db_path}?mode=ro", uri=True)
    rows = conn.execute(f"SELECT va, size FROM functions WHERE {args.where} ORDER BY va").fetchall()
    conn.close()
    if args.va_file:
        want = {int(ln.strip(), 16) for ln in Path(args.va_file).read_text().splitlines() if ln.strip()}
        rows = [r for r in rows if r[0] in want]

    batches = [rows[i : i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
    facts: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for res in ex.map(_audit_batch, batches):
            for f in res:
                facts[f["va"]] = f

    by_kind: dict[str, list[int]] = {k: [] for k in _BINARY_KINDS + _STALE_KINDS}
    decode_failed = sorted(va for va, f in facts.items() if f.get("decode_failed"))
    for va, f in sorted(facts.items()):
        if f.get("decode_failed"):
            continue
        for k in _BINARY_KINDS:
            if f[k]:
                by_kind[k].append(va)

    stale_shard: dict[int, str] = {}
    bodies_checked = 0
    if args.shards:
        from sysvmatch.build_corpus import collect_shards

        shards, _pics = collect_shards(include_complete=True)
        seen: set[int] = set()
        for sp in shards:  # first definition wins, same order as the corpus build
            for va, body in iter_shard_bodies(sp.read_text("utf-8", errors="replace")):
                if va in seen or va not in facts:
                    continue
                seen.add(va)
                bodies_checked += 1
                for k in check_body(facts[va], body):
                    by_kind[k].append(va)
                    stale_shard[va] = f"{sp.parent.name}/{sp.name}"

    stale = sorted(set(by_kind["stale_switch_targets"]) | set(by_kind["stale_fixed_stack"]))
    report = {
        "functions_audited": len(facts),
        "decode_failed": len(decode_failed),
        "bodies_checked": bodies_checked,
        "counts": {k: len(v) for k, v in by_kind.items()},
        "stale_bodies": len(stale),
        "functions": {k: [f"0x{va:08x}" for va in v] for k, v in by_kind.items()},
        "stale_shards": {f"0x{va:08x}": s for va, s in sorted(stale_shard.items())},
        "decode_failed_vas": [f"0x{va:08x}" for va in decode_failed],
        "seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out) if args.out else _T.reports_dir() / "lifter_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if args.emit_va_file:
        Path(args.emit_va_file).write_text("".join(f"{va:08x}\n" for va in stale), encoding="utf-8")

    print(f"[audit] {len(facts)} functions, {bodies_checked} bodies checked -> {out}")
    for k, v in by_kind.items():
        print(f"[audit]   {k:32s} {len(v)}")
    if stale and not args.no_fail:
        raise SystemExit(f"[audit] {len(stale)} stale lifted bodies: re-lift them (see --emit-va-file)")


if __name__ == "__main__":
    main()
