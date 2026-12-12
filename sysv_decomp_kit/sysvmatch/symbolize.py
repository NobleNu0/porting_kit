"""Turn fault reports from a corpus run into guest functions, shards and native symbols.

Reads the lines that lifted code and the standalone fault reporter print:

  [svm] lift fault: <kind> at guest 0x00001234 (value 0x...)          (svm_fault.hpp)
  [standalone] FATAL: <what> at pc 0x... (guest rva 0x...), address 0x... (guest rva 0x...)
  [standalone] stack +0x018: native 0x0000000000012345                 (svm_standalone_image.hpp)

For a guest address it prints the function that contains it (index DB), the shard that defines that function,
and its ledger entry. For a native address (already link-time: the reporter subtracts the host's load bias) it
prints the nearest symbol at or below it, from a linker map (`ld.lld -Map`) or from `nm` output of the host
binary; lifted functions are named `svm_va_<guest va>`, so that also names the guest function.

Usage: python -m sysvmatch.symbolize fault.log [--map host.map | --nm host.nm | --binary host] [--json]
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

GUEST_RE = re.compile(r"guest(?: rva)? 0x([0-9a-fA-F]+)")
NATIVE_RE = re.compile(r"native 0x([0-9a-fA-F]+)")
FAULT_KIND_RE = re.compile(r"\[svm\] lift fault: (.+?) at guest")
SVM_SYM_RE = re.compile(r"\b(?:__)?svm_(?:va|pic)_([0-9a-fA-F]{8,})\b")
SHARD_DEF_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+svm_va_([0-9a-fA-F]{8})\s*\(', re.M)


@dataclass
class Report:
    line: str
    kind: str = ""
    guest: list[int] = field(default_factory=list)
    native: list[int] = field(default_factory=list)


def parse_log(text: str) -> list[Report]:
    out: list[Report] = []
    for ln in text.splitlines():
        if "[svm] lift fault" not in ln and "[standalone]" not in ln:
            continue
        r = Report(line=ln.strip())
        mk = FAULT_KIND_RE.search(ln)
        if mk:
            r.kind = mk.group(1)
        r.guest = [int(g, 16) for g in GUEST_RE.findall(ln)]
        r.native = [int(n, 16) for n in NATIVE_RE.findall(ln)]
        if r.guest or r.native:
            out.append(r)
    return out


class SymbolTable:
    """Sorted (address, name) pairs; `lookup` returns the nearest symbol at or below an address."""

    def __init__(self, pairs: list[tuple[int, str]]):
        pairs = sorted(set(pairs))
        self.addrs = [a for a, _ in pairs]
        self.names = [n for _, n in pairs]

    def lookup(self, addr: int) -> tuple[str, int] | None:
        i = bisect.bisect_right(self.addrs, addr) - 1
        if i < 0:
            return None
        return self.names[i], addr - self.addrs[i]

    @classmethod
    def from_nm(cls, text: str) -> "SymbolTable":
        pairs = []
        for ln in text.splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[1] in "TtWw" and re.fullmatch(r"[0-9a-fA-F]+", parts[0]):
                pairs.append((int(parts[0], 16), parts[2]))
        return cls(pairs)

    @classmethod
    def from_lld_map(cls, text: str) -> "SymbolTable":
        """ld.lld -Map: `VMA LMA Size Align Out In Symbol`; symbol lines have five columns."""
        pairs = []
        for ln in text.splitlines():
            parts = ln.split()
            if len(parts) == 5 and all(re.fullmatch(r"[0-9a-fA-F]+", p) for p in parts[:4]):
                name = parts[4]
                if not name.startswith((".", "<", "/")) and ":(" not in name:
                    pairs.append((int(parts[0], 16), name))
        return cls(pairs)


def _guest_functions() -> tuple[list[int], list[int], list[str]]:
    from sysvmatch import target as _T

    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    rows = conn.execute("SELECT va, end_va, name FROM functions ORDER BY va").fetchall()
    conn.close()
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def _ledger() -> dict[int, dict]:
    from sysvmatch import target as _T

    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return {r["va"]: dict(r) for r in conn.execute("SELECT * FROM verification_ledger")}
    finally:
        conn.close()


def _shard_index() -> dict[int, str]:
    from sysvmatch import target as _T

    root = _T.work_dir() / "shards"
    out: dict[int, str] = {}
    if root.is_dir():
        for fp in sorted(root.rglob("*.cpp")):
            for m in SHARD_DEF_RE.finditer(fp.read_text("utf-8", errors="replace")):
                out.setdefault(int(m.group(1), 16), str(fp.relative_to(_T.work_dir())))
    return out


def symbolize(reports: list[Report], syms: SymbolTable | None, use_index: bool = True) -> list[dict]:
    starts: list[int] = []
    ends: list[int] = []
    names: list[str] = []
    ledger: dict[int, dict] = {}
    shards: dict[int, str] = {}
    if use_index:
        starts, ends, names = _guest_functions()
        ledger = _ledger()
        shards = _shard_index()

    def guest_info(va: int) -> dict:
        info: dict = {"guest_va": f"0x{va:08x}"}
        i = bisect.bisect_right(starts, va) - 1
        if i >= 0 and starts[i] <= va < ends[i]:
            fva = starts[i]
            info.update(function=names[i], function_va=f"0x{fva:08x}", offset=va - fva)
            if fva in shards:
                info["shard"] = shards[fva]
            if fva in ledger:
                led = ledger[fva]
                info["ledger"] = {k: led.get(k) for k in ("tier", "status", "body_kind", "evidence") if k in led}
        return info

    out = []
    for r in reports:
        entry: dict = {"line": r.line}
        if r.kind:
            entry["kind"] = r.kind
        entry["guest"] = [guest_info(g) for g in r.guest]
        natives = []
        for n in r.native:
            ni: dict = {"native": f"0x{n:x}"}
            hit = syms.lookup(n) if syms else None
            if hit:
                ni["symbol"], ni["offset"] = hit
                m = SVM_SYM_RE.fullmatch(hit[0])
                if m and use_index:
                    ni.update(guest_info(int(m.group(1), 16)))
            natives.append(ni)
        entry["native"] = natives
        out.append(entry)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--map", type=Path, help="ld.lld -Map file of the host binary")
    g.add_argument("--nm", type=Path, help="`nm` output of the host binary")
    g.add_argument("--binary", type=Path, help="host binary (runs nm)")
    ap.add_argument("--no-index", action="store_true", help="do not read the target's index, ledger or shards")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    syms = None
    if args.map:
        syms = SymbolTable.from_lld_map(args.map.read_text("utf-8", errors="replace"))
    elif args.nm:
        syms = SymbolTable.from_nm(args.nm.read_text("utf-8", errors="replace"))
    elif args.binary:
        syms = SymbolTable.from_nm(subprocess.run(["nm", "-n", str(args.binary)], capture_output=True, text=True,
                                                  check=True).stdout)
    result = symbolize(parse_log(args.log.read_text("utf-8", errors="replace")), syms, use_index=not args.no_index)
    if args.json:
        json.dump(result, sys.stdout, indent=1)
        print()
        return 0
    for e in result:
        print(e["line"])
        for gi in e["guest"]:
            desc = f"  guest {gi['guest_va']}"
            if "function" in gi:
                desc += f" = {gi['function']}+0x{gi['offset']:x}"
            if "shard" in gi:
                desc += f"  [{gi['shard']}]"
            if "ledger" in gi:
                desc += f"  ledger={gi['ledger']}"
            print(desc)
        for ni in e["native"]:
            desc = f"  native {ni['native']}"
            if "symbol" in ni:
                desc += f" = {ni['symbol']}+0x{ni['offset']:x}"
            if "function" in ni:
                desc += f" (guest {ni['function']}" + (f", {ni['shard']}" if "shard" in ni else "") + ")"
            print(desc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
