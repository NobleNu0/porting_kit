"""Merge function-coverage files from corpus runs into ``reports/live_coverage.json``.

A corpus built with ``--coverage`` writes, at exit, the guest VA of every lifted function that ran
(``svm_coverage.hpp``; one ``0x...`` per line, ``#`` comments). Merging several runs gives, for each guest
function, how many runs executed it. ``batch_runner --coverage`` and ``lift_complete --coverage`` use the merged
file to work on executed functions first.

Usage:
  python -m sysvmatch.coverage merge run1.txt run2.txt [--out reports/live_coverage.json] [--append]
  python -m sysvmatch.coverage show [--file reports/live_coverage.json] [--unverified]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence, TypeVar

FORMAT_VERSION = 1
T = TypeVar("T")


def read_run(path: Path) -> set[int]:
    """Guest VAs listed in one coverage file."""
    vas: set[int] = set()
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.split("#", 1)[0].strip()
        if s:
            vas.add(int(s, 16))
    return vas


def merge_runs(runs: Iterable[set[int]], base: dict | None = None) -> dict:
    """Merge runs into the live-coverage document (optionally on top of an existing one)."""
    counts: dict[int, int] = {}
    n_runs = 0
    if base:
        n_runs = int(base.get("runs", 0))
        counts = {int(k, 16): int(v) for k, v in base.get("functions", {}).items()}
    for run in runs:
        n_runs += 1
        for va in run:
            counts[va] = counts.get(va, 0) + 1
    return {
        "version": FORMAT_VERSION,
        "runs": n_runs,
        "functions": {f"0x{va:08x}": counts[va] for va in sorted(counts)},
    }


def load_live_coverage(path: Path | str | None) -> dict[int, int]:
    """{guest_va: runs that executed it}; empty when path is None or missing."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    doc = json.loads(p.read_text(encoding="utf-8"))
    if int(doc.get("version", 0)) != FORMAT_VERSION:
        raise ValueError(f"{p}: unsupported live-coverage version {doc.get('version')}")
    return {int(k, 16): int(v) for k, v in doc.get("functions", {}).items()}


def coverage_first(items: Sequence[T], va_of, coverage: dict[int, int]) -> list[T]:
    """Stable reorder: executed functions first (most runs first), the rest keep their order."""
    if not coverage:
        return list(items)
    indexed = list(enumerate(items))
    indexed.sort(key=lambda t: (-coverage.get(va_of(t[1]), 0), t[0]))
    return [it for _, it in indexed]


def _default_out() -> Path:
    from sysvmatch import target as _T

    return _T.reports_dir() / "live_coverage.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="merge coverage files from corpus runs")
    m.add_argument("files", nargs="+", type=Path)
    m.add_argument("--out", type=Path, default=None, help="default: <work_dir>/reports/live_coverage.json")
    m.add_argument("--append", action="store_true", help="add to the runs already in --out")
    s = sub.add_parser("show", help="summarize a live-coverage file")
    s.add_argument("--file", type=Path, default=None)
    s.add_argument("--unverified", action="store_true", help="list executed functions with no ledger entry")
    args = ap.parse_args(argv)

    if args.cmd == "merge":
        out = args.out or _default_out()
        base = json.loads(out.read_text(encoding="utf-8")) if (args.append and out.exists()) else None
        doc = merge_runs((read_run(f) for f in args.files), base=base)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"[coverage] {doc['runs']} run(s), {len(doc['functions'])} executed function(s) -> {out}")
        return 0

    path = args.file or _default_out()
    cov = load_live_coverage(path)
    print(f"[coverage] {path}: {len(cov)} executed function(s)")
    if args.unverified:
        from sysvmatch import target as _T

        conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
        verified = {r[0] for r in conn.execute("SELECT va FROM verification_ledger WHERE status = 'pass'")}
        conn.close()
        todo = [va for va in coverage_first(sorted(cov), lambda v: v, cov) if va not in verified]
        print(f"[coverage] {len(todo)} executed but unverified")
        for va in todo:
            print(f"0x{va:08x}  runs={cov[va]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
