"""Recorded inputs: trace records from a `fuse --record` host turned into sandbox cases (roadmap 1.7).

A record (one JSON line in `traces/<group>/<va>.jsonl`, written by `svm_trace.hpp`) holds the integer and vector
arguments of one call, snapshots of the memory its pointer arguments reach, and the return value. Replaying it in
the sandbox needs the memory at addresses the sandbox can map, so the loader moves each snapshot into the sandbox
heap and rewrites every 8-byte word that pointed into a snapshot, or into the recording host's guest image, to the
moved address. Words that pointed anywhere else stay as they were: a case that reads through one faults on the
original side and is dropped, like a synthesized case that faults.

Recorded cases run beside synthesized ones in `verify.verify_single_function` and therefore in parity; both sides
of the diff see the same inputs, so an imperfect translation can cost a case but never pass a wrong body.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Iterable

from sysvmatch import target as _T

TRACE_DIRNAME = "traces"
REGION_BASE_OFF = 0xC00000  # sandbox heap offset for moved snapshots: above the synthesized layout's nodes
REGION_END_OFF = 0xF80000  # where the coverage map starts
REGS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")


def trace_root() -> Path:
    return _T.work_dir() / TRACE_DIRNAME


def trace_dirs(groups: Iterable[str] | None = None) -> list[Path]:
    """`traces/<group>/` for each group, or every group under the work tree's `traces/`."""
    root = trace_root()
    if groups is not None:
        return [root / g for g in groups]
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def load_records(va: int, dirs: Iterable[Path] | None = None, limit: int = 64) -> list[dict[str, Any]]:
    """The records of `va` in `dirs` (default: every trace group), in file order, skipping malformed lines."""
    out: list[dict[str, Any]] = []
    for d in (trace_dirs() if dirs is None else dirs):
        path = Path(d) / f"{va:08x}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text("utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and int(rec.get("va", "0"), 16) == va:
                out.append(rec)
                if len(out) >= limit:
                    return out
    return out


def image_span() -> int:
    t = _T.get_target()
    return max((s.vaddr + s.memsz for s in t.segments), default=0) - t.base_vaddr


def _merge(regions: list[tuple[int, bytes]]) -> list[tuple[int, bytearray]]:
    merged: list[tuple[int, bytearray]] = []
    for addr, data in sorted(regions):
        if merged and addr <= merged[-1][0] + len(merged[-1][1]):
            a0, buf = merged[-1]
            end = addr + len(data)
            if end > a0 + len(buf):
                buf.extend(data[a0 + len(buf) - addr :])
        else:
            merged.append((addr, bytearray(data)))
    return merged


def case_from_record(rec: dict[str, Any], heap_base: int, image_base: int, span: int) -> dict[str, Any] | None:
    """A sandbox case from one record, or None when its snapshots do not fit the sandbox heap."""
    rec_base = int(rec.get("image_base", "0"), 16)
    regions = _merge([(int(m["addr"], 16), bytes.fromhex(m["hex"])) for m in rec.get("mem", []) if m.get("hex")])
    placed: list[tuple[int, int, int]] = []  # (recorded address, length, sandbox address)
    cursor = heap_base + REGION_BASE_OFF
    for addr, buf in regions:
        at = cursor + (addr & 0xFFF)  # keep the low bits: alignment checks see the same address shape
        if at + len(buf) > heap_base + REGION_END_OFF:
            return None
        placed.append((addr, len(buf), at))
        cursor = (at + len(buf) + 0x1FFF) & ~0xFFF  # a guard page between snapshots

    def move(w: int) -> int:
        for a, n, at in placed:
            if a <= w < a + n:
                return at + (w - a)
        if rec_base and span and rec_base <= w < rec_base + span:
            return image_base + (w - rec_base)
        return w

    mem_writes = []
    for (addr, buf), (_a, n, at) in zip(regions, placed):
        for off in range((-addr) % 8, n - 7, 8):
            w = struct.unpack_from("<Q", buf, off)[0]
            nw = move(w)
            if nw != w:
                struct.pack_into("<Q", buf, off, nw)
        mem_writes.append((at, bytes(buf)))
    regs_in = rec.get("regs", {})
    regs = {r: move(int(regs_in.get(r, "0"), 16)) for r in REGS}
    stack = [move(int(v, 16)) for v in rec.get("stack", [])]
    xmms = [bytes.fromhex(x) for x in rec.get("xmm", [])][:8]
    xmms += [bytes(16)] * (8 - len(xmms))
    return {"regs": regs, "xmms": xmms, "stack_args": stack, "mem_writes": mem_writes, "mock_mode": "one",
            "recorded": True}


def recorded_cases(va: int, heap_base: int, image_base: int, dirs: Iterable[Path] | None = None,
                   limit: int = 32) -> list[dict[str, Any]]:
    """Sandbox cases for every usable record of `va` (see `case_from_record`)."""
    try:
        span = image_span()
    except Exception:  # no target loaded
        span = 0
    cases = []
    for rec in load_records(va, dirs, limit):
        c = case_from_record(rec, heap_base, image_base, span)
        if c is not None:
            cases.append(c)
    return cases
