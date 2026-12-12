"""Override bodies: re-lifts and hand-written rewrites that replace the body a shard would otherwise supply.

They live in ``<work_dir>/shards/overrides/`` and are listed in its manifest, ``overrides.json``
(docs/FORMATS.md, "Override manifest")::

    {"version": 1,
     "bodies": [{"va": "0x00001190", "kind": "relift", "file": "relift_0001.cpp"},
                {"va": "0x000012e0", "kind": "rewrite", "group": "camera", "file": "camera.cpp"}]}

``kind`` is ``relift`` (a lifted body made after a lifter fix) or ``rewrite`` (hand-written C++ behind the same
entry point). A rewrite may name a ``group``: the functions rewritten together.

Admission (``admit``):
  * A body is *proven* when the ledger has a passing entry for its VA whose ``src_sha256`` is the SHA-256 of the
    override file, with verified evidence and the matching body kind (``rewritten`` for rewrites, ``lifted`` or
    ``deobfuscated`` for re-lifts; for a group member, the same ``rewrite_group``).
  * Hybrid builds admit proven re-lifts, and rewrite groups whose every member is proven. A group with an
    unproven member is rejected whole, unless ``allow_unproven_groups`` (then it is admitted and reported).
  * ``--complete`` builds admit every body and report the unproven ones.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

OVERRIDES_DIR = "overrides"
MANIFEST_NAME = "overrides.json"
MANIFEST_VERSION = 1
KINDS = ("relift", "rewrite")
_DEF_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+svm_va_([0-9a-fA-F]{8})\s*\(', re.M)


@dataclass(frozen=True)
class OverrideBody:
    va: int
    kind: str
    file: Path
    group: str = ""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.file.read_bytes()).hexdigest()


@dataclass
class Admission:
    admitted: list[OverrideBody] = field(default_factory=list)
    rejected: list[tuple[OverrideBody, str]] = field(default_factory=list)
    unproven: list[OverrideBody] = field(default_factory=list)  # admitted without evidence

    @property
    def files(self) -> list[Path]:
        seen: dict[Path, None] = {}
        for b in self.admitted:
            seen.setdefault(b.file, None)
        return list(seen)

    @property
    def vas(self) -> frozenset[int]:
        return frozenset(b.va for b in self.admitted)

    def report(self) -> dict:
        return {
            "admitted": len(self.admitted),
            "unproven_admitted": [f"0x{b.va:08x}" for b in self.unproven],
            "rejected": {f"0x{b.va:08x}": why for b, why in self.rejected},
        }


def overrides_dir(shards_root: Path) -> Path:
    return shards_root / OVERRIDES_DIR


def load_manifest(shards_root: Path) -> list[OverrideBody]:
    """Bodies listed in the manifest; an absent manifest means none. Raises ValueError on a bad manifest."""
    d = overrides_dir(shards_root)
    mp = d / MANIFEST_NAME
    if not mp.exists():
        return []
    doc = json.loads(mp.read_text(encoding="utf-8"))
    if int(doc.get("version", 0)) != MANIFEST_VERSION:
        raise ValueError(f"{mp}: unsupported manifest version {doc.get('version')}")
    bodies: list[OverrideBody] = []
    seen: set[int] = set()
    defined_cache: dict[Path, set[int]] = {}
    for i, ent in enumerate(doc.get("bodies", [])):
        va = int(str(ent["va"]), 16)
        kind = ent.get("kind", "")
        if kind not in KINDS:
            raise ValueError(f"{mp}: body {i} has kind {kind!r}, expected one of {KINDS}")
        if va in seen:
            raise ValueError(f"{mp}: 0x{va:08x} is listed twice")
        seen.add(va)
        fp = (d / ent["file"]).resolve()
        if not fp.is_file():
            raise ValueError(f"{mp}: body {i} file {ent['file']!r} not found")
        if fp not in defined_cache:
            defined_cache[fp] = {int(h, 16) for h in _DEF_RE.findall(fp.read_text("utf-8", errors="replace"))}
        if va not in defined_cache[fp]:
            raise ValueError(f"{mp}: {ent['file']} does not define svm_va_{va:08x}")
        group = ent.get("group", "")
        if group and kind != "rewrite":
            raise ValueError(f"{mp}: only rewrites belong to groups (0x{va:08x})")
        bodies.append(OverrideBody(va=va, kind=kind, file=fp, group=group))
    return bodies


def load_ledger(db_path: Path | str) -> dict[int, dict]:
    from sysvmatch.ledger import ensure_ledger_schema

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        ensure_ledger_schema(conn)
        return {r["va"]: dict(r) for r in conn.execute("SELECT * FROM verification_ledger WHERE status = 'pass'")}
    finally:
        conn.close()


def proof_problem(body: OverrideBody, ledger: dict[int, dict]) -> str | None:
    """None when the ledger proves this exact body, else why not."""
    row = ledger.get(body.va)
    if row is None:
        return "no ledger entry"
    if row.get("evidence") in ("", "none", None):
        return "no verified evidence"
    if row.get("src_sha256") != body.sha256:
        return "ledger entry is for different source text"
    want = ("rewritten",) if body.kind == "rewrite" else ("lifted", "deobfuscated")
    if row.get("body_kind") not in want:
        return f"ledger body_kind {row.get('body_kind')!r} is not {'/'.join(want)}"
    if body.group and row.get("rewrite_group") != body.group:
        return f"ledger rewrite_group {row.get('rewrite_group')!r} is not {body.group!r}"
    return None


def admit(bodies: list[OverrideBody], ledger: dict[int, dict], complete: bool,
          allow_unproven_groups: bool = False) -> Admission:
    adm = Admission()
    problems = {b.va: proof_problem(b, ledger) for b in bodies}
    groups: dict[str, list[OverrideBody]] = {}
    for b in bodies:
        if b.group:
            groups.setdefault(b.group, []).append(b)
    for b in bodies:
        why = problems[b.va]
        if complete:
            adm.admitted.append(b)
            if why:
                adm.unproven.append(b)
            continue
        if b.group:
            bad = [(m, problems[m.va]) for m in groups[b.group] if problems[m.va]]
            if bad and not allow_unproven_groups:
                m, mwhy = bad[0]
                adm.rejected.append((b, f"group {b.group!r}: 0x{m.va:08x} {mwhy}"))
                continue
            adm.admitted.append(b)
            if why:
                adm.unproven.append(b)
            continue
        if why:
            adm.rejected.append((b, why))
        else:
            adm.admitted.append(b)
    return adm
