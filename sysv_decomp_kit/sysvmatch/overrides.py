"""Override bodies: re-lifts and hand-written rewrites that replace the body a shard would otherwise supply.

They live in ``<work_dir>/shards/overrides/`` and are listed in its manifest, ``overrides.json``
(docs/FORMATS.md, "Override manifest")::

    {"version": 1,
     "bodies": [{"va": "0x00001190", "kind": "relift", "file": "relift_0001.cpp"},
                {"va": "0x000012e0", "kind": "rewrite", "group": "camera", "file": "camera.cpp",
                 "proto": "void(Camera*, float)"}],
     "groups": {"camera": {"absorbed": ["0x00001300"]}}}

``kind`` is ``relift`` (a lifted body made after a lifter fix) or ``rewrite`` (hand-written C++ behind the same
entry point). A rewrite may name a ``group``: the functions rewritten together. Its rewrite bodies are the group's
*boundary* (they keep their address and ABI; ``proto`` documents the natural signature behind the adapter). Its
``absorbed`` functions have no body of their own any more: the rewrite does their work privately.

Absorption (``check_group``): nothing outside the group may still reach an absorbed function. A build fails when a
shipped body outside the group calls one or takes its address, when the index has a direct call to one from a
function whose original body still ships, or when a data relocation (vtable, callback table) points at one. The
builders drop absorbed functions from the corpus, so a call from stale code reaches the missing-function stub,
which names the VA.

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
REWRITE_RE = re.compile(
    r"^[ \t]*SVM_REWRITE(?:_N)?\(\s*([0-9a-fA-F]{8})\s*,\s*([\w:]+)\s*(?:,\s*([4-8])\s*)?\)[ \t]*;?[ \t]*$", re.M)


def defined_vas(text: str) -> set[int]:
    """VAs a file defines: explicit svm_va_X definitions and SVM_REWRITE adapters."""
    return {int(h, 16) for h in _DEF_RE.findall(text)} | {int(m.group(1), 16) for m in REWRITE_RE.finditer(text)}


def lifted_return_type(proto: str) -> str:
    """Lifted return type for a natural prototype ("float(const Vec3*)" -> "__m128"); uint64_t when unknown."""
    ret = proto.split("(", 1)[0].replace("const", "").strip() if "(" in proto else ""
    if ret in ("float", "double", "__m128"):
        return "__m128"
    if ret in ("svm::RetXmm2", "svm::Ret128"):
        return ret
    return "uint64_t"


def expand_rewrites(text: str, protos: dict[int, str]) -> str:
    """Write each SVM_REWRITE line out as an explicit adapter definition (same code, parser-visible header)."""

    def sub(m: re.Match[str]) -> str:
        va, fn, n = int(m.group(1), 16), m.group(2), int(m.group(3) or 4)
        rt = lifted_return_type(protos.get(va, ""))
        params = ", ".join([f"uint64_t {r}" for r in ("rdi", "rsi", "rdx", "rcx", "r8", "r9")] +
                           [f"uint64_t s{i}" for i in range(n)] + [f"__m128 x{i}" for i in range(8)])
        return f'extern "C" SVM_SYSV_ABI {rt} svm_va_{va:08x}({params}) {{ SVM_RW_FORWARD({fn}, {n}, {rt}) }}'

    return REWRITE_RE.sub(sub, text)


def manifest_protos(bodies: list["OverrideBody"]) -> dict[int, str]:
    return {b.va: b.proto for b in bodies if b.proto}


@dataclass(frozen=True)
class OverrideBody:
    va: int
    kind: str
    file: Path
    group: str = ""
    proto: str = ""  # natural signature behind the adapter, e.g. "int32_t(Bag*, int64_t)"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.file.read_bytes()).hexdigest()


@dataclass(frozen=True)
class RewriteGroup:
    name: str
    boundary: frozenset[int]
    absorbed: frozenset[int]
    files: tuple[Path, ...]

    @property
    def members(self) -> frozenset[int]:
        return self.boundary | self.absorbed


@dataclass
class Admission:
    admitted: list[OverrideBody] = field(default_factory=list)
    rejected: list[tuple[OverrideBody, str]] = field(default_factory=list)
    unproven: list[OverrideBody] = field(default_factory=list)  # admitted without evidence
    groups: dict[str, RewriteGroup] = field(default_factory=dict)  # admitted groups

    @property
    def absorbed(self) -> frozenset[int]:
        out: set[int] = set()
        for g in self.groups.values():
            out |= g.absorbed
        return frozenset(out)

    @property
    def files(self) -> list[Path]:
        seen: dict[Path, None] = {}
        for b in self.admitted:
            seen.setdefault(b.file, None)
        return list(seen)

    @property
    def vas(self) -> frozenset[int]:
        """VAs whose shard bodies the admitted overrides supersede, absorbed functions included."""
        return frozenset(b.va for b in self.admitted) | self.absorbed

    def report(self) -> dict:
        return {
            "admitted": len(self.admitted),
            "unproven_admitted": [f"0x{b.va:08x}" for b in self.unproven],
            "rejected": {f"0x{b.va:08x}": why for b, why in self.rejected},
            "groups": {n: {"boundary": [f"0x{v:08x}" for v in sorted(g.boundary)],
                           "absorbed": [f"0x{v:08x}" for v in sorted(g.absorbed)]} for n, g in sorted(self.groups.items())},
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
            defined_cache[fp] = defined_vas(fp.read_text("utf-8", errors="replace"))
        if va not in defined_cache[fp]:
            raise ValueError(f"{mp}: {ent['file']} does not define svm_va_{va:08x}")
        group = ent.get("group", "")
        if group and kind != "rewrite":
            raise ValueError(f"{mp}: only rewrites belong to groups (0x{va:08x})")
        bodies.append(OverrideBody(va=va, kind=kind, file=fp, group=group, proto=str(ent.get("proto", ""))))
    return bodies


def load_groups(shards_root: Path, bodies: list[OverrideBody]) -> dict[str, RewriteGroup]:
    """Rewrite groups: boundary bodies from the manifest's bodies, absorbed VAs from its ``groups`` section."""
    mp = overrides_dir(shards_root) / MANIFEST_NAME
    doc = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    spec = doc.get("groups", {}) or {}
    by_group: dict[str, list[OverrideBody]] = {}
    for b in bodies:
        if b.group:
            by_group.setdefault(b.group, []).append(b)
    unknown = sorted(set(spec) - set(by_group))
    if unknown:
        raise ValueError(f"{mp}: group {unknown[0]!r} has no rewrite bodies")
    body_vas = {b.va for b in bodies}
    groups: dict[str, RewriteGroup] = {}
    owner: dict[int, str] = {}
    for name, members in sorted(by_group.items()):
        absorbed = frozenset(int(str(v), 16) for v in (spec.get(name, {}) or {}).get("absorbed", []))
        for va in absorbed:
            if va in body_vas:
                raise ValueError(f"{mp}: 0x{va:08x} is absorbed into {name!r} but also has an override body")
            if va in owner:
                raise ValueError(f"{mp}: 0x{va:08x} is absorbed into both {owner[va]!r} and {name!r}")
            owner[va] = name
        files = tuple(dict.fromkeys(b.file for b in members))
        groups[name] = RewriteGroup(name, frozenset(b.va for b in members), absorbed, files)
    return groups


_DEF_START_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+svm_va_([0-9a-fA-F]{8})\s*\([^;{]*\{', re.M)


def definition_bodies(text: str) -> list[tuple[int, str]]:
    """(va, text) of each svm_va_X definition in a file, up to the next definition (declarations excluded)."""
    starts = [(m.start(), int(m.group(1), 16)) for m in _DEF_START_RE.finditer(text)]
    out = []
    for i, (pos, va) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        out.append((va, text[pos:end]))
    return out


def references(body: str, vas: frozenset[int]) -> set[tuple[int, str]]:
    """(va, how) for each function in `vas` that `body` calls or takes the address of."""
    out: set[tuple[int, str]] = set()
    for m in re.finditer(r"(?<![A-Za-z0-9_])(__svm_va_|svm_va_|svm_fp_)([0-9a-fA-F]{8})\b", body):
        va = int(m.group(2), 16)
        if va in vas:
            out.add((va, "address" if m.group(1) == "svm_fp_" else "call"))
    for m in re.finditer(r"svm::va\(0x([0-9a-fA-F]+)ULL\)", body):
        va = int(m.group(1), 16)
        if va in vas:
            out.add((va, "address"))
    return out


def check_group(group: RewriteGroup, shipped: dict[Path, str], superseded: frozenset[int],
                data_relocs: list[tuple[int, int]] = ()) -> list[str]:
    """Ways code or data outside `group` still reaches its absorbed functions (empty: the group is closed).

    `shipped`: every file the build compiles (path -> text); bodies of functions in `superseded` and of the group
    itself are skipped. `data_relocs`: (slot, target) RELATIVE relocations of the image.

    Only shipped code and relocated data can reach an absorbed function once its body is gone: a caller that is
    not shipped either still runs original code (which reaches the original helper) or is a fault stub."""
    if not group.absorbed:
        return []
    problems: list[str] = []
    group_files = set(group.files)
    for path, text in shipped.items():
        if path in group_files:
            continue
        for def_va, body in definition_bodies(text):
            if def_va in group.members or def_va in superseded:
                continue
            for va, how in sorted(references(body, group.absorbed)):
                verb = "calls" if how == "call" else "takes the address of"
                problems.append(f"0x{def_va:08x} ({path.name}) {verb} 0x{va:08x}, absorbed into {group.name!r}")
    for slot, tgt in data_relocs:
        if tgt in group.absorbed:
            problems.append(f"data at 0x{slot:08x} points at 0x{tgt:08x}, absorbed into {group.name!r}")
    return sorted(set(problems))


def check_admitted_groups(adm: "Admission", shipped: dict[Path, str],
                          data_relocs: list[tuple[int, int]] = ()) -> list[str]:
    out: list[str] = []
    for g in adm.groups.values():
        out += check_group(g, shipped, adm.vas, data_relocs)
    return out


def admit_from_disk(shards_root: Path, db_path: Path | str, complete: bool,
                    allow_unproven_groups: bool = False) -> "Admission":
    """Manifest, groups and ledger from disk, then admit()."""
    bodies = load_manifest(shards_root)
    return admit(bodies, load_ledger(db_path), complete=complete, allow_unproven_groups=allow_unproven_groups,
                 groups=load_groups(shards_root, bodies))


class GroupNotClosed(RuntimeError):
    """An absorbed function is still reachable from outside its rewrite group."""


def enforce_closed_groups(adm: "Admission", shipped_files: list[Path],
                          data_relocs: list[tuple[int, int]] = ()) -> None:
    if not adm.absorbed:
        return
    shipped = {p: p.read_text("utf-8", errors="replace") for p in shipped_files}
    problems = check_admitted_groups(adm, shipped, data_relocs)
    if problems:
        raise GroupNotClosed("rewrite group still reachable from outside:\n  " + "\n  ".join(problems))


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
          allow_unproven_groups: bool = False, groups: dict[str, RewriteGroup] | None = None) -> Admission:
    """Decide which bodies go into the build. `groups` (load_groups) supplies absorbed functions."""
    adm = Admission()
    problems = {b.va: proof_problem(b, ledger) for b in bodies}
    by_group: dict[str, list[OverrideBody]] = {}
    for b in bodies:
        if b.group:
            by_group.setdefault(b.group, []).append(b)
    for b in bodies:
        why = problems[b.va]
        if complete:
            adm.admitted.append(b)
            if why:
                adm.unproven.append(b)
            continue
        if b.group:
            bad = [(m, problems[m.va]) for m in by_group[b.group] if problems[m.va]]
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
    admitted_groups = {b.group for b in adm.admitted if b.group}
    for name in sorted(admitted_groups):
        members = [b for b in adm.admitted if b.group == name]
        g = (groups or {}).get(name)
        adm.groups[name] = g if g is not None else RewriteGroup(
            name, frozenset(b.va for b in members), frozenset(), tuple(dict.fromkeys(b.file for b in members)))
    return adm
