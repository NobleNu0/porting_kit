"""Ship a de-obfuscated body only with evidence for it (roadmap 2.1 to 2.3).

The builders de-obfuscate every shard. For each function the passes changed, this checks the exact function text
the build would compile against the raw lifted text it replaces, each in its own translation unit (the shard's
includes and declarations, a declaration of every other function in the shard, then the body):

  obj_identical  both compile to the same object code after relocation names are normalized (`__svm_va_X` and
                 `svm_va_X` name the same function). No test cases needed. Most cleanup passes land here.
  diff_sysv      with ``tier="diff"`` and a sandbox, the de-obfuscated body runs against the original bytes with
                 the usual cases and mutation gate. A failure counts against the passes only when the raw body
                 passes the same check; otherwise the function is unproven.

A function that does not pass is bisected by greedy forward selection: the passes that changed it are added back
one at a time in pipeline order, each kept only if the variant still passes. The variant that results ships with
the remaining passes quarantined for that function: a pass that is wrong there, or one the tier cannot vouch for
(the obj tier cannot vouch for a pass that changes code, such as stack-frame elision). With no passing variant the
raw body ships. Verdicts are cached by the SHA-256 of both translation units, the pass versions and the tier, so a
rebuild re-checks only what changed.

Statuses: ``pass`` (de-obfuscated text ships), ``fail`` (the passes broke it; raw ships), ``unproven`` (no
evidence either way; raw ships).
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import struct
from dataclasses import dataclass, field
from typing import Any, Callable

from sysvmatch.deobfuscate import ALL_PASSES, deobfuscate_shard_cpp, pass_set_version, shard_function_spans
from sysvmatch.elf_obj import compile_sysv_obj

TIERS = ("obj", "diff")
_EXCLUDED_SECTIONS = (".eh_frame", ".note", ".comment", ".llvm_addrsig")


def object_fingerprint(obj: bytes) -> tuple:
    """Allocated sections (bytes), their relocations and defined symbols, with names normalized."""
    shoff = struct.unpack_from("<Q", obj, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", obj, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", obj, shoff + i * shentsize) for i in range(shnum)]

    def cstr(base: int, off: int) -> str:
        end = obj.index(b"\0", base + off)
        return obj[base + off : end].decode("utf-8", "replace")

    shstr_off = secs[shstrndx][4]
    names = [cstr(shstr_off, s[0]) for s in secs]
    symtab_i = next((i for i, s in enumerate(secs) if s[1] == 2), None)
    syms: list[tuple[str, int, int, int, int]] = []  # name, info, shndx, value, size
    if symtab_i is not None:
        st = secs[symtab_i]
        str_off = secs[st[6]][4]
        for k in range(st[5] // 24):
            n, info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", obj, st[4] + k * 24)
            syms.append((cstr(str_off, n) if n else "", info, shndx, value, size))

    def norm(name: str) -> str:
        return re.sub(r"^__svm_va_", "svm_va_", name)

    def symkey(i: int) -> str:
        n, info, shndx, _v, _s = syms[i]
        if info & 0xF == 3:  # STT_SECTION
            return "section:" + (names[shndx] if shndx < len(names) else str(shndx))
        return norm(n)

    keep = {i for i, (s, nm) in enumerate(zip(secs, names))
            if s[2] & 0x2 and s[1] in (1, 8) and not nm.startswith(_EXCLUDED_SECTIONS)}
    out = []
    for i in sorted(keep, key=lambda j: names[j]):
        s = secs[i]
        data = obj[s[4] : s[4] + s[5]] if s[1] == 1 else s[5]
        relocs = []
        for r in secs:
            if r[1] == 4 and r[7] == i:  # SHT_RELA for this section
                for k in range(r[5] // 24):
                    off, rinfo, add = struct.unpack_from("<QQq", obj, r[4] + k * 24)
                    relocs.append((off, rinfo & 0xFFFFFFFF, symkey(rinfo >> 32), add))
        out.append((names[i], s[1], data, tuple(sorted(relocs))))
    defined = sorted((norm(n), names[shndx], v, sz) for n, info, shndx, v, sz in syms
                     if n and shndx in keep and info & 0xF in (1, 2))
    return tuple(out), tuple(defined)


def forward_declaration(lines: list[str], start: int) -> str:
    """`extern "C" ... svm_va_X(...);` from the definition header starting at `start`."""
    hdr = []
    for ln in lines[start:]:
        if "{" in ln:
            hdr.append(ln[: ln.index("{")])
            break
        hdr.append(ln)
    return " ".join(h.strip() for h in hdr).rstrip() + ";"


def function_unit(lines: list[str], spans: list[tuple[int, int, int]], va: int) -> str:
    """The translation unit that checks one function: every top-level line outside the shard's function bodies
    (the prologue, and declarations kept next to the function that needs them, such as `returns_twice` ones),
    declarations of the other functions, then the body."""
    body = next((lines[si : ej + 1] for v, si, ej in spans if v == va), None)
    if body is None:
        raise KeyError(f"0x{va:08x} is not defined in this shard")
    inside = bytearray(len(lines))
    for _v, si, ej in spans:
        inside[si : ej + 1] = b"\x01" * (ej + 1 - si)
    outside = [ln for i, ln in enumerate(lines) if not inside[i]]
    decls = [forward_declaration(lines, si) for v, si, _e in spans if v != va]
    return "\n".join(outside + decls + body) + "\n"


def function_text(lines: list[str], spans: list[tuple[int, int, int]], va: int) -> str:
    return next(("\n".join(lines[si : ej + 1]) for v, si, ej in spans if v == va), "")


class Checker:
    """Decides one function: (status, evidence, reason) for its raw and de-obfuscated translation units."""

    def __init__(self, tier: str = "obj", sandbox: Any = None):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        self.tier, self.sb = tier, sandbox
        self._raw_fp: dict[str, tuple | None] = {}  # raw unit -> fingerprint (None: does not compile)
        self._raw_diff: dict[str, Any] = {}

    def _fingerprint(self, tu: str) -> tuple | None:
        ok, obj, _e = compile_sysv_obj(tu)
        return object_fingerprint(obj) if ok else None

    def check(self, va: int, raw_tu: str, deob_tu: str) -> tuple[str, str, str]:
        if raw_tu not in self._raw_fp:
            self._raw_fp[raw_tu] = self._fingerprint(raw_tu)
        fp_r = self._raw_fp[raw_tu]
        ok_d, obj_d, err_d = compile_sysv_obj(deob_tu)
        if not ok_d:
            first = next((ln for ln in err_d.splitlines() if "error" in ln), err_d[:160])
            return ("fail" if fp_r is not None else "unproven"), "", f"does not compile: {first[:200]}"
        if fp_r is not None and fp_r == object_fingerprint(obj_d):
            return "pass", "obj_identical", ""
        if self.tier != "diff" or self.sb is None:
            return "unproven", "", "object code differs"
        out = self._diff(va, deob_tu)
        if out.verified:
            return "pass", "diff_sysv", ""
        if raw_tu not in self._raw_diff:
            self._raw_diff[raw_tu] = self._diff(va, raw_tu) if fp_r is not None else None
        raw = self._raw_diff[raw_tu]
        if raw is not None and raw.verified:
            return "fail", "", out.reason
        return "unproven", "", f"{out.reason} (raw body: {raw.reason if raw else 'does not compile'})"

    def _diff(self, va: int, tu: str):
        from sysvmatch import target as _T
        from sysvmatch.verify import Candidate, verify_single_function

        t = _T.get_target()
        conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
        row = conn.execute("SELECT size, size_bucket, subsystem FROM functions WHERE va = ?", (va,)).fetchone()
        conn.close()
        size, bucket, subsystem = row

        def build(src: str | None) -> bytes | None:
            ok, obj, _e = compile_sysv_obj(src if src is not None else tu)
            return obj if ok else None

        cand = Candidate(sym=f"svm_va_{va:08x}", source=tu, build=build, lifted=True)
        return verify_single_function(va, t.read(va, size) or b"", bucket, subsystem, t.elf_bytes, self.sb,
                                      candidate=cand, tier="deobf")


@dataclass
class Verdict:
    va: int
    status: str
    evidence: str = ""
    reason: str = ""
    quarantined: tuple[str, ...] = ()
    applied: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {"va": f"0x{self.va:08x}", "status": self.status, "evidence": self.evidence, "reason": self.reason,
                "quarantined": list(self.quarantined), "applied": list(self.applied)}


@dataclass
class GateResult:
    text: str
    stats: dict[str, int]
    verdicts: dict[int, Verdict]
    cache_updates: dict[str, dict] = field(default_factory=dict)


def _key(tier: str, raw_tu: str, cand_tu: str) -> str:
    h = hashlib.sha256()
    for part in (pass_set_version(), tier, raw_tu, cand_tu):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def gate_shard(raw_text: str, checker: Checker, cache: dict[str, dict] | None = None,
               sym_map: dict | None = None, struct_layouts: dict | None = None,
               direct_callee_map: dict | None = None, summaries: dict | None = None) -> GateResult:
    """De-obfuscate a shard, keeping the passes' output only for functions that pass `checker`."""
    cache = cache if cache is not None else {}
    updates: dict[str, dict] = {}
    kw = dict(sym_map=sym_map, struct_layouts=struct_layouts, direct_callee_map=direct_callee_map, summaries=summaries,
              memo={})  # the trials change one function's passes at a time

    def run(disabled: dict[int, frozenset[str]], applied: dict | None = None):
        txt, st = deobfuscate_shard_cpp(raw_text, disabled_by_va=disabled, applied_by_va=applied, **kw)
        ln = txt.splitlines()
        return txt, st, ln, shard_function_spans(ln)

    def check(va: int, raw_tu: str, cand_tu: str) -> dict:
        k = _key(checker.tier, raw_tu, cand_tu)
        if k in cache:
            return cache[k]
        if k not in updates:
            st, ev, why = checker.check(va, raw_tu, cand_tu)
            updates[k] = {"status": st, "evidence": ev, "reason": why}
        return updates[k]

    raw_lines = raw_text.splitlines()
    raw_spans = shard_function_spans(raw_lines)
    # Functions with exception landing pads ship raw: the check compiles without exceptions, where the landing
    # pads are dead code, so its evidence would not cover them.
    pinned = {va: ALL_PASSES for va, _s, _e in raw_spans if "SVM_EH_TRY" in function_text(raw_lines, raw_spans, va)}
    applied: dict[int, list[str]] = {}
    txt0, st0, l0, s0 = run(dict(pinned), applied)
    disabled: dict[int, frozenset[str]] = dict(pinned)
    verdicts: dict[int, Verdict] = {}
    for va, _si, _ej in raw_spans:
        raw_fn = function_text(raw_lines, raw_spans, va)
        if function_text(l0, s0, va) == raw_fn:
            continue
        raw_tu = function_unit(raw_lines, raw_spans, va)
        r = check(va, raw_tu, function_unit(l0, s0, va))
        quarantined: tuple[str, ...] = ()
        if r["status"] != "pass":
            app = applied.get(va, [])
            keep: list[str] = []
            best: dict | None = None
            for p in app:  # greedy forward selection, in pipeline order
                trial = keep + [p]
                _t, _s, l1, s1 = run({va: ALL_PASSES - frozenset(trial)})
                fn1 = function_text(l1, s1, va)
                if fn1 == raw_fn:
                    continue  # nothing to do without a pass that was left out
                r1 = check(va, raw_tu, function_unit(l1, s1, va))
                if r1["status"] == "pass":
                    keep, best = trial, r1
            if best is not None:
                quarantined = tuple(p for p in app if p not in keep)
                r = {**best, "reason": f"quarantined {', '.join(quarantined)} (all passes: {r['status']}, {r['reason']})"}
                disabled[va] = ALL_PASSES - frozenset(keep)
        if r["status"] != "pass":
            disabled[va] = ALL_PASSES
            quarantined = tuple(applied.get(va, []))
        verdicts[va] = Verdict(va, r["status"], r["evidence"], r["reason"], quarantined, tuple(applied.get(va, [])))

    # The final text differs from what was checked only in declarations (a fallback function may bring back an
    # original `__svm_va_X` declaration). Re-check passing functions against it, so what ships is what was checked.
    for _round in range(3):
        txt, st, lf, sf = run(disabled) if disabled else (txt0, st0, l0, s0)
        changed = False
        for va, v in verdicts.items():
            if v.status != "pass":
                assert function_text(lf, sf, va) == function_text(raw_lines, raw_spans, va), f"0x{va:08x} fallback"
                continue
            r = check(va, function_unit(raw_lines, raw_spans, va), function_unit(lf, sf, va))
            if r["status"] != "pass":
                verdicts[va] = Verdict(va, r["status"], r["evidence"], r["reason"], v.applied, v.applied)
                disabled[va] = ALL_PASSES
                changed = True
        if not changed:
            return GateResult(txt, st, verdicts, updates)
    raise RuntimeError("de-obfuscation gate did not settle")


def summarize(verdicts: list[Verdict]) -> dict:
    out: dict[str, Any] = {"pass": 0, "fail": 0, "unproven": 0, "by_evidence": {}, "quarantined": {}}
    for v in verdicts:
        out[v.status] += 1
        if v.status == "pass":
            out["by_evidence"][v.evidence] = out["by_evidence"].get(v.evidence, 0) + 1
            for p in v.quarantined:
                out["quarantined"][p] = out["quarantined"].get(p, 0) + 1
    out["functions"] = [v.to_json() for v in sorted(verdicts, key=lambda x: x.va) if v.status != "pass" or v.quarantined]
    return out


def make_checker(tier: str) -> tuple[Checker, Callable[[], None]]:
    """A checker for `tier`, and a function that releases its sandbox."""
    if tier == "diff":
        from sysvmatch.sandbox_client import SysvSandboxClient

        sb = SysvSandboxClient()
        sb.__enter__()
        return Checker("diff", sb), lambda: sb.__exit__(None, None, None)
    return Checker(tier), lambda: None
