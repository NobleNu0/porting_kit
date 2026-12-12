"""The dispatch manifest: which native symbol stands in for each function of the original binary.

A corpus build writes it (`<build>/dispatch.json`); a linker-side tool reads it to route each original address
to its replacement, instead of recomputing that choice from the index. One format for both front ends:

    {"version": 1,
     "binary_sha256": "<hex>",          # the original binary the addresses belong to; "" if unknown
     "arch": "x86_64",                  # what the symbols were compiled for
     "deobfuscated": false,             # the bodies went through the de-obfuscation passes
     "functions": [{"addr": "0x00001190", "symbol": "sub_00001190", "body": "lifted"},
                   {"addr": "0x000012e0", "symbol": "camera_update", "body": "rewritten", "group": "camera"},
                   {"addr": "0x00001400", "symbol": "", "body": "trap"}]}

`body` is one of BODY_KINDS (`lifted`, `deobfuscated`, `rewritten`) or `trap`: the build has no body for the
function, and calling it must fail loudly. Addresses are image-relative or absolute as the front end indexes
them; entries are sorted by address and unique.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from liftcore.tiers import BODY_KINDS

VERSION = 1
DISPATCH_BODIES = (*BODY_KINDS, "trap")


class DispatchError(ValueError):
    pass


@dataclass(frozen=True)
class DispatchEntry:
    addr: int
    symbol: str
    body: str = "lifted"
    group: str = ""

    def __post_init__(self) -> None:
        if self.body not in DISPATCH_BODIES:
            raise DispatchError(f"0x{self.addr:08x}: unknown body kind {self.body!r}")
        if self.body != "trap" and not self.symbol:
            raise DispatchError(f"0x{self.addr:08x}: a {self.body} body needs a symbol")

    def to_json(self) -> dict[str, str]:
        row = {"addr": f"0x{self.addr:08x}", "symbol": self.symbol, "body": self.body}
        if self.group:
            row["group"] = self.group
        return row


@dataclass(frozen=True)
class DispatchManifest:
    entries: tuple[DispatchEntry, ...]
    binary_sha256: str = ""
    arch: str = ""
    deobfuscated: bool = False

    def by_addr(self) -> dict[int, DispatchEntry]:
        return {e.addr: e for e in self.entries}


def _ordered(entries: Iterable[DispatchEntry]) -> tuple[DispatchEntry, ...]:
    out = tuple(sorted(entries, key=lambda e: e.addr))
    for a, b in zip(out, out[1:]):
        if a.addr == b.addr:
            raise DispatchError(f"0x{a.addr:08x} is listed twice")
    return out


def dispatch_text(m: DispatchManifest) -> str:
    """The manifest as JSON, one function per line: deterministic for the same input."""
    head = json.dumps({"version": VERSION, "binary_sha256": m.binary_sha256, "arch": m.arch,
                       "deobfuscated": m.deobfuscated})
    rows = ",\n".join(" " + json.dumps(e.to_json()) for e in _ordered(m.entries))
    return head[:-1] + ',\n "functions": [\n' + rows + ("\n" if rows else "") + " ]}\n"


def write_dispatch(path: Path, m: DispatchManifest) -> None:
    """Writes atomically; leaves the file untouched (and its mtime) when the content is the same."""
    text = dispatch_text(m)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_dispatch(path: Path, *, binary_sha256: str = "") -> DispatchManifest:
    """Reads and checks a manifest. With binary_sha256, refuses one written for another binary."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("version") != VERSION:
        raise DispatchError(f"{path}: not a version {VERSION} dispatch manifest")
    want, have = binary_sha256.lower(), str(doc.get("binary_sha256") or "").lower()
    if want and have and want != have:
        raise DispatchError(f"{path}: written for binary {have}, not {want}")
    try:
        entries = [DispatchEntry(int(r["addr"], 16), str(r.get("symbol") or ""), str(r.get("body") or "lifted"),
                                 str(r.get("group") or "")) for r in doc.get("functions") or []]
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, DispatchError):
            raise
        raise DispatchError(f"{path}: malformed function entry ({e})") from e
    return DispatchManifest(_ordered(entries), have, str(doc.get("arch") or ""), bool(doc.get("deobfuscated")))
