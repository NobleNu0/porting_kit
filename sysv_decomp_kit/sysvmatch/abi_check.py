"""Return-kind agreement between definitions, call sites and the ABI index (roadmap 3.2).

Lifted code returns `uint64_t` (rax), `__m128` (xmm0), `svm::RetXmm2` (xmm0:xmm1) or `svm::Ret128` (rax:rdx). A
caller that declares a callee with one kind and a definition with another read the wrong register. The lifter
takes every kind from the ABI index (sysvmatch.abi_index), so fresh lifts agree by construction; this module finds
the disagreements that remain (shards lifted before the index, hand-written bodies) for the builders' risk ledger.
"""
from __future__ import annotations

import re
from typing import Iterable

KIND_TYPES = {"i64": "uint64_t", "xmm": "__m128", "xmm2": "svm::RetXmm2", "i128": "svm::Ret128"}
CALLEE_DECL_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+__svm_va_([0-9a-fA-F]{8})\s*\(')


def index_compatible(kind: str | None, ret_type: str) -> bool:
    """A definition returning `ret_type` serves callers that read what the index says (`kind`)."""
    if kind == "i128":
        return ret_type == "svm::Ret128"
    if kind == "xmm2":
        return ret_type == "svm::RetXmm2"
    if kind == "xmm":
        return ret_type in ("__m128", "svm::RetXmm2")
    return True


def caller_compatible(def_rt: str, expected: Iterable[str] | None) -> bool:
    """Every call site's declared return type reads a register the definition writes."""
    live = {e for e in (expected or ()) if e != "void"}
    if not live:
        return True
    if def_rt == "uint64_t":
        return all(e == "uint64_t" for e in live)
    if def_rt == "__m128":
        return all(e == "__m128" for e in live)
    if def_rt == "svm::Ret128":
        return all(e in ("svm::Ret128", "uint64_t") for e in live)
    if def_rt == "svm::RetXmm2":
        return all(e in ("svm::RetXmm2", "__m128") for e in live)
    return all(e == def_rt for e in live)


def expected_return_types(texts: Iterable[str]) -> dict[int, set[str]]:
    """Callee VA -> the return types its call sites declare."""
    out: dict[int, set[str]] = {}
    for txt in texts:
        for rt, hva in CALLEE_DECL_RE.findall(txt):
            out.setdefault(int(hva, 16), set()).add(rt)
    return out


def return_kind_risks(definitions: dict[int, str], expected: dict[int, set[str]],
                      index: dict[int, str] | None = None) -> dict[int, list[str]]:
    """VA -> disagreements (`abi_ret:<index kind>!=<type>`, `caller_ret:[<declared>]!=<type>`), for the risk ledger."""
    out: dict[int, list[str]] = {}
    for va, rt in definitions.items():
        if index is not None and not index_compatible(index.get(va, "i64"), rt):
            out.setdefault(va, []).append(f"abi_ret:{index.get(va, 'i64')}!={rt}")
        if not caller_compatible(rt, expected.get(va)):
            out.setdefault(va, []).append(f"caller_ret:{sorted(expected.get(va) or [])}!={rt}")
    return out


def load_index_kinds(path) -> dict[int, str] | None:
    """VA -> return kind from an abi_signatures.json (every unlisted function is i64); None without an index."""
    import json
    from pathlib import Path

    if path is None or not Path(path).exists():
        return None
    sigs = json.loads(Path(path).read_text(encoding="utf-8")).get("sigs", {})
    return {int(k, 16): v.get("r", "i64") for k, v in sigs.items()}
