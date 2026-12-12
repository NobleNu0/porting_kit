"""Source mutants of hand-written C++ for the mutation gate (rewrites have no lifter patterns to mutate).

One change per mutant, inside function bodies only (brace depth > 0, not preprocessor lines, not SVM_ macros):

* binary operators written with spaces around them: ``+``/``-``, ``*``->``+``, ``/``->``*``, ``<<``/``>>``,
  ``&``/``|``, ``^``->``&``, ``&&``/``||``, ``<``/``<=``, ``>``/``>=``, ``==``/``!=`` (template brackets and ``->``
  are never spaced, so they are left alone);
* integer literals ``n`` -> ``n + 1``;
* ``return E;`` -> ``return E + 1;`` for arithmetic-looking returns is not attempted (types vary); instead
  assignment statements (``x = ...;``, ``x += ...;``) are deleted one at a time.

Mutants that do not compile are discarded by the caller, not counted as killed.
"""
from __future__ import annotations

import re

_OPS = [
    (" + ", " - "), (" - ", " + "), (" * ", " + "), (" / ", " * "), (" << ", " >> "), (" >> ", " << "),
    (" & ", " | "), (" | ", " & "), (" ^ ", " & "), (" && ", " || "), (" || ", " && "),
    (" < ", " <= "), (" <= ", " < "), (" > ", " >= "), (" >= ", " > "), (" == ", " != "), (" != ", " == "),
]
_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])(0x[0-9a-fA-F]+|\d+)([uUlL]*)(?![A-Za-z0-9_.])")
_ASSIGN_RE = re.compile(r"^\s*[A-Za-z_][\w\[\]\.\->\s\*]*\s(?:[+\-*/|&^]?=)\s[^=].*;\s*$")
_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"')


def _code_mask(src: str) -> list[str]:
    """Per line, the text with strings and comments blanked and every character outside braces blanked."""
    out, depth = [], 0
    for ln in src.split("\n"):
        if ln.strip().startswith("#") or "SVM_" in ln:
            out.append(" " * len(ln))
            continue
        code = _STR_RE.sub(lambda m: "\0" * len(m.group(0)), ln)
        cut = code.find("//")
        if cut != -1:
            code = code[:cut] + " " * (len(code) - cut)
        chars = []
        for ch in code:
            if ch == "{":
                depth += 1
                chars.append(" ")
            elif ch == "}":
                depth = max(depth - 1, 0)
                chars.append(" ")
            else:
                chars.append(ch if depth > 0 else " ")
        out.append("".join(chars))
    return out


_FN_DEF_RE = re.compile(r"^[ \t]*(?:(?:static|inline|constexpr|\[\[[^\]]*\]\])\s+)*[\w:<>,\*&\s]+?\b(\w+)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{", re.M)


def function_scope(src: str, fn: str) -> set[int]:
    """Line indices of `fn`'s definition and of every function in `src` it calls, transitively."""
    defs: dict[str, tuple[int, int]] = {}
    for m in _FN_DEF_RE.finditer(src):
        depth, i = 0, m.end() - 1
        while i < len(src):
            depth += {"{": 1, "}": -1}.get(src[i], 0)
            if depth == 0:
                break
            i += 1
        defs.setdefault(m.group(1), (src.count("\n", 0, m.start()), src.count("\n", 0, i)))
    lines = src.split("\n")
    seen: set[str] = set()
    todo = [fn]
    while todo:
        name = todo.pop()
        if name in seen or name not in defs:
            continue
        seen.add(name)
        lo, hi = defs[name]
        body = "\n".join(lines[lo : hi + 1])
        todo += [o for o in defs if o not in seen and re.search(rf"\b{re.escape(o)}\s*\(", body)]
    out: set[int] = set()
    for name in seen:
        lo, hi = defs[name]
        out.update(range(lo, hi + 1))
    return out


def adapter_function(src: str, va: int) -> str | None:
    """Name of the function SVM_REWRITE binds to svm_va_<va> in `src`."""
    m = re.search(rf"SVM_REWRITE(?:_N)?\(\s*0*{va:x}\s*,\s*([\w:]+)", src, re.I)
    return m.group(1).split("::")[-1] if m else None


def source_mutants(src: str, limit: int = 60, scope: set[int] | None = None) -> list[tuple[str, str]]:
    """Mutants of `src`; with `scope`, only of those line indices."""
    lines = src.split("\n")
    masks = _code_mask(src)
    muts: list[tuple[str, str]] = []

    def emit(name: str, i: int, new_line: str) -> None:
        if new_line != lines[i] and len(muts) < limit:
            muts.append((name, "\n".join(lines[:i] + [new_line] + lines[i + 1 :])))

    for i, (ln, masked) in enumerate(zip(lines, masks)):
        if not masked.strip() or (scope is not None and i not in scope):
            continue
        for a, b in _OPS:
            pos = masked.find(a)
            while pos != -1:
                emit(f"L{i + 1}:{a.strip()}->{b.strip()}@{pos}", i, ln[:pos] + b + ln[pos + len(a):])
                pos = masked.find(a, pos + 1)
        for m in _INT_RE.finditer(masked):
            emit(f"L{i + 1}:{m.group(1)}+1@{m.start()}", i, ln[: m.start()] + f"({m.group(0)} + 1)" + ln[m.end():])
        stmt = masked.strip()
        if _ASSIGN_RE.match(masked) and not stmt.startswith(("return", "const ", "auto ", "static ")) and stmt == ln.strip():
            emit(f"L{i + 1}:delete", i, ln[: len(ln) - len(ln.lstrip())] + ";")
    return muts
