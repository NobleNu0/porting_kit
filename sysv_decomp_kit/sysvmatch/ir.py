"""A statement-level IR for lifted functions (roadmap 2.4).

`parse_function` turns one lifted function (the lifter's output, or a de-obfuscated version of it) into a tree of
statements; `print_function` turns it back into C++. Each parsed node keeps its exact source text and the
signature of its fields at parse time: a node nobody changed prints its source verbatim (re-indented if a pass
moved it), so print(parse(text)) == text, and a changed node prints in canonical form. A statement the parser does
not understand, or one whose canonical form would not reproduce it, becomes a `raw` node, which every analysis
treats as reading and writing everything.

Kinds: `label` (name), `goto` (target), `branch` (cond, target: `if (c) goto L;`), `return` (expr, prefix),
`assign` (dst, op, expr), `store` (ty, addr, value: `svm::wr<T>(a, v);`), `expr` (expr), `decl` (text),
`comment`, `blank`, `raw` (text), and the compound kinds `line` (several statements on one line), `block`
(`{ ... }`), `if` (cond, body, orelse), `dowhile` (cond, body), `switch` (expr, body of `case` nodes) and `case`
(value, body).

Analyses: `Function.locals`, `defs`/`uses` (over the function's locals plus `mem` for memory), `label_refs`,
`flat` (top-level statements in execution order, blocks and lines expanded), `successors` and `liveness`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

INDENT = "    "
FUNC_HDR_RE = re.compile(r'extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?([A-Za-z0-9_:]+)\s+svm_va_([0-9a-fA-F]{8})\s*\(')
LABEL_RE = re.compile(r"^(L_[0-9A-Fa-f]+):;$")
GOTO_RE = re.compile(r"^goto\s+(L_[0-9A-Fa-f]+);$")
GOTO_ANY_RE = re.compile(r"\bgoto\s+(L_[0-9A-Fa-f]+)\s*;")
RETURN_RE = re.compile(r"^((?:SVM_MUSTTAIL\s+)?)return(?:\s+(.*))?;$", re.S)
STORE_RE = re.compile(r"^svm::wr<([^<>]+(?:<[^<>]*>)?)>\((.*)\);$", re.S)
ASSIGN_RE = re.compile(r"^([A-Za-z_]\w*(?:\[[^\]]*\])?(?:\.[A-Za-z_]\w*)*)\s*(=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=)(?!=)\s*(.*);$", re.S)
DECL_RE = re.compile(
    r"^(?:alignas\(\d+\)\s+|static\s+|constexpr\s+|const\s+|volatile\s+)*"
    r"(?:u?int(?:8|16|32|64)_t|bool|float|double|char|unsigned(?:\s+(?:int|char|long))?|int|long|size_t|uintptr_t|"
    r"intptr_t|__int128|unsigned\s+__int128|__m128i?|__m128d|__m256i?|auto|svm::[A-Za-z_][\w:]*)\b[\s*&]*"
    r"(?:const\s+)?[A-Za-z_]\w*\s*(?:[=\[{;,(]|$)", re.S)
CALL_RE = re.compile(
    r"\b__svm_va_[0-9a-fA-F]{8}\b|\bsvm_va_[0-9a-fA-F]{8}\b|reinterpret_cast<[^>]*\(\s*(?:SVM_SYSV_ABI\s*)?\*\s*\)|"
    r"\bsvm::atomic_|\bsvm::call|\bSVM_LIFT_FAULT\b|\b__builtin_trap\b|\b__asm__\b|\basm\b|\bsvm::wr\b|"
    r"\bsvm::(?:rep_|cpuid|rdtsc|syscall|fs_base|xgetbv)|\bSVM_EH_|\bthrow\b|\b__builtin_(?:memcpy|memset|alloca)")
MEM_READ_RE = re.compile(r"\bsvm::rd\b|\bsvm::rd_|\bstk\b|\bstk\[")
IDENT_RE = re.compile(r"(?<![\w.])(?<!::)(?<!->)[A-Za-z_]\w*")
INC_RE = re.compile(r"(\+\+|--)\s*([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*(\+\+|--)")
TERMINAL_EXPR_RE = re.compile(r"^(?:SVM_LIFT_FAULT\(|__builtin_trap\(|__builtin_unreachable\()")
FLAGS = ("fl_cf", "fl_zf", "fl_sf", "fl_of", "fl_pf")
MEM = "mem"
# Each YMM register is its own variable for dataflow: `ymm[3]` is `ymm_3`; an index that is not a literal is all.
YMM_VARS = tuple(f"ymm_{i}" for i in range(16))
_YMM_LIT_RE = re.compile(r"\bymm\[(\d+)\]")
VOID_USE_RE = re.compile(r"^\(void\)\s*\w+$|^static_cast<void>\(\w+\)$")
YMM_CLOBBER_RE = re.compile(r"^for \(int _zi = (\d+); _zi < 16; \+\+_zi\) ymm\[_zi\] = svm::Ymm\{\};$")
# The lifter's machine state: always variables, declared or not (a hand-written body may omit the prologue).
MACHINE_STATE = frozenset({"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12",
                           "r13", "r14", "r15", "ymm", "stk", "fl_df", *FLAGS})


# ---- lexical helpers -------------------------------------------------------------------------------------------
def _scan(text: str) -> Iterator[tuple[int, str, int]]:
    """(index, char, depth before the char) for characters outside string/char literals and comments."""
    depth, i, n = 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if text.startswith("//", i):
            return
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c in "([{":
            yield i, c, depth
            depth += 1
        elif c in ")]}":
            depth -= 1
            yield i, c, depth
        else:
            yield i, c, depth
        i += 1


def balance(text: str) -> int:
    d = 0
    for _i, c, _d in _scan(text):
        d += 1 if c in "([{" else -1 if c in ")]}" else 0
    return d


def split_comment(text: str) -> tuple[str, str]:
    """(code, trailing comment with the whitespace before it) for one line."""
    last = len(text.rstrip())
    end = 0
    for i, _c, _d in _scan(text):
        end = i + 1
    rest = text[end:]
    m = re.search(r"\s*(//.*|/\*.*\*/\s*)$", rest) if rest.strip() else None
    if m:
        cut = end + m.start()
        while cut > 0 and text[cut - 1] in " \t":
            cut -= 1
        return text[:cut], text[cut:]
    return text[:last], text[last:]


def split_top(text: str, sep: str = ";") -> list[str]:
    """Top-level statements (sep=';', each keeping its ';' or closing '}') or list items (sep=',')."""
    out, start = [], 0
    stripped_start = lambda k: text[k:].lstrip()  # noqa: E731
    for i, c, d in _scan(text):
        if d != 0:
            continue
        if c == sep:
            out.append(text[start : i + (1 if sep == ";" else 0)])
            start = i + 1
        elif sep == ";" and c == "}" and stripped_start(start).startswith("{"):
            out.append(text[start : i + 1])
            start = i + 1
    tail = text[start:]
    if tail.strip():
        out.append(tail)
    return [s.strip() if sep == ";" else s for s in out if s.strip()]


def idents(text: str) -> set[str]:
    return set(IDENT_RE.findall(re.sub(r"\b\d\w*", " ", text)))


# ---- nodes -----------------------------------------------------------------------------------------------------
COMPOUND = ("line", "block", "if", "dowhile", "switch", "case")


@dataclass(eq=False)
class Node:
    kind: str
    a: dict[str, Any] = field(default_factory=dict)
    body: list["Node"] | None = None
    orelse: list["Node"] | None = None
    trail: str = ""  # exact text after the statement on its line (a comment, with the spaces before it)
    indent: str = ""  # absolute indentation of the node's first line (inline nodes: unused)
    va: int | None = None  # the instruction that produced it, when the lifter says so
    src: str | None = None  # exact source, first line without its indentation
    src_indent: str = ""
    sig0: tuple | None = None

    def sig(self) -> tuple:
        return (self.kind, tuple(sorted((k, v) for k, v in self.a.items() if not k.startswith("_"))), self.trail,
                None if self.body is None else tuple(c.sig() for c in self.body),
                None if self.orelse is None else tuple(c.sig() for c in self.orelse))

    def walk(self) -> Iterator["Node"]:
        yield self
        for c in self.body or ():
            yield from c.walk()
        for c in self.orelse or ():
            yield from c.walk()

    def text_fields(self) -> list[str]:
        """The expression text this node carries (not comments)."""
        k, a = self.kind, self.a
        if k == "assign":
            return [a["dst"], a["expr"]]
        if k == "store":
            return [a["addr"], a["value"]]
        if k in ("expr", "return"):
            return [a.get("expr", "")]
        if k in ("branch", "if", "dowhile"):
            return [a["cond"]]
        if k == "switch":
            return [a["expr"]]
        if k in ("decl", "raw"):
            return [a["text"]]
        return []

    def is_simple(self) -> bool:
        return self.kind not in COMPOUND

    def copy(self) -> "Node":
        n = Node(self.kind, dict(self.a), None if self.body is None else [c.copy() for c in self.body],
                 None if self.orelse is None else [c.copy() for c in self.orelse], self.trail, self.indent, self.va,
                 self.src, self.src_indent, self.sig0)
        return n


def node(kind: str, indent: str = "", **a: Any) -> Node:
    """A new node (no source: it prints in canonical form)."""
    body = a.pop("body", None)
    orelse = a.pop("orelse", None)
    return Node(kind, a, body, orelse, indent=indent)


def shift(nodes: Iterable[Node], extra: str) -> None:
    """Indents nodes (and everything inside them) by `extra`."""
    for n in nodes:
        for m in n.walk():
            m.indent += extra


def unshift(nodes: Iterable[Node], width: int) -> None:
    for n in nodes:
        for m in n.walk():
            if m.indent.startswith(" " * width):
                m.indent = m.indent[width:]


# ---- printing ---------------------------------------------------------------------------------------------------
def _reindent(src: str, old: str, new: str) -> str:
    if old == new:
        return src
    lines = src.split("\n")
    for i in range(1, len(lines)):
        if lines[i].startswith(old):
            lines[i] = new + lines[i][len(old):]
        elif lines[i].strip() == "":
            pass
        else:
            lines[i] = (new + lines[i].lstrip()) if len(new) > len(old) else lines[i]
    return "\n".join(lines)


def inline(n: Node) -> str:
    """One statement as single-line text (no indentation)."""
    if n.src is not None and n.sig() == n.sig0 and "\n" not in n.src:
        return n.src
    k, a = n.kind, n.a
    if k == "label":
        s = f"{a['name']}:;"
    elif k == "goto":
        s = f"goto {a['target']};"
    elif k == "branch":
        s = f"if ({a['cond']}) goto {a['target']};"
    elif k == "return":
        s = f"{a.get('prefix', '')}return {a['expr']};" if a.get("expr") else f"{a.get('prefix', '')}return;"
    elif k == "assign":
        s = f"{a['dst']} {a['op']} {a['expr']};"
    elif k == "store":
        s = f"svm::wr<{a['ty']}>({a['addr']}, {a['value']});"
    elif k == "expr":
        s = f"{a['expr']};"
    elif k == "decl":
        s = f"{a['text']};"
    elif k in ("raw", "comment"):
        s = a["text"].replace("\n", " ")
    elif k == "blank":
        s = ""
    elif k == "line":
        s = " ".join(inline(c) for c in n.body or [])
    elif k == "block":
        s = "{ " + " ".join(inline(c) for c in n.body or []) + " }"
    elif k == "case":
        s = f"{a['value']}: " + " ".join(inline(c) for c in n.body or [])
    else:
        s = "\n".join(emit(n))
    return s + n.trail


def emit(n: Node) -> list[str]:
    """The node's lines, indented."""
    if n.src is not None and n.sig() == n.sig0:
        return (n.indent + _reindent(n.src, n.src_indent, n.indent)).split("\n")
    k, a, ind = n.kind, n.a, n.indent
    if k == "blank":
        return [""]
    if k == "label":
        return [ind + inline(n)]
    if k == "raw" and "\n" in a["text"]:
        return (ind + a["text"] + n.trail).split("\n")
    if k == "block" and not a.get("oneline"):
        kids = n.body or []
        if not kids:
            return [ind + "{ }" + n.trail]
        first = [c for c in kids if c.a.get("_line0")] or kids[:1]
        last = [c for c in kids if c.a.get("_lastline") and not any(c is x for x in first)]
        out = [ind + "{ " + " ".join(inline(c) for c in first)]
        for c in kids:
            if any(c is x for x in first) or any(c is x for x in last):
                continue
            out.extend(emit(c) if c.kind in ("if", "dowhile", "switch") else [ind + "  " + inline(c)])
        if last:
            return out + [ind + "  " + " ".join(inline(c) for c in last) + " }" + n.trail]
        return out + [ind + "}" + n.trail]
    if k == "if":
        out = [f"{ind}if ({a['cond']}) {{"]
        for c in n.body or []:
            out.extend(emit(c))
        if n.orelse is not None:
            out.append(f"{ind}}} else {{")
            for c in n.orelse:
                out.extend(emit(c))
        return out + [ind + "}" + n.trail]
    if k == "dowhile":
        out = [f"{ind}do {{"]
        for c in n.body or []:
            out.extend(emit(c))
        return out + [f"{ind}}} while ({a['cond']});" + n.trail]
    if k == "switch":
        out = [f"{ind}switch ({a['expr']}) {{"]
        for c in n.body or []:
            out.extend(emit(c))
        return out + [ind + "}" + n.trail]
    return [ind + inline(n)]


# ---- parsing ----------------------------------------------------------------------------------------------------
def _simple(text: str) -> Node:
    """One statement (no leading indentation, with its ';' or closing '}')."""
    t = text.strip()
    if t.startswith("{") and t.endswith("}") and balance(t) == 0:
        inner = t[1:-1].strip()
        kids = [_simple(s) for s in split_top(inner)]
        n = Node("block", {"oneline": True}, kids)
        return _seal_inline(n, t)
    if m := LABEL_RE.match(t):
        return _seal_inline(Node("label", {"name": m.group(1)}), t)
    if m := GOTO_RE.match(t):
        return _seal_inline(Node("goto", {"target": m.group(1)}), t)
    if t.startswith("if (") and t.endswith(";"):
        m = re.match(r"^if \((.*)\) goto (L_[0-9A-Fa-f]+);$", t, re.S)
        if m and balance(m.group(1)) == 0 and _parens_close_at_end(m.group(1)):
            return _seal_inline(Node("branch", {"cond": m.group(1), "target": m.group(2)}), t)
        return _seal_inline(Node("raw", {"text": t}), t)
    if m := RETURN_RE.match(t):
        return _seal_inline(Node("return", {"expr": (m.group(2) or "").strip(), "prefix": m.group(1)}), t)
    if t.startswith(("for ", "for(", "while ", "while(", "switch ", "do ", "case ", "default:", "else", "SVM_EH_TRY")):
        return _seal_inline(Node("raw", {"text": t}), t)
    if m := STORE_RE.match(t):
        args = split_top(m.group(2), ",")
        if len(args) == 2:
            return _seal_inline(Node("store", {"ty": m.group(1), "addr": args[0].strip(), "value": args[1].strip()}), t)
    if DECL_RE.match(t) and t.endswith(";"):
        return _seal_inline(Node("decl", {"text": t[:-1]}), t)
    if m := ASSIGN_RE.match(t):
        return _seal_inline(Node("assign", {"dst": m.group(1), "op": m.group(2), "expr": m.group(3).strip()}), t)
    if t.endswith(";") and balance(t) == 0:
        return _seal_inline(Node("expr", {"expr": t[:-1].rstrip()}), t)
    return _seal_inline(Node("raw", {"text": t}), t)


def _parens_close_at_end(cond: str) -> bool:
    """`if (A) || (B) goto` would match `if \\((.*)\\)` with cond `A) || (B`: reject conds that close early."""
    d = 0
    for _i, c, _d in _scan(cond):
        d += 1 if c in "([{" else -1 if c in ")]}" else 0
        if d < 0:
            return False
    return d == 0


def _seal_inline(n: Node, src: str) -> Node:
    n.src, n.sig0 = src, n.sig()
    if inline(_unsealed(n)) != src:
        if n.kind == "raw":
            return n
        raw = Node("raw", {"text": src})
        raw.src, raw.sig0 = src, raw.sig()
        return raw
    return n


def _unsealed(n: Node) -> Node:
    m = n.copy()
    m.src = None
    return m


def _seal(n: Node, lines: list[str], i0: int, i1: int, indent: str) -> Node:
    """Records the exact source of a whole-line node (lines i0..i1); falls back to raw if canonical differs."""
    src_lines = lines[i0 : i1 + 1]
    src = "\n".join([src_lines[0][len(indent):]] + src_lines[1:])
    n.indent, n.src, n.src_indent = indent, src, indent
    n.sig0 = n.sig()
    if "\n".join(emit(_unsealed(n))) != "\n".join(src_lines):
        if n.kind in COMPOUND and n.kind not in ("line",):
            return n  # compound nodes keep their parsed children; verbatim printing still holds until changed
        raw = Node("raw", {"text": src}, indent=indent)
        raw.src, raw.src_indent, raw.sig0 = src, indent, raw.sig()
        return raw
    return n


def _leading(s: str) -> str:
    return s[: len(s) - len(s.lstrip())]


def _parse_seq(lines: list[str], i: int, end: int, vas: dict[int, int] | None) -> tuple[list[Node], int]:
    out: list[Node] = []
    while i < end:
        ln = lines[i]
        s = ln.strip()
        ind = _leading(ln)
        va = vas.get(i) if vas else None
        if s.startswith("}") or (s.endswith("}") and balance(s) < 0):
            return out, i  # the enclosing construct's closing line (possibly `stmts; }`)
        if not s:
            n = Node("blank")
            n.src, n.sig0, n.indent, n.src_indent = ln[len(ind):], ("blank",), ind, ind
            n.sig0 = n.sig()
            out.append(n)
            i += 1
            continue
        if s.startswith("//") or (s.startswith("/*") and s.endswith("*/")):
            out.append(_seal(Node("comment", {"text": s}), lines, i, i, ind))
            i += 1
            continue
        m_if = re.match(r"^if \((.*)\) \{$", s)
        if m_if and _parens_close_at_end(m_if.group(1)):
            body, j = _parse_seq(lines, i + 1, end, vas)
            orelse = None
            if j < end and lines[j].strip() == "} else {":
                orelse, j = _parse_seq(lines, j + 1, end, vas)
            if j < end and lines[j].strip() == "}":
                out.append(_seal(Node("if", {"cond": m_if.group(1)}, body, orelse, va=va), lines, i, j, ind))
                i = j + 1
                continue
        if s == "do {":
            body, j = _parse_seq(lines, i + 1, end, vas)
            m_w = re.match(r"^\} while \((.*)\);(.*)$", lines[j].strip()) if j < end else None
            if m_w and not m_w.group(2):
                out.append(_seal(Node("dowhile", {"cond": m_w.group(1)}, body, va=va), lines, i, j, ind))
                i = j + 1
                continue
        m_sw = re.match(r"^switch \((.*)\) \{$", s)
        if m_sw:
            cases, j = [], i + 1
            while j < end and not lines[j].strip().startswith("}"):
                cs = lines[j].strip()
                m_c = re.match(r"^(case [^:]+|default):\s*(.*)$", cs)
                if not m_c:
                    break
                kids = [_simple(x) for x in split_top(m_c.group(2))]
                c = Node("case", {"value": m_c.group(1)}, kids, va=vas.get(j) if vas else None)
                cases.append(_seal(c, lines, j, j, _leading(lines[j])))
                j += 1
            if j < end and lines[j].strip() == "}":
                out.append(_seal(Node("switch", {"expr": m_sw.group(1)}, cases, va=va), lines, i, j, ind))
                i = j + 1
                continue
        if s.startswith("{") and balance(s) > 0 and balance(s) == 1:
            first = [_simple(x) for x in split_top(s[1:])]
            for c in first:
                c.a["_line0"] = True
            rest, j = _parse_seq(lines, i + 1, end, vas)
            closing = lines[j].strip() if j < end else ""
            last: list[Node] = []
            if closing != "}" and closing.endswith("}") and balance(closing) == -1:
                last = [_simple(x) for x in split_top(closing[:-1].rstrip())]
                for c in last:
                    c.a["_lastline"] = True
                closing = "}"
            if closing == "}":
                out.append(_seal(Node("block", {"oneline": False}, first + rest + last, va=va), lines, i, j, ind))
                i = j + 1
                continue
        if balance(s) != 0:  # a statement spanning lines (or something unexpected): raw until it balances
            j, d = i, balance(s)
            while d > 0 and j + 1 < end:
                j += 1
                d += balance(lines[j])
            if d != 0 or j == i:
                j = i
            src = "\n".join([ln[len(ind):]] + lines[i + 1 : j + 1])
            raw = Node("raw", {"text": src}, indent=ind, va=va)
            raw.src, raw.src_indent, raw.sig0 = src, ind, raw.sig()
            out.append(raw)
            i = j + 1
            continue
        code, trail = split_comment(s)
        stmts = split_top(code)
        if len(stmts) == 1:
            n = _simple(stmts[0])
            n.trail = trail
        else:
            n = Node("line", {}, [_simple(x) for x in stmts], trail=trail)
        n.va = va
        out.append(_seal(n, lines, i, i, ind))
        i += 1
    return out, i


@dataclass(eq=False)
class Function:
    preamble: list[str]
    header: list[str]
    body: list[Node]
    postamble: list[str]
    va: int | None = None
    ret_type: str = "uint64_t"
    _locals: frozenset[str] | None = None

    @property
    def params(self) -> list[str]:
        sig = " ".join(self.header)
        p0, p1 = sig.find("("), sig.rfind(")")
        out = []
        for part in split_top(sig[p0 + 1 : p1], ","):
            ids = IDENT_RE.findall(part)
            if ids and part.strip() != "void":
                out.append(ids[-1])
        return out

    @property
    def locals(self) -> frozenset[str]:
        if self._locals is None:
            names = set(self.params) | MACHINE_STATE
            for n in self.walk():
                if n.kind == "decl":
                    names |= decl_names(n.a["text"])
                elif n.kind == "assign":
                    names.add(_base(n.a["dst"]))
            if "ymm" in names:
                names |= set(YMM_VARS)
            self._locals = frozenset(names)
        return self._locals

    def invalidate(self) -> None:
        self._locals = None

    def walk(self) -> Iterator[Node]:
        for n in self.body:
            yield from n.walk()

    def copy(self) -> "Function":
        return Function(list(self.preamble), list(self.header), [n.copy() for n in self.body], list(self.postamble),
                        self.va, self.ret_type)


def decl_names(text: str) -> set[str]:
    names = set()
    parts = split_top(text, ",")
    for k, part in enumerate(parts):
        head = re.split(r"[=\[{(]", part, maxsplit=1)[0]
        ids = IDENT_RE.findall(head)
        if ids:
            names.add(ids[-1] if k == 0 else ids[0])
    return names


def parse_function(text: str, line_vas: dict[int, int] | None = None) -> Function:
    """Parses one function unit (anything before the svm_va_X definition is kept as preamble). `line_vas` maps
    line numbers to the instruction that produced the line (provenance from the lifter)."""
    lines = text.split("\n")
    h0 = next((i for i, ln in enumerate(lines) if FUNC_HDR_RE.match(ln) and _is_definition(lines, i)), None)
    if h0 is None:
        return Function(lines, [], [], [])
    if "{" in lines[h0] and balance(lines[h0]) == 0:  # a whole definition on one line: nothing to analyse
        return Function(lines[:h0], [lines[h0]], [], lines[h0 + 1 :], int(FUNC_HDR_RE.match(lines[h0]).group(2), 16))
    h1 = h0
    while h1 < len(lines) and not lines[h1].rstrip().endswith("{"):
        h1 += 1
    e = next((k for k in range(len(lines) - 1, h1, -1) if lines[k].startswith("}")), len(lines))
    m = FUNC_HDR_RE.match(lines[h0])
    body, j = _parse_seq(lines, h1 + 1, e, line_vas)
    if j != e:  # an unmatched closing brace inside the body: keep the rest raw
        src = "\n".join(lines[j:e])
        raw = Node("raw", {"text": src})
        raw.src, raw.sig0 = src, raw.sig()
        body.append(raw)
    return Function(lines[:h0], lines[h0 : h1 + 1], body, lines[e:], int(m.group(2), 16), m.group(1))


def _is_definition(lines: list[str], start: int) -> bool:
    for k in range(start, min(len(lines), start + 14)):
        s = lines[k].strip()
        if "{" in s:
            return True
        if s.endswith(";"):
            return False
    return False


def print_function(f: Function) -> str:
    out = list(f.preamble) + list(f.header)
    for n in f.body:
        out.extend(emit(n))
    return "\n".join(out + list(f.postamble))


# ---- analyses ---------------------------------------------------------------------------------------------------
def _base(dst: str) -> str:
    return re.match(r"[A-Za-z_]\w*", dst).group(0)


def is_impure(text: str) -> bool:
    return bool(CALL_RE.search(text) or INC_RE.search(text))


def reads_memory(text: str) -> bool:
    return bool(MEM_READ_RE.search(text) or CALL_RE.search(text))


def vars_in(text: str, local: frozenset[str]) -> set[str]:
    """The locals an expression mentions, each YMM register separately."""
    v = idents(_YMM_LIT_RE.sub(lambda m: f"ymm_{m.group(1)}", text))
    if "ymm" in v:
        v |= set(YMM_VARS)
    return (v - {"ymm"}) & local


def dst_vars(dst: str, op: str, local: frozenset[str]) -> tuple[set[str], bool]:
    """The variables an assignment target writes, and whether it writes all of them (a kill)."""
    if re.fullmatch(r"[A-Za-z_]\w*", dst):
        return ({dst} & local), op == "="
    m = re.fullmatch(r"ymm\[(\d+)\](\.\w+(?:\[\d+\])?)?", dst)
    if m and "ymm" in local:
        return {f"ymm_{m.group(1)}"}, m.group(2) is None and op == "="
    base = _base(dst)
    if base == "ymm":
        return vars_in(dst, local), False
    return ({base} & local), False


def defs_uses(n: Node, local: frozenset[str]) -> tuple[set[str], set[str]]:
    """Variables a simple node writes and reads (compound nodes: the union of their parts, writes as may-writes)."""
    k, a = n.kind, n.a
    if k in COMPOUND:
        d, u = set(), set()
        for c in (n.body or []) + (n.orelse or []):
            cd, cu = defs_uses(c, local)
            d |= cd
            u |= cu
        for t in n.text_fields():
            u |= vars_in(t, local)
            if reads_memory(t):
                u.add(MEM)
        return d, u
    if k == "raw":
        if (m := YMM_CLOBBER_RE.match(a["text"])) and "ymm" in local:
            return {f"ymm_{i}" for i in range(int(m.group(1)), 16)}, set()
        v = vars_in(a["text"], local)
        return v | {MEM}, v | {MEM}
    d, u = set(), set()
    fields = n.text_fields()
    if k == "assign":
        fields = [a["expr"]]
    for t in fields:
        u |= vars_in(t, local)
        if reads_memory(t):
            u.add(MEM)
        if is_impure(t):
            d.add(MEM)
            u.add(MEM)
            for m in INC_RE.finditer(t):
                v = m.group(2) or m.group(3)
                if v in local:
                    d.add(v)
    if k == "expr" and not VOID_USE_RE.match(a["expr"]):
        d.add(MEM)  # an expression statement is there for its effect
        u.add(MEM)
    if k == "assign":
        dv, full = dst_vars(a["dst"], a["op"], local)
        u |= vars_in(a["dst"], local) - (dv if full else set())
        if reads_memory(a["dst"]):
            u.add(MEM)
        d |= dv
        if not full:
            u |= dv
    elif k == "store":
        d.add(MEM)
    elif k == "decl":
        names = decl_names(a["text"])
        d |= names & local
        u -= names
    return d, u


def kills(kind: str, n: Node | None, d: set[str]) -> set[str]:
    """What an item certainly overwrites: its writes, unless it is a condition, raw text (it may not run them) or
    a partial write."""
    if n is None or kind != "stmt":
        return set()
    if n.kind == "raw":
        return d if YMM_CLOBBER_RE.match(n.a["text"]) else set()
    if n.kind == "assign":
        dv, full = dst_vars(n.a["dst"], n.a["op"], frozenset(d) | {"ymm"})
        return (d - dv) | (dv if full else set())
    return d


def is_pure_def(kind: str, n: Node | None, d: set[str]) -> bool:
    """A statement whose only effect is writing locals (strong liveness may drop its reads)."""
    if n is None or kind != "stmt" or MEM in d:
        return False
    if n.kind == "expr":
        return bool(VOID_USE_RE.match(n.a["expr"]))  # `(void)x;` reads nothing that matters
    if not d:
        return False
    if n.kind == "raw":
        return bool(YMM_CLOBBER_RE.match(n.a["text"]))
    return n.kind in ("assign", "decl")


def label_refs(nodes: Iterable[Node]) -> dict[str, int]:
    refs: dict[str, int] = {}
    for top in nodes:
        for n in top.walk():
            for t in ([n.a["target"]] if n.kind in ("goto", "branch") else
                      GOTO_ANY_RE.findall(n.a["text"]) if n.kind == "raw" else []):
                refs[t] = refs.get(t, 0) + 1
    return refs


def flat(nodes: list[Node]) -> list[tuple[Node, list[Node]]]:
    """Statements in execution order with the list that holds each: `line` and `block` contents are expanded,
    other compound statements stay whole."""
    out: list[tuple[Node, list[Node]]] = []
    for n in nodes:
        if n.kind in ("line", "block"):
            out.extend(flat(n.body or []))
        else:
            out.append((n, nodes))
    return out


@dataclass
class Graph:
    """The function's control flow over single statements. An item is ("stmt", node), ("test", node) for the
    condition of a branch, if, do-while or switch, or ("nop", node or None) for a label or a jump the structure
    implies. Index len(items) is the function's exit."""
    items: list[tuple[str, Node | None]]
    succ: list[list[int]]

    @property
    def exit(self) -> int:
        return len(self.items)

    def preds(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(len(self.items) + 1)]
        for i, ss in enumerate(self.succ):
            for s_ in ss:
                out[s_].append(i)
        return out


def graph(body: list[Node]) -> Graph:
    items: list[tuple[str, Node | None]] = []
    falls: list[bool] = []
    targets: list[list[str]] = []
    labels: dict[str, int] = {}
    fresh = iter(range(1, 1 << 30))

    def add(kind: str, n: Node | None, falls_through: bool = True, tg: Iterable[str] = ()) -> int:
        items.append((kind, n))
        falls.append(falls_through)
        targets.append(list(tg))
        return len(items) - 1

    def place(name: str) -> None:
        labels[name] = len(items)

    def seq(nodes: list[Node]) -> None:
        for n in nodes:
            k = n.kind
            if k in ("line", "block"):
                seq(n.body or [])
            elif k == "label":
                place(n.a["name"])
                add("nop", n)
            elif k == "goto":
                add("stmt", n, False, [n.a["target"]])
            elif k == "branch":
                add("test", n, True, [n.a["target"]])
            elif k == "return" or (k == "expr" and TERMINAL_EXPR_RE.match(n.a["expr"])):
                add("stmt", n, False, ["#exit"])
            elif k == "if":
                els, end = f"#{next(fresh)}", f"#{next(fresh)}"
                add("test", n, True, [els])
                seq(n.body or [])
                if n.orelse is not None:
                    add("nop", None, False, [end])
                    place(els)
                    seq(n.orelse)
                    place(end)
                else:
                    place(els)
            elif k == "dowhile":
                top = f"#{next(fresh)}"
                place(top)
                add("nop", None)
                seq(n.body or [])
                add("test", n, True, [top])
            elif k == "switch":
                i_sw = add("test", n, False)
                end = f"#{next(fresh)}"
                cases = [c for c in n.body or [] if c.kind == "case"]
                for c in n.body or []:
                    if c.kind == "case":
                        name = f"#{next(fresh)}"
                        place(name)
                        targets[i_sw].append(name)
                        add("nop", c)
                        seq(c.body or [])
                    else:
                        seq([c])
                if not any(c.a["value"] == "default" for c in cases):
                    targets[i_sw].append(end)
                place(end)
            elif k == "raw":
                add("stmt", n, True, GOTO_ANY_RE.findall(n.a["text"]))
            else:
                add("stmt", n)

    seq(body)
    exit_ = len(items)
    succ = []
    for i in range(len(items)):
        out = [i + 1] if falls[i] else []
        out += [exit_ if t == "#exit" else labels.get(t, exit_) for t in targets[i]]
        succ.append(sorted(set(out)))
    return Graph(items, succ)


def item_defs_uses(kind: str, n: Node | None, local: frozenset[str]) -> tuple[set[str], set[str]]:
    if n is None or kind == "nop":
        return set(), set()
    if kind == "test":
        t = n.a["expr"] if n.kind == "switch" else n.a["cond"]
        u = idents(t) & local
        d: set[str] = set()
        if reads_memory(t):
            u.add(MEM)
        if is_impure(t):
            d.add(MEM)
        return d, u
    return defs_uses(n, local)


def solve_liveness(f: Function, g: Graph, strong: bool = False) -> tuple[list[frozenset[str]], list[frozenset[str]]]:
    """Live-in (one per item, plus the exit) and live-out sets of every graph item. `strong`: a pure statement's
    reads count only when something it writes is live (so chains of dead assignments are dead)."""
    local = f.locals
    du = [item_defs_uses(k, n, local) for k, n in g.items]
    kill = [kills(k, n, d) for (k, n), (d, _u) in zip(g.items, du)]
    pure = [strong and is_pure_def(k, n, d) for (k, n), (d, _u) in zip(g.items, du)]
    count = len(g.items)
    live_in: list[frozenset[str]] = [frozenset()] * (count + 1)
    live_out: list[frozenset[str]] = [frozenset()] * count
    changed = True
    while changed:
        changed = False
        for i in range(count - 1, -1, -1):
            out = frozenset().union(*(live_in[s_] for s_ in g.succ[i])) if g.succ[i] else frozenset()
            uses = du[i][1] if not pure[i] or (du[i][0] & out) else set()
            inn = frozenset((out - kill[i]) | uses)
            if out != live_out[i] or inn != live_in[i]:
                live_out[i], live_in[i] = out, inn
                changed = True
    return live_in, live_out


def liveness(f: Function, g: Graph | None = None, strong: bool = False) -> tuple[list[Node], list[frozenset[str]]]:
    """Live-out sets of every statement and condition in the function, nested ones included, in graph order."""
    g = g or graph(f.body)
    _live_in, live_out = solve_liveness(f, g, strong)
    keep = [i for i, (k, n) in enumerate(g.items) if k != "nop" and n is not None]
    return [g.items[i][1] for i in keep], [live_out[i] for i in keep]


def live_at_entry(f: Function, g: Graph | None = None, strong: bool = True) -> frozenset[str]:
    """Variables read before they are written on some path from the function's entry."""
    g = g or graph(f.body)
    if not g.items:
        return frozenset()
    return solve_liveness(f, g, strong)[0][0]


def forward(g: Graph, init: Any, transfer: Callable[[str, Node | None, Any], Any],
            meet: Callable[[list[Any]], Any]) -> list[Any]:
    """Forward dataflow: the state before each item (None where unreached). `transfer(kind, node, state)` gives
    the state after an item; `meet` joins the states of an item's predecessors. States must compare with ==."""
    count = len(g.items)
    preds = g.preds()
    before: list[Any] = [None] * (count + 1)
    after: list[Any] = [None] * count
    before[0] = init
    work = list(range(count))
    budget = 64 * (count + 1)
    while work and budget:
        budget -= 1
        i = work.pop(0)
        if i > 0 or preds[0]:
            ins = [after[p] for p in preds[i] if after[p] is not None]
            if i == 0:
                ins.append(init)
            before[i] = meet(ins) if ins else None
        if before[i] is None:
            continue
        out = transfer(*g.items[i], before[i])
        if out != after[i]:
            after[i] = out
            for s_ in g.succ[i]:
                if s_ < count and s_ not in work:
                    work.append(s_)
    if work:
        raise RuntimeError("forward dataflow did not converge")
    return before[:count]


def remove(n: Node, f: Function) -> bool:
    """Removes `n` wherever it is in the tree; empties `line`/`block` containers it leaves behind."""
    def rec(nodes: list[Node]) -> bool:
        for i, c in enumerate(nodes):
            if c is n:
                del nodes[i]
                return True
            for sub in (c.body, c.orelse):
                if sub is not None and rec(sub):
                    if c.kind in ("line", "block") and not c.body:
                        del nodes[i]
                    elif c.kind == "line" and len(c.body) == 1 and c.trail == "":
                        only = c.body[0]
                        only.indent, only.trail = c.indent, c.trail
                        nodes[i] = only
                    return True
        return False
    return rec(f.body)
