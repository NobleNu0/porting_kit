"""The de-obfuscation passes, on the statement-level IR (roadmap 2.4, steps 2 and 3).

Each pass takes a parsed function (`sysvmatch.ir.Function`) and a `Ctx`, edits the tree in place and counts what
it did in `ctx.stats`. `deobfuscate.deobfuscate_function_cpp` runs them in `PIPELINE` order on one parse and prints
once; the gate (`deobf_gate`) still checks each function's result and quarantines passes one by one.

Regular expressions remain only where a pass rewrites the text of one expression; every structural decision (what
is a statement, which label a goto names, which flags are live, what a region contains) is made on the tree.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from sysvmatch import ir
from sysvmatch.ir import Function, Node

GPR = r"(?:rax|rbx|rcx|rdx|rsi|rdi|rbp|rsp|r[89]|r1[0-5])"
OPTIONAL_REGS = ("rbx", "rbp", "r10", "r11", "r12", "r13", "r14", "r15")
ENTRY_MARK = "simulated return address slot at entry"
DIV8_ASM = (
    ('__asm__("divb %[d]" : "+&a"(_ax) : [d] "q"(_dv) : "cc")', "_ax = svm::udiv8(_ax, _dv)"),
    ('__asm__("idivb %[d]" : "+&a"(_ax) : [d] "q"(_dv) : "cc")',
     "_ax = svm::sdiv8(static_cast<int16_t>(_ax), static_cast<int8_t>(_dv))"),
)
UNSTRUCTURED_RAW_RE = re.compile(r"\b(?:goto|return|break|continue|case|default)\b")


@dataclass
class Ctx:
    stats: dict[str, int]
    va: int | None = None
    sym_map: dict[int, dict[str, Any]] | None = None
    struct_layouts: dict[str, list[dict[str, Any]]] | None = None
    fuse_vas: dict[int, str] = field(default_factory=dict)
    summaries: dict[int, Any] = field(default_factory=dict)  # callee VA -> parameters it reads (-> their kinds)
    vtables: dict[str, list[int | None]] = field(default_factory=dict)  # class -> primary vtable slots
    read_image: Callable[[int, int], bytes | None] | None = None  # (va, size) -> image bytes, for jump tables

    def bump(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


# ---- tree helpers -------------------------------------------------------------------------------------------------
def lists(f: Function) -> Iterator[list[Node]]:
    """Every statement list in the function: the body, then the bodies of compound statements (pre-order)."""
    def rec(nodes: list[Node]) -> Iterator[list[Node]]:
        yield nodes
        for n in nodes:
            for sub in (n.body, n.orelse):
                if sub is not None and n.kind not in ("line",):
                    yield from rec(sub)
    yield from rec(f.body)


def line_text(n: Node) -> str:
    return "\n".join(ir.emit(n)).strip()


def from_line(text: str, indent: str, like: Node | None = None) -> Node:
    """A node parsed from one line of C++ (its source is that text, so it prints exactly so)."""
    nodes, _ = ir._parse_seq([indent + text], 0, 1, None)
    n = nodes[0]
    if like is not None:
        n.va = like.va
        for k in ("_line0", "_lastline"):
            if like.a.get(k):
                n.a[k] = True
    return n


def rewrite_statements(f: Function, fn: Callable[[str], str], *, raw: bool = False, start: int = 0) -> int:
    """Applies `fn` to the text of each simple statement (and to the conditions of compound ones) from top-level
    statement `start` on; a statement whose text changes is parsed again. Returns how many changed."""
    changed = 0

    def one(n: Node, holder: list[Node], i: int) -> None:
        nonlocal changed
        if n.kind in ("label", "blank", "comment") or (n.kind == "raw" and not raw):
            return
        if n.kind in ("if", "dowhile", "branch", "switch"):
            key = "expr" if n.kind == "switch" else "cond"
            new = fn(n.a[key])
            if new != n.a[key]:
                n.a[key] = new
                changed += 1
            if n.kind == "branch":
                return
        if n.kind in ir.COMPOUND:
            for sub in (n.body, n.orelse):
                for k, c in enumerate(list(sub or [])):
                    one(c, sub, k)
            return
        text = ir.inline(_without_trail(n))
        new = fn(text)
        if new != text:
            m = from_line(new, n.indent, n)
            m.trail, m.indent = n.trail, n.indent
            if m.trail:
                m.sig0 = None  # its source no longer includes the comment it keeps
            holder[i] = m
            changed += 1

    for i in range(start, len(f.body)):
        one(f.body[i], f.body, i)
    f.invalidate()
    return changed


def _without_trail(n: Node) -> Node:
    m = n.copy()
    m.trail = ""
    if m.src is not None and n.trail and m.src.endswith(n.trail):
        m.src = m.src[: -len(n.trail)]
        m.sig0 = m.sig()
    return m


def statements_after(f: Function, start: int) -> Iterator[Node]:
    for n in f.body[start:]:
        yield from n.walk()


def whole_lines(nodes: list[Node]) -> Iterator[Node]:
    """Nodes that print as a line of their own (where a trailing comment can go)."""
    for n in nodes:
        if n.kind == "block" and not n.a.get("oneline"):
            yield from whole_lines([c for c in n.body or [] if not c.a.get("_line0") and not c.a.get("_lastline")])
        elif n.kind in ("if", "dowhile", "switch"):
            yield from whole_lines(n.body or [])
            yield from whole_lines(n.orelse or [])
        elif n.kind not in ("blank", "label"):
            yield n


def prologue_len(f: Function) -> int:
    """Top-level statements up to the lifter's entry marker (or the line elision left in its place); 0 if none."""
    for i, n in enumerate(f.body):
        if ENTRY_MARK in n.trail or n.a.get("_prologue_end"):
            return i + 1
    return 0


def region_ok(nodes: list[Node], allow_return: bool = False) -> bool:
    """A run of statements that may move inside a new if/do-while: no labels, jumps or switches anywhere in it, and
    no declaration at its own level (it would leave the scope)."""
    for top in nodes:
        if top.kind == "decl":
            return False
        for n in top.walk():
            if n.kind in ("label", "goto", "branch", "switch", "case") or (n.kind == "return" and not allow_return):
                return False
            if n.kind == "raw" and UNSTRUCTURED_RAW_RE.search(n.a["text"]):
                if allow_return and not re.search(r"\b(?:goto|break|continue|case|default)\b", n.a["text"]):
                    continue
                return False
    return True


def find_label(nodes: list[Node], name: str, after: int) -> int:
    return next((j for j in range(after + 1, len(nodes)) if nodes[j].kind == "label" and nodes[j].a["name"] == name), -1)


# ---- passes ---------------------------------------------------------------------------------------------------
def direct_callee_fusion(f: Function, ctx: Ctx) -> None:
    if not ctx.fuse_vas:
        return
    pat = re.compile(r"\b__svm_va_(" + "|".join(f"{v:08x}" for v in sorted(ctx.fuse_vas)) + r")\b")
    count = 0

    def sub(text: str) -> str:
        nonlocal count
        out, k = pat.subn(lambda m: ctx.fuse_vas[int(m.group(1), 16)], text)
        count += k
        return out

    rewrite_statements(f, sub, raw=True)
    ctx.bump("direct_callees_fused", count)


def div8_helpers(f: Function, ctx: Ctx) -> None:
    def sub(text: str) -> str:
        for a, b in DIV8_ASM:
            text = text.replace(a, b)
        return text

    rewrite_statements(f, sub, raw=True)


def dead_flags(f: Function, ctx: Ctx) -> None:
    """Flag assignments no path reads before they are overwritten (or the function returns)."""
    for _ in range(4):
        stmts, live = ir.liveness(f)
        dead = [n for n, lv in zip(stmts, live)
                if n.kind == "assign" and n.a["op"] == "=" and n.a["dst"] in ir.FLAGS and n.a["dst"] not in lv
                and not ir.is_impure(n.a["expr"]) and not ir.reads_memory(n.a["expr"])]
        if not dead:
            return
        for n in dead:
            ir.remove(n, f)
        ctx.bump("dead_flags_removed", len(dead))


_TEMP_DECL_RE = re.compile(r"^[\w:<>\s*&]+?\s(_\w+)\s*=\s*(.+)$", re.S)


def unused_temps(f: Function, ctx: Ctx) -> None:
    """`_x` temporaries of a block nothing in the block reads (side effects of the initializer stay)."""
    for blk in [n for n in f.walk() if n.kind == "block"]:
        changed = True
        while changed and blk.body:
            changed = False
            for c in list(blk.body):
                if c.kind != "decl" or len(ir.split_top(c.a["text"], ",")) != 1:
                    continue
                m = _TEMP_DECL_RE.match(c.a["text"])
                if not m:
                    continue
                name, init = m.group(1), m.group(2)
                others = " ".join(line_text(x) for x in blk.body if x is not c)
                if name in ir.idents(others):
                    continue
                k = blk.body.index(c)
                if ir.is_impure(init) or ir.reads_memory(init):
                    blk.body[k] = from_line(f"static_cast<void>({init});", c.indent, c)
                else:
                    del blk.body[k]
                ctx.bump("unused_locals_pruned")
                changed = True
        if not blk.body:
            ir.remove(blk, f)
    f.invalidate()


def fallthrough_gotos(f: Function, ctx: Ctx) -> None:
    for nodes in lists(f):
        i = 0
        while i < len(nodes):
            n = nodes[i]
            if n.kind == "goto":
                j = i + 1
                while j < len(nodes) and nodes[j].kind in ("blank", "comment"):
                    j += 1
                if j < len(nodes) and nodes[j].kind == "label" and nodes[j].a["name"] == n.a["target"]:
                    del nodes[i]
                    ctx.bump("fallthrough_gotos_removed")
                    continue
            i += 1


def dead_labels(f: Function, ctx: Ctx) -> None:
    refs = ir.label_refs(f.body)
    for nodes in lists(f):
        keep = [n for n in nodes if not (n.kind == "label" and refs.get(n.a["name"], 0) == 0)]
        if len(keep) != len(nodes):
            ctx.bump("dead_labels_removed", len(nodes) - len(keep))
            nodes[:] = keep


def if_else_diamonds(f: Function, ctx: Ctx) -> None:
    """`if (c) goto E; T goto X; E: F X:` -> `if (!(c)) { T } else { F }` (E and X referenced only here)."""
    for nodes in lists(f):
        refs = ir.label_refs(f.body)
        i = 0
        while i < len(nodes):
            n = nodes[i]
            if n.kind == "branch" and refs.get(n.a["target"], 0) == 1:
                j = find_label(nodes, n.a["target"], i)
                if j > i + 1 and nodes[j - 1].kind == "goto":
                    end = nodes[j - 1].a["target"]
                    k = find_label(nodes, end, j) if end != n.a["target"] and refs.get(end, 0) == 1 else -1
                    if k > j + 1:
                        then, els = nodes[i + 1 : j - 1], nodes[j + 1 : k]
                        if then and els and region_ok(then) and region_ok(els):
                            ir.shift(then + els, ir.INDENT)
                            nodes[i : k + 1] = [ir.node("if", n.indent, cond=f"!({n.a['cond']})", body=then, orelse=els)]
                            ctx.bump("structured_if_else")
                            refs = ir.label_refs(f.body)
            i += 1


def forward_skip_ifs(f: Function, ctx: Ctx) -> None:
    """`if (c) goto S; B S:` -> `if (!(c)) { B }` (S referenced only here)."""
    for nodes in lists(f):
        refs = ir.label_refs(f.body)
        i = 0
        while i < len(nodes):
            n = nodes[i]
            if n.kind == "branch" and refs.get(n.a["target"], 0) == 1:
                j = find_label(nodes, n.a["target"], i)
                if j > i + 1 and region_ok(nodes[i + 1 : j]):
                    body = nodes[i + 1 : j]
                    ir.shift(body, ir.INDENT)
                    nodes[i : j + 1] = [ir.node("if", n.indent, cond=f"!({n.a['cond']})", body=body)]
                    ctx.bump("structured_ifs")
                    refs = ir.label_refs(f.body)
            i += 1


_ZERO_OFF_RE = re.compile(rf"\b({GPR})\s*\+\s*(?:0ULL|static_cast<uint64_t>\(0LL\))(?=[,)])")


def identity_folding(f: Function, ctx: Ctx) -> None:
    for n in [n for n in f.walk() if n.kind == "assign"]:
        if n.a["op"] == "=" and n.a["dst"] == n.a["expr"] and re.fullmatch(GPR, n.a["dst"]):
            ir.remove(n, f)
            ctx.bump("folded_identities")
    count = 0

    def sub(text: str) -> str:
        nonlocal count
        out, k = _ZERO_OFF_RE.subn(r"\1", text)
        count += k
        return out

    rewrite_statements(f, sub)
    ctx.bump("folded_identities", count)


_SUB_A_RE = re.compile(r"^(uint(?:8|16|32|64)_t)\s+_a\s*=\s*(.+)$", re.S)
_SUB_B_RE = re.compile(r"^(uint(?:8|16|32|64)_t)\s+_b\s*=\s*(.+)$", re.S)
_SUB_R_RE = re.compile(r"^(uint(?:8|16|32|64)_t)\s+_r\s*=\s*static_cast<\1>\(_a\s*-\s*_b\)$")
_LOG_R_RE = re.compile(r"^(uint(?:8|16|32|64)_t)\s+_r\s*=\s*static_cast<\1>\((.+)\)$", re.S)


def _cmp_cond(cond: str, u_ty: str, a: str, b: str) -> str | None:
    s_ty = "int" + u_ty[4:]
    sa, sb = f"static_cast<{s_ty}>({a})", f"static_cast<{s_ty}>({b})"
    return {
        "fl_zf": f"{a} == {b}", "!(fl_zf)": f"{a} != {b}", "!fl_zf": f"{a} != {b}",
        "fl_cf": f"{a} < {b}", "!(fl_cf)": f"{a} >= {b}", "!fl_cf": f"{a} >= {b}",
        "fl_cf || fl_zf": f"{a} <= {b}", "!(fl_cf || fl_zf)": f"{a} > {b}", "(!fl_cf) && (!fl_zf)": f"{a} > {b}",
        "fl_sf != fl_of": f"{sa} < {sb}", "fl_sf == fl_of": f"{sa} >= {sb}",
        "!(fl_sf != fl_of)": f"{sa} >= {sb}", "!(fl_sf == fl_of)": f"{sa} < {sb}",
        "(!fl_zf) && (fl_sf == fl_of)": f"{sa} > {sb}", "!fl_zf && (fl_sf == fl_of)": f"{sa} > {sb}",
        "fl_zf || (fl_sf != fl_of)": f"{sa} <= {sb}",
    }.get(cond)


def _fused_condition(blk: Node, cond: str) -> str | None:
    """The condition a pure cmp/test flag block and the flag condition after it compute, or None."""
    kids = [c for n in blk.body or [] for c in (n.body if n.kind == "line" else [n])]
    if not kids or any(not (c.kind == "decl" or (c.kind == "assign" and c.a["dst"] in ir.FLAGS and c.a["op"] == "="))
                       for c in kids):
        return None
    decls = [c.a["text"] for c in kids if c.kind == "decl"]
    if any(ir.is_impure(c.a["text"] if c.kind == "decl" else c.a["expr"]) for c in kids):
        return None
    if len(decls) == 3 and (ma := _SUB_A_RE.match(decls[0])) and (mb := _SUB_B_RE.match(decls[1])) \
            and ma.group(1) == mb.group(1) and _SUB_R_RE.match(decls[2]) and kids[0].a.get("_line0") and kids[1].a.get("_line0"):
        a, b = ma.group(2).strip(), mb.group(2).strip()
        if (a + b).count("svm::rd") > 1:
            return None
        return _cmp_cond(cond, ma.group(1), a, b)
    if len(decls) == 1 and (ml := _LOG_R_RE.match(decls[0])) and kids[0].a.get("_line0"):
        u_ty, e = ml.group(1), ml.group(2).strip()
        if e.count("svm::rd") > 1:
            return None
        m_and = re.match(r"^\((.+)\)\s*&\s*\((.+)\)$", e)
        if m_and and m_and.group(1).strip() == m_and.group(2).strip():
            e = m_and.group(1).strip()
        if cond == "fl_zf":
            return f"static_cast<{u_ty}>({e}) == 0"
        if cond in ("!(fl_zf)", "!fl_zf"):
            return f"static_cast<{u_ty}>({e}) != 0"
    return None


def condition_fusion(f: Function, ctx: Ctx) -> None:
    """A cmp/test flag block followed by the one condition that reads it -> that condition on the operands, when
    no flag it set is read afterwards on any path."""
    i = 0
    while i + 1 < len(f.body):
        blk, nxt = f.body[i], f.body[i + 1]
        if blk.kind == "block" and nxt.kind in ("branch", "if") and not blk.a.get("oneline"):
            new = _fused_condition(blk, nxt.a["cond"].strip())
            if new is not None:
                stmts, live = ir.liveness(f)
                at = next((k for k, s in enumerate(stmts) if s is nxt), None)
                inner = set()
                if nxt.kind == "if":
                    for c in (nxt.body or []) + (nxt.orelse or []):
                        inner |= ir.defs_uses(c, f.locals)[1] | ir.defs_uses(c, f.locals)[0]
                if at is not None and not (set(live[at]) | inner) & set(ir.FLAGS):
                    nxt.a["cond"] = new
                    del f.body[i]
                    ctx.bump("fused_conditions")
                    f.invalidate()
                    continue
        i += 1


def do_while_loops(f: Function, ctx: Ctx) -> None:
    """`L: B if (c) goto L;` -> `do { B } while (c);` (L referenced only by that branch)."""
    for nodes in lists(f):
        refs = ir.label_refs(f.body)
        i = 0
        while i < len(nodes):
            n = nodes[i]
            if n.kind == "label" and refs.get(n.a["name"], 0) == 1:
                j = next((k for k in range(i + 1, len(nodes)) if nodes[k].kind == "branch"
                          and nodes[k].a["target"] == n.a["name"]), -1)
                if j > i + 1 and region_ok(nodes[i + 1 : j], allow_return=True):
                    body, tail = nodes[i + 1 : j], nodes[j]
                    ir.shift(body, ir.INDENT)
                    nodes[i : j + 1] = [ir.node("dowhile", tail.indent, cond=tail.a["cond"], body=body)]
                    ctx.bump("structured_loops")
                    refs = ir.label_refs(f.body)
            i += 1


_CAST_RD_RE = re.compile(r"\bstatic_cast<(u?int(?:8|16|32|64)_t|float|double)>\((svm::rd<\1>\([^)]+\))\)")
_CAST_U64_REG_RE = re.compile(rf"\bstatic_cast<uint64_t>\(({GPR})\)")
_OFF_CAST_RE = re.compile(rf"\b({GPR})\s*\+\s*static_cast<uint64_t>\((-?\d+)LL\)")
_DBL_PAREN_RD_RE = re.compile(r"\b(svm::(?:rd|wr)<[^>]+>)\(\(([^()]+)\)\)")


def _fmt_off(mo: re.Match[str]) -> str:
    reg, v = mo.group(1), int(mo.group(2))
    if v == 0:
        return reg
    if v > 0:
        return f"{reg} + 0x{v:x}ULL" if v >= 16 else f"{reg} + {v}ULL"
    return f"{reg} - 0x{-v:x}ULL" if -v >= 16 else f"{reg} - {-v}ULL"


def cast_cleanup(f: Function, ctx: Ctx) -> None:
    def sub(text: str) -> str:
        text = _CAST_RD_RE.sub(r"\2", text)
        text = _CAST_U64_REG_RE.sub(r"\1", text)
        text = _OFF_CAST_RE.sub(_fmt_off, text)
        return _DBL_PAREN_RD_RE.sub(r"\1(\2)", text)

    rewrite_statements(f, sub)


_STK_RD_RE = re.compile(r"svm::rd<uint64_t>\(\s*rsp\s*\+\s*(?:(\d+)ULL|0x([0-9a-fA-F]+)ULL)\s*\)")


def stack_frame_elision(f: Function, ctx: Ctx) -> None:
    """Drops the simulated stack frame when the body only pops the return slot and reads incoming stack arguments."""
    p = prologue_len(f)
    if not p:
        return
    for n in statements_after(f, p):
        texts = [line_text(n)] if n.is_simple() else n.text_fields()
        for t in texts:
            if re.search(r"\b(?:stk|rbp\s*=\s*rsp)\b", t):
                return
            if re.search(r"\brsp\b", t) and (re.search(r"svm::wr<[^>]+>\([^;]*\brsp\b", t)
                                             or re.search(r"reinterpret_cast<[^>]+>\([^)]*\brsp\b", t)):
                return
        if n.kind == "assign" and n.a["dst"] == "rsp" and not (n.a["op"] == "+=" and n.a["expr"] == "8ULL"):
            return
        if n.kind == "raw" and re.search(r"\brsp\s*[-+*&|^]?=", n.a["text"]):
            return
    present = [x for x in f.params if re.fullmatch(r"a_stk\d+", x)]
    cand = f.copy()
    for n in [n for n in statements_after(cand, p) if n.kind == "assign" and n.a["dst"] == "rsp"]:
        ir.remove(n, cand)

    def sub(text: str) -> str:
        def one(m: re.Match[str]) -> str:
            off = int(m.group(2), 16) if m.group(2) else int(m.group(1))
            name = f"a_stk{off // 8 - 1}"
            return name if off >= 8 and off % 8 == 0 and name in present else m.group(0)
        return _STK_RD_RE.sub(one, text)

    rewrite_statements(cand, sub, raw=True, start=p)
    if any(re.search(r"\b(?:rsp|stk)\b", line_text(n)) for n in cand.body[p:]):
        return
    pre: list[Node] = []
    for n in cand.body[:p]:
        t = line_text(n)
        if (t.startswith("alignas(") and "uint8_t stk[" in t) or t.startswith("uint64_t rsp = reinterpret_cast<uint64_t>(&stk[") \
                or t.startswith("svm::wr<uint64_t>(rsp") or ENTRY_MARK in t:
            continue
        if t == "(void)stk; (void)rax; (void)rsp;":
            pre.append(from_line("(void)rax;", n.indent))
            continue
        pre.append(n)
    marked = ir.idents(" ".join(line_text(n) for n in pre))
    to_mark = [x for x in present if x not in marked]
    tail = from_line(" ".join(f"(void){s};" for s in to_mark), ir.INDENT) if to_mark else None
    if tail is not None:
        pre.append(tail)
    if pre:
        pre[-1].a["_prologue_end"] = True
    f.body[:] = pre + cand.body[p:]
    f.invalidate()
    ctx.bump("stack_frames_elided")


def unused_locals(f: Function, ctx: Ctx) -> None:
    """Flag, YMM and callee-saved register locals the body never mentions."""
    p = prologue_len(f)
    rest = ir.idents("\n".join(line_text(n) for n in f.body[p:]))
    rest_text = "\n".join(line_text(n) for n in f.body[p:])
    unused_flags = {x for x in ir.FLAGS if x not in rest}
    unused_ymm = "ymm[" not in rest_text
    unused_regs = {r for r in OPTIONAL_REGS if r not in rest}
    all_flags = (*ir.FLAGS, "fl_df")
    header_ids = ir.idents(" ".join(f.header) + "\n" + "\n".join(line_text(n) for n in f.body[:p]))
    out: list[Node] = []
    for n in f.body[:p]:
        t, ind = line_text(n), n.indent
        new: str | None = t
        if unused_ymm and t == "svm::Ymm ymm[16]{};":
            ctx.bump("unused_locals_pruned")
            voids = [f"(void)a_xmm{k};" for k in range(8) if f"a_xmm{k}" in header_ids]
            new = " ".join(voids) if voids else None
        elif unused_ymm and re.match(r"^ymm\[\d+\]\.lo\s*=", t):
            ctx.bump("unused_locals_pruned")
            new = None
        elif unused_flags and t.startswith("bool fl_cf"):
            kept = [f"{x} = false" for x in all_flags if x not in unused_flags]
            ctx.bump("unused_locals_pruned", len(unused_flags) if kept else 1)
            new = ("bool " + ", ".join(kept) + ";") if kept else None
        elif unused_flags and t.startswith("(void)fl_cf;"):
            kept = [f"(void){x};" for x in all_flags if x not in unused_flags]
            new = " ".join(kept) if kept else None
        elif t == "uint64_t rbx = 0, rbp = 0;":
            kept = [f"{r} = 0" for r in ("rbx", "rbp") if r not in unused_regs]
            ctx.bump("unused_locals_pruned", 2 - len(kept))
            new = f"uint64_t {', '.join(kept)};" if kept else None
        elif t.startswith("uint64_t r10 = 0"):
            kept = [f"{r} = 0" for r in ("r10", "r11", "r12", "r13", "r14", "r15") if r not in unused_regs]
            ctx.bump("unused_locals_pruned", 6 - len(kept))
            new = ("uint64_t " + ", ".join(kept) + ";") if kept else None
        elif t.startswith("(void)rbx;"):
            kept = [f"(void){r};" for r in OPTIONAL_REGS if r not in unused_regs]
            new = " ".join(kept) if kept else None
        if new is None:
            continue
        if new != t:
            m = from_line(new, ind, n)
            if n.a.get("_prologue_end") or ENTRY_MARK in n.trail:
                m.a["_prologue_end"] = True
            out.append(m)
        else:
            out.append(n)
    if out and p and not any(ENTRY_MARK in n.trail or n.a.get("_prologue_end") for n in out):
        out[-1].a["_prologue_end"] = True
    f.body[:p] = out
    f.invalidate()


_MUSTTAIL_RE = re.compile(r"^reinterpret_cast<([^(]+)\(\s*(?:SVM_SYSV_ABI\s+)?\*\)\(([^)]*)\)>\((.+?)\)\(([^;]*)\)$", re.S)
_CALLEE_RE = re.compile(r"\b(?:__)?svm_va_([0-9a-fA-F]{8})\(")


def musttail(f: Function, ctx: Ctx) -> None:
    p = prologue_len(f)
    n_args = len(f.params)
    for n in statements_after(f, p):
        if n.kind != "return" or n.a.get("prefix"):
            continue
        m = _MUSTTAIL_RE.match(n.a["expr"])
        if not m:
            continue
        t_ret, t_args, tgt, call = m.group(1).strip(), [a for a in m.group(2).split(",") if a.strip()], m.group(3), m.group(4)
        if t_ret == f.ret_type and len(t_args) == n_args and "__svm_va_" not in tgt and "stk[" not in n.a["expr"] \
                and "&stk" not in n.a["expr"]:
            n.a["prefix"] = "SVM_MUSTTAIL "
            n.a["expr"] = f"reinterpret_cast<{m.group(1)}(SVM_SYSV_ABI *)({m.group(2)})>({tgt})({call})"
            ctx.bump("musttail_annotated")
    if ctx.sym_map:
        for n in whole_lines(f.body[p:]):
            t = ir.inline(n)
            if "/*" in t or "svm_va_" not in t:
                continue
            mc = _CALLEE_RE.search(t)
            if mc and ctx.sym_map.get(int(mc.group(1), 16), {}).get("symbol"):
                n.trail += f" /* {ctx.sym_map[int(mc.group(1), 16)]['symbol']} */"


_RDI_OFF_RE = re.compile(r"\brdi\s*\+\s*(?:static_cast<uint64_t>\((\d+)LL\)|0x([0-9a-fA-F]+)ULL|(\d+)ULL)")


def symbol_comments(f: Function, ctx: Ctx) -> None:
    va, sym_map = ctx.va, ctx.sym_map
    if va is None or not sym_map or va not in sym_map or not f.header:
        return
    rec = sym_map[va]
    extra = [f"// Symbol: {rec.get('symbol', '')} | Role: {rec.get('role', '')} | Src: {rec.get('source', '')}"]
    cls = rec.get("class_name", "")
    fields: dict[int, str] = {}
    if rec.get("role") in ("vtable_slot", "ctor", "dtor") and ctx.struct_layouts and cls in ctx.struct_layouts:
        flds = ctx.struct_layouts[cls][:16]
        extra.append(f"// Struct fields ({cls}* this in rdi): " + ", ".join(f"+0x{x['offset']:x}:{x['kind']}" for x in flds[:8]))
        fields = {int(x["offset"]): x["kind"] for x in ctx.struct_layouts[cls]}
    f.preamble.extend(extra)
    if not fields:
        return
    for n in whole_lines(f.body):
        t = ir.inline(n)
        if "/*" in t or "rdi +" not in t:
            continue
        m = _RDI_OFF_RE.search(t)
        if m:
            off = int(m.group(2), 16) if m.group(2) else int(m.group(1) or m.group(3))
            if off in fields:
                n.trail += f" /* {cls}+0x{off:x}:{fields[off]} */"


# ---- 2.5: passes that lead toward rewriting ----------------------------------------------------------------------
def holders(nodes: list[Node]) -> Iterator[tuple[list[Node], int, Node]]:
    """Every node with the list that holds it, pre-order (inside lines and blocks too)."""
    for i, n in enumerate(nodes):
        yield nodes, i, n
        for sub in (n.body, n.orelse):
            if sub is not None:
                yield from holders(sub)


def map_text(n: Node, fn: Callable[[str], str]) -> bool:
    """Applies `fn` to every expression attribute of a node (not its children); True if one changed."""
    keys = {"assign": ("dst", "expr"), "store": ("addr", "value"), "expr": ("expr",), "return": ("expr",),
            "branch": ("cond",), "if": ("cond",), "dowhile": ("cond",), "switch": ("expr",), "decl": ("text",),
            "raw": ("text",)}.get(n.kind, ())
    changed = False
    for k in keys:
        if n.a.get(k):
            new = fn(n.a[k])
            if new != n.a[k]:
                n.a[k] = new
                changed = True
    return changed


def call_args(text: str, head: re.Pattern[str]) -> Iterator[tuple[int, int, re.Match[str], str]]:
    """Each `head(...)` in `text`: (start, end after its closing parenthesis, head match, argument text)."""
    pos = 0
    while (m := head.search(text, pos)) is not None:
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
        if depth:
            return
        yield m.start(), j, m, text[m.end() : j - 1]
        pos = j


def strip_parens(e: str) -> str:
    e = e.strip()
    while e.startswith("(") and e.endswith(")"):
        depth = 0
        for k, ch in enumerate(e):
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if depth == 0 and k != len(e) - 1:
                return e
        e = e[1:-1].strip()
    return e


def int_const(e: str) -> int | None:
    """The value of an integer literal, possibly wrapped in parentheses and 64-bit static_casts."""
    e = strip_parens(e)
    while (m := re.fullmatch(r"static_cast<u?int64_t>\((.*)\)", e, re.S)) and strip_parens("(" + m.group(1) + ")") != "(" + m.group(1) + ")":
        e = strip_parens(m.group(1))
    m = re.fullmatch(r"(-?)(0x[0-9a-fA-F]+|\d+)(?:ULL|LL|UL|U|L)?", e)
    return (-1 if m.group(1) else 1) * int(m.group(2), 0) if m else None


_RSP_OFF_RE = re.compile(r"rsp(?:\s*([+-])\s*(.+))?", re.S)
_RD_HEAD_RE = re.compile(r"\bsvm::rd<([\w:]+)>\(")
_STK_DECL_RE = re.compile(r"^alignas\(\d+\)\s+uint8_t\s+stk\[(\d+)\](?:\{\})?$")
_RSP_DECL_RE = re.compile(r"^uint64_t\s+rsp\s*=\s*reinterpret_cast<uint64_t>\(&stk\[(\d+)\]\)$")
_SLOT_TYPES = {"uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "uint32_t": 4, "int32_t": 4,
               "uint64_t": 8, "int64_t": 8, "float": 4, "double": 8}
_RSP_RE = re.compile(r"\brsp\b")


def rsp_offset(addr: str) -> int | None:
    """K for an address `rsp`, `rsp + K` or `rsp - K` (K a literal), else None."""
    m = _RSP_OFF_RE.fullmatch(strip_parens(addr))
    if not m:
        return None
    if not m.group(1):
        return 0
    k = int_const(m.group(2))
    return None if k is None else (k if m.group(1) == "+" else -k)


def _rsp_update(n: Node) -> int | None:
    if n.kind == "assign" and n.a["dst"] == "rsp" and n.a["op"] in ("+=", "-="):
        k = int_const(n.a["expr"])
        if k is not None:
            return k if n.a["op"] == "+=" else -k
    return None


def _kids(n: Node) -> list[Node]:
    return [c for x in n.body or [] for c in (x.body or [] if x.kind == "line" else [x])]


def _normalize_rsp_blocks(nodes: list[Node]) -> None:
    """push blocks -> `rsp -= 8ULL; svm::wr<uint64_t>(rsp, X);`; `sub/add rsp, K` blocks -> `rsp -= K;`."""
    for holder, _i, n in list(holders(nodes)):
        if n.kind != "block":
            continue
        kids = [c for c in _kids(n) if c.kind != "blank"]
        texts = [line_text(_without_trail(c)) for c in kids]
        new: list[str] | None = None
        if len(kids) == 3 and (m := re.fullmatch(r"uint64_t _pv = (?:static_cast<uint64_t>\((\w+)\)|(\w+));", texts[0])) \
                and texts[1] == "rsp -= 8ULL;" and texts[2] == "svm::wr<uint64_t>(rsp, _pv);":
            new = ["rsp -= 8ULL;", f"svm::wr<uint64_t>(rsp, {m.group(1) or m.group(2)});"]
        elif len(kids) == 4 and texts[0] in ("uint64_t _a = rsp;", "uint64_t _a = static_cast<uint64_t>(rsp);") \
                and (mb := re.fullmatch(r"uint64_t _b = (.+);", texts[1])) \
                and (k := int_const(mb.group(1))) is not None and (mr := re.fullmatch(
                    r"uint64_t _r = static_cast<uint64_t>\(_a ([+-]) _b\);", texts[2])) \
                and texts[3] == "rsp = static_cast<uint64_t>(_r);":
            new = [f"rsp {mr.group(1)}= {k}ULL;"]
        if new is not None:
            at = next(j for j, x in enumerate(holder) if x is n)
            holder[at : at + 1] = [from_line(t, n.indent) for t in new]


def _slot_name(off: int) -> str:
    d = off + 8  # relative to rsp at entry (the return address slot)
    return f"arg_{d - 8:x}" if d >= 8 else ("ret_slot" if d == 0 else f"var_{-d:x}")


def _slot_init(off: int, ty: str, words: dict[int, str]) -> str:
    size = _SLOT_TYPES[ty]
    word = off // 8 * 8
    src = words.get(word) if off >= 0 and off + size <= word + 8 else None
    if src is None:
        return "0"
    shift = (off - word) * 8
    val = f"({src} >> {shift})" if shift else src
    if ty in ("float", "double"):
        return f"__builtin_bit_cast({ty}, static_cast<uint{size * 8}_t>({val}))"
    return src if ty == "uint64_t" and not shift else f"static_cast<{ty}>({val})"


@dataclass
class Frame:
    """The simulated stack of a function, on a copy whose push and `sub rsp` blocks are single statements."""
    cand: Function
    p: int  # prologue length (top-level statements, the entry marker included)
    stk_n: int
    rsp_m: int
    words: dict[int, str]  # frame offset -> incoming stack argument the prologue stores there
    drop: list[Node]  # those prologue stores
    slots: dict[int, str]  # frame offset -> type of every load and store in the body
    reads: set[int]  # frame offsets the body loads
    uses: list[tuple[Node, int]]  # body nodes that use rsp, with rsp's offset from the frame base there


def frame(f: Function) -> Frame | None:
    """None when rsp is used other than as a constant-offset load or store at a depth known on every path (an
    escaping stack address, an unknown adjustment) or a slot is accessed with two types or overlaps another."""
    p = prologue_len(f)
    if not p:
        return None
    cand = f.copy()
    pro = [c for n in cand.body[:p] for c in ([n] if n.kind != "line" else n.body or [])]
    stk_n = rsp_m = None
    words: dict[int, str] = {}
    drop: list[Node] = []
    for n in pro:
        t = line_text(_without_trail(n)).rstrip(";")
        if (m := _STK_DECL_RE.match(t)) and n.kind == "decl":
            stk_n = int(m.group(1))
        elif (m := _RSP_DECL_RE.match(t)) and n.kind == "decl":
            rsp_m = int(m.group(1))
        elif n.kind == "store" and n.a["ty"] == "uint64_t" and re.fullmatch(r"a_stk\d+", n.a["value"]) \
                and (k := rsp_offset(n.a["addr"])) is not None:
            words[k] = n.a["value"]
            drop.append(n)
        elif _RSP_RE.search(t) and t != "(void)rsp" and _rsp_update(n) is None:
            return None  # the prologue uses the stack in a way this analysis does not know
    if stk_n is None or rsp_m is None:
        return None
    body = cand.body[p:]
    _normalize_rsp_blocks(body)
    cand.body[p:] = body
    g = ir.graph(cand.body)

    def transfer(kind: str, n: Node | None, st: Any) -> Any:
        if n is None or kind != "stmt" or st == "top":
            return st
        if n.kind == "decl" and _RSP_DECL_RE.match(n.a["text"]):
            return 0
        k = _rsp_update(n)
        if k is not None:
            return st + k
        if n.kind == "raw" and _RSP_RE.search(n.a["text"]) or (n.kind == "assign" and n.a["dst"] == "rsp"):
            return "top"
        return st

    before = ir.forward(g, 0, transfer, lambda xs: xs[0] if all(x == xs[0] for x in xs) else "top")
    in_body = {id(x) for top in cand.body[p:] for x in top.walk()}
    slots: dict[int, str] = {}
    reads: set[int] = set()
    uses: list[tuple[Node, int]] = []
    for i, (kind, n) in enumerate(g.items):
        if n is None or kind == "nop" or id(n) not in in_body or _rsp_update(n) is not None:
            continue
        if not any(_RSP_RE.search(t) for t in n.text_fields()):
            continue
        d = before[i]
        if not isinstance(d, int):
            return None
        text = " ".join(n.text_fields())
        found = [(m.group(1), rsp_offset(arg), False) for _a, _b, m, arg in call_args(text, _RD_HEAD_RE)]
        if n.kind == "store" and (k := rsp_offset(n.a["addr"])) is not None:
            found.append((n.a["ty"], k, True))
        rest = text
        for _a, _b, _m, arg in call_args(text, _RD_HEAD_RE):
            if rsp_offset(arg) is not None:
                rest = rest.replace(arg, "", 1)
        if n.kind == "store" and rsp_offset(n.a["addr"]) is not None:
            rest = rest.replace(n.a["addr"], "", 1)
        if _RSP_RE.search(rest):
            return None  # an escaping stack address
        for ty, k, is_write in found:
            if k is None:
                continue
            if ty not in _SLOT_TYPES or slots.setdefault(d + k, ty) != ty:
                return None
            if not is_write:
                reads.add(d + k)
        uses.append((n, d))
    spans = sorted((off, off + _SLOT_TYPES[ty]) for off, ty in slots.items())
    if any(a1_ > b0 for (_a0, a1_), (b0, _b1) in zip(spans, spans[1:])) or any(
            off < -rsp_m or end > stk_n - rsp_m for off, end in spans):
        return None
    return Frame(cand, p, stk_n, rsp_m, words, drop, slots, reads, uses)


def stack_slots(f: Function, ctx: Ctx) -> None:
    """Simulated stack slots -> named locals (`var_N` below the return address, `arg_N` above it), when every use
    of rsp is a constant-offset load or store at a known depth (no stack address escapes)."""
    fr = frame(f)
    if fr is None:
        return
    cand, slots = fr.cand, fr.slots

    def rewrite(d: int) -> Callable[[str], str]:
        def fn(text: str) -> str:
            out, pos = [], 0
            for a, b, _m, arg in call_args(text, _RD_HEAD_RE):
                k = rsp_offset(arg)
                if k is not None and d + k in slots:
                    out += [text[pos:a], _slot_name(d + k)]
                    pos = b
            return "".join(out) + text[pos:]
        return fn

    for n, d in fr.uses:
        map_text(n, rewrite(d))
        if n.kind == "store" and (k := rsp_offset(n.a["addr"])) is not None:
            for holder, i, x in holders(cand.body):
                if x is n:
                    m = ir.node("assign", n.indent, dst=_slot_name(d + k), op="=", expr=n.a["value"])
                    m.trail, m.va = n.trail, n.va
                    holder[i] = m
                    break
    for n in [x for top in cand.body[fr.p:] for x in top.walk() if _rsp_update(x) is not None]:
        ir.remove(n, cand)
    for n in fr.drop:
        ir.remove(n, cand)
    p2 = prologue_len(cand)
    if any(_RSP_RE.search(t) or re.search(r"\bstk\b", t) for top in cand.body[p2:] for x in top.walk()
           for t in x.text_fields()):
        return
    by_type: dict[str, list[str]] = {}
    for off in sorted(slots):
        by_type.setdefault(slots[off], []).append(f"{_slot_name(off)} = {_slot_init(off, slots[off], fr.words)}")
    decls = [from_line(f"{ty} {', '.join(v)};", ir.INDENT) for ty, v in by_type.items()]
    named = ir.idents(" ".join(v for vs in by_type.values() for v in vs))
    unread = [x for x in f.params if re.fullmatch(r"a_stk\d+", x) and x not in named]
    write_only = [_slot_name(off) for off in sorted(slots) if off not in fr.reads]
    if unread or write_only:  # -Wunused-parameter (their prologue stores are gone), -Wunused-but-set-variable
        decls.append(from_line(" ".join(f"(void){x};" for x in unread + write_only), ir.INDENT))
    cand.body[p2 - 1 : p2 - 1] = decls
    f.body[:] = cand.body
    f.invalidate()
    ctx.bump("stack_slots_promoted", len(slots))


# Parameter recovery: which of the uniform signature's parameters a function reads, and zeros at call sites for
# the ones its callees never read.
GPR_PARAMS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
_DIRECT_CALL_RE = re.compile(r"\b(?:__)?svm_va_([0-9a-fA-F]{8})\(")
_ZERO_ARG_RE = re.compile(r"^(?:0|0ULL|0LL|0U|__m128\{\})$")


def signature_names(n_args: int) -> list[str] | None:
    """Parameter names of the lifted signature with `n_args` parameters (6 GPRs, stack words, 8 XMMs)."""
    if n_args < 14:
        return None
    return [*GPR_PARAMS, *(f"a_stk{i}" for i in range(n_args - 14)), *(f"a_xmm{i}" for i in range(8))]


def zero_unused_args(f: Function, summaries: dict[int, frozenset[str]]) -> int:
    """At direct calls to a function with a summary, replaces each argument it never reads with a zero."""
    count = 0

    def fn(text: str) -> str:
        nonlocal count
        out, pos = [], 0
        for a, b, m, args in call_args(text, _DIRECT_CALL_RE):
            used = summaries.get(int(m.group(1), 16))
            parts = ir.split_top(args, ",")
            names = signature_names(len(parts))
            if used is None or names is None:
                continue
            new = []
            for name, arg in zip(names, parts):
                arg_s = arg.strip()
                if name in used or _ZERO_ARG_RE.match(arg_s) or ir.is_impure(arg_s):
                    new.append(arg_s)
                else:
                    new.append("__m128{}" if name.startswith("a_xmm") else "0ULL")
                    count += 1
            out += [text[pos:a], text[a : a + len(m.group(0))] + ", ".join(new) + ")"]
            pos = b
        return "".join(out) + text[pos:]

    for top in f.body:
        for n in top.walk():
            if n.kind != "raw" and any(_DIRECT_CALL_RE.search(t) for t in n.text_fields()):
                map_text(n, fn)
    f.invalidate()
    return count


def used_params(f: Function, summaries: dict[int, frozenset[str]]) -> frozenset[str]:
    """The parameters `f` may read: registers and XMMs live at entry (strong liveness, calls reading only what
    their callees read), and the stack words its body loads (all of them when a stack address escapes)."""
    params = f.params
    if not f.body:
        return frozenset(params)
    cand = f.copy()
    dead_flags(cand, Ctx({}))  # flag writes in `add rsp` blocks would hide the frame
    zero_unused_args(cand, summaries)
    live = ir.live_at_entry(cand)
    used = {x for x in params if not x.startswith("a_stk") and x in live}
    fr = frame(cand)
    stk = [x for x in params if x.startswith("a_stk")]
    if fr is None:
        used |= set(stk)
    else:
        words = {off // 8 for off in fr.reads if off >= 0} | {(off + _SLOT_TYPES[fr.slots[off]] - 1) // 8
                                                               for off in fr.reads if off >= 0}
        used |= {x for x in stk if int(x[5:]) in words}
    return frozenset(used)


def referenced_params(f: Function) -> set[str]:
    return set(f.params) & ir.idents("\n".join(t for top in f.body for x in top.walk() for t in x.text_fields()))


def keep_params_referenced(f: Function, before: set[str]) -> None:
    """`(void)p;` for each parameter the body mentioned before a pass and no longer does (-Wunused-parameter)."""
    lost = [x for x in f.params if x in before - referenced_params(f)]
    if lost:
        at = prologue_len(f)
        f.body[at:at] = [from_line(" ".join(f"(void){x};" for x in lost), ir.INDENT)]
        f.invalidate()


def param_recovery(f: Function, ctx: Ctx) -> None:
    if ctx.summaries:
        before = referenced_params(f)
        ctx.bump("call_args_zeroed", zero_unused_args(f, ctx.summaries))
        keep_params_referenced(f, before)


def dead_stores(f: Function, ctx: Ctx) -> None:
    """Writes to locals (registers, YMM registers, promoted slots) that no path reads, when the right-hand side
    neither calls nor reads memory; strong liveness, so a chain of dead assignments goes at once. The prologue
    is left alone. Block temporaries and parameters it leaves unused are pruned or marked, so it compiles alone."""
    before = referenced_params(f)
    for _ in range(16):
        g = ir.graph(f.body)
        _live_in, live_out = ir.solve_liveness(f, g, strong=True)
        loc = f.locals
        prologue = {id(x) for top in f.body[:prologue_len(f)] for x in top.walk()}  # keeps the entry marker
        dead = []
        for i, (k, n) in enumerate(g.items):
            if n is None or k != "stmt" or id(n) in prologue or n.kind not in ("assign", "raw"):
                continue
            d, _u = ir.item_defs_uses(k, n, loc)
            if not ir.is_pure_def(k, n, d) or d & live_out[i]:
                continue
            if n.kind == "assign" and (ir.is_impure(n.a["expr"]) or ir.reads_memory(n.a["expr"])):
                continue
            dead.append(n)
        if not dead:
            break
        for n in dead:
            ir.remove(n, f)
        f.invalidate()
        ctx.bump("dead_stores_removed", len(dead))
    _prune_slot_decls(f)
    unused_temps(f, Ctx({}))
    keep_params_referenced(f, before)


_SLOT_NAME_RE = re.compile(r"^(?:var_[0-9a-f]+|arg_[0-9a-f]+|ret_slot)$")


def _prune_slot_decls(f: Function) -> None:
    """Promoted-slot declarators (stack_slots) that nothing mentions any more."""
    for holder, _i, n in list(holders(f.body)):
        if n.kind != "decl":
            continue
        m = re.match(r"^((?:u?int(?:8|16|32|64)_t|float|double))\s+(.+)$", n.a["text"], re.S)
        if not m:
            continue
        parts = ir.split_top(m.group(2), ",")
        names = [re.match(r"\s*(\w+)", x).group(1) for x in parts]
        if not names or not all(_SLOT_NAME_RE.match(x) for x in names):
            continue
        others = ir.idents("\n".join(t for top in f.body for x in top.walk() if x is not n and not (
            x.kind == "expr" and ir.VOID_USE_RE.match(x.a["expr"])) for t in x.text_fields()))
        keep = [x.strip() for x, nm in zip(parts, names) if nm in others]
        if len(keep) == len(parts):
            continue
        gone = {nm for nm in names if nm not in others}
        for v in [x for top in f.body for x in top.walk() if x.kind == "expr" and ir.VOID_USE_RE.match(x.a["expr"])
                  and ir.idents(x.a["expr"]) & gone]:
            ir.remove(v, f)
        at_ok = any(x is n for x in holder)
        if not at_ok:
            continue
        at = next(j for j, x in enumerate(holder) if x is n)
        if keep:
            new = from_line(f"{m.group(1)} {', '.join(keep)};", n.indent, n)
            for k in ("_prologue_end",):
                if n.a.get(k):
                    new.a[k] = True
            holder[at] = new
        else:
            if n.a.get("_prologue_end") and at > 0:
                holder[at - 1].a["_prologue_end"] = True
            del holder[at]
    f.invalidate()


# ---- `this`, fields and virtual slots -------------------------------------------------------------------------
_CAST_WRAP_RE = re.compile(r"^static_cast<u?int64_t>\((.*)\)$", re.S)


def strip_casts(e: str) -> str:
    e = strip_parens(e)
    while (m := _CAST_WRAP_RE.match(e)) and strip_parens("(" + m.group(1) + ")") != "(" + m.group(1) + ")":
        e = strip_parens(m.group(1))
    return e


def base_offset(addr: str) -> tuple[str, int] | None:
    """(V, K) for an address `V` or `V + K` (K a literal), else None."""
    m = re.fullmatch(r"([A-Za-z_]\w*)(?:\s*([+-])\s*(.+))?", strip_parens(addr), re.S)
    if not m:
        return None
    if not m.group(2):
        return m.group(1), 0
    k = int_const(m.group(3))
    return None if k is None else (m.group(1), k if m.group(2) == "+" else -k)


def track_copies(f: Function, g: ir.Graph, seeds: frozenset[tuple[str, str]],
                 derive: Callable[[str, frozenset[tuple[str, str]]], str | None] | None = None,
                 gen: Callable[[Node], set[tuple[str, str]]] | None = None) -> list[Any]:
    """Forward dataflow of (variable, tag) facts: a variable keeps the tag of the value copied into it
    (`x = y`, 64-bit casts allowed) and loses its tags when anything else writes it. `derive(rhs, state)` may give
    a tag for other right-hand sides; `gen(node)` adds facts after any statement. Returns the facts before each
    graph item (None where unreached)."""
    loc = f.locals

    def transfer(kind: str, n: Node | None, st: frozenset[tuple[str, str]]) -> frozenset[tuple[str, str]]:
        if n is None or kind != "stmt":
            return st
        d, _u = ir.item_defs_uses(kind, n, loc)
        written = {v for v in d if v != ir.MEM}
        extra = gen(n) if gen is not None else set()
        if not written and not extra:
            return st
        new = {fact for fact in st if fact[0] not in written} | extra
        if n.kind == "assign" and n.a["op"] == "=" and re.fullmatch(r"[A-Za-z_]\w*", n.a["dst"]):
            rhs = strip_casts(n.a["expr"])
            tags = {t for v, t in st if v == rhs} if re.fullmatch(r"[A-Za-z_]\w*", rhs) else set()
            if derive is not None and (t := derive(rhs, st)) is not None:
                tags.add(t)
            new |= {(n.a["dst"], t) for t in tags}
        return frozenset(new)

    def meet(xs: list[frozenset[tuple[str, str]]]) -> frozenset[tuple[str, str]]:
        out = xs[0]
        for x in xs[1:]:
            out &= x
        return out

    return ir.forward(g, seeds, transfer, meet)


def sanitize(name: str) -> str:
    out = re.sub(r"\W+", "_", name.replace("::", "__")).strip("_")
    return out if out and not out[0].isdigit() else "c_" + out


def method_class(ctx: Ctx) -> str | None:
    """The class of `this` (rdi at entry) for a recovered method, constructor or destructor."""
    rec = (ctx.sym_map or {}).get(ctx.va) if ctx.va is not None else None
    if not rec or rec.get("role") not in ("vtable_slot", "ctor", "dtor"):
        return None
    return rec.get("class_name") or None


_LAYOUT_TYPES = {"vptr": "uint64_t", "i8": "uint8_t", "i16": "uint16_t", "i32": "uint32_t", "i64": "uint64_t",
                 "f32": "float", "f64": "double"}


def layout_members(fields: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    """(offset, type, name) of the members a packed struct can give a recovered layout: no overlaps, no vectors."""
    out: list[tuple[int, str, str]] = []
    end = 0
    for fd in sorted(fields, key=lambda x: int(x["offset"])):
        off, ty = int(fd["offset"]), _LAYOUT_TYPES.get(fd.get("kind", ""))
        if ty is None or off < end:
            continue
        out.append((off, ty, "vptr" if fd["kind"] == "vptr" else f"f_{off:x}"))
        end = off + _SLOT_TYPES[ty]
    return out


def layout_struct(cls: str, members: list[tuple[int, str, str]]) -> list[str]:
    name = f"{sanitize(cls)}_fields"
    guard = f"SVM_FIELDS_{sanitize(cls)}"
    body, at = [], 0
    for off, ty, nm in members:
        if off > at:
            body.append(f"    uint8_t _pad_{at:x}[{off - at}];")
        body.append(f"    {ty} {nm};  // +0x{off:x}")
        at = off + _SLOT_TYPES[ty]
    return [f"#ifndef {guard}", f"#define {guard}",
            f"struct __attribute__((packed, may_alias)) {name} {{  // {cls}, recovered layout", *body, "};",
            "#endif"]


def _add_preamble(f: Function, lines: list[str]) -> None:
    if lines[0] not in f.preamble:
        f.preamble.extend(lines)


def _this_facts(f: Function) -> tuple[ir.Graph, list[Any]]:
    g = ir.graph(f.body)

    def derive(rhs: str, st: frozenset[tuple[str, str]]) -> str | None:
        m = re.fullmatch(r"svm::rd<uint64_t>\((.*)\)", rhs, re.S)
        bo = base_offset(m.group(1)) if m else None
        return "vptr" if bo and bo[1] == 0 and (bo[0], "this") in st else None

    return g, track_copies(f, g, frozenset({("rdi", "this")}), derive)


def field_names(f: Function, ctx: Ctx) -> None:
    """Loads and stores through `this` (any register still holding rdi's entry value) at the offset of a recovered
    field of the method's class, with that field's type -> `self->f_<off>` on a packed struct of the layout."""
    cls = method_class(ctx)
    members = layout_members((ctx.struct_layouts or {}).get(cls, [])) if cls else []
    if not members:
        return
    by_off = {off: (ty, nm) for off, ty, nm in members}
    g, facts = _this_facts(f)
    count = 0

    def rewrite(st: frozenset[tuple[str, str]]) -> Callable[[str], str]:
        def fn(text: str) -> str:
            nonlocal count
            out, pos = [], 0
            for a, b, m, arg in call_args(text, _RD_HEAD_RE):
                bo = base_offset(arg)
                if bo and (bo[0], "this") in st and by_off.get(bo[1], ("", ""))[0] == m.group(1):
                    out += [text[pos:a], f"self->{by_off[bo[1]][1]}"]
                    pos = b
                    count += 1
            return "".join(out) + text[pos:]
        return fn

    stores: list[tuple[Node, str]] = []
    for i, (kind, n) in enumerate(g.items):
        st = facts[i]
        if n is None or kind == "nop" or st is None or not any(v == "this" for _x, v in st):
            continue
        if n.kind == "store" and (bo := base_offset(n.a["addr"])) and (bo[0], "this") in st \
                and by_off.get(bo[1], ("", ""))[0] == n.a["ty"]:
            n.a["value"] = rewrite(st)(n.a["value"])
            stores.append((n, f"self->{by_off[bo[1]][1]}"))
            continue
        if n.kind in ("raw",) or n.kind in ("if", "dowhile", "switch", "branch") and kind != "test":
            continue
        map_text(n, rewrite(st))
    for n, member in stores:
        for holder, i, x in holders(f.body):
            if x is n:
                m = ir.node("expr", n.indent, expr=f"{member} = {n.a['value']}")
                m.trail, m.va = n.trail, n.va
                holder[i] = m
                count += 1
                break
    if not count:
        return
    _add_preamble(f, layout_struct(cls, members))
    at = prologue_len(f)
    f.body[at:at] = [from_line(f"auto* const self = reinterpret_cast<{sanitize(cls)}_fields*>(rdi);", ir.INDENT)]
    f.invalidate()
    ctx.bump("fields_named", count)


def _slot_names(slots: list[int | None], sym_map: dict[int, dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for k, va in enumerate(slots):
        sym = (sym_map.get(va) or {}).get("symbol", "") if va is not None else ""
        short = re.sub(r"\(.*$", "", sym).rsplit("::", 1)[-1] if sym else ("pure" if va is None else f"vfunc_{k}")
        nm = "dtor" if short.startswith("~") else sanitize(short) or f"vfunc_{k}"
        names.append(nm if nm not in names else f"{nm}_{k}")
    return names


def virtual_calls(f: Function, ctx: Ctx) -> None:
    """Loads from the vtable of `this` (`rd(rd(this) + 8*n)`) -> `rd(vptr + Class_vtable::<slot name>)`, the name
    taken from the function the class's primary vtable holds at that slot."""
    cls = method_class(ctx)
    slots = ctx.vtables.get(cls) if cls else None
    if not slots:
        return
    names = _slot_names(slots, ctx.sym_map or {})
    vt = f"{sanitize(cls)}_vtable"
    g, facts = _this_facts(f)
    used: set[int] = set()

    def rewrite(st: frozenset[tuple[str, str]]) -> Callable[[str], str]:
        def fn(text: str) -> str:
            out, pos = [], 0
            for a, b, m, arg in call_args(text, _RD_HEAD_RE):
                bo = base_offset(arg)
                if m.group(1) == "uint64_t" and bo and (bo[0], "vptr") in st and bo[1] >= 0 and bo[1] % 8 == 0 \
                        and bo[1] // 8 < len(names):
                    out += [text[pos:a], f"svm::rd<uint64_t>({bo[0]} + {vt}::{names[bo[1] // 8]})"]
                    pos = b
                    used.add(bo[1] // 8)
            return "".join(out) + text[pos:]
        return fn

    for i, (kind, n) in enumerate(g.items):
        st = facts[i]
        if n is None or kind == "nop" or st is None or not any(v == "vptr" for _x, v in st) or n.kind == "raw":
            continue
        if n.kind in ("if", "dowhile", "switch", "branch") and kind != "test":
            continue
        map_text(n, rewrite(st))
    if not used:
        return
    consts = ", ".join(f"{nm} = 0x{8 * k:x}" for k, nm in enumerate(names))
    _add_preamble(f, [f"#ifndef SVM_VTABLE_{sanitize(cls)}", f"#define SVM_VTABLE_{sanitize(cls)}",
                      f"struct {vt} {{ static constexpr uint64_t {consts}; }};  // {cls}, recovered vtable slots",
                      "#endif"])
    f.invalidate()
    ctx.bump("virtual_slots_named", len(used))


# ---- switch recovery -----------------------------------------------------------------------------------------------
_SW_EXPR_RE = re.compile(r"^([A-Za-z_]\w*) - svm::va\(0\)$")
_CASE_RE = re.compile(r"^0x([0-9a-fA-F]+)ULL$")
_VA_CONST_RE = re.compile(r"^svm::va\((0x[0-9a-fA-F]+|\d+)U?L?L?\)$")
_JT_LOAD_RE = re.compile(r"svm::rd<u?int32_t>\(")


def _add_block_base(n: Node, tvar: str) -> str | None:
    """X for a flag block computing `tvar = tvar + X` (64-bit; flag lines allowed), or for `tvar += X`."""
    if n.kind == "assign" and n.a["dst"] == tvar and n.a["op"] == "+=":
        x = strip_casts(n.a["expr"])
        return x if re.fullmatch(r"[A-Za-z_]\w*", x) else None
    if n.kind != "block":
        return None
    ts = [line_text(_without_trail(c)) for c in _kids(n)]
    core = [t for t in ts if not re.match(r"fl_\w+ = ", t)]
    if len(core) != 4:
        return None
    ma = re.fullmatch(r"uint64_t _a = (?:static_cast<uint64_t>\()?(\w+)\)?;", core[0])
    mb = re.fullmatch(r"uint64_t _b = (?:static_cast<uint64_t>\()?(\w+)\)?;", core[1])
    ok = core[2] == "uint64_t _r = static_cast<uint64_t>(_a + _b);" and core[3] == f"{tvar} = static_cast<uint64_t>(_r);"
    if not (ma and mb and ok):
        return None
    if ma.group(1) == tvar:
        return mb.group(1)
    return ma.group(1) if mb.group(1) == tvar else None


def switch_recovery(f: Function, ctx: Ctx) -> None:
    """`switch (t - svm::va(0)) { case <address>: goto L; ... }` over a table of 32-bit offsets
    (`t = sext(rd<u32>(base + i*4)); t += base`, base a constant address in a read-only segment) ->
    `switch (jt_<va>) { case 0: case 2: goto L; ... }` on the index i, with the entries read from the image. An
    index past the entries read (they stop at the first one that is not a case) falls through to the original
    switch, which stays after it."""
    if ctx.read_image is None:
        return
    g = ir.graph(f.body)

    def derive(rhs: str, _st: frozenset[tuple[str, str]]) -> str | None:
        m = _VA_CONST_RE.match(rhs)
        return f"va:{int(m.group(1), 0)}" if m else None

    facts = track_copies(f, g, frozenset(), derive)
    at = {id(n): i for i, (k, n) in enumerate(g.items) if n is not None and k != "nop"}
    decls: list[str] = []
    for holder, _i, sw in list(holders(f.body)):
        if sw.kind != "switch" or not (m := _SW_EXPR_RE.match(sw.a["expr"])):
            continue
        tvar = m.group(1)
        targets: dict[int, str] = {}
        ok = True
        for c in sw.body or []:
            kids = [x for x in c.body or [] if x.kind != "blank"]
            mc = _CASE_RE.match(c.a.get("value", "").replace("case ", "", 1).strip())
            if c.kind == "case" and mc and len(kids) == 1 and kids[0].kind == "goto":
                targets[int(mc.group(1), 16)] = kids[0].a["target"]
            elif not (c.kind == "case" and c.a.get("value") == "default"):
                ok = False
        j = next(k for k, x in enumerate(holder) if x is sw)
        prev = [x for x in holder[max(0, j - 4) : j] if x.kind not in ("blank", "comment")]
        if not ok or not targets or len(prev) < 2:
            continue
        add, load = prev[-1], prev[-2]
        base_var = _add_block_base(add, tvar)
        if base_var is None or load.kind != "assign" or load.a["dst"] != tvar or load.a["op"] != "=" \
                or id(load) not in at:
            continue
        loads = list(call_args(load.a["expr"], _JT_LOAD_RE))
        if len(loads) != 1 or "static_cast<int32_t>(svm::rd" not in load.a["expr"].replace(" ", ""):
            continue
        mi = re.fullmatch(rf"{base_var}\s*\+\s*\(*\s*(\w+)\s*\*\s*4ULL\s*\)*", strip_parens(loads[0][3]))
        st = facts[at[id(load)]] or frozenset()
        table = next((int(t[3:]) for v, t in st if v == base_var and t.startswith("va:")), None)
        if not mi or table is None or mi.group(1) == base_var:
            continue
        index: dict[int, str] = {}
        for k in range(4096):
            raw = ctx.read_image(table + 4 * k, 4)
            if raw is None or len(raw) != 4:
                break
            tgt = (table + int.from_bytes(raw, "little", signed=True)) & 0xFFFFFFFFFFFFFFFF
            if tgt not in targets:
                break
            index[k] = targets[tgt]
        if not index:
            continue
        name = f"jt_{(sw.va if sw.va is not None else table):x}"
        by_label: dict[str, list[int]] = {}
        for k, lab in index.items():
            by_label.setdefault(lab, []).append(k)
        ind = sw.indent + ir.INDENT
        cases = [ir.node("case", ind, value=": ".join(f"case {k}" for k in ks), body=[ir.node("goto", target=lab)])
                 for lab, ks in sorted(by_label.items(), key=lambda kv: kv[1][0])]
        # every case jumps away, so an index without one falls through to the original switch
        holder.insert(j, ir.node("switch", sw.indent, expr=name, body=cases))
        k_load = next(k for k, x in enumerate(holder) if x is load)
        holder.insert(k_load, from_line(f"{name} = {mi.group(1)};", load.indent))
        decls.append(name)
    if not decls:
        return
    at_p = prologue_len(f)
    f.body[at_p:at_p] = [from_line(f"uint64_t {', '.join(d + ' = 0' for d in decls)};", ir.INDENT)]
    f.invalidate()
    ctx.bump("switches_recovered", len(decls))


# ---- call-argument typing ------------------------------------------------------------------------------------------
_YMM_READ_RE = re.compile(r"\bymm\[(\d)\]\.lo\.(f32|f64)\(")


_XMM_IN_RE = re.compile(r"^ymm\[(\d)\]\.lo = svm::Xmm::from_ps\((a_xmm\d)\)$")


def param_kinds(f: Function, used: Iterable[str]) -> tuple[dict[str, str], list[tuple[int, str, str]]]:
    """For each read parameter: `ptr` (an integer parameter, or a copy of it, used as a load or store address),
    `int` (any other integer parameter), `f32`/`f64` (an XMM parameter only read as a scalar of that width), `vec`
    (any other XMM parameter) or `stk` (a stack word). Also returns the flows (callee VA, callee parameter, own
    integer parameter) of parameters passed unchanged to a direct callee, so a pointer kind can propagate."""
    g = ir.graph(f.body)

    def gen(n: Node) -> set[tuple[str, str]]:
        m = _XMM_IN_RE.match(line_text(_without_trail(n))[:-1]) if n.kind == "assign" else None
        return {(f"ymm_{m.group(1)}", m.group(2))} if m else set()

    facts = track_copies(f, g, frozenset((x, x) for x in GPR_PARAMS), gen=gen)
    ptr: set[str] = set()
    fp: dict[str, set[str]] = {}
    flows: list[tuple[int, str, str]] = []
    for i, (kind, n) in enumerate(g.items):
        st = facts[i]
        if n is None or kind == "nop" or not st:
            continue
        text = " ".join(n.text_fields()) if kind != "test" else (n.a["expr"] if n.kind == "switch" else n.a["cond"])
        addrs = [arg for _a, _b, _m, arg in call_args(text, _RD_HEAD_RE)]
        if n.kind == "store" and kind == "stmt":
            addrs.append(n.a["addr"])
        for addr in addrs:
            if mb := re.match(r"\(*\s*([A-Za-z_]\w*)", addr):
                ptr |= {t for v, t in st if v == mb.group(1) and t in GPR_PARAMS}
        for mk in _YMM_READ_RE.finditer(text):
            for v, t in st:
                if v == f"ymm_{mk.group(1)}":
                    fp.setdefault(t, set()).add(mk.group(2))
        for mv in re.finditer(r"\bymm\[(\d)\](?!\.lo\.f(?:32|64)\()", text):
            for v, t in st:
                if v == f"ymm_{mv.group(1)}":
                    fp.setdefault(t, set()).add("vec")
        for _a, _b, mc, args in call_args(text, _DIRECT_CALL_RE):
            parts = ir.split_top(args, ",")
            names = signature_names(len(parts))
            for name, arg in zip(names or (), parts):
                x = strip_casts(arg)
                if name in GPR_PARAMS and re.fullmatch(r"[A-Za-z_]\w*", x):
                    flows += [(int(mc.group(1), 16), name, t) for v, t in st if v == x and t in GPR_PARAMS]
    out: dict[str, str] = {}
    for x in sorted(used):
        if x.startswith("a_stk"):
            out[x] = "stk"
        elif x.startswith("a_xmm"):
            got = fp.get(x, set())
            out[x] = next(iter(got)) if len(got) == 1 and "vec" not in got else "vec"
        else:
            out[x] = "ptr" if x in ptr else "int"
    return out, flows


def call_arg_types(f: Function, ctx: Ctx) -> None:
    """At direct calls whose callee has typed parameters, each argument the callee reads is marked with its kind:
    `/*ptr*/ rdi`, `/*int*/ rsi`, `/*f64*/ ymm[0].lo.ps()`."""
    typed = {va: k for va, k in ctx.summaries.items() if isinstance(k, dict)}
    if not typed:
        return
    count = 0

    def fn(text: str) -> str:
        nonlocal count
        out, pos = [], 0
        for a, b, m, args in call_args(text, _DIRECT_CALL_RE):
            kinds = typed.get(int(m.group(1), 16))
            parts = ir.split_top(args, ",")
            names = signature_names(len(parts))
            if kinds is None or names is None or "/*" in args:
                continue
            new = []
            for name, arg in zip(names, parts):
                arg_s = arg.strip()
                if name in kinds and kinds[name] != "stk" and not _ZERO_ARG_RE.match(arg_s):
                    new.append(f"/*{kinds[name]}*/ {arg_s}")
                    count += 1
                else:
                    new.append(arg_s)
            out += [text[pos:a], text[a : a + len(m.group(0))] + ", ".join(new) + ")"]
            pos = b
        return "".join(out) + text[pos:]

    for top in f.body:
        for n in top.walk():
            if n.kind != "raw" and any(_DIRECT_CALL_RE.search(t) for t in n.text_fields()):
                map_text(n, fn)
    f.invalidate()
    ctx.bump("call_args_typed", count)


PASS_FUNCS: dict[str, Callable[[Function, Ctx], None]] = {
    "direct_callee_fusion": direct_callee_fusion, "div8_helpers": div8_helpers, "dead_flags": dead_flags,
    "unused_temps": unused_temps, "fallthrough_gotos": fallthrough_gotos, "dead_labels": dead_labels,
    "if_else_diamonds": if_else_diamonds, "forward_skip_ifs": forward_skip_ifs, "identity_folding": identity_folding,
    "condition_fusion": condition_fusion, "do_while_loops": do_while_loops, "cast_cleanup": cast_cleanup,
    "stack_frame_elision": stack_frame_elision, "unused_locals": unused_locals, "musttail": musttail,
    "symbol_comments": symbol_comments, "stack_slots": stack_slots, "dead_stores": dead_stores,
    "param_recovery": param_recovery, "field_names": field_names, "virtual_calls": virtual_calls,
    "switch_recovery": switch_recovery, "call_arg_types": call_arg_types,
}
# dead_labels runs again once structuring has consumed labels.
PIPELINE: tuple[str, ...] = (
    "direct_callee_fusion", "div8_helpers", "dead_flags", "unused_temps", "fallthrough_gotos", "dead_labels",
    "if_else_diamonds", "forward_skip_ifs", "dead_labels", "identity_folding", "condition_fusion", "do_while_loops",
    "cast_cleanup", "switch_recovery", "param_recovery", "stack_slots", "dead_stores", "stack_frame_elision",
    "unused_locals", "virtual_calls", "field_names", "musttail", "symbol_comments", "call_arg_types",
)
