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
from typing import Any, Callable, Iterator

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
    tail = from_line(" ".join(f"(void){s};" for s in present), ir.INDENT) if present else None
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


PASS_FUNCS: dict[str, Callable[[Function, Ctx], None]] = {
    "direct_callee_fusion": direct_callee_fusion, "div8_helpers": div8_helpers, "dead_flags": dead_flags,
    "unused_temps": unused_temps, "fallthrough_gotos": fallthrough_gotos, "dead_labels": dead_labels,
    "if_else_diamonds": if_else_diamonds, "forward_skip_ifs": forward_skip_ifs, "identity_folding": identity_folding,
    "condition_fusion": condition_fusion, "do_while_loops": do_while_loops, "cast_cleanup": cast_cleanup,
    "stack_frame_elision": stack_frame_elision, "unused_locals": unused_locals, "musttail": musttail,
    "symbol_comments": symbol_comments,
}
# dead_labels runs again once structuring has consumed labels.
PIPELINE: tuple[str, ...] = (
    "direct_callee_fusion", "div8_helpers", "dead_flags", "unused_temps", "fallthrough_gotos", "dead_labels",
    "if_else_diamonds", "forward_skip_ifs", "dead_labels", "identity_folding", "condition_fusion", "do_while_loops",
    "cast_cleanup", "stack_frame_elision", "unused_locals", "musttail", "symbol_comments",
)
