"""Class, method and field names from Itanium C++ RTTI, vtables and strings (roadmap 2.6).

Writes ``recovered_symbols.json`` (the target's ``recovered_symbols`` path, else ``<work_dir>/recovered_symbols.json``),
which de-obfuscation reads for symbol comments and field annotations. Every source is target-independent:

- Typeinfo objects: ``[vptr into a __cxxabiv1 type_info vtable][pointer to the mangled name][bases]``. The vptr is
  recognized by its import name when the image has one, else by shape (a pointer shared by several objects whose
  second word points at a mangled type name). ``__si_class_type_info`` gives one base; ``__vmi_class_type_info``
  gives several, with offsets.
- Vtables: ``[offset to top][typeinfo][function pointers...]``. A slot belongs to the most basic class whose
  primary vtable holds the same function at that index; a slot after a function that calls ``operator delete``
  marks the pair as the complete and deleting destructors.
- Constructors and destructors: a function that stores a class's vtable address point through ``this``.
- Strings: ``__PRETTY_FUNCTION__``-style strings name the function that references them.
- Fields: offsets and widths that a class's own methods access through ``this``.

    python -m sysvmatch.recover_symbols [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import struct
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RIP

from sysvmatch import target as _T

PT_DYNAMIC = 2
DT_NULL, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_RELASZ, DT_PLTRELSZ, DT_JMPREL = 0, 5, 6, 7, 8, 2, 23
R_X86_64_64, R_X86_64_GLOB_DAT, R_X86_64_JUMP_SLOT, R_X86_64_RELATIVE = 1, 6, 7, 8

TYPEINFO_VTABLES = {
    "_ZTVN10__cxxabiv117__class_type_infoE": "class",
    "_ZTVN10__cxxabiv120__si_class_type_infoE": "si",
    "_ZTVN10__cxxabiv121__vmi_class_type_infoE": "vmi",
}
PURE_VIRTUAL = ("__cxa_pure_virtual", "__cxa_deleted_virtual")
_TYPE_NAME_RE = re.compile(r"^(?:N|Z|St|\d)[A-Za-z0-9_$.]*$")
_PRETTY_RE = re.compile(r"((?:[A-Za-z_]\w*::)+~?[A-Za-z_]\w*)\s*\(")
_CALLER_SAVED = {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"}


# --------------------------------------------------------------------------- image


class Image:
    """Pointers in the target as the loader would see them: relocated slots first, else raw in-image values."""

    def __init__(self, t: _T.Target):
        self.t = t
        self.rel: dict[int, int] = {}  # slot -> target (image-relative)
        self.sym: dict[int, tuple[str, int]] = {}  # slot -> (imported symbol, addend)
        self.size = max((s.vaddr + s.memsz for s in t.segments), default=0) - t.base_vaddr
        self._read_dynamic()
        try:
            from sysvmatch.indexer import relative_relocs

            for off, add in relative_relocs(t):
                self.rel.setdefault(off, add)
        except Exception:
            pass

    def _read_dynamic(self) -> None:
        t, elf, base = self.t, self.t.elf_bytes, self.t.base_vaddr
        e_phoff = struct.unpack_from("<Q", elf, 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 54)
        dyn = None
        for i in range(e_phnum):
            p_type, _f, p_off, _va, _pa, p_fsz, _m, _a = struct.unpack_from("<IIQQQQQQ", elf, e_phoff + i * e_phentsize)
            if p_type == PT_DYNAMIC:
                dyn = (p_off, p_fsz)
        if dyn is None:
            return
        tags: dict[int, int] = {}
        for pos in range(dyn[0], dyn[0] + dyn[1], 16):
            tag, val = struct.unpack_from("<qQ", elf, pos)
            if tag == DT_NULL:
                break
            tags.setdefault(tag, val)
        symtab = t.va_to_off(tags[DT_SYMTAB] - base) if DT_SYMTAB in tags else None
        strtab = t.va_to_off(tags[DT_STRTAB] - base) if DT_STRTAB in tags else None
        for tab, size_tag in ((DT_RELA, DT_RELASZ), (DT_JMPREL, DT_PLTRELSZ)):
            if tab not in tags:
                continue
            off = t.va_to_off(tags[tab] - base)
            if off is None:
                continue
            for p in range(off, off + tags.get(size_tag, 0), 24):
                r_off, r_info, r_add = struct.unpack_from("<QQq", elf, p)
                rtype, rsym = r_info & 0xFFFFFFFF, r_info >> 32
                slot = r_off - base
                if rtype == R_X86_64_RELATIVE:
                    self.rel[slot] = r_add - base
                elif rtype in (R_X86_64_64, R_X86_64_GLOB_DAT, R_X86_64_JUMP_SLOT) and symtab is not None and strtab is not None:
                    st_name, _i, _o, st_shndx, st_value, _s = struct.unpack_from("<IBBHQQ", elf, symtab + 24 * rsym)
                    end = elf.find(b"\x00", strtab + st_name)
                    name = elf[strtab + st_name : end].decode("ascii", "replace")
                    add = r_add if rtype == R_X86_64_64 else 0
                    if st_shndx != 0:
                        self.rel[slot] = st_value - base + add
                    else:
                        self.sym[slot] = (name, add)

    def u64(self, rva: int) -> int | None:
        b = self.t.read(rva, 8)
        return None if b is None or len(b) < 8 else struct.unpack("<Q", b)[0]

    def i64(self, rva: int) -> int | None:
        v = self.u64(rva)
        return None if v is None else v - (1 << 64) if v >> 63 else v

    def ptr(self, rva: int) -> int | None:
        """The image-relative address this slot points to, or None (import, not a pointer, out of the image)."""
        if rva in self.rel:
            return self.rel[rva]
        if rva in self.sym:
            return None
        v = self.u64(rva)
        if v is None:
            return None
        r = v - self.t.base_vaddr
        return r if 0 < r < self.size else None

    def cstr(self, rva: int, limit: int = 512) -> str | None:
        b = self.t.read(rva, limit)
        if not b:
            return None
        end = b.find(b"\x00")
        if end <= 0:
            return None
        s = b[:end]
        if any(c < 0x20 or c > 0x7E for c in s):
            return None
        return s.decode("ascii")

    def plt_import(self, va: int) -> str | None:
        """The imported name a PLT stub jumps to (`jmp [rip+slot]`, optionally after endbr64 / bnd)."""
        b = self.t.read(va, 16)
        if not b:
            return None
        i = 4 if b[:4] == b"\xf3\x0f\x1e\xfa" else 0
        if b[i : i + 1] == b"\xf2":
            i += 1
        if b[i : i + 2] != b"\xff\x25":
            return None
        slot = va + i + 6 + struct.unpack_from("<i", b, i + 2)[0]
        s = self.sym.get(slot)
        return s[0] if s else None


# --------------------------------------------------------------------------- names


def _mini_demangle(s: str) -> str | None:
    """Nested source names (`N3app4BaseE`, `St9exception`, `3Foo`); None for anything else."""
    def source(p: int) -> tuple[str | None, int]:
        m = re.match(r"\d+", s[p:])
        if not m:
            return None, p
        n, p = int(m.group(0)), p + len(m.group(0))
        ident = s[p : p + n]
        if len(ident) != n:
            return None, p
        return ("(anonymous namespace)" if ident.startswith("_GLOBAL__N") else ident), p + n

    parts: list[str] = []
    if s.startswith("N"):
        p = 1
        if s.startswith("St", p):
            parts.append("std")
            p += 2
        while p < len(s) and s[p] != "E":
            ident, p = source(p)
            if ident is None:
                return None
            parts.append(ident)
        if p != len(s) - 1:
            return None
    else:
        p = 0
        if s.startswith("St"):
            parts.append("std")
            p = 2
        ident, p = source(p)
        if ident is None or p != len(s):
            return None
        parts.append(ident)
    return "::".join(parts)


def demangle(names: list[str], prefix: str = "_ZTS", strip: str = "typeinfo name for ") -> dict[str, str]:
    """Demangle with c++filt (or llvm-cxxfilt) when present; type names fall back to a small demangler."""
    out: dict[str, str] = {}
    tool = shutil.which("c++filt") or shutil.which("llvm-cxxfilt")
    if tool and names:
        try:
            r = subprocess.run([tool], input="\n".join(prefix + n for n in names) + "\n", capture_output=True,
                               text=True, timeout=60)
            for n, line in zip(names, r.stdout.splitlines()):
                if line != prefix + n:
                    out[n] = line[len(strip):] if line.startswith(strip) else line
        except (OSError, subprocess.SubprocessError):
            pass
    for n in names:
        if n not in out and prefix == "_ZTS":
            out[n] = _mini_demangle(n) or n
    return out


# --------------------------------------------------------------------------- RTTI


@dataclass
class TypeInfo:
    va: int
    mangled: str
    kind: str  # class, si, vmi
    name: str = ""
    bases: list[tuple[int, int, bool]] = field(default_factory=list)  # (typeinfo va, offset, virtual)
    size: int = 16


@dataclass
class Vtable:
    address_point: int  # the value stored in an object's vptr: first function slot
    typeinfo: int
    offset_to_top: int
    slots: list[int | None]  # function VAs (None: pure virtual)


def find_typeinfos(img: Image) -> dict[int, TypeInfo]:
    slots = sorted(set(img.rel) | set(img.sym))
    cands: dict[int, tuple[Any, str]] = {}
    for s in slots:
        np = img.ptr(s + 8)
        if np is None:
            continue
        nm = img.cstr(np, 400)
        if not nm or not _TYPE_NAME_RE.match(nm):
            continue
        key: Any = ("sym", img.sym[s][0]) if s in img.sym else ("ptr", img.ptr(s))
        if key[1] is None:
            continue
        cands[s] = (key, nm)
    shared = Counter(k for k, _ in cands.values())
    out: dict[int, TypeInfo] = {}
    for s, (key, nm) in cands.items():
        kind = TYPEINFO_VTABLES.get(key[1]) if key[0] == "sym" else None
        if kind is None:
            if key[0] == "sym" or shared[key] < 2:  # another import, or a lone pointer pair
                continue
            kind = "?"
        out[s] = TypeInfo(s, nm, kind)
    for ti in out.values():
        if ti.kind == "?":  # shape: a base pointer, else a vmi base list, else a root class
            b = img.ptr(ti.va + 16)
            cnt = (img.u64(ti.va + 16) or 0) >> 32
            if b in out:
                ti.kind = "si"
            elif 1 <= cnt <= 64 and all(img.ptr(ti.va + 24 + 16 * i) in out for i in range(cnt)):
                ti.kind = "vmi"
            else:
                ti.kind = "class"
        if ti.kind == "si":
            b = img.ptr(ti.va + 16)
            if b is not None:
                ti.bases = [(b, 0, False)]
            ti.size = 24
        elif ti.kind == "vmi":
            cnt = (img.u64(ti.va + 16) or 0) >> 32
            for i in range(min(cnt, 64)):
                b = img.ptr(ti.va + 24 + 16 * i)
                of = img.i64(ti.va + 32 + 16 * i) or 0
                if b is not None:
                    ti.bases.append((b, of >> 8, bool(of & 1)))
            ti.size = 24 + 16 * cnt
    names = demangle(sorted({ti.mangled for ti in out.values()}))
    for ti in out.values():
        ti.name = names.get(ti.mangled, ti.mangled)
    return out


def find_vtables(img: Image, tis: dict[int, TypeInfo], funcs: set[int]) -> list[Vtable]:
    inside = [(ti.va, ti.va + ti.size) for ti in tis.values()]
    refs: dict[int, list[int]] = defaultdict(list)
    for slot, tgt in img.rel.items():
        if tgt in tis:
            refs[tgt].append(slot)
    out: list[Vtable] = []
    for ti_va, slots in refs.items():
        for t_slot in sorted(slots):
            if any(lo <= t_slot < hi for lo, hi in inside) or (t_slot - 8) in img.rel or (t_slot - 8) in img.sym:
                continue
            ott = img.i64(t_slot - 8)
            if ott is None or ott > 0 or ott < -(1 << 20) or ott % 4:
                continue
            fns: list[int | None] = []
            k = t_slot + 8
            while True:
                s = img.sym.get(k)
                if s and s[0] in PURE_VIRTUAL:
                    fns.append(None)
                elif (p := img.ptr(k)) is not None and p in funcs:
                    fns.append(p)
                else:
                    break
                k += 8
            if fns:
                out.append(Vtable(t_slot + 8, ti_va, ott, fns))
    return out


# --------------------------------------------------------------------------- code facts


@dataclass
class CodeFacts:
    calls: set[int] = field(default_factory=set)  # direct call / jmp targets outside the function
    imports: set[str] = field(default_factory=set)  # PLT imports it calls
    this_vptr_stores: list[int] = field(default_factory=list)  # address points stored at [this + 0], in order
    this_access: list[tuple[int, int, str]] = field(default_factory=list)  # (offset, size, kind) through this
    strings: list[str] = field(default_factory=list)


def _access_kind(size: int, xmm: bool) -> str:
    if xmm:
        return {4: "f32", 8: "f64", 16: "v128", 32: "v256"}.get(size, f"x{size * 8}")
    return {1: "i8", 2: "i16", 4: "i32", 8: "i64"}.get(size, f"b{size}")


def scan_function(img: Image, md: Cs, va: int, size: int, address_points: set[int]) -> CodeFacts:
    facts = CodeFacts()
    code = img.t.read(va, size)
    if not code:
        return facts
    alias = {"rdi"}  # registers holding `this`
    vreg: dict[str, int] = {}  # register -> vtable address point it holds
    seen_str: set[int] = set()
    for ins in md.disasm(code, va):
        mn, ops = ins.mnemonic, ins.operands
        regs = [ins.reg_name(o.reg) for o in ops if o.type == X86_OP_REG]
        if mn in ("call", "jmp") and ops and ops[0].type == X86_OP_IMM:
            tgt = ops[0].imm
            if not va <= tgt < va + size:
                facts.calls.add(tgt)
                name = img.plt_import(tgt)
                if name:
                    facts.imports.add(name)
            if mn == "call":
                alias -= _CALLER_SAVED
                for r in _CALLER_SAVED:
                    vreg.pop(r, None)
            continue
        if mn == "call":
            alias -= _CALLER_SAVED
            continue
        # loads of a constant address: lea r, [rip+X] / mov r, [rip+GOT]
        if len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM and ops[1].mem.base == X86_REG_RIP:
            dst = ins.reg_name(ops[0].reg)
            tgt = ins.address + ins.size + ops[1].mem.disp
            alias.discard(dst)
            vreg.pop(dst, None)
            if mn == "lea":
                if tgt in address_points:
                    vreg[dst] = tgt
                elif tgt not in seen_str and (s := img.cstr(tgt)) is not None and len(s) >= 4 and not img.t.layout.is_code_ptr(tgt):
                    seen_str.add(tgt)
                    facts.strings.append(s)
            elif mn == "mov" and img.ptr(tgt) in address_points:
                vreg[dst] = img.ptr(tgt)
            continue
        xmm = any(r.startswith(("xmm", "ymm")) for r in regs)
        for i, o in enumerate(ops):
            if o.type != X86_OP_MEM or o.mem.index != 0 or o.mem.base == 0:
                continue
            base = ins.reg_name(o.mem.base)
            if base not in alias:
                continue
            if i == 0 and mn == "mov" and len(ops) == 2 and ops[1].type == X86_OP_REG and o.mem.disp == 0 \
                    and ins.reg_name(ops[1].reg) in vreg:
                facts.this_vptr_stores.append(vreg[ins.reg_name(ops[1].reg)])
                facts.this_access.append((0, 8, "vptr"))
            elif i == 0 and mn == "mov" and len(ops) == 2 and ops[1].type == X86_OP_IMM and o.mem.disp == 0 \
                    and (ops[1].imm - img.t.base_vaddr) in address_points:
                facts.this_vptr_stores.append(ops[1].imm - img.t.base_vaddr)
                facts.this_access.append((0, 8, "vptr"))
            elif mn != "lea" and 0 <= o.mem.disp < 0x10000:
                facts.this_access.append((o.mem.disp, o.size, _access_kind(o.size, xmm)))
        # register copies keep `this`; any other write drops it
        if mn == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].size == 8:
            src, dst = ins.reg_name(ops[1].reg), ins.reg_name(ops[0].reg)
            if src in alias:
                alias.add(dst)
            else:
                alias.discard(dst)
            if src in vreg:
                vreg[dst] = vreg[src]
            else:
                vreg.pop(dst, None)
        elif ops and ops[0].type == X86_OP_REG and mn not in ("cmp", "test", "push"):
            dst = ins.reg_name(ops[0].reg)
            alias.discard(dst)
            vreg.pop(dst, None)
            full = {"edi": "rdi", "esi": "rsi", "ebx": "rbx", "eax": "rax"}.get(dst)
            if full:
                alias.discard(full)
                vreg.pop(full, None)
    return facts


# --------------------------------------------------------------------------- recovery


def recover(t: _T.Target | None = None) -> dict[str, Any]:
    t = t or _T.get_target()
    img = Image(t)
    con = sqlite3.connect(f"file:{t.db_path}?mode=ro", uri=True)
    rows = con.execute("SELECT va, size, name FROM functions WHERE size > 0 ORDER BY va").fetchall()
    con.close()
    funcs = {va for va, _, _ in rows}
    tis = find_typeinfos(img)
    vts = find_vtables(img, tis, funcs)
    by_ap = {v.address_point: v for v in vts}
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    facts = {va: scan_function(img, md, va, sz, set(by_ap)) for va, sz, _ in rows}

    cls_of = {ti.va: ti.name for ti in tis.values()}
    primary: dict[str, Vtable] = {}
    for v in vts:
        nm = cls_of[v.typeinfo]
        if v.offset_to_top == 0 and (nm not in primary or len(v.slots) > len(primary[nm].slots)):
            primary[nm] = v
    bases = {ti.name: [(cls_of.get(b, f"0x{b:x}"), off, virt) for b, off, virt in ti.bases] for ti in tis.values()}

    def primary_base(c: str) -> str | None:
        return next((b for b, off, virt in bases.get(c, []) if off == 0 and not virt), None)

    def owner(c: str, i: int, depth: int = 0) -> str:
        f = primary[c].slots[i]
        b = primary_base(c)
        if depth < 32 and b in primary and i < len(primary[b].slots) and primary[b].slots[i] == f:
            return owner(b, i, depth + 1)
        return c

    functions: dict[int, dict[str, Any]] = {}

    def name(va: int, symbol: str, role: str, source: str, cls: str | None = None, **extra: Any) -> None:
        if va in functions and functions[va]["role"] != "thunk":
            return
        rec = {"symbol": symbol, "role": role, "source": source, **extra}
        if cls:
            rec["class_name"] = cls
        functions[va] = rec

    def deletes(va: int | None) -> bool:
        return va is not None and any(n.startswith(("_ZdlPv", "_ZdaPv")) for n in facts.get(va, CodeFacts()).imports)

    # destructors: a deleting-destructor slot right after the complete destructor
    # (the complete destructor of a class with a trivial body can be an alias of its base's: then it is the base's)
    for c, v in primary.items():
        for i in range(1, len(v.slots)):
            if deletes(v.slots[i]) and v.slots[i - 1] is not None and not deletes(v.slots[i - 1]):
                for j, label in ((i - 1, ""), (i, " [deleting]")):
                    o = owner(c, j)
                    name(v.slots[j], f"{o}::~{o.rsplit('::', 1)[-1]}{label}", "dtor", "rtti", o, slot=j)
                break
    for c, v in primary.items():
        for i, f in enumerate(v.slots):
            if f is not None:
                o = owner(c, i)
                name(f, f"{o}::vfunc_{i}", "vtable_slot", "rtti", o, slot=i)
    for v in vts:
        if v.offset_to_top != 0:
            c = cls_of[v.typeinfo]
            for i, f in enumerate(v.slots):
                if f is not None and f not in functions:
                    functions[f] = {"symbol": f"{c}::thunk_{i}_at_{-v.offset_to_top}", "role": "thunk", "source": "rtti",
                                    "class_name": c, "slot": i}

    # constructors (and destructors not seen in a vtable): stores of a class's vptr through `this`
    def is_base(b: str, d: str, depth: int = 0) -> bool:
        return depth < 32 and any(x == b or is_base(b, x, depth + 1) for x, _o, _v in bases.get(d, []))

    for va, fx in facts.items():
        stored = [cls_of[by_ap[ap].typeinfo] for ap in fx.this_vptr_stores if by_ap[ap].offset_to_top == 0]
        if not stored or (va in functions and functions[va]["role"] in ("vtable_slot", "dtor")):
            continue
        most = [c for c in stored if not any(is_base(c, o) for o in stored if o != c)]
        c = most[-1] if most else stored[-1]
        short = c.rsplit("::", 1)[-1]
        if stored[0] == c:  # derived first, then bases: a destructor
            name(va, f"{c}::{short}" if len(stored) == 1 else f"{c}::~{short}", "ctor" if len(stored) == 1 else "dtor",
                 "vtable_store", c)
        else:
            name(va, f"{c}::{short}", "ctor", "vtable_store", c)

    # strings: a pretty-function name for its own function
    for va, fx in facts.items():
        hits = [m.group(1) for s in fx.strings for m in _PRETTY_RE.finditer(s)]
        if len(set(hits)) != 1:
            continue
        hint = hits[0]
        rec = functions.get(va)
        cls = hint.rsplit("::", 1)[0]
        if rec is None:
            name(va, hint, "string_hint", "string", cls if cls in primary else None)
        elif rec.get("class_name") == cls and rec["role"] == "vtable_slot":
            rec["symbol"], rec["source"] = hint, "rtti+string"

    # symbols the image still has win over recovered names; the class stays
    named = [(va, n) for va, _sz, n in rows if not n.startswith("sub_")]
    dem = demangle([n for _, n in named if n.startswith("_Z")], prefix="", strip="")
    for va, n in named:
        rec = functions.setdefault(va, {"role": "symbol", "source": "symtab"})
        rec["symbol"] = dem.get(n, n)

    # fields: what a class's own methods access through `this`
    layouts: dict[str, list[dict[str, Any]]] = {}
    per_cls: dict[str, dict[int, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for va, rec in functions.items():
        c = rec.get("class_name")
        if c and rec["role"] in ("vtable_slot", "ctor", "dtor"):
            for off, sz, kind in facts[va].this_access:
                per_cls[c][off][(sz, kind)] += 1
    for c, offs in per_cls.items():  # a field is as wide as its widest access (narrower reads take a part)
        layouts[c] = []
        for off, cnt in sorted(offs.items()):
            width = max(sz for sz, _k in cnt)
            kind = max(((n, k) for (sz, k), n in cnt.items() if sz == width), key=lambda x: (x[0], x[1]))[1]
            layouts[c].append({"offset": off, "size": width, "kind": kind})

    classes = {}
    for ti in sorted(tis.values(), key=lambda x: x.name):
        classes[ti.name] = {
            "typeinfo": f"0x{ti.va:x}",
            "kind": ti.kind,
            "bases": [{"name": b, "offset": off, "virtual": virt} for b, off, virt in bases[ti.name]],
            "vtables": [{"address_point": f"0x{v.address_point:x}", "offset_to_top": v.offset_to_top,
                         "slots": [f"0x{f:x}" if f is not None else None for f in v.slots]}
                        for v in vts if v.typeinfo == ti.va],
        }
    strings = {f"0x{va:x}": fx.strings[:8] for va, fx in facts.items() if fx.strings}
    return {
        "version": 1,
        "classes": classes,
        "functions": {f"0x{va:x}": rec for va, rec in sorted(functions.items())},
        "struct_layouts": layouts,
        "strings": strings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="", help="default: target recovered_symbols, else <work_dir>/recovered_symbols.json")
    args = ap.parse_args(argv)
    t = _T.get_target()
    doc = recover(t)
    out = Path(args.out) if args.out else (t.recovered_symbols or (t.work_dir / "recovered_symbols.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    roles = Counter(r["role"] for r in doc["functions"].values())
    print(f"[recover_symbols] {len(doc['classes'])} classes, {len(doc['functions'])} functions {dict(roles)}, "
          f"{len(doc['struct_layouts'])} layouts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
