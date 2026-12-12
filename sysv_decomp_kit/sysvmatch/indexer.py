"""Build the SQLite function index for a SysV-AMD64 ELF target (schema shared with x64match's ledger).

Function boundaries come from, in order of trust:
  1. ``.eh_frame`` FDEs located through PT_GNU_EH_FRAME (present in stripped release builds, PS4 included),
  2. ``.symtab`` STT_FUNC symbols when section headers survive,
  3. an optional CSV (``--functions-csv`` with ``va,size`` hex/int columns) for functions without unwind info
     (e.g. ``.ctors`` initializers recovered by recover_ctors),
  4. entry points with no size: ``.symtab`` functions of size 0, code pointers in RELATIVE relocations
     (``.init_array``, function tables) and ``DT_INIT``/``DT_FINI``. Each one that is not inside a known function
     runs to the next known start (source ``symtab0``, ``reloc`` or ``dynamic``),
  5. direct ``call``/``jmp`` targets outside every known function (source ``call``; target ``discover_call_targets``),
     found again from each new function until nothing new appears.
PLT stubs (``.plt``, ``.plt.got``, ``.plt.sec``) are not functions even when the linker gave them FDEs.

The index records size buckets, code hashes, the direct-call graph (``call rel32``), Tarjan SCCs with
bottom-up DAG depth (lift leaves first), PLT call counts (target ``plt_csv``), candidate vtables (runs of
>=2 consecutive RELATIVE relocations pointing at function starts) and an empty verification ledger.

Usage: python -m sysvmatch.indexer            (target from $SYSVMATCH_TARGET; writes target db_path)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sqlite3
import struct
import time
from collections import defaultdict
from pathlib import Path

from sysvmatch import target as _T

PT_DYNAMIC, PT_GNU_EH_FRAME, PT_SCE_DYNLIBDATA = 2, 0x6474E550, 0x61000000
DT_RELA, DT_RELASZ, DT_SCE_RELA, DT_SCE_RELASZ = 7, 8, 0x6100002F, 0x61000031
DT_INIT, DT_FINI = 12, 13
_PLT_HEADS = (b"\xff\x25", b"\xff\x35", b"\xf2\xff\x25", b"\x68")


def plt_like(code: bytes) -> bool:
    """True for a PLT range: every 16- or 8-byte entry starts with a PLT instruction (after an optional endbr64)."""

    def heads(step: int) -> bool:
        for i in range(0, len(code), step):
            e = code[i : i + step]
            if e[:4] == b"\xf3\x0f\x1e\xfa":
                e = e[4:]
            if not e.startswith(_PLT_HEADS):
                return False
        return True

    n = len(code)
    return n >= 8 and ((n % 16 == 0 and heads(16)) or (n % 8 == 0 and heads(8)))

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE functions (
    va INTEGER PRIMARY KEY, end_va INTEGER NOT NULL, size INTEGER NOT NULL, file_offset INTEGER NOT NULL,
    name TEXT NOT NULL, section TEXT NOT NULL, source TEXT NOT NULL, is_ctor INTEGER NOT NULL,
    size_bucket TEXT NOT NULL, subsystem TEXT NOT NULL, code_sha256 TEXT NOT NULL,
    call_out_count INTEGER NOT NULL, call_in_count INTEGER NOT NULL, plt_call_count INTEGER NOT NULL,
    scc_id INTEGER NOT NULL, dag_depth INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'unverified', verified_method TEXT DEFAULT NULL
);
CREATE TABLE imports (
    va INTEGER PRIMARY KEY, got_va INTEGER NOT NULL, kind TEXT NOT NULL, library TEXT NOT NULL,
    module TEXT NOT NULL, nid TEXT NOT NULL, resolved_name TEXT NOT NULL, call_count INTEGER NOT NULL
);
CREATE TABLE calls (caller_va INTEGER NOT NULL, callee_va INTEGER NOT NULL, call_count INTEGER NOT NULL,
                    PRIMARY KEY (caller_va, callee_va));
CREATE TABLE vtables (vtable_va INTEGER PRIMARY KEY, slot_count INTEGER NOT NULL);
CREATE TABLE vtable_slots (vtable_va INTEGER NOT NULL, slot_index INTEGER NOT NULL, func_va INTEGER NOT NULL,
                           PRIMARY KEY (vtable_va, slot_index));
CREATE TABLE verification_ledger (
    va INTEGER PRIMARY KEY, func_name TEXT NOT NULL, tier TEXT NOT NULL, status TEXT NOT NULL,
    src_file TEXT NOT NULL, src_sha256 TEXT NOT NULL, bin_sha256 TEXT NOT NULL, compiler_flags TEXT NOT NULL,
    max_ulp INTEGER NOT NULL, kill_rate REAL NOT NULL, test_count INTEGER NOT NULL, verified_at TEXT NOT NULL,
    body_kind TEXT NOT NULL DEFAULT 'lifted', evidence TEXT NOT NULL DEFAULT '', reference TEXT NOT NULL DEFAULT 'original',
    rewrite_group TEXT NOT NULL DEFAULT ''
);
"""


def assign_size_bucket(sz: int) -> str:
    if sz <= 128:
        return "<=128"
    if sz <= 512:
        return "129..512"
    if sz <= 2048:
        return "513..2048"
    if sz <= 4096:
        return "2049..4096"
    return ">4096"


# ---- ELF helpers ----------------------------------------------------------------------------------------------
def _phdrs(elf: bytes) -> list[tuple[int, int, int, int, int, int]]:
    e_phoff = struct.unpack_from("<Q", elf, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 54)
    out = []
    for i in range(e_phnum):
        p_type, p_flags, p_off, p_va, _pa, p_fsz, p_msz, _al = struct.unpack_from("<IIQQQQQQ", elf, e_phoff + i * e_phentsize)
        out.append((p_type, p_flags, p_off, p_va, p_fsz, p_msz))
    return out


def _uleb(buf: bytes, p: int) -> tuple[int, int]:
    v = sh = 0
    while True:
        b = buf[p]
        p += 1
        v |= (b & 0x7F) << sh
        sh += 7
        if not b & 0x80:
            return v, p


def _sleb(buf: bytes, p: int) -> tuple[int, int]:
    v = sh = 0
    while True:
        b = buf[p]
        p += 1
        v |= (b & 0x7F) << sh
        sh += 7
        if not b & 0x80:
            if b & 0x40:
                v -= 1 << sh
            return v, p


def _read_enc(buf: bytes, p: int, enc: int, pc_va: int, datarel_va: int) -> tuple[int, int]:
    """Decode a DW_EH_PE-encoded pointer at file position p (pc_va = vaddr of that position)."""
    fmt = enc & 0x0F
    if fmt == 0x00:
        v, n = struct.unpack_from("<Q", buf, p)[0], 8
    elif fmt == 0x01:
        v, q = _uleb(buf, p)
        n = q - p
    elif fmt == 0x02:
        v, n = struct.unpack_from("<H", buf, p)[0], 2
    elif fmt == 0x03:
        v, n = struct.unpack_from("<I", buf, p)[0], 4
    elif fmt == 0x04:
        v, n = struct.unpack_from("<Q", buf, p)[0], 8
    elif fmt == 0x09:
        v, q = _sleb(buf, p)
        n = q - p
    elif fmt == 0x0A:
        v, n = struct.unpack_from("<h", buf, p)[0], 2
    elif fmt == 0x0B:
        v, n = struct.unpack_from("<i", buf, p)[0], 4
    elif fmt == 0x0C:
        v, n = struct.unpack_from("<q", buf, p)[0], 8
    else:
        raise ValueError(f"unsupported DW_EH_PE format 0x{enc:02x}")
    app = enc & 0x70
    if app == 0x10:
        v += pc_va
    elif app == 0x30:
        v += datarel_va
    return v & 0xFFFFFFFFFFFFFFFF, p + n


def eh_frame_functions(t: _T.Target) -> dict[int, int]:
    """{start_rva: size} from every FDE listed in .eh_frame_hdr."""
    elf = t.elf_bytes
    hdr = next((p for p in _phdrs(elf) if p[0] == PT_GNU_EH_FRAME), None)
    if hdr is None:
        return {}
    _ty, _fl, h_off, h_va, _fsz, _msz = hdr
    version, eh_ptr_enc, fde_count_enc, table_enc = elf[h_off : h_off + 4]
    if version != 1:
        return {}
    p = h_off + 4
    _eh_frame_ptr, p = _read_enc(elf, p, eh_ptr_enc, h_va + (p - h_off), h_va)
    fde_count, p = _read_enc(elf, p, fde_count_enc, h_va + (p - h_off), h_va)
    base = t.base_vaddr
    funcs: dict[int, int] = {}
    cie_cache: dict[int, int] = {}
    for _ in range(fde_count):
        _loc, p = _read_enc(elf, p, table_enc, h_va + (p - h_off), h_va)
        fde_va, p = _read_enc(elf, p, table_enc, h_va + (p - h_off), h_va)
        fo = t.va_to_off(fde_va - base)
        if fo is None:
            continue
        length = struct.unpack_from("<I", elf, fo)[0]
        if length in (0, 0xFFFFFFFF):
            continue
        cie_rel = struct.unpack_from("<I", elf, fo + 4)[0]
        cie_fo = fo + 4 - cie_rel
        enc = cie_cache.get(cie_fo)
        if enc is None:
            enc = _cie_fde_encoding(elf, cie_fo)
            cie_cache[cie_fo] = enc
        q = fo + 8
        pc_begin, q = _read_enc(elf, q, enc, fde_va + (q - fo), h_va)
        pc_range, q = _read_enc(elf, q, enc & 0x0F, 0, 0)
        if pc_begin and pc_range:
            funcs[pc_begin - base] = pc_range
    return funcs


def _cie_fde_encoding(elf: bytes, cie_fo: int) -> int:
    q = cie_fo + 8 + 1  # length, CIE id, version
    aug_end = elf.index(b"\x00", q)
    aug = elf[q:aug_end].decode("ascii", "replace")
    q = aug_end + 1
    _, q = _uleb(elf, q)  # code alignment
    _, q = _sleb(elf, q)  # data alignment
    _, q = _uleb(elf, q)  # return register
    enc = 0x00
    if aug.startswith("z"):
        _, q = _uleb(elf, q)
        for ch in aug[1:]:
            if ch == "R":
                enc = elf[q]
                q += 1
            elif ch == "P":
                penc = elf[q]
                q += 1
                _, q = _read_enc(elf, q, penc & 0x0F, 0, 0)
            elif ch == "L":
                q += 1
    return enc


def symtab_functions(t: _T.Target) -> dict[int, tuple[int, str]]:
    """{rva: (size, name)} from .symtab (else .dynsym) STT_FUNC (empty without section headers); size may be 0."""
    elf = t.elf_bytes
    e_shoff = struct.unpack_from("<Q", elf, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", elf, 58)
    if not e_shoff or not e_shnum or e_shoff + e_shnum * e_shentsize > len(elf):
        return {}
    secs = [struct.unpack_from("<IIQQQQIIQQ", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    out: dict[int, tuple[int, str]] = {}
    for s in sorted(secs, key=lambda s: s[1] == 2):  # SHT_DYNSYM first, so SHT_SYMTAB names win
        if s[1] not in (2, 11):
            continue
        strtab = secs[s[6]]
        for k in range(s[5] // 24):
            st_name, st_info, _oth, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", elf, s[4] + k * 24)
            if (st_info & 0xF) == 2 and st_value and st_shndx:  # size 0: sized later from the next start
                end = elf.index(b"\x00", strtab[4] + st_name)
                out[st_value - t.base_vaddr] = (st_size, elf[strtab[4] + st_name : end].decode("utf-8", "replace"))
    return out


def relative_relocs(t: _T.Target) -> list[tuple[int, int]]:
    """[(r_off_rva, addend_rva)] for R_X86_64_RELATIVE (PS4 DT_SCE_RELA or standard DT_RELA)."""
    elf = t.elf_bytes
    phs = _phdrs(elf)
    dyn = next((p for p in phs if p[0] == PT_DYNAMIC), None)
    dynlib = next((p for p in phs if p[0] == PT_SCE_DYNLIBDATA), None)
    if dyn is None:
        return []
    tags: dict[int, int] = {}
    for pos in range(dyn[2], dyn[2] + dyn[4], 16):
        tag, val = struct.unpack_from("<QQ", elf, pos)
        if tag == 0:
            break
        tags.setdefault(tag, val)
    if dynlib is not None and DT_SCE_RELASZ in tags:
        start, size = dynlib[2] + tags[DT_SCE_RELA], tags[DT_SCE_RELASZ]
    elif DT_RELASZ in tags:
        fo = t.va_to_off(tags[DT_RELA] - t.base_vaddr)
        if fo is None:
            return []
        start, size = fo, tags[DT_RELASZ]
    else:
        return []
    out = []
    for i in range(size // 24):
        r_off, r_info, r_add = struct.unpack_from("<QQq", elf, start + i * 24)
        if (r_info & 0xFFFFFFFF) == 8:
            out.append((r_off - t.base_vaddr, r_add - t.base_vaddr))
    return out


def dynamic_entry_points(t: _T.Target) -> list[int]:
    """DT_INIT / DT_FINI RVAs (standard ELF dynamic section)."""
    elf = t.elf_bytes
    dyn = next((p for p in _phdrs(elf) if p[0] == PT_DYNAMIC), None)
    if dyn is None:
        return []
    out = []
    for pos in range(dyn[2], dyn[2] + dyn[4], 16):
        tag, val = struct.unpack_from("<QQ", elf, pos)
        if tag == 0:
            break
        if tag in (DT_INIT, DT_FINI) and val:
            out.append(val - t.base_vaddr)
    return out


def size_entry_points(found: dict[int, tuple[int, str, str]], entries: dict[int, tuple[str, str]],
                      code_end: int) -> dict[int, tuple[int, str, str]]:
    """Give each sizeless entry (rva -> (name, source)) the range up to the next known start; drop entries that
    fall inside a known function."""
    import bisect

    sized = {va: v for va, v in found.items() if v[0] > 0}
    starts = sorted(sized)
    out = dict(sized)
    all_starts = sorted(set(starts) | set(entries))
    for va, (name, source) in sorted(entries.items()):
        if va in sized:
            continue
        i = bisect.bisect_right(starts, va) - 1
        if i >= 0 and starts[i] <= va < starts[i] + sized[starts[i]][0]:
            continue
        j = bisect.bisect_right(all_starts, va)
        end = all_starts[j] if j < len(all_starts) else code_end
        if end > va:
            out[va] = (min(end, code_end) - va, name, source)
    return out


def _stub_jump(b: bytes) -> bool:
    """`[endbr64] [bnd] jmp [rip+disp32]`: a PLT entry, not a function."""
    i = 4 if b[:4] == b"\xf3\x0f\x1e\xfa" else 0
    i += 1 if b[i : i + 1] == b"\xf2" else 0
    return b[i : i + 2] == b"\xff\x25"


def discover_call_targets(t: _T.Target, base: dict[int, tuple[int, str, str]], entries: dict[int, tuple[str, str]],
                          code_lo: int, code_end: int, rounds: int = 16) -> dict[int, tuple[int, str, str]]:
    """Add direct call/jmp targets that no known function contains, re-sizing the estimated ranges each round."""
    import bisect

    from capstone import CS_ARCH_X86, CS_MODE_64, Cs

    md = Cs(CS_ARCH_X86, CS_MODE_64)
    found = size_entry_points(base, entries, code_end)
    base_starts = sorted(base)
    scanned: dict[int, int] = {}
    for _ in range(rounds):
        added: dict[int, tuple[str, str]] = {}
        for va, (sz, _name, _src) in found.items():
            if scanned.get(va) == sz:
                continue
            scanned[va] = sz
            for insn in md.disasm(t.read(va, sz) or b"", va):
                if insn.mnemonic not in ("call", "jmp") or not insn.op_str.startswith("0x"):
                    continue
                tgt = int(insn.op_str, 16)
                if not (code_lo <= tgt < code_end) or va <= tgt < va + sz or tgt in found or tgt in entries:
                    continue
                i = bisect.bisect_right(base_starts, tgt) - 1
                if i >= 0 and base_starts[i] <= tgt < base_starts[i] + base[base_starts[i]][0]:
                    continue
                if _stub_jump(t.read(tgt, 16) or b""):
                    continue
                added.setdefault(tgt, (f"sub_{tgt:08x}", "call"))
        if not added:
            break
        entries = {**entries, **added}
        found = size_entry_points(base, entries, code_end)
    return found


def iterative_tarjan_scc(nodes: list[int], adj: dict[int, list[int]]) -> tuple[dict[int, int], list[list[int]]]:
    """Iterative Tarjan; SCCs come out sinks-first (callee SCC ids < caller SCC ids)."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    scc_id_map: dict[int, int] = {}
    sccs: list[list[int]] = []
    for start in nodes:
        if start in indices:
            continue
        call_stack = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)
        while call_stack:
            v, ei = call_stack[-1]
            nbrs = adj.get(v, ())
            if ei < len(nbrs):
                call_stack[-1] = (v, ei + 1)
                w = nbrs[ei]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack and lowlink[v] < lowlink[call_stack[-1][0]]:
                    lowlink[call_stack[-1][0]] = lowlink[v]
                if lowlink[v] == indices[v]:
                    cid = len(sccs)
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc_id_map[w] = cid
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return scc_id_map, sccs


def build_index(t: _T.Target, functions_csv: Path | None = None, out: Path | None = None) -> Path:
    t0 = time.time()
    elf = t.elf_bytes
    lay = t.layout
    assert lay is not None

    found: dict[int, tuple[int, str, str]] = {}
    for va, sz in eh_frame_functions(t).items():
        found[va] = (sz, f"sub_{va:08x}", "eh_frame")
    for va, (sz, name) in symtab_functions(t).items():
        prev = found.get(va)
        found[va] = (prev[0] if prev else sz, name, prev[2] if prev else "symtab")
    if functions_csv is not None:
        with functions_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                va = int(str(row["va"]), 0)
                sz = int(str(row["size"]), 0)
                found.setdefault(va, (sz, row.get("name") or f"sub_{va:08x}", "csv"))
    found = {va: v for va, v in found.items() if lay.code_start <= va < lay.code_end}
    found = {va: v for va, v in found.items() if not (v[0] and plt_like(t.read(va, v[0]) or b""))}
    entries: dict[int, tuple[str, str]] = {va: (v[1], "symtab0") for va, v in found.items() if v[0] == 0}
    for _off, add in relative_relocs(t):
        if lay.code_start <= add < lay.code_end and add not in found:
            entries.setdefault(add, (f"sub_{add:08x}", "reloc"))
    for va in dynamic_entry_points(t):
        if lay.code_start <= va < lay.code_end and va not in found:
            entries.setdefault(va, (f"sub_{va:08x}", "dynamic"))
    discover = t.discover_call_targets
    if discover is None:
        discover = not any(p[0] == PT_SCE_DYNLIBDATA for p in _phdrs(elf))
    base = {va: v for va, v in found.items() if v[0] > 0}
    if discover:
        found = discover_call_targets(t, base, entries, lay.code_start, lay.code_end)
    else:
        found = size_entry_points(base, entries, lay.code_end)

    ctor_vas: set[int] = set()
    if t.ctors_csv is not None and t.ctors_csv.exists():
        with t.ctors_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                for cell in row:
                    try:
                        if cell.strip().lower().startswith("0x"):
                            ctor_vas.add(int(cell, 16))
                    except ValueError:
                        pass

    plt: dict[int, dict[str, str]] = {}
    if t.plt_csv is not None and t.plt_csv.exists():
        with t.plt_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                plt[int(row["plt_va"], 16)] = row

    func_vas = set(found)
    edges: dict[tuple[int, int], int] = defaultdict(int)
    adj: dict[int, list[int]] = defaultdict(list)
    out_c: dict[int, int] = defaultdict(int)
    in_c: dict[int, int] = defaultdict(int)
    plt_c: dict[int, int] = defaultdict(int)
    imp_c: dict[int, int] = defaultdict(int)
    rows = []
    for va, (sz, name, src) in sorted(found.items()):
        fo = t.va_to_off(va)
        code = elf[fo : fo + sz] if fo is not None else b""
        pos = 0
        while sz >= 5:
            idx = code.find(b"\xe8", pos, max(0, sz - 4))
            if idx == -1:
                break
            tgt = va + idx + 5 + struct.unpack_from("<i", code, idx + 1)[0]
            if tgt in func_vas:
                if (va, tgt) not in edges:
                    adj[va].append(tgt)
                    out_c[va] += 1
                    in_c[tgt] += 1
                edges[(va, tgt)] += 1
            elif tgt in plt:
                edges[(va, tgt)] += 1
                plt_c[va] += 1
                imp_c[tgt] += 1
            pos = idx + 1
        sub = "core"
        for lo, hi, nm in t.subsystems:
            if lo <= va < hi:
                sub = nm
                break
        rows.append([va, va + sz, sz, fo or 0, name, ".text", src, 1 if va in ctor_vas else 0,
                     assign_size_bucket(sz), sub, hashlib.sha256(code).hexdigest() if code else ""])

    scc_map, sccs = iterative_tarjan_scc(sorted(func_vas), adj)
    depth = [0] * len(sccs)
    for cid, comp in enumerate(sccs):
        best = -1
        for u in comp:
            for v in adj.get(u, ()):
                vc = scc_map[v]
                if vc != cid and depth[vc] > best:
                    best = depth[vc]
        depth[cid] = best + 1 if best >= 0 else 0

    ptrs = sorted((off, add) for off, add in relative_relocs(t) if add in func_vas and not lay.is_code_ptr(off))
    vtables: list[tuple[int, int]] = []
    slots: list[tuple[int, int, int]] = []
    i = 0
    while i < len(ptrs):
        j = i
        while j + 1 < len(ptrs) and ptrs[j + 1][0] == ptrs[j][0] + 8:
            j += 1
        if j > i:
            vtables.append((ptrs[i][0], j - i + 1))
            slots.extend((ptrs[i][0], k - i, ptrs[k][1]) for k in range(i, j + 1))
        i = j + 1

    db = out or t.db_path
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("bin_name", t.elf_path.name),
        ("bin_sha256", hashlib.sha256(elf).hexdigest()),
        ("abi", "sysv_amd64"),
        ("function_count", str(len(rows))),
    ])
    conn.executemany(
        "INSERT INTO functions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'unverified',NULL)",
        [r + [out_c[r[0]], in_c[r[0]], plt_c[r[0]], scc_map[r[0]], depth[scc_map[r[0]]]] for r in rows],
    )
    conn.executemany("INSERT INTO imports VALUES (?,?,?,?,?,?,?,?)", [
        (va, int(r.get("got_plt_va", "0") or "0", 16), "plt", r.get("library", ""), r.get("module", ""),
         r.get("nid", ""), r.get("resolved_name", ""), imp_c[va]) for va, r in plt.items()
    ])
    conn.executemany("INSERT INTO calls VALUES (?,?,?)", [(a, b, n) for (a, b), n in edges.items()])
    conn.executemany("INSERT INTO vtables VALUES (?,?)", vtables)
    conn.executemany("INSERT INTO vtable_slots VALUES (?,?,?)", slots)
    conn.commit()
    conn.close()
    print(f"[indexer] {len(rows):,} functions, {len(edges):,} call edges, {len(sccs):,} SCCs, "
          f"{len(vtables):,} vtables -> {db} ({time.time() - t0:.1f}s)", flush=True)
    return db


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--functions-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    build_index(_T.get_target(), args.functions_csv, args.out)


if __name__ == "__main__":
    main()
