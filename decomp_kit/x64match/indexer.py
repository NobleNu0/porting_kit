"""Generic Win64 PE32+ .pdata / .rdata / Capstone function, jump-table, callgraph, and SCC SQLite indexer."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RIP

from x64match.config import TargetConfig
from x64match.sandbox.pe_image import PeSection, parse_pe_metadata, rva_to_off

_COND_JCC_MNEMS = frozenset({
    "ja", "jae", "jb", "jbe", "jc", "jcxz", "jecxz", "jrcxz",
    "je", "jg", "jge", "jl", "jle", "jna", "jnae", "jnb", "jnbe",
    "jnc", "jne", "jng", "jnge", "jnl", "jnle", "jno", "jnp",
    "jns", "jnz", "jo", "jp", "jpe", "jpo", "js", "jz",
})
_UNCOND_STOP_MNEMS = frozenset({"ret", "retf", "iret", "iretd", "iretq", "ud2", "int3", "hlt"})
_AVX_PREFIXES = ("v",)


def _decode_reg_canon(md: Cs, reg_id: int) -> str:
    if not reg_id:
        return ""
    nm = md.reg_name(reg_id) or ""
    aliases = {
        "al": "rax", "ah": "rax", "ax": "rax", "eax": "rax", "rax": "rax",
        "cl": "rcx", "ch": "rcx", "cx": "rcx", "ecx": "rcx", "rcx": "rcx",
        "dl": "rdx", "dh": "rdx", "dx": "rdx", "edx": "rdx", "rdx": "rdx",
        "bl": "rbx", "bh": "rbx", "bx": "rbx", "ebx": "rbx", "rbx": "rbx",
        "spl": "rsp", "sp": "rsp", "esp": "rsp", "rsp": "rsp",
        "bpl": "rbp", "bp": "rbp", "ebp": "rbp", "rbp": "rbp",
        "sil": "rsi", "si": "rsi", "esi": "rsi", "rsi": "rsi",
        "dil": "rdi", "di": "rdi", "edi": "rdi", "rdi": "rdi",
        "r8b": "r8", "r8w": "r8", "r8d": "r8", "r8": "r8",
        "r9b": "r9", "r9w": "r9", "r9d": "r9", "r9": "r9",
        "r10b": "r10", "r10w": "r10", "r10d": "r10", "r10": "r10",
        "r11b": "r11", "r11w": "r11", "r11d": "r11", "r11": "r11",
        "r12b": "r12", "r12w": "r12", "r12d": "r12", "r12": "r12",
        "r13b": "r13", "r13w": "r13", "r13d": "r13", "r13": "r13",
        "r14b": "r14", "r14w": "r14", "r14d": "r14", "r14": "r14",
        "r15b": "r15", "r15w": "r15", "r15d": "r15", "r15": "r15",
    }
    return aliases.get(nm, nm)


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        DROP TABLE IF EXISTS meta;
        DROP TABLE IF EXISTS functions;
        DROP TABLE IF EXISTS calls;
        DROP TABLE IF EXISTS vtables;
        DROP TABLE IF EXISTS vtable_slots;
        DROP TABLE IF EXISTS vtable_ctors;
        DROP TABLE IF EXISTS vtable_parents;
        DROP TABLE IF EXISTS string_refs;
        DROP TABLE IF EXISTS import_refs;
        DROP TABLE IF EXISTS globals;
        DROP TABLE IF EXISTS global_refs;
        DROP TABLE IF EXISTS jump_tables;
        DROP TABLE IF EXISTS class_fields;
        DROP TABLE IF EXISTS mnemonic_stats;
        DROP TABLE IF EXISTS computed_goto_labels;
        DROP TABLE IF EXISTS par_types;
        DROP TABLE IF EXISTS par_fields;
        DROP TABLE IF EXISTS pal_vtable_stubs;
        DROP TABLE IF EXISTS verification_ledger;

        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE functions (
            id INTEGER PRIMARY KEY,
            rva INTEGER UNIQUE NOT NULL,
            end_rva INTEGER NOT NULL,
            size INTEGER NOT NULL,
            zone TEXT NOT NULL,
            in_deg INTEGER NOT NULL,
            out_deg INTEGER NOT NULL,
            has_xmm_save INTEGER NOT NULL,
            is_direct_anchor INTEGER NOT NULL,
            semantic_tag TEXT NOT NULL,
            semantic_conf REAL NOT NULL,
            name TEXT,
            status TEXT NOT NULL,
            verified_method TEXT,
            notes TEXT,
            is_pdata INTEGER NOT NULL,
            insn_count INTEGER NOT NULL,
            features_mask INTEGER NOT NULL,
            body_hash TEXT NOT NULL,
            skel_hash TEXT NOT NULL,
            scc_id INTEGER NOT NULL,
            scc_size INTEGER NOT NULL,
            dag_depth INTEGER NOT NULL
        );
        CREATE TABLE calls (
            caller_id INTEGER NOT NULL,
            callee_id INTEGER NOT NULL,
            kind TEXT NOT NULL
        );
        CREATE TABLE vtables (
            id INTEGER PRIMARY KEY,
            rva INTEGER UNIQUE NOT NULL,
            slot_count INTEGER NOT NULL
        );
        CREATE TABLE vtable_slots (
            vtable_id INTEGER NOT NULL,
            slot_idx INTEGER NOT NULL,
            func_id INTEGER NOT NULL
        );
        CREATE TABLE vtable_ctors (
            vtable_id INTEGER NOT NULL,
            func_id INTEGER NOT NULL
        );
        CREATE TABLE vtable_parents (
            child_vtable_id INTEGER NOT NULL,
            parent_vtable_id INTEGER NOT NULL,
            shared_slots INTEGER NOT NULL
        );
        CREATE TABLE string_refs (
            func_id INTEGER NOT NULL,
            str_rva INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE TABLE import_refs (
            func_id INTEGER NOT NULL,
            dll TEXT NOT NULL,
            func_name TEXT NOT NULL
        );
        CREATE TABLE globals (
            rva INTEGER PRIMARY KEY,
            section TEXT NOT NULL,
            read_count INTEGER NOT NULL,
            write_count INTEGER NOT NULL,
            lea_count INTEGER NOT NULL,
            widths_mask INTEGER NOT NULL
        );
        CREATE TABLE global_refs (
            func_id INTEGER NOT NULL,
            global_rva INTEGER NOT NULL,
            access_mask INTEGER NOT NULL,
            width INTEGER NOT NULL
        );
        CREATE TABLE jump_tables (
            func_id INTEGER NOT NULL,
            table_rva INTEGER NOT NULL,
            target_count INTEGER NOT NULL
        );
        CREATE TABLE class_fields (
            vtable_id INTEGER NOT NULL,
            field_offset INTEGER NOT NULL,
            width INTEGER NOT NULL,
            access_mask INTEGER NOT NULL,
            sample_func_id INTEGER NOT NULL
        );
        CREATE TABLE mnemonic_stats (
            mnemonic TEXT PRIMARY KEY,
            fn_count INTEGER NOT NULL,
            insn_count INTEGER NOT NULL,
            is_avx INTEGER NOT NULL
        );
        CREATE TABLE computed_goto_labels (
            func_id INTEGER NOT NULL,
            label_rva INTEGER NOT NULL,
            reloc_rva INTEGER NOT NULL
        );
        CREATE TABLE par_types (
            init_rva INTEGER PRIMARY KEY,
            static_info_rva INTEGER,
            type_hash INTEGER,
            type_name TEXT,
            struct_size INTEGER,
            align INTEGER,
            flags18 INTEGER,
            is_derived INTEGER,
            base_init_rva INTEGER,
            alloc_rva INTEGER,
            dtor_rva INTEGER
        );
        CREATE TABLE par_fields (
            type_init_rva INTEGER,
            field_name TEXT,
            offset INTEGER,
            type_id INTEGER,
            flags INTEGER
        );
        CREATE TABLE pal_vtable_stubs (
            vtable_id INTEGER NOT NULL,
            vtable_rva INTEGER NOT NULL,
            slot_idx INTEGER NOT NULL,
            func_id INTEGER NOT NULL,
            func_rva INTEGER NOT NULL,
            semantic_tag TEXT NOT NULL,
            zone TEXT NOT NULL
        );
        CREATE TABLE verification_ledger (
            rva INTEGER PRIMARY KEY,
            tier TEXT NOT NULL,
            symbol TEXT NOT NULL,
            src_sha256 TEXT NOT NULL,
            pe_sha256 TEXT NOT NULL,
            compiler_flags TEXT NOT NULL,
            norm_asm_match INTEGER NOT NULL DEFAULT 0,
            verified_at TEXT NOT NULL,
            suite TEXT NOT NULL
        );
    """)


def _extract_strings(raw: bytes, sections: list[PeSection]) -> dict[int, str]:
    out: dict[int, str] = {}
    for sec in sections:
        if sec.is_exec or sec.rsize == 0:
            continue
        data = raw[sec.roff : sec.roff + sec.rsize]
        i = 0
        n = len(data)
        while i < n:
            if 0x20 <= data[i] <= 0x7E:
                j = i
                while j < n and (0x20 <= data[j] <= 0x7E or data[j] in (9, 10, 13)):
                    j += 1
                if j < n and data[j] == 0 and (j - i) >= 4:
                    out[sec.vaddr + i] = data[i:j].decode("ascii", errors="replace")
                    i = j + 1
                    continue
                i = j + 1
            else:
                i += 1
    return out


def _parse_iat(raw: bytes, sections: list[PeSection], data_dirs: list[tuple[int, int]]) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    if len(data_dirs) <= 1:
        return out
    imp_rva, imp_sz = data_dirs[1]
    if not imp_rva or not imp_sz:
        return out
    pos = 0
    while pos + 20 <= imp_sz:
        off = rva_to_off(sections, imp_rva + pos)
        if off is None or off + 20 > len(raw):
            break
        oft, _ts, _fc, name_rva, ft = struct.unpack_from("<IIIII", raw, off)
        if oft == 0 and name_rva == 0 and ft == 0:
            break
        n_off = rva_to_off(sections, name_rva)
        dll = ""
        if n_off is not None:
            end = raw.find(b"\x00", n_off, min(len(raw), n_off + 256))
            if end >= 0:
                dll = raw[n_off:end].decode("ascii", errors="replace").lower()
        ilt_rva = oft if oft != 0 else ft
        idx = 0
        while True:
            ioff = rva_to_off(sections, ilt_rva + idx * 8)
            if ioff is None or ioff + 8 > len(raw):
                break
            val = struct.unpack_from("<Q", raw, ioff)[0]
            if val == 0:
                break
            slot_rva = ft + idx * 8
            if val & (1 << 63):
                out[slot_rva] = (dll, f"ord_{val & 0xFFFF}")
            else:
                h_off = rva_to_off(sections, (val & 0x7FFFFFFF) + 2)
                fn_nm = ""
                if h_off is not None:
                    end = raw.find(b"\x00", h_off, min(len(raw), h_off + 256))
                    if end >= 0:
                        fn_nm = raw[h_off:end].decode("ascii", errors="replace")
                out[slot_rva] = (dll, fn_nm)
            idx += 1
        pos += 20
    return out


def _scan_leaf_function_end(
    md: Cs,
    raw: bytes,
    sections: list[PeSection],
    text_bytes: bytes,
    text_vaddr: int,
    image_base: int,
    start_rva: int,
    hard_limit_rva: int,
) -> int | None:
    """Disassemble from `start_rva` forward to discover a clean non-overlapping non-.pdata leaf function."""
    start_off = start_rva - text_vaddr
    limit_off = min(len(text_bytes), hard_limit_rva - text_vaddr)
    if start_off < 0 or start_off >= limit_off:
        return None
    insns = list(md.disasm(text_bytes[start_off:limit_off], image_base + start_rva))
    if not insns:
        return None

    max_local_target = start_rva
    end_rva: int | None = None
    for idx, ins in enumerate(insns):
        irva = ins.address - image_base
        if irva >= hard_limit_rva:
            break
        mnem = ins.mnemonic.lower()
        if mnem in _COND_JCC_MNEMS or mnem == "jmp":
            if ins.operands and ins.operands[0].type == X86_OP_IMM:
                tgt = int(ins.operands[0].imm) - image_base
                if start_rva <= tgt < hard_limit_rva and tgt > max_local_target:
                    max_local_target = tgt
            elif mnem == "jmp" and ins.operands and ins.operands[0].type != X86_OP_IMM:
                # Probe potential switch jump-table targets to keep all switch arms inside this leaf function
                jts = _detect_jump_tables_for_fn(md, raw, sections, image_base, start_rva, hard_limit_rva, insns[: idx + 1])
                for trva, tcnt in jts:
                    toff = rva_to_off(sections, trva)
                    if toff is not None:
                        for k in range(tcnt):
                            if toff + (k + 1) * 4 <= len(raw):
                                s_off = struct.unpack_from("<i", raw, toff + k * 4)[0]
                                u_val = struct.unpack_from("<I", raw, toff + k * 4)[0]
                                for cand_t in (trva + s_off, u_val):
                                    if start_rva <= cand_t < hard_limit_rva and cand_t > max_local_target:
                                        max_local_target = cand_t
        next_rva = irva + ins.size
        if mnem in _UNCOND_STOP_MNEMS and next_rva > max_local_target:
            end_rva = next_rva
            break
        if mnem == "jmp":
            tgt = None
            if ins.operands and ins.operands[0].type == X86_OP_IMM:
                tgt = int(ins.operands[0].imm) - image_base
            if (tgt is None or not (start_rva <= tgt < hard_limit_rva)) and next_rva > max_local_target:
                end_rva = next_rva
                break
    if end_rva is None or end_rva <= start_rva:
        return None
    return end_rva


def _compute_sccs_and_depths(
    fn_ids: list[int],
    adj: dict[int, set[int]],
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Iterative Tarjan SCC + topological condensed-DAG longest-path depth."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    sccs: list[list[int]] = []

    for root in fn_ids:
        if root in indices:
            continue
        call_stack: list[tuple[int, list[int], int]] = [(root, sorted(adj.get(root, ())), 0)]
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        stack.append(root)
        on_stack.add(root)

        while call_stack:
            v, nbrs, idx = call_stack[-1]
            if idx < len(nbrs):
                call_stack[-1] = (v, nbrs, idx + 1)
                w = nbrs[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(adj.get(w, ())), 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)

    scc_id_map: dict[int, int] = {}
    scc_size_map: dict[int, int] = {}
    for sid, comp in enumerate(sccs):
        csz = len(comp)
        for fid in comp:
            scc_id_map[fid] = sid
            scc_size_map[fid] = csz

    # Tarjan produces SCCs in reverse topological order (sinks first!)
    scc_depth: dict[int, int] = {}
    for sid, comp in enumerate(sccs):
        d = 0
        for u in comp:
            for v in adj.get(u, ()):
                vs = scc_id_map[v]
                if vs != sid:
                    d = max(d, scc_depth[vs] + 1)
        scc_depth[sid] = d

    dag_depth_map = {fid: scc_depth[scc_id_map[fid]] for fid in fn_ids}
    return scc_id_map, scc_size_map, dag_depth_map


def _detect_jump_tables_for_fn(
    md: Cs,
    raw: bytes,
    sections: list[PeSection],
    image_base: int,
    fn_rva: int,
    fn_end_rva: int,
    insns: list[Any],
) -> list[tuple[int, int]]:
    """Detect switch jump tables referenced by indirect `jmp` inside [fn_rva, fn_end_rva)."""
    found: list[tuple[int, int]] = []
    seen_tables: set[int] = set()
    for idx, ins in enumerate(insns):
        if ins.mnemonic.lower() != "jmp":
            continue
        if not ins.operands or ins.operands[0].type == X86_OP_IMM:
            continue

        # Scan backward within same function for table base & optional bound
        table_rva: int | None = None
        bound: int | None = None
        scale_mode: str = "rva32"  # rva32 | va64 | rel32_to_table
        for back in range(idx - 1, max(-1, idx - 18), -1):
            bins = insns[back]
            bmn = bins.mnemonic.lower()
            if bound is None and bmn == "cmp" and len(bins.operands) == 2 and bins.operands[1].type == X86_OP_IMM:
                imm = int(bins.operands[1].imm)
                if 1 <= imm <= 4096:
                    # Check if followed shortly by ja/jae/jb/jbe
                    for fwd in range(back + 1, min(idx, back + 4)):
                        fmn = insns[fwd].mnemonic.lower()
                        if fmn in ("ja", "jbe"):
                            bound = imm + 1
                            break
                        if fmn in ("jae", "jb"):
                            bound = imm
                            break
            if table_rva is None and bmn == "lea" and len(bins.operands) == 2 and bins.operands[1].type == X86_OP_MEM:
                mem = bins.operands[1].mem
                if mem.base == X86_REG_RIP:
                    cand_rva = (bins.address + bins.size + mem.disp) - image_base
                    if cand_rva != 0 and rva_to_off(sections, cand_rva) is not None:
                        table_rva = int(cand_rva)
            if table_rva is None and bmn in ("mov", "movsxd", "add") and len(bins.operands) == 2:
                for op in bins.operands:
                    if op.type == X86_OP_MEM and op.mem.index != 0 and op.mem.disp != 0:
                        disp = int(op.mem.disp) & 0xFFFFFFFF
                        if rva_to_off(sections, disp) is not None and not (fn_rva <= disp < fn_end_rva):
                            table_rva = disp
                            if op.mem.scale == 8:
                                scale_mode = "va64"
                            elif bmn == "movsxd":
                                scale_mode = "rel32_to_table"
                            break

        if table_rva is None or table_rva in seen_tables:
            continue
        off = rva_to_off(sections, table_rva)
        if off is None:
            continue

        # Validate entries
        max_probe = bound if bound is not None else 256
        valid_targets = 0
        if scale_mode == "va64":
            for k in range(max_probe):
                if off + (k + 1) * 8 > len(raw):
                    break
                va = struct.unpack_from("<Q", raw, off + k * 8)[0]
                trva = va - image_base
                if fn_rva <= trva < fn_end_rva:
                    valid_targets += 1
                else:
                    break
        else:
            # Try RVA32 entries first, then table-relative signed 32-bit offsets
            rva_cnt = 0
            for k in range(max_probe):
                if off + (k + 1) * 4 > len(raw):
                    break
                val = struct.unpack_from("<I", raw, off + k * 4)[0]
                if fn_rva <= val < fn_end_rva:
                    rva_cnt += 1
                else:
                    break
            rel_cnt = 0
            for k in range(max_probe):
                if off + (k + 1) * 4 > len(raw):
                    break
                sval = struct.unpack_from("<i", raw, off + k * 4)[0]
                trva = table_rva + sval
                if fn_rva <= trva < fn_end_rva:
                    rel_cnt += 1
                else:
                    break
            valid_targets = max(rva_cnt, rel_cnt)

        if valid_targets >= 2:
            seen_tables.add(table_rva)
            found.append((table_rva, valid_targets))
    return found


def build_index(
    pe_path: Path,
    db_path: Path,
    *,
    config: TargetConfig | None = None,
    preserved_statuses: dict[int, dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Index a Win64 PE32+ executable into a self-contained SQLite database."""
    t0 = time.time()
    pe_path = Path(pe_path).resolve()
    db_path = Path(db_path).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Preserve existing names/notes/non-unstarted statuses if DB exists
    saved_fns: dict[int, tuple[str | None, str, str | None, str | None]] = {}
    saved_ledger: list[tuple[Any, ...]] = []
    if db_path.exists():
        try:
            old_con = sqlite3.connect(str(db_path))
            for r, nm, st, vm, nt in old_con.execute(
                "SELECT rva, name, status, verified_method, notes FROM functions"
            ).fetchall():
                if nm or st != "unstarted" or nt:
                    saved_fns[int(r)] = (nm, st, vm, nt)
            has_l = old_con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='verification_ledger'"
            ).fetchone()
            if has_l:
                saved_ledger = old_con.execute(
                    "SELECT rva, tier, symbol, src_sha256, pe_sha256, compiler_flags, norm_asm_match, verified_at, suite FROM verification_ledger"
                ).fetchall()
            old_con.close()
        except Exception:
            pass

    raw = pe_path.read_bytes()
    meta = parse_pe_metadata(raw)
    image_base = meta.image_base
    sections = meta.sections
    text_s = next(s for s in sections if s.name == ".text")
    text_vaddr = text_s.vaddr
    text_end_rva = text_s.vaddr + text_s.vsize
    text_bytes = raw[text_s.roff : text_s.roff + min(text_s.rsize, text_s.vsize)]

    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True

    # 1. Parse .pdata RUNTIME_FUNCTION table (12 bytes each: BeginRVA, EndRVA, UnwindRVA)
    fn_spans: dict[int, tuple[int, bool]] = {}  # rva -> (end_rva, is_pdata)
    if len(meta.data_dirs) > 3:
        pdata_rva, pdata_sz = meta.data_dirs[3]
        if pdata_rva and pdata_sz:
            poff = rva_to_off(sections, pdata_rva)
            if poff is not None:
                n_ent = pdata_sz // 12
                for i in range(n_ent):
                    b_rva, e_rva, _u_rva = struct.unpack_from("<III", raw, poff + i * 12)
                    if b_rva == 0 and e_rva == 0:
                        continue
                    if text_vaddr <= b_rva < e_rva <= text_end_rva:
                        prev = fn_spans.get(b_rva)
                        if prev is None or e_rva > prev[0]:
                            fn_spans[b_rva] = (e_rva, True)

    # 2. Collect direct call anchors from .pdata functions + entry_rva
    direct_anchors: set[int] = set()
    if text_vaddr <= meta.entry_rva < text_end_rva:
        direct_anchors.add(meta.entry_rva)

    def _collect_direct_calls(rva: int, end_rva: int) -> None:
        off0 = rva - text_vaddr
        off1 = min(len(text_bytes), end_rva - text_vaddr)
        for ins in md.disasm(text_bytes[off0:off1], image_base + rva):
            if ins.mnemonic.lower() in ("call", "jmp"):
                if ins.operands and ins.operands[0].type == X86_OP_IMM:
                    tgt = int(ins.operands[0].imm) - image_base
                    if text_vaddr <= tgt < text_end_rva and not (rva <= tgt < end_rva):
                        direct_anchors.add(int(tgt))

    for rva, (erva, _) in sorted(fn_spans.items()):
        _collect_direct_calls(rva, erva)

    # 3. Discover non-.pdata leaf functions from direct anchors & .text gaps
    sorted_pdata = sorted((r, e) for r, (e, _) in fn_spans.items())

    def _next_fn_start_after(rva: int) -> int:
        for fr, (fe, _) in sorted(fn_spans.items()):
            if fr > rva:
                return fr
            if fr <= rva < fe:
                return rva
        return text_vaddr + len(text_bytes)

    # First resolve direct call anchors not in .pdata
    work_anchors = sorted(direct_anchors)
    seen_anchors: set[int] = set()
    while work_anchors:
        arva = work_anchors.pop(0)
        if arva in seen_anchors:
            continue
        seen_anchors.add(arva)
        if arva in fn_spans or any(fr <= arva < fe for fr, (fe, _) in fn_spans.items()):
            continue
        lim = _next_fn_start_after(arva)
        if lim <= arva:
            continue
        erva = _scan_leaf_function_end(md, raw, sections, text_bytes, text_vaddr, image_base, arva, lim)
        if erva is not None and erva > arva:
            fn_spans[arva] = (erva, False)
            _collect_direct_calls(arva, erva)
            for na in sorted(direct_anchors):
                if na not in seen_anchors and na not in fn_spans:
                    work_anchors.append(na)

    # Also scan remaining .text gaps (e.g. non-.pdata functions not directly called yet)
    ordered = sorted((r, e) for r, (e, _) in fn_spans.items())
    gaps: list[tuple[int, int]] = []
    cur_rva = text_vaddr
    for fr, fe in ordered:
        if cur_rva < fr:
            gaps.append((cur_rva, fr))
        cur_rva = max(cur_rva, fe)
    if cur_rva < text_vaddr + len(text_bytes):
        gaps.append((cur_rva, text_vaddr + len(text_bytes)))

    for gs, ge in gaps:
        p = gs
        while p < ge:
            off = p - text_vaddr
            while p < ge and text_bytes[off] in (0xCC, 0x90):
                p += 1
                off += 1
            if p >= ge:
                break
            erva = _scan_leaf_function_end(md, raw, sections, text_bytes, text_vaddr, image_base, p, ge)
            if erva is None or erva <= p:
                break
            if p not in fn_spans:
                fn_spans[p] = (erva, False)
            p = erva

    # Ensure strictly non-overlapping ordered functions
    sorted_fns: list[tuple[int, int, bool]] = []
    last_end = text_vaddr
    for rva in sorted(fn_spans):
        erva, is_pd = fn_spans[rva]
        if rva < last_end:
            continue
        if erva > text_vaddr + len(text_bytes):
            erva = text_vaddr + len(text_bytes)
        if erva <= rva:
            continue
        sorted_fns.append((rva, erva, is_pd))
        last_end = erva

    rva_to_fid: dict[int, int] = {rva: idx + 1 for idx, (rva, _, _) in enumerate(sorted_fns)}
    strings_map = _extract_strings(raw, sections)
    iat_map = _parse_iat(raw, sections, meta.data_dirs)
    oos_rvas = config.oos_rvas if config is not None else set()
    chkstk_set = set(config.chkstk_rvas) if config is not None else set()

    # 4. Disassemble every function and extract call graph, globals, strings, imports, jump tables
    fn_insns_map: dict[int, list[Any]] = {}
    calls_edges: list[tuple[int, int, str]] = []
    adj: dict[int, set[int]] = defaultdict(set)
    in_deg: Counter[int] = Counter()
    out_deg: Counter[int] = Counter()
    mnem_fn_counts: Counter[str] = Counter()
    mnem_insn_counts: Counter[str] = Counter()
    string_refs: list[tuple[int, int, str]] = []
    import_refs: list[tuple[int, str, str]] = []
    globals_stats: dict[int, list[int]] = {}  # rva -> [r, w, lea, widths_mask]
    global_refs: list[tuple[int, int, int, int]] = []
    jump_tables: list[tuple[int, int, int]] = []

    fn_meta_rows: list[dict[str, Any]] = []
    for rva, erva, is_pd in sorted_fns:
        fid = rva_to_fid[rva]
        off0 = rva - text_vaddr
        off1 = erva - text_vaddr
        code = text_bytes[off0:off1]
        insns = list(md.disasm(code, image_base + rva))
        fn_insns_map[fid] = insns

        body_hash = hashlib.sha256(code).hexdigest()
        skel_h = hashlib.sha256(" ".join(ins.mnemonic for ins in insns if ins.mnemonic not in ("nop", "int3")).encode()).hexdigest()

        has_xmm_save = 0
        features_mask = 0
        seen_mnems: set[str] = set()
        seen_strs: set[int] = set()
        seen_imps: set[tuple[str, str]] = set()
        seen_callees: set[tuple[int, str]] = set()

        for ins in insns:
            mn = ins.mnemonic.lower()
            mnem_insn_counts[mn] += 1
            seen_mnems.add(mn)
            if mn.startswith("v"):
                features_mask |= 1
            if "xmm" in ins.op_str and ins.mnemonic.lower() in ("movaps", "movups", "movdqa", "movdqu", "vmovaps", "vmovups", "vmovdqa", "vmovdqu") and "[rsp" in ins.op_str:
                has_xmm_save = 1

            # Call / tail-jump targets
            if mn in ("call", "jmp") and ins.operands:
                op0 = ins.operands[0]
                if op0.type == X86_OP_IMM:
                    tgt_rva = int(op0.imm) - image_base
                    if tgt_rva in rva_to_fid and tgt_rva != rva:
                        cid = rva_to_fid[tgt_rva]
                        kind = "call" if mn == "call" else "tail_jmp"
                        if (cid, kind) not in seen_callees:
                            seen_callees.add((cid, kind))
                            calls_edges.append((fid, cid, kind))
                            adj[fid].add(cid)
                            out_deg[fid] += 1
                            in_deg[cid] += 1
                elif op0.type == X86_OP_MEM and op0.mem.base == X86_REG_RIP:
                    slot_rva = int((ins.address + ins.size + op0.mem.disp) - image_base)
                    if slot_rva in iat_map:
                        dll, fnm = iat_map[slot_rva]
                        if (dll, fnm) not in seen_imps:
                            seen_imps.add((dll, fnm))
                            import_refs.append((fid, dll, fnm))

            # RIP-relative globals / strings
            for op_i, op in enumerate(ins.operands):
                if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP:
                    grva = int((ins.address + ins.size + op.mem.disp) - image_base)
                    if grva in strings_map and grva not in seen_strs:
                        seen_strs.add(grva)
                        string_refs.append((fid, grva, strings_map[grva]))
                    if 0 < grva < text_end_rva + 0x10000000:
                        if not (text_vaddr <= grva < text_end_rva):
                            w = int(op.size) if op.size else 8
                            amask = 4 if mn == "lea" else (2 if op_i == 0 and mn not in ("cmp", "test", "ucomiss", "ucomisd", "comiss", "comisd") else 1)
                            gs = globals_stats.setdefault(grva, [0, 0, 0, 0])
                            if amask == 1:
                                gs[0] += 1
                            elif amask == 2:
                                gs[1] += 1
                            else:
                                gs[2] += 1
                            gs[3] |= (1 << min(w, 31))
                            global_refs.append((fid, grva, amask, w))

        for mn in seen_mnems:
            mnem_fn_counts[mn] += 1

        jts = _detect_jump_tables_for_fn(md, raw, sections, image_base, rva, erva, insns)
        for trva, tcnt in jts:
            jump_tables.append((fid, trva, tcnt))
            features_mask |= 2

        zone = "crt_helper" if (rva in oos_rvas or rva in chkstk_set) else "app"
        default_status = "out_of_scope" if rva in oos_rvas else "unstarted"
        saved = saved_fns.get(rva)
        fn_name = saved[0] if saved else None
        status = saved[1] if saved else default_status
        verified_method = saved[2] if saved else None
        notes = saved[3] if saved else None
        if preserved_statuses and rva in preserved_statuses:
            ps = preserved_statuses[rva]
            fn_name = ps.get("name", fn_name)
            status = ps.get("status", status)
            verified_method = ps.get("verified_method", verified_method)
            notes = ps.get("notes", notes)

        fn_meta_rows.append({
            "id": fid,
            "rva": rva,
            "end_rva": erva,
            "size": erva - rva,
            "zone": zone,
            "has_xmm_save": has_xmm_save,
            "is_direct_anchor": 1 if rva in direct_anchors else 0,
            "name": fn_name,
            "status": status,
            "verified_method": verified_method,
            "notes": notes,
            "is_pdata": 1 if is_pd else 0,
            "insn_count": len(insns),
            "features_mask": features_mask,
            "body_hash": body_hash,
            "skel_hash": skel_h,
        })

    # 5. Tarjan SCCs & DAG depths
    all_fids = [r["id"] for r in fn_meta_rows]
    scc_id_map, scc_size_map, dag_depth_map = _compute_sccs_and_depths(all_fids, adj)

    # 6. Vtables in .rdata
    vtables: list[tuple[int, int, int]] = []
    vtable_slots: list[tuple[int, int, int]] = []
    rdata_secs = [s for s in sections if not s.is_exec and not s.is_write and s.rsize >= 16]
    vid_counter = 1
    for sec in rdata_secs:
        data = raw[sec.roff : sec.roff + sec.rsize]
        pos = 0
        while pos + 16 <= len(data):
            slots: list[int] = []
            k = pos
            while k + 8 <= len(data):
                ptr = struct.unpack_from("<Q", data, k)[0]
                trva = ptr - image_base
                if trva in rva_to_fid:
                    slots.append(rva_to_fid[trva])
                    k += 8
                else:
                    break
            if len(slots) >= 2:
                vt_rva = sec.vaddr + pos
                vtables.append((vid_counter, vt_rva, len(slots)))
                for si, target_fid in enumerate(slots):
                    vtable_slots.append((vid_counter, si, target_fid))
                vid_counter += 1
                pos = k
            else:
                pos += 8

    # 7. Write SQLite DB
    conn = sqlite3.connect(str(db_path))
    try:
        _create_schema(conn)
        meta_rows = [
            ("exe_path", str(pe_path)),
            ("file_size", str(len(raw))),
            ("image_base", hex(image_base)),
            ("entry_rva", hex(meta.entry_rva)),
            ("sections_json", json.dumps([s.to_dict() for s in sections])),
            ("chkstk_rvas_json", json.dumps([int(r) for r in chkstk_set])),
            ("namespace", config.namespace if config is not None else "x64match"),
            ("mxcsr_or", hex(config.mxcsr_or) if config is not None else "0x8900"),
            ("mxcsr_clear", hex(config.mxcsr_clear) if config is not None else "0x3f"),
            ("indexer_version", "x64match-1.0"),
        ]
        conn.executemany("INSERT INTO meta VALUES (?,?)", meta_rows)

        conn.executemany(
            """INSERT INTO functions (
                id, rva, end_rva, size, zone, in_deg, out_deg, has_xmm_save, is_direct_anchor,
                semantic_tag, semantic_conf, name, status, verified_method, notes,
                is_pdata, insn_count, features_mask, body_hash, skel_hash, scc_id, scc_size, dag_depth
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    r["id"], r["rva"], r["end_rva"], r["size"], r["zone"],
                    in_deg[r["id"]], out_deg[r["id"]], r["has_xmm_save"], r["is_direct_anchor"],
                    "unclassified", 0.0, r["name"], r["status"], r["verified_method"], r["notes"],
                    r["is_pdata"], r["insn_count"], r["features_mask"], r["body_hash"], r["skel_hash"],
                    scc_id_map[r["id"]], scc_size_map[r["id"]], dag_depth_map[r["id"]],
                )
                for r in fn_meta_rows
            ],
        )

        conn.executemany("INSERT INTO calls VALUES (?,?,?)", calls_edges)
        conn.executemany("INSERT INTO vtables VALUES (?,?,?)", vtables)
        conn.executemany("INSERT INTO vtable_slots VALUES (?,?,?)", vtable_slots)
        conn.executemany("INSERT INTO string_refs VALUES (?,?,?)", string_refs)
        conn.executemany("INSERT INTO import_refs VALUES (?,?,?)", import_refs)

        def _sec_name_for_rva(grva: int) -> str:
            for s in sections:
                if s.vaddr <= grva < s.vaddr + max(s.vsize, s.rsize):
                    return s.name
            return ".data"

        conn.executemany(
            "INSERT INTO globals VALUES (?,?,?,?,?,?)",
            [(grva, _sec_name_for_rva(grva), st[0], st[1], st[2], st[3]) for grva, st in globals_stats.items()],
        )
        conn.executemany("INSERT INTO global_refs VALUES (?,?,?,?)", global_refs)
        conn.executemany("INSERT INTO jump_tables VALUES (?,?,?)", jump_tables)
        conn.executemany(
            "INSERT INTO mnemonic_stats VALUES (?,?,?,?)",
            [(mn, mnem_fn_counts[mn], cnt, 1 if mn.startswith(_AVX_PREFIXES) else 0) for mn, cnt in mnem_insn_counts.items()],
        )
        if saved_ledger:
            conn.executemany("INSERT OR REPLACE INTO verification_ledger VALUES (?,?,?,?,?,?,?,?,?)", saved_ledger)

        conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_functions_rva ON functions(rva);
            CREATE INDEX IF NOT EXISTS idx_functions_status ON functions(status);
            CREATE INDEX IF NOT EXISTS idx_calls_caller ON calls(caller_id);
            CREATE INDEX IF NOT EXISTS idx_calls_callee ON calls(callee_id);
            CREATE INDEX IF NOT EXISTS idx_jt_func ON jump_tables(func_id);
        """)
        conn.commit()
    finally:
        conn.close()

    total_bytes = sum(r["size"] for r in fn_meta_rows)
    pdata_cnt = sum(1 for r in fn_meta_rows if r["is_pdata"])
    dt = time.time() - t0
    if verbose:
        print(
            f"[x64match index] {pe_path.name} (image_base={hex(image_base)}): "
            f"{len(fn_meta_rows):,} fns ({total_bytes:,} B; pdata={pdata_cnt:,}, leaf={len(fn_meta_rows)-pdata_cnt:,}), "
            f"calls={len(calls_edges):,}, jtbls={len(jump_tables):,}, vtables={len(vtables):,} in {dt:.2f}s"
        )
    return {
        "pe_path": str(pe_path),
        "db_path": str(db_path),
        "image_base": image_base,
        "functions": len(fn_meta_rows),
        "total_bytes": total_bytes,
        "pdata_functions": pdata_cnt,
        "leaf_functions": len(fn_meta_rows) - pdata_cnt,
        "calls": len(calls_edges),
        "jump_tables": len(jump_tables),
        "vtables": len(vtables),
    }
