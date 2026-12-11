#!/usr/bin/env python3
"""Offline extractor for the standalone guest-data bundle (``svm_guest_data.bin``): zero guest machine code.

The bundle carries everything a standalone host needs to recreate the original data image without mapping
any original code: rodata, the RW segment (file part; .bss is zero-filled), inline jump-table slices that
live inside .text, R_X86_64_RELATIVE / R_X86_64_64 relocation records, initial-exec TLS GOT tp offsets, and
the .ctors/.dtors/main anchors. Layout: docs/FORMATS.md ("Guest data bundle"); loader:
runtime/include/guest_data_bundle.hpp.

Relocation tables are read from a PS4-style PT_SCE_DYNLIBDATA segment (DT_SCE_* tags). All target addresses
come from target.json (`layout.code_end` and the `standalone` object).
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sqlite3
import struct
from pathlib import Path

from sysvmatch import target as _T
from sysvmatch.build_corpus import collect_shards
from sysvmatch.deobfuscate import _is_real_definition

PT_SCE_DYNLIBDATA = 0x61000000
DT_SCE_RELA = 0x6100002F
DT_SCE_RELASZ = 0x61000031
DT_SCE_STRTAB = 0x61000035
DT_SCE_SYMTAB = 0x61000039

R_X86_64_64, R_X86_64_GLOB_DAT, R_X86_64_RELATIVE = 1, 6, 8

CODE_END_VA = 0  # set from the target layout in main()
DEOBF_DIR = Path("build_win/decomp_deobf")
INCLUDE_COMPLETE = False

HEADER_FMT = "<4sIQQIIQIIIIQIIIIIIIIIIIIQQQQQ32s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 184


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def load_r64_nid_map() -> dict[str, int]:
    """R_X86_64_64 symbol -> index in the host's absolute-import table (target.json standalone.r64_symbols)."""
    return {s: i for i, s in enumerate(_T.get_target().standalone.r64_symbols)}


def parse_elf(raw: bytes):
    if raw[:4] != b"\x7fELF":
        raise RuntimeError("Invalid ELF magic")
    e_phoff = struct.unpack_from("<Q", raw, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
    loads = []
    dyn_ph = dynlib_ph = tls_ph = None
    max_va = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_off, p_va, _p_pa, p_fsz, p_msz, _p_al = struct.unpack_from("<IIQQQQQQ", raw, off)
        if p_type == 1:
            loads.append((p_flags, p_off, p_va, p_fsz, p_msz))
            max_va = max(max_va, p_va + p_msz)
        elif p_type == 2:
            dyn_ph = (p_off, p_fsz)
        elif p_type == 7:
            tls_ph = (p_off, p_va, p_fsz, p_msz)
        elif p_type == PT_SCE_DYNLIBDATA:
            dynlib_ph = (p_off, p_fsz)
    if len(loads) < 2 or dyn_ph is None or dynlib_ph is None or tls_ph is None:
        raise RuntimeError("Missing expected ELF program headers")
    rx_seg = next(s for s in loads if s[0] & 1)
    rw_seg = next(s for s in loads if not (s[0] & 1))

    dt: dict[int, int] = {}
    pos = dyn_ph[0]
    while pos + 16 <= dyn_ph[0] + dyn_ph[1]:
        tag, val = struct.unpack_from("<QQ", raw, pos)
        pos += 16
        if tag == 0:
            break
        dt[tag] = val

    return loads, rx_seg, rw_seg, tls_ph, dynlib_ph, dt, align_up(max_va, 0x10000)


def extract_jump_table_slices(raw: bytes, rx_seg) -> list[tuple[int, bytes]]:
    rx_off = rx_seg[1]
    rx_va = rx_seg[2]
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    fn_rows = conn.execute("SELECT va, size FROM functions ORDER BY va").fetchall()
    conn.close()
    fn_set = {r[0] for r in fn_rows}
    starts = [r[0] for r in fn_rows]
    ends = [r[0] + r[1] for r in fn_rows]

    def containing_fn(va: int) -> tuple[int, int] | None:
        i = bisect.bisect_right(starts, va) - 1
        if i >= 0 and starts[i] <= va < ends[i]:
            return starts[i], ends[i]
        return None

    files = (sorted(DEOBF_DIR.rglob("shard_*.cpp")) if DEOBF_DIR.exists()
             else collect_shards(include_complete=INCLUDE_COMPLETE)[0])
    def_re = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+(svm_va_([0-9a-fA-F]{8}))\s*\(')
    va_re = re.compile(r"svm::va\(0x([0-9a-fA-F]{8})ULL\)")
    case_re = re.compile(r"case\s+0x([0-9a-fA-F]{8})ULL:")

    intervals: list[tuple[int, int]] = []
    for fp in files:
        txt = fp.read_text("utf-8", errors="replace")
        if "svm::va(" not in txt:
            continue
        lines = txt.splitlines()
        n = len(lines)
        i = 0
        while i < n:
            ln = lines[i]
            md = def_re.match(ln)
            if not (md and _is_real_definition(lines, i)):
                i += 1
                continue
            fn_end = i if ln.rstrip().endswith("}") else i + 1
            if not ln.rstrip().endswith("}"):
                while fn_end + 1 < n and not lines[fn_end].startswith("}"):
                    fn_end += 1

            base_candidates: list[int] = []
            cases: set[int] = set()
            fn_txt = "\n".join(lines[i + 1 : fn_end + 1])
            has_rd32_or_switch = ("svm::rd<uint32_t>" in fn_txt) or ("switch (" in fn_txt)
            for k in range(i + 1, fn_end + 1):
                fl = lines[k]
                for cm in case_re.finditer(fl):
                    cases.add(int(cm.group(1), 16))
                if "svm::va(" in fl:
                    for vm in va_re.finditer(fl):
                        v = int(vm.group(1), 16)
                        if 0 < v < CODE_END_VA and v not in fn_set:
                            base_candidates.append(v)

            for v in sorted(set(base_candidates)):
                bounds = containing_fn(v)
                if bounds is None or not (cases or has_rd32_or_switch):
                    continue
                fs, fe = bounds
                cnt = 0
                while v + (cnt + 1) * 4 <= fe:
                    disp = struct.unpack_from("<i", raw, rx_off + (v - rx_va) + cnt * 4)[0]
                    if fs <= (v + disp) < fe:
                        cnt += 1
                    else:
                        break
                if cnt >= 2:
                    end_v = v + cnt * 4
                    if end_v <= CODE_END_VA:
                        intervals.append((v, end_v))
            i = fn_end + 1

    if not intervals:
        return []
    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for st, en in intervals[1:]:
        if st <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], en)
        else:
            merged.append([st, en])

    slices: list[tuple[int, bytes]] = []
    for st, en in merged:
        assert 0 < st < en <= CODE_END_VA
        slices.append((st, raw[rx_off + (st - rx_va) : rx_off + (en - rx_va)]))
    return slices


def main() -> None:
    global CODE_END_VA, DEOBF_DIR, INCLUDE_COMPLETE
    tgt = _T.get_target()
    sa = tgt.standalone
    assert tgt.layout is not None
    CODE_END_VA = tgt.layout.code_end
    if sa.ctors_end_va is None or sa.ctors_sentinel_va is None:
        raise SystemExit("target.json needs standalone.ctors_end_va and standalone.ctors_sentinel_va")
    CTORS_END_VA, CTORS_SENTINEL_VA = sa.ctors_end_va, sa.ctors_sentinel_va

    ap = argparse.ArgumentParser(description="Extract static guest data & relocations into svm_guest_data.bin")
    ap.add_argument("--elf", type=Path, default=tgt.elf_path)
    ap.add_argument("--complete", action="store_true", help="scan the --complete corpus build (build_complete/)")
    ap.add_argument("--out", type=Path, default=None, help="default: <work_dir>/<build>/svm_guest_data.bin")
    ap.add_argument("--report", type=Path, default=_T.reports_dir() / "guest_data_extract.json")
    args = ap.parse_args()
    build_dir = tgt.work_dir / ("build_complete" if args.complete else "build_win")
    DEOBF_DIR = build_dir / "decomp_deobf"
    INCLUDE_COMPLETE = args.complete
    if args.out is None:
        args.out = build_dir / "svm_guest_data.bin"

    raw = args.elf.read_bytes()
    elf_sha256 = hashlib.sha256(raw).digest()
    loads, rx_seg, rw_seg, tls_ph, dynlib_ph, dt, mapped_size = parse_elf(raw)

    rx_flags, rx_off, rx_va, rx_fsz, _rx_msz = rx_seg
    rw_flags, rw_off, rw_va, rw_fsz, rw_msz = rw_seg
    assert rx_va == 0 and CODE_END_VA <= rx_fsz
    rodata_va = CODE_END_VA
    rodata_size = rx_fsz - rodata_va
    rodata_bytes = raw[rx_off + rodata_va : rx_off + rx_fsz]
    rw_bytes = raw[rw_off : rw_off + rw_fsz]

    # Parse RELA
    r64_nids = load_r64_nid_map()
    rela_off = dt[DT_SCE_RELA]
    relasz = dt[DT_SCE_RELASZ]
    symtab_off = dt[DT_SCE_SYMTAB]
    strtab_off = dt[DT_SCE_STRTAB]
    n_rela = relasz // 24

    rel_relative_recs: list[tuple[int, int]] = []
    rel_r64_recs: list[tuple[int, int, int]] = []
    rel_map: dict[int, int] = {}

    for i in range(n_rela):
        eo = dynlib_ph[0] + rela_off + i * 24
        r_off, r_info, r_add = struct.unpack_from("<QQq", raw, eo)
        rt = r_info & 0xFFFFFFFF
        rs = r_info >> 32
        if not (rw_va <= r_off < rw_va + rw_msz):
            raise RuntimeError(f"Unexpected relocation target r_off=0x{r_off:x} outside RW segment")
        if rt == R_X86_64_RELATIVE:
            if r_add < -0x80000000 or r_add > 0x7FFFFFFF:
                raise RuntimeError(f"R_X86_64_RELATIVE r_add=0x{r_add:x} overflows int32")
            rel_relative_recs.append((r_off, r_add))
            rel_map[r_off] = r_add
        elif rt == R_X86_64_64:
            st_name = struct.unpack_from("<I", raw, dynlib_ph[0] + symtab_off + rs * 24)[0]
            end = raw.find(b"\x00", dynlib_ph[0] + strtab_off + st_name)
            nid = raw[dynlib_ph[0] + strtab_off + st_name : end].decode("ascii", "replace").split("#")[0]
            if nid not in r64_nids:
                raise RuntimeError(f"Unknown R_X86_64_64 NID {nid!r}")
            rel_r64_recs.append((r_off, r64_nids[nid], r_add))
        elif rt == R_X86_64_GLOB_DAT:
            # GLOB_DAT slots are bound by the host's import table at load time
            pass
        else:
            raise RuntimeError(f"Unsupported ELF relocation type {rt} at index {i}")

    # Verify .ctors sentinel and count
    ctors_count = 0
    p = CTORS_END_VA - 8
    found_sentinel = False
    while p >= rw_va:
        val = rel_map[p] if p in rel_map else struct.unpack_from("<q", rw_bytes, p - rw_va)[0]
        if val == -1 and p == CTORS_SENTINEL_VA:
            found_sentinel = True
            break
        if val != 0:
            ctors_count += 1
        p -= 8
    if not found_sentinel:
        raise RuntimeError(f"Expected __CTOR_LIST__ sentinel -1 at 0x{CTORS_SENTINEL_VA:08x}")

    # Extract Initial-Exec TLS GOT slots
    tls_slots: list[tuple[int, int]] = []
    for slot_va in sa.tls_got_slots:
        orig_tpoff = struct.unpack_from("<q", rw_bytes, slot_va - rw_va)[0]
        if orig_tpoff >= 0 or orig_tpoff < -0x750:
            raise RuntimeError(f"Unexpected TLS GOT tpoff {orig_tpoff} at 0x{slot_va:08x}")
        tls_slots.append((slot_va, orig_tpoff))

    # Extract inline jump-table slices (inside .text, below code_end)
    jt_slices = extract_jump_table_slices(raw, rx_seg)
    jt_data = bytearray()
    jt_table = bytearray()
    for va, payload in jt_slices:
        jt_table.extend(struct.pack("<IIII", va, len(payload), len(jt_data), 0))
        jt_data.extend(payload)

    rel_rel_blob = bytearray()
    for r_off, r_add in rel_relative_recs:
        rel_rel_blob.extend(struct.pack("<Ii", r_off, r_add))

    rel_r64_blob = bytearray()
    for r_off, sym_idx, r_add in rel_r64_recs:
        rel_r64_blob.extend(struct.pack("<IHHi", r_off, sym_idx, 0, r_add))

    tls_blob = bytearray()
    for sva, tpoff in tls_slots:
        tls_blob.extend(struct.pack("<Ii", sva, tpoff))

    # Pack aligned sections
    off = align_up(HEADER_SIZE, 16)
    rodata_file_off = off
    off = align_up(off + len(rodata_bytes), 16)
    rw_file_off = off
    off = align_up(off + len(rw_bytes), 16)
    jt_table_file_off = off
    off = align_up(off + len(jt_table), 16)
    jt_data_file_off = off
    off = align_up(off + len(jt_data), 16)
    rel_relative_file_off = off
    off = align_up(off + len(rel_rel_blob), 16)
    rel_r64_file_off = off
    off = align_up(off + len(rel_r64_blob), 16)
    tls_got_file_off = off
    total_size = align_up(off + len(tls_blob), 16)

    hdr = struct.pack(
        HEADER_FMT,
        b"SVGD",
        1,
        tgt.image_base,
        mapped_size,
        rodata_va,
        rodata_size,
        rodata_file_off,
        rw_va,
        rw_fsz,
        rw_msz,
        tls_ph[3],
        rw_file_off,
        CTORS_END_VA,
        CTORS_SENTINEL_VA,
        ctors_count,
        sa.dtors_list_va,
        sa.fini_flag_va,
        sa.main_rva,
        CODE_END_VA,
        0,
        len(jt_slices),
        len(rel_relative_recs),
        len(rel_r64_recs),
        len(tls_slots),
        jt_table_file_off,
        jt_data_file_off,
        rel_relative_file_off,
        rel_r64_file_off,
        tls_got_file_off,
        elf_sha256,
    )

    out_buf = bytearray(total_size)
    out_buf[0:HEADER_SIZE] = hdr
    out_buf[rodata_file_off : rodata_file_off + len(rodata_bytes)] = rodata_bytes
    out_buf[rw_file_off : rw_file_off + len(rw_bytes)] = rw_bytes
    out_buf[jt_table_file_off : jt_table_file_off + len(jt_table)] = jt_table
    out_buf[jt_data_file_off : jt_data_file_off + len(jt_data)] = jt_data
    out_buf[rel_relative_file_off : rel_relative_file_off + len(rel_rel_blob)] = rel_rel_blob
    out_buf[rel_r64_file_off : rel_r64_file_off + len(rel_r64_blob)] = rel_r64_blob
    out_buf[tls_got_file_off : tls_got_file_off + len(tls_blob)] = tls_blob

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(out_buf)

    report = {
        "bundle_path": str(args.out),
        "bundle_size_bytes": len(out_buf),
        "elf_size_bytes": len(raw),
        "elf_sha256": elf_sha256.hex(),
        "mapped_size": mapped_size,
        "rodata_va": f"0x{rodata_va:08x}",
        "rodata_size": rodata_size,
        "rw_va": f"0x{rw_va:08x}",
        "rw_filesz": rw_fsz,
        "rw_memsz": rw_msz,
        "tls_memsz": tls_ph[3],
        "ctors_count": ctors_count,
        "jt_slice_count": len(jt_slices),
        "jt_data_bytes": len(jt_data),
        "rel_relative_count": len(rel_relative_recs),
        "rel_r64_count": len(rel_r64_recs),
        "tls_got_count": len(tls_slots),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[extract-data] Wrote {args.out} ({len(out_buf):,} B = {len(out_buf)/(1024*1024):.2f} MiB): "
        f"rodata={rodata_size:,} B, rw={rw_fsz:,}/{rw_msz:,} B, "
        f"jt_slices={len(jt_slices):,} ({len(jt_data):,} B), "
        f"rel_rel={len(rel_relative_recs):,}, rel_r64={len(rel_r64_recs):,}, ctors={ctors_count:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
