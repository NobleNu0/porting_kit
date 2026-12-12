"""Guest data bundle, version 2: the data image of any SysV x86-64 ELF, with no machine code.

Version 1 (``extract_guest_data``) describes a PS4-style image: one code+rodata segment, one RW segment, SCE
relocation tables. Version 2 describes a standard ELF: every non-executable PT_LOAD becomes a data region, the
dynamic relocations (``DT_RELA``, ``DT_JMPREL``, ``DT_RELR``) become RELATIVE records or imports by name, and
jump tables that live inside executable segments are carried as slices. ``DT_INIT``, ``.init_array``,
``.fini_array`` and ``DT_FINI`` are recorded so the host can run them once they point at native functions. Layout: docs/FORMATS.md ("Guest data bundle,
version 2"); loader: ``StandaloneImage::load`` in svm_standalone_image.hpp.

Usage: python -m sysvmatch.guest_bundle [--out build_host/svm_guest_data.bin] [--complete]
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

PT_LOAD, PT_DYNAMIC, PT_TLS = 1, 2, 7
PF_X, PF_W, PF_R = 1, 2, 4
DT_NULL, DT_PLTRELSZ, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_RELASZ = 0, 2, 5, 6, 7, 8
DT_INIT, DT_FINI = 12, 13
DT_JMPREL, DT_INIT_ARRAY, DT_FINI_ARRAY, DT_INIT_ARRAYSZ, DT_FINI_ARRAYSZ = 23, 25, 26, 27, 28
DT_RELRSZ, DT_RELR = 35, 36
R_X86_64_64, R_X86_64_GLOB_DAT, R_X86_64_JUMP_SLOT, R_X86_64_RELATIVE = 1, 6, 7, 8
STB_WEAK = 2

HEADER_FMT = "<4sIQQ" + "I" * 12 + "Q" * 6 + "32s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 152
REGION_FMT = "<IIIIQ"
IMPORT_FMT = "<IIiHH"
REGION_READ, REGION_WRITE = 1, 2
IMPORT_WEAK = 1


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


@dataclass
class Segment:
    flags: int
    offset: int
    vaddr: int
    filesz: int
    memsz: int


@dataclass
class Import:
    slot_va: int
    name: str
    addend: int
    rtype: int
    weak: bool


@dataclass
class ElfImage:
    raw: bytes
    loads: list[Segment]
    dynamic: dict[int, int]
    relative: list[tuple[int, int]] = field(default_factory=list)  # (slot va, addend = target va)
    imports: list[Import] = field(default_factory=list)
    init_array: tuple[int, int] = (0, 0)  # (va, count)
    fini_array: tuple[int, int] = (0, 0)
    init_func: int = 0  # DT_INIT
    fini_func: int = 0  # DT_FINI
    has_tls: bool = False

    @property
    def code_ranges(self) -> list[tuple[int, int]]:
        return [(s.vaddr, s.vaddr + s.filesz) for s in self.loads if s.flags & PF_X]

    @property
    def mapped_size(self) -> int:
        return align_up(max(s.vaddr + s.memsz for s in self.loads), 0x10000)

    def va_to_off(self, va: int) -> int | None:
        for s in self.loads:
            if s.vaddr <= va < s.vaddr + s.filesz:
                return s.offset + (va - s.vaddr)
        return None

    def u64(self, va: int) -> int:
        off = self.va_to_off(va)
        return 0 if off is None else struct.unpack_from("<Q", self.raw, off)[0]


def parse_elf(raw: bytes) -> ElfImage:
    if raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
        raise ValueError("not a little-endian ELF64 file")
    e_phoff = struct.unpack_from("<Q", raw, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
    loads: list[Segment] = []
    dyn = None
    has_tls = False
    for i in range(e_phnum):
        p_type, p_flags, p_off, p_va, _pa, p_fsz, p_msz, _al = struct.unpack_from("<IIQQQQQQ", raw, e_phoff + i * e_phentsize)
        if p_type == PT_LOAD:
            loads.append(Segment(p_flags, p_off, p_va, p_fsz, p_msz))
        elif p_type == PT_DYNAMIC:
            dyn = (p_off, p_fsz)
        elif p_type == PT_TLS and p_msz:
            has_tls = True
    if not loads:
        raise ValueError("no PT_LOAD segments")
    if loads[0].vaddr != 0:
        raise ValueError("lowest PT_LOAD must start at vaddr 0 (relocatable image)")
    dt: dict[int, int] = {}
    if dyn:
        for pos in range(dyn[0], dyn[0] + dyn[1], 16):
            tag, val = struct.unpack_from("<qQ", raw, pos)
            if tag == DT_NULL:
                break
            dt.setdefault(tag, val)
    img = ElfImage(raw=raw, loads=loads, dynamic=dt, has_tls=has_tls)
    _read_relocations(img)
    if DT_INIT_ARRAY in dt:
        img.init_array = (dt[DT_INIT_ARRAY], dt.get(DT_INIT_ARRAYSZ, 0) // 8)
    if DT_FINI_ARRAY in dt:
        img.fini_array = (dt[DT_FINI_ARRAY], dt.get(DT_FINI_ARRAYSZ, 0) // 8)
    img.init_func, img.fini_func = dt.get(DT_INIT, 0), dt.get(DT_FINI, 0)
    return img


def _cstr(raw: bytes, off: int) -> str:
    end = raw.find(b"\x00", off)
    return raw[off:end].decode("ascii", "replace")


def _read_relocations(img: ElfImage) -> None:
    raw, dt = img.raw, img.dynamic
    symtab = img.va_to_off(dt[DT_SYMTAB]) if DT_SYMTAB in dt else None
    strtab = img.va_to_off(dt[DT_STRTAB]) if DT_STRTAB in dt else None

    def sym(idx: int) -> tuple[str, int, int, bool]:
        """(name, shndx, value, weak) of dynamic symbol idx."""
        if symtab is None or strtab is None:
            raise ValueError("relocation against a symbol but no dynamic symbol table")
        st_name, st_info, _oth, st_shndx, st_value, _sz = struct.unpack_from("<IBBHQQ", raw, symtab + 24 * idx)
        return _cstr(raw, strtab + st_name), st_shndx, st_value, (st_info >> 4) == STB_WEAK

    tables = []
    if DT_RELA in dt:
        tables.append((dt[DT_RELA], dt.get(DT_RELASZ, 0)))
    if DT_JMPREL in dt:
        tables.append((dt[DT_JMPREL], dt.get(DT_PLTRELSZ, 0)))
    for va, size in tables:
        off = img.va_to_off(va)
        if off is None:
            raise ValueError("relocation table outside the file image")
        for p in range(off, off + size, 24):
            r_off, r_info, r_add = struct.unpack_from("<QQq", raw, p)
            rtype, rsym = r_info & 0xFFFFFFFF, r_info >> 32
            if rtype == 0:
                continue
            if rtype == R_X86_64_RELATIVE:
                img.relative.append((r_off, r_add))
            elif rtype in (R_X86_64_64, R_X86_64_GLOB_DAT, R_X86_64_JUMP_SLOT):
                name, shndx, value, weak = sym(rsym)
                add = r_add if rtype == R_X86_64_64 else 0
                if shndx != 0:  # defined here: an image-relative pointer
                    img.relative.append((r_off, value + add))
                else:
                    img.imports.append(Import(r_off, name, add, rtype, weak))
            else:
                raise ValueError(f"unsupported dynamic relocation type {rtype} at 0x{r_off:x}")
    if DT_RELR in dt:  # packed RELATIVE relocations: the addend is already in the slot
        off = img.va_to_off(dt[DT_RELR])
        base = 0
        for p in range(off, off + dt.get(DT_RELRSZ, 0), 8):
            entry = struct.unpack_from("<Q", raw, p)[0]
            if entry & 1 == 0:
                img.relative.append((entry, img.u64(entry)))
                base = entry + 8
            else:
                bits = entry >> 1
                for i in range(63):
                    if bits & (1 << i):
                        slot = base + 8 * i
                        img.relative.append((slot, img.u64(slot)))
                base += 8 * 63


_VA_RE = re.compile(r"svm::va\(0x([0-9a-fA-F]+)ULL\)")
_CASE_RE = re.compile(r"case\s+0x([0-9a-fA-F]+)ULL:")


def jump_table_slices(img: ElfImage, shard_texts: list[str], fn_bounds: list[tuple[int, int]]) -> list[tuple[int, bytes]]:
    """Jump tables (int32 offsets from the table base) that lifted code reads inside executable segments.

    A table base is an `svm::va(X)` constant inside a function's own bytes, in a body that switches; the table
    runs while its entries land inside that function."""
    starts = [a for a, _ in fn_bounds]
    code = img.code_ranges

    def in_code(va: int) -> bool:
        return any(lo <= va < hi for lo, hi in code)

    intervals: list[tuple[int, int]] = []
    for txt in shard_texts:
        if "switch (" not in txt:
            continue
        for m in _VA_RE.finditer(txt):
            v = int(m.group(1), 16)
            if not in_code(v):
                continue
            i = bisect.bisect_right(starts, v) - 1
            if i < 0 or not (fn_bounds[i][0] <= v < fn_bounds[i][1]):
                continue
            fs, fe = fn_bounds[i]
            n = 0
            off = img.va_to_off(v)
            while off is not None and v + (n + 1) * 4 <= fe:
                disp = struct.unpack_from("<i", img.raw, off + 4 * n)[0]
                if fs <= v + disp < fe:
                    n += 1
                else:
                    break
            if n >= 2:
                intervals.append((v, v + 4 * n))
    intervals.sort()
    merged: list[list[int]] = []
    for lo, hi in intervals:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out = []
    for lo, hi in merged:
        off = img.va_to_off(lo)
        out.append((lo, img.raw[off : off + (hi - lo)]))
    return out


def build_bundle(img: ElfImage, image_base: int, jt_slices: list[tuple[int, bytes]]) -> tuple[bytes, dict]:
    if img.has_tls:
        raise ValueError("guest TLS (PT_TLS) is not supported in version 2 bundles yet")
    code = img.code_ranges
    code_lo = min(lo for lo, _ in code) if code else 0
    code_hi = max(hi for _, hi in code) if code else 0
    regions = [s for s in img.loads if not (s.flags & PF_X)]
    strings = bytearray(b"\x00")
    name_off: dict[str, int] = {}
    for im in img.imports:
        if im.name not in name_off:
            name_off[im.name] = len(strings)
            strings.extend(im.name.encode("ascii") + b"\x00")

    region_blob = bytearray()
    payload = bytearray()
    payload_base = align_up(HEADER_SIZE, 16)
    region_specs = []
    for s in regions:
        file_off = payload_base + len(payload)
        payload.extend(img.raw[s.offset : s.offset + s.filesz])
        payload.extend(b"\x00" * (align_up(len(payload), 16) - len(payload)))
        prot = REGION_READ | (REGION_WRITE if s.flags & PF_W else 0)
        region_specs.append((s.vaddr, s.filesz, s.memsz, prot, file_off))

    def add_blob(b: bytes) -> int:
        off = payload_base + len(payload)
        payload.extend(b)
        payload.extend(b"\x00" * (align_up(len(payload), 16) - len(payload)))
        return off

    for spec in region_specs:
        region_blob.extend(struct.pack(REGION_FMT, *spec))
    for r_off, r_add in img.relative:
        if not (0 <= r_add < 1 << 32):
            raise ValueError(f"RELATIVE addend 0x{r_add:x} does not fit 32 bits")
    rel_blob = b"".join(struct.pack("<II", r_off, r_add) for r_off, r_add in sorted(img.relative))
    imp_blob = b"".join(struct.pack(IMPORT_FMT, im.slot_va, name_off[im.name], im.addend, im.rtype,
                                    IMPORT_WEAK if im.weak else 0) for im in img.imports)
    jt_table = bytearray()
    jt_data = bytearray()
    for va, data in jt_slices:
        jt_table.extend(struct.pack("<IIII", va, len(data), len(jt_data), 0))
        jt_data.extend(data)
    regions_off = add_blob(bytes(region_blob))
    relative_off = add_blob(rel_blob)
    imports_off = add_blob(imp_blob)
    jt_table_off = add_blob(bytes(jt_table))
    jt_data_off = add_blob(bytes(jt_data))
    strings_off = add_blob(bytes(strings))
    init_va, init_count = img.init_array
    fini_va, fini_count = img.fini_array
    hdr = struct.pack(
        HEADER_FMT, b"SVGD", 2, image_base, img.mapped_size,
        len(region_specs), len(img.relative), len(img.imports), len(jt_slices),
        init_va, init_count, fini_va, fini_count,
        img.init_func, img.fini_func, code_lo, code_hi,
        regions_off, relative_off, imports_off, jt_table_off, jt_data_off, strings_off,
        hashlib.sha256(img.raw).digest(),
    )
    bundle = hdr + b"\x00" * (payload_base - HEADER_SIZE) + bytes(payload)
    code_relocs = sum(1 for _o, a in img.relative if code_lo <= a < code_hi)
    report = {
        "version": 2,
        "bundle_size_bytes": len(bundle),
        "mapped_size": img.mapped_size,
        "regions": [{"va": f"0x{v:08x}", "filesz": fs, "memsz": ms, "writable": bool(p & REGION_WRITE)}
                    for v, fs, ms, p, _o in region_specs],
        "code_range": [f"0x{code_lo:08x}", f"0x{code_hi:08x}"],
        "relative_relocs": len(img.relative),
        "code_pointer_relocs": code_relocs,
        "imports": sorted({im.name for im in img.imports}),
        "jt_slices": len(jt_slices),
        "init_array": init_count,
        "fini_array": fini_count,
        "init_func": f"0x{img.init_func:08x}" if img.init_func else None,
        "fini_func": f"0x{img.fini_func:08x}" if img.fini_func else None,
    }
    return bundle, report


def main(argv: list[str] | None = None) -> int:
    from sysvmatch import target as _T
    from sysvmatch.build_corpus import collect_shards

    import sqlite3

    tgt = _T.get_target()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--elf", type=Path, default=tgt.elf_path)
    ap.add_argument("--complete", action="store_true", help="scan the complete corpus for jump-table bases")
    ap.add_argument("--out", type=Path, default=tgt.work_dir / "build_host" / "svm_guest_data.bin")
    ap.add_argument("--report", type=Path, default=_T.reports_dir() / "guest_data_v2.json")
    args = ap.parse_args(argv)
    img = parse_elf(args.elf.read_bytes())
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    bounds = [(a, b) for a, b in conn.execute("SELECT va, end_va FROM functions ORDER BY va")]
    conn.close()
    shards, _pics = collect_shards(include_complete=args.complete)
    texts = [p.read_text("utf-8", errors="replace") for p in shards]
    bundle, report = build_bundle(img, tgt.image_base, jump_table_slices(img, texts, bounds))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bundle)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"[guest-bundle] {args.out}: {len(bundle):,} B, {len(report['regions'])} regions, "
          f"{report['relative_relocs']} RELATIVE ({report['code_pointer_relocs']} to code), "
          f"{len(report['imports'])} imports, {report['jt_slices']} jump-table slices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
