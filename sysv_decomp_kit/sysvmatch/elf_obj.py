"""Clang++ SysV-AMD64 ELF64 .o compiler, parser, and sandbox relocator."""
from __future__ import annotations

import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

RUNTIME_INCLUDE = Path(__file__).resolve().parent / "runtime" / "include"
# PCH cache: $SYSVMATCH_CACHE, else <package>/.cache (it is regenerated when svm_runtime.hpp changes).
DEFAULT_PCH_PATH = Path(os.environ.get("SYSVMATCH_CACHE", Path(__file__).resolve().parent / ".cache")) / "svm_runtime.hpp.pch"

K_IMAGE_BASE = 0x0000000100000000
K_OBJ_BASE = 0x0000000107000000

DEFAULT_SYS_CFLAGS: tuple[str, ...] = (
    "-std=c++20",
    "-O2",
    "-ffp-contract=off",
    # Guest CPU for candidate objects that run beside the original code in the sandbox (PS4 = AMD Jaguar).
    f"-march={os.environ.get('SYSVMATCH_GUEST_MARCH', 'btver2')}",
    "-fPIC",
    "-fno-exceptions",
    "-fno-rtti",
    "-fno-stack-protector",
    "-fno-asynchronous-unwind-tables",
    "-Wall",
    "-Wextra",
    "-Werror",
)

_SVM_VA_RE = re.compile(r"^(?:__)?svm_va_([0-9a-fA-F]+)$")  # undefined: the function at that VA (bridge or fused name)

# ELF64 constants
SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_NOBITS = 8

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4

R_X86_64_64 = 1
R_X86_64_PC32 = 2
R_X86_64_PLT32 = 4
R_X86_64_GOTPCREL = 9
R_X86_64_32 = 10
R_X86_64_32S = 11
R_X86_64_GOTPCRELX = 41
R_X86_64_REX_GOTPCRELX = 42

# Small inline SysV stubs if clang emits memcpy/memset calls at -O2
_STUB_MEMCPY = bytes([
    0x48, 0x89, 0xF8,  # mov rax, rdi
    0x48, 0x89, 0xD1,  # mov rcx, rdx
    0xF3, 0xA4,        # rep movsb
    0xC3,              # ret
])
_STUB_MEMSET = bytes([
    0x4C, 0x89, 0xC0,  # mov rax, rdi -> wait: 48 89 f8
])
_STUB_MEMSET = bytes([
    0x49, 0x89, 0xF8,  # mov r8, rdi
    0x89, 0xF0,        # mov eax, esi
    0x48, 0x89, 0xD1,  # mov rcx, rdx
    0xF3, 0xAA,        # rep stosb
    0x4C, 0x89, 0xC0,  # mov rax, r8
    0xC3,              # ret
])


@dataclass
class RelocatedSection:
    name: str
    rel_off: int
    va: int
    size: int
    prot: int  # 1=X, 2=W, 0=RO
    data: bytes


@dataclass
class RelocatedElfObj:
    sections: list[RelocatedSection]
    symbols: dict[str, int]
    func_bytes: dict[str, bytes]
    obj_path: Path | None = None


def ensure_runtime_pch(pch_path: Path | None = None) -> Path:
    """Compile svm_runtime.hpp into a clang PCH if missing or stale."""
    target = pch_path or DEFAULT_PCH_PATH
    hdr = RUNTIME_INCLUDE / "svm_runtime.hpp"
    if target.exists() and target.stat().st_mtime >= hdr.stat().st_mtime:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_suffix(f".pch.tmp.{os.getpid()}")
    cmd = [
        "clang++",
        "-x", "c++-header",
        *DEFAULT_SYS_CFLAGS,
        "-Wno-pragma-once-outside-header",
        f"-I{RUNTIME_INCLUDE}",
        str(hdr),
        "-o",
        str(tmp_target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        tmp_target.unlink(missing_ok=True)
        raise RuntimeError(f"PCH build failed: {(proc.stderr or proc.stdout).strip()}")
    os.replace(tmp_target, target)
    return target


def compile_sysv_obj(
    cpp_code: str,
    out_obj: Path | None = None,
    extra_flags: tuple[str, ...] = (),
    pch_path: Path | None = None,
) -> tuple[bool, bytes, str]:
    """Compile C++20 source into an ELF64 .o file."""
    tmp_dir_ctx = None
    if out_obj is None:
        tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="svmobj_")
        tmp_dir = Path(tmp_dir_ctx.name)
        cpp_path = tmp_dir / "cand.cpp"
        obj_path = tmp_dir / "cand.o"
    else:
        cpp_path = out_obj.with_suffix(".cpp")
        obj_path = out_obj
        obj_path.parent.mkdir(parents=True, exist_ok=True)

    use_pch = pch_path
    if use_pch is None and not extra_flags and DEFAULT_PCH_PATH.exists():
        use_pch = DEFAULT_PCH_PATH

    cpp_path.write_text(cpp_code, encoding="utf-8")
    pch_flags = ("-include-pch", str(use_pch)) if use_pch is not None else ()
    cmd = [
        "clang++",
        *DEFAULT_SYS_CFLAGS,
        *extra_flags,
        *pch_flags,
        f"-I{RUNTIME_INCLUDE}",
        "-c",
        str(cpp_path),
        "-o",
        str(obj_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return False, b"", (proc.stderr or proc.stdout).strip()
        return True, obj_path.read_bytes(), ""
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


_DECL_SYM_RE = re.compile(r'^extern\s+"C"\s+.+?\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*;\s*$')


def _split_cpp_unit(sym: str, cpp_code: str) -> tuple[dict[str, str], str]:
    """Extract (external_decl_map, definition_body) from a lifted single-function C++ unit."""
    decls: dict[str, str] = {}
    body_lines: list[str] = []
    for ln in cpp_code.splitlines():
        s = ln.strip()
        if s == '#include "svm_runtime.hpp"' or s == f"// --- {sym} ---":
            continue
        m_decl = _DECL_SYM_RE.match(s)
        if m_decl and "{" not in s:
            dsym = m_decl.group(1)
            decls[dsym] = s
            continue
        body_lines.append(ln)
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()
    return decls, "\n".join(body_lines)


def combine_cpp_units(
    units: list[tuple[str, str]],
    max_units: int = 64,
    max_chars: int = 300_000,
) -> list[list[tuple[str, str]]]:
    """Partition (sym, cpp_code) units into conflict-free TU groups for batch compilation."""
    groups: list[list[tuple[str, str]]] = []
    cur_group: list[tuple[str, str]] = []
    cur_decls: dict[str, str] = {}
    cur_defs: set[str] = set()
    cur_chars = 0

    for sym, cpp_code in units:
        decls, _ = _split_cpp_unit(sym, cpp_code)
        conflict = False
        if cur_group:
            if len(cur_group) >= max_units or cur_chars + len(cpp_code) > max_chars:
                conflict = True
            elif sym in cur_defs or sym in cur_decls:
                conflict = True
            else:
                for dsym, dsig in decls.items():
                    if dsym in cur_defs and dsym != sym:
                        conflict = True
                        break
                    prev_sig = cur_decls.get(dsym)
                    if prev_sig is not None and prev_sig != dsig:
                        conflict = True
                        break
        if conflict:
            groups.append(cur_group)
            cur_group = []
            cur_decls = {}
            cur_defs = set()
            cur_chars = 0

        cur_group.append((sym, cpp_code))
        cur_defs.add(sym)
        for dsym, dsig in decls.items():
            cur_decls.setdefault(dsym, dsig)
        cur_chars += len(cpp_code)

    if cur_group:
        groups.append(cur_group)
    return groups


def merge_cpp_group(group: list[tuple[str, str]]) -> str:
    """Merge a conflict-free list of (sym, cpp_code) units into one C++20 translation unit."""
    seen_sigs: set[str] = set()
    ordered_decls: list[str] = []
    bodies: list[str] = []
    for sym, cpp_code in group:
        decls, body = _split_cpp_unit(sym, cpp_code)
        for dsig in decls.values():
            if dsig not in seen_sigs:
                seen_sigs.add(dsig)
                ordered_decls.append(dsig)
        if body:
            bodies.append(body)
    parts: list[str] = ['#include "svm_runtime.hpp"', ""]
    if ordered_decls:
        parts.extend(ordered_decls)
        parts.append("")
    parts.append("\n\n".join(bodies))
    parts.append("")
    return "\n".join(parts)


def _align_up(x: int, a: int) -> int:
    a = max(1, a)
    return (x + a - 1) & ~(a - 1)


def _read_cstr(buf: bytes, off: int) -> str:
    end = buf.find(b"\x00", off)
    if end == -1:
        end = len(buf)
    return buf[off:end].decode("utf-8", errors="replace")


def parse_and_relocate_elf_obj(
    obj_bytes: bytes,
    mock_map: dict[int, int] | None = None,
    image_base: int = K_IMAGE_BASE,
    obj_base: int = K_OBJ_BASE,
    prefer_internal_svm_defs: bool = False,
) -> RelocatedElfObj:
    """Parse an ELF64 relocatable .o and relocate all SHF_ALLOC sections into [obj_base..]."""
    if obj_bytes[:4] != b"\x7fELF" or obj_bytes[4] != 2:
        raise ValueError("Not a 64-bit ELF object")

    (
        _, _, _, _, _, e_shoff, _, _, _, _, e_shentsize, e_shnum, e_shstrndx
    ) = struct.unpack_from("<HHIQQQIHHHHHH", obj_bytes, 16)

    shdrs = []
    for i in range(e_shnum):
        sh = struct.unpack_from("<IIQQQQIIQQ", obj_bytes, e_shoff + i * e_shentsize)
        shdrs.append({
            "idx": i,
            "sh_name": sh[0],
            "sh_type": sh[1],
            "sh_flags": sh[2],
            "sh_addr": sh[3],
            "sh_offset": sh[4],
            "sh_size": sh[5],
            "sh_link": sh[6],
            "sh_info": sh[7],
            "sh_addralign": sh[8],
            "sh_entsize": sh[9],
        })

    shstr_off = shdrs[e_shstrndx]["sh_offset"]
    shstr_sz = shdrs[e_shstrndx]["sh_size"]
    shstr = obj_bytes[shstr_off:shstr_off + shstr_sz]
    for s in shdrs:
        s["name"] = _read_cstr(shstr, s["sh_name"])

    # Allocate SHF_ALLOC sections into obj_base (page-aligned per protection class for clean mprotect)
    alloc_secs = [s for s in shdrs if (s["sh_flags"] & SHF_ALLOC) and s["sh_size"] > 0]
    sec_data: dict[int, bytearray] = {}
    sec_va: dict[int, int] = {}
    sec_rel_off: dict[int, int] = {}
    sec_prot: dict[int, int] = {}

    cur_off = 0
    # Group by prot so RX / RO / RW never share a 4 KiB page
    def prot_of(s):
        p = 0
        if s["sh_flags"] & SHF_EXECINSTR:
            p |= 1
        if s["sh_flags"] & SHF_WRITE:
            p |= 2
        return p

    for prot_cls in (1, 0, 2, 3):
        group = [s for s in alloc_secs if prot_of(s) == prot_cls]
        if not group:
            continue
        cur_off = _align_up(cur_off, 0x1000)
        for s in group:
            align = max(16, s["sh_addralign"])
            cur_off = _align_up(cur_off, align)
            idx = s["idx"]
            sec_rel_off[idx] = cur_off
            sec_va[idx] = obj_base + cur_off
            sec_prot[idx] = prot_cls
            if s["sh_type"] == SHT_NOBITS:
                sec_data[idx] = bytearray(s["sh_size"])
            else:
                sec_data[idx] = bytearray(obj_bytes[s["sh_offset"]:s["sh_offset"] + s["sh_size"]])
            cur_off += s["sh_size"]

    # Reserve inline helper stubs (memcpy/memset) + synthetic .got on separate pages
    cur_off = _align_up(cur_off, 0x1000)
    helpers_rel_off = cur_off
    helpers_va = obj_base + helpers_rel_off
    helpers_buf = bytearray(_STUB_MEMCPY + _STUB_MEMSET)
    memcpy_va = helpers_va
    memset_va = helpers_va + len(_STUB_MEMCPY)
    cur_off += _align_up(len(helpers_buf), 0x1000)

    got_rel_off = cur_off
    got_va = obj_base + got_rel_off
    got_entries: dict[int, int] = {}  # sym_idx -> slot_va
    got_buf = bytearray()

    # Parse symbol table
    symtab_sec = next((s for s in shdrs if s["sh_type"] == SHT_SYMTAB), None)
    if symtab_sec is None:
        raise ValueError("Missing .symtab in ELF .o")
    strtab_sec = shdrs[symtab_sec["sh_link"]]
    strtab = obj_bytes[strtab_sec["sh_offset"]:strtab_sec["sh_offset"] + strtab_sec["sh_size"]]
    sym_ent = symtab_sec["sh_entsize"] or 24
    n_syms = symtab_sec["sh_size"] // sym_ent

    syms = []
    sym_va_map: dict[str, int] = {}
    func_ranges: list[tuple[str, int, int, int]] = []  # (name, shndx, st_value, st_size)

    mock_map = mock_map or {}

    def resolve_sym_va(sym_idx: int) -> int:
        st_name, st_info, st_other, st_shndx, st_value, st_size = syms[sym_idx]
        sname = _read_cstr(strtab, st_name)
        if st_shndx == 0:  # SHN_UNDEF
            m = _SVM_VA_RE.match(sname)
            if m:
                target_rva = int(m.group(1), 16)
                if prefer_internal_svm_defs:
                    internal_sym = f"svm_va_{target_rva:08x}"
                    if internal_sym in sym_va_map:
                        return sym_va_map[internal_sym]
                if target_rva in mock_map:
                    return mock_map[target_rva]
                return image_base + target_rva
            if sname == "memcpy":
                return memcpy_va
            if sname == "memset":
                return memset_va
            raise KeyError(f"Unresolved external ELF symbol: {sname!r}")
        if st_shndx == 0xFFF1:  # SHN_ABS
            return st_value
        if st_shndx in sec_va:
            return sec_va[st_shndx] + st_value
        raise KeyError(f"Symbol {sname!r} in non-alloc section {st_shndx}")

    for i in range(n_syms):
        st = struct.unpack_from("<IBBHQQ", obj_bytes, symtab_sec["sh_offset"] + i * sym_ent)
        syms.append(st)
        st_name, st_info, _, st_shndx, st_value, st_size = st
        sname = _read_cstr(strtab, st_name)
        if st_shndx in sec_va and sname:
            va = sec_va[st_shndx] + st_value
            sym_va_map[sname] = va
            if (st_info & 0xF) == 2 and st_size > 0:
                func_ranges.append((sname, st_shndx, st_value, st_size))

    # Apply RELA relocations
    for rela_sec in shdrs:
        if rela_sec["sh_type"] != SHT_RELA:
            continue
        target_shndx = rela_sec["sh_info"]
        if target_shndx not in sec_data:
            continue
        buf = sec_data[target_shndx]
        base_va = sec_va[target_shndx]
        n_rel = rela_sec["sh_size"] // 24
        for ri in range(n_rel):
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", obj_bytes, rela_sec["sh_offset"] + ri * 24)
            sym_idx = r_info >> 32
            rtype = r_info & 0xFFFFFFFF
            P = base_va + r_offset
            S = resolve_sym_va(sym_idx)

            if rtype == R_X86_64_64:
                struct.pack_into("<Q", buf, r_offset, (S + r_addend) & 0xFFFFFFFFFFFFFFFF)
            elif rtype in (R_X86_64_PC32, R_X86_64_PLT32):
                val = (S + r_addend) - P
                struct.pack_into("<i", buf, r_offset, val)
            elif rtype in (R_X86_64_GOTPCREL, R_X86_64_GOTPCRELX, R_X86_64_REX_GOTPCRELX):
                if sym_idx not in got_entries:
                    slot_va = got_va + len(got_buf)
                    got_entries[sym_idx] = slot_va
                    got_buf.extend(struct.pack("<Q", S))
                G_slot = got_entries[sym_idx]
                val = (G_slot + r_addend) - P
                struct.pack_into("<i", buf, r_offset, val)
            elif rtype == R_X86_64_32:
                struct.pack_into("<I", buf, r_offset, (S + r_addend) & 0xFFFFFFFF)
            elif rtype == R_X86_64_32S:
                struct.pack_into("<i", buf, r_offset, S + r_addend)
            else:
                raise ValueError(f"Unsupported ELF relocation type {rtype} in {rela_sec['name']}")

    out_secs: list[RelocatedSection] = []
    for s in alloc_secs:
        idx = s["idx"]
        out_secs.append(RelocatedSection(
            name=s["name"],
            rel_off=sec_rel_off[idx],
            va=sec_va[idx],
            size=len(sec_data[idx]),
            prot=sec_prot[idx],
            data=bytes(sec_data[idx]),
        ))

    out_secs.append(RelocatedSection(
        name=".svm_helpers",
        rel_off=helpers_rel_off,
        va=helpers_va,
        size=len(helpers_buf),
        prot=1,
        data=bytes(helpers_buf),
    ))
    if got_buf:
        out_secs.append(RelocatedSection(
            name=".svm_got",
            rel_off=got_rel_off,
            va=got_va,
            size=len(got_buf),
            prot=0,
            data=bytes(got_buf),
        ))

    func_bytes: dict[str, bytes] = {}
    for sname, shndx, st_val, st_size in func_ranges:
        func_bytes[sname] = bytes(sec_data[shndx][st_val:st_val + st_size])

    return RelocatedElfObj(
        sections=out_secs,
        symbols=sym_va_map,
        func_bytes=func_bytes,
    )


def link_relocatable_objs(obj_blobs: list[bytes]) -> tuple[bool, bytes, str]:
    """Combine multiple ELF64 relocatable .o blobs into one relocatable .o via `ld -r`."""
    if not obj_blobs:
        return False, b"", "no input objs"
    if len(obj_blobs) == 1:
        return True, obj_blobs[0], ""
    with tempfile.TemporaryDirectory(prefix="svmldr_") as td:
        td_p = Path(td)
        paths: list[str] = []
        for idx, blob in enumerate(obj_blobs):
            p = td_p / f"in_{idx}.o"
            p.write_bytes(blob)
            paths.append(str(p))
        out_p = td_p / "merged.o"
        proc = subprocess.run(
            ["ld", "-r", "-z", "muldefs", *paths, "-o", str(out_p)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return False, b"", (proc.stderr or proc.stdout).strip()
        return True, out_p.read_bytes(), ""
