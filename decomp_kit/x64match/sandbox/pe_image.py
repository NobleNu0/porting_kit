"""Generic Win64 PE32+ image parser and SQLite PeContext cache."""
from __future__ import annotations

import json
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_REG_RIP

_MD_DETAIL = Cs(CS_ARCH_X86, CS_MODE_64)
_MD_DETAIL.detail = True

_PE_IAT_CACHE: dict[int, dict[int, tuple[str, str]]] = {}
_PE_TLS_IDX_CACHE: dict[int, int | None] = {}


@dataclass(frozen=True)
class PeSection:
    name: str
    vsize: int
    vaddr: int
    rsize: int
    roff: int
    chars: int

    @property
    def is_exec(self) -> bool:
        return bool(self.chars & 0x20000000)

    @property
    def is_write(self) -> bool:
        return bool(self.chars & 0x80000000)

    @property
    def is_read(self) -> bool:
        return bool(self.chars & 0x40000000)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "vaddr": self.vaddr,
            "vsize": self.vsize,
            "roff": self.roff,
            "rsize": self.rsize,
            "chars": self.chars,
        }


@dataclass
class PeMetadata:
    image_base: int
    entry_rva: int
    size_of_image: int
    sections: list[PeSection]
    data_dirs: list[tuple[int, int]]


def parse_pe_metadata(raw: bytes) -> PeMetadata:
    if len(raw) < 64 or raw[:2] != b"MZ":
        raise ValueError("Invalid PE: missing MZ signature")
    pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
    if pe_off + 24 > len(raw) or raw[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError("Invalid PE: missing PE signature")
    num_sec = struct.unpack_from("<H", raw, pe_off + 6)[0]
    opt_sz = struct.unpack_from("<H", raw, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", raw, opt_off)[0]
    if magic != 0x20B:
        raise ValueError(f"Expected PE32+ (0x20B), got {hex(magic)}")
    entry_rva = struct.unpack_from("<I", raw, opt_off + 16)[0]
    image_base = struct.unpack_from("<Q", raw, opt_off + 24)[0]
    size_of_image = struct.unpack_from("<I", raw, opt_off + 56)[0]
    num_rva_sizes = struct.unpack_from("<I", raw, opt_off + 108)[0]
    data_dirs: list[tuple[int, int]] = []
    for i in range(min(16, num_rva_sizes)):
        rva, sz = struct.unpack_from("<II", raw, opt_off + 112 + i * 8)
        data_dirs.append((rva, sz))

    sec_off = opt_off + opt_sz
    sections: list[PeSection] = []
    for i in range(num_sec):
        sh = sec_off + i * 40
        nm = raw[sh : sh + 8].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        vsize, vaddr, rsize, roff = struct.unpack_from("<IIII", raw, sh + 8)
        chars = struct.unpack_from("<I", raw, sh + 36)[0]
        sections.append(PeSection(name=nm, vsize=vsize, vaddr=vaddr, rsize=rsize, roff=roff, chars=chars))

    return PeMetadata(
        image_base=image_base,
        entry_rva=entry_rva,
        size_of_image=size_of_image,
        sections=sections,
        data_dirs=data_dirs,
    )


def rva_to_off(sections: list[dict[str, Any]] | list[PeSection], rva: int) -> int | None:
    for s in sections:
        if isinstance(s, PeSection):
            va, vs, ro, rs = s.vaddr, s.vsize, s.roff, s.rsize
        else:
            va, vs, ro, rs = int(s["vaddr"]), int(s["vsize"]), int(s["roff"]), int(s["rsize"])
        span = max(vs, rs)
        if va <= rva < va + span:
            if (rva - va) < rs:
                return ro + (rva - va)
            return None
    return None


def is_writable_rva(sections: list[dict[str, Any]] | list[PeSection], rva: int) -> bool:
    for s in sections:
        if isinstance(s, PeSection):
            va, vs, rs, chars = s.vaddr, s.vsize, s.rsize, s.chars
        else:
            va, vs, rs, chars = int(s["vaddr"]), int(s["vsize"]), int(s["rsize"]), int(s["chars"])
        if va <= rva < va + max(vs, rs):
            return bool(chars & 0x80000000)
    return False


class PeContext:
    """Cached read-only view of target PE, sections, function sizes, and optional reflection metadata."""

    _CACHE: dict[tuple[str, int, int], PeContext] = {}

    def __new__(cls, db_path: Path) -> PeContext:
        p = Path(db_path).resolve()
        try:
            st = p.stat()
            key = (str(p), st.st_mtime_ns, st.st_size)
        except OSError:
            key = (str(p), 0, 0)
        cached = cls._CACHE.get(key)
        if cached is not None:
            return cached
        inst = super().__new__(cls)
        inst._pe_cache_key = key
        inst._pe_initialized = False
        return inst

    def __init__(self, db_path: Path):
        if getattr(self, "_pe_initialized", False):
            return
        self.db_path = Path(db_path).resolve()
        conn = sqlite3.connect(str(self.db_path))
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            self.sections: list[dict[str, Any]] = json.loads(meta["sections_json"])
            self.image_base = int(meta["image_base"], 16)
            self.exe_path = Path(meta["exe_path"])
            self.chkstk_rvas: frozenset[int] = frozenset(int(r) for r in json.loads(meta.get("chkstk_rvas_json", "[]")))
            self.namespace: str = str(meta.get("namespace", "x64match"))
            self.mxcsr_or: int = int(meta.get("mxcsr_or", "0x8900"), 16)
            self.mxcsr_clear: int = int(meta.get("mxcsr_clear", "0x3f"), 16)
            self.fn_sizes: dict[int, int] = {
                int(r): int(s) for r, s in conn.execute("SELECT rva, size FROM functions").fetchall()
            }
            self.fn_names: dict[int, str] = {
                int(r): str(n) for r, n in conn.execute("SELECT rva, name FROM functions WHERE name IS NOT NULL").fetchall()
            }
            self.fn_status: dict[int, str] = {
                int(r): str(st) for r, st in conn.execute("SELECT rva, status FROM functions").fetchall()
            }
            self.par_by_init: dict[int, dict[str, Any]] = {}
            has_par = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='par_types'"
            ).fetchone()
            if has_par:
                for row in conn.execute(
                    "SELECT init_rva, static_info_rva, type_hash, type_name, struct_size, align, flags18, is_derived, base_init_rva, alloc_rva, dtor_rva FROM par_types"
                ).fetchall():
                    self.par_by_init[int(row[0])] = {
                        "init_rva": int(row[0]),
                        "static_info_rva": int(row[1] or 0),
                        "type_hash": int(row[2]) & 0xFFFFFFFF,
                        "type_name": str(row[3]),
                        "struct_size": int(row[4]),
                        "align": int(row[5]),
                        "flags18": int(row[6] or 0),
                        "is_derived": int(row[7] or 0),
                        "base_init_rva": int(row[8] or 0),
                        "alloc_rva": int(row[9] or 0),
                        "dtor_rva": int(row[10] or 0),
                    }
        finally:
            conn.close()

        self.exe: bytes = self.exe_path.read_bytes()
        self.pe_meta: PeMetadata = parse_pe_metadata(self.exe)
        self.text_s = next(s for s in self.sections if s["name"] == ".text")
        self.max_rva = max((int(s["vaddr"]) + max(int(s["vsize"]), int(s["rsize"])) for s in self.sections), default=0)
        self._pe_initialized = True
        cache = type(self)._CACHE
        stale = [k for k in cache if k[0] == self._pe_cache_key[0] and k != self._pe_cache_key]
        for k in stale:
            del cache[k]
        cache[self._pe_cache_key] = self

    def rva_to_off(self, rva: int) -> int | None:
        return rva_to_off(self.sections, rva)

    def is_writable_rva(self, rva: int) -> bool:
        return is_writable_rva(self.sections, rva)

    def func_bytes(self, rva: int) -> bytes:
        sz = self.fn_sizes[rva]
        off = self.text_s["roff"] + (rva - self.text_s["vaddr"])
        return self.exe[off : off + sz]

    def disasm(self, rva: int, size: int | None = None) -> list[Any]:
        sz = size if size is not None else self.fn_sizes[rva]
        off = self.text_s["roff"] + (rva - self.text_s["vaddr"])
        code = self.exe[off : off + sz]
        return list(_MD_DETAIL.disasm(code, self.image_base + rva))

    def rip_target(self, ins: Any) -> int | None:
        bound = max(0x10000000, self.max_rva)
        for op in ins.operands:
            if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP:
                tgt = ins.address + ins.size + op.mem.disp - self.image_base
                if 0 < tgt < bound:
                    return int(tgt)
            elif op.type == X86_OP_IMM and ins.mnemonic in (
                "call", "jmp", "je", "jne", "jz", "jnz",
                "jl", "jle", "jg", "jge", "ja", "jae",
                "jb", "jbe", "js", "jns",
            ):
                tgt = int(op.imm) - self.image_base
                if 0 < tgt < bound:
                    return int(tgt)
        return None

    def read_bytes(self, rva: int, n: int) -> bytes:
        off = self.rva_to_off(rva)
        if off is None or off < 0 or off + n > len(self.exe):
            return b""
        return self.exe[off : off + n]

    def read_u32(self, rva: int) -> int | None:
        b = self.read_bytes(rva, 4)
        return struct.unpack_from("<I", b, 0)[0] if len(b) == 4 else None

    def read_u64(self, rva: int) -> int | None:
        b = self.read_bytes(rva, 8)
        return struct.unpack_from("<Q", b, 0)[0] if len(b) == 8 else None

    def read_cstr(self, rva: int, max_len: int = 256) -> str | None:
        off = self.rva_to_off(rva)
        if off is None or off < 0 or off >= len(self.exe):
            return None
        end = self.exe.find(b"\x00", off, min(len(self.exe), off + max_len))
        if end < 0:
            return None
        return self.exe[off:end].decode("utf-8", errors="replace")


def get_pe_iat_map(pe: PeContext) -> dict[int, tuple[str, str]]:
    """Map IAT slot RVA -> (dll_lower, func_name) from the PE Import Directory."""
    key = id(pe)
    cached = _PE_IAT_CACHE.get(key)
    if cached is not None:
        return cached
    out: dict[int, tuple[str, str]] = {}
    if len(pe.pe_meta.data_dirs) > 1:
        imp_rva, imp_sz = pe.pe_meta.data_dirs[1]
        if imp_rva and imp_sz:
            pos = 0
            while pos + 20 <= imp_sz:
                desc = pe.read_bytes(imp_rva + pos, 20)
                if len(desc) < 20:
                    break
                oft, _ts, _fc, name_rva, ft = struct.unpack_from("<IIIII", desc, 0)
                if oft == 0 and name_rva == 0 and ft == 0:
                    break
                dll = (pe.read_cstr(name_rva) or "").lower()
                ilt_rva = oft if oft != 0 else ft
                idx = 0
                while True:
                    val = pe.read_u64(ilt_rva + idx * 8)
                    if val is None or val == 0:
                        break
                    slot_rva = ft + idx * 8
                    if val & (1 << 63):
                        out[slot_rva] = (dll, f"ord_{val & 0xFFFF}")
                    else:
                        nm = pe.read_cstr((val & 0x7FFFFFFF) + 2) or ""
                        out[slot_rva] = (dll, nm)
                    idx += 1
                pos += 20
    _PE_IAT_CACHE[key] = out
    return out


def get_pe_tls_index_rva(pe: PeContext) -> int | None:
    """Return the RVA of PE TLS AddressOfIndex (from DataDirectory[9] IMAGE_TLS_DIRECTORY64)."""
    key = id(pe)
    if key in _PE_TLS_IDX_CACHE:
        return _PE_TLS_IDX_CACHE[key]
    res: int | None = None
    if len(pe.pe_meta.data_dirs) > 9:
        tls_dir_rva, _ = pe.pe_meta.data_dirs[9]
        if tls_dir_rva:
            idx_va = pe.read_u64(tls_dir_rva + 16)
            if idx_va is not None and idx_va >= pe.image_base:
                rva = idx_va - pe.image_base
                if 0 < rva < max(0x10000000, pe.max_rva):
                    res = int(rva)
    _PE_TLS_IDX_CACHE[key] = res
    return res
