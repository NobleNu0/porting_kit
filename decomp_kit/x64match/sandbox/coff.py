"""Win64-MSVC clang++ driver, AMD64 COFF .obj parser/relocator, and normalized asm checker."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capstone import CS_ARCH_X86, CS_MODE_64, Cs

from x64match.config import (
    DEFAULT_COMPILER_FLAGS,
    RUNTIME_FREESTANDING_DIR,
    RUNTIME_INCLUDE_DIR,
    TargetConfig,
    get_active_config,
)
from x64match.sandbox.pe_image import PeContext

_RVA_SYM_RE = re.compile(r"^__(?:x64m|port)_rva_([0-9a-fA-F]+)(?:@@\d+)?$")

IMAGE_SCN_CNT_CODE = 0x00000020
IMAGE_SCN_CNT_INIT_DATA = 0x00000040
IMAGE_SCN_CNT_UNINIT_DATA = 0x00000080
IMAGE_SCN_MEM_DISCARDABLE = 0x02000000
IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SCN_MEM_READ = 0x40000000
IMAGE_SCN_MEM_WRITE = 0x80000000

IMAGE_REL_AMD64_ADDR64 = 1
IMAGE_REL_AMD64_ADDR32 = 2
IMAGE_REL_AMD64_ADDR32NB = 3
IMAGE_REL_AMD64_REL32 = 4
IMAGE_REL_AMD64_REL32_5 = 9
IMAGE_REL_AMD64_SECTION = 10
IMAGE_REL_AMD64_SECREL = 11

_STUB_MEMCPY = bytes([
    0x57, 0x56,
    0x48, 0x89, 0xC8,
    0x48, 0x89, 0xCF,
    0x48, 0x89, 0xD6,
    0x4C, 0x89, 0xC1,
    0xF3, 0xA4,
    0x5E, 0x5F,
    0xC3,
])
_STUB_MEMSET = bytes([
    0x57,
    0x48, 0x89, 0xCF,
    0x49, 0x89, 0xC9,
    0x88, 0xD0,
    0x4C, 0x89, 0xC1,
    0xF3, 0xAA,
    0x4C, 0x89, 0xC8,
    0x5F,
    0xC3,
])
_STUB_MEMMOVE = bytes([
    0x57, 0x56,
    0x48, 0x89, 0xC8,
    0x48, 0x39, 0xD1,
    0x76, 0x18,
    0x4D, 0x85, 0xC0,
    0x74, 0x1E,
    0x4A, 0x8D, 0x7C, 0x01, 0xFF,
    0x4A, 0x8D, 0x74, 0x02, 0xFF,
    0x4C, 0x89, 0xC1,
    0xFD, 0xF3, 0xA4, 0xFC,
    0xEB, 0x0B,
    0x48, 0x89, 0xCF,
    0x48, 0x89, 0xD6,
    0x4C, 0x89, 0xC1,
    0xF3, 0xA4,
    0x5E, 0x5F,
    0xC3,
])

_CAPSTONE_MD = Cs(CS_ARCH_X86, CS_MODE_64)


def find_win64_clangxx() -> str:
    cands = (
        (
            os.environ.get("X64MATCH_CLANGXX"),
            "/opt/homebrew/opt/llvm/bin/clang++",
            "/usr/local/opt/llvm/bin/clang++",
            "clang++",
            "/usr/bin/clang++",
        )
        if sys.platform == "darwin"
        else (
            os.environ.get("X64MATCH_CLANGXX"),
            "clang++",
            "/usr/bin/clang++",
        )
    )
    for cand in cands:
        if not cand:
            continue
        if "/" in cand:
            if Path(cand).exists():
                return cand
        else:
            p = shutil.which(cand)
            if p:
                return p
    raise RuntimeError("No clang++ compiler found for --target=x86_64-pc-windows-msvc")


def default_win64_flags(config: TargetConfig | None = None) -> list[str]:
    cfg = config or get_active_config()
    base_flags = list(cfg.compiler_flags) if cfg is not None else list(DEFAULT_COMPILER_FLAGS)
    flags = [
        *base_flags,
        "-isystem",
        str(RUNTIME_FREESTANDING_DIR),
        "-I",
        str(RUNTIME_INCLUDE_DIR),
    ]
    if cfg is not None:
        for inc in cfg.include_dirs:
            flags.extend(["-I", str(inc)])
    return flags


def compile_win64_obj(
    src_path: Path,
    out_obj: Path | None = None,
    extra_flags: list[str] | None = None,
    config: TargetConfig | None = None,
) -> tuple[Path, str, str]:
    """Compile a C++20 TU into a Win64-MSVC COFF .obj. Returns (obj_path, src_sha256, flags_str)."""
    src_path = Path(src_path).resolve()
    cfg = config or get_active_config()
    if out_obj is None:
        base_build = (cfg.build_dir if (cfg and cfg.build_dir) else Path.cwd() / "build")
        out_dir = base_build / "win64_objs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_obj = out_dir / (src_path.stem + ".obj")
    else:
        out_obj = Path(out_obj)
        out_obj.parent.mkdir(parents=True, exist_ok=True)

    clang = find_win64_clangxx()
    base_flags = default_win64_flags(cfg)
    flags = base_flags + (extra_flags or [])
    dep_file = out_obj.with_suffix(".d")
    cmd = [clang, *flags, "-MD", "-MF", str(dep_file), "-c", str(src_path), "-o", str(out_obj)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Win64-MSVC compile failed for {src_path}:\n{r.stderr}")

    h = hashlib.sha256()
    deps = {src_path}
    hash_roots = [RUNTIME_INCLUDE_DIR.resolve(), RUNTIME_FREESTANDING_DIR.resolve(), src_path.parent.resolve()]
    if cfg is not None:
        hash_roots.extend(d.resolve() for d in cfg.include_dirs)
    if dep_file.exists():
        raw_d = dep_file.read_text(encoding="utf-8", errors="ignore").replace("\\\n", " ")
        parts = raw_d.split(":", 1)
        if len(parts) == 2:
            for tok in parts[1].split():
                p = Path(tok)
                if p.exists():
                    rp = p.resolve()
                    if any(rp.is_relative_to(rt) for rt in hash_roots):
                        deps.add(rp)
    for p in sorted(deps):
        h.update(p.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    core_flags = cfg.compiler_flags if cfg is not None else list(DEFAULT_COMPILER_FLAGS)
    flags_str = " ".join(list(core_flags) + (extra_flags or []))
    return out_obj, h.hexdigest(), flags_str


def _align_up(x: int, a: int = 0x1000) -> int:
    return (x + a - 1) & ~(a - 1)


@dataclass
class MappedSection:
    name: str
    va: int
    size: int
    perm: str
    data: bytearray


@dataclass
class RelocatedCoff:
    obj_path: Path
    sections: list[MappedSection]
    symbols: dict[str, int]
    symbol_sizes: dict[str, int]

    def get_func_bytes(self, sym: str) -> tuple[int, bytes]:
        va = self.symbols[sym]
        sz = self.symbol_sizes[sym]
        for s in self.sections:
            if s.va <= va < s.va + len(s.data):
                off = va - s.va
                return va, bytes(s.data[off : off + sz])
        raise KeyError(f"Symbol {sym} at {hex(va)} not found in mapped sections")


def _coff_sym_name(raw: bytes, sym_off: int, str_tbl_off: int) -> str:
    short = raw[sym_off : sym_off + 8]
    if short[:4] == b"\x00\x00\x00\x00":
        str_off = struct.unpack_from("<I", short, 4)[0]
        p = str_tbl_off + str_off
        end = raw.find(b"\x00", p)
        return raw[p:end].decode("utf-8", errors="replace")
    return short.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def parse_and_relocate_coff(
    obj_path: Path,
    *,
    base_va: int | None = None,
    image_base: int | None = None,
    extra_symbols: dict[str, int] | None = None,
) -> RelocatedCoff:
    """Parse an AMD64 COFF .obj, map sections at `base_va`, and resolve external RVA symbols."""
    from x64match.config import get_sandbox_layout
    lay = get_sandbox_layout()
    if base_va is None:
        base_va = lay.coff_base
    if image_base is None:
        image_base = lay.image_base

    raw = Path(obj_path).read_bytes()
    machine, n_secs, _ts, sym_ptr, n_syms, opt_hdr_sz, _chars = struct.unpack_from("<HHIIIHH", raw, 0)
    if machine != 0x8664:
        raise ValueError(f"Expected AMD64 COFF (0x8664), got {hex(machine)} in {obj_path}")

    sec_hdr_off = 20 + opt_hdr_sz
    str_tbl_off = sym_ptr + n_syms * 18

    raw_secs: list[dict[str, Any]] = []
    for i in range(n_secs):
        sh = sec_hdr_off + i * 40
        nm_b = raw[sh : sh + 8]
        if nm_b.startswith(b"/"):
            so = int(nm_b[1:].split(b"\x00", 1)[0])
            p = str_tbl_off + so
            end = raw.find(b"\x00", p)
            nm = raw[p:end].decode("utf-8", errors="replace")
        else:
            nm = nm_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        vsz, _vaddr, rsz, rptr, relptr, _lnptr, nrel, _nln, chars = struct.unpack_from("<IIIIIIHHI", raw, sh + 8)
        raw_secs.append({
            "idx": i + 1,
            "name": nm,
            "vsz": vsz,
            "rsz": rsz,
            "rptr": rptr,
            "relptr": relptr,
            "nrel": nrel,
            "chars": chars,
        })

    ext_map = dict(extra_symbols or {})

    cursor = base_va
    stub_va = cursor
    stub_buf = bytearray(_STUB_MEMCPY + _STUB_MEMSET + _STUB_MEMMOVE)
    builtins_va = {
        "memcpy": stub_va,
        "memset": stub_va + len(_STUB_MEMCPY),
        "memmove": stub_va + len(_STUB_MEMCPY) + len(_STUB_MEMSET),
    }
    mapped_secs: list[MappedSection] = [
        MappedSection(name=".sb_stubs", va=stub_va, size=_align_up(len(stub_buf)), perm="RX", data=stub_buf)
    ]
    cursor += _align_up(len(stub_buf))

    sec_map: dict[int, MappedSection] = {}
    for rs in raw_secs:
        chars = rs["chars"]
        if (chars & IMAGE_SCN_MEM_DISCARDABLE) or rs["name"].startswith((".debug", ".llvm", ".drectve", ".pdata", ".xdata")):
            continue
        sz = max(rs["vsz"], rs["rsz"])
        if sz == 0:
            continue
        if chars & IMAGE_SCN_MEM_EXECUTE:
            perm = "RX"
        elif chars & IMAGE_SCN_MEM_WRITE:
            perm = "RW"
        else:
            perm = "R"
        buf = bytearray(sz)
        if rs["rptr"] and rs["rsz"]:
            d = raw[rs["rptr"] : rs["rptr"] + rs["rsz"]]
            buf[: len(d)] = d
        ms = MappedSection(name=rs["name"], va=cursor, size=_align_up(sz), perm=perm, data=buf)
        mapped_secs.append(ms)
        sec_map[rs["idx"]] = ms
        cursor += ms.size

    sym_vas: dict[int, int] = {}
    sym_sec_vas: dict[int, int] = {}
    sym_names: dict[int, str] = {}
    public_syms: dict[str, int] = {}
    sec_sym_offs: dict[int, list[tuple[int, str]]] = {}

    si = 0
    while si < n_syms:
        so = sym_ptr + si * 18
        nm = _coff_sym_name(raw, so, str_tbl_off)
        val, sec_num, _stype, sclass, n_aux = struct.unpack_from("<IhHBB", raw, so + 8)
        sym_names[si] = nm
        if sec_num > 0 and sec_num in sec_map:
            va = sec_map[sec_num].va + val
            sym_vas[si] = va
            sym_sec_vas[si] = sec_map[sec_num].va
            if sclass in (2, 3) and not nm.startswith("."):
                public_syms[nm] = va
                if "@@" in nm:
                    base_nm = nm.split("@@", 1)[0]
                    if base_nm not in public_syms:
                        public_syms[base_nm] = va
                sec_sym_offs.setdefault(sec_num, []).append((val, nm))
        elif sec_num == 0 and sclass == 2:
            if nm in ext_map:
                sym_vas[si] = ext_map[nm]
            elif "@@" in nm and nm.split("@@", 1)[0] in ext_map:
                sym_vas[si] = ext_map[nm.split("@@", 1)[0]]
            elif nm in builtins_va:
                sym_vas[si] = builtins_va[nm]
            else:
                m = _RVA_SYM_RE.match(nm)
                if m:
                    sym_vas[si] = image_base + int(m.group(1), 16)
        si += 1 + n_aux

    sym_sizes: dict[str, int] = {}
    for sec_num, pairs in sec_sym_offs.items():
        ms = sec_map[sec_num]
        pairs_sorted = sorted(set(pairs))
        for idx, (off_v, nm) in enumerate(pairs_sorted):
            next_off = pairs_sorted[idx + 1][0] if idx + 1 < len(pairs_sorted) else len(ms.data)
            sym_sizes[nm] = max(0, next_off - off_v)
            if "@@" in nm:
                base_nm = nm.split("@@", 1)[0]
                if base_nm not in sym_sizes:
                    sym_sizes[base_nm] = sym_sizes[nm]

    for rs in raw_secs:
        sec_num = rs["idx"]
        if sec_num not in sec_map or rs["nrel"] == 0:
            continue
        ms = sec_map[sec_num]
        for r in range(rs["nrel"]):
            roff = rs["relptr"] + r * 10
            vaddr, sym_idx, rtype = struct.unpack_from("<IIH", raw, roff)
            if sym_idx not in sym_vas:
                snm = sym_names.get(sym_idx, f"sym#{sym_idx}")
                raise RuntimeError(
                    f"Unresolved external COFF symbol '{snm}' in {obj_path} section {ms.name} at +{hex(vaddr)}"
                )
            tva = sym_vas[sym_idx]
            pva = ms.va + vaddr
            if rtype == IMAGE_REL_AMD64_ADDR64:
                cur = struct.unpack_from("<Q", ms.data, vaddr)[0]
                struct.pack_into("<Q", ms.data, vaddr, (cur + tva) & 0xFFFFFFFFFFFFFFFF)
            elif rtype == IMAGE_REL_AMD64_ADDR32:
                cur = struct.unpack_from("<I", ms.data, vaddr)[0]
                struct.pack_into("<I", ms.data, vaddr, (cur + tva) & 0xFFFFFFFF)
            elif rtype == IMAGE_REL_AMD64_ADDR32NB:
                cur = struct.unpack_from("<I", ms.data, vaddr)[0]
                struct.pack_into("<I", ms.data, vaddr, (cur + tva - base_va) & 0xFFFFFFFF)
            elif IMAGE_REL_AMD64_REL32 <= rtype <= IMAGE_REL_AMD64_REL32_5:
                extra = rtype - IMAGE_REL_AMD64_REL32
                cur = struct.unpack_from("<i", ms.data, vaddr)[0]
                disp = tva - (pva + 4 + extra) + cur
                if not (-0x80000000 <= disp <= 0x7FFFFFFF):
                    raise RuntimeError(
                        f"COFF REL32 overflow ({hex(disp)}) patching {ms.name}+{hex(vaddr)} -> {hex(tva)}"
                    )
                struct.pack_into("<i", ms.data, vaddr, disp)
            elif rtype == IMAGE_REL_AMD64_SECREL:
                sec_va = sym_sec_vas.get(sym_idx, tva & ~0xFFF)
                cur = struct.unpack_from("<I", ms.data, vaddr)[0]
                struct.pack_into("<I", ms.data, vaddr, (cur + (tva - sec_va)) & 0xFFFFFFFF)
            elif rtype == 0:
                pass
            else:
                raise RuntimeError(f"Unsupported AMD64 COFF relocation type {rtype} in {obj_path}")

    return RelocatedCoff(obj_path=Path(obj_path), sections=mapped_secs, symbols=public_syms, symbol_sizes=sym_sizes)


def _norm_asm_seq(code: bytes, va: int) -> list[str]:
    seq: list[str] = []
    for ins in _CAPSTONE_MD.disasm(code, va):
        if ins.mnemonic in ("nop", "int3"):
            continue
        seq.append(ins.mnemonic)
    return seq


def check_norm_asm_match(
    orig_rva: int,
    coff: RelocatedCoff,
    cand_sym: str,
    db_path: Path | None = None,
    *,
    pe_ctx: PeContext | None = None,
) -> tuple[bool, int, int]:
    """Compare normalized x86-64 mnemonic sequence of original PE function vs compiled Win64 COFF candidate."""
    if pe_ctx is None:
        if db_path is None:
            cfg = get_active_config()
            if cfg is None:
                raise ValueError("db_path or pe_ctx required")
            db_path = cfg.db_path
        pe_ctx = PeContext(db_path)
    sz = pe_ctx.fn_sizes.get(orig_rva)
    if sz is None:
        return False, 0, 0
    orig_seq = _norm_asm_seq(pe_ctx.func_bytes(orig_rva), pe_ctx.image_base + orig_rva)
    cva, cbytes = coff.get_func_bytes(cand_sym)
    cand_seq = _norm_asm_seq(cbytes, cva)
    return orig_seq == cand_seq, len(orig_seq), len(cand_seq)


def pe_func_sha256(
    orig_rva: int,
    db_path: Path | None = None,
    *,
    pe_ctx: PeContext | None = None,
) -> str:
    """Compute exact SHA-256 of the original PE function's machine code bytes."""
    if pe_ctx is None:
        if db_path is None:
            cfg = get_active_config()
            if cfg is None:
                raise ValueError("db_path or pe_ctx required")
            db_path = cfg.db_path
        pe_ctx = PeContext(db_path)
    if orig_rva not in pe_ctx.fn_sizes:
        raise KeyError(f"Function RVA {hex(orig_rva)} not in DB")
    return hashlib.sha256(pe_ctx.func_bytes(orig_rva)).hexdigest()
