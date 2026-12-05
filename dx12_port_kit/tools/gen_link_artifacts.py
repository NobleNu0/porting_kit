#!/usr/bin/env python3
"""
gen_link_artifacts.py — Deterministic PE + Decomp Link Artifact Generator for x64port_native.exe

Reads (strictly read-only):
  - Target Win64 PE32+ executable (.rdata, .data, .pdata, .tls, .reloc, IMPORT/IAT, EXPORT)
  - Decomp SQLite index database (`?mode=ro`)
  - Optional `port_target.json` configuration (CRT init tables, WinMain RVA, CRT helper RVAs, RVA prefix)

Emits into <out_dir>:
  1. port_image_data.bin      — Compact binary payload (PE headers, data/pdata/tls segments,
                                DIR64 image reloc RVAs, and TLS DIR64 reloc offsets).
  2. port_image_section.s     — Win64 COFF assembly defining the zero-on-disk `.portimg`
                                uninitialized section at `<rva_prefix>00000000`, plus `.set`
                                aliases for every referenced data/vtable/string/IAT RVA and PE export.
  3. port_trampolines.s       — Win64 COFF assembly table (`g_port_trampolines`, 16 B/entry) mapping
                                indexed function RVAs -> reconstructed Win64 symbols or OOS stubs,
                                plus exact inline-byte patches for tiny (<5 B gap) functions.
  4. port_func_aliases.rsp    — `lld-link` `/alternatename` response file aliasing every direct-call
                                `<rva_prefix><HEX>` -> target symbol, `x64port_target_winmain`,
                                and configured `x64port_crt_*` runtime helpers.
  5. port_oos_stubs.s         — Lightweight Win64 COFF fail-soft stubs for out-of-scope functions.
  6. crt_init_tables.inc      — Target `.CRT$XI*`/`.CRT$XC*` ranges, text bounds, XMem hooks RVA,
                                and PE section protection descriptors (`kPortSectionProtections[]`).
  7. iat_table.inc            — Complete C++20 table of all IAT slots classifying standard Win32,
                                hooked Win32, and Xbox/middleware HAL DLLs.
  8. tls_template.inc         — Exact `.tls` size, `_tls_index` RVA, callbacks, and TLS DIR64 relocs.
  9. link_audit_report.json   — Deterministic integrity report.

Zero external Python dependencies (stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

IMAGE_MAGIC = b"X64PORT1"

XBOX_HAL_DLLS = {
    "d3d12_xs.dll",
    "xg_xs.dll",
    "xmem.dll",
    "xcrdapi.dll",
    "xboxbvhbuilder.dll",
    "amd_fidelityfx_loader_xbox.dll",
    "bink2scarlett.dll",
    "gameinput.dll",
    "acphal.dll",
    "chad.dll",
    "xapu.dll",
    "libhttpclient.gdk.dll",
}

WIN32_HOOKED_IMPORTS = {
    "CreateThread",
    "LoadLibraryExA",
    "LoadLibraryExW",
    "LoadLibraryW",
    "GetModuleHandleA",
    "GetModuleHandleW",
    "GetProcAddress",
    "GlobalMemoryStatusEx",
    "RegisterAppStateChangeNotification",
    "UnregisterAppStateChangeNotification",
    "RegisterAppConstrainedChangeNotification",
    "UnregisterAppConstrainedChangeNotification",
}

VERIFIED_STATUSES = {
    "diff_win64",
    "diff_win64_linked",
    "smt_bin_equiv",
    "spec_smt_only",
}

CRT_HELPER_SYMBOL_MAP = {
    "chkstk": "x64port_crt_chkstk",
    "init_thread_header": "x64port_crt_init_thread_header",
    "init_thread_footer": "x64port_crt_init_thread_footer",
    "dyn_tls_on_demand_init": "x64port_crt_dyn_tls_on_demand_init",
    "atexit": "x64port_crt_atexit",
    "security_check_cookie": "x64port_crt_security_check_cookie",
    "xgame_runtime_init": "x64port_crt_xgame_runtime_init",
    "xgame_runtime_uninit": "x64port_crt_xgame_runtime_uninit",
}


def _parse_int_opt(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    return int(str(val), 0)


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row is not None


class PEImage:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.raw = path.read_bytes()
        self.sha256 = hashlib.sha256(self.raw).hexdigest()

        if self.raw[:2] != b"MZ":
            raise ValueError(f"{path} is not a valid PE file (missing MZ header)")
        pe_off = struct.unpack_from("<I", self.raw, 0x3C)[0]
        if self.raw[pe_off : pe_off + 4] != b"PE\x00\x00":
            raise ValueError(f"{path} missing PE signature at 0x{pe_off:x}")

        self.machine, nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", self.raw, pe_off + 4)
        opt_off = pe_off + 24
        magic = struct.unpack_from("<H", self.raw, opt_off)[0]
        if magic != 0x20B:
            raise ValueError(f"Expected PE32+ (0x20b), got 0x{magic:x}")

        self.entry_rva = struct.unpack_from("<I", self.raw, opt_off + 16)[0]
        self.image_base = struct.unpack_from("<Q", self.raw, opt_off + 24)[0]
        self.size_of_image = struct.unpack_from("<I", self.raw, opt_off + 56)[0]
        self.size_of_headers = struct.unpack_from("<I", self.raw, opt_off + 60)[0]
        num_dirs = struct.unpack_from("<I", self.raw, opt_off + 108)[0]
        self.dirs: List[Tuple[int, int]] = [
            struct.unpack_from("<II", self.raw, opt_off + 112 + i * 8) for i in range(min(num_dirs, 16))
        ]
        while len(self.dirs) < 16:
            self.dirs.append((0, 0))

        sec_off = opt_off + opt_sz
        self.sections: List[Dict[str, int | str]] = []
        for i in range(nsec):
            s = self.raw[sec_off + i * 40 : sec_off + (i + 1) * 40]
            name = s[:8].rstrip(b"\x00").decode("latin1")
            vsz, va, rsz, rptr = struct.unpack_from("<IIII", s, 8)
            chars = struct.unpack_from("<I", s, 36)[0]
            self.sections.append(
                {
                    "name": name,
                    "va": va,
                    "vsz": vsz,
                    "raw": rptr,
                    "rsz": rsz,
                    "chars": chars,
                }
            )

    def find_section_opt(self, name: str) -> Optional[Dict[str, int | str]]:
        for s in self.sections:
            if s["name"] == name:
                return s
        return None

    def find_section(self, name: str) -> Dict[str, int | str]:
        sec = self.find_section_opt(name)
        if sec is None:
            raise KeyError(f"Section {name} not found in PE")
        return sec

    def rva_to_off(self, rva: int) -> Optional[int]:
        if rva < self.size_of_headers:
            return rva
        for s in self.sections:
            va = int(s["va"])
            vsz = int(s["vsz"])
            rsz = int(s["rsz"])
            if va <= rva < va + max(vsz, rsz):
                delta = rva - va
                if delta < rsz:
                    return int(s["raw"]) + delta
                return None
        return None

    def read_cstr(self, rva: int) -> str:
        off = self.rva_to_off(rva)
        if off is None:
            raise ValueError(f"Unmapped C string RVA 0x{rva:x}")
        end = self.raw.index(b"\x00", off)
        return self.raw[off:end].decode("latin1")

    def read_bytes(self, rva: int, length: int) -> bytes:
        off = self.rva_to_off(rva)
        if off is None:
            return b""
        return self.raw[off : off + length]

    def parse_exports(self) -> List[Tuple[str, int, int]]:
        exp_rva, exp_sz = self.dirs[0]
        if exp_rva == 0 or exp_sz == 0:
            return []
        eo = self.rva_to_off(exp_rva)
        if eo is None:
            return []
        _, _, _, _, _, base, _, n_names, addr_funcs, addr_names, addr_ords = struct.unpack_from(
            "<IIHHIIIIIII", self.raw, eo
        )
        out = []
        funcs_off = self.rva_to_off(addr_funcs)
        names_off = self.rva_to_off(addr_names)
        ords_off = self.rva_to_off(addr_ords)
        if funcs_off is None or names_off is None or ords_off is None:
            return []
        for i in range(n_names):
            nrva = struct.unpack_from("<I", self.raw, names_off + i * 4)[0]
            ord_idx = struct.unpack_from("<H", self.raw, ords_off + i * 2)[0]
            frva = struct.unpack_from("<I", self.raw, funcs_off + ord_idx * 4)[0]
            out.append((self.read_cstr(nrva), ord_idx + base, frva))
        return out

    def parse_tls(self) -> Dict[str, object]:
        tls_rva, tls_sz = self.dirs[9]
        if tls_rva == 0 or tls_sz == 0:
            return {
                "present": False,
                "start_rva": 0,
                "end_rva": 0,
                "size": 0,
                "zero_fill": 0,
                "index_rva": 0,
                "callbacks_rva": 0,
                "callbacks": [],
                "chars": 0,
            }
        to = self.rva_to_off(tls_rva)
        assert to is not None
        raw_start, raw_end, addr_idx, addr_cbs, zero_fill, chars = struct.unpack_from("<QQQQII", self.raw, to)
        start_rva = (raw_start - self.image_base) if raw_start >= self.image_base else 0
        end_rva = (raw_end - self.image_base) if raw_end >= self.image_base else 0
        index_rva = (addr_idx - self.image_base) if addr_idx >= self.image_base else 0
        cbs_rva = (addr_cbs - self.image_base) if addr_cbs >= self.image_base else 0
        callbacks = []
        cb_off = self.rva_to_off(cbs_rva) if cbs_rva else None
        if cb_off is not None:
            while True:
                val = struct.unpack_from("<Q", self.raw, cb_off)[0]
                if val == 0:
                    break
                callbacks.append(val - self.image_base)
                cb_off += 8
        return {
            "present": True,
            "start_rva": start_rva,
            "end_rva": end_rva,
            "size": max(0, end_rva - start_rva),
            "zero_fill": zero_fill,
            "index_rva": index_rva,
            "callbacks_rva": cbs_rva,
            "callbacks": callbacks,
            "chars": chars,
        }

    def parse_imports(self) -> List[Dict[str, object]]:
        imp_rva, imp_sz = self.dirs[1]
        if imp_rva == 0 or imp_sz == 0:
            return []
        ioff = self.rva_to_off(imp_rva)
        if ioff is None:
            return []
        entries: List[Dict[str, object]] = []
        while True:
            oft, _, _, name_rva, ft = struct.unpack_from("<IIIII", self.raw, ioff)
            if oft == 0 and name_rva == 0 and ft == 0:
                break
            dll = self.read_cstr(name_rva)
            thunk_rva = oft if oft else ft
            cur_iat = ft
            cur_t = thunk_rva
            while True:
                t_off = self.rva_to_off(cur_t)
                if t_off is None:
                    break
                val = struct.unpack_from("<Q", self.raw, t_off)[0]
                if val == 0:
                    break
                if val & (1 << 63):
                    ordinal = int(val & 0xFFFF)
                    fname = ""
                else:
                    ordinal = 0
                    fname = self.read_cstr((val & 0x7FFFFFFF) + 2)
                entries.append(
                    {
                        "iat_rva": cur_iat,
                        "dll": dll,
                        "name": fname,
                        "ordinal": ordinal,
                        "is_xbox_hal": dll.lower() in XBOX_HAL_DLLS,
                        "is_win32_hook": (dll.lower() not in XBOX_HAL_DLLS) and (fname in WIN32_HOOKED_IMPORTS),
                    }
                )
                cur_t += 8
                cur_iat += 8
            ioff += 20
        return entries

    def parse_dir64_relocs(self) -> Tuple[List[int], Dict[str, int]]:
        rel_rva, rel_sz = self.dirs[5]
        stats = {"padding": 0, "dir64": 0, "other": 0}
        if rel_rva == 0 or rel_sz == 0:
            return [], stats
        rel_off = self.rva_to_off(rel_rva)
        if rel_off is None:
            return [], stats
        pos = 0
        dir64_rvas: List[int] = []
        while pos + 8 <= rel_sz:
            page_rva, block_sz = struct.unpack_from("<II", self.raw, rel_off + pos)
            if block_sz == 0:
                break
            n_ent = (block_sz - 8) // 2
            for i in range(n_ent):
                ent = struct.unpack_from("<H", self.raw, rel_off + pos + 8 + i * 2)[0]
                rtype = ent >> 12
                roff = ent & 0xFFF
                if rtype == 10:
                    dir64_rvas.append(page_rva + roff)
                    stats["dir64"] += 1
                elif rtype == 0:
                    stats["padding"] += 1
                else:
                    stats["other"] += 1
            pos += block_sz
        return dir64_rvas, stats


def scan_extra_data_symbols(decomp_dir: Optional[Path], rva_prefix: str, text_end_rva: int, image_size: int) -> Set[int]:
    """Scan decomp headers for explicit <rva_prefix><HEX> data declarations."""
    extra: Set[int] = set()
    if decomp_dir is None:
        return extra
    inc_dir = decomp_dir / "include"
    if not inc_dir.is_dir():
        return extra
    pat = re.compile(rf"{re.escape(rva_prefix)}([0-9a-fA-F]{{6,8}})\b")
    for p in inc_dir.rglob("*.hpp"):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in pat.finditer(txt):
            v = int(m.group(1), 16)
            if text_end_rva <= v < image_size:
                extra.add(v)
    return extra


def write_port_image_data_bin(
    out_path: Path,
    pe: PEImage,
    tls_info: Dict[str, object],
    image_relocs: List[int],
    tls_reloc_offsets: List[int],
) -> Dict[str, int]:
    """Emit compact binary image payload `port_image_data.bin` (magic X64PORT1)."""
    segments_spec: List[Tuple[int, bytes, int]] = [
        (0, pe.raw[: pe.size_of_headers], 1),
    ]
    for sec in pe.sections:
        name = str(sec["name"])
        if name in (".text", ".reloc"):
            continue
        va = int(sec["va"])
        vsz = int(sec["vsz"])
        raw_off = int(sec["raw"])
        rsz = int(sec["rsz"])
        chars = int(sec["chars"])
        if rsz == 0 or raw_off == 0:
            continue
        if name == ".tls" and int(tls_info["size"]) > 0:
            data_len = min(int(tls_info["size"]), rsz)
        else:
            data_len = min(vsz, rsz) if vsz > 0 else rsz
        flags = 2 if (chars & 0x80000000) else 1
        segments_spec.append((va, pe.raw[raw_off : raw_off + data_len], flags))

    header_size = 128
    seg_table_size = len(segments_spec) * 16
    reloc_bytes_len = (len(image_relocs) + len(tls_reloc_offsets)) * 4
    data_cursor = (header_size + seg_table_size + reloc_bytes_len + 15) & ~15

    seg_descs = bytearray()
    seg_blobs = bytearray()
    for dst_rva, blob, flags in segments_spec:
        file_off = data_cursor + len(seg_blobs)
        seg_descs += struct.pack("<IIII", dst_rva, len(blob), file_off, flags)
        seg_blobs += blob
        pad = (-len(seg_blobs)) & 15
        if pad:
            seg_blobs += b"\x00" * pad

    hdr = struct.pack(
        "<8sIIQIIIIIIII32s40s",
        IMAGE_MAGIC,
        1,
        pe.size_of_image,
        pe.image_base,
        pe.entry_rva,
        len(segments_spec),
        len(image_relocs),
        len(tls_reloc_offsets),
        int(tls_info["start_rva"]),
        int(tls_info["size"]),
        int(tls_info["index_rva"]),
        0,
        bytes.fromhex(pe.sha256),
        b"\x00" * 40,
    )
    assert len(hdr) == header_size

    reloc_buf = bytearray()
    if image_relocs:
        reloc_buf += struct.pack(f"<{len(image_relocs)}I", *image_relocs)
    if tls_reloc_offsets:
        reloc_buf += struct.pack(f"<{len(tls_reloc_offsets)}I", *tls_reloc_offsets)

    pre_pad = data_cursor - (header_size + seg_table_size + len(reloc_buf))
    assert pre_pad >= 0

    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(seg_descs)
        f.write(reloc_buf)
        if pre_pad:
            f.write(b"\x00" * pre_pad)
        f.write(seg_blobs)

    return {
        "file_bytes": out_path.stat().st_size,
        "segments": len(segments_spec),
        "image_relocs": len(image_relocs),
        "tls_relocs": len(tls_reloc_offsets),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Win64 link artifacts from target PE + SQLite index")
    ap.add_argument("--pe", type=Path, required=True, help="Path to target Win64 PE32+ executable")
    ap.add_argument("--db", type=Path, required=True, help="Path to x64match SQLite database")
    ap.add_argument("--decomp", type=Path, default=None, help="Optional decomp root containing include/ headers")
    ap.add_argument("--config", type=Path, default=None, help="Optional port_target.json configuration")
    ap.add_argument("--out", type=Path, default=Path("generated"), help="Output directory")
    ap.add_argument("--rva-prefix", type=str, default=None, help="Override RVA symbol prefix (default: __x64m_rva_)")
    ap.add_argument(
        "--mode",
        choices=["full", "verified_only"],
        default="full",
        help="'full' links all in-scope funcs to <sym_prefix><HEX>; 'verified_only' routes unverified funcs to trap stubs",
    )
    args = ap.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    rva_prefix = args.rva_prefix or str(cfg.get("rva_prefix") or "__x64m_rva_")
    sym_prefix = str(cfg.get("symbol_prefix") or "w64_sub_")
    expected_sha = cfg.get("expected_pe_sha256")
    crt_init_cfg = cfg.get("crt_init_tables") or {}
    crt_helpers_cfg = cfg.get("crt_runtime_rvas") or {}

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)

    pe = PEImage(args.pe)
    if expected_sha and pe.sha256.lower() != str(expected_sha).lower():
        raise ValueError(f"PE SHA-256 mismatch: got {pe.sha256}, expected {expected_sha}")

    text_sec = pe.find_section(".text")
    text_start_rva = int(text_sec["va"])
    text_vsz = int(text_sec["vsz"]) or int(text_sec["rsz"])
    text_end_rva = text_start_rva + text_vsz

    tls_info = pe.parse_tls()
    exports = pe.parse_exports()
    imports = pe.parse_imports()
    all_dir64, reloc_stats = pe.parse_dir64_relocs()

    tls_start = int(tls_info["start_rva"])
    tls_end = int(tls_info["end_rva"])
    image_relocs: List[int] = []
    tls_reloc_offsets: List[int] = []
    for rva in all_dir64:
        if int(tls_info["size"]) > 0 and tls_start <= rva < tls_end:
            tls_reloc_offsets.append(rva - tls_start)
        else:
            image_relocs.append(rva)

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    funcs: List[Tuple[int, int, str, str, str]] = list(
        con.execute("SELECT rva, size, zone, status, COALESCE(semantic_tag, '') FROM functions ORDER BY rva")
    )
    fn_rva_set = {int(r[0]) for r in funcs}

    data_rvas: Set[int] = set()
    if _table_exists(con, "global_refs"):
        for (grva,) in con.execute("SELECT DISTINCT global_rva FROM global_refs"):
            if text_end_rva <= grva < pe.size_of_image:
                data_rvas.add(int(grva))
    if _table_exists(con, "vtables"):
        for (vrva,) in con.execute("SELECT rva FROM vtables"):
            if text_end_rva <= vrva < pe.size_of_image:
                data_rvas.add(int(vrva))
    if _table_exists(con, "string_refs"):
        for (srva,) in con.execute("SELECT DISTINCT str_rva FROM string_refs"):
            if text_end_rva <= srva < pe.size_of_image:
                data_rvas.add(int(srva))
    for imp in imports:
        data_rvas.add(int(imp["iat_rva"]))
    for _, _, erva in exports:
        if text_end_rva <= erva < pe.size_of_image:
            data_rvas.add(int(erva))
    if int(tls_info["index_rva"]) > 0:
        data_rvas.add(int(tls_info["index_rva"]))
    data_rvas.update(scan_extra_data_symbols(args.decomp, rva_prefix, text_end_rva, pe.size_of_image))

    computed_goto_rvas = (
        {int(r[0]) for r in con.execute("SELECT label_rva FROM computed_goto_labels")}
        if _table_exists(con, "computed_goto_labels")
        else set()
    )
    pal_vtable_stub_rvas = (
        {int(r[0]) for r in con.execute("SELECT DISTINCT func_rva FROM pal_vtable_stubs")}
        if _table_exists(con, "pal_vtable_stubs")
        else set()
    )
    con.close()

    # Validate DIR64 relocations
    dir64_text_fn = 0
    dir64_text_cg = 0
    dir64_text_other = 0
    dir64_data = 0
    for rva in all_dir64:
        off = pe.rva_to_off(rva)
        if off is None:
            continue
        val = struct.unpack_from("<Q", pe.raw, off)[0]
        trva = val - pe.image_base
        assert 0 <= trva < pe.size_of_image, f"DIR64 at 0x{rva:x} points outside image: 0x{val:x}"
        if trva < text_end_rva:
            if trva in fn_rva_set:
                dir64_text_fn += 1
            elif trva in computed_goto_rvas:
                dir64_text_cg += 1
            else:
                dir64_text_other += 1
        else:
            dir64_data += 1

    # 1. Write port_image_data.bin
    bin_stats = write_port_image_data_bin(
        args.out / "port_image_data.bin", pe, tls_info, image_relocs, tls_reloc_offsets
    )

    # 2. Write port_image_section.s
    img_asm = args.out / "port_image_section.s"
    sorted_data_rvas = sorted(data_rvas)
    base_sym = f"{rva_prefix}00000000"
    xmem_hooks_rva = _parse_int_opt(cfg.get("xmem_allocation_hooks_rva")) or 0
    for ename, _, erva in exports:
        if ename == "__XMemAllocationHooks__" and xmem_hooks_rva == 0:
            xmem_hooks_rva = int(erva)

    with img_asm.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Auto-generated by gen_link_artifacts.py — DO NOT EDIT\n")
        f.write('.section .portimg,"bw"\n')
        f.write(".balign 4096\n")
        f.write(f".globl {base_sym}\n")
        f.write(f"{base_sym}:\n")
        f.write(f".space 0x{pe.size_of_image:x}\n\n")

        for ename, _, erva in exports:
            f.write(f".globl {ename}\n")
            f.write(f".set {ename}, {base_sym} + 0x{erva:08x}\n")
        f.write("\n")

        for rva in sorted_data_rvas:
            f.write(f".globl {rva_prefix}{rva:08x}\n")
            f.write(f".set {rva_prefix}{rva:08x}, {base_sym} + 0x{rva:08x}\n")

    # Map configured CRT helper RVAs -> strong C++/asm runtime symbols
    strong_crt_map: Dict[int, str] = {}
    for key, sym in CRT_HELPER_SYMBOL_MAP.items():
        rv = _parse_int_opt(crt_helpers_cfg.get(key))
        if rv is not None and rv > 0:
            strong_crt_map[rv] = sym

    winmain_rva = _parse_int_opt(cfg.get("winmain_rva"))
    if winmain_rva is None:
        winmain_rva = pe.entry_rva

    # 3. Emit port_trampolines.s + port_func_aliases.rsp + port_oos_stubs.s
    in_scope_cnt = 0
    oos_counts = {"crt": 0, "online": 0, "crypto": 0, "pal": 0}
    unverified_trap_cnt = 0
    tiny_inline_patches: List[Tuple[int, bytes, str]] = []
    oos_stub_defs: List[Tuple[int, str]] = []

    tramp_asm = args.out / "port_trampolines.s"
    alias_rsp = args.out / "port_func_aliases.rsp"
    oos_asm = args.out / "port_oos_stubs.s"

    with (
        tramp_asm.open("w", encoding="utf-8", newline="\n") as ft,
        alias_rsp.open("w", encoding="utf-8", newline="\n") as fa,
    ):
        ft.write("# Auto-generated by gen_link_artifacts.py — DO NOT EDIT\n")
        ft.write('.section .rdata,"dr"\n')
        ft.write(".balign 8\n")
        ft.write(".globl g_port_trampolines\n")
        ft.write("g_port_trampolines:\n")

        fa.write(f"/alternatename:x64port_target_winmain={sym_prefix}{winmain_rva:08x}\n")

        n_funcs = len(funcs)
        for idx, (rva, _size, zone, status, stag) in enumerate(funcs):
            next_rva = int(funcs[idx + 1][0]) if idx + 1 < n_funcs else text_end_rva
            gap = max(0, min(next_rva - int(rva), 0xFFFF))

            if int(rva) in strong_crt_map:
                target_sym = strong_crt_map[int(rva)]
                if status == "out_of_scope":
                    oos_counts["crt"] += 1
            elif status == "out_of_scope":
                if zone == "msvc_static":
                    kind_lbl = "crt"
                elif "Online" in stag:
                    kind_lbl = "online"
                elif "Crypto" in stag:
                    kind_lbl = "crypto"
                else:
                    kind_lbl = "pal"
                target_sym = f"x64port_oos_{kind_lbl}_{int(rva):08x}"
                oos_stub_defs.append((int(rva), kind_lbl))
                oos_counts[kind_lbl] += 1
            else:
                in_scope_cnt += 1
                if args.mode == "verified_only" and status not in VERIFIED_STATUSES:
                    target_sym = "x64port_unimplemented_trap"
                    unverified_trap_cnt += 1
                else:
                    target_sym = f"{sym_prefix}{int(rva):08x}"

            fa.write(f"/alternatename:{rva_prefix}{int(rva):08x}={target_sym}\n")

            if gap < 5:
                raw_bytes = pe.read_bytes(int(rva), gap)
                tiny_inline_patches.append((int(rva), raw_bytes, status))
                kind = 1
            else:
                kind = 0

            ft.write(f".long 0x{int(rva):08x}, 0x{(kind << 16) | gap:08x}\n")
            ft.write(f".quad {target_sym}\n")

        ft.write("\n.globl g_port_trampoline_count\n")
        ft.write(".balign 4\n")
        ft.write("g_port_trampoline_count:\n")
        ft.write(f".long {n_funcs}\n\n")

        ft.write(".globl g_port_tiny_patches\n")
        ft.write(".balign 8\n")
        ft.write("g_port_tiny_patches:\n")
        for rva, raw_bytes, _ in tiny_inline_patches:
            padded = list(raw_bytes) + [0xCC] * (4 - len(raw_bytes))
            ft.write(
                f".long 0x{rva:08x}\n"
                f".byte {len(raw_bytes)}, 0x{padded[0]:02x}, 0x{padded[1]:02x}, 0x{padded[2]:02x}, 0x{padded[3]:02x}, 0, 0, 0\n"
            )
        ft.write("\n.globl g_port_tiny_patch_count\n")
        ft.write(".balign 4\n")
        ft.write("g_port_tiny_patch_count:\n")
        ft.write(f".long {len(tiny_inline_patches)}\n")

    # 4. Write port_oos_stubs.s
    with oos_asm.open("w", encoding="utf-8", newline="\n") as fo:
        fo.write("# Auto-generated by gen_link_artifacts.py — DO NOT EDIT\n")
        fo.write('.section .text,"xr"\n')
        for rva, kind_lbl in oos_stub_defs:
            sym = f"x64port_oos_{kind_lbl}_{rva:08x}"
            fo.write(f".globl {sym}\n")
            fo.write(f"{sym}:\n")
            fo.write("    xorl %eax, %eax\n")
            fo.write("    retq\n")

    # 5. Write crt_init_tables.inc
    sec_prots: List[Tuple[int, int, int]] = [(0, pe.size_of_headers, 1)]
    for sec in pe.sections:
        sva = int(sec["va"])
        ssz = int(sec["vsz"]) or int(sec["rsz"])
        chars = int(sec["chars"])
        if ssz == 0:
            continue
        if chars & 0x20000000:
            pm = 3  # RX
        elif chars & 0x80000000:
            pm = 2  # RW
        else:
            pm = 1  # RO
        sec_prots.append((sva, ssz, pm))

    xia = _parse_int_opt(crt_init_cfg.get("xia_rva")) or 0
    xiz = _parse_int_opt(crt_init_cfg.get("xiz_rva")) or 0
    xca = _parse_int_opt(crt_init_cfg.get("xca_rva")) or 0
    xcz = _parse_int_opt(crt_init_cfg.get("xcz_rva")) or 0
    ep_rva = _parse_int_opt(crt_init_cfg.get("init_thread_epoch_rva")) or 0
    tls_off = int(crt_init_cfg.get("init_thread_tls_offset", 4))
    sec_cookie = _parse_int_opt(crt_init_cfg.get("security_cookie_rva")) or 0

    crt_inc = args.out / "crt_init_tables.inc"
    with crt_inc.open("w", encoding="utf-8", newline="\n") as fc:
        fc.write("// Auto-generated by gen_link_artifacts.py — DO NOT EDIT\n")
        fc.write(f"static constexpr uint32_t kPortTextStartRva         = 0x{text_start_rva:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortTextSize             = 0x{text_vsz:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortXMemHooksRva         = 0x{xmem_hooks_rva:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortCrtXiaRva            = 0x{xia:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortCrtXizRva            = 0x{xiz:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortCrtXcaRva            = 0x{xca:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortCrtXczRva            = 0x{xcz:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortWinMainRva           = 0x{winmain_rva:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortInitThreadEpochRva   = 0x{ep_rva:08x}u;\n")
        fc.write(f"static constexpr uint32_t kPortInitThreadTlsOffset  = {tls_off}u;\n")
        fc.write(f"static constexpr uint32_t kPortSecurityCookieRva    = 0x{sec_cookie:08x}u;\n")
        fc.write("static constexpr PortSectionProtectionDesc kPortSectionProtections[] = {\n")
        for rva_s, sz_s, pm in sec_prots:
            fc.write(f"    {{ 0x{rva_s:08x}u, 0x{sz_s:08x}u, {pm}u }},\n")
        fc.write("};\n")
        fc.write(f"static constexpr uint32_t kPortSectionProtectionCount = {len(sec_prots)}u;\n")

    # 6. Write iat_table.inc
    iat_inc = args.out / "iat_table.inc"
    with iat_inc.open("w", encoding="utf-8", newline="\n") as fi:
        fi.write("// Auto-generated by gen_link_artifacts.py — DO NOT EDIT\n")
        fi.write("static constexpr PortIatEntry kPortIatEntries[] = {\n")
        for imp in imports:
            flags = 1 if imp["is_xbox_hal"] else (2 if imp["is_win32_hook"] else 0)
            dll_esc = str(imp["dll"]).replace("\\", "\\\\").replace('"', '\\"')
            name_esc = str(imp["name"]).replace("\\", "\\\\").replace('"', '\\"')
            fi.write(
                f'    {{ 0x{int(imp["iat_rva"]):08x}u, "{dll_esc}", "{name_esc}", {int(imp["ordinal"])}u, {flags}u }},\n'
            )
        if not imports:
            fi.write('    { 0u, "", "", 0u, 0u },\n')
        fi.write("};\n")
        fi.write(f"static constexpr uint32_t kPortIatEntryCount = {len(imports)}u;\n")

    # 7. Write tls_template.inc
    tls_inc = args.out / "tls_template.inc"
    with tls_inc.open("w", encoding="utf-8", newline="\n") as ftls:
        ftls.write("// Auto-generated by gen_link_artifacts.py — DO NOT EDIT\n")
        ftls.write(f"static constexpr uint32_t kPortTlsStartRva = 0x{tls_start:08x}u;\n")
        ftls.write(f"static constexpr uint32_t kPortTlsSize = {int(tls_info['size'])}u;\n")
        ftls.write(f"static constexpr uint32_t kPortTlsIndexRva = 0x{int(tls_info['index_rva']):08x}u;\n")
        cbs = tls_info["callbacks"]
        assert isinstance(cbs, list)
        cb_body = ", ".join(f"0x{int(c):08x}u" for c in cbs) if cbs else "0u"
        rel_body = ", ".join(f"0x{o:08x}u" for o in tls_reloc_offsets) if tls_reloc_offsets else "0u"
        ftls.write(f"static constexpr uint32_t kPortTlsCallbackRvas[] = {{ {cb_body} }};\n")
        ftls.write(f"static constexpr uint32_t kPortTlsCallbackCount = {len(cbs)}u;\n")
        ftls.write(f"static constexpr uint32_t kPortTlsRelocOffsets[] = {{ {rel_body} }};\n")
        ftls.write(f"static constexpr uint32_t kPortTlsRelocCount = {len(tls_reloc_offsets)}u;\n")

    # 8. Write link_audit_report.json
    report = {
        "pe_path": str(args.pe),
        "pe_sha256": pe.sha256,
        "sha256_matches_expected": (pe.sha256.lower() == str(expected_sha).lower()) if expected_sha else True,
        "image_base": f"0x{pe.image_base:x}",
        "size_of_image": f"0x{pe.size_of_image:x}",
        "entry_rva": f"0x{pe.entry_rva:x}",
        "mode": args.mode,
        "functions": {
            "total": len(funcs),
            "in_scope": in_scope_cnt,
            "unverified_trapped": unverified_trap_cnt,
            "out_of_scope_total": len(oos_stub_defs),
            "out_of_scope_crt": oos_counts["crt"],
            "out_of_scope_online": oos_counts["online"],
            "out_of_scope_crypto": oos_counts["crypto"],
            "out_of_scope_pal": oos_counts["pal"],
            "pal_vtable_stub_funcs": len(pal_vtable_stub_rvas),
            "tiny_gap_lt_5_total": len(tiny_inline_patches),
        },
        "relocations": {
            "stats": reloc_stats,
            "image_dir64": len(image_relocs),
            "tls_dir64": len(tls_reloc_offsets),
            "targets_text_exact_fn": dir64_text_fn,
            "targets_text_computed_goto": dir64_text_cg,
            "targets_text_other": dir64_text_other,
            "targets_data_sections": dir64_data,
        },
        "imports": {
            "total_slots": len(imports),
            "xbox_hal_slots": sum(1 for i in imports if i["is_xbox_hal"]),
            "win32_hooked_slots": sum(1 for i in imports if i["is_win32_hook"]),
            "win32_direct_slots": sum(1 for i in imports if not i["is_xbox_hal"] and not i["is_win32_hook"]),
        },
        "exports": [{"name": n, "ordinal": o, "rva": f"0x{r:x}"} for n, o, r in exports],
        "tls": {
            "start_rva": f"0x{tls_start:x}",
            "size": int(tls_info["size"]),
            "index_rva": f"0x{int(tls_info['index_rva']):x}",
            "callbacks": [f"0x{int(c):x}" for c in cbs],
            "reloc_offsets": [f"0x{o:x}" for o in tls_reloc_offsets],
        },
        "data_symbol_aliases": len(sorted_data_rvas),
        "port_image_data_bin": bin_stats,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    report_path = args.out / "link_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
