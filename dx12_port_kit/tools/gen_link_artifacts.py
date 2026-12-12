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

With --dispatch <build>/dispatch.json (liftcore's dispatch manifest, written by a corpus build), the build's
choice of body decides each function's target symbol: a listed function links to its symbol, a listed trap or
an unlisted in-scope function to the unimplemented trap. Out-of-scope stubs and verbatim bytes are unchanged.

Zero external Python dependencies (stdlib only; --dispatch reads the manifest with the repository's liftcore).
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import hashlib
import json
import os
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
    "guard_dispatch_icall_nop": "x64port_crt_guard_dispatch_icall_nop",
}

# Win32 / Xbox / CRT / STL IAT imports taking >= 5 arguments (stack args beyond RCX/RDX/R8/R9).
IAT_MIN_STACK_ARITY: Dict[str, int] = {
    "XMemVirtualAlloc": 5,
    "ApuAlloc": 5,
    "CreateThread": 6,
    "CreateFileW": 7,
    "ReadFile": 5,
    "WriteFile": 5,
    "FormatMessageA": 7,
    "CreateSemaphoreExW": 6,
    "MultiByteToWideChar": 6,
    "WideCharToMultiByte": 8,
    "CoCreateInstance": 5,
    "GetDateFormatEx": 7,
    "GetTimeFormatEx": 6,
    "RtlVirtualUnwind": 8,
    "RegQueryValueExW": 6,
    "CreateWindowExA": 12,
    "PeekMessageA": 5,
    "WinHttpOpen": 5,
    "WinHttpOpenRequest": 7,
    "WinHttpQueryHeaders": 6,
    "WinHttpSendRequest": 7,
    "WinHttpSetTimeouts": 5,
    "__stdio_common_vfprintf": 5,
    "__stdio_common_vfwprintf": 5,
    "__stdio_common_vsprintf": 6,
    "__stdio_common_vsprintf_s": 6,
    "__stdio_common_vsnwprintf_s": 7,
    "__stdio_common_vswprintf": 6,
    "__stdio_common_vswprintf_s": 6,
    "__stdio_common_vsscanf": 6,
    "__stdio_common_vswscanf": 6,
    "bsearch": 5,
    "__RTDynamicCast": 5,
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z": 5,
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z": 5,
    "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z": 8,
    "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z": 8,
    "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z": 5,
}

# Float/double XMM-ABI IAT imports that require XMM0..XMM3 / __vectorcall in callers.
IAT_FLOAT_ABI_NAMES: Set[str] = {
    "acos", "acosf", "asin", "asinf", "atan", "atan2", "atan2f", "atanf",
    "cbrtf", "ceilf", "cos", "cosf", "erff", "exp", "exp2", "exp2f", "expf",
    "fmod", "fmodf", "log", "log10f", "log2", "log2f", "logf", "lroundf",
    "modf", "modff", "nextafterf", "nexttowardf", "pow", "powf", "remainderf",
    "sin", "sinf", "sinhf", "tan", "tanf", "_fdsign", "atof", "strtod", "strtof",
    "_difftime64", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z",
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


def _has_column(con: sqlite3.Connection, table: str, col: str) -> bool:
    return any(r[1] == col for r in con.execute(f"PRAGMA table_info({table})"))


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


def scan_decomp_rva_refs(
    decomp_dir: Optional[Path],
    rva_prefix: str,
    text_end_rva: int,
    image_size: int,
    fn_rva_set: Set[int],
) -> Tuple[Set[int], Set[int], Set[str]]:
    """
    Scan decomp/include and decomp/src/win64 for every EXTERN_* macro and raw
    `<rva_prefix><HEX>` reference so zero symbols go unresolved at lld-link time.
    Returns (extra_data_rvas, unindexed_text_rvas, non_canonical_tokens).
    """
    extra_data: Set[int] = set()
    unindexed_text: Set[int] = set()
    non_canonical_tokens: Set[str] = set()
    if decomp_dir is None:
        return extra_data, unindexed_text, non_canonical_tokens

    ext_re = re.compile(
        rb"[A-Z0-9_]+_EXTERN_(?:GLOBAL|FUNC|FUNC_VCALL|IAT)\s*\([^,\n]+,[^,\n]+,\s*([0-9a-fA-F]+)"
    )
    prefix_b = rva_prefix.encode("ascii")
    raw_re = re.compile(re.escape(prefix_b) + rb"([0-9a-fA-F]+)\b")

    roots = [decomp_dir / "include", decomp_dir / "src" / "win64"]
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if not fn.endswith((".cpp", ".hpp", ".h", ".inc")):
                    continue
                p = Path(dirpath) / fn
                try:
                    data = p.read_bytes()
                except OSError:
                    continue
                tokens: List[str] = []
                if b"_EXTERN_" in data:
                    tokens.extend(m.group(1).decode("ascii") for m in ext_re.finditer(data))
                if prefix_b in data:
                    tokens.extend(m.group(1).decode("ascii") for m in raw_re.finditer(data))
                for tok in tokens:
                    val = int(tok, 16)
                    if val == 0 or val >= image_size:
                        continue
                    if len(tok) != 8 or tok != tok.lower():
                        non_canonical_tokens.add(tok)
                    if val < text_end_rva:
                        if val not in fn_rva_set:
                            unindexed_text.add(val)
                    else:
                        extra_data.add(val)
    return extra_data, unindexed_text, non_canonical_tokens


def scan_decomp_abi_mismatches(
    decomp_dir: Optional[Path],
    pe: PEImage,
    imports: List[Dict[str, object]],
    ff25_iat_names: Dict[int, str],
    sym_prefix: str = "w64_sub_",
    oos_callee_rvas: Optional[Set[int]] = None,
    fn_ends: Optional[Dict[int, int]] = None,
    all_jtbl_rvas: Optional[List[int]] = None,
    fn_jtbl_rvas: Optional[Dict[int, List[int]]] = None,
) -> Tuple[Set[int], Set[int], Set[int], Dict[str, int]]:
    """
    Detect lifted functions in decomp/src/win64 that:
      - are fixed-4-arg TailJumpThunk or indirect tail-jump wrappers, or
      - drop live register args (literal 0ULL or omitted slot), stack args (>=5), or XMM/float ABI.
    """
    stats = {
        "direct_stack_dropped": 0,
        "direct_reg_dropped": 0,
        "fp_vcall_mismatch": 0,
        "ic_call_any": 0,
        "zero_arg_live": 0,
        "ff25_stack_dropped": 0,
        "iat_stack_dropped": 0,
        "iat_float_abi": 0,
        "tail_jump_thunks": 0,
        "ic_tail_jmps": 0,
        "void_discarded_cret": 0,
        "push_stack_offset_bad": 0,
        "dead_arg_write": 0,
        "dead_stack_arg_write": 0,
        "varargs_home_lea": 0,
        "misaligned_stack_lea": 0,
        "truncated_jtbl": 0,
        "fp_vcall_callee_mismatch": 0,
        "dead_xmm0_return": 0,
        "dynamic_stack_alloca": 0,
        "passthrough_arity_dropped": 0,
        "hand_authored_pilot": 0,
        "total_raw": 0,
    }
    if decomp_dir is None:
        return set(), set(), set(), stats
    src_win64 = decomp_dir / "src" / "win64"
    if not src_win64.is_dir():
        return set(), set(), set(), stats

    iat_by_rva: Dict[int, str] = {
        int(imp["iat_rva"]): (str(imp["name"]) if imp["name"] else f"#{int(imp['ordinal'])}")
        for imp in imports
    }

    sym_prefixes = {sym_prefix.rstrip("_"), "w64_sub", "w64_hub"}
    sym_alt = "|".join(re.escape(p) for p in sorted(sym_prefixes))
    def_sig_re = re.compile(
        rf'(?:extern\s+"C"\s+)?([^{{}}\n]*?)\b(?:{sym_alt})_([0-9a-fA-F]+)\(([^)]*)\)\s*noexcept\s*\{{'
    )
    ext_re = re.compile(
        r'^[A-Z0-9_]+_EXTERN_FUNC(?:_VCALL)?\s*\(([^,]+),\s*w64_ext_([0-9a-fA-F]+),\s*([0-9a-fA-F]+)(?:,\s*([^)]*))?\)'
    )
    tjt_tgt_re = re.compile(r'TailJumpThunk<fn_tgt_([0-9a-fA-F]+)>')
    call_with_args_re = re.compile(r'\bw64_ext_([0-9a-fA-F]+)\(([^;]*?)\)')
    ic_any_re = re.compile(r'using\s+ic_fn_\d+\s*=\s*([^*()]+)\(([^*()]*)\*\)\(([^()]*)\)')
    ic_iat_re = re.compile(
        r'rva_va\(0x([0-9a-fA-F]+)u\)\);\s*using\s+ic_fn_\d+\s*=\s*([^*()]+)\(([^*()]*)\*\)\(([^()]*)\)'
    )
    pos_stk_re = re.compile(
        r'stk_base\s*\+\s*static_cast<uint64_t>\(static_cast<int64_t>\((\d+)LL\)\s*-\s*FRAME_LO\)'
    )
    stk_off_re = re.compile(
        r'stk_base\s*\+\s*static_cast<uint64_t>\(static_cast<int64_t>\((-?\d+)LL\)\s*-\s*FRAME_LO\)'
    )
    frame_lo_re = re.compile(r'FRAME_LO\s*=\s*(-?\d+)LL')
    stk_write_pre_re = re.compile(r'(?:write_mem<[^>]+>|xmm_store\w+|ymm_store\w+)\s*\(\s*\(?\s*$')
    stk_read_pre_re = re.compile(
        r'(?:read_mem<[^>]+>|xmm_load\w+|ymm_load\w+|xmm_bcast\w+|ymm_bcast\w+)\s*\(\s*\(?\s*$'
    )
    chkstk_sub_re = re.compile(rb'\xb8(....)\xe8....\x48(?:\x2b\xe0|\x29\xc4)', re.S)
    reg_for_slot = ("r_rcx", "r_rdx", "r_r8", "r_r9")
    xmm_for_slot = ("x_0", "x_1", "x_2", "x_3")
    arg_assign_re = re.compile(r'^(r_rcx|r_rdx|r_r8|r_r9|x_0|x_1|x_2|x_3)\s*=\s*(.+)$')
    arg_use_re = re.compile(r'\b(r_rcx|r_rdx|r_r8|r_r9|x_0|x_1|x_2|x_3)\b')
    arg_word_res = [re.compile(rf'\ba{k}\b') for k in range(64)]
    sw_jtbl_re = re.compile(r'switch\s*\((jtbl_idx_\d+)\)')
    sw_case_re = re.compile(r'^\s*case\s+(\d+)U?:\s*(.*)')
    sw_bb_re = re.compile(r'goto\s+bb_([0-9a-fA-F]{8})')
    rva_va_re = re.compile(r'rva_va\(0x([0-9a-fA-F]+)[uU](?:LL)?\)')
    rdata_sec = pe.find_section_opt(".rdata")
    rdata_va = int(rdata_sec["va"]) if rdata_sec else 0
    rdata_end = (rdata_va + max(int(rdata_sec["vsz"]), int(rdata_sec["rsz"]))) if rdata_sec else 0
    xmm0_decl_re = re.compile(r'^(?:__m128[id]?|__m256[id]?)\s+([xy]_0)\s*=\s*_mm(?:256)?_setzero_')
    xmm0_asg_re = re.compile(r'^([xy]_0)\s*=\s*(.+)$')
    xmm0_use_re = re.compile(r'\b[xy]_0\b')
    xmm0_call_asg_re = re.compile(r'\b[xy]_0\s*=')
    xmm0_call_arg_re = re.compile(r'\([^)]*\b[xy]_0\b')

    used_arity: Dict[int, int] = {}
    def_sigs: Dict[int, Tuple[bool, bool, Tuple[bool, ...]]] = {}
    tjt_rvas: Set[int] = set()
    tjt_target: Dict[int, int] = {}
    ic_tail_jmp_rvas: Set[int] = set()
    ic_call_bad: Set[int] = set()
    direct_calls: List[Tuple[int, int, int, bool, bool, Tuple[bool, ...]]] = []
    zero_arg_live: Set[int] = set()
    iat_stack_bad: Set[int] = set()
    iat_float_bad: Set[int] = set()
    void_discarded_cret: Set[int] = set()
    push_stack_offset_bad: Set[int] = set()
    ic_passthrough_slots: Dict[int, Set[int]] = {}
    first_call_passthrough_edges: List[Tuple[int, int, int, Set[int]]] = []
    dead_arg_write_bad: Set[int] = set()
    dead_stack_arg_write_bad: Set[int] = set()
    varargs_home_lea_bad: Set[int] = set()
    misaligned_stack_lea_bad: Set[int] = set()
    truncated_jtbl_bad: Set[int] = set()
    dead_xmm0_ret_bad: Set[int] = set()
    dynamic_stack_alloca_bad: Set[int] = set()
    clean_dead_callee_slots: Dict[int, Set[int]] = defaultdict(set)

    def pe_jtbl_targets(tbl_rva: int, fn_rva: int, fn_end: int, extra_bounds: Set[int]) -> List[int]:
        if all_jtbl_rvas:
            idx_next = bisect.bisect_right(all_jtbl_rvas, tbl_rva)
            next_tbl = all_jtbl_rvas[idx_next] if idx_next < len(all_jtbl_rvas) else tbl_rva + 4096
        else:
            next_tbl = tbl_rva + 4096
        for b in extra_bounds:
            if tbl_rva < b < next_tbl:
                next_tbl = b
        max_slots = min(1024, max(0, (next_tbl - tbl_rva) // 4))
        off = pe.rva_to_off(tbl_rva)
        if off is None or max_slots == 0:
            return []
        avail = min(max_slots, (len(pe.raw) - off) // 4)
        if avail <= 0:
            return []
        vals = struct.unpack_from(f"<{avail}i", pe.raw, off)
        ib_tgts: List[int] = []
        for v in vals:
            if not (fn_rva <= v < fn_end):
                break
            ib_tgts.append(v)
        rel_tgts: List[int] = []
        for v in vals:
            tgt = (tbl_rva + v) & 0xFFFFFFFF
            if not (fn_rva <= tgt < fn_end):
                break
            rel_tgts.append(tgt)
        return ib_tgts if len(ib_tgts) >= len(rel_tgts) else rel_tgts

    def has_stack_offset_prologue_bug(fn_rva: int, body: str) -> bool:
        if "stk_base" not in body:
            return False
        b = pe.read_bytes(fn_rva, 48)
        if len(b) < 8:
            return False
        i = 0
        pre_push_mem = False
        while i + 4 < min(len(b), 32):
            if b[i : i + 2] in (b"\x48\x89", b"\x4c\x89") and (b[i + 2] & 0x07) == 4 and b[i + 3] == 0x24:
                pre_push_mem = True
                mod = b[i + 2] >> 6
                i += 5 if mod == 1 else (8 if mod == 2 else 4)
                continue
            break
        pushes = 0
        while i < min(len(b), 40):
            op = b[i]
            if 0x50 <= op <= 0x57:
                pushes += 1
                i += 1
            elif op == 0x41 and i + 1 < min(len(b), 40) and 0x50 <= b[i + 1] <= 0x57:
                pushes += 1
                i += 2
            else:
                break
        sub_rsp = 0
        if i + 4 <= len(b) and b[i : i + 3] == b"\x48\x83\xec":
            sub_rsp = b[i + 3]
        elif i + 7 <= len(b) and b[i : i + 3] == b"\x48\x81\xec":
            sub_rsp = struct.unpack_from("<I", b, i + 3)[0]
        interleaved_sub = (sub_rsp == 0) and (
            b"\x48\x83\xec" in b[i : i + 24] or b"\x48\x81\xec" in b[i : i + 24]
        )
        if pre_push_mem:
            return True
        if (pushes > 0 and sub_rsp == 0) or interleaved_sub:
            return any(int(m.group(1)) > 0 for m in pos_stk_re.finditer(body))
        return False

    def get_fixed_prologue_frame(fn_rva: int) -> Optional[Tuple[int, int, int]]:
        b = pe.read_bytes(fn_rva, 64)
        if len(b) < 4:
            return None
        i = 0
        pushes = 0
        while i < min(len(b), 32):
            op = b[i]
            if 0x50 <= op <= 0x57:
                pushes += 1
                i += 1
            elif op == 0x41 and i + 1 < min(len(b), 40) and 0x50 <= b[i + 1] <= 0x57:
                pushes += 1
                i += 2
            else:
                break
        sub_rsp: Optional[int] = None
        if i + 4 <= len(b) and b[i : i + 3] == b"\x48\x83\xec":
            sub_rsp = b[i + 3]
        elif i + 7 <= len(b) and b[i : i + 3] == b"\x48\x81\xec":
            sub_rsp = struct.unpack_from("<I", b, i + 3)[0]
        else:
            m_chk = chkstk_sub_re.search(b[i : i + 32])
            if m_chk:
                sub_rsp = struct.unpack_from("<I", m_chk.group(1), 0)[0]
        if sub_rsp is None or sub_rsp < 0x28:
            return None
        return (8 * pushes + sub_rsp, pushes, sub_rsp)

    def is_fp_type(t: str) -> bool:
        return any(k in t for k in ("float", "double", "__m128", "__m256"))

    def parse_params(pstr: str) -> Tuple[int, Tuple[bool, ...]]:
        s = pstr.strip()
        if not s or s == "void":
            return 0, ()
        parts = s.split(",")
        return len(parts), tuple(is_fp_type(p) for p in parts)

    def flush_fn(
        fn_rva: Optional[int],
        param_count: int,
        is_void_ret: bool,
        is_ret_fp: bool,
        fn_lines: List[str],
        tu_ext: Dict[str, Tuple[int, int, bool, bool, Tuple[bool, ...]]],
        is_tjt_file: bool,
    ) -> None:
        if fn_rva is None:
            return
        body = "\n".join(fn_lines)
        if is_tjt_file:
            tjt_rvas.add(fn_rva)
            tm = tjt_tgt_re.search(body)
            if tm:
                tjt_target[fn_rva] = int(tm.group(1), 16)
            return

        if is_void_ret and "(void)c_ret_" in body:
            void_discarded_cret.add(fn_rva)
        if has_stack_offset_prologue_bug(fn_rva, body):
            push_stack_offset_bad.add(fn_rva)
        if "r_rsp < stk_base" in body or "__alloca_sz" in body:
            dynamic_stack_alloca_bad.add(fn_rva)

        if not is_ret_fp and "_setzero_" in body and any(xmm0_decl_re.match(ln.strip()) for ln in fn_lines):
            ret_labels: Set[str] = set()
            for i_l, ln_l in enumerate(fn_lines):
                s_l = ln_l.strip()
                if s_l.endswith(":"):
                    k_l = i_l + 1
                    reads_x0 = False
                    ends_ret = False
                    while k_l < len(fn_lines):
                        sk = fn_lines[k_l].strip()
                        if (
                            sk.endswith(":")
                            or sk.startswith(("if ", "goto ", "switch "))
                            or "w64_ext_" in sk
                            or "ic_fn_" in sk
                        ):
                            break
                        if sk.startswith("return "):
                            ends_ret = not xmm0_use_re.search(sk)
                            break
                        mk = xmm0_asg_re.match(sk)
                        rhs_k = mk.group(2) if mk else sk
                        if xmm0_use_re.search(rhs_k):
                            reads_x0 = True
                            break
                        k_l += 1
                    if ends_ret and not reads_x0:
                        ret_labels.add(s_l[:-1])
            dirty_x0 = False
            for ln_l in fn_lines:
                s_l = ln_l.strip()
                if not s_l or s_l.startswith(("(void)", "__m")):
                    continue
                if s_l.endswith(":"):
                    if dirty_x0 and s_l[:-1] in ret_labels:
                        dead_xmm0_ret_bad.add(fn_rva)
                        break
                    dirty_x0 = False
                    continue
                if s_l.startswith("return "):
                    if dirty_x0 and not xmm0_use_re.search(s_l):
                        dead_xmm0_ret_bad.add(fn_rva)
                        break
                    dirty_x0 = False
                    continue
                if s_l.startswith("goto "):
                    tgt = s_l[5:].rstrip(";").strip()
                    if dirty_x0 and tgt in ret_labels:
                        dead_xmm0_ret_bad.add(fn_rva)
                        break
                    dirty_x0 = False
                    continue
                if s_l.startswith(("if ", "switch ")):
                    if xmm0_use_re.search(s_l):
                        dirty_x0 = False
                    continue
                if "w64_ext_" in s_l or "ic_fn_" in s_l:
                    dirty_x0 = bool(xmm0_call_asg_re.search(s_l) and not xmm0_call_arg_re.search(s_l))
                    continue
                m_x0 = xmm0_asg_re.match(s_l)
                if m_x0:
                    if "ymm_zext_lo128" in s_l and "ymm_lo128(y_0)" in s_l:
                        continue
                    dirty_x0 = True
                elif xmm0_use_re.search(s_l):
                    dirty_x0 = False

        if fn_ends is not None and rdata_end > rdata_va and "switch (jtbl_idx_" in body:
            fn_end = fn_ends.get(fn_rva, fn_rva)
            cand_tbls: Set[int] = set(fn_jtbl_rvas.get(fn_rva, ())) if fn_jtbl_rvas else set()
            if "rva_va(" in body:
                for mr in rva_va_re.finditer(body):
                    rv = int(mr.group(1), 16)
                    if rdata_va <= rv < rdata_end:
                        cand_tbls.add(rv)
            cand_tgts: Dict[int, List[int]] = {}
            for trva in cand_tbls:
                tgts = pe_jtbl_targets(trva, fn_rva, fn_end, cand_tbls)
                if tgts:
                    cand_tgts[trva] = tgts
            for i_ln, ln in enumerate(fn_lines):
                if not sw_jtbl_re.search(ln):
                    continue
                cases: List[int] = []
                case_tgts: List[Optional[int]] = []
                j_ln = i_ln + 1
                while j_ln < len(fn_lines):
                    lj = fn_lines[j_ln]
                    if lj.strip() == "}":
                        break
                    mc = sw_case_re.match(lj)
                    if mc:
                        cases.append(int(mc.group(1)))
                        mb = sw_bb_re.search(mc.group(2))
                        case_tgts.append(int(mb.group(1), 16) if mb else None)
                    j_ln += 1
                if cases != list(range(len(cases))):
                    truncated_jtbl_bad.add(fn_rva)
                    break
                best: Optional[List[int]] = None
                for tgts in cand_tgts.values():
                    if len(tgts) >= len(case_tgts) and all(
                        ct is not None and tgts[k] == ct for k, ct in enumerate(case_tgts)
                    ):
                        if best is None or len(tgts) > len(best):
                            best = tgts
                if best is not None and len(best) > len(cases):
                    truncated_jtbl_bad.add(fn_rva)
                    break

        if "stk_base" in body:
            write_offs: Set[int] = set()
            all_read_offs: Set[int] = set()
            noncall_read_offs: Set[int] = set()
            lea_offs: Set[int] = set()
            for ln in fn_lines:
                if "stk_base" not in ln:
                    continue
                is_call_ln = ("w64_ext_" in ln or "ic_fn_" in ln)
                for m in stk_off_re.finditer(ln):
                    off = int(m.group(1))
                    pre = ln[max(0, m.start() - 55) : m.start()]
                    if stk_write_pre_re.search(pre):
                        write_offs.add(off)
                    elif stk_read_pre_re.search(pre):
                        all_read_offs.add(off)
                        if not is_call_ln:
                            noncall_read_offs.add(off)
                    else:
                        lea_offs.add(off)

            if any((8 <= lo <= 32) or (lo >= 40 and lo not in write_offs) for lo in lea_offs):
                varargs_home_lea_bad.add(fn_rva)

            if "w64_ext_" in body or "ic_fn_" in body:
                if any(lo < 0 and (lo % 16 == 8) for lo in lea_offs):
                    fm = frame_lo_re.search(body)
                    if fm and (int(fm.group(1)) % 16) != 8:
                        misaligned_stack_lea_bad.add(fn_rva)
                pf = get_fixed_prologue_frame(fn_rva)
                if pf is not None:
                    frame_sz, pushes, _sub_rsp = pf
                    arg5_off = -frame_sz + 0x20
                    if any(
                        arg5_off <= wo < -8 * pushes
                        and ((wo - arg5_off) % 8 == 0)
                        and not any(wo <= ro < wo + 8 for ro in all_read_offs)
                        and not any(lo <= wo for lo in lea_offs)
                        for wo in write_offs
                    ):
                        dead_stack_arg_write_bad.add(fn_rva)
                    else:
                        unread_out: Set[int] = set()
                        for ln in fn_lines:
                            s_ln = ln.strip()
                            if s_ln.endswith(":") or s_ln.startswith(("if ", "goto ", "switch ", "return ")):
                                unread_out.clear()
                                continue
                            if "w64_ext_" in ln or "ic_fn_" in ln:
                                call_reads = {int(m.group(1)) for m in stk_off_re.finditer(ln)}
                                if any(not any(wo <= ro < wo + 8 for ro in call_reads) for wo in unread_out):
                                    dead_stack_arg_write_bad.add(fn_rva)
                                    break
                                unread_out.clear()
                                continue
                            if "stk_base" in ln:
                                for m in stk_off_re.finditer(ln):
                                    off = int(m.group(1))
                                    pre = ln[max(0, m.start() - 55) : m.start()]
                                    if stk_write_pre_re.search(pre):
                                        if (
                                            arg5_off <= off < -8 * pushes
                                            and ((off - arg5_off) % 8 == 0)
                                            and not any(off <= ro < off + 8 for ro in noncall_read_offs)
                                            and not any(lo <= off for lo in lea_offs)
                                        ):
                                            unread_out.add(off)

        u = 0
        for k in range(param_count):
            if k < 4 and f" = a{k};" in body:
                if body.count(reg_for_slot[k]) > 2:
                    u = k + 1
            else:
                cleaned = body.replace(f"(void)a{k};", "")
                tok = f"a{k}"
                if tok in cleaned:
                    pat = arg_word_res[k] if k < len(arg_word_res) else re.compile(rf'\ba{k}\b')
                    if pat.search(cleaned):
                        u = k + 1
        used_arity[fn_rva] = u

        if "return reinterpret_cast<ic_fn_" in body:
            ic_tail_jmp_rvas.add(fn_rva)

        is_dag = ("uint64_t r_" in body or "phase5_dag::" in body or "phase5_v5::" in body)
        seen_any_call = False
        seen_ic = False
        written_before_first_call: Set[str] = set()
        written_before_ic: Set[str] = set()
        unread_clean: Set[str] = set()

        for ln in fn_lines:
            s = ln.strip()
            if not s:
                continue
            if "ic_fn_" in s and "rva_va(" not in s:
                is_ic_call = bool(ic_any_re.search(ln))
                is_ic_tail = ("return reinterpret_cast<ic_fn_" in s)
                if is_ic_call:
                    ic_call_bad.add(fn_rva)
                if is_ic_call or is_ic_tail:
                    if not seen_ic:
                        seen_ic = True
                        if is_dag and not seen_any_call:
                            ic_passthrough_slots[fn_rva] = {
                                k for k in range(4) if reg_for_slot[k] not in written_before_ic
                            }
                    seen_any_call = True
                    unread_clean.clear()
                    continue
            if "w64_ext_" in ln:
                for cm in call_with_args_re.finditer(ln):
                    info = tu_ext.get(cm.group(1).lower())
                    args_str = cm.group(2).strip()
                    if info is not None:
                        callee_rva, call_n = info[0], info[1]
                        direct_calls.append((fn_rva, callee_rva, call_n, info[2], info[3], info[4]))
                        if is_dag and not seen_any_call:
                            untouched = {
                                k for k in range(4) if reg_for_slot[k] not in written_before_first_call
                            }
                            if untouched:
                                first_call_passthrough_edges.append(
                                    (fn_rva, callee_rva, call_n, untouched)
                                )
                        for r in list(unread_clean):
                            if not re.search(rf'\b{r}\b', args_str):
                                if r in reg_for_slot:
                                    slot = reg_for_slot.index(r)
                                    if slot >= call_n:
                                        dead_arg_write_bad.add(fn_rva)
                                        clean_dead_callee_slots[callee_rva].add(slot)
                                elif r in xmm_for_slot:
                                    slot = xmm_for_slot.index(r)
                                    if slot >= call_n:
                                        dead_arg_write_bad.add(fn_rva)
                    if is_dag and ("0ULL" in args_str or "0.0" in args_str):
                        for arg in args_str.split(",")[:4]:
                            if arg.strip() in ("0ULL", "0.0f", "0.0"):
                                zero_arg_live.add(fn_rva)
                seen_any_call = True
                unread_clean.clear()
                continue
            if "ic_fn_" in ln and "rva_va(0x" in ln:
                for im in ic_iat_re.finditer(ln):
                    iat_rva = int(im.group(1), 16)
                    iat_name = iat_by_rva.get(iat_rva)
                    if not iat_name:
                        continue
                    ret_ty, cc_ty, params_ty = im.group(2), im.group(3), im.group(4)
                    call_n, _ = parse_params(params_ty)
                    min_arity = IAT_MIN_STACK_ARITY.get(iat_name, 0)
                    if min_arity >= 5 and call_n < min_arity:
                        iat_stack_bad.add(fn_rva)
                    if iat_name in IAT_FLOAT_ABI_NAMES:
                        sig = f"{ret_ty} {cc_ty} {params_ty}"
                        if not any(tok in sig for tok in ("float", "double", "__m128", "__vectorcall")):
                            iat_float_bad.add(fn_rva)
                seen_any_call = True
                unread_clean.clear()
                continue
            if "ic_fn_" in s:
                seen_any_call = True
                unread_clean.clear()
                continue
            if s.endswith(":") or s.startswith("if ") or s.startswith("goto ") or s.startswith("switch "):
                unread_clean.clear()
                continue
            if s.startswith("uint64_t r_") or s.startswith("__m128") or s.startswith("float ") or s.startswith("double "):
                continue
            is_flag_blk = ("fl =" in s)
            is_zero_xor = is_flag_blk and (
                "write_lo32(static_cast<uint64_t>(0ULL))" in s or "logic_flags<uint32_t>(0)" in s
            )
            for stmt in s.strip("{}").split(";"):
                stmt = stmt.strip()
                if not stmt:
                    continue
                m_asg = arg_assign_re.match(stmt)
                if m_asg:
                    lhs, rhs = m_asg.group(1), m_asg.group(2).strip()
                    for used in arg_use_re.findall(rhs):
                        unread_clean.discard(used)
                    if not seen_any_call:
                        written_before_first_call.add(lhs)
                    if not seen_ic:
                        written_before_ic.add(lhs)
                    if rhs in ("rem", "hi") or (is_flag_blk and not is_zero_xor):
                        unread_clean.discard(lhs)
                    else:
                        unread_clean.add(lhs)
                else:
                    for used in arg_use_re.findall(stmt):
                        unread_clean.discard(used)

    for p in src_win64.rglob("*.cpp"):
        try:
            txt = p.read_text("utf-8", "ignore")
        except OSError:
            continue
        is_tjt_file = "tail_jump_thunk" in p.name
        tu_ext: Dict[str, Tuple[int, int, bool, bool, Tuple[bool, ...]]] = {}
        cur_fn: Optional[int] = None
        cur_params = 0
        cur_is_void = False
        cur_is_ret_fp = False
        cur_lines: List[str] = []
        for line in txt.splitlines():
            if "_EXTERN_FUNC" in line:
                m = ext_re.match(line)
                if m:
                    is_vc = "FUNC_VCALL" in line
                    ret_fp = is_fp_type(m.group(1))
                    cn, pmask = parse_params(m.group(4) or "")
                    tu_ext[m.group(2).lower()] = (int(m.group(3), 16), cn, is_vc, ret_fp, pmask)
            elif "noexcept {" in line and any(f"{pfx}_" in line for pfx in sym_prefixes):
                flush_fn(cur_fn, cur_params, cur_is_void, cur_is_ret_fp, cur_lines, tu_ext, is_tjt_file)
                m = def_sig_re.search(line)
                if m:
                    rva = int(m.group(2), 16)
                    is_vc = "__vectorcall" in m.group(1)
                    cur_is_void = bool(re.search(r'\bvoid\s*$', m.group(1).strip()))
                    ret_fp = is_fp_type(m.group(1))
                    cn, pmask = parse_params(m.group(3))
                    def_sigs[rva] = (is_vc, ret_fp, pmask)
                    cur_fn = rva
                    cur_params = cn
                    cur_is_ret_fp = ret_fp
                    cur_lines = []
                else:
                    cur_fn = None
                    cur_is_void = False
                    cur_is_ret_fp = False
                    cur_lines = []
            elif cur_fn is not None:
                cur_lines.append(line)
        flush_fn(cur_fn, cur_params, cur_is_void, cur_is_ret_fp, cur_lines, tu_ext, is_tjt_file)

    def true_used_arity(rva: int, depth: int = 0) -> int:
        if depth > 8:
            return 0
        tgt = tjt_target.get(rva)
        if tgt is not None:
            return true_used_arity(tgt, depth + 1)
        return used_arity.get(rva, 0)

    eff_arity: Dict[int, int] = dict(used_arity)
    for c, pslots in ic_passthrough_slots.items():
        hit_slots = pslots & clean_dead_callee_slots.get(c, set())
        if hit_slots:
            eff_arity[c] = max(eff_arity.get(c, 0), max(hit_slots) + 1)
    if oos_callee_rvas:
        for c, slots in clean_dead_callee_slots.items():
            if c in oos_callee_rvas:
                eff_arity[c] = max(eff_arity.get(c, 0), max(slots) + 1)

    changed = True
    iters = 0
    while changed and iters < 10:
        changed = False
        iters += 1
        for tjt, tgt in tjt_target.items():
            ta = eff_arity.get(tgt, 0)
            if ta > eff_arity.get(tjt, 0):
                eff_arity[tjt] = ta
                changed = True
        for caller, callee, call_n, untouched in first_call_passthrough_edges:
            ta = eff_arity.get(callee, 0)
            if ta > call_n:
                ds_cal = def_sigs.get(callee)
                pm = ds_cal[2] if ds_cal is not None else ()
                for k in range(min(ta, 4) - 1, call_n - 1, -1):
                    if not (k < len(pm) and pm[k]) and k in untouched:
                        if k + 1 > eff_arity.get(caller, 0):
                            eff_arity[caller] = k + 1
                            changed = True
                        break

    direct_stack_bad: Set[int] = set()
    direct_reg_bad: Set[int] = set()
    passthrough_arity_bad: Set[int] = set()
    fp_vcall_bad: Set[int] = set()
    fp_vcall_callee_bad: Set[int] = set()
    ff25_stack_bad: Set[int] = set()
    for caller, callee, call_n, ext_vc, ext_ret_fp, ext_pmask in direct_calls:
        ta = true_used_arity(callee)
        if call_n < ta:
            if ta >= 5:
                direct_stack_bad.add(caller)
            else:
                direct_reg_bad.add(caller)
        ea = eff_arity.get(callee, 0)
        if call_n < ea and not (call_n < ta):
            if ea >= 5:
                direct_stack_bad.add(caller)
            else:
                passthrough_arity_bad.add(caller)
        ds = def_sigs.get(callee)
        if ds is not None:
            def_vc, def_ret_fp, def_pmask = ds
            param_mismatch = any(
                (def_pmask[k] if k < len(def_pmask) else False)
                != (ext_pmask[k] if k < len(ext_pmask) else False)
                for k in range(max(len(def_pmask), len(ext_pmask)))
            )
            if def_vc != ext_vc or def_ret_fp != ext_ret_fp or param_mismatch:
                fp_vcall_bad.add(caller)
            if (ext_ret_fp and not def_ret_fp) or (ext_vc and not def_vc) or param_mismatch:
                fp_vcall_callee_bad.add(callee)
        ff25_name = ff25_iat_names.get(callee)
        if ff25_name:
            min_arity = IAT_MIN_STACK_ARITY.get(ff25_name, 0)
            if min_arity >= 5 and call_n < min_arity:
                ff25_stack_bad.add(caller)

    bad_callers = (
        direct_stack_bad
        | direct_reg_bad
        | passthrough_arity_bad
        | fp_vcall_bad
        | fp_vcall_callee_bad
        | dead_xmm0_ret_bad
        | dynamic_stack_alloca_bad
        | ic_call_bad
        | zero_arg_live
        | dead_arg_write_bad
        | dead_stack_arg_write_bad
        | varargs_home_lea_bad
        | misaligned_stack_lea_bad
        | truncated_jtbl_bad
        | ff25_stack_bad
        | iat_stack_bad
        | iat_float_bad
        | void_discarded_cret
        | push_stack_offset_bad
    )
    stats["direct_stack_dropped"] = len(direct_stack_bad)
    stats["direct_reg_dropped"] = len(direct_reg_bad)
    stats["fp_vcall_mismatch"] = len(fp_vcall_bad)
    stats["fp_vcall_callee_mismatch"] = len(fp_vcall_callee_bad)
    stats["dead_xmm0_return"] = len(dead_xmm0_ret_bad)
    stats["dynamic_stack_alloca"] = len(dynamic_stack_alloca_bad)
    stats["ic_call_any"] = len(ic_call_bad)
    stats["zero_arg_live"] = len(zero_arg_live)
    stats["ff25_stack_dropped"] = len(ff25_stack_bad)
    stats["iat_stack_dropped"] = len(iat_stack_bad)
    stats["iat_float_abi"] = len(iat_float_bad)
    stats["tail_jump_thunks"] = len(tjt_rvas)
    stats["ic_tail_jmps"] = len(ic_tail_jmp_rvas)
    stats["void_discarded_cret"] = len(void_discarded_cret)
    stats["push_stack_offset_bad"] = len(push_stack_offset_bad)
    stats["dead_arg_write"] = len(dead_arg_write_bad)
    stats["dead_stack_arg_write"] = len(dead_stack_arg_write_bad)
    stats["varargs_home_lea"] = len(varargs_home_lea_bad)
    stats["misaligned_stack_lea"] = len(misaligned_stack_lea_bad)
    stats["truncated_jtbl"] = len(truncated_jtbl_bad)
    stats["passthrough_arity_dropped"] = len(passthrough_arity_bad)
    stats["total_raw"] = len(bad_callers)
    return bad_callers, tjt_rvas, ic_tail_jmp_rvas, stats


def build_text_fallback_segments(
    pe: PEImage,
    unindexed_text_rvas: Set[int],
    extra_text_fallback_rvas: Set[int],
    funcs: List[Tuple[int, int, str, str, str]],
    text_end_rva: int,
) -> List[Tuple[int, bytes, int]]:
    """Extract raw .text spans for referenced unindexed mid-function / leaf blocks."""
    fn_starts = [int(r[0]) for r in funcs]
    fn_ends = [int(r[0]) + int(r[1]) for r in funcs]
    fn_rva_set = set(fn_starts)
    all_rvas = set(unindexed_text_rvas) | {r for r in extra_text_fallback_rvas if r not in fn_rva_set}

    raw_spans: List[Tuple[int, int]] = []
    for rva in sorted(all_rvas):
        if not (0x1000 <= rva < text_end_rva) or rva in fn_rva_set:
            continue
        idx = bisect.bisect_right(fn_starts, rva) - 1
        next_start = fn_starts[idx + 1] if idx + 1 < len(fn_starts) else text_end_rva
        if idx >= 0 and fn_starts[idx] <= rva < fn_ends[idx]:
            span_end = min(fn_ends[idx], next_start, rva + 8192)
        else:
            span_end = min(next_start, rva + 8192)
        raw = pe.read_bytes(rva, span_end - rva)
        if not raw:
            continue
        trimmed = raw.rstrip(b"\xcc\x90") or raw[:1]
        raw_spans.append((rva, rva + len(trimmed)))

    merged: List[Tuple[int, int]] = []
    for s, e in sorted(raw_spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [(s, pe.read_bytes(s, e - s), 1) for s, e in merged]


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
        if name == ".reloc":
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


def _load_dispatch(path: Path, pe_sha256: str) -> Dict[int, Any]:
    """RVA -> DispatchEntry from a corpus build's dispatch manifest; refuses one written for another binary."""
    try:
        from liftcore.dispatch import load_dispatch
    except ImportError:
        sys.path.append(str(Path(__file__).resolve().parents[2] / "liftcore"))
        from liftcore.dispatch import load_dispatch
    return load_dispatch(path, binary_sha256=pe_sha256).by_addr()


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
    ap.add_argument(
        "--dispatch",
        type=Path,
        default=None,
        help="Dispatch manifest (dispatch.json) of a corpus build: decides each function's target symbol",
    )
    ap.add_argument(
        "--verbatim-oos",
        action="store_true",
        help="Preserve non-CRT out-of-scope PE functions verbatim in preloaded .text instead of fail-soft OOS stubs",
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
    has_end_rva = _has_column(con, "functions", "end_rva") and _has_column(con, "functions", "is_pdata")
    funcs: List[Tuple[int, int, str, str, str]] = list(
        con.execute("SELECT rva, size, zone, status, COALESCE(semantic_tag, '') FROM functions ORDER BY rva")
    )
    if has_end_rva:
        fn_bounds: List[Tuple[int, int, int]] = [
            (int(r), int(e), int(p))
            for r, e, p in con.execute("SELECT rva, end_rva, is_pdata FROM functions ORDER BY rva")
        ]
    else:
        fn_bounds = [(int(r), int(r) + int(sz), 1) for r, sz, _, _, _ in funcs]
    fn_rva_set = {int(r[0]) for r in funcs}

    ledger_symbols: Dict[int, str] = (
        {
            int(rva): str(sym)
            for rva, sym in con.execute("SELECT rva, symbol FROM verification_ledger")
        }
        if _table_exists(con, "verification_ledger")
        else {}
    )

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

    extra_data_rvas, unindexed_text_rvas, non_canonical_tokens = scan_decomp_rva_refs(
        args.decomp, rva_prefix, text_end_rva, pe.size_of_image, fn_rva_set
    )
    data_rvas.update(extra_data_rvas)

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
    fn_ends: Dict[int, int] = {rva: end_rva for rva, end_rva, _ in fn_bounds}
    all_jtbl_rvas: List[int] = (
        sorted(int(r[0]) for r in con.execute("SELECT DISTINCT table_rva FROM jump_tables"))
        if _table_exists(con, "jump_tables")
        else []
    )
    fn_jtbl_rvas: Dict[int, List[int]] = defaultdict(list)
    if _table_exists(con, "jump_tables") and _has_column(con, "functions", "id"):
        for fn_rva, tbl_rva in con.execute(
            "SELECT f.rva, j.table_rva FROM jump_tables j JOIN functions f ON j.func_id = f.id"
        ):
            fn_jtbl_rvas[int(fn_rva)].append(int(tbl_rva))
    con.close()

    extra_fb_cfg = {
        v for v in (_parse_int_opt(x) for x in (cfg.get("extra_text_fallback_rvas") or [])) if v is not None
    }
    text_fallback_segs = build_text_fallback_segments(
        pe, unindexed_text_rvas, extra_fb_cfg, funcs, text_end_rva
    )
    text_fallback_bytes = sum(len(b) for _, b, _ in text_fallback_segs)

    # Map configured CRT helper RVAs -> strong C++/asm runtime symbols
    strong_crt_map: Dict[int, str] = {}
    for key, sym in CRT_HELPER_SYMBOL_MAP.items():
        rv = _parse_int_opt(crt_helpers_cfg.get(key))
        if rv is not None and rv > 0:
            strong_crt_map[rv] = sym

    winmain_rva = _parse_int_opt(cfg.get("winmain_rva"))
    if winmain_rva is None:
        winmain_rva = pe.entry_rva

    # Preserve verbatim Microsoft static library code (`msvc_static`), indexed `FF 25` IAT thunks,
    # and (when `--decomp` is passed) ABI-mismatched lifted functions and truncated non-.pdata leaves.
    msvc_static_rvas = {
        int(rva)
        for rva, _, zone, status, _ in funcs
        if zone == "msvc_static" and status == "out_of_scope" and int(rva) not in strong_crt_map
    }
    iat_by_rva = {
        int(imp["iat_rva"]): (str(imp["name"]) if imp["name"] else f"#{int(imp['ordinal'])}")
        for imp in imports
    }
    all_ff25_rvas: Set[int] = set()
    ff25_iat_names: Dict[int, str] = {}
    for rva, _, _, _status, _ in funcs:
        irva = int(rva)
        if irva in strong_crt_map or irva in msvc_static_rvas:
            continue
        b6 = pe.read_bytes(irva, 6)
        if len(b6) == 6 and b6[:2] == b"\xff\x25":
            all_ff25_rvas.add(irva)
            disp = struct.unpack_from("<i", b6, 2)[0]
            iat_rva = irva + 6 + disp
            if iat_rva in iat_by_rva:
                ff25_iat_names[irva] = iat_by_rva[iat_rva]

    oos_verbatim_rvas: Set[int] = set()
    if args.verbatim_oos:
        oos_verbatim_rvas = {
            int(rva)
            for rva, _, _, status, _ in funcs
            if status in ("out_of_scope", "unstarted")
            and int(rva) not in strong_crt_map
            and int(rva) not in msvc_static_rvas
            and int(rva) not in all_ff25_rvas
        }

    oos_callee_rvas = msvc_static_rvas | oos_verbatim_rvas | all_ff25_rvas
    abi_fix_raw, tjt_raw, ic_tail_raw, abi_stats = scan_decomp_abi_mismatches(
        args.decomp,
        pe,
        imports,
        ff25_iat_names,
        sym_prefix=sym_prefix,
        oos_callee_rvas=oos_callee_rvas,
        fn_ends=fn_ends,
        all_jtbl_rvas=all_jtbl_rvas,
        fn_jtbl_rvas=fn_jtbl_rvas,
    )
    excluded_verbatim = set(strong_crt_map.keys()) | msvc_static_rvas | oos_verbatim_rvas | all_ff25_rvas | {winmain_rva}
    tjt_rvas = {rva for rva in tjt_raw if rva in fn_rva_set and rva not in excluded_verbatim}
    ic_tail_jmp_rvas = {
        rva
        for rva in ic_tail_raw
        if rva in fn_rva_set and rva not in excluded_verbatim and rva not in tjt_rvas
    }
    abi_fix_rvas = {
        rva
        for rva in abi_fix_raw
        if rva in fn_rva_set
        and rva not in excluded_verbatim
        and rva not in tjt_rvas
        and rva not in ic_tail_jmp_rvas
    }
    truncated_leaf_raw: Set[int] = set()
    if args.decomp is not None and has_end_rva:
        for idx_b, (brva, bend, is_pdata) in enumerate(fn_bounds):
            if is_pdata != 0:
                continue
            bnxt = fn_bounds[idx_b + 1][0] if idx_b + 1 < len(fn_bounds) else text_end_rva
            if bend < bnxt and pe.read_bytes(bend, 1) not in (b"\xcc", b"\x90"):
                truncated_leaf_raw.add(brva)
    truncated_leaf_rvas = {
        rva
        for rva in truncated_leaf_raw
        if rva in fn_rva_set
        and rva not in excluded_verbatim
        and rva not in tjt_rvas
        and rva not in ic_tail_jmp_rvas
        and rva not in abi_fix_rvas
    }
    verbatim_rvas = (
        msvc_static_rvas
        | oos_verbatim_rvas
        | all_ff25_rvas
        | tjt_rvas
        | ic_tail_jmp_rvas
        | abi_fix_rvas
        | truncated_leaf_rvas
    )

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
    sorted_image_rvas = sorted(data_rvas | unindexed_text_rvas | verbatim_rvas)
    non_canonical_image_tokens = sorted(
        tok for tok in non_canonical_tokens if int(tok, 16) not in fn_rva_set
    )
    non_canonical_fn_tokens = sorted(
        tok for tok in non_canonical_tokens if int(tok, 16) in fn_rva_set
    )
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

        for rva in sorted_image_rvas:
            f.write(f".globl {rva_prefix}{rva:08x}\n")
            f.write(f".set {rva_prefix}{rva:08x}, {base_sym} + 0x{rva:08x}\n")
        if non_canonical_image_tokens:
            f.write("\n# Case-preserving aliases for non-lowercase image RVA tokens\n")
            for tok in non_canonical_image_tokens:
                val = int(tok, 16)
                f.write(f".globl {rva_prefix}{tok}\n")
                f.write(f".set {rva_prefix}{tok}, {base_sym} + 0x{val:08x}\n")

    # 3. Emit port_trampolines.s + port_func_aliases.rsp + port_oos_stubs.s
    in_scope_cnt = 0
    oos_counts = {"crt": 0, "online": 0, "crypto": 0, "pal": 0}
    unverified_trap_cnt = 0
    custom_sym_cnt = 0
    dispatch_by_rva = _load_dispatch(args.dispatch, pe.sha256) if args.dispatch is not None else None
    dispatch_stats = {"listed": len(dispatch_by_rva or {}), "routed": 0, "traps": 0, "unlisted_trapped": 0}
    tiny_inline_patches: List[Tuple[int, bytes, str]] = []
    oos_stub_defs: List[Tuple[int, str]] = []
    rva_to_target_sym: Dict[int, str] = {}

    tramp_asm = args.out / "port_trampolines.s"
    alias_rsp = args.out / "port_func_aliases.rsp"
    oos_asm = args.out / "port_oos_stubs.s"
    (args.out / "port_func_aliases.base.rsp").unlink(missing_ok=True)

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
        trampoline_count = 0
        for idx, (rva, _size, zone, status, stag) in enumerate(funcs):
            irva = int(rva)
            next_rva = int(funcs[idx + 1][0]) if idx + 1 < n_funcs else text_end_rva
            gap = max(0, min(next_rva - irva, 0xFFFF))

            if irva in verbatim_rvas:
                rva_to_target_sym[irva] = f"{rva_prefix}{irva:08x}"
                if irva in msvc_static_rvas:
                    oos_counts["crt"] += 1
                elif status == "out_of_scope":
                    oos_counts["pal"] += 1
                else:
                    in_scope_cnt += 1
                continue

            dentry = dispatch_by_rva.get(irva) if dispatch_by_rva is not None else None
            if irva in strong_crt_map:
                target_sym = strong_crt_map[irva]
                if status == "out_of_scope":
                    oos_counts["crt"] += 1
            elif dentry is not None:
                in_scope_cnt += status != "out_of_scope"
                if dentry.body == "trap":
                    target_sym = "x64port_unimplemented_trap"
                    dispatch_stats["traps"] += 1
                else:
                    target_sym = dentry.symbol
                    dispatch_stats["routed"] += 1
            elif status == "out_of_scope":
                if zone == "msvc_static":
                    kind_lbl = "crt"
                elif "Online" in stag:
                    kind_lbl = "online"
                elif "Crypto" in stag:
                    kind_lbl = "crypto"
                else:
                    kind_lbl = "pal"
                target_sym = f"x64port_oos_{kind_lbl}_{irva:08x}"
                oos_stub_defs.append((irva, kind_lbl))
                oos_counts[kind_lbl] += 1
            else:
                in_scope_cnt += 1
                if dispatch_by_rva is not None:
                    target_sym = "x64port_unimplemented_trap"
                    dispatch_stats["unlisted_trapped"] += 1
                elif args.mode == "verified_only" and status not in VERIFIED_STATUSES:
                    target_sym = "x64port_unimplemented_trap"
                    unverified_trap_cnt += 1
                else:
                    default_sym = f"{sym_prefix}{irva:08x}"
                    target_sym = ledger_symbols.get(irva, default_sym)
                    if target_sym != default_sym:
                        custom_sym_cnt += 1

            rva_to_target_sym[irva] = target_sym
            fa.write(f"/alternatename:{rva_prefix}{irva:08x}={target_sym}\n")

            if gap < 5:
                raw_bytes = pe.read_bytes(irva, gap)
                tiny_inline_patches.append((irva, raw_bytes, status))
                kind = 1
            else:
                kind = 0

            ft.write(f".long 0x{irva:08x}, 0x{(kind << 16) | gap:08x}\n")
            ft.write(f".quad {target_sym}\n")
            trampoline_count += 1

        for tok in non_canonical_fn_tokens:
            val = int(tok, 16)
            if val in rva_to_target_sym:
                fa.write(f"/alternatename:{rva_prefix}{tok}={rva_to_target_sym[val]}\n")

        ft.write("\n.globl g_port_trampoline_count\n")
        ft.write(".balign 4\n")
        ft.write("g_port_trampoline_count:\n")
        ft.write(f".long {trampoline_count}\n\n")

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
        fc.write(f"static constexpr uint32_t kPortImageSize            = 0x{pe.size_of_image:08x}u;\n")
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
            "custom_named_ledger_syms": custom_sym_cnt,
            "unverified_trapped": unverified_trap_cnt,
            "dispatch": (
                {**dispatch_stats, "not_indexed": len(set(dispatch_by_rva) - fn_rva_set)}
                if dispatch_by_rva is not None else None
            ),
            "verbatim_msvc_static": len(msvc_static_rvas),
            "verbatim_oos_other": len(oos_verbatim_rvas),
            "verbatim_all_ff25": len(all_ff25_rvas),
            "verbatim_tail_jump_thunks": len(tjt_rvas),
            "verbatim_ic_tail_jmps": len(ic_tail_jmp_rvas),
            "verbatim_abi_fix": len(abi_fix_rvas),
            "verbatim_truncated_leaf": len(truncated_leaf_rvas),
            "abi_fix_breakdown": abi_stats,
            "out_of_scope_total": len(oos_stub_defs),
            "out_of_scope_crt": oos_counts["crt"],
            "out_of_scope_online": oos_counts["online"],
            "out_of_scope_crypto": oos_counts["crypto"],
            "out_of_scope_pal": oos_counts["pal"],
            "pal_vtable_stub_funcs": len(pal_vtable_stub_rvas),
            "unindexed_text_fallback_rvas": len(unindexed_text_rvas),
            "unindexed_text_fallback_segs": len(text_fallback_segs),
            "unindexed_text_fallback_bytes": text_fallback_bytes,
            "non_canonical_case_aliases": len(non_canonical_tokens),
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
        "data_symbol_aliases": len(data_rvas),
        "image_symbol_aliases_total": len(sorted_image_rvas) + len(non_canonical_image_tokens),
        "port_image_data_bin": bin_stats,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    report_path = args.out / "link_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
