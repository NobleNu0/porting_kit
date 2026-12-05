#!/usr/bin/env python3
"""Scan compiled decomp COFF symbol tables and emit single-hop `/alternatename:` entries
in `port_func_aliases.rsp` for `__vectorcall` (`@@<N>`) functions and extern callers.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import struct
import sys
from typing import Optional


def parse_coff_syms(path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Return `(defined_external_syms, undefined_external_syms)` from a COFF .obj."""
    data = path.read_bytes()
    if len(data) < 20:
        return [], []
    _machine, _nsec, _ts, sym_off, nsym, _opt_sz, _flags = struct.unpack_from("<HHIIIHH", data, 0)
    if sym_off == 0 or nsym == 0:
        return [], []

    str_off = sym_off + nsym * 18

    def get_name(raw8: bytes) -> str:
        z, off = struct.unpack_from("<II", raw8, 0)
        if z == 0:
            end = data.index(b"\x00", str_off + off)
            return data[str_off + off : end].decode("utf-8", "replace")
        return raw8.split(b"\x00", 1)[0].decode("utf-8", "replace")

    defs: list[str] = []
    undefs: list[str] = []
    i = 0
    while i < nsym:
        base = sym_off + i * 18
        val, sec, _typ, sclass, naux = struct.unpack_from("<IhHBB", data, base + 8)
        if sclass == 2:  # IMAGE_SYM_CLASS_EXTERNAL
            name = get_name(data[base : base + 8])
            if sec > 0:
                defs.append(name)
            elif sec == 0 and val == 0:
                undefs.append(name)
        i += 1 + naux
    return defs, undefs


def load_rva_prefix(config_path: Optional[pathlib.Path], cli_prefix: Optional[str]) -> str:
    if cli_prefix:
        return cli_prefix
    if config_path is not None and config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        prefix = cfg.get("rva_prefix")
        if prefix:
            return str(prefix)
    return "__x64m_rva_"


def parse_args() -> argparse.Namespace:
    port_root = pathlib.Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description="Augment port_func_aliases.rsp with __vectorcall (@@<N>) aliases from x64port_decomp_objs."
    )
    ap.add_argument(
        "--obj-dir",
        type=pathlib.Path,
        default=port_root / "build" / "CMakeFiles" / "x64port_decomp_objs.dir",
        help="Directory containing compiled decomp COFF .obj files.",
    )
    ap.add_argument(
        "--rsp",
        type=pathlib.Path,
        default=port_root / "generated" / "port_func_aliases.rsp",
        help="Path to the output linker /alternatename response file.",
    )
    ap.add_argument(
        "--base-rsp",
        type=pathlib.Path,
        default=None,
        help="Path to the unaugmented base .rsp file (default: <rsp stem>.base<rsp suffix>).",
    )
    ap.add_argument(
        "--config",
        type=pathlib.Path,
        default=None,
        help="Optional target JSON config (reads `rva_prefix` if --rva-prefix is not set).",
    )
    ap.add_argument(
        "--rva-prefix",
        default=None,
        help="Extern RVA symbol prefix to match (default: config `rva_prefix` or `__x64m_rva_`).",
    )
    ap.add_argument(
        "--refresh-base",
        action="store_true",
        help="Overwrite --base-rsp from --rsp before augmenting.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    obj_root = args.obj_dir
    rsp_path = args.rsp
    base_rsp_path = (
        args.base_rsp
        if args.base_rsp is not None
        else rsp_path.with_name(f"{rsp_path.stem}.base{rsp_path.suffix}")
    )
    rva_prefix = load_rva_prefix(args.config, args.rva_prefix)

    if not obj_root.is_dir():
        print(f"ERROR: missing object dir: {obj_root}", file=sys.stderr)
        return 1

    if args.refresh_base or not base_rsp_path.is_file():
        if not rsp_path.is_file():
            print(f"ERROR: missing response file: {rsp_path}", file=sys.stderr)
            return 1
        shutil.copyfile(rsp_path, base_rsp_path)

    vcall_defs: dict[str, str] = {}
    vcall_undefs: set[str] = set()
    obj_count = 0

    for p in sorted(obj_root.rglob("*.obj")):
        obj_count += 1
        defs, undefs = parse_coff_syms(p)
        for name in defs:
            if "@@" in name and not name.startswith("?"):
                base = name.split("@@", 1)[0]
                if base in vcall_defs and vcall_defs[base] != name:
                    raise RuntimeError(f"Duplicate __vectorcall base {base}: {vcall_defs[base]} vs {name}")
                vcall_defs[base] = name
        for name in undefs:
            if name.startswith(rva_prefix) and "@@" in name:
                vcall_undefs.add(name)

    out_lines: list[str] = []
    seen_lhs: set[str] = set()
    rva_map: dict[str, str] = {}

    # 1. Plain <rva_prefix><HEX> aliases (single-hop to actual COFF symbol)
    for raw_line in base_rsp_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("/alternatename:") or "=" not in line:
            out_lines.append(line)
            continue
        lhs, rhs = line[len("/alternatename:") :].split("=", 1)
        actual = vcall_defs.get(rhs, rhs)
        assert lhs not in seen_lhs, f"Duplicate LHS: {lhs}"
        seen_lhs.add(lhs)
        rva_map[lhs] = actual
        out_lines.append(f"/alternatename:{lhs}={actual}")

    # 2. Trampoline target aliases (single-hop)
    tramp_aliases = 0
    for base_sym, mangled_sym in sorted(vcall_defs.items()):
        assert base_sym not in seen_lhs, f"Duplicate LHS: {base_sym}"
        seen_lhs.add(base_sym)
        out_lines.append(f"/alternatename:{base_sym}={mangled_sym}")
        tramp_aliases += 1

    # 3. <rva_prefix><HEX>@@<M> extern vectorcall caller aliases (single-hop)
    vcall_ref_aliases = 0
    for u in sorted(vcall_undefs):
        base_rva = u.split("@@", 1)[0]
        target = rva_map.get(base_rva, base_rva)
        assert u not in seen_lhs, f"Duplicate LHS: {u}"
        seen_lhs.add(u)
        out_lines.append(f"/alternatename:{u}={target}")
        vcall_ref_aliases += 1

    rsp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(
        f"[gen_vcall_aliases] objs={obj_count}, vcall_defs={len(vcall_defs)}, "
        f"vcall_undefs={len(vcall_undefs)}, plain_rvas={len(rva_map)}, "
        f"tramp_aliases={tramp_aliases}, vcall_ref_aliases={vcall_ref_aliases}, "
        f"total_lines={len(out_lines)}, dup_lhs=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
