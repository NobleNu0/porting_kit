#!/usr/bin/env python3
"""Unit test for tools/gen_vcall_aliases.py using synthetic AMD64 COFF objects."""

import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "gen_vcall_aliases.py"


def build_synthetic_coff(defs: list[str], undefs: list[str]) -> bytes:
    """Construct a minimal valid COFF .obj with external symbols (section 1 defs, section 0 undefs)."""
    # 1 dummy section header (40 bytes) so section=1 is valid.
    sym_entries = []
    strtab = bytearray(4)  # first 4 bytes = string table total size

    def encode_name(name: str) -> bytes:
        raw = name.encode("utf-8")
        if len(raw) <= 8:
            return raw.ljust(8, b"\x00")
        off = len(strtab)
        strtab.extend(raw + b"\x00")
        return struct.pack("<II", 0, off)

    for nm in defs:
        sym_entries.append(encode_name(nm) + struct.pack("<IhHBB", 0, 1, 0x20, 2, 0))
    for nm in undefs:
        sym_entries.append(encode_name(nm) + struct.pack("<IhHBB", 0, 0, 0x20, 2, 0))

    struct.pack_into("<I", strtab, 0, len(strtab))
    nsym = len(sym_entries)
    sym_off = 20 + 40
    hdr = struct.pack("<HHIIIHH", 0x8664, 1, 0, sym_off, nsym, 0, 0)
    sec_hdr = b".text\x00\x00\x00" + struct.pack("<IIIIIIHHI", 4, 0, 4, sym_off, 0, 0, 0, 0, 0x60000020)
    return hdr + sec_hdr + b"".join(sym_entries) + bytes(strtab)


class GenVcallAliasesTest(unittest.TestCase):
    def test_single_hop_vcall_and_refresh_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            obj_dir = root / "objs"
            obj_dir.mkdir()
            (obj_dir / "unit.obj").write_bytes(
                build_synthetic_coff(
                    defs=["w64_sub_00001000@@16", "w64_sub_00002000"],
                    undefs=["__x64m_rva_00001000@@16", "__x64m_rva_00003000@@8"],
                )
            )
            rsp = root / "port_func_aliases.rsp"
            rsp.write_text(
                "\n".join([
                    "/alternatename:__x64m_rva_00001000=w64_sub_00001000",
                    "/alternatename:__x64m_rva_00002000=w64_sub_00002000",
                    "/alternatename:__x64m_rva_00003000=x64port_oos_other_00003000",
                ]) + "\n",
                encoding="utf-8",
            )
            r = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--obj-dir", str(obj_dir),
                    "--rsp", str(rsp),
                    "--refresh-base",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}\nstdout:\n{r.stdout}")
            lines = rsp.read_text(encoding="utf-8").splitlines()
            expected = [
                "/alternatename:__x64m_rva_00001000=w64_sub_00001000@@16",
                "/alternatename:__x64m_rva_00002000=w64_sub_00002000",
                "/alternatename:__x64m_rva_00003000=x64port_oos_other_00003000",
                "/alternatename:w64_sub_00001000=w64_sub_00001000@@16",
                "/alternatename:__x64m_rva_00001000@@16=w64_sub_00001000@@16",
                "/alternatename:__x64m_rva_00003000@@8=x64port_oos_other_00003000",
            ]
            self.assertEqual(lines, expected)

            # Re-running without --refresh-base uses the saved .base.rsp idempotently.
            r2 = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--obj-dir", str(obj_dir),
                    "--rsp", str(rsp),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(rsp.read_text(encoding="utf-8").splitlines(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
