#!/usr/bin/env python3
"""Self-contained synthetic PE + SQLite test for tools/gen_link_artifacts.py."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parent.parent
GEN_SCRIPT = KIT_ROOT / "tools" / "gen_link_artifacts.py"


def _build_synthetic_pe(path: Path) -> None:
    """Create a minimal valid PE32+ image with .text, .rdata, .data, .tls, and .reloc."""
    image_base = 0x180000000
    file_align = 0x200
    sec_align = 0x1000
    size_of_headers = 0x400
    size_of_image = 0x6000

    buf = bytearray(0x1000)  # headers + 5 sections * 0x200
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    pe_off = 0x80
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, 5, 0, 0, 0, 0xF0, 0x0022)

    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)
    struct.pack_into("<I", buf, opt_off + 16, 0x1000)  # entry_rva
    struct.pack_into("<Q", buf, opt_off + 24, image_base)
    struct.pack_into("<II", buf, opt_off + 32, sec_align, file_align)
    struct.pack_into("<I", buf, opt_off + 56, size_of_image)
    struct.pack_into("<I", buf, opt_off + 60, size_of_headers)
    struct.pack_into("<I", buf, opt_off + 108, 16)

    # DataDirectory[5] = .reloc @ 0x5000, size 12
    struct.pack_into("<II", buf, opt_off + 112 + 5 * 8, 0x5000, 12)
    # DataDirectory[9] = TLS dir @ 0x2000, size 40
    struct.pack_into("<II", buf, opt_off + 112 + 9 * 8, 0x2000, 40)

    secs = [
        (b".text\x00\x00\x00", 0x200, 0x1000, 0x200, 0x400, 0x60000020),
        (b".rdata\x00\x00", 0x200, 0x2000, 0x200, 0x600, 0x40000040),
        (b".data\x00\x00\x00", 0x200, 0x3000, 0x200, 0x800, 0xC0000040),
        (b".tls\x00\x00\x00\x00", 0x40, 0x4000, 0x200, 0xA00, 0xC0000040),
        (b".reloc\x00\x00", 0x200, 0x5000, 0x200, 0xC00, 0x42000040),
    ]
    sec_off = opt_off + 0xF0
    for idx, (nm, vsz, va, rsz, rptr, chars) in enumerate(secs):
        struct.pack_into("<8sIIIIIIHHI", buf, sec_off + idx * 40, nm, vsz, va, rsz, rptr, 0, 0, 0, 0, chars)

    # .text: two trivial functions
    buf[0x400:0x404] = b"\xC3\xCC\xCC\xCC"
    buf[0x410:0x414] = b"\x31\xC0\xC3\x90"

    # .rdata: IMAGE_TLS_DIRECTORY64 @ RVA 0x2000 -> file off 0x600
    struct.pack_into(
        "<QQQQII",
        buf,
        0x600,
        image_base + 0x4000,  # StartAddressOfRawData
        image_base + 0x4040,  # EndAddressOfRawData
        image_base + 0x3000,  # AddressOfIndex
        0,                    # AddressOfCallBacks
        0,
        0,
    )

    # .data: placeholder pointer @ RVA 0x3010 -> file off 0x810 pointing into .text 0x1010
    struct.pack_into("<Q", buf, 0x810, image_base + 0x1010)
    # .tls: pointer @ TLS+0x10 -> RVA 0x4010 -> file off 0xA10 pointing into .rdata 0x2080
    struct.pack_into("<Q", buf, 0xA10, image_base + 0x2080)

    # .reloc: 2 DIR64 entries (one in .data 0x3010, one in .tls 0x4010)
    # Wait: separate blocks since 0x3000 and 0x4000 have different pages
    # Put 0x3010 in page 0x3000 block (12 bytes) and 0x4010 in page 0x4000 block (12 bytes) -> update dir size to 24
    struct.pack_into("<II", buf, opt_off + 112 + 5 * 8, 0x5000, 24)
    struct.pack_into("<IIHH", buf, 0xC00, 0x3000, 12, (10 << 12) | 0x010, 0)
    struct.pack_into("<IIHH", buf, 0xC0C, 0x4000, 12, (10 << 12) | 0x010, 0)

    path.write_bytes(bytes(buf))


def _build_synthetic_db(path: Path) -> None:
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE functions (rva INTEGER PRIMARY KEY, size INTEGER, zone TEXT, status TEXT, semantic_tag TEXT)")
    con.execute("INSERT INTO functions VALUES (4096, 4, 'main', 'diff_win64', 'Core')")
    con.execute("INSERT INTO functions VALUES (4112, 4, 'main', 'out_of_scope', 'Online')")
    con.execute("CREATE TABLE global_refs (func_id INTEGER, global_rva INTEGER)")
    con.execute("INSERT INTO global_refs VALUES (1, 12288)")
    con.commit()
    con.close()


class GenLinkArtifactsTest(unittest.TestCase):
    def test_generate_all_artifacts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x64port_gen_") as td:
            work = Path(td)
            pe_p = work / "synth.exe"
            db_p = work / "index.sqlite"
            out_d = work / "generated"
            cfg_p = KIT_ROOT / "port_target.example.json"
            _build_synthetic_pe(pe_p)
            _build_synthetic_db(db_p)

            r = subprocess.run(
                [
                    sys.executable,
                    str(GEN_SCRIPT),
                    "--pe", str(pe_p),
                    "--db", str(db_p),
                    "--config", str(cfg_p),
                    "--out", str(out_d),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"stderr:\n{r.stderr}\nstdout:\n{r.stdout}")

            expected = [
                "port_image_data.bin",
                "port_image_section.s",
                "port_trampolines.s",
                "port_func_aliases.rsp",
                "port_oos_stubs.s",
                "crt_init_tables.inc",
                "iat_table.inc",
                "tls_template.inc",
                "link_audit_report.json",
            ]
            for nm in expected:
                self.assertTrue((out_d / nm).is_file(), f"Missing generated artifact: {nm}")

            rep = json.loads((out_d / "link_audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["functions"]["total"], 2)
            self.assertEqual(rep["functions"]["in_scope"], 1)
            self.assertEqual(rep["functions"]["out_of_scope_online"], 1)
            self.assertEqual(rep["relocations"]["image_dir64"], 1)
            self.assertEqual(rep["relocations"]["tls_dir64"], 1)
            self.assertEqual(rep["tls"]["size"], 64)

    def test_dispatch_manifest_decides_target_symbols(self) -> None:
        """A corpus build's dispatch.json routes each listed function to its body (or the trap); an unlisted
        in-scope function traps; a manifest for another binary is refused."""
        with tempfile.TemporaryDirectory(prefix="x64port_gen_") as td:
            work = Path(td)
            pe_p, db_p = work / "synth.exe", work / "index.sqlite"
            _build_synthetic_pe(pe_p)
            _build_synthetic_db(db_p)
            pe_sha = hashlib.sha256(pe_p.read_bytes()).hexdigest()

            def run(functions: list, sha: str, out: str) -> subprocess.CompletedProcess:
                man = work / f"{out}.json"
                man.write_text(json.dumps({"version": 1, "binary_sha256": sha, "arch": "x86_64",
                                           "deobfuscated": False, "functions": functions}), encoding="utf-8")
                return subprocess.run(
                    [sys.executable, str(GEN_SCRIPT), "--pe", str(pe_p), "--db", str(db_p),
                     "--config", str(KIT_ROOT / "port_target.example.json"), "--out", str(work / out),
                     "--dispatch", str(man)],
                    capture_output=True, text=True, check=False)

            r = run([{"addr": "0x00001000", "symbol": "rewritten_body", "body": "rewritten"}], pe_sha, "routed")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            rsp = (work / "routed" / "port_func_aliases.rsp").read_text(encoding="utf-8")
            self.assertRegex(rsp, r"/alternatename:\w*00001000=rewritten_body\n")
            rep = json.loads((work / "routed" / "link_audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["functions"]["dispatch"],
                             {"listed": 1, "routed": 1, "traps": 0, "unlisted_trapped": 0, "not_indexed": 0})
            self.assertEqual(rep["functions"]["out_of_scope_online"], 1)  # unlisted out-of-scope: still a stub

            r = run([{"addr": "0x00001000", "symbol": "", "body": "trap"}], "", "trapped")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            rsp = (work / "trapped" / "port_func_aliases.rsp").read_text(encoding="utf-8")
            self.assertRegex(rsp, r"/alternatename:\w*00001000=x64port_unimplemented_trap\n")

            r = run([], pe_sha, "unlisted")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            rep = json.loads((work / "unlisted" / "link_audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["functions"]["dispatch"]["unlisted_trapped"], 1)

            r = run([], "00" * 32, "other")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("written for binary", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
