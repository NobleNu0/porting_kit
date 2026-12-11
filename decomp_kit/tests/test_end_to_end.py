#!/usr/bin/env python3
"""Self-contained end-to-end test for x64match on a synthetic Win64-MSVC PE."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parent.parent
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from x64match.config import RUNTIME_FREESTANDING_DIR, TargetConfig, set_active_config  # noqa: E402
from x64match.sandbox import Win64Sandbox, ensure_sandbox_built  # noqa: E402

SYNTH_CPP = r"""
#include <cstdint>
#include <immintrin.h>

extern "C" int _fltused = 0;

struct SynthState {
    uint64_t tag;
    uint32_t acc;
    uint32_t count;
    float weight;
    float pad;
};

// 1. Conditional branches (acyclic -> eligible for both diff_win64 and smt_bin_equiv)
extern "C" __declspec(noinline) int64_t fn_branch_classify(int64_t a, int64_t b) {
    if (a < 0) {
        return (b > 10) ? (a + b * 2) : (a - 7);
    }
    if ((a & 3LL) == 2LL) {
        return (a ^ b) + 19LL;
    }
    return (a > b) ? (a - b) : (b + 3LL);
}

// 2. Counted loop summing & mixing elements
extern "C" __declspec(noinline) uint64_t fn_loop_sum(uint32_t count, uint32_t seed) {
    uint64_t acc = static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL;
    uint32_t n = (count > 32U) ? 32U : count;
    for (uint32_t i = 0; i < n; ++i) {
        acc = (acc * 1315423911ULL) ^ (static_cast<uint64_t>(i) + 0x517CC1B727220A95ULL);
    }
    return acc;
}

// 3. Dense switch (jump table in .rdata)
extern "C" __declspec(noinline) uint64_t fn_switch_jtbl(uint32_t code, uint32_t x) {
    uint64_t v = static_cast<uint64_t>(x);
    switch (code) {
        case 0: return v + 0x11ULL;
        case 1: return (v * 3ULL) ^ 0x22ULL;
        case 2: return (v << 2) + 0x33ULL;
        case 3: return (v >> 1) ^ 0x44ULL;
        case 4: return v + 0x55ULL;
        case 5: return (v * 5ULL) + 0x66ULL;
        case 6: return (v ^ 0xAA55ULL) + 0x77ULL;
        case 7: return (v + 9ULL) * 7ULL;
        case 8: return (v ^ 0x1234ULL) - 0x88ULL;
        case 9: return (v << 3) ^ 0x99ULL;
        default: return v ^ 0xDEAD0001ULL;
    }
}

// 4. SSE/AVX float ops exercising MXCSR |= 0x8900 FTZ parity
extern "C" __declspec(noinline) float fn_fp_mxcsr(float a, float b, float c) {
    // Subnormal or regular arithmetic sensitive to FTZ and rounding
    float prod = a * b;
    float sum = prod + c;
    return sum * 1.5f;
}

// 5. Struct/pointer memory mutation
extern "C" __declspec(noinline) uint32_t fn_struct_mutate(SynthState* st, uint32_t delta) {
    if (st == nullptr) {
        return 0U;
    }
    st->acc += delta;
    st->count += 1U;
    st->tag ^= (static_cast<uint64_t>(delta) << 16) | 0xA5A5ULL;
    return st->acc + st->count;
}

// 6. Helper leaf + caller function (call-trace parity)
extern "C" __declspec(noinline) uint64_t fn_helper_leaf(uint64_t x, uint64_t y) {
    return (x * 7ULL + y) ^ 0x55AAULL;
}

extern "C" __declspec(noinline) uint64_t fn_helper_caller(uint64_t a, uint64_t b) {
    uint64_t h1 = fn_helper_leaf(a, b);
    uint64_t h2 = fn_helper_leaf(h1, a ^ 0x13ULL);
    return h1 + (h2 >> 1);
}

extern "C" uint64_t entry_main() {
    SynthState st{1ULL, 2U, 0U, 1.0f, 0.0f};
    uint64_t r = 0;
    r += static_cast<uint64_t>(fn_branch_classify(-3, 20));
    r += fn_loop_sum(5U, 11U);
    r += fn_switch_jtbl(4U, 9U);
    r += static_cast<uint64_t>(fn_struct_mutate(&st, 7U));
    r += fn_helper_caller(3U, 5U);
    float f = fn_fp_mxcsr(1.0e-20f, 1.0e-20f, 0.0f);
    return r + (f == 0.0f ? 0ULL : 1ULL);
}
"""


def _find_clangxx() -> str:
    for c in (
        os.environ.get("X64MATCH_CLANGXX"),
        "/opt/homebrew/opt/llvm/bin/clang++",
        "/usr/local/opt/llvm/bin/clang++",
        "clang++",
        "/usr/bin/clang++",
    ):
        if not c:
            continue
        if "/" in c:
            if Path(c).exists():
                return c
        else:
            p = shutil.which(c)
            if p:
                return p
    raise RuntimeError("clang++ not found")


def _find_lld_link() -> str:
    for c in (
        os.environ.get("X64MATCH_LLD_LINK"),
        "/opt/homebrew/opt/llvm/bin/lld-link",
        "/opt/homebrew/bin/lld-link",
        "lld-link",
        "/usr/bin/lld-link",
    ):
        if not c:
            continue
        if "/" in c:
            if Path(c).exists():
                return c
        else:
            p = shutil.which(c)
            if p:
                return p
    raise RuntimeError("lld-link not found")


def _compile_synthetic_pe(work_dir: Path) -> Path:
    src = work_dir / "synth_target.cpp"
    obj = work_dir / "synth_target.obj"
    exe = work_dir / "synth_target.exe"
    src.write_text(SYNTH_CPP, encoding="utf-8")

    cc = _find_clangxx()
    ld = _find_lld_link()
    subprocess.run([
        cc,
        "--target=x86_64-pc-windows-msvc",
        "-march=znver2",
        "-std=c++20",
        "-O2",
        "-ffp-contract=off",
        "-fno-exceptions",
        "-fno-rtti",
        "-funwind-tables",
        "-mno-stack-arg-probe", "-D__MM_MALLOC_H",
        "-isystem", str(RUNTIME_FREESTANDING_DIR),
        "-c", str(src),
        "-o", str(obj),
    ], check=True)
    # Use a non-default ImageBase (0x180000000) to prove zero 0x140000000 assumptions
    subprocess.run([
        ld,
        "/entry:entry_main",
        "/subsystem:console",
        "/nodefaultlib",
        "/base:0x180000000",
        "/fixed",
        f"/out:{exe}",
        str(obj),
    ], check=True)
    return exe


def _run_cli(args: list[str], cwd: Path) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(KIT_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "x64match", *args],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        raise AssertionError(f"CLI command failed ({proc.returncode}): x64match {' '.join(args)}")
    return proc.stdout


class EndToEndWin64KitTest(unittest.TestCase):
    def test_full_pipeline_synthetic_pe(self) -> None:
        sb_bin = ensure_sandbox_built()
        self.assertTrue(sb_bin.exists())

        with tempfile.TemporaryDirectory(prefix="x64match_e2e_") as td:
            ws = Path(td)
            pe_path = _compile_synthetic_pe(ws)
            db_path = ws / "db" / "binary_index.sqlite"
            cfg_path = ws / "target.json"
            # Omit image_base intentionally to verify dynamic PE header reading
            cfg_path.write_text(json.dumps({
                "pe_path": str(pe_path),
                "db_path": str(db_path),
                "chkstk_rvas": [],
                "namespace": "x64match",
                "mxcsr_or": "0x8900",
                "mxcsr_clear": "0x003f",
                "build_dir": str(ws / "build"),
            }, indent=2) + "\n", encoding="utf-8")

            # 1. Index
            _run_cli(["index", "--config", str(cfg_path)], ws)
            con = sqlite3.connect(str(db_path))
            try:
                fn_rows = con.execute("SELECT rva, size, is_pdata, scc_size, dag_depth FROM functions ORDER BY rva").fetchall()
                jt_cnt = con.execute("SELECT COUNT(*) FROM jump_tables").fetchone()[0]
                call_cnt = con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
                img_base_s = con.execute("SELECT value FROM meta WHERE key='image_base'").fetchone()[0]
            finally:
                con.close()

            print(f"[E2E] Indexed {len(fn_rows)} functions, image_base={img_base_s}, calls={call_cnt}, jump_tables={jt_cnt}")
            self.assertEqual(int(img_base_s, 16), 0x180000000)
            self.assertGreaterEqual(len(fn_rows), 7)
            self.assertGreaterEqual(jt_cnt, 1, "Expected synthetic switch jump table to be indexed")
            self.assertGreaterEqual(call_cnt, 1, "Expected helper call edge to be indexed")

            # Verify MXCSR FTZ directly via sandbox on fn_fp_mxcsr (subnormal 1e-20 * 1e-20 -> 0.0 under FTZ)
            cfg_obj = TargetConfig(pe_path=pe_path, db_path=db_path, build_dir=ws / "build")
            set_active_config(cfg_obj)
            with Win64Sandbox(pe_path) as sb:
                self.assertEqual(sb.image_base, 0x180000000)
                # Find fn_fp_mxcsr by checking which small/mid function flushes 1e-20 * 1e-20 to 0 with MXCSR 0x8900
                from x64match.sandbox import Win64Float
                ftz_hits = 0
                for rva, sz, *_ in fn_rows:
                    if 12 <= sz <= 96:
                        try:
                            res_ftz = sb.call(sb.image_base + rva, [Win64Float(1e-20), Win64Float(1e-20), Win64Float(0.0)], mxcsr_or=0x8900, allow_fault=True)
                            res_noftz = sb.call(sb.image_base + rva, [Win64Float(1e-20), Win64Float(1e-20), Win64Float(0.0)], mxcsr_or=0x1F80, mxcsr_clear=0x8040, allow_fault=True)
                            if res_ftz.status == "ok" and res_noftz.status == "ok" and res_ftz.f32_bits == 0 and res_noftz.f32_bits != 0:
                                ftz_hits += 1
                                self.assertEqual(res_ftz.mxcsr & 0x8900, 0x8900)
                        except Exception:
                            pass
                print(f"[E2E] Direct MXCSR |= 0x8900 FTZ parity check matched {ftz_hits} float function(s)")
                self.assertGreaterEqual(ftz_hits, 1)

            # 2. Lift via concolic (`diff_win64`), covering branches, counted loop, jump-table switch, helper call, and entry
            diff_dir = ws / "src" / "diff"
            diff_manifest = ws / "db" / "diff_manifest.json"
            _run_cli([
                "lift", "--config", str(cfg_path),
                "--engine", "diff_win64",
                "--min-size", "1", "--max-size", "4096",
                "--jtbl-mode", "all",
                "--workers", "2",
                "--mutant-seed",
                "--out-dir", str(diff_dir),
                "--manifest", str(diff_manifest),
            ], ws)
            diff_m = json.loads(diff_manifest.read_text(encoding="utf-8"))
            self.assertGreaterEqual(diff_m["function_count"], 5, "Expected >=5 functions lifted via diff_win64")
            print(f"[E2E] diff_win64 lifted {diff_m['function_count']} function(s) ({diff_m['total_bytes']} B)")

            # Verify + commit diff_win64 manifest (max_ulp=0, MXCSR |= 0x8900)
            _run_cli([
                "verify", "--config", str(cfg_path),
                "--manifest", str(diff_manifest),
                "--workers", "2",
                "--commit",
            ], ws)

            # Mutate gate (min_kill >= 0.85) on diff_win64 manifest
            _run_cli([
                "mutate", "--config", str(cfg_path),
                "--manifest", str(diff_manifest),
                "--min-kill", "0.85",
                "--workers", "2",
            ], ws)

            # 3. Lift remaining functions via SMT binary-vs-binary (`smt_bin_equiv`)
            smt_dir = ws / "src" / "smt"
            smt_manifest = ws / "db" / "smt_manifest.json"
            _run_cli([
                "lift", "--config", str(cfg_path),
                "--engine", "smt_bin_equiv",
                "--min-size", "1", "--max-size", "512",
                "--jtbl-mode", "none",
                "--workers", "2",
                "--out-dir", str(smt_dir),
                "--manifest", str(smt_manifest),
            ], ws)
            smt_m = json.loads(smt_manifest.read_text(encoding="utf-8"))
            # The SMT engine only sees what diff_win64 left unverified, so the split between the two
            # engines depends on how many functions the diff engine took; the total is asserted below.
            self.assertGreaterEqual(smt_m["function_count"], 1, "Expected >=1 remaining function proven by smt_bin_equiv")
            print(f"[E2E] smt_bin_equiv lifted {smt_m['function_count']} function(s) ({smt_m['total_bytes']} B)")

            # Verify + commit SMT manifest
            _run_cli([
                "verify", "--config", str(cfg_path),
                "--manifest", str(smt_manifest),
                "--workers", "2",
                "--commit",
            ], ws)

            # Mutate gate (min_kill = 1.0) on smt_bin_equiv manifest
            _run_cli([
                "mutate", "--config", str(cfg_path),
                "--manifest", str(smt_manifest),
                "--min-kill", "1.0",
                "--workers", "2",
            ], ws)

            # 5. Progress audit
            prog_out = _run_cli(["progress", "--config", str(cfg_path), "--all"], ws)
            self.assertIn("Win64-MSVC Verified", prog_out)
            self.assertIn("smt_bin_equiv", prog_out)

            # Assert ledger JSON & SQLite consistency
            ledger_json = ws / "db" / "verified_ledger.json"
            self.assertTrue(ledger_json.exists())
            ledger_rows = json.loads(ledger_json.read_text(encoding="utf-8"))
            total_verified = smt_m["function_count"] + diff_m["function_count"]
            self.assertGreaterEqual(len(ledger_rows), total_verified)
            self.assertGreaterEqual(total_verified, 6, f"Expected >= 6 verified functions, got {total_verified}")
            print(f"[E2E] SUCCESS: {total_verified}/{len(fn_rows)} synthetic functions verified end-to-end!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
