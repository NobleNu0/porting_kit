# win64_decomp_kit (`x64match`)

Self-contained, binary-agnostic Win64 x86-64 function indexing, CFG lifting, concolic test synthesis, binary-vs-binary Z3 SMT equivalence proving, and mutation-testing verification toolkit.

## Features

- **Generic Win64 PE32+ Indexer (`x64match.indexer`)**: Parses `.pdata` `RUNTIME_FUNCTION` entries, discovers non-`.pdata` leaf functions via Capstone disassembly, extracts `.rdata` strings, IAT imports, RIP-relative globals, switch jump tables, vtables, Tarjan SCCs, and condensed-DAG depths into SQLite.
- **Single-Address-Space Win64 Sandbox (`x64match.sandbox`)**: Native x86-64 Linux (or macOS Rosetta 2 `arch -x86_64`) runner (`win64_sandbox.cpp`) that maps the target PE at its exact `ImageBase` and relocated candidate Win64-MSVC COFF `.obj` sections into the same virtual address space. Enforces `MXCSR |= 0x8900` (FTZ/DAZ/masked exceptions), `max_ulp=0` strict IEEE-754 float/NaN/signed-zero parity, `mprotect` + `SIGBUS`/`SIGSEGV` dirty-page write-set diffing (`DIFF_PAIR_STK_MEM` with stack-pointer relocation diffing and initial/final dirty-page dumps), ABI-arity mock call-trace verification, real PE `.tls` template initialization, and `SIGALRM` timeouts.
- **Unified CFG Lifter (`x64match.lifter`)**: Lifts x86-64 CFGs (`diff_win64`, `diff_v34`, conditional branches, loops, switch jump tables, SSE/AVX/FMA3 float ops, indirect calls, relocated stack frames) into freestanding Win64-MSVC C++20 (`x64match/runtime/include/x64match/`).
- **Concolic Seed Synthesizer (`x64match.concolic`)**: Combines compare-immediate/float boundary extraction, branch-coverage instrumentation, `ret_rax` mock seeding, Z3 path-constraint solving, and mutant-guided seed hardening.
- **Binary-vs-Binary Z3 SMT Prover (`x64match.smt_prover`)**: Lifts both original PE machine code and `-O2` compiled Win64-MSVC COFF `.obj` machine code into Z3 bitvectors and proves equivalence (`smt_bin_equiv`) with strict non-vacuity guards (`len(paths) >= 1`, SAT preconditions, `z3.unsat` on every path, `-gdwarf-4` text-bytes identity check).
- **Continuous Mutation Gate & Hash-Keyed Ledger (`x64match.mutate`, `x64match.ledger`, `x64match.ci_runner`)**: Enforces `min_kill >= 0.85` (`1.0` for `smt_bin_equiv`) and commits verified results atomically via SHA-256 content-addressed CI suites.

## Prerequisites

- **Python**: `>= 3.12`
- **Python packages**: `capstone >= 5.0.0`, `z3-solver >= 4.12.0` (`pip install -r requirements.txt`)
- **LLVM / Clang toolchain**:
  - `clang++` supporting `--target=x86_64-pc-windows-msvc -march=znver2 -std=c++20`
  - `lld-link` (for building synthetic PEs or linked COFF tests)
  - `llvm-dwarfdump` (the `smt_bin_equiv` engine reads DWARF line tables from the compiled COFF)
  - Host `clang++` or `g++` (C++20, x86-64 Linux or macOS) to build `win64_sandbox`

## Configuration (`target.json`)

```json
{
  "pe_path": "target.exe",
  "db_path": "db/binary_index.sqlite",
  "chkstk_rvas": [],
  "security_cookie_rva": null,
  "crt_helper_rvas": [],
  "tls_init_callee_rvas": [],
  "namespace": "x64match",
  "mxcsr_or": "0x8900",
  "mxcsr_clear": "0x003f"
}
```

If `image_base` is omitted, `TargetConfig` reads `ImageBase` dynamically from the target PE32+ optional header.

## CLI Usage

```bash
# 1. Index target PE into SQLite
python -m x64match index --config target.json

# 2. Lift + concolically synthesize Win64-MSVC C++20 chunks
python -m x64match lift --config target.json --engine diff_win64 --workers 2 \
    --out-dir src/lifted --manifest db/lifted_manifest.json

# 3. Lift + prove eligible acyclic/bounded functions via binary-vs-binary Z3 SMT
python -m x64match lift --config target.json --engine smt_bin_equiv --workers 2 \
    --out-dir src/smt --manifest db/smt_manifest.json

# 4. Verify & commit to runner-only ledger (max_ulp=0, MXCSR |= 0x8900)
python -m x64match verify --config target.json --manifest db/lifted_manifest.json --workers 2 --commit

# 5. Run mutation gate (min_kill >= 0.85)
python -m x64match mutate --config target.json --manifest db/lifted_manifest.json --min-kill 0.85 --workers 2

# 6. Run SHA-256 cached CI suites
python -m x64match ci --config target.json --suite tests/suite_a.py --jobs 2

# 7. Byte-first progress report
python -m x64match progress --config target.json --all
```

## Running the Self-Contained End-to-End Test

```bash
python -u tests/test_end_to_end.py
```
