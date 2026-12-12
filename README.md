# Win64 / SysV Decompilation & DX12 Porting Kit

A self-contained, binary-agnostic monorepo combining:
1. **`decomp_kit/` (`x64match`)** — Generic Win64 x86-64 PE32+ indexing, `diff_win64` / `diff_v34` CFG lifting into freestanding Win64-MSVC C++20, concolic/coverage test synthesis, single-address-space Win64 execution verification (`max_ulp=0`, `MXCSR |= 0x8900`, stack-memory relocation diffing via `DIFF_PAIR_STK_MEM`), binary-vs-binary Z3 SMT equivalence proving, mutation gating (`min_kill >= 0.85`), and SHA-256 content-addressed CI verification.
2. **`sysv_decomp_kit/` (`sysvmatch`)**: the SysV-AMD64 ELF (PS4-style) counterpart. It covers eh_frame-based indexing, CFG lifting to freestanding C++20 (SSE/AVX1/BMI1, jump tables, `returns_twice`), binary-vs-binary Z3 proofs, and a single-address-space Linux sandbox for differential execution with mutation gating. It also includes equivalence-checked de-obfuscation, a completeness lifter, and corpus fusion into a COFF DLL or static library with dispatch tables, PLT and hook slots. A **standalone** mode runs the recompiled corpus over a data-only image with zero original code mapped.
3. **`dx12_port_kit/` (`x64port`)** — Native Windows x64 DirectX 12 runtime host (with VEH/UEF crash diagnostics and PE `.CRT$XLB` TLS callbacks), COFF link-artifact + `__vectorcall` alias generators (`gen_link_artifacts.py`, `gen_vcall_aliases.py`) with ABI-mismatch scanning and `.text` preloading, Xbox Scarlett -> PC D3D12 format/layout/resource sanitization, standalone stubs (`Bink2Scarlett.dll`, `XboxBvhBuilder.dll`, `ffx_api` v2), SM 6.6 GPU compute detiling, and Rust asset C-ABI crates (`x64port-formats`, `x64port-assets`) with a runtime-registered shader-translator interface.

> **Clean-Room & Target Independence:** This repository contains zero proprietary binaries, PE hashes, offsets, data sections, or shaders from any commercial game executable. All target-specific addresses and metadata are supplied externally at build time via your own target PE, SQLite index, and `port_target.json`.

## Repository Structure

- `decomp_kit/` — Python package (`x64match`) + native C++20 sandbox (`win64_sandbox.cpp`) + synthetic-PE end-to-end verification test (`decomp_kit/tests/test_end_to_end.py`). See [decomp_kit/README.md](decomp_kit/README.md) and [decomp_kit/docs/METHODOLOGY.md](decomp_kit/docs/METHODOLOGY.md).
- `sysv_decomp_kit/`: Python package (`sysvmatch`), native sandbox (`sysvmatch/sandbox/`), header-only runtime and standalone loader (`sysvmatch/runtime/include/`), and an end-to-end test on a synthetic ELF (`sysv_decomp_kit/tests/test_end_to_end.py`). See [sysv_decomp_kit/README.md](sysv_decomp_kit/README.md) and [sysv_decomp_kit/docs/FINDINGS.md](sysv_decomp_kit/docs/FINDINGS.md).
- `liftcore/`: the shared core both kits import (body kinds, evidence tiers, the verification ledger, progress). A
  checkout needs no install; to install the kits, `pip install -e liftcore` first. See [liftcore/README.md](liftcore/README.md).
- `dx12_port_kit/` — CMake + Clang/lld-link + Rust workspace + PowerShell build bootstrap (`scripts/build_win64.ps1`) + host FFI & generator tests (`tests/test_host_prep.cpp`, `tests/test_gen_link_artifacts.py`). See [dx12_port_kit/README.md](dx12_port_kit/README.md).

## Quick Verification

The two decompilation kits run on Linux (or WSL) x86-64; `decomp_kit` also runs on macOS. The Rust crates and
the generator tests run anywhere; the C++ host tests need Windows. CI runs all of them (`.github/workflows/ci.yml`).

```bash
# 1. Decompilation & Verification Kit (synthetic PE end-to-end: indexing, CFG lift, Win64 diff, Z3 SMT, mutation)
python3 -m pip install -r decomp_kit/requirements.txt
python3 -u decomp_kit/tests/test_end_to_end.py
python3 -u decomp_kit/tests/test_no_undefined_globals.py

# 1b. SysV ELF kit (Linux / WSL x86-64 with clang: synthetic ELF index, lift, sandbox diff, mutation)
python3 -m pip install -r sysv_decomp_kit/requirements.txt
(cd sysv_decomp_kit && python3 -m pytest -q tests)

# 1c. The shared core
python3 -m pytest -q liftcore/tests

# 2. Rust Asset Crates (x64port-formats, x64port-assets)
cd dx12_port_kit/rust
cargo test --workspace
cargo build --release --workspace

# 3. C++20 <-> Rust FFI Host Prep Tests & Link Artifact Generator
cd ..
cmake -S . -B build -G Ninja
cmake --build build
./build/x64port_host_tests
python3 -u tests/test_gen_link_artifacts.py
```

`CONTRIBUTING.md` lists every suite and the rules for changes; `CHANGELOG.md` lists tagged versions.

## Roadmap

[docs/ROADMAP.md](docs/ROADMAP.md) plans the stages after a verified lift: de-obfuscation that is proven per
function, hand-written replacements with parity evidence, and the remaining fusion features.

## Licence

- Everything except `dx12_port_kit/rust/` is under the **MIT** licence ([LICENSE](LICENSE)). That includes
  both Python packages, the sandboxes and the runtime headers that are compiled into lifted code.
- `dx12_port_kit/rust/` (`x64port-formats`, `x64port-assets`) is under **GPL-3.0-or-later**
  ([dx12_port_kit/rust/LICENSE-GPL-3.0](dx12_port_kit/rust/LICENSE-GPL-3.0)). A binary linked against
  `x64port-assets` is covered by GPL-3.0-or-later.
- Third-party code kept under its own licence is listed in [NOTICE](NOTICE).
