# Win64 Decompilation & DX12 Porting Kit

A self-contained, binary-agnostic monorepo combining:
1. **`decomp_kit/` (`x64match`)** — Generic Win64 x86-64 PE32+ indexing, `diff_win64` / `diff_v34` CFG lifting into freestanding Win64-MSVC C++20, concolic/coverage test synthesis, single-address-space Win64 execution verification (`max_ulp=0`, `MXCSR |= 0x8900`, stack-memory relocation diffing via `DIFF_PAIR_STK_MEM`), binary-vs-binary Z3 SMT equivalence proving, mutation gating (`min_kill >= 0.85`), and SHA-256 content-addressed CI verification.
2. **`dx12_port_kit/` (`x64port`)** — Native Windows x64 DirectX 12 runtime host (with VEH/UEF crash diagnostics and PE `.CRT$XLB` TLS callbacks), COFF link-artifact + `__vectorcall` alias generators (`gen_link_artifacts.py`, `gen_vcall_aliases.py`) with ABI-mismatch scanning and `.text` preloading, Xbox Scarlett -> PC D3D12 format/layout/resource sanitization, standalone stubs (`Bink2Scarlett.dll`, `XboxBvhBuilder.dll`, `ffx_api` v2), SM 6.6 GPU compute detiling, and Rust shader/asset C-ABI crates (`victory-shader`, `victory-formats`, `x64port-assets`, `x64port-warm-shaders`).

> **Clean-Room & Target Independence:** This repository contains zero proprietary binaries, PE hashes, offsets, data sections, or shaders from any commercial game executable. All target-specific addresses and metadata are supplied externally at build time via your own target PE, SQLite index, and `port_target.json`.

## Repository Structure

- `decomp_kit/` — Python package (`x64match`) + native C++20 sandbox (`win64_sandbox.cpp`) + synthetic-PE end-to-end verification test (`decomp_kit/tests/test_end_to_end.py`). See [decomp_kit/README.md](decomp_kit/README.md) and [decomp_kit/docs/METHODOLOGY.md](decomp_kit/docs/METHODOLOGY.md).
- `dx12_port_kit/` — CMake + Clang/lld-link + Rust workspace + PowerShell build bootstrap (`scripts/build_win64.ps1`) + host FFI & generator tests (`tests/test_host_prep.cpp`, `tests/test_gen_link_artifacts.py`). See [dx12_port_kit/README.md](dx12_port_kit/README.md).

## Quick Verification (macOS / Linux / Windows)

```bash
# 1. Decompilation & Verification Kit (synthetic PE end-to-end: indexing, CFG lift, Win64 diff, Z3 SMT, mutation)
python3 -m pip install -r decomp_kit/requirements.txt
python3 -u decomp_kit/tests/test_end_to_end.py

# 2. Rust Shader & Asset Crates (victory-formats, victory-shader, x64port-assets, x64port-warm-shaders)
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

## Licensing Notice

- `decomp_kit/` and the C++/Python host scaffolding in `dx12_port_kit/` contain original tooling and headers.
- `dx12_port_kit/rust/` (including `victory-formats`, `victory-shader`, `x64port-assets`, `x64port-warm-shaders`) and `dx12_port_kit/victory_bridge_crate/` are licensed under **`GPL-3.0-or-later`** (see [`dx12_port_kit/rust/LICENSE-GPL-3.0`](dx12_port_kit/rust/LICENSE-GPL-3.0)) and exclude `GPL-2.0-only` console instruction trapping modules. If you distribute a binary linked against `x64port-assets` or `victory_bridge.dll`, GPL-3.0-or-later terms apply.
