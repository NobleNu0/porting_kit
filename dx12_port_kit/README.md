# `dx12_port_kit/` — Native Windows x64 DirectX 12 Port Kit (`x64port`)

Pre-built, target-agnostic host scaffolding and asset pipeline for linking a verified Win64-MSVC C++20 decompilation codebase (`../decomp_kit` output) into a native Windows x64 DirectX 12 executable (`x64port_native.exe`).

> **Zero touches to decompiled sources:** `tools/gen_link_artifacts.py` reads the target SQLite index strictly read-only (`?mode=ro`) and drives all target-specific offsets from `--config port_target.json` and PE headers.

## Directory Layout

- `tools/gen_link_artifacts.py` — Pure-stdlib Python 3 generator that reads any target Win64 PE32+ binary + `binary_index.sqlite` (`?mode=ro`) + optional `port_target.json` and emits `.portimg` COFF sections (`__x64m_rva_00000000`), preloaded `.text` segments (`FF 25` thunks, `msvc_static`, ABI-mismatch & truncated-leaf fallbacks), startup `.text` trampolines, `/alternatename` linker aliases, OOS fail-soft stubs, IAT/TLS metadata, `crt_init_tables.inc`, and `port_image_data.bin`. With `--dispatch <build>/dispatch.json` (the dispatch manifest a corpus build writes, format in `liftcore/liftcore/dispatch.py`) the build decides each function's target symbol: a listed function links to its body, a listed trap or an unlisted in-scope function to `x64port_unimplemented_trap`; `link_audit_report.json` counts them under `functions.dispatch`.
- `tools/gen_vcall_aliases.py` — Scans compiled `x64port_decomp_objs` COFF symbol tables and rewrites `port_func_aliases.rsp` with single-hop `/alternatename:` entries for `__vectorcall` (`@@<N>`) definitions and extern callers.
- `port_target.example.json` — Template configuration for target-binary CRT initializer ranges, helper RVAs (including `guard_dispatch_icall_nop`), `extra_text_fallback_rvas`, WinMain RVA, and optional PE SHA-256 verification.
- `rust/` — Self-contained Rust workspace (`GPL-3.0-or-later`):
  - `crates/x64port-formats` — MIT Mesa `AddrLib` `Gfx10Lib`, BCPack BC1/3/4/5/6H/7, XMA2.
  - `crates/x64port-assets` — C-ABI library (`include/x64port_assets.h`) exposing BCPack, `zlib-rs` inflate (`x64port_zlib_decompress`), Mesa AddrLib layouts/detiling/tiling (`x64port_tex_tile_cpu`, `x64port_tex_mip_layout`, `x64port_tex_suggest_swizzle`) + GPU `DetileParams`, XMA2, and the shader-translator interface: console shader -> SM 6.6 DXIL translation is not part of this kit; an external translator registered with `x64port_register_shader_translator` serves `x64port_translate_shader`, `x64port_rect_list_gs` and `x64port_validate_dxil`.
- `include/` — `x64port.hpp`, `x64port_assets.h`, `x64port_xbox_formats.hpp`, `x64port_dx12_hal.hpp`.
- `src/host/` — `entry.cpp` (VEH/UEF crash diagnostics, dynamic Agility SDK `D3D12SDKVersion` matcher, MXCSR FTZ/DAZ, `x64port_target_winmain`), `image_loader.cpp` (startup `.portimg` + preloaded `.text` + trampoline + `DIR64` relocs + IAT + `.CRT$XLB` PE TLS callback + `CreateThread` FTZ/DAZ wrapper), `msvc_crt_runtime.cpp` + `crt_asm.s` (`__chkstk`, `_guard_dispatch_icall_nop`, `_Init_thread_header`/`footer`, `atexit`, `XGameRuntimeInitialize`).
- `src/stubs/` — Standalone `bink2_stub.cpp` (all 23 `Bink2Scarlett.dll` exports + `#ifdef X64PORT_ENABLE_FFMPEG`) and `bvh_builder_stub.cpp` (all 7 mangled `XboxBvhBuilder.dll` exports + conservative 256 B-aligned `GetPrebuildInfo`).
- `src/dx12/` — Native PC D3D12 HAL (`dx12_device.cpp`), `ffx_api` v2 -> Streamline DLSS / PC FSR dispatcher (`dx12_upscaler.cpp`), and SM 6.6 GPU compute detile shader (`dx12_detile_cs.hlsl`).
- `tests/test_host_prep.cpp`, `tests/test_gen_link_artifacts.py`, & `tests/test_gen_vcall_aliases.py` — Cross-platform host FFI, synthetic-PE artifact generator, and synthetic-COFF `__vectorcall` alias verification suites.
- `scripts/build_win64.ps1` — One-command two-stage Windows x64 Clang + Ninja + `lld-link` bootstrap script (`x64port_decomp_objs` -> `gen_vcall_aliases.py` -> `x64port_native.exe`).

## Quickstart on Windows x64

1. Install VS 2022 Build Tools / Windows 11 SDK (`10.0.26100+`), LLVM/Clang 19+, Rust, CMake, Ninja, and Python 3.11+.
2. Copy `port_target.example.json` -> `port_target.json` and fill in your target binary's WinMain/CRT RVAs (or leave defaults to boot PE `entry_rva` directly).
3. Run:

```powershell
.\scripts\build_win64.ps1 `
    -TargetExe C:\path\to\target.exe `
    -DecompDir C:\path\to\decomp `
    -ConfigPath .\port_target.json `
    -OracleDll C:\path\to\oracle_bridge.dll   # optional Stage 0 HLE oracle
```

4. Verify unit tests (`.\build\x64port_host_tests.exe`), place D3D12 Agility SDK DLLs under `.\build\D3D12\`, and boot Stage 0 in an interactive desktop session:

```powershell
.\build\x64port_native.exe --stage0 --title-exe=C:\path\to\target.exe --data-dir=.\port_data --cache-dir=.\port_cache
```
