# Changelog

Versions are git tags (`vMAJOR.MINOR.PATCH`). Until 1.0, a minor version may change file formats and command
lines; each such change is listed here, and formats are documented in `sysv_decomp_kit/docs/FORMATS.md`.

## Unreleased

### sysv_decomp_kit (`sysvmatch`)

- `build_corpus` runs as stages (roadmap 3.6) and writes `<build>/build_manifest.json`: per stage, its counts
  and the SHA-256 of each file it wrote. Objects are rebuilt by content key (`<obj>.key`) instead of mtime, so
  a rerun on the same inputs compiles nothing. Generated output is unchanged.
- `build_corpus --complete --arch arm64` (roadmap 3.7) builds the standalone corpus into
  `build_complete_arm64/`; `$SYSVMATCH_ARM64_TARGET` picks the triple. Standalone builds without
  de-obfuscation now apply the text passes (native code pointers, widened call sites) into `decomp_text/`,
  and portable bridges in a standalone build trap on a missing function instead of jumping into the image.
- `fuse --portable` builds the runtime's portable paths (SIMDe, no inline assembly) for the host, so the code
  an ARM64 build compiles can be run and checked on x86-64.

### liftcore (new)

- The shared core of both kits (roadmap phase 4, step 1): body kinds, evidence tiers and their rank, the commit
  check, the ledger's provenance columns, the `verified_ledger.json` writer and the provenance matrix. A checkout
  needs no install; installed kits need `pip install -e liftcore`.
- `liftcore.dispatch`: the dispatch manifest (which symbol stands in for each original function, or a trap).
  `sysvmatch.build_corpus` writes `<build>/dispatch.json`; `gen_link_artifacts.py --dispatch` reads it.
- `verified_ledger.json` is written atomically by both kits, one row per line above 500 rows (the SysV kit used
  to switch to a single dense line above 5,000).

### decomp_kit (`x64match`)

- The ledger records body kind, evidence, reference and rewrite group (columns added to existing databases), and
  `x64match progress` prints the body-kind by evidence matrix.
- Star imports replaced by explicit imports (roadmap phase 4, step 2); CI runs pyflakes on the package.

## 0.1.0 (2026-12-12)

First tagged version. Roadmap phases 1 to 3 and items 2.1 to 2.6 are done; see `docs/ROADMAP.md` for each
item's status.

### sysv_decomp_kit (`sysvmatch`)

- Rewriting layer: override manifest with provenance, rewrite groups admitted whole with parity evidence
  (`--allow-unproven-groups` for development), ABI adapters, linked verification, a parity harness and
  recorded inputs (`fuse --record`).
- Verified de-obfuscation: each shipped body is checked (identical object code, or differential execution);
  a failing body keeps only the passes that still pass, or ships raw. Verdicts are cached by content.
- A statement-level IR (exact round trip, def/use, control-flow graph, liveness) with the passes on it,
  including stack slots as locals, dead stores, parameter recovery from callee summaries, field and vtable
  slot names from recovered layouts, jump-table switches by index, and typed call arguments.
- Symbol and type recovery from Itanium RTTI, vtables and strings (`recover_symbols`).
- Standalone fusion on a Linux host (`fuse`), a generic-ELF guest data bundle, guest C++ exceptions and
  `setjmp`/`longjmp` in the host, one return kind per function, named faults and live coverage.

### Repository

- MIT licence (except `dx12_port_kit/rust/`, GPL-3.0-or-later); Python 3.12 or newer.
- CI for both kits, the Rust crates, the C++ host tests and the generators, and a target-independence check.
