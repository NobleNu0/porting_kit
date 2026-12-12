# sysv_decomp_kit (`sysvmatch`)

SysV-AMD64 ELF counterpart of [`decomp_kit`](../decomp_kit/README.md) (`x64match`, Win64 PE). It targets
PS4-style executables (ELF64, System V AMD64 ABI, `PT_SCE_DYNLIBDATA` relocations) as well as ordinary
Linux ELF shared objects, and carries the pipeline all the way from function discovery to a native host
that runs the recompiled corpus with **no original machine code mapped**.

> **Target independence:** no binary, hash, offset or data from any commercial executable is included.
> Every target-specific number (segment layout, PLT table, hook RVAs, `.ctors` anchors, ...) is read from
> your own `target.json` ([`target.example.json`](target.example.json), schema in
> [`sysvmatch/target.py`](sysvmatch/target.py)).

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Index | `indexer` | FDEs from `.eh_frame_hdr` (works on stripped release builds), `.symtab`/`.dynsym`, optional CSV, then entry points without unwind info (code pointers in relocations, `DT_INIT`/`DT_FINI`, direct call targets); PLT stubs are skipped. Direct-call graph, Tarjan SCCs + DAG depth, PLT call counts, candidate vtables, empty verification ledger. |
| Lift | `lifter` | CFG -> freestanding C++20 (`svm_runtime.hpp`): SSE/AVX1/YMM, BMI1, jump tables, `xmm`/`xmm2`/`i128` return kinds, canary elision, `returns_twice` callees, ABI-signature-driven call prototypes. |
| Prove | `smt_prover` | Binary-vs-binary Z3 equivalence for small acyclic pure leaves (`smt_bin_equiv`). |
| Execute | `sandbox/` + `sandbox_client` | Single-address-space Linux oracle: original image and candidate object share memory, TLS (`ARCH_SET_FS`), MXCSR, callee-saved sentinels, 256 mock call slots, dirty-page write tracking. |
| Seed | `seeding` | Concolic-style case synthesis: pointer-graph nodes, vtable seeding from relocations, writable `.data`/`.bss` globals, static-init guard seeding, fault-driven case repair. |
| Verify | `verify`, `batch_runner` | Differential execution (`diff_sysv`), coverage-guided case growth, mutation gate (`min_kill >= 0.85`), JSON report -> `ledger` (body kind, evidence, reference, rewrite group per function). `progress` prints the body-kind by evidence matrix. |
| Clean up | `ir`, `ir_passes`, `deobfuscate`, `deobf_gate`, `recover_symbols`, `dedup_shards`, `collapse_pic_dups`, `recover_ctors`, `abi_index`, `abi_check` | A statement-level IR of each lifted function (exact round trip, def/use, CFG, liveness) and de-obfuscation as named, versioned passes on it (through stack slots as locals, dead stores, unread arguments, recovered fields and vtable slots, jump-table switches by index, typed call arguments), each body checked as it ships (identical object code, or differential execution); a failing body keeps only the passes that still pass, or ships raw. Shard shadowing, byte-identical PIC function aliasing, `.ctors` boundary recovery, one return kind per function from the whole binary, and the return-kind risk ledger. Class, method and field names from Itanium RTTI, vtables and strings. |
| Complete | `lift_complete` | Lifts and `-Werror`-compiles every function that still has no C++ body (tier `lifted_unverified`, no ledger writes). |
| Audit | `audit_lifter` | Binary-only CFG audit: jump-table resolution that depends on register dataflow or on the table-base register, dynamic `rsp`, unresolved computed jumps. `--shards` reports stale bodies and writes their VAs for a re-lift. |
| Fuse | `build_corpus`, `overrides` | Dispatch table, direct-callee fusion, patch-safety/ABI gating, PLT + hook dispatch slots, bridges, COFF DLL or static lib (ThinLTO optional). Re-lifts and rewrites listed in `shards/overrides/overrides.json` replace stale bodies (hybrid builds admit only proven ones). `--complete` builds the standalone corpus and widens call sites to each callee's stack arity. `--deobf-verify {obj,diff,none}` checks every de-obfuscated body (default `obj`); `--strict-deobf` and `--strict-abi` fail on an unproven body or a non-empty ABI risk ledger. Lifted code names its faults (`SVM_LIFT_FAULT`). |
| Standalone | `extract_guest_data`, `guest_bundle`, `runtime/include/svm_standalone_image.hpp` | Data-only bundle + header-only loader that maps it with zero executable guest pages, and a fault reporter for Linux and Windows. Version 1 (`extract_guest_data`) is PS4-shaped; version 2 (`guest_bundle`) takes any SysV ELF: data regions, RELATIVE relocations, imports by name, init/fini arrays. |
| Fuse (Linux) | `fuse`, `runtime/include/svm_standalone_linux.hpp` | The corpus as native ELF objects for the machine it runs on, in stages with a manifest (unchanged objects are not rebuilt): dispatch table, native code pointers, PLT trampolines through the GOT, named stubs for missing functions, `--defsym` direct calls. `--deobfuscate {off,obj,diff}` de-obfuscates with the same per-body check; `--strict-deobf`, `--strict-abi`. Guest C++ exceptions reach their landing pads (`eh_tables`, `svm_eh.hpp`). `--record VA` builds a host that records the function's inputs for verification (`traces`, `svm_trace.hpp`). `--portable` builds the runtime's portable paths (SIMDe, no inline assembly) as an ARM64 build compiles them, so this host can check them. The header maps a version 2 bundle and runs it. |
| Rewrite | `overrides`, `runtime/include/svm_rewrite.hpp`, `parity`, `link_verify`, `mutate` | Hand-written C++ with natural signatures replaces one function or a group (boundary functions keep their address; absorbed helpers leave the corpus, and the build fails if anything outside still reaches one). `SVM_REWRITE(VA, fn)` generates the lifted-signature adapter. `parity` checks each boundary function against the original bytes, with source mutants for the gate, and commits `evidence=parity`. `link_verify` runs a lifted body with its lifted callees (`diff_sysv_linked`). |
| Observe | `coverage`, `symbolize` | `build_corpus --coverage` records which guest functions a run executed; `coverage merge` combines runs and `batch_runner`/`lift_complete --coverage` work on executed functions first. `symbolize` maps fault logs to guest functions, shards and ledger entries. |

Verification tiers and gates follow [decomp_kit/docs/METHODOLOGY.md](../decomp_kit/docs/METHODOLOGY.md);
SysV-specific differences and lessons from running this at scale are in
[docs/FINDINGS.md](docs/FINDINGS.md). File formats (bundle, ledger, override manifest, fault lines, coverage) are
in [docs/FORMATS.md](docs/FORMATS.md).

## Quick start (Linux / WSL, x86-64)

```bash
python3 -m pip install -r sysv_decomp_kit/requirements.txt   # capstone, z3-solver, pytest
cd sysv_decomp_kit
python3 -m pytest -q tests                                    # builds a synthetic ELF, indexes, lifts, verifies
```

On a real target:

```bash
cp target.example.json /path/to/project/target.json            # edit paths + layout
export SYSVMATCH_TARGET=/path/to/project/target.json
python3 -m sysvmatch.indexer
python3 -m sysvmatch.abi_index                                # one return kind per function; lift after this
python3 -m sysvmatch.recover_symbols                          # optional: class and method names for de-obfuscation
python3 -m sysvmatch.batch_runner --where "dag_depth = 0 AND size <= 512" --suite leaves --out-dir shards/leaves
python3 -m sysvmatch.lift_complete --va-file remaining.txt --out-dir "$WORK/shards/complete_unverified"
python3 -m sysvmatch.audit_lifter --shards --emit-va-file stale.txt   # after any lifter change; exit 1 = stale bodies
python3 -m sysvmatch.lift_complete --va-file stale.txt --out-dir "$WORK/shards/complete_overrides"
SYSVMATCH_WIN_CLANGXX=clang++ python3 -m sysvmatch.build_corpus --complete --static-lib --thinlto
python3 -m sysvmatch.extract_guest_data
```

A standard ELF (a shared library or PIE) can also run as a native Linux host. Lift every function, then fuse:

```bash
python3 -m sysvmatch.fuse --complete [--coverage] [--deobfuscate obj] [--strict-abi]   # $WORK/build_host/obj/*.o + link_args.rsp
python3 -m sysvmatch.guest_bundle --complete                    # $WORK/build_host/svm_guest_data.bin
clang++ main.cpp $WORK/build_host/obj/*.o @$WORK/build_host/link_args.rsp -ldl -o host
```

`main.cpp` includes `svm_standalone_linux.hpp`. `Standalone::start(bundle)` maps the data, remaps code pointers
and runs the initializers; `svm_lookup_func(va)` returns a guest function's native body. The fusion test
(`tests/test_fuse_standalone.py`) is a complete example.

Rewrite a function or a class. Write natural C++ under `$WORK/shards/overrides/` with an
`SVM_REWRITE(<va>, fn)` line per boundary function, list the bodies (and any absorbed helpers) in
`overrides.json`, then prove and build:

```bash
python3 -m sysvmatch.parity --group camera --commit             # each boundary function vs the original
python3 -m sysvmatch.fuse                                        # hybrid: admits the group once all of it is proven
python3 -m sysvmatch.link_verify --va 0x1234                     # a lifted caller with its lifted callees
```

`tests/test_rewrite_parity.py` rewrites a small class end to end.

Diagnose and track:

```bash
python3 -m sysvmatch.coverage merge run1.txt run2.txt --out "$WORK/reports/live_coverage.json"
python3 -m sysvmatch.symbolize fault.log --binary ./host         # guest function, shard, ledger entry
python3 -m sysvmatch.progress                                    # body kind by evidence
```

`build_corpus` drives a COFF-targeting clang (`$SYSVMATCH_WIN_CLANGXX`, e.g. LLVM for Windows from WSL)
and passes every path relative to the target `work_dir`. Set `SIMDE_INCLUDE` for ARM64 hosts (the runtime
maps x86 intrinsics through [SIMDe](https://github.com/simd-everywhere/simde), MIT, not vendored here).
`--arch arm64` (with `--complete` for a standalone corpus, into `build_complete_arm64/`) targets Windows on ARM
unless `SYSVMATCH_ARM64_TARGET` names another triple.

## Environment variables

| Variable | Meaning |
|---|---|
| `SYSVMATCH_TARGET` | Path of `target.json`; inherited by worker processes (forkserver/spawn safe). |
| `SYSVMATCH_CACHE` | Cache dir for the runtime PCH (default `sysvmatch/.cache`). |
| `SYSVMATCH_GUEST_MARCH` | `-march` for sandbox candidate objects (default `btver2`, PS4 Jaguar). |
| `SYSVMATCH_WIN_CLANGXX`, `SYSVMATCH_WIN_LLVM_LIB` | Windows toolchain for `build_corpus`. |
| `SIMDE_INCLUDE` | Directory containing `simde/` for ARM64 builds and `fuse --portable`. |
| `SYSVMATCH_ARM64_TARGET` | Target triple of `build_corpus --arch arm64` (default `aarch64-pc-windows-msvc`). |
| `CXX` | Compiler for the sandbox server (default `clang++`). |
| `SYSVMATCH_DEBUG_MUTANTS` | Print each mutant that survives the mutation gate, and how many extra parity cases ran. |

## Identifiers

Generated code uses `svm_va_XXXXXXXX` (lifted body of the function at RVA X), `__svm_va_X` (call bridge),
`svm_fp_X` (native address of function X, standalone builds) and the `svm::` runtime namespace ("binary
bridge"). They are stable ABI between shards, the corpus build and the host.
