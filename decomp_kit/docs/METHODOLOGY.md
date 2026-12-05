# Win64 Semantic Decompilation & Verification Methodology

## 1. Core Architectural Principles

1. **Byte-First Accounting**: Progress is tracked primarily in verified in-scope machine code bytes, not function counts (small stubs inflate function counts while hiding complexity in loops and deeper call-graph layers).
2. **Real Callable Win64-MSVC C++20**: Candidates are compiled directly with `clang++ --target=x86_64-pc-windows-msvc -march=znver2 -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror` into AMD64 COFF `.obj` files, preserving Microsoft struct/vtable layouts, `__vectorcall`, `long` width, and `gs:[0x58]` TLS conventions.
3. **Single-Address-Space Execution Oracle**: Both the original PE slice (at its native `ImageBase`) and the relocated COFF `.obj` execute inside the same x86-64 virtual address space in `win64_sandbox`, eliminating isomorphic-heap approximations and pointer translation bugs.

## 2. Verification Tiers

| Tier | Guarantee | Soundness Requirements |
| --- | --- | --- |
| `diff_win64` | Differential Win64-MSVC execution parity against original PE slice | `max_ulp=0`, strict NaN sign & `-0` sign, `MXCSR \|= 0x8900` (FTZ/DAZ), full dirty-page write set (stack/heap/globals/TLS), full mocked call trace, `RSP` & callee-saved GPR/XMM preservation, timeout enforcement |
| `diff_win64_linked` | Compositional linked Win64 execution with verified callees unmocked | Same invariants as `diff_win64` across multi-function call chains & vtables |
| `smt_bin_equiv` | Formal binary-vs-binary Z3 SMT equivalence | Lifts both original PE bytes and compiled `-O2` COFF bytes; requires `len(paths) >= 1`, SAT preconditions, `z3.unsat` on every path (never `z3.unknown`), plus `-gdwarf-4` text-bytes identity check |
| `norm_asm_match` | Secondary structural badge | Normalized x86-64 mnemonic sequence matches original PE function |

## 3. Two-Gate Quality & Calibration Methodology

### Gate 1: Verifier Soundness (`EQUIV` + Regressions + Smoke)
Before trusting any verification sweep on a new target binary:
- **Positive equivalence (`EQUIV`)**: Known-good reconstructions must pass `diff_win64` and (when acyclic/bounded) `smt_bin_equiv`.
- **Negative / Regression checks**:
  - Injecting off-by-one bounds, sign flips, NaN-sign flips, `-0` sign mismatches, callee-saved clobbers, or missing memory writes MUST fail verification.
  - SMT prover must reject empty path sets (`0` paths), UNSAT preconditions, `z3.unknown`, and unmodeled memory reads.
- **Mutation Gate (`min_kill >= 0.85`)**: Continuous operator mutation (`<=` -> `<`, `+` -> `-`, `==` -> `!=`, shifts, constants) ensures test seeds cover every semantic boundary.

### Gate 2: Byte-Stratified Blind Pilot
Before launching full-binary sweeps on a large PE:
1. Sample a byte-stratified pilot across size buckets (`<=128 B`, `129..512 B`, `513..2048 B`, `2049..4096 B`, `>4096 B`).
2. Measure pass rate, bytes/worker-hour, failure taxonomy (dynamic `_chkstk` allocas, unmodeled SIMD, indirect calls), and mutation kill rate (`>= 85%`).
3. Feed surviving mutants back into seed extraction before scaling.

## 4. Hybrid Automated-Lifter + Specialist-Subagent Workflow

Large Win64 binaries naturally split into two tiers handled by a hybrid pipeline:
1. **Automated Lifter + Concolic / SMT Sweep (`x64match lift`)**:
   - Processes the bulk of structured/unstructured CFGs, loops, jump-table switches, SIMD kernels, and straight-line initializers deterministically in bounded parallel batches (`--workers N`).
   - Uses `smt_bin_equiv` for fast formal proofs on eligible functions and concolic+coverage+mutant-hardened `diff_win64` for loops, switch tables, and indirect calls.
2. **Specialist Subagents (Class / Component / Mega-Function Reconstruction)**:
   - Functions excluded from automated lifting (e.g., complex C++ class hierarchies, multi-function cyclic SCCs, dynamic `_chkstk` allocas, or `diff_win64_linked` subsystem integration) are scheduled by call-graph/vtable components to specialist agents that reconstruct clean typed C++20 classes and verify compositionally via `diff_win64_linked` and `x64match ci`.
3. **Runner-Only Atomic Ledger**:
   - Only `x64match ci` (or `x64match verify --commit`) records verified tiers in SQLite and `verified_ledger.json`, stamped by `(src_sha256, pe_sha256, compiler_flags, tier)` so any header or compiler-flag edit invalidates stale results automatically.

## 5. Late-Stage Endgame & Whole-Binary Closure Practices

When driving verification coverage on large Win64 binaries toward 100% of all callable functions:
1. **Trap-Terminating & Resumable-`int3` Functions**:
   - Functions whose control-flow exits terminate via `int3`/`ud2`, noreturn CRT throws, `longjmp`, or `exit`/`abort`, as well as functions containing resumable `__builtin_debugtrap()` probes followed by clean recovery logic, should be proven via lockstep acyclic event-trace Z3 SMT (`smt_bin_equiv`) enforcing totality (`Not(Or(pcs)) == UNSAT`), non-empty feasible paths, exact event sequence parity, and memory parity at every call, trap, debugtrap, and return.
2. **Unconditional Null-Page Dereferences**:
   - Functions that intentionally read/write low virtual addresses (e.g., `[0x0]`/`[0x44]`) fault deterministically under user-mode sandboxes (`vm.mmap_min_addr`). Compiling with `volatile` loads/stores and proving via cutpoint binary-vs-binary Z3 SMT (`smt_bin_equiv`)—including bidirectional byte-for-byte verification of escaped stack buffers when `stk_delta == 0`—yields sound formal proofs without unsound execution workarounds.
3. **Edge-Case Stack, Varargs, & Dynamic-SP Hygiene**:
   - Guard 32-bit float/integer stack-argument width checks on dynamic-SP paths identically to static-SP paths, scan past early guard conditional branches when identifying single-fixed-argument varargs home spills (`rdx` at `+0x10`), zero clobbered undefined volatile GPR arguments on self-recursive calls, and preserve forward-progress loops (e.g. spin-waits) with `_mm_pause()` rather than allowing `-O2` to elide infinite empty loops.
4. **Cross-Compile Intrinsics Portability**:
   - When targeting `--target=x86_64-pc-windows-msvc` from Linux or macOS without a Windows sysroot, prefer portable Clang/x86 intrinsics (`<cpuid.h>` `__cpuid_count`, `<immintrin.h>` `_mm_pause`, `_mm_clwb`, `_mm_prefetch`, `__builtin_debugtrap()`) over `<intrin.h>` or inline assembly.
5. **Cryptographic Whole-Binary Closure & Relocation Audit**:
   - Track remaining unverified entries down to true non-Win64-ABI sub-function fragments (e.g., mid-function continuations or CFG dispatch thunks) with PE SHA-256 verification and parent-containment checks, audit all linked COFF objects for zero unverified in-scope PE relocations, and scan all generated C++ sources for zero bare image-base pointers or disallowed inline assembly.
