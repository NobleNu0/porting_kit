# Findings from running sysvmatch at scale

These notes come from taking a large stripped PS4 executable (well over 100k functions) from
nothing to a recompiled C++20 corpus that runs with no original machine code mapped. Nothing here
depends on that particular binary; the numbers only give a sense of scale.

## 1. Lifting is not the bottleneck; verification is

After the verification sweeps, about 7% of functions still had no C++ body. A completeness sweep
(`lift_complete`) lifted and `-Werror`-compiled all of them. One needed a lifter fix (below), and the
whole run took under a minute on 14 cores. Almost every "unverified" function lifts fine. It stays
unverified because the differential harness cannot yet show it is correct:

- **`diff_fail:orig_fault`**: the *original* function faults on the synthesized inputs. The seeder could
  not build valid object state, e.g. deep pointer graphs, engine singletons, or allocator invariants.
  Better seeding fixes these. A different lift does not.
- **`low_kill`**: the cases run, but too many mutants survive (`min_kill = 0.85`). The inputs do not reach
  enough of the semantics, so the fix is coverage-guided case growth and kill-boost cases.

So report two numbers separately: *lifted* (compiles, tier `lifted_unverified`) and *verified*. For a
standalone build you need every function lifted; for trusting the result you need it verified. These are
different milestones.

**Lifter fix.** A conditional branch to the elided `__stack_chk_fail` block at the very end of a function
left a trailing label with no statement, and `-Wreturn-type` rejected it. When the tail label belongs to
an elided canary block, end it with `__builtin_trap()` instead of a synthesized `return`.

## 2. What blocks a standalone build when every function has a body

**a. Function addresses materialized in code.** Callbacks, thread entry points, comparators and
`atexit` handlers are often passed as `lea reg, [rip + F]`. The lifter turns that into
`static_cast<uint64_t>(svm::va(0xF))`, which is a guest `.text` address. Data relocations (vtables,
callback tables, `.ctors`) can be pointed at native functions when the image loads
(`remap_code_relocs_direct`), but these addresses live in *code*. `build_corpus --complete` rewrites them
at build time to `reinterpret_cast<uint64_t>(svm_fp_F)`, where `svm_fp_F` is the native address of F's
lifted body. In practice every such site had exactly that one textual shape (thousands of sites).

**b. Calls with no body.** Every call to a function that has no lifted body becomes a call to
`svm_missing_guest_fn`, which prints the guest VA and aborts. It does not jump into memory that is no
longer mapped. That turns "random crash" into "function 0x... is missing".

**c. Map nothing executable.** The guest `.text` range stays no-access. The only bytes put back are
jump-table slices that live inside `.text`, and their pages are read-only. A first-chance exception
handler (`SVM_STANDALONE_WIN32_DIAGNOSTICS`) reports any execute fault in that range by guest RVA and
native return address. This makes escaped code pointers easy to find.

**d. Hybrid-only gates do not apply.** `check_patch_safe` refuses functions that cannot be safely
hot-patched in the original `.text`: functions under 5 bytes, overlapping functions, or entries reached
by fallthrough. A standalone image never patches `.text`, so it admits every function. The ABI
assumptions those gates protected still matter, though:
- a caller that relies on a callee preserving a volatile register;
- a callee whose lifted return kind (`i64`/`xmm`/`xmm2`/`i128`) differs from what the caller reads.

`--complete` writes these to a risk ledger (`reports/complete_abi_risks.json`) instead of silently dropping
the function, so you can triage them later.

**e. Runtime hooks that patch original text** (instrumentation and probes) do nothing without an
original image. Only hooks routed through dispatch slots (`native_hook_rvas`) survive in a standalone
build.

## 3. Correctness traps worth knowing

- **`returns_twice`.** Bridges to `setjmp`-family functions must be declared
  `__attribute__((returns_twice))`. Otherwise the optimizer keeps values in callee-saved registers across
  the second return. Configure these with `returns_twice_vas`.
- **`.ctors` boundaries.** `.ctors` initializers without an FDE need their extent recovered
  (`recover_ctors`). Bound each one by the next known function start *and* `code_end`. One bug used a
  region constant instead of the next function and truncated end VAs. Walk the list backward from
  `__CTOR_END__` to the `-1` sentinel and check the sentinel exists.
- **PIC duplicates share one address.** `collapse_pic_dups` folds byte-identical position-independent
  functions into one body with `alias` symbols. After that, two different original functions have the
  same native address. Code that compares function pointers (identity checks on vtable slots, callback
  de-duplication) can see the merge. Keep separate bodies where identity matters.
- **Floating point.** Use `-ffp-contract=off` everywhere. Compile sandbox candidates for the guest CPU
  (`-march=btver2` for PS4 Jaguar: AVX1, F16C and BMI1, but no FMA and no AVX2) so differential runs
  compare like with like. Host builds may target `x86-64-v3` as long as contraction stays off.
- **Stack canaries.** Point the target's `__stack_chk_guard` GOT slot at the sandbox TLS canary
  (`fs:[0x28]`), or every stack-protected function faults. `sandbox_client` does this when a
  `nids_path` is configured.
- **Deterministic environment.** The sandbox emulates `rdtsc` with a deterministic counter, treats the PS4
  debug break `int 0x41` as a no-op, pins MXCSR, and checks callee-saved register sentinels after every
  call.

## 4. Bugs that only a standalone boot found

Four bugs survived differential verification and the mutation gate, including in functions marked
verified. The first run with no original code mapped found all of them within minutes. Verification
proves the paths its cases drive; these bugs sat on paths no case reached, or in the seams between
functions that were verified one at a time.

- **An indirect tail call lifted as a second `switch`.** Block history is inherited across CFG edges, so
  the `lea [rip+table]` of an earlier switch is still in view at a later `jmp reg`. A virtual tail call
  in a switch arm (`mov rax, [rax+N]; jmp rax`) was resolved against that table and trapped on every real
  function pointer. The lifter now treats `jmp reg` as a table dispatch only when the last write to the
  register is table arithmetic (`movsxd` then `add`).
- **The wrong table base.** Compilers hoist several table bases at once
  (`lea rcx,T3; lea rdx,T2; lea rsi,T1`). Taking the most recent rip-relative `lea` as the base gave
  every switch in the function the last table. The base is now the `lea` into the register that the
  `movsxd` indexes, followed back through register copies. Some tables that used to fail validation, and
  were lifted as tail calls into the middle of their own function, now resolve.
- **Dynamic `alloca` under a fixed simulated stack.** The lifter keeps the guest stack in a local
  `stk[]` array. A function that sets `rsp` from a register (alloca, VLAs) moves the simulated `rsp`
  below that array, into memory the next native call uses for its own frame. A buffer handed to a callee
  then overlapped the callee's return address. Such functions now take their frame plus a 256 KiB zone
  from `__builtin_alloca_with_align`, which sits below every native frame slot, and trap if the guest
  asks for more. Give threads that run lifted code a large native stack.
- **Stack-arity mismatch between lift waves.** A caller lifted before its callee's ABI was known passes
  the default four stack arguments. If the callee's body reads more, the extra slots are whatever the
  caller's native frame held. Each function verified on its own, because the mock callee never read
  them. `build_corpus --complete` now widens declarations and call sites to the definition's arity
  (`reconcile_call_arity`); the missing arguments are read from the caller's simulated outgoing area,
  where the guest caller stored them. The report counts `arity_widened_call_sites` and
  `arity_skipped_call_sites`. Zero widened sites means the shards already agree.

What follows from this:

- **Audit the CFG from the binary, not only by execution.** `audit_lifter` lists, per function, indirect
  jumps whose table resolution depends on either rule above, dynamic `rsp` writes, and computed jumps that
  did not resolve. With `--shards` it compares every existing body with what the lifter produces now
  and writes the stale VAs for a re-lift. Run it after every lifter change.
- **Fix forward with override shards.** A re-lifted body goes in `shards/complete_overrides/`, which
  has the highest priority in a `--complete` build; the stale body is removed during de-obfuscation.
  The verified tiers stay untouched until the new body has been verified in its own right.
- **Regression tests must drive the bad path.** `tests/test_end_to_end.py` hand-writes the three control
  flow shapes in assembly, checks that the fixed lifter verifies them, and checks that the old behaviour
  fails verification.

## 5. Tooling pitfalls

- **Python ≥ 3.14 forkserver.** On Linux, `ProcessPoolExecutor` now uses `forkserver` by default, so
  workers no longer inherit module globals set in `main()`. Pass state through `initializer`/`initargs`
  or environment variables. sysvmatch resolves its target from `SYSVMATCH_TARGET` in every worker.
- **Stale response files.** A build-system fallback that picks up a response file from *another* build
  tree when the expected one is missing will silently link an old corpus. Fail the build instead.
- **Windows toolchain from WSL.** A Windows `clang++.exe` cannot open `/mnt/...` paths. Pass paths
  relative to the working directory, or translate them to drive letters, which `build_corpus` does for
  response files.
