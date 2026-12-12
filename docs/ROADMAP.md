# Roadmap: from verified lift to rewritten, fused code

The kits take a binary to a corpus of lifted C++ whose functions are checked against the original. What
comes after that is three stages:

1. **De-obfuscation**: make the lifted C++ readable without changing what it does.
2. **Rewriting**: replace lifted bodies with hand-written C++, one subsystem at a time.
3. **Fusion**: build all of it into one native program that runs with none of the original code mapped.

This document plans the work that makes those stages first-class in the repository. It is written for
any target; nothing here depends on a particular binary.

## Where the repository stands

| Stage | `decomp_kit` (Win64 PE) | `sysv_decomp_kit` (SysV ELF) |
|---|---|---|
| Index, lift, verify, mutation gate | yes | yes |
| Completeness lift (`lifted_unverified`) | no | yes (`lift_complete`) |
| CFG audit against the binary | no | yes (`audit_lifter`) |
| De-obfuscation | no | yes, checked on a sample only |
| Override bodies | no | yes, manifest with evidence, both build modes |
| Rewritten (hand-written) bodies | no | no |
| Corpus fusion, standalone image | link artifacts only (`dx12_port_kit`) | yes: Windows (`build_corpus`, `extract_guest_data`) and Linux (`fuse`, `guest_bundle`), run in CI |
| Runs in CI | yes | yes |

Done so far (phase 0):

- The four lifter and build bugs that a standalone boot exposed are fixed, each with a regression test
  that fails verification when the fix is switched off (see `sysv_decomp_kit/docs/FINDINGS.md`, section 4).
- `audit_lifter` finds stale bodies from the binary alone.
- Override shards and stack-arity reconciliation are in `build_corpus --complete`.
- Six undefined names in `decomp_kit` are fixed, its end-to-end test passes, and a test now catches
  that class of bug.
- CI runs both kits, the Rust crates, the C++ host tests and the generator tests.

## Rules for everything below

1. **Evidence travels with the body.** Every function body in a build has a recorded reason to be
   trusted (a tier in the ledger) or is flagged as untrusted. A pass that changes a body either carries
   the evidence forward with a proof, or downgrades the tier.
2. **A new check ships with a test that fails without it.** The tests build their own synthetic
   binaries. No third-party binary enters the repository.
3. **Hybrid and standalone builds both stay green.** A hybrid build still maps the original image and
   patches verified functions into it; a standalone (`--complete`) build maps none of it. A change may
   apply to one first, but must not break the other.
4. **Nothing target-specific.** Addresses, names, counts and layouts come from `target.json` and the
   index. `tools/check_target_independence.py` checks part of this in CI (phase 5).

Sizes below are relative: S is days, M is one to two weeks, L is several weeks.

---

## Phase 1: a rewriting layer

**Goal.** A subsystem can be replaced by natural C++ behind the same entry points, with a recorded
proof that it behaves like the code it replaces, and the build picks it up without hand-editing shards.

**Today.** `shards/complete_overrides/` lets a body supersede another one, but only in `--complete`
builds, only for bodies with the lifter's register signature, and with no evidence attached.

### 1.1 Provenance in the ledger (S)

Extend `verification_ledger` (both kits) with:

| Column | Values |
|---|---|
| `body_kind` | `lifted`, `deobfuscated`, `rewritten` |
| `evidence` | `diff_sysv`, `diff_sysv_linked`, `smt_bin_equiv`, `obj_identical`, `parity`, `parity_recorded`, `none` |
| `reference` | what the body was compared with: `original` or the SHA-256 of the body it replaced |
| `rewrite_group` | rewrite group name, empty for single functions |

`body_kind` and `evidence` are independent. A lifted body can be unverified; a rewritten body can be
proven against the original. `progress` reports the matrix.

**Status: done in `sysvmatch`** (`ledger.ensure_ledger_schema` migrates older databases; `sysvmatch.progress`).
The PE kit gets the same columns with the shared ledger (phase 4, step 1).

### 1.2 Override manifest (S)

Replace the implicit directory convention with `shards/overrides/overrides.json`:

```json
{ "bodies": [ { "va": "0x...", "kind": "relift", "file": "relift_0001.cpp" },
              { "va": "0x...", "kind": "rewrite", "group": "camera", "file": "camera.cpp" } ] }
```

- `build_corpus` reads it in both hybrid and `--complete` mode.
- A hybrid build admits an override only when its ledger evidence is a verified tier. `--complete`
  admits all of them and lists the unverified ones in the risk report.
- `complete_overrides/` keeps working as shorthand for `kind: relift`.

**Status: done** (`sysvmatch.overrides`). A body counts as proven only when the ledger row's `src_sha256` is the
hash of the override file itself. Without the de-obfuscation pass, superseded bodies are stripped into
`<build>/decomp_stripped/`. The build writes `reports/overrides.json`.

### 1.3 Rewrite groups (M)

A rewrite replaces a set of functions at once. Some keep their address and ABI (the *boundary*); the
rest become private helpers of the new code (*absorbed*).

- Manifest per group: boundary VAs with typed prototypes, absorbed VAs, source files.
- `check_rewrite_group` fails the build when an absorbed function is still reachable from outside the
  group. It checks three things: direct calls in the index, function-address constants in lifted code
  (the same scan `rewrite_code_ptrs` uses), and data relocations such as vtables and callback tables.
- Absorbed functions leave the dispatch table. A call to one from stale code resolves to
  `svm_missing_guest_fn` and names the VA.

**Status: done** (`sysvmatch.overrides`: `load_groups`, `check_group`, `enforce_closed_groups`). The manifest's
`groups` section lists absorbed VAs. The boundary is the group's bodies, each with an optional `proto`. Both
`build_corpus` and `fuse` raise `GroupNotClosed` and name the VA and its referrer when either of these still
reaches an absorbed function:
- a body the build ships (a call, a `svm_fp_` pointer or a `svm::va()` constant);
- a RELATIVE data relocation.

The planned check of direct calls in the index was dropped. A shipped caller already shows up in the text scan.
A caller that is not shipped either runs original code, which still reaches the original helper, or is a fault
stub. Absorbed functions are left out of the corpus, so they are neither in the dispatch table nor stubbed.

### 1.4 ABI adapters (M)

Hand-written code should have natural signatures, not six integer registers, N stack slots and eight
vector registers.

- `svm_rewrite.hpp`: a declaration macro that takes the VA, the return kind and the argument kinds
  (`i64`, `ptr`, `f32`, `f64`, `m128`, `i128`, `xmm2`) and generates the `svm_va_X` adapter that
  unpacks the lifter's signature into a normal C++ call.
- The adapter is generated code, so it is covered once by a unit test per kind, not per function.
- Return kinds must agree with section 3.2 so adapters and lifted callers see the same thing.

**Status: done** (`runtime/include/svm_rewrite.hpp`). The kinds come from the C++ signature instead of a list
in the macro: `SVM_REWRITE(VA, fn)` (or `SVM_REWRITE_N(VA, fn, nstk)` for more stack slots) classifies each
parameter as SysV does and converts it at its declared width:
- integers, enums, bools and pointers come from the next GPR or stack slot;
- references are pointers;
- `float`, `double` and `__m128` come from the next XMM register.

The return is `uint64_t`, `__m128`, `svm::Ret128` or `svm::RetXmm2`. An unsupported signature is a compile
error. The builders write each `SVM_REWRITE` line out as an explicit definition, so their line-based passes see
an ordinary function. The manifest's `proto` gives the return kind, and a `static_assert` fails when it
disagrees with the signature. `tests/test_rewrite_adapters.py` calls one adapter per kind the way lifted code
does, in both forms.

### 1.5 Linked verification in the kit (M)

Group parity needs the lifted reference to run with its real callees, not mocks. The SysV README
used to mention a `diff_sysv_linked` tier, but the kit has no linked verifier yet.

- Add `sysvmatch.link_verify`: link a function's lifted body with all of its verified transitive callees
  and run the differential check with those callees unmocked.
- This is also what catches seam bugs such as the stack-arity mismatch before a boot does.

**Status: done** (`sysvmatch.link_verify`, tier `diff_sysv_linked`). The candidate object holds the lifted root
and the lifted bodies of its transitive callees, combined with `ld -r`. By default these are the callees the
ledger has verified; `--all-callees` takes every callee. Calls that leave the closure are mocked on both sides.
The mutation gate uses mutants of the root. The hook is `verify.Candidate`, which parity reuses.

### 1.6 Parity harness (L)

`sysvmatch.parity` compares a rewritten body, or a whole group, with a reference.

- **Reference modes.** `original`: the original bytes in the sandbox, with the same seeds, mocks and
  write-set comparison as `diff_sysv`. `lifted`: the group's lifted bodies linked together (1.5), for
  groups whose internals cannot be mocked one by one.
- **What is compared.** Return values, memory written outside the function's own stack frame, and the
  sequence and arguments of calls that leave the group. Stack scratch and red-zone contents are excluded,
  because a rewrite is not required to reproduce dead stores. The exclusions are declared per group and
  recorded with the evidence.
- **Mutation gate.** The existing gate (`min_kill >= 0.85`) runs against the parity cases with mutants of
  the rewritten source, so a parity suite that cannot tell a broken rewrite from a good one is rejected.

**Status: done for the `original` reference** (`sysvmatch.parity`, `sysvmatch.mutate`). Each boundary function
runs against the original bytes:
- the other group members run unmocked;
- calls leaving the group are mocked and compared;
- the return is compared at the width `proto` declares, so a rewrite returning `int32_t` is not held to the
  original's upper `rax` bits.

Mutants (operator swaps, literal +1, statement deletion) cover the adapter's function and the helpers it calls.
Mutants that do not compile, and mutants that compile to the same object, are dropped. Before the gate, cases
are cloned with each integer argument set to each literal ±1 in scope, which is what separates `<` from `<=`.
`--commit` writes `body_kind=rewritten, evidence=parity, reference=original` and the group, but only when the
whole group passes.

The `lifted` reference mode is not built: the original reference covers the synthetic exit criteria, and
`link_verify` is there when one is needed. Per-group exclusions are not needed yet either: stack scratch below
the frame is already outside the compared write set.

### 1.7 Recorded inputs (L)

Synthesized seeds reach leaf logic well and object-heavy logic badly. Recorded inputs close that gap.

- A build flag instruments chosen boundary functions to log their integer and vector arguments, a
  bounded snapshot of each pointer argument's target (size from `struct_layouts` when known), the return
  value and the outgoing call trace.
- Traces are plain files under `traces/<group>/`. The format goes in `docs/FORMATS.md`.
- `seeding` gains a loader that turns a trace record into a case, so recorded and synthesized cases run
  through the same sandbox path.
- Traces come from a real run of a target, so they stay in the project's work tree and never in this
  repository.

**Status: done** (`fuse --record`, `runtime/include/svm_trace.hpp`, `sysvmatch.traces`). A recording build renames
each recorded body and its direct callees' bodies to `svm_body_X` behind a wrapper that owns `svm_va_X`, so every
way of calling it is recorded. Records carry arguments, two levels of pointer snapshots (`this` sized from
`struct_layouts` when known), the return value and the direct calls. `verify_single_function`, and so parity, runs
every recorded case of the function before the synthesized ones; parity reports `recorded_cases`.
`tests/test_recorded_inputs.py` records a driver filling a Bag on its own stack, replays the records in the sandbox
with the original's answers, and shows recorded inputs failing a rewrite that synthesized cases do not catch.

Not covered: memory reached only through globals, or more than two pointers away, is not snapshotted; a record
holds the callees' real results, but replay mocks the calls, so only a leaf replays to the recorded `ret`, and
nothing compares the two outside the test. Linux hosts only.

### Exit criteria

- A synthetic ELF with a small "class" (initializer, two methods, one helper) is rewritten as natural
  C++ in the test suite. Parity passes, a seeded bug fails parity, and the mutation gate holds.
- The helper is absorbed; giving it an outside caller makes the build fail with the VA named.
- Hybrid and `--complete` builds of the synthetic corpus both link the rewritten body.

**Met** by `tests/test_rewrite_parity.py`: a `Bag` class, its natural C++ rewrite and an absorbed `clamp`, with
both build modes going through `sysvmatch.fuse`. 1.7 is done too (`tests/test_recorded_inputs.py`).

---

## Phase 2: de-obfuscation you can trust

**Goal.** Every de-obfuscated body that is compiled into a build has its own evidence, and passes are
easy to add and to blame.

**Today.** `deobfuscate.py` is about 1,200 lines of regular-expression passes over emitted C++ text.
Its equivalence check has four gaps:

- it runs on a sample (500 functions by default), while the fused build compiles every de-obfuscated
  body;
- it re-lifts the function and de-obfuscates that, so it does not test the text that is compiled;
- it does not cover direct-callee fusion, which the build applies in the same pass;
- a function whose cases all fault counts as skipped, not failed.

### 2.1 Verify what ships (M)

- Check the exact text the build compiles: after supersede-stripping, arity reconciliation,
  de-obfuscation and direct-callee fusion.
- Cache results by content: SHA-256 of the raw body, plus the pass set and its versions. A rebuild
  re-checks only what changed.
- Record `pass`, `fail` or `unproven` per function. The build compiles the de-obfuscated body only on
  `pass` and falls back to the raw body otherwise. That needs per-function emission; today the unit is a
  whole shard.
- The build report gets `deobf_fail` and `deobf_unproven` counts. A strict flag fails the build when
  either is non-zero.

**Status: done** (`sysvmatch.deobf_gate`; `build_corpus --deobf-verify`, `fuse --deobfuscate`). The unit checked
is one function: the shard's prologue, declarations of its other functions, and the body, taken after stripping,
arity reconciliation, de-obfuscation and direct-callee fusion (now applied per function). Its text is what is
compiled: a final pass re-checks until the shipped unit equals the checked one. Results are cached in
`deobf_verdicts.json`. Two transforms run outside the check: the `--complete` code-pointer token rewrite, which
is the same for the raw and the de-obfuscated body, and files with rewrite adapters, which ship raw.

### 2.2 A cheap proof tier (S)

Most passes are syntactic: dead flag removal, label and `goto` cleanup, redundant casts. For these,
compile the raw and the de-obfuscated body at the same optimization level and compare the object code
after normalizing relocations. Identical code needs no test cases (`evidence = obj_identical`). The
remaining functions go to the binary-vs-binary SMT prover, which already exists, and then to differential
execution.

**Status: done for `obj_identical` and differential execution.** The fingerprint covers allocated sections and
relocations (`__svm_va_X` and `svm_va_X` are the same target) and defined symbols. Tier `obj` accepts only
identical code; tier `diff` falls back to `verify_single_function`. The SMT prover is not wired into the gate:
it proves a lifted body against the original binary, not two C++ bodies against each other.

### 2.3 Pass framework (M)

- One class per pass: name, version, `apply`, and the statistics it reports.
- On a failed function, re-run with one pass disabled at a time to find the pass at fault. Record it and
  quarantine that pass for that function, so one bad rewrite does not cost the function every other pass.
- Each pass gets a unit test with a body it must change and a body it must leave alone.

**Status: done** (`deobfuscate.PASSES`: name, version, statistics, scope). A pass is a stage of the existing
pipeline that can be switched off per function, rather than a class with `apply`; the passes stay text passes
until 2.4. Blame uses greedy forward selection instead of one pass off at a time: some passes legitimately change
the object code (stack frame elision), so the full set minus one bad pass may still differ under tier `obj`.
`tests/test_deobf_passes.py` covers every pass; `tests/test_deobf_gate.py` catches a deliberately broken pass in
both tiers and quarantines only it.

### 2.4 An intermediate representation (L)

Regular expressions over C++ text are the reason passes are hard to write and easy to get subtly wrong.

- The lifter emits a statement-level IR next to the text: blocks, assignments, loads and stores, calls,
  branches, switches, returns, flag definitions and uses, and stack-slot accesses.
- Passes work on the IR; one printer emits the C++.
- Migration in three steps, each with both end-to-end tests green: (1) emit IR and text from the same
  lifter events, and test that printing the IR gives object-identical code; (2) port the passes one at a
  time; (3) delete the text passes.
- The IR is the prerequisite for sharing passes with the PE kit (phase 4).

**Status: done** (`sysvmatch.ir`, `sysvmatch.ir_passes`). The IR has labels, gotos, branches, assignments,
stores, calls, declarations, blocks, ifs, do-whiles, switches and the lifter's multi-statement lines. It gives
defs and uses over the function's locals and memory, label references, a CFG over the top-level statements, and
liveness. A node keeps its exact source, so print(parse(text)) == text for every lifted function in the synthetic
corpora and its de-obfuscated version (`tests/test_ir.py`). The lifter tags every line with the instruction that
emitted it (`LiftResult.ir`). All sixteen passes run on one parse and print once; the text passes are deleted.
Flag elimination now uses liveness over the whole function instead of straight-line runs, and condition fusion
checks liveness on both exits. On the synthetic corpora this removes 750 dead flag writes instead of 77, fuses
17 conditions instead of 2 and structures 8 loops instead of 4, for output 15% smaller than the text passes'.
Both gate tiers still report no `fail` or `unproven` body, with the same quarantines as before.

Not covered: the shard driver still rewrites declarations outside function bodies line by line (direct callee
fusion, `returns_twice`); passes that rewrite inside one expression (cast and offset cleanup, callee renaming)
still use regular expressions on that expression's text; about 2% of statements stay `raw` (zeroing loops, EH
call wrappers, cmov one-liners) and are treated as touching everything. The shard text stays the storage format:
the IR is parsed from it, so lifter provenance is there only when lifting in process.

### 2.5 Passes that lead toward rewriting (M each, in this order)

1. **Stack-slot promotion.** Simulated stack slots whose address does not escape become named locals.
2. **Parameter recovery.** Internal calls drop the unused parts of the register signature, using the ABI
   index.
3. **Field naming.** `rd<T>(obj + 0x48)` becomes a member access when a layout is known.
4. **Virtual-call naming.** `call [vtbl + 8*n]` becomes a named slot when the class is known.
5. **Switch recovery.** Address-keyed `switch` statements become dense `case 0..n`.
6. **Call-argument typing.** Pointer, integer and floating-point arguments are told apart at call sites.

Each one is only worth doing once 2.1 can prove it per function.

**Status of 1 and 2: done** (`stack_slots`, `param_recovery`, with `dead_stores`; all in `sysvmatch.ir_passes`).

- The IR gained a control-flow graph over single statements (ifs, do-whiles and switches expanded), each YMM
  register as its own variable, and strong liveness (a pure statement's reads count only if what it writes is
  live). Liveness and a forward dataflow helper run on it.
- `stack_slots` tracks rsp's offset from the frame base on every path. When every use of rsp is a load or store
  at a constant offset (no stack address escapes, no unknown adjustment, one type per slot, no overlaps), slots
  become locals: `var_N` below the return address, `arg_N` above it, initialized from the incoming stack words.
  Pushes and pops become plain assignments.
- `dead_stores` removes writes to any local that no path reads (registers, YMM registers including the
  post-call clobber loop, promoted slots), and prunes what that leaves unused.
- `callee_summaries` computes, to a least fixpoint over the call graph, which parameters each function may read:
  registers and XMMs live at entry, and stack words its body loads (all of them once a stack address escapes).
  `param_recovery` then passes zeros for the arguments a direct callee never reads, which lets `dead_stores`
  remove the argument setup in the caller. The lifted signature itself stays uniform: dispatch-table and
  indirect callers still use it.
- On the synthetic corpora: 81 slots promoted, 457 arguments zeroed, 597 dead stores removed. The output is 26%
  smaller than the text passes' output.
- Each pass leaves code that compiles alone (`(void)` for a parameter or slot it leaves unread), because the
  gate tries passes one at a time.

These passes change object code, so tier `obj` quarantines them almost everywhere; tier `diff` proves them. A
summary is an analysis of lifted bodies, not checked by the gate: the caller's check mocks its callees, and the
mocks compare only the argument registers the original caller wrote.

**Status of 3 to 6: done** (`field_names`, `virtual_calls`, `switch_recovery`, `call_arg_types`). 2.5 is
complete.

- A forward copy analysis tracks which locals hold `this` (rdi's value at entry) and its vtable pointer.
- `field_names`: in a recovered method, constructor or destructor, loads and stores through `this` at a field of
  its class's layout, with the field's type, become `self->f_<off>` (`self->vptr`). `self` points to a packed,
  `may_alias` struct of the layout. The struct is emitted once per file, under an `#ifndef` guard, before the
  function.
- `virtual_calls`: a load from `this`'s vtable at slot k becomes `rd(vptr + Class_vtable::<name>)`. The name is
  the recovered symbol of slot k in the class's primary vtable (`speak`, `dtor`, `vfunc_3`). Only `this` has a
  known class; other objects keep their offsets.
- `switch_recovery`: a switch over the target addresses of a table of 32-bit relative offsets (the usual
  position-independent form) gets a switch on the table index in front of it. The entries are read from the
  image, only inside a segment that is not writable, up to the first entry that is not a case. An index past
  them falls through to the original switch, which stays, so the rewrite holds even without a bounds check.
- `call_arg_types`: `typed_summaries` gives each parameter in a callee summary a kind: `ptr` (dereferenced, or
  passed unchanged to a `ptr` parameter, to a fixpoint), `int`, `f32`/`f64` (an XMM read only as that scalar) or
  `vec`. Direct calls mark each argument the callee reads: `f(/*ptr*/ rdi, /*int*/ rsi, ...)`. Comments only.
- Tests: each pass alone on a body it must change and one it must leave alone (`test_deobf_passes`); `fuse
  --deobfuscate diff` proves the jump-table rewrite in `dispatch` (`test_fuse_standalone`), and field naming in
  the stripped RTTI library, whose fused host still matches it (`test_recover_symbols`).

### 2.6 Symbol and type recovery (M)

The kit consumes `recovered_symbols.json` (function names and struct layouts) but cannot produce it.
Add `sysvmatch.recover_symbols` with the target-independent sources:

- Itanium RTTI: typeinfo names give class names, and vtables give ownership of methods.
- Constructors and destructors, recognized by vtable-pointer stores.
- String cross-references (assertion and log strings) as name hints.
- Field layouts inferred from the offsets and widths that a class's methods access.

Document the file's schema in `docs/FORMATS.md`. The PE kit gets the MSVC RTTI equivalent in phase 4.

**Status: done** (`sysvmatch.recover_symbols`). Typeinfo objects are found by their vtable pointer: by import name
when the image has one, else by shape. Slots are owned by the most basic class whose primary vtable has the same
function there; a slot whose function calls `operator delete`, after one that does not, marks the destructor pair.
Field layouts come from accesses through `this` (and its register copies) in the class's own methods; the width
is the widest access. De-obfuscation annotates fields in constructors and destructors as well as virtual
functions. `tests/test_recover_symbols.py` recovers a stripped, hidden-visibility C++ library.

### Exit criteria

- In a build of the synthetic corpus, every de-obfuscated body has `obj_identical`, SMT or differential
  evidence, or was replaced by its raw body. `deobf_unproven` is zero. **Met** in tier `diff`
  (`test_fuse_standalone`). On that corpus tier `diff` reports no `fail` or `unproven` function (`test_diff_tier_proves_what_object_identity_cannot`).
  Tier `obj` reports no `fail`; it quarantines the passes that change object code (stack slots, frame elision,
  zeroed call arguments, jump-table switches) in most functions. A function left with no pass that keeps its
  object code is unproven and ships raw.
- A deliberately wrong pass is caught, attributed to itself, and quarantined, in a test. **Met**
  (`test_deobf_gate`).
- A synthetic C++ ELF with RTTI gets its class and method names recovered. **Met** (`test_recover_symbols`).

---

## Phase 3: fusion features

### 3.1 Coverage of a real run (S)

Knowing which functions actually executed orders everything else: what to verify first, what to rewrite
first, what a fault report means.

- `build_corpus --coverage` compiles shards with one flag per function (clang's
  `-fsanitize-coverage=func,inline-bool-flag,pc-table`, so no source edits and it survives ThinLTO).
- The runtime writes the flags and the PC table at exit. `sysvmatch.coverage` maps PCs to guest VAs and
  merges runs into `reports/live_coverage.json`.
- `batch_runner` and `lift_complete` accept that file to order their queues: executed and unverified
  first.

**Status: done.** The PC table holds each function's own address, so the runtime maps flags to guest VAs through
the dispatch table and writes VAs directly (`svm_coverage.hpp`); no symbolizer is needed. `-fno-inline-functions`
keeps lifted functions out of line so each keeps its flag.

### 3.2 One return kind per function (M)

A caller and a callee that disagree on the return kind (`i64`, `xmm`, `xmm2`, `i128`) are the largest
class in the `--complete` risk ledger.

- `abi_index` decides one kind per function from the callee's body and every caller's use of the result,
  and writes it to `abi_signatures.json`.
- The lifter uses it in three places: the definition, the bridge declaration and fused direct calls.
  Per-call-site reinterpretation goes away.
- Callers that read `rdx` or `xmm1` after a call get the two-register return form through liveness.
- The PIC-duplicate parser accepts bodies with any return type.
- `build_corpus --strict-abi` fails when the risk ledger is not empty.

**Status: done** (`sysvmatch.abi_index`, `sysvmatch.abi_check`). With an index, the lifter takes every kind from
it, including when a call site reads the result differently; without one it keeps its per-site reading. The kind
comes from the function's own returns (a `pop` that restores a prologue `push` is not a result), what callers
read after the call (`rdx` or `xmm1` gives the two-register forms), and, for a function that tail-calls or
returns a call's result, the callee's kind. `fuse` keeps the same ledger in its manifest (`abi_risks`) and takes
`--strict-abi` too. `tests/test_abi_kinds.py` covers every kind with direct, tail and partial-read callers.

### 3.3 Faults that name themselves (S)

- `svm_lift_fault(kind, va, value)` replaces `__builtin_trap()` in switch defaults, the alloca guard and
  the missing-function bridge. It prints the kind and the guest VA, then aborts.
- The standalone diagnostics handler also logs breakpoints, and lists stack words that point into the
  host image, which still works when a frame has smashed its own return address.
- `sysvmatch.symbolize` turns a fault log plus the linker map into guest VA and shard path.

**Status: done.** `SVM_LIFT_FAULT` is `__builtin_trap()` unless `SVM_NAMED_FAULTS` is defined, so the sandbox and
third-party hosts need no extra symbol. Trap instructions and no-return tails are named too. The fault reporter
now exists for Linux as well as Windows.

### 3.4 Exceptions and non-local jumps (L)

With no original unwind tables mapped, guest C++ exceptions need native ones.

- Parse `.gcc_except_table` call-site tables for functions that have landing pads.
- Lift a covered call as `try { call } catch (svm::GuestException& e) { ...; goto landing_pad; }`.
  Cleanup pads become catch-all and rethrow.
- Shims: `__cxa_throw` throws `svm::GuestException`, `_Unwind_Resume` rethrows, and type matching walks
  the guest's own typeinfo objects.
- `setjmp`/`longjmp` already work through `returns_twice` bridges; add a test.
- Test: a synthetic ELF that throws across two frames, with a cleanup pad and a typed catch.

**Status: done for the Linux host** (`sysvmatch.eh_tables`, `runtime/include/svm_eh.hpp`). The lifter roots each
landing pad in the CFG and emits a covered call as `SVM_EH_TRY { call } SVM_EH_CATCH { ... goto landing_pad; }`
with the call site's actions inlined; a catch type is resolved at lift time to a typeinfo in the guest image or
to the slot the loader fills (a GOT entry for an imported typeinfo). Type matching compares names and walks
public bases, adjusting the object pointer (virtual bases included). `fuse` compiles units with landing pads, and
its support unit, with `-fexceptions`; the standalone loader sends the guest's `__cxa_*` and `_Unwind_Resume`
imports to the shims. `tests/test_exceptions.py` throws across two frames through a cleanup pad, catches by
derived class, base class and value, rethrows, and longjmps back into a lifted caller, in a plain and a
de-obfuscated build.

Not covered: landing pads outside the function's own range (GCC's `.cold` parts: those calls are not wrapped),
exception specifications (negative filters never match), derived-to-base conversion for pointer catches, host
exceptions (such as `std::bad_alloc` from the host's `operator new`) inside guest code, and `build_corpus`
(compiled without exceptions, so its landing pads stay dead code). De-obfuscation leaves functions with landing
pads raw: its check compiles without exceptions.

### 3.5 A standalone run in CI (M)

The four boot-found bugs would have been caught by any standalone run. CI should do one.

- `build_corpus` gets a host-ELF output mode next to COFF, so the fused corpus of the synthetic ELF links
  on Linux.
- The test maps the guest data with `svm_standalone_image.hpp` (mmap hooks), calls each entry point, and
  compares with the original shared object loaded normally.
- This also becomes the harness for 3.4.

**Status: done**, as a separate builder rather than a mode of `build_corpus`. `sysvmatch.fuse` writes
native ELF objects, and `sysvmatch.guest_bundle` writes a version 2 bundle (generic ELF: data regions,
standard dynamic relocations, imports by name, init/fini arrays). `svm_standalone_linux.hpp` is the host.
`tests/test_fuse_standalone.py` runs three libraries: the bare library, one linked with crt start files and a
stripped one. For each it lifts every function, fuses, compares every call with the original library loaded
through ctypes, and checks that no guest page is executable. The same tests force a lift fault and a memory
fault, symbolize both, and record coverage of a fused run.

The runs exposed indexer gaps on standard ELFs, now fixed. PLT stubs with FDEs were indexed as functions.
Functions without unwind info were missed: crt helpers, `DT_INIT`/`DT_FINI`, `.init_array` entries and call
targets in stripped files.

### 3.6 `build_corpus` as staged passes (M)

The script is about 1,900 lines with one long `main`. Split it into stages with a manifest between them:
collect, gate, supersede, reconcile arity, de-obfuscate, rewrite code pointers, emit dispatch, compile,
link. Each stage becomes unit-testable the way `reconcile_call_arity` is now, outputs become
deterministic, and rebuilds can skip unchanged stages by content hash. This is also the form the PE kit
can reuse.

**Status: done.** `build_corpus.main` is now a sequence of stage functions over one build context: collect,
scan, dispatch (the gates), supersede, pic, deobfuscate (which also reconciles arity and rewrites code
pointers), bridges, report, exports, compile and link. Each stage returns a value instead of setting locals, and
the pure ones (`bridge_text`, `exports_text`, `select_shards`, `scan_shards`, `collect_pic`) are tested on their
own in `tests/test_build_corpus.py`. Every stage records its counts and the SHA-256 of each file it wrote in
`<build>/build_manifest.json` (see FORMATS). Objects are rebuilt by content key (source, flags and PCH), not by
mtime, and generated sources are rewritten only when they change, so a rerun on the same inputs compiles
nothing. Before the split, every file the build generates was recorded in five modes (complete, complete
without de-obfuscation, complete with portable bridges, coverage and a static library, hybrid, and hybrid with
the diff tier and a static library); the staged build writes the same bytes in all five. CI runs a
`--compile-only` build of the lifted synthetic corpus twice and checks that the second run compiles nothing
and records the same manifest. `sysvmatch.fuse` (Linux host) was already built this way and shares the text
stages (`strip_superseded_defs`, `reconcile_call_arity`, `rewrite_code_ptrs`).

### 3.7 ARM64 complete corpus (M)

Lift the x86-64-only guard on `--complete`: portable missing-function bridge, portable `svm_fp_*`
exports, portable alloca zone. CI cross-compiles the synthetic corpus for `aarch64`.

**Status: done for building; not yet run on ARM64 hardware.** `build_corpus --complete --arch arm64` builds the
standalone corpus into `build_complete_arm64/`:
- its bridges are C++ tail calls, and a call to a function without a body traps with lift fault 4 and the
  function's address (portable x86-64 bridges in a standalone build now do the same instead of jumping into
  the image);
- the missing-function handler takes SysV arguments only on x86-64;
- `svm_fp_*` pointers and the alloca zone (`__builtin_alloca_with_align`) were already plain C++.

A standalone build that does not de-obfuscate in this run (`--no-deobfuscate`, or any ARM64 build without
earlier de-obfuscated shards to reuse) used to skip the text passes, so its shards kept image addresses for
functions. It now runs the same passes the de-obfuscation workers run into `decomp_text/`: superseded bodies
dropped, call sites widened, function addresses made native pointers. `$SYSVMATCH_ARM64_TARGET` picks the
triple (default `aarch64-pc-windows-msvc`).

CI installs the aarch64 C++ library headers and SIMDe, then builds the lifted synthetic corpus for
`aarch64-linux-gnu`. `tests/test_build_corpus.py` checks that every object is an AArch64 ELF object, that the
missing function's bridge traps and names it, and that each native pointer is defined. `fuse --portable` builds
the runtime's portable paths (SIMDe intrinsics, no inline assembly), the code an ARM64 build compiles, for this
host. `test_fuse_standalone` runs that host and gets the original library's answers.

Not done: running a corpus on an ARM64 machine or under emulation. The Linux host header and `fuse`'s PLT
trampolines are x86-64 assembly, so a native ARM64 Linux host needs AArch64 trampolines first. 3.8 covers
memory ordering.

### 3.8 Memory ordering on weakly ordered hosts (investigation)

Lifted code uses plain loads and stores. Guest code that relies on x86 total store ordering without a
`lock` prefix can misbehave on ARM64. First step: a report of functions that touch shared memory in
loops without locked instructions. A decision on an ordered-access mode follows from its size.

### Exit criteria

- CI builds and runs a standalone corpus, including a C++ exception test. **Met** (`test_fuse_standalone`,
  `test_exceptions`).
- The ABI risk ledger is empty for the synthetic corpus, and `--strict-abi` is on in CI. **Met**
  (`test_abi_kinds`, run by the Linux CI job).
- A forced fault in a test prints its guest VA.

---

## Phase 4: one core, two front ends

**Today.** The kits share ideas and nothing else:

| Component | `x64match` | `sysvmatch` |
|---|---|---|
| Lifter | 9,500 lines | 3,000 lines |
| Prover | 5,500 lines | 500 lines |
| Case synthesis | 12,500 lines | 2,500 lines |
| Ledger, indexer, sandbox | separate | separate |
| De-obfuscation, fusion, standalone | none | yes |

**Target shape.** A shared package, `liftcore`, with plug-ins:

- `ir` and the C++ printer (from 2.4);
- x86 semantics: instruction to IR, one flag model;
- ABI plug-ins: Win64 and SysV;
- container plug-ins: PE (unwind data, import table) and ELF (`eh_frame`, PLT/GOT);
- platform profiles for container quirks, selected in `target.json`. The console-specific relocation
  and import handling in `sysvmatch` moves into one;
- ledger, tiers, progress;
- de-obfuscation passes;
- corpus fusion with output plug-ins (COFF DLL, COFF static library, host ELF);
- one command-line entry point with a subcommand per stage.

**Order.** Each step keeps both end-to-end tests green.

1. **Ledger, tiers, progress (S).** Smallest, and phase 1.1 touches them anyway. **Done.** `liftcore/` holds
   the body kinds, both front ends' evidence kinds and their rank, the commit check (evidence, kill rate), the
   provenance columns, the `verified_ledger.json` writer and the body-kind by evidence matrix. `sysvmatch.ledger`,
   `sysvmatch.progress`, `x64match.ledger` and `x64match.progress` use it, so the PE ledger now records body kind,
   evidence, reference and rewrite group as well, and `x64match progress` prints the same matrix. Each kit finds
   `liftcore` next to it in a checkout; installed kits need `pip install -e liftcore`. The two ledgers keep their
   own address and binary-hash columns (`va`/`bin_sha256`, `rva`/`pe_sha256`).
2. **Clean up `x64match` (M).** Replace star imports with explicit ones; delete translator generations
   that nothing reaches. Measure reachability with coverage of the end-to-end test and of a larger
   private corpus before deleting anything. **Star imports: done.** The 19 star imports in eight modules are
   explicit imports of the names each module uses, traced to the module that defines them; the support
   modules' `__all__` lists are gone, and CI runs pyflakes on `x64match`. **Translator generations: not
   started.** It needs coverage of a larger private corpus, which CI does not have.
3. **Fusion for PE (M).** `decomp_kit` output goes through the staged `build_corpus` (3.6), and
   `dx12_port_kit/tools/gen_link_artifacts.py` consumes the same dispatch manifest. **Dispatch manifest: done.**
   `liftcore.dispatch` defines it (address, symbol, body kind or trap, rewrite group; the binary's SHA-256);
   `sysvmatch.build_corpus` writes `<build>/dispatch.json`, and `gen_link_artifacts.py --dispatch` routes each
   listed function to its body and every unlisted in-scope one to the trap, refusing a manifest for another
   binary. **`decomp_kit` through the staged build: not started.** `x64match` has no corpus build of its own yet
   (its lifter verifies and commits single functions); its build would write the same manifest.
4. **De-obfuscation for PE (M).** Needs the IR.
5. **Shared x86 semantics (L).** The riskiest step. Port the smaller SysV lifter first, run old and new
   side by side on both synthetic corpora and on a private corpus, and switch only when the output is
   object-identical.

---

## Phase 5: project hygiene

- **Licence (done).** MIT, except `dx12_port_kit/rust/` (see Decisions).
- **Credits (done).** `NOTICE` lists code kept under its own licence.
- **Target-independence check (done).** `tools/check_target_independence.py`, run by the CI job "Target
  independence": absolute user paths, hex constants that look like addresses and are not in the reviewed
  list `tools/known_constants.txt`, and names from a deny-list kept outside the repository (a CI secret).
- **Formats (done).** `sysv_decomp_kit/docs/FORMATS.md` documents the override manifest (with rewrite
  groups), recorded inputs, recovered symbols, callee summaries and de-obfuscation verdicts.
- **Contributing guide (done).** `CONTRIBUTING.md`: every test suite, the ground rules, how to add a pass.
- **Versioning (done).** Tags `vMAJOR.MINOR.PATCH` and `CHANGELOG.md`; `v0.1.0` is the first.

---

## Order of work

```
3.1 coverage, 3.3 faults        small, useful immediately
        |
1.1-1.2 ledger + override manifest
        |
1.5 linked verification ----> 1.3-1.4 groups + adapters ----> 1.6 parity ----> 1.7 recorded inputs
        |
3.5 standalone run in CI ----> 3.2 return kinds ----> 3.4 exceptions
        |
2.1-2.3 verify what ships, cheap proofs, pass framework
        |
2.4 IR ----> 2.5 passes, 2.6 symbol recovery
        |
3.6 staged build_corpus ----> phase 4
```


| Milestone | Contains | Done when |
|---|---|---|
| M1 | 3.1, 3.3, 1.1, 1.2 | a run reports what executed; overrides carry evidence in both build modes |
| M2 | 1.3 to 1.6, 3.5 | a synthetic subsystem is rewritten, proven and fused; CI runs a standalone corpus |
| M3 | 2.1 to 2.3, 3.2 | no unproven de-obfuscated body ships; ABI risk ledger empty on the synthetic corpus |
| M4 | 2.4 to 2.6, 1.7, 3.4 | passes run on the IR; recorded inputs drive parity; exceptions work standalone |
| M5 | 3.6, 3.7, phase 4 | the PE kit de-obfuscates and fuses through the shared core |

## Decisions

1. **Licence.** MIT for everything except `dx12_port_kit/rust/`, which stays GPL-3.0-or-later. The
   runtime headers are compiled into every build a user makes, so a copyleft licence there would bind
   their output; MIT is also compatible with GPLv2-only projects, which Apache-2.0 is not.
2. **Rewrite groups in hybrid builds.** Only whole groups with parity evidence are admitted. A group may
   hold a single function, which keeps the incremental path. `--allow-unproven-groups` admits the rest
   for development and marks the build as unverified in its report.
3. **Minimum Python.** 3.12, the oldest version CI runs. 3.10 reached end of life in October 2026.
4. **Shared core name.** `liftcore`. `x64match` and `sysvmatch` stay as the front-end packages and
   command names.
