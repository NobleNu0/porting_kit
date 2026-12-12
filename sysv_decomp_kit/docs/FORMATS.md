# Formats

## target.json

See the module docstring of [`sysvmatch/target.py`](../sysvmatch/target.py) and
[`target.example.json`](../target.example.json). Relative paths are resolved against the directory that
contains the file. Integers may be JSON numbers or hex strings.

## Corpus dispatch table (`svm_get_func_table`)

```c
struct FuncTableEntry { uint64_t va; uint32_t size; uint32_t flags; void* fn_ptr; };  // sorted by va
// flags & 1 (kFuncNoTextPatch): the function cannot be hot-patched in an original .text (hybrid hosts
// must reach it through relocation remapping or the table only).
```

Exports of the fused corpus (DLL or static library):

| Symbol | Purpose |
|---|---|
| `svm_decomp_init(image_base, teb_tls_offset)` | Set the guest image base used by `svm::va()` and the host TLS slot. |
| `svm_decomp_init_plt(table, count)` | Fill `g_svm_plt_dispatch[]` with import implementations in `plt_csv` row order. |
| `svm_decomp_init_hooks(table, count)` | Fill `g_svm_hook_dispatch[]` (order of `native_hook_rvas`); null entries fall back to the lifted body. |
| `svm_get_func_table(&count)` | The table above. |
| `svm_lookup_func(rva)` | Binary search of the table. |

## Guest data bundle (`svm_guest_data.bin`, version 1)

Little-endian. The 184-byte header is followed by 16-byte-aligned payloads at the offsets it records.

| Field | Type | Meaning |
|---|---|---|
| `magic` | `char[4]` | `"SVGD"` |
| `version` | `u32` | `1` |
| `default_image_base` | `u64` | Address the image must be mapped at. |
| `mapped_size` | `u64` | Highest PT_LOAD end, 64 KiB aligned. |
| `rodata_va`, `rodata_size`, `rodata_file_off` | `u32, u32, u64` | Read-only data after `code_end`. |
| `rw_va`, `rw_filesz`, `rw_memsz`, `tls_memsz`, `rw_file_off` | `u32 x4, u64` | Writable PT_LOAD (file part; the rest up to `memsz` is zero) and the PT_TLS size. |
| `ctors_end_va`, `ctors_sentinel_va`, `ctors_count`, `dtors_list_va` | `u32 x4` | `.ctors` walked backward from `ctors_end_va` to the `-1` sentinel; zero-terminated `.dtors` list. |
| `fini_flag_va`, `main_rva`, `code_end_va`, `flags` | `u32 x4` | |
| `jt_slice_count`, `rel_relative_count`, `rel_r64_count`, `tls_got_count` | `u32 x4` | Record counts. |
| `jt_table_file_off`, `jt_data_file_off`, `rel_relative_file_off`, `rel_r64_file_off`, `tls_got_file_off` | `u64 x5` | Payload offsets. |
| `image_sha256` | `u8[32]` | SHA-256 of the source ELF. |

Records:

```c
struct JumpTableSlice { uint32_t va, size, data_off, reserved; };   // bytes at jt_data_file_off + data_off
struct RelRelative    { uint32_t r_off; int32_t r_add; };           // *(u64*)(base + r_off) = base + r_add
struct RelR64         { uint32_t r_off; uint16_t sym_idx, reserved; int32_t r_add; };  // host symbol + r_add
struct TlsGotSlot     { uint32_t slot_va; int32_t orig_tpoff; };    // initial-exec TLS offset to remap
```

`runtime/include/svm_standalone_image.hpp` loads the bundle. Import GOT slots (GLOB_DAT / JUMP_SLOT) are
not in the bundle: the host binds them through `StandalonePlatform::bind_imports`.

## Guest data bundle, version 2 (any SysV x86-64 ELF)

Written by `sysvmatch.guest_bundle`, loaded by the same `StandaloneImage::load` (it dispatches on `version`).
Version 1 describes one PS4-shaped image; version 2 describes a standard ELF: every non-executable PT_LOAD is a
data region, and the dynamic relocations are RELATIVE records or imports by name. Little-endian; a 152-byte
header, then 16-byte-aligned payloads.

| Field | Type | Meaning |
|---|---|---|
| `magic`, `version` | `char[4]`, `u32` | `"SVGD"`, `2` |
| `default_image_base`, `mapped_size` | `u64, u64` | Map address; highest PT_LOAD end, 64 KiB aligned. |
| `region_count`, `relative_count`, `import_count`, `jt_slice_count` | `u32 x4` | Record counts. |
| `init_array_va`, `init_array_count`, `fini_array_va`, `fini_array_count` | `u32 x4` | `DT_INIT_ARRAY` / `DT_FINI_ARRAY`. |
| `init_func_va`, `fini_func_va` | `u32 x2` | `DT_INIT` / `DT_FINI` (0: none). |
| `code_lo`, `code_hi` | `u32 x2` | Executable range. Never mapped, except jump-table slices. |
| `regions_off`, `relative_off`, `imports_off`, `jt_table_off`, `jt_data_off`, `strings_off` | `u64 x6` | Payload offsets. |
| `image_sha256` | `u8[32]` | SHA-256 of the source ELF. |

Records:

```c
struct DataRegion  { uint32_t va, filesz, memsz, prot; uint64_t file_off; };  // prot: 1 read, 2 write
struct RelRelative { uint32_t r_off, r_add; };            // *(u64*)(base + r_off) = base + r_add
struct ImportSlot  { uint32_t slot_va, name_off; int32_t addend; uint16_t type, flags; };  // flags: 1 weak
struct JumpTableSlice { uint32_t va, size, data_off, reserved; };
```

- RELATIVE records come from `R_X86_64_RELATIVE`, `DT_RELR`, and `R_X86_64_64` / `GLOB_DAT` / `JUMP_SLOT`
  against symbols the image defines. Relocations against undefined symbols become imports, resolved by
  `StandalonePlatform::resolve_import(name, weak)`; an unresolved weak import is 0. Imports bind eagerly.
- Guest TLS (`PT_TLS`) is rejected for now.
- After `attach_func_table`, every RELATIVE slot that pointed into `[code_lo, code_hi)` points at the corpus'
  native function. `unresolved_code_relocs` lists the ones that have none. `run_init_array` runs `DT_INIT`
  and then `.init_array`. It refuses to run anything if one entry has no native function. `run_fini_array`
  runs `.fini_array` in reverse and then `DT_FINI`.
- No page of the image is executable. Read-only regions are read-only, and writable regions are read-write.
  Where the two share a page, it is read-write.

`runtime/include/svm_standalone_linux.hpp` is a Linux host for it. It maps the image with
`MAP_FIXED_NOREPLACE`, resolves imports with `dlsym` and installs the fault reporter.

## Fusion manifest (`build_host/fuse_manifest.json`)

Written by `sysvmatch.fuse` after every run and read by the next one:

- `files`: the shard files in collection order.
- `defined`: the number of functions with a body.
- `missing`: called functions without a body. Each gets a stub that raises lift fault 4.
- `plt_trampolines`: PLT stub VA mapped to the GOT slot it jumps through.
- `transform`: definitions dropped and call sites widened.
- `overrides`: the admission report.
- `objects`: per object, the SHA-256 of its source text and its flags. An object whose entry matches is not
  rebuilt; `rebuilt_objects` counts the ones that were.
- `deobfuscation`: `tier` (`off`, `obj` or `diff`); `pass`, `fail` and `unproven` counts; `by_evidence` (evidence
  kind to count); `quarantined` (pass name to the number of functions it was disabled for); `functions`, the
  verdicts that are not a clean pass.
- `abi_risks`: `functions`, `kinds` (reason prefix to count) and `by_function` (VA to reasons): definitions whose
  return type disagrees with the ABI index (`abi_ret:<kind>!=<type>`) or with a call site's declaration
  (`caller_ret:[<declared>]!=<type>`). `--strict-abi` fails when it is not empty.
- `record`: `functions` (recorded with `--record`), `noted` (their direct callees, wrapped so a record lists the
  calls it made) and `dir` (the build's default trace directory).

`link_args.rsp` holds one `-Wl,--defsym=__svm_va_X=svm_va_X` per called function that has a body.

## Build manifest (`<build>/build_manifest.json`)

Written by `sysvmatch.build_corpus` into its build directory (`build_win/`, `build_complete/`, `build_arm64/`
or `build_complete_arm64/`) as each stage ends, so a failed build shows the last stage that finished. `stages` lists them in
order: `collect`, `scan`, `dispatch`, `supersede`, `pic`, `deobfuscate`, `bridges`, `report` (de-obfuscating
builds only), `exports`, `compile` and `link` (not with `--compile-only`). Each has:

- `name`;
- `counts`: what the stage decided, such as `dispatch.entries` and the gate counts, `deobfuscate.deobf_pass`,
  or `compile.units` and `compile.rebuilt`;
- `outputs`: each file the stage wrote, relative to the work directory, with its SHA-256;
- `seconds`.

Apart from `seconds` and `compile.rebuilt`, two builds of the same inputs write the same manifest. Each object
has a `<obj>.key` file next to it holding the SHA-256 of its source, its flags and the precompiled header it
includes; an object whose key matches is not compiled again, and generated sources are rewritten only when their
text changes.

## Dispatch manifest (`<build>/dispatch.json`)

Written by the `bridges` stage: which native symbol stands in for each function of the original binary. The
format is `liftcore.dispatch` (shared with the PE kit; `dx12_port_kit/tools/gen_link_artifacts.py --dispatch`
reads it):

```json
{"version": 1, "binary_sha256": "<sha256 of the ELF>", "arch": "x86_64", "deobfuscated": true,
 "functions": [
 {"addr": "0x00001000", "symbol": "svm_va_00001000", "body": "lifted"},
 {"addr": "0x000012e0", "symbol": "camera_update", "body": "rewritten", "group": "camera"},
 {"addr": "0x00001400", "symbol": "", "body": "trap"}
 ]}
```

Every dispatch table entry is listed (`lifted`, or `rewritten` for a manifest-listed rewrite body). A standalone
build also lists each called function it has no body for as a `trap`; a hybrid build runs those in the original
image and does not list them. Entries are sorted and unique; the file is rewritten only when its text changes.

## De-obfuscation verdicts (`deobf_verdicts.json`)

Written next to the build output by `fuse --deobfuscate` (`build_host/`) and `build_corpus` (its build directory),
and read by the next run, so a rebuild checks only changed bodies. Each key is a SHA-256 over the pass set and its
versions, the check tier, the raw function unit and one de-obfuscated variant of it; each value is that check's
result:

| Field | Meaning |
|---|---|
| `status` | `pass`, `fail` (the variant behaved differently from the raw body) or `unproven` (no evidence either way) |
| `evidence` | for `pass`: `obj_identical` (raw and variant compile to the same code, relocations normalized) or `diff_sysv` (differential execution) |
| `reason` | for `fail` and `unproven`: why |

A function whose full pass set fails is checked again with passes added one at a time, in pipeline order, keeping
each that still passes; the rest are quarantined for that function. With no passing variant the raw body ships.
The per-function outcome (`status`, `evidence`, `quarantined`, `applied` passes) is in the fusion manifest's
`deobfuscation.functions`. `build_corpus` adds `deobf_verify`, `deobf_pass`, `deobf_fail`, `deobf_unproven`,
`deobf_quarantined` and `deobf_not_shipped` to its corpus report.

## Callee summaries (`callee_summaries.json`)

Written by `build_corpus --deobfuscate` to its build directory before the shards are de-obfuscated (`fuse`
computes the same thing in memory). One key per lifted function, `"0x<va>"`, whose value maps each lifted
parameter it may read (`rdi`..`r9`, `a_stk<k>`, `a_xmm<k>`; `deobfuscate.callee_summaries`, a least fixpoint
over the call graph) to its kind (`deobfuscate.typed_summaries`): `ptr`, `int`, `f32`, `f64`, `vec` or `stk`.
`param_recovery` passes a zero for every other argument at direct calls to that function, and `call_arg_types`
marks the rest with their kinds. Functions with a runtime hook are left out, so their calls keep every argument.
A list of parameter names (an older file) is read as parameters without kinds.

## Recovered symbols (`recovered_symbols.json`)

Written by `sysvmatch.recover_symbols` (the target's `recovered_symbols` path, else `<work_dir>/recovered_symbols.json`)
and read by de-obfuscation for symbol comments and field annotations. A file written by hand or by another tool
needs only `functions` and `struct_layouts`.

| Key | Content |
|---|---|
| `version` | 1 |
| `classes` | class name to `typeinfo` (VA), `kind` (`class`, `si`, `vmi`), `bases` (`name`, `offset`, `virtual`) and `vtables` (`address_point`, `offset_to_top`, `slots`: function VAs, `null` for pure virtual) |
| `functions` | function VA to `symbol`, `role`, `source`, and for class members `class_name` and (vtable functions) `slot` |
| `struct_layouts` | class name to fields: `offset`, `size` (widest access) and `kind` (`vptr`, `i8`..`i64`, `f32`, `f64`, `v128`) |
| `strings` | function VA to up to eight strings it references |

Roles: `vtable_slot` (a virtual function, named `Class::vfunc_<slot>` for the class that defines it), `dtor` (the
complete and deleting destructors), `ctor` (stores its class's vtable through `this`), `thunk` (a secondary-vtable
entry), `string_hint` (named by a `__PRETTY_FUNCTION__`-style string), `symbol` (a name the image still has).
Sources: `rtti`, `rtti+string`, `vtable_store`, `string`, `symtab`.

## Recorded inputs (`traces/<group>/<va>.jsonl`)

Written by a host built with `sysvmatch.fuse --record VA` (`runtime/include/svm_trace.hpp`), one JSON object per
line for each call of a recorded function, at most `$SVM_TRACE_LIMIT` (default 256) per function. Traces come from
running a real target, so they live in that target's work tree, never in this repository. `$SVM_TRACE_DIR` picks
the directory at run time; verification reads every group under `<work>/traces/`.

| Key | Value |
|---|---|
| `va` | the function (`0x...`) |
| `image_base` | where the recording host mapped the guest image |
| `regs` | `rdi` to `r9` on entry (`0x...`) |
| `stack` | the stack argument slots on entry |
| `xmm` | `xmm0` to `xmm7` on entry, 16 bytes each in hex |
| `mem` | snapshots `{addr, hex}` of what the integer arguments point to, and of what 8-byte-aligned words in those snapshots point to (two levels, at most 16 snapshots; 64 bytes each, or `this`'s size from `struct_layouts`). Snapshots may overlap |
| `ret` | `{kind: "i64", rax}`, `{kind: "xmm", xmm0}`, `{kind: "i128", rax, rdx}`, `{kind: "xmm2", xmm0, xmm1}` or `{kind: "void"}` |
| `calls` | the wrapped functions the call entered directly, in order |

Native function pointers in `regs`, `stack` and `mem` are written as the guest addresses they stand for
(`image_base + VA`). `sysvmatch.traces` turns a record into a sandbox case: snapshots move into the sandbox heap,
and every aligned word that pointed into a snapshot or into the recording host's image is rewritten to match.

## ABI signatures (`abi_signatures.json`)

Written by `sysvmatch.abi_index`. `sigs` maps a function VA (`0x...`) to its non-default facts: `r`, the return
kind (`xmm`, `xmm2` or `i128`; a function not listed returns in `rax`), `in_s`/`out_s` (stack argument slots
beyond four) and `lock`. The kind comes from the function's own returns, the registers its callers read after the
call, and, for a function that tail-calls or returns a call's result, its callee's kind. With the file present the
lifter uses it for every definition and call site, so they agree; `complete_abi_risks.json` and the fusion
manifest's `abi_risks` list what still disagrees.

## Verification ledger (`verification_ledger` table, `verified_ledger.json`)

One row per function that has evidence. Besides the verifier's own fields (`tier`, `kill_rate`, `test_count`,
`src_file`, `src_sha256`, `bin_sha256`, `compiler_flags`, `max_ulp`, `verified_at`), each row records what the body
is and why it is trusted. `sysvmatch.ledger.ensure_ledger_schema` adds these columns to an older database.

| Column | Values |
|---|---|
| `body_kind` | `lifted`, `deobfuscated`, `rewritten` |
| `evidence` | `diff_sysv`, `diff_sysv_linked`, `smt_bin_equiv`, `obj_identical`, `parity`, `parity_recorded` |
| `reference` | What the body was compared with: `original`, or the SHA-256 of the body it replaced. |
| `rewrite_group` | Rewrite group name; empty for single functions. |

Every evidence kind except `obj_identical` (an object-code comparison, no test cases) must come with a mutation
kill rate of at least 0.85. `src_sha256` is the hash of the exact file the evidence is for; an override body is
admitted only when the hash of its file matches. `python -m sysvmatch.progress` prints the body-kind by evidence
matrix.

The vocabulary, the provenance columns, the JSON writer and the matrix live in `liftcore` (`tiers`, `ledger`,
`progress`), which the PE kit uses too: its ledger (`rva`, `pe_sha256`) carries the same four columns, with
`diff_win64`, `diff_win64_linked` or `smt_bin_equiv` as evidence. `verified_ledger.json` is sorted by address and
written atomically; above 500 rows it holds one row per line.

## Override manifest (`shards/overrides/overrides.json`)

```json
{"version": 1,
 "bodies": [{"va": "0x00001190", "kind": "relift", "file": "relift_0001.cpp"},
            {"va": "0x000012e0", "kind": "rewrite", "group": "camera", "file": "camera.cpp",
             "proto": "float(const Camera*, int32_t)"}],
 "groups": {"camera": {"absorbed": ["0x00001300"]}}}
```

`kind` is `relift` (a lifted body made after a lifter fix) or `rewrite` (hand-written C++ behind the same entry
point). Each `file` is relative to `shards/overrides/` and must define `svm_va_<va>`, either explicitly or with an
`SVM_REWRITE(<8 hex digits>, fn)` / `SVM_REWRITE_N(<va>, fn, <4..8 stack slots>)` line on its own; several entries
may share a file. Only rewrites take a `group`. Admitted bodies come before every shard stage, and the bodies they
replace are removed from the other shards.

`proto` is the natural signature behind the adapter. The builders use its return type when they write
`SVM_REWRITE` lines out as explicit definitions, and a mismatch with `fn`'s signature is a compile error. Parity
compares the return at that width (`int32_t` compares `eax`, `void` compares nothing). Without it, the lifted
signature returns `uint64_t` and parity compares all of `rax`.

A group's bodies are its boundary: they keep their addresses. `groups.<name>.absorbed` lists functions the rewrite
replaces without keeping them callable. They leave the corpus. The manifest is rejected when:
- a group has no bodies;
- an absorbed VA also has a body;
- a VA is absorbed into two groups.

The build fails with `GroupNotClosed`, naming each referrer, when a body it ships (outside the group and not
itself replaced) calls an absorbed function or takes its address, or a RELATIVE data relocation points at one.

| Build | Admitted |
|---|---|
| hybrid | proven re-lifts; rewrite groups whose every member is proven (`--allow-unproven-groups` admits the rest and reports them) |
| `--complete` | every body; unproven ones are reported |

A body is proven when the ledger has a passing row for its VA with a matching `src_sha256`, verified evidence, and
the matching `body_kind` (`rewritten` for rewrites, `lifted` or `deobfuscated` for re-lifts) and `rewrite_group`.
The build writes `reports/overrides.json` with what was admitted, admitted without proof, rejected (and why), and
each admitted group's boundary and absorbed VAs.
`shards/complete_overrides/` remains a `--complete`-only shorthand for unlisted re-lifts.

## Lift faults

Lifted code calls `SVM_LIFT_FAULT(kind, guest_va, value)` where the original would crash or control reaches
something the lift cannot follow. Without `SVM_NAMED_FAULTS` (the sandbox, plain builds) it is `__builtin_trap()`.
Corpus builds define it and link `svm_fault.hpp`'s handler, which runs `g_svm_fault_hook` if set, prints one line
and aborts:

```
[svm] lift fault: <kind> at guest 0x<guest_va> (value 0x<value>)
```

| Kind | Name | `guest_va` | `value` |
|---|---|---|---|
| 1 | `SVM_FAULT_TRAP_INSN` | the `int3` / `ud2` / `int n` | 0 |
| 2 | `SVM_FAULT_SWITCH` | the table `jmp` | target RVA that matched no case |
| 3 | `SVM_FAULT_ALLOCA` | the `mov rsp, reg` | the new `rsp` |
| 4 | `SVM_FAULT_MISSING_FN` | the callee with no C++ body | 0 |
| 5 | `SVM_FAULT_NORETURN` | the function | 0 |

The standalone fault reporter (`install_fault_reporter` in `svm_standalone_image.hpp`, Linux and Windows) adds:

```
[standalone] FATAL: <what> at pc 0x<pc> (guest rva 0x<rva> | native 0x<link address>), address 0x<a> (guest rva 0x<rva>)
[standalone] stack +0x<offset>: native 0x<link address>
```

Native addresses are link-time addresses (runtime address minus the host's load bias). `python -m sysvmatch.symbolize
<log> --map <ld.lld map> | --binary <host>` names the guest function, its shard and ledger entry for each address.

## Live coverage

A corpus built with `--coverage` gives every lifted function one SanitizerCoverage flag (`-fsanitize-coverage=func,
inline-bool-flag,pc-table -fno-inline-functions`). At exit it writes the guest VA of each function that ran to
`$SVM_COVERAGE_OUT` (default `svm_live_coverage.txt`):

```
# svm coverage v1
0x00001190
0x000012e0
# unmapped 0
```

`python -m sysvmatch.coverage merge run*.txt` merges runs into `reports/live_coverage.json`:

```json
{"version": 1, "runs": 2, "functions": {"0x00001190": 2, "0x000012e0": 1}}
```

`batch_runner --coverage` and `lift_complete --coverage` put executed functions first.
