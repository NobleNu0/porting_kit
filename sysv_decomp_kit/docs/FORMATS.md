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

## Override manifest (`shards/overrides/overrides.json`)

```json
{"version": 1,
 "bodies": [{"va": "0x00001190", "kind": "relift", "file": "relift_0001.cpp"},
            {"va": "0x000012e0", "kind": "rewrite", "group": "camera", "file": "camera.cpp"}]}
```

`kind` is `relift` (a lifted body made after a lifter fix) or `rewrite` (hand-written C++ behind the same entry
point). Each `file` is relative to `shards/overrides/` and must define `svm_va_<va>`; several entries may share a
file. Only rewrites take a `group`. Admitted bodies come before every shard stage, and the bodies they replace are
removed from the other shards.

| Build | Admitted |
|---|---|
| hybrid | proven re-lifts; rewrite groups whose every member is proven (`--allow-unproven-groups` admits the rest and reports them) |
| `--complete` | every body; unproven ones are reported |

A body is proven when the ledger has a passing row for its VA with a matching `src_sha256`, verified evidence, and
the matching `body_kind` (`rewritten` for rewrites, `lifted` or `deobfuscated` for re-lifts) and `rewrite_group`.
The build writes `reports/overrides.json` with what was admitted, admitted without proof, and rejected (and why).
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
