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
