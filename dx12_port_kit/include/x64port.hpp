#pragma once
/*
 * x64port.hpp — Core runtime, image mirror, IAT, TLS, and CRT bridge contracts
 * for native Windows x64 C++20 ports (`x64port_native.exe`).
 */

#include <cstddef>
#include <cstdint>

extern "C" {
// Base of the contiguous zero-on-disk `.portimg` PE section emitted by `generated/port_image_section.s`.
extern uint8_t __x64m_rva_00000000[];

// Startup trampoline and tiny-patch tables emitted by `generated/port_trampolines.s`.
struct PortTrampolineEntry {
    uint32_t    rva;
    uint16_t    gap;
    uint8_t     kind;     // 0 = E9 rel32 (or thunk) jmp, 1 = inline raw bytes (<5 B gap)
    uint8_t     reserved;
    const void* target;
};

struct PortTinyPatchEntry {
    uint32_t rva;
    uint8_t  len;
    uint8_t  bytes[4];
    uint8_t  _pad[3];
};

extern const PortTrampolineEntry g_port_trampolines[];
extern const uint32_t            g_port_trampoline_count;
extern const PortTinyPatchEntry  g_port_tiny_patches[];
extern const uint32_t            g_port_tiny_patch_count;
}

struct PortSectionProtectionDesc {
    uint32_t rva;
    uint32_t size;
    uint32_t protect_mode; // 1 = RO (PAGE_READONLY), 2 = RW (PAGE_READWRITE), 3 = RX (PAGE_EXECUTE_READ)
};

struct PortIatEntry {
    uint32_t    iat_rva;
    const char* dll;
    const char* name;    // Empty string when imported by ordinal
    uint16_t    ordinal; // Non-zero when imported by ordinal
    uint8_t     flags;   // 0 = Win32 direct, 1 = Xbox/MW HAL, 2 = Win32 hooked
};

#pragma pack(push, 1)
struct PortImageDataHeader {
    char     magic[8];          // "X64PORT1"
    uint32_t version;           // 1
    uint32_t size_of_image;
    uint64_t orig_image_base;
    uint32_t entry_rva;
    uint32_t num_segments;
    uint32_t num_image_relocs;
    uint32_t num_tls_relocs;
    uint32_t tls_start_rva;
    uint32_t tls_size;
    uint32_t tls_index_rva;
    uint32_t reserved;
    uint8_t  pe_sha256[32];
    uint8_t  pad[40];
};
static_assert(sizeof(PortImageDataHeader) == 128, "PortImageDataHeader must be 128 bytes");

struct PortImageSegmentDesc {
    uint32_t dst_rva;
    uint32_t data_len;
    uint32_t file_offset;
    uint32_t flags; // 1 = RO, 2 = RW
};
#pragma pack(pop)

enum class PortBackendMode : uint32_t {
    Stage0OracleBridge  = 0, // Boot x64port_native.exe against an external HLE oracle (oracle_bridge.dll)
    Stage2NativeDx12    = 1, // Native PC D3D12 + D3D12MA + ReBAR + x64port_assets
};

struct PortRuntimeConfig {
    PortBackendMode mode               = PortBackendMode::Stage0OracleBridge;
    const char*     image_data_path    = "port_image_data.bin";
    const char*     title_exe_path     = "target.exe";
    const char*     data_dir           = ".\\port_data";
    const char*     cache_dir          = ".\\port_cache";
    uint32_t        console_profile    = 0;     // 0 = Series X (16 GB), 1 = Series S (12 GB)
    bool            enable_d3d12_debug = false;
    bool            prefer_dlss        = true;
    uint32_t        fps_cap            = 0;     // 0 = uncapped / VRR
};

namespace x64port {

extern volatile const char* g_boot_stage;
extern volatile uint32_t    g_crt_index;
extern volatile uint32_t    g_crt_target_rva;

// Set Win64 FTZ + DAZ + masked FP exceptions (`MXCSR |= 0x8900`) on current thread.
void install_thread_fp_env() noexcept;

// Load port_image_data.bin into __x64m_rva_00000000, emit trampolines, apply DIR64 + TLS relocs,
// patch IAT slots, bind native PE TLS template, and protect sections (RX/R/RW).
bool image_init(const PortRuntimeConfig& cfg) noexcept;

// Execute the target PE's `.CRT$XIA..XIZ` and `.CRT$XCA..XCZ` static constructors.
bool run_crt_initializers() noexcept;

// Resolve an Xbox/middleware HAL DLL import.
const void* resolve_hal_import(const char* dll, const char* name, uint16_t ordinal) noexcept;

// Resolve a hooked Win32 import (CreateThread FTZ/DAZ wrapper, LoadLibrary/GetModuleHandle broker, etc.).
const void* resolve_win32_hook(const char* dll, const char* name) noexcept;

// Standalone fallback resolvers for Bink2Scarlett.dll and XboxBvhBuilder.dll.
const void* resolve_bink2_import(const char* name) noexcept;
const void* resolve_bvh_builder_import(const char* mangled_name) noexcept;

// Stage 0 oracle_bridge.dll dynamic loader hooks.
bool        stage0_bridge_load_and_init(const PortRuntimeConfig& cfg) noexcept;
const void* stage0_bridge_resolve(const char* dll, const char* name_or_ord) noexcept;

} // namespace x64port
