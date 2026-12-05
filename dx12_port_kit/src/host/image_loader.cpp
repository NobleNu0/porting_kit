/*
 * image_loader.cpp — Startup reconstruction of a target PE's contiguous virtual image
 * inside `.portimg` (`__x64m_rva_00000000`).
 *
 * Startup sequence executed before any lifted `decomp/` code runs:
 *   1. Open `port_image_data.bin`, verify `X64PORT1` magic + PE SHA-256.
 *   2. Copy PE headers, `.rdata`, `.data`, `.pdata`, `.tls`, etc. into `__x64m_rva_00000000 + dst_rva`.
 *   3. Emit `.text` trampolines (`E9 rel32`) and tiny (<5 B) inline patches.
 *   4. Apply all image `DIR64` base relocations:
 *        `*(uint64_t*)(base + rva) += (uintptr_t)base - orig_image_base;`
 *   5. Initialize native Win64 PE TLS (`__declspec(thread)`) and bind `_tls_index` when present.
 *   6. Patch all IAT slots inside `.rdata`.
 *   7. Apply section page protections from `kPortSectionProtections[]` and flush instruction cache.
 */

#include "x64port.hpp"
#include "crt_init_tables.inc"
#include "iat_table.inc"
#include "tls_template.inc"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <immintrin.h>

extern "C" {
extern uint32_t _tls_index;
}

// Native PE `.tls` storage sized to match the target binary's block 0.
static constexpr size_t kTlsAllocBytes = (kPortTlsSize > 0u) ? kPortTlsSize : 64u;
alignas(64) __declspec(thread) uint8_t g_port_native_tls_block[kTlsAllocBytes]{};

#endif // _WIN32

namespace {

PortRuntimeConfig g_cfg{};

#ifdef _WIN32
alignas(64) uint8_t g_port_tls_template[kTlsAllocBytes]{};
bool g_port_tls_template_ready = false;

void NTAPI x64port_pe_tls_callback(PVOID /*hModule*/, DWORD reason, PVOID /*reserved*/) noexcept {
    if (reason == DLL_THREAD_ATTACH && g_port_tls_template_ready && kPortTlsSize > 0u) {
        uint8_t** tls_ptrs = nullptr;
        asm("movq %%gs:0x58, %0" : "=r"(tls_ptrs));
        if (tls_ptrs && tls_ptrs[_tls_index]) {
            std::memcpy(tls_ptrs[_tls_index], g_port_tls_template, kPortTlsSize);
        }
        x64port::install_thread_fp_env();
    }
}

using VictoryBridgeInitFn    = int32_t (*)(size_t, const char*, const char*, const char*, uint32_t);
using VictoryBridgeResolveFn = const void* (*)(const char*, const char*);

HMODULE                g_bridge_mod     = nullptr;
VictoryBridgeInitFn    g_bridge_init    = nullptr;
VictoryBridgeResolveFn g_bridge_resolve = nullptr;

const void* resolve_win32_direct(const char* dll, const char* name, uint16_t ordinal) noexcept {
    HMODULE mod = GetModuleHandleA(dll);
    if (!mod) {
        mod = LoadLibraryA(dll);
    }
    if (!mod) {
        std::fprintf(stderr, "[x64port_image] ERROR: failed to load Win32 DLL '%s' (err=%lu)\n",
                     dll, GetLastError());
        return nullptr;
    }
    const char* proc_arg = (ordinal != 0) ? MAKEINTRESOURCEA(ordinal) : name;
    FARPROC fn = GetProcAddress(mod, proc_arg);
    if (!fn) {
        std::fprintf(stderr, "[x64port_image] ERROR: missing export %s!%s (#%u)\n",
                     dll, name ? name : "", ordinal);
    }
    return reinterpret_cast<const void*>(fn);
}

struct PortThreadStartThunk {
    LPTHREAD_START_ROUTINE user_proc;
    LPVOID                 user_param;
};

DWORD WINAPI port_thread_trampoline(LPVOID raw) noexcept {
    auto* thunk = static_cast<PortThreadStartThunk*>(raw);
    LPTHREAD_START_ROUTINE proc  = thunk->user_proc;
    LPVOID                 param = thunk->user_param;
    delete thunk;

    if (g_port_tls_template_ready && kPortTlsSize > 0u) {
        uint8_t** tls_ptrs = nullptr;
        asm("movq %%gs:0x58, %0" : "=r"(tls_ptrs));
        if (tls_ptrs && tls_ptrs[_tls_index]) {
            std::memcpy(tls_ptrs[_tls_index], g_port_tls_template, kPortTlsSize);
        }
    }
    x64port::install_thread_fp_env();
    return proc(param);
}

HANDLE WINAPI port_hook_CreateThread(
    LPSECURITY_ATTRIBUTES  lpThreadAttributes,
    SIZE_T                 dwStackSize,
    LPTHREAD_START_ROUTINE lpStartAddress,
    LPVOID                 lpParameter,
    DWORD                  dwCreationFlags,
    LPDWORD                lpThreadId) noexcept {
    if (!lpStartAddress) {
        return CreateThread(lpThreadAttributes, dwStackSize, lpStartAddress, lpParameter, dwCreationFlags, lpThreadId);
    }
    auto* thunk = new PortThreadStartThunk{ lpStartAddress, lpParameter };
    HANDLE h = CreateThread(
        lpThreadAttributes,
        dwStackSize,
        &port_thread_trampoline,
        thunk,
        dwCreationFlags,
        lpThreadId);
    if (!h) {
        delete thunk;
    }
    return h;
}

HMODULE WINAPI port_hook_GetModuleHandleA(LPCSTR lpModuleName) noexcept {
    if (!lpModuleName) {
        return reinterpret_cast<HMODULE>(__x64m_rva_00000000);
    }
    if (g_cfg.mode == PortBackendMode::Stage0VictoryBridge) {
        if (const void* fn = x64port::stage0_bridge_resolve("kernelbase.dll", "GetModuleHandleA")) {
            return reinterpret_cast<decltype(&GetModuleHandleA)>(const_cast<void*>(fn))(lpModuleName);
        }
    }
    return GetModuleHandleA(lpModuleName);
}

HMODULE WINAPI port_hook_GetModuleHandleW(LPCWSTR lpModuleName) noexcept {
    if (!lpModuleName) {
        return reinterpret_cast<HMODULE>(__x64m_rva_00000000);
    }
    if (g_cfg.mode == PortBackendMode::Stage0VictoryBridge) {
        if (const void* fn = x64port::stage0_bridge_resolve("kernelbase.dll", "GetModuleHandleW")) {
            return reinterpret_cast<decltype(&GetModuleHandleW)>(const_cast<void*>(fn))(lpModuleName);
        }
    }
    return GetModuleHandleW(lpModuleName);
}

FARPROC WINAPI port_hook_GetProcAddress(HMODULE hModule, LPCSTR lpProcName) noexcept {
    if (kPortXMemHooksRva != 0u &&
        hModule == reinterpret_cast<HMODULE>(__x64m_rva_00000000) &&
        lpProcName &&
        reinterpret_cast<uintptr_t>(lpProcName) > 0xFFFFull) {
        if (std::strcmp(lpProcName, "__XMemAllocationHooks__") == 0) {
            return reinterpret_cast<FARPROC>(__x64m_rva_00000000 + kPortXMemHooksRva);
        }
    }
    if (g_cfg.mode == PortBackendMode::Stage0VictoryBridge) {
        if (const void* fn = x64port::stage0_bridge_resolve("kernelbase.dll", "GetProcAddress")) {
            return reinterpret_cast<decltype(&GetProcAddress)>(const_cast<void*>(fn))(hModule, lpProcName);
        }
    }
    return GetProcAddress(hModule, lpProcName);
}

uint32_t WINAPI port_hook_RegisterAppNotify(void* /*cb*/, void* /*ctx*/, void** out_handle) noexcept {
    if (out_handle) *out_handle = reinterpret_cast<void*>(1);
    return 0; // ERROR_SUCCESS
}

void WINAPI port_hook_UnregisterAppNotify(void* /*handle*/) noexcept {}

bool emit_rel32_jmp(uint8_t* src, const void* dst) noexcept {
    const intptr_t src_next = reinterpret_cast<intptr_t>(src + 5);
    const intptr_t dst_addr = reinterpret_cast<intptr_t>(dst);
    const intptr_t delta    = dst_addr - src_next;
    if (delta < INT32_MIN || delta > INT32_MAX) {
        return false;
    }
    src[0] = 0xE9u;
    const int32_t rel = static_cast<int32_t>(delta);
    std::memcpy(src + 1, &rel, sizeof(rel));
    return true;
}

DWORD to_win32_protect(uint32_t mode) noexcept {
    switch (mode) {
        case 1: return PAGE_READONLY;
        case 3: return PAGE_EXECUTE_READ;
        default: return PAGE_READWRITE;
    }
}

#endif // _WIN32

} // namespace

#ifdef _WIN32
extern "C" {
#pragma comment(linker, "/INCLUDE:_tls_used")
#pragma comment(linker, "/INCLUDE:p_x64port_pe_tls_callback")
#pragma comment(linker, "/EXPORT:__XMemAllocationHooks__,DATA")
__attribute__((section(".CRT$XLB"), used))
extern const PIMAGE_TLS_CALLBACK p_x64port_pe_tls_callback = &x64port_pe_tls_callback;
}
#endif // _WIN32

namespace x64port {

volatile const char* g_boot_stage     = "startup";
volatile uint32_t    g_crt_index      = 0;
volatile uint32_t    g_crt_target_rva = 0;

void install_thread_fp_env() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    // Match Win64-MSVC FTZ (0x8000) | DAZ (0x0040) | masked (0x1F80) -> MXCSR |= 0x8940.
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8940u);
#endif
}

bool stage0_bridge_load_and_init(const PortRuntimeConfig& cfg) noexcept {
#ifdef _WIN32
    g_bridge_mod = LoadLibraryA("victory_bridge.dll");
    if (!g_bridge_mod) {
        std::fprintf(stderr, "[x64port_image] ERROR: cannot load victory_bridge.dll (err=%lu).\n"
                             "  Build victory_bridge_crate inside VIctory-Hydra and copy victory_bridge.dll beside x64port_native.exe.\n",
                     GetLastError());
        return false;
    }
    g_bridge_init    = reinterpret_cast<VictoryBridgeInitFn>(GetProcAddress(g_bridge_mod, "victory_bridge_init"));
    g_bridge_resolve = reinterpret_cast<VictoryBridgeResolveFn>(GetProcAddress(g_bridge_mod, "victory_bridge_resolve"));
    if (!g_bridge_init || !g_bridge_resolve) {
        std::fprintf(stderr, "[x64port_image] ERROR: victory_bridge.dll missing required exports.\n");
        return false;
    }
    const int32_t rc = g_bridge_init(
        reinterpret_cast<size_t>(__x64m_rva_00000000),
        cfg.title_exe_path,
        cfg.data_dir,
        cfg.cache_dir,
        cfg.console_profile);
    if (rc != 0) {
        std::fprintf(stderr, "[x64port_image] ERROR: victory_bridge_init returned %d\n", rc);
        return false;
    }
    return true;
#else
    (void)cfg;
    return false;
#endif
}

const void* stage0_bridge_resolve(const char* dll, const char* name_or_ord) noexcept {
#ifdef _WIN32
    return g_bridge_resolve ? g_bridge_resolve(dll, name_or_ord) : nullptr;
#else
    (void)dll;
    (void)name_or_ord;
    return nullptr;
#endif
}

const void* resolve_hal_import(const char* dll, const char* name, uint16_t ordinal) noexcept {
    char ord_buf[16]{};
    const char* sym = name;
    if (ordinal != 0) {
        std::snprintf(ord_buf, sizeof(ord_buf), "#%u", static_cast<unsigned>(ordinal));
        sym = ord_buf;
    }

    if (g_cfg.mode == PortBackendMode::Stage0VictoryBridge) {
        if (const void* fn = stage0_bridge_resolve(dll, sym)) {
            return fn;
        }
    }

    if (std::strcmp(dll, "Bink2Scarlett.dll") == 0) {
        return resolve_bink2_import(sym);
    }
    if (std::strcmp(dll, "XboxBvhBuilder.dll") == 0) {
        return resolve_bvh_builder_import(sym);
    }

    std::fprintf(stderr, "[x64port_image] WARN: unresolved HAL import %s!%s\n", dll, sym);
    return nullptr;
}

const void* resolve_win32_hook(const char* dll, const char* name) noexcept {
#ifdef _WIN32
    if (std::strcmp(name, "CreateThread") == 0) {
        return reinterpret_cast<const void*>(&port_hook_CreateThread);
    }
    if (std::strcmp(name, "GetModuleHandleA") == 0) {
        return reinterpret_cast<const void*>(&port_hook_GetModuleHandleA);
    }
    if (std::strcmp(name, "GetModuleHandleW") == 0) {
        return reinterpret_cast<const void*>(&port_hook_GetModuleHandleW);
    }
    if (std::strcmp(name, "GetProcAddress") == 0) {
        return reinterpret_cast<const void*>(&port_hook_GetProcAddress);
    }
    if (std::strcmp(name, "RegisterAppStateChangeNotification") == 0 ||
        std::strcmp(name, "RegisterAppConstrainedChangeNotification") == 0) {
        return reinterpret_cast<const void*>(&port_hook_RegisterAppNotify);
    }
    if (std::strcmp(name, "UnregisterAppStateChangeNotification") == 0 ||
        std::strcmp(name, "UnregisterAppConstrainedChangeNotification") == 0) {
        return reinterpret_cast<const void*>(&port_hook_UnregisterAppNotify);
    }
    if (g_cfg.mode == PortBackendMode::Stage0VictoryBridge) {
        if (const void* fn = stage0_bridge_resolve(dll, name)) {
            return fn;
        }
    }
    return resolve_win32_direct(dll, name, 0);
#else
    (void)dll;
    (void)name;
    return nullptr;
#endif
}

bool image_init(const PortRuntimeConfig& cfg) noexcept {
    g_boot_stage     = "image_init";
    g_crt_index      = 0;
    g_crt_target_rva = 0;
    g_cfg = cfg;
#ifndef _WIN32
    std::fprintf(stderr, "[x64port_image] image_init is Win64-only.\n");
    return false;
#else
    install_thread_fp_env();

    FILE* f = std::fopen(cfg.image_data_path, "rb");
    if (!f) {
        std::fprintf(stderr, "[x64port_image] ERROR: cannot open '%s'. Run tools/gen_link_artifacts.py first.\n",
                     cfg.image_data_path);
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long fsize = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsize < static_cast<long>(sizeof(PortImageDataHeader))) {
        std::fclose(f);
        return false;
    }
    std::vector<uint8_t> blob(static_cast<size_t>(fsize));
    if (std::fread(blob.data(), 1, blob.size(), f) != blob.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);

    PortImageDataHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "X64PORT1", 8) != 0 || hdr.version != 1) {
        std::fprintf(stderr, "[x64port_image] ERROR: invalid port_image_data.bin header.\n");
        return false;
    }

    uint8_t* const base = __x64m_rva_00000000;
    DWORD old_prot = 0;
    if (!VirtualProtect(base, hdr.size_of_image, PAGE_READWRITE, &old_prot)) {
        std::fprintf(stderr, "[x64port_image] ERROR: VirtualProtect(.portimg RW) failed (err=%lu)\n", GetLastError());
        return false;
    }

    if (kPortTextSize > 0u) {
        std::memset(base + kPortTextStartRva, 0xCC, kPortTextSize);
    }
    const size_t seg_off = sizeof(PortImageDataHeader);
    for (uint32_t i = 0; i < hdr.num_segments; ++i) {
        PortImageSegmentDesc seg{};
        std::memcpy(&seg, blob.data() + seg_off + i * sizeof(seg), sizeof(seg));
        if (seg.file_offset + seg.data_len > blob.size() || seg.dst_rva + seg.data_len > hdr.size_of_image) {
            std::fprintf(stderr, "[x64port_image] ERROR: segment %u out of bounds.\n", i);
            return false;
        }
        std::memcpy(base + seg.dst_rva, blob.data() + seg.file_offset, seg.data_len);
    }
    size_t jmp_failures = 0;
    for (uint32_t i = 0; i < g_port_trampoline_count; ++i) {
        const auto& e = g_port_trampolines[i];
        if (e.kind == 0 && e.target != nullptr) {
            if (!emit_rel32_jmp(base + e.rva, e.target)) {
                ++jmp_failures;
            }
        }
    }
    for (uint32_t i = 0; i < g_port_tiny_patch_count; ++i) {
        const auto& tp = g_port_tiny_patches[i];
        std::memcpy(base + tp.rva, tp.bytes, tp.len);
    }
    if (jmp_failures > 0) {
        std::fprintf(stderr, "[x64port_image] ERROR: %zu trampolines exceeded +-2 GiB rel32 reach.\n", jmp_failures);
        return false;
    }

    const uint64_t delta = reinterpret_cast<uintptr_t>(base) - hdr.orig_image_base;
    const size_t reloc_off = seg_off + hdr.num_segments * sizeof(PortImageSegmentDesc);
    const auto* img_relocs = reinterpret_cast<const uint32_t*>(blob.data() + reloc_off);
    for (uint32_t i = 0; i < hdr.num_image_relocs; ++i) {
        const uint32_t rva = img_relocs[i];
        uint64_t val = 0;
        std::memcpy(&val, base + rva, sizeof(val));
        val += delta;
        std::memcpy(base + rva, &val, sizeof(val));
    }

    const auto* tls_relocs = img_relocs + hdr.num_image_relocs;
    if (kPortTlsSize > 0u) {
        std::memcpy(g_port_tls_template, base + hdr.tls_start_rva, kPortTlsSize);
        for (uint32_t i = 0; i < hdr.num_tls_relocs; ++i) {
            const uint32_t off = tls_relocs[i];
            uint64_t val = 0;
            std::memcpy(&val, g_port_tls_template + off, sizeof(val));
            val += delta;
            std::memcpy(g_port_tls_template + off, &val, sizeof(val));
        }
        g_port_tls_template_ready = true;
        if (hdr.tls_index_rva != 0u) {
            std::memcpy(base + hdr.tls_index_rva, &_tls_index, sizeof(_tls_index));
        }
        {
            uint8_t** tls_ptrs = nullptr;
            asm("movq %%gs:0x58, %0" : "=r"(tls_ptrs));
            if (tls_ptrs && tls_ptrs[_tls_index]) {
                std::memcpy(tls_ptrs[_tls_index], g_port_tls_template, kPortTlsSize);
            }
        }
    }

    if (cfg.mode == PortBackendMode::Stage0VictoryBridge) {
        if (!stage0_bridge_load_and_init(cfg)) {
            return false;
        }
    }

    size_t missing_imports = 0;
    for (uint32_t i = 0; i < kPortIatEntryCount; ++i) {
        const auto& imp = kPortIatEntries[i];
        const void* fn = nullptr;
        if (imp.flags == 1) {
            fn = resolve_hal_import(imp.dll, imp.name, imp.ordinal);
        } else if (imp.flags == 2) {
            fn = resolve_win32_hook(imp.dll, imp.name);
        } else {
            if (cfg.mode == PortBackendMode::Stage0VictoryBridge && imp.ordinal == 0) {
                fn = stage0_bridge_resolve(imp.dll, imp.name);
            }
            if (!fn) {
                fn = resolve_win32_direct(imp.dll, imp.name, imp.ordinal);
            }
        }
        if (!fn) {
            ++missing_imports;
        }
        const uint64_t addr = reinterpret_cast<uintptr_t>(fn);
        std::memcpy(base + imp.iat_rva, &addr, sizeof(addr));
    }
    if (missing_imports > 0) {
        std::fprintf(stderr, "[x64port_image] WARN: %zu IAT slots could not be resolved.\n", missing_imports);
    }

    for (uint32_t i = 0; i < kPortSectionProtectionCount; ++i) {
        const auto& sp = kPortSectionProtections[i];
        if (sp.size > 0u) {
            VirtualProtect(base + sp.rva, sp.size, to_win32_protect(sp.protect_mode), &old_prot);
        }
    }
    if (kPortTextSize > 0u) {
        FlushInstructionCache(GetCurrentProcess(), base + kPortTextStartRva, kPortTextSize);
    }

    std::fprintf(stdout,
                 "[x64port_image] Ready: base=0x%llx, trampolines=%u, relocs=%u+%u, IAT=%u (missing=%zu)\n",
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base)),
                 g_port_trampoline_count,
                 hdr.num_image_relocs,
                 hdr.num_tls_relocs,
                 kPortIatEntryCount,
                 missing_imports);
    return true;
#endif
}

bool run_crt_initializers() noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    const uintptr_t img_end = base_addr + static_cast<uintptr_t>(kPortImageSize);
    auto fn_to_rva = [base_addr, img_end](const void* fn) noexcept -> uint32_t {
        const uintptr_t p = reinterpret_cast<uintptr_t>(fn);
        if (p >= base_addr && p < img_end) {
            return static_cast<uint32_t>(p - base_addr);
        }
        return 0;
    };

    if (kPortCrtXiaRva != 0u && kPortCrtXizRva > kPortCrtXiaRva) {
        using CInitFn = int (*)(void);
        const auto* xi_a = reinterpret_cast<const CInitFn*>(base + kPortCrtXiaRva);
        const auto* xi_z = reinterpret_cast<const CInitFn*>(base + kPortCrtXizRva);
        g_boot_stage = "CRT$XIA";
        for (const CInitFn* p = xi_a; p < xi_z; ++p) {
            if (*p) {
                g_crt_index      = static_cast<uint32_t>(p - xi_a);
                g_crt_target_rva = fn_to_rva(reinterpret_cast<const void*>(*p));
                const int rc = (*p)();
                if (rc != 0) {
                    std::fprintf(stderr, "[x64port_crt] C initializer at 0x%llx failed with %d\n",
                                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(*p)), rc);
                    return false;
                }
            }
        }
    }

    size_t ran = 0;
    if (kPortCrtXcaRva != 0u && kPortCrtXczRva > kPortCrtXcaRva) {
        using CxxInitFn = void (*)(void);
        const auto* xc_a = reinterpret_cast<const CxxInitFn*>(base + kPortCrtXcaRva);
        const auto* xc_z = reinterpret_cast<const CxxInitFn*>(base + kPortCrtXczRva);
        g_boot_stage = "CRT$XCA";
        for (const CxxInitFn* p = xc_a; p < xc_z; ++p) {
            if (*p) {
                g_crt_index      = static_cast<uint32_t>(p - xc_a);
                g_crt_target_rva = fn_to_rva(reinterpret_cast<const void*>(*p));
                (*p)();
                ++ran;
            }
        }
    }
    g_boot_stage     = "CRT_done";
    g_crt_index      = static_cast<uint32_t>(ran);
    g_crt_target_rva = 0;
    std::fprintf(stdout, "[x64port_crt] Executed %zu C++ static initializers.\n", ran);
    return true;
}

} // namespace x64port
