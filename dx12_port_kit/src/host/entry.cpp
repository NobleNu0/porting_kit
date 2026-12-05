/*
 * entry.cpp — Native Windows x64 entry point for `x64port_native.exe`.
 *
 * Key invariants:
 *   1. Exports writable `D3D12SDKVersion` + `D3D12SDKPath = ".\\D3D12\\"` and
 *      dynamically matches `D3D12SDKVersion` to the actual `D3D12\D3D12Core.dll`
 *      present beside `x64port_native.exe` BEFORE `d3d12.dll` is delay-loaded.
 *   2. Configures VEH/UEF crash diagnostics and MXCSR (`0x8940` FTZ+DAZ+masked).
 *   3. Runs `x64port::image_init()` -> `x64port::run_crt_initializers()` -> `x64port_target_winmain()`.
 */

#include "x64port.hpp"
#include "crt_init_tables.inc"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

extern "C" {
__declspec(dllexport) uint32_t    D3D12SDKVersion = 620;
__declspec(dllexport) const char* D3D12SDKPath    = ".\\D3D12\\";

// Lifted target WinMain (aliased via `port_func_aliases.rsp` to `w64_sub_<winmain_rva>`).
int x64port_target_winmain(void* hInstance, void* hPrevInstance, char* lpCmdLine, int nShowCmd) noexcept;
}

namespace {

bool is_readable_protect(DWORD protect) noexcept {
    if (protect & (PAGE_GUARD | PAGE_NOACCESS)) {
        return false;
    }
    const DWORD base_prot = protect & 0xFFu;
    return base_prot == PAGE_READONLY ||
           base_prot == PAGE_READWRITE ||
           base_prot == PAGE_WRITECOPY ||
           base_prot == PAGE_EXECUTE_READ ||
           base_prot == PAGE_EXECUTE_READWRITE ||
           base_prot == PAGE_EXECUTE_WRITECOPY;
}

void dump_exception_context(const char* source, EXCEPTION_POINTERS* ep) noexcept {
    if (!ep || !ep->ExceptionRecord) {
        return;
    }
    const auto* er = ep->ExceptionRecord;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(er->ExceptionAddress);
    const uintptr_t mod_base = reinterpret_cast<uintptr_t>(GetModuleHandleA(nullptr));
    const uintptr_t img_base = reinterpret_cast<uintptr_t>(__x64m_rva_00000000);
    const uintptr_t img_size = static_cast<uintptr_t>(kPortImageSize);
    uintptr_t mod_end = mod_base ? (mod_base + 0x20000000ull) : 0;
    if (img_base && img_base + img_size > mod_end) {
        mod_end = img_base + img_size;
    }

    std::fprintf(stderr, "\n[x64port_crash:%s] code=0x%08lx addr=0x%016llx",
                 source, er->ExceptionCode, static_cast<unsigned long long>(addr));
    if (mod_base && addr >= mod_base && addr < mod_end) {
        std::fprintf(stderr, " (x64port_native+0x%08llx)",
                     static_cast<unsigned long long>(addr - mod_base));
    }
    if (img_base && addr >= img_base && addr < img_base + img_size) {
        std::fprintf(stderr, " (target RVA 0x%08llx)",
                     static_cast<unsigned long long>(addr - img_base));
    }
    std::fprintf(stderr, "\n");
    std::fprintf(stderr, "[x64port_crash:%s] stage=%s crt_idx=%u crt_target_rva=0x%08x\n",
                 source,
                 x64port::g_boot_stage ? x64port::g_boot_stage : "<null>",
                 x64port::g_crt_index,
                 x64port::g_crt_target_rva);

    if (er->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && er->NumberParameters >= 2) {
        const ULONG_PTR kind = er->ExceptionInformation[0];
        const char* op = (kind == 0) ? "read" : (kind == 1) ? "write" : (kind == 8) ? "exec" : "other";
        std::fprintf(stderr, "[x64port_crash:%s] AV op=%s fault_addr=0x%016llx\n",
                     source, op, static_cast<unsigned long long>(er->ExceptionInformation[1]));
    }

    if (const CONTEXT* ctx = ep->ContextRecord) {
        std::fprintf(stderr,
                     "[x64port_crash:%s] RIP=0x%016llx RSP=0x%016llx RBP=0x%016llx\n"
                     "[x64port_crash:%s] RAX=0x%016llx RBX=0x%016llx RCX=0x%016llx RDX=0x%016llx\n"
                     "[x64port_crash:%s] RSI=0x%016llx RDI=0x%016llx R8 =0x%016llx R9 =0x%016llx\n"
                     "[x64port_crash:%s] R10=0x%016llx R11=0x%016llx R12=0x%016llx R13=0x%016llx\n"
                     "[x64port_crash:%s] R14=0x%016llx R15=0x%016llx\n",
                     source, ctx->Rip, ctx->Rsp, ctx->Rbp,
                     source, ctx->Rax, ctx->Rbx, ctx->Rcx, ctx->Rdx,
                     source, ctx->Rsi, ctx->Rdi, ctx->R8, ctx->R9,
                     source, ctx->R10, ctx->R11, ctx->R12, ctx->R13,
                     source, ctx->R14, ctx->R15);

        const uintptr_t rsp = static_cast<uintptr_t>(ctx->Rsp);
        std::fprintf(stderr, "[x64port_crash:%s] Stack (32 qwords from RSP):\n", source);
        for (int i = 0; i < 32; ++i) {
            const uintptr_t slot_addr = rsp + static_cast<uintptr_t>(i) * 8u;
            MEMORY_BASIC_INFORMATION mbi{};
            if (VirtualQuery(reinterpret_cast<LPCVOID>(slot_addr), &mbi, sizeof(mbi)) != sizeof(mbi) ||
                mbi.State != MEM_COMMIT || !is_readable_protect(mbi.Protect)) {
                std::fprintf(stderr, "  [RSP+0x%02x] <unreadable @ 0x%016llx>\n",
                             i * 8, static_cast<unsigned long long>(slot_addr));
                break;
            }
            const uintptr_t region_end = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            if (slot_addr + sizeof(uint64_t) > region_end) {
                std::fprintf(stderr, "  [RSP+0x%02x] <crosses region @ 0x%016llx>\n",
                             i * 8, static_cast<unsigned long long>(slot_addr));
                break;
            }
            uint64_t val = 0;
            std::memcpy(&val, reinterpret_cast<const void*>(slot_addr), sizeof(val));
            std::fprintf(stderr, "  [RSP+0x%02x] 0x%016llx", i * 8, static_cast<unsigned long long>(val));
            if (mod_base && val >= mod_base && val < mod_end) {
                std::fprintf(stderr, " (x64port_native+0x%08llx)",
                             static_cast<unsigned long long>(val - mod_base));
            }
            if (img_base && val >= img_base && val < img_base + img_size) {
                std::fprintf(stderr, " (target+0x%08llx)",
                             static_cast<unsigned long long>(val - img_base));
            }
            std::fprintf(stderr, "\n");
        }
    }
    std::fflush(stderr);
}

bool is_fatal_logged_exception(DWORD code) noexcept {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION:
        case EXCEPTION_BREAKPOINT:
        case EXCEPTION_ILLEGAL_INSTRUCTION:
        case EXCEPTION_PRIV_INSTRUCTION:
        case EXCEPTION_INT_DIVIDE_BY_ZERO:
        case EXCEPTION_STACK_OVERFLOW:
        case 0xC0000409u: // STATUS_STACK_BUFFER_OVERRUN
            return true;
        default:
            return false;
    }
}

LONG WINAPI x64port_vectored_exception_handler(EXCEPTION_POINTERS* ep) noexcept {
    if (!ep || !ep->ExceptionRecord) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (!is_fatal_logged_exception(ep->ExceptionRecord->ExceptionCode)) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    static std::atomic<uint32_t> s_log_count{0};
    if (s_log_count.fetch_add(1, std::memory_order_relaxed) < 8u) {
        dump_exception_context("VEH", ep);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

LONG WINAPI x64port_unhandled_exception_filter(EXCEPTION_POINTERS* ep) noexcept {
    dump_exception_context("UEF", ep);
    return EXCEPTION_CONTINUE_SEARCH;
}

void match_d3d12_agility_version() noexcept {
    FILE* f = std::fopen(".\\D3D12\\D3D12Core.dll", "rb");
    if (!f) {
        D3D12SDKPath = nullptr;
        return;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz > 64 && sz < 64 * 1024 * 1024) {
        auto* buf = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(sz)));
        if (buf && std::fread(buf, 1, static_cast<size_t>(sz), f) == static_cast<size_t>(sz)) {
            constexpr uint8_t kSig[4] = { 0xBD, 0x04, 0xEF, 0xFE }; // VS_FFI_SIGNATURE 0xFEEF04BD
            for (long i = 0; i + 16 <= sz; ++i) {
                if (std::memcmp(buf + i, kSig, 4) == 0) {
                    uint32_t most = 0;
                    std::memcpy(&most, buf + i + 8, 4);
                    const uint32_t major = most >> 16;
                    const uint32_t minor = most & 0xFFFFu;
                    if (major == 1 && minor >= 600) {
                        D3D12SDKVersion = minor;
                        std::fprintf(stdout, "[x64port] Matched D3D12\\D3D12Core.dll -> D3D12SDKVersion=%u\n", minor);
                        break;
                    }
                }
            }
        }
        std::free(buf);
    }
    std::fclose(f);
}

void parse_args(int argc, char** argv, PortRuntimeConfig& cfg) noexcept {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--native-dx12") == 0) {
            cfg.mode = PortBackendMode::Stage2NativeDx12;
        } else if (std::strcmp(a, "--stage0") == 0) {
            cfg.mode = PortBackendMode::Stage0VictoryBridge;
        } else if (std::strcmp(a, "--d3d12-debug") == 0) {
            cfg.enable_d3d12_debug = true;
        } else if (std::strcmp(a, "--series-s") == 0) {
            cfg.console_profile = 1;
        } else if (std::strcmp(a, "--no-dlss") == 0) {
            cfg.prefer_dlss = false;
        } else if (std::strncmp(a, "--image-data=", 13) == 0) {
            cfg.image_data_path = a + 13;
        } else if (std::strncmp(a, "--title-exe=", 12) == 0) {
            cfg.title_exe_path = a + 12;
        } else if (std::strncmp(a, "--data-dir=", 11) == 0) {
            cfg.data_dir = a + 11;
        } else if (std::strncmp(a, "--cache-dir=", 12) == 0) {
            cfg.cache_dir = a + 12;
        } else if (std::strncmp(a, "--fps-cap=", 10) == 0) {
            cfg.fps_cap = static_cast<uint32_t>(std::strtoul(a + 10, nullptr, 10));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    AddVectoredExceptionHandler(0, &x64port_vectored_exception_handler);
    SetUnhandledExceptionFilter(&x64port_unhandled_exception_filter);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    match_d3d12_agility_version();
    x64port::install_thread_fp_env();

    PortRuntimeConfig cfg{};
    parse_args(argc, argv, cfg);

    if (!x64port::image_init(cfg)) {
        std::fprintf(stderr, "[x64port] FATAL: x64port::image_init() failed.\n");
        return 1;
    }

    if (!x64port::run_crt_initializers()) {
        std::fprintf(stderr, "[x64port] FATAL: x64port::run_crt_initializers() failed.\n");
        return 2;
    }

    char* cmdline = GetCommandLineA();
    x64port::g_boot_stage     = "WinMain";
    x64port::g_crt_index      = 0;
    x64port::g_crt_target_rva = kPortWinMainRva;
    std::fprintf(stdout, "[x64port] Entering target WinMain (RVA 0x%08x)...\n", kPortWinMainRva);
    return x64port_target_winmain(__x64m_rva_00000000, nullptr, cmdline, SW_SHOWDEFAULT);
}
#endif // _WIN32
