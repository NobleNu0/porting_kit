/*
 * entry.cpp — Native Windows x64 entry point for `x64port_native.exe`.
 *
 * Key invariants:
 *   1. Exports writable `D3D12SDKVersion` + `D3D12SDKPath = ".\\D3D12\\"` and
 *      dynamically matches `D3D12SDKVersion` to the actual `D3D12\D3D12Core.dll`
 *      present beside `x64port_native.exe` BEFORE `d3d12.dll` is delay-loaded
 *      (prevents 0x887E0003 version mismatch errors across Windows 10/11 & Agility SDKs).
 *   2. Configures MXCSR (`0x8940` FTZ+DAZ+masked) on the main thread.
 *   3. Runs `x64port::image_init()` -> `x64port::run_crt_initializers()` -> `x64port_target_winmain()`.
 */

#include "x64port.hpp"
#include "crt_init_tables.inc"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

extern "C" {
// Exported Agility SDK symbols (D3D12SDKVersion is writable so match_d3d12_agility_version()
// updates it before delay-loaded d3d12.dll initializes).
__declspec(dllexport) uint32_t    D3D12SDKVersion = 620;
__declspec(dllexport) const char* D3D12SDKPath    = ".\\D3D12\\";

// Lifted target WinMain (aliased via `port_func_aliases.rsp` to `w64_sub_<winmain_rva>`).
int x64port_target_winmain(void* hInstance, void* hPrevInstance, char* lpCmdLine, int nShowCmd) noexcept;
}

namespace {

// Read VS_FIXEDFILEINFO minor version (1.<sdk>.<patch>.0) from D3D12\D3D12Core.dll
// so `D3D12SDKVersion` always matches whatever Agility SDK DLL is placed beside the exe.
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
    std::fprintf(stdout, "[x64port] Entering target WinMain...\n");
    return x64port_target_winmain(__x64m_rva_00000000, nullptr, cmdline, SW_SHOWDEFAULT);
}
#endif // _WIN32
