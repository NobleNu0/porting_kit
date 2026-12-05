/*
 * test_host_prep.cpp — Cross-platform C++20 + Rust FFI verification test suite.
 *
 * Runs natively on macOS, Linux, and Windows x64, verifying:
 *   1. Xbox Scarlett -> PC D3D12 sanitization (formats 117..120, flag stripping,
 *      depth-UAV stripping, 256 B CBV alignment, topology 19, VRAM budgets).
 *   2. All 23 Bink2Scarlett.dll exports, 7 mangled XboxBvhBuilder.dll exports, and 4 ffx_api v2 exports.
 *   3. ffx_api v2 Halton jitter & memory queries (`dx12_upscaler.cpp`).
 *   4. Live C++20 -> Rust `x64port_assets` FFI: Blackwell Wave32 init, Mesa AddrLib
 *      layout + CPU detile + GPU `DetileParams`, and XMA2 decoder lifecycle (plus optional
 *      shader translation when `--shader-dir=<path>` is passed).
 *   5. Optional `port_image_data.bin` container verification (`--image-bin=<path>`).
 */

#include "x64port_assets.h"
#include "x64port_dx12_hal.hpp"
#include "x64port.hpp"
#include "x64port_xbox_formats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#define PORT_CHECK(expr)                                                              \
    do {                                                                              \
        if (!(expr)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);    \
            std::abort();                                                             \
        }                                                                             \
    } while (0)

namespace fs = std::filesystem;

static void test_xbox_dx12_sanitization() {
    using namespace x64port::dx12;

    PORT_CHECK(translate_xbox_dxgi_format(117) == 44);
    PORT_CHECK(translate_xbox_dxgi_format(118) == 45);
    PORT_CHECK(translate_xbox_dxgi_format(119) == 46);
    PORT_CHECK(translate_xbox_dxgi_format(120) == 47);
    PORT_CHECK(translate_xbox_dxgi_format(28)  == 28);

    const uint32_t xbox_depth_flags = 0x00180000u | kD3d12FlagAllowDepthStencil | kD3d12FlagAllowUnorderedAccess;
    PORT_CHECK(sanitize_resource_flags(xbox_depth_flags, kDxgiD32Float) == kD3d12FlagAllowDepthStencil);
    PORT_CHECK(sanitize_resource_flags(0x00040000u | kD3d12FlagAllowUnorderedAccess, 28) == kD3d12FlagAllowUnorderedAccess);

    PORT_CHECK(sanitize_texture_layout(0x119u) == 0u);
    PORT_CHECK(sanitize_texture_layout(1u) == 1u);

    PORT_CHECK(align_cbv_size(0)   == 256);
    PORT_CHECK(align_cbv_size(32)  == 256);
    PORT_CHECK(align_cbv_size(96)  == 256);
    PORT_CHECK(align_cbv_size(256) == 256);
    PORT_CHECK(align_cbv_size(257) == 512);
    PORT_CHECK(align_cbv_offset(32) == 256);

    PORT_CHECK(is_xbox_rect_list_pso_topology(19));
    PORT_CHECK(!is_xbox_rect_list_pso_topology(3));
    PORT_CHECK(is_xbox_rect_list_draw_topology(17));

    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    const auto desktop_vram = choose_vram_budget(16ull * GiB);
    const auto laptop_vram  = choose_vram_budget(12ull * GiB);
    PORT_CHECK(desktop_vram.streaming_pool_bytes == 6236ull * 1024ull * 1024ull);
    PORT_CHECK(laptop_vram.streaming_pool_bytes  == 4608ull * 1024ull * 1024ull);

    std::printf("[PASS] test_xbox_dx12_sanitization\n");
}

static void test_stubs_and_upscaler() {
    static const char* const kBinkNames[23] = {
        "BinkClose", "BinkDoFrame", "BinkDoFrameAsyncMulti", "BinkDoFrameAsyncWait",
        "BinkFreeGlobals", "BinkGetFrameBuffersInfo", "BinkGetKeyFrame", "BinkGetPlatformInfo",
        "BinkGoto", "BinkNextFrame", "BinkOpenWithOptions", "BinkPause",
        "BinkRegisterFrameBuffers", "BinkRequestStopAsyncThreadsMulti", "BinkSetMemory",
        "BinkSetOSFileCallbacks", "BinkSetSoundSystem", "BinkSetVolume", "BinkSetWillLoop",
        "BinkShouldSkip", "BinkStartAsyncThread", "BinkWait", "BinkWaitStopAsyncThreadsMulti",
    };
    for (const char* nm : kBinkNames) {
        PORT_CHECK(x64port::resolve_bink2_import(nm) != nullptr);
    }

    static const char* const kBvhNames[7] = {
        "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
        "??1XboxBvhBuilder@@QEAA@XZ",
        "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
        "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
        "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
        "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
        "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
    };
    for (const char* nm : kBvhNames) {
        PORT_CHECK(x64port::resolve_bvh_builder_import(nm) != nullptr);
    }

    static const char* const kFfxNames[4] = {
        "ffxCreateContext", "ffxDestroyContext", "ffxDispatch", "ffxQuery",
    };
    for (const char* nm : kFfxNames) {
        PORT_CHECK(x64port::dx12::resolve_fidelityfx_import(nm) != nullptr);
    }

    using BinkOpenFn = void* (*)(const char*, void*, uint32_t);
    using BinkWaitFn = int32_t (*)(void*);
    using BinkCloseFn = void (*)(void*);
    auto* open_fn  = reinterpret_cast<BinkOpenFn>(const_cast<void*>(x64port::resolve_bink2_import("BinkOpenWithOptions")));
    auto* wait_fn  = reinterpret_cast<BinkWaitFn>(const_cast<void*>(x64port::resolve_bink2_import("BinkWait")));
    auto* close_fn = reinterpret_cast<BinkCloseFn>(const_cast<void*>(x64port::resolve_bink2_import("BinkClose")));
    void* movie = open_fn("intro.bk2", nullptr, 0);
    PORT_CHECK(movie != nullptr);
    PORT_CHECK(wait_fn(movie) == 0);
    close_fn(movie);

    struct Inputs { uint32_t Type, Flags, NumDescs, Layout; uint64_t Ptr; };
    struct Prebuild { uint64_t Res, Scratch, Update; };
    using PrebuildFn = void (*)(void*, const Inputs*, const void*, Prebuild*);
    auto* pre_fn = reinterpret_cast<PrebuildFn>(const_cast<void*>(x64port::resolve_bvh_builder_import(
        "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z")));
    Inputs in{ 0u, 0u, 1024u, 0u, 0u };
    Prebuild out{};
    pre_fn(nullptr, &in, nullptr, &out);
    PORT_CHECK(out.Res >= 1024ull * 256ull && (out.Res % 256ull) == 0);
    PORT_CHECK((out.Scratch % 256ull) == 0);

    struct Header { uint64_t type; const Header* next; };
    struct PhaseQ { Header h; int32_t rw, dw; int32_t* out; };
    struct JitterQ { Header h; int32_t idx, phases; float* x; float* y; };
    using QueryFn = uint32_t (*)(void**, Header*);
    auto* qfn = reinterpret_cast<QueryFn>(const_cast<void*>(x64port::dx12::resolve_fidelityfx_import("ffxQuery")));
    int32_t phases = 0;
    PhaseQ pq{ { 0x10004ull, nullptr }, 1707, 2560, &phases };
    PORT_CHECK(qfn(nullptr, &pq.h) == 0 && phases >= 16);
    float jx = 0.0f, jy = 0.0f;
    JitterQ jq{ { 0x10005ull, nullptr }, 0, phases, &jx, &jy };
    PORT_CHECK(qfn(nullptr, &jq.h) == 0 && std::fabs(jx) <= 0.5f && std::fabs(jy) <= 0.5f);

    std::printf("[PASS] test_stubs_and_upscaler (23 Bink2, 7 BVH, 4 FFX verified)\n");
}

static void test_rust_ffi_shaders_and_formats(const fs::path& shader_dir) {
    x64port_assets_init_blackwell();

    if (!shader_dir.empty() && fs::is_directory(shader_dir)) {
        std::vector<uint8_t> first_vs_dxil;
        std::vector<uint8_t> first_ps_dxil;
        size_t translated = 0;
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(shader_dir)) {
            if (entry.path().extension() == ".dxbc") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& p : files) {
            std::ifstream ifs(p, std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), {});
            PortHostShader hs{};
            char err[256]{};
            PORT_CHECK(x64port_translate_shader(raw.data(), raw.size(), &hs, err, sizeof(err)) == X64PORT_OK);
            PORT_CHECK(hs.dxil_ptr != nullptr && hs.dxil_len > 64);
            PORT_CHECK(std::memcmp(hs.dxil_ptr, "DXBC", 4) == 0);
            if (hs.stage == X64PORT_STAGE_VS && first_vs_dxil.empty()) {
                first_vs_dxil.assign(hs.dxil_ptr, hs.dxil_ptr + hs.dxil_len);
            }
            if (hs.stage == X64PORT_STAGE_PS && first_ps_dxil.empty()) {
                first_ps_dxil.assign(hs.dxil_ptr, hs.dxil_ptr + hs.dxil_len);
            }
            x64port_host_shader_free(&hs);
            ++translated;
        }
        if (translated > 0 && !first_vs_dxil.empty() && !first_ps_dxil.empty()) {
            uint8_t* gs_ptr = nullptr;
            size_t   gs_len = 0;
            char err[256]{};
            PORT_CHECK(x64port_rect_list_gs(
                first_vs_dxil.data(), first_vs_dxil.size(),
                first_ps_dxil.data(), first_ps_dxil.size(),
                &gs_ptr, &gs_len, err, sizeof(err)) == X64PORT_OK);
            PORT_CHECK(gs_ptr != nullptr && gs_len > 64);
            PORT_CHECK(std::memcmp(gs_ptr, "DXBC", 4) == 0);
            std::printf("[PASS] test_rust_ffi_shaders (%zu Xbox FSSM -> SM6.6 DXIL + rect_list_gs=%zu B)\n",
                        translated, gs_len);
            x64port_free_bytes(gs_ptr, gs_len);
        }
    }

    uint32_t sw_xor = 0;
    PORT_CHECK(x64port_tex_layout_swizzle(X64PORT_TEX_2D, 0x119u, 0u, &sw_xor) == X64PORT_OK && sw_xor == 25u);
    PortTexDesc td_xor{ X64PORT_TEX_2D, 256, 256, 1, 0, 98 /* BC7_UNORM */, 1, sw_xor };
    PortTexLayoutInfo li{};
    PortMipInfo mips[16]{};
    PORT_CHECK(x64port_tex_compute_layout(&td_xor, X64PORT_PIPE_SERIES_X_32P8PK, &li, mips, 16) == X64PORT_OK);
    PORT_CHECK(li.mip_count == 9 && li.element_bytes == 16 && li.block_texels == 4 && li.addressable == 1);
    std::vector<uint8_t> tiled_buf(static_cast<size_t>(li.total_size), 0xA5u);
    std::vector<uint8_t> linear_buf(64 * 64 * 16, 0u);
    PORT_CHECK(x64port_tex_detile_cpu(&td_xor, X64PORT_PIPE_SERIES_X_32P8PK, 0, 0,
                                      tiled_buf.data(), tiled_buf.size(),
                                      linear_buf.data(), linear_buf.size(),
                                      64 * 16, 64 * 64 * 16) == X64PORT_OK);
    PORT_CHECK(linear_buf[0] == 0xA5u && linear_buf.back() == 0xA5u);

    uint32_t sw_std = 0;
    PORT_CHECK(x64port_tex_layout_swizzle(X64PORT_TEX_2D, 0x109u, 0u, &sw_std) == X64PORT_OK && sw_std == 9u);
    PortTexDesc td_std{ X64PORT_TEX_2D, 1024, 1024, 1, 0, 98 /* BC7_UNORM */, 1, sw_std };
    PortDetileParams dp{};
    uint32_t tx[256]{}, ty[256]{}, tz[256]{};
    PORT_CHECK(x64port_tex_get_detile_params(&td_std, X64PORT_PIPE_SERIES_X_32P8PK, 0, 0, &dp, tx, 256, ty, 256, tz, 256) == X64PORT_OK);
    PORT_CHECK(dp.width == 256 && dp.height == 256 && dp.element_bytes == 16 && dp.table_lens[0] > 0 && dp.table_lens[1] > 0);

    PortXmaDecoder* dec = x64port_xma_decoder_create(2, 48000);
    PORT_CHECK(dec != nullptr);
    x64port_xma_decoder_reset(dec);
    x64port_xma_decoder_destroy(dec);

    std::printf("[PASS] test_rust_ffi_formats (AddrLib BC7 256x256 size=%llu B + GPU DetileParams + XMA2 OK)\n",
                static_cast<unsigned long long>(li.total_size));
}

static void test_optional_image_bin(const fs::path& img_bin_path) {
    if (img_bin_path.empty() || !fs::exists(img_bin_path)) {
        return;
    }
    std::ifstream ifs(img_bin_path, std::ios::binary);
    PortImageDataHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    PORT_CHECK(ifs.good());
    PORT_CHECK(std::memcmp(hdr.magic, "X64PORT1", 8) == 0);
    PORT_CHECK(hdr.version == 1u);
    PORT_CHECK(hdr.size_of_image > 0u);
    std::printf("[PASS] test_optional_image_bin (X64PORT1: size=0x%x, %u segs, %u+%u relocs)\n",
                hdr.size_of_image, hdr.num_segments, hdr.num_image_relocs, hdr.num_tls_relocs);
}

int main(int argc, char** argv) {
    fs::path shader_dir;
    fs::path img_bin;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strncmp(a, "--shader-dir=", 13) == 0) {
            shader_dir = a + 13;
        } else if (std::strncmp(a, "--image-bin=", 12) == 0) {
            img_bin = a + 12;
        }
    }

    test_xbox_dx12_sanitization();
    test_stubs_and_upscaler();
    test_rust_ffi_shaders_and_formats(shader_dir);
    test_optional_image_bin(img_bin);
    std::printf("\nALL HOST PREP TESTS PASSED.\n");
    return 0;
}
