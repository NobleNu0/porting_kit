#pragma once
/*
 * x64port_dx12_hal.hpp — Native PC DirectX 12 HAL (Stage 2-3).
 *
 * Replaces Xbox console D3D12X device/command-list calls in decompiled C++20 code
 * with discrete-VRAM PC DirectX 12:
 *   - D3D12_HEAP_TYPE_DEFAULT for static/streamed textures & render targets
 *   - D3D12_HEAP_TYPE_GPU_UPLOAD (ReBAR) for per-frame dynamic CBVs/VBs/IBs (256 B aligned)
 *   - Explicit async D3D12_HEAP_TYPE_READBACK ring for GPU compute readbacks
 *   - Direct shader-visible SM 6.6 ResourceDescriptorHeap[] & SamplerDescriptorHeap[]
 *   - ID3D12PipelineLibrary1 disk cache + x64port_assets RDNA2->SM6.6 DXIL + rect_list_gs
 *   - GPU compute detiling (`dx12_detile_cs.hlsl`) using Mesa AddrLib Gfx10Lib tables
 *   - ffx_api v2 -> NVIDIA Streamline DLSS / PC FSR dispatcher
 */

#include "x64port_assets.h"
#include "x64port_xbox_formats.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

namespace x64port::dx12 {

enum class AllocUsage : uint8_t {
    StaticTextureOrBuffer = 0, // D3D12_HEAP_TYPE_DEFAULT (VRAM only)
    RenderTargetOrDepth   = 1, // D3D12_HEAP_TYPE_DEFAULT
    DynamicFrameUpload    = 2, // D3D12_HEAP_TYPE_GPU_UPLOAD (ReBAR) or UPLOAD fallback
    StagingUpload         = 3, // D3D12_HEAP_TYPE_UPLOAD
    ExplicitCpuReadback   = 4, // D3D12_HEAP_TYPE_READBACK
};

struct HalInitDesc {
    void*       hwnd               = nullptr;
    uint32_t    width              = 2560;
    uint32_t    height             = 1440;
    uint32_t    backbuffer_count   = 3;
    bool        enable_debug_layer = false;
    bool        allow_tearing      = true;
    bool        prefer_dlss        = true;
    uint32_t    fps_cap            = 0;       // 0 = uncapped / Reflex VRR
    const char* pso_cache_path     = ".\\port_cache\\pso_cache.bin";
};

struct UpscalerDispatchDesc {
    void*    cmd_list           = nullptr; // ID3D12GraphicsCommandList*
    void*    color_resource     = nullptr; // ID3D12Resource*
    void*    depth_resource     = nullptr;
    void*    motion_vectors     = nullptr;
    void*    exposure_resource  = nullptr;
    void*    reactive_mask      = nullptr;
    void*    output_resource    = nullptr;
    uint32_t render_width       = 0;
    uint32_t render_height      = 0;
    uint32_t display_width      = 0;
    uint32_t display_height     = 0;
    float    jitter_x           = 0.0f;
    float    jitter_y           = 0.0f;
    float    mvec_scale_x       = 1.0f;
    float    mvec_scale_y       = 1.0f;
    float    frame_time_ms      = 16.666f;
    float    camera_near        = 0.1f;
    float    camera_far         = 10000.0f;
    float    camera_fov_y       = 1.0f;
    bool     reset_accumulation = false;
    bool     enable_sharpening  = false;
    float    sharpness          = 0.0f;
};

#ifdef _WIN32

class NativeDx12Hal {
public:
    NativeDx12Hal() = default;
    ~NativeDx12Hal();

    NativeDx12Hal(const NativeDx12Hal&)            = delete;
    NativeDx12Hal& operator=(const NativeDx12Hal&) = delete;

    bool init(const HalInitDesc& desc) noexcept;
    void shutdown() noexcept;

    // Step 2A: Swapchain & frame pacing (replaces WaitFrameEventX / PresentX)
    bool create_swapchain(HWND hwnd, uint32_t width, uint32_t height) noexcept;
    void wait_for_frame_slot() noexcept;
    void present(bool vsync) noexcept;

    // Step 2B: Discrete VRAM / ReBAR allocation (replaces CreatePlacedResourceX1)
    HRESULT create_resource_sanitized(
        const D3D12_RESOURCE_DESC& xbox_desc,
        AllocUsage                 usage,
        D3D12_RESOURCE_STATES      initial_state,
        const D3D12_CLEAR_VALUE*   clear_value,
        ID3D12Resource**           out_resource) noexcept;

    // Explicit readback queue for compute-written buffers without UMA dirty-page hashing.
    void enqueue_async_readback(
        ID3D12GraphicsCommandList* cmd,
        ID3D12Resource*            gpu_src,
        uint32_t                   subresource,
        void*                      cpu_dst,
        size_t                     cpu_dst_bytes) noexcept;

    // Step 2C: Pipeline creation with x64port_assets translation + topology 19 rect_list_gs + PSO cache
    HRESULT create_graphics_pso_from_xbox(
        const uint8_t*                      vs_dxbc,
        size_t                              vs_len,
        const uint8_t*                      ps_dxbc,
        size_t                              ps_len,
        uint32_t                            xbox_topology_type,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC& pso_desc,
        ID3D12PipelineState**               out_pso) noexcept;

    HRESULT create_compute_pso_from_xbox(
        const uint8_t*        cs_dxbc,
        size_t                cs_len,
        ID3D12RootSignature*  root_sig,
        ID3D12PipelineState** out_pso) noexcept;

    bool save_pipeline_library() noexcept;

    ID3D12Device10*       device() const noexcept { return device_.Get(); }
    ID3D12CommandQueue*   direct_queue() const noexcept { return direct_queue_.Get(); }
    ID3D12CommandQueue*   compute_queue() const noexcept { return compute_queue_.Get(); }
    ID3D12CommandQueue*   copy_queue() const noexcept { return copy_queue_.Get(); }
    ID3D12DescriptorHeap* cbv_srv_uav_heap() const noexcept { return res_heap_.Get(); }
    ID3D12DescriptorHeap* sampler_heap() const noexcept { return samp_heap_.Get(); }
    bool                  supports_rebar_gpu_upload() const noexcept { return rebar_supported_; }
    bool                  supports_dxr_1_1() const noexcept { return dxr_1_1_supported_; }
    VramBudgetProfile     vram_budget() const noexcept { return vram_budget_; }

private:
    bool load_pipeline_library(const char* path) noexcept;

    Microsoft::WRL::ComPtr<IDXGIFactory7>          factory_;
    Microsoft::WRL::ComPtr<IDXGIAdapter4>          adapter_;
    Microsoft::WRL::ComPtr<ID3D12Device10>         device_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue>     direct_queue_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue>     compute_queue_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue>     copy_queue_;
    Microsoft::WRL::ComPtr<IDXGISwapChain4>        swapchain_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap>   res_heap_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap>   samp_heap_;
    Microsoft::WRL::ComPtr<ID3D12PipelineLibrary1> pso_lib_;

    HANDLE            frame_latency_waitable_ = nullptr;
    bool              rebar_supported_        = false;
    bool              dxr_1_1_supported_      = false;
    bool              tearing_supported_      = false;
    uint32_t          max_wave_size_          = 32;
    VramBudgetProfile vram_budget_{};
    std::string       pso_cache_path_;
};

#endif // _WIN32

// ---- amd_fidelityfx_loader_xbox.dll (ffx_api v2) -> DLSS / PC FSR Resolver ----
const void* resolve_fidelityfx_import(const char* name) noexcept;

} // namespace x64port::dx12
