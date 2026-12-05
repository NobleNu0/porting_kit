/*
 * dx12_device.cpp — Native PC DirectX 12 HAL implementation (Stage 2A-2D).
 *
 * Compiled on Windows x64 (`clang++ --target=x86_64-pc-windows-msvc`) against
 * Windows 11 SDK 10.0.26100+ and D3D12 Agility SDK 1.620.2+.
 */

#include "x64port_dx12_hal.hpp"

#ifdef _WIN32

#include <cstdio>
#include <cstring>
#include <vector>

namespace x64port::dx12 {

NativeDx12Hal::~NativeDx12Hal() {
    shutdown();
}

bool NativeDx12Hal::init(const HalInitDesc& desc) noexcept {
    pso_cache_path_ = desc.pso_cache_path ? desc.pso_cache_path : ".\\port_cache\\pso_cache.bin";

    if (desc.enable_debug_layer) {
        Microsoft::WRL::ComPtr<ID3D12Debug6> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
            dbg->EnableDebugLayer();
            dbg->SetEnableAutoName(TRUE);
            std::fprintf(stdout, "[x64port_dx12] D3D12 debug layer enabled.\n");
        }
    }

    UINT factory_flags = desc.enable_debug_layer ? DXGI_CREATE_FACTORY_DEBUG : 0;
    if (FAILED(CreateDXGIFactory2(factory_flags, IID_PPV_ARGS(&factory_)))) {
        std::fprintf(stderr, "[x64port_dx12] ERROR: CreateDXGIFactory2 failed.\n");
        return false;
    }

    if (FAILED(factory_->EnumAdapterByGpuPreference(
            0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter_)))) {
        std::fprintf(stderr, "[x64port_dx12] ERROR: no high-performance DXGI adapter found.\n");
        return false;
    }

    DXGI_ADAPTER_DESC3 adesc{};
    adapter_->GetDesc3(&adesc);
    vram_budget_ = choose_vram_budget(adesc.DedicatedVideoMemory);

    BOOL tearing = FALSE;
    if (SUCCEEDED(factory_->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
        tearing_supported_ = (tearing == TRUE);
    }

    if (FAILED(D3D12CreateDevice(adapter_.Get(), D3D_FEATURE_LEVEL_12_2, IID_PPV_ARGS(&device_)))) {
        if (FAILED(D3D12CreateDevice(adapter_.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)))) {
            std::fprintf(stderr, "[x64port_dx12] ERROR: D3D12CreateDevice failed.\n");
            return false;
        }
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1{};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opts1, sizeof(opts1)))) {
        max_wave_size_ = opts1.WaveLaneCountMax ? opts1.WaveLaneCountMax : 32u;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 opts16{};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &opts16, sizeof(opts16)))) {
        rebar_supported_ = (opts16.GPUUploadHeapSupported == TRUE);
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5{};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
        dxr_1_1_supported_ = (opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1);
    }

    const bool is_amd = (adesc.VendorId == 0x1002u);
    if (max_wave_size_ <= 32u && !is_amd) {
        x64port_assets_init_blackwell();
    } else {
        x64port_assets_init_gpu(max_wave_size_, is_amd ? 1 : 0);
    }

    std::fprintf(stdout,
                 "[x64port_dx12] Adapter: %ls (VRAM=%.2f GiB, WaveMax=%u, ReBAR=%s, DXR1.1=%s, Pool=%llu MiB)\n",
                 adesc.Description,
                 static_cast<double>(adesc.DedicatedVideoMemory) / (1024.0 * 1024.0 * 1024.0),
                 max_wave_size_,
                 rebar_supported_ ? "YES" : "NO",
                 dxr_1_1_supported_ ? "YES" : "NO",
                 static_cast<unsigned long long>(vram_budget_.streaming_pool_bytes >> 20));

    auto make_queue = [&](D3D12_COMMAND_LIST_TYPE type, Microsoft::WRL::ComPtr<ID3D12CommandQueue>& out) {
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type     = type;
        qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        return SUCCEEDED(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&out)));
    };
    if (!make_queue(D3D12_COMMAND_LIST_TYPE_DIRECT, direct_queue_) ||
        !make_queue(D3D12_COMMAND_LIST_TYPE_COMPUTE, compute_queue_) ||
        !make_queue(D3D12_COMMAND_LIST_TYPE_COPY, copy_queue_)) {
        std::fprintf(stderr, "[x64port_dx12] ERROR: CreateCommandQueue failed.\n");
        return false;
    }

    {
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 1'000'000;
        hd.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&res_heap_)))) {
            return false;
        }
    }
    {
        D3D12_DESCRIPTOR_HEAP_DESC sd{};
        sd.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        sd.NumDescriptors = 2048;
        sd.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&sd, IID_PPV_ARGS(&samp_heap_)))) {
            return false;
        }
    }

    load_pipeline_library(pso_cache_path_.c_str());

    if (desc.hwnd) {
        if (!create_swapchain(static_cast<HWND>(desc.hwnd), desc.width, desc.height)) {
            return false;
        }
    }
    return true;
}

void NativeDx12Hal::shutdown() noexcept {
    save_pipeline_library();
    if (frame_latency_waitable_) {
        CloseHandle(frame_latency_waitable_);
        frame_latency_waitable_ = nullptr;
    }
    pso_lib_.Reset();
    samp_heap_.Reset();
    res_heap_.Reset();
    swapchain_.Reset();
    copy_queue_.Reset();
    compute_queue_.Reset();
    direct_queue_.Reset();
    device_.Reset();
    adapter_.Reset();
    factory_.Reset();
}

bool NativeDx12Hal::create_swapchain(HWND hwnd, uint32_t width, uint32_t height) noexcept {
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width       = width;
    sd.Height      = height;
    sd.Format      = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.SampleDesc  = { 1, 0 };
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 3;
    sd.Scaling     = DXGI_SCALING_STRETCH;
    sd.SwapEffect  = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags       = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
                   | (tearing_supported_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);

    Microsoft::WRL::ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(direct_queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    if (FAILED(sc1.As(&swapchain_))) {
        return false;
    }
    swapchain_->SetMaximumFrameLatency(2);
    frame_latency_waitable_ = swapchain_->GetFrameLatencyWaitableObject();
    return true;
}

void NativeDx12Hal::wait_for_frame_slot() noexcept {
    if (frame_latency_waitable_) {
        WaitForSingleObjectEx(frame_latency_waitable_, 1000, TRUE);
    }
}

void NativeDx12Hal::present(bool vsync) noexcept {
    if (!swapchain_) return;
    const UINT sync_interval = vsync ? 1u : 0u;
    const UINT flags         = (!vsync && tearing_supported_) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    swapchain_->Present(sync_interval, flags);
}

HRESULT NativeDx12Hal::create_resource_sanitized(
    const D3D12_RESOURCE_DESC& xbox_desc,
    AllocUsage                 usage,
    D3D12_RESOURCE_STATES      initial_state,
    const D3D12_CLEAR_VALUE*   clear_value,
    ID3D12Resource**           out_resource) noexcept {
    D3D12_RESOURCE_DESC desc = xbox_desc;
    desc.Format = static_cast<DXGI_FORMAT>(translate_xbox_dxgi_format(static_cast<uint32_t>(desc.Format)));
    desc.Flags  = static_cast<D3D12_RESOURCE_FLAGS>(
        sanitize_resource_flags(static_cast<uint32_t>(desc.Flags), static_cast<uint32_t>(desc.Format)));
    desc.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(sanitize_texture_layout(static_cast<uint32_t>(desc.Layout)));

    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && usage == AllocUsage::DynamicFrameUpload) {
        desc.Width = align_cbv_size(desc.Width);
    }

    D3D12_HEAP_PROPERTIES hp{};
    switch (usage) {
        case AllocUsage::StaticTextureOrBuffer:
        case AllocUsage::RenderTargetOrDepth:
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            break;
        case AllocUsage::DynamicFrameUpload:
            hp.Type = rebar_supported_ ? D3D12_HEAP_TYPE_GPU_UPLOAD : D3D12_HEAP_TYPE_UPLOAD;
            if (hp.Type == D3D12_HEAP_TYPE_UPLOAD) {
                initial_state = D3D12_RESOURCE_STATE_GENERIC_READ;
            }
            break;
        case AllocUsage::StagingUpload:
            hp.Type       = D3D12_HEAP_TYPE_UPLOAD;
            initial_state = D3D12_RESOURCE_STATE_GENERIC_READ;
            break;
        case AllocUsage::ExplicitCpuReadback:
            hp.Type       = D3D12_HEAP_TYPE_READBACK;
            initial_state = D3D12_RESOURCE_STATE_COPY_DEST;
            break;
    }

    const D3D12_CLEAR_VALUE* cv = (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
                                   (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                  D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
                                    ? clear_value
                                    : nullptr;
    return device_->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &desc, initial_state, cv, IID_PPV_ARGS(out_resource));
}

void NativeDx12Hal::enqueue_async_readback(
    ID3D12GraphicsCommandList* /*cmd*/,
    ID3D12Resource*            /*gpu_src*/,
    uint32_t                   /*subresource*/,
    void*                      /*cpu_dst*/,
    size_t                     /*cpu_dst_bytes*/) noexcept {
    // Stage 2B hook: copy compute-written GPU buffers into an explicit D3D12_HEAP_TYPE_READBACK ring.
}

HRESULT NativeDx12Hal::create_graphics_pso_from_xbox(
    const uint8_t*                      vs_dxbc,
    size_t                              vs_len,
    const uint8_t*                      ps_dxbc,
    size_t                              ps_len,
    uint32_t                            xbox_topology_type,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC& pso_desc,
    ID3D12PipelineState**               out_pso) noexcept {
    char err_buf[256]{};
    PortHostShader vs_host{};
    PortHostShader ps_host{};
    uint8_t*       rect_gs_ptr = nullptr;
    size_t         rect_gs_len = 0;

    if (vs_dxbc && vs_len > 0) {
        if (x64port_translate_shader(vs_dxbc, vs_len, &vs_host, err_buf, sizeof(err_buf)) != X64PORT_OK) {
            std::fprintf(stderr, "[x64port_dx12] VS translate failed: %s\n", err_buf);
            return E_FAIL;
        }
        pso_desc.VS = { vs_host.dxil_ptr, vs_host.dxil_len };
    }
    if (ps_dxbc && ps_len > 0) {
        if (x64port_translate_shader(ps_dxbc, ps_len, &ps_host, err_buf, sizeof(err_buf)) != X64PORT_OK) {
            std::fprintf(stderr, "[x64port_dx12] PS translate failed: %s\n", err_buf);
            x64port_host_shader_free(&vs_host);
            return E_FAIL;
        }
        pso_desc.PS = { ps_host.dxil_ptr, ps_host.dxil_len };
    }

    if (is_xbox_rect_list_pso_topology(xbox_topology_type) && vs_host.dxil_ptr) {
        if (x64port_rect_list_gs(vs_host.dxil_ptr, vs_host.dxil_len, ps_host.dxil_ptr, ps_host.dxil_len,
                                 &rect_gs_ptr, &rect_gs_len, err_buf, sizeof(err_buf)) == X64PORT_OK) {
            pso_desc.GS                    = { rect_gs_ptr, rect_gs_len };
            pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        }
    }

    for (UINT i = 0; i < pso_desc.NumRenderTargets && i < 8; ++i) {
        pso_desc.RTVFormats[i] = static_cast<DXGI_FORMAT>(
            translate_xbox_dxgi_format(static_cast<uint32_t>(pso_desc.RTVFormats[i])));
    }
    pso_desc.DSVFormat = static_cast<DXGI_FORMAT>(
        translate_xbox_dxgi_format(static_cast<uint32_t>(pso_desc.DSVFormat)));

    const HRESULT hr = device_->CreateGraphicsPipelineState(&pso_desc, IID_PPV_ARGS(out_pso));
    if (rect_gs_ptr) x64port_free_bytes(rect_gs_ptr, rect_gs_len);
    x64port_host_shader_free(&ps_host);
    x64port_host_shader_free(&vs_host);
    return hr;
}

HRESULT NativeDx12Hal::create_compute_pso_from_xbox(
    const uint8_t*        cs_dxbc,
    size_t                cs_len,
    ID3D12RootSignature*  root_sig,
    ID3D12PipelineState** out_pso) noexcept {
    char err_buf[256]{};
    PortHostShader cs_host{};
    if (x64port_translate_shader(cs_dxbc, cs_len, &cs_host, err_buf, sizeof(err_buf)) != X64PORT_OK) {
        std::fprintf(stderr, "[x64port_dx12] CS translate failed: %s\n", err_buf);
        return E_FAIL;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root_sig;
    desc.CS             = { cs_host.dxil_ptr, cs_host.dxil_len };
    const HRESULT hr    = device_->CreateComputePipelineState(&desc, IID_PPV_ARGS(out_pso));
    x64port_host_shader_free(&cs_host);
    return hr;
}

bool NativeDx12Hal::load_pipeline_library(const char* path) noexcept {
    std::vector<uint8_t> blob;
    if (FILE* f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz > 0) {
            blob.resize(static_cast<size_t>(sz));
            if (std::fread(blob.data(), 1, blob.size(), f) != blob.size()) {
                blob.clear();
            }
        }
        std::fclose(f);
    }
    if (!blob.empty() && SUCCEEDED(device_->CreatePipelineLibrary(blob.data(), blob.size(), IID_PPV_ARGS(&pso_lib_)))) {
        std::fprintf(stdout, "[x64port_dx12] Loaded PSO disk cache (%zu bytes).\n", blob.size());
        return true;
    }
    return SUCCEEDED(device_->CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&pso_lib_)));
}

bool NativeDx12Hal::save_pipeline_library() noexcept {
    if (!pso_lib_ || pso_cache_path_.empty()) return false;
    const size_t sz = pso_lib_->GetSerializedSize();
    if (sz == 0) return false;
    std::vector<uint8_t> blob(sz);
    if (FAILED(pso_lib_->Serialize(blob.data(), blob.size()))) {
        return false;
    }
    FILE* f = std::fopen(pso_cache_path_.c_str(), "wb");
    if (!f) return false;
    const bool ok = (std::fwrite(blob.data(), 1, blob.size(), f) == blob.size());
    std::fclose(f);
    return ok;
}

} // namespace x64port::dx12

#endif // _WIN32
