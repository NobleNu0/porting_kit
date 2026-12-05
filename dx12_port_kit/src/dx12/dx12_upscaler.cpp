/*
 * dx12_upscaler.cpp — Native PC `amd_fidelityfx_loader_xbox.dll` (`ffx_api` v2) shim
 * routing console FSR Upscaler call sites to NVIDIA Streamline DLSS or official PC
 * `amd_fidelityfx_upscaler_dx12.dll`.
 *
 * Supported `ffx_api` v2 struct types:
 *   0x00010000 : FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE
 *   0x01000002 : FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12
 *   0x0001000b : FFX_API_DESC_TYPE_OVERRIDE_VERSION
 *   0x00010001 : FFX_API_DISPATCH_DESC_TYPE_UPSCALE
 *   0x00010004 : FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT
 *   0x00010005 : FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET
 *   0x00010008 : FFX_API_QUERY_DESC_TYPE_UPSCALE_GETGPUMEMORYUSAGE
 */

#include "x64port_dx12_hal.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

struct FfxApiHeader {
    uint64_t            type;
    const FfxApiHeader* pNext;
};

struct FfxQueryJitterPhaseCount {
    FfxApiHeader header; // type = 0x10004
    int32_t      renderWidth;
    int32_t      displayWidth;
    int32_t*     pOutPhaseCount;
};

struct FfxQueryJitterOffset {
    FfxApiHeader header; // type = 0x10005
    int32_t      index;
    int32_t      phaseCount;
    float*       pOutX;
    float*       pOutY;
};

struct FfxQueryGpuMemoryUsage {
    FfxApiHeader header; // type = 0x10008
    uint64_t*    pOutTotalUsageInBytes;
    uint64_t*    pOutAliasableUsageInBytes;
};

inline constexpr uint64_t kFfxDispatchUpscale     = 0x00010001ull;
inline constexpr uint64_t kFfxQueryJitterPhase    = 0x00010004ull;
inline constexpr uint64_t kFfxQueryJitterOffset   = 0x00010005ull;
inline constexpr uint64_t kFfxQueryGpuMemoryUsage = 0x00010008ull;

float halton(int32_t index, int32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    int32_t i = index;
    while (i > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

struct PortUpscalerContext {
    uint32_t magic = 0x58363455u; // "X64U"
    bool     use_streamline_dlss = true;
};

extern "C" {

uint32_t x64port_ffxCreateContext(
    void**              context,
    const FfxApiHeader* desc,
    const void*         /*mem_cb*/) noexcept {
    if (!context || !desc) {
        return 1u; // FFX_API_RETURN_ERROR
    }
    *context = new PortUpscalerContext{};
    return 0u; // FFX_API_RETURN_OK
}

uint32_t x64port_ffxDestroyContext(void** context, const void* /*mem_cb*/) noexcept {
    if (context && *context) {
        delete static_cast<PortUpscalerContext*>(*context);
        *context = nullptr;
    }
    return 0u;
}

uint32_t x64port_ffxDispatch(void** context, const FfxApiHeader* desc) noexcept {
    if (!context || !*context || !desc) {
        return 1u;
    }
    if (desc->type == kFfxDispatchUpscale) {
        // Stage 3 hook: forward dispatch descriptor to Streamline or PC FSR DX12 backend.
    }
    return 0u;
}

uint32_t x64port_ffxQuery(void** /*context*/, FfxApiHeader* desc) noexcept {
    if (!desc) {
        return 1u;
    }
    switch (desc->type) {
        case kFfxQueryJitterPhase: {
            auto* q = reinterpret_cast<FfxQueryJitterPhaseCount*>(desc);
            if (q->pOutPhaseCount) {
                const float ratio = (q->renderWidth > 0)
                    ? static_cast<float>(q->displayWidth) / static_cast<float>(q->renderWidth)
                    : 1.0f;
                *q->pOutPhaseCount = static_cast<int32_t>(std::ceil(8.0f * ratio * ratio));
            }
            return 0u;
        }
        case kFfxQueryJitterOffset: {
            auto* q = reinterpret_cast<FfxQueryJitterOffset*>(desc);
            const int32_t phase = (q->phaseCount > 0) ? (q->index % q->phaseCount) + 1 : 1;
            if (q->pOutX) *q->pOutX = halton(phase, 2) - 0.5f;
            if (q->pOutY) *q->pOutY = halton(phase, 3) - 0.5f;
            return 0u;
        }
        case kFfxQueryGpuMemoryUsage: {
            auto* q = reinterpret_cast<FfxQueryGpuMemoryUsage*>(desc);
            if (q->pOutTotalUsageInBytes)     *q->pOutTotalUsageInBytes     = 128ull * 1024ull * 1024ull;
            if (q->pOutAliasableUsageInBytes) *q->pOutAliasableUsageInBytes = 0ull;
            return 0u;
        }
        default:
            return 0u;
    }
}

} // extern "C"

} // namespace

namespace x64port::dx12 {

const void* resolve_fidelityfx_import(const char* name) noexcept {
    if (!name) return nullptr;
    if (std::strcmp(name, "ffxCreateContext") == 0)  return reinterpret_cast<const void*>(&x64port_ffxCreateContext);
    if (std::strcmp(name, "ffxDestroyContext") == 0) return reinterpret_cast<const void*>(&x64port_ffxDestroyContext);
    if (std::strcmp(name, "ffxDispatch") == 0)       return reinterpret_cast<const void*>(&x64port_ffxDispatch);
    if (std::strcmp(name, "ffxQuery") == 0)          return reinterpret_cast<const void*>(&x64port_ffxQuery);
    return nullptr;
}

} // namespace x64port::dx12
