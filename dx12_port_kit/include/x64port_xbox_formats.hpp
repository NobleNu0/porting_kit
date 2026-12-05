#pragma once
/*
 * x64port_xbox_formats.hpp — Pure C++20 Xbox Scarlett -> PC DirectX 12 sanitization,
 * alignment, VRAM budgeting, and BVH prebuild sizing helpers.
 *
 * Zero Windows SDK dependencies so this header compiles and unit-tests cleanly on
 * macOS, Linux, and Windows x64.
 */

#include <algorithm>
#include <cstdint>

namespace x64port::dx12 {

// Standard DXGI_FORMAT constants relevant to Xbox Scarlett sanitization.
inline constexpr uint32_t kDxgiR32G8X24Typeless       = 19;
inline constexpr uint32_t kDxgiD32FloatS8X24Uint      = 20;
inline constexpr uint32_t kDxgiR32Typeless            = 39;
inline constexpr uint32_t kDxgiD32Float               = 40;
inline constexpr uint32_t kDxgiR24G8Typeless          = 44;
inline constexpr uint32_t kDxgiD24UnormS8Uint         = 45;
inline constexpr uint32_t kDxgiR24UnormX8Typeless     = 46;
inline constexpr uint32_t kDxgiX24TypelessG8Uint      = 47;
inline constexpr uint32_t kDxgiR16Typeless            = 53;
inline constexpr uint32_t kDxgiD16Unorm               = 55;

// Xbox-only 16-bit depth + 8-bit stencil formats (must map to 24+8 on desktop D3D12).
inline constexpr uint32_t kXboxDxgiR16G8Typeless      = 117;
inline constexpr uint32_t kXboxDxgiD16UnormS8Uint     = 118;
inline constexpr uint32_t kXboxDxgiR16UnormX8Typeless = 119;
inline constexpr uint32_t kXboxDxgiX16TypelessG8Uint  = 120;

// D3D12_RESOURCE_FLAGS bits.
inline constexpr uint32_t kD3d12FlagAllowRenderTarget    = 0x1u;
inline constexpr uint32_t kD3d12FlagAllowDepthStencil    = 0x2u;
inline constexpr uint32_t kD3d12FlagAllowUnorderedAccess = 0x4u;
inline constexpr uint32_t kD3d12FlagDenyShaderResource   = 0x8u;
inline constexpr uint32_t kD3d12XboxUpperFlagMask        = 0xFFFF0000u;

// Xbox-only Rectangle List topology values.
inline constexpr uint32_t kXboxPrimitiveTopologyRectList     = 17u;
inline constexpr uint32_t kXboxPipelineTopologyTypeRectList  = 19u;

// Desktop D3D12 constant-buffer alignment (256 bytes).
inline constexpr uint64_t kD3d12CbvAlignment = 256ull;

[[nodiscard]] constexpr uint32_t translate_xbox_dxgi_format(uint32_t fmt) noexcept {
    switch (fmt) {
        case kXboxDxgiR16G8Typeless:      return kDxgiR24G8Typeless;
        case kXboxDxgiD16UnormS8Uint:     return kDxgiD24UnormS8Uint;
        case kXboxDxgiR16UnormX8Typeless: return kDxgiR24UnormX8Typeless;
        case kXboxDxgiX16TypelessG8Uint:  return kDxgiX24TypelessG8Uint;
        default:                          return fmt;
    }
}

[[nodiscard]] constexpr bool is_depth_stencil_or_typeless_depth(uint32_t pc_fmt) noexcept {
    switch (pc_fmt) {
        case kDxgiR32G8X24Typeless:
        case kDxgiD32FloatS8X24Uint:
        case kDxgiR32Typeless:
        case kDxgiD32Float:
        case kDxgiR24G8Typeless:
        case kDxgiD24UnormS8Uint:
        case kDxgiR24UnormX8Typeless:
        case kDxgiX24TypelessG8Uint:
        case kDxgiD16Unorm:
            return true;
        default:
            return false;
    }
}

// Strip upper-16-bit Xbox D3D12XBOX_RESOURCE_FLAG_* bits and disallow UAV on depth formats
// (desktop D3D12 returns UINT64_MAX from GetResourceAllocationInfo or DEVICE_REMOVED).
[[nodiscard]] constexpr uint32_t sanitize_resource_flags(uint32_t xbox_flags, uint32_t pc_fmt) noexcept {
    uint32_t flags = xbox_flags & ~kD3d12XboxUpperFlagMask;
    const bool is_ds_target = (flags & kD3d12FlagAllowDepthStencil) != 0;
    if (is_ds_target || is_depth_stencil_or_typeless_depth(pc_fmt)) {
        if (is_ds_target || pc_fmt == kDxgiD32Float || pc_fmt == kDxgiD24UnormS8Uint ||
            pc_fmt == kDxgiD32FloatS8X24Uint || pc_fmt == kDxgiD16Unorm ||
            pc_fmt == kDxgiR32G8X24Typeless || pc_fmt == kDxgiR24G8Typeless) {
            flags &= ~kD3d12FlagAllowUnorderedAccess;
        }
    }
    return flags;
}

// Map Xbox custom tile layout values (0x100..0x1ff) to desktop D3D12_TEXTURE_LAYOUT_UNKNOWN (0).
[[nodiscard]] constexpr uint32_t sanitize_texture_layout(uint32_t xbox_layout) noexcept {
    if (xbox_layout >= 0x100u || xbox_layout == 2u || xbox_layout == 3u) {
        return 0u; // D3D12_TEXTURE_LAYOUT_UNKNOWN
    }
    return xbox_layout;
}

[[nodiscard]] constexpr uint64_t align_up(uint64_t value, uint64_t alignment) noexcept {
    return (value + alignment - 1ull) & ~(alignment - 1ull);
}

[[nodiscard]] constexpr uint64_t align_cbv_size(uint64_t bytes) noexcept {
    return bytes == 0 ? kD3d12CbvAlignment : align_up(bytes, kD3d12CbvAlignment);
}

[[nodiscard]] constexpr uint64_t align_cbv_offset(uint64_t offset) noexcept {
    return align_up(offset, kD3d12CbvAlignment);
}

[[nodiscard]] constexpr bool is_xbox_rect_list_pso_topology(uint32_t topo_type) noexcept {
    return topo_type == kXboxPipelineTopologyTypeRectList;
}

[[nodiscard]] constexpr bool is_xbox_rect_list_draw_topology(uint32_t prim_topo) noexcept {
    return prim_topo == kXboxPrimitiveTopologyRectList;
}

struct VramBudgetProfile {
    uint64_t streaming_pool_bytes;
    uint64_t d3d12ma_soft_cap_bytes;
    uint32_t console_profile; // 0 = Series X, 1 = Series S
};

// Choose desktop vs laptop/entry GPU VRAM budgets.
[[nodiscard]] constexpr VramBudgetProfile choose_vram_budget(uint64_t dedicated_vram_bytes) noexcept {
    constexpr uint64_t MiB = 1024ull * 1024ull;
    constexpr uint64_t GiB = 1024ull * MiB;
    if (dedicated_vram_bytes >= 15ull * GiB) {
        return { 6236ull * MiB, 13824ull * MiB, 0u };
    }
    if (dedicated_vram_bytes >= 11ull * GiB) {
        return { 4608ull * MiB, 10240ull * MiB, 0u };
    }
    return { 3072ull * MiB, 6656ull * MiB, 1u };
}

struct BvhPrebuildSizes {
    uint64_t result_data_max_bytes;
    uint64_t scratch_data_bytes;
    uint64_t update_scratch_data_bytes;
};

// Conservative 256-byte-aligned prebuild sizing for standalone XboxBvhBuilder fallback.
[[nodiscard]] constexpr BvhPrebuildSizes estimate_bvh_prebuild(
    uint32_t build_type, // 0 = TLAS, 1 = BLAS
    uint32_t num_descs,
    uint64_t total_primitives) noexcept {
    const uint64_t count = std::max<uint64_t>(
        build_type == 0 ? static_cast<uint64_t>(num_descs) : total_primitives, 1ull);
    const uint64_t bytes_per_item = (build_type == 0) ? 256ull : 192ull;
    const uint64_t result = align_up(256ull + count * bytes_per_item, 256ull);
    const uint64_t scratch = align_up(1024ull + count * 128ull, 256ull);
    const uint64_t update = align_up(512ull + count * 64ull, 256ull);
    return { result, scratch, update };
}

} // namespace x64port::dx12
