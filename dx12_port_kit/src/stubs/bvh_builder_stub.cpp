/*
 * bvh_builder_stub.cpp — Standalone 7-method XboxBvhBuilder.dll compatibility layer.
 *
 * Mangled C++ imports implemented:
 *   1. ??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z
 *   2. ??1XboxBvhBuilder@@QEAA@XZ
 *   3. ?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z
 *   4. ?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z
 *   5. ?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z
 *   6. ?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z
 *   7. ?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z
 */

#include "x64port.hpp"
#include "x64port_xbox_formats.hpp"

#include <cstdint>
#include <cstring>

namespace {

struct PortRaytracingGeomDesc {
    uint32_t Type;  // 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS
    uint32_t Flags;
    union {
        struct {
            uint64_t Transform3x4;
            uint32_t IndexFormat;
            uint32_t VertexFormat;
            uint32_t IndexCount;
            uint32_t VertexCount;
            uint64_t IndexBuffer;
            uint64_t VertexBufferStart;
            uint64_t VertexBufferStride;
        } Triangles;
        struct {
            uint64_t AABBCount;
            uint64_t AABBStart;
            uint64_t AABBStride;
        } AABBs;
    };
};

struct PortRaytracingInputs {
    uint32_t Type;        // 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL
    uint32_t Flags;
    uint32_t NumDescs;
    uint32_t DescsLayout; // 0 = ARRAY, 1 = ARRAY_OF_POINTERS
    union {
        uint64_t                      InstanceDescs;
        const PortRaytracingGeomDesc* pGeometryDescs;
        const PortRaytracingGeomDesc* const* ppGeometryDescs;
    };
};

struct PortRaytracingPrebuildInfo {
    uint64_t ResultDataMaxSizeInBytes;
    uint64_t ScratchDataSizeInBytes;
    uint64_t UpdateScratchDataSizeInBytes;
};

struct PortXboxBvhBuilderObj {
    void*    device;
    uint8_t  use_64bit_morton;
    uint8_t  init_flag;
    uint8_t  reserved[6];
};

extern "C" {

PortXboxBvhBuilderObj* x64port_bvh_ctor(PortXboxBvhBuilderObj* self, void* device, bool flag) noexcept {
    if (self) {
        self->device           = device;
        self->use_64bit_morton = 0;
        self->init_flag        = flag ? 1u : 0u;
    }
    return self;
}

void x64port_bvh_dtor(PortXboxBvhBuilderObj* self) noexcept {
    if (self) {
        self->device = nullptr;
    }
}

void x64port_bvh_set_morton64(PortXboxBvhBuilderObj* self, bool enable) noexcept {
    if (self) {
        self->use_64bit_morton = enable ? 1u : 0u;
    }
}

void x64port_bvh_get_prebuild_info(
    PortXboxBvhBuilderObj*       /*self*/,
    const PortRaytracingInputs*  inputs,
    const void*                  /*xdxr_stream_desc*/,
    PortRaytracingPrebuildInfo*  out_info) noexcept {
    if (!out_info) {
        return;
    }
    if (!inputs) {
        out_info->ResultDataMaxSizeInBytes     = 256;
        out_info->ScratchDataSizeInBytes       = 1024;
        out_info->UpdateScratchDataSizeInBytes = 512;
        return;
    }

    uint64_t total_prims = 0;
    if (inputs->Type == 0) {
        total_prims = inputs->NumDescs;
    } else if (inputs->NumDescs > 0) {
        for (uint32_t i = 0; i < inputs->NumDescs; ++i) {
            const PortRaytracingGeomDesc* g = nullptr;
            if (inputs->DescsLayout == 0 && inputs->pGeometryDescs) {
                g = &inputs->pGeometryDescs[i];
            } else if (inputs->DescsLayout == 1 && inputs->ppGeometryDescs) {
                g = inputs->ppGeometryDescs[i];
            }
            if (!g) continue;
            if (g->Type == 0) {
                const uint64_t count = g->Triangles.IndexCount ? g->Triangles.IndexCount : g->Triangles.VertexCount;
                total_prims += (count + 2ull) / 3ull;
            } else {
                total_prims += g->AABBs.AABBCount;
            }
        }
    }

    const auto sizes = x64port::dx12::estimate_bvh_prebuild(inputs->Type, inputs->NumDescs, total_prims);
    out_info->ResultDataMaxSizeInBytes     = sizes.result_data_max_bytes;
    out_info->ScratchDataSizeInBytes       = sizes.scratch_data_bytes;
    out_info->UpdateScratchDataSizeInBytes = sizes.update_scratch_data_bytes;
}

void x64port_bvh_build_batched2x(
    PortXboxBvhBuilderObj* /*self*/,
    void*                  /*cmd_list6*/,
    uint32_t               /*num_descs*/,
    const void*            /*batched_descs*/) noexcept {}

void x64port_bvh_copy(
    PortXboxBvhBuilderObj* /*self*/,
    void*                  /*cmd_list4*/,
    uint64_t               /*dest_va*/,
    uint64_t               /*src_va*/,
    uint32_t               /*copy_mode*/) noexcept {}

int32_t x64port_bvh_rehydrate_batched2x(
    PortXboxBvhBuilderObj* /*self*/,
    void*                  /*cmd_list8*/,
    uint32_t               /*num_descs*/,
    const void*            /*descs*/,
    const uint64_t*        /*dehydrated_vas*/) noexcept {
    return 0; // S_OK
}

} // extern "C"

struct NamedSymbol {
    const char* name;
    const void* fn;
};

const NamedSymbol kBvhExports[] = {
    {
        "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
        reinterpret_cast<const void*>(&x64port_bvh_ctor),
    },
    {
        "??1XboxBvhBuilder@@QEAA@XZ",
        reinterpret_cast<const void*>(&x64port_bvh_dtor),
    },
    {
        "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
        reinterpret_cast<const void*>(&x64port_bvh_build_batched2x),
    },
    {
        "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
        reinterpret_cast<const void*>(&x64port_bvh_copy),
    },
    {
        "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
        reinterpret_cast<const void*>(&x64port_bvh_get_prebuild_info),
    },
    {
        "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
        reinterpret_cast<const void*>(&x64port_bvh_rehydrate_batched2x),
    },
    {
        "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
        reinterpret_cast<const void*>(&x64port_bvh_set_morton64),
    },
};

} // namespace

namespace x64port {

const void* resolve_bvh_builder_import(const char* mangled_name) noexcept {
    if (!mangled_name) return nullptr;
    for (const auto& entry : kBvhExports) {
        if (std::strcmp(entry.name, mangled_name) == 0) {
            return entry.fn;
        }
    }
    return nullptr;
}

} // namespace x64port
