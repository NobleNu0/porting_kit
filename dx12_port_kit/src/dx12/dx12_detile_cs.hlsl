// dx12_detile_cs.hlsl — SM 6.6 GPU Compute Shader for RDNA2 (GFX10.3) Texture Detiling.
//
// Driven directly by `x64port_tex_get_detile_params()` (`victory-formats` MIT Mesa AddrLib
// `Gfx10Lib` equations & x/y/z pipe/bank XOR pattern tables). Runs on the GPU
// compute/copy pipeline to untile streamed console RDNA2 textures into
// linear staging rows or `D3D12_HEAP_TYPE_DEFAULT` GDDR7 VRAM with zero CPU bottleneck.
//
// Compile with DXC (Windows SDK):
//   dxc.exe -T cs_6_6 -E main -O3 dx12_detile_cs.hlsl -Fo dx12_detile_cs.dxil

struct DetileConstants {
    uint linearMode;
    uint elementBytes; // 1, 2, 4, 8, or 16 bytes per texel or BC 4x4 block
    uint width;        // Subresource width in elements
    uint height;       // Subresource height in elements
    uint depth;        // Subresource depth (1 for 2D/array slice, >1 for 3D)
    uint firstSlice;   // Array slice index (0 for 3D)
    uint slabDepth;    // Depth slices per thick 3D block (1 for thin 2D/3D)
    uint sliceSize;    // Bytes per slice in tiled source
    uint mipOffset;    // Byte offset of mip within slice
    uint pitch;        // Padded mip width in elements
    uint blockW;       // Tile block width in elements
    uint blockH;       // Tile block height in elements
    uint blockLog2;    // log2(tile block byte size: 8, 12, or 16)
    uint tailX;        // Mip-tail X offset in elements
    uint tailY;        // Mip-tail Y offset in elements
    uint linearRowPitch;
    uint linearDepthPitch;
    uint tableXOffset; // Offset into g_PatternTables (dwords)
    uint tableYOffset;
    uint tableZOffset;
};

ConstantBuffer<DetileConstants> g_Params : register(b0);

ByteAddressBuffer     g_TiledSrc      : register(t0);
StructuredBuffer<uint> g_PatternTables : register(t1);
RWByteAddressBuffer   g_LinearDst     : register(u0);

uint ComputeTiledAddress(uint x, uint y, uint z) {
    uint zAbs  = g_Params.firstSlice + z;
    uint slice = zAbs / g_Params.slabDepth;
    uint inner = zAbs % g_Params.slabDepth;
    uint base  = slice * g_Params.sliceSize + g_Params.mipOffset;

    if (g_Params.linearMode != 0u) {
        return base + (y * g_Params.pitch + x) * g_Params.elementBytes;
    }

    uint tx = x + g_Params.tailX;
    uint ty = y + g_Params.tailY;
    uint blocksPerRow = g_Params.pitch / g_Params.blockW;
    uint rowOff = ((ty / g_Params.blockH) * blocksPerRow) << g_Params.blockLog2;
    uint colOff = (tx / g_Params.blockW) << g_Params.blockLog2;

    uint px = g_PatternTables[g_Params.tableXOffset + (tx % g_Params.blockW)];
    uint py = g_PatternTables[g_Params.tableYOffset + (ty % g_Params.blockH)];
    uint pz = g_PatternTables[g_Params.tableZOffset + inner];
    return base + rowOff + colOff + (py | pz) + px;
}

// 8x8 = 64 threads (two exact Blackwell Wave32 warps per threadgroup).
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_Params.width || tid.y >= g_Params.height || tid.z >= g_Params.depth) {
        return;
    }

    uint srcByte = ComputeTiledAddress(tid.x, tid.y, tid.z);
    uint dstByte = tid.z * g_Params.linearDepthPitch
                 + tid.y * g_Params.linearRowPitch
                 + tid.x * g_Params.elementBytes;

    // Fast aligned copy paths for BC1/BC4 (8 B), BC3/BC5/BC6H/BC7/RGBA32 (16 B), RGBA8 (4 B).
    if (g_Params.elementBytes == 16u) {
        g_LinearDst.Store4(dstByte, g_TiledSrc.Load4(srcByte));
    } else if (g_Params.elementBytes == 8u) {
        g_LinearDst.Store2(dstByte, g_TiledSrc.Load2(srcByte));
    } else if (g_Params.elementBytes == 4u) {
        g_LinearDst.Store(dstByte, g_TiledSrc.Load(srcByte));
    } else if (g_Params.elementBytes == 2u) {
        // 16-bit elements: copy via aligned dword read-modify or pair on X even threads.
        // Dispatch width rounded to pairs for 1/2-byte formats when writing RWByteAddressBuffer.
        uint word = (g_TiledSrc.Load(srcByte & ~3u) >> ((srcByte & 3u) * 8u)) & 0xFFFFu;
        uint shift = (dstByte & 3u) * 8u;
        g_LinearDst.InterlockedAnd(dstByte & ~3u, ~(0xFFFFu << shift));
        g_LinearDst.InterlockedOr(dstByte & ~3u, word << shift);
    } else {
        uint b = (g_TiledSrc.Load(srcByte & ~3u) >> ((srcByte & 3u) * 8u)) & 0xFFu;
        uint shift = (dstByte & 3u) * 8u;
        g_LinearDst.InterlockedAnd(dstByte & ~3u, ~(0xFFu << shift));
        g_LinearDst.InterlockedOr(dstByte & ~3u, b << shift);
    }
}
