#pragma once
/*
 * x64port_assets.h — C-ABI interface to the standalone Rust asset library.
 *
 * Wraps x64port-formats (MIT Mesa AddrLib Gfx10Lib texture layouts/detiling,
 * BCPack BC1/3/4/5/6H/7 rANS decoding, and XMA2 audio decoding) and zlib.
 * Console shader -> SM 6.6 DXIL translation is not part of this kit: register an
 * external translator with x64port_register_shader_translator(); the shader
 * entry points below forward to it and return X64PORT_ERR_UNSUPPORTED while none
 * is registered.
 *
 * License: GPL-3.0-or-later (inherits x64port-formats).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(X64PORT_ASSETS_DLL_IMPORT)
#define X64PORT_ASSETS_API __declspec(dllimport)
#elif defined(_WIN32) && defined(X64PORT_ASSETS_DLL_EXPORT)
#define X64PORT_ASSETS_API __declspec(dllexport)
#else
#define X64PORT_ASSETS_API
#endif

typedef enum PortStatus {
    X64PORT_OK = 0,
    X64PORT_ERR_INVALID_ARG = -1,
    X64PORT_ERR_NOT_DXBC = -2,
    X64PORT_ERR_MALFORMED = -3,
    X64PORT_ERR_ISA = -4,
    X64PORT_ERR_UNSUPPORTED = -5,
    X64PORT_ERR_BUFFER_TOO_SMALL = -6,
    X64PORT_ERR_CODEC = -7,
} PortStatus;

typedef enum PortHwStage {
    X64PORT_STAGE_LS = 0,
    X64PORT_STAGE_HS = 1,
    X64PORT_STAGE_ES = 2,
    X64PORT_STAGE_GS = 3,
    X64PORT_STAGE_VS = 4,
    X64PORT_STAGE_PS = 5,
    X64PORT_STAGE_MS = 6,
    X64PORT_STAGE_CS = 7,
} PortHwStage;

typedef enum PortRootType {
    X64PORT_ROOT_CONSTANTS = 0,
    X64PORT_ROOT_DESCRIPTOR = 1,
    X64PORT_ROOT_TABLE = 2,
    X64PORT_ROOT_IMMEDIATE_SAMPLER = 3,
    X64PORT_ROOT_RESOURCE_HEAP = 4,
    X64PORT_ROOT_SAMPLER_HEAP = 5,
    X64PORT_ROOT_OTHER = 6,
} PortRootType;

typedef enum PortTexDim {
    X64PORT_TEX_1D = 0,
    X64PORT_TEX_2D = 1,
    X64PORT_TEX_3D = 2,
} PortTexDim;

typedef enum PortPipeConfig {
    X64PORT_PIPE_SERIES_S_8P4PK  = 0,  /* Pipes8Packers4 */
    X64PORT_PIPE_SERIES_X_32P8PK = 1,  /* Pipes32Packers8 (Series X default) */
} PortPipeConfig;

typedef struct PortUserData {
    uint32_t index;     /* User-data dword index in b0, space 0 */
    uint8_t  slot;      /* Title root parameter index */
    uint8_t  root_type; /* PortRootType */
    uint16_t _pad;
    uint32_t dword;     /* Dword offset within root parameter */
} PortUserData;

typedef struct PortStaticSampler {
    uint32_t filter;
    uint32_t address[3]; /* U, V, W */
    float    mip_lod_bias;
    uint32_t max_anisotropy;
    uint32_t comparison;
    uint32_t border;
    float    min_lod;
    float    max_lod;
} PortStaticSampler;

typedef struct PortHostShader {
    uint32_t           stage; /* PortHwStage */
    uint32_t           user_data_dwords;
    uint8_t*           dxil_ptr;
    size_t             dxil_len;
    PortUserData*      user_data_ptr;
    size_t             user_data_len;
    PortStaticSampler* static_samplers_ptr;
    size_t             static_samplers_len;
    uint8_t*           root_cbvs_ptr;
    size_t             root_cbvs_len;
    uint8_t*           root_srvs_ptr;
    size_t             root_srvs_len;
    uint8_t*           root_uavs_ptr;
    size_t             root_uavs_len;
    uint32_t*          code_table_ptr;
    size_t             code_table_len;
    uint8_t            cache_key_blake3[32];
} PortHostShader;

typedef struct PortTexDesc {
    uint32_t dimension;      /* PortTexDim */
    uint32_t width;          /* Texels */
    uint32_t height;         /* Texels */
    uint32_t depth_or_array; /* Depth for 3D, array count otherwise */
    uint32_t mips;           /* 0 = full mip chain */
    uint32_t dxgi_format;    /* DXGI_FORMAT integer */
    uint32_t samples;        /* >= 1 */
    uint32_t swizzle;        /* RDNA2 ADDR_SW_* mode (0..27) */
} PortTexDesc;

typedef struct PortMipInfo {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t pitch;
    uint32_t rows;
    uint32_t depth_pitch;
    uint64_t offset;
    uint8_t  in_tail;
    uint8_t  _pad[3];
    uint32_t tail_offset;
    uint32_t tail_x;
    uint32_t tail_y;
} PortMipInfo;

typedef struct PortTexLayoutInfo {
    uint64_t total_size;
    uint64_t alignment;
    uint64_t slice_size;
    uint32_t slices;
    uint32_t block_w;
    uint32_t block_h;
    uint32_t block_d;
    uint32_t first_tail_mip;
    uint32_t mip_count;
    uint32_t element_bytes;
    uint32_t block_texels;
    uint8_t  thick;
    uint8_t  addressable;
    uint8_t  _pad[2];
} PortTexLayoutInfo;

typedef struct PortDetileParams {
    uint32_t linear;
    uint32_t element_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t first;
    uint32_t slab;
    uint32_t slice_size;
    uint32_t mip_offset;
    uint32_t pitch;
    uint32_t block_w;
    uint32_t block_h;
    uint32_t block_log2;
    uint32_t tail_x;
    uint32_t tail_y;
    uint32_t table_lens[3]; /* Lengths of x, y, z pattern tables */
} PortDetileParams;

/* ---- Initialization & Shader Translation (forwarded to a registered translator) ---- */

/* An external console-shader -> DXIL translator. Every entry is optional (NULL =
 * that call returns X64PORT_ERR_UNSUPPORTED). Buffers the translator hands out are
 * released through its own shader_free / free_bytes. */
typedef struct PortShaderTranslator {
    void    (*init_gpu)(uint32_t max_wave, int32_t is_rdna);
    int32_t (*translate)(const uint8_t* dxbc_ptr, size_t dxbc_len, PortHostShader* out_shader,
                         char* err_buf, size_t err_buf_len);
    void    (*shader_free)(PortHostShader* shader);
    int32_t (*rect_list_gs)(const uint8_t* vs_dxil_ptr, size_t vs_dxil_len,
                            const uint8_t* ps_dxil_ptr, size_t ps_dxil_len,
                            uint8_t** out_dxil_ptr, size_t* out_dxil_len,
                            char* err_buf, size_t err_buf_len);
    void    (*free_bytes)(uint8_t* ptr, size_t len);
    int32_t (*validate_dxil)(uint8_t* dxil_ptr, size_t dxil_len, char* err_buf, size_t err_buf_len);
} PortShaderTranslator;

/* Register (copied) or, with NULL, unregister the external shader translator. */
X64PORT_ASSETS_API void x64port_register_shader_translator(const PortShaderTranslator* translator);

/* Record the host GPU's widest wave and vendor; passed on to the translator. */
X64PORT_ASSETS_API void x64port_assets_init_gpu(uint32_t max_wave, int is_rdna);

/* Translate an Xbox Scarlett DXBC/FSSM/FSPX container into SM 6.6 DXIL + bindings (via the translator). */
X64PORT_ASSETS_API int32_t x64port_translate_shader(
    const uint8_t*  dxbc_ptr,
    size_t          dxbc_len,
    PortHostShader* out_shader,
    char*           err_buf,
    size_t          err_buf_len);

/* Release all heap buffers owned by a PortHostShader returned from x64port_translate_shader. */
X64PORT_ASSETS_API void x64port_host_shader_free(PortHostShader* shader);

/* Generate the gs_6_6 geometry shader that expands Xbox Rectangle Lists (topology 19). */
X64PORT_ASSETS_API int32_t x64port_rect_list_gs(
    const uint8_t* vs_dxil_ptr,
    size_t         vs_dxil_len,
    const uint8_t* ps_dxil_ptr, /* Optional (may be NULL) */
    size_t         ps_dxil_len,
    uint8_t**      out_dxil_ptr,
    size_t*        out_dxil_len,
    char*          err_buf,
    size_t         err_buf_len);

X64PORT_ASSETS_API void x64port_free_bytes(uint8_t* ptr, size_t len);

/* Validate and sign a DXIL container in place (via the translator, e.g. Windows dxil.dll). */
X64PORT_ASSETS_API int32_t x64port_validate_dxil(
    uint8_t* dxil_ptr,
    size_t   dxil_len,
    char*    err_buf,
    size_t   err_buf_len);

/* ---- BCPack Texture Decompression ---- */

/* Decode a BCPack stream (bc_format: 1, 3, 4, 5, 6, or 7) into linear BC blocks. */
X64PORT_ASSETS_API int32_t x64port_bcpack_decode(
    uint8_t        bc_format,
    const uint8_t* src_ptr,
    size_t         src_len,
    uint8_t*       dst_ptr,
    size_t         dst_len);

/* Inflate raw deflate or zlib-wrapped compressed data into a caller-supplied buffer. */
X64PORT_ASSETS_API int32_t x64port_zlib_decompress(
    const uint8_t* src_ptr,
    size_t         src_len,
    uint8_t*       dst_ptr,
    size_t         dst_len,
    size_t*        out_written);

/* ---- RDNA2 Texture Addressing & Detiling (Mesa AddrLib Gfx10Lib) ---- */

X64PORT_ASSETS_API int32_t x64port_tex_layout_swizzle(
    uint32_t  dimension,
    uint32_t  d3d12_layout,
    uint32_t  flags, /* bit 0 = ALLOW_RENDER_TARGET, bit 1 = ALLOW_DEPTH_STENCIL */
    uint32_t* out_swizzle);

/* Returns 0x100 | swizzle_mode matching Xbox D3D12_TEXTURE_LAYOUT. */
X64PORT_ASSETS_API int32_t x64port_tex_suggest_swizzle(
    uint32_t  dimension,
    uint32_t  d3d12_layout,
    uint32_t  flags,
    uint32_t* out_swizzle_layout);

X64PORT_ASSETS_API int32_t x64port_tex_compute_layout(
    const PortTexDesc* desc,
    uint32_t           pipe_config, /* PortPipeConfig */
    PortTexLayoutInfo* out_info,
    PortMipInfo*       out_mips,    /* Optional (may be NULL) */
    uint32_t           max_mips);

X64PORT_ASSETS_API int32_t x64port_tex_detile_cpu(
    const PortTexDesc* desc,
    uint32_t           pipe_config,
    uint32_t           mip,
    uint32_t           slice,
    const uint8_t*     tiled_ptr,
    size_t             tiled_len,
    uint8_t*           linear_ptr,
    size_t             linear_len,
    size_t             row_pitch,
    size_t             depth_pitch);

X64PORT_ASSETS_API int32_t x64port_tex_tile_cpu(
    const PortTexDesc* desc,
    uint32_t           pipe_config,
    uint32_t           mip,
    uint32_t           slice,
    const uint8_t*     linear_ptr,
    size_t             linear_len,
    size_t             row_pitch,
    size_t             depth_pitch,
    uint8_t*           tiled_ptr,
    size_t             tiled_len);

X64PORT_ASSETS_API int32_t x64port_tex_mip_layout(
    const PortTexDesc* desc,
    uint32_t           pipe_config,
    uint32_t           mip,
    uint64_t*          out_offset,
    uint64_t*          out_size,
    uint64_t*          out_slice_size,
    uint32_t*          out_pitch_bytes,
    uint32_t*          out_width_elems,
    uint32_t*          out_height_elems);

/* Extract GPU compute-shader detile parameters + x/y/z AddrLib XOR tables. */
X64PORT_ASSETS_API int32_t x64port_tex_get_detile_params(
    const PortTexDesc* desc,
    uint32_t           pipe_config,
    uint32_t           mip,
    uint32_t           slice,
    PortDetileParams*  out_params,
    uint32_t*          out_table_x,
    size_t             max_x,
    uint32_t*          out_table_y,
    size_t             max_y,
    uint32_t*          out_table_z,
    size_t             max_z);

/* ---- XMA2 Audio Decoding ---- */

typedef struct PortXmaDecoder PortXmaDecoder;

X64PORT_ASSETS_API PortXmaDecoder* x64port_xma_decoder_create(uint32_t channels, uint32_t sample_rate);
X64PORT_ASSETS_API void            x64port_xma_decoder_reset(PortXmaDecoder* dec);
X64PORT_ASSETS_API void            x64port_xma_decoder_destroy(PortXmaDecoder* dec);

/* Decode one XMA2 packet buffer starting at `start_bit` into interleaved i16 PCM.
 * Writes total i16 samples produced to `*out_samples_written`. */
X64PORT_ASSETS_API int32_t x64port_xma_decoder_decode_stream(
    PortXmaDecoder* dec,
    const uint8_t*  packets_ptr,
    size_t          packets_len,
    size_t          start_bit,
    int16_t*        pcm_out,
    size_t          pcm_cap_samples,
    size_t*         out_samples_written);

#ifdef __cplusplus
}
#endif
