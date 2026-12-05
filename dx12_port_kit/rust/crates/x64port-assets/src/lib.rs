//! Standalone C-ABI library exposing `x64port-formats` (texture layouts, BCPack,
//! XMA2) and zlib for native Windows x64 C++20 DirectX 12 ports
//! (`x64port_native.exe`).
//!
//! Shader translation is not part of this kit. A translator is supplied at runtime
//! through `x64port_register_shader_translator`; the `x64port_translate_shader`
//! family forwards to it and reports `X64PORT_ERR_UNSUPPORTED` while none is
//! registered.
//!
//! License: GPL-3.0-or-later.

#![allow(clippy::missing_safety_doc)]

use std::ptr;
use std::slice;
use std::ffi::c_char;
use std::sync::{OnceLock, RwLock};

use x64port_formats::bcpack;
use x64port_formats::texture::{self, Desc, Dimension, Layout, PipeConfig, Swizzle};
use x64port_formats::xma;

pub const X64PORT_OK: i32 = 0;
pub const X64PORT_ERR_INVALID_ARG: i32 = -1;
pub const X64PORT_ERR_NOT_DXBC: i32 = -2;
pub const X64PORT_ERR_MALFORMED: i32 = -3;
pub const X64PORT_ERR_ISA: i32 = -4;
pub const X64PORT_ERR_UNSUPPORTED: i32 = -5;
pub const X64PORT_ERR_BUFFER_TOO_SMALL: i32 = -6;
pub const X64PORT_ERR_CODEC: i32 = -7;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PortUserData {
    pub index: u32,
    pub slot: u8,
    pub root_type: u8,
    pub _pad: u16,
    pub dword: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PortStaticSampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

#[repr(C)]
pub struct PortHostShader {
    pub stage: u32,
    pub user_data_dwords: u32,
    pub dxil_ptr: *mut u8,
    pub dxil_len: usize,
    pub user_data_ptr: *mut PortUserData,
    pub user_data_len: usize,
    pub static_samplers_ptr: *mut PortStaticSampler,
    pub static_samplers_len: usize,
    pub root_cbvs_ptr: *mut u8,
    pub root_cbvs_len: usize,
    pub root_srvs_ptr: *mut u8,
    pub root_srvs_len: usize,
    pub root_uavs_ptr: *mut u8,
    pub root_uavs_len: usize,
    pub code_table_ptr: *mut u32,
    pub code_table_len: usize,
    pub cache_key_blake3: [u8; 32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PortTexDesc {
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    pub depth_or_array: u32,
    pub mips: u32,
    pub dxgi_format: u32,
    pub samples: u32,
    pub swizzle: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PortMipInfo {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    pub offset: u64,
    pub in_tail: u8,
    pub _pad: [u8; 3],
    pub tail_offset: u32,
    pub tail_x: u32,
    pub tail_y: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PortTexLayoutInfo {
    pub total_size: u64,
    pub alignment: u64,
    pub slice_size: u64,
    pub slices: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_d: u32,
    pub first_tail_mip: u32,
    pub mip_count: u32,
    pub element_bytes: u32,
    pub block_texels: u32,
    pub thick: u8,
    pub addressable: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PortDetileParams {
    pub linear: u32,
    pub element_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub first: u32,
    pub slab: u32,
    pub slice_size: u32,
    pub mip_offset: u32,
    pub pitch: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_log2: u32,
    pub tail_x: u32,
    pub tail_y: u32,
    pub table_lens: [u32; 3],
}

pub struct PortXmaDecoder {
    inner: xma::Decoder,
}

fn bcpack_tables() -> Result<&'static bcpack::Tables, bcpack::Error> {
    static TABLES: OnceLock<Result<bcpack::Tables, bcpack::Error>> = OnceLock::new();
    match TABLES.get_or_init(bcpack::Tables::builtin) {
        Ok(t) => Ok(t),
        Err(e) => Err(*e),
    }
}

fn write_err(err_buf: *mut c_char, err_buf_len: usize, msg: &str) {
    if err_buf.is_null() || err_buf_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_buf_len - 1);
    // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf.cast::<u8>(), n);
        *err_buf.add(n) = 0;
    }
}

fn map_dim(d: u32) -> Option<Dimension> {
    match d {
        0 => Some(Dimension::Tex1d),
        1 => Some(Dimension::Tex2d),
        2 => Some(Dimension::Tex3d),
        _ => None,
    }
}

fn map_pipe_config(cfg: u32) -> PipeConfig {
    match cfg {
        0 => PipeConfig::Pipes8Packers4,
        _ => PipeConfig::Pipes32Packers8,
    }
}

fn build_layout(desc: &PortTexDesc, pipe_config: u32) -> Result<(Layout, texture::Format), i32> {
    let dim = map_dim(desc.dimension).ok_or(X64PORT_ERR_INVALID_ARG)?;
    let fmt = texture::format(desc.dxgi_format).ok_or(X64PORT_ERR_INVALID_ARG)?;
    let depth3d = if dim == Dimension::Tex3d {
        desc.depth_or_array
    } else {
        1
    };
    let mips = if desc.mips == 0 {
        32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros()
    } else {
        desc.mips
    };
    let d = Desc {
        dimension: dim,
        width: desc.width,
        height: desc.height,
        depth: desc.depth_or_array,
        mips,
        element_bytes: fmt.bytes,
        block: fmt.block,
        samples: desc.samples.max(1),
        swizzle: Swizzle(desc.swizzle),
    };
    let mut layout = Layout::new(&d).map_err(|e| match e {
        texture::Error::Invalid => X64PORT_ERR_INVALID_ARG,
        texture::Error::Unsupported => X64PORT_ERR_UNSUPPORTED,
        texture::Error::TooSmall => X64PORT_ERR_BUFFER_TOO_SMALL,
    })?;
    if d.swizzle.xor() {
        layout.configure_xor(map_pipe_config(pipe_config));
    }
    Ok((layout, fmt))
}

/// Deterministic BLAKE3 cache key of a console shader container.
pub fn compute_cache_key(dxbc: &[u8]) -> [u8; 32] {
    *blake3::hash(dxbc).as_bytes()
}

pub type TranslateFn = unsafe extern "C" fn(*const u8, usize, *mut PortHostShader, *mut c_char, usize) -> i32;
pub type ShaderFreeFn = unsafe extern "C" fn(*mut PortHostShader);
pub type RectListGsFn =
    unsafe extern "C" fn(*const u8, usize, *const u8, usize, *mut *mut u8, *mut usize, *mut c_char, usize) -> i32;
pub type FreeBytesFn = unsafe extern "C" fn(*mut u8, usize);
pub type ValidateDxilFn = unsafe extern "C" fn(*mut u8, usize, *mut c_char, usize) -> i32;
pub type InitGpuFn = unsafe extern "C" fn(u32, i32);

/// An external console-shader -> DXIL translator. Every entry is optional; a
/// missing entry makes the matching `x64port_*` call report
/// `X64PORT_ERR_UNSUPPORTED`. Buffers a translator hands out (`PortHostShader`
/// fields, `rect_list_gs` output) are released through its own `shader_free`
/// and `free_bytes`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PortShaderTranslator {
    pub init_gpu: Option<InitGpuFn>,
    pub translate: Option<TranslateFn>,
    pub shader_free: Option<ShaderFreeFn>,
    pub rect_list_gs: Option<RectListGsFn>,
    pub free_bytes: Option<FreeBytesFn>,
    pub validate_dxil: Option<ValidateDxilFn>,
}

static TRANSLATOR: RwLock<Option<PortShaderTranslator>> = RwLock::new(None);
static HOST_GPU: RwLock<Option<(u32, i32)>> = RwLock::new(None);

fn translator() -> Option<PortShaderTranslator> {
    TRANSLATOR.read().ok().and_then(|t| *t)
}

const NO_TRANSLATOR: &str = "no shader translator registered (x64port_register_shader_translator)";

/// Register (or, with NULL, unregister) the external shader translator. The
/// struct is copied. A host GPU configured earlier through
/// `x64port_assets_init_gpu` is passed on to the new translator at once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_register_shader_translator(t: *const PortShaderTranslator) {
    // SAFETY: Caller passes NULL or a valid `PortShaderTranslator`.
    let t = if t.is_null() { None } else { Some(unsafe { *t }) };
    if let Ok(mut slot) = TRANSLATOR.write() {
        *slot = t;
    }
    if let (Some(PortShaderTranslator { init_gpu: Some(f), .. }), Some((wave, rdna))) =
        (t, HOST_GPU.read().ok().and_then(|g| *g))
    {
        // SAFETY: The registered translator's entry points are callable.
        unsafe { f(wave, rdna) };
    }
}

/// Record the host GPU's widest wave and vendor for the translator.
#[unsafe(no_mangle)]
pub extern "C" fn x64port_assets_init_gpu(max_wave: u32, is_rdna: i32) {
    if let Ok(mut g) = HOST_GPU.write() {
        *g = Some((max_wave, is_rdna));
    }
    if let Some(PortShaderTranslator { init_gpu: Some(f), .. }) = translator() {
        // SAFETY: The registered translator's entry points are callable.
        unsafe { f(max_wave, is_rdna) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_translate_shader(
    dxbc_ptr: *const u8,
    dxbc_len: usize,
    out_shader: *mut PortHostShader,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if dxbc_ptr.is_null() || dxbc_len == 0 || out_shader.is_null() {
        write_err(err_buf, err_buf_len, "invalid null pointer or empty shader");
        return X64PORT_ERR_INVALID_ARG;
    }
    let Some(f) = translator().and_then(|t| t.translate) else {
        write_err(err_buf, err_buf_len, NO_TRANSLATOR);
        return X64PORT_ERR_UNSUPPORTED;
    };
    // SAFETY: Arguments checked above; `out_shader` is writable per the caller.
    let rc = unsafe {
        ptr::write_bytes(out_shader, 0, 1);
        f(dxbc_ptr, dxbc_len, out_shader, err_buf, err_buf_len)
    };
    if rc == X64PORT_OK {
        // SAFETY: Caller guarantees `dxbc_ptr` is readable for `dxbc_len` bytes.
        let dxbc = unsafe { slice::from_raw_parts(dxbc_ptr, dxbc_len) };
        // SAFETY: The translator initialized `*out_shader`.
        let out = unsafe { &mut *out_shader };
        if out.cache_key_blake3 == [0; 32] {
            out.cache_key_blake3 = compute_cache_key(dxbc);
        }
    }
    rc
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_host_shader_free(shader: *mut PortHostShader) {
    if shader.is_null() {
        return;
    }
    if let Some(f) = translator().and_then(|t| t.shader_free) {
        // SAFETY: `shader` came from the registered translator.
        unsafe { f(shader) };
    }
    // SAFETY: Caller passes a valid `PortHostShader`.
    unsafe { ptr::write_bytes(shader, 0, 1) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_rect_list_gs(
    vs_dxil_ptr: *const u8,
    vs_dxil_len: usize,
    ps_dxil_ptr: *const u8,
    ps_dxil_len: usize,
    out_dxil_ptr: *mut *mut u8,
    out_dxil_len: *mut usize,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if vs_dxil_ptr.is_null() || vs_dxil_len == 0 || out_dxil_ptr.is_null() || out_dxil_len.is_null() {
        write_err(err_buf, err_buf_len, "invalid null argument to x64port_rect_list_gs");
        return X64PORT_ERR_INVALID_ARG;
    }
    let Some(f) = translator().and_then(|t| t.rect_list_gs) else {
        write_err(err_buf, err_buf_len, NO_TRANSLATOR);
        return X64PORT_ERR_UNSUPPORTED;
    };
    // SAFETY: Arguments checked above.
    unsafe { f(vs_dxil_ptr, vs_dxil_len, ps_dxil_ptr, ps_dxil_len, out_dxil_ptr, out_dxil_len, err_buf, err_buf_len) }
}

/// Release a buffer returned by `x64port_rect_list_gs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_free_bytes(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    if let Some(f) = translator().and_then(|t| t.free_bytes) {
        // SAFETY: The buffer came from the registered translator.
        unsafe { f(ptr, len) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_validate_dxil(
    dxil_ptr: *mut u8,
    dxil_len: usize,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if dxil_ptr.is_null() || dxil_len == 0 {
        write_err(err_buf, err_buf_len, "invalid null pointer or empty DXIL");
        return X64PORT_ERR_INVALID_ARG;
    }
    let Some(f) = translator().and_then(|t| t.validate_dxil) else {
        write_err(err_buf, err_buf_len, NO_TRANSLATOR);
        return X64PORT_ERR_UNSUPPORTED;
    };
    // SAFETY: Arguments checked above.
    unsafe { f(dxil_ptr, dxil_len, err_buf, err_buf_len) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_bcpack_decode(
    bc_format: u8,
    src_ptr: *const u8,
    src_len: usize,
    dst_ptr: *mut u8,
    dst_len: usize,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    let Ok(tables) = bcpack_tables() else {
        return X64PORT_ERR_CODEC;
    };
    // SAFETY: Caller guarantees valid input/output slices.
    let src = unsafe { slice::from_raw_parts(src_ptr, src_len) };
    let dst = unsafe { slice::from_raw_parts_mut(dst_ptr, dst_len) };
    match bcpack::decode(bc_format, src, dst, tables) {
        Ok(()) => X64PORT_OK,
        Err(_) => X64PORT_ERR_CODEC,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_zlib_decompress(
    src_ptr: *const u8,
    src_len: usize,
    dst_ptr: *mut u8,
    dst_len: usize,
    out_written: *mut usize,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || src_len == 0 {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid input/output slices.
    let src = unsafe { slice::from_raw_parts(src_ptr, src_len) };
    let dst = unsafe { slice::from_raw_parts_mut(dst_ptr, dst_len) };

    let mut try_inflate = |zlib_hdr: bool| -> Result<(zlib_rs::Status, usize), zlib_rs::ReturnCode> {
        let mut state = zlib_rs::Inflate::new(zlib_hdr, 15);
        let st = state.decompress(src, dst, zlib_rs::InflateFlush::Finish)?;
        Ok((st, state.total_out() as usize))
    };

    let has_zlib_hdr = src.len() >= 2
        && (src[0] & 0x0F) == 8
        && ((u16::from(src[0]) << 8 | u16::from(src[1])) % 31) == 0;

    let res = match try_inflate(has_zlib_hdr) {
        Ok(ok) => Ok(ok),
        Err(_) => try_inflate(!has_zlib_hdr),
    };

    match res {
        Ok((zlib_rs::Status::StreamEnd, written)) => {
            if !out_written.is_null() {
                unsafe { *out_written = written };
            }
            X64PORT_OK
        }
        Ok((zlib_rs::Status::BufError, _)) => X64PORT_ERR_BUFFER_TOO_SMALL,
        _ => X64PORT_ERR_CODEC,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_layout_swizzle(
    dimension: u32,
    d3d12_layout: u32,
    flags: u32,
    out_swizzle: *mut u32,
) -> i32 {
    if out_swizzle.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    let Some(dim) = map_dim(dimension) else {
        return X64PORT_ERR_INVALID_ARG;
    };
    let Some(sw) = texture::layout_swizzle(dim, d3d12_layout, flags) else {
        return X64PORT_ERR_UNSUPPORTED;
    };
    // SAFETY: Non-null checked above.
    unsafe { *out_swizzle = sw.0 };
    X64PORT_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_suggest_swizzle(
    dimension: u32,
    d3d12_layout: u32,
    flags: u32,
    out_swizzle_layout: *mut u32,
) -> i32 {
    if out_swizzle_layout.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    let Some(dim) = map_dim(dimension) else {
        return X64PORT_ERR_INVALID_ARG;
    };
    let Some(sw) = texture::layout_swizzle(dim, d3d12_layout, flags) else {
        return X64PORT_ERR_UNSUPPORTED;
    };
    // SAFETY: Non-null checked above.
    unsafe { *out_swizzle_layout = 0x100u32 | sw.0 };
    X64PORT_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_compute_layout(
    desc: *const PortTexDesc,
    pipe_config: u32,
    out_info: *mut PortTexLayoutInfo,
    out_mips: *mut PortMipInfo,
    max_mips: u32,
) -> i32 {
    if desc.is_null() || out_info.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid pointer.
    let d = unsafe { &*desc };
    let (layout, fmt) = match build_layout(d, pipe_config) {
        Ok(x) => x,
        Err(code) => return code,
    };

    let info = PortTexLayoutInfo {
        total_size: layout.size,
        alignment: layout.alignment,
        slice_size: layout.slice_size,
        slices: layout.slices,
        block_w: layout.block[0],
        block_h: layout.block[1],
        block_d: layout.block[2],
        first_tail_mip: layout.first_tail_mip,
        mip_count: layout.mips.len() as u32,
        element_bytes: fmt.bytes,
        block_texels: fmt.block,
        thick: u8::from(layout.thick),
        addressable: u8::from(layout.addressable()),
        _pad: [0; 2],
    };
    // SAFETY: Non-null checked above.
    unsafe { ptr::write(out_info, info) };

    if !out_mips.is_null() && max_mips > 0 {
        let n = layout.mips.len().min(max_mips as usize);
        for (i, m) in layout.mips.iter().take(n).enumerate() {
            let (in_tail, tail_offset, tail_x, tail_y) = match m.tail {
                Some(t) => (1u8, t.offset, t.x, t.y),
                None => (0u8, 0, 0, 0),
            };
            // SAFETY: Bounded by `max_mips`.
            unsafe {
                ptr::write(
                    out_mips.add(i),
                    PortMipInfo {
                        width: m.width,
                        height: m.height,
                        depth: m.depth,
                        pitch: m.pitch,
                        rows: m.rows,
                        depth_pitch: m.depth_pitch,
                        offset: m.offset,
                        in_tail,
                        _pad: [0; 3],
                        tail_offset,
                        tail_x,
                        tail_y,
                    },
                );
            }
        }
    }
    X64PORT_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_detile_cpu(
    desc: *const PortTexDesc,
    pipe_config: u32,
    mip: u32,
    slice_idx: u32,
    tiled_ptr: *const u8,
    tiled_len: usize,
    linear_ptr: *mut u8,
    linear_len: usize,
    row_pitch: usize,
    depth_pitch: usize,
) -> i32 {
    if desc.is_null() || tiled_ptr.is_null() || linear_ptr.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid pointers & lengths.
    let d = unsafe { &*desc };
    let (layout, _) = match build_layout(d, pipe_config) {
        Ok(x) => x,
        Err(code) => return code,
    };
    let tiled = unsafe { slice::from_raw_parts(tiled_ptr, tiled_len) };
    let linear = unsafe { slice::from_raw_parts_mut(linear_ptr, linear_len) };
    match layout.detile(tiled, mip, slice_idx, linear, row_pitch, depth_pitch) {
        Ok(()) => X64PORT_OK,
        Err(texture::Error::TooSmall) => X64PORT_ERR_BUFFER_TOO_SMALL,
        Err(texture::Error::Unsupported) => X64PORT_ERR_UNSUPPORTED,
        Err(texture::Error::Invalid) => X64PORT_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_tile_cpu(
    desc: *const PortTexDesc,
    pipe_config: u32,
    mip: u32,
    slice_idx: u32,
    linear_ptr: *const u8,
    linear_len: usize,
    row_pitch: usize,
    depth_pitch: usize,
    tiled_ptr: *mut u8,
    tiled_len: usize,
) -> i32 {
    if desc.is_null() || linear_ptr.is_null() || tiled_ptr.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid pointers & lengths.
    let d = unsafe { &*desc };
    let (layout, _) = match build_layout(d, pipe_config) {
        Ok(x) => x,
        Err(code) => return code,
    };
    let linear = unsafe { slice::from_raw_parts(linear_ptr, linear_len) };
    let tiled = unsafe { slice::from_raw_parts_mut(tiled_ptr, tiled_len) };
    match layout.tile(tiled, mip, slice_idx, linear, row_pitch, depth_pitch) {
        Ok(()) => X64PORT_OK,
        Err(texture::Error::TooSmall) => X64PORT_ERR_BUFFER_TOO_SMALL,
        Err(texture::Error::Unsupported) => X64PORT_ERR_UNSUPPORTED,
        Err(texture::Error::Invalid) => X64PORT_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_mip_layout(
    desc: *const PortTexDesc,
    pipe_config: u32,
    mip: u32,
    out_offset: *mut u64,
    out_size: *mut u64,
    out_slice_size: *mut u64,
    out_pitch_bytes: *mut u32,
    out_width_elems: *mut u32,
    out_height_elems: *mut u32,
) -> i32 {
    if desc.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid descriptor pointer.
    let d = unsafe { &*desc };
    let (layout, fmt) = match build_layout(d, pipe_config) {
        Ok(x) => x,
        Err(code) => return code,
    };
    let Some(m) = layout.mips.get(mip as usize) else {
        return X64PORT_ERR_INVALID_ARG;
    };
    let bpe = u64::from(fmt.bytes);
    let pitch_bytes = m.pitch.saturating_mul(fmt.bytes);
    let slice_bytes = u64::from(m.pitch) * u64::from(m.rows) * bpe;
    let total_bytes = slice_bytes * u64::from(if layout.desc.dimension == Dimension::Tex3d { m.depth_pitch } else { 1 });
    let off = match m.tail {
        None => m.offset,
        Some(t) => if layout.thick { 0 } else { u64::from(t.offset) },
    };
    // SAFETY: All non-null output pointers checked individually.
    unsafe {
        if !out_offset.is_null() { *out_offset = off; }
        if !out_size.is_null() { *out_size = total_bytes; }
        if !out_slice_size.is_null() { *out_slice_size = slice_bytes; }
        if !out_pitch_bytes.is_null() { *out_pitch_bytes = pitch_bytes; }
        if !out_width_elems.is_null() { *out_width_elems = m.width; }
        if !out_height_elems.is_null() { *out_height_elems = m.height; }
    }
    X64PORT_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_tex_get_detile_params(
    desc: *const PortTexDesc,
    pipe_config: u32,
    mip: u32,
    slice_idx: u32,
    out_params: *mut PortDetileParams,
    out_table_x: *mut u32,
    max_x: usize,
    out_table_y: *mut u32,
    max_y: usize,
    out_table_z: *mut u32,
    max_z: usize,
) -> i32 {
    if desc.is_null() || out_params.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid pointer.
    let d = unsafe { &*desc };
    let (layout, _) = match build_layout(d, pipe_config) {
        Ok(x) => x,
        Err(code) => return code,
    };
    let Some(p) = layout.detile_params(mip, slice_idx) else {
        return X64PORT_ERR_UNSUPPORTED;
    };
    let tables = layout.pattern_tables();
    let c_params = PortDetileParams {
        linear: u32::from(p.linear),
        element_bytes: p.element_bytes,
        width: p.width,
        height: p.height,
        depth: p.depth,
        first: p.first,
        slab: p.slab,
        slice_size: p.slice_size,
        mip_offset: p.mip_offset,
        pitch: p.pitch,
        block_w: p.block_w,
        block_h: p.block_h,
        block_log2: p.block_log2,
        tail_x: p.tail_x,
        tail_y: p.tail_y,
        table_lens: [tables[0].len() as u32, tables[1].len() as u32, tables[2].len() as u32],
    };
    // SAFETY: Non-null checked above.
    unsafe { ptr::write(out_params, c_params) };

    let copies = [
        (tables[0], out_table_x, max_x),
        (tables[1], out_table_y, max_y),
        (tables[2], out_table_z, max_z),
    ];
    for (src, dst, cap) in copies {
        if !dst.is_null() && !src.is_empty() {
            if cap < src.len() {
                return X64PORT_ERR_BUFFER_TOO_SMALL;
            }
            // SAFETY: Caller guarantees `dst` has `cap >= src.len()` elements.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        }
    }
    X64PORT_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn x64port_xma_decoder_create(channels: u32, sample_rate: u32) -> *mut PortXmaDecoder {
    let dec = PortXmaDecoder {
        inner: xma::Decoder::new(channels as usize, sample_rate),
    };
    Box::into_raw(Box::new(dec))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_xma_decoder_reset(dec: *mut PortXmaDecoder) {
    if !dec.is_null() {
        // SAFETY: Valid pointer from `x64port_xma_decoder_create`.
        unsafe { (*dec).inner.reset() };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_xma_decoder_destroy(dec: *mut PortXmaDecoder) {
    if !dec.is_null() {
        // SAFETY: Valid pointer from `x64port_xma_decoder_create`.
        drop(unsafe { Box::from_raw(dec) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_xma_decoder_decode_stream(
    dec: *mut PortXmaDecoder,
    packets_ptr: *const u8,
    packets_len: usize,
    start_bit: usize,
    pcm_out: *mut i16,
    pcm_cap_samples: usize,
    out_samples_written: *mut usize,
) -> i32 {
    if dec.is_null() || packets_ptr.is_null() || pcm_out.is_null() || out_samples_written.is_null() {
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid pointers and lengths.
    let d = unsafe { &mut (*dec).inner };
    let packets = unsafe { slice::from_raw_parts(packets_ptr, packets_len) };
    let out_slice = unsafe { slice::from_raw_parts_mut(pcm_out, pcm_cap_samples) };

    let mut pos = Some(start_bit);
    let mut written = 0usize;
    let mut scratch = Vec::with_capacity(xma::FRAME_SAMPLES * d.channels());
    while let Some(bit_pos) = pos {
        let Some(frame) = xma::read_frame(packets, bit_pos) else {
            break;
        };
        scratch.clear();
        let _ = d.decode(&frame.data, frame.bits, &mut scratch);
        if written + scratch.len() > out_slice.len() {
            unsafe { *out_samples_written = written };
            return X64PORT_ERR_BUFFER_TOO_SMALL;
        }
        out_slice[written..written + scratch.len()].copy_from_slice(&scratch);
        written += scratch.len();
        pos = frame.next;
    }
    unsafe { *out_samples_written = written };
    X64PORT_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn mock_translate(
        src: *const u8,
        len: usize,
        out: *mut PortHostShader,
        _err: *mut c_char,
        _err_len: usize,
    ) -> i32 {
        let dxil: Box<[u8]> = unsafe { slice::from_raw_parts(src, len) }.into();
        let out = unsafe { &mut *out };
        out.stage = 7;
        out.dxil_len = dxil.len();
        out.dxil_ptr = Box::into_raw(dxil).cast::<u8>();
        X64PORT_OK
    }

    unsafe extern "C" fn mock_free(s: *mut PortHostShader) {
        let s = unsafe { &mut *s };
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(s.dxil_ptr, s.dxil_len)) });
    }

    #[test]
    fn shader_translation_forwards_to_registered_translator() {
        let src = *b"DXBC-mock-container";
        let mut out: PortHostShader = unsafe { std::mem::zeroed() };
        let mut err = [0 as c_char; 128];
        unsafe { x64port_register_shader_translator(ptr::null()) };
        let rc = unsafe { x64port_translate_shader(src.as_ptr(), src.len(), &mut out, err.as_mut_ptr(), err.len()) };
        assert_eq!(rc, X64PORT_ERR_UNSUPPORTED);

        let t = PortShaderTranslator { translate: Some(mock_translate), shader_free: Some(mock_free), ..Default::default() };
        unsafe { x64port_register_shader_translator(&t) };
        let rc = unsafe { x64port_translate_shader(src.as_ptr(), src.len(), &mut out, err.as_mut_ptr(), err.len()) };
        assert_eq!(rc, X64PORT_OK);
        assert_eq!(unsafe { slice::from_raw_parts(out.dxil_ptr, out.dxil_len) }, &src);
        assert_eq!(out.cache_key_blake3, compute_cache_key(&src));
        unsafe { x64port_host_shader_free(&mut out) };
        assert!(out.dxil_ptr.is_null());
        unsafe { x64port_register_shader_translator(ptr::null()) };
    }

    #[test]
    fn addrlib_detile_roundtrip() {
        assert!(bcpack_tables().is_ok());

        let desc = PortTexDesc {
            dimension: 1, // 2D
            width: 256,
            height: 256,
            depth_or_array: 1,
            mips: 0,
            dxgi_format: 71, // BC1_UNORM
            samples: 1,
            swizzle: Swizzle::SW_64KB_S_X.0,
        };
        let mut info = PortTexLayoutInfo::default();
        let mut mips = [PortMipInfo::default(); 16];
        let rc = unsafe {
            x64port_tex_compute_layout(&desc, 1, &mut info, mips.as_mut_ptr(), mips.len() as u32)
        };
        assert_eq!(rc, X64PORT_OK);
        assert!(info.total_size > 0);
        assert_eq!(info.mip_count, 9);
        assert_eq!(info.addressable, 1);

        let mut params = PortDetileParams::default();
        let mut tx = [0u32; 256];
        let mut ty = [0u32; 256];
        let mut tz = [0u32; 256];
        let rc2 = unsafe {
            x64port_tex_get_detile_params(
                &desc,
                1,
                0,
                0,
                &mut params,
                tx.as_mut_ptr(),
                tx.len(),
                ty.as_mut_ptr(),
                ty.len(),
                tz.as_mut_ptr(),
                tz.len(),
            )
        };
        assert_eq!(rc2, X64PORT_OK);
        assert_eq!(params.linear, 0);
        assert_eq!(params.element_bytes, 8);
        assert_eq!(params.width, 64);
        assert_eq!(params.height, 64);
    }
}
