//! Standalone C-ABI library exposing `victory-shader` and `victory-formats`
//! for native Windows x64 C++20 DirectX 12 ports (`x64port_native.exe`).
//!
//! License: GPL-3.0-or-later.

#![allow(clippy::missing_safety_doc)]

use std::ptr;
use std::slice;
use std::sync::OnceLock;

use victory_formats::bcpack;
use victory_formats::texture::{self, Desc, Dimension, Layout, PipeConfig, Swizzle};
use victory_formats::xma;
use victory_shader::emit::{self, HostShader, StaticSampler};
use victory_shader::{HwStage, RootType, ShaderError};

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

fn write_err(err_buf: *mut std::ffi::c_char, err_buf_len: usize, msg: &str) {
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

fn shader_err_code(e: &ShaderError) -> i32 {
    match e {
        ShaderError::NotDxbc => X64PORT_ERR_NOT_DXBC,
        ShaderError::Malformed(_) => X64PORT_ERR_MALFORMED,
        ShaderError::Isa { .. } => X64PORT_ERR_ISA,
        ShaderError::Unsupported { .. } => X64PORT_ERR_UNSUPPORTED,
    }
}

fn stage_to_u32(s: HwStage) -> u32 {
    match s {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Ms => 6,
        HwStage::Cs => 7,
    }
}

fn root_type_to_u8(r: RootType) -> u8 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(_) => 6,
    }
}

fn into_boxed_raw<T>(v: Vec<T>) -> (*mut T, usize) {
    if v.is_empty() {
        return (ptr::null_mut(), 0);
    }
    let b: Box<[T]> = v.into_boxed_slice();
    let len = b.len();
    let ptr = Box::into_raw(b) as *mut T;
    (ptr, len)
}

unsafe fn free_boxed_raw<T>(ptr: *mut T, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: Pointer and length were created by `into_boxed_raw`.
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
        drop(unsafe { Box::from_raw(slice_ptr) });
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

/// Compute a deterministic BLAKE3 cache key combining the translator fingerprint
/// and the raw console DXBC container bytes.
pub fn compute_cache_key(dxbc: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&emit::translation_fingerprint());
    hasher.update(dxbc);
    *hasher.finalize().as_bytes()
}

/// Safe Rust wrapper for Blackwell RTX 5070 Ti configuration.
pub fn init_blackwell() {
    for (k, v) in [
        ("VICTORY_WAVE_FOLDED", "1"),
        ("VICTORY_PAIRED_LANES", "1"),
        ("VICTORY_NAN_SCRUB", "1"),
    ] {
        if std::env::var_os(k).is_none() {
            // SAFETY: Invoked during single-threaded subsystem setup before shader translation.
            unsafe { std::env::set_var(k, v) };
        }
    }
    emit::set_host_max_wave(32);
    emit::set_host_rdna(false);
}

#[cfg(windows)]
pub fn validate_dxil_in_place(dxil: &mut [u8]) -> Result<(), String> {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use victory_shader::emit::validator::Validator;

    static VALIDATOR: OnceLock<Result<Mutex<Validator>, String>> = OnceLock::new();
    let res = VALIDATOR.get_or_init(|| {
        let mut candidates: Vec<Option<PathBuf>> = Vec::new();
        if let Some(p) = std::env::var_os("VICTORY_DXIL") {
            candidates.push(Some(p.into()));
        }
        let local_dxil = Path::new(r".\D3D12\dxil.dll");
        if local_dxil.is_file() {
            candidates.push(Some(local_dxil.to_path_buf()));
        }
        if let Some(sdk_dxil) = Validator::default_path() {
            candidates.push(Some(sdk_dxil));
        }
        candidates.push(None);

        let mut last_err = String::from("dxil.dll not found");
        for cand in candidates {
            match Validator::load(cand.as_deref()) {
                Ok(v) => return Ok(Mutex::new(v)),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    });
    let mutex = res.as_ref().map_err(Clone::clone)?;
    let mut guard = mutex
        .lock()
        .map_err(|_| String::from("dxil validator mutex poisoned"))?;
    guard.validate(dxil)
}

#[cfg(not(windows))]
pub fn validate_dxil_in_place(_dxil: &mut [u8]) -> Result<(), String> {
    Err("dxil.dll validation requires Windows".into())
}

#[unsafe(no_mangle)]
pub extern "C" fn x64port_assets_init_blackwell() {
    init_blackwell();
}

#[unsafe(no_mangle)]
pub extern "C" fn x64port_assets_init_gpu(max_wave: u32, is_rdna: i32) {
    emit::set_host_max_wave(max_wave);
    emit::set_host_rdna(is_rdna != 0);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_translate_shader(
    dxbc_ptr: *const u8,
    dxbc_len: usize,
    out_shader: *mut PortHostShader,
    err_buf: *mut std::ffi::c_char,
    err_buf_len: usize,
) -> i32 {
    if dxbc_ptr.is_null() || dxbc_len == 0 || out_shader.is_null() {
        write_err(err_buf, err_buf_len, "invalid null pointer or empty shader");
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees `dxbc_ptr` is readable for `dxbc_len` bytes.
    let dxbc = unsafe { slice::from_raw_parts(dxbc_ptr, dxbc_len) };
    let key = compute_cache_key(dxbc);

    let host: HostShader = match emit::translate(dxbc) {
        Ok(h) => h,
        Err(e) => {
            write_err(err_buf, err_buf_len, &e.to_string());
            return shader_err_code(&e);
        }
    };

    let user_data_dwords = host.user_data_dwords();
    let user_data_vec: Vec<PortUserData> = host
        .user_data
        .iter()
        .map(|u| PortUserData {
            index: u.index,
            slot: u.slot,
            root_type: root_type_to_u8(u.root),
            _pad: 0,
            dword: u.dword,
        })
        .collect();
    let samplers_vec: Vec<PortStaticSampler> = host
        .static_samplers
        .iter()
        .map(|s: &StaticSampler| PortStaticSampler {
            filter: s.filter,
            address: s.address,
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison: s.comparison,
            border: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
        })
        .collect();

    let (dxil_ptr, dxil_len) = into_boxed_raw(host.dxil);
    let (user_data_ptr, user_data_len) = into_boxed_raw(user_data_vec);
    let (static_samplers_ptr, static_samplers_len) = into_boxed_raw(samplers_vec);
    let (root_cbvs_ptr, root_cbvs_len) = into_boxed_raw(host.root_cbvs);
    let (root_srvs_ptr, root_srvs_len) = into_boxed_raw(host.root_srvs);
    let (root_uavs_ptr, root_uavs_len) = into_boxed_raw(host.root_uavs);
    let (code_table_ptr, code_table_len) = into_boxed_raw(host.code_table);

    // SAFETY: Caller guarantees `out_shader` points to writable memory.
    unsafe {
        ptr::write(
            out_shader,
            PortHostShader {
                stage: stage_to_u32(host.stage),
                user_data_dwords,
                dxil_ptr,
                dxil_len,
                user_data_ptr,
                user_data_len,
                static_samplers_ptr,
                static_samplers_len,
                root_cbvs_ptr,
                root_cbvs_len,
                root_srvs_ptr,
                root_srvs_len,
                root_uavs_ptr,
                root_uavs_len,
                code_table_ptr,
                code_table_len,
                cache_key_blake3: key,
            },
        );
    }
    X64PORT_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_host_shader_free(shader: *mut PortHostShader) {
    if shader.is_null() {
        return;
    }
    // SAFETY: Caller passes a shader previously initialized by `x64port_translate_shader`.
    unsafe {
        let s = &mut *shader;
        free_boxed_raw(s.dxil_ptr, s.dxil_len);
        free_boxed_raw(s.user_data_ptr, s.user_data_len);
        free_boxed_raw(s.static_samplers_ptr, s.static_samplers_len);
        free_boxed_raw(s.root_cbvs_ptr, s.root_cbvs_len);
        free_boxed_raw(s.root_srvs_ptr, s.root_srvs_len);
        free_boxed_raw(s.root_uavs_ptr, s.root_uavs_len);
        free_boxed_raw(s.code_table_ptr, s.code_table_len);
        ptr::write_bytes(shader, 0, 1);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_rect_list_gs(
    vs_dxil_ptr: *const u8,
    vs_dxil_len: usize,
    ps_dxil_ptr: *const u8,
    ps_dxil_len: usize,
    out_dxil_ptr: *mut *mut u8,
    out_dxil_len: *mut usize,
    err_buf: *mut std::ffi::c_char,
    err_buf_len: usize,
) -> i32 {
    if vs_dxil_ptr.is_null() || vs_dxil_len == 0 || out_dxil_ptr.is_null() || out_dxil_len.is_null() {
        write_err(err_buf, err_buf_len, "invalid null argument to x64port_rect_list_gs");
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees valid slices.
    let vs = unsafe { slice::from_raw_parts(vs_dxil_ptr, vs_dxil_len) };
    let ps = if ps_dxil_ptr.is_null() || ps_dxil_len == 0 {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(ps_dxil_ptr, ps_dxil_len) })
    };
    match emit::rect_list_gs(vs, ps) {
        Ok(gs) => {
            let (p, l) = into_boxed_raw(gs);
            // SAFETY: Valid output pointers checked above.
            unsafe {
                *out_dxil_ptr = p;
                *out_dxil_len = l;
            }
            X64PORT_OK
        }
        Err(e) => {
            write_err(err_buf, err_buf_len, &e.to_string());
            shader_err_code(&e)
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_free_bytes(ptr: *mut u8, len: usize) {
    unsafe { free_boxed_raw(ptr, len) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn x64port_validate_dxil(
    dxil_ptr: *mut u8,
    dxil_len: usize,
    err_buf: *mut std::ffi::c_char,
    err_buf_len: usize,
) -> i32 {
    if dxil_ptr.is_null() || dxil_len == 0 {
        write_err(err_buf, err_buf_len, "invalid null pointer or empty DXIL");
        return X64PORT_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees `dxil_ptr` is mutable and valid for `dxil_len` bytes.
    let dxil = unsafe { slice::from_raw_parts_mut(dxil_ptr, dxil_len) };
    match validate_dxil_in_place(dxil) {
        Ok(()) => X64PORT_OK,
        Err(msg) => {
            write_err(err_buf, err_buf_len, &msg);
            X64PORT_ERR_MALFORMED
        }
    }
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

    #[test]
    fn blackwell_init_and_addrlib_detile_roundtrip() {
        init_blackwell();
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
