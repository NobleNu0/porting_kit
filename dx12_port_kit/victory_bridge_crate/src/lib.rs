//! Stage 0 Oracle Bridge (`victory_bridge.dll`)
//!
//! Drop this crate into `<VIctory-Hydra>/crates/victory-bridge` on Windows, add
//! `"crates/victory-bridge"` to `Cargo.toml` workspace members, and build with:
//!   `cargo build --release --locked -p victory-bridge`
//!
//! Copy the resulting `victory_bridge.dll` next to `x64port_native.exe`.
//! `x64port_native.exe` calls `victory_bridge_init(...)` at startup, then resolves all
//! Xbox/middleware HLE IAT slots through `victory_bridge_resolve(dll, symbol)` while
//! keeping `x64port_native.exe`'s own standalone fallbacks for `Bink2Scarlett.dll` and
//! `XboxBvhBuilder.dll` when retail Xbox DLLs are not present.
//!
//! License: GPL-3.0-or-later.
//! Note: Does NOT link or reference `victory-loader`'s `console_insn.rs` (GPL-2.0-only).

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};

/// Initialize VIctory-Hydra's runtime state for `x64port_native.exe`.
///
/// - `image_base`: address of `__x64m_rva_00000000` inside `x64port_native.exe`
///   (contains the target PE's headers + `.rdata` + `.data` + `.bss` at exact RVAs).
/// - `title_exe_path`: path to `target.exe` (or game directory containing packages
///   and `MicrosoftGame.config`).
/// - `data_dir`: persistent local data folder (saves, screenshots, settings).
/// - `cache_dir`: shader/pipeline/decompressed-asset cache folder.
/// - `console_profile`: `0` = Series X (default), `1` = Series S (lower VRAM).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn victory_bridge_init(
    image_base: usize,
    title_exe_path: *const c_char,
    data_dir: *const c_char,
    cache_dir: *const c_char,
    console_profile: u32,
) -> i32 {
    if image_base == 0 || title_exe_path.is_null() {
        return -1;
    }

    let to_path = |p: *const c_char| -> Option<PathBuf> {
        if p.is_null() {
            return None;
        }
        // SAFETY: Caller passes NUL-terminated UTF-8 paths.
        let s = unsafe { CStr::from_ptr(p) }.to_str().ok()?;
        if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        }
    };

    let Some(exe_path) = to_path(title_exe_path) else {
        return -2;
    };
    let title_dir = exe_path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let data_path = to_path(data_dir).unwrap_or_else(|| PathBuf::from(".\\port_data"));
    let cache_path = to_path(cache_dir).unwrap_or_else(|| PathBuf::from(".\\port_cache"));

    let shader_cache = cache_path.join("shaders");
    let temp_dir = data_path.join("temp");
    let storage_dir = data_path.join("storage");
    let _ = std::fs::create_dir_all(&shader_cache);
    let _ = std::fs::create_dir_all(&temp_dir);
    let _ = std::fs::create_dir_all(&storage_dir);

    // 1. Shader translation disk cache (must be configured before D3D12XboxCreateDevice).
    #[cfg(windows)]
    victory_hle::modules::d3d12x::use_shader_cache(shader_cache);

    // 2. Point VIctory-Hydra's HLE runtime at x64port_native.exe's contiguous .portimg mirror.
    victory_hle::runtime::set_main_image(image_base);
    victory_hle::runtime::set_image_path(image_base, &exe_path);

    // 3. Parse MicrosoftGame.config next to the title if available.
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let _ = std::fs::create_dir_all(storage_dir.with_file_name("saves"));
    let _ = std::fs::create_dir_all(storage_dir.with_file_name("screenshots"));

    // 4. Mount Xbox virtual drives (`G:` = package root, `T:` = temp).
    victory_hle::modules::files::mount_at('G', &title_dir);
    victory_hle::modules::files::mount_at('T', &temp_dir);
    victory_hle::runtime::set_title(victory_hle::runtime::Title {
        storage: storage_dir,
        ..title
    });

    // 5. Console profile: Series X (0, higher VRAM) or Series S (1, lower VRAM).
    victory_hle::console::set(if console_profile == 1 {
        victory_hle::console::Console::SeriesS
    } else {
        victory_hle::console::Console::SeriesX
    });

    0
}

/// Resolve an Xbox HLE or overridden Win32 import through VIctory-Hydra's registry.
///
/// For ordinal imports (e.g. `GameInput.dll` ordinal #1), pass `"#1"` as `symbol`.
/// Returns NULL if VIctory-Hydra does not implement the requested symbol (caller then
/// falls back to native Windows `GetProcAddress` or standalone `x64port_native` stubs).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn victory_bridge_resolve(
    dll_name: *const c_char,
    symbol: *const c_char,
) -> *const c_void {
    if dll_name.is_null() || symbol.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller passes NUL-terminated ASCII/UTF-8 strings.
    let Ok(dll) = unsafe { CStr::from_ptr(dll_name) }.to_str() else {
        return std::ptr::null();
    };
    let Ok(sym) = unsafe { CStr::from_ptr(symbol) }.to_str() else {
        return std::ptr::null();
    };

    victory_hle::registry::lookup(dll, sym)
        .map(|addr| addr as *const c_void)
        .unwrap_or(std::ptr::null())
}
