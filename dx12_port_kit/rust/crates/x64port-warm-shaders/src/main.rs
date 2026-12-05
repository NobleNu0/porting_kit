//! Offline parallel Xbox Series X|S (`FSSM`/`FSPX`) -> SM 6.6 DXIL pre-warmer.
//!
//! Configures `victory-shader` for NVIDIA Blackwell (RTX 5070 Ti, Wave32, non-RDNA),
//! translates every `.dxbc`/`.cso`/`.fssm` blob under `<input_dir>`, verifies the
//! emitted DXBC/DXIL container structure, and writes BLAKE3-keyed `.dxil` + `.json`
//! metadata files into `<output_dir>`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use victory_shader::dxbc::{Container, FourCC};
use victory_shader::emit;

fn collect_inputs(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_inputs(&p, out);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let ext_l = ext.to_ascii_lowercase();
            if matches!(ext_l.as_str(), "dxbc" | "cso" | "dxil" | "bin") {
                out.push(p);
            }
        }
    }
}

fn verify_emitted_dxil(dxil: &[u8]) -> Result<(usize, u32), String> {
    let c = Container::parse(dxil).map_err(|e| format!("emitted container parse failed: {e}"))?;
    let dxil_part = c
        .part(FourCC::DXIL)
        .ok_or_else(|| "missing DXIL part in emitted container".to_string())?;
    if dxil_part.data.len() < 24 {
        return Err("emitted DXIL part shorter than program header".to_string());
    }
    let ver_type = u32::from_le_bytes(dxil_part.data[0..4].try_into().unwrap());
    // Bitcode starts at offset 24 inside DXIL part (DXBC program header = 24 bytes:
    // version/kind, size_dwords, 'DXIL', bitcode_ver, bitcode_offset, bitcode_size).
    let bc_off = u32::from_le_bytes(dxil_part.data[16..20].try_into().unwrap()) as usize;
    let abs_bc = 8 + bc_off;
    if abs_bc + 4 > dxil_part.data.len() {
        return Err("invalid bitcode offset in emitted DXIL".to_string());
    }
    let magic = &dxil_part.data[abs_bc..abs_bc + 4];
    if magic != b"BC\xc0\xde" {
        return Err(format!("unexpected bitcode magic: {magic:02x?}"));
    }
    Ok((dxil.len(), ver_type))
}

fn hex_key(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: x64port-warm-shaders <input_file_or_dir> <output_cache_dir> [--wave=32|64] [--threads=N]");
        std::process::exit(2);
    }
    let input_path = PathBuf::from(&args[1]);
    let output_dir = PathBuf::from(&args[2]);
    let mut max_wave: u32 = 32;
    let mut threads: usize = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    for arg in &args[3..] {
        if let Some(v) = arg.strip_prefix("--wave=") {
            max_wave = v.parse().unwrap_or(32);
        } else if let Some(v) = arg.strip_prefix("--threads=") {
            threads = v.parse().unwrap_or(threads).max(1);
        }
    }

    if max_wave == 32 {
        x64port_assets::init_blackwell();
    } else {
        emit::set_host_max_wave(max_wave);
        emit::set_host_rdna(true);
    }

    fs::create_dir_all(&output_dir).expect("failed to create output cache directory");

    let mut files = Vec::new();
    collect_inputs(&input_path, &mut files);
    files.sort();

    if files.is_empty() {
        eprintln!("No shader files found under {}", input_path.display());
        std::process::exit(1);
    }

    println!(
        "[x64port-warm-shaders] Translating {} shaders (host max_wave={}, threads={})...",
        files.len(),
        max_wave,
        threads
    );
    let t0 = Instant::now();

    let files = Arc::new(files);
    let out_dir = Arc::new(output_dir);
    let cursor = Arc::new(AtomicUsize::new(0));
    let ok_count = Arc::new(AtomicUsize::new(0));
    let err_count = Arc::new(AtomicUsize::new(0));
    let total_in_bytes = Arc::new(AtomicUsize::new(0));
    let total_out_bytes = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads.min(files.len()) {
        let files = Arc::clone(&files);
        let out_dir = Arc::clone(&out_dir);
        let cursor = Arc::clone(&cursor);
        let ok_count = Arc::clone(&ok_count);
        let err_count = Arc::clone(&err_count);
        let total_in_bytes = Arc::clone(&total_in_bytes);
        let total_out_bytes = Arc::clone(&total_out_bytes);

        handles.push(thread::spawn(move || {
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= files.len() {
                    break;
                }
                let path = &files[idx];
                let raw = match fs::read(path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("  [FAIL] {}: read error: {e}", path.display());
                        err_count.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                total_in_bytes.fetch_add(raw.len(), Ordering::Relaxed);

                match emit::translate(&raw) {
                    Ok(host) => match verify_emitted_dxil(&host.dxil) {
                        Ok((dxil_len, ver_type)) => {
                            let key = x64port_assets::compute_cache_key(&raw);
                            let stem = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("shader");
                            let dxil_path = out_dir.join(format!("{stem}.dxil"));
                            let meta_path = out_dir.join(format!("{stem}.meta.json"));
                            let _ = fs::write(&dxil_path, &host.dxil);
                            let meta = format!(
                                "{{\n  \"source\": \"{}\",\n  \"stage\": \"{:?}\",\n  \"dxil_ver_type\": \"0x{:08x}\",\n  \"input_bytes\": {},\n  \"dxil_bytes\": {},\n  \"user_data_dwords\": {},\n  \"user_data_entries\": {},\n  \"static_samplers\": {},\n  \"root_cbvs\": {:?},\n  \"root_srvs\": {:?},\n  \"root_uavs\": {:?},\n  \"code_table_dwords\": {},\n  \"blake3_key\": \"{}\"\n}}\n",
                                path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                                host.stage,
                                ver_type,
                                raw.len(),
                                dxil_len,
                                host.user_data_dwords(),
                                host.user_data.len(),
                                host.static_samplers.len(),
                                host.root_cbvs,
                                host.root_srvs,
                                host.root_uavs,
                                host.code_table.len(),
                                hex_key(&key),
                            );
                            let _ = fs::write(&meta_path, meta);
                            total_out_bytes.fetch_add(dxil_len, Ordering::Relaxed);
                            ok_count.fetch_add(1, Ordering::Relaxed);
                            println!(
                                "  [OK]   {:<20} stage={:?}  in={:>5} B -> SM6.6 DXIL={:>5} B (ud={} dw, cbv={}, srv={}, uav={}, samp={})",
                                path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                                host.stage,
                                raw.len(),
                                dxil_len,
                                host.user_data_dwords(),
                                host.root_cbvs.len(),
                                host.root_srvs.len(),
                                host.root_uavs.len(),
                                host.static_samplers.len(),
                            );
                        }
                        Err(e) => {
                            eprintln!("  [FAIL] {}: verify error: {e}", path.display());
                            err_count.fetch_add(1, Ordering::Relaxed);
                        }
                    },
                    Err(e) => {
                        eprintln!("  [FAIL] {}: translate error: {e}", path.display());
                        err_count.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let ok = ok_count.load(Ordering::Relaxed);
    let err = err_count.load(Ordering::Relaxed);
    println!(
        "[x64port-warm-shaders] Completed in {:.3}s: {ok} OK, {err} FAILED (in={} B -> DXIL={} B)",
        t0.elapsed().as_secs_f64(),
        total_in_bytes.load(Ordering::Relaxed),
        total_out_bytes.load(Ordering::Relaxed),
    );
    if err > 0 {
        std::process::exit(1);
    }
}
