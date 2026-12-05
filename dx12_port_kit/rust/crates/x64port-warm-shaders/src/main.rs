//! Offline parallel Xbox Series X|S (`FSSM`/`FSPX`) -> SM 6.6 DXIL pre-warmer.
//!
//! Configures `victory-shader` for NVIDIA Blackwell (RTX 5070 Ti, Wave32, non-RDNA),
//! translates every `.dxbc`/`.cso`/`.dxil`/`.bin` file OR `SGD5` (`.rpf`/`.sgd5`)
//! archive under `<input_file_or_dir>`, optionally validates & signs every DXIL
//! container with `dxil.dll` (`--validate`), and writes BLAKE3-keyed `.dxil` (+
//! `.meta.json` in loose-file mode) into `<output_cache_dir>`.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use victory_shader::dxbc::{Container, FourCC};
use victory_shader::emit;

const SGD5_MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
const MAX_UNPACKED_SHADER: usize = 64 << 20;

#[derive(Clone, Copy)]
struct ArchiveSpan {
    marker_off: usize,
    packed_end: usize,
    unpacked_size: usize,
}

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

fn scan_sgd5_archive(data: &[u8]) -> Vec<ArchiveSpan> {
    let u32_at = |o: usize| -> Option<usize> {
        Some(u32::from_le_bytes(data.get(o..o + 4)?.try_into().ok()?) as usize)
    };
    let mut spans = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let Some(rel) = data[pos..].windows(4).position(|w| w == SGD5_MARKER) else {
            break;
        };
        let at = pos + rel;
        pos = at + 4;
        let Some(at_m4) = at.checked_sub(4) else {
            continue;
        };
        let (Some(n1), Some(n2), Some(unpacked)) =
            (u32_at(at_m4), u32_at(at + 4), u32_at(at + 8))
        else {
            continue;
        };
        if n1 == n2
            && n1 >= 12
            && unpacked > 0
            && unpacked <= MAX_UNPACKED_SHADER
            && at + n1 <= data.len()
        {
            spans.push(ArchiveSpan {
                marker_off: at,
                packed_end: at + n1,
                unpacked_size: unpacked,
            });
        }
    }
    spans
}

fn extract_name_before(data: &[u8], marker_off: usize) -> Option<&str> {
    let nul = marker_off.checked_sub(6)?;
    if *data.get(nul)? != 0 {
        return None;
    }
    let run = data[..nul]
        .iter()
        .rposition(|b| !b.is_ascii_graphic())
        .map_or(0, |p| p + 1);
    (run.saturating_sub(1)..nul)
        .find(|&l| usize::from(data[l]) == nul - l)
        .and_then(|l| std::str::from_utf8(&data[l + 1..nul]).ok())
}

fn inflate_raw_deflate(packed: &[u8], unpacked_size: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(false, 15);
    let mut out = vec![0u8; unpacked_size];
    let status = state
        .decompress(packed, &mut out, zlib_rs::InflateFlush::Finish)
        .ok()?;
    let got = state.total_out() as usize;
    if status == zlib_rs::Status::StreamEnd && got == unpacked_size {
        Some(out)
    } else {
        None
    }
}

fn is_archive_input(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "rpf" | "sgd5"))
}

fn run_archive(
    archive_path: &Path,
    output_dir: &Path,
    max_wave: u32,
    threads: usize,
    validate: bool,
    limit: usize,
    skip_existing: bool,
    allow_partial: bool,
) -> i32 {
    println!(
        "[x64port-warm-shaders] Reading SGD5 archive {}...",
        archive_path.display()
    );
    let data = match fs::read(archive_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed to read archive {}: {e}", archive_path.display());
            return 1;
        }
    };
    let mut spans = scan_sgd5_archive(&data);
    if spans.is_empty() {
        eprintln!("No SGD5 shader records found in {}", archive_path.display());
        return 1;
    }
    if limit > 0 && spans.len() > limit {
        spans.truncate(limit);
    }

    for b in 0u16..=255 {
        let sub = output_dir.join(format!("{b:02x}"));
        if let Err(e) = fs::create_dir_all(&sub) {
            eprintln!("Failed to create {}: {e}", sub.display());
            return 1;
        }
    }

    let existing_keys: HashSet<String> = if skip_existing {
        let mut set = HashSet::with_capacity(spans.len());
        for b in 0u16..=255 {
            let prefix = format!("{b:02x}");
            let sub = output_dir.join(&prefix);
            if let Ok(rd) = fs::read_dir(sub) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("dxil")
                        && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    {
                        set.insert(format!("{prefix}{stem}"));
                    }
                }
            }
        }
        set
    } else {
        HashSet::new()
    };

    let total = spans.len();
    println!(
        "[x64port-warm-shaders] Warming {} SGD5 shaders (host max_wave={}, validate={}, skip_existing={}, existing={}, threads={})...",
        total,
        max_wave,
        validate,
        skip_existing,
        existing_keys.len(),
        threads
    );
    let t0 = Instant::now();

    let data = Arc::new(data);
    let spans = Arc::new(spans);
    let out_dir = Arc::new(output_dir.to_path_buf());
    let existing_keys = Arc::new(existing_keys);
    let cursor = Arc::new(AtomicUsize::new(0));
    let ok_count = Arc::new(AtomicUsize::new(0));
    let skip_count = Arc::new(AtomicUsize::new(0));
    let err_count = Arc::new(AtomicUsize::new(0));
    let sample_err_count = Arc::new(AtomicUsize::new(0));
    let total_in_bytes = Arc::new(AtomicUsize::new(0));
    let total_out_bytes = Arc::new(AtomicUsize::new(0));

    let n_threads = threads.min(total).max(1);
    let mut handles = Vec::with_capacity(n_threads);
    for _ in 0..n_threads {
        let data = Arc::clone(&data);
        let spans = Arc::clone(&spans);
        let out_dir = Arc::clone(&out_dir);
        let existing_keys = Arc::clone(&existing_keys);
        let cursor = Arc::clone(&cursor);
        let ok_count = Arc::clone(&ok_count);
        let skip_count = Arc::clone(&skip_count);
        let err_count = Arc::clone(&err_count);
        let sample_err_count = Arc::clone(&sample_err_count);
        let total_in_bytes = Arc::clone(&total_in_bytes);
        let total_out_bytes = Arc::clone(&total_out_bytes);

        handles.push(thread::spawn(move || {
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= spans.len() {
                    break;
                }
                let sp = spans[idx];
                let Some(raw) =
                    inflate_raw_deflate(&data[sp.marker_off + 12..sp.packed_end], sp.unpacked_size)
                else {
                    err_count.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                total_in_bytes.fetch_add(raw.len(), Ordering::Relaxed);

                let key_hex = hex_key(&x64port_assets::compute_cache_key(&raw));
                if skip_existing && existing_keys.contains(&key_hex) {
                    skip_count.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                match emit::translate(&raw) {
                    Ok(mut host) => {
                        if let Err(e) = verify_emitted_dxil(&host.dxil) {
                            let n = sample_err_count.fetch_add(1, Ordering::Relaxed);
                            if n < 10 {
                                let name = extract_name_before(&data, sp.marker_off)
                                    .unwrap_or("<unnamed>");
                                eprintln!("  [FAIL] #{idx} ({name}): verify error: {e}");
                            }
                            err_count.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if validate && let Err(e) = x64port_assets::validate_dxil_in_place(&mut host.dxil) {
                            let n = sample_err_count.fetch_add(1, Ordering::Relaxed);
                            if n < 10 {
                                let name = extract_name_before(&data, sp.marker_off)
                                    .unwrap_or("<unnamed>");
                                eprintln!("  [FAIL] #{idx} ({name}): dxil.dll validate error: {e}");
                            }
                            err_count.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let dst = out_dir
                            .join(&key_hex[..2])
                            .join(format!("{}.dxil", &key_hex[2..]));
                        if let Err(e) = fs::write(&dst, &host.dxil) {
                            let n = sample_err_count.fetch_add(1, Ordering::Relaxed);
                            if n < 10 {
                                eprintln!("  [FAIL] #{idx}: write {}: {e}", dst.display());
                            }
                            err_count.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        total_out_bytes.fetch_add(host.dxil.len(), Ordering::Relaxed);
                        let done = ok_count.fetch_add(1, Ordering::Relaxed) + 1;
                        if done.is_multiple_of(2000) {
                            let elapsed = t0.elapsed().as_secs_f64();
                            println!(
                                "  [progress] {done}/{total} translated ({:.1} shaders/s, {:.1}s)",
                                done as f64 / elapsed.max(0.001),
                                elapsed
                            );
                        }
                    }
                    Err(e) => {
                        let n = sample_err_count.fetch_add(1, Ordering::Relaxed);
                        if n < 10 {
                            let name =
                                extract_name_before(&data, sp.marker_off).unwrap_or("<unnamed>");
                            eprintln!("  [FAIL] #{idx} ({name}): translate error: {e}");
                        }
                        err_count.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let ok = ok_count.load(Ordering::Relaxed);
    let skipped = skip_count.load(Ordering::Relaxed);
    let err = err_count.load(Ordering::Relaxed);
    println!(
        "[x64port-warm-shaders] Completed in {:.3}s ({:.1} shaders/s): {} OK, {} SKIPPED, {} FAILED (in={:.2} MiB -> DXIL={:.2} MiB)",
        elapsed,
        (ok + skipped) as f64 / elapsed.max(0.001),
        ok,
        skipped,
        err,
        total_in_bytes.load(Ordering::Relaxed) as f64 / 1048576.0,
        total_out_bytes.load(Ordering::Relaxed) as f64 / 1048576.0,
    );
    if err > 0 && !allow_partial { 1 } else { 0 }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: x64port-warm-shaders <input_file_or_dir_or_rpf> <output_cache_dir> [--wave=32|64] [--threads=N] [--validate] [--limit=N] [--skip-existing] [--allow-partial]"
        );
        std::process::exit(2);
    }
    let input_path = PathBuf::from(&args[1]);
    let output_dir = PathBuf::from(&args[2]);
    let mut max_wave: u32 = 32;
    let mut threads: usize = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut validate = false;
    let mut limit: usize = 0;
    let mut skip_existing = false;
    let mut allow_partial = false;

    for arg in &args[3..] {
        if let Some(v) = arg.strip_prefix("--wave=") {
            max_wave = v.parse().unwrap_or(32);
        } else if let Some(v) = arg.strip_prefix("--threads=") {
            threads = v.parse().unwrap_or(threads).max(1);
        } else if arg == "--validate" {
            validate = true;
        } else if let Some(v) = arg.strip_prefix("--limit=") {
            limit = v.parse().unwrap_or(0);
        } else if arg == "--skip-existing" {
            skip_existing = true;
        } else if arg == "--allow-partial" {
            allow_partial = true;
        }
    }

    if max_wave == 32 {
        x64port_assets::init_blackwell();
    } else {
        emit::set_host_max_wave(max_wave);
        emit::set_host_rdna(true);
    }

    if let Err(e) = fs::create_dir_all(&output_dir) {
        eprintln!(
            "Failed to create output cache directory {}: {e}",
            output_dir.display()
        );
        std::process::exit(1);
    }

    if is_archive_input(&input_path) {
        let code = run_archive(
            &input_path,
            &output_dir,
            max_wave,
            threads,
            validate,
            limit,
            skip_existing,
            allow_partial,
        );
        std::process::exit(code);
    }

    let mut files = Vec::new();
    collect_inputs(&input_path, &mut files);
    files.sort();
    if limit > 0 && files.len() > limit {
        files.truncate(limit);
    }

    if files.is_empty() {
        eprintln!("No shader files found under {}", input_path.display());
        std::process::exit(1);
    }

    println!(
        "[x64port-warm-shaders] Translating {} shaders (host max_wave={}, validate={}, threads={})...",
        files.len(),
        max_wave,
        validate,
        threads
    );
    let t0 = Instant::now();

    let files = Arc::new(files);
    let out_dir = Arc::new(output_dir);
    let cursor = Arc::new(AtomicUsize::new(0));
    let ok_count = Arc::new(AtomicUsize::new(0));
    let skip_count = Arc::new(AtomicUsize::new(0));
    let err_count = Arc::new(AtomicUsize::new(0));
    let total_in_bytes = Arc::new(AtomicUsize::new(0));
    let total_out_bytes = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads.min(files.len()) {
        let files = Arc::clone(&files);
        let out_dir = Arc::clone(&out_dir);
        let cursor = Arc::clone(&cursor);
        let ok_count = Arc::clone(&ok_count);
        let skip_count = Arc::clone(&skip_count);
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
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("shader");
                let dxil_path = out_dir.join(format!("{stem}.dxil"));
                if skip_existing && dxil_path.is_file() {
                    skip_count.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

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
                    Ok(mut host) => match verify_emitted_dxil(&host.dxil) {
                        Ok((dxil_len, ver_type)) => {
                            if validate
                                && let Err(e) = x64port_assets::validate_dxil_in_place(&mut host.dxil)
                            {
                                eprintln!(
                                    "  [FAIL] {}: dxil.dll validate error: {e}",
                                    path.display()
                                );
                                err_count.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                            let key = x64port_assets::compute_cache_key(&raw);
                            let meta_path = out_dir.join(format!("{stem}.meta.json"));
                            if let Err(e) = fs::write(&dxil_path, &host.dxil) {
                                eprintln!("  [FAIL] {}: write dxil error: {e}", path.display());
                                err_count.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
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
                                "  [OK]   {:<26} stage={:?}  in={:>5} B -> SM6.6 DXIL={:>5} B (ud={} dw, cbv={}, srv={}, uav={}, samp={}{})",
                                path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                                host.stage,
                                raw.len(),
                                dxil_len,
                                host.user_data_dwords(),
                                host.root_cbvs.len(),
                                host.root_srvs.len(),
                                host.root_uavs.len(),
                                host.static_samplers.len(),
                                if validate { ", dxil.dll OK" } else { "" },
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
    let skipped = skip_count.load(Ordering::Relaxed);
    let err = err_count.load(Ordering::Relaxed);
    println!(
        "[x64port-warm-shaders] Completed in {:.3}s: {ok} OK, {skipped} SKIPPED, {err} FAILED (in={} B -> DXIL={} B)",
        t0.elapsed().as_secs_f64(),
        total_in_bytes.load(Ordering::Relaxed),
        total_out_bytes.load(Ordering::Relaxed),
    );
    if err > 0 && !allow_partial {
        std::process::exit(1);
    }
}
