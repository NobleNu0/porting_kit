<#
.SYNOPSIS
    One-command Windows x64 bootstrap & build script for x64port_native.exe.

.EXAMPLE
    .\scripts\build_win64.ps1 -TargetExe C:\port\target.exe -DecompDir C:\port\decomp -ConfigPath C:\port\port_target.json -OracleDll C:\path\to\oracle_bridge.dll
#>

param(
    [Parameter(Mandatory = $false)]
    [string]$TargetExe = "..\target.exe",

    [Parameter(Mandatory = $false)]
    [string]$DecompDir = "..\decomp",

    [Parameter(Mandatory = $false)]
    [string]$ConfigPath = "",

    [Parameter(Mandatory = $false)]
    [string]$OracleDll = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("full", "verified_only")]
    [string]$LinkMode = "full",

    [switch]$SkipRust,
    [switch]$SkipCodegen,
    [switch]$SkipDecompLink
)

$ErrorActionPreference = "Stop"
$PortRoot = Split-Path -Parent $PSScriptRoot
Set-Location $PortRoot

Write-Host "=== x64port Windows x64 DX12 Port Builder ===" -ForegroundColor Cyan

# 1. Verify required native x64 tools
foreach ($tool in @("python", "cargo", "clang++", "lld-link", "cmake", "ninja")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found on PATH. Open an x64 Native Tools Command Prompt / install LLVM + Rust + CMake + Ninja."
    }
}

# 2. Build standalone Rust `x64port-assets` (+ `x64port-formats`)
if (-not $SkipRust) {
    Write-Host "`n[1/4] Building Rust x64port-assets (release)..." -ForegroundColor Yellow
    Push-Location "$PortRoot\rust"
    cargo build --release --workspace
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    Pop-Location
}

# 3. Optional: stage an external Stage 0 HLE oracle (`oracle_bridge.dll`) beside the executable
if ($OracleDll -ne "" -and (Test-Path $OracleDll)) {
    Write-Host "`n[2/4] Staging Stage 0 oracle $OracleDll..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path "$PortRoot\build" | Out-Null
    Copy-Item -Force $OracleDll "$PortRoot\build\oracle_bridge.dll"
    Write-Host "  Copied -> $PortRoot\build\oracle_bridge.dll" -ForegroundColor Green
} else {
    Write-Host "`n[2/4] No Stage 0 oracle staged (pass -OracleDll to copy an oracle_bridge.dll)." -ForegroundColor DarkGray
}

# 4. Generate PE data image, .portimg COFF section, trampolines, aliases, and IAT/TLS tables
if (-not $SkipCodegen) {
    Write-Host "`n[3/4] Running tools\gen_link_artifacts.py (--mode=$LinkMode)..." -ForegroundColor Yellow
    $TargetExeAbs = (Resolve-Path $TargetExe).Path
    $DecompAbs = (Resolve-Path $DecompDir).Path
    $GenArgs = @(
        "$PortRoot\tools\gen_link_artifacts.py",
        "--pe", $TargetExeAbs,
        "--db", "$DecompAbs\db\binary_index.sqlite",
        "--decomp", $DecompAbs,
        "--out", "$PortRoot\generated",
        "--mode", $LinkMode
    )
    if ($ConfigPath -ne "" -and (Test-Path $ConfigPath)) {
        $GenArgs += @("--config", (Resolve-Path $ConfigPath).Path)
    }
    & python @GenArgs
    if ($LASTEXITCODE -ne 0) { throw "gen_link_artifacts.py failed with exit code $LASTEXITCODE" }
}

# 5. Configure & build x64port_native.exe + x64port_host_tests with Clang + Ninja + lld-link
Write-Host "`n[4/4] Configuring & building x64port_native.exe (Clang x86_64-pc-windows-msvc + Ninja)..." -ForegroundColor Yellow
$LinkDecompOpt = if ($SkipDecompLink) { "OFF" } else { "ON" }
cmake -S "$PortRoot" -B "$PortRoot\build" -G Ninja `
    -DCMAKE_C_COMPILER=clang `
    -DCMAKE_CXX_COMPILER=clang++ `
    -DCMAKE_ASM_COMPILER=clang `
    -DCMAKE_BUILD_TYPE=Release `
    -DX64PORT_LINK_DECOMP="$LinkDecompOpt" `
    -DX64PORT_DECOMP_DIR="$((Resolve-Path $DecompDir).Path)"
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with exit code $LASTEXITCODE" }

if (-not $SkipDecompLink) {
    cmake --build "$PortRoot\build" --target x64port_decomp_objs
    if ($LASTEXITCODE -ne 0) { throw "cmake --build x64port_decomp_objs failed with exit code $LASTEXITCODE" }

    $VcallArgs = @(
        "$PortRoot\tools\gen_vcall_aliases.py",
        "--obj-dir", "$PortRoot\build\CMakeFiles\x64port_decomp_objs.dir",
        "--rsp", "$PortRoot\generated\port_func_aliases.rsp",
        "--refresh-base"
    )
    if ($ConfigPath -ne "" -and (Test-Path $ConfigPath)) {
        $VcallArgs += @("--config", (Resolve-Path $ConfigPath).Path)
    }
    & python @VcallArgs
    if ($LASTEXITCODE -ne 0) { throw "gen_vcall_aliases.py failed with exit code $LASTEXITCODE" }
}

cmake --build "$PortRoot\build"
if ($LASTEXITCODE -ne 0) { throw "cmake --build failed with exit code $LASTEXITCODE" }

if (Test-Path "$PortRoot\generated\port_image_data.bin") {
    Copy-Item -Force "$PortRoot\generated\port_image_data.bin" "$PortRoot\build\port_image_data.bin"
}

Write-Host "`n=== Build Complete! ===" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Run unit tests: .\build\x64port_host_tests.exe"
Write-Host "  2. Place D3D12 Agility SDK DLLs in .\build\D3D12\ (D3D12Core.dll, dxil.dll, D3D12SDKLayers.dll)"
Write-Host "  3. Stage 0 oracle boot (Interactive Session 1):"
Write-Host "     .\build\x64port_native.exe --stage0 --title-exe=C:\path\to\target.exe --data-dir=C:\port_data --cache-dir=C:\port_cache"
