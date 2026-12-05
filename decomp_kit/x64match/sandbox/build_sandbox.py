"""Host C++20 compiler driver for the native x86-64 Win64 single-address-space sandbox."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from x64match.config import get_active_config

SANDBOX_SRC = Path(__file__).resolve().parent / "win64_sandbox.cpp"


def default_sandbox_bin() -> Path:
    cfg = get_active_config()
    if cfg is not None and cfg.build_dir is not None:
        return cfg.build_dir / "win64_sandbox"
    return Path(__file__).resolve().parent.parent.parent / "build" / "win64_sandbox"


def find_host_clangxx() -> str:
    if sys.platform == "darwin":
        cands = ("clang++", "/usr/bin/clang++", "/opt/homebrew/opt/llvm/bin/clang++")
    else:
        cands = ("/usr/bin/clang++", "clang++", "/usr/bin/g++", "g++")
    for cand in cands:
        if "/" in cand:
            if Path(cand).exists():
                return cand
        else:
            p = shutil.which(cand)
            if p:
                return p
    raise RuntimeError("No host C++20 compiler found to build win64_sandbox")


def ensure_sandbox_built(out_bin: Path | None = None) -> Path:
    """Compile `win64_sandbox.cpp` cleanly with -Werror if missing or stale."""
    bin_path = Path(out_bin) if out_bin is not None else default_sandbox_bin()
    if bin_path.exists() and bin_path.stat().st_mtime >= SANDBOX_SRC.stat().st_mtime:
        return bin_path
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bin_path.with_name(f".win64_sandbox.{os.getpid()}.tmp")
    cc = find_host_clangxx()
    if sys.platform == "darwin":
        target_flags = ["--target=x86_64-apple-macos"]
    elif sys.platform.startswith("linux"):
        target_flags = ["-no-pie"]
    else:
        raise RuntimeError(f"Unsupported host platform for win64_sandbox: {sys.platform}")
    cmd = [
        cc,
        *target_flags,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        str(SANDBOX_SRC),
        "-o",
        str(tmp_bin),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to build win64_sandbox:\n{r.stderr}")
    os.replace(tmp_bin, bin_path)
    return bin_path
