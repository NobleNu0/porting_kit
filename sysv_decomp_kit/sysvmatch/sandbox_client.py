"""Persistent RPC client for the SysV single-address-space sandbox (sandbox/sysv_sandbox_rpc.cpp)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sysvmatch.elf_obj import K_IMAGE_BASE, RelocatedElfObj
from sysvmatch.target import try_get_target

PACKAGE_DIR = Path(__file__).resolve().parent
BUILT_RPC_BIN = PACKAGE_DIR / ".cache" / "sysv_sandbox_rpc"


def build_sandbox(out: Path = BUILT_RPC_BIN, cxx: str | None = None) -> Path:
    """Compile sandbox/sysv_sandbox_rpc.cpp + sysv_trampoline.S (Linux x86-64 only) if missing or stale."""
    src_dir = PACKAGE_DIR / "sandbox"
    srcs = [src_dir / "sysv_sandbox_rpc.cpp", src_dir / "sysv_trampoline.S"]
    if out.exists() and all(out.stat().st_mtime >= s.stat().st_mtime for s in srcs):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cxx or os.environ.get("CXX", "clang++"), "-std=c++20", "-O2", "-Wall", "-Wextra", *map(str, srcs), "-o", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"sandbox build failed: {(proc.stderr or proc.stdout).strip()}")
    return out


def _default_rpc_bin() -> Path:
    t = try_get_target()
    return t.sandbox_rpc if (t and t.sandbox_rpc) else BUILT_RPC_BIN


def _default_elf_path() -> Path:
    t = try_get_target()
    if t is None:
        raise RuntimeError("SysvSandboxClient needs an elf_path or an active sysvmatch target")
    return t.elf_path


def _default_nids_path() -> Path:
    t = try_get_target()
    return t.nids_path if (t and t.nids_path) else Path("/nonexistent")

K_MOCK_STUB_BASE = 0x0000000106000000
K_MOCK_SLOT_STRIDE = 16
K_MAX_MOCK_SLOTS = 512
K_VTBL_SLOT_START = 440
K_VTBL_SLOT_COUNT = K_MAX_MOCK_SLOTS - K_VTBL_SLOT_START


@dataclass
class MockCallSpec:
    slot: int
    target_va: int
    ret_rax: int = 0
    ret_rdx: int = 0
    ret_xmm0: bytes = b"\x00" * 16
    ret_xmm1: bytes = b"\x00" * 16
    patch_text: bool = True
    int_arg_mask: int = 0x3F
    xmm_arg_mask: int = 0xFF
    ret_rax_seq: list[int] | None = None
    out_write_mask: int = 0
    out_write_len: int = 0


@dataclass
class SysvSandboxClient:
    rpc_bin: Path = field(default_factory=_default_rpc_bin)
    elf_path: Path = field(default_factory=_default_elf_path)
    nids_path: Path = field(default_factory=_default_nids_path)
    proc: subprocess.Popen[str] | None = None
    init_info: dict[str, Any] = field(default_factory=dict)

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.rpc_bin == BUILT_RPC_BIN:
            build_sandbox(self.rpc_bin)
        self.proc = subprocess.Popen(
            [str(self.rpc_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.init_info = self._cmd(f"INIT {self.elf_path}")
        if not self.init_info.get("ok"):
            raise RuntimeError(f"Sandbox INIT failed: {self.init_info}")

        # Point the __stack_chk_guard GOT slot at the sandbox TLS canary so stack-protected functions run
        if self.nids_path.exists():
            nids = json.loads(self.nids_path.read_text(encoding="utf-8"))
            tls_fs = int(self.init_info["tls_fs"], 16)
            canary_ptr = tls_fs + 0x28
            for gd in nids.get("glob_dat_symbols", []):
                if gd.get("resolved_name") == "__stack_chk_guard":
                    got_va = K_IMAGE_BASE + int(gd["got_va"], 16)
                    hex_ptr = struct.pack("<Q", canary_ptr).hex()
                    res = self._cmd(f"WRITE_STATIC {got_va:x} {hex_ptr}")
                    if not res.get("ok"):
                        raise RuntimeError(f"Failed patching __stack_chk_guard: {res}")

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            finally:
                self.proc = None

    def __enter__(self) -> SysvSandboxClient:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _cmd(self, line: str) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        assert self.proc is not None and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(f"Sandbox RPC exited unexpectedly: {err}")
        return json.loads(resp)

    def load_relocated_obj(self, rel_obj: RelocatedElfObj) -> None:
        res = self._cmd("RESET_OBJ")
        if not res.get("ok"):
            raise RuntimeError(f"RESET_OBJ failed: {res}")
        for sec in rel_obj.sections:
            cmd = f"LOAD_OBJ {sec.rel_off:x} {sec.size:x} {sec.prot} {sec.data.hex()}"
            res = self._cmd(cmd)
            if not res.get("ok"):
                raise RuntimeError(f"LOAD_OBJ failed on {sec.name}: {res}")

    def write_static(self, va: int, data: bytes) -> None:
        res = self._cmd(f"WRITE_STATIC {va:x} {data.hex()}")
        if not res.get("ok"):
            raise RuntimeError(f"WRITE_STATIC failed: {res}")

    def _format_body(
        self,
        regs: dict[str, int],
        xmms: list[bytes],
        stack_args: list[int],
        mem_writes: list[tuple[int, bytes]],
        mocks: list[MockCallSpec],
    ) -> list[str]:
        lines = []
        xmm_padded = [(xmms[i] if i < len(xmms) else b"\x00" * 16).ljust(16, b"\x00")[:16].hex() for i in range(8)]
        lines.append(
            "REGS "
            + " ".join(f"{(regs.get(r, 0) & 0xFFFFFFFFFFFFFFFF):x}" for r in ("rdi", "rsi", "rdx", "rcx", "r8", "r9"))
            + " "
            + " ".join(xmm_padded)
        )
        for sa in stack_args:
            lines.append(f"{(sa & 0xFFFFFFFFFFFFFFFF):x}")
        for va, bs in mem_writes:
            lines.append(f"{va:x} {bs.hex()}")
        for m in mocks:
            x0 = m.ret_xmm0.ljust(16, b"\x00")[:16].hex()
            x1 = m.ret_xmm1.ljust(16, b"\x00")[:16].hex()
            rseq = m.ret_rax_seq if m.ret_rax_seq is not None else [m.ret_rax]
            pt = 1 if m.patch_text else 0
            rseq_hex = " ".join(f"{v & 0xFFFFFFFFFFFFFFFF:x}" for v in rseq)
            lines.append(
                f"{m.slot} {m.target_va:x} {m.ret_rax:x} {m.ret_rdx:x} {x0} {x1} "
                f"{pt} {m.int_arg_mask:x} {m.xmm_arg_mask:x} {m.out_write_mask:x} {m.out_write_len} {len(rseq)}"
                + (f" {rseq_hex}" if rseq else "")
            )
        return lines

    def diff_pair(
        self,
        orig_va: int,
        cand_va: int,
        ret_kind: str = "i64",
        regs: dict[str, int] | None = None,
        xmms: list[bytes] | None = None,
        stack_args: list[int] | None = None,
        mem_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[MockCallSpec] | None = None,
        mxcsr_or: int = 0x8900,
        mxcsr_clear: int = 0x003F,
        timeout_ms: int = 25,
        orig_local_hi_delta: int = 0,
        orig_frame_size: int = 0,
    ) -> dict[str, Any]:
        regs = regs or {}
        xmms = xmms or []
        stack_args = stack_args or []
        mem_writes = mem_writes or []
        mocks = mocks or []

        header = (
            f"DIFF_PAIR {orig_va:x} {cand_va:x} {ret_kind} {timeout_ms} "
            f"{mxcsr_or:x} {mxcsr_clear:x} {len(stack_args)} {len(mem_writes)} {len(mocks)} "
            f"{orig_local_hi_delta} {orig_frame_size}"
        )
        body = self._format_body(regs, xmms, stack_args, mem_writes, mocks)
        return self._cmd("\n".join([header, *body]))

    def call_single(
        self,
        target_va: int,
        regs: dict[str, int] | None = None,
        xmms: list[bytes] | None = None,
        stack_args: list[int] | None = None,
        mem_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[MockCallSpec] | None = None,
        mxcsr_or: int = 0x8900,
        mxcsr_clear: int = 0x003F,
        timeout_ms: int = 25,
    ) -> dict[str, Any]:
        regs = regs or {}
        xmms = xmms or []
        stack_args = stack_args or []
        mem_writes = mem_writes or []
        mocks = mocks or []

        header = (
            f"CALL_SINGLE {target_va:x} {timeout_ms} "
            f"{mxcsr_or:x} {mxcsr_clear:x} {len(stack_args)} {len(mem_writes)} {len(mocks)}"
        )
        body = self._format_body(regs, xmms, stack_args, mem_writes, mocks)
        return self._cmd("\n".join([header, *body]))
