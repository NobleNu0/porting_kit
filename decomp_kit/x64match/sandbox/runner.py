"""Win64 single-address-space differential execution sandbox RPC client."""
from __future__ import annotations

import json
import select
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from x64match.config import DEFAULT_MXCSR_CLEAR, DEFAULT_MXCSR_OR, get_active_config
from x64match.sandbox.build_sandbox import ensure_sandbox_built
from x64match.sandbox.coff import RelocatedCoff

MOCK_SLOT_STRIDE = 16


def _align_up(x: int, a: int = 0x1000) -> int:
    return (x + a - 1) & ~(a - 1)


@dataclass
class Win64Buf:
    data: bytes
    align: int = 16
    va: int | None = None

    @classmethod
    def from_bytes(cls, b: bytes, align: int = 16) -> Win64Buf:
        return cls(bytes(b), align=align)

    @classmethod
    def from_cstr(cls, s: bytes) -> Win64Buf:
        return cls(bytes(s) + b"\x00", align=16)


@dataclass
class Win64Float:
    val: float


@dataclass
class Win64Double:
    val: float


@dataclass
class Win64Vec4f:
    vals: tuple[float, float, float, float]


@dataclass
class Win64Mock:
    target_va: int
    ret_rax: int | list[int] = 0
    ret_xmm0: bytes | list[bytes] = b"\x00" * 16
    patch_text: bool = True
    slot_idx: int | None = None
    n_int_args: int = 4
    check_xmm0: bool = False
    n_xmm_args: int = 0
    out_write_mask: int = 0
    out_write_len: int = 0


@dataclass
class Win64MockV2(Win64Mock):
    """Win64Mock extended with exact per-invocation out-param byte payloads."""

    out_write_seq: tuple[bytes, ...] | list[bytes] = field(default_factory=tuple)


@dataclass
class Win64Result:
    status: str
    rax: int
    xmm0: bytes
    xmm1: bytes
    mxcsr: int
    rsp_ok: bool
    gpr_clobber: int
    xmm_clobber: int
    fault_sig: int
    fault_addr: int
    fault_rip: int
    buffers: list[bytes]
    writes: list[tuple[int, bytes]]
    calls: list[tuple[int, int, int, int, int, bytes]]
    calls_xmm: list[tuple[bytes, bytes, bytes, bytes]] = field(default_factory=list)

    @property
    def u32(self) -> int:
        return self.rax & 0xFFFFFFFF

    @property
    def i32(self) -> int:
        v = self.rax & 0xFFFFFFFF
        return v - 0x100000000 if (v & 0x80000000) else v

    @property
    def u64(self) -> int:
        return self.rax & 0xFFFFFFFFFFFFFFFF

    @property
    def f32(self) -> float:
        return struct.unpack("<f", self.xmm0[:4])[0]

    @property
    def f32_bits(self) -> int:
        return struct.unpack("<I", self.xmm0[:4])[0]

    @property
    def f64(self) -> float:
        return struct.unpack("<d", self.xmm0[:8])[0]

    @property
    def vec4f_bits(self) -> tuple[int, int, int, int]:
        return struct.unpack("<4I", self.xmm0)


class Win64ExecutionError(RuntimeError):
    def __init__(self, msg: str, result: Win64Result | None = None):
        super().__init__(msg)
        self.result = result


def _format_mock_line_v2(mi: int, mk: Win64Mock, *, include_stk_mock_fields: bool = True) -> str:
    slot = mk.slot_idx if mk.slot_idx is not None else mi
    rseq = mk.ret_rax if isinstance(mk.ret_rax, list) else [mk.ret_rax]
    xseq = mk.ret_xmm0 if isinstance(mk.ret_xmm0, list) else [mk.ret_xmm0]
    nx = max(mk.n_xmm_args, 1 if mk.check_xmm0 else 0)
    ow_seq = getattr(mk, "out_write_seq", ()) or ()
    tail = ""
    if include_stk_mock_fields or mk.out_write_mask or ow_seq:
        tail = f" {hex(mk.out_write_mask & 0xFFFFFFFF)} {int(mk.out_write_len)}"
        if ow_seq:
            ow_toks = [(bytes(b).hex() if b else "-") for b in ow_seq]
            tail += f" {len(ow_toks)} {' '.join(ow_toks)}"
    return (
        f"{slot} {hex(mk.target_va)} {1 if mk.patch_text else 0} "
        f"{len(rseq)} {' '.join(hex(v & 0xFFFFFFFFFFFFFFFF) for v in rseq)} "
        f"{len(xseq)} {' '.join((x or bytes(16)).hex() for x in xseq)} {mk.n_int_args} {nx}{tail}\n"
    )


class Win64Sandbox:
    """Persistent native x86-64 (Linux) or Rosetta 2 (macOS) Win64 single-address-space sandbox."""

    def __init__(
        self,
        exe_path: Path | None = None,
        *,
        chkstk_rvas: list[int] | None = None,
        sandbox_bin: Path | None = None,
    ):
        cfg = get_active_config()
        if exe_path is None:
            if cfg is None:
                raise ValueError("exe_path must be provided when no active TargetConfig is set")
            exe_path = cfg.pe_path
        self.exe_path = Path(exe_path).resolve()
        sb_bin = ensure_sandbox_built(sandbox_bin)
        launch_cmd = (
            ["arch", "-x86_64", str(sb_bin), str(self.exe_path)]
            if sys.platform == "darwin"
            else [str(sb_bin), str(self.exe_path)]
        )
        self._proc = subprocess.Popen(
            launch_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        info = self._rpc("PING\n")
        if not info.get("ok"):
            raise RuntimeError(f"win64_sandbox PING failed: {info}")
        self.image_base = int(info["image_base"], 16)
        self.mock_base = int(info["mock_base"], 16)
        self.coff_base = int(info["coff_base"], 16)
        self.guest_stack_base = int(info.get("guest_stack_base", "0x160000000"), 16)
        self.heap_base = int(info["heap_base"], 16)
        self.tls_ptrs_base = int(info.get("tls_ptrs_base", "0x180000000"), 16)
        self.tls_block0 = int(info["tls_block0"], 16)
        self.tls_template_len = int(info["tls_template_len"])
        self._loaded_coff: RelocatedCoff | None = None

        eff_chkstk = list(chkstk_rvas) if chkstk_rvas is not None else (list(cfg.chkstk_rvas) if cfg else [])
        if eff_chkstk:
            self.set_chkstk_rvas(eff_chkstk)

        if sys.platform == "linux":
            self._rpc("SET_ORIG_UNALIGNED_SSE 1\n")
            if self.image_base >= 0x110000000:
                self._rpc("SET_LEGACY_LOW_RO_MAP 1\n")

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write("QUIT\n")
                self._proc.stdin.flush()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            for s in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
        self._proc = None

    def __enter__(self) -> Win64Sandbox:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _rpc(self, payload: str, rpc_timeout_s: float = 20.0) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()
        rlist, _, _ = select.select([self._proc.stdout], [], [], rpc_timeout_s)
        if not rlist:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None
            raise TimeoutError(f"win64_sandbox RPC timed out after {rpc_timeout_s:.1f}s")
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"win64_sandbox exited unexpectedly (rc={self._proc.poll()}): {err}")
        return json.loads(line)

    def mock_stub_va(self, slot_idx: int) -> int:
        return self.mock_base + slot_idx * MOCK_SLOT_STRIDE

    def set_chkstk_rvas(self, rvas: list[int]) -> None:
        toks = " ".join(hex(int(r)) for r in rvas)
        cmd = f"SET_CHKSTK_RVAS {len(rvas)}" + (f" {toks}" if toks else "") + "\n"
        resp = self._rpc(cmd)
        if not resp.get("ok"):
            raise RuntimeError(f"SET_CHKSTK_RVAS failed: {resp}")

    def set_predirty(self, vas: list[int]) -> None:
        pages: list[int] = []
        seen: set[int] = set()
        for v in vas:
            pg = int(v) & ~0xFFF
            if pg > 0 and pg not in seen:
                seen.add(pg)
                pages.append(pg)
        toks = " ".join(hex(pg) for pg in pages)
        cmd = f"SET_PREDIRTY {len(pages)}" + (f" {toks}" if toks else "") + "\n"
        resp = self._rpc(cmd)
        if not resp.get("ok"):
            raise RuntimeError(f"SET_PREDIRTY failed: {resp}")

    def load_coff(self, coff: RelocatedCoff) -> None:
        lines = [f"LOAD_COFF {len(coff.sections)}\n"]
        for s in coff.sections:
            dhex = s.data.hex() if s.data else "-"
            lines.append(f"{hex(s.va)} {hex(s.size)} {s.perm} {dhex}\n")
        resp = self._rpc("".join(lines))
        if not resp.get("ok"):
            raise RuntimeError(f"LOAD_COFF failed: {resp}")
        self._loaded_coff = coff

    def _prepare_call_inputs(
        self,
        args: list[Any],
        *,
        temp_writes: list[tuple[int, bytes]] | None = None,
        xmm_override: dict[int, bytes | Win64Float | Win64Double | Win64Vec4f] | None = None,
    ) -> tuple[list[int], list[bytes], list[int], list[tuple[int, bytes]], list[tuple[int, int]]]:
        int_args = [0, 0, 0, 0]
        xmm_args = [b"\x00" * 16] * 4
        stack_args: list[int] = []
        writes: list[tuple[int, bytes]] = list(temp_writes or [])
        reads: list[tuple[int, int]] = []

        heap_cursor = self.heap_base + 0x1000
        for idx, arg in enumerate(args):
            is_xmm = False
            val_int = 0
            xbytes = b"\x00" * 16
            if isinstance(arg, Win64Buf):
                if arg.va is not None:
                    ptr = arg.va
                else:
                    heap_cursor = _align_up(heap_cursor, max(16, arg.align))
                    ptr = heap_cursor
                    heap_cursor += _align_up(max(1, len(arg.data)) + 64, 64)
                if arg.data:
                    writes.append((ptr, arg.data))
                reads.append((ptr, len(arg.data)))
                val_int = ptr
            elif isinstance(arg, Win64Float):
                xbytes = struct.pack("<f", arg.val) + b"\x00" * 12
                is_xmm = True
            elif isinstance(arg, Win64Double):
                xbytes = struct.pack("<d", arg.val) + b"\x00" * 8
                is_xmm = True
            elif isinstance(arg, Win64Vec4f):
                xbytes = struct.pack("<4f", *arg.vals)
                is_xmm = True
            elif isinstance(arg, int):
                val_int = arg & 0xFFFFFFFFFFFFFFFF
            else:
                raise TypeError(f"Unsupported Win64 arg type: {type(arg)}")

            if idx < 4:
                if is_xmm:
                    xmm_args[idx] = xbytes
                    int_args[idx] = int.from_bytes(xbytes[:8], "little")
                else:
                    int_args[idx] = val_int
            else:
                stack_args.append(int.from_bytes(xbytes[:8], "little") if is_xmm else val_int)

        if xmm_override:
            for reg_idx, xval in xmm_override.items():
                if not (0 <= reg_idx < 4):
                    raise ValueError(f"xmm_override register index out of range (0..3): {reg_idx}")
                if isinstance(xval, Win64Float):
                    xmm_args[reg_idx] = struct.pack("<f", xval.val) + b"\x00" * 12
                elif isinstance(xval, Win64Double):
                    xmm_args[reg_idx] = struct.pack("<d", xval.val) + b"\x00" * 8
                elif isinstance(xval, Win64Vec4f):
                    xmm_args[reg_idx] = struct.pack("<4f", *xval.vals)
                elif isinstance(xval, (bytes, bytearray)) and len(xval) == 16:
                    xmm_args[reg_idx] = bytes(xval)
                else:
                    raise TypeError(f"Unsupported xmm_override value for xmm{reg_idx}: {type(xval)}")
        return int_args, xmm_args, stack_args, writes, reads

    def _diff_pair_impl(
        self,
        cmd_header: str,
        args: list[Any],
        *,
        temp_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[Win64Mock] | None = None,
        xmm_override: dict[int, bytes | Win64Float | Win64Double | Win64Vec4f] | None = None,
        include_stk_mock_fields: bool = False,
    ) -> dict[str, Any]:
        int_args, xmm_args, stack_args, writes, _reads = self._prepare_call_inputs(
            args, temp_writes=temp_writes, xmm_override=xmm_override
        )
        mock_list = list(mocks or [])
        lines = [
            f"{cmd_header} {len(stack_args)} {len(writes)} {len(mock_list)}\n",
            " ".join(hex(v) for v in int_args) + " " + " ".join(x.hex() for x in xmm_args) + "\n",
        ]
        for sv in stack_args:
            lines.append(f"{hex(sv)}\n")
        for wva, wbytes in writes:
            lines.append(f"{hex(wva)} {wbytes.hex()}\n")
        for mi, mk in enumerate(mock_list):
            lines.append(_format_mock_line_v2(mi, mk, include_stk_mock_fields=include_stk_mock_fields))
        return self._rpc("".join(lines))

    def diff_pair(
        self,
        orig_va: int,
        cand_va: int,
        args: list[Any],
        *,
        ret_kind: str = "u64",
        temp_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[Win64Mock] | None = None,
        timeout_ms: int = 2000,
        mxcsr_or: int = DEFAULT_MXCSR_OR,
        mxcsr_clear: int = DEFAULT_MXCSR_CLEAR,
        xmm_override: dict[int, bytes | Win64Float | Win64Double | Win64Vec4f] | None = None,
    ) -> dict[str, Any]:
        hdr = f"DIFF_PAIR {hex(orig_va)} {hex(cand_va)} {ret_kind} {timeout_ms} {hex(mxcsr_or)} {hex(mxcsr_clear)}"
        return self._diff_pair_impl(
            hdr, args, temp_writes=temp_writes, mocks=mocks, xmm_override=xmm_override, include_stk_mock_fields=False
        )

    def diff_pair_stk(
        self,
        orig_va: int,
        cand_va: int,
        args: list[Any],
        *,
        orig_local_hi_delta: int = 8,
        max_snap_bytes: int = 256,
        ret_kind: str = "u64",
        temp_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[Win64Mock] | None = None,
        timeout_ms: int = 2000,
        mxcsr_or: int = DEFAULT_MXCSR_OR,
        mxcsr_clear: int = DEFAULT_MXCSR_CLEAR,
        xmm_override: dict[int, bytes | Win64Float | Win64Double | Win64Vec4f] | None = None,
    ) -> dict[str, Any]:
        hdr = (
            f"DIFF_PAIR_STK {hex(orig_va)} {hex(cand_va)} {ret_kind} {timeout_ms} "
            f"{hex(mxcsr_or)} {hex(mxcsr_clear)} {int(orig_local_hi_delta)} {int(max_snap_bytes)}"
        )
        return self._diff_pair_impl(
            hdr, args, temp_writes=temp_writes, mocks=mocks, xmm_override=xmm_override, include_stk_mock_fields=True
        )

    def diff_pair_stk_mem(
        self,
        orig_va: int,
        cand_va: int,
        args: list[Any],
        *,
        orig_local_hi_delta: int = 8,
        max_snap_bytes: int = 256,
        ret_kind: str = "u64",
        temp_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[Win64Mock] | None = None,
        timeout_ms: int = 2000,
        mxcsr_or: int = DEFAULT_MXCSR_OR,
        mxcsr_clear: int = DEFAULT_MXCSR_CLEAR,
        xmm_override: dict[int, bytes | Win64Float | Win64Double | Win64Vec4f] | None = None,
    ) -> dict[str, Any]:
        """Run orig_va vs cand_va with stack-frame + dirty non-stack heap/global stack-pointer relocation."""
        hdr = (
            f"DIFF_PAIR_STK_MEM {hex(orig_va)} {hex(cand_va)} {ret_kind} {timeout_ms} "
            f"{hex(mxcsr_or)} {hex(mxcsr_clear)} {int(orig_local_hi_delta)} {int(max_snap_bytes)}"
        )
        return self._diff_pair_impl(
            hdr, args, temp_writes=temp_writes, mocks=mocks, xmm_override=xmm_override, include_stk_mock_fields=True
        )

    def call(
        self,
        target_va: int,
        args: list[Any],
        *,
        temp_writes: list[tuple[int, bytes]] | None = None,
        mocks: list[Win64Mock] | None = None,
        timeout_ms: int = 2000,
        mxcsr_or: int = DEFAULT_MXCSR_OR,
        mxcsr_clear: int = DEFAULT_MXCSR_CLEAR,
        allow_fault: bool = False,
        xmm_override: dict[int, bytes | Win64Float | Win64Double | Win64Vec4f] | None = None,
    ) -> Win64Result:
        int_args, xmm_args, stack_args, writes, reads = self._prepare_call_inputs(
            args, temp_writes=temp_writes, xmm_override=xmm_override
        )
        mock_list = list(mocks or [])
        lines = [
            f"CALL {hex(target_va)} {timeout_ms} {hex(mxcsr_or)} {hex(mxcsr_clear)} "
            f"{len(stack_args)} {len(writes)} {len(mock_list)} {len(reads)}\n",
            " ".join(hex(v) for v in int_args) + " " + " ".join(x.hex() for x in xmm_args) + "\n",
        ]
        for sv in stack_args:
            lines.append(f"{hex(sv)}\n")
        for wva, wbytes in writes:
            lines.append(f"{hex(wva)} {wbytes.hex()}\n")
        for mi, mk in enumerate(mock_list):
            lines.append(_format_mock_line_v2(mi, mk, include_stk_mock_fields=True))
        for rva, rlen in reads:
            lines.append(f"{hex(rva)} {rlen}\n")

        resp = self._rpc("".join(lines))
        res = Win64Result(
            status=resp["status"],
            rax=int(resp["rax"], 16),
            xmm0=bytes.fromhex(resp["xmm0"]),
            xmm1=bytes.fromhex(resp["xmm1"]),
            mxcsr=int(resp["mxcsr"], 16),
            rsp_ok=bool(resp["rsp_ok"]),
            gpr_clobber=int(resp["gpr_clobber"]),
            xmm_clobber=int(resp["xmm_clobber"]),
            fault_sig=int(resp["fault_sig"]),
            fault_addr=int(resp["fault_addr"], 16),
            fault_rip=int(resp["fault_rip"], 16),
            buffers=[bytes.fromhex(h) for h in resp["buffers"]],
            writes=[(int(va_h, 16), bytes.fromhex(bh)) for va_h, bh in resp["writes"]],
            calls=[
                (int(c[0], 16), int(c[1], 16), int(c[2], 16), int(c[3], 16), int(c[4], 16), bytes.fromhex(c[5]))
                for c in resp["calls"]
            ],
            calls_xmm=[
                (
                    bytes.fromhex(c[5]),
                    bytes.fromhex(c[6]) if len(c) > 6 else b"\x00" * 16,
                    bytes.fromhex(c[7]) if len(c) > 7 else b"\x00" * 16,
                    bytes.fromhex(c[8]) if len(c) > 8 else b"\x00" * 16,
                )
                for c in resp["calls"]
            ],
        )
        if not allow_fault and res.status != "ok":
            raise Win64ExecutionError(
                f"Win64 call to {hex(target_va)} failed: status={res.status} "
                f"sig={res.fault_sig} addr={hex(res.fault_addr)} rip={hex(res.fault_rip)} "
                f"rsp_ok={res.rsp_ok} gpr_clobber={hex(res.gpr_clobber)} xmm_clobber={hex(res.xmm_clobber)}",
                result=res,
            )
        return res


def strict_f32_equal(
    a_bits: int,
    b_bits: int,
    *,
    max_ulp: int = 0,
    strict_nan_sign: bool = True,
    strict_zero_sign: bool = True,
) -> tuple[bool, str]:
    a_bits &= 0xFFFFFFFF
    b_bits &= 0xFFFFFFFF
    if a_bits == b_bits:
        return True, ""
    a_exp = (a_bits >> 23) & 0xFF
    b_exp = (b_bits >> 23) & 0xFF
    a_frac = a_bits & 0x7FFFFF
    b_frac = b_bits & 0x7FFFFF
    a_nan = (a_exp == 0xFF) and (a_frac != 0)
    b_nan = (b_exp == 0xFF) and (b_frac != 0)
    if a_nan or b_nan:
        if not (a_nan and b_nan):
            return False, f"NaN mismatch: 0x{a_bits:08x} vs 0x{b_bits:08x}"
        if strict_nan_sign and ((a_bits >> 31) != (b_bits >> 31)):
            return False, f"NaN sign bit mismatch: 0x{a_bits:08x} vs 0x{b_bits:08x}"
        return True, ""
    a_zero = (a_bits & 0x7FFFFFFF) == 0
    b_zero = (b_bits & 0x7FFFFFFF) == 0
    if a_zero and b_zero:
        if strict_zero_sign and a_bits != b_bits:
            return False, f"Signed zero mismatch: 0x{a_bits:08x} vs 0x{b_bits:08x}"
        return True, ""
    if (a_exp == 0xFF) or (b_exp == 0xFF):
        return False, f"Inf mismatch: 0x{a_bits:08x} vs 0x{b_bits:08x}"
    ai = (0x80000000 - (a_bits & 0x7FFFFFFF)) if (a_bits & 0x80000000) else (a_bits + 0x80000000)
    bi = (0x80000000 - (b_bits & 0x7FFFFFFF)) if (b_bits & 0x80000000) else (b_bits + 0x80000000)
    ulp = abs(ai - bi)
    if ulp <= max_ulp:
        return True, ""
    af = struct.unpack("<f", struct.pack("<I", a_bits))[0]
    bf = struct.unpack("<f", struct.pack("<I", b_bits))[0]
    return False, f"ULP={ulp} > {max_ulp}: {af!r} (0x{a_bits:08x}) vs {bf!r} (0x{b_bits:08x})"


def diff_win64_func(
    sb: Win64Sandbox,
    coff: RelocatedCoff,
    orig_rva: int,
    cand_sym: str,
    cases: list[dict[str, Any]],
    *,
    ret_kind: str = "u64",
    max_ulp: int = 0,
    strict_nan_sign: bool = True,
    strict_zero_sign: bool = True,
    timeout_ms: int = 2000,
    mxcsr_or: int = DEFAULT_MXCSR_OR,
    f32_write_ranges: list[tuple[int, int]] | None = None,
) -> int:
    if cand_sym not in coff.symbols:
        raise KeyError(f"Candidate symbol '{cand_sym}' missing in {coff.obj_path}")
    orig_va = sb.image_base + orig_rva
    cand_va = coff.symbols[cand_sym]

    for ci, case in enumerate(cases):
        args = case.get("args", [])
        tw = case.get("temp_writes")
        mocks = case.get("mocks")
        mx_or = case.get("mxcsr_or", mxcsr_or)
        xov = case.get("xmm_override")

        ores = sb.call(orig_va, args, temp_writes=tw, mocks=mocks, timeout_ms=timeout_ms, mxcsr_or=mx_or, xmm_override=xov)
        cres = sb.call(cand_va, args, temp_writes=tw, mocks=mocks, timeout_ms=timeout_ms, mxcsr_or=mx_or, xmm_override=xov)

        if ret_kind == "void":
            pass
        elif ret_kind == "u8":
            if (ores.rax & 0xFF) != (cres.rax & 0xFF):
                raise AssertionError(f"[{cand_sym} case #{ci}] u8 rax mismatch: orig={hex(ores.rax&0xFF)} cand={hex(cres.rax&0xFF)}")
        elif ret_kind == "u16":
            if (ores.rax & 0xFFFF) != (cres.rax & 0xFFFF):
                raise AssertionError(f"[{cand_sym} case #{ci}] u16 rax mismatch: orig={hex(ores.rax&0xFFFF)} cand={hex(cres.rax&0xFFFF)}")
        elif ret_kind == "u32":
            if ores.u32 != cres.u32:
                raise AssertionError(f"[{cand_sym} case #{ci}] u32 rax mismatch: orig={hex(ores.u32)} cand={hex(cres.u32)}")
        elif ret_kind == "u64":
            if ores.u64 != cres.u64:
                raise AssertionError(f"[{cand_sym} case #{ci}] u64 rax mismatch: orig={hex(ores.u64)} cand={hex(cres.u64)}")
        elif ret_kind == "f32":
            ok, msg = strict_f32_equal(ores.f32_bits, cres.f32_bits, max_ulp=max_ulp, strict_nan_sign=strict_nan_sign, strict_zero_sign=strict_zero_sign)
            if not ok:
                raise AssertionError(f"[{cand_sym} case #{ci}] f32 xmm0 mismatch: {msg}")
        elif ret_kind == "f64":
            if ores.xmm0[:8] != cres.xmm0[:8]:
                raise AssertionError(f"[{cand_sym} case #{ci}] f64 xmm0 mismatch: orig={ores.xmm0[:8].hex()} cand={cres.xmm0[:8].hex()}")
        elif ret_kind == "vec4f":
            for lane, (ob, cb) in enumerate(zip(ores.vec4f_bits, cres.vec4f_bits)):
                ok, msg = strict_f32_equal(ob, cb, max_ulp=max_ulp, strict_nan_sign=strict_nan_sign, strict_zero_sign=strict_zero_sign)
                if not ok:
                    raise AssertionError(f"[{cand_sym} case #{ci}] vec4f lane {lane} mismatch: {msg}")
        elif ret_kind == "xmm0_bits":
            if ores.xmm0 != cres.xmm0:
                raise AssertionError(f"[{cand_sym} case #{ci}] xmm0 mismatch: orig={ores.xmm0.hex()} cand={cres.xmm0.hex()}")
        else:
            raise ValueError(f"Unknown ret_kind: {ret_kind}")

        if ores.writes != cres.writes:
            if max_ulp > 0 and f32_write_ranges:
                o_map: dict[int, int] = {}
                c_map: dict[int, int] = {}
                for va, bs in ores.writes:
                    for k, b in enumerate(bs):
                        o_map[va + k] = b
                for va, bs in cres.writes:
                    for k, b in enumerate(bs):
                        c_map[va + k] = b
                checked_f32: set[int] = set()
                for addr in sorted(set(o_map) | set(c_map)):
                    in_f32 = any(lo <= addr < hi for lo, hi in f32_write_ranges)
                    if not in_f32:
                        if o_map.get(addr) != c_map.get(addr):
                            raise AssertionError(
                                f"[{cand_sym} case #{ci}] Dirty write mismatch outside float ranges at {hex(addr)}"
                            )
                    else:
                        base4 = addr & ~3
                        if base4 in checked_f32:
                            continue
                        checked_f32.add(base4)
                        ob = bytes(o_map.get(base4 + j, 0) for j in range(4))
                        cb = bytes(c_map.get(base4 + j, 0) for j in range(4))
                        ok, msg = strict_f32_equal(
                            struct.unpack("<I", ob)[0],
                            struct.unpack("<I", cb)[0],
                            max_ulp=max_ulp,
                            strict_nan_sign=strict_nan_sign,
                            strict_zero_sign=strict_zero_sign,
                        )
                        if not ok:
                            raise AssertionError(f"[{cand_sym} case #{ci}] Float dirty write mismatch at {hex(base4)}: {msg}")
            else:
                raise AssertionError(
                    f"[{cand_sym} case #{ci}] FULL dirty write-set mismatch!\n"
                    f"  orig writes ({len(ores.writes)}): {[(hex(v), b.hex()) for v, b in ores.writes[:6]]}\n"
                    f"  cand writes ({len(cres.writes)}): {[(hex(v), b.hex()) for v, b in cres.writes[:6]]}"
                )

        mock_arity = {
            mk.target_va: (mk.n_int_args, max(mk.n_xmm_args, 1 if mk.check_xmm0 else 0))
            for mk in (mocks or [])
        }
        def _proj_calls(res: Win64Result) -> list[tuple[Any, ...]]:
            out_c = []
            for idx_c, c in enumerate(res.calls):
                tva = c[0]
                ni, nx = mock_arity.get(tva, (4, 0))
                item: list[Any] = [tva, *c[1 : 1 + ni]]
                if nx > 0:
                    xmms = res.calls_xmm[idx_c] if idx_c < len(res.calls_xmm) else (c[5], b"\x00" * 16, b"\x00" * 16, b"\x00" * 16)
                    item.extend(xmms[:nx])
                out_c.append(tuple(item))
            return out_c

        if _proj_calls(ores) != _proj_calls(cres):
            raise AssertionError(
                f"[{cand_sym} case #{ci}] Call trace mismatch!\n"
                f"  orig calls: {_proj_calls(ores)}\n"
                f"  cand calls: {_proj_calls(cres)}"
            )
    return len(cases)


def diff_win64_fast(
    sb: Win64Sandbox,
    coff: RelocatedCoff,
    orig_rva: int,
    cand_sym: str,
    cases: list[dict[str, Any]],
    *,
    ret_kind: str = "u64",
    max_ulp: int = 0,
    strict_nan_sign: bool = True,
    strict_zero_sign: bool = True,
    timeout_ms: int = 2000,
    mxcsr_or: int = DEFAULT_MXCSR_OR,
    f32_write_ranges: list[tuple[int, int]] | None = None,
    stack_reloc: tuple[int, int] | None = None,
    reloc_mem: bool = False,
) -> int:
    if max_ulp > 0 or not strict_nan_sign or not strict_zero_sign or f32_write_ranges:
        if stack_reloc is not None:
            raise ValueError("stack_reloc (DIFF_PAIR_STK) requires exact max_ulp=0 strict comparison")
        return diff_win64_func(
            sb, coff, orig_rva, cand_sym, cases,
            ret_kind=ret_kind, max_ulp=max_ulp,
            strict_nan_sign=strict_nan_sign, strict_zero_sign=strict_zero_sign,
            timeout_ms=timeout_ms, mxcsr_or=mxcsr_or, f32_write_ranges=f32_write_ranges,
        )
    if cand_sym not in coff.symbols:
        raise KeyError(f"Candidate symbol '{cand_sym}' missing in {coff.obj_path}")
    orig_va = sb.image_base + orig_rva
    cand_va = coff.symbols[cand_sym]
    for ci, case in enumerate(cases):
        if stack_reloc is not None:
            fn = sb.diff_pair_stk_mem if reloc_mem else sb.diff_pair_stk
            resp = fn(
                orig_va, cand_va, case.get("args", []),
                orig_local_hi_delta=int(stack_reloc[0]),
                max_snap_bytes=int(stack_reloc[1]),
                ret_kind=ret_kind,
                temp_writes=case.get("temp_writes"),
                mocks=case.get("mocks"),
                timeout_ms=timeout_ms,
                mxcsr_or=case.get("mxcsr_or", mxcsr_or),
                xmm_override=case.get("xmm_override"),
            )
            tag = "DIFF_PAIR_STK_MEM" if reloc_mem else "DIFF_PAIR_STK"
        else:
            resp = sb.diff_pair(
                orig_va, cand_va, case.get("args", []),
                ret_kind=ret_kind,
                temp_writes=case.get("temp_writes"),
                mocks=case.get("mocks"),
                timeout_ms=timeout_ms,
                mxcsr_or=case.get("mxcsr_or", mxcsr_or),
                xmm_override=case.get("xmm_override"),
            )
            tag = "DIFF_PAIR"
        if not resp.get("ok"):
            raise AssertionError(
                f"[{cand_sym} case #{ci}] {tag} failed: {resp.get('reason')}: {resp.get('detail')}"
            )
    return len(cases)
