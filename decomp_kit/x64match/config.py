"""Target PE configuration dataclass and JSON loader for x64match."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
RUNTIME_INCLUDE_DIR = PACKAGE_ROOT / "runtime" / "include"
RUNTIME_FREESTANDING_DIR = PACKAGE_ROOT / "runtime" / "freestanding"

DEFAULT_MXCSR_OR = 0x8900
DEFAULT_MXCSR_CLEAR = 0x003F

DEFAULT_COMPILER_FLAGS: tuple[str, ...] = (
    "--target=x86_64-pc-windows-msvc",
    "-march=znver2",
    "-std=c++20",
    "-O2",
    "-ffp-contract=off",
    "-fno-exceptions",
    "-fno-rtti",
    "-mno-stack-arg-probe",
    "-fno-asynchronous-unwind-tables",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
    "-D__MM_MALLOC_H",
)


def _parse_int(val: Any) -> int:
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        return int(val.strip(), 0)
    raise ValueError(f"Expected integer or hex string, got {val!r}")


def _parse_int_list(vals: Any) -> list[int]:
    if not vals:
        return []
    return [_parse_int(v) for v in vals]


def read_pe_image_base(pe_path: Path) -> int:
    """Read ImageBase directly from a PE32+ (Win64) optional header."""
    p = Path(pe_path)
    with p.open("rb") as f:
        dos = f.read(64)
        if len(dos) < 64 or dos[:2] != b"MZ":
            raise ValueError(f"Not a valid PE file (missing MZ header): {p}")
        pe_off = struct.unpack_from("<I", dos, 0x3C)[0]
        f.seek(pe_off)
        pe_hdr = f.read(24 + 32)
        if len(pe_hdr) < 56 or pe_hdr[:4] != b"PE\x00\x00":
            raise ValueError(f"Not a valid PE file (missing PE signature): {p}")
        magic = struct.unpack_from("<H", pe_hdr, 24)[0]
        if magic != 0x20B:
            raise ValueError(f"Expected PE32+ (0x20B) optional header, got {hex(magic)} in {p}")
        return int(struct.unpack_from("<Q", pe_hdr, 24 + 24)[0])


@dataclass
class TargetConfig:
    pe_path: Path
    db_path: Path
    image_base: int | None = None
    chkstk_rvas: list[int] = field(default_factory=list)
    security_cookie_rva: int | None = None
    crt_helper_rvas: list[int] = field(default_factory=list)
    tls_init_callee_rvas: list[int] = field(default_factory=list)
    compiler_flags: list[str] = field(default_factory=lambda: list(DEFAULT_COMPILER_FLAGS))
    namespace: str = "x64match"
    mxcsr_or: int = DEFAULT_MXCSR_OR
    mxcsr_clear: int = DEFAULT_MXCSR_CLEAR
    out_dir: Path | None = None
    ledger_path: Path | None = None
    manifest_dir: Path | None = None
    build_dir: Path | None = None
    include_dirs: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pe_path = Path(self.pe_path).resolve()
        self.db_path = Path(self.db_path).resolve()
        if self.image_base is None and self.pe_path.exists():
            self.image_base = read_pe_image_base(self.pe_path)
        if self.out_dir is not None:
            self.out_dir = Path(self.out_dir).resolve()
        if self.ledger_path is not None:
            self.ledger_path = Path(self.ledger_path).resolve()
        elif self.db_path is not None:
            self.ledger_path = self.db_path.parent / "verified_ledger.json"
        if self.manifest_dir is not None:
            self.manifest_dir = Path(self.manifest_dir).resolve()
        elif self.db_path is not None:
            self.manifest_dir = self.db_path.parent
        if self.build_dir is not None:
            self.build_dir = Path(self.build_dir).resolve()
        elif self.db_path is not None:
            self.build_dir = self.db_path.parent.parent / "build"
        self.include_dirs = [Path(d).resolve() for d in self.include_dirs]

    @property
    def effective_image_base(self) -> int:
        if self.image_base is None:
            self.image_base = read_pe_image_base(self.pe_path)
        return self.image_base

    @property
    def oos_rvas(self) -> set[int]:
        out = set(self.crt_helper_rvas)
        if self.security_cookie_rva is not None:
            out.add(self.security_cookie_rva)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "pe_path": str(self.pe_path),
            "db_path": str(self.db_path),
            "image_base": hex(self.image_base) if self.image_base is not None else None,
            "chkstk_rvas": [hex(r) for r in self.chkstk_rvas],
            "security_cookie_rva": hex(self.security_cookie_rva) if self.security_cookie_rva is not None else None,
            "crt_helper_rvas": [hex(r) for r in self.crt_helper_rvas],
            "tls_init_callee_rvas": [hex(r) for r in self.tls_init_callee_rvas],
            "compiler_flags": list(self.compiler_flags),
            "namespace": self.namespace,
            "mxcsr_or": hex(self.mxcsr_or),
            "mxcsr_clear": hex(self.mxcsr_clear),
            "out_dir": str(self.out_dir) if self.out_dir else None,
            "ledger_path": str(self.ledger_path) if self.ledger_path else None,
            "manifest_dir": str(self.manifest_dir) if self.manifest_dir else None,
            "build_dir": str(self.build_dir) if self.build_dir else None,
            "include_dirs": [str(d) for d in self.include_dirs],
        }


def load_target_config(config_path: Path) -> TargetConfig:
    """Load TargetConfig from JSON, resolving paths relative to the config file directory."""
    p = Path(config_path).resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    base_dir = p.parent

    def _res(val: str | None, default: Path | None = None) -> Path | None:
        if not val:
            return default
        cp = Path(val)
        return cp if cp.is_absolute() else (base_dir / cp).resolve()

    pe_path = _res(raw.get("pe_path"))
    if pe_path is None:
        raise ValueError(f"target config {p} missing required pe_path")
    db_path = _res(raw.get("db_path"), base_dir / "db" / "binary_index.sqlite")
    assert db_path is not None

    img_base_raw = raw.get("image_base")
    image_base = _parse_int(img_base_raw) if img_base_raw is not None else None
    sec_cookie_raw = raw.get("security_cookie_rva")
    sec_cookie = _parse_int(sec_cookie_raw) if sec_cookie_raw is not None else None

    cflags = raw.get("compiler_flags")
    if isinstance(cflags, str):
        compiler_flags = cflags.split()
    elif isinstance(cflags, list):
        compiler_flags = [str(x) for x in cflags]
    else:
        compiler_flags = list(DEFAULT_COMPILER_FLAGS)

    inc_dirs = [_res(str(d)) for d in raw.get("include_dirs", [])]

    return TargetConfig(
        pe_path=pe_path,
        db_path=db_path,
        image_base=image_base,
        chkstk_rvas=_parse_int_list(raw.get("chkstk_rvas")),
        security_cookie_rva=sec_cookie,
        crt_helper_rvas=_parse_int_list(raw.get("crt_helper_rvas")),
        tls_init_callee_rvas=_parse_int_list(raw.get("tls_init_callee_rvas")),
        compiler_flags=compiler_flags,
        namespace=str(raw.get("namespace") or "x64match"),
        mxcsr_or=_parse_int(raw.get("mxcsr_or", DEFAULT_MXCSR_OR)),
        mxcsr_clear=_parse_int(raw.get("mxcsr_clear", DEFAULT_MXCSR_CLEAR)),
        out_dir=_res(raw.get("out_dir")),
        ledger_path=_res(raw.get("ledger_path")),
        manifest_dir=_res(raw.get("manifest_dir")),
        build_dir=_res(raw.get("build_dir")),
        include_dirs=[d for d in inc_dirs if d is not None],
    )


_ACTIVE_CONFIG: TargetConfig | None = None


def set_active_config(cfg: TargetConfig | None) -> None:
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg


def get_active_config() -> TargetConfig | None:
    return _ACTIVE_CONFIG


def _align_up_4k(x: int, a: int = 0x1000) -> int:
    return (x + a - 1) & ~(a - 1)


def _align_up_256m(x: int) -> int:
    a = 0x10000000
    return (x + a - 1) & ~(a - 1)


@dataclass(frozen=True)
class SandboxLayout:
    image_base: int
    pe_end_va: int
    mock_base: int
    coff_base: int
    guest_stack_base: int
    guest_stack_size: int
    guest_rsp_init: int
    guest_entry_rsp: int
    heap_base: int
    heap_size: int
    cov_va: int
    tls_ptrs_base: int
    tls_block0_base: int
    mock_vtable_va: int
    node_bases: tuple[int, int, int, int]
    node_vas: tuple[int, int, int, int]
    leaf_node_base: int
    leaf_node_va: int
    deep_heap_ptr_base: int
    ow_range_ptr_base: int
    tls_rich_ptr_base: int

    def is_known_va(self, va: int) -> bool:
        if self.image_base <= va < self.pe_end_va:
            return True
        if self.mock_base <= va < self.mock_base + 0x10000:
            return True
        if self.coff_base <= va < self.coff_base + 0x1000000:
            return True
        if self.guest_stack_base <= va < self.guest_stack_base + self.guest_stack_size:
            return True
        if self.heap_base <= va < self.heap_base + self.heap_size:
            return True
        if self.tls_ptrs_base <= va < self.tls_block0_base + 0x10000:
            return True
        return False


def compute_sandbox_layout(image_base: int, size_of_image: int = 0x100000) -> SandboxLayout:
    pe_end_va = image_base + _align_up_4k(max(0x1000, size_of_image))
    overlaps = not (pe_end_va <= 0x14F000000 or image_base >= 0x181000000)
    if overlaps:
        sb_base = _align_up_256m(pe_end_va + 0x01000000)
        mock_base = sb_base
        coff_base = sb_base + 0x01000000
        guest_stack_base = sb_base + 0x10000000
        heap_base = sb_base + 0x20000000
        tls_ptrs_base = sb_base + 0x30000000
        tls_block0_base = sb_base + 0x30002000
    else:
        mock_base = 0x14F000000
        coff_base = 0x150000000
        guest_stack_base = 0x160000000
        heap_base = 0x170000000
        tls_ptrs_base = 0x180000000
        tls_block0_base = 0x180002000

    guest_stack_size = 0x100000
    guest_rsp_init = guest_stack_base + guest_stack_size - 0x2000
    guest_entry_rsp = guest_rsp_init - 8
    heap_size = 0x1000000
    node_pre = 0x200
    node_bases = (heap_base + 0x10000, heap_base + 0x14000, heap_base + 0x18000, heap_base + 0x1C000)
    node_vas = tuple(b + node_pre for b in node_bases)
    leaf_node_base = heap_base + 0x1E000
    leaf_node_va = leaf_node_base + node_pre

    return SandboxLayout(
        image_base=image_base,
        pe_end_va=pe_end_va,
        mock_base=mock_base,
        coff_base=coff_base,
        guest_stack_base=guest_stack_base,
        guest_stack_size=guest_stack_size,
        guest_rsp_init=guest_rsp_init,
        guest_entry_rsp=guest_entry_rsp,
        heap_base=heap_base,
        heap_size=heap_size,
        cov_va=heap_base + 0x08000,
        tls_ptrs_base=tls_ptrs_base,
        tls_block0_base=tls_block0_base,
        mock_vtable_va=heap_base + 0x70000,
        node_bases=node_bases,
        node_vas=node_vas,  # type: ignore[arg-type]
        leaf_node_base=leaf_node_base,
        leaf_node_va=leaf_node_va,
        deep_heap_ptr_base=heap_base + 0x120000,
        ow_range_ptr_base=heap_base + 0x800000,
        tls_rich_ptr_base=heap_base + 0x880000,
    )


def get_sandbox_layout(pe: Any = None) -> SandboxLayout:
    if pe is not None:
        meta = getattr(pe, "pe_meta", None)
        if meta is not None:
            return compute_sandbox_layout(int(meta.image_base), int(meta.size_of_image))
        ib = int(getattr(pe, "image_base", 0x140000000))
        sz = int(getattr(pe, "max_rva", 0x100000))
        return compute_sandbox_layout(ib, sz)
    cfg = get_active_config()
    if cfg is not None and cfg.pe_path.exists():
        raw = cfg.pe_path.read_bytes()
        pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
        ib = struct.unpack_from("<Q", raw, pe_off + 24 + 24)[0]
        sz = struct.unpack_from("<I", raw, pe_off + 24 + 56)[0]
        return compute_sandbox_layout(ib, sz)
    return compute_sandbox_layout(0x140000000, 0x100000)


def get_chkstk_rvas() -> frozenset[int]:
    cfg = get_active_config()
    if cfg is None:
        return frozenset()
    return frozenset(int(r) for r in cfg.chkstk_rvas)


def get_tls_init_callee_rvas() -> frozenset[int]:
    """Callees whose callers read thread-local state (seeded with an initialized TLS block)."""
    cfg = get_active_config()
    if cfg is None:
        return frozenset()
    return frozenset(int(r) for r in cfg.tls_init_callee_rvas)


def get_default_db() -> Path:
    cfg = get_active_config()
    if cfg is not None:
        return cfg.db_path
    return Path.cwd() / "db" / "binary_index.sqlite"
