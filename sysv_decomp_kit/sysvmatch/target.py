"""Target description for a SysV-AMD64 ELF (e.g. a decrypted console executable) and its address-space layout.

Every target-specific number the pipeline needs lives here, loaded from a JSON file (``target.json``) instead
of being baked into the lifter / seeder / verifier. Point ``SYSVMATCH_TARGET`` at the file (worker processes
inherit the environment) or call :func:`set_target` before using any module.

Layout fields (all RVAs relative to the ELF's lowest PT_LOAD vaddr, which is mapped at ``image_base``):

``code_start`` / ``code_end``
    Executable code range (default: the executable PT_LOAD). Relocation addends / RIP-relative targets below it are code pointers.
``rodata``
    ``[lo, hi)`` read-only data after the code (string tables, jump tables, vtables).
``rw_segment``
    ``[lo, file_end, mem_end)`` of the writable PT_LOAD (``mem_end - file_end`` is ``.bss``).
``writable_seed_ranges``
    Ranges that are safe to seed with synthetic globals during differential tests (``.data``/``.bss``;
    never ``.got``/``.got.plt``).
``relro_seed_range``
    Range whose non-relocated 8-byte slots may also be seeded (``.data.rel.ro``-like).
``min_code_ptr``
    Lowest RVA treated as a code pointer (skips the ELF header / PLT0 area).

Corpus-build fields: ``native_hook_rvas`` (functions the host overrides through ``g_svm_hook_dispatch[i]``),
``runtime_hook_vas`` (extra functions the host patches at runtime; never bypassed by direct jumps),
``shard_priority`` (stage-dir prefixes, highest first; see build_corpus.collect_shards), ``ctors_csv``,
``subsystems`` (``[[lo, hi, name], ...]`` RVA ranges used to tag/filter functions in the index),
``discover_call_targets`` (index direct call/jump targets that no other source lists; default on for standard
ELFs, off for PS4 images, whose code segments hold inline jump tables).

Standalone fields (``standalone`` object, consumed by extract_guest_data): ``ctors_end_va``,
``ctors_sentinel_va``, ``dtors_list_va``, ``fini_flag_va``, ``main_rva``, ``tls_got_slots`` (initial-exec TLS GOT
slots holding pre-resolved negative tp offsets) and ``r64_symbols`` (R_X86_64_64 symbol names/NIDs in the
order of the host's import table).

Symbol fields: ``stack_chk_fail_va`` (calls to it are elided with the canary check),
``cxa_guard_acquire_va`` (enables static-init guard seeding), ``returns_twice_vas`` (``setjmp`` family:
callers get ``__attribute__((returns_twice))``), ``noreturn_vas``.

Missing layout fields are derived from the ELF program headers where possible (code = executable PT_LOAD,
rw = writable PT_LOAD). Targets whose code and rodata share one PT_LOAD (typical for console executables) must set
``code_end`` and ``rodata`` explicitly, e.g. from section headers recovered offline.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
RUNTIME_INCLUDE_DIR = PACKAGE_ROOT / "runtime" / "include"

PT_LOAD = 1
PF_X, PF_W = 1, 2

DEFAULT_IMAGE_BASE = 0x0000000100000000


def _int(v: Any) -> int:
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        return int(v.strip(), 0)
    raise ValueError(f"expected int or hex string, got {v!r}")


def _range(v: Any) -> tuple[int, int]:
    lo, hi = v
    return _int(lo), _int(hi)


@dataclass(frozen=True)
class LoadSegment:
    vaddr: int
    offset: int
    filesz: int
    memsz: int
    flags: int


def read_load_segments(elf: bytes) -> list[LoadSegment]:
    if elf[:4] != b"\x7fELF" or elf[4] != 2:
        raise ValueError("not an ELF64 image")
    e_phoff = struct.unpack_from("<Q", elf, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 54)
    segs: list[LoadSegment] = []
    for i in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = struct.unpack_from(
            "<IIQQQQQQ", elf, e_phoff + i * e_phentsize
        )
        if p_type == PT_LOAD:
            segs.append(LoadSegment(p_vaddr, p_offset, p_filesz, p_memsz, p_flags))
    segs.sort(key=lambda s: s.vaddr)
    return segs


@dataclass
class Layout:
    code_end: int
    rodata: tuple[int, int]
    rw_segment: tuple[int, int, int]
    writable_seed_ranges: list[tuple[int, int]] = field(default_factory=list)
    relro_seed_range: tuple[int, int] | None = None
    min_code_ptr: int = 0x400
    code_start: int = 0

    def is_code_ptr(self, rva: int) -> bool:
        return max(self.min_code_ptr, self.code_start) <= rva < self.code_end

    def in_rodata(self, rva: int) -> bool:
        return self.rodata[0] <= rva < self.rodata[1]

    def in_rw_file(self, rva: int) -> bool:
        return self.rw_segment[0] <= rva < self.rw_segment[1]

    def is_writable_seed(self, rva: int) -> bool:
        return any(lo <= rva < hi for lo, hi in self.writable_seed_ranges)

    def in_relro_seed(self, rva: int) -> bool:
        r = self.relro_seed_range
        return r is not None and r[0] <= rva < r[1]


@dataclass
class StandaloneInfo:
    ctors_end_va: int | None = None
    ctors_sentinel_va: int | None = None
    dtors_list_va: int = 0
    fini_flag_va: int = 0
    main_rva: int = 0
    tls_got_slots: list[int] = field(default_factory=list)
    r64_symbols: list[str] = field(default_factory=list)


@dataclass
class Target:
    elf_path: Path
    db_path: Path
    image_base: int = DEFAULT_IMAGE_BASE
    layout: Layout | None = None
    stack_chk_fail_va: int | None = None
    cxa_guard_acquire_va: int | None = None
    returns_twice_vas: list[int] = field(default_factory=list)
    noreturn_vas: list[int] = field(default_factory=list)
    plt_csv: Path | None = None
    nids_path: Path | None = None
    sandbox_rpc: Path | None = None
    recovered_symbols: Path | None = None
    abi_signatures: Path | None = None
    work_dir: Path = Path("work")
    native_hook_rvas: list[int] = field(default_factory=list)
    runtime_hook_vas: list[int] = field(default_factory=list)
    shard_priority: list[str] = field(default_factory=list)
    ctors_csv: Path | None = None
    subsystems: list[tuple[int, int, str]] = field(default_factory=list)
    discover_call_targets: bool | None = None  # None: on for standard ELFs, off for PS4 images
    standalone: StandaloneInfo = field(default_factory=StandaloneInfo)
    source: Path | None = None
    _elf: bytes | None = field(default=None, repr=False)
    _segs: list[LoadSegment] | None = field(default=None, repr=False)

    # ---- ELF access -------------------------------------------------------------------------------------
    @property
    def elf_bytes(self) -> bytes:
        if self._elf is None:
            self._elf = self.elf_path.read_bytes()
        return self._elf

    @property
    def segments(self) -> list[LoadSegment]:
        if self._segs is None:
            self._segs = read_load_segments(self.elf_bytes)
        return self._segs

    @property
    def base_vaddr(self) -> int:
        return self.segments[0].vaddr if self.segments else 0

    def va_to_off(self, rva: int) -> int | None:
        """RVA -> file offset (None for .bss / unmapped)."""
        va = rva + self.base_vaddr
        for s in self.segments:
            if s.vaddr <= va < s.vaddr + s.filesz:
                return s.offset + (va - s.vaddr)
        return None

    @property
    def exec_segment_end(self) -> int:
        """RVA end of the executable PT_LOAD (code + any rodata sharing it)."""
        exe = [s for s in self.segments if s.flags & PF_X] or self.segments[:1]
        return exe[-1].vaddr + exe[-1].memsz - self.base_vaddr if exe else 0

    def read(self, rva: int, size: int) -> bytes | None:
        off = self.va_to_off(rva)
        if off is None or off + size > len(self.elf_bytes):
            return None
        return self.elf_bytes[off : off + size]


def _derive_layout(segs: list[LoadSegment], base: int, raw: dict[str, Any]) -> Layout:
    exe = [s for s in segs if s.flags & PF_X]
    rw = [s for s in segs if s.flags & PF_W]
    code_end = _int(raw["code_end"]) if "code_end" in raw else (
        (exe[-1].vaddr + exe[-1].memsz - base) if exe else 0)
    if "rodata" in raw:
        rodata = _range(raw["rodata"])
    else:
        ro = [s for s in segs if not (s.flags & (PF_X | PF_W))]
        rodata = (ro[0].vaddr - base, ro[-1].vaddr + ro[-1].memsz - base) if ro else (code_end, code_end)
    if "rw_segment" in raw:
        lo, fe, me = (_int(x) for x in raw["rw_segment"])
        rw_seg = (lo, fe, me)
    elif rw:
        s = rw[0]
        rw_seg = (s.vaddr - base, s.vaddr + s.filesz - base, s.vaddr + s.memsz - base)
    else:
        rw_seg = (0, 0, 0)
    seeds = [_range(r) for r in raw.get("writable_seed_ranges", [])] or (
        [(rw_seg[0], rw_seg[2])] if rw_seg[2] > rw_seg[0] else [])
    relro = _range(raw["relro_seed_range"]) if raw.get("relro_seed_range") else None
    code_start = _int(raw["code_start"]) if "code_start" in raw else ((exe[0].vaddr - base) if exe else 0)
    return Layout(code_end, rodata, rw_seg, seeds, relro, _int(raw.get("min_code_ptr", 0x400)), code_start)


def load_target(path: str | os.PathLike[str]) -> Target:
    p = Path(path).resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    root = p.parent

    def opt_path(key: str) -> Path | None:
        v = raw.get(key)
        return (root / v).resolve() if v else None

    t = Target(
        elf_path=(root / raw["elf_path"]).resolve(),
        db_path=(root / raw["db_path"]).resolve(),
        image_base=_int(raw.get("image_base", DEFAULT_IMAGE_BASE)),
        stack_chk_fail_va=_int(raw["stack_chk_fail_va"]) if raw.get("stack_chk_fail_va") else None,
        cxa_guard_acquire_va=_int(raw["cxa_guard_acquire_va"]) if raw.get("cxa_guard_acquire_va") else None,
        returns_twice_vas=[_int(v) for v in raw.get("returns_twice_vas", [])],
        noreturn_vas=[_int(v) for v in raw.get("noreturn_vas", [])],
        plt_csv=opt_path("plt_csv"),
        nids_path=opt_path("nids_path"),
        sandbox_rpc=opt_path("sandbox_rpc"),
        recovered_symbols=opt_path("recovered_symbols"),
        abi_signatures=opt_path("abi_signatures"),
        work_dir=(root / raw.get("work_dir", "work")).resolve(),
        native_hook_rvas=[_int(v) for v in raw.get("native_hook_rvas", [])],
        runtime_hook_vas=[_int(v) for v in raw.get("runtime_hook_vas", [])],
        shard_priority=[str(s) for s in raw.get("shard_priority", [])],
        ctors_csv=opt_path("ctors_csv"),
        subsystems=[(_int(lo), _int(hi), str(nm)) for lo, hi, nm in raw.get("subsystems", [])],
        discover_call_targets=raw.get("discover_call_targets"),
        source=p,
    )
    sa = raw.get("standalone", {})
    t.standalone = StandaloneInfo(
        ctors_end_va=_int(sa["ctors_end_va"]) if sa.get("ctors_end_va") else None,
        ctors_sentinel_va=_int(sa["ctors_sentinel_va"]) if sa.get("ctors_sentinel_va") else None,
        dtors_list_va=_int(sa.get("dtors_list_va", 0)),
        fini_flag_va=_int(sa.get("fini_flag_va", 0)),
        main_rva=_int(sa.get("main_rva", 0)),
        tls_got_slots=[_int(v) for v in sa.get("tls_got_slots", [])],
        r64_symbols=[str(s) for s in sa.get("r64_symbols", [])],
    )
    t.layout = _derive_layout(t.segments, t.base_vaddr, raw.get("layout", {}))
    return t


_ACTIVE: Target | None = None


def set_target(t: Target) -> None:
    """Activate a target in this process and (if it came from a file) in every worker it spawns."""
    global _ACTIVE
    _ACTIVE = t
    if t.source is not None:
        os.environ["SYSVMATCH_TARGET"] = str(t.source)


def get_target() -> Target:
    """Active target: set_target(), else $SYSVMATCH_TARGET (inherited by worker processes)."""
    global _ACTIVE
    if _ACTIVE is None:
        env = os.environ.get("SYSVMATCH_TARGET")
        if not env:
            raise RuntimeError("no target configured: call sysvmatch.target.set_target() or set SYSVMATCH_TARGET")
        _ACTIVE = load_target(env)
    return _ACTIVE


def layout() -> Layout:
    t = get_target()
    assert t.layout is not None
    return t.layout


def try_get_target() -> Target | None:
    """Like get_target() but None when nothing is configured (pure lifting needs no target)."""
    try:
        return get_target()
    except RuntimeError:
        return None


# ---- Convenience accessors used by the pipeline modules ------------------------------------------------------
def elf_path() -> Path:
    return get_target().elf_path


def db_path() -> Path:
    return get_target().db_path


def work_dir() -> Path:
    """Root for generated shards, reports and build trees (target.json `work_dir`, default ./work)."""
    return get_target().work_dir


def reports_dir() -> Path:
    return get_target().work_dir / "reports"
