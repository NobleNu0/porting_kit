"""C++ exception tables: each function's call sites, landing pads and catch clauses (roadmap 3.4).

Reads the LSDA (`.gcc_except_table`) that each `.eh_frame` FDE points to and resolves it at lift time:

- a call site is a code range, its landing pad (0: none, the exception passes through) and its action chain;
- an action is a catch clause (`filter > 0`, with the type it catches), a cleanup (`filter == 0`) or an exception
  specification (`filter < 0`, not matched by the runtime);
- a caught type is either a typeinfo object in the guest image (`kind 1`, its RVA) or a slot the loader fills
  with the typeinfo's address (`kind 2`, the slot's RVA: a GOT entry or a relocated table entry), or catch-all
  (`kind 0`).

The lifter wraps each covered call so that a guest exception (``svm::GuestException``, thrown by the runtime's
``__cxa_throw``) enters the landing pad with the selector the guest code expects (``svm_eh.hpp``).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache

from sysvmatch import target as _T
from sysvmatch.indexer import PT_GNU_EH_FRAME, _phdrs, _read_enc, _sleb, _uleb

DW_EH_PE_omit = 0xFF
DW_EH_PE_indirect = 0x80


@dataclass(frozen=True)
class Action:
    filter: int  # > 0 catch clause, 0 cleanup, < 0 exception specification
    kind: int  # 0 catch-all, 1 typeinfo at RVA `ref`, 2 pointer to typeinfo stored at RVA `ref`, 3 specification
    ref: int = 0


@dataclass(frozen=True)
class CallSite:
    start: int  # RVA
    end: int
    landing_pad: int  # RVA, or 0 when the exception passes through
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class FunctionEh:
    va: int
    call_sites: tuple[CallSite, ...]

    @property
    def landing_pads(self) -> list[int]:
        return sorted({c.landing_pad for c in self.call_sites if c.landing_pad})

    def site_for_call(self, addr: int, size: int) -> CallSite | None:
        """The call site covering a call instruction (the unwinder looks up its return address minus one)."""
        pc = addr + size - 1
        return next((c for c in self.call_sites if c.start <= pc < c.end), None)


def _enc_size(enc: int) -> int:
    return {0x00: 8, 0x02: 2, 0x03: 4, 0x04: 8, 0x0A: 2, 0x0B: 4, 0x0C: 8}.get(enc & 0x0F, 0)


def _cie(elf: bytes, cie_fo: int) -> tuple[str, int, int]:
    """(augmentation, FDE pointer encoding, LSDA encoding) of the CIE at a file offset."""
    q = cie_fo + 8 + 1
    aug_end = elf.index(b"\x00", q)
    aug = elf[q:aug_end].decode("ascii", "replace")
    q = aug_end + 1
    _, q = _uleb(elf, q)
    _, q = _sleb(elf, q)
    _, q = _uleb(elf, q)
    fde_enc, lsda_enc = 0x00, DW_EH_PE_omit
    if aug.startswith("z"):
        _, q = _uleb(elf, q)
        for ch in aug[1:]:
            if ch == "R":
                fde_enc = elf[q]
                q += 1
            elif ch == "P":
                penc = elf[q]
                q += 1
                _, q = _read_enc(elf, q, penc & 0x0F, 0, 0)
            elif ch == "L":
                lsda_enc = elf[q]
                q += 1
    return aug, fde_enc, lsda_enc


def _lsdas(t: _T.Target) -> dict[int, int]:
    """Function RVA -> LSDA RVA, for every FDE that has one."""
    elf, base = t.elf_bytes, t.base_vaddr
    hdr = next((p for p in _phdrs(elf) if p[0] == PT_GNU_EH_FRAME), None)
    if hdr is None:
        return {}
    _ty, _fl, h_off, h_va, _fsz, _msz = hdr
    version, eh_ptr_enc, fde_count_enc, table_enc = elf[h_off : h_off + 4]
    if version != 1:
        return {}
    p = h_off + 4
    _, p = _read_enc(elf, p, eh_ptr_enc, h_va + (p - h_off), h_va)
    fde_count, p = _read_enc(elf, p, fde_count_enc, h_va + (p - h_off), h_va)
    out: dict[int, int] = {}
    cies: dict[int, tuple[str, int, int]] = {}
    for _ in range(fde_count):
        _loc, p = _read_enc(elf, p, table_enc, h_va + (p - h_off), h_va)
        fde_va, p = _read_enc(elf, p, table_enc, h_va + (p - h_off), h_va)
        fo = t.va_to_off(fde_va - base)
        if fo is None:
            continue
        length = struct.unpack_from("<I", elf, fo)[0]
        if length in (0, 0xFFFFFFFF):
            continue
        cie_fo = fo + 4 - struct.unpack_from("<I", elf, fo + 4)[0]
        if cie_fo not in cies:
            cies[cie_fo] = _cie(elf, cie_fo)
        aug, fde_enc, lsda_enc = cies[cie_fo]
        if "L" not in aug or lsda_enc == DW_EH_PE_omit:
            continue
        q = fo + 8
        pc_begin, q = _read_enc(elf, q, fde_enc, fde_va + (q - fo), h_va)
        _, q = _read_enc(elf, q, fde_enc & 0x0F, 0, 0)
        _, q = _uleb(elf, q)  # augmentation data length
        lsda, q = _read_enc(elf, q, lsda_enc & 0x7F, fde_va + (q - fo), h_va)
        if lsda_enc & DW_EH_PE_indirect and lsda:
            lsda = struct.unpack_from("<Q", elf, t.va_to_off(lsda - base) or 0)[0]
        if pc_begin and lsda:
            out[pc_begin - base] = lsda - base
    return out


def parse_lsda(t: _T.Target, func_va: int, lsda_va: int, image=None) -> FunctionEh:
    elf, base = t.elf_bytes, t.base_vaddr
    p = t.va_to_off(lsda_va)
    if p is None:
        return FunctionEh(func_va, ())

    def va_of(fp: int) -> int:  # absolute address of a file position inside the LSDA
        return base + lsda_va + (fp - t.va_to_off(lsda_va))

    lp_enc = elf[p]
    p += 1
    lpstart = func_va
    if lp_enc != DW_EH_PE_omit:
        v, p = _read_enc(elf, p, lp_enc, va_of(p), 0)
        lpstart = v - base
    tt_enc = elf[p]
    p += 1
    tt_base = None
    if tt_enc != DW_EH_PE_omit:
        off, p = _uleb(elf, p)
        tt_base = p + off
    cs_enc = elf[p]
    p += 1
    cs_len, p = _uleb(elf, p)
    cs_end = p + cs_len
    actions_fo = cs_end

    def type_entry(filt: int) -> Action:
        size = _enc_size(tt_enc)
        if tt_base is None or not size:
            return Action(filt, 0)
        ep = tt_base - filt * size
        raw, _ = _read_enc(elf, ep, tt_enc & 0x0F, 0, 0)
        if raw == 0:
            return Action(filt, 0)
        v, _ = _read_enc(elf, ep, tt_enc & 0x7F, va_of(ep), 0)
        if tt_enc & DW_EH_PE_indirect:
            return Action(filt, 2, v - base)
        entry_rva = va_of(ep) - base
        if image is not None and (entry_rva in image.rel or entry_rva in image.sym):
            return Action(filt, 2, entry_rva)
        return Action(filt, 1, v - base)

    sites: list[CallSite] = []
    while p < cs_end:
        start, p = _read_enc(elf, p, cs_enc & 0x0F, 0, 0)
        length, p = _read_enc(elf, p, cs_enc & 0x0F, 0, 0)
        lp, p = _read_enc(elf, p, cs_enc & 0x0F, 0, 0)
        action, p = _uleb(elf, p)
        acts: list[Action] = []
        if lp and action:
            q = actions_fo + action - 1
            for _ in range(64):
                filt, q2 = _sleb(elf, q)
                disp, _q3 = _sleb(elf, q2)
                acts.append(type_entry(filt) if filt > 0 else Action(filt, 3) if filt < 0 else Action(0, 0))
                if disp == 0:
                    break
                q = q2 + disp
        elif lp:
            acts.append(Action(0, 0))  # a cleanup
        sites.append(CallSite(lpstart + start, lpstart + start + length, lpstart + lp if lp else 0, tuple(acts)))
    return FunctionEh(func_va, tuple(sites))


@lru_cache(maxsize=4)
def _table(elf_path: str, mtime: int, sig: int) -> dict[int, FunctionEh]:
    t = _T.get_target()
    try:
        from sysvmatch.recover_symbols import Image

        image = Image(t)
    except Exception:
        image = None
    return {va: parse_lsda(t, va, lsda, image) for va, lsda in _lsdas(t).items()}


def function_eh(va: int) -> FunctionEh | None:
    """The exception table of the function at `va` in the current target, or None (no landing pads)."""
    t = _T.try_get_target()
    if t is None:
        return None
    try:
        st = t.elf_path.stat()
    except OSError:
        return None
    fe = _table(str(t.elf_path), st.st_mtime_ns, st.st_size).get(va)
    return fe if fe is not None and fe.landing_pads else None
