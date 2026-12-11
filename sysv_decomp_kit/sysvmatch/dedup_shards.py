#!/usr/bin/env python3
"""Deduplicate shadowed svm_va_* function definitions across the shard tree in priority order."""
from __future__ import annotations

import re

from sysvmatch.build_corpus import PIC_ALIAS_RE, collect_shards

_FUNC_HDR_PREFIX_RE = re.compile(r'^extern\s+"C"\s+(?:SVM_SYSV_ABI\s+)?[A-Za-z0-9_:]+\s+(svm_va_([0-9a-fA-F]{8}))\s*\(')


def _is_real_definition(lines: list[str], start: int) -> bool:
    """Return True if lines[start..] starts a function definition (`{`), NOT a forward decl (`;`)."""
    for k in range(start, min(len(lines), start + 14)):
        s = lines[k].strip()
        if "{" in s:
            return True
        if s.endswith(";"):
            return False
    return False


def main() -> None:
    shards, pic_dups = collect_shards()
    seen_vas: set[int] = set()
    kept = 0
    removed = 0
    modified_files = 0
    deleted_files = 0

    for sp in shards:
        txt = sp.read_text("utf-8", errors="replace")
        lines = txt.splitlines()
        out_lines: list[str] = []
        n = len(lines)
        i = 0
        file_removed = 0
        file_kept = 0
        while i < n:
            m = _FUNC_HDR_PREFIX_RE.match(lines[i])
            if m and _is_real_definition(lines, i):
                va = int(m.group(2), 16)
                depth = 0
                found_open = False
                j = i
                while j < n:
                    ln_j = lines[j]
                    depth += ln_j.count("{") - ln_j.count("}")
                    if "{" in ln_j:
                        found_open = True
                    if found_open and depth <= 0:
                        break
                    j += 1
                if not found_open or depth > 0 or j >= n:
                    raise RuntimeError(f"Unclosed function definition svm_va_{va:08x} at {sp}:{i+1}")
                if va in seen_vas:
                    removed += 1
                    file_removed += 1
                    i = j + 1
                    while i < n and not lines[i].strip():
                        i += 1
                    continue
                seen_vas.add(va)
                kept += 1
                file_kept += 1
                out_lines.extend(lines[i : j + 1])
                i = j + 1
                continue
            out_lines.append(lines[i])
            i += 1

        if file_removed > 0:
            if file_kept == 0:
                sp.unlink()
                deleted_files += 1
            else:
                cleaned: list[str] = []
                blank_run = 0
                for ln in out_lines:
                    if not ln.strip():
                        blank_run += 1
                        if blank_run <= 1:
                            cleaned.append("")
                    else:
                        blank_run = 0
                        cleaned.append(ln)
                sp.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
                modified_files += 1

    # Verify zero duplicates across remaining shards and PIC aliases
    remaining_shards, _ = collect_shards()
    verify_seen: set[int] = set()
    dup_verify = 0
    for sp in remaining_shards:
        rlines = sp.read_text("utf-8", errors="replace").splitlines()
        for idx, ln in enumerate(rlines):
            m = _FUNC_HDR_PREFIX_RE.match(ln)
            if m and _is_real_definition(rlines, idx):
                va = int(m.group(2), 16)
                if va in verify_seen:
                    dup_verify += 1
                verify_seen.add(va)

    pic_pruned = 0
    for pp in pic_dups:
        plines = pp.read_text("utf-8", errors="replace").splitlines()
        new_plines: list[str] = []
        changed_p = False
        for pln in plines:
            pm = PIC_ALIAS_RE.search(pln)
            if pm and int(pm.group(1), 16) in verify_seen:
                pic_pruned += 1
                changed_p = True
                continue
            new_plines.append(pln)
        if changed_p:
            pp.write_text("\n".join(new_plines) + "\n", encoding="utf-8")

    pic_overlap = 0
    for pp in pic_dups:
        for hva, _ in PIC_ALIAS_RE.findall(pp.read_text("utf-8", errors="replace")):
            if int(hva, 16) in verify_seen:
                pic_overlap += 1

    print(
        f"[dedup] Kept {kept:,} unique svm_va_* defs, removed {removed:,} duplicates across "
        f"{modified_files} modified / {deleted_files} deleted shard files, pruned {pic_pruned:,} shadowed PIC aliases "
        f"(remaining_shards={len(remaining_shards)}, verify_dups={dup_verify}, pic_overlap={pic_overlap})",
        flush=True,
    )
    if dup_verify != 0 or pic_overlap != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
