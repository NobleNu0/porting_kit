"""Completeness sweep: lift + -Werror compile every function that has no C++20 body yet.

Unlike batch_runner (which emits only differentially verified functions and commits them to the
ledger), this tool emits *lifted_unverified* functions so the corpus is complete enough to run with
none of the original code mapped. Nothing is written to the index DB or the verification ledger:
these functions stay status='unverified' and remain targets for later verification sweeps.

Outputs:
  <out-dir>/shard_NNNN_GG.cpp                          lifted C++20 (compiled with -Werror before emit)
  <work_dir>/reports/complete_lift_manifest.json       per-VA outcome (shard, lift tier, failure reason)

Usage (Linux/WSL, target from $SYSVMATCH_TARGET):
  python -m sysvmatch.lift_complete --va-file <file> --out-dir <work_dir>/shards/complete_unverified
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from sysvmatch import target as _T
from sysvmatch.coverage import coverage_first, load_live_coverage
from sysvmatch.elf_obj import combine_cpp_units, compile_sysv_obj, ensure_runtime_pch, merge_cpp_group
from sysvmatch.lifter import lift_function
from sysvmatch.verify import _elf_va_to_off


_W_ELF: bytes | None = None


def _init_worker() -> None:
    global _W_ELF
    _W_ELF = _T.elf_path().read_bytes()


def _lift_compile_batch(batch: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Lift each function and prove the batch compiles under the corpus -Werror flags."""
    assert _W_ELF is not None
    elf = _W_ELF
    out: list[dict[str, Any]] = []
    lifted: list[tuple[int, int, str, Any]] = []
    for va, sz in batch:
        fo = _elf_va_to_off(va)
        if fo is None or sz <= 0 or fo + sz > len(elf):
            out.append({"va": va, "size": sz, "ok": False, "reason": "bad_offset_or_zero_size"})
            continue
        sym = f"svm_va_{va:08x}"
        try:
            lr = lift_function(va, elf[fo : fo + sz], symbol=sym, elf_bytes=elf, va_to_off_fn=_elf_va_to_off)
        except Exception as exc:  # lifter bugs are reported, never fatal to the sweep
            out.append({"va": va, "size": sz, "ok": False, "reason": f"lift_exc:{type(exc).__name__}:{str(exc)[:100]}"})
            continue
        if not lr.ok:
            out.append({"va": va, "size": sz, "ok": False, "reason": f"lift_fail:{lr.failure_reason}",
                        "unsupported": list(lr.unsupported_mnemonics)[:8]})
            continue
        lifted.append((va, sz, sym, lr))

    units = [(sym, lr.cpp_code) for _, _, sym, lr in lifted]
    status: dict[str, tuple[bool, str]] = {}
    for group in combine_cpp_units(units, max_units=64, max_chars=260_000):
        ok, _, err = compile_sysv_obj(merge_cpp_group(group))
        if ok:
            for sym, _ in group:
                status[sym] = (True, "")
        else:
            for sym, cpp in group:
                ok1, _, err1 = compile_sysv_obj(cpp)
                status[sym] = (ok1, err1)
    for va, sz, sym, lr in lifted:
        ok, err = status[sym]
        rec: dict[str, Any] = {"va": va, "size": sz, "ok": ok, "lift_tier": lr.tier_tag, "ret_kind": lr.ret_kind}
        if ok:
            rec["cpp_code"] = lr.cpp_code
        else:
            first = next((ln for ln in err.splitlines() if "error:" in ln), err.splitlines()[0] if err else "")
            rec["reason"] = "compile_err:" + first.split("error:", 1)[-1].strip()[:140]
        out.append(rec)
    return out


def _emit_shards(items: list[dict[str, Any]], out_dir: Path, start_idx: int, per_shard: int) -> dict[int, str]:
    """Write -Werror-clean shards; returns va -> repo-relative shard path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    where: dict[int, str] = {}
    items = sorted(items, key=lambda r: r["va"])
    for s_off in range(0, len(items), per_shard):
        chunk = items[s_off : s_off + per_shard]
        shard_idx = start_idx + s_off // per_shard
        by_sym = {f"svm_va_{it['va']:08x}": it for it in chunk}
        groups = combine_cpp_units([(s, it["cpp_code"]) for s, it in by_sym.items()], max_units=500, max_chars=2_500_000)
        for g_idx, group in enumerate(groups):
            path = out_dir / f"shard_{shard_idx:04d}_{g_idx:02d}.cpp"
            merged = merge_cpp_group(group)
            ok, _, err = compile_sysv_obj(merged)
            if not ok:
                raise RuntimeError(f"emitted shard {path} failed -Werror build:\n{err[:800]}")
            path.write_text(merged, encoding="utf-8")
            rel = path.relative_to(_T.work_dir()).as_posix()
            for sym, _ in group:
                where[by_sym[sym]["va"]] = rel
    return where


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--va-file", required=True, help="hex VAs (one per line) to lift")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--per-shard", type=int, default=400)
    ap.add_argument("--probe", action="store_true", help="lift+compile and report only; emit nothing")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--coverage", default=None,
                    help="live_coverage.json (sysvmatch.coverage merge): with --limit, lift executed functions first")
    args = ap.parse_args()

    vas = [int(s.split("#")[0].strip(), 16) for s in Path(args.va_file).read_text().splitlines() if s.split("#")[0].strip()]
    conn = sqlite3.connect(f"file:{_T.db_path()}?mode=ro", uri=True)
    size_of = dict(conn.execute("SELECT va, size FROM functions"))
    conn.close()
    targets = sorted(((va, size_of[va]) for va in vas if va in size_of), key=lambda t: (t[1], t[0]))
    targets = coverage_first(targets, lambda t: t[0], load_live_coverage(args.coverage))
    if args.limit:
        targets = targets[: args.limit]
    ensure_runtime_pch()
    print(f"[complete] {len(targets):,} targets ({sum(s for _, s in targets):,} B), workers={args.workers}", flush=True)

    # Interleave big and small so the pool tail is not one giant batch.
    batches = [targets[i : i + args.batch_size] for i in range(0, len(targets), args.batch_size)]
    batches.sort(key=lambda b: -max(s for _, s in b))
    results: list[dict[str, Any]] = []
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_lift_compile_batch, b) for b in batches]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                results.extend(f.result())
            except Exception as exc:
                print(f"  [complete] batch exception: {type(exc).__name__}: {exc}", flush=True)
            if n % 25 == 0 or n == len(futs):
                ok = sum(1 for r in results if r["ok"])
                print(f"  [complete] {len(results):,}/{len(targets):,} done, {ok:,} ok, {time.monotonic() - t0:.0f}s", flush=True)

    ok_items = [r for r in results if r["ok"]]
    fails = Counter(r["reason"].split(":", 2)[0] + ":" + r["reason"].split(":", 2)[1] if r["reason"].count(":") else r["reason"]
                    for r in results if not r["ok"])
    print(f"[complete] lifted+compiled {len(ok_items):,}/{len(results):,} "
          f"({sum(r['size'] for r in ok_items):,}/{sum(r['size'] for r in results):,} B)", flush=True)
    print(f"[complete] failures: {fails.most_common(25)}", flush=True)

    where: dict[int, str] = {}
    if not args.probe and ok_items:
        out_dir = Path(args.out_dir)
        out_dir = out_dir if out_dir.is_absolute() else _T.work_dir() / out_dir
        existing = [int(p.stem.split("_")[1]) for p in out_dir.glob("shard_*_*.cpp")] if out_dir.exists() else []
        where = _emit_shards(ok_items, out_dir, (max(existing) + 1) if existing else 0, args.per_shard)

    manifest = {
        "tool": "sysvmatch.lift_complete",
        "tier": "lifted_unverified",
        "probe": bool(args.probe),
        "targets": len(results),
        "lifted_ok": len(ok_items),
        "lifted_ok_bytes": sum(r["size"] for r in ok_items),
        "failures": dict(fails),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "functions": {
            f"0x{r['va']:08x}": {k: v for k, v in r.items() if k not in ("va", "cpp_code")} | (
                {"src_file": where[r["va"]]} if r["va"] in where else {})
            for r in sorted(results, key=lambda r: r["va"])
        },
    }
    out_manifest = _T.reports_dir() / ("complete_lift_manifest" + ("_probe" if args.probe else "") + ".json")
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[complete] manifest -> {out_manifest.relative_to(_T.work_dir())}", flush=True)


if __name__ == "__main__":
    main()
