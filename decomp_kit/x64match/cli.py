"""Unified CLI entrypoint for x64match."""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from x64match.ci_runner import SuiteSpec, run_ci_suites
from x64match.config import TargetConfig, load_target_config, set_active_config
from x64match.indexer import build_index
from x64match.ledger import StagedLedger, commit_staged_files
from x64match.lifter import cmd_build, cmd_mutate, cmd_verify
from x64match.progress import show_progress


def _resolve_config(args: argparse.Namespace) -> TargetConfig:
    if getattr(args, "config", None):
        cfg = load_target_config(Path(args.config))
        if getattr(args, "pe", None):
            cfg.pe_path = Path(args.pe).resolve()
        if getattr(args, "db", None):
            cfg.db_path = Path(args.db).resolve()
        set_active_config(cfg)
        return cfg
    pe = getattr(args, "pe", None)
    db = getattr(args, "db", None)
    if pe is None or db is None:
        raise SystemExit("ERROR: Provide --config <target.json> or both --pe and --db")
    cfg = TargetConfig(pe_path=Path(pe), db_path=Path(db))
    set_active_config(cfg)
    return cfg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="x64match", description="Binary-agnostic Win64 x86-64 lifting & verification toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. index
    pi = sub.add_parser("index", help="Index a Win64 PE executable into SQLite")
    pi.add_argument("--config", type=Path, help="Path to target.json")
    pi.add_argument("--pe", type=Path, help="Path to target Win64 PE")
    pi.add_argument("--db", type=Path, help="Path to output SQLite DB")

    # 2. lift
    pl = sub.add_parser("lift", help="Lift and synthesize Win64-MSVC C++20 chunks from indexed functions")
    pl.add_argument("--config", type=Path, help="Path to target.json")
    pl.add_argument("--pe", type=Path)
    pl.add_argument("--db", type=Path)
    pl.add_argument("--engine", choices=("diff_win64", "smt_bin_equiv", "diff_v22", "diff_v34", "smt_v13"), default="diff_win64")
    pl.add_argument("--min-size", type=int, default=1)
    pl.add_argument("--max-size", type=int, default=16384)
    pl.add_argument("--rva-min", type=lambda s: int(s, 0), default=0)
    pl.add_argument("--rva-max", type=lambda s: int(s, 0), default=0x7FFFFFFF)
    pl.add_argument("--limit", type=int, default=0)
    pl.add_argument("--exclude-rvas", type=str, default="")
    pl.add_argument("--batch-size", type=int, default=8)
    pl.add_argument("--chunk-max-fns", type=int, default=24)
    pl.add_argument("--chunk-max-bytes", type=int, default=40000)
    pl.add_argument("--auto-shard", action="store_true")
    pl.add_argument("--shard-max-fns", type=int, default=2500)
    pl.add_argument("--shard-max-bytes", type=int, default=1048576)
    pl.add_argument("--mode", choices=("auto", "direct", "icall"), default="auto")
    pl.add_argument("--jtbl-mode", choices=("none", "only", "all"), default="all")
    pl.add_argument("--workers", type=int, default=2)
    pl.add_argument("--max-probes", type=int, default=24)
    pl.add_argument("--max-solves", type=int, default=160)
    pl.add_argument("--wall-cap", type=float, default=12.0)
    pl.add_argument("--mutant-seed", action="store_true")
    pl.add_argument("--out-dir", type=Path, required=True)
    pl.add_argument("--manifest", type=Path, required=True)
    pl.add_argument("--cache-dir", type=Path, default=None)
    pl.add_argument("--exclude-manifests", type=Path, nargs="*", default=[])
    pl.add_argument("--include-rvas-file", type=Path, default=None)

    # 3. verify
    pv = sub.add_parser("verify", help="Verify a lifted manifest via Win64 sandbox or Z3 SMT")
    pv.add_argument("--config", type=Path, help="Path to target.json")
    pv.add_argument("--pe", type=Path)
    pv.add_argument("--db", type=Path)
    pv.add_argument("--manifest", type=Path, required=True)
    pv.add_argument("--workers", type=int, default=2)
    pv.add_argument("--budget-s", type=float, default=20.0)
    pv.add_argument("--ledger-out", type=Path, default=None, help="Write staged ledger JSON to this path")
    pv.add_argument("--commit", action="store_true", help="Commit verified results to SQLite + verified_ledger.json")
    pv.add_argument("--suite-name", type=str, default=None)

    # 4. mutate
    pm = sub.add_parser("mutate", help="Run mutation-testing gate on a lifted manifest")
    pm.add_argument("--config", type=Path, help="Path to target.json")
    pm.add_argument("--pe", type=Path)
    pm.add_argument("--db", type=Path)
    pm.add_argument("--manifest", type=Path, required=True)
    pm.add_argument("--sample", type=int, default=50)
    pm.add_argument("--seed", type=int, default=20001)
    pm.add_argument("--min-kill", type=float, default=None)
    pm.add_argument("--workers", type=int, default=2)
    pm.add_argument("--budget-s", type=float, default=15.0)

    # 5. ci
    pc = sub.add_parser("ci", help="Run SHA-256 content-addressed verification suites and commit ledger")
    pc.add_argument("--config", type=Path, required=True, help="Path to target.json")
    pc.add_argument("--suite", type=Path, action="append", required=True, help="Verification suite script path")
    pc.add_argument("--jobs", type=int, default=2)
    pc.add_argument("--force", action="store_true")
    pc.add_argument("--no-cache", action="store_true")
    pc.add_argument("--timeout", type=int, default=1200)

    # 6. progress
    pp = sub.add_parser("progress", help="Report byte-first verification progress")
    pp.add_argument("--config", type=Path, help="Path to target.json")
    pp.add_argument("--pe", type=Path)
    pp.add_argument("--db", type=Path)
    pp.add_argument("--all", action="store_true", help="List all verified functions")

    args = ap.parse_args(argv)

    if args.cmd == "index":
        cfg = _resolve_config(args)
        build_index(cfg.pe_path, cfg.db_path, config=cfg)
        return

    if args.cmd == "lift":
        cfg = _resolve_config(args)
        args.db = cfg.db_path
        eng = args.engine
        if eng in ("diff_win64", "diff_v34"):
            args.engine = "diff_v22"
        elif eng == "smt_bin_equiv":
            args.engine = "smt_v13"
        cmd_build(args)
        return

    if args.cmd == "verify":
        cfg = _resolve_config(args)
        suite_nm = args.suite_name or args.manifest.stem
        ledger = StagedLedger(suite_nm, base_dir=cfg.db_path.parent.parent) if (args.ledger_out or args.commit) else None
        cmd_verify(
            workers=args.workers,
            ledger=ledger,
            manifest_path=args.manifest,
            db_path=cfg.db_path,
            budget_s=args.budget_s,
        )
        if ledger is not None:
            if args.ledger_out is not None:
                ledger.write_stage(args.ledger_out)
            if args.commit:
                with tempfile.TemporaryDirectory() as td:
                    sp = Path(td) / "stage.json"
                    ledger.write_stage(sp)
                    os.environ["X64MATCH_RUNNER_COMMIT"] = "1"
                    try:
                        n = commit_staged_files([sp], db_path=cfg.db_path, ledger_path=cfg.ledger_path)
                    finally:
                        os.environ.pop("X64MATCH_RUNNER_COMMIT", None)
                    print(f"[LEDGER] Committed {n} verified record(s) to {cfg.db_path.name} & {cfg.ledger_path.name if cfg.ledger_path else 'verified_ledger.json'}")
        return

    if args.cmd == "mutate":
        cfg = _resolve_config(args)
        cmd_mutate(
            sample=args.sample,
            seed=args.seed,
            min_kill=args.min_kill,
            workers=args.workers,
            manifest_path=args.manifest,
            db_path=cfg.db_path,
            budget_s=args.budget_s,
        )
        return

    if args.cmd == "ci":
        cfg = _resolve_config(args)
        suites = [SuiteSpec(label=sp.stem, script=sp.resolve()) for sp in args.suite]
        run_ci_suites(
            suites,
            cfg,
            force=args.force,
            use_cache=not args.no_cache,
            jobs=args.jobs,
            suite_timeout=args.timeout,
        )
        return

    if args.cmd == "progress":
        if getattr(args, "db", None) and not getattr(args, "config", None):
            show_progress(Path(args.db), show_all=args.all)
        else:
            cfg = _resolve_config(args)
            show_progress(cfg.db_path, show_all=args.all)
        return
