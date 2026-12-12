"""Runner-only hash-keyed verification status ledger."""
from __future__ import annotations

import datetime
import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from liftcore import ledger as _core
from liftcore import tiers as _tiers
from x64match.config import get_active_config

VERIFIED_WIN64_TIERS = _tiers.WIN64_EVIDENCE
TIER_RANK = {t: _tiers.rank(t) for t in VERIFIED_WIN64_TIERS}


@dataclass
class LedgerRecord:
    rva: str
    tier: str
    symbol: str
    src_path: str
    src_sha256: str
    pe_sha256: str
    compiler_flags: str
    norm_asm_match: bool
    suite: str
    cases_run: int = 0
    verified_at: str = ""
    # Provenance (liftcore.tiers): what the body is, and what it was compared with.
    body_kind: str = "lifted"
    evidence: str = ""  # empty: the tier
    reference: str = "original"
    rewrite_group: str = ""


class StagedLedger:
    """Collector used by Win64 verification suites; writes a stage JSON only when flushed."""

    def __init__(self, suite: str, *, base_dir: Path | None = None):
        self.suite = suite
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
        self.records: list[LedgerRecord] = []
        self._rel_cache: dict[Path, str] = {}
        self._verified_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    def add(
        self,
        rva: int,
        tier: str,
        symbol: str,
        src_path: Path,
        src_sha256: str,
        pe_sha256: str,
        compiler_flags: str,
        norm_asm_match: bool = False,
        cases_run: int = 0,
    ) -> None:
        if tier not in VERIFIED_WIN64_TIERS:
            raise ValueError(f"Invalid Win64 verification tier: {tier}")
        sp = Path(src_path)
        rel = self._rel_cache.get(sp)
        if rel is None:
            resolved = sp.resolve()
            rel = str(resolved.relative_to(self.base_dir)) if resolved.is_relative_to(self.base_dir) else str(sp)
            self._rel_cache[sp] = rel
        self.records.append(
            LedgerRecord(
                rva=f"0x{rva:08x}",
                tier=tier,
                symbol=symbol,
                src_path=rel,
                src_sha256=src_sha256,
                pe_sha256=pe_sha256,
                compiler_flags=compiler_flags,
                norm_asm_match=bool(norm_asm_match),
                suite=self.suite,
                cases_run=cases_run,
                verified_at=self._verified_at,
            )
        )

    def write_stage(self, stage_path: Path | None) -> None:
        if stage_path is None:
            return
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        stage_path.write_text(_core.format_rows([asdict(r) for r in self.records]), encoding="utf-8")


def commit_staged_files(
    stage_paths: list[Path],
    db_path: Path | None = None,
    ledger_path: Path | None = None,
) -> int:
    """Atomically commit staged records into SQLite + verified_ledger.json."""
    if os.environ.get("X64MATCH_RUNNER_COMMIT") != "1" and os.environ.get("DECOMP_RUNNER_COMMIT") != "1":
        raise PermissionError(
            "Direct ledger commits are forbidden. Only ci_runner / runner commit context may commit verified statuses."
        )

    cfg = get_active_config()
    if db_path is None:
        if cfg is None:
            raise ValueError("db_path must be provided when no active TargetConfig is set")
        db_path = cfg.db_path
    if ledger_path is None:
        ledger_path = (cfg.ledger_path if (cfg and cfg.ledger_path) else db_path.parent / "verified_ledger.json")

    existing = _core.load_json_ledger(ledger_path, "rva")

    staged_all: list[dict[str, Any]] = []
    for sp in stage_paths:
        if sp.exists():
            staged_all.extend(json.loads(sp.read_text(encoding="utf-8")))

    if not staged_all:
        return 0

    ledger_rows: list[tuple[Any, ...]] = []
    fn_rows: list[tuple[Any, ...]] = []
    for rec in staged_all:
        tier = rec["tier"]
        if tier not in VERIFIED_WIN64_TIERS:
            raise ValueError(f"Unsupported tier in staged ledger: {tier}")
        rec.setdefault("body_kind", "lifted")
        rec["evidence"] = rec.get("evidence") or tier
        rec.setdefault("reference", "original")
        rec.setdefault("rewrite_group", "")
        _tiers.check_commit(rec["symbol"], rec["body_kind"], rec["evidence"], None, allowed=VERIFIED_WIN64_TIERS)
        rva_key = rec["rva"].lower()
        prev = existing.get(rva_key)
        if prev and TIER_RANK.get(prev.get("tier", ""), 0) > TIER_RANK[tier]:
            if prev.get("src_sha256") == rec["src_sha256"] and prev.get("pe_sha256") == rec["pe_sha256"]:
                continue
        existing[rva_key] = rec
        rva_int = int(rva_key, 16)
        ledger_rows.append((
            rva_int,
            tier,
            rec["symbol"],
            rec["src_sha256"],
            rec["pe_sha256"],
            rec["compiler_flags"],
            1 if rec.get("norm_asm_match") else 0,
            rec["verified_at"],
            rec["suite"],
            rec["body_kind"],
            rec["evidence"],
            rec["reference"],
            rec["rewrite_group"],
        ))
        fn_rows.append((rec["symbol"], tier, f"runner_ledger:{rec['suite']}", rva_int))

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verification_ledger (
                rva INTEGER PRIMARY KEY,
                tier TEXT NOT NULL,
                symbol TEXT NOT NULL,
                src_sha256 TEXT NOT NULL,
                pe_sha256 TEXT NOT NULL,
                compiler_flags TEXT NOT NULL,
                norm_asm_match INTEGER NOT NULL DEFAULT 0,
                verified_at TEXT NOT NULL,
                suite TEXT NOT NULL
            )
            """
        )
        _core.ensure_provenance_columns(conn)
        conn.executemany(
            """
            INSERT OR REPLACE INTO verification_ledger
            (rva, tier, symbol, src_sha256, pe_sha256, compiler_flags, norm_asm_match, verified_at, suite,
             body_kind, evidence, reference, rewrite_group)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            ledger_rows,
        )
        conn.executemany(
            "UPDATE functions SET name=?, status=?, verified_method=? WHERE rva=?",
            fn_rows,
        )
        conn.commit()
    finally:
        conn.close()

    _core.write_json_ledger(ledger_path, existing.values(), "rva")
    return len(ledger_rows)
