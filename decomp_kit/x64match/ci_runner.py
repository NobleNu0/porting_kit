"""Content-addressed SHA-256 verification suite runner & atomic ledger committer."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from x64match.config import PACKAGE_ROOT, TargetConfig
from x64match.ledger import commit_staged_files
from x64match.progress import show_progress


@dataclass
class SuiteSpec:
    label: str
    script: Path
    emits_ledger: bool = True
    extra_globs: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _pkg_domain_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(PACKAGE_ROOT.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(PACKAGE_ROOT)).encode("utf-8"))
            h.update(_sha256_file(p).encode("ascii"))
    return h.hexdigest()


def _suite_cache_key(suite: SuiteSpec, pkg_hash: str, workspace_root: Path, cfg_hash: str) -> str:
    h = hashlib.sha256()
    h.update(pkg_hash.encode("ascii"))
    h.update(cfg_hash.encode("ascii"))
    sp = Path(suite.script).resolve()
    h.update(_sha256_file(sp).encode("ascii"))
    extra_paths: list[Path] = []
    for pat in suite.extra_globs:
        extra_paths.extend(workspace_root.glob(pat))
    for p in sorted(set(extra_paths)):
        if p.is_file():
            h.update(str(p.relative_to(workspace_root)).encode("utf-8"))
            h.update(_sha256_file(p).encode("ascii"))
    return h.hexdigest()


def run_ci_suites(
    suites: list[SuiteSpec],
    config: TargetConfig,
    *,
    workspace_root: Path | None = None,
    cache_path: Path | None = None,
    force: bool = False,
    use_cache: bool = True,
    jobs: int = 2,
    suite_timeout: int = 1200,
) -> dict[str, Any]:
    """Run suites with SHA-256 content caching and atomically commit staged ledgers on 0 exit."""
    ws = Path(workspace_root).resolve() if workspace_root else config.db_path.parent.parent.resolve()
    build_dir = config.build_dir or (ws / "build")
    cache_file = cache_path or (build_dir / ".x64match_ci_cache.json")

    cache: dict[str, dict[str, Any]] = {}
    if use_cache and cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    pkg_hash = _pkg_domain_hash()
    cfg_hash = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()

    pending: list[tuple[int, SuiteSpec, str]] = []
    cached_hits = 0
    for idx, su in enumerate(suites):
        key = _suite_cache_key(su, pkg_hash, ws, cfg_hash)
        ck = str(su.script.resolve())
        ent = cache.get(ck)
        if not force and use_cache and ent and ent.get("key") == key:
            print(f"[CACHED PASS] {su.label} ({ent.get('secs', 0.0):.2f}s)")
            cached_hits += 1
        else:
            pending.append((idx, su, key))

    t0 = time.monotonic()
    committed_count = 0
    if pending:
        py = sys.executable
        eff_jobs = max(1, min(jobs, len(pending)))
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            child_env = os.environ.copy()
            child_env.pop("X64MATCH_RUNNER_COMMIT", None)
            child_env.pop("DECOMP_RUNNER_COMMIT", None)

            def _run_one(item: tuple[int, SuiteSpec, str]) -> tuple[int, SuiteSpec, str, Path | None, float, int, str]:
                idx, su, s_key = item
                stage_p = (td_path / f"ledger_{idx}.json") if su.emits_ledger else None
                cmd = [py, str(su.script), *su.extra_args]
                if stage_p is not None:
                    cmd.extend(["--ledger-out", str(stage_p)])
                ts = time.monotonic()
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(ws),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=suite_timeout,
                        env=child_env,
                    )
                    return idx, su, s_key, stage_p, time.monotonic() - ts, proc.returncode, proc.stdout
                except subprocess.TimeoutExpired as exc:
                    out = (exc.stdout or "")
                    if isinstance(out, bytes):
                        out = out.decode("utf-8", errors="replace")
                    return idx, su, s_key, stage_p, time.monotonic() - ts, 124, out + f"\n[TIMEOUT {suite_timeout}s]"

            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_jobs) as ex:
                futs = [ex.submit(_run_one, it) for it in pending]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    results.append(res)
                    _, su, _, _, dt, rc, _ = res
                    tag = "OK" if rc == 0 else ("TIMEOUT" if rc == 124 else f"FAIL({rc})")
                    print(f"[{tag}] {su.label} ({dt:.2f}s)", flush=True)

            failed = []
            staged_files: list[Path] = []
            for idx, su, s_key, stage_p, dt, rc, out in sorted(results, key=lambda r: r[0]):
                if rc != 0:
                    print(f"\n--- FAILED SUITE: {su.label} ---\n{out}")
                    failed.append(su.label)
                else:
                    cache[str(su.script.resolve())] = {"key": s_key, "secs": round(dt, 3)}
                    if stage_p is not None and stage_p.exists():
                        staged_files.append(stage_p)
            if failed:
                raise SystemExit(f"[FAILED] CI suites failed: {', '.join(failed)}")

            if staged_files:
                os.environ["X64MATCH_RUNNER_COMMIT"] = "1"
                try:
                    committed_count = commit_staged_files(staged_files, db_path=config.db_path, ledger_path=config.ledger_path)
                finally:
                    os.environ.pop("X64MATCH_RUNNER_COMMIT", None)

    if use_cache and pending:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")

    stats = show_progress(config.db_path)
    return {
        "suites_total": len(suites),
        "cached_hits": cached_hits,
        "ran": len(pending),
        "committed": committed_count,
        "wall_secs": round(time.monotonic() - t0, 3),
        "progress": stats,
    }
