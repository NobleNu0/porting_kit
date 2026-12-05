"""Continuous Mutation Testing Gate for Win64-MSVC verification suites."""
from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from x64match.config import TargetConfig
from x64match.sandbox.coff import RelocatedCoff, compile_win64_obj, parse_and_relocate_coff


@dataclass
class MutantSpec:
    name: str
    target: str
    replacement: str
    occurrence: int = 0


@dataclass
class MutationReport:
    total_compiled: int
    killed: int
    survived: list[str]
    compile_skipped: list[str]

    @property
    def kill_rate(self) -> float:
        return (self.killed / self.total_compiled) if self.total_compiled else 0.0


def generate_auto_mutants(src_text: str, func_marker: str, max_mutants: int = 12) -> list[MutantSpec]:
    """Generate single-operator mutants inside the C++ function starting at `func_marker`."""
    if re.fullmatch(r"[A-Za-z_]\w*", func_marker):
        m_def = re.search(rf"(?<![\w]){re.escape(func_marker)}\s*\([^;{{}}]*\)\s*[^{{;]*\{{", src_text)
        if not m_def:
            return []
        b0 = m_def.end() - 1
    else:
        idx = src_text.find(func_marker)
        if idx < 0:
            return []
        b0 = src_text.find("{", idx)
        if b0 < 0:
            return []
    depth = 0
    end = b0
    for i in range(b0, len(src_text)):
        if src_text[i] == "{":
            depth += 1
        elif src_text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    body = src_text[b0:end]
    mutants: list[MutantSpec] = []
    patterns = [
        ("le_to_lt", r"(?<!<)<=(?!=)", "<"),
        ("ge_to_gt", r"(?<!>)>=(?!=)", ">"),
        ("eq_to_ne", r"==", "!="),
        ("ne_to_eq", r"!=", "=="),
        ("lt_to_gt", r"(?<=\s)<(?=\s)", ">"),
        ("gt_to_lt", r"(?<=\s)>(?=\s)", "<"),
        ("plus_to_minus", r"(?<=\s)\+(?=\s)", "-"),
        ("minus_to_plus", r"(?<=\s)-(?=\s)", "+"),
        ("and_to_or", r"(?<=\s)&(?=\s)", "|"),
        ("or_to_and", r"(?<=\s)\|(?=\s)", "&"),
        ("xor_to_or", r"(?<=\s)\^(?=\s)", "|"),
        ("land_to_lor", r"&&", "||"),
        ("lor_to_land", r"\|\|", "&&"),
        ("ret_true_false", r"\breturn\s+true\s*;", "return false;"),
        ("ret_false_true", r"\breturn\s+false\s*;", "return true;"),
        ("ret_zero_one", r"\breturn\s+0\s*;", "return 1;"),
        ("shr_plus1", r">>\s*(\d+)", lambda m: f">> {int(m.group(1)) + 1}"),
        ("shl_plus1", r"<<\s*(\d+)", lambda m: f"<< {int(m.group(1)) + 1}"),
        ("int_lit_plus1", r"(?<![0-9A-Za-z_.])([1-9][0-9]{0,2})(?![0-9A-Za-z_.uUlL])", lambda m: str(int(m.group(1)) + 1)),
    ]
    for pname, pat, repl in patterns:
        for m in re.finditer(pat, body):
            if len(mutants) >= max_mutants:
                return mutants
            s, e = m.start(), m.end()
            line_s = body.rfind("\n", 0, s) + 1
            line_e = body.find("\n", e)
            if line_e < 0:
                line_e = len(body)
            line_str = body[line_s:line_e]
            stripped = line_str.lstrip()
            if stripped.startswith(("//", "/*", "#", "static_assert")):
                continue
            cmt = line_str.find("//")
            if cmt >= 0 and (s - line_s) >= cmt:
                continue
            if line_str[: s - line_s].count('"') % 2 == 1:
                continue

            cs = max(0, s - 12)
            ce = min(len(body), e + 12)
            ctx_orig = body[cs:ce]
            if "\n" in ctx_orig:
                ctx_orig = line_str
                rel_s = s - line_s
                rel_e = e - line_s
            else:
                rel_s = s - cs
                rel_e = e - cs
            new_tok = repl(m) if callable(repl) else repl
            ctx_mut = ctx_orig[:rel_s] + new_tok + ctx_orig[rel_e:]
            if ctx_orig != ctx_mut and src_text.count(ctx_orig) == 1:
                mutants.append(MutantSpec(name=f"{func_marker}:{pname}@{s}", target=ctx_orig, replacement=ctx_mut))
    return mutants


def _replace_nth(text: str, target: str, replacement: str, occ: int) -> str:
    idx = -1
    start = 0
    for _ in range(occ + 1):
        idx = text.find(target, start)
        if idx < 0:
            raise ValueError(f"Mutant target {target!r} (occ={occ}) not found in source")
        start = idx + 1
    return text[:idx] + replacement + text[idx + len(target) :]


def run_mutation_gate(
    src_path: Path,
    mutants: list[MutantSpec],
    verify_fn: Callable[[MutantSpec, RelocatedCoff], None],
    *,
    symbol_map: dict[str, int] | None = None,
    extra_flags: list[str] | None = None,
    min_kill_rate: float = 0.85,
    coff_base_va: int = 0x150000000,
    image_base: int | None = None,
    config: TargetConfig | None = None,
) -> MutationReport:
    """Compile each mutant to Win64 COFF .obj and assert `verify_fn` fails on >= `min_kill_rate`."""
    orig_src = Path(src_path).read_text(encoding="utf-8")
    killed = 0
    compiled = 0
    survived: list[str] = []
    skipped: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for i, mut in enumerate(mutants):
            mut_text = _replace_nth(orig_src, mut.target, mut.replacement, mut.occurrence)
            mut_src = td_path / f"mut_{i}_{src_path.name}"
            mut_obj = td_path / f"mut_{i}.obj"
            mut_src.write_text(mut_text, encoding="utf-8")
            try:
                compile_win64_obj(mut_src, out_obj=mut_obj, extra_flags=extra_flags, config=config)
                coff = parse_and_relocate_coff(
                    mut_obj,
                    base_va=coff_base_va,
                    image_base=image_base,
                    extra_symbols=symbol_map,
                )
            except Exception as exc:
                skipped.append(f"{mut.name} ({type(exc).__name__})")
                continue

            compiled += 1
            try:
                verify_fn(mut, coff)
            except Exception:
                killed += 1
            else:
                survived.append(mut.name)

    report = MutationReport(total_compiled=compiled, killed=killed, survived=survived, compile_skipped=skipped)
    if compiled == 0 or report.kill_rate < min_kill_rate:
        raise AssertionError(
            f"Mutation gate failed for {src_path.name}: killed {killed}/{compiled} "
            f"({report.kill_rate*100:.1f}% < {min_kill_rate*100:.1f}%). Survived: {survived}"
        )
    return report
