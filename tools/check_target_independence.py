#!/usr/bin/env python3
"""Fails when the repository picks up something tied to one target or one machine (roadmap phase 5).

Checks every tracked text file outside test directories for:

- absolute user paths (a Windows user profile, `/home/<name>/`, `/Users/<name>/`, `/mnt/<drive>/`);
- address-shaped constants: hex literals of five or more digits that are not round (a mask, a power of two, a
  repeated digit) and not in `tools/known_constants.txt`, the reviewed list of generic constants (ELF and
  float encodings, sandbox bases, hash multipliers);
- names on a deny-list kept outside the repository: one name per line in the file `$TARGET_DENYLIST_FILE`, or
  comma-separated in `$TARGET_DENYLIST` (a CI secret). Matching ignores case. Without either, this check is
  skipped.

A line can opt out of the constant check with a `target-independent` comment, for a constant that is generic
but too specific to list. Usage: `python tools/check_target_independence.py [--root DIR]`. Exit status 1 lists
each finding as `path:line: reason`.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

TEXT_SUFFIXES = {".py", ".hpp", ".h", ".cpp", ".cc", ".c", ".rs", ".md", ".txt", ".toml", ".cmake", ".yml",
                 ".yaml", ".json", ".cfg", ".ini", ".sh", ".ps1", ".in"}
TEST_DIR = re.compile(r"(^|/)(tests?|testdata|fixtures)/")
USER_PATH = re.compile(r"[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]|/home/(?!runner/)[a-z][\w.-]*/"
                       r"|/Users/(?!Shared/)[A-Za-z][\w.-]*/|/mnt/[a-z]/")
HEX = re.compile(r"\b0[xX]([0-9a-fA-F]{5,16})(?:[uUlL]{0,3})\b")
OPT_OUT = "target-independent"
ALLOW_FILE = "tools/known_constants.txt"


def is_round(digits: str) -> bool:
    """A mask, a power of two times a small value, or one digit repeated: generic, whatever its size."""
    v = int(digits, 16)
    s = format(v, "x").rstrip("0")
    return len(s) <= 2 or len(set(s)) == 1 or (v & (v - 1)) == 0 or (v + 1) & v == 0


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def deny_names() -> list[str]:
    names: list[str] = []
    path = os.environ.get("TARGET_DENYLIST_FILE")
    if path and Path(path).is_file():
        names += Path(path).read_text("utf-8").splitlines()
    names += os.environ.get("TARGET_DENYLIST", "").split(",")
    return sorted({n.strip().lower() for n in names if n.strip() and not n.strip().startswith("#")})


def known_constants(root: Path) -> set[int]:
    p = root / ALLOW_FILE
    if not p.exists():
        return set()
    out = set()
    for ln in p.read_text("utf-8").splitlines():
        tok = ln.split("#", 1)[0].strip()
        if tok:
            out.add(int(tok, 16))
    return out


def check(root: Path) -> list[str]:
    allowed = known_constants(root)
    deny = deny_names()
    deny_re = re.compile("|".join(re.escape(n) for n in deny), re.I) if deny else None
    findings: list[str] = []
    for rel in tracked_files(root):
        if rel == ALLOW_FILE or Path(rel).suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = (root / rel).read_text("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        in_tests = bool(TEST_DIR.search(rel))
        for no, line in enumerate(text.splitlines(), 1):
            if deny_re is not None and (deny_re.search(line) or deny_re.search(rel)):
                findings.append(f"{rel}:{no}: a name on the deny-list")  # the name itself stays unprinted
            if USER_PATH.search(line):
                findings.append(f"{rel}:{no}: absolute user path")
            if in_tests or OPT_OUT in line:
                continue
            for m in HEX.finditer(line):
                if not is_round(m.group(1)) and int(m.group(1), 16) not in allowed:
                    findings.append(f"{rel}:{no}: address-shaped constant 0x{m.group(1)}")
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--print-constants", action="store_true",
                    help="print every unlisted constant once (to review and add to the known list)")
    args = ap.parse_args(argv)
    findings = check(args.root)
    if args.print_constants:
        for v in sorted({f.rsplit(" ", 1)[1] for f in findings if "constant" in f}, key=lambda h: int(h, 16)):
            print(v.lower())
        return 0
    for f in findings:
        print(f)
    if not deny_names():
        print("deny-list: not configured, skipped", file=sys.stderr)
    print(f"{len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
