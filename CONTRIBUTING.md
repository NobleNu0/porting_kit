# Contributing

## Ground rules

1. **A new check ships with a test that fails without it.** Tests build their own synthetic binaries from
   source (`sysv_decomp_kit/tests/synth.py`, `decomp_kit/tests/test_end_to_end.py`). No third-party binary,
   dump or index enters the repository.
2. **Nothing target-specific.** Addresses, names, counts and layouts come from `target.json` and the index,
   never from code. `tools/check_target_independence.py` enforces part of this in CI (see below).
3. **Evidence travels with the body.** A pass that changes a function body proves the change or downgrades
   the body's tier; see `docs/ROADMAP.md`, "Rules for everything below".
4. **Hybrid and standalone builds both stay green.**

## Running the tests

The decompilation kits need Linux or WSL on x86-64 with clang and lld; `decomp_kit` also runs on macOS.
Python 3.12 or newer.

```bash
# sysv_decomp_kit (sysvmatch): pytest, about five minutes
python3 -m pip install -r sysv_decomp_kit/requirements.txt pyflakes
(cd sysv_decomp_kit && python3 -m pytest -q tests)
python3 -m pyflakes sysv_decomp_kit/sysvmatch          # CI fails on undefined names

# decomp_kit (x64match): synthetic PE end to end
python3 -m pip install -r decomp_kit/requirements.txt
python3 -u decomp_kit/tests/test_end_to_end.py
python3 -u decomp_kit/tests/test_no_undefined_globals.py

# dx12_port_kit: Rust crates, C++ host tests, generators
(cd dx12_port_kit/rust && cargo test --workspace --locked)
(cd dx12_port_kit && cmake -S . -B build -G Ninja && cmake --build build && ./build/x64port_host_tests)
python3 -u dx12_port_kit/tests/test_gen_link_artifacts.py
python3 -u dx12_port_kit/tests/test_gen_vcall_aliases.py

# whole repository
python3 tools/check_target_independence.py
```

Tests that need a Linux x86-64 clang skip themselves elsewhere (`needs_linux_x64_clang` in
`sysv_decomp_kit/tests/conftest.py`).

## Target independence

`tools/check_target_independence.py` fails on absolute user paths, on hex constants that look like addresses
and are not in `tools/known_constants.txt`, and on names from a deny-list that lives outside the repository
(`$TARGET_DENYLIST`, comma-separated, or the file `$TARGET_DENYLIST_FILE`; CI reads a secret). If it flags
a constant that is generic (an encoding, a sandbox base, a hash multiplier), add it to
`tools/known_constants.txt` with a comment, or mark the line with a `target-independent` comment.

## Changes

- Keep a commit to one roadmap item or one fix, and name the item in the message (`(roadmap 2.5)`).
- Formats a tool writes or reads are documented in `sysv_decomp_kit/docs/FORMATS.md`; change the document
  with the format.
- A de-obfuscation pass gets a `Pass` entry with a version (`sysvmatch/deobfuscate.py`; bump it when its
  output can change, since cached verdicts key on it) and a case in `tests/test_deobf_passes.py`: a body it
  must change and a body it must leave alone. It must leave code that compiles with the other passes off.
- Record user-visible changes under "Unreleased" in `CHANGELOG.md`.

## Licence

Contributions are accepted under the licence of the directory they change: MIT, except
`dx12_port_kit/rust/` (GPL-3.0-or-later).
