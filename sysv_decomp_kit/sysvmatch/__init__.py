"""sysvmatch: SysV-AMD64 ELF (PS4-style) decompilation-matching toolkit.

Lift x86-64 functions to freestanding C++20, prove or differentially verify them against the original
machine code in a single-address-space sandbox, mutation-test the harness, commit to a ledger, and fuse the
verified corpus into a native host (hybrid hot-patching or fully standalone with zero original code mapped).

All target-specific data comes from a target.json (see sysvmatch.target); nothing about any particular
binary is baked into the package.
"""

__version__ = "0.1.0"
