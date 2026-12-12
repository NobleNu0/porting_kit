"""x64match: Binary-agnostic Win64 x86-64 lifting, concolic synthesis, SMT equivalence, and mutation verification."""
from __future__ import annotations

try:
    import liftcore  # noqa: F401
except ImportError:  # run from a checkout: the shared core sits next to this kit (or: pip install -e liftcore)
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.append(str(_Path(__file__).resolve().parents[2] / "liftcore"))

from x64match.config import TargetConfig, get_active_config, load_target_config, read_pe_image_base, set_active_config

__all__ = [
    "TargetConfig",
    "get_active_config",
    "load_target_config",
    "read_pe_image_base",
    "set_active_config",
]
__version__ = "0.1.0"
