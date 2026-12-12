"""Every global name a module's code refers to must exist once the module is imported.

The x64match modules used to share helpers through star imports, which hid undefined names from static
linters; a missing name then only showed up as a NameError on the one code path that reached it. Their
imports are explicit now and CI runs pyflakes too; this check walks the compiled code of the imported
modules, so it also catches names a module expects another to have set at run time.
"""
from __future__ import annotations

import builtins
import dis
import importlib
import pkgutil
import sys
import types
import unittest
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

_GLOBAL_OPS = {"LOAD_GLOBAL", "LOAD_NAME"}
_STORE_OPS = {"STORE_NAME", "STORE_GLOBAL"}
# Names the interpreter provides inside class bodies and modules.
_IMPLICIT = {"__annotations__", "__name__", "__module__", "__qualname__", "__file__", "__doc__", "__class__"}


def _code_objects(code: types.CodeType):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _code_objects(const)


def undefined_globals(module: types.ModuleType) -> dict[str, int]:
    """Names loaded as globals anywhere in `module` that are neither module attributes nor builtins."""
    src = Path(module.__file__).read_text(encoding="utf-8")
    known = set(vars(module)) | set(vars(builtins))
    missing: dict[str, int] = {}
    for code in _code_objects(compile(src, module.__file__, "exec")):
        instructions = list(dis.get_instructions(code))
        local_names = set(code.co_varnames) | set(code.co_cellvars) | set(code.co_freevars) | _IMPLICIT
        local_names |= {ins.argval for ins in instructions if ins.opname in _STORE_OPS}  # class-body names
        for ins in instructions:
            if ins.opname in _GLOBAL_OPS and ins.argval not in known and ins.argval not in local_names:
                missing.setdefault(ins.argval, ins.positions.lineno if ins.positions else code.co_firstlineno)
    return missing


class NoUndefinedGlobalsTest(unittest.TestCase):
    def test_x64match_modules_define_every_global_they_use(self):
        import x64match

        problems: list[str] = []
        for info in pkgutil.walk_packages(x64match.__path__, "x64match."):
            if info.name.endswith("__main__"):
                continue
            mod = importlib.import_module(info.name)
            for name, line in sorted(undefined_globals(mod).items()):
                problems.append(f"{info.name}:{line}: undefined global {name!r}")
        self.assertEqual(problems, [], "\n" + "\n".join(problems))


if __name__ == "__main__":
    unittest.main(verbosity=2)
