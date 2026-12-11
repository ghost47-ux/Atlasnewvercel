"""Guard: no engine function may reference a global that does not exist.

Four separate pieces of the engine became dead code because an unknown global
(``_memory``, ``U``, ``h``/``l``) only raises at call time and a surrounding
bare ``except Exception: pass`` swallowed the NameError.  Nothing failed, no
log line appeared, and the features silently never ran.

This test closes that class statically: for every module-level function it
walks the bytecode and fails on a ``LOAD_GLOBAL`` name that is neither a module
global nor a builtin.
"""
import builtins
import dis
import importlib
import types
import unittest

MODULES = (
    "trading_engine.opportunity",
    "trading_engine.path_plays",
    "trading_engine.entry_style",
    "trading_engine.path_variant",
    "trading_engine.path_playbook",
    "trading_engine.market_align",
    "trading_engine.scenario",
    "trading_engine.regime_arm",
    "trading_engine.direction_intel",
    "trading_engine.reentry",
    "trading_engine.state_memory",
    "trading_engine.av_sweep",
    "trading_engine.enhancement",
    "trading_engine.execution",
    "trading_engine.scoring",
    "trading_engine.utils",
)


def _codes(code, prefix):
    """Yield (code, name) for a function and every code object nested in it."""
    yield code, prefix
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _codes(const, "%s.%s" % (prefix, const.co_name))


class TestNoUnknownGlobals(unittest.TestCase):
    def test_no_unknown_global_references(self):
        problems = []
        for mod_name in MODULES:
            module = importlib.import_module(mod_name)
            globals_ = module.__dict__
            for func_name, func in list(globals_.items()):
                if not isinstance(func, types.FunctionType):
                    continue
                if getattr(func, "__module__", "") != mod_name:
                    continue
                for code, name in _codes(func.__code__, func_name):
                    for ins in dis.get_instructions(code):
                        if ins.opname != "LOAD_GLOBAL":
                            continue
                        target = ins.argval
                        if not isinstance(target, str):
                            continue
                        if target in globals_ or hasattr(builtins, target):
                            continue
                        line = ins.positions.lineno if ins.positions else "?"
                        problems.append("%s.%s -> %s (line %s)"
                                        % (mod_name, name, target, line))
        self.assertEqual(problems, [],
                         "unknown globals silently raise at call time:\n  "
                         + "\n  ".join(problems))


if __name__ == "__main__":
    unittest.main()