"""Scope historical scripts imports to one archived checkpoint test class."""
from contextlib import contextmanager
import sys


@contextmanager
def archived_scripts(bundle):
    def cached():
        return {k: v for k, v in sys.modules.copy().items()
                if k == "scripts" or k.startswith("scripts.")}

    original = cached()
    path = sys.path[:]
    try:
        for name in original:
            del sys.modules[name]
        sys.path.insert(0, str(bundle))
        import scripts
        # Restrict the namespace package to this snapshot, even for lazy imports.
        scripts.__path__ = [str(bundle / "scripts")]
        yield
    finally:
        sys.path[:] = path
        for name in cached():
            del sys.modules[name]
        sys.modules.update(original)
