"""Import every module of the installed awhbitahl package, so an import of an undeclared
dependency fails: run in an environment holding the wheel and its declared dependencies only.

``python tools/import_all.py``: one line per module with tqdm progress, exit 1 on any failure.
The pytest plugin is imported only where pytest is installed, since pytest alone loads it.
"""

import importlib
import importlib.util
import pkgutil
import sys

from tqdm import tqdm

#: Modules loaded only by a host that brings their dependency itself, by that dependency.
HOSTED = {"awhbitahl.coverage.pytest_plugin": "pytest"}


def modules():
    """The dotted names of every module of the installed awhbitahl package, ascending, but
    ``__main__`` modules: importing one runs the program."""
    pkg = importlib.import_module("awhbitahl")
    names = {"awhbitahl"}
    for info in pkgutil.walk_packages(pkg.__path__, "awhbitahl."):
        if not info.name.endswith(".__main__"):
            names.add(info.name)
    return sorted(names)


def main():
    failed = []
    for name in tqdm(modules(), desc="import", unit="module"):
        host = HOSTED.get(name)
        if host is not None and importlib.util.find_spec(host) is None:
            continue
        try:
            importlib.import_module(name)
        except ImportError as e:
            failed.append((name, e))
    for name, e in failed:
        print("%s: %s" % (name, e))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
