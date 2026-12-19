"""The names docs/removed-0.8.md lists as removed in 0.8.1 are gone from the modules it names,
and those it says stay are there."""

import importlib
import re
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parent.parent / "docs" / "removed-0.8.md"


def _section(title):
    """The text of the doc's ``## title`` section."""
    text = DOC.read_text(encoding="utf-8")
    return text.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


def removed():
    """``(module, name)`` of each Python name the 0.8.1 table lists."""
    out = []
    for line in _section("Removed in 0.8.1").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 3 or not cells[1].startswith("`awhbitahl."):
            continue
        module = cells[1].strip("`")
        out += [(module, n) for n in re.findall(r"`([A-Za-z_][A-Za-z_0-9]*)`", cells[0])]
    return out


def kept():
    """``(module, name)`` of each name the 0.8.1 section says stays."""
    para = _section("Removed in 0.8.1").rsplit("\n\n", 1)[-1]
    assert para.rstrip().endswith("stay.")
    para = para.replace("mpu_of(...).", "MPU.")
    return [(f"awhbitahl.{m}", n) for m, n in re.findall(r"`([a-z]+)\.([A-Za-z_.]+)`", para)]


def test_the_doc_lists_what_was_removed_and_what_stays():
    """The table and the paragraph after it hold the names this file checks."""
    assert len(removed()) > 100 and ("awhbitahl.facts", "routed") in removed()
    assert ("awhbitahl.runfacts", "routed") in removed()
    assert ("awhbitahl.compose", "needs") in kept()
    assert ("awhbitahl.native", "MPU.orbit") in kept()


@pytest.mark.parametrize("module,name", removed())
def test_a_removed_name_is_gone(module, name):
    """A name removed in 0.8.1 is no attribute of its module, where that module still is."""
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError:
        return
    assert not hasattr(mod, name), f"{module}.{name}"


@pytest.mark.parametrize(
    "module",
    sorted({m for m, _ in removed()} - {m for m, _ in kept()}),
)
def test_a_removed_module_no_longer_imports(module):
    """Each module the table names and nothing keeps is gone."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


@pytest.mark.parametrize("module,name", kept())
def test_a_name_that_stays_is_there(module, name):
    """A name the doc says stays is an attribute of its module (``mpu_of(...).orbit`` a
    method of the :class:`~awhbitahl.native.MPU` it gives)."""
    got = importlib.import_module(module)
    *outer, last = name.split(".")
    for part in outer:
        got = getattr(got, part)
    assert hasattr(got, last), f"{module}.{name}"
