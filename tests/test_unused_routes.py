"""The names docs/removed-0.8.md lists as removed in 0.8.1 are gone from the modules and native
sources it names, and those it says stay are there."""

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "removed-0.8.md"


def _section(title):
    """The text of the doc's ``## title`` section."""
    text = DOC.read_text(encoding="utf-8")
    return text.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


def _rows(where):
    """``(where, name)`` of each name the 0.8.1 table lists in a row whose place starts
    with ``where``."""
    out = []
    for line in _section("Removed in 0.8.1").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 3 or not cells[1].startswith(f"`{where}"):
            continue
        place = cells[1].strip("`")
        out += [(place, n) for n in re.findall(r"`([A-Za-z_][A-Za-z_0-9.]*)`", cells[0])]
    return out


def removed():
    """``(module, name)`` of each Python name the 0.8.1 table lists."""
    return _rows("awhbitahl.")


def gone():
    """The modules the 0.8.1 section says are removed whole."""
    para = next(p for p in _section("Removed in 0.8.1").split("\n\n") if p.startswith("Modules"))
    return re.findall(r"`(awhbitahl\.[a-z_]+)`", para)


def _attr(obj, name):
    """``obj``'s attribute at the dotted ``name``, None where a part is missing."""
    for part in name.split("."):
        obj = getattr(obj, part, None)
    return obj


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
    assert ("awhbitahl._native", "Core.memo_orbit") in removed()
    assert ("crates/awhbitahl-core/src", "memo") in _rows("crates/")
    assert "awhbitahl.memo" in gone() and len(gone()) == 10


@pytest.mark.parametrize("module,name", removed())
def test_a_removed_name_is_gone(module, name):
    """A name removed in 0.8.1 is no attribute of its module, where that module still is."""
    if module not in gone():
        assert _attr(importlib.import_module(module), name) is None, f"{module}.{name}"


@pytest.mark.parametrize("module", sorted({m for m, _ in removed()}))
def test_a_module_removed_whole_no_longer_imports_and_the_rest_do(module):
    """Each module of the table the section says is removed whole is gone; the others
    import."""
    if module in gone():
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module)
    else:
        importlib.import_module(module)


@pytest.mark.parametrize("module,name", kept())
def test_a_name_that_stays_is_there(module, name):
    """A name the doc says stays is an attribute of its module (``mpu_of(...).orbit`` a
    method of the :class:`~awhbitahl.native.MPU` it gives)."""
    assert _attr(importlib.import_module(module), name) is not None, f"{module}.{name}"


@pytest.mark.parametrize("place,name", _rows("crates/"))
def test_a_removed_native_item_is_gone(place, name):
    """A native module the table lists is no source file of the core crate, and an item it
    lists of a source file kept is defined there no more."""
    path = ROOT / place
    if path.is_dir():
        assert not (path / f"{name}.rs").exists() and not (path / name).exists()
        return
    pattern = rf"\b(fn|struct|enum|type|const) {name}\b"
    assert not re.search(pattern, path.read_text(encoding="utf-8")), f"{place}: {name}"
