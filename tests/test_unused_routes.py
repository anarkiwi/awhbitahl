"""No route of ``facts.certify``, ``runfacts.certify`` or ``synth`` runs a function of the modules of the
routes before :mod:`awhbitahl.planned`, which ship unused (docs/facts.md)."""

import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import fixtures as X
import pytest
import test_oracle as T

from awhbitahl import certificate
from awhbitahl import facts as F
from awhbitahl import kept, memo, orbit
from awhbitahl import runfacts as R
from awhbitahl import segments, synth

#: The source files of the unused modules.
UNUSED = {str(Path(m.__file__).resolve()) for m in (certificate, segments, memo, orbit, kept)}


@contextmanager
def watched():
    """Yield the set of ``(file, function)`` of the unused modules called inside the block."""
    hit = set()

    def hook(frame, event, _arg):
        if event == "call" and frame.f_code.co_filename in UNUSED:
            hit.add((Path(frame.f_code.co_filename).name, frame.f_code.co_name))

    sys.setprofile(hook)
    threading.setprofile(hook)
    try:
        yield hit
    finally:
        sys.setprofile(None)
        threading.setprofile(None)


def test_the_watch_sees_a_call_of_an_unused_module():
    """The routes before planned are seen by the watch, so its silence below means something."""
    with watched() as hit:
        ram, pc = X.short()
        R.routed([ram], pc, X.VOLATILE)
    assert hit


@pytest.mark.parametrize("name", ["PEER", "VOICES", "MINI", "TWINS_SLOW", None])
def test_certify_reaches_no_unused_module(name):
    """Every call, a count, and ``facts.certify`` with values run none of the unused modules."""
    ram, pc = X.short() if name is None else T.image(getattr(X, name), None)
    with watched() as hit:
        R.certify([ram], pc, X.VOLATILE)
        R.certify([ram], pc, X.VOLATILE, calls=20)
        F.certify([ram], pc, X.VOLATILE, values=True)
    assert not hit


@pytest.mark.parametrize("name", ["MINI", "TWINS_SLOW", None])
def test_synth_reaches_no_unused_module(name):
    """Synth from certified facts, of closed units or of calls, runs none of the unused
    modules."""
    ram, pc = X.short() if name is None else T.image(getattr(X, name), None)
    facts = R.certify([ram], pc, X.VOLATILE)
    with watched() as hit:
        synth.synth([ram], pc, X.VOLATILE, facts, quiet=True)
    assert not hit
