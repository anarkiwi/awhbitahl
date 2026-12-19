"""awhbitahl.planned: facts from one observed run and the proof its model chooses."""

import pytest
import test_compose as TC
import test_cost as TK
import test_segments as TS

from awhbitahl import facts as F
from awhbitahl import planned as P
from awhbitahl import runfacts as R

CASES = {
    "short": (TK.SHORT, None),
    "voices": (TS.VOICES, (67, 71)),
    "peer": (TS.PEER, (7, 11)),
    "peer-long": (TS.PEER, (151, 157)),
    "leans": (TS.LEANS, (7, 11)),
    "once": (TS.ONCE, (7, 11)),
    "outs": (TC.OUTS, (7, 11)),
    "follows": (TC.FOLLOWS, (7, 11)),
    "leads": (TC.LEADS, (7, 11)),
    "patches": (TC.PATCHES, (7, 11)),
    "long": (TC.LONG, None),
    "phased": (TC.PHASED, None),
    "twins": (TC.TWINS, None),
    "twins-fetch": (TC.TWINS_FETCH, None),
    "mini": (TK.MINI, None),
}


def image(name):
    """``(ram, pc)`` of case ``name``."""
    src, periods = CASES[name]
    if name == "short":
        img, labels = TK.W.assemble(src, 0x1000)
        return bytes(img), labels["play"]
    ram, _ = TS.image(src, *periods) if periods else TS.T.image(src)
    return bytes(ram), TC.PLAY


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_facts_are_those_the_routes_certify(name):
    ram, pc = image(name)
    mine = P.certify([ram], pc, [TC.IO])
    theirs = R.certify([ram], pc, [TC.IO])
    assert not F.diff(theirs, mine)
    rec = mine.certificates[0]
    assert rec["exact"]["claim"] == "exact" and not any(rec["exact"]["only_claimed"].values())
    assert rec["cost"]["repeated"] == {"calls": 0, "situations": 0}


@pytest.mark.parametrize(
    "name,kind",
    [
        ("short", "whole state repeats"),
        ("voices", "whole state repeats"),
        ("mini", "units linked"),
    ],
)
def test_the_model_chooses_the_proof(name, kind):
    ram, pc = image(name)
    assert P.certify([ram], pc, [TC.IO]).certificates[0]["kind"] == kind


def test_a_call_that_does_not_return_is_unproven():
    ram = bytearray(0x10000)
    ram[0x1000:0x1003] = b"\x4c\x00\x10"
    with pytest.raises(P.Unproven):
        P.certify([bytes(ram)], 0x1000, ())
