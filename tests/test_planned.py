"""awhbitahl.planned: facts from one observed run and the proof its model chooses."""

import planned_oracle as O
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


#: The calls the oracle plays where a case's facts take more than the first few thousand.
PLAYED = {"mini": 1 << 17, "peer-long": 2 * 151 * 157, "long": 1 << 18, "phased": 1 << 18}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_facts_are_what_playing_the_calls_shows(name):
    ram, pc = image(name)
    mine = P.certify([ram], pc, [TC.IO])
    acc, edges, stored, fetched = O.played(ram, pc, PLAYED.get(name, 1 << 13))
    assert mine.accesses == acc and mine.edges == frozenset(edges)
    for a, values in mine.cells.items():
        assert stored.get(a, set()) <= set(values), f"${a:04X}"
    for a, values in mine.fetches.items():
        assert fetched.get(a, set()) <= set(values), f"${a:04X}"
    rec = mine.certificates[0]
    assert rec["exact"]["claim"] == "exact" and not any(rec["exact"]["only_claimed"].values())
    assert rec["cost"]["repeated"] == {"calls": 0, "situations": 0}
    assert rec["cost"]["discarded"] == {"attempts": 0, "situations": 0}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_facts_are_those_the_routes_certify(name):
    ram, pc = image(name)
    assert not F.diff(R.certify([ram], pc, [TC.IO]), P.certify([ram], pc, [TC.IO]))


def test_two_certifications_give_equal_records():
    ram, pc = image("mini")
    one, two = (P.certify([ram], pc, [TC.IO]).certificates[0] for _ in range(2))
    assert one == two and one["form"] == "composed" and one["closed"] is True
    assert one["exact"]["by"] in F.EXACT_BY


@pytest.mark.parametrize(
    "name,kind",
    [
        ("short", "whole state repeats"),
        ("voices", "units apart, each repeating"),
        ("mini", "units linked"),
    ],
)
def test_the_model_chooses_the_proof(name, kind):
    ram, pc = image(name)
    assert P.certify([ram], pc, [TC.IO]).certificates[0]["planned"]["kind"] == kind


def test_a_call_that_does_not_return_is_unproven():
    ram = bytearray(0x10000)
    ram[0x1000:0x1003] = b"\x4c\x00\x10"
    with pytest.raises(P.Unproven):
        P.certify([bytes(ram)], 0x1000, ())
