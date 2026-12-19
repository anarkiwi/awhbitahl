"""Certified facts against what playing the calls shows (:mod:`oracle`), per routine: the same
executed instructions, edges, accesses, slots, pairs and scratch, and every certified cell and
fetch holding exactly the values the calls leave or meet there."""

import fixtures as X
import oracle as O
import pytest

from awhbitahl import runfacts as R

#: Per routine its source, ``(a, b)``, and the calls to play where not the certificate's own.
CASES = {
    "short": (None, None, None),
    "voices": (X.VOICES, (67, 71), None),
    "peer": (X.PEER, (7, 11), None),
    "peer-long": (X.PEER, (151, 157), 2 * 151 * 157),
    "leans": (X.LEANS, (7, 11), None),
    "once": (X.ONCE, (7, 11), None),
    "outs": (X.OUTS, (7, 11), None),
    "follows": (X.FOLLOWS, (7, 11), None),
    "leads": (X.LEADS, (7, 11), None),
    "patches": (X.PATCHES, (7, 11), None),
    "called": (X.CALLED, (7, 11), None),
    "long": (X.LONG, None, 1 << 18),
    "phased": (X.PHASED, None, 1 << 18),
    "twins": (X.TWINS, None, None),
    "twins-fetch": (X.TWINS_FETCH, None, None),
    "mini": (X.MINI, None, 1 << 17),
    "transient": (X.TRANSIENT, None, None),
    "wide": (X.WIDE, None, None),
    "wavers": (X.WAVERS, None, None),
    "idle": (X.IDLE, None, None),
}
#: Routines that read a volatile byte or never return: no certification accepts them.
REFUSED = {
    "io-state": (X.IO_STATE, None),
    "stalls": (X.STALLS, None),
    "reads-io": (X.READS_IO, (7, 11)),
    "reads-back": (X.READS_BACK, (7, 11)),
}
#: Routines a certification may refuse or prove; proved, their facts are those of play.
EITHER = {"late-io": (X.LATE_IO, None, 1 << 13)}


def image(src, per):
    """``(ram, pc)`` of routine ``src`` (:data:`~fixtures.SHORT` where None)."""
    if src is None:
        return X.short()
    ram, _ = X.image(src, *(per or ()))
    return bytes(ram), X.PLAY


def same_as_played(facts, ram, pc, calls):
    """Assert ``facts`` are what ``calls`` calls from ``ram`` show."""
    got = O.played(ram, pc, calls, X.VOLATILE)
    assert facts.executed == got.executed and facts.edges == got.edges
    assert facts.accesses == got.accesses
    assert facts.slots == got.slots and facts.bases == got.bases
    assert facts.scratch == got.scratch
    for name, mine, theirs in (
        ("cells", facts.cells, got.stored),
        ("fetches", facts.fetches, got.fetched),
    ):
        wrong = {a: v for a, v in mine.items() if set(v) != theirs.get(a, set())}
        assert not wrong, f"{name}: {sorted(wrong)}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_certified_facts_are_those_of_play(name):
    src, per, calls = CASES[name]
    ram, pc = image(src, per)
    facts = R.certify([ram], pc, X.VOLATILE)
    rec = facts.certificates[0]
    assert rec["exact"]["claim"] == "exact"
    same_as_played(facts, ram, pc, calls or max(1 << 13, rec["calls"]))


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_routine_that_reads_a_volatile_byte_or_stalls_is_refused(name):
    ram, pc = image(*REFUSED[name])
    with pytest.raises(R.Unproven):
        R.certify([ram], pc, X.VOLATILE)


@pytest.mark.parametrize("name", sorted(EITHER))
def test_a_routine_certified_or_not_is_never_certified_wrong(name):
    src, per, calls = EITHER[name]
    ram, pc = image(src, per)
    try:
        facts = R.certify([ram], pc, X.VOLATILE)
    except R.Unproven:
        return
    same_as_played(facts, ram, pc, calls)
