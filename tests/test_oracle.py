"""Certified facts against what playing the calls shows (:mod:`oracle`), per routine: the same
executed instructions, edges, accesses, slots, pairs and scratch, and every certified cell and
fetch holding exactly the values the calls leave or meet there."""

import fixtures as X
import oracle as O
import pytest

from awhbitahl import facts as F
from awhbitahl import planned as P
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
    assert rec["exact"]["claim"] == "exact" and rec["exact"]["by"] in F.EXACT_BY
    assert facts == P.certify([ram], pc, X.VOLATILE)
    unneeded = set(rec["open"].get("unneeded bits", ()))
    assert unneeded.isdisjoint(facts.cells) and unneeded.isdisjoint(facts.fetches)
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


#: The calls each routine plays in length mode: fewer than some take to repeat.
LENGTH = 3000


def same_as(facts, got):
    """Assert length-mode ``facts`` are exactly the played ``got`` (:class:`oracle.Played`)."""
    assert facts.executed == got.executed and facts.edges == got.edges
    assert facts.accesses == got.accesses
    assert facts.slots == got.slots and facts.bases == got.bases
    assert facts.scratch == got.scratch
    assert {a: set(v) for a, v in facts.cells.items()} == {a: got.stored[a] for a in facts.cells}
    assert set(got.stored) - set(facts.cells) <= {
        a for a in got.stored if a in X.IO or a in facts.fetches
    }
    assert {a: set(v) for a, v in facts.fetches.items()} == {
        a: got.fetched.get(a, set()) | {got.image[a]} for a in facts.fetches
    }


@pytest.mark.parametrize("name", sorted(CASES))
def test_length_mode_is_exactly_the_calls_played(name):
    src, per, _ = CASES[name]
    ram, pc = image(src, per)
    facts = R.certify([ram], pc, X.VOLATILE, calls=LENGTH)
    same_as(facts, O.played(ram, pc, LENGTH, X.VOLATILE))
    rec = facts.certificates[0]
    assert (rec["form"], rec["calls"], rec["scope"]) == ("played", LENGTH, {"calls": LENGTH})
    assert rec["exact"] == {"claim": "exact", "by": "play", "checked": {"calls": LENGTH}}
    assert facts.proven == {pc: "certificate"} and facts.assumed == R.ASSUMED


#: The refused routines whose volatile loads decide no address or transfer (docs/facts.md#inputs).
INPUTS = {"reads-back", "reads-io"}


@pytest.mark.parametrize("name", sorted(REFUSED.keys() - INPUTS) + ["late-io"])
def test_length_mode_refuses_a_deciding_volatile_load_or_a_stall(name):
    ram, pc = image(*{**REFUSED, "late-io": EITHER["late-io"][:2]}[name])
    with pytest.raises(R.Unproven):
        R.certify([ram], pc, X.VOLATILE, calls=LENGTH)


@pytest.mark.parametrize("name", sorted(INPUTS))
def test_length_mode_takes_a_volatile_load_that_decides_nothing(name):
    ram, pc = image(*REFUSED[name])
    facts = R.certify([ram], pc, X.VOLATILE, calls=LENGTH)
    got = O.played(ram, pc, LENGTH, X.VOLATILE)
    assert (facts.accesses, facts.edges) == (got.accesses, got.edges)


def test_length_mode_takes_a_count_per_state_and_joins_them():
    """Two start states of PEER, each played its own count, join as the forever join does."""
    one, pc = image(X.PEER, (7, 11))
    two = bytearray(one)
    two[0x20] ^= 1
    two = bytes(two)
    facts = R.certify([one, two], pc, X.VOLATILE, calls=[40, 90])
    assert [c["calls"] for c in facts.certificates] == [40, 90]
    a = R.certify([one], pc, X.VOLATILE, calls=40)
    b = R.certify([two], pc, X.VOLATILE, calls=90)
    assert facts.accesses == F.union(a, b).accesses
    assert facts.states == (a.states[0], b.states[0])
    for at, values in facts.cells.items():
        assert set(values) == set(a.cells.get(at, (one[at],))) | set(b.cells.get(at, (two[at],)))
    with pytest.raises(ValueError):
        R.certify([one, two], pc, X.VOLATILE, calls=[40])


def test_a_state_with_no_count_is_certified_for_every_call_and_joined():
    """Two start states of PEER, one played 40 calls and one certified forever, join as the
    two certified alone do; facts.certify takes the same counts."""
    one, pc = image(X.PEER, (7, 11))
    two = bytearray(one)
    two[0x20] ^= 1
    two = bytes(two)
    both = R.certify([one, two], pc, X.VOLATILE, calls=[40, None])
    a = R.certify([one], pc, X.VOLATILE, calls=40)
    b = R.certify([two], pc, X.VOLATILE)
    assert [c["scope"] for c in both.certificates] == [{"calls": 40}, {"calls": None}]
    joined = F.joined([a, b], [one, two])
    for field in ("accesses", "edges", "states", "slots", "bases", "cells", "fetches", "scratch"):
        assert getattr(both, field) == getattr(joined, field), field
    assert F.certify([one, two], pc, X.VOLATILE, calls=[40, None]).cells == both.cells


def test_every_call_claimed_is_one_thing_however_it_is_asked_for():
    """No count, a list of None and facts.certify with either give equal facts."""
    one, pc = image(X.PEER, (7, 11))
    two = bytearray(one)
    two[0x20] ^= 1
    states = [one, bytes(two)]
    got = [
        R.certify(states, pc, X.VOLATILE),
        R.certify(states, pc, X.VOLATILE, calls=[None, None]),
        F.certify(states, pc, X.VOLATILE, values=True),
        F.certify(states, pc, X.VOLATILE, values=True, calls=[None, None]),
    ]
    for field in ("accesses", "edges", "states", "slots", "bases", "cells", "fetches", "scratch"):
        assert all(getattr(g, field) == getattr(got[0], field) for g in got), field
