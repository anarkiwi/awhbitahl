"""awhbitahl.planned: every call's facts from one observed run and the proof its model
chooses, against play (:mod:`oracle`) and the routes; each proof's work in counts."""

import fixtures as X
import oracle as O
import pytest
import test_oracle as T

from awhbitahl import facts as F
from awhbitahl import planned as P
from awhbitahl import runfacts as R


def certified(name):
    """``(facts, ram, pc)`` of case ``name`` of :data:`test_oracle.CASES` certified."""
    src, per, _ = T.CASES[name]
    ram, pc = T.image(src, per)
    return P.certify([ram], pc, X.VOLATILE), ram, pc


@pytest.mark.parametrize("name", sorted(T.CASES))
def test_the_facts_are_what_playing_the_calls_shows(name):
    facts, ram, pc = certified(name)
    rec = facts.certificates[0]
    assert rec["exact"]["claim"] == "exact" and rec["exact"]["by"] in F.EXACT_BY
    T.same_as_played(facts, ram, pc, T.CASES[name][2] or max(1 << 13, rec["calls"]))


@pytest.mark.parametrize("name", sorted(T.CASES))
def test_the_facts_are_the_routes_but_cells_whose_values_only_play_makes(name):
    """Every fact the routes certify but the cells with bits no proof needs, which are open
    and say so; beside them only cells the routes leave open; every value given one that
    playing the calls stores or fetches there."""
    facts, ram, pc = certified(name)
    rec = facts.certificates[0]
    unneeded = set(rec["open"].get("unneeded bits", ()))
    assert not unneeded & (set(facts.cells) | set(facts.fetches))
    diff = F.diff(R.certify([ram], pc, X.VOLATILE), facts)
    cells = diff.pop("cell", {"added": [], "removed": []})
    assert not diff and {a for a, _ in cells["removed"]} <= unneeded
    played = O.played(ram, pc, T.CASES[name][2] or max(1 << 13, rec["calls"]))
    for a, values in facts.cells.items():
        assert set(values) <= played.stored.get(a, set()) | {ram[a]}, f"${a:04X}"
    for a, values in facts.fetches.items():
        assert set(values) <= played.fetched.get(a, set()) | {ram[a]}, f"${a:04X}"


@pytest.mark.parametrize("name", ["long", "phased"])
def test_a_cell_with_bits_no_proof_needs_is_open_not_widened(name):
    """Under taint, a cell only some of whose bits decide anything holds no values."""
    facts, _, _ = certified(name)
    unneeded = facts.certificates[0]["open"]["unneeded bits"]
    assert unneeded and not set(unneeded) & (set(facts.cells) | set(facts.fetches))


@pytest.mark.parametrize("name", sorted(T.REFUSED) + ["late-io"])
def test_a_volatile_load_or_a_stall_is_refused(name):
    ram, pc = T.image(*{**T.REFUSED, "late-io": T.EITHER["late-io"][:2]}[name])
    with pytest.raises(P.Unproven):
        P.certify([ram], pc, X.VOLATILE)


#: Per case: kind, the calls to the claim, those observed, situations per closed unit and
#: the check that makes it exact.
COUNTS = {
    "short": ("whole state repeats", 4, 1 << 12, [], "determinism"),
    "peer": ("whole state repeats", 142, 1 << 12, [], "determinism"),
    "voices": ("units apart, each repeating", 1 << 12, 1 << 12, [], "taint"),
    "peer-long": ("units linked", 1 << 12, 1 << 12, [23707, 23707], "sandwich"),
    "mini": ("units linked", 1 << 12, 1 << 16, [1 << 16, 268], "sandwich"),
}


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_each_proof_s_work_in_counts(name):
    """One observation, never replayed; each closed unit closed once, nothing discarded and
    no refinement."""
    kind, calls, observed, closures, by = COUNTS[name]
    rec = certified(name)[0].certificates[0]
    assert (rec["kind"], rec["calls"], rec["exact"]["by"]) == (kind, calls, by)
    cost = rec["cost"]
    assert cost["passes"] == [{"by": "observation", "calls": observed}]
    assert [c["situations"] for c in rec["model"]["closures"]] == closures
    assert cost["situations"] == sum(closures) and rec["closed"] == bool(closures)
    assert cost["discarded"] == {"situations": 0} and cost["refined"] == {}
    assert rec["exact"]["checked"]["prefix_calls"] == observed
    assert rec["form"] == P.FORMS[kind] and rec["scope"] == {"calls": None}


def test_two_certifications_give_equal_records():
    one, two = (certified("mini")[0].certificates[0] for _ in range(2))
    assert one == two


#: The fields every mode gives a start state, compared between modes.
FIELDS = ("accesses", "executed", "edges", "slots", "bases", "cells", "fetches", "scratch")


@pytest.mark.parametrize("name", sorted(T.CASES))
def test_a_whole_state_repeat_s_facts_are_those_of_the_calls_to_it(name):
    """Proven by every byte repeating, a state's facts are length mode's of the calls to the
    repeat, field for field: one set of cells in both modes."""
    facts, ram, pc = certified(name)
    rec = facts.certificates[0]
    if rec["exact"]["by"] != "determinism":
        pytest.skip(f"proven by {rec['exact']['by']}")
    played = R.certify([ram], pc, X.VOLATILE, calls=rec["calls"])
    for field in FIELDS:
        assert getattr(facts, field) == getattr(played, field), field
