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
def test_the_facts_are_the_routes_but_cells_they_leave_open_that_play_binds(name):
    """Every fact the routes certify, and beside them only cells they leave open, each
    holding the values playing the calls stores there."""
    facts, ram, pc = certified(name)
    diff = F.diff(R.certify([ram], pc, X.VOLATILE), facts)
    added = diff.pop("cell", {"added": [], "removed": []})
    assert not diff and not added["removed"]
    played = O.played(ram, pc, T.CASES[name][2] or max(1 << 13, facts.certificates[0]["calls"]))
    for a, v in added["added"]:
        assert v in played.stored[a], f"${a:04X} {v}"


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
