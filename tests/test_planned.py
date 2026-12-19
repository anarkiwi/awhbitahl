"""awhbitahl.planned: every call's facts from one observed run and the proof its model
chooses, against play (:mod:`oracle`) and the routes; each proof's work in counts."""

import fixtures as X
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


#: Per case, the cells the routes leave open that a stored code byte fetched other than as an
#: address puts in the feed, each bound to the values the calls store there.
KEYED = {"patches": {0x100C}}


@pytest.mark.parametrize("name", sorted(T.CASES))
def test_the_facts_are_those_the_routes_certify(name):
    """The same facts, but cells the routes leave open where a fetched code byte is keyed."""
    facts, ram, pc = certified(name)
    diff = F.diff(R.certify([ram], pc, X.VOLATILE), facts)
    added = {a for a, _ in diff.pop("cell", {}).get("added", ())}
    assert not diff and added == KEYED.get(name, set())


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
