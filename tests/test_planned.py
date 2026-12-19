"""awhbitahl.planned: every call's facts from one observed run and the proof its model
chooses, against play (:mod:`oracle`) and the routes; each proof's work in counts."""

import fixtures as X
import oracle as O
import progs as W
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
    "short": ("whole state repeats", 5, 6, [], "determinism"),
    "peer": ("whole state repeats", 142, 143, [], "determinism"),
    "voices": ("units apart, each repeating", 1 << 12, 1 << 12, [], "taint"),
    "peer-long": ("units linked", 1 << 12, 1 << 12, [23707, 23707], "sandwich"),
    "mini": ("units linked", 1 << 12, 1 << 16, [1 << 16, 268], "sandwich"),
}


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_each_proof_s_work_in_counts(name):
    """One observation, never replayed, ended at the call after a whole state's repeat; each
    closed unit closed once, nothing discarded and no refinement."""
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


#: Calls of play past every period the closed routines below hold.
LONG = (1 << 16) + 4096


def closed_units(src):
    """``(model, closures)`` of ``src`` observed and its units closed."""
    ram, pc = T.image(src, None)
    seen = P.Watched(ram, pc, X.VOLATILE).run(P.FIRST)
    out = P.model(seen)
    return out, [c for c in P.prove(seen, out) if c]


@pytest.mark.parametrize("name", ["TWINS_SLOW", "TWINS_FETCH_SLOW"])
def test_a_closure_s_checks_hold_on_the_situations_the_calls_reach(name):
    """Situations no call reaches may fail a check, run classes and fetch values of their
    own: the facts are those of the calls alone, exact by congruence."""
    ram, pc = T.image(getattr(X, name), None)
    facts = P.certify([ram], pc, X.VOLATILE)
    assert facts.certificates[0]["exact"]["by"] == "congruence"
    T.same_as_played(facts, ram, pc, LONG)


def test_a_check_failing_on_the_walk_refuses():
    _, closed = closed_units(X.TWINS_SLOW)
    assert closed[-1]["refused"] and closed[-1]["pruned"]


@pytest.mark.parametrize(
    "name, failed",
    [("READS_LATE", "read: a run of segment 2 reads before writing"), ("HELD_LATE", "held: ")],
    ids=["reads outside its state", "a boundary constant broken"],
)
def test_a_closed_unit_s_run_that_breaks_its_plan_is_refused_by_name(name, failed):
    ram, pc = T.image(getattr(X, name), None)
    with pytest.raises(P.Unproven, match=failed):
        P.certify([ram], pc, X.VOLATILE)


def test_a_free_link_s_strays_close_its_reader_again_once():
    ram, pc = T.image(X.STRAYS, None)
    facts = P.certify([ram], pc, X.VOLATILE)
    cost = facts.certificates[0]["cost"]
    assert cost["refined"] == {"link values": 1} and cost["discarded"] == {"situations": 134}
    T.same_as_played(facts, ram, pc, LONG)


def test_a_core_cell_refused_moves_to_the_rest():
    """``d`` stops toggling past the calls observed: refused in the core, it is moved to the
    rest; the closure then holds pairings of ``d`` and the link no call makes, so the facts
    are refused, not claimed."""
    _, closed = closed_units(X.CORE_LATE)
    assert [c["refined"] for c in closed] == [[], ["core"]]
    ram, pc = T.image(X.CORE_LATE, None)
    with pytest.raises(P.Unproven, match="still lack what its closed units hold"):
        P.certify([ram], pc, X.VOLATILE)


def test_a_link_first_read_late_is_exact():
    ram, pc = T.image(X.LATE_LINK, None)
    T.same_as_played(P.certify([ram], pc, X.VOLATILE), ram, pc, LONG)


def test_a_closure_past_its_ceiling_is_refused(monkeypatch):
    monkeypatch.setattr(P, "SITUATIONS", 100)
    ram, pc = T.image(X.MINI, None)
    with pytest.raises(P.Unproven, match="ceiling: more than 100 situations"):
        P.certify([ram], pc, X.VOLATILE)


def test_a_closure_with_no_walk_holds_every_situation_to_its_checks(monkeypatch):
    """With more phases to walk than :data:`~awhbitahl.planned.WITNESSES`, no situation is
    known unreached, and one a check refuses refuses the closure."""
    monkeypatch.setattr(P, "WITNESSES", 64)
    ram, pc = T.image(X.TWINS_SLOW, None)
    with pytest.raises(P.Unproven, match="write: a run of segment 4 writes 0xb406"):
        P.certify([ram], pc, X.VOLATILE)


def test_a_self_modified_opcode_is_needed_whole_and_given():
    """Which instruction runs is decided by every bit of its opcode: the byte is keyed whole,
    holds both opcodes stored there and is never left open."""
    ram, pc = T.image(X.SELF_OPCODE, None)
    seen = P.Watched(ram, pc, X.VOLATILE).run(P.FIRST)
    op = next(iter(P._opcodes(seen)))  # pylint: disable=protected-access
    assert P.model(seen).masks[op] == 0xFF
    facts = P.certify([ram], pc, X.VOLATILE)
    assert facts.cells[op] == facts.fetches[op] == (0xA0, 0xA9)
    assert op not in facts.certificates[0]["open"].get("unneeded bits", ())
    T.same_as_played(facts, ram, pc, 1 << 14)


def test_an_immediate_operand_gets_only_the_bits_the_taint_gives():
    """HIGH_OPERAND's operand byte is stored and fetched, never decides anything: it is
    open, not claimed, and every value given is played."""
    ram, pc = T.image(X.HIGH_OPERAND, None)
    facts = P.certify([ram], pc, X.VOLATILE)
    played = O.played(ram, pc, LONG)
    operand = [a for a, v in played.fetched.items() if len(v) == 0x100]
    assert operand and not set(operand) & set(facts.fetches)
    rec = facts.certificates[0]
    assert rec["exact"]["by"] == "taint" and set(operand) <= set(rec["open"]["fetched as data"])


def test_an_immediate_operand_holds_its_values_where_every_byte_repeats():
    """Where the whole state repeats by determinism, an operand byte stored and fetched holds
    every value the calls give it."""
    src = """
    inc n
    lda n
    and #3
    sta n
    sta imm+1
imm lda #0
    sta $b407
    rts
n !byte 0
"""
    ram, pc = T.image(src, None)
    facts = P.certify([ram], pc, X.VOLATILE)
    rec = facts.certificates[0]
    assert rec["exact"]["by"] == "determinism" and rec["open"] == {}
    assert (0, 1, 2, 3) in facts.fetches.values()
    T.same_as_played(facts, ram, pc, 64)


def test_a_state_hash_that_meets_a_different_state_is_rejected_and_observing_goes_on(monkeypatch):
    """With every state hashed alike each hint is wrong but the one the columns confirm: the
    facts are those of the true hashes, the wrong hints counted."""
    ram, pc = T.image(X.PEER, (7, 11))
    want = P.certify([ram], pc, X.VOLATILE)
    made = P.Watched.__init__

    def colliding(self, *args, **kwargs):
        made(self, *args, **kwargs)
        self.obs.hint_from(0, 0)

    monkeypatch.setattr(P.Watched, "__init__", colliding)
    got = P.certify([ram], pc, X.VOLATILE)
    assert got.certificates[0]["cost"]["hints"]["rejected"] > 0
    assert want.certificates[0]["cost"]["hints"]["rejected"] == 0
    for field in ("accesses", "edges", "slots", "bases", "cells", "fetches", "scratch"):
        assert getattr(got, field) == getattr(want, field), field


def test_a_later_repeat_proves_the_facts_the_first_repeat_gives():
    """SHORT's state first repeats at call 4, the repeat proven is at call 5: playing the
    calls to either gives the facts certified."""
    facts, ram, pc = certified("short")
    rec = facts.certificates[0]
    assert rec["calls"] == 5
    for calls in (4, rec["calls"]):
        played = R.certify([ram], pc, X.VOLATILE, calls=calls)
        for field in FIELDS:
            assert getattr(played, field) == getattr(facts, field), (calls, field)


#: A 16-bit counter: ``hi`` steers nothing, ``lo`` repeats every 256 calls.
COUNTER = """
play:   INC lo
        BNE done
        INC hi
done:   RTS
lo:     .byte 0
hi:     .byte 0
"""


def counter():
    """``(ram, labels)`` of :data:`COUNTER` at :data:`fixtures.PLAY`."""
    img, labels = W.assemble(COUNTER, X.PLAY)
    return bytes(img), labels


def test_a_limit_below_the_first_window_bounds_the_calls_observed():
    """No more calls are observed than ``limit``: within 100 the low byte never repeats, so
    the entry is refused; within 300 its needed state repeats and is proven from 300 calls."""
    ram, labels = counter()
    pc = labels["play"]
    with pytest.raises(P.Unproven, match="within 100 calls: no repeat"):
        R.certify([ram], pc, X.VOLATILE, limit=100)
    rec = R.certify([ram], pc, X.VOLATILE, limit=300).certificates[0]
    assert rec["cost"]["calls"] <= 300 and rec["exact"]["checked"]["prefix_calls"] <= 300


def test_the_kind_says_which_state_repeats():
    """Only the needed bits of the counter repeat (``hi`` does not within 65,536 calls), so
    the kind is the needed state's, by taint; a state whose every byte repeats is whole."""
    ram, labels = counter()
    rec = R.certify([ram], labels["play"], X.VOLATILE).certificates[0]
    assert (rec["kind"], rec["form"], rec["exact"]["by"]) == (
        "needed state repeats",
        "certificate",
        "taint",
    )
    assert rec["open"]["no bit needed"] == [labels["hi"]]
    ram, pc = X.short()
    assert R.certify([ram], pc, X.VOLATILE).certificates[0]["kind"] == "whole state repeats"


def test_every_value_of_a_links_needed_bits_holds_each_pattern_once_more():
    """Widening keeps the values held and adds one value per pattern of the needed bits
    none of them holds."""
    assert P._every([1, 3], 0x03) == [0, 1, 2, 3]
    assert P._every([5], 0x01) == [0, 5]
    assert P._every([0, 7], 0x00) == [0, 7]
    assert len(P._every([9], 0xFF)) == 256


def test_a_unit_counting_through_its_own_free_link_is_closed_over_it_once(monkeypatch):
    """A unit whose runs leave its link's value plus one gains one stray per closure; the
    link is widened to every value of its needed bits at the first, so it is closed twice,
    not once per value."""
    unit = P.Unit((0,), {}, ((0, 0x40, 0xFF),), kind="close")
    out = P.Model(16, None)
    out.units, out.loose = (unit,), {0x40: [0, 1, 2]}
    rounds = []

    def closed(_seen, model, _k):
        held = model.loose[0x40]
        rounds.append(len(held))
        strays = [(0x40, max(held) + 1)] if max(held) < 255 else []
        return {"situations": len(held), "strays": strays, "refined": [], "superseded": 0}

    monkeypatch.setattr(P, "_closed", closed)
    got = P.prove(None, out)
    assert rounds == [3, 256] and out.loose[0x40] == list(range(256))
    assert got[0]["refined"] == ["link values"] and got[0]["superseded"] == 3
