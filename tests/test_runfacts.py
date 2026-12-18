"""The certified run facts of an entry (:func:`awhbitahl.runfacts.certify`): slots, bases,
the values of cells and of patched code, and scratch bytes."""

import progs as W
import pytest
import test_segments as G

from awhbitahl import certificate as V
from awhbitahl import facts as F
from awhbitahl import runfacts

#: Play steps a counter through a table (an indexed read), a pointer's table (an indirect read
#: through $FB) and a patched jump's table, tests a flag it stores the value it holds, and
#: stores a byte before loading it.
VALUED = """
play:   LDA flag
        BNE skip
        LDX cur
rd:     LDA tab,X
        STA tmp
        LDA ptrs,X
        STA $FB
        LDA #hi(tab)
        STA $FC
        LDY #$01
ind:    LDA ($FB),Y
        ORA tmp
        STA $C010
        LDA jlo,X
        STA jmp+1
        LDA #$00
        STA flag
        INX
        CPX #$04
        BNE keep
        LDX #$00
keep:   STX cur
skip:   RTS
jmp:    JMP j0
j0:     RTS
j1:     RTS
cur:    .byte 0
flag:   .byte 0
tmp:    .byte 0
tab:    .byte 1,2,3,4,5
ptrs:   .byte lo(tab),lo(tab)+1,lo(tab)+2,lo(tab)+3
jlo:    .byte lo(j0),lo(j1),lo(j0),lo(j1)
end:
"""
#: :data:`VALUED` jumping through the patched operand.
VALUED_JUMP = VALUED.replace("keep:   STX cur\n", "keep:   STX cur\n        JSR jmp\n")


def valued_facts(src=VALUED_JUMP):
    """``(facts, labels)`` of ``src`` at $1000, play certified from the image."""
    img, labels = W.assemble(src, 0x1000)
    return runfacts.certify([bytes(img)], labels["play"], [W.IO]), labels


@pytest.fixture(name="certified")
def _certified(monkeypatch):
    """No call is run for a whole state's repeat: every state takes its certificate."""
    monkeypatch.setattr(runfacts, "CLOSURE", 0)


@pytest.fixture(name="route", params=["closure", "certificate"])
def _route(request, monkeypatch):
    """The route the states take: their closure, or with no call run for it their certificate."""
    if request.param == "certificate":
        monkeypatch.setattr(runfacts, "CLOSURE", 0)
    return request.param


def test_certified_slots_and_bases_place_each_access(route):
    """An indexed read's slot is the table's four entries, each formed from the operand and
    ``X``; an indirect read's data slot comes after its pointer's two bytes, formed from each
    pointer word and ``Y``; the states' own slots join to them."""
    facts, labels = valued_facts()
    tab, rd, ind = labels["tab"], labels["rd"], labels["ind"]
    assert facts.slots[(rd, False, 0)] == frozenset(range(tab, tab + 4))
    assert facts.bases[(rd, False, 0)] == frozenset((tab, x) for x in range(4))
    assert facts.slots[(ind, False, 0)] == frozenset({0xFB})
    assert facts.slots[(ind, False, 1)] == frozenset({0xFC})
    assert facts.slots[(ind, False, 2)] == frozenset(range(tab + 1, tab + 5))
    assert facts.bases[(ind, False, 2)] == frozenset((tab + k, 1) for k in range(4))
    assert facts.state_slots == (facts.slots,) and facts.state_bases == (facts.bases,)
    assert [r["form"] for r in facts.certificates] == [route]


def test_certified_values_bound_the_feeds_cells_and_the_patched_code(route):
    """The counter holds its four values and the flag only the one it is stored; the patched
    jump's operand held the targets' low bytes when fetched; the bytes stored before they are
    loaded (the pointer's and the scratch byte) are scratch, the counter and the flag are not."""
    facts, labels = valued_facts()
    assert facts.cells[labels["cur"]] == (0, 1, 2, 3)
    assert facts.cells[labels["flag"]] == (0,)
    lo = labels["jmp"] + 1
    assert facts.fetches == {lo: tuple(sorted({labels["j0"] & 0xFF, labels["j1"] & 0xFF}))}
    assert facts.scratch == {labels["tmp"], 0xFB, 0xFC}
    rec = facts.certificates[0]
    assert rec["fetches"] == 1 and rec["fetches_open"] == [] and rec["slots_open"] == []
    assert rec["form"] == route


@pytest.mark.usefixtures("certified")
def test_a_byte_steering_nothing_is_no_cell():
    """The scratch byte's value steers no address nor transfer: the certificate does not bound
    its values, so it is no cell; never jumped through, the patched operand is no fetch."""
    facts, labels = valued_facts(VALUED)
    assert labels["tmp"] not in facts.cells and labels["flag"] in facts.cells
    assert not facts.fetches
    assert facts.certificates[0]["cells_open"] >= 1


#: Play reads through a counter that steps through every byte value.
EVERY = """
play:   LDX cnt
        LDA play,X
        STA $C010
        INC cnt
        RTS
cnt:    .byte 0
"""


@pytest.mark.usefixtures("route")
def test_a_cell_that_may_hold_every_value_is_open():
    """A counter indexing a read takes all 256 values: it bounds nothing, so it is open, not
    a cell of 256 values."""
    facts, labels = valued_facts(EVERY)
    assert labels["cnt"] not in facts.cells
    assert facts.slots[(labels["play"] + 3, False, 0)] == frozenset(
        range(labels["play"], labels["play"] + 256)
    )
    assert facts.certificates[0]["cells_open"] >= 1
    placed = ({}, {}, set())
    got = runfacts.Valued(placed, ({1: tuple(range(256)), 2: (0, 1)}, {3}), ({}, set()), (), ())
    assert got.cells == {2: (0, 1)} and got.cells_open == {1, 3}


#: Play patches a ``NOP`` into ``BIT abs`` before running it and reads the patched form's
#: operand low byte, an operand byte of the image's one-byte form's successor.
WIDENED = """
play:   LDA #$2C
        STA smc
        LDA smc+1
        STA $C010
smc:    NOP
        .byte $00,$20
        RTS
"""


@pytest.mark.usefixtures("route")
def test_a_patched_opcode_counts_its_longer_forms_operands_as_code():
    """The fetches hold ``BIT abs`` and the image's ``NOP`` at the patched cell: the run
    instruction's operand bytes are code, so the operand read is no song data."""
    facts, labels = valued_facts(WIDENED)
    smc = labels["smc"]
    assert set(facts.fetches[smc]) == {0x2C, 0xEA}
    image = bytes(W.assemble(WIDENED, 0x1000)[0])
    loaded, stored, code = F.footprint(facts, image)
    assert loaded[smc + 1] and stored[smc] and not stored[smc + 1 : smc + 3].any()
    assert code[smc : smc + 3].all() and not code[smc + 4]
    assert not F.song_data(facts, image)[smc + 1]
    bare = F.Facts(facts.accesses, facts.executed)
    assert not F.footprint(bare, image)[2][smc + 1 : smc + 3].any()
    assert F.song_data(bare, image)[smc + 1]


def test_the_whole_states_repeat_bounds_every_stored_byte():
    """The fifth call leaves the state the first left, so five calls hold every call: the
    scratch byte, which steers nothing and no certificate bounds, holds the table's entries
    or its start value, and no cell is open."""
    facts, labels = valued_facts(VALUED)
    rec = facts.certificates[0]
    assert rec["form"] == "closure" and rec["calls"] == 5 and rec["ok"]
    assert rec["cells_open"] == 0 and rec["slots_open"] == []
    assert "claim" not in rec and "sandwich" not in rec
    assert facts.cells[labels["tmp"]] == (0, 1, 2, 3, 4)
    assert facts.cells[labels["cur"]] == (0, 1, 2, 3)
    assert not facts.fetches


#: Play steps a table index of period four where ``run`` holds zero, else only after a
#: 16-bit counter that steers one branch wraps its low byte.
COUNTED = """
play:   LDA run
        BEQ step
        INC cnt
        BNE skip
        INC cnt+1
step:   LDX cur
        LDA tab,X
        STA $C010
        INX
        CPX #$04
        BNE keep
        LDX #$00
keep:   STX cur
skip:   RTS
run:    .byte 0
cnt:    .byte 0,0
cur:    .byte 0
tab:    .byte 1,2,3,4
"""
#: The :class:`~awhbitahl.facts.Facts` fields both routes give alike.
ALIKE = ("accesses", "executed", "edges", "states", "slots", "bases", "scratch", "fetches")


def alike(shut, cert):
    """Facts ``shut`` proven by closures hold what ``cert``, certified, hold, and every data
    byte ``cert`` bounds within its values there."""
    for name in ALIKE:
        assert getattr(shut, name) == getattr(cert, name), name
    assert all(set(shut.cells[a]) <= set(v) for a, v in cert.cells.items())
    assert set(shut.cells) > set(cert.cells) or shut.cells == cert.cells


def counted(run):
    """``(state, labels)`` of :data:`COUNTED` with ``run`` in its switch."""
    img, labels = W.assemble(COUNTED, 0x1000)
    img[labels["run"]] = run
    return bytes(img), labels


@pytest.mark.parametrize("src", [VALUED, VALUED_JUMP, EVERY, WIDENED, COUNTED])
def test_the_closure_gives_the_certificates_accesses_and_edges(src, monkeypatch):
    """Each state closes within the calls allowed; with none allowed it is certified, and
    both proofs give the same facts but the data bytes only the closure bounds."""
    shut, labels = valued_facts(src)
    monkeypatch.setattr(runfacts, "CLOSURE", 0)
    cert = valued_facts(src)[0]
    assert shut.certificates[0]["form"] == "closure" and shut.certificates[0]["feed"] == 0
    assert cert.certificates[0]["form"] == "certificate"
    assert shut.proven == cert.proven == {labels["play"]: "certificate"}
    alike(shut, cert)


def test_a_state_still_open_within_the_calls_allowed_is_certified(monkeypatch):
    """The counting state repeats 2^16 calls after its first step, at 256: allowed them it
    closes, allowed 1000 it stays open and its certificate gives the same accesses and edges.
    The state that does not count closes within either, so the two are proven both ways."""
    play = counted(1)[1]["play"]
    states = [counted(1)[0], counted(0)[0]]
    shut = runfacts.certify(states, play, [W.IO])
    assert [r["form"] for r in shut.certificates] == ["closure", "closure"]
    assert [r["calls"] for r in shut.certificates] == [(1 << 16) + 256, 5]
    monkeypatch.setattr(runfacts, "CLOSURE", 1000)
    mixed = runfacts.certify(states, play, [W.IO])
    assert [r["form"] for r in mixed.certificates] == ["certificate", "closure"]
    assert mixed.certificates[0]["feed"] and mixed.certificates[0]["calls"] < 1 << 16
    alike(shut, mixed)


def test_the_calls_allowed_a_closure_are_within_the_limit(monkeypatch):
    """A limit below the calls to the state's repeat leaves the closure open as it leaves the
    certificate without a cover point."""
    state, labels = counted(1)
    seen = []
    closure = F.closure
    monkeypatch.setattr(
        F, "closure", lambda *a, **kw: seen.append(kw["limit"]) or closure(*a, **kw)
    )
    with pytest.raises(runfacts.Unproven):
        runfacts.certify([state], labels["play"], [W.IO], limit=16)
    assert seen == [16]


@pytest.mark.parametrize("composed_first,form", [(True, "composed"), (False, "certificate")])
def test_a_certificate_of_either_form_gives_the_closures_facts(composed_first, form, monkeypatch):
    """Two voices' calls close whole; with no call allowed for that they are certified, by
    units composed or jointly, and either certificate gives the closure's facts."""
    ram, _ = G.image(G.LEANS, 7, 11)
    shut = runfacts.certify([bytes(ram)], G.PLAY, ())
    assert shut.certificates[0]["form"] == "closure"
    monkeypatch.setattr(V, "COMPOSED_FIRST", composed_first)
    monkeypatch.setattr(runfacts, "CLOSURE", 0)
    cert = runfacts.certify([bytes(ram)], G.PLAY, ())
    assert cert.certificates[0]["form"] == form
    alike(shut, cert)


def test_a_state_no_route_proves_raises_the_one_unproven():
    """A table in a volatile range is loaded: the closure stays open, the certificate takes
    the range to hold no state, and the refusal is the one :mod:`awhbitahl.facts` raises."""
    img, labels = W.assemble(VALUED, 0x1000)
    assert runfacts.Unproven is F.Unproven
    with pytest.raises(F.Unproven, match="play at \\$1000"):
        runfacts.certify([bytes(img)], labels["play"], [(labels["tab"], labels["tab"] + 5)])
