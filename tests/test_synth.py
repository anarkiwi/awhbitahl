"""Synthetic facts (:func:`awhbitahl.synth.synth`) of small certified programs: each frontier
side closed by a run that changes only the bits it needs, proven unreachable, needing an
address no state reads, or reached only in a later frontier."""

import dataclasses
import importlib
import json
import pathlib
import pickle

import fixtures as X
import numpy as np
import progs as W
import pytest

from awhbitahl import facts as F
from awhbitahl import planned, synth, synthcopies, synthdomain, synthexplain, synthmemo
from awhbitahl.native import Engine, Situations
from awhbitahl.provenance import State

#: A song-data arm: the table's entries never set bit 7, which the store's arm needs.
SONG_DATA = """
play:   LDX cur
rd:     LDA tab,X
        AND #$80
br:     BEQ skip
arm:    STA $C000
skip:   INX
        CPX #$03
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
tab:    .byte 1,2,3
"""
#: A stored-byte arm: play stores the mode a table entry, always zero here.
STORED = """
play:   LDA mode
br:     BEQ zero
arm:    STA $C001
zero:   LDX cur
        LDA tab,X
        STA mode
        INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
mode:   .byte 0
tab:    .byte 0,0
"""
#: A masked store: the flag is only ever stored with bits 7 and 6 clear.
MASKED = """
play:   BIT flag
br:     BVS arm
        LDX cur
        LDA tab,X
        AND #$3F
        STA flag
        INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
arm:    STA $C002
        RTS
cur:    .byte 0
flag:   .byte 0
tab:    .byte $C1,$C2
"""
#: An arm that reads a byte no song reads, constant across one state, not across two.
UNREAD = """
play:   LDX cur
        LDA tab,X
br:     BEQ skip
arm:    LDA other
        STA $C000
skip:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
tab:    .byte 0,0
other:  .byte 7
"""
#: An inner arm only the outer arm reaches; the songs read the inner table elsewhere.
NESTED = """
play:   LDX cur
        LDA inner,X
        STA $C001
        LDA outer,X
br:     BEQ skip
        LDA inner,X
in:     BEQ skip
arm:    STA $C000
skip:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
outer:  .byte 0,0
inner:  .byte 0,0
"""


def synthesized(src):
    """``(got, labels)``: the synthetic facts of ``src`` at $1000, play certified from the
    image."""
    img, labels = W.assemble(src, 0x1000)
    states = [bytes(img)]
    facts = planned.certify(states, labels["play"], [W.IO])
    return synth.synth(states, labels["play"], [W.IO], facts, quiet=True), labels


def side(got, branch, target):
    return next(s for s in got.sides if (s.branch, s.target) == (branch, target))


def test_song_data_arm_closed_by_its_needed_bit():
    """The arm needs bit 7 of the entry its call reads: one run sets that bit alone of one
    table entry, and its certified orbit gives the arm as synthetic code."""
    got, labels = synthesized(SONG_DATA)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "closed"
    (run,) = got.runs
    ((addr, mask, value),) = run.changed
    assert labels["tab"] <= addr < labels["tab"] + 3 and mask == 0x80
    assert value == (addr - labels["tab"] + 1) | 0x80
    assert got.provenance("executed", labels["arm"]) == "synthetic"
    assert got.provenance("executed", labels["br"]) == "song"
    assert got.provenance("executed", 0x0000) is None
    assert got.provenance("accesses", ((labels["arm"], True), 0xC000)) == "synthetic"
    assert isinstance(got.facts, F.Facts) and got.facts.states == () and got.facts.state_slots == ()
    assert got.facts.proven == {labels["play"]: "synthetic"}
    assert got.facts.certificates[0]["how"] == "synthetic"
    assert synth.report(got)["counts"] == {"closed": 1, "unreachable": 0, "unread": 0, "open": 0}


def test_stored_byte_arm_closed_within_its_stored_values():
    """The mode is stored from a table, so it may hold any value: setting one bit of it
    takes the arm, and the next call stores it back."""
    got, labels = synthesized(STORED)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "closed"
    ((addr, _, value),) = got.runs[0].changed
    assert addr == labels["mode"] and value
    assert got.facts.edges >= {(labels["br"], labels["arm"])}


def test_masked_store_arm_is_unreachable_and_never_run():
    """``BIT flag; BVS`` where every store of the flag clears bit 6: proven unreachable from the
    stored bits, with no run made."""
    got, labels = synthesized(MASKED)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "unreachable" and "V" in s.why
    assert not got.runs and got.facts.executed == frozenset()


def test_arm_reading_a_constant_byte_no_song_reads_is_closed():
    """The arm reads a byte no song reads, which every state holds alike and play never
    stores: the run reading it is accepted, its read synthetic."""
    got, labels = synthesized(UNREAD)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "closed"
    assert got.provenance("accesses", ((labels["arm"], False), labels["other"])) == "synthetic"


def test_arm_reading_a_byte_the_states_disagree_on_needs_it():
    """Two states' inits leave the byte the arm reads unalike and no song reads it: every
    change that takes the arm reads it, so the side needs it."""
    img, labels = W.assemble(UNREAD, 0x1000)
    other = bytearray(img)
    other[labels["other"]] = 8
    states = [bytes(img), bytes(other)]
    facts = planned.certify(states, labels["play"], [W.IO])
    got = synth.synth(states, labels["play"], [W.IO], facts, quiet=True)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "unread"
    assert f"${labels['other']:04X}" in s.why
    assert not got.runs


def test_fixpoint_closes_the_frontier_the_first_run_opens():
    """The outer arm is closed first; its certified orbit runs the inner branch one way
    only, a second frontier that a run from the synthetic state closes."""
    got, labels = synthesized(NESTED)
    assert side(got, labels["br"], labels["br"] + 2).outcome == "closed"
    inner = side(got, labels["in"], labels["arm"])
    assert inner.outcome == "closed" and "synthetic" in inner.why
    assert got.rounds == 3 and len(got.runs) == 2
    assert got.runs[1].source == ("synthetic", 0)


@pytest.mark.parametrize("src", [SONG_DATA, STORED])
def test_domain_kinds(src):
    """Play's stored bytes are stored, its never-stored table song data, and code fixed: no
    value but its own for code, any for song data."""
    img, labels = W.assemble(src, 0x1000)
    facts = planned.certify([bytes(img)], labels["play"], [W.IO])
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], labels["play"])
    assert dom.kind(labels["cur"]) == "stored"
    assert dom.kind(labels["tab"]) == "song data"
    assert dom.kind(labels["play"]) == "fixed"
    assert dom.values(labels["play"], 0, 0xFF) == []
    assert dom.values(labels["tab"], 1, 0x80) == [0x81]
    assert not dom.holds(labels["play"], 0) and dom.holds(labels["tab"], 0x81)


#: An arm that stores, through an index, a byte no song stores.
STORES = """
play:   LDX cur
        LDA tab,X
br:     BEQ skip
arm:    STA spare,X
skip:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
tab:    .byte 0,0
spare:  .byte 0,0
"""
#: An arm on the register play is entered with, which only ever leaves 0 or 1 in it.
REGISTER = """
play:   CPX #$05
br:     BEQ arm
        LDA cur
        EOR #$01
        STA cur
        TAX
        RTS
arm:    STA $C000
        RTS
cur:    .byte 0
"""
#: An arm on an init-only byte, whose bit 2 no song's init sets.
INIT_ONLY = """
play:   LDA sel
        AND #$04
br:     BNE arm
        LDA cur
        EOR #$01
        STA cur
        RTS
arm:    STA $C000
        RTS
cur:    .byte 0
sel:    .byte 1
"""


def test_an_unrun_arm_storing_a_byte_no_song_reads_is_admitted():
    """The arm no certified call runs stores, through an index, a byte no song stores, reads
    or keeps in an object: the run is admitted, its store named; with no object, voice 0's
    counter is admitted the same way."""
    for got, labels in (synthesized(STORES), voices(lambda lab: [])):
        s = side(got, labels["br"], labels["arm"])
        (run,) = got.runs
        assert s.outcome == "closed" and run.admitted and "admits" in s.why


#: Per-voice counters: the songs only ever step voice 1's, and the arm steps voice 0's
#: through an index.
VOICES = """
play:   LDA sel
br:     BEQ skip
arm:    LDX #$00
st:     STA cnt,X
skip:   INC cnt+1
        RTS
cnt:    .byte 0,0
sel:    .byte 0
"""


def voices(objects):
    """``(got, labels)`` of :data:`VOICES` synthesized with ``objects`` built from its
    labels."""
    img, labels = W.assemble(VOICES, 0x1000)
    states = [bytes(img)]
    facts = planned.certify(states, labels["play"], [W.IO])
    objs = objects(labels)
    got = synth.synth(states, labels["play"], [W.IO], facts, objects=objs, quiet=True)
    return got, labels


def test_arm_storing_another_entry_of_a_stored_object_is_closed():
    """The counters are one object the songs store into: the run storing voice 0's entry is
    accepted, and its store is synthetic."""
    got, labels = voices(lambda lab: [range(lab["cnt"], lab["cnt"] + 2)])
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "closed"
    assert got.provenance("accesses", ((labels["st"], True), labels["cnt"])) == "synthetic"


@pytest.mark.parametrize(
    "objects",
    [
        lambda lab: [range(lab["cnt"], lab["cnt"] + 1)],
        lambda lab: [range(lab["cnt"], lab["cnt"] + 1), [lab["cnt"] + 1, lab["sel"]]],
    ],
    ids=["unstored-object", "other-object"],
)
def test_arm_storing_an_object_no_song_stores_into_stays_open(objects):
    """Voice 0's counter alone as an object is no object the songs store into: the run is
    refused."""
    got, labels = voices(objects)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "open" and "stores outside play's stores and objects" in s.why
    assert got.runs == ()


def test_domain_storable_takes_whole_objects_play_stores_into():
    """``storable`` holds what play stores and every byte of an object holding one of those,
    never an object play leaves alone."""
    img, labels = W.assemble(VOICES, 0x1000)
    facts = planned.certify([bytes(img)], labels["play"], [W.IO])
    cnt, sel = labels["cnt"], labels["sel"]
    objs = [range(cnt, cnt + 2), [sel, sel + 1]]
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], labels["play"], objs)
    assert dom.storable[cnt] and dom.storable[cnt + 1]
    assert not dom.storable[sel] and not dom.storable[sel + 1]
    assert not synthdomain.domain([bytes(img)], facts, [W.IO], labels["play"]).storable[cnt]


def test_register_arm_tries_only_the_values_calls_are_entered_with():
    """Play is entered with X 0 or 1 only, so no value tried takes an arm that needs 5."""
    got, labels = synthesized(REGISTER)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "open" and s.tried["candidates"] == 1
    assert "1 does not take the side" in s.why


def test_init_only_byte_varies_over_the_states_values():
    """Two songs' inits leave the selector 1 and 2: it varies over those alone, so no change
    takes the arm that needs bit 2, yet the arm depends on data and stays open, never
    unreachable."""
    img, labels = W.assemble(INIT_ONLY, 0x1000)
    other = bytearray(img)
    other[labels["sel"]] = 2
    states = [bytes(img), bytes(other)]
    facts = planned.certify(states, labels["play"], [W.IO])
    dom = synthdomain.domain(states, facts, [W.IO], labels["play"])
    assert dom.kind(labels["sel"]) == "init-only"
    assert dom.values(labels["sel"], 1, 0xFF) == [2]
    assert dom.holds(labels["sel"], 1) and dom.holds(labels["sel"], 2)
    assert not dom.holds(labels["sel"], 3)
    got = synth.synth(states, labels["play"], [W.IO], facts, quiet=True)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "open" and not got.runs


#: An arm on a counter equal to a song-data limit no song's counter reaches.
RELATION = """
play:   LDA cnt
        CMP lim
br:     BEQ arm
        EOR #$01
        STA cnt
        RTS
arm:    STA $C000
        RTS
cnt:    .byte 0
lim:    .byte 5
"""


def test_relation_solved_on_the_root_the_domain_lets_take_it():
    """``CMP lim`` relates the counter, stored only 0 or 1, to the song-data limit: the run
    changes the limit to the counter's value, never the counter to 5."""
    got, labels = synthesized(RELATION)
    assert side(got, labels["br"], labels["arm"]).outcome == "closed"
    ((addr, mask, value),) = got.runs[0].changed
    assert addr == labels["lim"] and mask == 0xFF and value in (0, 1)


#: An arm on a table entry that a gate on the same entry reads first: only another entry,
#: reached by another index, can take it.
INDEXED = """
play:   LDX cur
        LDA tab,X
        BNE out
        LDY idx,X
rd:     LDA tab,Y
        CMP #$7E
br:     BNE out
arm:    STA $C000
out:    INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
idx:    .byte 0,1
tab:    .byte 0,0
"""


def test_index_and_entry_set_together():
    """Setting the entry the call reads to $7E fails its gate; the run that takes the arm sets
    the index to the other entry the songs read there, and that entry to $7E."""
    got, labels = synthesized(INDEXED)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "closed"
    (run,) = [r for r in got.runs if r.side == (labels["br"], labels["arm"])]
    changed = {a: v for a, _, v in run.changed}
    tab, idx = labels["tab"], labels["idx"]
    assert changed == {idx: 1, tab + 1: 0x7E}


def test_certify_call_gives_one_calls_facts():
    """One call's facts: its accesses, edges and slots, a record of the call, and the call
    refused where it loads a volatile address."""
    img, labels = W.assemble(SONG_DATA, 0x1000)
    got = synth.certify_call(bytes(img), labels["play"], [W.IO])
    assert got.certificates[0]["how"] == "call" and got.certificates[0]["ok"]
    assert (labels["rd"], False) in got.accesses
    assert got.slots[(labels["rd"], False, 0)] == frozenset({labels["tab"]})
    assert got.bases[(labels["rd"], False, 0)] == frozenset({(labels["tab"], 0)})
    assert got.cells[labels["cur"]] == (0, 1)
    assert labels["arm"] not in got.executed
    with pytest.raises(F.Unproven):
        synth.certify_call(bytes(img), labels["play"], [(labels["tab"], labels["tab"] + 1)])


def test_join_keeps_play_proven_by_the_song_and_adds_the_synthetic_paths():
    """The join of a closed arm: the arm's code and stores are in it, play is still proven by
    the song set's certificate, and the song set's per-state facts and cells stay its own."""
    img, labels = W.assemble(SONG_DATA, 0x1000)
    facts = planned.certify([bytes(img)], labels["play"], [W.IO])
    got = synth.synth([bytes(img)], labels["play"], [W.IO], facts, quiet=True)
    joined = synth.join(facts, got)
    assert joined.proven == facts.proven == {labels["play"]: "certificate"}
    assert labels["arm"] in joined.executed and labels["arm"] not in facts.executed
    assert (labels["br"], labels["arm"]) in joined.edges
    assert joined.accesses[(labels["arm"], True)] == frozenset({0xC000})
    assert joined.states == facts.states and joined.certificates == facts.certificates
    assert joined.cells == facts.cells
    assert synth.unproven(facts, got) == {}, "the arm's store is volatile"


#: A dispatch through a ``JMP`` whose operand split tables patch at a song command; the
#: songs only give commands 0 and 1, and handler 2 steps the counter beside handler 0's.
DISPATCH = """
play:   LDY pos
        LDA song,Y
        TAX
ld:     LDA tlo,X
        STA go+1
lh:     LDA thi,X
        STA go+2
        INY
        CPY #$02
        BNE keep
        LDY #$00
keep:   STY pos
go:     JMP hd0
hd0:    INC cnt
        RTS
hd1:    RTS
hd2:    LDX #$01
st:     INC cnt,X
        RTS
pos:    .byte 0
cnt:    .byte 0,0
song:   .byte 0,1
tlo:    .byte lo(hd0),lo(hd1),lo(hd2)
thi:    .byte hi(hd0),hi(hd1),hi(hd2)
"""


def dispatched(objects=True, dispatch=True):
    """``(got, labels)`` of :data:`DISPATCH`, its tables init-only (one state, so fixed), with
    the counters one object and the tables' three entries a dispatch table where asked."""
    img, lab = W.assemble(DISPATCH, 0x1000)
    tables = tuple(range(lab["tlo"], lab["tlo"] + 6))
    states = [State("song", bytes(img), (), tables)]
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1, lab["go"] + 2],
        "loads": [(lab["ld"], lab["tlo"], lab["tlo"], lab["tlo"] + 3)]
        + [(lab["lh"], lab["thi"], lab["thi"], lab["thi"] + 3)],
        "entries": [0, 1, 2],
        "targets": [lab["hd0"], lab["hd1"], lab["hd2"]],
    }
    got = synth.synth(
        states,
        lab["play"],
        [W.IO],
        facts,
        objects=[range(lab["cnt"], lab["cnt"] + 2)] if objects else (),
        dispatch=[table] if dispatch else (),
        quiet=True,
    )
    return got, lab


def test_a_dispatch_table_s_unseen_handler_is_reached_by_its_index():
    """The ``JMP``'s handler no song takes is a frontier side: the run sets the song command
    to the entry giving it, reads that entry beyond what the songs read, and steps the
    counter's other byte, its store and load synthetic."""
    got, lab = dispatched()
    s = side(got, lab["go"], lab["hd2"])
    assert s.outcome == "closed"
    (run,) = [r for r in got.runs if r.side == (lab["go"], lab["hd2"])]
    assert [(a, v) for a, _, v in run.changed] == [(lab["song"], 2)]
    cnt = lab["cnt"] + 1
    assert got.provenance("accesses", ((lab["st"], True), cnt)) == "synthetic"
    assert got.provenance("executed", lab["hd2"]) == "synthetic"


@pytest.mark.parametrize("objects,dispatch", [(True, False), (False, True)])
def test_a_dispatch_needs_its_table_and_the_counters_object(objects, dispatch):
    """Without the dispatch table no side leads to the handler; without the counters'
    object the handler's indexed ``INC`` of the byte no song reads or stores is refused at
    its load: a constant byte is free only to a load whose operand names it."""
    got, lab = dispatched(objects, dispatch)
    assert not got.runs
    if dispatch:
        s = side(got, lab["go"], lab["hd2"])
        assert s.outcome == "unread" and s.why == f"needs ${lab['cnt'] + 1:04X}"
    else:
        assert all(s.branch != lab["go"] for s in got.sides)


#: :data:`DISPATCH` with ``hd2`` one bit of ``hd0``'s low byte away, stepping the counter's
#: other byte directly, and the command's bit 0 alone its index.
REWRITE = DISPATCH.replace(
    "hd1:    RTS\nhd2:    LDX #$01\nst:     INC cnt,X\n        RTS\n",
    "hd2:    NOP\n        NOP\nst:     INC cnt+1\n        RTS\nhd1:    RTS\n",
).replace("LDA song,Y\n        TAX", "LDA song,Y\n        AND #$01\n        TAX")


def test_a_handler_only_a_rewritten_table_reaches_is_unreachable():
    """The index takes only 0 or 1; the entry whose low byte one bit gives ``hd2`` is a handler
    table's, never song data, so no run changes the tables, and the operand's stored bits by the
    code alone never hold ``hd2``'s low byte."""
    img, lab = W.assemble(REWRITE, 0x1000)
    assert lab["hd2"] == lab["hd0"] + 4
    other = bytearray(img)
    other[lab["song"] : lab["song"] + 2] = bytes((1, 0))
    mems = [bytes(img), bytes(other)]
    facts = planned.certify(mems, lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1, lab["go"] + 2],
        "loads": [(lab["ld"], lab["tlo"], lab["tlo"], lab["tlo"] + 3)]
        + [(lab["lh"], lab["thi"], lab["thi"], lab["thi"] + 3)],
        "entries": [0, 1, 2],
        "targets": [lab["hd0"], lab["hd1"], lab["hd2"]],
    }
    got = synth.synth(
        [State(f"s{k}", m, ()) for k, m in enumerate(mems)],
        lab["play"],
        [W.IO],
        facts,
        objects=[range(lab["cnt"], lab["cnt"] + 2)],
        dispatch=[table],
        quiet=True,
    )
    s = side(got, lab["go"], lab["hd2"])
    assert (
        s.outcome == "unreachable"
        and s.why == f"operand ${lab['go'] + 1:04X} never holds ${lab['hd2'] & 0xFF:02X}"
    )
    assert not any(lab["tlo"] <= loc < lab["thi"] + 3 for r in got.runs for loc, _, _ in r.changed)
    dom = synthdomain.domain(mems, facts, [W.IO], lab["play"], dispatch=[table])
    assert (
        dom.kind(lab["tlo"]) == "dispatch table" and not dom.song[lab["tlo"] : lab["thi"] + 3].any()
    )
    assert synthdomain.domain(mems, facts, [W.IO], lab["play"]).kind(lab["tlo"]) == "song data"
    marked = synthdomain._pointers([table], [(lab["ld"], [0x2000]), (lab["play"], [0x2001])])
    assert marked[0x2000] and not marked[0x2001]


def test_domain_varies_an_unstored_byte_of_a_stored_object_over_its_mates():
    """The counter byte play never stores is variable over the values the other holds, and
    the dispatch tables' targets are the domain's."""
    img, lab = W.assemble(DISPATCH, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    cnt = lab["cnt"]
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"], [range(cnt, cnt + 2)])
    assert cnt + 1 in dom.stored and dom.kind(cnt + 1) == "stored"
    assert dom.held[cnt + 1] & dom.held[cnt] == dom.held[cnt]
    assert dom.targets == {}
    plain = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"])
    assert cnt + 1 not in plain.stored


#: A table the song reads one entry of, which play stores back as it is.
UNREAD_ENTRY = """
play:   LDX sel
rd:     LDA tab,X
br:     BEQ arm
        STA tab+1
        RTS
arm:    INC out
        RTS
sel:    .byte 1
out:    .byte 0
tab:    .byte 0,5,6,7
"""


def test_a_table_s_bytes_play_stores_or_runs_are_not_its_song_data():
    """Of a load's table bytes only song data widen its reach, an instruction byte stays
    outside; the byte the song reads stays in."""
    img, lab = W.assemble(UNREAD_ENTRY, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    given = [(lab["rd"], [lab["play"], *range(lab["tab"], lab["tab"] + 4)])]
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"], tables=given)
    reach = dom.reach[synthdomain.base_key(bytes(img), lab["rd"])]
    assert {lab["tab"], lab["tab"] + 1, lab["tab"] + 3} <= reach
    assert lab["play"] not in reach
    plain = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"])
    assert plain.reach[synthdomain.base_key(bytes(img), lab["rd"])] == {lab["tab"] + 1}


#: A countdown no song runs: every song sets its byte's bit 7, and only the arm's own store,
#: which no certified call makes, writes it.
COUNTDOWN = """
play:   LDA cnt
br:     BMI out
arm:    CMP lim
        BNE dec
        STA $C000
dec:    DEC cnt
out:    RTS
cnt:    .byte $FF
lim:    .byte $03
"""


def test_a_byte_only_an_arm_s_own_store_writes_is_not_song_data():
    """``cnt`` is loaded and never stored by a certified call, but the arm's ``DEC`` names
    it: it is play's own state, not song data, so it holds its states' ``$FF``, which its own
    stores never change, and the arm behind its bit 7 is unreachable with no run."""
    got, labels = synthesized(COUNTDOWN)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "unreachable"
    assert got.runs == ()
    img, _ = W.assemble(COUNTDOWN, 0x1000)
    facts = planned.certify([bytes(img)], labels["play"], [W.IO])
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], labels["play"])
    assert dom.kind(labels["cnt"]) == "song data"
    played = synthdomain.domain([bytes(img)], facts, [W.IO], labels["play"], played=[labels["cnt"]])
    assert played.kind(labels["cnt"]) == "played" and labels["cnt"] not in played.held
    assert played.kind(labels["lim"]) == dom.kind(labels["lim"])


def test_no_store_only_a_synthetic_arm_makes_is_left_to_the_join():
    """With ``cnt`` not song data no run reaches the ``DEC``: synthesis names no unproven
    store, and the join is the certified facts' own."""
    img, labels = W.assemble(COUNTDOWN, 0x1000)
    states = [bytes(img)]
    facts = planned.certify(states, labels["play"], [W.IO])
    got = synth.synth(states, labels["play"], [W.IO], facts, quiet=True)
    assert not synth.unproven(facts, got)
    joined = synth.join(facts, got)
    assert labels["dec"] not in joined.executed
    assert joined.accesses == facts.accesses and joined.cells == facts.cells


def test_a_join_keeps_a_synthetic_store_a_certified_call_also_makes():
    """A synthetic store to a byte certified calls store is joined; its values stay the
    song facts' own, and a fetch value no certified call stores is left out."""
    song = F.Facts(
        accesses={(0x1000, True): frozenset({0x2000}), (0x1003, False): frozenset({0x2000})},
        executed=frozenset({0x1000, 0x1003}),
        cells={0x2000: (1, 2)},
        fetches={0x2000: (1,)},
        slots={},
        bases={},
        scratch=frozenset(),
    )
    syn = F.Facts(
        accesses={
            (0x1010, True): frozenset({0x2000, 0x3000}),
            (0x1013, False): frozenset({0x4000}),
        },
        executed=frozenset({0x1010, 0x1013}),
        cells={0x2000: (7,), 0x3000: (5,), 0x4000: (9,)},
        fetches={0x2000: (2, 7), 0x3000: (5,)},
        slots={(0x1010, True, 0): frozenset({0x2000, 0x3000})},
        bases={(0x1010, True, 0): frozenset({(0x2000, 0), (0x2FFF, 1)})},
        scratch=frozenset(),
    )
    got = synth.Synthesized(syn, (), (), 0, song, {}, ((0xD400, 0xD800),))
    assert synth.unproven(song, got) == {0x1010: frozenset({0x3000})}
    joined = synth.join(song, got)
    assert joined.accesses[(0x1010, True)] == frozenset({0x2000})
    assert joined.accesses[(0x1013, False)] == frozenset({0x4000})
    assert joined.slots == {(0x1010, True, 0): frozenset({0x2000})}
    assert joined.bases == {(0x1010, True, 0): frozenset({(0x2000, 0)})}
    assert joined.cells == {0x2000: (1, 2), 0x4000: (9,)}, "3000 is stored unproven"
    assert joined.fetches == {0x2000: (1, 2)}, "7 is no value a certified call stores"


def test_a_store_through_a_patched_operand_is_not_play_s_own():
    """A direct store whose operand play patches stores where the patch says, not where its
    code names: refused outside the song set's stores."""
    src = """
play:   LDA sel
br:     BEQ skip
arm:    LDA #$00
st:     STA spare
skip:   LDA lo
        STA st+1
        RTS
sel:    .byte 0
lo:     .byte $00
spare:  .byte 0
"""
    img, labels = W.assemble(src, 0x1000)
    img[labels["lo"]] = (labels["spare"] + 1) & 0xFF
    states = [bytes(img)]
    facts = planned.certify(states, labels["play"], [W.IO])
    got = synth.synth(states, labels["play"], [W.IO], facts, quiet=True)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "open" and "stores outside play's stores and objects" in s.why


#: Two copies of a compare on a voice's song byte. Voice 0's has a join just before its
#: compare (the songs take its gate both ways), so its chain is the compare alone; voice 1's
#: chain reaches its byte. Voice 1's copy comes first, so its side closes before voice 0's
#: is searched, and voice 0's tries the carried change before its own candidates.
COPIES = """
play:   LDX cur
        LDA m1
        CPX #$07
        BEQ j1
        NOP
j1:     CMP #$05
b1:     BNE n1
a1:     STA $C001
n1:     LDA m0
        CPX #$00
        BEQ j0
        NOP
j0:     CMP #$05
b0:     BNE n0
a0:     STA $C000
n0:     LDA cur
        EOR #$01
        STA cur
        RTS
cur:    .byte 0
m0:     .byte 0
m1:     .byte 0
"""


def test_a_closed_side_is_carried_to_its_copy():
    """Voice 1's arm closes by its byte; voice 0's copy of that chain takes the analogous
    change, its own byte set alike, as a certified run of its own."""
    got, labels = synthesized(COPIES)
    one = side(got, labels["b1"], labels["a1"])
    zero = side(got, labels["b0"], labels["a0"])
    assert one.outcome == "closed" and "carried" not in one.why
    assert zero.outcome == "closed"
    assert f"carried from ${labels['b1']:04X}->${labels['a1']:04X}" in zero.why
    run = next(r for r in got.runs if r.side == (labels["b0"], labels["a0"]))
    assert run.changed == ((labels["m0"], 0xFF, 0x05),)
    k = got.runs.index(run)
    assert got.facts.certificates[k]["ok"]
    assert got.provenance("executed", labels["a0"]) == "synthetic"


def test_a_carried_change_stays_within_the_copy_s_values():
    """Voice 0's byte is init-only, 0 or 1 by the song: the change carried from voice 1 sets
    it to 5, no value its kind may take, so it is never made and voice 0's side, which
    depends on data, stays open."""
    img, labels = W.assemble(COPIES, 0x1000)
    m0 = labels["m0"]
    other = bytearray(img)
    other[m0] = 1
    mems = [bytes(img), bytes(other)]
    states = [State(k, m, (), (m0,)) for k, m in enumerate(mems)]
    facts = planned.certify(mems, labels["play"], [W.IO])
    got = synth.synth(states, labels["play"], [W.IO], facts, quiet=True)
    assert side(got, labels["b1"], labels["a1"]).outcome == "closed"
    assert side(got, labels["b0"], labels["a0"]).outcome == "open"
    assert all(r.side != (labels["b0"], labels["a0"]) for r in got.runs)


@pytest.mark.parametrize(
    "mode,at,theirs,loc,want",
    [
        ("abs", 0x1100, 0x1200, 0x1100, 0x1200),
        ("absx", 0x1100, 0x1200, 0x1105, 0x1205),
        ("zpx", 0xF0, 0x10, 0x05, 0x25),
        ("indy", 0xFE, 0x20, 0xFF, 0x21),
        ("abs", 0x1100, 0x1200, 0x1010, 0x1030),
        ("abs", 0x1100, 0x1200, 0x3000, 0x3000),
        ("abs", 0x1100, 0x1200, synth.REG + 1, synth.REG + 1),
    ],
)
def test_mapped_locations_of_a_copy(mode, at, theirs, loc, want):
    """A byte an operand of the chain names maps to the copy's operand's, through an index
    at that index and through a pointer its pointer's; a byte of the chain's own code moves
    with the copy; any other byte and a register stay."""
    assert synthcopies.mapped(loc, {(mode, at): theirs}, range(0x1008, 0x1012), 0x20) == want


def test_a_closed_unit_s_situations_come_from_its_observation_s_classes(monkeypatch):
    """A record with a closed unit gives situations from the classes of run its observation
    and closures met, each its feed laid on the start state, no call replayed; the sides they
    meet close as the calls' own do."""
    ram, _ = X.image(X.TWINS_SLOW)
    states = [bytes(ram)]
    facts = planned.certify(states, X.PLAY, X.VOLATILE)
    record = facts.certificates[0]
    assert record["kind"] == "units linked" and record["closed"]
    calls = dataclasses.replace(facts, certificates=(dict(record, closed=False),))
    plain = synth.synth(states, X.PLAY, X.VOLATILE, calls, quiet=True)
    seen = planned._one(states[0], X.PLAY, X.VOLATILE, planned.LIMIT)[1]
    feeds = [{a: v for a, v in feed if not 0x100 <= a < 0x200} for *_, feed in seen.obs.classes()]
    monkeypatch.setattr(synth.C, "Calls", None)
    # pylint: disable-next=protected-access
    units = synth._source("s", states[0], X.PLAY, record, X.VOLATILE)
    assert 1 < len(units.situations) <= len(feeds)
    start = np.frombuffer(states[0], np.uint8)
    for mem, _ in map(units.situation, range(len(units.situations))):
        moved = np.flatnonzero(np.frombuffer(mem, np.uint8) != start).tolist()
        assert {a: mem[a] for a in moved} in feeds
    seg, _, regs, _ = seen.obs.classes()[0]
    assert seg == 0 and units.situation(0)[1][:2] == tuple(bytes(regs)[1:3])
    got = synth.synth(states, X.PLAY, X.VOLATILE, facts, quiet=True)
    assert [(s.branch, s.target, s.outcome) for s in got.sides] == [
        (s.branch, s.target, s.outcome) for s in plain.sides
    ]
    assert [s.outcome for s in got.sides] == ["closed", "closed"]


#: A pointer play builds from a song-data byte: the arm no song takes needs that byte 1,
#: which points ``($02),Y`` two bytes into the table, a constant byte no song reads.
POINTER = """
play:   LDA sel
        ASL
        CLC
        ADC #lo(tab)
        STA $02
        LDA #hi(tab)
        ADC #$00
        STA $03
        LDY #$00
ld:     LDA ($02),Y
        STA $C000
        LDA sel
        CMP #$01
br:     BNE keep
arm:    STA $C001
keep:   RTS
sel:    .byte 0
tab:    .byte 1,2,3,4
"""


def test_an_indirect_load_through_a_pointer_no_song_builds_is_refused():
    """The arm needs ``sel`` 1, which points ``($02),Y`` at ``tab + 2``: a constant byte, but
    one no song reads through it, so the run is refused and the side needs it; no synthetic
    base leaves the song set's."""
    got, labels = synthesized(POINTER)
    s = side(got, labels["br"], labels["arm"])
    assert s.outcome == "unread" and s.why == f"needs ${labels['tab'] + 2:04X}"
    assert not got.runs


#: Three copies of a voice, each with its own pointer into ``tab``: the song reads its two
#: bytes through it; the arm, behind a flag every song leaves 0, steps the pointer on by one
#: and reads at ``Y = 0`` through a pointer value no song uses, a byte the songs read through
#: that zero-page byte.
COPIES3 = (
    "play:"
    + "".join(f"""
v{k}:     LDA #lo(tab)+{2 * k}
        STA $1{2 * k}
        LDA #hi(tab)
        STA $1{2 * k + 1}
        LDY #$00
        LDA ($1{2 * k}),Y
        STA $C00{k}
        INY
        LDA ($1{2 * k}),Y
        STA $C00{k}
        LDA f{k}
b{k}:     BEQ s{k}
a{k}:     INC $1{2 * k}
        LDY #$00
        LDA ($1{2 * k}),Y
        STA $C00{k}
s{k}:""" for k in range(3))
    + """
        RTS
f0:     .byte 0
f1:     .byte 0
f2:     .byte 0
tab:    .byte 1,2,3,4,5,6
"""
)


def test_copies_of_a_shape_close_alike():
    """Each copy's arm reads through a pointer no song uses, but only bytes the songs read
    through that copy's zero-page pointer: every copy's side closes, each by its own flag."""
    got, labels = synthesized(COPIES3)
    sides = [side(got, labels[f"b{k}"], labels[f"a{k}"]) for k in range(3)]
    assert [s.outcome for s in sides] == ["closed"] * 3
    changed = {r.side[0]: [(a, m) for a, m, _ in r.changed] for r in got.runs}
    masks = {m for k in range(3) for _, m in changed[labels[f"b{k}"]]}
    assert len(masks) == 1
    assert [changed[labels[f"b{k}"]] for k in range(3)] == [
        [(labels[f"f{k}"], *masks)] for k in range(3)
    ]


#: Three copies of a self-modifying count: init stores ``A`` to ``f2``; copy 0 runs in every
#: song, copy 1 in none, copy 2 where init leaves ``f2`` other than 0.
SELF_COUNT = """
init:   STA f2
        RTS
play:
v0:     LDA f0
b0:     BEQ o0
i0:     INC o0+1
o0:     LDA #$00
        STA $C000
v1:     LDA f1
b1:     BEQ o1
i1:     INC o1+1
o1:     LDA #$00
        STA $C001
v2:     LDA f2
b2:     BEQ o2
i2:     INC o2+1
o2:     LDA #$00
        STA $C002
        RTS
f0:     .byte 1
f1:     .byte 0
f2:     .byte 0
"""


def test_a_self_modifying_count_closes_alike_in_every_copy():
    """With every flag song data, each copy's side closes, copy 2's carried from copy 1's."""
    got, labels = synthesized(SELF_COUNT)
    assert side(got, labels["b0"], labels["o0"]).outcome == "closed"
    for k in (1, 2):
        assert side(got, labels[f"b{k}"], labels[f"i{k}"]).outcome == "closed"
    assert "carried from" in side(got, labels["b2"], labels["i2"]).why


def test_a_self_modifying_count_in_three_copies():
    """Init storing ``f2`` 0: copy 0's skip closes by ``f0``, copy 1's count by ``f1``, and
    copy 2's count is unreachable; copy 1's ``INC`` of its operand is the one store only
    synthesis makes."""
    img, labels = W.assemble(SELF_COUNT, 0x1000)
    states = [State("song", bytes(img), (), (labels["f2"],))]
    facts = planned.certify([bytes(img)], labels["play"], [W.IO])
    got = synth.synth(states, labels["play"], [W.IO], facts, quiet=True)
    assert side(got, labels["b0"], labels["o0"]).outcome == "closed"
    assert side(got, labels["b1"], labels["i1"]).outcome == "closed"
    assert side(got, labels["b2"], labels["i2"]).outcome == "unreachable"
    assert synth.unproven(facts, got) == {labels["i1"]: frozenset({labels["o1"] + 1})}


#: A ``JSR`` whose operand play patches from a table entry before a join: the chain to the
#: ``JSR`` holds only the operand, stored in the call before it is read.
PATCHED_JOIN = """
play:   LDX cur
ld:     LDA tab,X
        STA go+1
        CPX #$01
        BEQ join
        NOP
join:   LDY #$00
go:     JSR hd0
        INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
tab:    .byte lo(hd0),lo(hd1)
        .org $1100
hd0:    RTS
hd1:    RTS
        .byte $60,$60,$60,$60,$60
hd2:    STA $C000
        RTS
"""


def test_a_handler_no_table_entry_names_is_unreachable():
    """The handler no table entry names is unreachable: the table is a dispatch's, so the
    operand never holds its low byte, and no run sets an entry to it."""
    img, lab = W.assemble(PATCHED_JOIN, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1],
        "loads": [(lab["ld"], lab["tab"], lab["tab"], lab["tab"] + 2)],
        "entries": [0, 1],
        "targets": [lab["hd0"], lab["hd1"], lab["hd2"]],
    }
    got = synth.synth(
        [State("song", bytes(img), (), ())],
        lab["play"],
        [W.IO],
        facts,
        dispatch=[table],
        quiet=True,
    )
    s = side(got, lab["go"], lab["hd2"])
    assert (
        s.outcome == "unreachable"
        and s.why == f"operand ${lab['go'] + 1:04X} never holds ${lab['hd2'] & 0xFF:02X}"
    )
    assert all(loc not in (lab["tab"], lab["tab"] + 1) for r in got.runs for loc, _, _ in r.changed)


#: A handler a patched ``JMP`` reaches in one of two calls; its branch tests a byte both
#: calls read alike before the ``JMP``.
DISPATCHED_TEST = """
play:   LDX cur
        LDA tlo,X
        STA go+1
        LDA val
go:     JMP hd0
hd0:    JMP next
hd1:
br:     BEQ arm
        JMP next
arm:    STA $C000
next:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
val:    .byte 5
tlo:    .byte lo(hd0),lo(hd1)
"""


def test_a_side_past_a_patched_jump_is_tried_where_the_jump_reaches_it():
    """The situations of the handler's side are the calls the ``JMP`` sends there, not every
    call making the chain's accesses before it: the call that runs the handler closes it."""
    got, lab = synthesized(DISPATCHED_TEST)
    s = side(got, lab["br"], lab["arm"])
    assert s.outcome == "closed"
    (run,) = [r for r in got.runs if r.side == (lab["br"], lab["arm"])]
    assert run.changed == ((lab["val"], 0xFF, 0),)


#: Two copies of a self-modifying test: the songs run copy 1, which counts its operand, and
#: never copy 0, whose operand only a synthetic run's ``INC`` stores.
COPY_OPERANDS = """
play:   LDA flag
br:     BEQ one
zero:   LDY #$00
b0:     BNE a0
        INC zero+1
        RTS
a0:     STA $C000
        RTS
one:    LDY #$00
b1:     BNE a1
        INC one+1
        RTS
a1:     STA $C001
        RTS
flag:   .byte 0
"""


def test_no_run_varies_an_object_s_byte_only_a_synthetic_store_writes():
    """Copy 0's operand is an object's byte play never stores; once a run's ``INC`` stores
    it, it holds the states' value, as a song-data byte would, and no run varies it."""
    img, lab = W.assemble(COPY_OPERANDS, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    ops = (lab["zero"] + 1, lab["one"] + 1)
    got = synth.synth(
        [State("song", bytes(img), (), ())],
        lab["play"],
        [W.IO],
        facts,
        objects=[ops],
        quiet=True,
    )
    assert side(got, lab["br"], lab["zero"]).outcome == "closed"
    bad = set().union(*synth.unproven(facts, got).values())
    assert bad == {ops[0]}
    assert not [loc for r in got.runs for loc, _, _ in r.changed if loc in bad]
    assert side(got, lab["b0"], lab["a0"]).outcome != "closed"


def test_synth_side_traces_a_saved_song_set(tmp_path, capsys, monkeypatch):
    """``tools/synth_side.py`` prints the named side's need, its candidates and its outcome,
    and pickles the result it traced."""
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parent.parent / "tools"))
    synth_side = importlib.import_module("synth_side")
    img, lab = W.assemble(SONG_DATA, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    saved = tmp_path / "song.pkl"
    saved.write_bytes(
        pickle.dumps(
            {
                "play": lab["play"],
                "volatile": [W.IO],
                "states": [("song", bytes(img), ())],
                "facts": tuple(getattr(facts, f.name) for f in dataclasses.fields(facts)),
            }
        )
    )
    out = tmp_path / "synth.pkl"
    side_arg = f"${lab['br']:04X}:${lab['arm']:04X}"
    original = synth.FR.need, synth._Search.accept
    assert synth_side.main([str(saved), side_arg, "--out", str(out)]) == 0
    assert (synth.FR.need, synth._Search.accept) == original
    text = capsys.readouterr().out
    assert f"${lab['br']:04X}->${lab['arm']:04X} need:" in text
    assert "accepted" in text and f"${lab['br']:04X}->${lab['arm']:04X} closed" in text
    assert synth_side.parse_side("0x10") == (0x10, None)
    assert synthexplain.changes_text(((synth.REG + 1, 1, 1),)) == "x&01=01"
    assert side(pickle.loads(out.read_bytes()), lab["br"], lab["arm"]).outcome == "closed"


#: A pattern read through ``($02),Y`` until a byte other than the $7E marker, which skips the
#: byte after it: a marker as the last entry reads on past the pattern, into gap bytes.
OVERRUN = """
play:   LDY idx
rd:     LDA ($02),Y
        INY
        CMP #$7E
br:     BNE got
        INY
        BNE rd
got:    CMP #$7F
        BNE keep
        LDY #$00
keep:   STY idx
        RTS
idx:    .byte 0
pat:    .byte 1,$7F
gap:    .byte 5,5
        .org $0002
        .byte lo(pat), hi(pat)
"""
#: The marker's next byte read through a table no song reads at that load.
ELSEWHERE = OVERRUN.replace("        INY\n        BNE rd", "        LDA alt,Y").replace(
    "gap:    .byte 5,5", "gap:    .byte 5,5\nalt:    .byte 5,5,5,5"
)


def test_a_marker_reading_on_past_the_pattern_through_its_pointer_is_accepted():
    """The marker set as the pattern's first entry reads the gap byte past it through the
    pattern's own pointer, at its image value: accepted and certified, the read recorded."""
    got, lab = synthesized(OVERRUN)
    s = side(got, lab["br"], lab["br"] + 2)
    assert s.outcome == "closed"
    (run,) = [r for r in got.runs if r.side == (lab["br"], lab["br"] + 2)]
    assert run.overreads == ((lab["rd"], lab["pat"], lab["gap"]),) and run.facts is not None
    want = (
        f"reads past the song set ${lab['gap']:04X} at ${lab['rd']:04X} through ${lab['pat']:04X}"
    )
    e = synth.explain(got, lab["br"], lab["br"] + 2)
    assert want in s.why and want in str(e) and e["overreads"] == run.overreads


def test_a_read_past_the_song_set_through_a_table_no_song_reads_is_refused():
    got, lab = synthesized(ELSEWHERE)
    s = side(got, lab["br"], lab["br"] + 2)
    assert s.outcome == "unread" and f"${lab['alt'] + 1:04X}" in s.why
    assert not got.runs


def test_synth_profile_times_each_pass_and_round(tmp_path, capsys, monkeypatch):
    """``tools/synth_profile.py`` times a saved song set's synth per pass and round, names the
    sides it searched, prints cProfile's top functions and saves its stats."""
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parent.parent / "tools"))
    synth_profile = importlib.import_module("synth_profile")
    for owner, name, _ in synth_profile.TIMED:
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(synth, "_search", synth._search)
    monkeypatch.setattr(synth, "_rounds", synth._rounds)
    monkeypatch.setattr(synthmemo, "Memo", synthmemo.Memo)
    img, lab = W.assemble(SONG_DATA, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    saved = tmp_path / "song.pkl"
    saved.write_bytes(
        pickle.dumps(
            {
                "play": lab["play"],
                "volatile": [W.IO],
                "states": [("song", bytes(img), ())],
                "facts": tuple(getattr(facts, f.name) for f in dataclasses.fields(facts)),
            }
        )
    )
    dump = tmp_path / "synth.prof"
    assert synth_profile.main([str(saved), "--top", "5", "--dump", str(dump)]) == 0
    text = capsys.readouterr().out
    assert "pass round" in text and "native" in text and "frontier" in text
    assert "pass 1: 1 sides searched, 0 decided in pass 0" in text
    assert "runs kept: 0 hits, 1 misses, 1 kept" in text
    assert "function calls" in text and dump.stat().st_size


def test_synth_sets_capture_a_song_set_and_explain_each_side(tmp_path, capsys, monkeypatch):
    """``tools/synth_sets.py`` saves synth's arguments where a caller runs it, and explains
    every side of the saved set as synth on the originals does."""
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parent.parent / "tools"))
    synth_sets = importlib.import_module("synth_sets")
    img, lab = W.assemble(NESTED, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    with synth_sets.capture(tmp_path / "sets", "nested"):
        got = synth.synth([bytes(img)], lab["play"], [W.IO], facts, quiet=True)
    assert synth.synth.__name__ == "synth"
    saved = tmp_path / "sets" / "nested.pkl"
    assert synth_sets.main([str(saved)]) == 0
    out, err = capsys.readouterr()
    want = [str(synth.explain(got, s.branch, s.target)) for s in got.sides]
    assert out.splitlines()[0] == "=== nested: {'closed': 2}"
    assert all(w in out for w in want) and len(want) == 2
    assert "nested synth seconds" in err


def test_synth_cost_counts_the_calls_and_compares_results(tmp_path, capsys, monkeypatch):
    """``tools/synth_cost.py`` prints a saved set's calls and each side's tries, pickles the
    result, finds it the same as itself and names the parts of another that differ."""
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parent.parent / "tools"))
    synth_sets = importlib.import_module("synth_sets")
    synth_cost = importlib.import_module("synth_cost")
    img, lab = W.assemble(NESTED, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    saved = tmp_path / "sets" / "nested.pkl"
    synth_sets.save(saved, [bytes(img)], lab["play"], [W.IO], facts)
    run = synth._run, synth.Engine
    assert synth_cost.main([str(saved), "--out", str(tmp_path / "a")]) == 0
    assert (synth._run, synth.Engine) == run
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "=== nested" and out[1].endswith("certified 2, ways 2, taints 0")
    assert out[3].split()[: 2 + len(synth_cost.TRIED)] == ["side", "outcome", *synth_cost.TRIED]
    assert [line.split()[1] for line in out[4:6]] == ["closed", "closed"]
    args = [str(saved), "--against", str(tmp_path / "a"), "--json"]
    assert synth_cost.main(args) == 0
    record, verdict = capsys.readouterr().out.splitlines()
    assert json.loads(record)["certified"] == 2 and verdict == "nested: same"
    got = pickle.loads((tmp_path / "a" / "nested.pkl").read_bytes())
    first = got.sides[0]
    other = got._replace(
        sides=(first._replace(outcome="open", time={}),) + got.sides[1:],
        runs=got.runs[:1],
        facts=dataclasses.replace(got.facts, executed=frozenset()),
        rounds=got.rounds + 1,
    )
    assert synth_cost.differences(got, got._replace(time={})) == []
    assert synth_cost.differences(got, other) == [
        f"side ${first.branch:04X}->${first.target:04X}",
        "runs 2 != 1",
        "facts.executed",
        "join.executed",
        "rounds",
    ]
    (tmp_path / "a" / "nested.pkl").write_bytes(pickle.dumps(other))
    assert synth_cost.main(args[:3]) == 1
    assert "nested: differs: side" in capsys.readouterr().out


#: A command stream: each command byte steps an operand down, then the note's ``INC`` of it
#: counts back; only two commands in one call leave it other than 0 after the ``INC``.
TWO_COMMANDS = """
play:   LDY cur
next:   LDA stream,Y
cmd:    BPL note
        INY
        DEC op+1
        JMP next
note:
op:     LDX #$00
skip:   BEQ done
        INC op+1
br:     BEQ done
arm:    STA $C000
done:   LDY cur
        INY
        CPY #$03
        BNE keep
        LDY #$00
keep:   STY cur
        RTS
cur:    .byte 0
stream: .byte $01,$01,$01,$01,$01
"""


@pytest.mark.xfail(
    strict=True,
    reason="control-dependent changes are not tried: the arm needs a second command byte, "
    "which no root or taint of its chain names",
)
def test_an_arm_two_commands_in_one_call_reach_is_closed():
    """The operand only synthetic runs store holds 0 at entry; the arm is reached in one call
    with two command bytes, the second a change no candidate tier proposes."""
    got, lab = synthesized(TWO_COMMANDS)
    assert side(got, lab["cmd"], lab["cmd"] + 2).outcome == "closed"
    assert side(got, lab["br"], lab["arm"]).outcome == "closed"


def test_two_commands_in_one_call_reach_the_arm_with_the_operand_at_its_states_value():
    """The arm is not unreachable: with the operand at 0, two command bytes take it in one
    certified call, and synth leaves it open, never unreachable."""
    img, lab = W.assemble(TWO_COMMANDS, 0x1000)
    img[lab["stream"]] = img[lab["stream"] + 1] = 0x81
    call = synth.certify_call(bytes(img), lab["play"], [W.IO])
    assert (lab["br"], lab["arm"]) in call.edges
    got, _ = synthesized(TWO_COMMANDS)
    assert side(got, lab["br"], lab["arm"]).outcome == "open"


#: A command stream like :data:`TWO_COMMANDS`, read through a pointer, its commands dispatched
#: through split tables patching a ``JMP``: ``hd1`` steps ``CELL`` down and reads the next byte in the same call, as
#: does ``dec`` for a byte of $C0 and up, which steps the note's operand down where it stands.
#: A second arm needs bit 2 of ``gate``.
SELECTOR = """
play:   LDA #lo(stream)
        STA $FB
        LDA #hi(stream)
        STA $FC
        LDY cur
next:   LDA ($FB),Y
cmd:    BPL note
        INY
        CMP #$C0
inl:    BCS dec
        TAX
ld:     LDA {tlo-0x80},X
        STA go+1
lh:     LDA {thi-0x80},X
        STA go+2
go:     JMP hd0
hd0:    JMP next
hd1:    DEC CELL
        JMP next
dec:    DEC op+1
        JMP next
note:
op:     LDX #$00
skip:   BEQ done
        INC op+1
br:     BEQ done
arm:    STA $C000
done:   LDA gate
        AND #$04
gt:     BEQ fin
        STA $C001
fin:    LDY cur
        INY
        CPY #$03
        BNE keep
        LDY #$00
keep:   STY cur
        RTS
cur:    .byte 0
spare:  .byte 0
gate:   .byte 1
stream: .byte $80,$01,$01,$01,$01
tlo:    .byte lo(hd0),lo(hd1)
thi:    .byte hi(hd0),hi(hd1)
"""


def selector(cell, varied=False):
    """``(got, labels)`` of :data:`SELECTOR` with ``hd1`` stepping ``cell``, its commands $80
    and $81 a dispatch table; ``varied``, two states whose inits disagree on every stream byte
    and on ``gate``, which makes them init-only: one gives two $80 commands before the first
    note, the other notes alone, and ``gate`` 2."""
    img, lab = W.assemble(SELECTOR.replace("CELL", cell), 0x1000)
    tables = tuple(range(lab["tlo"], lab["tlo"] + 4))
    mems = [bytes(img)]
    if varied:
        two, notes = bytearray(img), bytearray(img)
        two[lab["stream"] + 1] = 0x80
        notes[lab["stream"] : lab["stream"] + 5] = bytes((1, 2, 2, 2, 2))
        notes[lab["gate"]] = 2
        mems = [bytes(two), bytes(notes)]
    facts = planned.certify(mems, lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1, lab["go"] + 2],
        "loads": [(lab["ld"], lab["tlo"] - 0x80, lab["tlo"], lab["tlo"] + 2)]
        + [(lab["lh"], lab["thi"] - 0x80, lab["thi"], lab["thi"] + 2)],
        "entries": [0x80, 0x81],
        "targets": [lab["hd0"], lab["hd1"]],
    }
    got = synth.synth(
        [State(f"song{k}", m, (), tables) for k, m in enumerate(mems)],
        lab["play"],
        [W.IO],
        facts,
        dispatch=[table],
        quiet=True,
    )
    return got, lab


def test_two_commands_a_dispatch_table_selects_in_one_call_reach_the_arm(monkeypatch):
    """The handler that steps the note's operand is reached by its command; the arm, which
    needs it stepped twice in one call, closes from a song call with its command and the note
    after it set to that command, and without the selector tier stays open."""
    monkeypatch.setattr(synth, "LATE", ())
    got, lab = selector("op+1")
    assert side(got, lab["br"], lab["arm"]).outcome == "open"
    monkeypatch.undo()
    got, lab = selector("op+1")
    assert side(got, lab["go"], lab["hd1"]).outcome == "closed"
    s = side(got, lab["br"], lab["arm"])
    assert s.outcome == "closed" and s.tried["selectors"] > 0
    (run,) = [r for r in got.runs if r.side == (lab["br"], lab["arm"])]
    assert run.source == "song0"
    assert run.changed == ((lab["stream"], 0xFF, 0x81), (lab["stream"] + 1, 0xFF, 0x81))
    assert got.provenance("edges", (lab["br"], lab["arm"])) == "synthetic"


def test_no_handler_storing_the_operand_leaves_the_arm_open():
    """Where no handler of the dispatch table stores the note's operand, the selector tier
    proposes nothing at the situation the inline command reaches, and the arm stays open."""
    got, lab = selector("spare")
    assert side(got, lab["go"], lab["hd1"]).outcome == "closed"
    assert side(got, lab["inl"], lab["dec"]).outcome == "closed"
    s = side(got, lab["br"], lab["arm"])
    assert s.outcome == "open" and s.tried["situations"] and not s.tried["selectors"]


def test_selected_inverts_split_and_branch_offset_tables():
    """Each entry of a split table gives the target its bytes assemble; a branch's offset
    table gives the targets its offsets reach."""
    img, lab = W.assemble(SELECTOR.replace("CELL", "op+1"), 0x1000)
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1, lab["go"] + 2],
        "loads": [(lab["ld"], lab["tlo"] - 0x80, 0, 0), (lab["lh"], lab["thi"] - 0x80, 0, 0)],
        "entries": [0x80, 0x81],
    }
    img[0x2000:0x2002] = bytes((0xD0, 0x00))
    img[0x3000:0x3002] = bytes((0x02, 0xFE))
    branch = {"pc": 0x2000, "operands": [0x2001], "loads": [(0x2100, 0x3000, 0, 0)]}
    got = synthdomain.selected([table, dict(branch, entries=[0, 1])], img)
    assert got[0] == (
        ((lab["ld"], lab["tlo"] - 0x80), (lab["lh"], lab["thi"] - 0x80)),
        {lab["hd0"]: [0x80], lab["hd1"]: [0x81]},
    )
    assert got[1] == (((0x2100, 0x3000),), {0x2004: [0], 0x2000: [1]})


def _next_read(mem, pc, site, a, cycles=60000):
    """The address ``site`` reads data at next after ``a`` in the call run whole, or None."""
    _, log, _ = synth._run(bytes(mem), (0, 0, 0), pc, cycles)
    at = (log >> 17 == site) & (log >> 16 & 1 == 0)
    reads = (log[at] & 0xFFFF).tolist()
    reads = reads[2::3] if mem[site] == 0xB1 else reads
    later = reads[reads.index(a) + 1 :] if a in reads else []
    return later[0] if later else None


@pytest.mark.parametrize("load", ["LDA ($FB),Y", "LDA stream,X"])
@pytest.mark.parametrize("end", ["RTS", "JMP play", "JMP *", "JMP round"])
def test_the_next_read_of_a_load_is_the_whole_call_s(load, end):
    """The byte a load reads next after another, a pointer's own bytes none of them, is what
    the call run whole shows: of one that returns, that repeats itself reading or silent, and
    with the byte that ends its loop changed; None where it reads no other."""
    img, lab = W.assemble(
        f"""
play:   LDA #lo(stream)
        STA $FB
        LDA #hi(stream)
        STA $FC
        LDY #0
        LDX #0
next:   {load}
        BEQ out
        INY
        INX
        BNE next
out:    {end}
round:  LDY #1
        LDX #1
        JMP next
stream: .byte 5, 6, 7, 0, 0
""".replace("JMP *", "JMP out"),
        0x1000,
    )
    stream, site, cycles = lab["stream"], lab["next"], 60000
    held = Situations.of_entries([(bytes(img), (0, 0, 0))], lab["play"], cycles)
    engine, found = Engine(lab["play"], cycles), set()
    for changed in ((), ((stream + 1, 0xFF, 0),), ((stream + 3, 0xFF, 9),)):
        mem = bytearray(img)
        for loc, _, v in changed:
            mem[loc] = v
        for a in range(stream, stream + 6):
            got = engine.after(held, 0, changed, site, a, "($FB)" in load)
            assert got == _next_read(mem, lab["play"], site, a)
            found.add(got)
    assert None in found and {stream + 1, stream + 2, stream + 3} <= found


def test_a_selector_may_set_a_byte_only_init_varies_to_any_command(monkeypatch):
    """With every stream byte init-only and the table stock, the song call's two commands set to
    the handler's take the note's arm, its first command alone the dispatch to the handler and so
    the note's other side; refused values no state holds there, no run is accepted."""
    got, lab = selector("op+1", varied=True)
    one = ((lab["stream"], 0xFF, 0x81),)
    two = one + ((lab["stream"] + 1, 0xFF, 0x81),)
    for (branch, target), want in (((lab["go"], lab["hd1"]), one), ((lab["br"], lab["arm"]), two)):
        assert side(got, branch, target).outcome == "closed"
        (run,) = [r for r in got.runs if r.side == (branch, target)]
        assert run.source == "song0" and run.changed == want
        assert set(run.kinds) == {"init-only"}
    assert side(got, lab["skip"], lab["skip"] + 2).outcome == "closed"
    monkeypatch.setattr(synth._Search, "_admits", lambda self, a, v: self.ctx.dom.holds(a, v))
    got, lab = selector("op+1", varied=True)
    assert side(got, lab["skip"], lab["skip"] + 2).outcome == "open" and not got.runs


def test_an_init_only_byte_no_selector_reads_varies_over_the_states_values():
    """``gate`` is init-only (1 or 2) and read by no selector: no tier sets bit 2, so its arm
    stays open and no run changes it."""
    got, lab = selector("op+1", varied=True)
    assert side(got, lab["gt"], lab["gt"] + 2).outcome == "open"
    assert got.runs and all(loc != lab["gate"] for r in got.runs for loc, _, _ in r.changed)


#: A ``JSR`` dispatched only past a guard: indexes 0 and 1 branch around it, and its operand
#: starts at ``hd2``.
GUARDED = """
play:   LDX cur
        LDA song,X
        AND #$03
        TAY
        CPY #$02
gd:     BCC skip
ld:     LDA tlo,Y
        STA go+1
go:     JSR hd2
skip:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
hd0:    RTS
hd1:    RTS
hd2:    RTS
hd3:    RTS
cur:    .byte 0
song:   .byte 2,2
tlo:    .byte lo(hd0),lo(hd1),lo(hd2),lo(hd3)
"""


def guarded():
    """``(got, labels)`` of :data:`GUARDED` with its four entries a dispatch table."""
    img, lab = W.assemble(GUARDED, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1],
        "loads": [(lab["ld"], lab["tlo"], lab["tlo"], lab["tlo"] + 4)],
        "entries": [0, 1, 2, 3],
        "targets": [lab[f"hd{k}"] for k in range(4)],
    }
    got = synth.synth(
        [State("song", bytes(img), (), ())],
        lab["play"],
        [W.IO],
        facts,
        dispatch=[table],
        quiet=True,
    )
    return got, lab


def test_a_dispatch_side_a_guard_excludes_is_unreachable():
    """The guard lets only indexes 2 and 3 reach the table load, so the operand never holds
    ``hd0``'s or ``hd1``'s low byte: those sides are unreachable with that reason, while
    ``hd3`` closes by its index."""
    got, lab = guarded()
    for k in (0, 1):
        s = side(got, lab["go"], lab[f"hd{k}"])
        assert s.outcome == "unreachable"
        assert s.why == f"operand ${lab['go'] + 1:04X} never holds ${lab[f'hd{k}'] & 0xFF:02X}"
        e = synth.explain(got, lab["go"], lab[f"hd{k}"])
        assert e.kind == "unreachable" and "dispatch operand" in e.decides
    assert side(got, lab["go"], lab["hd3"]).outcome == "closed"


def test_explain_classifies_each_way_a_side_stays_open():
    """An explanation per way a side is not closed: every byte deciding it excluded, every
    candidate refused (grouped by changed location and refusal, summing to the candidates
    tried), unreachable with its proof, and unread with the bytes it needs."""
    got, lab = voices(lambda lab: [range(lab["cnt"], lab["cnt"] + 1)])
    e, s = synth.explain(got, lab["br"], lab["arm"]), side(got, lab["br"], lab["arm"])
    assert e.kind == "refused" and e.situations == s.tried["situations"]
    assert sum(n for _, _, n, _ in e.candidates) == s.tried["candidates"]
    got, lab = synthesized(MASKED)
    e = synth.explain(got, lab["br"], lab["arm"])
    assert e.kind == "unreachable" and e.why == side(got, lab["br"], lab["arm"]).why
    got, lab = synthesized(TWO_COMMANDS)
    e = synth.explain(got, lab["br"], lab["arm"])
    assert e.kind == "no candidate" and e.path and e.decides.startswith("the branch BEQ")
    assert e.why.startswith("every byte deciding it is excluded")
    assert e.excluded and not e.varies and "no candidate" in str(e)
    e = synth.explain(got, lab["cmd"], lab["cmd"] + 2)
    assert e.kind == e.outcome == "closed"
    with pytest.raises(KeyError):
        synth.explain(got, 0, 0)


#: A flag play reads and stores only on paths its own value closes: only another entry would
#: set it.
FLAG = """
play:   LDA flag
br:     BEQ arm
mi:     BMI done
        DEC flag
done:   RTS
arm:    DEC flag
        RTS
flag:   .byte $FF
"""


def test_a_flag_only_unrun_stores_write_is_proven_by_its_stores():
    """A run setting the flag to zero stores it, so it is played: held to its value, and its
    stores' bounds from that value prove both sides the flag's sign or zero gives unreachable."""
    got, lab = synthesized(FLAG)
    assert side(got, lab["br"], lab["arm"]).outcome == "unreachable"
    assert side(got, lab["mi"], lab["mi"] + 2).outcome == "unreachable"
    assert not got.runs


#: A cell the call stores before it reads it, through a mask only one voice's path widens.
OVERWRITTEN = """
play:   LDX cur
        LDY #$FF
        LDA sel,X
        BEQ full
        LDY #$3F
full:   STY msk+1
        LDA tab,X
msk:    AND #$3F
        STA cell
        JSR sub
        BIT cell
br:     BVS arm
        INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
arm:    STA $C000
        RTS
sub:    RTS
cur:    .byte 0
sel:    .byte 1,0
tab:    .byte 0,0
cell:   .byte 0
"""


def test_a_cell_stored_before_it_is_read_keys_each_call_apart():
    """The cell's entry value decides nothing, so each call is its own situation: the voice
    whose path keeps bit 6 of its table byte has it set, and the arm closes."""
    got, lab = synthesized(OVERWRITTEN)
    s = side(got, lab["br"], lab["arm"])
    (run,) = got.runs
    assert s.outcome == "closed" and run.changed == ((lab["tab"] + 1, 0x40, 0x40),)


#: Commands dispatched with an argument a handler indexes a table by; the song's one command
#: indexing it is inline, and the dispatched one's argument is out of the table's reach.
ARGUMENT = """
play:   LDY pos
        LDA song,Y
        BMI inline
        TAX
ld:     LDA tlo,X
        STA go+1
lh:     LDA thi,X
        STA go+2
        LDA arg,Y
        TAX
        JSR step
        TXA
        TAY
go:     JMP hd0
inline: LDA arg,Y
        TAX
        JSR step
        TXA
        TAY
        LDA vals,Y
        STA out
        RTS
step:   INY
        CPY #$02
        BNE keep
        LDY #$00
keep:   STY pos
        RTS
hd0:    RTS
hd1:    RTS
hd2:    LDA vals,Y
        STA out
        RTS
pos:    .byte 0
out:    .byte 0
song:   .byte $FF,0
arg:    .byte 5,$80
tlo:    .byte lo(hd0),lo(hd1),lo(hd2)
thi:    .byte hi(hd0),hi(hd1),hi(hd2)
vals:   .byte 0,0,0,0,0,0,0,0
"""


def argument(late=None):
    """``(got, labels)`` of :data:`ARGUMENT`, its split tables a dispatch table, with
    ``tiers`` tiers where given."""
    img, lab = W.assemble(ARGUMENT, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1, lab["go"] + 2],
        "loads": [(lab["ld"], lab["tlo"], lab["tlo"], lab["tlo"] + 3)]
        + [(lab["lh"], lab["thi"], lab["thi"], lab["thi"] + 3)],
        "entries": [0, 1, 2],
        "targets": [lab["hd0"], lab["hd1"], lab["hd2"]],
    }
    with pytest.MonkeyPatch.context() as mp:
        if late is not None:
            mp.setattr(synth, "LATE", late)
        got = synth.synth(
            [State("song", bytes(img), (), ())],
            lab["play"],
            [W.IO],
            facts,
            dispatch=[table],
            quiet=True,
        )
    return got, lab


def test_a_handler_s_argument_is_set_with_its_command():
    """Selecting the handler alone reads its table at the argument the song gave another
    command, outside the song's reads; with the argument set to the index the song reads,
    the handler is reached."""
    got, lab = argument(late=("selected",))
    assert side(got, lab["go"], lab["hd2"]).outcome == "unread"
    got, lab = argument()
    s = side(got, lab["go"], lab["hd2"])
    (run,) = [r for r in got.runs if r.side == (lab["go"], lab["hd2"])]
    assert s.outcome == "closed" and s.tried["arguments"] > 0
    assert run.changed[-1] == (lab["arg"] + 1, 0xFF, 5)


@pytest.mark.parametrize("searches", (0, 1, 3))
def test_misreads_kept_past_the_last_search_change_nothing(monkeypatch, searches):
    """A side whose argument searches are spent ends as it does with its misreads still kept."""

    def told():
        return [s[:5] for s in argument()[0].sides]

    monkeypatch.setattr(synth, "SEARCHES", searches)
    got = told()
    monkeypatch.setattr(synth._Search, "keeps", lambda self: True)
    assert got == told()


#: A note indexing a table transposed; the song's notes are rests, its one read of the table
#: at a fixed index.
TRANSPOSED = """
play:   LDY #$02
        LDA freq,Y
        STA out
        LDX cur
        LDA notes,X
br:     BMI rest
        CLC
        ADC #$02
        TAY
        LDA freq,Y
        STA out
rest:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
out:    .byte 0
notes:  .byte $FF,$FF
freq:   .byte 0,0,0,0
"""


def test_a_changed_byte_is_shifted_to_an_index_the_song_reads():
    """Clearing the rest's bit 7 reads the table far past the song's one index; the note
    shifted by as much, bit 7 kept clear, reads it there."""
    for late, want in ((("selected",), "unread"), (synth.LATE, "closed")):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synth, "LATE", late)
            got, lab = synthesized(TRANSPOSED)
        assert side(got, lab["br"], lab["br"] + 2).outcome == want
    (run,) = got.runs
    assert run.changed == ((lab["notes"], 0xFF, 0),)


def test_the_loads_before_an_access_are_the_last_first():
    """The last load of a byte holding a value, and the nearest bytes loaded, before each
    access, as the accesses read one by one give them."""
    rng = np.random.default_rng(1)
    mem = rng.integers(0, 6, 0x10000, np.uint8).tobytes()
    for size in (1, 9, 60):
        store = rng.integers(0, 2, size)
        ea = rng.choice([0x20, 0x21, 0x101, 0x1FF, 0x200, 0x300, 0x301, 0x302], size)
        loads = synth._Loads(store, ea, mem)  # pylint: disable=protected-access
        ks = sorted(rng.choice(size, min(size, 3), replace=False).tolist())
        prior = [[int(ea[j]) for j in range(k - 1, -1, -1) if not store[j]] for k in ks]
        for k, before in zip(ks, prior):
            for value in range(7):
                want = next((a for a in before if mem[a] == value), None)
                assert loads.held(value, k) == want
        near = [a for a in dict.fromkeys(sum(prior, [])) if a >> 8 != 1 and a != 0x300]
        assert loads.near(ks, {0x300}) == near[: synth.NEAR]


#: A handler no song runs storing through an index into bytes no song reads.
FREE_STORE = """
play:   LDY pos
        LDA song,Y
        TAX
ld:     LDA tlo,X
        STA go+1
lh:     LDA thi,X
        STA go+2
        INY
        CPY #$02
        BNE keep
        LDY #$00
keep:   STY pos
go:     JMP hd0
hd0:    RTS
hd1:    RTS
hd2:    LDY slot
st:     STA buf,Y
        RTS
pos:    .byte 0
slot:   .byte 1
song:   .byte 0,1
tlo:    .byte lo(hd0),lo(hd1),lo(hd2)
thi:    .byte hi(hd0),hi(hd1),hi(hd2)
buf:    .byte 0,0,0,0
"""


def free_store(src=FREE_STORE, objects=False):
    """``(got, labels)`` of ``src`` (a :data:`FREE_STORE`), its split tables a dispatch
    table, ``buf`` an object where asked."""
    img, lab = W.assemble(src, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    table = {
        "pc": lab["go"],
        "operands": [lab["go"] + 1, lab["go"] + 2],
        "loads": [(lab["ld"], lab["tlo"], lab["tlo"], lab["tlo"] + 3)]
        + [(lab["lh"], lab["thi"], lab["thi"], lab["thi"] + 3)],
        "entries": [0, 1, 2],
        "targets": [lab["hd0"], lab["hd1"], lab["hd2"]],
    }
    got = synth.synth(
        [State("song", bytes(img), (), ())],
        lab["play"],
        [W.IO],
        facts,
        dispatch=[table],
        objects=[range(lab["buf"], lab["buf"] + 4)] if objects else (),
        quiet=True,
    )
    return got, lab


def test_an_unrun_handler_s_store_into_unread_bytes_is_admitted():
    """The handler's indexed store, at code no certified call runs, lands where no song reads,
    stores or keeps an object: the run is admitted and names the store."""
    got, lab = free_store()
    s = side(got, lab["go"], lab["hd2"])
    (run,) = [r for r in got.runs if r.side == (lab["go"], lab["hd2"])]
    assert s.outcome == "closed" and run.admitted == ((lab["st"], lab["buf"] + 1),)
    assert s.why.endswith(f"admits ${lab['st']:04X} to ${lab['buf'] + 1:04X}")


def test_an_unrun_store_into_an_object_or_code_stays_refused():
    """The same store into an object's bytes, or into code, is refused, and the explanation
    names the store and the address's kind."""
    for got, lab, kind in (
        (*free_store(objects=True), "fixed"),
        (*free_store(FREE_STORE.replace("STA buf,Y", "STA hd0,Y")), "fixed"),
    ):
        e = synth.explain(got, lab["go"], lab["hd2"])
        assert e.outcome == "open" and not got.runs
        assert any(f"${lab['st']:04X} to $" in r and kind in r for _, r, _, _ in e.candidates)


#: A pattern read through a pointer: the song reads its byte 1, the arm at the offset each
#: voice holds, far past it.
POINTED = """
play:   LDA #lo(pat)
        STA $FB
        LDA #hi(pat)
        STA $FC
        LDY #$01
        LDA ($FB),Y
        STA out
        LDX cur
        LDY off,X
        LDA sel,X
br:     BEQ skip
        LDA ($FB),Y
        STA out
skip:   INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
out:    .byte 0
sel:    .byte 0,0
off:    .byte $40,$40
pat:    .byte 0,0,0,0
"""

#: A command whose high nibble indexes a table the song reads at index 9 alone.
NIBBLE = """
play:   LDY #$09
        LDA tab,Y
        STA out
        LDX cur
        LDA cmd,X
br:     BPL low
        LSR
        LSR
        LSR
        LSR
        TAY
        LDA tab,Y
        STA out
low:    INX
        CPX #$02
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
out:    .byte 0
cmd:    .byte 0,0
tab:    .byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
"""


def test_an_indirect_load_s_offset_is_moved_to_one_the_song_reads():
    """The arm reads the pattern at the voice's offset, which no song reads; the offset the
    call loaded is set so the arm reads the pattern's byte 1."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(synth, "LATE", ("selected",))
        got, lab = synthesized(POINTED)
    assert side(got, lab["br"], lab["br"] + 2).outcome == "unread"
    got, lab = synthesized(POINTED)
    (run,) = got.runs
    assert side(got, lab["br"], lab["br"] + 2).outcome == "closed"
    assert (lab["off"], 0xFF, 1) in run.changed or (lab["off"] + 1, 0xFF, 1) in run.changed


def test_a_derived_index_is_searched_through_the_command():
    """The arm indexes by the command's high nibble: its bit 7 set alone reads past the song's
    index; the command searched with bit 7 kept reads index 9."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(synth, "LATE", ("selected",))
        got, lab = synthesized(NIBBLE)
    assert side(got, lab["br"], lab["br"] + 2).outcome == "unread"
    got, lab = synthesized(NIBBLE)
    (run,) = got.runs
    assert side(got, lab["br"], lab["br"] + 2).outcome == "closed"
    ((loc, mask, value),) = run.changed
    assert loc in (lab["cmd"], lab["cmd"] + 1) and mask == 0xFF and value >> 4 == 9


RESOLVED = {
    name: (lambda src=src: synthesized(src))
    for name, src in (
        ("song data", SONG_DATA),
        ("stored", STORED),
        ("masked", MASKED),
        ("nested", NESTED),
        ("relation", RELATION),
        ("indexed", INDEXED),
        ("copies", COPIES),
        ("self count", SELF_COUNT),
        ("dispatched test", DISPATCHED_TEST),
        ("flag", FLAG),
        ("countdown", COUNTDOWN),
        ("overwritten", OVERWRITTEN),
        ("transposed", TRANSPOSED),
        ("pointed", POINTED),
        ("nibble", NIBBLE),
    )
} | {
    "dispatch": dispatched,
    "selector": lambda: selector("op+1"),
    "guarded": guarded,
    "argument": argument,
    "free store": free_store,
}


@pytest.mark.parametrize("name", sorted(RESOLVED))
def test_no_side_is_left_open_or_unread(name):
    """Every frontier side of each fixture synth resolves ends closed or unreachable; the
    explanation of each that does not is the failure."""
    got, _ = RESOLVED[name]()
    left = [s for s in got.sides if s.outcome in ("open", "unread")]
    assert not left, "\n".join(str(synth.explain(got, s.branch, s.target)) for s in left)


def test_explain_guard_and_writers():
    got, lab = synthesized(MASKED)
    report = synth.explain(got, lab["br"], lab["arm"])
    assert report["outcome"] == "unreachable"
    assert report["conditions"] == ((lab["br"], "V", 1),)
    flag = next(o for o in report["operands"] if o["addr"] == lab["flag"])
    assert flag["domain"] == "bounded" and max(flag["values"]) < 64
    (store,) = flag["stores"]
    assert store["states"] == [0]
    assert [a for _, a in store["loads"]] == [lab["tab"], lab["tab"] + 1]
    with pytest.raises(KeyError):
        synth.explain(got, lab["br"], lab["play"])


@pytest.mark.parametrize(
    "source",
    [
        """play: lda $dc01
br: beq done
arm: nop
done: rts""",
        """play: inc cnt
lda tab
lda cnt
cmp #5
br: bne done
arm: ldx #0
sta tab,x
done: rts
cnt: .byte 0
tab: .byte 0""",
    ],
)
def test_explain_open_scope_and_input(source):
    image, lab = W.assemble(source, 0x1000)
    states = [bytes(image)]
    facts = F.certify(states, lab["play"], [], values=True, calls=[2])
    got = synth.synth(states, lab["play"], [(0xD000, 0xE000)], facts, quiet=True)
    report = synth.explain(got, lab["br"], lab["arm"])
    assert report["outcome"] == "open"
    assert report["scope"][0]["scope"] == {"calls": 2}
    if "cnt" not in lab:
        (operand,) = report["operands"]
        assert operand["addr"] == 0xDC01 and operand["pc"] == lab["play"]
        assert operand["kind"] == "input" and operand["domain"] == "unbounded"
    else:
        assert report["tried"]["candidates"] and "stores outside" in report["why"]


def test_explain_a_counter_past_the_call_scope_closed_by_an_admitted_store():
    """The counter's arm, past the certificates' two calls, stores where nothing else does:
    synth sets the counter and admits the store, and the record names both and the scope."""
    src = """play: inc cnt
lda cnt
cmp #5
br: bne done
arm: ldx #0
sta $3000,x
done: rts
cnt: .byte 0"""
    image, lab = W.assemble(src, 0x1000)
    states = [bytes(image)]
    facts = F.certify(states, lab["play"], [], values=True, calls=[2])
    got = synth.synth(states, lab["play"], [(0xD000, 0xE000)], facts, quiet=True)
    e = synth.explain(got, lab["br"], lab["arm"])
    assert e.outcome == "closed" and e["scope"][0]["scope"] == {"calls": 2}
    assert e.admitted == ((lab["arm"] + 2, 0x3000),) and "admits" in e.why
    cnt = next(o for o in e.operands if o["addr"] == lab["cnt"])
    assert cnt["kind"] == "stored" and cnt["stores"][0]["pc"] == lab["play"]
    assert f"operand ${lab['cnt']:04X}" in str(e) and "scope state 0 calls" in str(e)


def test_an_explanation_shows_at_most_its_first_operands():
    o = {"pc": 1, "addr": 2, "domain": "bounded", "kind": "fixed", "values": [7], "stores": []}
    e = synthexplain.Explanation((1, 2), "open", "refused", "x", operands=(o,) * 9)
    text = str(e)
    assert text.count("operand $0002 at $0001: bounded fixed $07") == synthexplain.OPERANDS
    assert "and 1 more operands" in text and e["kind"] == "refused" and e[1] == "open"
    assert (e.branch, e.target) == (1, 2)
