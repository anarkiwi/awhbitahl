"""The certified run facts of an entry (:func:`awhbitahl.runfacts.certify`): slots, bases,
the values of cells and of patched code, and scratch bytes."""

import progs as W
import pytest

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


def valued_facts(src=VALUED_JUMP, certify=runfacts.certify):
    """``(facts, labels)`` of ``src`` at $1000, play certified from the image by ``certify``."""
    img, labels = W.assemble(src, 0x1000)
    return certify([bytes(img)], labels["play"], [W.IO]), labels


def test_certified_slots_and_bases_place_each_access():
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


def test_certified_values_bound_the_feeds_cells_and_the_patched_code():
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


def test_a_byte_steering_nothing_is_no_cell():
    """By the routes: the scratch byte's value steers no address nor transfer, so it is no cell;
    never jumped through, the patched operand is no fetch."""
    facts, labels = valued_facts(VALUED, runfacts.routed)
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


def test_a_cell_that_may_hold_every_value_is_open():
    """A counter indexing a read takes all 256 values: it bounds nothing, so it is open, not
    a cell of 256 values."""
    facts, labels = valued_facts(EVERY, runfacts.routed)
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
