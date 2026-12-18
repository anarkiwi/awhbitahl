"""The orbit (``awhbitahl.orbit``): the entry called with no input from init's state repeats,
so the addresses its accesses take and the branch arms it runs over the states up to the repeat
are every run's, the check of a lift's bounds and decisions (no part of the lift)."""

import progs as W

from awhbitahl import orbit

#: A position stepped by 3 modulo 9 picks a row of ``rows`` through a pair; a row byte of
#: `$80` or more (none is) stores through another pair, which nothing bounds.
STEP = """
init:   LDA #0
        STA pos
        RTS
play:   LDA pos
        CLC
        ADC #3
        CMP #9
        BCC keep
        SBC #9
keep:   STA pos
        ADC #lo(rows)
        STA $FB
        LDA #hi(rows)
        ADC #0
        STA $FC
        LDY #1
rd:     LDA ($FB),Y
        CMP #$80
        BCS dead
        STA $C000
        RTS
dead:   LDY $C001
st:     STA ($FD),Y
        RTS
pos:    .byte 0
rows:   .byte 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
end:
"""


#: A read past a three-entry table whose byte indexes another table.
PAST = """
play:   LDX #5
rd:     LDA tab,X
        TAX
use:    LDA other,X
        STA $C000
        RTS
tab:    .byte 0, 1, 2, 3, 4, 7
other:  .byte 0, 0, 0, 0, 0, 0, 0, 0
end:
"""


def test_orbit_under_the_overrun_rule():
    """Under an overrun site the read past the table reads 0, so the read it indexes takes the
    other table's first byte, not the byte the original's read gives."""
    img, labels, _ = W.assemble_end(PAST)
    tab = labels["tab"]
    site = {"pc": labels["rd"], "addr": [tab, tab + 0xFF], "ok": [[tab, tab + 2]]}
    src = orbit.sources(site)
    assert src[tab + 5] == -2 and src[tab + 1] == -1 and src[tab + 0x100] == -1
    key = (labels["use"], False)
    assert orbit.orbit(bytes(img), labels["play"], [W.IO], 5)[1][key] == [labels["other"] + 7]
    got = orbit.orbit(bytes(img), labels["play"], [W.IO], 5, [site])
    assert got[1][key] == [labels["other"]]


def test_orbit_takes_every_access_and_arm():
    """The orbit of :data:`STEP` closes once init's state and the three positions it steps
    through have run. It takes the read's pair and rows (the wrap adds its carry) and runs the
    compare's branch one way; a read of a device, or too few calls, has none."""
    img, labels, _ = W.assemble_end(STEP)
    play = labels["play"]
    got = orbit.orbit(bytes(img), play, [W.IO], 5000)
    rows = labels["rows"]
    assert got[0] == 4
    assert got[1][(labels["rd"], False)] == [0xFB, 0xFC, rows + 2, rows + 4, rows + 7]
    bcs = labels["rd"] + 4
    assert got[2][bcs] == [bcs + 2]
    assert orbit.orbit(bytes(img), play, [W.IO], 2) is None
    assert orbit.orbit(bytes(img), labels["dead"], [W.IO], 5000) is None
