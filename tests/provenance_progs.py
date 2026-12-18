"""Init programs whose runs, start states and byte provenance the tests check: each a source
and the values of ``A`` it runs with."""

from __future__ import annotations

from dataclasses import dataclass, field

import progs as W

__all__ = [
    "BELOW2",
    "BUS",
    "CASES",
    "CHAIN",
    "Case",
    "EOR",
    "HANG",
    "PUSHES",
    "READ_WRITE",
    "STATES",
    "TAGS",
]

TAGS = """
init:   LDA src
        PHA
        LDA #0
        PLA
        STA o_copy
        TAX
        INX
        STX o_inx
        LDA src
        ASL A
        STA o_asl
        LDA src
        AND #$0F
        STA o_and
        INC src2
        LDA src2
        STA o_inc
        SED
        CLC
        LDA src
        ADC #1
        CLD
        STA o_dec
        JSR sub
        LDA #lo(w)
        STA $FB
        LDA #hi(w)
        STA $FC
        LDY #0
        LDA ($FB),Y
        STA $FD
        INY
        LDA ($FB),Y
        STA $FE
        LDA ($FD),Y
        STA o_via
        SEC
        LDA w
        SBC #1
        STA o_lo
        LDA w+1
        SBC #0
        STA o_hi
        LDA $C000
        STA o_io
        RTS
sub:    LDA #5
        STA o_k
        RTS
src:    .byte 7
src2:   .byte 1
w:      .byte lo(tgt), hi(tgt)
tgt:    .byte 0, 42
o_copy: .byte 0
o_inx:  .byte 0
o_asl:  .byte 0
o_and:  .byte 0
o_inc:  .byte 0
o_dec:  .byte 0
o_k:    .byte 0
o_via:  .byte 0
o_lo:   .byte 0
o_hi:   .byte 0
o_io:   .byte 0
"""

#: An init that never returns.
HANG = "init:   JMP init\n"

#: ``EOR`` of a load with a constant either way round and with another load; of two
#: constants; an ``EOR`` result added to, then a copy of one.
EOR = """
init:   LDA src
        EOR #$0F
        STA o_lc
        LDA #$F0
        EOR src
        STA o_cl
        LDA src
        EOR key
        STA o_ll
        LDA #3
        EOR #5
        STA o_cc
        LDA src
        EOR #1
        CLC
        ADC #1
        STA o_add
        LDA o_lc
        STA o_copy
        ASL src
        ADC src
        STA o_carry
        RTS
src:    .byte $3C
key:    .byte $81
o_lc:   .byte 0
o_cl:   .byte 0
o_ll:   .byte 0
o_cc:   .byte 0
o_add:  .byte 0
o_copy: .byte 0
o_carry: .byte 0
"""

#: An init that returns only with ``A`` below 2.
BELOW2 = "init:   CMP #$02\nhang:   BCS hang\n        STA $FB\n        RTS\n"

#: A block copied through a pointer chosen by ``A``, ``A`` kept, I/O written per ``A``.
STATES = """
init:   TAX
        LDA plo,X
        STA $FB
        LDA phi,X
        STA $FC
        LDY #$07
copy:   LDA ($FB),Y
        STA buf,Y
        DEY
        BPL copy
        STX choice
        LDA #$0F
        STA $C018
        CPX #$01
        BNE done
        STA $C017
done:   RTS
plo:    .byte lo(s0), lo(s1), lo(s2)
phi:    .byte hi(s0), hi(s1), hi(s2)
s0:     .byte 1, 2, 3, 4, 5, 6, 7, 8
s1:     .byte 9, 10, 11, 12, 13, 14, 15, 16
s2:     .byte 1, 2, 3, 4, 5, 6, 7, 99
choice: .byte 0
buf:    .byte 0, 0, 0, 0, 0, 0, 0, 0
"""

#: A device read stored back to the device.
READ_WRITE = "init:   LDA $C001\n        STA $C000\n        RTS\n"

#: A word plus 2 by a carry chain read through, a byte pushed and pulled, SP stored, a byte less 1.
CHAIN = """
init:   LDA w
        CLC
        ADC #$02
        STA $FB
        LDA w+1
        ADC #$00
        STA $FC
        LDY #$00
        LDA ($FB),Y
        STA o_ptr
        LDA src
        PHA
        LDA #$05
        PLA
        STA o_pla
        TSX
        STX o_tsx
        LDA src
        SEC
        SBC #$01
        STA o_sbc
        RTS
w:      .byte lo(tgt), hi(tgt)
tgt:    .byte 1, 2, 3, 4
src:    .byte 9
o_ptr:  .byte 0
o_pla:  .byte 0
o_tsx:  .byte 0
o_sbc:  .byte 0
"""

#: Indexed I/O stores (one crossing out of I/O), an I/O read-modify-write, indexed loads.
BUS = """
init:   LDX #$10
        LDA #$05
        STA $C000,X
        LDY #$20
        STA $C0F0,Y
        INC $C001
        LDA $C000,X
        LDX #$20
        LDA $C0F0,X
        LDX #$F0
        LDA $BF20,X
        RTS
"""

#: Nested calls and a push, the deeper call through code init copies into place first.
PUSHES = """
init:   LDA #$20
        STA slot
        LDA #lo(leaf)
        STA slot+1
        LDA #hi(leaf)
        STA slot+2
        JSR mid
        RTS
mid:    PHA
        JSR slot
        PLA
        RTS
leaf:   LDA #1
        STA $FB
        RTS
slot:   .byte 0, 0, 0
        RTS
"""


@dataclass(frozen=True)
class Case:
    """An init program ``src`` run with each value of ``A`` in ``accs``, ``skip`` leaving out
    those it never returns with, ``pokes`` ``{addr: byte}`` set in its image first."""

    name: str
    src: str
    accs: tuple = (0,)
    skip: bool = False
    pokes: dict = field(default_factory=dict)

    def image(self):
        """``(image, labels)``: the assembled program with its pokes."""
        img, labels = W.assemble(self.src)
        for x, v in self.pokes.items():
            img[x] = v
        return img, labels


#: Every program with the values of ``A`` its tests run it with.
CASES = (
    Case("tags", TAGS),
    Case("hang", HANG),
    Case("below2", BELOW2, tuple(range(4)), skip=True),
    Case("below2-strict", BELOW2, tuple(range(4))),
    Case("states", STATES, tuple(range(3))),
    Case("read-write", READ_WRITE, pokes={0xC001: 7}),
    Case("chain", CHAIN),
    Case("bus", BUS, pokes={0xC001: 7}),
    Case("pushes", PUSHES, (0, 1)),
)
