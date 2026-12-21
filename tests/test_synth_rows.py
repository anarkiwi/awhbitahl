"""Branch witnesses with multiple inputs and register locations."""

import pytest
from test_synth import side, synthesized

from awhbitahl.layout import ROOT_REGS


def test_multi_root_side_solved_with_one_concrete_row():
    """The first root must equal the XOR of the four fixed inputs."""
    program = """
play:   LDA a0
        EOR a1
        EOR a2
        EOR a3
        EOR a4
br:     BEQ arm
        RTS
arm:    STA $C000
        RTS
a0:     .byte 0
a1:     .byte 1
a2:     .byte 2
a3:     .byte 4
a4:     .byte 8
"""
    got, labels = synthesized(program)
    assert side(got, labels["br"], labels["arm"]).outcome == "closed"
    assert got.runs[0].changed == ((labels["a0"], 255, 15),)


@pytest.mark.parametrize("reg", ["X", "Y"])
def test_changed_entry_register_kind(reg):
    """The taken path needs the other call's entry register at the zero phase."""
    program = f"""
play:   LDA cur
        BNE skip
        CP{reg} #$01
br:     BEQ arm
skip:   EOR #$01
        STA cur
        TA{reg}
        RTS
arm:    STA $C000
        RTS
cur:    .byte 0
"""
    got, labels = synthesized(program)
    assert side(got, labels["br"], labels["arm"]).outcome == "closed"
    run = got.runs[0]
    assert run.changed == ((ROOT_REGS[reg], 255, 1),)
    assert run.kinds == ("register",)
