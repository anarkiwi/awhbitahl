"""Branch witnesses with multiple inputs and register locations."""

import progs as W
import pytest
from cloudchaymber import frontier as FR
from test_synth import side, synthesized

from awhbitahl import planned, synth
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


def test_a_relation_s_cover_is_evaluated_once_per_row(monkeypatch):
    """:func:`awhbitahl.synth._need` keeps each row's cover of a relation, a row outside it
    too, and gives the covers :func:`cloudchaymber.frontier.need` does."""
    img, labels = W.assemble(
        "play: LDA a0\n EOR a1\nbr: BEQ arm\n RTS\narm: STA $C000\n RTS\na0: .byte 0\na1: .byte 1",
        0x1000,
    )
    facts = planned.certify([bytes(img)], labels["play"], [W.IO])
    at = (bytes(img), facts.executed, facts.edges, (labels["br"], labels["arm"]))
    plain = FR.need(*at, fetches=facts.fetches, rows=True)
    kept = synth._need(*at, facts.fetches)
    assert kept._replace(relation=None) == plain._replace(relation=None)
    asked = []
    real = FR.Rows.__getitem__
    monkeypatch.setattr(
        FR.Rows, "__getitem__", lambda rows, key: asked.append(key) or real(rows, key)
    )
    for key in ((1,), (7,), (1,), (300,), (7,), (300,)):
        try:
            assert kept.relation[key] == real(plain.relation, key) == ((0xFF, key[0]),)
        except KeyError:
            assert key == (300,)
    assert asked == [(1,), (7,), (300,)]
