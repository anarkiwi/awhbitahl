"""The calls whose branch reads only what their code sets from constants
(:mod:`awhbitahl.synthconstant`), against the learned taint."""

import numpy as np
import progs as W
import pytest
from test_synth import NESTED

from awhbitahl import planned, synth, synthconstant, synthdomain, synthmemo
from awhbitahl.native import Engine

#: A mask set from a constant and shifted per voice: its branch never goes the other way.
MASK = """
play:   LDA #7
        STA mask
        LDX #0
voice:  LDA pad,X
        LSR mask
br:     BCC skip
        INX
        CPX #3
        BNE voice
        LDX cnt
        LDA pad,X
        INX
        TXA
        AND #3
        STA cnt
        RTS
skip:   STA $C001
        RTS
cnt:    .byte 0
mask:   .byte 0
var:    .byte 7
pad:    .byte 0,0,0,0
"""


def setup(source):
    """``(domain, labels, preceding code, varying bytes, need, situations, image)`` of the side
    of ``source`` at ``br``."""
    img, lab = W.assemble(source, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    dom = synthdomain.domain(states, facts, [W.IO], pc)
    side = (lab["br"], lab["skip"])
    need = synth._need(states[0], set(facts.executed), set(facts.edges), side, facts.fetches)
    into = synthconstant.preceding(facts.edges)
    varying = synthmemo.variable(dom)
    src = synth._source(0, states[0], pc, facts.certificates[0], [W.IO])
    return dom, lab, into, varying, need, src, states[0]


def learned(src, pc, dom, branch):
    """Per situation of ``src``, whether an entry bit reaches ``branch`` as the learner has it."""
    engine = Engine(pc, synth.MAX_CYCLES)
    engine.vary(synthmemo.variable(dom).tobytes())
    return np.array([bool(engine.bits(src.situations, k, branch)) for k in range(len(src.ends))])


@pytest.mark.parametrize(
    "old, new, fixed",
    [
        ("", "", True),
        ("LDA #7\n        STA mask", "LDA #7\n        TAY\n        STY mask", True),
        ("LDA #7\n        STA mask", "LDA #3\n        ORA #4\n        STA mask", True),
        ("LDA #7\n        STA mask", "LDA cnt\n        ORA #7\n        STA mask", False),
        ("LDA #7\n        STA mask", "LDY #0\n        LDA #7\n        STA mask,Y", False),
        ("LDA #7\n        STA mask", "LDA cnt\n        BEQ a\n        NOP\na:      LDA #7", False),
        ("LSR mask", "ROR mask", False),
    ],
)
def test_a_branch_on_constants_alone_is_found_untainted_where_the_learner_finds_it(old, new, fixed):
    """The mask is constant however a constant reaches it; a cell read, an indexed store, a
    store only some calls make or a carry shifted in leaves it to the learner. Where it is
    found constant, the learner has no entry bit reach the branch."""
    dom, lab, into, varying, need, src, image = setup(MASK.replace(old, new) if old else MASK)
    found = synthconstant.constants(need, image, lab["play"], into, varying)
    still = np.zeros(len(src.ends), bool)
    if found is not None:
        still = synthconstant.settled(src, found)
    assert still.all() if fixed else not still.any()
    assert not (still & learned(src, lab["play"], dom, lab["br"])).any()


def test_a_varying_constant_is_left_to_the_learner():
    _, lab, into, varying, need, src, image = setup(MASK)
    found = synthconstant.constants(need, image, lab["play"], into, varying)
    operand = lab["play"] + 1
    assert operand in found.reads and set(found.stores) == {lab["mask"]}
    varying[operand] = True
    found = synthconstant.constants(need, image, lab["play"], into, varying)
    assert not synthconstant.settled(src, found).any()


def test_a_side_on_constants_learns_no_taint(monkeypatch):
    """Synth ends the side as it does by learning, with no call of its situations learned."""
    img, lab = W.assemble(MASK, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    made = []
    monkeypatch.setattr(synth, "Engine", lambda *a: made.append(Engine(*a)) or made[-1])
    monkeypatch.setattr(synth.FR, "unreachable", lambda *a, **k: {})

    def side():
        got = synth.synth([bytes(img)], lab["play"], [W.IO], facts, quiet=True)
        return next(s for s in got.sides if s.branch == lab["br"]), made[-1].learned

    fixed, none = side()
    monkeypatch.setattr(synthconstant, "constants", lambda *a: None)
    every, some = side()
    assert fixed[:4] == every[:4] and fixed.tried == every.tried
    assert fixed.outcome == "open" and fixed.tried["untainted"] == fixed.tried["keys"] > 0
    assert none == 0 < some


def test_needs_alike_share_their_covers():
    """A side's need over more edges keeps the covers of the one with the same chain; other
    bytes in its code, or no store of covers, give new ones."""
    img, lab = W.assemble(NESTED, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    side = next(iter(synth.FR.frontier(bytes(img), facts.executed, facts.edges, facts.fetches)))
    rel, kept = object(), {}
    plain = synth.FR.need

    def need(edges, fetches, covers):
        return synth._need(bytes(img), set(facts.executed), edges, side, fetches, covers)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(synth.FR, "need", lambda *a, **k: plain(*a, **k)._replace(relation=rel))
        first = need(set(facts.edges), {}, kept).relation
        assert need(set(facts.edges) | {(0xF000, 0xF001)}, {}, kept).relation is first
        patched = {side[0]: (1, 2)}
        assert need(set(facts.edges), patched, kept).relation is not first
        assert need(set(facts.edges), {}, None).relation is not first
