"""The stack heights length mode's facts give each instruction (docs/facts.md#length-mode)."""

import helpers as H

from awhbitahl import facts as F

#: Play pushes its counter's bytes in a loop, pulls them, and calls a routine.
PUSHES = """
play:
    ldx cnt
push:
    pha
    dex
    bne push
    ldx cnt
pull:
    pla
    dex
    bne pull
    jsr sub
    inc cnt
    rts
sub:
    rts
cnt !byte 1
"""


def test_a_loops_pushes_give_each_height_its_calls_reach():
    """The first call pushes one byte, the second two: the facts of one call hold its heights
    alone, those of two calls both, and states join."""
    mem, labels = H.image(PUSHES)
    play, push, pull, sub = (labels[n] for n in ("play", "push", "pull", "sub"))
    one, two = (F.certify([mem], play, [], calls=n) for n in (1, 2))
    assert (one.heights[push], one.heights[pull]) == ({0}, {-1})
    assert (two.heights[push], two.heights[pull]) == ({0, -1}, {-1, -2})
    assert two.heights.keys() == two.executed and two.heights[sub] == {-2}
    more = bytearray(mem)
    more[labels["cnt"]] = 2
    assert F.certify([mem, bytes(more)], play, [], calls=1).heights == two.heights


def test_facts_of_every_call_give_no_heights():
    """Without ``calls`` the facts claim no heights."""
    mem, labels = H.image(PUSHES.replace("inc cnt", "nop"))
    assert F.certify([mem], labels["play"], []).heights is None
