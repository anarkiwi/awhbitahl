"""The song facts joined run by run and the proofs over them (:mod:`awhbitahl.synthjoin`)
against the whole-program join and proofs of the same runs."""

import dataclasses

import pytest
from cloudchaymber import frontier as FR
from test_synth import dispatched, synthesized
from test_synth_memo import TWO, passes

from awhbitahl import synth
from awhbitahl import synthjoin as J
from awhbitahl import synthmemo

#: Decimal arithmetic decides one arm, a byte of patched code and a pointer the others.
CHAINS = """
play:   SED
        LDA cur
        CLC
        ADC #$01
        CLD
        CMP #$10
br:     BCC low
        STA $C000
low:    STA opd+1
opd:    LDA #$00
        CMP #$20
br2:    BCC done
        STA $C001
done:   LDY #$00
        LDA ($FB),Y
        AND konst
br3:    BPL out
        STA $C002
out:    INC cur
        RTS
cur:    .byte 0
konst:  .byte $80
"""


def joins():
    """``[(got, joined)]``: synth's results with a run or more, and their runs added."""
    out = []
    for got in (synthesized(TWO)[0], synthesized(CHAINS)[0], dispatched()[0]):
        joined = J.Joined(got.song, got.evidence.image)
        joined.add([r.facts for r in got.runs])
        assert got.runs
        out.append((got, joined))
    return out


def test_runs_added_one_by_one_join_as_their_union_does():
    for got, joined in joins():
        runs = [r.facts for r in got.runs]
        single = J.Joined(got.song, got.evidence.image)
        for n in range(len(runs) + 1):
            single.add(runs[:n])
            want = synth._all(got.song, synth._facts(got.evidence.pc, got.runs[:n], runs[:n]))
            for field in ("accesses", "executed", "edges", "fetches"):
                assert getattr(single, field) == getattr(want, field), field
            assert single.before == synth.K.preceding(want.edges)
        assert single.fetches == joined.fetches and list(joined.fetches) == sorted(joined.fetches)


def test_a_byte_the_song_reads_unbound_stays_unbound():
    """A fetched value joins a bound byte's and binds an unread one; it binds no byte the song
    set reads by an access or as an instruction's operand."""
    got, _ = synthesized(TWO)
    song = dataclasses.replace(
        got.song, accesses={(0x1000, False): frozenset({0x40})}, fetches={0x50: (1,)}
    )
    run = dataclasses.replace(got.runs[0].facts, fetches={0x40: (2,), 0x50: (3,), 0x60: (4,)})
    joined = J.Joined(song, got.evidence.image)
    joined.add([run, dataclasses.replace(run, fetches={0x60: (0,), 0x1001: (5,)})])
    assert joined.fetches == {0x50: (1, 3), 0x60: (0, 4)}


def test_a_need_of_what_it_reads_is_the_need_of_the_whole_code():
    """For every branch side of the joined code, taken or not."""
    kinds = set()
    for got, joined in joins():
        image, seen = got.evidence.image, 0
        for f in FR.frontier(image, joined.executed, (), joined.fetches):
            ran, edges, fetched = joined.needing(f)
            assert ran <= joined.executed and edges <= joined.edges
            want = FR.need(image, joined.executed, joined.edges, f, fetches=joined.fetches)
            part = FR.need(image, ran, edges, f, fetches=fetched)
            assert part._replace(relation=None) == want._replace(relation=None)
            assert dict(part.relation or {}) == dict(want.relation or {})
            seen += len(edges) < len(joined.edges)
            kinds |= {r.kind for r in want.roots}
        assert seen
    assert {"cell", "load"} <= kinds


def test_an_edge_taken_alone_makes_a_join_of_paths():
    got, lab = synthesized(TWO)
    joined = J.Joined(got.song, got.evidence.image)
    side = (lab["br2"], lab["br2"] + 2)
    before = joined.needing(side)
    joined.take({(lab["br"] + 2, lab["one"])})
    after = joined.needing(side)
    assert after[1] - before[1] == {(lab["br"] + 2, lab["one"])}
    assert joined.executed == got.song.executed


@pytest.mark.parametrize("stored,solves", [(True, 1), (False, 0)])
def test_the_operand_bound_is_solved_where_a_side_asks_for_it(monkeypatch, stored, solves):
    """A patched ``JMP``'s stored operand is bounded once per inputs; one no run stores, or
    a target the image's own bytes give, is not."""
    got, lab = dispatched()
    image, pc = got.evidence.image, got.evidence.pc
    joined, memo, calls = J.Joined(got.song, got.evidence.image), synthmemo.Memo(), []
    monkeypatch.setattr(FR, "stored_bits", lambda *a, **k: calls.append(k["reads"]) or {})
    monkeypatch.setattr(FR, "unreachable", lambda *a, **k: calls.append("proof") or {(1, 2): "no"})
    operand = {lab["go"] + 1, lab["go"] + 2}
    args = {"stored": operand if stored else (), "fixed": frozenset(), "fetches": {}, "reads": {}}
    own = image[lab["go"] + 1] | image[lab["go"] + 2] << 8
    for target, more in ((own, 0), (own ^ 0x101, solves), (own ^ 0x101, 0)):
        calls.clear()
        asked, targets = [(lab["go"], target)], {lab["go"]: [target]}
        proof = J.unreachable(joined, pc, args, {}, asked, targets, memo)
        assert proof == {(1, 2): "no"} and calls.count(None) == more
    assert not calls


def test_an_operand_byte_never_held_names_its_side():
    image = bytes([0x4C, 0, 0, 0xD0, 0])
    asks = J.operands(image, [(0, 0x1234), (0, 0x1300), (3, 0x1234)], {0: [0x1234], 3: [0x1234]})
    assert asks == {(0, 0x1234): ((1, 0x34), (2, 0x12))}
    assert not J.unheld(asks, {1: 1 << 0x34})
    assert J.unheld(asks, {1: 1 << 0x34, 2: 1}) == {(0, 0x1234): "operand $0002 never holds $12"}


def test_a_later_pass_asks_no_equal_proof_again(monkeypatch):
    """Passes over equal domains solve the proofs of the first alone."""
    calls, real = [], FR.unreachable
    monkeypatch.setattr(FR, "unreachable", lambda *a, **k: calls.append(1) or real(*a, **k))
    _, _, once = passes(TWO, ())
    n = len(calls)
    _, _, twice = passes(TWO, (), ())
    assert n and len(calls) == 2 * n and twice == once * 2
