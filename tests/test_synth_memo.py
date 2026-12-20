"""What synth's passes share (:mod:`awhbitahl.synthmemo`): a side's step is reused in a later
pass only where every domain answer and taint it read is unchanged."""

import numpy as np
import progs as W
import pytest

from awhbitahl import planned, synth, synthdomain
from awhbitahl import synthmemo as M

#: Two song-data arms, each on its own table's bit.
TWO = """
play:   LDX cur
        LDA tab,X
        AND #$80
br:     BEQ one
        STA $C000
one:    LDA tab2,X
        AND #$40
br2:    BEQ two
        STA $C001
two:    INX
        CPX #$03
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
tab:    .byte 1,2,3
tab2:   .byte 1,2,3
"""


def passes(src, *played, alike=()):
    """``(memo, labels, done per pass)``: :func:`awhbitahl.synth._rounds` of ``src`` at
    $1000 once per played set of ``played``, one memo across them; ``alike`` ``{label:
    value}`` a second state's bytes, its source searched from the second pass on."""
    img, labels = W.assemble(src, 0x1000)
    states, pc = [bytes(img)], labels["play"]
    if alike:
        other = bytearray(img)
        for k, v in alike.items():
            other[labels[k]] = v
        states.append(bytes(other))
    facts = planned.certify(states, pc, [W.IO])
    memo, clock, out = M.Memo(), synth._Clock(), []
    every = [
        synth._source(i, s, pc, c, [W.IO])
        for i, (s, c) in enumerate(zip(states, facts.certificates))
    ]
    for n, bytes_ in enumerate(played):
        sources = every[: 1 if n == 0 else None]
        dom = synthdomain.domain(states, facts, [W.IO], pc, played=bytes_)
        memo.begin(dom)
        ctx = synth._Context(states[0], pc, (W.IO,), dom, {}, dom.variable(), {}, ())
        done = synth._rounds(ctx, facts, states, list(sources), clock, True, memo)[0]
        out.append({k: (v.outcome, v.why) for k, v in done.items()})
    return memo, labels, out


def test_a_byte_one_side_reads_changed_re_searches_that_side_only():
    """A table byte only the second arm's search asks about turns played between passes:
    that arm is searched again, the first arm's step reused, and both close alike."""
    memo, lab, done = passes(TWO, (), (lab_of(TWO, "tab2") + 1,))
    first, second = (lab["br"], lab["br"] + 2), (lab["br2"], lab["br2"] + 2)
    assert memo.searched == [{first, second}, {second}]
    assert memo.reused == [set(), {first}]
    assert memo.misses[1] == {f"values ${lab['tab2'] + 1:04X}": 1}
    assert done[0] == done[1]


def lab_of(src, name):
    return W.assemble(src, 0x1000)[1][name]


def test_an_unchanged_domain_reuses_every_step():
    memo, _, done = passes(TWO, (), ())
    assert memo.searched[1] == set() and len(memo.reused[1]) == 2
    assert done[0] == done[1]


def test_a_byte_no_side_reads_changed_reuses_every_step():
    """$C0 is no table byte: its variability changes, no answer or taint does."""
    memo, _, _ = passes(TWO, (), (0x00C0,))
    assert memo.searched[1] == set()


def test_a_step_whose_side_s_taint_changed_is_not_reused():
    """A step whose taint read a byte whose variability changed is reused only where its
    side's branch's taint is unchanged, the situation's source still there."""
    memo, lab, _ = passes(TWO, (), (lab_of(TWO, "tab2") + 1,))
    after = synth._Search((lab["br"], lab["br"] + 2), None, None)
    mine = {lab["tab"]: 0x80}
    read = {(("source", 0), 0): (np.array([lab["tab2"] + 1]), mine)}
    step = M.Step((), 0, (), True, None, {}, read, (None, None, None), after, {})
    assert memo._asked(step, lambda s, c: {lab["br"]: mine, 0: {}}) == []
    assert memo._asked(step, lambda s, c: {lab["br"]: {}}) == ["taint"]
    assert memo._asked(step, lambda s, c: None) == ["taint"]


def test_a_changed_fixed_field_drops_every_step():
    memo, _, _ = passes(TWO, ())
    dom = memo.dom._replace(code=~memo.dom.code)
    assert M.changed(memo.dom, dom) is None
    memo.begin(dom)
    assert memo.steps == {} and memo.taints == {}


def test_changed_names_each_played_dependent_difference():
    _, _, _ = passes(TWO, ())
    img, lab = W.assemble(TWO, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    a = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"])
    b = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"], played=(lab["tab"],))
    assert np.flatnonzero(M.changed(a, b)).tolist() == [lab["tab"]]
    assert not M.changed(a, a).any()


def test_a_watched_domain_notes_answers_and_refuses_unwatched_reads():
    img, lab = W.assemble(TWO, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"])
    asked = {}
    w = M.Watched(dom, asked)
    t = lab["tab"]
    assert w.song[t] and not w.song[lab["cur"]] and (t in w.init) is False
    assert w.holds(t, 0x81) and w.values(t, 1, 0x80) == [0x81] and w.kind(t) == "song data"
    assert w.written is dom.written
    assert asked[t] == {
        ("song",): True,
        ("init",): False,
        ("holds", 0x81): True,
        ("values", 1, 0x80): (0x81,),
        ("kind",): "song data",
    }
    for name in ("held", "stored", "variable"):
        with pytest.raises(AttributeError):
            getattr(w, name)
    with pytest.raises(TypeError):
        w.init[t]  # pylint: disable=pointless-statement


def test_synth_closes_alike_with_its_memo():
    """synth's result does not depend on the memo: each side's outcome and reason match a
    pass run with none."""
    img, lab = W.assemble(TWO, 0x1000)
    states = [bytes(img)]
    facts = planned.certify(states, lab["play"], [W.IO])
    got = synth.synth(states, lab["play"], [W.IO], facts, quiet=True)
    _, _, done = passes(TWO, ())
    assert {(s.branch, s.target): (s.outcome, s.why) for s in got.sides} == done[0]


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


def test_a_side_left_open_is_searched_on_over_the_sources_it_has_not_seen():
    """An arm no change of the first state takes, left open, is searched on from the step
    kept, over the second state's source only; it ends as a search of both would."""
    memo, lab, done = passes(INIT_ONLY, (), (), alike={"sel": 2})
    key = (lab["br"], lab["arm"])
    assert done[0][key][0] == done[1][key][0] == "open"
    assert memo.misses[1]["more sources"] == 1 and memo.searched[1] == {key}
    step = memo.next[key][0]
    assert step.start == 0 and [w[1] for w in step.window] == [0, 1] and step.read
    img = W.assemble(INIT_ONLY, 0x1000)[0]
    other = bytearray(img)
    other[lab["sel"]] = 2
    states = [bytes(img), bytes(other)]
    facts = planned.certify(states, lab["play"], [W.IO])
    got = synth.synth(states, lab["play"], [W.IO], facts, quiet=True)
    assert next(s for s in got.sides if (s.branch, s.target) == key).why == done[1][key][1]


@pytest.mark.parametrize(
    "every, window, sources, why",
    [
        (None, ("a",), ("b",), "sources"),
        (("a",), (), ("a", "b"), "carried sources"),
        (None, ("a",), ("a",), None),
    ],
)
def test_a_step_is_reused_only_over_the_sources_it_searched(every, window, sources, why):
    memo, _, _ = passes(TWO, ())
    memo.begin(memo.dom)
    memo.steps = {"s": [M.Step((), 0, window, True, every, {}, {}, (1, 2, 3), "after", {})]}
    step, more = memo.reuse("s", (), sources, None)
    assert not more and memo.misses[-1] == ({why: 1} if why else {})
    assert (step is None) == (why is not None)


def test_runs_keep_results_read_only_dropping_the_least_recently_used():
    runs = M.Runs(limit=3 * 16)
    made = []

    def run(n):
        def compute():
            made.append(n)
            return np.full(1, n, np.int64), np.full(1, n, np.int64), True

        return compute

    for n in (1, 2, 3, 1, 4, 1, 2):
        got = runs.get(n, run(n))
        assert got[0][0] == n and not got[0].flags.writeable
    assert made == [1, 2, 3, 4, 2] and (runs.hits, runs.misses) == (2, 5)
    assert list(runs.kept) == [4, 1, 2] and runs.size == 48


def test_a_search_runs_a_situation_s_changes_once():
    """:meth:`awhbitahl.synth._Search.ran` keeps a run per situation and changes; a memory
    no situation noted is run each time."""
    img, lab = W.assemble(TWO, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    src = synth._source(0, states[0], pc, facts.certificates[0], [W.IO])
    dom = synthdomain.domain(states, facts, [W.IO], pc)
    runs = M.Runs()
    ctx = synth._Context(states[0], pc, (W.IO,), dom, {}, dom.variable(), {}, (), runs)
    search = synth._Search((lab["br"], lab["br"] + 2), None, ctx)
    mem, regs = src.situation(0)
    search.situated(src, 0, mem)
    change = ((lab["tab"], 0x80, 0x81),)
    first = search.ran(mem, regs, change)
    assert search.ran(mem, regs, change) is first and (runs.hits, runs.misses) == (1, 1)
    assert synth._takes(first[0], *search.side)
    search.ran(bytearray(mem), regs, change)
    assert (runs.hits, runs.misses) == (1, 1)
    assert search.ran(mem, regs, ()) is not first and runs.misses == 2


def test_a_handler_s_stores_are_kept_per_pc_and_dropped_with_the_domain():
    img, lab = W.assemble(TWO, 0x1000)
    written = np.zeros(0x10000, bool)
    kept = {}
    got = synth._stores_of(kept, bytes(img), written, lab["br2"] + 2)
    assert got == {0xC001} and synth._stores_of(kept, bytes(img), written, lab["br2"] + 2) is got
    memo, _, _ = passes(TWO, ())
    memo.handlers[1] = got
    memo.begin(memo.dom._replace(written=~memo.dom.written))
    assert memo.handlers == {}


def test_stored_bits_are_solved_once_per_their_inputs(monkeypatch):
    """A domain of the same stored and fixed bytes takes its stored bits from ``solved``,
    each one a copy; other stored bytes are solved again."""
    img, lab = W.assemble(TWO, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    calls = []
    real = synthdomain.FR.stored_bits

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(synthdomain.FR, "stored_bits", counted)
    solved = {}
    a = synthdomain.domain(states, facts, [W.IO], pc, solved=solved)
    b = synthdomain.domain(states, facts, [W.IO], pc, solved=solved)
    assert len(calls) == 1 and a.held == b.held and a.held is not b.held
    synthdomain.domain(states, facts, [W.IO], pc, played=(lab["tab"],), solved=solved)
    assert len(calls) == 2
    memo = M.Memo()
    got = memo.solve("k", lambda: {1: 2})
    got[1] = 3
    assert memo.solve("k", lambda: {}) == {1: 2}
