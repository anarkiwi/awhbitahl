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


#: An arm that never returns: the table's entries never set bit 7, which the arm needs.
HANGS = """
play:   LDX cur
        LDA tab,X
        AND #$80
br:     BEQ skip
hang:   INC count
        DEC count
        JMP hang
skip:   LDA tab,X
        AND #$40
br2:    BEQ out
        INC count
out:    RTS
cur:    .byte 0
count:  .byte 0
tab:    .byte 1,2,3
"""


@pytest.mark.parametrize(
    "src",
    [
        TWO,
        HANGS.replace(".byte 1,2,3", ".byte $81,2,3"),
        "play: INC n\n BNE play\n INC m\n LDA m\n CMP #$03\n BNE play\n RTS\nn: .byte 0\nm: .byte 0",
        "play: INC n\n JMP play\nn: .byte 0",
        "play: PLA\n PLA\n RTS",
        "play: LDA #$00\n PHA\n LDA #$01\n PHA\n RTS",
    ],
)
def test_a_call_s_way_is_its_traced_run_s(src):
    """:func:`awhbitahl.synth._way` gives the edges and return of :func:`awhbitahl.synth._run`,
    whether the call returns, repeats its state, counts through memory or leaves its frame."""
    img, lab = W.assemble(src, 0x1000)
    regs = (1, 2, 0x30)
    pcs, _, returned = synth._run(bytes(img), regs, lab["play"])
    edges = set((pcs[:-1] << 16 | pcs[1:]).tolist())
    assert synth._way(bytes(img), regs, lab["play"]) == (tuple(sorted(edges)), returned)
    known = frozenset(sorted(edges)[::2])
    got = synth._way(bytes(img), regs, lab["play"], known)
    assert got == (tuple(sorted(edges - known)), returned)


def test_a_candidate_that_never_returns_is_refused_without_its_trace(monkeypatch):
    """A candidate whose call takes the side and then repeats its state is refused as not
    returning, and one that misses the side as missing it, neither run to the cycle budget."""
    img, lab = W.assemble(HANGS, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    real, traced = synth._run, []

    def run(*args):
        traced.append(real(*args))
        return traced[-1]

    monkeypatch.setattr(synth, "_run", run)
    got = synth.synth(states, pc, [W.IO], facts, quiet=True)
    sides = {(s.branch, s.target): s for s in got.sides}
    hung = sides[lab["br"], lab["hang"]]
    assert hung.outcome == "open" and "does not return within the cycle budget" in hung.why
    assert sides[lab["br2"], lab["br2"] + 2].outcome == "closed"
    assert traced and all(returned for _, _, returned in traced)


def test_a_search_keeps_a_situation_s_way_and_traces_a_known_side():
    """:meth:`awhbitahl.synth._Search.refusal` keeps the new edges per situation and changes,
    whatever side asks; a side among the known edges is answered from the traced run."""
    img, lab = W.assemble(HANGS, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    src = synth._source(0, states[0], pc, facts.certificates[0], [W.IO])
    dom = synthdomain.domain(states, facts, [W.IO], pc)
    runs, ways = M.Runs(), M.Runs(weigh=M.way_bytes)
    known = frozenset(a << 16 | b for a, b in facts.edges)
    ctx = synth._Context(
        states[0], pc, (W.IO,), dom, {}, dom.variable(), {}, (), runs, None, ways, known
    )
    mem, regs = src.situation(0)
    hang, arm = ((lab["tab"], 0x80, 0x81),), ((lab["tab"], 0x40, 0x41),)
    why = {}
    for side in ((lab["br"], lab["hang"]), (lab["br2"], lab["br2"] + 2), (lab["br"], lab["skip"])):
        search = synth._Search(side, None, ctx)
        search.situated(src, 0, mem)
        why[side[1]] = [search.refusal(mem, regs, c) for c in (hang, arm, ())]
    cycles, misses = "does not return within the cycle budget", "does not take the side"
    assert why[lab["hang"]] == [cycles, misses, misses]
    assert why[lab["br2"] + 2] == [misses, None, misses]
    assert why[lab["skip"]] == [misses, None, None]
    assert (ways.hits, ways.misses) == (3, 3) and (runs.hits, runs.misses) == (0, 3)
    key = next(k for k in ways.kept if k[2] == arm)
    arm = lab["br2"] + 2
    assert ways.kept[key] == ((lab["br2"] << 16 | arm, arm << 16 | lab["out"]), True)
    assert ways.size == sum(M.way_bytes(k, v) for k, v in ways.kept.items()) > 0
    assert synth._Search((lab["br"], lab["hang"]), None, ctx).refusal(mem, regs, hang) == cycles
    assert ways.misses == 3


#: A branch on a scratch byte play stores before a join it reads it after: eight calls apart in the entry of
#: ``pad`` they read, two values of ``st`` among them. Its side reads at a base no song uses.
SCRATCH = """
play:   LDX cnt
        LDA pad,X
        INX
        TXA
        AND #7
        STA cnt
        LDX st
        LDA next,X
        STA st
        STA scr
        LDA cnt
        AND #1
        BEQ on
        NOP
on:     LDA scr
        CMP #3
br:     BEQ side
        RTS
side:   LDA $3000,X
        STA $C001
        RTS
cnt:    .byte 0
st:     .byte 1
scr:    .byte 0
next:   .byte 0,2,1
pad:    .byte 0,0,0,0,0,0,0,0
"""


def test_a_change_is_tried_once_per_value_of_the_bits_deciding_the_branch(monkeypatch):
    """The calls that hold one value in the bytes the branch depends on try each change
    once between them, though its scratch byte keys every call apart, to the same end."""
    img, lab = W.assemble(SCRATCH, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])

    def side():
        got = synth.synth([bytes(img)], lab["play"], [W.IO], facts, quiet=True)
        return next(s for s in got.sides if s.branch == lab["br"])

    once = side()
    monkeypatch.setattr(synth, "DECIDING", ())
    every = side()
    assert once.outcome == every.outcome != "closed"
    assert once.tried["keys"] == every.tried["keys"] == 8
    assert every.tried["repeats"] == 0 < once.tried["repeats"]
    assert every.tried["candidates"] == 4 * once.tried["candidates"] > 0
    assert once.tried["repeats"] == every.tried["candidates"] - once.tried["candidates"]
